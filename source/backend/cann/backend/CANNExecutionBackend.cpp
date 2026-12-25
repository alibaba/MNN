#include "CANNExecutionBackend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "MNN_generated.h"
#include "backend/cpu/CPUBackend.hpp"
#include "backend/cpu/compute/CommonOptFunction.h"
#include "core/Execution.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

#include "../execution/CANNAttention.hpp"
#include "../execution/CANNBinary.hpp"
#include "../execution/CANNConvolution.hpp"
#include "../execution/CANNFusedProj.hpp"
#include "../execution/CANNIndexedLinear.hpp"
#include "../execution/CANNLayerNorm.hpp"
#include "../execution/CANNLinearAttention.hpp"
#include "../execution/CANNRoPE.hpp"
#include "../execution/CANNTopKV2.hpp"
#include "../execution/CANNUnary.hpp"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace MNN {
namespace CANN {

namespace {

class CANNDynMemObj : public Backend::MemObj {
public:
    CANNDynMemObj(EagerBufferAllocator* dynAlloc, const CANNRuntime* rt, MemChunk chunk)
        : mDynAlloc(dynAlloc), mRuntime(rt), mChunk(chunk) {}

    virtual ~CANNDynMemObj() {
        if (mRuntime && mRuntime->pendingCmdCount() > 0) {
            mRuntime->flush();
        }
        if (mDynAlloc && !cannChunkInvalid(mChunk)) {
            mDynAlloc->free(mChunk);
        }
    }

private:
    EagerBufferAllocator* mDynAlloc = nullptr;
    const CANNRuntime* mRuntime = nullptr;
    MemChunk mChunk;
};

class CANNStaticMemObj : public Backend::MemObj {
public:
    CANNStaticMemObj(const CANNRuntime* rt, CANNMemSlice slice) : mRuntime(rt), mSlice(slice) {}

    virtual ~CANNStaticMemObj() {
        if (mRuntime && mRuntime->pendingCmdCount() > 0) {
            mRuntime->flush();
        }
        if (mRuntime && mSlice.valid()) {
            mRuntime->freeKv(mSlice);
        }
    }

private:
    const CANNRuntime* mRuntime = nullptr;
    CANNMemSlice mSlice;
};

static bool isNc4hw4Tensor(const Tensor* tensor) {
    auto des = TensorUtils::getDescribe(tensor);
    return des != nullptr && des->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 && tensor->dimensions() <= 4;
}

static bool isNc4LogicalOrderIdentical(const Tensor* tensor) {
    if (!tensor) {
        return false;
    }
    const int c = tensor->dimensions() > 1 ? tensor->length(1) : 1;
    const int h = tensor->dimensions() > 2 ? tensor->length(2) : 1;
    const int w = tensor->dimensions() > 3 ? tensor->length(3) : 1;
    return c <= 1 || (static_cast<int64_t>(h) * static_cast<int64_t>(w)) <= 1;
}

static void getCpuTensorLayout(const Tensor* cpuTensor, const Backend* cpuBn, int& outBytes, int& outPack) {
    CANNExecutionBackend::getCpuTensorBytesAndPack(cpuTensor, cpuBn, outBytes, outPack);
}

static void unpackCpuNc4hw4ToCannContig(const uint8_t* src, uint16_t* dst, const Tensor* t, int cpuBytes, int cpuPack) {
    const int n = t->dimensions() > 0 ? t->length(0) : 1;
    const int c = t->dimensions() > 1 ? t->length(1) : 1;
    const int h = t->dimensions() > 2 ? t->length(2) : 1;
    const int w = t->dimensions() > 3 ? t->length(3) : 1;
    const int plane = n * h * w;
    if (plane == 1 && (c % cpuPack == 0)) {
        if (cpuBytes == 2) {
            std::memcpy(dst, src, static_cast<size_t>(c) * sizeof(uint16_t));
        } else {
            CANNExecutionBackend::fp32ToFp16(reinterpret_cast<const float*>(src), dst, static_cast<size_t>(c));
        }
        return;
    }

    const int cBlocks = UP_DIV(c, cpuPack);
    if (cpuBytes == 2) {
        const auto* src16 = reinterpret_cast<const uint16_t*>(src);
        for (int cb = 0; cb < cBlocks; ++cb) {
            const int ciBase = cb * cpuPack;
            const int valid = std::min(cpuPack, c - ciBase);
            const uint16_t* blockPtr = src16 + static_cast<size_t>(cb) * plane * cpuPack;
            for (int p = 0; p < plane; ++p) {
                std::memcpy(dst + static_cast<size_t>(p) * c + ciBase, blockPtr + static_cast<size_t>(p) * cpuPack,
                            static_cast<size_t>(valid) * sizeof(uint16_t));
            }
        }
    } else {
        const auto* src32 = reinterpret_cast<const float*>(src);
        for (int cb = 0; cb < cBlocks; ++cb) {
            const int ciBase = cb * cpuPack;
            const int valid = std::min(cpuPack, c - ciBase);
            const float* blockPtr = src32 + static_cast<size_t>(cb) * plane * cpuPack;
            for (int p = 0; p < plane; ++p) {
                CANNExecutionBackend::fp32ToFp16(blockPtr + static_cast<size_t>(p) * cpuPack,
                                                 dst + static_cast<size_t>(p) * c + ciBase, static_cast<size_t>(valid));
            }
        }
    }
}

static void packCannContigToCpuNc4hw4(const uint16_t* src, uint8_t* dst, const Tensor* t, int cpuBytes, int cpuPack) {
    const int n = t->dimensions() > 0 ? t->length(0) : 1;
    const int c = t->dimensions() > 1 ? t->length(1) : 1;
    const int h = t->dimensions() > 2 ? t->length(2) : 1;
    const int w = t->dimensions() > 3 ? t->length(3) : 1;
    const int plane = n * h * w;
    const int cBlocks = UP_DIV(c, cpuPack);
    if (plane == 1 && (c % cpuPack == 0)) {
        if (cpuBytes == 2) {
            std::memcpy(dst, src, static_cast<size_t>(c) * sizeof(uint16_t));
        } else {
            CANNExecutionBackend::fp16ToFp32(src, reinterpret_cast<float*>(dst), static_cast<size_t>(c));
        }
        return;
    }

    if (cpuBytes == 2) {
        auto* dst16 = reinterpret_cast<uint16_t*>(dst);
        const size_t total = static_cast<size_t>(cBlocks) * plane * cpuPack;
        if (c % cpuPack != 0) {
            std::memset(dst16, 0, total * sizeof(uint16_t));
        }
        for (int cb = 0; cb < cBlocks; ++cb) {
            const int ciBase = cb * cpuPack;
            const int valid = std::min(cpuPack, c - ciBase);
            uint16_t* blockPtr = dst16 + static_cast<size_t>(cb) * plane * cpuPack;
            for (int p = 0; p < plane; ++p) {
                std::memcpy(blockPtr + static_cast<size_t>(p) * cpuPack, src + static_cast<size_t>(p) * c + ciBase,
                            static_cast<size_t>(valid) * sizeof(uint16_t));
            }
        }
    } else {
        auto* dst32 = reinterpret_cast<float*>(dst);
        const size_t total = static_cast<size_t>(cBlocks) * plane * cpuPack;
        if (c % cpuPack != 0) {
            std::memset(dst32, 0, total * sizeof(float));
        }
        for (int cb = 0; cb < cBlocks; ++cb) {
            const int ciBase = cb * cpuPack;
            const int valid = std::min(cpuPack, c - ciBase);
            float* blockPtr = dst32 + static_cast<size_t>(cb) * plane * cpuPack;
            for (int p = 0; p < plane; ++p) {
                CANNExecutionBackend::fp16ToFp32(src + static_cast<size_t>(p) * c + ciBase,
                                                 blockPtr + static_cast<size_t>(p) * cpuPack,
                                                 static_cast<size_t>(valid));
            }
        }
    }
}

static void convertNchwCpuToCannContig(const uint8_t* src, uint16_t* dst, const Tensor* t, int cpuBytes) {
    const int n = t->dimensions() > 0 ? t->length(0) : 1;
    const int c = t->dimensions() > 1 ? t->length(1) : 1;
    const int h = t->dimensions() > 2 ? t->length(2) : 1;
    const int w = t->dimensions() > 3 ? t->length(3) : 1;
    const int hw = h * w;
    if (hw == 1 || c == 1) {
        const size_t elems = static_cast<size_t>(n) * c * hw;
        if (cpuBytes == 2) {
            std::memcpy(dst, src, elems * sizeof(uint16_t));
        } else {
            CANNExecutionBackend::fp32ToFp16(reinterpret_cast<const float*>(src), dst, elems);
        }
        return;
    }
    for (int ni = 0; ni < n; ++ni) {
        for (int p = 0; p < hw; ++p) {
            uint16_t* outRow = dst + (static_cast<size_t>(ni) * hw + p) * c;
            if (cpuBytes == 2) {
                const auto* s16 = reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(ni) * c * hw;
                for (int ci = 0; ci < c; ++ci) {
                    outRow[ci] = s16[static_cast<size_t>(ci) * hw + p];
                }
            } else {
                const auto* s32 = reinterpret_cast<const float*>(src) + static_cast<size_t>(ni) * c * hw;
                for (int ci = 0; ci < c; ++ci) {
                    outRow[ci] = CANNExecutionBackend::floatToHalfScalar(s32[static_cast<size_t>(ci) * hw + p]);
                }
            }
        }
    }
}

static void convertCannContigToNchwCpu(const uint16_t* src, uint8_t* dst, const Tensor* t, int cpuBytes) {
    const int n = t->dimensions() > 0 ? t->length(0) : 1;
    const int c = t->dimensions() > 1 ? t->length(1) : 1;
    const int h = t->dimensions() > 2 ? t->length(2) : 1;
    const int w = t->dimensions() > 3 ? t->length(3) : 1;
    const int hw = h * w;
    if (hw == 1 || c == 1) {
        const size_t elems = static_cast<size_t>(n) * c * hw;
        if (cpuBytes == 2) {
            std::memcpy(dst, src, elems * sizeof(uint16_t));
        } else {
            CANNExecutionBackend::fp16ToFp32(src, reinterpret_cast<float*>(dst), elems);
        }
        return;
    }
    for (int ni = 0; ni < n; ++ni) {
        for (int p = 0; p < hw; ++p) {
            const uint16_t* inRow = src + (static_cast<size_t>(ni) * hw + p) * c;
            if (cpuBytes == 2) {
                auto* d16 = reinterpret_cast<uint16_t*>(dst) + static_cast<size_t>(ni) * c * hw;
                for (int ci = 0; ci < c; ++ci) {
                    d16[static_cast<size_t>(ci) * hw + p] = inRow[ci];
                }
            } else {
                auto* d32 = reinterpret_cast<float*>(dst) + static_cast<size_t>(ni) * c * hw;
                for (int ci = 0; ci < c; ++ci) {
                    d32[static_cast<size_t>(ci) * hw + p] = CANNExecutionBackend::halfToFloatScalar(inRow[ci]);
                }
            }
        }
    }
}

static void unpackCpuNc4hw4ToCannNchw(const uint8_t* src, uint16_t* dst, const Tensor* t, int cpuBytes, int cpuPack) {
    const int n = t->dimensions() > 0 ? t->length(0) : 1;
    const int c = t->dimensions() > 1 ? t->length(1) : 1;
    const int h = t->dimensions() > 2 ? t->length(2) : 1;
    const int w = t->dimensions() > 3 ? t->length(3) : 1;
    const int hw = h * w;
    if (hw == 1 || c == 1) {
        unpackCpuNc4hw4ToCannContig(src, dst, t, cpuBytes, cpuPack);
        return;
    }
    const int cBlocks = UP_DIV(c, cpuPack);
    for (int ni = 0; ni < n; ++ni) {
        for (int cb = 0; cb < cBlocks; ++cb) {
            const int ciBase = cb * cpuPack;
            const int valid = std::min(cpuPack, c - ciBase);
            for (int p = 0; p < hw; ++p) {
                const size_t srcIdx = ((static_cast<size_t>(cb) * static_cast<size_t>(n) + static_cast<size_t>(ni)) *
                                           static_cast<size_t>(hw) +
                                       static_cast<size_t>(p)) *
                                      static_cast<size_t>(cpuPack);
                for (int k = 0; k < valid; ++k) {
                    const size_t dstIdx =
                        (static_cast<size_t>(ni) * static_cast<size_t>(c) + static_cast<size_t>(ciBase + k)) *
                            static_cast<size_t>(hw) +
                        static_cast<size_t>(p);
                    if (cpuBytes == 2) {
                        dst[dstIdx] = reinterpret_cast<const uint16_t*>(src)[srcIdx + static_cast<size_t>(k)];
                    } else {
                        dst[dstIdx] = CANNExecutionBackend::floatToHalfScalar(
                            reinterpret_cast<const float*>(src)[srcIdx + static_cast<size_t>(k)]);
                    }
                }
            }
        }
    }
}

static void packCannNchwToCpuNc4hw4(const uint16_t* src, uint8_t* dst, const Tensor* t, int cpuBytes, int cpuPack) {
    const int n = t->dimensions() > 0 ? t->length(0) : 1;
    const int c = t->dimensions() > 1 ? t->length(1) : 1;
    const int h = t->dimensions() > 2 ? t->length(2) : 1;
    const int w = t->dimensions() > 3 ? t->length(3) : 1;
    const int hw = h * w;
    if (hw == 1 || c == 1) {
        packCannContigToCpuNc4hw4(src, dst, t, cpuBytes, cpuPack);
        return;
    }
    const int cBlocks = UP_DIV(c, cpuPack);
    const size_t total =
        static_cast<size_t>(cBlocks) * static_cast<size_t>(n) * static_cast<size_t>(hw) * static_cast<size_t>(cpuPack);
    if (c % cpuPack != 0) {
        std::memset(dst, 0, total * static_cast<size_t>(cpuBytes));
    }
    for (int ni = 0; ni < n; ++ni) {
        for (int cb = 0; cb < cBlocks; ++cb) {
            const int ciBase = cb * cpuPack;
            const int valid = std::min(cpuPack, c - ciBase);
            for (int p = 0; p < hw; ++p) {
                const size_t dstIdx = ((static_cast<size_t>(cb) * static_cast<size_t>(n) + static_cast<size_t>(ni)) *
                                           static_cast<size_t>(hw) +
                                       static_cast<size_t>(p)) *
                                      static_cast<size_t>(cpuPack);
                for (int k = 0; k < valid; ++k) {
                    const size_t srcIdx =
                        (static_cast<size_t>(ni) * static_cast<size_t>(c) + static_cast<size_t>(ciBase + k)) *
                            static_cast<size_t>(hw) +
                        static_cast<size_t>(p);
                    if (cpuBytes == 2) {
                        reinterpret_cast<uint16_t*>(dst)[dstIdx + static_cast<size_t>(k)] = src[srcIdx];
                    } else {
                        reinterpret_cast<float*>(dst)[dstIdx + static_cast<size_t>(k)] =
                            CANNExecutionBackend::halfToFloatScalar(src[srcIdx]);
                    }
                }
            }
        }
    }
}

static void convertNhwcCpuToCannNchw(const uint8_t* src, uint16_t* dst, int n, int c, int hw, int cpuBytes) {
    if (hw == 1 || c == 1) {
        const size_t elems = static_cast<size_t>(n) * static_cast<size_t>(c) * static_cast<size_t>(hw);
        if (cpuBytes == 2) {
            std::memcpy(dst, src, elems * sizeof(uint16_t));
        } else {
            CANNExecutionBackend::fp32ToFp16(reinterpret_cast<const float*>(src), dst, elems);
        }
        return;
    }
    for (int ni = 0; ni < n; ++ni) {
        for (int p = 0; p < hw; ++p) {
            const size_t rowBase =
                (static_cast<size_t>(ni) * static_cast<size_t>(hw) + static_cast<size_t>(p)) * static_cast<size_t>(c);
            uint16_t* dPlane = dst + static_cast<size_t>(ni) * static_cast<size_t>(c) * static_cast<size_t>(hw);
            if (cpuBytes == 2) {
                const auto* inRow = reinterpret_cast<const uint16_t*>(src) + rowBase;
                for (int ci = 0; ci < c; ++ci) {
                    dPlane[static_cast<size_t>(ci) * static_cast<size_t>(hw) + static_cast<size_t>(p)] = inRow[ci];
                }
            } else {
                const auto* inRow = reinterpret_cast<const float*>(src) + rowBase;
                for (int ci = 0; ci < c; ++ci) {
                    dPlane[static_cast<size_t>(ci) * static_cast<size_t>(hw) + static_cast<size_t>(p)] =
                        CANNExecutionBackend::floatToHalfScalar(inRow[ci]);
                }
            }
        }
    }
}

static void convertNchwCannToNhwcCpu(const uint16_t* src, uint8_t* dst, int n, int c, int hw, int cpuBytes) {
    if (hw == 1 || c == 1) {
        const size_t elems = static_cast<size_t>(n) * static_cast<size_t>(c) * static_cast<size_t>(hw);
        if (cpuBytes == 2) {
            std::memcpy(dst, src, elems * sizeof(uint16_t));
        } else {
            CANNExecutionBackend::fp16ToFp32(src, reinterpret_cast<float*>(dst), elems);
        }
        return;
    }
    for (int ni = 0; ni < n; ++ni) {
        const uint16_t* sPlane = src + static_cast<size_t>(ni) * static_cast<size_t>(c) * static_cast<size_t>(hw);
        for (int p = 0; p < hw; ++p) {
            const size_t rowBase =
                (static_cast<size_t>(ni) * static_cast<size_t>(hw) + static_cast<size_t>(p)) * static_cast<size_t>(c);
            if (cpuBytes == 2) {
                auto* outRow = reinterpret_cast<uint16_t*>(dst) + rowBase;
                for (int ci = 0; ci < c; ++ci) {
                    outRow[ci] = sPlane[static_cast<size_t>(ci) * static_cast<size_t>(hw) + static_cast<size_t>(p)];
                }
            } else {
                auto* outRow = reinterpret_cast<float*>(dst) + rowBase;
                for (int ci = 0; ci < c; ++ci) {
                    outRow[ci] = CANNExecutionBackend::halfToFloatScalar(
                        sPlane[static_cast<size_t>(ci) * static_cast<size_t>(hw) + static_cast<size_t>(p)]);
                }
            }
        }
    }
}

static void extractNchwDims(const Tensor* t, MNN_DATA_FORMAT fmt, int& n, int& c, int& hw) {
    n = t->dimensions() > 0 ? t->length(0) : 1;
    if (fmt == MNN_DATA_FORMAT_NHWC && t->dimensions() >= 3) {
        c = t->length(t->dimensions() - 1);
        hw = 1;
        for (int i = 1; i + 1 < t->dimensions(); ++i) {
            hw *= t->length(i);
        }
    } else {
        c = t->dimensions() > 1 ? t->length(1) : 1;
        hw = 1;
        for (int i = 2; i < t->dimensions(); ++i) {
            hw *= t->length(i);
        }
    }
}

static double readScalarAsDouble(const uint8_t* ptr, halide_type_t type, size_t elemBytes, size_t idx) {
    const uint8_t* p = ptr + idx * elemBytes;
    if (type.code == halide_type_float) {
        if (elemBytes == 2) {
            uint16_t h = 0;
            std::memcpy(&h, p, sizeof(h));
            return static_cast<double>(CANNExecutionBackend::halfToFloatScalar(h));
        }
        float f = 0.0f;
        std::memcpy(&f, p, sizeof(f));
        return static_cast<double>(f);
    }
    if (type.code == halide_type_int) {
        if (elemBytes == 1) {
            return static_cast<double>(*reinterpret_cast<const int8_t*>(p));
        }
        if (elemBytes == 2) {
            int16_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return static_cast<double>(v);
        }
        if (elemBytes == 8) {
            int64_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return static_cast<double>(v);
        }
        int32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<double>(v);
    }
    if (type.code == halide_type_uint) {
        if (elemBytes == 1) {
            return static_cast<double>(*p);
        }
        if (elemBytes == 2) {
            uint16_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return static_cast<double>(v);
        }
        if (elemBytes == 8) {
            uint64_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return static_cast<double>(v);
        }
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<double>(v);
    }
    return 0.0;
}

static void writeScalarFromDouble(uint8_t* ptr, halide_type_t type, size_t elemBytes, size_t idx, double val) {
    uint8_t* p = ptr + idx * elemBytes;
    if (type.code == halide_type_float) {
        if (elemBytes == 2) {
            const uint16_t h = CANNExecutionBackend::floatToHalfScalar(static_cast<float>(val));
            std::memcpy(p, &h, sizeof(h));
        } else {
            const float f = static_cast<float>(val);
            std::memcpy(p, &f, sizeof(f));
        }
        return;
    }
    if (type.code == halide_type_int) {
        if (elemBytes == 1) {
            *reinterpret_cast<int8_t*>(p) = static_cast<int8_t>(val);
        } else if (elemBytes == 2) {
            const int16_t v = static_cast<int16_t>(val);
            std::memcpy(p, &v, sizeof(v));
        } else if (elemBytes == 8) {
            const int64_t v = static_cast<int64_t>(val);
            std::memcpy(p, &v, sizeof(v));
        } else {
            const int32_t v = static_cast<int32_t>(val);
            std::memcpy(p, &v, sizeof(v));
        }
        return;
    }
    if (type.code == halide_type_uint) {
        if (elemBytes == 1) {
            *p = static_cast<uint8_t>(val);
        } else if (elemBytes == 2) {
            const uint16_t v = static_cast<uint16_t>(val);
            std::memcpy(p, &v, sizeof(v));
        } else if (elemBytes == 8) {
            const uint64_t v = static_cast<uint64_t>(val);
            std::memcpy(p, &v, sizeof(v));
        } else {
            const uint32_t v = static_cast<uint32_t>(val);
            std::memcpy(p, &v, sizeof(v));
        }
    }
}

static bool isCannContigFlat(const Tensor* t) {
    if (!t)
        return false;
    auto* des = TensorUtils::getDescribe(t);
    if (!des)
        return false;
    if (des->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        if (t->dimensions() == 4) {
            return t->length(3) == 1;
        }
        return t->dimensions() <= 2;
    }
    return des->dimensionFormat == MNN_DATA_FORMAT_NCHW || des->dimensionFormat == MNN_DATA_FORMAT_NHWC;
}

class CANNIdentityRaster : public Execution {
public:
    explicit CANNIdentityRaster(Backend* bn) : Execution(bn) {}
    virtual ~CANNIdentityRaster() = default;
    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        (void)inputs;
        (void)outputs;
        return NO_ERROR;
    }
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        if (inputs.empty() || outputs.empty())
            return NO_ERROR;
        if (CANNExecutionBackend::getBank(inputs[0]) == CANNExecutionBackend::getBank(outputs[0]) &&
            CANNExecutionBackend::getOffset(inputs[0]) == CANNExecutionBackend::getOffset(outputs[0])) {
            return NO_ERROR;
        }
        backend()->onCopyBuffer(inputs[0], outputs[0]);
        return NO_ERROR;
    }
};

} // namespace

// -----------------------------------------------------------------------------
// FP32 <-> FP16 utilities
// -----------------------------------------------------------------------------

uint16_t CANNExecutionBackend::floatToHalfScalar(float value) {
    if (value > 65504.0f)
        value = 65504.0f;
    else if (value < -65504.0f)
        value = -65504.0f;
#if defined(__aarch64__)
    __fp16 h = static_cast<__fp16>(value);
    uint16_t out = 0;
    std::memcpy(&out, &h, sizeof(out));
    return out;
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const uint32_t exp = (bits >> 23) & 0xffU;
    uint32_t mant = bits & 0x7fffffU;
    if (exp == 0xffU) {
        return static_cast<uint16_t>(sign | (mant == 0 ? 0x7c00U : 0x7e00U));
    }
    int32_t halfExp = static_cast<int32_t>(exp) - 127 + 15;
    if (halfExp >= 0x1f)
        return static_cast<uint16_t>(sign | 0x7c00U);
    if (halfExp <= 0) {
        if (halfExp < -10)
            return static_cast<uint16_t>(sign);
        mant |= 0x800000U;
        const int shift = 14 - halfExp;
        uint32_t hm = mant >> shift;
        const uint32_t rb = (mant >> (shift - 1)) & 1U;
        const uint32_t sm = (1U << (shift - 1)) - 1U;
        if (rb && ((mant & sm) || (hm & 1U)))
            ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t hm = mant >> 13;
    const uint32_t r = mant & 0x1fffU;
    if (r > 0x1000U || (r == 0x1000U && (hm & 1U))) {
        ++hm;
        if (hm == 0x400U) {
            hm = 0;
            ++halfExp;
            if (halfExp >= 0x1f)
                return static_cast<uint16_t>(sign | 0x7c00U);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(halfExp) << 10) | hm);
#endif
}

float CANNExecutionBackend::halfToFloatScalar(uint16_t h) {
#if defined(__aarch64__)
    __fp16 hv = 0;
    std::memcpy(&hv, &h, sizeof(hv));
    return static_cast<float>(hv);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1fU;
    uint32_t mant = h & 0x03ffU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03ffU;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 0x1fU) {
        bits = sign | 0x7f800000U | (mant << 13);
    } else {
        bits = sign | ((exp - 15U + 127U) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

void CANNExecutionBackend::fp32ToFp16(const float* src, uint16_t* dst, size_t count) {
    size_t i = 0;
#if defined(__aarch64__)
    const float32x4_t vMin = vdupq_n_f32(-65504.0f);
    const float32x4_t vMax = vdupq_n_f32(65504.0f);
    for (; i + 8 <= count; i += 8) {
        float32x4_t a = vmaxq_f32(vMin, vminq_f32(vMax, vld1q_f32(src + i)));
        float32x4_t b = vmaxq_f32(vMin, vminq_f32(vMax, vld1q_f32(src + i + 4)));
        uint16x4_t lo = vreinterpret_u16_f16(vcvt_f16_f32(a));
        uint16x4_t hi = vreinterpret_u16_f16(vcvt_f16_f32(b));
        vst1q_u16(dst + i, vcombine_u16(lo, hi));
    }
    for (; i + 4 <= count; i += 4) {
        float32x4_t a = vmaxq_f32(vMin, vminq_f32(vMax, vld1q_f32(src + i)));
        vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(a)));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = floatToHalfScalar(src[i]);
    }
}

void CANNExecutionBackend::fp16ToFp32(const uint16_t* src, float* dst, size_t count) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 32 <= count; i += 32) {
        __builtin_prefetch(src + i + 128, 0, 0);
        uint16x8_t v0 = vld1q_u16(src + i);
        uint16x8_t v1 = vld1q_u16(src + i + 8);
        uint16x8_t v2 = vld1q_u16(src + i + 16);
        uint16x8_t v3 = vld1q_u16(src + i + 24);
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v0))));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(v0))));
        vst1q_f32(dst + i + 8, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v1))));
        vst1q_f32(dst + i + 12, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(v1))));
        vst1q_f32(dst + i + 16, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v2))));
        vst1q_f32(dst + i + 20, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(v2))));
        vst1q_f32(dst + i + 24, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v3))));
        vst1q_f32(dst + i + 28, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(v3))));
    }
    for (; i + 8 <= count; i += 8) {
        uint16x8_t v = vld1q_u16(src + i);
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v))));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(v))));
    }
    for (; i + 4 <= count; i += 4) {
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = halfToFloatScalar(src[i]);
    }
}

// -----------------------------------------------------------------------------
// CANNExecutionBackend
// -----------------------------------------------------------------------------

CANNExecutionBackend::CANNExecutionBackend(const CANNRuntime* runtime, const BackendConfig* config)
    : Backend(MNN_FORWARD_CANN), mRuntime(runtime) {
    (void)config;
    if (mRuntime && mRuntime->isValid()) {
        mDynamicAllocator.reset(new EagerBufferAllocator(mRuntime->createDynamicParentAdapter(), kVmAlignBytes));
    }
}

CANNExecutionBackend::~CANNExecutionBackend() {
    if (mRuntime) {
        mRuntime->flush();
    }
    if (mDynamicAllocator) {
        mDynamicAllocator->release(true);
        mDynamicAllocator.reset();
    }
}

size_t CANNExecutionBackend::getElementBytes(const Tensor* tensor) {
    if (!tensor)
        return 2;
    if (tensor->getType().code == halide_type_float) {
        return 2; // FP16 on CANN NPU
    }
    return static_cast<size_t>(tensor->getType().bytes());
}

size_t CANNExecutionBackend::getTensorBytes(const Tensor* tensor) {
    if (!tensor)
        return 0;
    const size_t elems = static_cast<size_t>(tensor->elementSize());
    return elems * getElementBytes(tensor);
}

void CANNExecutionBackend::getCpuTensorBytesAndPack(const Tensor* cpuTensor, const Backend* cpuBn, int& outBytes,
                                                    int& outPack) {
    outBytes = (cpuTensor != nullptr && cpuTensor->getType().bytes() > 0) ? cpuTensor->getType().bytes() : 4;
    outPack = 4;
    if (cpuBn != nullptr && (cpuBn->type() == MNN_FORWARD_CPU || cpuBn->type() == MNN_FORWARD_CPU_EXTENSION)) {
        const auto* cb = static_cast<const CPUBackend*>(cpuBn);
        if (cb->functions() != nullptr) {
            outPack = cb->functions()->pack;
            if (cpuTensor != nullptr && cpuTensor->getType().code == halide_type_float &&
                cpuTensor->getType().bits == 32) {
                outBytes = cb->functions()->bytes;
            }
        }
    }
}

const CANNIonBank* CANNExecutionBackend::getBank(const Tensor* tensor) {
    if (!tensor || tensor->buffer().device == 0) {
        return nullptr;
    }
    const auto* originDes = TensorUtils::getDescribeOrigin(tensor);
    const auto* bn = originDes ? originDes->getBackend() : nullptr;
    if (bn != nullptr && bn->type() != MNN_FORWARD_CANN) {
        return nullptr;
    }
    return reinterpret_cast<const CANNIonBank*>(static_cast<uintptr_t>(tensor->buffer().device));
}

int CANNExecutionBackend::getBankId(const Tensor* tensor) {
    const CANNIonBank* bank = getBank(tensor);
    return bank ? bank->bankId : -1;
}

uint32_t CANNExecutionBackend::getOffset(const Tensor* tensor) {
    if (!tensor)
        return 0;
    return static_cast<uint32_t>(TensorUtils::getDescribeOrigin(tensor)->offset);
}

uint8_t* CANNExecutionBackend::getHostPtr(const Tensor* tensor) {
    const CANNIonBank* bank = getBank(tensor);
    if (!bank || !bank->hostPtr) {
        return nullptr;
    }
    return bank->hostPtr + TensorUtils::getDescribeOrigin(tensor)->offset;
}

Execution* CANNExecutionBackend::onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                          const MNN::Op* op) {
    if (!mRuntime || !mRuntime->isValid() || !op || mTailFallbackToCpu) {
        return nullptr;
    }
    const uint64_t capBefore = mRuntime->staticIonCapHitCount();
    auto checkCap = [&](Execution* exe) -> Execution* {
        if (!exe && mRuntime->staticIonCapHitCount() != capBefore) {
            mTailFallbackToCpu = true;
        }
        return exe;
    };
    switch (op->type()) {
        case OpType_LayerNorm:
        case OpType_GatedRMSNorm:
            return checkCap(CANNLayerNorm::create(this, op, inputs, outputs));
        case OpType_Convolution:
            return checkCap(CANNConvolution::create(this, op, inputs, outputs));
        case OpType_RoPE:
            return CANNRoPE::create(this, op, inputs, outputs);
        case OpType_Attention:
            return CANNAttention::create(this, op, inputs, outputs);
        case OpType_LinearAttention:
            return CANNLinearAttention::create(this, op, inputs, outputs);
        case OpType_BinaryOp:
            return CANNBinary::create(this, op, inputs, outputs);
        case OpType_UnaryOp:
            return CANNUnary::create(this, op, inputs, outputs);
        case OpType_TopKV2:
            return CANNTopKV2::create(this, op, inputs, outputs);
        case OpType_IndexedLinear:
            return checkCap(CANNIndexedLinear::create(this, op, inputs, outputs));
        case OpType_FusedLinear: {
            Execution* fused = CANNIndexedLinear::create(this, op, inputs, outputs);
            if (fused) {
                return fused;
            }
            if (mRuntime->staticIonCapHitCount() != capBefore) {
                mTailFallbackToCpu = true;
                return nullptr;
            }
            return checkCap(CANNFusedProj::create(this, op, inputs, outputs));
        }
        case OpType_Raster:
            if (inputs.size() == 1 && outputs.size() == 1 && TensorUtils::isFullBufferView(inputs[0], outputs[0]) &&
                onCanShareBuffer(inputs[0], outputs[0])) {
                // Keep NPU-facing Rasters (NC4HW4 format bridges, >=256-elem multi-head NCHW/NHWC views, & MoE TopK
                // int32 [S,1,K]->[S,K] view) zero-copy on CANN; leave small <=128-elem CPU rotary/shape Rasters on CPU.
                const auto inFmt = TensorUtils::getDescribe(inputs[0])->dimensionFormat;
                const auto outFmt = TensorUtils::getDescribe(outputs[0])->dimensionFormat;
                const bool hasNc4hw4 = (inFmt == MNN_DATA_FORMAT_NC4HW4 || outFmt == MNN_DATA_FORMAT_NC4HW4);
                const bool isMultiHeadView =
                    (inputs[0]->getType().code == halide_type_float && inputs[0]->elementSize() >= 256);
                const bool isTopKIdsReshape =
                    (inputs[0]->getType().code == halide_type_int && inputs[0]->dimensions() == 3 &&
                     outputs[0]->dimensions() == 2 && (inputs[0]->length(0) == 1 || inputs[0]->length(1) == 1) &&
                     outputs[0]->length(1) >= 2 && outputs[0]->length(1) <= 16);
                if (hasNc4hw4 || isMultiHeadView || isTopKIdsReshape) {
                    return new CANNIdentityRaster(this);
                }
            }
            return nullptr;
        default:
            return nullptr;
    }
}

void CANNExecutionBackend::onResizeBegin() {
    if (mRuntime) {
        if (mRuntime->pCurrentStatus != NO_EXECUTION) {
            mRuntime->pExecutionStatus = NO_ERROR;
        }
        mRuntime->armResetStatusOnNextExecute(true);
        ErrorCode rc = mRuntime->flush();
        if (rc != NO_ERROR) {
            mRuntime->pExecutionStatus = rc;
            mRuntime->armResetStatusOnNextExecute(false);
        }
        mRuntime->resetPagedDecodeSession();
    }
}

ErrorCode CANNExecutionBackend::onResizeEnd() {
    if (mRuntime) {
        if (mRuntime->pExecutionStatus != NO_ERROR) {
            mRuntime->armResetStatusOnNextExecute(false);
            return static_cast<ErrorCode>(mRuntime->pExecutionStatus);
        }
        mRuntime->notifyResizeReady();
    }
    return NO_ERROR;
}

void CANNExecutionBackend::onExecuteBegin() const {
    if (!mRuntime) {
        return;
    }
    if (mRuntime->consumeResetStatusOnExecute()) {
        if (mRuntime->pCurrentStatus != NO_EXECUTION) {
            mRuntime->pExecutionStatus = NO_ERROR;
        }
    } else if (mRuntime->pExecutionStatus != NO_ERROR) {
        mRuntime->armResetStatusOnNextExecute(true);
    }
}

void CANNExecutionBackend::onExecuteEnd() const {
    if (mRuntime) {
        ErrorCode rc = mRuntime->flush();
        if (rc != NO_ERROR) {
            mRuntime->pExecutionStatus = rc;
        }
        mRuntime->armResetStatusOnNextExecute(true);
        mRuntime->onSessionExecuteEnd();
    }
}

Backend::MemObj* CANNExecutionBackend::onAcquire(const Tensor* tensor, StorageType storageType) {
    if (!mRuntime || !mRuntime->isValid() || !tensor) {
        return nullptr;
    }
    size_t bytes = getTensorBytes(tensor);
    if (bytes == 0) {
        bytes = kVmAlignBytes;
    }

    if ((storageType == DYNAMIC || storageType == DYNAMIC_SEPERATE) && mDynamicAllocator) {
        const bool separate = (storageType == DYNAMIC_SEPERATE);
        MemChunk chunk = mDynamicAllocator->alloc(bytes, separate, kVmAlignBytes);
        if (cannChunkInvalid(chunk)) {
            MNN_ERROR("[MNN_CANN_VM] Dynamic BufferAllocator OOM requesting %zu B\n", bytes);
            return nullptr;
        }
        auto* bank = static_cast<CANNIonBank*>(cannChunkBase(chunk));
        const_cast<Tensor*>(tensor)->buffer().device = reinterpret_cast<uint64_t>(bank);
        TensorUtils::getDescribeOrigin(tensor)->offset = static_cast<size_t>(cannChunkOffset(chunk));
        return new CANNDynMemObj(mDynamicAllocator.get(), mRuntime, chunk);
    }

    // Keep persistent STATIC Tensor* allocations inside the physical zero-copy KV ION pool
    // so read-only virtual paged host banks are exclusively used by immutable weight slices.
    CANNMemSlice slice = mRuntime->allocKv(bytes, kVmAlignBytes);
    if (!slice.valid()) {
        MNN_ERROR("[MNN_CANN_VM] Static BufferAllocator OOM requesting %zu B (storageType=%d)\n", bytes,
                  static_cast<int>(storageType));
        return nullptr;
    }
    auto* bank = static_cast<CANNIonBank*>(cannChunkBase(slice.chunk));
    const_cast<Tensor*>(tensor)->buffer().device = reinterpret_cast<uint64_t>(bank);
    TensorUtils::getDescribeOrigin(tensor)->offset = static_cast<size_t>(slice.offset);
    return new CANNStaticMemObj(mRuntime, slice);
}

bool CANNExecutionBackend::onClearBuffer() {
    if (mRuntime) {
        mRuntime->flush();
        mRuntime->resetPagedDecodeSession();
    }
    if (mDynamicAllocator) {
        mDynamicAllocator->release(false);
    }
    return true;
}

int CANNExecutionBackend::onSync(Tensor::MapType mtype, bool toCpu, const Tensor* dstTensor) {
    (void)dstTensor;
    if (!mRuntime) {
        return NO_EXECUTION;
    }
    if (toCpu || mtype == Tensor::MAP_TENSOR_READ || mtype == Tensor::MAP_TENSOR_WRITE) {
        ErrorCode rc = mRuntime->flush();
        if (rc != NO_ERROR) {
            mRuntime->pExecutionStatus = rc;
        }
    }
    if (mRuntime->pExecutionStatus != NO_ERROR || mRuntime->pCurrentStatus != NO_ERROR) {
        return NO_EXECUTION;
    }
    return 0;
}

bool CANNExecutionBackend::onCanShareBuffer(const Tensor* src, const Tensor* dst) const {
    if (!src || !dst) {
        return false;
    }
    if (src->getType().code != dst->getType().code || getElementBytes(src) != getElementBytes(dst)) {
        return false;
    }
    if (!TensorUtils::isFullBufferView(src, dst)) {
        return false;
    }
    if (!isCannContigFlat(src) || !isCannContigFlat(dst)) {
        return false;
    }
    auto* sDes = TensorUtils::getDescribe(src);
    auto* dDes = TensorUtils::getDescribe(dst);
    if (!sDes || !dDes) {
        return false;
    }
    const bool sC4 = (sDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4);
    const bool dC4 = (dDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4);
    if (sC4 && dC4) {
        if (isNc4LogicalOrderIdentical(src) && isNc4LogicalOrderIdentical(dst)) {
            return true;
        }
        if (src->dimensions() != dst->dimensions()) {
            return false;
        }
        for (int i = 0; i < src->dimensions(); ++i) {
            if (src->length(i) != dst->length(i)) {
                return false;
            }
        }
        return true;
    }
    if (sC4 != dC4) {
        // isFullBufferView checks logical NCHW/NHWC stride identity. On CANN, NC4HW4 [N,C,H,W] is stored in
        // channel-last [N*H*W, C] order, whose element order matches logical NCHW iff H*W <= 1 or C <= 1
        // (e.g. c4fuse [S,C,1,1] / [S*Hv,Dv,1,1] and S==1 [1,C,1,1]), never [1,C,S,1] (even square S==C).
        const Tensor* c4T = sC4 ? src : dst;
        return isNc4LogicalOrderIdentical(c4T);
    }
    if (sDes->dimensionFormat != dDes->dimensionFormat) {
        // NCHW ([N, C, H*W]) vs NHWC ([N, H*W, C]) have identical physical order on CANN iff C <= 1 or H*W <= 1.
        int sn = 1, sc = 1, shw = 1;
        int dn = 1, dc = 1, dhw = 1;
        extractNchwDims(src, sDes->dimensionFormat, sn, sc, shw);
        extractNchwDims(dst, dDes->dimensionFormat, dn, dc, dhw);
        return (sc <= 1 || shw <= 1) && (dc <= 1 || dhw <= 1);
    }
    return true;
}

ErrorCode CANNExecutionBackend::pushCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                        const int* bankIds, int numBanks, const int32_t cmd[16],
                                        uint32_t vmKind) const {
    if (!mRuntime) {
        return NOT_SUPPORT;
    }
    CANNRuntime::PendingRange stackRanges[16];
    std::vector<CANNRuntime::PendingRange> heapRanges;
    const size_t cap = inputs.size() + outputs.size();
    CANNRuntime::PendingRange* outRanges = stackRanges;
    if (cap > 16) {
        heapRanges.resize(cap);
        outRanges = heapRanges.data();
    }
    int numRanges = 0;
    auto collect = [&](const Tensor* t, bool isWrite) {
        if (!t) {
            return;
        }
        const int bid = getBankId(t);
        if (bid >= 0) {
            const uint32_t off = getOffset(t);
            const uint32_t sz = static_cast<uint32_t>(std::max<size_t>(getTensorBytes(t), kVmAlignBytes));
            outRanges[numRanges++] = {bid, off, off + sz, isWrite};
        }
    };
    for (const Tensor* t : inputs) {
        collect(t, false);
    }
    for (const Tensor* t : outputs) {
        collect(t, true);
    }
    return mRuntime->pushCmd(bankIds, numBanks, cmd, vmKind, outRanges, numRanges);
}

void CANNExecutionBackend::onCopyBuffer(const Tensor* srcTensor, const Tensor* dstTensor) const {
    if (!srcTensor || !dstTensor || !mRuntime) {
        return;
    }
    auto srcBn = TensorUtils::getDescribeOrigin(srcTensor)->getBackend();
    auto dstBn = TensorUtils::getDescribeOrigin(dstTensor)->getBackend();
    const bool srcOnCann = (srcBn != nullptr && srcBn->type() == MNN_FORWARD_CANN);
    const bool dstOnCann = (dstBn != nullptr && dstBn->type() == MNN_FORWARD_CANN);

    // Flush pending NPU commands before any NPU-read copy, or before CPU->NPU copy ONLY if dst aliases a pending
    // tensor!
    if (mRuntime->pendingCmdCount() > 0) {
        bool needFlush = srcOnCann;
        if (!needFlush && dstOnCann) {
            const int dstBid = getBankId(dstTensor);
            const uint32_t dstOff = getOffset(dstTensor);
            const uint32_t dstBytes = static_cast<uint32_t>(std::max<size_t>(getTensorBytes(dstTensor), kVmAlignBytes));
            needFlush = mRuntime->hasPendingOverlap(dstBid, dstOff, dstBytes);
        }
        if (needFlush) {
            ErrorCode rc = mRuntime->flush();
            if (rc != NO_ERROR) {
                mRuntime->pExecutionStatus = rc;
            }
        }
    }
    if (srcOnCann && (mRuntime->pExecutionStatus != NO_ERROR || mRuntime->pCurrentStatus != NO_ERROR)) {
        MNN_ERROR("[MNN_CANN_VM] Skipping host readback copy because runtime execution failed (status=%d)\n",
                  mRuntime->pExecutionStatus);
        return;
    }

    uint8_t* srcPtr = srcOnCann ? getHostPtr(srcTensor) : srcTensor->host<uint8_t>();
    uint8_t* dstPtr = dstOnCann ? getHostPtr(dstTensor) : dstTensor->host<uint8_t>();
    if (!srcPtr || !dstPtr) {
        return;
    }
    if (dstOnCann) {
        mRuntime->invalidateCpuDecodeCache();
    }

    const bool srcIsFloat = (srcTensor->getType().code == halide_type_float);
    const bool dstIsFloat = (dstTensor->getType().code == halide_type_float);
    const size_t elems =
        static_cast<size_t>(std::max<int>(0, std::min<int>(srcTensor->elementSize(), dstTensor->elementSize())));
    if (elems == 0) {
        return;
    }
    const auto srcFmt = TensorUtils::getDescribe(srcTensor)->dimensionFormat;
    const auto dstFmt = TensorUtils::getDescribe(dstTensor)->dimensionFormat;
    const bool srcNc4 = isNc4hw4Tensor(srcTensor);
    const bool dstNc4 = isNc4hw4Tensor(dstTensor);

    if (srcOnCann && dstOnCann) {
        if (srcPtr == dstPtr) {
            return;
        }
        const size_t sElemB = getElementBytes(srcTensor);
        const size_t dElemB = getElementBytes(dstTensor);
        const bool srcChanLast = (srcNc4 || srcFmt == MNN_DATA_FORMAT_NHWC);
        const bool dstChanLast = (dstNc4 || dstFmt == MNN_DATA_FORMAT_NHWC);
        if (srcIsFloat && dstIsFloat) {
            const auto* src16 = reinterpret_cast<const uint16_t*>(srcPtr);
            auto* dst16 = reinterpret_cast<uint16_t*>(dstPtr);
            if (srcChanLast == dstChanLast) {
                std::memcpy(dst16, src16, elems * sizeof(uint16_t));
            } else if (srcChanLast && !dstChanLast) {
                convertCannContigToNchwCpu(src16, dstPtr, dstTensor, /*cpuBytes=*/2);
            } else if (dstNc4) {
                convertNchwCpuToCannContig(srcPtr, dst16, dstTensor, /*cpuBytes=*/2);
            } else {
                int n = 1, c = 1, hw = 1;
                extractNchwDims(srcTensor, srcFmt, n, c, hw);
                convertNchwCannToNhwcCpu(src16, dstPtr, n, c, hw, /*cpuBytes=*/2);
            }
            return;
        }
        if (srcChanLast != dstChanLast) {
            const Tensor* nchwT = srcChanLast ? dstTensor : srcTensor;
            int n = 1, c = 1, hw = 1;
            extractNchwDims(nchwT, MNN_DATA_FORMAT_NCHW, n, c, hw);
            if (c > 1 && hw > 1 && static_cast<size_t>(n) * c * hw <= elems) {
                for (int ni = 0; ni < n; ++ni) {
                    for (int p = 0; p < hw; ++p) {
                        for (int ci = 0; ci < c; ++ci) {
                            const size_t clIdx =
                                (static_cast<size_t>(ni) * hw + p) * static_cast<size_t>(c) + static_cast<size_t>(ci);
                            const size_t nchwIdx =
                                (static_cast<size_t>(ni) * c + ci) * static_cast<size_t>(hw) + static_cast<size_t>(p);
                            const size_t sIdx = srcChanLast ? clIdx : nchwIdx;
                            const size_t dIdx = dstChanLast ? clIdx : nchwIdx;
                            const double v = readScalarAsDouble(srcPtr, srcTensor->getType(), sElemB, sIdx);
                            writeScalarFromDouble(dstPtr, dstTensor->getType(), dElemB, dIdx, v);
                        }
                    }
                }
                return;
            }
        }
        if (srcTensor->getType().code == dstTensor->getType().code && sElemB == dElemB && sElemB > 0) {
            std::memcpy(dstPtr, srcPtr, elems * sElemB);
        } else if (sElemB > 0 && dElemB > 0) {
            for (size_t i = 0; i < elems; ++i) {
                const double v = readScalarAsDouble(srcPtr, srcTensor->getType(), sElemB, i);
                writeScalarFromDouble(dstPtr, dstTensor->getType(), dElemB, i, v);
            }
        }
        return;
    }

    if (!srcIsFloat || !dstIsFloat) {
        int srcElemBytes = static_cast<int>(srcOnCann ? getElementBytes(srcTensor) : srcTensor->getType().bytes());
        int dstElemBytes = static_cast<int>(dstOnCann ? getElementBytes(dstTensor) : dstTensor->getType().bytes());
        int dummyPack = 4;
        if (!srcOnCann) {
            getCpuTensorLayout(srcTensor, srcBn, srcElemBytes, dummyPack);
        }
        if (!dstOnCann) {
            getCpuTensorLayout(dstTensor, dstBn, dstElemBytes, dummyPack);
        }
        if (srcTensor->getType().code == dstTensor->getType().code && srcElemBytes == dstElemBytes &&
            srcElemBytes > 0) {
            std::memcpy(dstPtr, srcPtr, elems * static_cast<size_t>(srcElemBytes));
            return;
        }
        if (srcElemBytes > 0 && dstElemBytes > 0) {
            for (size_t i = 0; i < elems; ++i) {
                const double v = readScalarAsDouble(srcPtr, srcTensor->getType(), static_cast<size_t>(srcElemBytes), i);
                writeScalarFromDouble(dstPtr, dstTensor->getType(), static_cast<size_t>(dstElemBytes), i, v);
            }
        }
        return;
    }

    if (!srcOnCann && dstOnCann) {
        // CPU -> CANN (FP16 in ION: NC4HW4 & NHWC are [N, H*W, C]; NCHW is [N, C, H*W])
        int cpuBytes = 4, cpuPack = 4;
        getCpuTensorLayout(srcTensor, srcBn, cpuBytes, cpuPack);
        auto* dst16 = reinterpret_cast<uint16_t*>(dstPtr);
        if (srcNc4) {
            if (dstNc4 || dstFmt == MNN_DATA_FORMAT_NHWC) {
                unpackCpuNc4hw4ToCannContig(srcPtr, dst16, srcTensor, cpuBytes, cpuPack);
            } else {
                unpackCpuNc4hw4ToCannNchw(srcPtr, dst16, srcTensor, cpuBytes, cpuPack);
            }
        } else if (dstNc4) {
            if (srcFmt == MNN_DATA_FORMAT_NHWC) {
                if (cpuBytes == 2) {
                    std::memcpy(dst16, srcPtr, elems * sizeof(uint16_t));
                } else {
                    fp32ToFp16(reinterpret_cast<const float*>(srcPtr), dst16, elems);
                }
            } else {
                convertNchwCpuToCannContig(srcPtr, dst16, dstTensor, cpuBytes);
            }
        } else if (srcFmt != dstFmt && srcTensor->dimensions() >= 3) {
            int n = 1, c = 1, hw = 1;
            extractNchwDims(srcTensor, srcFmt, n, c, hw);
            if (srcFmt == MNN_DATA_FORMAT_NCHW && dstFmt == MNN_DATA_FORMAT_NHWC) {
                convertNchwCpuToCannContig(srcPtr, dst16, srcTensor, cpuBytes);
            } else if (srcFmt == MNN_DATA_FORMAT_NHWC && dstFmt == MNN_DATA_FORMAT_NCHW) {
                convertNhwcCpuToCannNchw(srcPtr, dst16, n, c, hw, cpuBytes);
            } else if (cpuBytes == 2) {
                std::memcpy(dst16, srcPtr, elems * sizeof(uint16_t));
            } else {
                fp32ToFp16(reinterpret_cast<const float*>(srcPtr), dst16, elems);
            }
        } else {
            if (cpuBytes == 2) {
                std::memcpy(dst16, srcPtr, elems * sizeof(uint16_t));
            } else {
                fp32ToFp16(reinterpret_cast<const float*>(srcPtr), dst16, elems);
            }
        }
    } else if (srcOnCann && !dstOnCann) {
        // CANN -> CPU
        int cpuBytes = 4, cpuPack = 4;
        getCpuTensorLayout(dstTensor, dstBn, cpuBytes, cpuPack);
        const auto* src16 = reinterpret_cast<const uint16_t*>(srcPtr);
        if (dstNc4) {
            if (srcNc4 || srcFmt == MNN_DATA_FORMAT_NHWC) {
                packCannContigToCpuNc4hw4(src16, dstPtr, dstTensor, cpuBytes, cpuPack);
            } else {
                packCannNchwToCpuNc4hw4(src16, dstPtr, dstTensor, cpuBytes, cpuPack);
            }
        } else if (srcNc4) {
            if (dstFmt == MNN_DATA_FORMAT_NHWC) {
                if (cpuBytes == 2) {
                    std::memcpy(dstPtr, src16, elems * sizeof(uint16_t));
                } else {
                    fp16ToFp32(src16, reinterpret_cast<float*>(dstPtr), elems);
                }
            } else {
                convertCannContigToNchwCpu(src16, dstPtr, srcTensor, cpuBytes);
            }
        } else if (srcFmt != dstFmt && dstTensor->dimensions() >= 3) {
            int n = 1, c = 1, hw = 1;
            extractNchwDims(dstTensor, dstFmt, n, c, hw);
            if (srcFmt == MNN_DATA_FORMAT_NCHW && dstFmt == MNN_DATA_FORMAT_NHWC) {
                convertNchwCannToNhwcCpu(src16, dstPtr, n, c, hw, cpuBytes);
            } else if (srcFmt == MNN_DATA_FORMAT_NHWC && dstFmt == MNN_DATA_FORMAT_NCHW) {
                convertCannContigToNchwCpu(src16, dstPtr, dstTensor, cpuBytes);
            } else if (cpuBytes == 2) {
                std::memcpy(dstPtr, src16, elems * sizeof(uint16_t));
            } else {
                fp16ToFp32(src16, reinterpret_cast<float*>(dstPtr), elems);
            }
        } else {
            if (cpuBytes == 2) {
                std::memcpy(dstPtr, src16, elems * sizeof(uint16_t));
            } else {
                fp16ToFp32(src16, reinterpret_cast<float*>(dstPtr), elems);
            }
        }
    }
}

} // namespace CANN
} // namespace MNN
