#include "CANNBinary.hpp"

#include <cmath>
#include <cstdint>

#include "MNN_generated.h"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace CANN {

static bool isNchwLikeFormat(MNN_DATA_FORMAT fmt, int dims) {
    if (fmt == MNN_DATA_FORMAT_NCHW || fmt == MNN_DATA_FORMAT_NC4HW4) {
        return true;
    }
    return (fmt == MNN_DATA_FORMAT_NHWC && dims <= 2);
}

CANNBinary* CANNBinary::create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) {
    if (!backend || !op || op->main_type() != OpParameter_BinaryOp) {
        return nullptr;
    }
    if (inputs.size() != 2 || outputs.size() != 1 || !inputs[0] || !inputs[1] || !outputs[0]) {
        return nullptr;
    }
    if (inputs[0]->getType().code != halide_type_float || inputs[1]->getType().code != halide_type_float ||
        outputs[0]->getType().code != halide_type_float) {
        return nullptr;
    }
    const auto* param = op->main_as_BinaryOp();
    if (!param || param->activationType() != 0) {
        return nullptr;
    }

    uint32_t vmOp = 0;
    const int opType = param->opType();
    if (opType == BinaryOpOperation_ADD) {
        vmOp = kVmOpBinaryAdd;
    } else if (opType == BinaryOpOperation_MUL) {
        vmOp = kVmOpBinaryMul;
    } else if (opType == BinaryOpOperation_MUL_SILU) {
        vmOp = kVmOpBinaryMulSilu;
    } else {
        return nullptr;
    }

    // Only offload same-shape dynamic NC4HW4 Transformer hidden ops (or MUL_SILU); keep small/const/broadcast ops on
    // CPU.
    const auto* des0 = TensorUtils::getDescribe(inputs[0]);
    const auto* des1 = TensorUtils::getDescribe(inputs[1]);
    const auto* desOut = TensorUtils::getDescribe(outputs[0]);
    if (des0->usage == Tensor::InsideDescribe::CONSTANT || des1->usage == Tensor::InsideDescribe::CONSTANT) {
        return nullptr;
    }
    if (opType != BinaryOpOperation_MUL_SILU) {
        const auto fmt0 = des0->dimensionFormat;
        const auto fmt1 = des1->dimensionFormat;
        const auto fmtOut = desOut->dimensionFormat;
        const int d0 = inputs[0]->dimensions();
        const int d1 = inputs[1]->dimensions();
        const int dOut = outputs[0]->dimensions();
        const bool sameFmt = (fmt0 == fmt1 && fmt0 == fmtOut);
        const bool compatNchwNc4 =
            isNchwLikeFormat(fmt0, d0) && isNchwLikeFormat(fmt1, d1) && isNchwLikeFormat(fmtOut, dOut);
        if (!sameFmt && !compatNchwNc4) {
            return nullptr;
        }
        if (d0 > 0 && d1 > 0) {
            if (d0 != d1) {
                return nullptr;
            }
            for (int d = 0; d < d0; ++d) {
                const int l0 = inputs[0]->length(d);
                const int l1 = inputs[1]->length(d);
                if (l0 > 0 && l1 > 0 && l0 != l1) {
                    return nullptr;
                }
            }
            if (!sameFmt) {
                const int c = d0 > 1 ? inputs[0]->length(1) : 1;
                int64_t hw = 1;
                for (int d = 2; d < d0; ++d) {
                    if (inputs[0]->length(d) > 0) {
                        hw *= static_cast<int64_t>(inputs[0]->length(d));
                    }
                }
                if (c > 1 && hw > 1) {
                    return nullptr;
                }
            }
        }
        const bool anyNc4 = (fmt0 == MNN_DATA_FORMAT_NC4HW4 || fmt1 == MNN_DATA_FORMAT_NC4HW4);
        const int elems = inputs[0]->elementSize();
        const int minElems = anyNc4 ? 64 : 256;
        if (elems > 0 && (elems < minElems || (elems % 16) != 0)) {
            return nullptr;
        }
    }

    return new CANNBinary(backend, vmOp);
}

CANNBinary::CANNBinary(CANNExecutionBackend* backend, uint32_t vmOpcode) : Execution(backend), mVmOpcode(vmOpcode) {}

bool CANNBinary::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!dst)
        return true;
    *dst = new CANNBinary(static_cast<CANNExecutionBackend*>(bn), mVmOpcode);
    return true;
}

ErrorCode CANNBinary::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    const int n0 = inputs[0]->elementSize();
    const int n1 = inputs[1]->elementSize();
    const int no = outputs[0]->elementSize();
    if (n0 <= 0 || n1 <= 0 || no <= 0) {
        MNN_ERROR("[MNN_CANN_VM] Binary invalid empty size: n0=%d n1=%d no=%d\n", n0, n1, no);
        return NOT_SUPPORT;
    }
    if (outputs[0]->dimensions() > 8 || inputs[0]->dimensions() > 8 || inputs[1]->dimensions() > 8) {
        return NOT_SUPPORT;
    }
    return NO_ERROR;
}

static void buildCannPhysicalStrides(const Tensor* t, int outNd, int outStrides[8]) {
    for (int i = 0; i < 8; ++i) {
        outStrides[i] = 0;
    }
    const int d = t->dimensions();
    if (d <= 0) {
        return;
    }
    const auto fmt = TensorUtils::getDescribe(t)->dimensionFormat;
    if (fmt == MNN_DATA_FORMAT_NC4HW4 && d <= 4) {
        // CANN stores NC4HW4 [N, C, H, W] in channel-last [N, H, W, C] physical order.
        const int n = d > 0 ? t->length(0) : 1;
        const int c = d > 1 ? t->length(1) : 1;
        const int h = d > 2 ? t->length(2) : 1;
        const int w = d > 3 ? t->length(3) : 1;
        const int raw[4] = {h * w * c, 1, w * c, c};
        const int lens[4] = {n, c, h, w};
        for (int i = 0; i < d; ++i) {
            const int dstAxis = outNd - d + i;
            if (dstAxis >= 0 && dstAxis < 8) {
                outStrides[dstAxis] = (lens[i] > 1) ? raw[i] : 0;
            }
        }
        return;
    }
    int stride = 1;
    for (int i = d - 1; i >= 0; --i) {
        const int len = t->length(i);
        const int dstAxis = outNd - d + i;
        if (dstAxis >= 0 && dstAxis < 8) {
            outStrides[dstAxis] = (len > 1) ? stride : 0;
        }
        stride *= len;
    }
}

ErrorCode CANNBinary::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    const int n0 = inputs[0]->elementSize();
    const int n1 = inputs[1]->elementSize();
    const int no = outputs[0]->elementSize();

    const int d0 = inputs[0]->dimensions();
    const int d1 = inputs[1]->dimensions();
    const int dOut = outputs[0]->dimensions();
    const auto fmt0 = TensorUtils::getDescribe(inputs[0])->dimensionFormat;
    const auto fmt1 = TensorUtils::getDescribe(inputs[1])->dimensionFormat;
    const auto fmtOut = TensorUtils::getDescribe(outputs[0])->dimensionFormat;
    bool samePhysicalLayout = (n0 == n1 && n0 == no && d0 == d1 && d0 == dOut && d0 <= 8);
    if (samePhysicalLayout) {
        const bool sameFmt = (fmt0 == fmt1 && fmt0 == fmtOut);
        const bool compatNchwNc4 =
            isNchwLikeFormat(fmt0, d0) && isNchwLikeFormat(fmt1, d1) && isNchwLikeFormat(fmtOut, dOut);
        if (!sameFmt && !compatNchwNc4) {
            samePhysicalLayout = false;
        }
        for (int d = 0; samePhysicalLayout && d < d0; ++d) {
            if (inputs[0]->length(d) != inputs[1]->length(d) || inputs[0]->length(d) != outputs[0]->length(d)) {
                samePhysicalLayout = false;
            }
        }
        if (samePhysicalLayout && !sameFmt && d0 > 0) {
            int s0[8] = {}, s1[8] = {}, sOut[8] = {};
            buildCannPhysicalStrides(inputs[0], dOut, s0);
            buildCannPhysicalStrides(inputs[1], dOut, s1);
            buildCannPhysicalStrides(outputs[0], dOut, sOut);
            for (int d = 0; d < dOut; ++d) {
                if (s0[d] != s1[d] || s0[d] != sOut[d]) {
                    samePhysicalLayout = false;
                    break;
                }
            }
        }
    }
    if (samePhysicalLayout && (n0 % 16) == 0) {
        int32_t cmd[16] = {};
        cmd[0] = static_cast<int32_t>(mVmOpcode);
        cmd[1] = static_cast<int32_t>(n0);
        cmd[2] = static_cast<int32_t>(CANNExecutionBackend::getOffset(inputs[0]));
        cmd[3] = static_cast<int32_t>(CANNExecutionBackend::getOffset(inputs[1]));
        cmd[4] = static_cast<int32_t>(CANNExecutionBackend::getOffset(outputs[0]));

        const int banks[3] = {
            CANNExecutionBackend::getBankId(inputs[0]),
            CANNExecutionBackend::getBankId(inputs[1]),
            CANNExecutionBackend::getBankId(outputs[0]),
        };
        return bn->pushCmd(inputs, outputs, banks, 3, cmd);
    }

    // Safe host fallback for unexpected runtime broadcast or non-16-aligned sizes (respecting NC4HW4 [N,H,W,C] layout).
    ErrorCode rc = bn->cannRuntime()->flush();
    if (rc != NO_ERROR) {
        return rc;
    }
    const auto* p0 = reinterpret_cast<const uint16_t*>(bn->getHostPtr(inputs[0]));
    const auto* p1 = reinterpret_cast<const uint16_t*>(bn->getHostPtr(inputs[1]));
    auto* po = reinterpret_cast<uint16_t*>(bn->getHostPtr(outputs[0]));
    if (!p0 || !p1 || !po) {
        MNN_ERROR("[MNN_CANN_VM] Binary host fallback null ptr (n0=%d n1=%d no=%d)\n", n0, n1, no);
        return COMPUTE_SIZE_ERROR;
    }
    const int nd = outputs[0]->dimensions();
    if (nd == 0) {
        const float a = CANNExecutionBackend::halfToFloatScalar(p0[0]);
        const float b = CANNExecutionBackend::halfToFloatScalar(p1[0]);
        float r = 0.0f;
        if (mVmOpcode == kVmOpBinaryAdd) {
            r = a + b;
        } else if (mVmOpcode == kVmOpBinaryMul) {
            r = a * b;
        } else {
            const float sig = 1.0f / (1.0f + std::exp(-b));
            r = a * (b * sig);
        }
        po[0] = CANNExecutionBackend::floatToHalfScalar(r);
        bn->cannRuntime()->invalidateCpuDecodeCache();
        return NO_ERROR;
    }
    int outShape[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    for (int i = 0; i < nd; ++i) {
        outShape[i] = outputs[0]->length(i);
    }
    int s0[8] = {}, s1[8] = {}, sOut[8] = {};
    buildCannPhysicalStrides(inputs[0], nd, s0);
    buildCannPhysicalStrides(inputs[1], nd, s1);
    buildCannPhysicalStrides(outputs[0], nd, sOut);
    for (int idx = 0; idx < no; ++idx) {
        int rem = idx;
        int o0 = 0, o1 = 0, oo = 0;
        for (int i = nd - 1; i >= 0; --i) {
            const int coord = rem % outShape[i];
            rem /= outShape[i];
            o0 += coord * s0[i];
            o1 += coord * s1[i];
            oo += coord * sOut[i];
        }
        const float a = CANNExecutionBackend::halfToFloatScalar(p0[o0]);
        const float b = CANNExecutionBackend::halfToFloatScalar(p1[o1]);
        float r = 0.0f;
        if (mVmOpcode == kVmOpBinaryAdd) {
            r = a + b;
        } else if (mVmOpcode == kVmOpBinaryMul) {
            r = a * b;
        } else {
            const float sig = 1.0f / (1.0f + std::exp(-b));
            r = a * (b * sig);
        }
        po[oo] = CANNExecutionBackend::floatToHalfScalar(r);
    }
    bn->cannRuntime()->invalidateCpuDecodeCache();
    return NO_ERROR;
}

} // namespace CANN
} // namespace MNN
