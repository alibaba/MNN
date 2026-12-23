//
//  FusedProjExecution.cu
//  MNN
//
//  FusedLinear projections and epilogues run on a single in-order CUDA stream.
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "FusedProjExecution.hpp"
#include "Raster.cuh"
#include "core/FusedProjCommon.hpp"
#include "core/TensorUtils.hpp"
#include <cstdlib>
#ifdef MNN_LOW_MEMORY
#include "weight_only_quant/ConvFpAIntBExecution.hpp"
#endif
#include <cuda_fp16.h>
#include "HalfMath.cuh"

namespace MNN {
namespace CUDA {

#ifdef MNN_LOW_MEMORY
static __global__ void buildHalfSiluTable(half* table) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    table[index] = halfSiluRounded(__ushort_as_half(static_cast<unsigned short>(index)));
}

ErrorCode CUDABackend::getHalfSiluTable(const void*& table) {
    std::lock_guard<std::mutex> lock(mSiluTableMutex);
    if (!mSiluTable) {
        std::shared_ptr<Tensor> tensor(Tensor::createDevice<uint16_t>({65536}));
        if (cudaPeekAtLastError() != cudaSuccess) return INVALID_VALUE;
        if (!onAcquireBuffer(tensor.get(), Backend::STATIC)) {
            const auto error = cudaPeekAtLastError();
            if (error == cudaErrorMemoryAllocation) cudaGetLastError();
            return error == cudaSuccess || error == cudaErrorMemoryAllocation ? OUT_OF_MEMORY : INVALID_VALUE;
        }
        buildHalfSiluTable<<<256, 256>>>(reinterpret_cast<half*>(tensor->deviceId()));
        // Publish only after initialization so clones on another host thread can use the table immediately.
        if (cudaPeekAtLastError() != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) return INVALID_VALUE;
        mSiluTable = std::move(tensor);
    }
    table = reinterpret_cast<const void*>(mSiluTable->deviceId());
    return NO_ERROR;
}
#endif

__global__ void gateUpRounded(const half* up, const half* gate, half* output, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        // Preserve the materialized Unary SILU's half rounding before MUL.
        half silu = halfSiluRounded(gate[i]);
        output[i] = (half)((float)up[i] * (float)silu);
    }
}

static std::shared_ptr<Tensor> _makeLike(const Tensor* like, int channel) {
    auto shape = like->shape();
    if (shape.size() >= 2) {
        shape[1] = channel;
    }
    std::shared_ptr<Tensor> t(Tensor::createDevice(shape, like->getType(), like->getDimensionType()));
    TensorUtils::getDescribe(t.get())->dimensionFormat = TensorUtils::getDescribe(like)->dimensionFormat;
    return t;
}

FusedProjExecution::FusedProjExecution(const MNN::Op* op, Backend* backend) : Execution(backend) {
    mParam      = op->main_as_FusedLinearParam();
    mIsGateUp   = mParam->act_silu_mul();
    mHasLn      = mParam->has_ln() && mParam->ln() != nullptr;
    mNumConvs   = (int)mParam->convs()->size();
    mNumProjOut = mIsGateUp ? 1 : mNumConvs;
    mSubOps.reset(new FusedProjSubOps);
    const auto fmt = op->defaultDimentionFormat();
    mSubOps->convs.resize(mNumConvs);
    for (int i = 0; i < mNumConvs; ++i) {
        mSubOps->convs[i] =
            FusedProjCommon::makeConvOp(mParam->convs()->GetAs<Convolution2D>(i), fmt, op->externalPath());
    }
    if (mIsGateUp) {
        mSubOps->mulSilu = FusedProjCommon::makeMulSiluOp(fmt);
    }
    if (mHasLn) {
        mSubOps->layerNorm = FusedProjCommon::makeLayerNormOp(mParam->ln(), fmt);
    }
    if (!_createConvs(backend)) {
        mValid = false;
    }
}

FusedProjExecution::FusedProjExecution(std::shared_ptr<FusedProjSubOps> subOps, const MNN::Op* op, Backend* backend)
    : Execution(backend) {
    mParam      = op->main_as_FusedLinearParam();
    mIsGateUp   = mParam->act_silu_mul();
    mHasLn      = mParam->has_ln() && mParam->ln() != nullptr;
    mNumConvs   = (int)mParam->convs()->size();
    mNumProjOut = mIsGateUp ? 1 : mNumConvs;
    mSubOps     = subOps;
}

// Create the member convs — and thus load the folded weights — before the first
// onResize, so clones can share them through each child's own onClone.
bool FusedProjExecution::_createConvs(Backend* backend) {
    mConvs.resize(mNumConvs);
#ifdef MNN_LOW_MEMORY
    mCanGroup = static_cast<CUDABackend*>(backend)->getMemoryMode() == BackendConfig::Memory_Low;
#endif
    for (int i = 0; i < mNumConvs; ++i) {
#ifdef MNN_LOW_MEMORY
        auto member = mParam->convs()->GetAs<Convolution2D>(i);
        mCanGroup = mCanGroup && member->quanParameter() &&
                    (member->external() || member->quanParameter()->buffer()) &&
                    ConvFpAIntBExecution::isValid(member, backend);
#endif
        auto conv = mParam->convs()->GetAs<Convolution2D>(i);
        // The conv creator inspects the tensors for dispatch selection; feed
        // shaped dummies (weights come from the op, not the tensors).
        std::shared_ptr<Tensor> dummyIn(Tensor::createDevice<float>({1, conv->common()->inputCount(), 1, 1}));
        std::shared_ptr<Tensor> dummyOut(Tensor::createDevice<float>({1, conv->common()->outputCount(), 1, 1}));
        TensorUtils::getDescribe(dummyIn.get())->dimensionFormat  = MNN_DATA_FORMAT_NC4HW4;
        TensorUtils::getDescribe(dummyOut.get())->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        Execution* exe =
            backend->onCreate({dummyIn.get()}, {dummyOut.get()}, FusedProjCommon::opOf(mSubOps->convs[i]));
        if (exe == nullptr) {
            return false;
        }
        mConvs[i].reset(exe);
        if (!exe->valid()) {
            mCreationError = OUT_OF_MEMORY;
            return false;
        }
    }
    return true;
}

bool FusedProjExecution::_createRest(Backend* backend, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs) {
    if (mIsGateUp && !mMulSilu) {
        // MUL_SILU: out = in0 * silu(in1), so in0 = up and in1 = gate.
        Execution* exe =
            backend->onCreate({mUp.get(), mGate.get()}, {outputs[0]}, FusedProjCommon::opOf(mSubOps->mulSilu));
        if (exe == nullptr) {
            return false;
        }
        mMulSilu.reset(exe);
    }
    if (mHasLn && !mLn) {
        // Binary RMSNorm: in [residual, hidden], out [residual_out, normalized].
        Execution* exe = backend->onCreate({inputs[0], inputs[1]}, {outputs[mNumProjOut], mNormalized.get()},
                                           FusedProjCommon::opOf(mSubOps->layerNorm));
        if (exe == nullptr) {
            return false;
        }
        mLn.reset(exe);
    }
    return true;
}

bool FusedProjExecution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid || (int)mConvs.size() != mNumConvs) {
        return false;
    }
    if (nullptr == dst) {
        return true;
    }
    // Share the member conv weights through each child's own onClone, exactly
    // as a graph-level conv would; mMulSilu / mLn carry no bulk weights and are
    // re-created lazily on the clone's first onResize.
    std::unique_ptr<FusedProjExecution> clone(new FusedProjExecution(mSubOps, op, bn));
    clone->mCanGroup = mCanGroup && bn->type() == MNN_FORWARD_CUDA &&
                       static_cast<CUDABackend*>(bn)->getMemoryMode() == BackendConfig::Memory_Low;
    clone->mConvs.resize(mNumConvs);
    for (int i = 0; i < mNumConvs; ++i) {
        Execution* childClone = nullptr;
        if (!mConvs[i]->onClone(bn, FusedProjCommon::opOf(mSubOps->convs[i]), &childClone) ||
            nullptr == childClone) {
            return false;
        }
        clone->mConvs[i].reset(childClone);
    }
    *dst = clone.release();
    return true;
}

ErrorCode FusedProjExecution::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!mValid) return mCreationError == OUT_OF_MEMORY ? OUT_OF_MEMORY : NOT_SUPPORT;
#ifdef MNN_LOW_MEMORY
    mUsePrefillGateUp = false;
    mUseCachedGateUp = false;
    mUseCachedQkv = false;
#endif
    auto bn        = backend();
    Tensor* hidden = mHasLn ? inputs[1] : inputs[0];
    if (mHasLn) {
        mNormalized = _makeLike(hidden, hidden->length(1));
        if (!bn->onAcquireBuffer(mNormalized.get(), Backend::DYNAMIC)) {
            return OUT_OF_MEMORY;
        }
    }
    if (mIsGateUp) {
        // QKV convs write straight to the group outputs; only the gate/up
        // flavour needs the two projection results staged for MUL_SILU.
        const int oc = outputs[0]->length(1);
        mGate        = _makeLike(hidden, oc);
        mUp          = _makeLike(hidden, oc);
        if (!bn->onAcquireBuffer(mGate.get(), Backend::DYNAMIC) ||
            !bn->onAcquireBuffer(mUp.get(), Backend::DYNAMIC)) {
            return OUT_OF_MEMORY;
        }
    }
    if (!_createRest(bn, inputs, outputs)) {
        MNN_ERROR("FusedProjExecution: failed to create sub-executions\n");
        return NOT_SUPPORT;
    }
    ErrorCode err = _resize(inputs, outputs);
    if (mGate) {
        bn->onReleaseBuffer(mGate.get(), Backend::DYNAMIC);
        bn->onReleaseBuffer(mUp.get(), Backend::DYNAMIC);
    }
    if (mNormalized) {
        bn->onReleaseBuffer(mNormalized.get(), Backend::DYNAMIC);
    }
    return err;
}

ErrorCode FusedProjExecution::_resize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    Tensor* projInput = inputs[0];
    if (mHasLn) {
        auto err = mLn->onResize({inputs[0], inputs[1]}, {outputs[mNumProjOut], mNormalized.get()});
        if (err != NO_ERROR) {
            return err;
        }
        projInput = mNormalized.get();
    }
    if (!mIsGateUp) {
        mConvInput[0] = projInput;
        for (int i = 0; i < mNumConvs; ++i) {
            mConvOutput[0] = outputs[i];
            auto err = mConvs[i]->onResize(mConvInput, mConvOutput);
            if (err != NO_ERROR) {
                return err;
            }
        }
#ifdef MNN_LOW_MEMORY
        if (mCanGroup && mNumConvs == 3 && !std::getenv("MNN_CUDA_DISABLE_FUSED_PROJ")) {
            const int rows = projInput->batch(), depth = projInput->channel();
            const int q = outputs[0]->channel(), kv = outputs[1]->channel();
            const auto sm = static_cast<CUDABackend*>(backend())->getCUDARuntime()->compute_capability();
            mUseCachedQkv = sm >= 80 && rows > 0 && depth % 32 == 0 && kv > 0 && kv % 128 == 0 &&
                            outputs[2]->channel() == kv && q >= kv && q % kv == 0 && q / kv <= 65533;
            for (int i = 0; i < 3 && mUseCachedQkv; ++i) {
                mUseCachedQkv = static_cast<ConvFpAIntBExecution*>(mConvs[i].get())->hasCachedDenseProjection(
                    rows, outputs[i]->channel(), depth);
            }
        }
#endif
        return NO_ERROR;
    }
    auto err = mConvs[0]->onResize({projInput}, {mGate.get()});
    if (err != NO_ERROR) {
        return err;
    }
    err = mConvs[1]->onResize({projInput}, {mUp.get()});
    if (err != NO_ERROR) {
        return err;
    }
#ifdef MNN_LOW_MEMORY
    if (mCanGroup && mNumConvs == 2 && !std::getenv("MNN_CUDA_DISABLE_FUSED_PROJ")) {
        const int rows = projInput->batch(), depth = projInput->channel(), columns = outputs[0]->channel();
        const auto sm = static_cast<CUDABackend*>(backend())->getCUDARuntime()->compute_capability();
        auto* gate = static_cast<ConvFpAIntBExecution*>(mConvs[0].get());
        auto* up = static_cast<ConvFpAIntBExecution*>(mConvs[1].get());
        mUsePrefillGateUp = gate->getW4A16Projection(rows, columns, depth, mPrefillWeights.gate) &&
                            up->getW4A16Projection(rows, columns, depth, mPrefillWeights.up) &&
                            w4a16GateUpSupported(sm, rows, columns, depth);
        mUseCachedGateUp = sm >= 80 && rows > 0 && columns % 64 == 0 && depth % 32 == 0 &&
                           gate->hasCachedDenseProjection(rows, columns, depth) && up->hasCachedDenseProjection(rows, columns, depth);
        if (mUsePrefillGateUp || mUseCachedGateUp) {
            const void* table = nullptr;
            const auto tableError = static_cast<CUDABackend*>(backend())->getHalfSiluTable(table);
            if (tableError == OUT_OF_MEMORY) {
                mUsePrefillGateUp = false;
                mUseCachedGateUp = false;
            } else if (tableError != NO_ERROR) {
                return tableError;
            } else {
                mPrefillWeights.silu = static_cast<const half*>(table);
            }
        }
    }
#endif
    return mMulSilu->onResize({mUp.get(), mGate.get()}, {outputs[0]});
}

#ifdef MNN_LOW_MEMORY
static bool disjointRanges(uintptr_t a, size_t aBytes, uintptr_t b, size_t bBytes) {
    return a < b ? b - a >= aBytes : a - b >= bBytes;
}
#endif

ErrorCode FusedProjExecution::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!mValid) return mCreationError == OUT_OF_MEMORY ? OUT_OF_MEMORY : NOT_SUPPORT;
    // Single in-order stream, so the members' data dependencies need no extra
    // synchronization.
    Tensor* projInput = inputs[0];
    if (mHasLn) {
        auto err = mLn->onExecute({inputs[0], inputs[1]}, {outputs[mNumProjOut], mNormalized.get()});
        if (err != NO_ERROR) {
            return err;
        }
        projInput = mNormalized.get();
    }
    bool projsExecuted = false;
#ifdef MNN_LOW_MEMORY
    if (mCanGroup && mNumConvs >= 2 && mNumConvs <= 5 && !std::getenv("MNN_CUDA_DISABLE_FUSED_PROJ")) {
        if (mUseCachedQkv) {
            const uintptr_t src = projInput->deviceId();
            const size_t rowBytes = size_t(projInput->batch()) * sizeof(half);
            void* dest[3] = {};
            ConvFpAIntBExecution* members[3];
            bool compatible = src && (src & 15) == 0;
            for (int i = 0; i < 3 && compatible; ++i) {
                const uintptr_t dst = outputs[i]->deviceId();
                const size_t bytes = rowBytes * outputs[i]->channel();
                compatible = dst && (dst & 15) == 0 && disjointRanges(src, rowBytes * projInput->channel(), dst, bytes);
                for (int j = 0; j < i && compatible; ++j) {
                    compatible = disjointRanges(outputs[j]->deviceId(), rowBytes * outputs[j]->channel(), dst, bytes);
                }
                dest[i] = reinterpret_cast<void*>(dst);
                members[i] = static_cast<ConvFpAIntBExecution*>(mConvs[i].get());
            }
            if (compatible) {
                bool executed = false;
                const auto status = ConvFpAIntBExecution::runCachedProjections(
                    members, 3, reinterpret_cast<const void*>(src), dest, nullptr, executed);
                if (executed || status != NO_ERROR) return status;
            }
        }
        if (mUsePrefillGateUp || mUseCachedGateUp) {
            const uintptr_t src = projInput->deviceId(), dst = outputs[0]->deviceId();
            const int rows = projInput->batch(), depth = projInput->channel(), columns = outputs[0]->channel();
            const size_t inputBytes = size_t(rows) * depth * sizeof(half);
            const size_t outputBytes = size_t(rows) * columns * sizeof(half);
            if (src && dst && (src & 15) == 0 && disjointRanges(src, inputBytes, dst, outputBytes)) {
                if (mUseCachedGateUp && (dst & 15) == 0) {
                    ConvFpAIntBExecution* members[] = {static_cast<ConvFpAIntBExecution*>(mConvs[0].get()),
                                                       static_cast<ConvFpAIntBExecution*>(mConvs[1].get())};
                    void* dest[] = {reinterpret_cast<void*>(dst), nullptr};
                    bool executed = false;
                    const auto status = ConvFpAIntBExecution::runCachedProjections(
                        members, 2, reinterpret_cast<const void*>(src), dest, mPrefillWeights.silu, executed);
                    if (executed || status != NO_ERROR) return status;
                } else if (mUsePrefillGateUp && (dst & 3) == 0) {
                    const auto error = gemmW4A16GateUp(reinterpret_cast<const half*>(src), mPrefillWeights,
                                                       reinterpret_cast<half*>(dst), rows, columns, depth);
                    return error == cudaSuccess ? NO_ERROR : INVALID_VALUE;
                }
            }
        }
        ConvFpAIntBExecution::Int4Gemv args[5] = {};
        bool canGroup = true;
        auto* cudaBackend = static_cast<CUDABackend*>(backend());
        const bool fp16 = cudaBackend->useFp16();
        const int sm = cudaBackend->getCUDARuntime()->compute_capability();
        const size_t elementBytes = fp16 ? 2 : 4;
        for (int i = 0; i < mNumConvs && canGroup; ++i) {
            auto* output = mIsGateUp ? (i == 0 ? mGate.get() : mUp.get()) : outputs[i];
            auto* conv = static_cast<ConvFpAIntBExecution*>(mConvs[i].get());
            canGroup = conv->getInt4Gemv(projInput, output, args[i]);
            if (!canGroup) break;
            const uintptr_t begin = output->deviceId(), end = begin + args[i].ocp * elementBytes;
            const uintptr_t inputBegin = projInput->deviceId(), inputEnd = inputBegin + args[i].icp * elementBytes;
            canGroup = end <= inputBegin || inputEnd <= begin;
            for (int j = 0; j < i && canGroup; ++j) {
                const uintptr_t otherBegin = reinterpret_cast<uintptr_t>(args[j].output);
                const uintptr_t otherEnd = otherBegin + args[j].ocp * elementBytes;
                canGroup = end <= otherBegin || otherEnd <= begin;
            }
        }
        if (canGroup) {
            if (mIsGateUp && mNumConvs == 2 &&
                ConvFpAIntBExecution::tryRunInt4GemvGateUp(args,
                    reinterpret_cast<void*>(outputs[0]->deviceId()), fp16, sm)) {
                return cudaPeekAtLastError() == cudaSuccess ? NO_ERROR : INVALID_VALUE;
            }
            auto err = ConvFpAIntBExecution::runInt4GemvGroup(args, mNumConvs, fp16);
            if (err == NOT_SUPPORT) {
                // Pair/group2 and generic fallbacks still consume the FP32 metadata cache.
                for (int i = 0; i < mNumConvs; ++i) {
                    auto* conv = static_cast<ConvFpAIntBExecution*>(mConvs[i].get());
                    err = conv->prepareInt4GemvParams(args[i]);
                    if (err != NO_ERROR) return err;
                }
                if (mIsGateUp && mNumConvs == 2 &&
                    ConvFpAIntBExecution::tryRunInt4GemvGateUp(args,
                        reinterpret_cast<void*>(outputs[0]->deviceId()), fp16, sm)) {
                    return cudaPeekAtLastError() == cudaSuccess ? NO_ERROR : INVALID_VALUE;
                }
                err = ConvFpAIntBExecution::runInt4GemvGroup(args, mNumConvs, fp16);
            }
            if (err != NO_ERROR) return err;
            projsExecuted = true;
        }
    }
#endif
    if (!mIsGateUp) {
        if (projsExecuted) return NO_ERROR;
        mConvInput[0] = projInput;
        for (int i = 0; i < mNumConvs; ++i) {
#ifdef MNN_LOW_MEMORY
            const int rows = projInput->batch(), depth = projInput->channel();
            const int narrow = outputs[i]->channel();
            if (mCanGroup && i + 1 < mNumConvs && narrow > 0 && narrow <= 64 && narrow == outputs[i + 1]->channel() &&
                rows % 32 == 0 && depth % 128 == 0 && !std::getenv("MNN_CUDA_DISABLE_FUSED_PROJ")) {
                W4A16Projection first, second;
                const uintptr_t src = projInput->deviceId(), a = outputs[i]->deviceId(), b = outputs[i + 1]->deviceId();
                const size_t srcBytes = size_t(rows) * depth * sizeof(half);
                const size_t dstBytes = size_t(rows) * narrow * sizeof(half);
                if (src && a && b && ((src | a | b) & 15) == 0 && disjointRanges(a, dstBytes, b, dstBytes) &&
                    disjointRanges(src, srcBytes, a, dstBytes) && disjointRanges(src, srcBytes, b, dstBytes) &&
                    static_cast<ConvFpAIntBExecution*>(mConvs[i].get())->getW4A16Projection(rows, narrow, depth, first) &&
                    static_cast<ConvFpAIntBExecution*>(mConvs[i + 1].get())->getW4A16Projection(rows, narrow, depth, second)) {
                    auto status = gemmW4A16NarrowPair(reinterpret_cast<const half*>(src), first, second,
                                                      reinterpret_cast<half*>(a), reinterpret_cast<half*>(b),
                                                      rows, narrow, depth);
                    if (status != cudaSuccess) return INVALID_VALUE;
                    ++i;
                    continue;
                }
            }
#endif
            mConvOutput[0] = outputs[i];
            auto err = mConvs[i]->onExecute(mConvInput, mConvOutput);
            if (err != NO_ERROR) {
                return err;
            }
        }
        if (mParam->row_mul()) {
            auto cuda = static_cast<CUDABackend*>(backend());
            const int rows = outputs[0]->batch();
            const int width = CUDABackend::realSize(outputs[0]) / rows;
            const int size[] = {1, rows, width};
            const int stride[] = {0, width, 1};
            const int scaleStride[] = {0, int(CUDABackend::realSize(inputs[1]) / rows), 0};
            auto output = reinterpret_cast<uint8_t*>(outputs[0]->deviceId());
            auto scale = reinterpret_cast<const uint8_t*>(inputs[1]->deviceId());
            auto type = outputs[0]->getType();
            type.bits = cuda->getBytes(outputs[0]) * 8;
            BinaryBlit(output, output, scale, size, stride, scaleStride, stride, type, cuda->getCUDARuntime(),
                       BinaryOpOperation_MUL);
        }
        return NO_ERROR;
    }
    if (!projsExecuted) {
        auto err = mConvs[0]->onExecute({projInput}, {mGate.get()});
        if (err != NO_ERROR) {
            return err;
        }
        err = mConvs[1]->onExecute({projInput}, {mUp.get()});
        if (err != NO_ERROR) {
            return err;
        }
    }
    if (static_cast<CUDABackend*>(backend())->useFp16()) {
        const size_t count = CUDABackend::realSize(outputs[0]);
        gateUpRounded<<<UP_DIV(count, 256), 256>>>((const half*)mUp->deviceId(),
                                                (const half*)mGate->deviceId(),
                                                (half*)outputs[0]->deviceId(), count);
        return cudaPeekAtLastError() == cudaSuccess ? NO_ERROR : INVALID_VALUE;
    }
    return mMulSilu->onExecute({mUp.get(), mGate.get()}, {outputs[0]});
}

class FusedProjCreator : public CUDABackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        if (!FusedProjCommon::validParams(op, inputs.size(), outputs.size())) {
            return nullptr;
        }
        auto exe = new FusedProjExecution(op, backend);
        if (!exe->valid() && exe->creationError() != OUT_OF_MEMORY) {
            delete exe;
            return nullptr;
        }
        return exe;
    }
};

static CUDACreatorRegister<FusedProjCreator> __FusedProjExecution(OpType_FusedLinear);

} // namespace CUDA
} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
