//
//  CPULinearAttention.cpp
//  MNN
//
//  Created by MNN on 2026/02/10.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "core/StatePolicies.hpp"
#include <limits>
#include <cmath>
#include <vector>
#include <algorithm>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <atomic>
#include "CPULinearAttention.hpp"
#include "CPUBackend.hpp"
#include "core/MNNFileUtils.h"
#include "compute/CommonOptFunction.h"
#include "core/Macro.h"
#include "core/Concurrency.h"
#include "core/BufferAllocator.hpp"
#include "core/TensorUtils.hpp"
#include "core/AttentionCommon.hpp"
#include "core/AttentionState.hpp"
#include "core/OpCommonUtils.hpp"
#include "core/BufferAllocator.hpp"
#include "compute/ConvolutionTiledExecutor.hpp"

namespace MNN {

// ─── Byte-aware element access helpers ───
static inline float _readElement(const int8_t* ptr, int index, int bytes) {
#ifdef __aarch64__
    if (bytes == 2)
        return (float)((const __fp16*)ptr)[index];
#endif
    return ((const float*)ptr)[index];
}

static inline void _writeElement(int8_t* ptr, int index, float val, int bytes) {
#ifdef __aarch64__
    if (bytes == 2) {
        ((__fp16*)ptr)[index] = (__fp16)val;
        return;
    }
#endif
    ((float*)ptr)[index] = val;
}

static inline bool _isC4(const Tensor* tensor) {
    return tensor != nullptr && TensorUtils::getDescribe(tensor)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
}

static inline void _linearAttentionDims(const Tensor* qkv, int& batch, int& convDim, int& seqLen) {
    if (_isC4(qkv)) {
        batch = 1;
        seqLen = qkv->length(0);
        convDim = qkv->length(1);
        return;
    }
    batch = qkv->length(0);
    convDim = qkv->length(1);
    seqLen = qkv->length(2);
}

static inline int _c4Offset(int token, int channel, int tokenCount, int pack) {
    return ((channel / pack) * tokenCount + token) * pack + channel % pack;
}

static inline float _readQKV(const int8_t* ptr, bool c4, int b, int d, int l, int batch, int convDim, int seqLen,
                             int bytes, int pack) {
    int index = c4 ? _c4Offset(b * seqLen + l, d, batch * seqLen, pack) : (b * convDim + d) * seqLen + l;
    return _readElement(ptr, index, bytes);
}

static inline float _readTokenChannel(const int8_t* ptr, bool c4, int b, int l, int c, int batch, int seqLen,
                                      int channel, int bytes, int pack) {
    int index = c4 ? _c4Offset(b * seqLen + l, c, batch * seqLen, pack) : (b * seqLen + l) * channel + c;
    return _readElement(ptr, index, bytes);
}

static inline void _writeAttentionOutput(int8_t* ptr, bool c4, int b, int l, int h, int d, int batch, int seqLen,
                                         int numHead, int headDim, float value, int bytes, int pack) {
    int index = 0;
    if (c4) {
        int token = (b * seqLen + l) * numHead + h;
        index = _c4Offset(token, d, batch * seqLen * numHead, pack);
    } else {
        index = ((b * seqLen + l) * numHead + h) * headDim + d;
    }
    _writeElement(ptr, index, value, bytes);
}

ErrorCode CPULinearAttention::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!mStateCache) {
        return NOT_SUPPORT;
    }
    const int weightIndex = linearAttentionWeightIndex(mAttentionType == "short_conv", inputs.size());
    if (weightIndex < 0 || outputs.empty()) {
        return INVALID_VALUE;
    }
    auto qkv = inputs[0];
    auto convWeight = inputs[weightIndex];

    mQKVUnpacked.reset();
    mGateUnpacked.reset();
    mBetaUnpacked.reset();
    mOutputUnpacked.reset();

    int batch = 0, convDim = 0, seqLen = 0;
    _linearAttentionDims(qkv, batch, convDim, seqLen);
    int kernelSize = convWeight->length(2);
    int convStateSize = kernelSize - 1;

    // ─── Per-type parameters ───
    int convChannels = convDim;
    bool needRecurrentState = false;

    if (mAttentionType == "short_conv") {
        convChannels = mHeadVDim;
    } else if (mAttentionType == "gated_delta_rule") {
        needRecurrentState = true;
    }

    // ─── Persistent state buffers (STATIC): allocate once, shared via onClone ───
    const bool needConvStateInit = mStateCache->mConvState.get() == nullptr;
    const bool needRecurrentStateInit = needRecurrentState && mStateCache->mRecurrentState.get() == nullptr;
    if (needConvStateInit || needRecurrentStateInit) {
        const int convStateBytes = batch * convChannels * convStateSize * mBytes;
        bool success = true;
        if (needConvStateInit) {
            const int convStateStorageBytes = ALIMAX(convStateBytes, 1);
            mStateCache->mConvState.reset(Tensor::createDevice<int8_t>({convStateStorageBytes}));
            success = backend()->onAcquireBuffer(mStateCache->mConvState.get(), Backend::STATIC);
            if (!success)
                return OUT_OF_MEMORY;
            ::memset(mStateCache->mConvState->host<int8_t>(), 0, convStateStorageBytes);
        }

        if (needRecurrentStateInit) {
            int H = mNumVHeads, dk = mHeadKDim, dv = mHeadVDim;
            mStateCache->mRecurrentState.reset(Tensor::createDevice<int8_t>({batch * H * dk * dv * mBytes}));
            success = backend()->onAcquireBuffer(mStateCache->mRecurrentState.get(), Backend::STATIC);
            if (!success)
                return OUT_OF_MEMORY;
            ::memset(mStateCache->mRecurrentState->host<int8_t>(), 0, batch * H * dk * dv * mBytes);
        }
    }

    // ─── Temporary buffers (DYNAMIC) ───
    int totalLen = convStateSize + seqLen;
    mConvPadded.reset(Tensor::createDevice<int8_t>({batch * convChannels * totalLen * mBytes}));
    bool success = backend()->onAcquireBuffer(mConvPadded.get(), Backend::DYNAMIC);
    if (!success)
        return OUT_OF_MEMORY;

    mConvOut.reset(Tensor::createDevice<int8_t>({batch * convChannels * seqLen * mBytes}));
    success = backend()->onAcquireBuffer(mConvOut.get(), Backend::DYNAMIC);
    if (!success)
        return OUT_OF_MEMORY;

    if (needRecurrentState) {
        int dk = mHeadKDim, dv = mHeadVDim;
        int threadNum = static_cast<CPUBackend*>(backend())->threadNumber();
        // Per-thread scratch holds q_local + k_local + v_local + vPred + delta
        // (native precision), plus 2*dk fp32 slots for the fp16 decode
        // L2Norm+dot path (cvt to fp32, MNNNormalizeQKAndDot, cvt back).
        // FP32 decode keeps the legacy two-call path (MNNDualMatVec + scalar
        // correction + MNNDecayRankOneUpdate): the fused kernel regressed FP32
        // decode by ~3.5% on small L=1 shapes.
        int perThreadBytes = (2 * dk + 3 * dv) * mBytes + 2 * dk * (int)sizeof(float);
        mThreadLocalBuf.reset(Tensor::createDevice<int8_t>({threadNum * perThreadBytes}));
        success = backend()->onAcquireBuffer(mThreadLocalBuf.get(), Backend::DYNAMIC);
        if (!success)
            return OUT_OF_MEMORY;

        // Pre-computed decay buffer: exp(gate) for all [B, L, H]
        // Always fp32 — MNNExp requires fp32, decay is a scalar per timestep
        // Use int8_t with explicit byte count to avoid Arm82 backend halving the allocation
        mDecayBuf.reset(Tensor::createDevice<int8_t>({batch * seqLen * mNumVHeads * (int)sizeof(float)}));
        success = backend()->onAcquireBuffer(mDecayBuf.get(), Backend::DYNAMIC);
        if (!success)
            return OUT_OF_MEMORY;
#ifdef __aarch64__
        if (mBytes == 4 && seqLen >= 128 && (dv % 16 == 0) && (dk % 4 == 0)) {
            constexpr int kMaxChunk = 32;
            const size_t perThrFloats =
                static_cast<size_t>(seqLen) * (2 * dk + dv) + static_cast<size_t>(3 * kMaxChunk) * dv;
            const size_t totalBytes = static_cast<size_t>(threadNum) * perThrFloats * sizeof(float);
            if (totalBytes <= static_cast<size_t>(std::numeric_limits<int>::max())) {
                mChunkScratchBuf.reset(Tensor::createDevice<int8_t>({static_cast<int>(totalBytes)}));
                success = backend()->onAcquireBuffer(mChunkScratchBuf.get(), Backend::DYNAMIC);
                if (!success)
                    return OUT_OF_MEMORY;
            } else {
                mChunkScratchBuf.reset();
            }
        } else {
            mChunkScratchBuf.reset();
        }
#endif

        // Fold scratch: applyGateFold writes folded gate/beta here (token-major,
        // non-C4, native precision) for gated_delta_rule_mnn to consume.
        if (mGateFold) {
            int foldSize = batch * seqLen * mNumVHeads * mBytes;
            mGateFoldBuf.reset(Tensor::createDevice<int8_t>({foldSize}));
            success = backend()->onAcquireBuffer(mGateFoldBuf.get(), Backend::DYNAMIC);
            if (!success)
                return OUT_OF_MEMORY;
            mBetaFoldBuf.reset(Tensor::createDevice<int8_t>({foldSize}));
            success = backend()->onAcquireBuffer(mBetaFoldBuf.get(), Backend::DYNAMIC);
            if (!success)
                return OUT_OF_MEMORY;
        }
    }

    // fp16 path: per-thread fp32 temp buffer for Conv1D + SiLu (MNNSiLu requires fp32)
    if (mBytes == 2) {
        int threadNum = static_cast<CPUBackend*>(backend())->threadNumber();
        // Need totalLen floats for padded input + L floats for SiLu output = (totalLen + seqLen) per thread
        mConvFp32Buf.reset(Tensor::createDevice<int8_t>({threadNum * (totalLen + seqLen) * (int)sizeof(float)}));
        success = backend()->onAcquireBuffer(mConvFp32Buf.get(), Backend::DYNAMIC);
        if (!success)
            return OUT_OF_MEMORY;
    }

    // Prefill kernels consume contiguous channel-major or token-major data. Convert
    // C4 tensors once per execution instead of calculating a packed offset for every element.
    if (seqLen > 1 && _isC4(qkv)) {
        int qkvSize = batch * convDim * seqLen * mBytes;
        mQKVUnpacked.reset(Tensor::createDevice<int8_t>({qkvSize}));
        success = backend()->onAcquireBuffer(mQKVUnpacked.get(), Backend::DYNAMIC);
        if (!success) {
            return OUT_OF_MEMORY;
        }
    }
    if (seqLen > 1 && needRecurrentState) {
        int tokenCount = batch * seqLen;
        int gateSize = tokenCount * mNumVHeads * mBytes;
        // With gate_fold, inputs[1]/[2] are raw a/b projections; gated_delta_rule_mnn
        // consumes the non-C4 fold buffers instead, so no unpack scratch is needed.
        if (_isC4(inputs[1]) && !mGateFold) {
            mGateUnpacked.reset(Tensor::createDevice<int8_t>({gateSize}));
            success = backend()->onAcquireBuffer(mGateUnpacked.get(), Backend::DYNAMIC);
            if (!success) {
                return OUT_OF_MEMORY;
            }
        }
        if (_isC4(inputs[2]) && !mGateFold) {
            mBetaUnpacked.reset(Tensor::createDevice<int8_t>({gateSize}));
            success = backend()->onAcquireBuffer(mBetaUnpacked.get(), Backend::DYNAMIC);
            if (!success) {
                return OUT_OF_MEMORY;
            }
        }
    }
    if (seqLen > 1 && _isC4(outputs[0])) {
        int outputSize = outputs[0]->elementSize() * mBytes;
        mOutputUnpacked.reset(Tensor::createDevice<int8_t>({outputSize}));
        success = backend()->onAcquireBuffer(mOutputUnpacked.get(), Backend::DYNAMIC);
        if (!success) {
            return OUT_OF_MEMORY;
        }
    }

    if (mOutputUnpacked) {
        backend()->onReleaseBuffer(mOutputUnpacked.get(), Backend::DYNAMIC);
    }
    if (mBetaUnpacked) {
        backend()->onReleaseBuffer(mBetaUnpacked.get(), Backend::DYNAMIC);
    }
    if (mGateUnpacked) {
        backend()->onReleaseBuffer(mGateUnpacked.get(), Backend::DYNAMIC);
    }
    if (mQKVUnpacked) {
        backend()->onReleaseBuffer(mQKVUnpacked.get(), Backend::DYNAMIC);
    }
    if (mConvFp32Buf) {
        backend()->onReleaseBuffer(mConvFp32Buf.get(), Backend::DYNAMIC);
    }
    if (mGateFoldBuf) {
        backend()->onReleaseBuffer(mGateFoldBuf.get(), Backend::DYNAMIC);
    }
    if (mBetaFoldBuf) {
        backend()->onReleaseBuffer(mBetaFoldBuf.get(), Backend::DYNAMIC);
    }
    if (needRecurrentState) {
#ifdef __aarch64__
        if (mChunkScratchBuf.get() != nullptr) {
            backend()->onReleaseBuffer(mChunkScratchBuf.get(), Backend::DYNAMIC);
        }
#endif
        backend()->onReleaseBuffer(mDecayBuf.get(), Backend::DYNAMIC);
        backend()->onReleaseBuffer(mThreadLocalBuf.get(), Backend::DYNAMIC);
    }
    backend()->onReleaseBuffer(mConvPadded.get(), Backend::DYNAMIC);
    backend()->onReleaseBuffer(mConvOut.get(), Backend::DYNAMIC);

    return NO_ERROR;
}

void CPULinearAttention::gated_delta_rule_ref(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    // Reference implementation (fp32 only, for correctness verification)
    auto qkvTensor = inputs[0];
    auto gateTensor = inputs[1];
    auto betaTensor = inputs[2];
    auto convWTensor = inputs[3];
    auto outTensor = outputs[0];

    const float* qkvPtr = qkvTensor->host<float>();
    const float* gatePtr = gateTensor->host<float>();
    const float* betaPtr = betaTensor->host<float>();
    const float* convWPtr = convWTensor->host<float>();
    float* outPtr = outTensor->host<float>();

    int B = 0, D = 0, L = 0;
    _linearAttentionDims(qkvTensor, B, D, L);
    const int H_k = mNumKHeads;
    const int H_v = mNumVHeads;
    const int d_k = mHeadKDim;
    const int d_v = mHeadVDim;
    const int key_dim = H_k * d_k;
    const int val_dim = H_v * d_v;
    const int K_conv = convWTensor->length(2);
    const int convStateSize = K_conv - 1;
    const bool useL2Norm = mUseQKL2Norm;
    const int gqa_factor = (H_v > H_k) ? (H_v / H_k) : 1;
    const int H = H_v;

    // Step 1: Depthwise Conv1D + SiLU
    const int totalLen = convStateSize + L;
    std::vector<float> convInput(B * D * totalLen, 0.0f);
    float* convStatePtr = mStateCache->mConvState->host<float>();

    for (int b = 0; b < B; ++b) {
        for (int d = 0; d < D; ++d) {
            float* dst = convInput.data() + b * D * totalLen + d * totalLen;
            const float* stateChannel = convStatePtr + b * D * convStateSize + d * convStateSize;
            ::memcpy(dst, stateChannel, convStateSize * sizeof(float));
            const float* inputChannel = qkvPtr + b * D * L + d * L;
            ::memcpy(dst + convStateSize, inputChannel, L * sizeof(float));
        }
    }

    std::vector<float> convOut(B * D * L, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int d = 0; d < D; ++d) {
            const float* src = convInput.data() + b * D * totalLen + d * totalLen;
            const float* weight = convWPtr + d * K_conv;
            float* out = convOut.data() + b * D * L + d * L;
            for (int l = 0; l < L; ++l) {
                float sum = 0.0f;
                for (int k = 0; k < K_conv; ++k) {
                    sum += src[l + k] * weight[k];
                }
                float sigmoid_val = 1.0f / (1.0f + expf(-sum));
                out[l] = sum * sigmoid_val;
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        for (int d = 0; d < D; ++d) {
            const float* src = convInput.data() + b * D * totalLen + d * totalLen + (totalLen - convStateSize);
            float* dst = convStatePtr + b * D * convStateSize + d * convStateSize;
            ::memcpy(dst, src, convStateSize * sizeof(float));
        }
    }

    // Step 2: Split Q, K, V
    std::vector<float> Q(B * L * H * d_k, 0.0f);
    std::vector<float> K(B * L * H * d_k, 0.0f);
    std::vector<float> V(B * L * H * d_v, 0.0f);

    for (int b = 0; b < B; ++b) {
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < H_k; ++h) {
                for (int dk = 0; dk < d_k; ++dk) {
                    int srcChannel = h * d_k + dk;
                    float val = convOut[b * D * L + srcChannel * L + l];
                    for (int r = 0; r < gqa_factor; ++r) {
                        int dstHead = h * gqa_factor + r;
                        Q[(b * L + l) * H * d_k + dstHead * d_k + dk] = val;
                    }
                }
            }
            for (int h = 0; h < H_k; ++h) {
                for (int dk = 0; dk < d_k; ++dk) {
                    int srcChannel = key_dim + h * d_k + dk;
                    float val = convOut[b * D * L + srcChannel * L + l];
                    for (int r = 0; r < gqa_factor; ++r) {
                        int dstHead = h * gqa_factor + r;
                        K[(b * L + l) * H * d_k + dstHead * d_k + dk] = val;
                    }
                }
            }
            for (int h = 0; h < H_v; ++h) {
                for (int dv = 0; dv < d_v; ++dv) {
                    int srcChannel = 2 * key_dim + h * d_v + dv;
                    float val = convOut[b * D * L + srcChannel * L + l];
                    V[(b * L + l) * H * d_v + h * d_v + dv] = val;
                }
            }
        }
    }

    // Step 3: Optional L2 Normalization
    if (useL2Norm) {
        const float eps = 1e-6f;
        for (int i = 0; i < B * L * H; ++i) {
            float* qHead = Q.data() + i * d_k;
            float sumSq = 0.0f;
            for (int dk = 0; dk < d_k; ++dk)
                sumSq += qHead[dk] * qHead[dk];
            float invNorm = 1.0f / sqrtf(sumSq + eps);
            for (int dk = 0; dk < d_k; ++dk)
                qHead[dk] *= invNorm;

            float* kHead = K.data() + i * d_k;
            sumSq = 0.0f;
            for (int dk = 0; dk < d_k; ++dk)
                sumSq += kHead[dk] * kHead[dk];
            invNorm = 1.0f / sqrtf(sumSq + eps);
            for (int dk = 0; dk < d_k; ++dk)
                kHead[dk] *= invNorm;
        }
    }

    // Step 4: Scale Q
    const float qScale = 1.0f / sqrtf((float)d_k);
    for (int i = 0; i < B * L * H * d_k; ++i)
        Q[i] *= qScale;

    // Step 5: Gated Delta Rule
    float* rnnStatePtr = mStateCache->mRecurrentState->host<float>();
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < H; ++h) {
                float* state = rnnStatePtr + (b * H + h) * d_k * d_v;
                const float* q_t = Q.data() + (b * L + t) * H * d_k + h * d_k;
                const float* k_t = K.data() + (b * L + t) * H * d_k + h * d_k;
                const float* v_t = V.data() + (b * L + t) * H * d_v + h * d_v;
                float g_t = gatePtr[b * L * H + t * H + h];
                float beta_t = betaPtr[b * L * H + t * H + h];

                float decay = expf(g_t);
                for (int i = 0; i < d_k * d_v; ++i)
                    state[i] *= decay;

                std::vector<float> v_pred(d_v, 0.0f);
                for (int dk = 0; dk < d_k; ++dk)
                    for (int dv = 0; dv < d_v; ++dv)
                        v_pred[dv] += state[dk * d_v + dv] * k_t[dk];

                std::vector<float> delta(d_v);
                for (int dv = 0; dv < d_v; ++dv)
                    delta[dv] = beta_t * (v_t[dv] - v_pred[dv]);

                for (int dk = 0; dk < d_k; ++dk)
                    for (int dv = 0; dv < d_v; ++dv)
                        state[dk * d_v + dv] += k_t[dk] * delta[dv];

                float* o_t = outPtr + (b * L + t) * H * d_v + h * d_v;
                for (int dv = 0; dv < d_v; ++dv) {
                    float sum = 0.0f;
                    for (int dk = 0; dk < d_k; ++dk)
                        sum += state[dk * d_v + dv] * q_t[dk];
                    o_t[dv] = sum;
                }
            }
        }
    }
}

void CPULinearAttention::applyGateFold(const std::vector<Tensor*>& inputs) {
    // inputs[1]/[2] carry the raw a/b projections. Fold the exported chain
    //   gate[h] = -exp(A_log)[h] * log(1 + exp(a + dt_bias[h]))
    //   beta    = sigmoid(b)
    // op-for-op with the same primitives the unfused dispatches would use.
    auto rawA = inputs[1];
    auto rawB = inputs[2];
    int B = 0, D = 0, L = 0;
    _linearAttentionDims(inputs[0], B, D, L);
    const int H = mNumVHeads;
    const int N = B * L * H;
    const int bytes = mBytes;
    auto cpuBackend = static_cast<CPUBackend*>(backend());
    auto core = cpuBackend->functions();
    const int pack = core->pack;
    const int precision = cpuBackend->precisionMode();
    const bool aC4 = _isC4(rawA);
    const bool bC4 = _isC4(rawB);
    const int8_t* aPtr = rawA->host<int8_t>();
    const int8_t* bPtr = rawB->host<int8_t>();
    int8_t* gatePtr = mGateFoldBuf->host<int8_t>();
    int8_t* betaPtr = mBetaFoldBuf->host<int8_t>();

    // Gate step 1: x = a + dt_bias[h] (Binary ADD)
    for (int b = 0; b < B; ++b) {
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < H; ++h) {
                float a = _readTokenChannel(aPtr, aC4, b, l, h, B, L, H, bytes, pack);
                _writeElement(gatePtr, (b * L + l) * H + h, a + mGateBias[h], bytes);
            }
        }
    }
    // Gate step 2: x = exp(x) (Unary EXP, MNNExp with +-87 clamp)
    core->MNNSelectUnaryFunctionForFloat(UnaryOpOperation_EXP, precision)(gatePtr, gatePtr, N);
    // Gate step 3: x = x + 1 (Binary ADD1)
    for (int i = 0; i < N; ++i) {
        _writeElement(gatePtr, i, _readElement(gatePtr, i, bytes) + 1.0f, bytes);
    }
    // Gate step 4: x = log(x) (Unary LOG)
    core->MNNSelectUnaryFunctionForFloat(UnaryOpOperation_LOG, precision)(gatePtr, gatePtr, N);
    // Gate step 5: gate = -exp(A_log)[h] * x (Binary MUL)
    for (int b = 0; b < B; ++b) {
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < H; ++h) {
                int i = (b * L + l) * H + h;
                _writeElement(gatePtr, i, mGateCoef[h] * _readElement(gatePtr, i, bytes), bytes);
            }
        }
    }

    // Beta: sigmoid(b), elementwise with no per-head constants.
    for (int b = 0; b < B; ++b) {
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < H; ++h) {
                float bv = _readTokenChannel(bPtr, bC4, b, l, h, B, L, H, bytes, pack);
                _writeElement(betaPtr, (b * L + l) * H + h, bv, bytes);
            }
        }
    }
    core->MNNSelectUnaryFunctionForFloat(UnaryOpOperation_SIGMOID, precision)(betaPtr, betaPtr, N);
}

ErrorCode CPULinearAttention::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    int batch = 0, convDim = 0, seqLen = 0;
    _linearAttentionDims(inputs[0], batch, convDim, seqLen);
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    const bool loadingFromDisk = sequence != nullptr && sequence->loadsPrefix();
    RecurrentStatePolicy::Step history;
    const auto historyCode = RecurrentStatePolicy::resolveStep(backend(), loadingFromDisk, history);
    if (historyCode != NO_ERROR) {
        return historyCode;
    }
    // Checked here rather than in onResize, which is skipped when shapes are unchanged.
    const bool resetHistory = sequence == nullptr ? seqLen > 1 : history.reset;
    if (resetHistory && !loadingFromDisk) {
        if (mStateCache->mConvState.get() != nullptr) {
            ::memset(mStateCache->mConvState->host<int8_t>(), 0, mStateCache->mConvState->elementSize());
        }
        if (mStateCache->mRecurrentState.get() != nullptr) {
            ::memset(mStateCache->mRecurrentState->host<int8_t>(), 0, mStateCache->mRecurrentState->elementSize());
        }
    }

    if (history.reset && (loadingFromDisk || (sequence && sequence->savesPrefix()))) {
        mStateCache->mPrefixLayerIndex = sequence->takePrefixLayer();
    }

    // Load prefix cache from disk (Load)
    if (loadingFromDisk) {
        if (mStateCache->mPrefixLayerIndex < 0) {
            MNN_ERROR(
                "CPULinearAttention: Load skipped, no prefix-layer-index captured "
                "for this session (previous=%d removed=%d — capture predicate requires "
                "the history is empty or fully erased)\n",
                sequence->currentLength, history.removedLen);
        } else {
            int layerIndex = mStateCache->mPrefixLayerIndex;
            std::string basePath =
                MNNFilePathConcat(mPrefixCacheDir, sequence->prefixFileName) + "_" + std::to_string(layerIndex);
            std::string pathk = basePath + ".k";
            std::string pathv = basePath + ".v";
            // Load conv state (.k file)
            auto kfd = MNNOpenFile(pathk.c_str(), MNN_FILE_READ);
            if (kfd != INVALID_FILE) {
                size_t kSize = MNNGetFileSize(kfd);
                if (kSize > 0 && kSize != INVALID_SIZE) {
                    void* kMap = MNNMmapFile(kfd, kSize, true);
                    if (kMap != nullptr) {
                        ::memcpy(mStateCache->mConvState->host<int8_t>(), kMap, kSize);
                        MNNUnmapFile(kMap, kSize);
                    }
                }
                MNNCloseFile(kfd);
            } else {
                MNN_PRINT("CPULinearAttention: Failed to open prefix cache file: %s\n", pathk.c_str());
            }
            // Load recurrent state (.v file); absent for stateless short_conv layers
            if (mStateCache->mRecurrentState.get() != nullptr) {
                auto vfd = MNNOpenFile(pathv.c_str(), MNN_FILE_READ);
                if (vfd != INVALID_FILE) {
                    size_t vSize = MNNGetFileSize(vfd);
                    if (vSize > 0 && vSize != INVALID_SIZE) {
                        void* vMap = MNNMmapFile(vfd, vSize, true);
                        if (vMap != nullptr) {
                            ::memcpy(mStateCache->mRecurrentState->host<int8_t>(), vMap, vSize);
                            MNNUnmapFile(vMap, vSize);
                        }
                    }
                    MNNCloseFile(vfd);
                } else {
                    MNN_PRINT("CPULinearAttention: Failed to open prefix cache file: %s\n", pathv.c_str());
                }
            }
        }
    }

    // Normal execution
    if (mAttentionType == "short_conv") {
        short_conv(inputs, outputs);
    } else if (mGateFold) {
        applyGateFold(inputs);
        std::vector<Tensor*> foldedInputs = inputs;
        foldedInputs[1] = mGateFoldBuf.get();
        foldedInputs[2] = mBetaFoldBuf.get();
        gated_delta_rule_mnn(foldedInputs, outputs);
    } else {
        gated_delta_rule_mnn(inputs, outputs);
    }

    // Save prefix cache to disk (Save)
    if (sequence != nullptr && sequence->savesPrefix()) {
        // Sentinel guard: same rationale as Load above.
        if (mStateCache->mPrefixLayerIndex < 0) {
            MNN_ERROR(
                "CPULinearAttention: Save skipped, no prefix-layer-index captured "
                "for this session (previous=%d removed=%d — capture predicate requires "
                "the history is empty or fully erased)\n",
                sequence->currentLength, history.removedLen);
        } else {
            MNNCreateDir(mPrefixCacheDir.c_str());
            int layerIndex = mStateCache->mPrefixLayerIndex;
            std::string basePath =
                MNNFilePathConcat(mPrefixCacheDir, sequence->prefixFileName) + "_" + std::to_string(layerIndex);
            std::string pathk = basePath + ".k";
            std::string pathv = basePath + ".v";
            // Save conv state (.k file)
            size_t convBytes = mStateCache->mConvState->elementSize();
            auto kfd = MNNCreateFile(pathk.c_str());
            if (kfd != INVALID_FILE) {
                MNNSetFileSize(kfd, convBytes);
                void* kMap = MNNMmapFile(kfd, convBytes);
                if (kMap != nullptr) {
                    ::memcpy(kMap, mStateCache->mConvState->host<int8_t>(), convBytes);
                    MNNUnmapFile(kMap, convBytes);
                }
                MNNCloseFile(kfd);
            } else {
                MNN_PRINT("CPULinearAttention: Failed to create prefix cache file: %s\n", pathk.c_str());
            }
            // Save recurrent state (.v file). short_conv has no recurrent
            // state: skip .v entirely so completePrefixWrite creates no
            // _sync.v marker and the layer validates as stateless.
            size_t recurrentBytes =
                (mStateCache->mRecurrentState.get() != nullptr) ? mStateCache->mRecurrentState->elementSize() : 0;
            if (recurrentBytes > 0) {
                auto vfd = MNNCreateFile(pathv.c_str());
                if (vfd != INVALID_FILE) {
                    MNNSetFileSize(vfd, recurrentBytes);
                    void* vMap = MNNMmapFile(vfd, recurrentBytes);
                    if (vMap != nullptr) {
                        ::memcpy(vMap, mStateCache->mRecurrentState->host<int8_t>(), recurrentBytes);
                        MNNUnmapFile(vMap, recurrentBytes);
                    }
                    MNNCloseFile(vfd);
                } else {
                    MNN_PRINT("CPULinearAttention: Failed to create prefix cache file: %s\n", pathv.c_str());
                }
            }
        }
    }

    return NO_ERROR;
}

void CPULinearAttention::gated_delta_rule_mnn(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto qkvTensor = inputs[0];
    auto gateTensor = inputs[1];
    auto betaTensor = inputs[2];
    auto convWTensor = inputs[3];
    auto outTensor = outputs[0];

    const int8_t* qkvPtr = qkvTensor->host<int8_t>();
    const int8_t* gatePtr = gateTensor->host<int8_t>();
    const int8_t* betaPtr = betaTensor->host<int8_t>();
    const int8_t* convWPtr = convWTensor->host<int8_t>();
    int8_t* outPtr = outTensor->host<int8_t>();

    int B = 0, D = 0, L = 0;
    _linearAttentionDims(qkvTensor, B, D, L);

    // Decode fast path: L=1, skip decay buffer, stride=1 contiguous access
    if (L == 1) {
        gated_delta_rule_decode(inputs, outputs);
        return;
    }
    const int H_k = mNumKHeads;
    const int H_v = mNumVHeads;
    const int d_k = mHeadKDim;
    const int d_v = mHeadVDim;
    const int key_dim = H_k * d_k;
    const int val_dim = H_v * d_v;
    const int K_conv = convWTensor->length(2);
    const int convStateSize = K_conv - 1;
    const bool useL2Norm = mUseQKL2Norm;
    const int gqa_factor = (H_v > H_k) ? (H_v / H_k) : 1;
    const int H = H_v;
    const int bytes = mBytes;
    const int pack = static_cast<CPUBackend*>(backend())->functions()->pack;
    bool qkvC4 = _isC4(qkvTensor);
    bool gateC4 = _isC4(gateTensor);
    bool betaC4 = _isC4(betaTensor);
    const bool outputC4 = _isC4(outTensor);

    auto core = static_cast<CPUBackend*>(backend())->functions();
    const int tokenCount = B * L;
    if (qkvC4) {
        int offsets[2] = {tokenCount, tokenCount};
        core->MNNUnpackCUnit(reinterpret_cast<float*>(mQKVUnpacked->host<int8_t>()),
                             reinterpret_cast<const float*>(qkvPtr), tokenCount, D, offsets);
        qkvPtr = mQKVUnpacked->host<int8_t>();
        qkvC4 = false;
    }
    if (gateC4) {
        int offsets[2] = {tokenCount, H};
        core->MNNUnpackCUnitTranspose(reinterpret_cast<float*>(mGateUnpacked->host<int8_t>()),
                                      reinterpret_cast<const float*>(gatePtr), tokenCount, H, offsets);
        gatePtr = mGateUnpacked->host<int8_t>();
        gateC4 = false;
    }
    if (betaC4) {
        int offsets[2] = {tokenCount, H};
        core->MNNUnpackCUnitTranspose(reinterpret_cast<float*>(mBetaUnpacked->host<int8_t>()),
                                      reinterpret_cast<const float*>(betaPtr), tokenCount, H, offsets);
        betaPtr = mBetaUnpacked->host<int8_t>();
        betaC4 = false;
    }
    int8_t* computeOutputPtr = outputC4 ? mOutputUnpacked->host<int8_t>() : outPtr;

    // Get pre-allocated buffers
    int8_t* convPadded = mConvPadded->host<int8_t>();
    int8_t* convOut = mConvOut->host<int8_t>();
    int8_t* convStatePtr = mStateCache->mConvState->host<int8_t>();

    // ─── Step 1: Depthwise Conv1D + SiLU (multi-threaded across B×D channels) ───
    const int totalLen = convStateSize + L;
    const int totalChannels = B * D;
    int threadNum = static_cast<CPUBackend*>(backend())->threadNumber();

    // fp16 path uses per-thread fp32 temp buffers for vectorized Conv1D + SiLu
    float* convFp32Base = (bytes == 2) ? mConvFp32Buf->host<float>() : nullptr;

    MNN_CONCURRENCY_BEGIN(tId, threadNum) {
        // Per-thread fp32 buffers (only used for fp16 path)
        float* fp32Padded = (bytes == 2) ? convFp32Base + (int)tId * (totalLen + L) : nullptr;
        float* fp32Out = (bytes == 2) ? fp32Padded + totalLen : nullptr;

        for (int idx = (int)tId; idx < totalChannels; idx += threadNum) {
            int d = idx % D;

            // 1a. Build padded input: cat(convState, qkv) for this channel
            int8_t* padded = convPadded + idx * totalLen * bytes;
            const int8_t* stateChannel = convStatePtr + idx * convStateSize * bytes;
            ::memcpy(padded, stateChannel, convStateSize * bytes);
            if (!qkvC4) {
                ::memcpy(padded + convStateSize * bytes, qkvPtr + idx * L * bytes, L * bytes);
            } else {
                for (int l = 0; l < L; ++l) {
                    _writeElement(padded, convStateSize + l,
                                  _readQKV(qkvPtr, true, idx / D, d, l, B, D, L, bytes, pack), bytes);
                }
            }

            // 1b. Save conv state first (before we overwrite padded)
            const int8_t* newState = padded + (totalLen - convStateSize) * bytes;
            int8_t* dstState = convStatePtr + idx * convStateSize * bytes;
            ::memcpy(dstState, newState, convStateSize * bytes);

            // 1c. Conv1D + SiLU
            const int8_t* weight = convWPtr + d * K_conv * bytes;
            int8_t* out = convOut + idx * L * bytes;

            if (bytes == 2) {
                // fp16 path: convert to fp32, compute Conv1D + SiLu vectorized, convert back
                auto coreFn = static_cast<CPUBackend*>(backend())->functions();
                coreFn->MNNLowpToFp32((const int16_t*)padded, fp32Padded, totalLen);
                float w0 = fp32Padded[0]; // dummy, will read weights separately
#ifdef __aarch64__
                w0 = (float)((__fp16*)weight)[0];
                float w1 = (float)((__fp16*)weight)[1];
                float w2 = (float)((__fp16*)weight)[2];
                float w3 = (float)((__fp16*)weight)[3];
#else
                float w1 = 0, w2 = 0, w3 = 0;
#endif
                if (K_conv == 4) {
                    int l = 0;
                    for (; l + 3 < L; l += 4) {
                        fp32Padded[l] = fp32Padded[l] * w0 + fp32Padded[l + 1] * w1 + fp32Padded[l + 2] * w2 +
                                        fp32Padded[l + 3] * w3;
                        fp32Padded[l + 1] = fp32Padded[l + 1] * w0 + fp32Padded[l + 2] * w1 + fp32Padded[l + 3] * w2 +
                                            fp32Padded[l + 4] * w3;
                        fp32Padded[l + 2] = fp32Padded[l + 2] * w0 + fp32Padded[l + 3] * w1 + fp32Padded[l + 4] * w2 +
                                            fp32Padded[l + 5] * w3;
                        fp32Padded[l + 3] = fp32Padded[l + 3] * w0 + fp32Padded[l + 4] * w1 + fp32Padded[l + 5] * w2 +
                                            fp32Padded[l + 6] * w3;
                    }
                    for (; l < L; ++l) {
                        fp32Padded[l] = fp32Padded[l] * w0 + fp32Padded[l + 1] * w1 + fp32Padded[l + 2] * w2 +
                                        fp32Padded[l + 3] * w3;
                    }
                } else {
                    for (int l = 0; l < L; ++l) {
                        float sum = 0.0f;
                        for (int k = 0; k < K_conv; ++k) {
                            float wk = _readElement(weight, k, bytes);
                            sum += fp32Padded[l + k] * wk;
                        }
                        fp32Padded[l] = sum;
                    }
                }
                MNNSiLu(fp32Out, fp32Padded, L);
                coreFn->MNNFp32ToLowp(fp32Out, (int16_t*)out, L);
            } else {
                // fp32 path: direct compute
                float* fPadded = (float*)padded;
                if (K_conv == 4) {
                    float w0 = ((float*)weight)[0], w1 = ((float*)weight)[1];
                    float w2 = ((float*)weight)[2], w3 = ((float*)weight)[3];
                    int l = 0;
                    for (; l + 3 < L; l += 4) {
                        fPadded[l] = fPadded[l] * w0 + fPadded[l + 1] * w1 + fPadded[l + 2] * w2 + fPadded[l + 3] * w3;
                        fPadded[l + 1] =
                            fPadded[l + 1] * w0 + fPadded[l + 2] * w1 + fPadded[l + 3] * w2 + fPadded[l + 4] * w3;
                        fPadded[l + 2] =
                            fPadded[l + 2] * w0 + fPadded[l + 3] * w1 + fPadded[l + 4] * w2 + fPadded[l + 5] * w3;
                        fPadded[l + 3] =
                            fPadded[l + 3] * w0 + fPadded[l + 4] * w1 + fPadded[l + 5] * w2 + fPadded[l + 6] * w3;
                    }
                    for (; l < L; ++l) {
                        fPadded[l] = fPadded[l] * w0 + fPadded[l + 1] * w1 + fPadded[l + 2] * w2 + fPadded[l + 3] * w3;
                    }
                } else {
                    for (int l = 0; l < L; ++l) {
                        float sum = 0.0f;
                        for (int k = 0; k < K_conv; ++k)
                            sum += fPadded[l + k] * ((float*)weight)[k];
                        fPadded[l] = sum;
                    }
                }
                MNNSiLu((float*)out, fPadded, L);
            }
        }
    }
    MNN_CONCURRENCY_END();

    // ─── Step 1.5: Batch exp(gate) ───
    // Decay buffer is always fp32. Convert gate to fp32 if needed, then MNNExp.
    float* decayPtr = mDecayBuf->host<float>();
    const int gateTotalSize = B * L * H;
    if (bytes == 4 && !gateC4) {
        float expOffset[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        MNNExp(decayPtr, (const float*)gatePtr, expOffset, gateTotalSize);
    } else {
        // Packed input and fp16 both use scalar reads. Gate is small: B*L*H.
        for (int b = 0; b < B; ++b) {
            for (int l = 0; l < L; ++l) {
                for (int h = 0; h < H; ++h) {
                    decayPtr[(b * L + l) * H + h] =
                        expf(_readTokenChannel(gatePtr, gateC4, b, l, h, B, L, H, bytes, pack));
                }
            }
        }
    }

    // ─── Steps 2-5 fused: Split + L2Norm + Scale + Gated Delta Rule ───
    const float qScale = 1.0f / sqrtf((float)d_k);
    auto gcore = core;
    int8_t* rnnStatePtr = mStateCache->mRecurrentState->host<int8_t>();

    const int totalHeads = B * H;

#ifdef __aarch64__
    if (bytes == 4 && L >= 128 && !betaC4 && mChunkScratchBuf.get() != nullptr && (d_v % 16 == 0) && (d_k % 4 == 0)) {
        constexpr int kChunk = 16;
        constexpr int kMaxChunk = 32;
        const size_t perThrFloats = static_cast<size_t>(L) * (2 * d_k + d_v) + static_cast<size_t>(3 * kMaxChunk) * d_v;
        float* scratchBase = mChunkScratchBuf->host<float>();
        std::atomic<int> nextChunkHead(0);
        auto* pNextChunkHead = &nextChunkHead;

        MNN_CONCURRENCY_BEGIN(tId, threadNum) {
            float* thrPtr = scratchBase + static_cast<size_t>(tId) * perThrFloats;
            float* qAll = thrPtr;
            float* kAll = qAll + static_cast<size_t>(L) * d_k;
            float* vAll = kAll + static_cast<size_t>(L) * d_k;
            float* ukChunk = vAll + static_cast<size_t>(L) * d_v;
            float* uqChunk = ukChunk + static_cast<size_t>(kMaxChunk) * d_v;
            float* deltaChunk = uqChunk + static_cast<size_t>(kMaxChunk) * d_v;
            alignas(64) float kkMat[kMaxChunk * kMaxChunk];
            alignas(64) float qkMat[kMaxChunk * kMaxChunk];
            alignas(64) float gammaAfter[kMaxChunk];

            for (;;) {
                const int idx = pNextChunkHead->fetch_add(1, std::memory_order_relaxed);
                if (idx >= totalHeads) {
                    break;
                }
                const int b = idx / H;
                const int h = idx % H;
                const int k_head = h / gqa_factor;

                float* stateF = reinterpret_cast<float*>(rnnStatePtr) + static_cast<size_t>(idx) * d_k * d_v;
                const float* convBaseF = reinterpret_cast<const float*>(convOut) + static_cast<size_t>(b) * D * L;
                const float* qBaseF = convBaseF + static_cast<size_t>(k_head) * d_k * L;
                const float* kBaseF = convBaseF + static_cast<size_t>(key_dim + k_head * d_k) * L;
                const float* vBaseF = convBaseF + static_cast<size_t>(2 * key_dim + h * d_v) * L;

                auto transposeDimL = [&](const float* srcDimL, float* dstLDim, int dim) {
                    int i = 0;
                    for (; i + 4 <= dim; i += 4) {
                        const float* r0 = srcDimL + static_cast<size_t>(i + 0) * L;
                        const float* r1 = srcDimL + static_cast<size_t>(i + 1) * L;
                        const float* r2 = srcDimL + static_cast<size_t>(i + 2) * L;
                        const float* r3 = srcDimL + static_cast<size_t>(i + 3) * L;
                        int t = 0;
                        for (; t + 4 <= L; t += 4) {
                            float32x4_t v0 = vld1q_f32(r0 + t);
                            float32x4_t v1 = vld1q_f32(r1 + t);
                            float32x4_t v2 = vld1q_f32(r2 + t);
                            float32x4_t v3 = vld1q_f32(r3 + t);
                            float32x4x2_t t01 = vtrnq_f32(v0, v1);
                            float32x4x2_t t23 = vtrnq_f32(v2, v3);
                            vst1q_f32(dstLDim + static_cast<size_t>(t + 0) * dim + i,
                                      vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
                            vst1q_f32(dstLDim + static_cast<size_t>(t + 1) * dim + i,
                                      vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
                            vst1q_f32(dstLDim + static_cast<size_t>(t + 2) * dim + i,
                                      vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
                            vst1q_f32(dstLDim + static_cast<size_t>(t + 3) * dim + i,
                                      vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
                        }
                        for (; t < L; ++t) {
                            float* d = dstLDim + static_cast<size_t>(t) * dim + i;
                            d[0] = r0[t];
                            d[1] = r1[t];
                            d[2] = r2[t];
                            d[3] = r3[t];
                        }
                    }
                    for (; i < dim; ++i) {
                        const float* r = srcDimL + static_cast<size_t>(i) * L;
                        for (int t = 0; t < L; ++t)
                            dstLDim[static_cast<size_t>(t) * dim + i] = r[t];
                    }
                };

                transposeDimL(qBaseF, qAll, d_k);
                transposeDimL(kBaseF, kAll, d_k);
                transposeDimL(vBaseF, vAll, d_v);

                for (int t = 0; t < L; ++t) {
                    float* qt = qAll + static_cast<size_t>(t) * d_k;
                    float* kt = kAll + static_cast<size_t>(t) * d_k;
                    if (useL2Norm) {
                        float32x4_t qs = vdupq_n_f32(0.0f), ks = vdupq_n_f32(0.0f);
                        for (int i = 0; i < d_k; i += 4) {
                            float32x4_t qv = vld1q_f32(qt + i);
                            float32x4_t kv = vld1q_f32(kt + i);
                            qs = vfmaq_f32(qs, qv, qv);
                            ks = vfmaq_f32(ks, kv, kv);
                        }
                        float32x4_t vqs = vdupq_n_f32(qScale / sqrtf(vaddvq_f32(qs) + 1e-6f));
                        float32x4_t vks = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(ks) + 1e-6f));
                        for (int i = 0; i < d_k; i += 4) {
                            vst1q_f32(qt + i, vmulq_f32(vld1q_f32(qt + i), vqs));
                            vst1q_f32(kt + i, vmulq_f32(vld1q_f32(kt + i), vks));
                        }
                    } else {
                        float32x4_t vqs = vdupq_n_f32(qScale);
                        for (int i = 0; i < d_k; i += 4) {
                            vst1q_f32(qt + i, vmulq_f32(vld1q_f32(qt + i), vqs));
                        }
                    }
                }

                bool stateZero = true;
                for (int i = 0; i < d_k * d_v; i += 4) {
                    uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(stateF + i));
                    if (vmaxvq_u32(u) != 0) {
                        stateZero = false;
                        break;
                    }
                }

                const float* betaBaseF = reinterpret_cast<const float*>(betaPtr) + static_cast<size_t>(b) * L * H + h;
                const float* decayBaseF = decayPtr + static_cast<size_t>(b) * L * H + h;
                float* outBaseF = reinterpret_cast<float*>(computeOutputPtr) + static_cast<size_t>(b) * L * H * d_v +
                                  static_cast<size_t>(h) * d_v;
                const size_t outStep = static_cast<size_t>(H) * d_v;

                for (int t0 = 0; t0 < L; t0 += kChunk) {
                    const int C = std::min(kChunk, L - t0);
                    const float* qC = qAll + static_cast<size_t>(t0) * d_k;
                    const float* kC = kAll + static_cast<size_t>(t0) * d_k;
                    const float* vC = vAll + static_cast<size_t>(t0) * d_v;

                    if (stateZero) {
                        ::memset(ukChunk, 0, static_cast<size_t>(C) * d_v * sizeof(float));
                        ::memset(uqChunk, 0, static_cast<size_t>(C) * d_v * sizeof(float));
                    } else {
                        for (int dv0 = 0; dv0 < d_v; dv0 += 16) {
                            int tc = 0;
                            for (; tc + 2 <= C; tc += 2) {
                                float32x4_t uk00 = vdupq_n_f32(0.0f), uk01 = vdupq_n_f32(0.0f),
                                            uk02 = vdupq_n_f32(0.0f), uk03 = vdupq_n_f32(0.0f);
                                float32x4_t uk10 = vdupq_n_f32(0.0f), uk11 = vdupq_n_f32(0.0f),
                                            uk12 = vdupq_n_f32(0.0f), uk13 = vdupq_n_f32(0.0f);
                                float32x4_t uq00 = vdupq_n_f32(0.0f), uq01 = vdupq_n_f32(0.0f),
                                            uq02 = vdupq_n_f32(0.0f), uq03 = vdupq_n_f32(0.0f);
                                float32x4_t uq10 = vdupq_n_f32(0.0f), uq11 = vdupq_n_f32(0.0f),
                                            uq12 = vdupq_n_f32(0.0f), uq13 = vdupq_n_f32(0.0f);
                                const float* k0p = kC + tc * d_k;
                                const float* k1p = kC + (tc + 1) * d_k;
                                const float* q0p = qC + tc * d_k;
                                const float* q1p = qC + (tc + 1) * d_k;
                                for (int i = 0; i < d_k; ++i) {
                                    const float* sr = stateF + static_cast<size_t>(i) * d_v + dv0;
                                    float32x4_t s0 = vld1q_f32(sr + 0), s1 = vld1q_f32(sr + 4), s2 = vld1q_f32(sr + 8),
                                                s3 = vld1q_f32(sr + 12);
                                    float32x4_t kv0 = vdupq_n_f32(k0p[i]), kv1 = vdupq_n_f32(k1p[i]);
                                    float32x4_t qv0 = vdupq_n_f32(q0p[i]), qv1 = vdupq_n_f32(q1p[i]);
                                    uk00 = vfmaq_f32(uk00, s0, kv0);
                                    uk01 = vfmaq_f32(uk01, s1, kv0);
                                    uk02 = vfmaq_f32(uk02, s2, kv0);
                                    uk03 = vfmaq_f32(uk03, s3, kv0);
                                    uk10 = vfmaq_f32(uk10, s0, kv1);
                                    uk11 = vfmaq_f32(uk11, s1, kv1);
                                    uk12 = vfmaq_f32(uk12, s2, kv1);
                                    uk13 = vfmaq_f32(uk13, s3, kv1);
                                    uq00 = vfmaq_f32(uq00, s0, qv0);
                                    uq01 = vfmaq_f32(uq01, s1, qv0);
                                    uq02 = vfmaq_f32(uq02, s2, qv0);
                                    uq03 = vfmaq_f32(uq03, s3, qv0);
                                    uq10 = vfmaq_f32(uq10, s0, qv1);
                                    uq11 = vfmaq_f32(uq11, s1, qv1);
                                    uq12 = vfmaq_f32(uq12, s2, qv1);
                                    uq13 = vfmaq_f32(uq13, s3, qv1);
                                }
                                float* dk0 = ukChunk + tc * d_v + dv0;
                                float* dk1 = ukChunk + (tc + 1) * d_v + dv0;
                                float* dq0 = uqChunk + tc * d_v + dv0;
                                float* dq1 = uqChunk + (tc + 1) * d_v + dv0;
                                vst1q_f32(dk0 + 0, uk00);
                                vst1q_f32(dk0 + 4, uk01);
                                vst1q_f32(dk0 + 8, uk02);
                                vst1q_f32(dk0 + 12, uk03);
                                vst1q_f32(dk1 + 0, uk10);
                                vst1q_f32(dk1 + 4, uk11);
                                vst1q_f32(dk1 + 8, uk12);
                                vst1q_f32(dk1 + 12, uk13);
                                vst1q_f32(dq0 + 0, uq00);
                                vst1q_f32(dq0 + 4, uq01);
                                vst1q_f32(dq0 + 8, uq02);
                                vst1q_f32(dq0 + 12, uq03);
                                vst1q_f32(dq1 + 0, uq10);
                                vst1q_f32(dq1 + 4, uq11);
                                vst1q_f32(dq1 + 8, uq12);
                                vst1q_f32(dq1 + 12, uq13);
                            }
                            for (; tc < C; ++tc) {
                                float32x4_t uk0 = vdupq_n_f32(0.0f), uk1 = vdupq_n_f32(0.0f), uk2 = vdupq_n_f32(0.0f),
                                            uk3 = vdupq_n_f32(0.0f);
                                float32x4_t uq0 = vdupq_n_f32(0.0f), uq1 = vdupq_n_f32(0.0f), uq2 = vdupq_n_f32(0.0f),
                                            uq3 = vdupq_n_f32(0.0f);
                                const float* kp = kC + tc * d_k;
                                const float* qp = qC + tc * d_k;
                                for (int i = 0; i < d_k; ++i) {
                                    const float* sr = stateF + static_cast<size_t>(i) * d_v + dv0;
                                    float32x4_t kv = vdupq_n_f32(kp[i]), qv = vdupq_n_f32(qp[i]);
                                    uk0 = vfmaq_f32(uk0, vld1q_f32(sr + 0), kv);
                                    uk1 = vfmaq_f32(uk1, vld1q_f32(sr + 4), kv);
                                    uk2 = vfmaq_f32(uk2, vld1q_f32(sr + 8), kv);
                                    uk3 = vfmaq_f32(uk3, vld1q_f32(sr + 12), kv);
                                    uq0 = vfmaq_f32(uq0, vld1q_f32(sr + 0), qv);
                                    uq1 = vfmaq_f32(uq1, vld1q_f32(sr + 4), qv);
                                    uq2 = vfmaq_f32(uq2, vld1q_f32(sr + 8), qv);
                                    uq3 = vfmaq_f32(uq3, vld1q_f32(sr + 12), qv);
                                }
                                float* dk0 = ukChunk + tc * d_v + dv0;
                                float* dq0 = uqChunk + tc * d_v + dv0;
                                vst1q_f32(dk0 + 0, uk0);
                                vst1q_f32(dk0 + 4, uk1);
                                vst1q_f32(dk0 + 8, uk2);
                                vst1q_f32(dk0 + 12, uk3);
                                vst1q_f32(dq0 + 0, uq0);
                                vst1q_f32(dq0 + 4, uq1);
                                vst1q_f32(dq0 + 8, uq2);
                                vst1q_f32(dq0 + 12, uq3);
                            }
                        }
                    }

                    for (int t = 0; t < C; ++t) {
                        const float* kt = kC + t * d_k;
                        const float* qt = qC + t * d_k;
                        for (int s = 0; s <= t; ++s) {
                            const float* ks = kC + s * d_k;
                            float32x4_t accKK = vdupq_n_f32(0.0f), accQK = vdupq_n_f32(0.0f);
                            for (int i = 0; i < d_k; i += 4) {
                                float32x4_t vks = vld1q_f32(ks + i);
                                if (s < t)
                                    accKK = vfmaq_f32(accKK, vld1q_f32(kt + i), vks);
                                accQK = vfmaq_f32(accQK, vld1q_f32(qt + i), vks);
                            }
                            if (s < t)
                                kkMat[t * kMaxChunk + s] = vaddvq_f32(accKK);
                            qkMat[t * kMaxChunk + s] = vaddvq_f32(accQK);
                        }
                    }

                    float prod0 = 1.0f;
                    for (int t = 0; t < C; ++t) {
                        const float g_t = decayBaseF[static_cast<size_t>(t0 + t) * H];
                        const float beta_t = betaBaseF[static_cast<size_t>(t0 + t) * H];
                        prod0 *= g_t;
                        for (int s = 0; s < t; ++s)
                            gammaAfter[s] *= g_t;
                        gammaAfter[t] = 1.0f;

                        const float* uk_t = ukChunk + t * d_v;
                        const float* uq_t = uqChunk + t * d_v;
                        const float* vt = vC + t * d_v;
                        float* del_t = deltaChunk + t * d_v;
                        float* out_t = outBaseF + static_cast<size_t>(t0 + t) * outStep;

                        float32x4_t vG0 = vdupq_n_f32(prod0);
                        float32x4_t vBeta = vdupq_n_f32(beta_t);
                        float32x4_t vQKt = vdupq_n_f32(qkMat[t * kMaxChunk + t]);

                        for (int dv0 = 0; dv0 < d_v; dv0 += 16) {
                            float32x4_t vp0 = vmulq_f32(vG0, vld1q_f32(uk_t + dv0 + 0));
                            float32x4_t vp1 = vmulq_f32(vG0, vld1q_f32(uk_t + dv0 + 4));
                            float32x4_t vp2 = vmulq_f32(vG0, vld1q_f32(uk_t + dv0 + 8));
                            float32x4_t vp3 = vmulq_f32(vG0, vld1q_f32(uk_t + dv0 + 12));

                            float32x4_t vo0 = vmulq_f32(vG0, vld1q_f32(uq_t + dv0 + 0));
                            float32x4_t vo1 = vmulq_f32(vG0, vld1q_f32(uq_t + dv0 + 4));
                            float32x4_t vo2 = vmulq_f32(vG0, vld1q_f32(uq_t + dv0 + 8));
                            float32x4_t vo3 = vmulq_f32(vG0, vld1q_f32(uq_t + dv0 + 12));

                            for (int s = 0; s < t; ++s) {
                                const float gAfter = gammaAfter[s];
                                float32x4_t aKK = vdupq_n_f32(gAfter * kkMat[t * kMaxChunk + s]);
                                float32x4_t aQK = vdupq_n_f32(gAfter * qkMat[t * kMaxChunk + s]);
                                const float* ds = deltaChunk + s * d_v + dv0;
                                float32x4_t d0 = vld1q_f32(ds + 0), d1 = vld1q_f32(ds + 4), d2 = vld1q_f32(ds + 8),
                                            d3 = vld1q_f32(ds + 12);
                                vp0 = vfmaq_f32(vp0, d0, aKK);
                                vp1 = vfmaq_f32(vp1, d1, aKK);
                                vp2 = vfmaq_f32(vp2, d2, aKK);
                                vp3 = vfmaq_f32(vp3, d3, aKK);
                                vo0 = vfmaq_f32(vo0, d0, aQK);
                                vo1 = vfmaq_f32(vo1, d1, aQK);
                                vo2 = vfmaq_f32(vo2, d2, aQK);
                                vo3 = vfmaq_f32(vo3, d3, aQK);
                            }

                            float32x4_t dl0 = vmulq_f32(vBeta, vsubq_f32(vld1q_f32(vt + dv0 + 0), vp0));
                            float32x4_t dl1 = vmulq_f32(vBeta, vsubq_f32(vld1q_f32(vt + dv0 + 4), vp1));
                            float32x4_t dl2 = vmulq_f32(vBeta, vsubq_f32(vld1q_f32(vt + dv0 + 8), vp2));
                            float32x4_t dl3 = vmulq_f32(vBeta, vsubq_f32(vld1q_f32(vt + dv0 + 12), vp3));

                            vst1q_f32(del_t + dv0 + 0, dl0);
                            vst1q_f32(del_t + dv0 + 4, dl1);
                            vst1q_f32(del_t + dv0 + 8, dl2);
                            vst1q_f32(del_t + dv0 + 12, dl3);

                            vst1q_f32(out_t + dv0 + 0, vfmaq_f32(vo0, dl0, vQKt));
                            vst1q_f32(out_t + dv0 + 4, vfmaq_f32(vo1, dl1, vQKt));
                            vst1q_f32(out_t + dv0 + 8, vfmaq_f32(vo2, dl2, vQKt));
                            vst1q_f32(out_t + dv0 + 12, vfmaq_f32(vo3, dl3, vQKt));
                        }
                    }

                    for (int s = 0; s < C - 1; ++s) {
                        float32x4_t vga = vdupq_n_f32(gammaAfter[s]);
                        float* ds = deltaChunk + s * d_v;
                        for (int dv0 = 0; dv0 < d_v; dv0 += 4) {
                            vst1q_f32(ds + dv0, vmulq_f32(vld1q_f32(ds + dv0), vga));
                        }
                    }
                    const float32x4_t vProd0 = vdupq_n_f32(prod0);
                    for (int dv0 = 0; dv0 < d_v; dv0 += 16) {
                        int i = 0;
                        for (; i + 2 <= d_k; i += 2) {
                            float* sr0 = stateF + static_cast<size_t>(i) * d_v + dv0;
                            float* sr1 = stateF + static_cast<size_t>(i + 1) * d_v + dv0;
                            float32x4_t a00, a01, a02, a03, a10, a11, a12, a13;
                            if (stateZero) {
                                a00 = vdupq_n_f32(0.0f);
                                a01 = vdupq_n_f32(0.0f);
                                a02 = vdupq_n_f32(0.0f);
                                a03 = vdupq_n_f32(0.0f);
                                a10 = vdupq_n_f32(0.0f);
                                a11 = vdupq_n_f32(0.0f);
                                a12 = vdupq_n_f32(0.0f);
                                a13 = vdupq_n_f32(0.0f);
                            } else {
                                a00 = vmulq_f32(vProd0, vld1q_f32(sr0 + 0));
                                a01 = vmulq_f32(vProd0, vld1q_f32(sr0 + 4));
                                a02 = vmulq_f32(vProd0, vld1q_f32(sr0 + 8));
                                a03 = vmulq_f32(vProd0, vld1q_f32(sr0 + 12));
                                a10 = vmulq_f32(vProd0, vld1q_f32(sr1 + 0));
                                a11 = vmulq_f32(vProd0, vld1q_f32(sr1 + 4));
                                a12 = vmulq_f32(vProd0, vld1q_f32(sr1 + 8));
                                a13 = vmulq_f32(vProd0, vld1q_f32(sr1 + 12));
                            }
                            for (int s = 0; s < C; ++s) {
                                const float* ks = kC + s * d_k;
                                const float* ds = deltaChunk + s * d_v + dv0;
                                float32x4_t d0 = vld1q_f32(ds + 0), d1 = vld1q_f32(ds + 4), d2 = vld1q_f32(ds + 8),
                                            d3 = vld1q_f32(ds + 12);
                                float32x4_t k0 = vdupq_n_f32(ks[i]), k1 = vdupq_n_f32(ks[i + 1]);
                                a00 = vfmaq_f32(a00, d0, k0);
                                a01 = vfmaq_f32(a01, d1, k0);
                                a02 = vfmaq_f32(a02, d2, k0);
                                a03 = vfmaq_f32(a03, d3, k0);
                                a10 = vfmaq_f32(a10, d0, k1);
                                a11 = vfmaq_f32(a11, d1, k1);
                                a12 = vfmaq_f32(a12, d2, k1);
                                a13 = vfmaq_f32(a13, d3, k1);
                            }
                            vst1q_f32(sr0 + 0, a00);
                            vst1q_f32(sr0 + 4, a01);
                            vst1q_f32(sr0 + 8, a02);
                            vst1q_f32(sr0 + 12, a03);
                            vst1q_f32(sr1 + 0, a10);
                            vst1q_f32(sr1 + 4, a11);
                            vst1q_f32(sr1 + 8, a12);
                            vst1q_f32(sr1 + 12, a13);
                        }
                        for (; i < d_k; ++i) {
                            float* sr0 = stateF + static_cast<size_t>(i) * d_v + dv0;
                            float32x4_t a0 = stateZero ? vdupq_n_f32(0.0f) : vmulq_f32(vProd0, vld1q_f32(sr0 + 0));
                            float32x4_t a1 = stateZero ? vdupq_n_f32(0.0f) : vmulq_f32(vProd0, vld1q_f32(sr0 + 4));
                            float32x4_t a2 = stateZero ? vdupq_n_f32(0.0f) : vmulq_f32(vProd0, vld1q_f32(sr0 + 8));
                            float32x4_t a3 = stateZero ? vdupq_n_f32(0.0f) : vmulq_f32(vProd0, vld1q_f32(sr0 + 12));
                            for (int s = 0; s < C; ++s) {
                                const float* ds = deltaChunk + s * d_v + dv0;
                                float32x4_t k0 = vdupq_n_f32(kC[s * d_k + i]);
                                a0 = vfmaq_f32(a0, vld1q_f32(ds + 0), k0);
                                a1 = vfmaq_f32(a1, vld1q_f32(ds + 4), k0);
                                a2 = vfmaq_f32(a2, vld1q_f32(ds + 8), k0);
                                a3 = vfmaq_f32(a3, vld1q_f32(ds + 12), k0);
                            }
                            vst1q_f32(sr0 + 0, a0);
                            vst1q_f32(sr0 + 4, a1);
                            vst1q_f32(sr0 + 8, a2);
                            vst1q_f32(sr0 + 12, a3);
                        }
                    }
                    stateZero = false;
                }
            }
        }
        MNN_CONCURRENCY_END();
        if (outputC4) {
            int offsets[2] = {d_v, tokenCount * H};
            core->MNNPackCUnitTranspose(reinterpret_cast<float*>(outPtr),
                                        reinterpret_cast<const float*>(computeOutputPtr), tokenCount * H, d_v, offsets);
        }
        return;
    }
#endif
    int8_t* threadBufBase = mThreadLocalBuf->host<int8_t>();
    // Prefill uses fused kernel (only first 2*dk+dv touched); the per-thread
    // stride must match the allocation (2*dk+3*dv native + 2*dk fp32 scratch).
    const int perThreadBytes = (2 * d_k + 3 * d_v) * bytes + 2 * d_k * (int)sizeof(float);
    // Heads are grabbed dynamically, as in decode: a static split leaves the fast cores of a big/little CPU
    // waiting for the slow ones. Each head owns its state and output, so the order does not change results.
    std::atomic<int> nextHead(0);
    auto* pNextHead = &nextHead;

    MNN_CONCURRENCY_BEGIN(tId, threadNum) {
        int8_t* tBuf = threadBufBase + (int)tId * perThreadBytes;
        // Local buffers in native format (fp16 or fp32)
        int8_t* q_local = tBuf;
        int8_t* k_local = tBuf + d_k * bytes;
        int8_t* v_local = tBuf + 2 * d_k * bytes;

        for (;;) {
            const int idx = pNextHead->fetch_add(1, std::memory_order_relaxed);
            if (idx >= totalHeads) {
                break;
            }
            int b = idx / H;
            int h = idx % H;
            int k_head = h / gqa_factor;

            int8_t* state = rnnStatePtr + idx * d_k * d_v * bytes;
            const int8_t* convBase = convOut + b * D * L * bytes;

            // Pre-compute base pointers for this head's channels
            const int8_t* qBase = convBase + k_head * d_k * L * bytes;
            const int8_t* kBase = convBase + (key_dim + k_head * d_k) * L * bytes;
            const int8_t* vBase = convBase + (2 * key_dim + h * d_v) * L * bytes;

            for (int t = 0; t < L; ++t) {
                // ── Step 2: Extract q_t, k_t, v_t from convOut (strided access) ──
                for (int i = 0; i < d_k; ++i) {
                    float qv = _readElement(qBase, i * L + t, bytes);
                    float kv = _readElement(kBase, i * L + t, bytes);
                    _writeElement(q_local, i, qv, bytes);
                    _writeElement(k_local, i, kv, bytes);
                }
                for (int i = 0; i < d_v; ++i) {
                    float vv = _readElement(vBase, i * L + t, bytes);
                    _writeElement(v_local, i, vv, bytes);
                }

                // ── Step 3+4: L2 Normalization + Scale, plus dot(k, q) ──
                float kq = 0.0f;
                if (bytes == 4) {
                    kq = gcore->MNNNormalizeQKAndDot(reinterpret_cast<float*>(q_local),
                                                     reinterpret_cast<float*>(k_local), qScale, useL2Norm, d_k);
                } else if (useL2Norm) {
                    const float eps = 1e-6f;
                    float qSumSq = 0.0f, kSumSq = 0.0f;
                    for (int i = 0; i < d_k; ++i) {
                        float qi = _readElement(q_local, i, bytes);
                        float ki = _readElement(k_local, i, bytes);
                        qSumSq += qi * qi;
                        kSumSq += ki * ki;
                    }
                    float qNormScale = qScale / sqrtf(qSumSq + eps);
                    float kInvNorm = 1.0f / sqrtf(kSumSq + eps);
                    for (int i = 0; i < d_k; ++i) {
                        _writeElement(q_local, i, _readElement(q_local, i, bytes) * qNormScale, bytes);
                        _writeElement(k_local, i, _readElement(k_local, i, bytes) * kInvNorm, bytes);
                    }
                } else {
                    for (int i = 0; i < d_k; ++i) {
                        _writeElement(q_local, i, _readElement(q_local, i, bytes) * qScale, bytes);
                    }
                }

                // ── Step 5: Gated Delta Rule recurrence ──
                float decay = decayPtr[b * L * H + t * H + h];
                float beta_t = _readTokenChannel(betaPtr, betaC4, b, t, h, B, L, H, bytes, pack);

                if (bytes != 4) {
                    for (int i = 0; i < d_k; ++i) {
                        kq += _readElement(k_local, i, bytes) * _readElement(q_local, i, bytes);
                    }
                }

                // out_t is written; state S is updated in-place.
                int8_t* o_t = computeOutputPtr + ((b * L + t) * H * d_v + h * d_v) * bytes;
                gcore->MNNFusedGatedDelta((float*)state, (float*)k_local, (float*)q_local, (float*)v_local, (float*)o_t,
                                          decay, beta_t, kq, d_k, d_v);
            } // end timestep
        } // end head
    }
    MNN_CONCURRENCY_END();
    if (outputC4) {
        int offsets[2] = {d_v, tokenCount * H};
        core->MNNPackCUnitTranspose(reinterpret_cast<float*>(outPtr), reinterpret_cast<const float*>(computeOutputPtr),
                                    tokenCount * H, d_v, offsets);
    }
}

void CPULinearAttention::gated_delta_rule_decode(const std::vector<Tensor*>& inputs,
                                                 const std::vector<Tensor*>& outputs) const {
    auto qkvTensor = inputs[0];
    auto gateTensor = inputs[1];
    auto betaTensor = inputs[2];
    auto convWTensor = inputs[3];
    auto outTensor = outputs[0];

    const int8_t* qkvPtr = qkvTensor->host<int8_t>();
    const int8_t* gatePtr = gateTensor->host<int8_t>();
    const int8_t* betaPtr = betaTensor->host<int8_t>();
    const int8_t* convWPtr = convWTensor->host<int8_t>();
    int8_t* outPtr = outTensor->host<int8_t>();

    int B = 0, D = 0, L = 0;
    _linearAttentionDims(qkvTensor, B, D, L);
    // L == 1 guaranteed
    const int H_k = mNumKHeads;
    const int H_v = mNumVHeads;
    const int d_k = mHeadKDim;
    const int d_v = mHeadVDim;
    const int key_dim = H_k * d_k;
    const int K_conv = convWTensor->length(2);
    const int convStateSize = K_conv - 1;
    const bool useL2Norm = mUseQKL2Norm;
    const int gqa_factor = (H_v > H_k) ? (H_v / H_k) : 1;
    const int H = H_v;
    const int bytes = mBytes;
    const int pack = static_cast<CPUBackend*>(backend())->functions()->pack;
    const bool qkvC4 = _isC4(qkvTensor);
    const bool gateC4 = _isC4(gateTensor);
    const bool betaC4 = _isC4(betaTensor);
    const bool outputC4 = _isC4(outTensor);

    auto* convOut = mConvOut->host<int8_t>();
    auto* convStatePtr = mStateCache->mConvState->host<int8_t>();

    const int threadNum = static_cast<CPUBackend*>(backend())->threadNumber();

    // ─── Single fused region: per-group Conv1D+SiLU then gated delta rule ───
    // Work item = one k_head group: its q/k conv channels plus the v channels and state update
    // of its gqa_factor v-heads. Groups own disjoint channel sets, so each conv state channel
    // is shifted exactly once. Items are grabbed dynamically: on heterogeneous P/E CPUs a
    // static equal split strands the slower E-core workers and stalls the join (measured:
    // t4->t8 scaling was flat at ~53us/layer). Numerics are assignment-independent here: all
    // threads run identical kernels and each item writes disjoint outputs.
    const float qScale = 1.0f / sqrtf((float)d_k);
    const auto gcore = static_cast<CPUBackend*>(backend())->functions();
    auto* rnnStatePtr = mStateCache->mRecurrentState->host<int8_t>();
    auto* threadBufBase = mThreadLocalBuf->host<int8_t>();
    // fp16 decode uses the fused gated-delta kernel (16-col chunks, fp32 accum,
    // single pass over S); fp32 decode keeps the legacy two-call path — the
    // fused kernel regressed FP32 decode by ~3.5% on small L=1 shapes.
    const int perThreadBytes = (2 * d_k + 3 * d_v) * bytes + 2 * d_k * (int)sizeof(float);
    const bool useFusedFp16 = bytes == 2 && gcore->MNNFusedGatedDelta != nullptr;
    const int totalGroups = B * H_k;
    std::atomic<int> nextGroup(0);
    // MNN_CONCURRENCY_BEGIN is a GCD block on Apple: captured variables are
    // const copies, so reach the counter through a pointer to keep it mutable.
    auto* pNextGroup = &nextGroup;

    // Conv1D + SiLU for one channel (global index in B*D), shifting its conv state in place.
    auto doConvChannel = [&](int ch) {
        const int d = ch % D;
        const float inputVal = _readQKV(qkvPtr, qkvC4, ch / D, d, 0, B, D, 1, bytes, pack);
        float sum = 0.0f;
        const int8_t* stateChannel = convStatePtr + (int64_t)ch * convStateSize * bytes;
        const int8_t* weight = convWPtr + d * K_conv * bytes;
        for (int k = 0; k < convStateSize; ++k) {
            sum += _readElement(stateChannel, k, bytes) * _readElement(weight, k, bytes);
        }
        sum += inputVal * _readElement(weight, convStateSize, bytes);
        const float sigmoid_val = 1.0f / (1.0f + expf(-sum));
        _writeElement(convOut, ch, sum * sigmoid_val, bytes);
        for (int k = 0; k + 1 < convStateSize; ++k) {
            _writeElement(convStatePtr + (int64_t)ch * convStateSize * bytes, k,
                          _readElement(stateChannel, k + 1, bytes), bytes);
        }
        if (convStateSize > 0) {
            _writeElement(convStatePtr + (int64_t)ch * convStateSize * bytes, convStateSize - 1, inputVal, bytes);
        }
    };

    // Conv1D + SiLU over the contiguous global channel range [ch0, ch0+n); the
    // range never straddles a batch boundary. The NEON kernel applies when the
    // new-token input x is contiguous per channel: for L=1 that holds for
    // non-C4 (index b*D+d) and for C4 only when B==1 (token stride collapses).
    const bool canFastConv = bytes == 2 && K_conv == 4 && gcore->MNNDecodeConv1DSiluK4Fp16 != nullptr &&
                             (!qkvC4 || B == 1);
    auto doConvRange = [&](int ch0, int n) {
        if (n <= 0) {
            return;
        }
        if (canFastConv) {
            const int d0 = ch0 % D;
            gcore->MNNDecodeConv1DSiluK4Fp16(
                reinterpret_cast<float*>(convStatePtr + (int64_t)ch0 * convStateSize * bytes),
                reinterpret_cast<const float*>(qkvPtr + (int64_t)(qkvC4 ? d0 : ch0) * bytes),
                reinterpret_cast<const float*>(convWPtr + (int64_t)d0 * K_conv * bytes),
                reinterpret_cast<float*>(convOut + (int64_t)ch0 * bytes), n);
            return;
        }
        for (int i = 0; i < n; ++i) {
            doConvChannel(ch0 + i);
        }
    };

    MNN_CONCURRENCY_BEGIN(tId, threadNum) {
        int8_t* tBuf = threadBufBase + (int)tId * perThreadBytes;
        int8_t* q_local = tBuf;
        int8_t* k_local = tBuf + d_k * bytes;
        int8_t* v_local = tBuf + 2 * d_k * bytes;
        int8_t* localVPred = tBuf + (2 * d_k + d_v) * bytes;
        int8_t* localDelta = tBuf + (2 * d_k + 2 * d_v) * bytes;
        float* qkFp32 = reinterpret_cast<float*>(tBuf + (2 * d_k + 3 * d_v) * bytes);

        for (;;) {
            const int g = pNextGroup->fetch_add(1, std::memory_order_relaxed);
            if (g >= totalGroups) {
                break;
            }
            const int b = g / H_k;
            const int kh = g % H_k;
            const int hBegin = kh * gqa_factor;
            const int hEnd = ALIMIN(hBegin + gqa_factor, H);
            if (hBegin >= hEnd) {
                continue;  // defensive: H_v < H_k leaves empty groups
            }

            const int chBase = b * D;
            doConvRange(chBase + kh * d_k, d_k);
            doConvRange(chBase + key_dim + kh * d_k, d_k);
            for (int hh = hBegin; hh < hEnd; ++hh) {
                doConvRange(chBase + 2 * key_dim + hh * d_v, d_v);
            }

            const int8_t* convBase = convOut + b * D * bytes;
            for (int hh = hBegin; hh < hEnd; ++hh) {
                const int idx = b * H + hh;
                int8_t* state = rnnStatePtr + (int64_t)idx * d_k * d_v * bytes;

                // L=1: conv_out is [B, D, 1], stride=1, contiguous read
                const int8_t* qBase = convBase + kh * d_k * bytes;
                const int8_t* kBase = convBase + (key_dim + kh * d_k) * bytes;
                const int8_t* vBase = convBase + (2 * key_dim + hh * d_v) * bytes;

                // ── Extract q, k, v (contiguous copy, stride=1) ──
                ::memcpy(q_local, qBase, d_k * bytes);
                ::memcpy(k_local, kBase, d_k * bytes);
                ::memcpy(v_local, vBase, d_v * bytes);

                // ── L2 Normalization + Scale, plus dot(k, q) ──
                float kq = 0.0f;
                if (bytes == 4) {
                    kq = gcore->MNNNormalizeQKAndDot(reinterpret_cast<float*>(q_local),
                                                     reinterpret_cast<float*>(k_local), qScale, useL2Norm, d_k);
                } else if (useFusedFp16) {
                    float* qf = qkFp32;
                    float* kf = qkFp32 + d_k;
                    gcore->MNNLowpToFp32(reinterpret_cast<const int16_t*>(q_local), qf, d_k);
                    gcore->MNNLowpToFp32(reinterpret_cast<const int16_t*>(k_local), kf, d_k);
                    kq = gcore->MNNNormalizeQKAndDot(qf, kf, qScale, useL2Norm, d_k);
                    gcore->MNNFp32ToLowp(qf, reinterpret_cast<int16_t*>(q_local), d_k);
                    gcore->MNNFp32ToLowp(kf, reinterpret_cast<int16_t*>(k_local), d_k);
                } else if (useL2Norm) {
                    const float eps = 1e-6f;
                    float qSumSq = 0.0f, kSumSq = 0.0f;
                    for (int i = 0; i < d_k; ++i) {
                        const float qi = _readElement(q_local, i, bytes);
                        const float ki = _readElement(k_local, i, bytes);
                        qSumSq += qi * qi;
                        kSumSq += ki * ki;
                    }
                    const float qNormScale = qScale / sqrtf(qSumSq + eps);
                    const float kInvNorm = 1.0f / sqrtf(kSumSq + eps);
                    for (int i = 0; i < d_k; ++i) {
                        _writeElement(q_local, i, _readElement(q_local, i, bytes) * qNormScale, bytes);
                        _writeElement(k_local, i, _readElement(k_local, i, bytes) * kInvNorm, bytes);
                    }
                } else {
                    for (int i = 0; i < d_k; ++i) {
                        _writeElement(q_local, i, _readElement(q_local, i, bytes) * qScale, bytes);
                    }
                }

                // ── Gated Delta Rule ──
                const float decay = expf(_readTokenChannel(gatePtr, gateC4, b, 0, hh, B, 1, H, bytes, pack));
                const float beta_t = _readTokenChannel(betaPtr, betaC4, b, 0, hh, B, 1, H, bytes, pack);

                if (useFusedFp16) {
                    // Fused: out_k/out_q + analytic correction + S update in one pass.
                    int8_t* o_t = outputC4 ? localDelta : outPtr + (b * H * d_v + hh * d_v) * bytes;
                    gcore->MNNFusedGatedDelta((float*)state, (float*)k_local, (float*)q_local, (float*)v_local,
                                              (float*)o_t, decay, beta_t, kq, d_k, d_v);
                    if (outputC4) {
                        for (int i = 0; i < d_v; ++i) {
                            _writeAttentionOutput(outPtr, true, b, 0, hh, i, B, 1, H, d_v,
                                                  _readElement(localDelta, i, bytes), bytes, pack);
                        }
                    }
                    continue;
                }

                // Legacy two-call path (fp32 decode, or defensive fallback).
                // Pass 1 (read-only): out_k = S^T @ k → localVPred,
                //                     out_q = S^T @ q → o_t (overwritten by correction below).
                int8_t* o_t = outputC4 ? localDelta : outPtr + (b * H * d_v + hh * d_v) * bytes;
                gcore->MNNDualMatVec((float*)state, (float*)k_local, (float*)q_local, (float*)localVPred, (float*)o_t,
                                     d_k, d_v);

                // Analytic correction: delta = beta * (v - decay * vPred);
                //                      out   = decay * out_q + dot(k,q) * delta.
                if (bytes != 4) {
                    for (int i = 0; i < d_k; ++i) {
                        kq += _readElement(k_local, i, bytes) * _readElement(q_local, i, bytes);
                    }
                }
                for (int i = 0; i < d_v; ++i) {
                    const float vPred_i = decay * _readElement(localVPred, i, bytes);
                    const float v_i = _readElement(v_local, i, bytes);
                    const float delta_i = beta_t * (v_i - vPred_i);
                    const float out_i = decay * _readElement(o_t, i, bytes) + kq * delta_i;
                    if (outputC4) {
                        _writeAttentionOutput(outPtr, true, b, 0, hh, i, B, 1, H, d_v, out_i, bytes, pack);
                    } else {
                        _writeElement(o_t, i, out_i, bytes);
                    }
                    _writeElement(localDelta, i, delta_i, bytes);
                }

                // Pass 2: S = decay * S + k ⊗ delta.
                gcore->MNNDecayRankOneUpdate((float*)state, (float*)k_local, (float*)localDelta, decay, d_k, d_v);
            }
        }
    }
    MNN_CONCURRENCY_END();
}

void CPULinearAttention::short_conv(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto qkvTensor = inputs[0];
    auto convWTensor = inputs[linearAttentionWeightIndex(true, inputs.size())];
    auto outTensor = outputs[0];

    const int8_t* qkvPtr = qkvTensor->host<int8_t>();
    const int8_t* convWPtr = convWTensor->host<int8_t>();
    int8_t* outPtr = outTensor->host<int8_t>();

    int B = 0, D = 0, L = 0;
    _linearAttentionDims(qkvTensor, B, D, L);
    const int H = D / 3;
    const int K_conv = convWTensor->length(2);
    const int convStateSize = K_conv - 1;
    const int bytes = mBytes;
    const int pack = static_cast<CPUBackend*>(backend())->functions()->pack;
    bool qkvC4 = _isC4(qkvTensor);
    const bool outputC4 = _isC4(outTensor);

    auto core = static_cast<CPUBackend*>(backend())->functions();
    const int tokenCount = B * L;
    if (L > 1 && qkvC4) {
        int offsets[2] = {tokenCount, tokenCount};
        core->MNNUnpackCUnit(reinterpret_cast<float*>(mQKVUnpacked->host<int8_t>()),
                             reinterpret_cast<const float*>(qkvPtr), tokenCount, D, offsets);
        qkvPtr = mQKVUnpacked->host<int8_t>();
        qkvC4 = false;
    }
    int8_t* computeOutputPtr = L > 1 && outputC4 ? mOutputUnpacked->host<int8_t>() : outPtr;

    int8_t* convPadded = mConvPadded->host<int8_t>();
    int8_t* convOut = mConvOut->host<int8_t>();
    int8_t* convStatePtr = mStateCache->mConvState->host<int8_t>();

    int threadNum = static_cast<CPUBackend*>(backend())->threadNumber();
    const int totalLen = convStateSize + L;
    const int totalChannels = B * H;

    MNN_CONCURRENCY_BEGIN(tId, threadNum) {
        for (int idx = (int)tId; idx < totalChannels; idx += threadNum) {
            int b = idx / H;
            int h = idx % H;

            // 1a. Compute Bx = B_[b,h,:] * x_[b,h,:] and build padded input
            int8_t* padded = convPadded + idx * totalLen * bytes;
            const int8_t* stateChannel = convStatePtr + idx * convStateSize * bytes;
            ::memcpy(padded, stateChannel, convStateSize * bytes);

            for (int l = 0; l < L; ++l) {
                float b_val = _readQKV(qkvPtr, qkvC4, b, h, l, B, D, L, bytes, pack);
                float x_val = _readQKV(qkvPtr, qkvC4, b, 2 * H + h, l, B, D, L, bytes, pack);
                _writeElement(padded, convStateSize + l, b_val * x_val, bytes);
            }

            // 1b. Depthwise Conv1D (no SiLU)
            int8_t* out = convOut + idx * L * bytes;
            for (int l = 0; l < L; ++l) {
                float sum = 0.0f;
                for (int k = 0; k < K_conv; ++k) {
                    sum += _readElement(padded, l + k, bytes) * _readElement(convWPtr, h * K_conv + k, bytes);
                }
                _writeElement(out, l, sum, bytes);
            }

            // 1c. Update conv state
            const int8_t* newState = padded + (totalLen - convStateSize) * bytes;
            int8_t* dstState = convStatePtr + idx * convStateSize * bytes;
            ::memcpy(dstState, newState, convStateSize * bytes);
        }
    }
    MNN_CONCURRENCY_END();

    // Step 2: y = C_ * conv_out, transpose to output [B, L, 1, H]
    MNN_CONCURRENCY_BEGIN(tId, threadNum) {
        for (int idx = (int)tId; idx < totalChannels; idx += threadNum) {
            int b = idx / H;
            int h = idx % H;

            for (int l = 0; l < L; ++l) {
                float c_val = _readQKV(qkvPtr, qkvC4, b, H + h, l, B, D, L, bytes, pack);
                float conv_val = _readElement(convOut, idx * L + l, bytes);
                if (L > 1 && outputC4) {
                    _writeElement(computeOutputPtr, (b * L + l) * H + h, c_val * conv_val, bytes);
                } else if (outputC4) {
                    _writeAttentionOutput(outPtr, true, b, l, 0, h, B, L, 1, H, c_val * conv_val, bytes, pack);
                } else {
                    _writeElement(outPtr, (b * L + l) * H + h, c_val * conv_val, bytes);
                }
            }
        }
    }
    MNN_CONCURRENCY_END();
    if (L > 1 && outputC4) {
        int offsets[2] = {H, tokenCount};
        core->MNNPackCUnitTranspose(reinterpret_cast<float*>(outPtr), reinterpret_cast<const float*>(computeOutputPtr),
                                    tokenCount, H, offsets);
    }
}

bool CPULinearAttention::onBindState(StateEntry& entry) {
    static const AttentionStateOps ops([](void* state, Backend*, AttentionPrefixView& view) {
        const auto& cache = *static_cast<StateCache*>(state);
        if (!cache.mConvState) {
            return false;
        }
        view.key = cache.mConvState->host<int8_t>();
        view.keyBytes = cache.mConvState->elementSize();
        if (cache.mRecurrentState) {
            view.value = cache.mRecurrentState->host<int8_t>();
            view.valueBytes = cache.mRecurrentState->elementSize();
        }
        return true;
    }, LinearCheckpoint::transfer<StateCache>);
    return entry.acquireStorage(mStateCache, &ops);
}

bool CPULinearAttention::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (nullptr == dst) {
        return true;
    }
    auto tmp = new CPULinearAttention(bn, op);
    *dst = tmp;
    return true;
}

CPULinearAttention::CPULinearAttention(Backend* backend, const MNN::Op* op) : Execution(backend) {
    auto param = op->main_as_LinearAttentionParam();
    mAttentionType = param->attn_type()->str();
    mNumKHeads = param->num_k_heads();
    mNumVHeads = param->num_v_heads();
    mHeadKDim = param->head_k_dim();
    mHeadVDim = param->head_v_dim();
    mUseQKL2Norm = param->use_qk_l2norm();
    // short_conv never touches gate/beta, so the fold is a no-op there.
    mGateFold = param->gate_fold() && mAttentionType != "short_conv";
    if (mGateFold) {
        if (param->gate_coef() == nullptr || param->gate_bias() == nullptr ||
            (int)param->gate_coef()->size() != mNumVHeads || (int)param->gate_bias()->size() != mNumVHeads) {
            // The folded graph no longer contains the gate chain, so running
            // unfolded is not a fallback: it would consume the raw `a`
            // projection as the decay gate.
            MNN_ERROR("CPULinearAttention: gate_fold set but gate_coef/gate_bias missing or wrong size\n");
            mValid = false;
            return;
        }
        mGateCoef.assign(param->gate_coef()->begin(), param->gate_coef()->end());
        mGateBias.assign(param->gate_bias()->begin(), param->gate_bias()->end());
    }
    mBytes = static_cast<CPUBackend*>(backend)->functions()->bytes;
    mPrefixCacheDir = static_cast<CPUBackend*>(backend)->getRuntime()->hint().prefixcacheDirPath;
}

CPULinearAttention::~CPULinearAttention() {}

class CPULinearAttentionCreator : public CPUBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        auto param = op->main_as_LinearAttentionParam();
        if (param == nullptr || param->attn_type() == nullptr) {
            return nullptr;
        }
        // onResize only sets up recurrent-state / decay / gate-fold scratch for
        // gated_delta_rule, and short_conv takes its own path; anything else
        // would reach gated_delta_rule_mnn with nothing allocated.
        const auto type = param->attn_type()->str();
        if (type != "gated_delta_rule" && type != "short_conv") {
            MNN_ERROR("CPULinearAttention: unsupported attn_type %s\n", type.c_str());
            return nullptr;
        }
        return new CPULinearAttention(backend, op);
    }
};

REGISTER_CPU_OP_CREATOR_TRANSFORMER(CPULinearAttentionCreator, OpType_LinearAttention);

} // namespace MNN

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
