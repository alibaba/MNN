#include "CANNLinearAttention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "MNN_generated.h"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "core/StatePolicies.hpp"
#endif

namespace MNN {
namespace CANN {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
namespace {

inline size_t alignUp512(size_t v) {
    return (v + 511ULL) & ~511ULL;
}

bool transferCannLinearCheckpoint(void* ptr, Backend*, LinearCheckpoint& saved, bool restore) {
    auto& state = *static_cast<CANNLinearAttention::LinearAttnState*>(ptr);
    if (!state.runtime || !state.convStateSlice.valid() || !state.rnnStateSlice.valid() || state.convStateBytes == 0 ||
        state.rnnStateBytes == 0) {
        return false;
    }
    if (state.runtime->flush() != NO_ERROR) {
        return false;
    }
    if (!restore) {
        state.runtime->flushCpuKvMirrorToIon(state.convStateSlice.bankId, state.convStateSlice.offset);
        state.runtime->flushCpuKvMirrorToIon(state.rnnStateSlice.bankId, state.rnnStateSlice.offset);
    }
    auto copyOne = [](const CANNKvSlice& slice, size_t bytes, std::shared_ptr<Tensor>& hostBuf, bool isRestore) {
        const int intBytes = static_cast<int>(bytes);
        if (!isRestore && (!hostBuf || hostBuf->elementSize() != intBytes)) {
            hostBuf.reset(Tensor::create<uint8_t>({intBytes}));
        }
        if (!hostBuf || hostBuf->elementSize() != intBytes || !hostBuf->host<uint8_t>() || !slice.hostPtr) {
            return false;
        }
        if (isRestore) {
            std::memcpy(slice.hostPtr, hostBuf->host<uint8_t>(), bytes);
        } else {
            std::memcpy(hostBuf->host<uint8_t>(), slice.hostPtr, bytes);
        }
        return true;
    };
    if (!copyOne(state.convStateSlice, state.convStateBytes, saved.conv, restore) ||
        !copyOne(state.rnnStateSlice, state.rnnStateBytes, saved.recurrent, restore)) {
        return false;
    }
    if (restore) {
        state.runtime->invalidateCpuKvMirror(state.convStateSlice.bankId, state.convStateSlice.offset);
        state.runtime->invalidateCpuKvMirror(state.rnnStateSlice.bankId, state.rnnStateSlice.offset);
        state.needZero = false;
    }
    return true;
}

} // namespace
#endif // MNN_SUPPORT_TRANSFORMER_FUSE

CANNLinearAttention* CANNLinearAttention::create(CANNExecutionBackend* backend, const Op* op,
                                                 const std::vector<Tensor*>& inputs,
                                                 const std::vector<Tensor*>& outputs) {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    if (!backend || !op || op->main_type() != OpParameter_LinearAttentionParam) {
        return nullptr;
    }
    const auto* param = op->main_as_LinearAttentionParam();
    if (!param || !param->attn_type() || param->attn_type()->str() != "gated_delta_rule") {
        return nullptr;
    }
    const int numKHeads = param->num_k_heads();
    const int numVHeads = param->num_v_heads();
    const int headKDim = param->head_k_dim();
    const int headVDim = param->head_v_dim();
    if (numKHeads <= 0 || numVHeads <= 0 || (numVHeads % numKHeads) != 0 || numVHeads > 32) {
        return nullptr;
    }
    // NPU VM OP 9 targets d_k == 128, d_v == 128, and H_v multiple of 16 (e.g. Qwen3.5: 16/16/128/128).
    if (headKDim != 128 || headVDim != 128 || (numVHeads % 16) != 0) {
        return nullptr;
    }

    if (!inputs.empty()) {
        if (inputs.size() < 4 || outputs.empty()) {
            return nullptr;
        }
        for (int i = 0; i < 4; ++i) {
            if (!inputs[i] || inputs[i]->getType().code != halide_type_float) {
                return nullptr;
            }
        }
        if (inputs[3]->dimensions() < 3 || inputs[3]->length(2) != 4) {
            return nullptr;
        }
    }

    Config cfg;
    cfg.numKHeads = numKHeads;
    cfg.numVHeads = numVHeads;
    cfg.headKDim = headKDim;
    cfg.headVDim = headVDim;
    cfg.useQkL2Norm = param->use_qk_l2norm();
    cfg.gateFold = param->gate_fold();

    if (cfg.gateFold) {
        if (!param->gate_coef() || !param->gate_bias() || static_cast<int>(param->gate_coef()->size()) != numVHeads ||
            static_cast<int>(param->gate_bias()->size()) != numVHeads) {
            return nullptr;
        }
        cfg.gateCoef.assign(param->gate_coef()->data(), param->gate_coef()->data() + numVHeads);
        cfg.gateBias.assign(param->gate_bias()->data(), param->gate_bias()->data() + numVHeads);
    }

    return new CANNLinearAttention(backend, std::move(cfg));
#else
    (void)backend;
    (void)op;
    (void)inputs;
    (void)outputs;
    return nullptr;
#endif
}

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

CANNLinearAttention::CANNLinearAttention(CANNExecutionBackend* backend, Config cfg)
    : Execution(backend), mCfg(std::move(cfg)) {}

bool CANNLinearAttention::onBindState(StateEntry& entry) {
    static const AttentionStateOps ops(nullptr, transferCannLinearCheckpoint);
    auto createFn = +[](Backend* bn) -> std::shared_ptr<LinearAttnState> {
        auto st = std::make_shared<LinearAttnState>();
        st->runtime = static_cast<CANNExecutionBackend*>(bn)->cannRuntime();
        return st;
    };
    return entry.acquireStorage(mState, createFn, &ops);
}

bool CANNLinearAttention::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!dst) {
        return true;
    }
    auto* cannBn = static_cast<CANNExecutionBackend*>(bn);
    *dst = new CANNLinearAttention(cannBn, mCfg);
    return true;
}

ErrorCode CANNLinearAttention::ensureAllocated(int convDim) {
    if (mState->paramSlice.valid() && mState->convStateSlice.valid() && mState->rnnStateSlice.valid()) {
        if (mState->convDim == convDim && mState->numVHeads == mCfg.numVHeads && mState->headKDim == mCfg.headKDim &&
            mState->headVDim == mCfg.headVDim) {
            return NO_ERROR;
        }
        mState->runtime->freeKv(mState->paramSlice);
        mState->runtime->freeKv(mState->convStateSlice);
        mState->runtime->freeKv(mState->rnnStateSlice);
        mState->convWeightPacked = false;
    }

    const size_t convWBytes = alignUp512(4ULL * static_cast<size_t>(convDim) * sizeof(uint16_t));
    // After convW: 64 FP32 gate_coef (256 B) + 64 FP32 gate_bias (256 B) = 512 B.
    const size_t paramBytes = convWBytes + 512ULL;
    const size_t convStateBytes = alignUp512(3ULL * static_cast<size_t>(convDim) * sizeof(uint16_t));
    const size_t rnnStateBytes = alignUp512(static_cast<size_t>(mCfg.numVHeads) * static_cast<size_t>(mCfg.headKDim) *
                                            static_cast<size_t>(mCfg.headVDim) * sizeof(uint16_t));

    mState->paramSlice = mState->runtime->allocKv(paramBytes);
    mState->convStateSlice = mState->runtime->allocKv(convStateBytes);
    mState->rnnStateSlice = mState->runtime->allocKv(rnnStateBytes);
    if (!mState->paramSlice.valid() || !mState->convStateSlice.valid() || !mState->rnnStateSlice.valid()) {
        mState->runtime->freeKv(mState->paramSlice);
        mState->runtime->freeKv(mState->convStateSlice);
        mState->runtime->freeKv(mState->rnnStateSlice);
        return OUT_OF_MEMORY;
    }

    std::memset(mState->paramSlice.hostPtr, 0, paramBytes);
    std::memset(mState->convStateSlice.hostPtr, 0, convStateBytes);
    std::memset(mState->rnnStateSlice.hostPtr, 0, rnnStateBytes);

    if (mCfg.gateFold) {
        auto* coefDst = reinterpret_cast<float*>(mState->paramSlice.hostPtr + convWBytes);
        auto* biasDst = reinterpret_cast<float*>(mState->paramSlice.hostPtr + convWBytes + 256ULL);
        for (int h = 0; h < mCfg.numVHeads; ++h) {
            coefDst[h] = mCfg.gateCoef[h];
            biasDst[h] = mCfg.gateBias[h];
        }
    }

    mState->convStateBytes = convStateBytes;
    mState->rnnStateBytes = rnnStateBytes;
    mState->convDim = convDim;
    mState->numVHeads = mCfg.numVHeads;
    mState->headKDim = mCfg.headKDim;
    mState->headVDim = mCfg.headVDim;
    mState->convWeightPacked = false;
    mState->needZero = true;
    return NO_ERROR;
}

ErrorCode CANNLinearAttention::ensureScratch(int convDim) {
    if (mScratch && mScratch->slice.valid() && mScratch->convDim >= convDim) {
        return NO_ERROR;
    }
    auto* rt = mState->runtime;
    char keyBuf[64];
    std::snprintf(keyBuf, sizeof(keyBuf), "linattn_scratch:%d", convDim);
    auto cached = rt->getOrCreateResource(keyBuf, [rt, convDim]() -> std::shared_ptr<void> {
        auto sc = std::make_shared<SharedScratch>();
        sc->runtime = rt;
        sc->maxChunkS = 512;
        sc->convDim = convDim;
        // Layout inside scratch:
        //   [0 .. convOutBytes): convOut [512, convDim] FP16
        //   [convOutBytes .. +64KB): g [512, 32] FP32 (Prefill) or decay [1, 32] FP16 (Decode)
        //   [convOutBytes+64KB .. +32KB): beta [512, 32] FP16
        //   [convOutBytes+96KB .. +convOutBytes): qkvTrans [512, convDim] FP16 (for NCHW [1, convDim, S] prefill)
        const size_t convOutBytes =
            alignUp512(static_cast<size_t>(sc->maxChunkS) * static_cast<size_t>(convDim) * sizeof(uint16_t));
        const size_t totalBytes = convOutBytes + 98304ULL + convOutBytes;
        sc->slice = rt->allocKv(totalBytes);
        if (!sc->slice.valid()) {
            return nullptr;
        }
        return sc;
    });
    if (!cached) {
        return OUT_OF_MEMORY;
    }
    mScratch = std::static_pointer_cast<SharedScratch>(cached);
    return NO_ERROR;
}

void CANNLinearAttention::packConvWeightOnce(const Tensor* convWeightTensor, int convDim) {
    if (mState->convWeightPacked || !convWeightTensor || !mState->paramSlice.valid() ||
        convWeightTensor->elementSize() < convDim * 4) {
        return;
    }
    auto* dst = reinterpret_cast<uint16_t*>(mState->paramSlice.hostPtr);

    auto* srcBn = TensorUtils::getDescribeOrigin(convWeightTensor)->getBackend();
    const bool onCann = (srcBn != nullptr && srcBn->type() == MNN_FORWARD_CANN);
    if (onCann) {
        if (mState->runtime &&
            mState->runtime->hasPendingOverlap(
                CANNExecutionBackend::getBankId(convWeightTensor), CANNExecutionBackend::getOffset(convWeightTensor),
                static_cast<uint32_t>(CANNExecutionBackend::getTensorBytes(convWeightTensor)),
                /*writeOnly=*/true)) {
            if (mState->runtime->flush() != NO_ERROR) {
                return;
            }
        }
        const auto* src16 = reinterpret_cast<const uint16_t*>(CANNExecutionBackend::getHostPtr(convWeightTensor));
        if (!src16) {
            return;
        }
        // src16 is [convDim, 4] FP16 -> transpose to tap-major [4, convDim] FP16.
        for (int c = 0; c < convDim; ++c) {
            dst[0 * convDim + c] = src16[c * 4 + 0];
            dst[1 * convDim + c] = src16[c * 4 + 1];
            dst[2 * convDim + c] = src16[c * 4 + 2];
            dst[3 * convDim + c] = src16[c * 4 + 3];
        }
    } else {
        int cpuBytes = 4, cpuPack = 4;
        CANNExecutionBackend::getCpuTensorBytesAndPack(convWeightTensor, srcBn, cpuBytes, cpuPack);
        if (cpuBytes == 2) {
            const uint16_t* src16 = convWeightTensor->host<uint16_t>();
            if (!src16) {
                return;
            }
            for (int c = 0; c < convDim; ++c) {
                dst[0 * convDim + c] = src16[c * 4 + 0];
                dst[1 * convDim + c] = src16[c * 4 + 1];
                dst[2 * convDim + c] = src16[c * 4 + 2];
                dst[3 * convDim + c] = src16[c * 4 + 3];
            }
        } else {
            const float* srcF = convWeightTensor->host<float>();
            if (!srcF) {
                return;
            }
            for (int c = 0; c < convDim; ++c) {
                dst[0 * convDim + c] = CANNExecutionBackend::floatToHalfScalar(srcF[c * 4 + 0]);
                dst[1 * convDim + c] = CANNExecutionBackend::floatToHalfScalar(srcF[c * 4 + 1]);
                dst[2 * convDim + c] = CANNExecutionBackend::floatToHalfScalar(srcF[c * 4 + 2]);
                dst[3 * convDim + c] = CANNExecutionBackend::floatToHalfScalar(srcF[c * 4 + 3]);
            }
        }
    }
    mState->convWeightPacked = true;
}

ErrorCode CANNLinearAttention::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    (void)outputs;
    if (!mState) {
        return NOT_SUPPORT;
    }
    if (inputs.size() < 4 || !inputs[0] || !inputs[1] || !inputs[2] || !inputs[3]) {
        MNN_ERROR("[MNN_CANN_VM] LinearAttention invalid inputs size=%zu\n", inputs.size());
        return NOT_SUPPORT;
    }
    const bool isC4 = (TensorUtils::getDescribe(inputs[0])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4);
    if (!isC4 && (inputs[0]->dimensions() != 3 || inputs[0]->length(0) != 1)) {
        MNN_ERROR("[MNN_CANN_VM] LinearAttention unsupported NCHW qkv dims=%d B=%d\n", inputs[0]->dimensions(),
                  inputs[0]->dimensions() > 0 ? inputs[0]->length(0) : -1);
        return NOT_SUPPORT;
    }
    const int convDim = inputs[0]->length(1);
    const int expectedConvDim = 2 * mCfg.numKHeads * mCfg.headKDim + mCfg.numVHeads * mCfg.headVDim;
    const int kernelSize = inputs[3]->dimensions() >= 3 ? inputs[3]->length(2) : -1;
    if (convDim != expectedConvDim || kernelSize != 4 || inputs[3]->elementSize() < convDim * 4) {
        MNN_ERROR("[MNN_CANN_VM] LinearAttention unsupported shape: convDim=%d expected=%d K=%d\n", convDim,
                  expectedConvDim, kernelSize);
        return NOT_SUPPORT;
    }
    ErrorCode rc = ensureAllocated(convDim);
    if (rc != NO_ERROR) {
        return rc;
    }
    return ensureScratch(convDim);
}

ErrorCode CANNLinearAttention::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    if (!mState) {
        return NOT_SUPPORT;
    }
    if (inputs.size() < 4 || outputs.empty() || !inputs[0] || !inputs[1] || !inputs[2] || !inputs[3] || !outputs[0]) {
        return COMPUTE_SIZE_ERROR;
    }
    auto* qkv = inputs[0];
    auto* rawA = inputs[1];
    auto* rawB = inputs[2];
    auto* convW = inputs[3];
    auto* out = outputs[0];

    const bool isC4 = (TensorUtils::getDescribe(qkv)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4);
    const int S = isC4 ? qkv->length(0) : (qkv->dimensions() > 2 ? qkv->length(2) : 0);
    const int convDim = qkv->dimensions() > 1 ? qkv->length(1) : 0;
    const int Hk = mCfg.numKHeads;
    const int Hv = mCfg.numVHeads;
    const int dk = mCfg.headKDim;
    const int dv = mCfg.headVDim;
    if (S <= 0) {
        return NO_ERROR;
    }
    if (qkv->elementSize() < S * convDim || rawA->elementSize() < S * Hv || rawB->elementSize() < S * Hv ||
        convW->elementSize() < convDim * 4 || out->elementSize() < S * Hv * dv) {
        return COMPUTE_SIZE_ERROR;
    }

    auto* sequence = SequenceStatePolicy::fromBackend(bn);
    if (sequence != nullptr && sequence->prefixAction != SequenceStatePolicy::PrefixAction::None) {
        return NOT_SUPPORT;
    }
    RecurrentStatePolicy::Step history;
    ErrorCode histCode = RecurrentStatePolicy::resolveStep(bn, /*restore=*/false, history);
    if (histCode != NO_ERROR) {
        return histCode;
    }

    int validS = S;
    if (sequence != nullptr) {
        SequenceStatePolicy::Step stepScratch;
        const auto* resolved = sequence->resolveStep(stepScratch);
        if (!resolved || resolved->appendLen > static_cast<size_t>(S)) {
            return INPUT_DATA_ERROR;
        }
        validS = static_cast<int>(resolved->appendLen);
    }

    if (!mState->paramSlice.valid() || !mState->convStateSlice.valid() || !mState->rnnStateSlice.valid()) {
        ErrorCode rc = ensureAllocated(convDim);
        if (rc != NO_ERROR) {
            return rc;
        }
    }
    if (!mScratch || !mScratch->slice.valid()) {
        ErrorCode rc = ensureScratch(convDim);
        if (rc != NO_ERROR) {
            return rc;
        }
    }
    if (!mState->convWeightPacked) {
        packConvWeightOnce(convW, convDim);
    }

    const bool resetState = mState->needZero || ((sequence == nullptr) ? (S > 1) : history.reset);
    if (validS == 0) {
        ErrorCode frc = bn->cannRuntime()->flush();
        if (frc != NO_ERROR) {
            return frc;
        }
        if (resetState) {
            std::memset(mState->convStateSlice.hostPtr, 0, mState->convStateBytes);
            std::memset(mState->rnnStateSlice.hostPtr, 0, mState->rnnStateBytes);
            bn->cannRuntime()->invalidateCpuKvMirror(mState->convStateSlice.bankId, mState->convStateSlice.offset);
            bn->cannRuntime()->invalidateCpuKvMirror(mState->rnnStateSlice.bankId, mState->rnnStateSlice.offset);
            mState->needZero = false;
        }
        auto* outPtr = CANNExecutionBackend::getHostPtr(out);
        if (!outPtr) {
            return COMPUTE_SIZE_ERROR;
        }
        std::memset(outPtr, 0, static_cast<size_t>(S) * static_cast<size_t>(Hv * dv) * sizeof(uint16_t));
        bn->cannRuntime()->invalidateCpuDecodeCache();
        if (auto* scope = sequence ? sequence->executing() : nullptr) {
            auto* st = mState.get();
            scope->stage([st](bool ok) {
                if (!ok) {
                    st->needZero = true;
                }
            });
        }
        return NO_ERROR;
    }

    const bool needTransposeQkv = (!isC4 && S > 1);
    const size_t convOutBytes =
        alignUp512(static_cast<size_t>(mScratch->maxChunkS) * static_cast<size_t>(convDim) * sizeof(uint16_t));
    const uint32_t qkvTransRelOff = static_cast<uint32_t>(convOutBytes + 98304ULL);
    if (needTransposeQkv && bn->cannRuntime()->pendingCmdCount() > 0) {
        ErrorCode rc = bn->cannRuntime()->flush();
        if (rc != NO_ERROR) {
            return rc;
        }
    }

    const uint32_t qkvBaseOff = CANNExecutionBackend::getOffset(qkv);
    const uint32_t aBaseOff = CANNExecutionBackend::getOffset(rawA);
    const uint32_t bBaseOff = CANNExecutionBackend::getOffset(rawB);
    const uint32_t outBaseOff = CANNExecutionBackend::getOffset(out);
    const int banks[8] = {
        needTransposeQkv ? mScratch->slice.bankId : CANNExecutionBackend::getBankId(qkv),
        CANNExecutionBackend::getBankId(rawA),
        CANNExecutionBackend::getBankId(rawB),
        CANNExecutionBackend::getBankId(out),
        mState->paramSlice.bankId,
        mState->convStateSlice.bankId,
        mState->rnnStateSlice.bankId,
        mScratch->slice.bankId,
    };

    const float qScale = 1.0f / std::sqrt(static_cast<float>(dk));
    const float l2Eps = 1e-6f;
    const uint32_t baseFlags = (mCfg.useQkL2Norm ? 1U : 0U) | (mCfg.gateFold ? 2U : 0U);
    const int maxChunk = mScratch->maxChunkS; // 512

    for (int pos = 0; pos < validS; pos += maxChunk) {
        const int curS = std::min(maxChunk, validS - pos);
        const uint32_t flags = baseFlags | ((resetState && pos == 0) ? 4U : 0U);

        uint32_t qkvOff = qkvBaseOff + static_cast<uint32_t>(pos) * static_cast<uint32_t>(convDim) * 2U;
        if (needTransposeQkv) {
            const auto* src16 = reinterpret_cast<const uint16_t*>(CANNExecutionBackend::getHostPtr(qkv));
            auto* dst16 = reinterpret_cast<uint16_t*>(mScratch->slice.hostPtr + qkvTransRelOff);
            for (int c = 0; c < convDim; ++c) {
                const uint16_t* sRow = src16 + static_cast<size_t>(c) * static_cast<size_t>(S) + pos;
                for (int t = 0; t < curS; ++t) {
                    dst16[static_cast<size_t>(t) * static_cast<size_t>(convDim) + static_cast<size_t>(c)] = sRow[t];
                }
            }
            qkvOff = mScratch->slice.offset + qkvTransRelOff;
        }
        const uint32_t aOff = aBaseOff + static_cast<uint32_t>(pos) * static_cast<uint32_t>(Hv) * 2U;
        const uint32_t bOff = bBaseOff + static_cast<uint32_t>(pos) * static_cast<uint32_t>(Hv) * 2U;
        const uint32_t outOff = outBaseOff + static_cast<uint32_t>(pos) * static_cast<uint32_t>(Hv * dv) * 2U;

        int32_t cmd[16] = {};
        cmd[0] = static_cast<int32_t>(kVmOpLinearAttn);
        cmd[1] = curS;
        cmd[2] = (Hk << 8) | Hv;
        cmd[3] = (dk << 16) | dv;
        cmd[4] = static_cast<int32_t>(qkvOff);
        cmd[5] = static_cast<int32_t>(aOff);
        cmd[6] = static_cast<int32_t>(bOff);
        cmd[7] = static_cast<int32_t>(outOff);
        cmd[8] = static_cast<int32_t>(mState->paramSlice.offset);
        cmd[9] = static_cast<int32_t>(mState->convStateSlice.offset);
        cmd[10] = static_cast<int32_t>(mState->rnnStateSlice.offset);
        cmd[11] = static_cast<int32_t>(mScratch->slice.offset);
        cmd[12] = static_cast<int32_t>(flags);
        cmd[13] = CANNExecutionBackend::floatToBits(qScale);
        cmd[14] = CANNExecutionBackend::floatToBits(l2Eps);

        ErrorCode rc = bn->pushCmd(inputs, outputs, banks, 8, cmd, static_cast<uint32_t>(CANNVmKind::CoreLlm));
        if (rc != NO_ERROR) {
            return rc;
        }
        mState->needZero = false;
        if (needTransposeQkv && (pos + curS < validS)) {
            rc = bn->cannRuntime()->flush();
            if (rc != NO_ERROR) {
                return rc;
            }
        }
    }

    if (validS < S) {
        ErrorCode frc = bn->cannRuntime()->flush();
        if (frc != NO_ERROR) {
            return frc;
        }
        auto* out16 = reinterpret_cast<uint16_t*>(CANNExecutionBackend::getHostPtr(out));
        if (!out16) {
            return COMPUTE_SIZE_ERROR;
        }
        std::memset(out16 + static_cast<size_t>(validS) * static_cast<size_t>(Hv * dv), 0,
                    static_cast<size_t>(S - validS) * static_cast<size_t>(Hv * dv) * sizeof(uint16_t));
        bn->cannRuntime()->invalidateCpuDecodeCache();
    }

    if (auto* scope = sequence ? sequence->executing() : nullptr) {
        auto* st = mState.get();
        scope->stage([st](bool ok) {
            if (!ok) {
                st->needZero = true;
            }
        });
    }
    return NO_ERROR;
}

#endif // MNN_SUPPORT_TRANSFORMER_FUSE

} // namespace CANN
} // namespace MNN
