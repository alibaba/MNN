#include "CANNRoPE.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "MNN_generated.h"
#include "core/FileLoader.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace CANN {

namespace {

static bool hasExternalNorm(const LayerNorm* ln) {
    return ln != nullptr && ln->external() != nullptr && ln->external()->size() >= 2 && ln->external()->Get(1) > 0;
}

static bool hasNonZeroInlineBeta(const LayerNorm* ln) {
    if (!ln || !ln->beta() || ln->beta()->size() == 0) {
        return false;
    }
    for (int i = 0; i < static_cast<int>(ln->beta()->size()); ++i) {
        if (ln->beta()->data()[i] != 0.0f) {
            return true;
        }
    }
    return false;
}

static std::shared_ptr<CANNRoPE::NormResource> loadRopeNorm(CANNExecutionBackend* backend, const Op* op,
                                                            const LayerNorm* ln, int headDim) {
    if (!ln || headDim < 64 || (headDim % 64) != 0) {
        return nullptr;
    }
    if (!ln->useRMSNorm() || ln->group() > 1 || hasNonZeroInlineBeta(ln)) {
        return nullptr;
    }
    std::vector<float> gammaVec;
    if (ln->gamma() && ln->gamma()->size() > 0) {
        if (static_cast<int>(ln->gamma()->size()) != headDim) {
            return nullptr;
        }
        gammaVec.assign(ln->gamma()->data(), ln->gamma()->data() + headDim);
    } else if (hasExternalNorm(ln) && op && op->externalPath() != nullptr) {
        const int64_t extOff = ln->external()->Get(0);
        const int64_t gBytes = ln->external()->Get(1);
        const int64_t expectedBytes = static_cast<int64_t>(headDim) * static_cast<int64_t>(sizeof(float));
        if (extOff < 0 || gBytes != expectedBytes) {
            return nullptr;
        }
        if (ln->external()->size() >= 3 && ln->external()->Get(2) != 0 && ln->external()->Get(2) != expectedBytes) {
            return nullptr;
        }
        gammaVec.resize(static_cast<size_t>(headDim));
        FileLoader loader(op->externalPath()->c_str());
        if (!loader.valid()) {
            return nullptr;
        }
        loader.offset(extOff);
        if (!loader.read(reinterpret_cast<char*>(gammaVec.data()), static_cast<size_t>(expectedBytes))) {
            return nullptr;
        }
        if (ln->external()->size() >= 3 && ln->external()->Get(2) == expectedBytes) {
            std::vector<float> betaVec(static_cast<size_t>(headDim));
            if (!loader.read(reinterpret_cast<char*>(betaVec.data()), static_cast<size_t>(expectedBytes))) {
                return nullptr;
            }
            for (float bv : betaVec) {
                if (bv != 0.0f) {
                    return nullptr;
                }
            }
        }
    } else {
        return nullptr;
    }
    const float* gamma = gammaVec.data();
    uint64_t h64 = 1469598103934665603ULL;
    const auto* raw = reinterpret_cast<const uint8_t*>(gamma);
    const size_t rawLen = static_cast<size_t>(headDim) * sizeof(float);
    for (size_t i = 0; i < rawLen; ++i) {
        h64 ^= raw[i];
        h64 *= 1099511628211ULL;
    }
    char keyBuf[96];
    std::snprintf(keyBuf, sizeof(keyBuf), "rope_ln:%d:%016llx:%08x", headDim, static_cast<unsigned long long>(h64),
                  static_cast<uint32_t>(CANNExecutionBackend::floatToBits(ln->epsilon())));

    auto cached = backend->cannRuntime()->getOrCreateResource(keyBuf, [&]() -> std::shared_ptr<void> {
        auto res = std::make_shared<CANNRoPE::NormResource>();
        res->runtime = backend->cannRuntime();
        res->size = headDim;
        res->epsilon = ln->epsilon();
        const size_t gBytes = static_cast<size_t>(headDim) * sizeof(uint16_t);
        res->gammaSlice = backend->cannRuntime()->allocSharedWeight(gBytes);
        if (res->gammaSlice.hostPtr != nullptr) {
            std::vector<uint16_t> fp16Gamma(static_cast<size_t>(headDim));
            CANNExecutionBackend::fp32ToFp16(gamma, fp16Gamma.data(), static_cast<size_t>(headDim));
            backend->cannRuntime()->commitSharedWeight(res->gammaSlice.offset, fp16Gamma.data(), gBytes);
            return res;
        }
        res->gammaSlice = backend->cannRuntime()->allocStatic(gBytes);
        if (!res->gammaSlice.valid()) {
            return nullptr;
        }
        CANNExecutionBackend::fp32ToFp16(gamma, reinterpret_cast<uint16_t*>(res->gammaSlice.hostPtr),
                                         static_cast<size_t>(headDim));
        return res;
    });
    return std::static_pointer_cast<CANNRoPE::NormResource>(cached);
}

} // namespace

CANNRoPE* CANNRoPE::create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                           const std::vector<Tensor*>& outputs) {
    if (!backend || !op) {
        return nullptr;
    }
    if (!inputs.empty()) {
        if (inputs.size() < 4 || outputs.size() < 2) {
            return nullptr;
        }
        for (int i = 0; i < 4; ++i) {
            if (!inputs[i] || inputs[i]->getType().code != halide_type_float) {
                return nullptr;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (!outputs[i] || outputs[i]->getType().code != halide_type_float) {
                return nullptr;
            }
        }
    }
    int numHead = 0;
    int kvNumHead = 0;
    int headDim = 0;
    int ropeCutHeadDim = 0;
    bool interleaved = false;
    bool normAfter = false;
    const LayerNorm* qNormParam = nullptr;
    const LayerNorm* kNormParam = nullptr;

    if (const auto* param = op->main_as_RoPEParam()) {
        numHead = param->num_head();
        kvNumHead = param->kv_num_head();
        headDim = param->head_dim();
        ropeCutHeadDim = param->rope_cut_head_dim();
        interleaved = param->interleaved();
        normAfter = param->norm_after();
        qNormParam = param->q_norm();
        kNormParam = param->k_norm();
    } else if (op->main_type() == OpParameter_Extra && op->main_as_Extra() && op->main_as_Extra()->attr()) {
        auto* attrs = op->main_as_Extra()->attr();
        for (int i = 0; i < static_cast<int>(attrs->size()); ++i) {
            auto* a = attrs->GetAs<Attribute>(i);
            if (!a || !a->key())
                continue;
            const std::string key = a->key()->str();
            if (key == "num_head")
                numHead = a->i();
            else if (key == "kv_num_head")
                kvNumHead = a->i();
            else if (key == "head_dim")
                headDim = a->i();
            else if (key == "rope_cut_head_dim")
                ropeCutHeadDim = a->i();
            else if (key == "q_norm" || key == "k_norm")
                return nullptr;
        }
    } else {
        return nullptr;
    }

    if (numHead <= 0 || kvNumHead <= 0) {
        return nullptr;
    }
    if (headDim != 64 && headDim != 128 && headDim != 256) {
        return nullptr;
    }
    if (numHead * headDim > 16384 || kvNumHead * headDim > 8192) {
        return nullptr;
    }
    const int effRopeDim = (ropeCutHeadDim > 0 && ropeCutHeadDim <= headDim) ? ropeCutHeadDim : headDim;
    if ((effRopeDim % 32) != 0 || effRopeDim > 128) {
        return nullptr;
    }

    // Fast fused interleaved D=64 RoPE + post-RoPE unit-weight RMSNorm (MobileMoE) on MoELlm VM!
    const bool qUnitNorm = (qNormParam != nullptr && (!qNormParam->gamma() || qNormParam->gamma()->size() == 0) &&
                            !hasExternalNorm(qNormParam) && !hasNonZeroInlineBeta(qNormParam) &&
                            qNormParam->useRMSNorm() && qNormParam->group() <= 1);
    const bool kUnitNorm = (kNormParam != nullptr && (!kNormParam->gamma() || kNormParam->gamma()->size() == 0) &&
                            !hasExternalNorm(kNormParam) && !hasNonZeroInlineBeta(kNormParam) &&
                            kNormParam->useRMSNorm() && kNormParam->group() <= 1);
    if (interleaved) {
        if (headDim != 64 || effRopeDim != 64) {
            return nullptr;
        }
        if ((qNormParam != nullptr && !qUnitNorm) || (kNormParam != nullptr && !kUnitNorm)) {
            return nullptr;
        }
        if ((qUnitNorm != kUnitNorm) || (qUnitNorm && !normAfter)) {
            return nullptr;
        }
        if (!backend->cannRuntime()->ensureMoeVm()) {
            return nullptr;
        }
        const float eps = qUnitNorm ? qNormParam->epsilon() : 1e-5f;
        return new CANNRoPE(backend, numHead, kvNumHead, headDim, effRopeDim, nullptr, nullptr, true, normAfter,
                            qUnitNorm, eps);
    }
    if (normAfter && (qNormParam != nullptr || kNormParam != nullptr)) {
        return nullptr;
    }

    std::shared_ptr<NormResource> qNormRes;
    std::shared_ptr<NormResource> kNormRes;
    if (qNormParam != nullptr) {
        qNormRes = loadRopeNorm(backend, op, qNormParam, headDim);
        if (!qNormRes) {
            return nullptr;
        }
    }
    if (kNormParam != nullptr) {
        kNormRes = loadRopeNorm(backend, op, kNormParam, headDim);
        if (!kNormRes) {
            return nullptr;
        }
    }
    // Standalone kVmOpRmsNorm fallback requires headDim % 128 == 0; for headDim % 128 != 0 (e.g. D=64),
    // only accept Q/K norm when guaranteed to hit the fused QK-Norm + RoPE kernel.
    if ((headDim % 128) != 0 && (qNormRes || kNormRes)) {
        if (!qNormRes || !kNormRes || headDim > 256 || qNormRes->gammaSlice.bankId != kNormRes->gammaSlice.bankId ||
            qNormRes->epsilon != kNormRes->epsilon) {
            return nullptr;
        }
    }
    return new CANNRoPE(backend, numHead, kvNumHead, headDim, effRopeDim, std::move(qNormRes), std::move(kNormRes));
}

CANNRoPE::CANNRoPE(CANNExecutionBackend* backend, int numHead, int kvNumHead, int headDim, int ropeCutHeadDim,
                   std::shared_ptr<NormResource> qNorm, std::shared_ptr<NormResource> kNorm, bool interleaved,
                   bool normAfter, bool unitGamma, float unitEps)
    : Execution(backend),
      mNumHead(numHead),
      mKvNumHead(kvNumHead),
      mHeadDim(headDim),
      mRopeCutHeadDim(ropeCutHeadDim),
      mQNorm(std::move(qNorm)),
      mKNorm(std::move(kNorm)),
      mInterleaved(interleaved),
      mNormAfter(normAfter),
      mUnitGamma(unitGamma),
      mUnitEps(unitEps) {}

bool CANNRoPE::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!dst)
        return true;
    *dst = new CANNRoPE(static_cast<CANNExecutionBackend*>(bn), mNumHead, mKvNumHead, mHeadDim, mRopeCutHeadDim, mQNorm,
                        mKNorm, mInterleaved, mNormAfter, mUnitGamma, mUnitEps);
    return true;
}

ErrorCode CANNRoPE::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (inputs.size() < 4 || outputs.size() < 2 || !inputs[0] || !inputs[1] || !inputs[2] || !inputs[3] ||
        !outputs[0] || !outputs[1]) {
        return NOT_SUPPORT;
    }
    return NO_ERROR;
}

ErrorCode CANNRoPE::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    if (inputs.size() < 4 || outputs.size() < 2 || !inputs[0] || !inputs[1] || !inputs[2] || !inputs[3] ||
        !outputs[0] || !outputs[1]) {
        return COMPUTE_SIZE_ERROR;
    }
    auto* Q = inputs[0];
    auto* K = inputs[1];
    auto* cosT = inputs[2];
    auto* sinT = inputs[3];
    auto* Qo = outputs[0];
    auto* Ko = outputs[1];

    const int S = Q->length(0);
    const int minTrigElems = S * mRopeCutHeadDim;
    if (S <= 0 || Q->dimensions() < 2 || K->dimensions() < 2 || Q->length(1) != mNumHead * mHeadDim ||
        K->length(1) != mKvNumHead * mHeadDim || cosT->elementSize() < minTrigElems ||
        sinT->elementSize() < minTrigElems || Qo->elementSize() < S * mNumHead * mHeadDim ||
        Ko->elementSize() < S * mKvNumHead * mHeadDim) {
        MNN_ERROR("[MNN_CANN_VM] RoPE shape mismatch: Q=[%d,%d] K=[%d,%d] heads=%d/%d D=%d\n", Q->length(0),
                  Q->dimensions() > 1 ? Q->length(1) : -1, K->length(0), K->dimensions() > 1 ? K->length(1) : -1,
                  mNumHead, mKvNumHead, mHeadDim);
        return COMPUTE_SIZE_ERROR;
    }

    uint32_t qSrcOff = CANNExecutionBackend::getOffset(Q);
    uint32_t kSrcOff = CANNExecutionBackend::getOffset(K);
    int qSrcBank = CANNExecutionBackend::getBankId(Q);
    int kSrcBank = CANNExecutionBackend::getBankId(K);
    const uint32_t qoOff = CANNExecutionBackend::getOffset(Qo);
    const uint32_t koOff = CANNExecutionBackend::getOffset(Ko);
    const int qoBank = CANNExecutionBackend::getBankId(Qo);
    const int koBank = CANNExecutionBackend::getBankId(Ko);
    const int cosBank = CANNExecutionBackend::getBankId(cosT);
    const int sinBank = CANNExecutionBackend::getBankId(sinT);

    // Fast fused interleaved D=64 RoPE + post-RoPE unit-weight RMSNorm (MobileMoE on MoELlm VM!)
    if (mInterleaved) {
        uint32_t ropeArg = static_cast<uint32_t>(mRopeCutHeadDim) | (1U << 16U);
        if (mNormAfter)
            ropeArg |= (1U << 17U);
        if (mUnitGamma)
            ropeArg |= (1U << 18U);
        int32_t cmd[16] = {};
        cmd[0] = static_cast<int32_t>(kVmOpRoPE);
        cmd[1] = S;
        cmd[2] = mNumHead;
        cmd[3] = mKvNumHead;
        cmd[4] = mHeadDim;
        cmd[5] = static_cast<int32_t>(qSrcOff);
        cmd[6] = static_cast<int32_t>(kSrcOff);
        cmd[7] = static_cast<int32_t>(CANNExecutionBackend::getOffset(cosT));
        cmd[8] = static_cast<int32_t>(CANNExecutionBackend::getOffset(sinT));
        cmd[9] = static_cast<int32_t>(qoOff);
        cmd[10] = static_cast<int32_t>(koOff);
        cmd[11] = static_cast<int32_t>(ropeArg);
        cmd[12] = 0;
        cmd[13] = 0;
        cmd[14] = CANNExecutionBackend::floatToBits(mUnitEps);
        const int banks[7] = {qSrcBank, kSrcBank, cosBank, sinBank, qoBank, koBank, -1};
        return bn->pushCmd(inputs, outputs, banks, 7, cmd, static_cast<uint32_t>(CANNVmKind::MoELlm));
    }

    // Fast fused QK-Norm + RoPE path (any D % 64 == 0 in [64, 256], e.g. D=64/128/192/256):
    // Eliminates 2 separate OP1_RMS commands and 6+ MB/layer DDR round-trip!
    if (mQNorm && mKNorm && mHeadDim >= 64 && mHeadDim <= 256 && (mHeadDim % 64 == 0) && mRopeCutHeadDim > 0 &&
        mRopeCutHeadDim <= 128 && (mRopeCutHeadDim % 32 == 0) &&
        mQNorm->gammaSlice.bankId == mKNorm->gammaSlice.bankId && mQNorm->epsilon == mKNorm->epsilon) {
        int32_t cmd[16] = {};
        cmd[0] = static_cast<int32_t>(kVmOpRoPE);
        cmd[1] = S;
        cmd[2] = mNumHead;
        cmd[3] = mKvNumHead;
        cmd[4] = mHeadDim;
        cmd[5] = static_cast<int32_t>(qSrcOff);
        cmd[6] = static_cast<int32_t>(kSrcOff);
        cmd[7] = static_cast<int32_t>(CANNExecutionBackend::getOffset(cosT));
        cmd[8] = static_cast<int32_t>(CANNExecutionBackend::getOffset(sinT));
        cmd[9] = static_cast<int32_t>(qoOff);
        cmd[10] = static_cast<int32_t>(koOff);
        cmd[11] = mRopeCutHeadDim;
        cmd[12] = static_cast<int32_t>(mQNorm->gammaSlice.offset + 1U); // >0 enables fused QK-Norm
        cmd[13] = static_cast<int32_t>(mKNorm->gammaSlice.offset);
        cmd[14] = CANNExecutionBackend::floatToBits(mQNorm->epsilon);
        const int banks[7] = {qSrcBank, kSrcBank, cosBank, sinBank, qoBank, koBank, mQNorm->gammaSlice.bankId};
        return bn->pushCmd(inputs, outputs, banks, 7, cmd, static_cast<uint32_t>(CANNVmKind::CoreLlm));
    }

    // Fallback: separate per-head Q/K RMSNorm (e.g. D=256 partial RoPE on Qwen3.5),
    // then RoPE in-place on Qo/Ko so Q/K input buffers are never mutated.
    if (mQNorm) {
        int32_t qnCmd[16] = {};
        qnCmd[0] = static_cast<int32_t>(kVmOpRmsNorm);
        qnCmd[1] = S * mNumHead;
        qnCmd[2] = mHeadDim;
        qnCmd[3] = static_cast<int32_t>(qSrcOff);
        qnCmd[4] = -1;
        qnCmd[5] = static_cast<int32_t>(mQNorm->gammaSlice.offset);
        qnCmd[6] = 0;
        qnCmd[7] = static_cast<int32_t>(qoOff);
        qnCmd[8] = CANNExecutionBackend::floatToBits(mQNorm->epsilon);
        const int qnBanks[5] = {qSrcBank, -1, -1, qoBank, mQNorm->gammaSlice.bankId};
        ErrorCode rc = bn->pushCmd(inputs, outputs, qnBanks, 5, qnCmd);
        if (rc != NO_ERROR) {
            return rc;
        }
        qSrcOff = qoOff;
        qSrcBank = qoBank;
    }
    if (mKNorm) {
        int32_t knCmd[16] = {};
        knCmd[0] = static_cast<int32_t>(kVmOpRmsNorm);
        knCmd[1] = S * mKvNumHead;
        knCmd[2] = mHeadDim;
        knCmd[3] = static_cast<int32_t>(kSrcOff);
        knCmd[4] = -1;
        knCmd[5] = static_cast<int32_t>(mKNorm->gammaSlice.offset);
        knCmd[6] = 0;
        knCmd[7] = static_cast<int32_t>(koOff);
        knCmd[8] = CANNExecutionBackend::floatToBits(mKNorm->epsilon);
        const int knBanks[5] = {kSrcBank, -1, -1, koBank, mKNorm->gammaSlice.bankId};
        ErrorCode rc = bn->pushCmd(inputs, outputs, knBanks, 5, knCmd);
        if (rc != NO_ERROR) {
            return rc;
        }
        kSrcOff = koOff;
        kSrcBank = koBank;
    }

    int32_t cmd[16] = {};
    cmd[0] = static_cast<int32_t>(kVmOpRoPE);
    cmd[1] = S;
    cmd[2] = mNumHead;
    cmd[3] = mKvNumHead;
    cmd[4] = mHeadDim;
    cmd[5] = static_cast<int32_t>(qSrcOff);
    cmd[6] = static_cast<int32_t>(kSrcOff);
    cmd[7] = static_cast<int32_t>(CANNExecutionBackend::getOffset(cosT));
    cmd[8] = static_cast<int32_t>(CANNExecutionBackend::getOffset(sinT));
    cmd[9] = static_cast<int32_t>(qoOff);
    cmd[10] = static_cast<int32_t>(koOff);
    cmd[11] = mRopeCutHeadDim;

    const int banks[7] = {qSrcBank, kSrcBank, cosBank, sinBank, qoBank, koBank, -1};
    const uint32_t vmKind = (mHeadDim > 128 || mQNorm || mKNorm) ? static_cast<uint32_t>(CANNVmKind::CoreLlm)
                                                                 : static_cast<uint32_t>(CANNVmKind::Default);
    return bn->pushCmd(inputs, outputs, banks, 7, cmd, vmKind);
}

} // namespace CANN
} // namespace MNN
