#include "CANNLayerNorm.hpp"

#include <cstring>

#include "MNN_generated.h"
#include "core/FileLoader.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace CANN {

CANNLayerNorm* CANNLayerNorm::create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs) {
    if (!backend || !op || op->main_type() != OpParameter_LayerNorm) {
        return nullptr;
    }
    const bool isGatedOp = (op->type() == OpType_GatedRMSNorm);
    if (!((inputs.size() == 1 && outputs.size() == 1) || (inputs.size() == 2 && outputs.size() == 2) ||
          (isGatedOp && inputs.size() == 2 && outputs.size() == 1))) {
        return nullptr;
    }
    for (auto* t : inputs) {
        if (!t || t->getType().code != halide_type_float) {
            return nullptr;
        }
    }
    for (auto* t : outputs) {
        if (!t || t->getType().code != halide_type_float) {
            return nullptr;
        }
    }
    const auto* param = op->main_as_LayerNorm();
    if (!param || !param->useRMSNorm() || param->group() > 1) {
        return nullptr;
    }
    const int axisCount = (param->axis() != nullptr) ? static_cast<int>(param->axis()->size()) : 0;
    if (isGatedOp && param->axis() != nullptr && axisCount != 1) {
        return nullptr;
    }
    if (!isGatedOp && op->defaultDimentionFormat() != MNN_DATA_FORMAT_NC4HW4 && axisCount <= 0) {
        return nullptr;
    }

    // Load gamma & beta pair (inline or external), matching OpCommonUtils::layerNormWeightCount so
    // malformed single-vector ops fall back to CPU with identical semantics.
    std::vector<float> gammaVec;
    std::vector<float> betaVec;
    const bool hasInlineGamma = (param->gamma() != nullptr && param->gamma()->size() > 0);
    const bool hasInlineBeta = (param->beta() != nullptr && param->beta()->size() > 0);
    if (hasInlineGamma || hasInlineBeta) {
        if (!hasInlineGamma || !hasInlineBeta || param->gamma()->size() != param->beta()->size()) {
            return nullptr;
        }
        gammaVec.assign(param->gamma()->data(), param->gamma()->data() + param->gamma()->size());
        betaVec.assign(param->beta()->data(), param->beta()->data() + param->beta()->size());
    } else if (param->external() && param->external()->size() >= 2 && param->external()->data()[0] >= 0 &&
               param->external()->data()[1] > 0 &&
               (param->external()->size() == 2 || param->external()->data()[2] == 0 ||
                param->external()->data()[2] == param->external()->data()[1]) &&
               op->externalPath() != nullptr) {
        const size_t gBytes = static_cast<size_t>(param->external()->data()[1]);
        if ((gBytes % sizeof(float)) != 0) {
            return nullptr;
        }
        gammaVec.resize(gBytes / sizeof(float));
        betaVec.assign(gammaVec.size(), 0.0f);
        FileLoader loader(op->externalPath()->c_str());
        if (!loader.valid()) {
            return nullptr;
        }
        loader.offset(param->external()->data()[0]);
        if (!loader.read(reinterpret_cast<char*>(gammaVec.data()), gBytes)) {
            return nullptr;
        }
        if (param->external()->size() >= 3 && static_cast<size_t>(param->external()->data()[2]) == gBytes &&
            !loader.read(reinterpret_cast<char*>(betaVec.data()), gBytes)) {
            return nullptr;
        }
    } else {
        return nullptr;
    }

    const int H = static_cast<int>(gammaVec.size());
    if (H <= 0 || static_cast<int>(betaVec.size()) != H) {
        return nullptr;
    }

    bool hasNonZeroBeta = false;
    for (int i = 0; i < static_cast<int>(betaVec.size()); ++i) {
        if (betaVec[i] != 0.0f) {
            hasNonZeroBeta = true;
            break;
        }
    }

    const bool npuFastSupported =
        isGatedOp ? (H == 128 && !hasNonZeroBeta) : (H >= 128 && H <= 4096 && (H % 128) == 0 && !hasNonZeroBeta);
    if (!isGatedOp && !npuFastSupported) {
        return nullptr;
    }

    // Compute stable content hash for cross-module deduplication (Prefill + Decode share gammaSlice).
    uint64_t h64 = 1469598103934665603ULL;
    const auto* raw = reinterpret_cast<const uint8_t*>(gammaVec.data());
    const size_t rawLen = gammaVec.size() * sizeof(float);
    for (size_t i = 0; i < rawLen; ++i) {
        h64 ^= raw[i];
        h64 *= 1099511628211ULL;
    }
    if (hasNonZeroBeta) {
        const auto* bRaw = reinterpret_cast<const uint8_t*>(betaVec.data());
        const size_t bLen = betaVec.size() * sizeof(float);
        for (size_t i = 0; i < bLen; ++i) {
            h64 ^= bRaw[i];
            h64 *= 1099511628211ULL;
        }
    }
    char keyBuf[112];
    std::snprintf(keyBuf, sizeof(keyBuf), "ln:%d:%d:%d:%d:%016llx:%08x", isGatedOp ? 1 : 0, npuFastSupported ? 1 : 0, H,
                  hasNonZeroBeta ? 1 : 0, static_cast<unsigned long long>(h64),
                  static_cast<uint32_t>(CANNExecutionBackend::floatToBits(param->epsilon())));

    auto cached = backend->cannRuntime()->getOrCreateResource(keyBuf, [&]() -> std::shared_ptr<void> {
        auto res = std::make_shared<Resource>();
        res->runtime = backend->cannRuntime();
        res->gammaSize = H;
        res->axisCount = axisCount;
        res->epsilon = param->epsilon();
        res->hasNonZeroBeta = hasNonZeroBeta;
        res->hostGamma = gammaVec;
        res->hostBeta = betaVec;
        if (!npuFastSupported) {
            return res;
        }
        const size_t gBytes = static_cast<size_t>(H) * sizeof(uint16_t);
        // Prefer mirrored bank-agnostic shared header so RMSNorm NEVER consumes a bank slot!
        res->gammaSlice = backend->cannRuntime()->allocSharedWeight(gBytes);
        if (res->gammaSlice.hostPtr != nullptr) {
            std::vector<uint16_t> fp16Gamma(static_cast<size_t>(H));
            CANNExecutionBackend::fp32ToFp16(gammaVec.data(), fp16Gamma.data(), static_cast<size_t>(H));
            backend->cannRuntime()->commitSharedWeight(res->gammaSlice.offset, fp16Gamma.data(), gBytes);
            return res;
        }
        res->gammaSlice = backend->cannRuntime()->allocStatic(gBytes);
        if (!res->gammaSlice.valid()) {
            return isGatedOp ? res : nullptr;
        }
        CANNExecutionBackend::fp32ToFp16(gammaVec.data(), reinterpret_cast<uint16_t*>(res->gammaSlice.hostPtr),
                                         static_cast<size_t>(H));
        return res;
    });
    if (!cached) {
        return nullptr;
    }
    return new CANNLayerNorm(backend, std::static_pointer_cast<Resource>(cached));
}

CANNLayerNorm::CANNLayerNorm(CANNExecutionBackend* backend, std::shared_ptr<Resource> res)
    : Execution(backend), mResource(std::move(res)) {}

bool CANNLayerNorm::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!dst) {
        return true;
    }
    *dst = new CANNLayerNorm(static_cast<CANNExecutionBackend*>(bn), mResource);
    return true;
}

ErrorCode CANNLayerNorm::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (inputs.empty() || outputs.empty() || !inputs[0] || !outputs[0]) {
        return NOT_SUPPORT;
    }
    const int H = mResource->gammaSize;
    const Tensor* x0 = inputs[0];
    const int rank = x0->dimensions();
    const bool isGated = (inputs.size() == 2 && outputs.size() == 1);
    const bool isNc4 = (TensorUtils::getDescribe(x0)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4);
    if (isNc4) {
        if (rank < 2 || x0->length(1) != H) {
            return NOT_SUPPORT;
        }
        for (int d = 2; d < rank; ++d) {
            if (x0->length(d) != 1) {
                return NOT_SUPPORT;
            }
        }
    } else if (!isGated) {
        if (mResource->axisCount <= 0 || mResource->axisCount > rank) {
            return NOT_SUPPORT;
        }
        int64_t inner = 1;
        for (int d = rank - mResource->axisCount; d < rank; ++d) {
            if (x0->length(d) <= 0) {
                return NOT_SUPPORT;
            }
            inner *= static_cast<int64_t>(x0->length(d));
        }
        if (inner != static_cast<int64_t>(H)) {
            return NOT_SUPPORT;
        }
    }
    return NO_ERROR;
}

ErrorCode CANNLayerNorm::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    const int H = mResource->gammaSize;
    const bool isFusedRes = (inputs.size() == 2 && outputs.size() == 2);
    const bool isGated = (inputs.size() == 2 && outputs.size() == 1);
    const size_t totalElems = isGated ? static_cast<size_t>(TensorUtils::getRawSize(inputs[0]))
                                      : static_cast<size_t>(inputs[0]->elementSize());
    if (H <= 0 || totalElems == 0 || (totalElems % static_cast<size_t>(H)) != 0) {
        MNN_ERROR("[MNN_CANN_VM] LayerNorm shape mismatch: total=%zu H=%d\n", totalElems, H);
        return COMPUTE_SIZE_ERROR;
    }
    if (isGated && (static_cast<size_t>(TensorUtils::getRawSize(inputs[1])) != totalElems ||
                    static_cast<size_t>(TensorUtils::getRawSize(outputs[0])) != totalElems)) {
        MNN_ERROR("[MNN_CANN_VM] GatedRMSNorm raw size mismatch\n");
        return COMPUTE_SIZE_ERROR;
    }
    const uint32_t M = static_cast<uint32_t>(totalElems / static_cast<size_t>(H));

    // General host fallback for GatedRMSNorm shapes other than H == 128 or non-zero beta.
    if (isGated && (mResource->hasNonZeroBeta || H != 128 ||
                    (!mResource->gammaSlice.valid() && !mResource->gammaSlice.isSharedConst()))) {
        ErrorCode rc = bn->cannRuntime()->flush();
        if (rc != NO_ERROR) {
            return rc;
        }
        const auto* xPtr = reinterpret_cast<const uint16_t*>(bn->getHostPtr(inputs[0]));
        const auto* zPtr = reinterpret_cast<const uint16_t*>(bn->getHostPtr(inputs[1]));
        auto* yPtr = reinterpret_cast<uint16_t*>(bn->getHostPtr(outputs[0]));
        if (!xPtr || !zPtr || !yPtr) {
            return COMPUTE_SIZE_ERROR;
        }
        const float* gamma = mResource->hostGamma.data();
        const float* beta = mResource->hostBeta.empty() ? nullptr : mResource->hostBeta.data();
        const float eps = mResource->epsilon;
        const float invH = 1.0f / static_cast<float>(H);
        for (uint32_t row = 0; row < M; ++row) {
            const size_t base = static_cast<size_t>(row) * static_cast<size_t>(H);
            float ss = 0.0f;
            for (int c = 0; c < H; ++c) {
                const float xv = CANNExecutionBackend::halfToFloatScalar(xPtr[base + c]);
                ss += xv * xv;
            }
            const float invRms = 1.0f / std::sqrt(ss * invH + eps);
            for (int c = 0; c < H; ++c) {
                const float xv = CANNExecutionBackend::halfToFloatScalar(xPtr[base + c]);
                const float zv = CANNExecutionBackend::halfToFloatScalar(zPtr[base + c]);
                const float normed = xv * invRms * gamma[c] + (beta ? beta[c] : 0.0f);
                const float siluZ = zv / (1.0f + std::exp(-zv));
                yPtr[base + c] = CANNExecutionBackend::floatToHalfScalar(normed * siluZ);
            }
        }
        bn->cannRuntime()->invalidateCpuDecodeCache();
        return NO_ERROR;
    }

    int32_t cmd[16] = {};
    cmd[0] = static_cast<int32_t>(kVmOpRmsNorm);
    cmd[1] = static_cast<int32_t>(M);
    cmd[2] = static_cast<int32_t>(H);
    cmd[3] = static_cast<int32_t>(CANNExecutionBackend::getOffset(inputs[0]));
    cmd[4] = (isFusedRes || isGated) ? static_cast<int32_t>(CANNExecutionBackend::getOffset(inputs[1])) : -1;
    cmd[5] = static_cast<int32_t>(mResource->gammaSlice.offset);
    // MNN fused 2-output LayerNorm convention: outputs[0] = residualSum, outputs[1] = normalizedOut.
    // GatedRMSNorm convention: cmd[6] = -2 signals RMSNorm(in0) * SiLU(in1) -> cmd[7].
    cmd[6] = isFusedRes ? static_cast<int32_t>(CANNExecutionBackend::getOffset(outputs[0])) : (isGated ? -2 : 0);
    cmd[7] = isFusedRes ? static_cast<int32_t>(CANNExecutionBackend::getOffset(outputs[1]))
                        : static_cast<int32_t>(CANNExecutionBackend::getOffset(outputs[0]));
    cmd[8] = CANNExecutionBackend::floatToBits(mResource->epsilon);

    const int banks[5] = {
        CANNExecutionBackend::getBankId(inputs[0]),
        (isFusedRes || isGated) ? CANNExecutionBackend::getBankId(inputs[1]) : -1,
        isFusedRes ? CANNExecutionBackend::getBankId(outputs[0]) : -1,
        isFusedRes ? CANNExecutionBackend::getBankId(outputs[1]) : CANNExecutionBackend::getBankId(outputs[0]),
        mResource->gammaSlice.bankId,
    };
    const uint32_t vmKind =
        isGated ? static_cast<uint32_t>(CANNVmKind::CoreLlm) : static_cast<uint32_t>(CANNVmKind::Default);
    return bn->pushCmd(inputs, outputs, banks, 5, cmd, vmKind);
}

} // namespace CANN
} // namespace MNN
