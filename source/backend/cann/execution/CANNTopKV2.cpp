#include "CANNTopKV2.hpp"

#include <cstring>

#include "MNN_generated.h"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace CANN {

CANNTopKV2* CANNTopKV2::create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) {
    if (!backend || !op || op->main_type() != OpParameter_TopKV2) {
        return nullptr;
    }
    const auto* param = op->main_as_TopKV2();
    if (!param || !param->routeSigmoid() || !param->largest()) {
        return nullptr;
    }
    if (!inputs.empty()) {
        // Output dtypes (e.g. indices DT_INT32) may not be populated until ShapeTopKV2 runs before onResize.
        if (inputs.size() != 4 || outputs.size() != 2 || !inputs[0] || !inputs[1] || !inputs[3] || !outputs[0] ||
            !outputs[1]) {
            return nullptr;
        }
    }
    if (!backend->cannRuntime()->ensureMoeVm()) {
        return nullptr;
    }
    return new CANNTopKV2(backend);
}

CANNTopKV2::CANNTopKV2(CANNExecutionBackend* backend) : Execution(backend) {}

CANNTopKV2::~CANNTopKV2() {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    if (bn && bn->cannRuntime() && mDynamicBias.valid()) {
        bn->cannRuntime()->freeKv(mDynamicBias);
    }
}

bool CANNTopKV2::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!dst) {
        return true;
    }
    *dst = new CANNTopKV2(static_cast<CANNExecutionBackend*>(bn));
    return true;
}

ErrorCode CANNTopKV2::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (inputs.size() != 4 || outputs.size() != 2 || !inputs[0] || !inputs[1] || !inputs[3] || !outputs[0] ||
        !outputs[1] || inputs[0]->getType().code != halide_type_float || inputs[1]->getType().code != halide_type_int ||
        inputs[3]->getType().code != halide_type_float || outputs[0]->getType().code != halide_type_float ||
        outputs[1]->getType().code != halide_type_int) {
        return NOT_SUPPORT;
    }
    return NO_ERROR;
}

ErrorCode CANNTopKV2::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    if (inputs.size() != 4 || outputs.size() != 2 || !inputs[0] || !inputs[1] || !inputs[3] || !outputs[0] ||
        !outputs[1]) {
        return COMPUTE_SIZE_ERROR;
    }
    auto* logits = inputs[0];
    auto* kTensor = inputs[1];
    auto* bias = inputs[3];
    auto* probs = outputs[0];
    auto* indices = outputs[1];

    const int dims = logits->dimensions();
    if (dims < 1 || kTensor->elementSize() < 1) {
        return COMPUTE_SIZE_ERROR;
    }
    const int E = logits->length(dims - 1);
    const int totalElems = logits->elementSize();
    if (E <= 0 || E > 256 || totalElems <= 0 || (totalElems % E) != 0 || bias->elementSize() < E) {
        MNN_ERROR("[MNN_CANN_VM] TopKV2 invalid logits/bias shape: total=%d E=%d bias=%d\n", totalElems, E,
                  bias->elementSize());
        return COMPUTE_SIZE_ERROR;
    }
    const int S = totalElems / E;

    int topK = 0;
    auto* kBn = TensorUtils::getDescribeOrigin(kTensor)->getBackend();
    if (kBn && kBn->type() == MNN_FORWARD_CANN) {
        if (bn->cannRuntime()->hasPendingOverlap(CANNExecutionBackend::getBankId(kTensor),
                                                 CANNExecutionBackend::getOffset(kTensor), sizeof(int32_t),
                                                 /*writeOnly=*/true)) {
            ErrorCode frc = bn->cannRuntime()->flush();
            if (frc != NO_ERROR) {
                return frc;
            }
        }
        const uint8_t* p = CANNExecutionBackend::getHostPtr(kTensor);
        topK = p ? *reinterpret_cast<const int32_t*>(p) : 0;
    } else if (kTensor->host<int32_t>()) {
        topK = kTensor->host<int32_t>()[0];
    }
    if (topK <= 0 || topK > 16 || topK > E) {
        MNN_ERROR("[MNN_CANN_VM] TopKV2 invalid topK=%d (E=%d)\n", topK, E);
        return NOT_SUPPORT;
    }
    if (probs->elementSize() < S * topK || indices->elementSize() < S * topK) {
        return COMPUTE_SIZE_ERROR;
    }

    const auto* biasDes = TensorUtils::getDescribe(bias);
    const auto* biasOriginDes = TensorUtils::getDescribeOrigin(bias);
    const auto* biasBn = biasOriginDes ? biasOriginDes->getBackend() : nullptr;
    const bool biasOnCann = (biasBn != nullptr && biasBn->type() == MNN_FORWARD_CANN);
    int biasBank = biasOnCann ? CANNExecutionBackend::getBankId(bias) : -1;
    uint32_t biasOff = biasOnCann ? CANNExecutionBackend::getOffset(bias) : 0;
    // Note: Pipeline wraps dynamic Module INPUT tensors onto device backends with wrapTensor->usage = CONSTANT
    // (while keeping isMutable = true), so CANN-resident bias tensors bind directly by (biasBank, biasOff) to
    // stay zero-copy for true Const weights and live-updated for dynamic inputs.
    const bool isImmutableCpuBias =
        (!biasOnCann) && biasDes != nullptr && (!biasDes->isMutable) &&
        (biasDes->usage == Tensor::InsideDescribe::CONSTANT || biasDes->usage == Tensor::InsideDescribe::TRAINABLE);
    int cpuBytes = 4, cpuPack = 4;
    if (!biasOnCann) {
        CANNExecutionBackend::getCpuTensorBytesAndPack(bias, biasBn, cpuBytes, cpuPack);
    }
    const uint8_t* biasCpuRaw = (!biasOnCann) ? bias->host<uint8_t>() : nullptr;
    const size_t padE = static_cast<size_t>((E + 15) & ~15);
    const size_t bBytes = padE * sizeof(uint16_t);
    auto convertCpuBiasToFp16 = [&](uint16_t* dst16) {
        if (cpuBytes == 2) {
            std::memcpy(dst16, biasCpuRaw, static_cast<size_t>(E) * sizeof(uint16_t));
        } else {
            CANNExecutionBackend::fp32ToFp16(reinterpret_cast<const float*>(biasCpuRaw), dst16, static_cast<size_t>(E));
        }
    };

    bool boundCpuBias = false;
    bool useDynamicBias = false;
    if (isImmutableCpuBias && biasCpuRaw != nullptr) {
        if (!mSharedBias.valid()) {
            CANNMemSlice sh = bn->cannRuntime()->allocSharedWeight(bBytes);
            if (sh.hostPtr != nullptr) {
                std::vector<uint16_t> tmp(padE, 0);
                convertCpuBiasToFp16(tmp.data());
                bn->cannRuntime()->commitSharedWeight(sh.offset, tmp.data(), bBytes);
                mSharedBias = sh;
            }
        }
        if (mSharedBias.valid()) {
            biasBank = mSharedBias.bankId; // -1 (bank-agnostic!)
            biasOff = mSharedBias.offset;
            boundCpuBias = true;
        }
    }
    if (!biasOnCann && biasCpuRaw != nullptr && !boundCpuBias) {
        if (!mDynamicBias.valid() || mDynamicBiasBytes < bBytes) {
            if (mDynamicBias.valid()) {
                ErrorCode frc = bn->cannRuntime()->flush();
                if (frc != NO_ERROR) {
                    return frc;
                }
                bn->cannRuntime()->freeKv(mDynamicBias);
            }
            mDynamicBias = bn->cannRuntime()->allocKv(bBytes);
            if (!mDynamicBias.valid()) {
                return OUT_OF_MEMORY;
            }
            mDynamicBiasBytes = bBytes;
        } else if (bn->cannRuntime()->hasPendingOverlap(mDynamicBias.bankId, mDynamicBias.offset,
                                                        static_cast<uint32_t>(bBytes))) {
            ErrorCode frc = bn->cannRuntime()->flush();
            if (frc != NO_ERROR) {
                return frc;
            }
        }
        std::memset(mDynamicBias.hostPtr, 0, bBytes);
        convertCpuBiasToFp16(reinterpret_cast<uint16_t*>(mDynamicBias.hostPtr));
        biasBank = mDynamicBias.bankId;
        biasOff = mDynamicBias.offset;
        useDynamicBias = true;
    } else if (!biasOnCann && !boundCpuBias) {
        return COMPUTE_SIZE_ERROR;
    }

    int32_t cmd[16] = {};
    cmd[0] = static_cast<int32_t>(kVmOpMoeTopKRoute);
    cmd[1] = S;
    cmd[2] = E;
    cmd[3] = topK;
    cmd[4] = static_cast<int32_t>(CANNExecutionBackend::getOffset(logits));
    cmd[5] = static_cast<int32_t>(biasOff);
    cmd[6] = static_cast<int32_t>(CANNExecutionBackend::getOffset(probs));
    cmd[7] = static_cast<int32_t>(CANNExecutionBackend::getOffset(indices));

    const int banks[4] = {
        CANNExecutionBackend::getBankId(logits),
        CANNExecutionBackend::getBankId(probs),
        CANNExecutionBackend::getBankId(indices),
        biasBank,
    };
    if (useDynamicBias && mDynamicBias.bankId >= 0) {
        CANNRuntime::PendingRange ranges[4];
        int numRanges = 0;
        auto addTensorRange = [&](const Tensor* t, bool isWrite) {
            const int bid = CANNExecutionBackend::getBankId(t);
            if (bid >= 0) {
                const uint32_t off = CANNExecutionBackend::getOffset(t);
                const uint32_t sz =
                    static_cast<uint32_t>(std::max<size_t>(CANNExecutionBackend::getTensorBytes(t), kVmAlignBytes));
                ranges[numRanges++] = {bid, off, off + sz, isWrite};
            }
        };
        addTensorRange(logits, false);
        ranges[numRanges++] = {mDynamicBias.bankId, mDynamicBias.offset,
                               mDynamicBias.offset + static_cast<uint32_t>(std::max<size_t>(bBytes, kVmAlignBytes)),
                               false};
        addTensorRange(probs, true);
        addTensorRange(indices, true);
        return bn->cannRuntime()->pushCmd(banks, 4, cmd, static_cast<uint32_t>(CANNVmKind::MoELlm), ranges, numRanges);
    }
    if (biasOnCann) {
        return bn->pushCmd({logits, bias}, outputs, banks, 4, cmd, static_cast<uint32_t>(CANNVmKind::MoELlm));
    }
    return bn->pushCmd({logits}, outputs, banks, 4, cmd, static_cast<uint32_t>(CANNVmKind::MoELlm));
}

} // namespace CANN
} // namespace MNN
