#include "CANNUnary.hpp"

#include <cmath>
#include <cstdint>

#include "MNN_generated.h"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace CANN {

CANNUnary* CANNUnary::create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                             const std::vector<Tensor*>& outputs) {
    if (!backend || !op || op->main_type() != OpParameter_UnaryOp) {
        return nullptr;
    }
    if (inputs.size() != 1 || outputs.size() != 1 || !inputs[0] || !outputs[0]) {
        return nullptr;
    }
    if (inputs[0]->getType().code != halide_type_float || outputs[0]->getType().code != halide_type_float) {
        return nullptr;
    }
    const auto* param = op->main_as_UnaryOp();
    if (!param) {
        return nullptr;
    }
    uint32_t mode = 0;
    if (param->opType() == UnaryOpOperation_SILU) {
        mode = 0;
    } else if (param->opType() == UnaryOpOperation_SIGMOID) {
        mode = 1;
    } else {
        return nullptr;
    }
    if (TensorUtils::getDescribe(inputs[0])->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
        TensorUtils::getDescribe(outputs[0])->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
        return nullptr;
    }
    const int elems = inputs[0]->elementSize();
    if (elems > 0 && (elems < 64 || (elems % 16) != 0)) {
        return nullptr;
    }
    return new CANNUnary(backend, mode);
}

CANNUnary::CANNUnary(CANNExecutionBackend* backend, uint32_t unaryMode) : Execution(backend), mUnaryMode(unaryMode) {}

bool CANNUnary::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!dst)
        return true;
    *dst = new CANNUnary(static_cast<CANNExecutionBackend*>(bn), mUnaryMode);
    return true;
}

ErrorCode CANNUnary::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    (void)outputs;
    const int elems = inputs[0]->elementSize();
    if (elems <= 0) {
        MNN_ERROR("[MNN_CANN_VM] Unary invalid empty size: elems=%d\n", elems);
        return NOT_SUPPORT;
    }
    return NO_ERROR;
}

ErrorCode CANNUnary::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    const int total = inputs[0]->elementSize();

    if ((total % 16) == 0) {
        int32_t cmd[16] = {};
        cmd[0] = static_cast<int32_t>(kVmOpUnarySilu);
        cmd[1] = static_cast<int32_t>(total);
        cmd[2] = static_cast<int32_t>(CANNExecutionBackend::getOffset(inputs[0]));
        cmd[3] = static_cast<int32_t>(CANNExecutionBackend::getOffset(outputs[0]));
        cmd[4] = static_cast<int32_t>(mUnaryMode);

        const int banks[2] = {
            CANNExecutionBackend::getBankId(inputs[0]),
            CANNExecutionBackend::getBankId(outputs[0]),
        };
        return bn->pushCmd(inputs, outputs, banks, 2, cmd);
    }

    ErrorCode rc = bn->cannRuntime()->flush();
    if (rc != NO_ERROR) {
        return rc;
    }
    const auto* pi = reinterpret_cast<const uint16_t*>(bn->getHostPtr(inputs[0]));
    auto* po = reinterpret_cast<uint16_t*>(bn->getHostPtr(outputs[0]));
    if (!pi || !po) {
        MNN_ERROR("[MNN_CANN_VM] Unary host fallback null ptr (total=%d)\n", total);
        return COMPUTE_SIZE_ERROR;
    }
    for (int i = 0; i < total; ++i) {
        const float x = CANNExecutionBackend::halfToFloatScalar(pi[i]);
        const float sig = 1.0f / (1.0f + std::exp(-x));
        po[i] = CANNExecutionBackend::floatToHalfScalar(mUnaryMode == 0 ? (x * sig) : sig);
    }
    bn->cannRuntime()->invalidateCpuDecodeCache();
    return NO_ERROR;
}

} // namespace CANN
} // namespace MNN
