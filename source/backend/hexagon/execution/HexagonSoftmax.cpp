#include "HexagonSoftmax.hpp"

#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include "MNN_generated.h"
#include "core/TensorUtils.hpp"
#include "htp_command.h"

namespace MNN {

HexagonSoftmax::HexagonSoftmax(Backend* backend, int axis) : HexagonExecution(backend), mAxis(axis) {
}

HexagonSoftmax* HexagonSoftmax::create(Backend* backend, const Op* op,
                                       const std::vector<Tensor*>& inputs,
                                       const std::vector<Tensor*>& outputs) {
    if (op == nullptr || op->type() != OpType_Softmax || inputs.size() != 1 || outputs.size() != 1) {
        return nullptr;
    }
    if (inputs[0] == nullptr || outputs[0] == nullptr) {
        return nullptr;
    }
    auto axis = op->main_as_Axis();
    if (axis == nullptr) {
        return nullptr;
    }
    if (HexagonRuntime::getDstFunctions() == nullptr) {
        return nullptr;
    }
    auto inputDes = TensorUtils::getDescribe(inputs[0]);
    auto outputDes = TensorUtils::getDescribe(outputs[0]);
    const bool nchw = inputDes->dimensionFormat == MNN_DATA_FORMAT_NCHW &&
                      outputDes->dimensionFormat == MNN_DATA_FORMAT_NCHW;
    // Packed NC4HW4 [1, C, 1, 1] axis=1 is physically flat [C]; onBuildCmd zeroes the pack tail.
    const int dims = inputs[0]->dimensions();
    int axisValue = axis->axis();
    if (axisValue < 0) {
        axisValue += dims;
    }
    const bool packedFlat = inputDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 &&
                            outputDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 &&
                            dims == 4 && axisValue == 1 && inputs[0]->length(0) == 1 &&
                            inputs[0]->height() == 1 && inputs[0]->width() == 1;
    if (!nchw && !packedFlat) {
        return nullptr;
    }
    if (inputs[0]->getType().code != halide_type_float || outputs[0]->getType().code != halide_type_float) {
        return nullptr;
    }
    if (HexagonBackend::getBytes(inputs[0]) != 2 || HexagonBackend::getBytes(outputs[0]) != 2) {
        return nullptr;
    }
    return new HexagonSoftmax(backend, axis->axis());
}

ErrorCode HexagonSoftmax::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                     std::vector<HexagonCommand>& dst) {
    if (inputs.size() != 1 || outputs.size() != 1) {
        return NOT_SUPPORT;
    }
    const auto input = inputs[0];
    const auto output = outputs[0];
    if (input == nullptr || output == nullptr) {
        return INPUT_DATA_ERROR;
    }
    if (input->getType().code != halide_type_float || output->getType().code != halide_type_float) {
        return NOT_SUPPORT;
    }
    if (HexagonBackend::getBytes(input) != 2 || HexagonBackend::getBytes(output) != 2) {
        return NOT_SUPPORT;
    }
    if (input->elementSize() != output->elementSize()) {
        return NOT_SUPPORT;
    }

    const int dimensions = input->dimensions();
    if (dimensions <= 0) {
        return NOT_SUPPORT;
    }
    int axis = mAxis;
    if (axis < 0) {
        axis += dimensions;
    }
    if (axis < 0 || axis >= dimensions) {
        return NOT_SUPPORT;
    }

    int outside = 1;
    int channel = input->length(axis);
    int inside = 1;
    for (int i = 0; i < axis; ++i) {
        outside *= input->length(i);
    }
    for (int i = axis + 1; i < dimensions; ++i) {
        inside *= input->length(i);
    }
    if (outside <= 0 || channel <= 0 || inside <= 0) {
        return NOT_SUPPORT;
    }

    // Re-validate tensor formats on resize: NC4HW4 is physically flat ONLY for [1, C, 1, 1] axis=1.
    const auto inDes = TensorUtils::getDescribe(input);
    const auto outDes = TensorUtils::getDescribe(output);
    const bool nchw = inDes != nullptr && outDes != nullptr &&
                      inDes->dimensionFormat == MNN_DATA_FORMAT_NCHW &&
                      outDes->dimensionFormat == MNN_DATA_FORMAT_NCHW;
    const bool packedFlat = inDes != nullptr && outDes != nullptr &&
                            inDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 &&
                            outDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 &&
                            dimensions == 4 && axis == 1 && outside == 1 && inside == 1;
    if (!nchw && !packedFlat) {
        return NOT_SUPPORT;
    }

    auto srcDev = HexagonBackend::getDevicePtr(input);
    auto dstDev = HexagonBackend::getDevicePtr(output);
    if (srcDev.first <= 0 || dstDev.first <= 0) {
        return NOT_SUPPORT;
    }

    // 5th param: packed-flat [1,C,1,1] padded lane count for in-kernel tail zeroing (0 otherwise).
    int32_t params[5] = {outside, channel, inside, 2, 0};
    std::vector<std::pair<int, int>> inputFds = {srcDev};
    std::vector<std::pair<int, int>> outputFds = {dstDev};

    if (packedFlat) {
        auto hexBackend = static_cast<HexagonBackend*>(backend());
        auto runtime = static_cast<const HexagonRuntime*>(hexBackend->getRuntime());
        const int pack = runtime->info().vectorSize;
        const int padded = (channel + pack - 1) / pack * pack;
        if (padded > channel) {
            if ((runtime->info().capabilities & DSP_CAP_SOFTMAX_PADZERO) != 0) {
                params[4] = padded;
            } else {
                // Pre-PADZERO skel: emit DSP_OP_ZERO before DSP_OP_SOFTMAX to zero pack tail in order.
                if (input == output || srcDev == dstDev) {
                    return NOT_SUPPORT;
                }
                int32_t zeroBytes = padded * 2;
                dst.emplace_back();
                dst.back().build(hexBackend, DSP_OP_ZERO, &zeroBytes, sizeof(zeroBytes),
                                 {}, outputFds, {}, outputs);
            }
        }
    }

    dst.emplace_back();
    dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_SOFTMAX, params, sizeof(params),
                     inputFds, outputFds, inputs, outputs);
    return NO_ERROR;
}

bool HexagonSoftmax::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid) {
        return false;
    }
    if (dst == nullptr) {
        return true;
    }
    if (!canCloneTo(bn)) {
        return false;
    }
    *dst = new HexagonSoftmax(bn, mAxis);
    return true;
}

} // namespace MNN
