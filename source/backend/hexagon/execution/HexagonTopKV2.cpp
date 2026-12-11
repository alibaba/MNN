#include "HexagonTopKV2.hpp"

#include <numeric>

#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include "MNN_generated.h"
#include "core/TensorUtils.hpp"
#include "htp_command.h"

namespace MNN {

HexagonTopKV2::HexagonTopKV2(Backend* backend, int k) : HexagonExecution(backend), mK(k) {
}

HexagonTopKV2* HexagonTopKV2::create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs) {
    if (op == nullptr || op->type() != OpType_TopKV2 || inputs.size() != 2 || outputs.size() != 2) {
        return nullptr;
    }
    auto param = op->main_as_TopKV2();
    if (param != nullptr && !param->largest()) {
        return nullptr;
    }
    if (inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr || outputs[1] == nullptr) {
        return nullptr;
    }
    if (inputs[0]->getType().code != halide_type_float || outputs[0]->getType().code != halide_type_float ||
        outputs[1]->getType().code != halide_type_int || outputs[1]->getType().bits != 32) {
        return nullptr;
    }
    if (inputs[1]->getType().code != halide_type_int || inputs[1]->getType().bits != 32 ||
        inputs[1]->elementSize() < 1) {
        return nullptr;
    }
    auto kDes = TensorUtils::getDescribe(inputs[1]);
    auto kPtr = inputs[1]->host<int32_t>();
    if (kPtr == nullptr || kPtr[0] < 1) {
        return nullptr;
    }
    const bool kIsConst = kDes != nullptr && kDes->usage == Tensor::InsideDescribe::CONSTANT;
    const int k = kPtr[0];
    const int dims = inputs[0]->dimensions();
    if (dims > 0 && k > inputs[0]->length(dims - 1)) {
        return nullptr;
    }
    auto inputDes = TensorUtils::getDescribe(inputs[0]);
    auto valueDes = TensorUtils::getDescribe(outputs[0]);
    auto indexDes = TensorUtils::getDescribe(outputs[1]);
    if (inputDes->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        valueDes->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        indexDes->dimensionFormat != MNN_DATA_FORMAT_NCHW) {
        return nullptr;
    }
    if (HexagonRuntime::getDstFunctions() == nullptr) {
        return nullptr;
    }
    auto runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    if ((k > 1 || !kIsConst) && (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_TOPKV2) == 0)) {
        return nullptr;
    }
    if (k > 1 && (outputs[0]->elementSize() % k != 0 || outputs[1]->elementSize() % k != 0)) {
        return nullptr;
    }
    return new HexagonTopKV2(backend, k);
}

ErrorCode HexagonTopKV2::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    std::vector<HexagonCommand>& dst) {
    if (inputs.size() != 2 || outputs.size() != 2) {
        return NOT_SUPPORT;
    }
    const auto input = inputs[0];
    const auto values = outputs[0];
    const auto indices = outputs[1];
    if (input == nullptr || values == nullptr || indices == nullptr) {
        return NOT_SUPPORT;
    }
    // Re-check layout on resize: GeometryTopK forwards NC4HW4 directly when axis switches to last.
    if (TensorUtils::getDescribe(input)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        TensorUtils::getDescribe(values)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        TensorUtils::getDescribe(indices)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        input->getType().code != halide_type_float || values->getType().code != halide_type_float ||
        indices->getType().code != halide_type_int || indices->getType().bits != 32) {
        return NOT_SUPPORT;
    }
    const int dimensions = input->dimensions();
    if (dimensions <= 0) {
        return NOT_SUPPORT;
    }
    const int rowSize = input->length(dimensions - 1);
    if (rowSize <= 0 || input->elementSize() % rowSize != 0) {
        return NOT_SUPPORT;
    }
    int k = mK;
    if (inputs[1] != nullptr && inputs[1]->getType().code == halide_type_int && inputs[1]->getType().bits == 32 &&
        inputs[1]->elementSize() >= 1 && inputs[1]->host<int32_t>() != nullptr) {
        k = inputs[1]->host<int32_t>()[0];
    }
    if (k < 1 || k > rowSize) {
        return NOT_SUPPORT;
    }
    auto runtime = static_cast<const HexagonRuntime*>(backend()->getRuntime());
    if (k > 1 && (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_TOPKV2) == 0)) {
        return NOT_SUPPORT;
    }
    const int rows = input->elementSize() / rowSize;
    if (values->elementSize() != rows * k || indices->elementSize() != rows * k) {
        return NOT_SUPPORT;
    }
    const int inputBytes = HexagonBackend::getBytes(input);
    const int valueBytes = HexagonBackend::getBytes(values);
    const int indexBytes = HexagonBackend::getBytes(indices);
    if (inputBytes != 2 || valueBytes != 2 || indexBytes != 4) {
        return NOT_SUPPORT;
    }

    auto inputDev = HexagonBackend::getDevicePtr(input);
    auto valueDev = HexagonBackend::getDevicePtr(values);
    auto indexDev = HexagonBackend::getDevicePtr(indices);

    int32_t params[3] = {rowSize, rows, k};
    std::vector<std::pair<int, int>> inputFds = {inputDev};
    std::vector<std::pair<int, int>> outputFds = {valueDev, indexDev};

    dst.emplace_back();
    dst.back().build(static_cast<HexagonBackend*>(backend()),
                     k == 1 ? DSP_OP_TOPKV2_K1_FP16 : DSP_OP_TOPKV2_FP16, params,
                     k == 1 ? (int)(2 * sizeof(int32_t)) : (int)sizeof(params),
                     inputFds, outputFds, inputs, outputs);
    return NO_ERROR;
}

bool HexagonTopKV2::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid) {
        return false;
    }
    if (dst == nullptr) {
        return true;
    }
    *dst = new HexagonTopKV2(bn, mK);
    return true;
}

} // namespace MNN
