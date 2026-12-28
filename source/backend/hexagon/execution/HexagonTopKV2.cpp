#include "HexagonTopKV2.hpp"

#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include "MNN_generated.h"
#include "core/TensorUtils.hpp"
#include "htp_command.h"

namespace MNN {

static bool supportsSmallTopK(Backend* backend) {
    if (backend == nullptr || backend->type() != MNN_FORWARD_HEXAGON) {
        return false;
    }
    const auto runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    return runtime != nullptr && (runtime->info().capabilities & DSP_CAP_TOPKV2_SMALL) != 0;
}

static bool supportsGeneralTopK(Backend* backend) {
    if (backend == nullptr || backend->type() != MNN_FORWARD_HEXAGON) {
        return false;
    }
    const auto runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    return runtime != nullptr && (runtime->info().capabilities & DSP_CAP_TOPKV2) != 0;
}

HexagonTopKV2::HexagonTopKV2(Backend* backend, int k, bool routeSigmoid)
    : HexagonExecution(backend), mK(k), mRouteSigmoid(routeSigmoid) {}

HexagonTopKV2* HexagonTopKV2::create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs) {
    if (op == nullptr || op->type() != OpType_TopKV2 || outputs.size() != 2) {
        return nullptr;
    }
    auto param = op->main_as_TopKV2();
    const bool routeSigmoid = param != nullptr && param->routeSigmoid();
    if ((param != nullptr && !param->largest()) || inputs.size() != (routeSigmoid ? 4 : 2)) {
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
    if (routeSigmoid) {
        if (!kIsConst || k > DSP_TOPKV2_SMALL_MAX_K || !supportsSmallTopK(backend)) {
            return nullptr;
        }
    } else if (k > 1 || !kIsConst) {
        const bool smallOk = kIsConst && k <= DSP_TOPKV2_SMALL_MAX_K && supportsSmallTopK(backend);
        if (!smallOk && !supportsGeneralTopK(backend)) {
            return nullptr;
        }
    }
    auto inputDes = TensorUtils::getDescribe(inputs[0]);
    auto valueDes = TensorUtils::getDescribe(outputs[0]);
    auto indexDes = TensorUtils::getDescribe(outputs[1]);
    if (inputDes->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        valueDes->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        indexDes->dimensionFormat != MNN_DATA_FORMAT_NCHW) {
        return nullptr;
    }
    if (routeSigmoid) {
        auto axisTensor = inputs[2];
        auto bias = inputs[3];
        if (axisTensor == nullptr || axisTensor->getType().code != halide_type_int ||
            axisTensor->getType().bits != 32 || axisTensor->elementSize() < 1 ||
            axisTensor->host<int32_t>() == nullptr) {
            return nullptr;
        }
        const int axisVal = axisTensor->host<int32_t>()[0];
        if ((axisVal != -1 && (dims <= 0 || axisVal != dims - 1)) || bias == nullptr ||
            bias->getType().code != halide_type_float ||
            TensorUtils::getDescribe(bias)->dimensionFormat != MNN_DATA_FORMAT_NCHW) {
            return nullptr;
        }
    }
    if (HexagonRuntime::getDstFunctions() == nullptr) {
        return nullptr;
    }
    if (!routeSigmoid && k > 1 && (outputs[0]->elementSize() % k != 0 || outputs[1]->elementSize() % k != 0)) {
        return nullptr;
    }
    return new HexagonTopKV2(backend, k, routeSigmoid);
}

ErrorCode HexagonTopKV2::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    std::vector<HexagonCommand>& dst) {
    if (inputs.size() != (mRouteSigmoid ? 4 : 2) || outputs.size() != 2) {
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
    int k = mK;
    if (inputs[1] != nullptr && inputs[1]->getType().code == halide_type_int && inputs[1]->getType().bits == 32 &&
        inputs[1]->elementSize() >= 1 && inputs[1]->host<int32_t>() != nullptr) {
        k = inputs[1]->host<int32_t>()[0];
    }
    if (k < 1 || rowSize < k || input->elementSize() % rowSize != 0) {
        return NOT_SUPPORT;
    }
    const bool useK1 = k == 1 && !mRouteSigmoid;
    const bool useSmall = mRouteSigmoid || (!useK1 && k <= DSP_TOPKV2_SMALL_MAX_K && supportsSmallTopK(backend()));
    if (mRouteSigmoid && (k > DSP_TOPKV2_SMALL_MAX_K || !supportsSmallTopK(backend()))) {
        return NOT_SUPPORT;
    }
    if (!useK1 && !useSmall && !supportsGeneralTopK(backend())) {
        return NOT_SUPPORT;
    }
    const int rows = input->elementSize() / rowSize;
    const auto selectedSize = (int64_t)rows * k;
    if (rows <= 0 || values->elementSize() != (mRouteSigmoid ? (int64_t)rows * rowSize : selectedSize) ||
        indices->elementSize() != selectedSize) {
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

    std::vector<std::pair<int, int>> inputFds = {inputDev};
    std::vector<Tensor*> cmdInputs = {input};
    if (mRouteSigmoid) {
        auto axisTensor = inputs[2];
        auto bias = inputs[3];
        if (axisTensor == nullptr || axisTensor->getType().code != halide_type_int ||
            axisTensor->getType().bits != 32 || axisTensor->elementSize() < 1 ||
            axisTensor->host<int32_t>() == nullptr) {
            return NOT_SUPPORT;
        }
        const int axisVal = axisTensor->host<int32_t>()[0];
        if (axisVal != -1 && axisVal != dimensions - 1) {
            return NOT_SUPPORT;
        }
        if (bias == nullptr || bias->getType().code != halide_type_float ||
            TensorUtils::getDescribe(bias)->dimensionFormat != MNN_DATA_FORMAT_NCHW || bias->elementSize() != rowSize ||
            HexagonBackend::getBytes(bias) != 2) {
            return NOT_SUPPORT;
        }
        inputFds.emplace_back(HexagonBackend::getDevicePtr(bias));
        cmdInputs.emplace_back(bias);
    }
    std::vector<std::pair<int, int>> outputFds = {valueDev, indexDev};

    int32_t params[3] = {rowSize, rows, k};
    const int opType = useK1 ? DSP_OP_TOPKV2_K1_FP16 : (useSmall ? DSP_OP_TOPKV2_SMALL_FP16 : DSP_OP_TOPKV2_FP16);
    dst.emplace_back();
    dst.back().build(static_cast<HexagonBackend*>(backend()), opType, params,
                     useK1 ? (int)(2 * sizeof(int32_t)) : (int)sizeof(params), inputFds, outputFds, cmdInputs, outputs);
    return NO_ERROR;
}

bool HexagonTopKV2::onClone(Backend* bn, const Op* op, Execution** dst) {
    const auto param = op == nullptr ? nullptr : op->main_as_TopKV2();
    if (!mValid || (param != nullptr && (!param->largest() || mRouteSigmoid != param->routeSigmoid()))) {
        return false;
    }
    if (dst == nullptr) {
        return true;
    }
    if (!canCloneTo(bn)) {
        return false;
    }
    if (mRouteSigmoid && !supportsSmallTopK(bn)) {
        return false;
    }
    if (!mRouteSigmoid && mK > 1 && !(mK <= DSP_TOPKV2_SMALL_MAX_K && supportsSmallTopK(bn)) &&
        !supportsGeneralTopK(bn)) {
        return false;
    }
    *dst = new HexagonTopKV2(bn, mK, mRouteSigmoid);
    return true;
}

HexagonArgMax::HexagonArgMax(Backend* backend, int axis) : HexagonExecution(backend), mAxis(axis) {}

HexagonArgMax* HexagonArgMax::create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs) {
    if (op == nullptr || op->type() != OpType_ArgMax || inputs.size() != 1 || outputs.size() != 1) {
        return nullptr;
    }
    auto param = op->main_as_ArgMax();
    if (param == nullptr || param->outMaxVal() || param->topK() < 0 || param->topK() > 1) {
        return nullptr;
    }
    if (inputs[0] == nullptr || outputs[0] == nullptr) {
        return nullptr;
    }
    if (inputs[0]->getType().code != halide_type_float || outputs[0]->getType().code != halide_type_int ||
        outputs[0]->getType().bits != 32) {
        return nullptr;
    }
    if (TensorUtils::getDescribe(inputs[0])->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        TensorUtils::getDescribe(outputs[0])->dimensionFormat != MNN_DATA_FORMAT_NCHW) {
        return nullptr;
    }
    const int dims = inputs[0]->dimensions();
    const int rawAxis = param->axis();
    if (dims > 0) {
        const int resolvedAxis = rawAxis < 0 ? (dims + rawAxis) : rawAxis;
        if (resolvedAxis != dims - 1) {
            return nullptr;
        }
    } else if (rawAxis != -1) {
        return nullptr;
    }
    const auto* runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    if (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_TOPKV2_ARGMAX) == 0) {
        return nullptr;
    }
    if (HexagonRuntime::getDstFunctions() == nullptr) {
        return nullptr;
    }
    return new HexagonArgMax(backend, rawAxis);
}

ErrorCode HexagonArgMax::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    std::vector<HexagonCommand>& dst) {
    if (inputs.size() != 1 || outputs.size() != 1 || inputs[0] == nullptr || outputs[0] == nullptr) {
        return NOT_SUPPORT;
    }
    const auto input = inputs[0];
    const auto output = outputs[0];
    if (TensorUtils::getDescribe(input)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        TensorUtils::getDescribe(output)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        input->getType().code != halide_type_float || output->getType().code != halide_type_int ||
        output->getType().bits != 32) {
        return NOT_SUPPORT;
    }
    const int dims = input->dimensions();
    if (dims <= 0) {
        return NOT_SUPPORT;
    }
    const int axis = mAxis < 0 ? (dims + mAxis) : mAxis;
    if (axis != dims - 1) {
        return NOT_SUPPORT;
    }
    const int rowSize = input->length(axis);
    if (rowSize <= 0 || input->elementSize() % rowSize != 0) {
        return NOT_SUPPORT;
    }
    const int rows = input->elementSize() / rowSize;
    if (rows <= 0 || output->elementSize() != rows || HexagonBackend::getBytes(input) != 2 ||
        HexagonBackend::getBytes(output) != 4) {
        return NOT_SUPPORT;
    }
    auto inputDev = HexagonBackend::getDevicePtr(input);
    auto indexDev = HexagonBackend::getDevicePtr(output);
    int32_t params[2] = {rowSize, rows};
    dst.emplace_back();
    dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_TOPKV2_K1_FP16, params, (int)sizeof(params),
                     {inputDev}, {{-1, 0}, indexDev}, {input}, {output});
    return NO_ERROR;
}

} // namespace MNN
