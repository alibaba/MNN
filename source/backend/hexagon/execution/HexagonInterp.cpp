#include "HexagonInterp.hpp"

#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include "MNN_generated.h"
#include "htp_command.h"
#include <cstring>

namespace MNN {

HexagonInterp::HexagonInterp(Backend* backend, float widthScale, float widthOffset, float heightScale,
                             float heightOffset)
    : HexagonExecution(backend), mWidthScale(widthScale), mWidthOffset(widthOffset), mHeightScale(heightScale),
      mHeightOffset(heightOffset) {
}

static bool interpTensorsSupported(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (inputs.size() != 1 || outputs.size() != 1) {
        return false;
    }
    auto input = inputs[0];
    auto output = outputs[0];
    if (input == nullptr || output == nullptr || input->dimensions() != 4 || output->dimensions() != 4 ||
        input->getType().code != halide_type_float || output->getType().code != halide_type_float ||
        HexagonBackend::getBytes(input) != 2 || HexagonBackend::getBytes(output) != 2) {
        return false;
    }
    auto inDes = TensorUtils::getDescribe(input);
    auto outDes = TensorUtils::getDescribe(output);
    if (inDes == nullptr || outDes == nullptr ||
        inDes->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
        outDes->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
        return false;
    }
    if (input->batch() != output->batch() || input->channel() != output->channel()) {
        return false;
    }
    return true;
}

HexagonInterp* HexagonInterp::create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs) {
    if (op == nullptr || op->type() != OpType_Interp || op->main_type() != OpParameter_Interp) {
        return nullptr;
    }
    auto interp = op->main_as_Interp();
    if (interp == nullptr || interp->resizeType() != 1) {
        return nullptr;  // only nearest neighbour for now
    }
    if (!inputs.empty() || !outputs.empty()) {
        if (!interpTensorsSupported(inputs, outputs)) {
            return nullptr;
        }
    }
    if (HexagonRuntime::getDstFunctions() == nullptr) {
        return nullptr;
    }
    auto runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    if (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_INTERP) == 0 ||
        runtime->info().vectorSize != 64) {
        return nullptr;  // skel predates DSP_OP_INTERP or non-pack64; fall back to CPU
    }
    return new HexagonInterp(backend, interp->widthScale(), interp->widthOffset(), interp->heightScale(),
                             interp->heightOffset());
}

ErrorCode HexagonInterp::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    std::vector<HexagonCommand>& dst) {
    if (!interpTensorsSupported(inputs, outputs)) {
        return NOT_SUPPORT;
    }
    auto input = inputs[0];
    auto output = outputs[0];
    if (input->batch() <= 0 || input->channel() <= 0 || input->height() <= 0 || input->width() <= 0 ||
        output->height() <= 0 || output->width() <= 0) {
        return NOT_SUPPORT;
    }
    auto srcDev = HexagonBackend::getDevicePtr(input);
    auto dstDev = HexagonBackend::getDevicePtr(output);
    if (srcDev.first <= 0 || dstDev.first <= 0) {
        return NOT_SUPPORT;
    }
    auto pack = static_cast<const HexagonRuntime*>(backend()->getRuntime())->info().vectorSize;

    struct InterpParam {
        int32_t batch;
        int32_t cPack;
        int32_t inH;
        int32_t inW;
        int32_t outH;
        int32_t outW;
        float hScale;
        float hOffset;
        float wScale;
        float wOffset;
    } __attribute__((packed));

    InterpParam params;
    ::memset(&params, 0, sizeof(params));
    params.batch = input->batch();
    params.cPack = UP_DIV(input->channel(), pack);
    params.inH = input->height();
    params.inW = input->width();
    params.outH = output->height();
    params.outW = output->width();
    params.hScale = mHeightScale;
    params.hOffset = mHeightOffset;
    params.wScale = mWidthScale;
    params.wOffset = mWidthOffset;

    std::vector<std::pair<int, int>> inputFds = {srcDev};
    std::vector<std::pair<int, int>> outputFds = {dstDev};
    dst.emplace_back();
    dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_INTERP, &params, sizeof(params),
                     inputFds, outputFds, inputs, outputs);
    return NO_ERROR;
}

bool HexagonInterp::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid) {
        return false;
    }
    if (dst == nullptr) {
        return true;
    }
    if (!canCloneTo(bn)) {
        return false;
    }
    *dst = new HexagonInterp(bn, mWidthScale, mWidthOffset, mHeightScale, mHeightOffset);
    return true;
}

} // namespace MNN
