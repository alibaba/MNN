//
//  HyperConnectionExecution.cpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "backend/opencl/execution/image/CommonExecution.hpp"
#include "core/AttentionCommon.hpp"

namespace MNN {
namespace OpenCL {

class HyperConnectionExecution : public CommonExecution {
public:
    HyperConnectionExecution(Backend* backend, const Op* op, const HyperConnectionConfig& config, bool image)
        : CommonExecution(backend, op), mConfig(config), mImage(image) {}

    ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        auto clBackend = static_cast<OpenCLBackend*>(backend());
        auto runtime = clBackend->getOpenCLRuntime();
        const int seq = inputs[0]->length(1);
        const int rows = inputs[0]->length(0) * seq;
        auto nhwc = [](const Tensor* tensor) {
            return int(TensorUtils::getDescribe(tensor)->dimensionFormat == MNN_DATA_FORMAT_NHWC);
        };
        const int rowGroups = mImage && !nhwc(inputs[0]) ? inputs[0]->length(0) * ((seq - 1) / 4 + 1) : rows;
        const bool norm = mConfig.phase == 0;
        const std::string kernelName = norm ? "hc_norm" : "hc_pointwise";
        mUnits.resize(outputs.size());
        for (int target = 0; target < outputs.size(); ++target) {
            auto& unit = mUnits[target];
            uint32_t local = 64;
            while (local > runtime->getMaxWorkItemSizes()[0]) {
                local /= 2;
            }
            while (true) {
                std::set<std::string> options{"-DHC_LOCAL_SIZE=" + std::to_string(local)};
                if (mImage) {
                    options.emplace("-DHC_IMAGE");
                }
                unit.kernel = runtime->buildKernel("hyper_connection", kernelName, options, clBackend->getPrecision());
                OPENCL_CHECK_KERNEL(unit.kernel);
                if (local <= runtime->getMaxWorkGroupSize(unit.kernel)) {
                    break;
                }
                if (local == 1) {
                    return NOT_SUPPORT;
                }
                local /= 2;
            }
            uint32_t arg = 0;
            cl_int status = CL_SUCCESS;
            auto setTensor = [&](const Tensor* tensor) {
                if (mImage) {
                    status |= unit.kernel->get().setArg(arg++, openCLImage(tensor));
                }
#ifndef MNN_OPENCL_BUFFER_CLOSED
                else {
                    status |= unit.kernel->get().setArg(arg++, openCLBuffer(tensor));
                }
#endif
            };
            auto setInt = [&](int value) { status |= unit.kernel->get().setArg(arg++, value); };
            auto auxiliary = inputs.size() > 1 ? inputs[1] : inputs[0];
            auto injection = inputs.size() > 2 ? inputs[2] : inputs[0];
            setTensor(inputs[0]);
            setTensor(auxiliary);
            if (!norm) {
                setTensor(injection);
            }
            setTensor(outputs[target]);
            const int outWidth = outputs[target]->length(2);
            const int jobs = rowGroups * outWidth;
            std::vector<uint32_t> global;
            if (norm) {
                setInt(mConfig.streams);
                setInt(mConfig.hiddenSize);
                setInt(seq);
                setInt(nhwc(inputs[0]));
                status |= unit.kernel->get().setArg(arg++, mConfig.epsilon);
                global = {local, static_cast<uint32_t>(rowGroups * mConfig.streams)};
            } else {
                for (int value : {mConfig.phase, mConfig.streams, mConfig.hiddenSize, mConfig.rank, mConfig.hasInject,
                                  target, seq, nhwc(inputs[0]), nhwc(auxiliary), nhwc(injection), outWidth, jobs}) {
                    setInt(value);
                }
                global = {static_cast<uint32_t>(jobs), 1};
            }
            MNN_CHECK_CL_SUCCESS(status, "setArg HyperConnection");
            unit.globalWorkSize = {global[0], global[1]};
            unit.localWorkSize = {local, 1};
            clBackend->recordKernel2d(unit.kernel, global, {local, 1});
        }
        return NO_ERROR;
    }

private:
    HyperConnectionConfig mConfig;
    bool mImage;
};

template <bool Image>
class HyperConnectionCreator : public OpenCLBackend::Creator {
public:
    Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs, const Op* op,
                        Backend* backend) const override {
        HyperConnectionConfig config;
        if (!validateHyperConnection(op, inputs, outputs, &config)) {
            return nullptr;
        }
        // Chained phases with reused outputs need recordings scoped to their executions.
        static_cast<OpenCLBackend*>(backend)->requirePerOpRecording();
        for (const auto& tensors : {&inputs, &outputs}) {
            for (auto tensor : *tensors) {
                TensorUtils::setTensorSupportPack(tensor, false);
            }
        }
        OPENCL_CREATOR_CHECK(new HyperConnectionExecution(backend, op, config, Image));
    }
};

void registerOpenCLHyperConnection() {
    static HyperConnectionCreator<true> imageCreator;
    static const bool imageRegistered = OpenCLBackend::addCreator({OpType_HyperConnection, IMAGE}, &imageCreator);
    (void)imageRegistered;
#ifndef MNN_OPENCL_BUFFER_CLOSED
    static HyperConnectionCreator<false> bufferCreator;
    static const bool bufferRegistered = OpenCLBackend::addCreator({OpType_HyperConnection, BUFFER}, &bufferCreator);
    (void)bufferRegistered;
#endif
}
} // namespace OpenCL
} // namespace MNN
#endif
