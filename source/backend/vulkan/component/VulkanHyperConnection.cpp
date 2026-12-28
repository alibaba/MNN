//
//  VulkanHyperConnection.cpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include <algorithm>
#include "VulkanBackend.hpp"
#include "VulkanBasicExecution.hpp"
#include "core/AttentionCommon.hpp"

namespace MNN {

class VulkanHyperConnection : public VulkanBasicExecution {
public:
    VulkanHyperConnection(VulkanBackend* backend, const HyperConnectionConfig& config)
        : VulkanBasicExecution(backend), mConfig(config) {
#ifdef MNN_VULKAN_IMAGE
        const std::vector<VkDescriptorType> types = {
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        };
        mPipeline = backend->getPipeline("glsl_hyper_connection_comp", types);
#else
        const std::vector<VkDescriptorType> types = {
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        };
        mPipeline = backend->getPipeline(backend->useFP16() ? "glsl_hyper_connection_FP16_comp"
                                                           : "glsl_hyper_connection_comp", types);
#endif
    }

    ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                       const VulkanCommandPool::Buffer* command) override {
        if (!mPipeline) {
            return NOT_SUPPORT;
        }
        auto vkBn = static_cast<VulkanBackend*>(backend());
        mDispatches.clear();
        const Tensor* auxiliary = inputs.size() > 1 ? inputs[1] : inputs[0];
        const Tensor* injection = inputs.size() > 2 ? inputs[2] : inputs[0];
        const int seq = inputs[0]->length(1);
        const int rows = inputs[0]->length(0) * seq;
        const int normGroups = mConfig.phase == 0 ? rows * mConfig.streams : 0;
        auto layout = [](const Tensor* tensor) {
            return int(TensorUtils::getDescribe(tensor)->dimensionFormat == MNN_DATA_FORMAT_NHWC);
        };
        Params p{{mConfig.streams, mConfig.hiddenSize, mConfig.rank, mConfig.hasInject},
                 {mConfig.phase, 0, seq, 0},
                 {layout(inputs[0]), layout(auxiliary), layout(injection), 0},
                 {mConfig.epsilon, 0, 0, 0}};
        const auto& limits = vkBn->device().proty().limits;
#ifdef MNN_VULKAN_IMAGE
        mScales.reset();
        if (mConfig.phase == 0) {
            mScales = std::make_shared<VulkanBuffer>(vkBn->getMemoryPool(), false,
                                                     size_t(normGroups) * sizeof(float));
            if (!mScales->valid()) {
                return OUT_OF_MEMORY;
            }
        }
        const int firstTarget = mConfig.phase == 0 ? -1 : 0;
#else
        const int firstTarget = 0;
#endif
        for (int target = firstTarget; target < int(outputs.size()); ++target) {
            const auto output = outputs[std::max(target, 0)];
            p.phase[1] = target;
            p.phase[3] = output->length(2);
            auto descriptor = std::shared_ptr<VulkanLayout::DescriptorSet>(mPipeline->createSet());
#ifdef MNN_VULKAN_IMAGE
            auto image = [](const Tensor* tensor) {
                return reinterpret_cast<const VulkanTensor*>(tensor->deviceId())->image();
            };
            auto sampler = vkBn->getCommonSampler()->get();
            int binding = 0;
            for (const auto input : {static_cast<const Tensor*>(inputs[0]), auxiliary, injection}) {
                auto resource = image(input);
                resource->barrierRead(command->get());
                descriptor->writeImage(resource->view(), sampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                       binding++);
            }
            auto dest = image(output);
            dest->barrierWrite(command->get());
            descriptor->writeImage(dest->view(), sampler, VK_IMAGE_LAYOUT_GENERAL, 3);
            p.flags[3] = target < 0 ? normGroups : dest->width() * dest->height();
            const int groups = target < 0 ? normGroups : (p.flags[3] - 1) / 64 + 1;
            auto uniform = std::make_shared<VulkanBuffer>(
                vkBn->getMemoryPool(), false, sizeof(p), &p,
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            if (!uniform->valid()) {
                return OUT_OF_MEMORY;
            }
            auto scratch = mScales ? mScales.get() : uniform.get();
            descriptor->writeBuffer(scratch->buffer(), 5, scratch->size());
#else
            int binding = 0;
            for (const auto input : {static_cast<const Tensor*>(inputs[0]), auxiliary, injection}) {
                auto buffer = vkBn->getBuffer(input);
                descriptor->writeBuffer(buffer, binding++);
                command->barrierSource(buffer, VulkanCommandPool::Buffer::READ_WRITE);
            }
            descriptor->writeBuffer(vkBn->getBuffer(output), 3);
            p.flags[3] = mConfig.phase == 0 ? normGroups : output->elementSize();
            const int groups = mConfig.phase == 0 ? normGroups : (p.flags[3] - 1) / 64 + 1;
            auto uniform = vkBn->allocUniform(&p, sizeof(p));
            if (!uniform || !uniform->valid()) {
                return OUT_OF_MEMORY;
            }
#endif
            descriptor->writeBuffer(uniform->buffer(), 4, sizeof(p));
            mPipeline->bind(command->get(), descriptor->get());
            const auto x = std::min(uint32_t(groups), limits.maxComputeWorkGroupCount[0]);
            const auto y = (uint32_t(groups) - 1) / x + 1;
            vkCmdDispatch(command->get(), x, y, 1);
#ifdef MNN_VULKAN_IMAGE
            if (target < 0) {
                command->barrierSource(mScales->buffer(), 0, mScales->size(), VulkanCommandPool::Buffer::READ_WRITE);
            }
#endif
            mDispatches.push_back({std::move(descriptor), std::move(uniform)});
        }
        return NO_ERROR;
    }

private:
    struct Params {
        int shape[4];
        int phase[4];
        int flags[4];
        float options[4];
    };
    struct Dispatch {
        std::shared_ptr<VulkanLayout::DescriptorSet> descriptor;
        std::shared_ptr<VulkanBuffer> uniform;
    };
    HyperConnectionConfig mConfig;
    const VulkanPipeline* mPipeline = nullptr;
    std::vector<Dispatch> mDispatches;
#ifdef MNN_VULKAN_IMAGE
    std::shared_ptr<VulkanBuffer> mScales;
#endif
};

class VulkanHyperConnectionCreator : public VulkanBackend::Creator {
public:
    VulkanBasicExecution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                   const Op* op, Backend* backend) const override {
        HyperConnectionConfig config;
        if (!validateHyperConnection(op, inputs, outputs, &config)) {
            return nullptr;
        }
        auto vkBn = static_cast<VulkanBackend*>(backend);
#ifdef MNN_VULKAN_IMAGE
        const auto limit = vkBn->device().proty().limits.maxImageDimension2D;
        for (const auto& tensors : {&inputs, &outputs}) {
            for (auto tensor : *tensors) {
                const auto shape = VulkanTensor::tensorShapeFormat(tensor);
                if (uint64_t(shape[0]) * shape[1] > limit || uint64_t((shape[3] - 1) / 4 + 1) * shape[2] > limit) {
                    return nullptr;
                }
            }
        }
#endif
        return new VulkanHyperConnection(vkBn, config);
    }
};

void registerVulkanHyperConnection() {
    static VulkanHyperConnectionCreator creator;
    static const bool registered = VulkanBackend::addCreator(OpType_HyperConnection, &creator);
    (void)registered;
}
} // namespace MNN
#endif
