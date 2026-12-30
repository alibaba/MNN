//
//  VulkanBasicExecution.cpp
//  MNN
//
//  Created by MNN on 2019/01/31.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "VulkanBasicExecution.hpp"
#include "VulkanBackend.hpp"
#include "core/TensorUtils.hpp"
namespace MNN {
void VulkanBasicExecution::barrierInputs(const std::vector<Tensor*>& inputs,
                                         const VulkanCommandPool::Buffer* cmdBuffer) const {
    auto vkBn = static_cast<VulkanBackend*>(mBackend);
    for (auto input : inputs) {
        if (input->deviceId() == 0) {
            continue;
        }
        auto buffer = vkBn->getTensorBuffer(input);
        cmdBuffer->barrierSource(buffer.first->buffer(), buffer.second, vkBn->getTensorSize(input));
    }
}

VulkanBasicExecutionDirect::VulkanBasicExecutionDirect(std::shared_ptr<VulkanBasicExecution> encoder) : Execution(encoder->backend()) {
    mEncoder = encoder;
    auto extra = static_cast<VulkanBackend *>(encoder->backend());
    mCmdBuffer.reset(const_cast<VulkanCommandPool::Buffer *>(extra->getPool().allocBuffer()));
}

ErrorCode VulkanBasicExecutionDirect::onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
    auto extra = static_cast<VulkanBackend *>(backend());
    auto code = mEncoder->onBeforeExecute(inputs, outputs);
    if (NO_ERROR != code) {
        return code;
    }
    if (mEncoder->encodeOnExecute()) {
        code = encode(inputs, outputs);
        if (NO_ERROR != code) {
            return code;
        }
    }
    extra->pushCommand(mCmdBuffer->get());
    return NO_ERROR;
}


ErrorCode VulkanBasicExecutionDirect::onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
    if (mEncoder->encodeOnExecute()) {
        return mEncoder->onResize(inputs, outputs);
    }
    return encode(inputs, outputs);
}

ErrorCode VulkanBasicExecutionDirect::encode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto vkBn = static_cast<VulkanBackend*>(backend());
    vkBn->invalidateNxQuantCache();
    mCmdBuffer->begin(0);

    mEncoder->barrierInputs(inputs, mCmdBuffer.get());
#ifdef ENABLE_VULKAN_TIME_PROFILE
    ErrorCode code = NO_ERROR;
    {
        VulkanTimeProfileScope scope(vkBn->timeProfiler(), mCmdBuffer->get(), mEncoder->getName().c_str(),
                                     VulkanTimeProfiler::Kind::Execution);
        code = mEncoder->onEncode(inputs, outputs, mCmdBuffer.get());
    }
#else
    auto code = mEncoder->onEncode(inputs, outputs, mCmdBuffer.get());
#endif
    // Direct mode does not observe non-Vulkan ops between top-level resizes; bound cache lifetime to one op.
    vkBn->invalidateNxQuantCache();

    mCmdBuffer->end();
    return code;
}

VulkanBasicExecutionInDirect::VulkanBasicExecutionInDirect(std::shared_ptr<VulkanBasicExecution> encoder) : Execution(encoder->backend()) {
    mEncoder = encoder;
}
ErrorCode VulkanBasicExecutionInDirect::onExecute(const std::vector<Tensor*>& inputs,
                                                const std::vector<Tensor*>& outputs) {
    auto vk = static_cast<VulkanBackend*>(backend());
    // Standalone executions have no Pipeline command list.
    if (mPending) {
        mSegment.reset(vk->getPool().allocBuffer());
        mSegment->begin(0);
        auto code = record(inputs, outputs, mSegment.get());
        mSegment->end();
        if (code != NO_ERROR) {
            return code;
        }
    }
    auto code = mEncoder->onBeforeExecute(inputs, outputs);
    if (code == NO_ERROR && mSegment) {
        vk->pushCommand(mSegment->get());
    }
    return code;
}

ErrorCode VulkanBasicExecutionInDirect::onResize(const std::vector<Tensor*>&, const std::vector<Tensor*>&) {
    mSegment.reset();
    mPending = true;
    static_cast<VulkanBackend*>(backend())->deferRecording(this);
    return NO_ERROR;
}

ErrorCode VulkanBasicExecutionInDirect::record(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                             const VulkanCommandPool::Buffer* buffer) {
    auto vk = static_cast<VulkanBackend*>(backend());
    mEncoder->barrierInputs(inputs, buffer);
#ifdef ENABLE_VULKAN_TIME_PROFILE
    VulkanTimeProfileScope scope(vk->timeProfiler(), buffer->get(), mEncoder->getName().c_str(),
                                 VulkanTimeProfiler::Kind::Execution);
#endif
    auto code = mEncoder->onEncode(inputs, outputs, buffer);
    vk->invalidateNxQuantIfWritten(outputs);
    mPending = code != NO_ERROR;
    return code;
}
} // namespace MNN
