//
//  VulkanSparseAttentionIndexer.cpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "VulkanSparseAttentionIndexer.hpp"
#include "core/AttentionCommon.hpp"
#include <algorithm>
#include <cstring>
#include <climits>
#include <limits>

namespace MNN {

namespace {
struct VulkanSparseIndexerParams {
    int p0[4]; // stage, length, indexHeads, indexDim
    int p1[4]; // ropeDim, ratio, topK, retained
    int p2[4]; // total, stride, blockCount, selectedStride
    int p3[4]; // maskMode, maskStride, maskGap, intMask
    int p4[4]; // poolBegin, poolEnd, rowStride, 0
    float p5[4]; // epsilon, 0, 0, 0
};

static bool ensureVulkanBuf(VulkanBackend* vkBn, std::shared_ptr<VulkanBuffer>& buf, size_t bytes) {
    if (bytes == 0) {
        bytes = 64;
    }
    if (buf && buf->size() >= bytes) {
        return true;
    }
    const size_t grown = std::max(bytes, buf ? buf->size() + std::max<size_t>(buf->size() / 2, 4096) : bytes);
    buf.reset(new VulkanBuffer(vkBn->getMemoryPool(), false, grown, nullptr,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    return buf && buf->valid();
}

static void recordComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0,
                         nullptr, 0, nullptr);
}
} // namespace

VulkanSparseAttentionIndexer::VulkanSparseAttentionIndexer(const Op* op, Backend* backend)
    : VulkanBasicExecution(backend), mOp(op) {
    auto vkBn = static_cast<VulkanBackend*>(backend);
    bindSparseAttentionState(mIndexerCache, backend, op);
    std::vector<VkDescriptorType> types(14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    types.push_back(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    mPipeline = vkBn->getPipeline(vkBn->useFP16() ? "glsl_sparse_attention_indexer_FP16_comp"
                                              : "glsl_sparse_attention_indexer_comp",
                                types);
}

bool VulkanSparseAttentionIndexer::onClone(Backend* bn, const Op* op, VulkanBasicExecution** dst) {
    if (!dst) {
        return true;
    }
    auto execution = new VulkanSparseAttentionIndexer(op, bn);
    *dst = execution;
    return true;
}

ErrorCode VulkanSparseAttentionIndexer::onEncode(const std::vector<Tensor*>& inputs,
                                                 const std::vector<Tensor*>& outputs,
                                                 const VulkanCommandPool::Buffer* cmdBuffer) {
    if (!mPipeline) {
        return NOT_SUPPORT;
    }
    if (outputs.size() != 1 || !sparseIndexerRowStride(mOp, inputs)) {
        return INPUT_DATA_ERROR;
    }

    auto vkBn = static_cast<VulkanBackend*>(backend());
    const int length = inputs[0]->length(1);
    const bool sliding = mOp->main_as_SparseAttentionIndexerParam()->algorithm() == SparseAttentionAlgorithm_SlidingWindow;
    const int stride = sliding ? 1 : inputs[0]->length(3) + 2 * inputs[3]->length(2);

    mDispatches.clear();
    const int grids[5][2] = {
        {(length * stride + 63) / 64, 1}, // slot 0: append
        {64, 1},                          // slot 1: pool (grid-stride)
        {(length + 63) / 64, 1},          // slot 2: mask compaction (no-op if maskMode != 0)
        {64, length},                     // slot 3: score (grid-stride, no-op if complete <= topK)
        {(length + 63) / 64, 1},          // slot 4: select & emit
    };
    for (int s = 0; s < (sliding ? 1 : 5); ++s) {
        VulkanSparseIndexerParams zero{};
        auto uniform = vkBn->allocUniform(&zero, sizeof(zero));
        if (!uniform || !uniform->valid()) {
            return OUT_OF_MEMORY;
        }
        std::shared_ptr<VulkanLayout::DescriptorSet> desc(mPipeline->createSet());
        mPipeline->bind(cmdBuffer->get(), desc->get());
        vkCmdDispatch(cmdBuffer->get(), static_cast<uint32_t>(grids[s][0]), static_cast<uint32_t>(grids[s][1]), 1);
        recordComputeBarrier(cmdBuffer->get());
        mDispatches.push_back({std::move(desc), std::move(uniform)});
    }
    return NO_ERROR;
}

ErrorCode VulkanSparseAttentionIndexer::onBeforeExecute(const std::vector<Tensor*>& inputs,
                                                        const std::vector<Tensor*>& outputs) {
    const bool sliding = mOp->main_as_SparseAttentionIndexerParam()->algorithm() == SparseAttentionAlgorithm_SlidingWindow;
    if (!mPipeline || mDispatches.size() != (sliding ? 1 : 5)) {
        return NOT_SUPPORT;
    }
    auto vkBn = static_cast<VulkanBackend*>(backend());
    const int length = inputs[0]->length(1);
    SparseAttentionStep step;
    auto code = planSparseAttention(mIndexerCache.context(), mIndexerCache.length(), length, step);
    if (code != NO_ERROR) {
        return code;
    }
    if (sliding) {
        VulkanSparseIndexerParams p{};
        p.p0[0] = 6;
        p.p0[1] = length;
        p.p1[3] = step.keptLen;
        p.p4[2] = outputs[0]->length(2);
        auto& disp = mDispatches[0];
        ::memcpy(disp.uniform->map(), &p, sizeof(p));
        disp.uniform->unmap();
        for (int i = 0; i < 14; ++i) disp.descriptor->writeBuffer(vkBn->getBuffer(outputs[0]), i);
        disp.descriptor->writeBuffer(disp.uniform->buffer(), 14, sizeof(p));
        mIndexerCache.stage(step.committedLen);
        return NO_ERROR;
    }
    const QSAConfig config(mOp->main_as_SparseAttentionIndexerParam());
    const int indexHeads = inputs[0]->length(2);
    const int indexDim = inputs[0]->length(3);
    const int ropeDim = inputs[3]->length(2);
    const int ratio = config.ratio;
    const int topK = config.topK;
    const float epsilon = config.epsilon;
    const int rowStride = outputs[0]->length(2);
    const bool intMask = inputs[5]->getType().code == halide_type_int;

    const size_t elemBytes = vkBn->useFP16() ? sizeof(uint16_t) : sizeof(float);
    const int retained = step.keptLen;
    const int64_t stride64 = int64_t(indexDim) + 2 * int64_t(ropeDim);
    const int total = step.committedLen;
    int maskMode = 0, maskStride = total, maskGap = 0;
    code = parseSparseAttentionMaskDims(inputs[5], length, total, maskMode, maskStride, maskGap);
    if (code != NO_ERROR) {
        return code;
    }
    if (stride64 > INT_MAX / total) {
        return NOT_SUPPORT;
    }
    const bool differentShape = mIndexerCache->indexDim != indexDim || mIndexerCache->ropeDim != ropeDim ||
                                mIndexerCache->elemBytes != elemBytes;
    if (retained > 0 && differentShape) {
        return INPUT_DATA_ERROR;
    }

    const int stride = static_cast<int>(stride64);

    std::shared_ptr<VulkanBuffer> nextTokens = mIndexerCache->tokens;
    int capacity = differentShape ? 0 : mIndexerCache->capacity;
    if (!nextTokens || capacity < total || step.hasCompaction() || differentShape) {
        capacity = step.tokenCapacity(capacity, stride);
        nextTokens.reset(new VulkanBuffer(vkBn->getMemoryPool(), false, size_t(capacity) * stride * elemBytes, nullptr,
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                              VK_BUFFER_USAGE_TRANSFER_DST_BIT));
        if (!nextTokens || !nextTokens->valid()) {
            return OUT_OF_MEMORY;
        }
        if (retained > 0 && mIndexerCache->tokens) {
            std::vector<VkBufferCopy> regions;
            regions.reserve(step.reserves.size() + (step.unchangedPrefixLen > 0));
            step.copyRetained([&](int src, int dst, int count) {
                regions.push_back({VkDeviceSize(src) * stride * elemBytes, VkDeviceSize(dst) * stride * elemBytes,
                                   VkDeviceSize(count) * stride * elemBytes});
            });
            if (!regions.empty()) {
                vkBn->copyGPUToGPUBufferRegions(mIndexerCache->tokens->buffer(), nextTokens->buffer(),
                                              regions.data(), static_cast<uint32_t>(regions.size()));
            }
        }
    }
    mIndexerCache->tokens = nextTokens;
    mIndexerCache->capacity = capacity;
    mIndexerCache->indexDim = indexDim;
    mIndexerCache->ropeDim = ropeDim;
    mIndexerCache->elemBytes = elemBytes;

    if (differentShape) {
        mIndexerCache->blockCapacity = 0;
    }
    mIndexerCache->blockCount = validQSABlocks(step, mIndexerCache->blockCount, ratio);

    const int completeBlocks = total / ratio;
    const bool needsSelection = completeBlocks > topK;
    const int blockCount = std::max(1, completeBlocks);
    const int selectedStride = std::min(topK, blockCount);

    int poolBegin = mIndexerCache->blockCount;
    int poolEnd = mIndexerCache->blockCount;
    if (maskMode != 0 && needsSelection && completeBlocks > mIndexerCache->blockCount) {
        if (!mIndexerCache->blocks || mIndexerCache->blockCapacity < completeBlocks) {
            const int grown = std::max(completeBlocks, mIndexerCache->blockCapacity + std::max(mIndexerCache->blockCapacity / 2, 256));
            std::shared_ptr<VulkanBuffer> nextBlocks(
                new VulkanBuffer(vkBn->getMemoryPool(), false, size_t(grown) * indexDim * elemBytes, nullptr,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT));
            if (!nextBlocks || !nextBlocks->valid()) {
                return OUT_OF_MEMORY;
            }
            if (mIndexerCache->blocks && mIndexerCache->blockCount > 0) {
                VkBufferCopy region{0, 0, VkDeviceSize(mIndexerCache->blockCount) * indexDim * elemBytes};
                vkBn->copyGPUToGPUBufferRegions(mIndexerCache->blocks->buffer(), nextBlocks->buffer(), &region, 1);
            }
            mIndexerCache->blocks = nextBlocks;
            mIndexerCache->blockCapacity = grown;
        }
        poolEnd = completeBlocks;
        mIndexerCache->blockCount = completeBlocks;
    }

    if (!ensureVulkanBuf(vkBn, mDummyBuf, 64) ||
        !ensureVulkanBuf(vkBn, mVisibleBuf, maskMode == 0 ? size_t(length) * total * sizeof(int) : 64) ||
        !ensureVulkanBuf(vkBn, mCountsBuf, size_t(length) * sizeof(int)) ||
        !ensureVulkanBuf(vkBn, mScoresBuf, needsSelection ? size_t(length) * blockCount * sizeof(float) : 64) ||
        !ensureVulkanBuf(vkBn, mSelectedBuf, needsSelection ? size_t(length) * selectedStride * sizeof(int) : 64)) {
        return OUT_OF_MEMORY;
    }

    auto maskBuf = vkBn->getBuffer(inputs[5]);
    auto blocksBuf = mIndexerCache->blocks ? mIndexerCache->blocks : mDummyBuf;
    // Only an explicit mask populates the counts read by stage 4, even for short prefixes.
    const int stages[5] = {0, 2, 1, maskMode == 0 ? 4 : 3, 5};
    for (int s = 0; s < 5; ++s) {
        VulkanSparseIndexerParams p{};
        p.p0[0] = stages[s]; p.p0[1] = length; p.p0[2] = indexHeads; p.p0[3] = indexDim;
        p.p1[0] = ropeDim; p.p1[1] = ratio; p.p1[2] = topK; p.p1[3] = retained;
        p.p2[0] = total; p.p2[1] = stride; p.p2[2] = blockCount; p.p2[3] = selectedStride;
        p.p3[0] = maskMode; p.p3[1] = maskStride; p.p3[2] = maskGap; p.p3[3] = intMask ? 1 : 0;
        p.p4[0] = poolBegin; p.p4[1] = poolEnd; p.p4[2] = rowStride; p.p4[3] = 0;
        p.p5[0] = epsilon;

        auto& disp = mDispatches[s];
        auto* dst = disp.uniform->map();
        ::memcpy(dst, &p, sizeof(p));
        disp.uniform->unmap();

        for (int i = 0; i < 5; ++i) {
            disp.descriptor->writeBuffer(vkBn->getBuffer(inputs[i]), i);
        }
        disp.descriptor->writeBuffer(maskBuf, 5);
        disp.descriptor->writeBuffer(maskBuf, 6);
        disp.descriptor->writeBuffer(mIndexerCache->tokens->buffer(), 7, mIndexerCache->tokens->size());
        disp.descriptor->writeBuffer(blocksBuf->buffer(), 8, blocksBuf->size());
        disp.descriptor->writeBuffer(mVisibleBuf->buffer(), 9, mVisibleBuf->size());
        disp.descriptor->writeBuffer(mCountsBuf->buffer(), 10, mCountsBuf->size());
        disp.descriptor->writeBuffer(mScoresBuf->buffer(), 11, mScoresBuf->size());
        disp.descriptor->writeBuffer(mSelectedBuf->buffer(), 12, mSelectedBuf->size());
        disp.descriptor->writeBuffer(vkBn->getBuffer(outputs[0]), 13);
        disp.descriptor->writeBuffer(disp.uniform->buffer(), 14, sizeof(p));
    }

    mIndexerCache.stage(total);
    return NO_ERROR;
}

class VulkanSparseAttentionIndexerCreator : public VulkanBackend::Creator {
public:
    VulkanBasicExecution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                   const MNN::Op* op, Backend* backend) const override {
        if (!op->main_as_SparseAttentionIndexerParam()) {
            return nullptr;
        }
        return new VulkanSparseAttentionIndexer(op, backend);
    }
};

void registerVulkanSparseAttentionIndexer() {
    static const bool registered = []() {
        static VulkanSparseAttentionIndexerCreator creator;
        VulkanBackend::addCreator(OpType_SparseAttentionIndexer, &creator);
        return true;
    }();
    (void)registered;
}

} // namespace MNN
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
