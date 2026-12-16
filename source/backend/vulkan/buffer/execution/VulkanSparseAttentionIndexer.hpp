//
//  VulkanSparseAttentionIndexer.hpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#ifndef VulkanSparseAttentionIndexer_hpp
#define VulkanSparseAttentionIndexer_hpp

#include <memory>
#include <vector>
#include "VulkanBackend.hpp"
#include "VulkanBasicExecution.hpp"
#include "core/KVMeta.hpp"

namespace MNN {

class VulkanSparseAttentionIndexer : public VulkanBasicExecution {
    struct Cache {
        int length = 0;
        std::shared_ptr<VulkanBuffer> tokens;
        std::shared_ptr<VulkanBuffer> blocks;
        int capacity = 0;
        int blockCount = 0;
        int blockCapacity = 0;
        int indexDim = 0;
        int ropeDim = 0;
        size_t elemBytes = 0;
    };
    struct Dispatch {
        std::shared_ptr<VulkanLayout::DescriptorSet> descriptor;
        std::shared_ptr<VulkanBuffer> uniform;
    };

public:
    VulkanSparseAttentionIndexer(const Op* op, Backend* backend);
    virtual ~VulkanSparseAttentionIndexer() = default;
    virtual ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                               const VulkanCommandPool::Buffer* cmdBuffer) override;
    virtual ErrorCode onBeforeExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, VulkanBasicExecution** dst) override;

private:
    const Op* mOp;
    RuntimeStateBinding<Cache> mIndexerCache;
    const VulkanPipeline* mPipeline = nullptr;
    std::shared_ptr<VulkanBuffer> mVisibleBuf;
    std::shared_ptr<VulkanBuffer> mCountsBuf;
    std::shared_ptr<VulkanBuffer> mScoresBuf;
    std::shared_ptr<VulkanBuffer> mSelectedBuf;
    std::shared_ptr<VulkanBuffer> mDummyBuf;
    std::vector<Dispatch> mDispatches;
};

} // namespace MNN
#endif /* VulkanSparseAttentionIndexer_hpp */
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
