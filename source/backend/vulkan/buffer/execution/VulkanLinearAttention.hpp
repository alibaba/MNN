//
//  VulkanLinearAttention.hpp
//  MNN
//
//  Created by MNN on 2026/02/12.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef VulkanLinearAttention_hpp
#define VulkanLinearAttention_hpp

#include "core/AttentionState.hpp"
#include "VulkanBasicExecution.hpp"

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

namespace MNN {

struct SequenceStatePolicy;

struct VulkanLinearAttentionState {
    static constexpr const char* storageType = "MNN.Vulkan.Linear";
    std::shared_ptr<Tensor> mConvState;
    std::shared_ptr<Tensor> mRecurrentState;
    int mBatch = 0;
    int mConvDim = 0;
    int mConvStateSize = 0;
    int mNumVHeads = 0;
    int mHeadKDim = 0;
    int mHeadVDim = 0;
};

class VulkanLinearAttention : public VulkanBasicExecution {
public:
    VulkanLinearAttention(const MNN::Op* op, Backend* backend);
    virtual ~VulkanLinearAttention();
    virtual ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                               const VulkanCommandPool::Buffer* cmdBuffer) override;
    virtual ErrorCode onBeforeExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, VulkanBasicExecution** dst) override;
    bool onBindState(StateEntry& entry) override { return bindLinearState(entry, mStateCache); }

private:
    ErrorCode ensurePersistentState(VulkanBackend* vkBn, int batch, int convDim, int convStateSize);
    ErrorCode resetPersistentState(VulkanBackend* vkBn);

private:
    std::string mAttentionType;
    int mNumKHeads = 0;
    int mNumVHeads = 0;
    int mHeadKDim = 0;
    int mHeadVDim = 0;
    bool mUseQKL2Norm = false;
    bool mUseFP16 = false;
    bool mUseSubgroup = false;
    bool mGateFold = false;
    float mGateCoef[64];
    float mGateBias[64];
    uint32_t mSubgroupSize = 0;
    uint32_t mLaneCount = 0;
    uint32_t mSubgroupsPerWorkgroup = 4;

    std::shared_ptr<VulkanLinearAttentionState> mStateCache;

    std::shared_ptr<Tensor> mConvOut;
    std::shared_ptr<Tensor> mQ;
    std::shared_ptr<Tensor> mK;
    std::shared_ptr<Tensor> mV;

    const VulkanPipeline* mConvSiluPipeline = nullptr;
    const VulkanPipeline* mConvStateUpdatePipeline = nullptr;
    const VulkanPipeline* mQKVPrepPipeline = nullptr;
    const VulkanPipeline* mPrefillPipeline = nullptr;
    const VulkanPipeline* mDecodePipeline = nullptr;
    const VulkanPipeline* mShortConvPipeline = nullptr;
    const VulkanPipeline* mShortConvStateUpdatePipeline = nullptr;
    const VulkanPipeline* mShortConvOutputPipeline = nullptr;

    std::shared_ptr<VulkanLayout::DescriptorSet> mConvSiluDesSet;
    std::shared_ptr<VulkanLayout::DescriptorSet> mConvStateUpdateDesSet;
    std::shared_ptr<VulkanLayout::DescriptorSet> mQKVPrepDesSet;
    std::shared_ptr<VulkanLayout::DescriptorSet> mPrefillDesSet;
    std::shared_ptr<VulkanLayout::DescriptorSet> mDecodeDesSet;
    std::shared_ptr<VulkanLayout::DescriptorSet> mShortConvDesSet;
    std::shared_ptr<VulkanLayout::DescriptorSet> mShortConvStateUpdateDesSet;
    std::shared_ptr<VulkanLayout::DescriptorSet> mShortConvOutputDesSet;

    std::shared_ptr<VulkanBuffer> mConvSiluParam;
    std::shared_ptr<VulkanBuffer> mConvStateUpdateParam;
    std::shared_ptr<VulkanBuffer> mQKVPrepParam;
    std::shared_ptr<VulkanBuffer> mPrefillParam;
    std::shared_ptr<VulkanBuffer> mDecodeParam;
    std::shared_ptr<VulkanBuffer> mShortConvParam;
};

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* VulkanLinearAttention_hpp */
