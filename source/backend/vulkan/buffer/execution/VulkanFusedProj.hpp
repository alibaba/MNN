//
//  VulkanFusedProj.hpp
//  MNN
//
//  FusedLinear execution for Vulkan images and buffers.
//

#ifndef VulkanFusedProj_hpp
#define VulkanFusedProj_hpp

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include <VulkanBasicExecution.hpp>
#include "core/AutoStorage.h"

namespace MNN {

class VulkanFusedProj : public VulkanBasicExecution {
public:
    VulkanFusedProj(const Op* op, Backend* backend);
    ~VulkanFusedProj() override = default;

    bool valid() const {
        return mValid;
    }
    ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                       const VulkanCommandPool::Buffer* cmdBuffer) override;
private:
    bool _createConvs(Backend* backend);
#ifdef MNN_VULKAN_IMAGE
    std::shared_ptr<VulkanBuffer> mAffine;
    std::shared_ptr<VulkanBuffer> mParams[2];
    std::shared_ptr<VulkanLayout::DescriptorSet> mSets[2];
#else
    bool onClone(Backend* bn, const Op* op, VulkanBasicExecution** dst) override;

    VulkanFusedProj(const Op* op, Backend* backend, std::vector<std::shared_ptr<BufferStorage>> convOps,
                    std::shared_ptr<BufferStorage> mulSiluOp, std::shared_ptr<BufferStorage> layerNormOp);
    bool _createRest(Backend* backend, const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);

    std::shared_ptr<VulkanLayout::DescriptorSet> mScaleSet;
    std::shared_ptr<VulkanBuffer> mScaleParams;
#endif

    const FusedLinearParam* mParam = nullptr;
    bool mValid    = true;
    bool mIsGateUp = false;
    bool mHasLn    = false;
    int mNumConvs   = 0;
    int mNumProjOut = 0;

    // Serialized member sub-ops; the child encoders reference into these
    // buffers, so they must outlive the children.
    std::vector<std::shared_ptr<BufferStorage>> mConvOps;
    std::shared_ptr<BufferStorage> mMulSiluOp;
    std::shared_ptr<BufferStorage> mLayerNormOp;

    std::vector<std::shared_ptr<VulkanBasicExecution>> mConvs;
    std::shared_ptr<VulkanBasicExecution> mMulSilu;
    std::shared_ptr<VulkanBasicExecution> mLn;

    // Intermediates, re-acquired from the dynamic pool on every onEncode.
    std::shared_ptr<Tensor> mNormalized;
    std::shared_ptr<Tensor> mGate;
    std::shared_ptr<Tensor> mUp;
};

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* VulkanFusedProj_hpp */
