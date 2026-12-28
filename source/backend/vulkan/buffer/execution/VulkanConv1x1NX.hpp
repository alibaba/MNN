//
//  VulkanConv1x1NX.hpp
//  MNN
//
//  Created by MNN on 2026/11/18.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_VULKAN_CONV1X1_NX_HPP
#define MNN_VULKAN_CONV1X1_NX_HPP

#include "VulkanBasicExecution.hpp"
#include "core/ConvolutionCommon.hpp"
#include <array>
#include <memory>
#include <vector>

namespace MNN {

class VulkanBuffer;
class VulkanConv1x1General;
class VulkanNXWeightTensor;

class VulkanConv1x1NX : public VulkanBasicExecution {
public:
    static bool supported(VulkanBackend* backend, const Convolution2DCommon* common,
                          const ConvolutionCommon::Int8Common* quantCommon, int ci, int co);
    VulkanConv1x1NX(VulkanBackend* backend, const Convolution2DCommon* common, const float* bias, int ci, int co,
                    std::shared_ptr<ConvolutionCommon::Int8Common> quantCommon);
    ~VulkanConv1x1NX() override;

    ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                       const VulkanCommandPool::Buffer* command) override;
    bool onClone(Backend* backend, const Op* op, VulkanBasicExecution** dst) override;

private:
    struct Source;
    struct Weights;
    struct State;
    struct GemvState;
    VulkanConv1x1NX(VulkanBackend* backend, std::shared_ptr<const Source> source,
                    std::shared_ptr<ConvolutionCommon::Int8Common> quantCommon);
    bool prepareResidentResources();
    bool prepare(uint32_t bucket, uint32_t padK, uint32_t padN, uint32_t outPadN, double& weightMs,
                 double& computeSetupMs);
    bool prepareWeights(uint32_t padK, uint32_t padN, uint32_t outPadN);
    bool prepareMetadataBuffer(uint32_t outPadN);
    void transposeWeights(int8_t* output, uint32_t padK, uint32_t padN) const;
    std::shared_ptr<VulkanNXWeightTensor> adoptSharedWeights(uint32_t padK, uint32_t padN);
    std::shared_ptr<ConvolutionCommon::Int8Common> reconstructQuantCommon();
    State* findPreparedState(uint32_t bucket, uint32_t padK, uint32_t padN);
    ErrorCode runGemv(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                      const VulkanCommandPool::Buffer* command, uint32_t padK, uint32_t padN, uint32_t outPadN,
                      uint32_t inPadK);
    ErrorCode fallback(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                       const VulkanCommandPool::Buffer* command, const char* reason);
    ErrorCode runGeneral(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                         const VulkanCommandPool::Buffer* command, const char* reason);

    VulkanBackend* mBackend;
    std::shared_ptr<const Source> mSource;
    std::shared_ptr<ConvolutionCommon::Int8Common> mQuantCommon;
    std::shared_ptr<const Weights> mWeights;
    std::shared_ptr<VulkanNXWeightTensor> mResidentWeight;
    std::shared_ptr<VulkanBuffer> mMetadataBuffer;
    std::unique_ptr<GemvState> mGemvState;
    std::unique_ptr<State> mState;
    // The active bucket's slot is empty; other buckets retain lightweight descriptor states.
    std::array<std::unique_ptr<State>, 3> mCachedStates;
    std::unique_ptr<VulkanConv1x1General> mFallback;
    uint32_t mResidentPadK = 0;
    uint32_t mResidentPadN = 0;
    VkResult mLastError = VK_SUCCESS;
};

} // namespace MNN
#endif
