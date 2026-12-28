//
//  VulkanNXMatMul.hpp
//  MNN
//
//  Created by MNN on 2026/11/18.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_VULKAN_NX_MATMUL_HPP
#define MNN_VULKAN_NX_MATMUL_HPP

#include "VulkanBackend.hpp"
#include <array>
#include <memory>

// Per-op routing, weight-preparation and data-graph setup traces (enabled with MNN_VULKAN_DEBUG).
#ifdef MNN_VULKAN_DEBUG
#define MNN_NX_LOG(...) MNN_PRINT(__VA_ARGS__)
#else
#define MNN_NX_LOG(...)
#endif

namespace MNN {

struct VulkanNXTensorResource {
    std::array<int64_t, 3> dimensions{};
    VkTensorDescriptionARM description{};
    VkTensorARM tensor = VK_NULL_HANDLE;
    VkTensorViewARM view = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    MemChunk memory;
    VkDeviceSize bytes = 0;
    void* mapped = nullptr;
};

// Persistent INT8 B operand (convolution weights) for the data-graph matmul.
// The content only depends on K/N, never on M, so one tensor can be adopted by every
// shape-specific graph of the same convolution and uploaded once.
class VulkanNXWeightTensor : public NonCopyable {
public:
    VulkanNXWeightTensor(const VulkanDevice& device, VulkanMemoryPool& pool);
    ~VulkanNXWeightTensor();
    bool create(int k, int n);
    // `backend` is only borrowed for the staging copy and is not retained.
    bool upload(const void* data, size_t bytes, VulkanBackend* backend);
    // True when the tensor memory is host-visible and upload() writes it directly.
    bool mapped() const { return mResource.mapped != nullptr; }
    const void* mappedData() const { return mResource.mapped; }
    VkBuffer buffer() const { return mResource.buffer; }
    VkTensorViewARM view() const { return mResource.view; }
    VkDeviceSize bytes() const { return mResource.bytes; }
    int k() const { return mK; }
    int n() const { return mN; }
    bool uploaded() const { return mUploaded; }

private:
    const VulkanDevice& mDevice;
    const VulkanDevice::DataGraphInfo& mApi;
    VulkanMemoryPool& mMemoryPool;
    VulkanNXTensorResource mResource;
    int mK = 0;
    int mN = 0;
    bool mUploaded = false;
};

// INT8 TOSA MATMUL on the Arm NX data graph: A[1,M,K] x B[1,K,N] -> C[1,M,N] (R32_SINT).
// Owned by VulkanConv1x1NX, which drives prepareInt8/encodeInt8 directly.
// Convolutions of the same (M, K, N) on one VulkanBackend share a single compiled pipeline,
// session, and A/C scratch tensor pair while binding per-layer weight descriptors.
class VulkanNXMatMul : public NonCopyable {
public:
    struct SharedGraph;
    struct SetupTimes {
        double graphBuildMs = 0;
        double tensorBufferMs = 0;
        double shaderModuleMs = 0;
        double pipelineLayoutDescriptorMs = 0;
        double pipelineCompileMs = 0;
        double sessionInitMs = 0;
        double totalMs = 0;
        uint64_t tensorBytes = 0;
        uint64_t sessionBytes = 0;
        size_t spirvBytes = 0;
        bool sharedGraphReused = false;
    };

    explicit VulkanNXMatMul(VulkanBackend* backend);
    ~VulkanNXMatMul();
    void setPipelineCache(VkPipelineCache cache) { mPipelineCache = cache; }
    bool prepareInt8(int m, int k, int n, const VulkanNXWeightTensor& weights);
    void encodeInt8(VkCommandBuffer command) const;
    VkBuffer inputABuffer() const;
    VkDeviceSize inputABytes() const;
    VkBuffer outputCBuffer() const;
    VkDeviceSize outputCBytes() const;
    const SetupTimes& setupTimes() const { return mSetupTimes; }
    VkResult lastError() const { return mLastError; }

private:
    static std::vector<uint32_t> makeInt8Graph(int m, int k, int n);
    bool check(VkResult result, const char* operation) const;
    bool checkCapabilities();
#ifdef MNN_VULKAN_DEBUG
    void dumpTosaCapabilities();
#endif
    bool allocate(const VkMemoryRequirements& requirements, MemChunk& memory);
    void barrier(VkCommandBuffer command, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                 VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) const;

    VulkanBackend* mBackend;
    const VulkanDevice& mDevice;
    const VulkanDevice::DataGraphInfo& mApi;
    VulkanMemoryPool& mMemoryPool;
    static constexpr uint32_t kGraphTensorSlots = 3;
    std::shared_ptr<SharedGraph> mShared;
    VkPipelineCache mPipelineCache = VK_NULL_HANDLE;
    VkDescriptorPool mDescriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet mSet = VK_NULL_HANDLE;
    bool mReady = false;
    SetupTimes mSetupTimes;
    mutable VkResult mLastError = VK_SUCCESS;
};

} // namespace MNN
#endif
