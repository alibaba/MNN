#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "core/StatePolicies.hpp"
#include "VulkanAttention.hpp"
#include "core/Macro.h"
#include "core/AttentionCommon.hpp"
#include "core/AttentionState.hpp"
#include "core/TensorUtils.hpp"
#include "backend/vulkan/vulkan/vulkan_wrapper.h"
#include <climits>

namespace MNN {

static inline float _invSqrt(float x) {
    return 1.0f / ::sqrtf(x);
}

static uint32_t _selectSoftmaxLocalSize(int totalLen, uint32_t maxSizeX, uint32_t maxInvocations) {
    if (totalLen <= 1) {
        return 1;
    }
    uint32_t cap = 128;
    cap = ALIMIN(cap, maxSizeX);
    cap = ALIMIN(cap, maxInvocations);
    cap = ALIMIN(cap, (uint32_t)totalLen);
    uint32_t localSize = 1;
    while ((localSize << 1) <= cap) {
        localSize <<= 1;
    }
    return localSize;
}

static constexpr int kAttentionPrefillKBlock = 512;
// MAX_D4 of the decode shaders
static constexpr int kAttentionDecodeD4Chunk = 64;

static bool _supportDecodeQ1Subgroup(const VulkanDevice& device) {
    const auto& subgroup = device.getSubgroupInfo();
    if (0 == subgroup.size) {
        return false;
    }
    if (0 == (subgroup.stages & VK_SHADER_STAGE_COMPUTE_BIT)) {
        return false;
    }
    const VkSubgroupFeatureFlags required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if ((subgroup.ops & required) != required) {
        return false;
    }
    return true;
}

KVBackendTraits VulkanAttention::VulkanKVCache::traits() const {
    KVBackendTraits t;
    t.expandChunk = static_cast<size_t>(expandChunk);
    t.supportsCompaction = false;
    return t;
}

bool VulkanAttention::VulkanKVCache::isAllocated() const {
    return key != nullptr && value != nullptr && maxLen > 0;
}

size_t VulkanAttention::VulkanKVCache::physicalCapacity() const {
    return isAllocated() ? static_cast<size_t>(maxLen) : 0;
}

void VulkanAttention::VulkanKVCache::clear(void* ctx) {
    (void)ctx;
    maxLen = 0;
    key = nullptr;
    value = nullptr;
}

ErrorCode VulkanAttention::VulkanKVCache::allocate(size_t targetCapacity, void* ctx) {
    auto vkBn = static_cast<VulkanBackend*>(ctx);
    const int newMaxLen = ALIMAX(static_cast<int>(targetCapacity), expandChunk);
    const size_t bytes = fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t bufSize = (size_t)newMaxLen * (size_t)kvHeadNum * (size_t)headDim * bytes;
    std::shared_ptr<VulkanBuffer> newKey(new VulkanBuffer(vkBn->getMemoryPool(), false, bufSize, nullptr,
                                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                              VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    std::shared_ptr<VulkanBuffer> newValue(new VulkanBuffer(vkBn->getMemoryPool(), false, bufSize, nullptr,
                                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                                VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    maxLen = newMaxLen;
    key = std::move(newKey);
    value = std::move(newValue);
    return NO_ERROR;
}

ErrorCode VulkanAttention::VulkanKVCache::growAndCompact(size_t targetCapacity, size_t baseLength,
                                                   const std::vector<ReserveSpan>& spans, void* ctx) {
    (void)baseLength;
    if (!spans.empty()) {
        return NOT_SUPPORT;
    }
    auto vkBn = static_cast<VulkanBackend*>(ctx);
    const int oldMaxLen = maxLen;
    const int newMaxLen = ALIMAX(static_cast<int>(targetCapacity), expandChunk);
    const size_t bytes = fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t newSize = (size_t)newMaxLen * (size_t)kvHeadNum * (size_t)headDim * bytes;
    std::shared_ptr<VulkanBuffer> newKey(new VulkanBuffer(vkBn->getMemoryPool(), false, newSize, nullptr,
                                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                              VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    std::shared_ptr<VulkanBuffer> newValue(new VulkanBuffer(vkBn->getMemoryPool(), false, newSize, nullptr,
                                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                                VK_BUFFER_USAGE_TRANSFER_DST_BIT));
    // Preserve old content: cacheKey is [kvHeadNum, headDim/4, maxLen, 4], cacheValue is [kvHeadNum, maxLen, headDim].
    if (key != nullptr && value != nullptr && key->size() > 0) {
        {
            const VkDeviceSize rowBytes = (VkDeviceSize)oldMaxLen * (VkDeviceSize)headDim * (VkDeviceSize)bytes;
            const VkDeviceSize srcStride = rowBytes;
            const VkDeviceSize dstStride = (VkDeviceSize)newMaxLen * (VkDeviceSize)headDim * (VkDeviceSize)bytes;
            std::vector<VkBufferCopy> regions;
            regions.reserve((size_t)kvHeadNum);
            for (int kvh = 0; kvh < kvHeadNum; ++kvh) {
                VkBufferCopy c;
                c.srcOffset = (VkDeviceSize)kvh * srcStride;
                c.dstOffset = (VkDeviceSize)kvh * dstStride;
                c.size = rowBytes;
                regions.emplace_back(c);
            }
            vkBn->copyGPUToGPUBufferRegions(value->buffer(), newValue->buffer(), regions.data(),
                                            (uint32_t)regions.size());
        }
        const int d4Size = headDim / 4;
        MNN_ASSERT(d4Size > 0);
        const uint32_t rowCount = (uint32_t)kvHeadNum * (uint32_t)d4Size;
        const VkDeviceSize vec4Bytes = (VkDeviceSize)(4 * bytes);
        const VkDeviceSize srcRowStride = (VkDeviceSize)oldMaxLen * vec4Bytes;
        const VkDeviceSize dstRowStride = (VkDeviceSize)newMaxLen * vec4Bytes;
        std::vector<VkBufferCopy> regions;
        regions.reserve(rowCount);
        for (uint32_t r = 0; r < rowCount; ++r) {
            VkBufferCopy c;
            c.srcOffset = (VkDeviceSize)r * srcRowStride;
            c.dstOffset = (VkDeviceSize)r * dstRowStride;
            c.size = srcRowStride;
            regions.emplace_back(c);
        }
        vkBn->copyGPUToGPUBufferRegions(key->buffer(), newKey->buffer(), regions.data(), (uint32_t)regions.size());
    }
    maxLen = newMaxLen;
    key = std::move(newKey);
    value = std::move(newValue);
    return NO_ERROR;
}

ErrorCode VulkanAttention::VulkanKVCache::update(VulkanBackend* vkBn, SequenceStatePolicy* meta, int keyLen, int kvH, int d, bool useFP16) {
    MNN_ASSERT(kvH > 0);
    MNN_ASSERT(d > 0);
    if (kvHeadNum != kvH || headDim != d || fp16 != useFP16) {
        resetCache(vkBn);
        kvHeadNum = kvH;
        headDim = d;
        fp16 = useFP16;
    }
    const size_t inputRows = static_cast<size_t>(std::max(0, keyLen));
    // Shaders write all keyLen rows into the KV cache, so require capacity for keyLen.
    ErrorCode code = KVCache::prepare(KVStepRequest(vkBn, meta, inputRows, inputRows, vkBn));
    if (NO_ERROR != code) {
        return code;
    }
    return KVCache::commit();
}

VulkanAttention::VulkanAttention(const Op* op, Backend* bn) : VulkanBasicExecution(bn), mOp(op) {
    auto vkBn = static_cast<VulkanBackend*>(bn);
    mUseFP16 = vkBn->useFP16();
    if (nullptr != op && nullptr != op->main_as_AttentionParam()) {
        mNeedKvCache = op->main_as_AttentionParam()->kv_cache();
    }
    mParam = vkBn->allocUniform(nullptr, sizeof(GpuParam));
    if (!mNeedKvCache) {
        std::vector<VkDescriptorType> typesAttn{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // output
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // query
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // keyIn
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // valueIn
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheKey
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheValue
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // mask
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, // param
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        };
        std::string attnName = "glsl_attention_fused_";
        if (mUseFP16) {
            attnName += "FP16_";
        }
        attnName += "comp";
        mAttentionLegacyPipeline = vkBn->getPipeline(attnName, typesAttn);
        MNN_ASSERT(nullptr != mAttentionLegacyPipeline);
        mAttentionLegacySet.reset(mAttentionLegacyPipeline->createSet());
        return;
    }

    // kv_cache=true path: pre-create update/prefill/decode pipelines to avoid resize cold-start.
    {
        std::vector<VkDescriptorType> typesUpdate{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // keyIn
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // valueIn
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheKey
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheValue
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
        };
        std::string updateName = "glsl_attention_kvcache_update_";
        if (mUseFP16) {
            updateName += "FP16_";
        }
        updateName += "comp";
        mUpdatePipeline = vkBn->getPipeline(updateName, typesUpdate);
        MNN_ASSERT(nullptr != mUpdatePipeline);
        mUpdateSet.reset(mUpdatePipeline->createSet());
    }

    {
        std::vector<VkDescriptorType> typesRearrange{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // queryOut
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // queryIn
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
        };
        std::string rqName = "glsl_attention_prefill_rearrange_q_";
        if (mUseFP16) {
            rqName += "FP16_";
        }
        rqName += "comp";
        mRearrangeQPipeline = vkBn->getPipeline(rqName, typesRearrange);
        MNN_ASSERT(nullptr != mRearrangeQPipeline);
        mRearrangeQSet.reset(mRearrangeQPipeline->createSet());
    }

    {
        std::vector<VkDescriptorType> typesInit{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // m
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // l
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // alpha
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // oAcc
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, // param
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        };
        std::string initName = "glsl_attention_prefill_kblock_init_state_";
        if (mUseFP16) {
            initName += "FP16_";
        }
        initName += "comp";
        mInitStatePipeline = vkBn->getPipeline(initName, typesInit);
        MNN_ASSERT(nullptr != mInitStatePipeline);
        mInitStateSet.reset(mInitStatePipeline->createSet());
    }

    {
        std::vector<VkDescriptorType> typesQK{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // qk
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // query
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheKey
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // mask
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
        };

        std::string qkName = "glsl_attention_prefill_kblock_qk_";
        if (mUseFP16) {
            qkName += "FP16_";
        }
        qkName += "comp";
        mQKBlockPipeline = vkBn->getPipeline(qkName, typesQK);
        MNN_ASSERT(nullptr != mQKBlockPipeline);
        mQKBlockSet.reset(mQKBlockPipeline->createSet());

        std::string qkFullName = "glsl_attention_prefill_kblock_qk_full_";
        if (mUseFP16) {
            qkFullName += "FP16_";
        }
        qkFullName += "comp";
        mQKBlockFullPipeline = vkBn->getPipeline(qkFullName, typesQK);
        MNN_ASSERT(nullptr != mQKBlockFullPipeline);
        mQKBlockFullSet.reset(mQKBlockFullPipeline->createSet());
    }

    {
        std::vector<VkDescriptorType> typesSoftmax{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // w
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // qk
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // m
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // l
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // alpha
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
        };
        std::string softmaxName = "glsl_attention_prefill_kblock_softmax_online_";
        if (mUseFP16) {
            softmaxName += "FP16_";
        }
        softmaxName += "comp";
        const auto& limits = vkBn->getDevice().proty().limits;
        const int kBlock4 = UP_DIV(kAttentionPrefillKBlock, 4) * 4;
        const int maxK4 = UP_DIV(kBlock4, 4);
        uint32_t localSize = _selectSoftmaxLocalSize(maxK4, (uint32_t)limits.maxComputeWorkGroupSize[0],
                                                      (uint32_t)limits.maxComputeWorkGroupInvocations);
        mSoftmaxOnlinePipeline = vkBn->getPipeline(softmaxName, typesSoftmax, {localSize});
        MNN_ASSERT(nullptr != mSoftmaxOnlinePipeline);
        mSoftmaxOnlineSet.reset(mSoftmaxOnlinePipeline->createSet());
        mSoftmaxOnlineLocalSize = localSize;

        // Subgroup-reduction variant: same bindings, one subgroup per (q,head) row (local_size_x ==
        // subgroup size). Replaces the shared-memory tree reduction + its barriers with subgroupMax/
        // subgroupAdd. Created only when the device exposes basic+arithmetic subgroup ops; otherwise the
        // tree-reduction pipeline above stays the only path (fallback for Mali / older drivers).
        if (_supportDecodeQ1Subgroup(vkBn->getDevice())) {
            const uint32_t sgSize = vkBn->getDevice().getSubgroupSize();
            if (sgSize > 0) {
                std::string sgName = "glsl_attention_prefill_kblock_softmax_online_subgroup_";
                if (mUseFP16) {
                    sgName += "FP16_";
                }
                sgName += "comp";
                mSoftmaxSubgroupPipeline = vkBn->getPipeline(sgName, typesSoftmax, {sgSize});
                if (nullptr != mSoftmaxSubgroupPipeline) {
                    mSoftmaxSubgroupSet.reset(mSoftmaxSubgroupPipeline->createSet());
                }
            }
        }
    }

    {
        std::vector<VkDescriptorType> typesQKV{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // oAcc
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // w
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheValue
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // alpha
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
        };
        std::string qkvName = "glsl_attention_prefill_kblock_qkv_acc_";
        if (mUseFP16) {
            qkvName += "FP16_";
        }
        qkvName += "comp";
        mQKVAccPipeline = vkBn->getPipeline(qkvName, typesQKV);
        MNN_ASSERT(nullptr != mQKVAccPipeline);
        mQKVAccSet.reset(mQKVAccPipeline->createSet());

        std::string qkvFullName = "glsl_attention_prefill_kblock_qkv_acc_full_";
        if (mUseFP16) {
            qkvFullName += "FP16_";
        }
        qkvFullName += "comp";
        mQKVAccFullPipeline = vkBn->getPipeline(qkvFullName, typesQKV);
        MNN_ASSERT(nullptr != mQKVAccFullPipeline);
        mQKVAccFullSet.reset(mQKVAccFullPipeline->createSet());
    }

    {
        std::vector<VkDescriptorType> typesFinal{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // output
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // oAcc
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // l
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
        };
        std::string finalName = "glsl_attention_prefill_kblock_finalize_";
        if (mUseFP16) {
            finalName += "FP16_";
        }
        finalName += "comp";
        mFinalizePipeline = vkBn->getPipeline(finalName, typesFinal);
        MNN_ASSERT(nullptr != mFinalizePipeline);
        mFinalizeSet.reset(mFinalizePipeline->createSet());
    }

    // Cooperative matrix prefill path: create pipelines if device supports coop mat.
    {
        auto coopMatInfo = vkBn->getDevice().getCoopMatInfo();
        const auto& subgroup = vkBn->getDevice().getSubgroupInfo();
        const VkSubgroupFeatureFlags requiredOps = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        const bool supportSubgroup = subgroup.size > 0 && (subgroup.stages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                                     ((subgroup.ops & requiredOps) == requiredOps);
        if (coopMatInfo.supportCoopMat && supportSubgroup && vkBn->gpuType() == VulkanRuntime::ADRENO) {
            const auto& selectedShape =
                mUseFP16 ? coopMatInfo.selectedFP16CoopMatShape : coopMatInfo.selectedFP32CoopMatShape;
            if (!selectedShape.empty()) {
                mCoopM = selectedShape[0];
                mCoopN = selectedShape[1];
                mCoopK = selectedShape[2];
                mCoopSubgroupSize = subgroup.size;

                // Coop QK pipeline
                {
                    std::vector<VkDescriptorType> types{
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // qk output
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // query
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheKey
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // mask
                        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
                    };
                    std::vector<uint32_t> localSize = {mCoopSubgroupSize, 1, 1};
                    std::vector<uint32_t> spec = {mCoopM, mCoopN, mCoopK};
                    std::string name = "glsl_attention_prefill_coop_qk_";
                    if (mUseFP16) {
                        name += "FP16_";
                    }
                    name += "comp";
                    mCoopQKPipeline = vkBn->getPipeline(name, types, localSize, spec);
                    if (nullptr != mCoopQKPipeline) {
                        mCoopQKSet.reset(mCoopQKPipeline->createSet());
                    }
                }

                // Coop Scale OAcc pipeline
                {
                    std::vector<VkDescriptorType> types{
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // oAcc
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // alpha
                        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
                    };
                    std::string name = "glsl_attention_prefill_coop_scale_oacc_comp";
                    mCoopScaleOAccPipeline = vkBn->getPipeline(name, types);
                    if (nullptr != mCoopScaleOAccPipeline) {
                        mCoopScaleOAccSet.reset(mCoopScaleOAccPipeline->createSet());
                    }
                }

                // Coop QKV pipeline
                {
                    std::vector<VkDescriptorType> types{
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // oAcc
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // w
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheValue
                        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, // param
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER  // alpha (folded scale_oacc)
                    };
                    std::vector<uint32_t> localSize = {mCoopSubgroupSize, 1, 1};
                    std::vector<uint32_t> spec = {mCoopM, mCoopN, mCoopK};
                    std::string name = "glsl_attention_prefill_coop_qkv_";
                    if (mUseFP16) {
                        name += "FP16_";
                    }
                    name += "comp";
                    mCoopQKVPipeline = vkBn->getPipeline(name, types, localSize, spec);
                    if (nullptr != mCoopQKVPipeline) {
                        mCoopQKVSet.reset(mCoopQKVPipeline->createSet());
                    }
                }

                // Enable coop mat path only if all pipelines are available
                mUseCoopMat = (nullptr != mCoopQKPipeline) && (nullptr != mCoopQKSet) &&
                              (nullptr != mCoopQKVPipeline) && (nullptr != mCoopQKVSet) &&
                              (nullptr != mCoopScaleOAccPipeline) && (nullptr != mCoopScaleOAccSet);
            }
        }
    }

    {
        std::vector<VkDescriptorType> typesAttn{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // output
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // query
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // keyIn
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // valueIn
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheKey
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // cacheValue
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // mask
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER  // param
        };
        std::string attnName = "glsl_attention_fused_packed_";
        typesAttn.push_back(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        if (mUseFP16) {
            attnName += "FP16_";
        }
        attnName += "comp";
        mAttentionPipeline = vkBn->getPipeline(attnName, typesAttn);
        MNN_ASSERT(nullptr != mAttentionPipeline);
        mAttentionSet.reset(mAttentionPipeline->createSet());
        typesAttn.pop_back();

        if (_supportDecodeQ1Subgroup(vkBn->getDevice())) {
            mDecodeQ1SubgroupLocalSize = vkBn->getDevice().getSubgroupSize();
            if (mDecodeQ1SubgroupLocalSize > 0) {
                std::string decodeQ1Name = "glsl_attention_decode_q1_subgroup_";
                if (mUseFP16) {
                    decodeQ1Name += "FP16_";
                }
                decodeQ1Name += "comp";
                mDecodeQ1SubgroupPipeline = vkBn->getPipeline(decodeQ1Name, typesAttn, {mDecodeQ1SubgroupLocalSize});
                if (nullptr != mDecodeQ1SubgroupPipeline) {
                    mDecodeQ1SubgroupSet.reset(mDecodeQ1SubgroupPipeline->createSet());
                }

                std::string decodeQ1HD128Name = "glsl_attention_decode_q1_subgroup_hd128_";
                if (mUseFP16) {
                    decodeQ1HD128Name += "FP16_";
                }
                decodeQ1HD128Name += "comp";
                mDecodeQ1SubgroupHD128Pipeline = vkBn->getPipeline(decodeQ1HD128Name, typesAttn, {mDecodeQ1SubgroupLocalSize});
                if (nullptr != mDecodeQ1SubgroupHD128Pipeline) {
                    mDecodeQ1SubgroupHD128Set.reset(mDecodeQ1SubgroupHD128Pipeline->createSet());
                }
            }
        }
    }
}

VulkanAttention::~VulkanAttention() {
    auto vkBn = static_cast<VulkanBackend*>(backend());
    vkBn->recycleUniform(mParam);
}

bool VulkanAttention::onClone(Backend* bn, const Op* op, VulkanBasicExecution** dst) {
    if (nullptr == dst) {
        return true;
    }
    auto res = new VulkanAttention(op, bn);
    auto param = op->main_as_AttentionParam();
    res->mIsKVShared = nullptr != param && param->kv_shared_layer_index() >= 0;
    *dst = res;
    return true;
}

ErrorCode VulkanAttention::onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    const VulkanCommandPool::Buffer* cmdBuffer) {
    if (!mKVCache) {
        if (mNeedKvCache) {
            return NOT_SUPPORT;
        }
        mKVCache = std::make_shared<VulkanKVCache>();
    }
    mPrefillCmd = needsSeparateSegment(inputs) ? cmdBuffer : nullptr;
    return encode(inputs, outputs, cmdBuffer, false);
}

ErrorCode VulkanAttention::encode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                  const VulkanCommandPool::Buffer* cmdBuffer, bool reuseWorkspace) {
    MNN_ASSERT(!inputs.empty());
    MNN_ASSERT(!outputs.empty());
    auto query = inputs[0];
    auto key = inputs[1];
    auto value = inputs[2];
    MNN_ASSERT(nullptr != query && nullptr != key && nullptr != value);
    MNN_ASSERT(query->dimensions() == 4);
    MNN_ASSERT(key->dimensions() == 4);
    MNN_ASSERT(value->dimensions() == 4);
    mValueC4 = TensorUtils::getDescribe(value)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
    mOutputC4 = TensorUtils::getDescribe(outputs[0])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
    MNN_ASSERT(query->length(0) == 1);
    MNN_ASSERT(key->length(0) == 1);
    mQueryLen = query->length(1);
    mKeyLen = key->length(1);
    mHeadNum = query->length(2);
    mHeadDim = query->length(3);
    mKvHeadNum = key->length(2);
    MNN_ASSERT(mHeadNum > 0 && mKvHeadNum > 0);
    MNN_ASSERT(mHeadNum % mKvHeadNum == 0);
    MNN_ASSERT(mHeadDim > 0);
    MNN_ASSERT((mHeadDim & 3) == 0);
    MNN_ASSERT(mHeadDim <= (mNeedKvCache ? 512 : 256));
    if (mValueC4) {
        if (value->length(0) != mKeyLen || value->length(1) != mKvHeadNum * mHeadDim || value->length(2) != 1 ||
            value->length(3) != 1) {
            MNN_ERROR("Vulkan Attention: invalid C4 value layout.\n");
            return INVALID_VALUE;
        }
    } else if (value->length(0) != 1 || value->length(1) != mKeyLen || value->length(2) != mKvHeadNum ||
               value->length(3) != mHeadDim) {
        MNN_ERROR("Vulkan Attention: invalid value layout.\n");
        return INVALID_VALUE;
    }

    auto vkBn = static_cast<VulkanBackend*>(backend());
    auto cmd = cmdBuffer->get();

#ifdef ENABLE_VULKAN_TIME_PROFILE
    auto dispatchWithProfile = [&](const char* name, const VulkanPipeline* pipeline,
                                   const std::shared_ptr<VulkanLayout::DescriptorSet>& set, uint32_t x, uint32_t y,
                                   uint32_t z) {
        auto* profiler = vkBn->timeProfiler();
        if (nullptr != profiler) {
            VulkanTimeProfileScope scope(profiler, cmd, name, VulkanTimeProfiler::Kind::Shader);
            pipeline->bind(cmd, set->get());
            vkCmdDispatch(cmd, x, y, z);
            return;
        }
        pipeline->bind(cmd, set->get());
        vkCmdDispatch(cmd, x, y, z);
    };
#else
    auto dispatchWithProfile = [&](const char*, const VulkanPipeline* pipeline,
                                   const std::shared_ptr<VulkanLayout::DescriptorSet>& set, uint32_t x, uint32_t y,
                                   uint32_t z) {
        pipeline->bind(cmd, set->get());
        vkCmdDispatch(cmd, x, y, z);
    };
#endif

    if (mNeedKvCache && !mIsKVShared) {
        MNN_ASSERT(nullptr != mUpdatePipeline);
        MNN_ASSERT(nullptr != mUpdateSet);

        // Dispatch: KV update (x=dim/4, y=keyLen, z=kvHeadNum).
        dispatchWithProfile(mUseFP16 ? "glsl_attention_kvcache_update_FP16_comp" : "glsl_attention_kvcache_update_comp",
                            mUpdatePipeline, mUpdateSet, UP_DIV(mHeadDim / 4, 8), mKeyLen, mKvHeadNum);
        // NOTE: KV cache buffers may be reallocated in onBeforeExecute (descriptor set updated there), so we must not
        // record a VkBufferMemoryBarrier with a stale VkBuffer handle here. Use a global memory barrier instead.
        {
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier,
                                 0, nullptr, 0, nullptr);
        }
    }

    if (mPrefillCmd) {
        constexpr int K_BLOCK = kAttentionPrefillKBlock;
        int pastLenForPrefill = 0;
        if (mNeedKvCache) {
            ErrorCode code = mKVCache->peekLengths(backend()->getModuleContext().get(), pastLenForPrefill);
            if (NO_ERROR != code) {
                return code;
            }
        }
        mPrefillTotalLen = pastLenForPrefill + mKeyLen;
        mQueryLen4 = UP_DIV(mQueryLen, 4) * 4;
        MNN_ASSERT(mPrefillTotalLen > 0);

        const int64_t queryElementsI64 = (int64_t)mHeadNum * (int64_t)mHeadDim * (int64_t)mQueryLen4;
        MNN_ASSERT(queryElementsI64 > 0 && queryElementsI64 <= (int64_t)INT_MAX);
        const int queryElements = (int)queryElementsI64;

        const int kBlock4 = UP_DIV(K_BLOCK, 4) * 4;
        const int64_t rowCountI64 = (int64_t)mQueryLen * (int64_t)mHeadNum;
        MNN_ASSERT(rowCountI64 > 0 && rowCountI64 <= (int64_t)INT_MAX);
        const int rowCount = (int)rowCountI64;

        const int64_t qkElementsI64 = (int64_t)rowCount * (int64_t)kBlock4;
        MNN_ASSERT(qkElementsI64 > 0 && qkElementsI64 <= (int64_t)INT_MAX);
        const int qkElements = (int)qkElementsI64;

        // Coop QKV loads W in COOP_M-row tiles via coopMatLoad; the qLen (M) tail tile addresses rows past
        // qLen. Pad W's M dimension up to a COOP_M multiple so those loads stay in-bounds (pad rows hold
        // garbage but the coop_qkv store guard discards globalQ >= qLen). Only W needs padding — QK / OAcc /
        // M / L / Alpha are indexed scalar with q < qLen and never read a tail tile. Must match the
        // useCoopQKV guard below (headDim divisible by both COOP_K and COOP_N).
        const bool coopQKVMaybe =
            mUseCoopMat && (mCoopM > 0) && (mHeadDim % (int)mCoopK == 0) && (mHeadDim % (int)mCoopN == 0);
        const int qLenPadM = coopQKVMaybe ? (UP_DIV(mQueryLen, (int)mCoopM) * (int)mCoopM) : mQueryLen;
        const int64_t wElementsI64 = (int64_t)qLenPadM * (int64_t)mHeadNum * (int64_t)kBlock4;
        MNN_ASSERT(wElementsI64 > 0 && wElementsI64 <= (int64_t)INT_MAX);
        const int wElements = (int)wElementsI64;

        const int64_t oaccElementsI64 = (int64_t)rowCount * (int64_t)mHeadDim;
        MNN_ASSERT(oaccElementsI64 > 0 && oaccElementsI64 <= (int64_t)INT_MAX);
        const int oaccElements = (int)oaccElementsI64;

        // Workspace depends on the query shape and fixed K block size, not the cached prefix.
        // Keep the recorded buffer offsets across replays. Integer tensors force FP32-sized storage.
        if (!reuseWorkspace) {
            auto acquireTemp = [&](std::shared_ptr<Tensor>& t, Tensor* dev) -> bool {
                t.reset(dev);
                return vkBn->onAcquireBuffer(t.get(), Backend::DYNAMIC);
            };
            if (!acquireTemp(mTempQuery, Tensor::createDevice<float>({queryElements}))) {
                return OUT_OF_MEMORY;
            }
            if (!acquireTemp(mTempQKBlock, Tensor::createDevice<float>({qkElements}))) {
                return OUT_OF_MEMORY;
            }
            if (!acquireTemp(mTempWBlock, Tensor::createDevice<float>({wElements}))) {
                return OUT_OF_MEMORY;
            }
            if (!acquireTemp(mTempM, Tensor::createDevice<int>({rowCount}))) {
                return OUT_OF_MEMORY;
            }
            if (!acquireTemp(mTempL, Tensor::createDevice<int>({rowCount}))) {
                return OUT_OF_MEMORY;
            }
            if (!acquireTemp(mTempAlpha, Tensor::createDevice<int>({rowCount}))) {
                return OUT_OF_MEMORY;
            }
            if (!acquireTemp(mTempOAcc, Tensor::createDevice<int>({oaccElements}))) {
                return OUT_OF_MEMORY;
            }
        }

        MNN_ASSERT(nullptr != mRearrangeQPipeline);
        MNN_ASSERT(nullptr != mRearrangeQSet);
        MNN_ASSERT(nullptr != mInitStatePipeline);
        MNN_ASSERT(nullptr != mInitStateSet);
        MNN_ASSERT(nullptr != mQKBlockPipeline);
        MNN_ASSERT(nullptr != mQKBlockSet);
        MNN_ASSERT(nullptr != mQKBlockFullPipeline);
        MNN_ASSERT(nullptr != mQKBlockFullSet);
        MNN_ASSERT(nullptr != mSoftmaxOnlinePipeline);
        MNN_ASSERT(nullptr != mSoftmaxOnlineSet);
        MNN_ASSERT(nullptr != mQKVAccPipeline);
        MNN_ASSERT(nullptr != mQKVAccSet);
        MNN_ASSERT(nullptr != mQKVAccFullPipeline);
        MNN_ASSERT(nullptr != mQKVAccFullSet);
        MNN_ASSERT(nullptr != mFinalizePipeline);
        MNN_ASSERT(nullptr != mFinalizeSet);

        // Bind workspace + uniform descriptor slots here (their (VkBuffer, offset) is stable across executes).
        // Cache (cacheKey/cacheValue) and external I/O (query/mask/output) are bound in onBeforeExecute because
        // KV cache may be reallocated by ensureCapacity().
        auto tqBuf = vkBn->getTensorBuffer(mTempQuery.get());
        auto qkBuf = vkBn->getTensorBuffer(mTempQKBlock.get());
        auto wBuf = vkBn->getTensorBuffer(mTempWBlock.get());
        auto mBuf = vkBn->getTensorBuffer(mTempM.get());
        auto lBuf = vkBn->getTensorBuffer(mTempL.get());
        auto aBuf = vkBn->getTensorBuffer(mTempAlpha.get());
        auto oBuf = vkBn->getTensorBuffer(mTempOAcc.get());

        mRearrangeQSet->writeBuffer(tqBuf.first->buffer(), 0, vkBn->getTensorSize(mTempQuery.get()), tqBuf.second);
        mRearrangeQSet->writeBuffer(mParam->buffer(), 2, mParam->size());

        mInitStateSet->writeBuffer(mBuf.first->buffer(), 0, vkBn->getTensorSize(mTempM.get()), mBuf.second);
        mInitStateSet->writeBuffer(lBuf.first->buffer(), 1, vkBn->getTensorSize(mTempL.get()), lBuf.second);
        mInitStateSet->writeBuffer(aBuf.first->buffer(), 2, vkBn->getTensorSize(mTempAlpha.get()), aBuf.second);
        mInitStateSet->writeBuffer(oBuf.first->buffer(), 3, vkBn->getTensorSize(mTempOAcc.get()), oBuf.second);
        mInitStateSet->writeBuffer(mParam->buffer(), 4, mParam->size());
        auto sinks = inputs.size() > 4 ? inputs[4] : inputs[0];
        auto sinkBuffer = vkBn->getTensorBuffer(sinks);
        mInitStateSet->writeBuffer(sinkBuffer.first->buffer(), 5, vkBn->getTensorSize(sinks), sinkBuffer.second);

        mQKBlockSet->writeBuffer(qkBuf.first->buffer(), 0, vkBn->getTensorSize(mTempQKBlock.get()), qkBuf.second);
        mQKBlockSet->writeBuffer(tqBuf.first->buffer(), 1, vkBn->getTensorSize(mTempQuery.get()), tqBuf.second);
        mQKBlockSet->writeBuffer(mParam->buffer(), 4, mParam->size());

        mQKBlockFullSet->writeBuffer(qkBuf.first->buffer(), 0, vkBn->getTensorSize(mTempQKBlock.get()), qkBuf.second);
        mQKBlockFullSet->writeBuffer(tqBuf.first->buffer(), 1, vkBn->getTensorSize(mTempQuery.get()), tqBuf.second);
        mQKBlockFullSet->writeBuffer(mParam->buffer(), 4, mParam->size());

        auto writeSoftmaxSet = [&](const std::shared_ptr<VulkanLayout::DescriptorSet>& set) {
            set->writeBuffer(wBuf.first->buffer(), 0, vkBn->getTensorSize(mTempWBlock.get()), wBuf.second);
            set->writeBuffer(qkBuf.first->buffer(), 1, vkBn->getTensorSize(mTempQKBlock.get()), qkBuf.second);
            set->writeBuffer(mBuf.first->buffer(), 2, vkBn->getTensorSize(mTempM.get()), mBuf.second);
            set->writeBuffer(lBuf.first->buffer(), 3, vkBn->getTensorSize(mTempL.get()), lBuf.second);
            set->writeBuffer(aBuf.first->buffer(), 4, vkBn->getTensorSize(mTempAlpha.get()), aBuf.second);
            set->writeBuffer(mParam->buffer(), 5, mParam->size());
        };
        writeSoftmaxSet(mSoftmaxOnlineSet);
        if (nullptr != mSoftmaxSubgroupSet) {
            writeSoftmaxSet(mSoftmaxSubgroupSet);
        }

        mQKVAccSet->writeBuffer(oBuf.first->buffer(), 0, vkBn->getTensorSize(mTempOAcc.get()), oBuf.second);
        mQKVAccSet->writeBuffer(wBuf.first->buffer(), 1, vkBn->getTensorSize(mTempWBlock.get()), wBuf.second);
        mQKVAccSet->writeBuffer(aBuf.first->buffer(), 3, vkBn->getTensorSize(mTempAlpha.get()), aBuf.second);
        mQKVAccSet->writeBuffer(mParam->buffer(), 4, mParam->size());

        mQKVAccFullSet->writeBuffer(oBuf.first->buffer(), 0, vkBn->getTensorSize(mTempOAcc.get()), oBuf.second);
        mQKVAccFullSet->writeBuffer(wBuf.first->buffer(), 1, vkBn->getTensorSize(mTempWBlock.get()), wBuf.second);
        mQKVAccFullSet->writeBuffer(aBuf.first->buffer(), 3, vkBn->getTensorSize(mTempAlpha.get()), aBuf.second);
        mQKVAccFullSet->writeBuffer(mParam->buffer(), 4, mParam->size());

        mFinalizeSet->writeBuffer(oBuf.first->buffer(), 1, vkBn->getTensorSize(mTempOAcc.get()), oBuf.second);
        mFinalizeSet->writeBuffer(lBuf.first->buffer(), 2, vkBn->getTensorSize(mTempL.get()), lBuf.second);
        mFinalizeSet->writeBuffer(mParam->buffer(), 3, mParam->size());

        // Bind coop matrix workspace buffers (stable across executes; cache/mask bound in onBeforeExecute)
        if (mUseCoopMat && mCoopQKSet && mCoopQKVSet && mCoopScaleOAccSet) {
            // Coop QK set: binding 0=qk, 1=query, 4=param (2=cacheKey, 3=mask bound in onBeforeExecute)
            mCoopQKSet->writeBuffer(qkBuf.first->buffer(), 0, vkBn->getTensorSize(mTempQKBlock.get()), qkBuf.second);
            mCoopQKSet->writeBuffer(tqBuf.first->buffer(), 1, vkBn->getTensorSize(mTempQuery.get()), tqBuf.second);
            mCoopQKSet->writeBuffer(mParam->buffer(), 4, mParam->size());

            // Coop Scale OAcc set: binding 0=oAcc, 1=alpha, 2=param
            mCoopScaleOAccSet->writeBuffer(oBuf.first->buffer(), 0, vkBn->getTensorSize(mTempOAcc.get()), oBuf.second);
            mCoopScaleOAccSet->writeBuffer(aBuf.first->buffer(), 1, vkBn->getTensorSize(mTempAlpha.get()), aBuf.second);
            mCoopScaleOAccSet->writeBuffer(mParam->buffer(), 2, mParam->size());

            // Coop QKV set: binding 0=oAcc, 1=w, 3=param, 4=alpha (2=cacheValue bound in onBeforeExecute)
            mCoopQKVSet->writeBuffer(oBuf.first->buffer(), 0, vkBn->getTensorSize(mTempOAcc.get()), oBuf.second);
            mCoopQKVSet->writeBuffer(wBuf.first->buffer(), 1, vkBn->getTensorSize(mTempWBlock.get()), wBuf.second);
            mCoopQKVSet->writeBuffer(mParam->buffer(), 3, mParam->size());
            mCoopQKVSet->writeBuffer(aBuf.first->buffer(), 4, vkBn->getTensorSize(mTempAlpha.get()), aBuf.second);
        }

        // 1) Rearrange Q to packed-D Qtmp: (x=qLen4, y=headDim/4, z=headNum)
        dispatchWithProfile(mUseFP16 ? "glsl_attention_prefill_rearrange_q_FP16_comp" : "glsl_attention_prefill_rearrange_q_comp",
                            mRearrangeQPipeline, mRearrangeQSet, UP_DIV(mQueryLen4, 8), UP_DIV(mHeadDim / 4, 8), mHeadNum);
        cmdBuffer->barrierSource(tqBuf.first->buffer(), tqBuf.second, vkBn->getTensorSize(mTempQuery.get()));

        // K-block prefill: online softmax in K dimension to avoid O(qLen*totalLen) intermediates.
        dispatchWithProfile(mUseFP16 ? "glsl_attention_prefill_kblock_init_state_FP16_comp" : "glsl_attention_prefill_kblock_init_state_comp",
                            mInitStatePipeline, mInitStateSet, UP_DIV((uint32_t)mQueryLen * (uint32_t)mHeadNum * (uint32_t)mHeadDim, 256),
                            1, 1);
        cmdBuffer->barrierSource(mBuf.first->buffer(), mBuf.second, vkBn->getTensorSize(mTempM.get()));
        cmdBuffer->barrierSource(lBuf.first->buffer(), lBuf.second, vkBn->getTensorSize(mTempL.get()));
        cmdBuffer->barrierSource(aBuf.first->buffer(), aBuf.second, vkBn->getTensorSize(mTempAlpha.get()));
        cmdBuffer->barrierSource(oBuf.first->buffer(), oBuf.second, vkBn->getTensorSize(mTempOAcc.get()));

        struct QKPushConst {
            uint32_t kStart;
            uint32_t blockLen;
        };
        struct SoftmaxPushConst {
            uint32_t blockLen;
        };

        auto dispatchWithPushConst = [&](const char* name, const VulkanPipeline* pipeline,
                                         const std::shared_ptr<VulkanLayout::DescriptorSet>& set, uint32_t x, uint32_t y,
                                         uint32_t z, const void* pcData, uint32_t pcSize) {
#ifdef ENABLE_VULKAN_TIME_PROFILE
            auto* profiler = vkBn->timeProfiler();
            if (nullptr != profiler) {
                VulkanTimeProfileScope scope(profiler, cmd, name, VulkanTimeProfiler::Kind::Shader);
                pipeline->bind(cmd, set->get());
                vkCmdPushConstants(cmd, pipeline->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pcData);
                vkCmdDispatch(cmd, x, y, z);
                return;
            }
#endif
            pipeline->bind(cmd, set->get());
            vkCmdPushConstants(cmd, pipeline->layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pcData);
            vkCmdDispatch(cmd, x, y, z);
        };

        // Check if coop matrix QKV path is usable for this specific prefill configuration.
        // Environment variable MNN_VK_ATTN_COOP: "0" to disable, default enabled.
        // Only QKV uses coop matrix (QK stays on scalar path for better perf with small headDim).
        static const bool envCoopEnabled = []() {
            const char* env = getenv("MNN_VK_ATTN_COOP");
            return (env == nullptr || strcmp(env, "0") != 0);
        }();
        // headDim must tile exactly in both the K and N coop dims: coopMatLoad reads full COOP_K/COOP_N
        // spans, and N uses floor division for the tile count (a remainder column would be silently
        // dropped). qLen (M) may be partial — its tail tile is handled by the padded W buffer above.
        const bool useCoopQKV = mUseCoopMat && envCoopEnabled && (mHeadDim % mCoopK == 0) && (mHeadDim % mCoopN == 0);

        const int totalLen = mPrefillTotalLen;
        const int kBlock = K_BLOCK;
        for (int kStart = 0; kStart < totalLen; kStart += kBlock) {
            const int blockLen = ALIMIN(kBlock, totalLen - kStart);
            const int blockLen4 = UP_DIV(blockLen, 4) * 4;
            const int blockLen4_4 = UP_DIV(blockLen4, 4);

            // 2) QK block: always use scalar path (x=blockLen4/4, y=qLen4/4, z=headNum)
            {
                QKPushConst pcQK{(uint32_t)kStart, (uint32_t)blockLen};
                const bool fullBlock = (blockLen == kBlock) && (kStart + kBlock <= totalLen);
                const VulkanPipeline* qkPipe = fullBlock ? mQKBlockFullPipeline : mQKBlockPipeline;
                const std::shared_ptr<VulkanLayout::DescriptorSet>& qkSet = fullBlock ? mQKBlockFullSet : mQKBlockSet;
                const char* qkName = nullptr;
                if (fullBlock) {
                    qkName = mUseFP16 ? "glsl_attention_prefill_kblock_qk_full_FP16_comp"
                                      : "glsl_attention_prefill_kblock_qk_full_comp";
                } else {
                    qkName = mUseFP16 ? "glsl_attention_prefill_kblock_qk_FP16_comp"
                                      : "glsl_attention_prefill_kblock_qk_comp";
                }
                dispatchWithPushConst(qkName, qkPipe, qkSet, UP_DIV((uint32_t)blockLen4_4, 8),
                                      UP_DIV((uint32_t)UP_DIV(mQueryLen4, 4), 8), (uint32_t)mHeadNum, &pcQK,
                                      sizeof(pcQK));
                cmdBuffer->barrierSource(qkBuf.first->buffer(), qkBuf.second, vkBn->getTensorSize(mTempQKBlock.get()));
            }

            // 3) Softmax online: updates m/l and writes unnormalized w (x=headNum, y=qLen).
            // Prefer the subgroup-reduction pipeline (no shared-memory barriers) when available.
            {
                SoftmaxPushConst pcSM{(uint32_t)blockLen};
                const bool useSubgroupSoftmax =
                    (nullptr != mSoftmaxSubgroupPipeline) && (nullptr != mSoftmaxSubgroupSet);
                const VulkanPipeline* smPipe = useSubgroupSoftmax ? mSoftmaxSubgroupPipeline : mSoftmaxOnlinePipeline;
                const std::shared_ptr<VulkanLayout::DescriptorSet>& smSet =
                    useSubgroupSoftmax ? mSoftmaxSubgroupSet : mSoftmaxOnlineSet;
                const char* smName = nullptr;
                if (useSubgroupSoftmax) {
                    smName = mUseFP16 ? "glsl_attention_prefill_kblock_softmax_online_subgroup_FP16_comp"
                                      : "glsl_attention_prefill_kblock_softmax_online_subgroup_comp";
                } else {
                    smName = mUseFP16 ? "glsl_attention_prefill_kblock_softmax_online_FP16_comp"
                                      : "glsl_attention_prefill_kblock_softmax_online_comp";
                }
                dispatchWithPushConst(smName, smPipe, smSet, (uint32_t)mHeadNum, (uint32_t)mQueryLen, 1, &pcSM,
                                      sizeof(pcSM));
                cmdBuffer->barrierSource(wBuf.first->buffer(), wBuf.second, vkBn->getTensorSize(mTempWBlock.get()));
                cmdBuffer->barrierSource(mBuf.first->buffer(), mBuf.second, vkBn->getTensorSize(mTempM.get()));
                cmdBuffer->barrierSource(lBuf.first->buffer(), lBuf.second, vkBn->getTensorSize(mTempL.get()));
                cmdBuffer->barrierSource(aBuf.first->buffer(), aBuf.second, vkBn->getTensorSize(mTempAlpha.get()));
            }

            // 4) QKV accumulate: use coop matrix path when possible, else scalar path
            if (useCoopQKV && (blockLen4 % mCoopK == 0)) {
                // ---- Coop Matrix QKV Path ----
                struct CoopPushConst {
                    uint32_t kStart;
                    uint32_t blockLen;
                    uint32_t padQLen;
                    uint32_t padKBlock;
                } pcCoop;
                pcCoop.kStart = (uint32_t)kStart;
                pcCoop.blockLen = (uint32_t)blockLen;
                pcCoop.padQLen = (uint32_t)mQueryLen4;
                pcCoop.padKBlock = (uint32_t)blockLen4;

                // 4a) scale_oacc folded into coop_qkv (oAcc = oAcc*alpha + w*V) -> no separate scale dispatch.

                // 4b) Coop QKV: dispatch (padHeadDim/COOP_N, padQLen/COOP_M, headNum)
                const uint32_t qkvTilesN = (uint32_t)mHeadDim / mCoopN;
                const uint32_t qkvTilesM = UP_DIV((uint32_t)mQueryLen, mCoopM);
                dispatchWithPushConst(
                    mUseFP16 ? "glsl_attention_prefill_coop_qkv_FP16_comp" : "glsl_attention_prefill_coop_qkv_comp",
                    mCoopQKVPipeline, mCoopQKVSet, qkvTilesN, qkvTilesM, (uint32_t)mHeadNum, &pcCoop, sizeof(pcCoop));
                cmdBuffer->barrierSource(oBuf.first->buffer(), oBuf.second, vkBn->getTensorSize(mTempOAcc.get()));
            } else {
                // ---- Original scalar QKV path ----
                QKPushConst pcQK{(uint32_t)kStart, (uint32_t)blockLen};
                const bool fullBlock = (blockLen == kBlock) && (kStart + kBlock <= totalLen);
                const VulkanPipeline* qkvPipe = fullBlock ? mQKVAccFullPipeline : mQKVAccPipeline;
                const std::shared_ptr<VulkanLayout::DescriptorSet>& qkvSet = fullBlock ? mQKVAccFullSet : mQKVAccSet;
                const char* qkvName = nullptr;
                if (fullBlock) {
                    qkvName = mUseFP16 ? "glsl_attention_prefill_kblock_qkv_acc_full_FP16_comp"
                                       : "glsl_attention_prefill_kblock_qkv_acc_full_comp";
                } else {
                    qkvName = mUseFP16 ? "glsl_attention_prefill_kblock_qkv_acc_FP16_comp"
                                       : "glsl_attention_prefill_kblock_qkv_acc_comp";
                }
                dispatchWithPushConst(qkvName, qkvPipe, qkvSet, UP_DIV((uint32_t)(mHeadDim / 4), 8),
                                      UP_DIV((uint32_t)UP_DIV(mQueryLen, 2), 8), (uint32_t)mHeadNum, &pcQK,
                                      sizeof(pcQK));
                cmdBuffer->barrierSource(oBuf.first->buffer(), oBuf.second, vkBn->getTensorSize(mTempOAcc.get()));
            }
        }

        // 5) Finalize: output = oAcc / l
        dispatchWithProfile(mUseFP16 ? "glsl_attention_prefill_kblock_finalize_FP16_comp" : "glsl_attention_prefill_kblock_finalize_comp",
                            mFinalizePipeline, mFinalizeSet, UP_DIV((uint32_t)(mHeadDim / 4), 8),
                            UP_DIV((uint32_t)UP_DIV(mQueryLen, 2), 8), (uint32_t)mHeadNum);

        if (!reuseWorkspace) {
            for (auto t : {mTempQuery.get(), mTempQKBlock.get(), mTempWBlock.get(), mTempM.get(),
                           mTempL.get(), mTempAlpha.get(), mTempOAcc.get()}) {
                vkBn->onReleaseBuffer(t, Backend::DYNAMIC);
            }
        }
        return NO_ERROR;
    }

    // Decode (or kv_cache disabled): keep fused shader.
    mQueryLen4 = 0;
    mPrefillTotalLen = 0;

    if (mNeedKvCache) {
        const bool useDecodeQ1Subgroup =
            inputs.size() < 5 && (mQueryLen == 1) && (nullptr != mDecodeQ1SubgroupPipeline) &&
            (nullptr != mDecodeQ1SubgroupSet);
        if (useDecodeQ1Subgroup) {
            const bool useHD128 = (mHeadDim == 128) && (nullptr != mDecodeQ1SubgroupHD128Pipeline) &&
                                  (nullptr != mDecodeQ1SubgroupHD128Set);
            if (useHD128) {
                dispatchWithProfile(mUseFP16 ? "glsl_attention_decode_q1_subgroup_hd128_FP16_comp"
                                             : "glsl_attention_decode_q1_subgroup_hd128_comp",
                                    mDecodeQ1SubgroupHD128Pipeline, mDecodeQ1SubgroupHD128Set, (uint32_t)mHeadNum, 1, 1);
            } else {
                dispatchWithProfile(mUseFP16 ? "glsl_attention_decode_q1_subgroup_FP16_comp"
                                             : "glsl_attention_decode_q1_subgroup_comp",
                                    mDecodeQ1SubgroupPipeline, mDecodeQ1SubgroupSet, (uint32_t)mHeadNum,
                                    (uint32_t)UP_DIV(mHeadDim / 4, kAttentionDecodeD4Chunk), 1);
            }
        } else {
            MNN_ASSERT(nullptr != mAttentionPipeline);
            MNN_ASSERT(nullptr != mAttentionSet);
            dispatchWithProfile(mUseFP16 ? "glsl_attention_fused_packed_FP16_comp" : "glsl_attention_fused_packed_comp",
                                mAttentionPipeline, mAttentionSet, UP_DIV(mHeadNum, 8), UP_DIV(mQueryLen, 8),
                                (uint32_t)UP_DIV(mHeadDim / 4, kAttentionDecodeD4Chunk));
        }
    } else {
        MNN_ASSERT(nullptr != mAttentionLegacyPipeline);
        MNN_ASSERT(nullptr != mAttentionLegacySet);
        dispatchWithProfile(mUseFP16 ? "glsl_attention_fused_FP16_comp" : "glsl_attention_fused_comp",
                            mAttentionLegacyPipeline, mAttentionLegacySet, UP_DIV(mHeadNum, 8), UP_DIV(mQueryLen, 8), 1);
    }

    return NO_ERROR;
}

ErrorCode VulkanAttention::onBeforeExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    MNN_ASSERT(!inputs.empty());
    MNN_ASSERT(!outputs.empty());
    auto query = inputs[0];
    auto key = inputs[1];
    auto value = inputs[2];
    auto output = outputs[0];
    MNN_ASSERT(nullptr != query && nullptr != key && nullptr != value && nullptr != output);
    MNN_ASSERT(query->length(1) == mQueryLen);
    MNN_ASSERT(key->length(1) == mKeyLen);
    MNN_ASSERT(query->length(2) == mHeadNum);
    MNN_ASSERT(key->length(2) == mKvHeadNum);
    MNN_ASSERT(query->length(3) == mHeadDim);
    MNN_ASSERT(key->length(3) == mHeadDim);
    MNN_ASSERT(query->length(0) == 1);
    if (mValueC4) {
        MNN_ASSERT(value->length(0) == mKeyLen);
        MNN_ASSERT(value->length(1) == mKvHeadNum * mHeadDim);
    } else {
        MNN_ASSERT(value->length(0) == 1);
        MNN_ASSERT(value->length(1) == mKeyLen);
        MNN_ASSERT(value->length(2) == mKvHeadNum);
        MNN_ASSERT(value->length(3) == mHeadDim);
    }

    auto vkBn = static_cast<VulkanBackend*>(backend());

    int pastLenForCompute = 0;
    if (mNeedKvCache) {
        if (!mIsKVShared) {
            auto* sequence = SequenceStatePolicy::fromBackend(backend());
            if (nullptr == sequence) {
                return INPUT_DATA_ERROR;
            }
            ErrorCode code = mKVCache->update(vkBn, sequence, mKeyLen, mKvHeadNum, mHeadDim, mUseFP16);
            if (NO_ERROR != code) {
                return code;
            }
        }
        pastLenForCompute = static_cast<int>(mKVCache->lastWriteOffset());
    }

    const int group = mHeadNum / mKvHeadNum;
    const int totalLenForCompute = pastLenForCompute + mKeyLen;

    int maskMode = 0;
    int maskQlen = 0;
    int maskKvlen = 0;
    const Tensor* mask = nullptr;
    if (inputs.size() > 3 && nullptr != inputs[3]) {
        mask = inputs[3];
        MNN_ASSERT(mask->getType() == halide_type_of<float>());
        if (mask->shape().empty()) {
            // Match the transformer-fuse attention convention used by the tests:
            // a shape-empty scalar mask is the lower-triangular causal sentinel.
            maskMode = 2;
        } else {
            const int md = mask->dimensions();
            MNN_ASSERT(md >= 2);
            maskQlen = mask->length(md - 2);
            maskKvlen = mask->length(md - 1);
            MNN_ASSERT(maskQlen == mQueryLen);
            MNN_ASSERT(maskKvlen > 0);
            maskMode = 1;
        }
    }

    auto gpuParam = reinterpret_cast<GpuParam*>(mParam->map());
    gpuParam->s0[0] = mQueryLen;
    gpuParam->s0[1] = mKeyLen;
    gpuParam->s0[2] = mHeadNum;
    gpuParam->s0[3] = mKvHeadNum;
    gpuParam->s1[0] = mHeadDim;
    gpuParam->s1[1] = group;
    gpuParam->s1[2] = pastLenForCompute;
    gpuParam->s1[3] = totalLenForCompute;
    gpuParam->s2[0] = maskQlen;
    gpuParam->s2[1] = maskKvlen;
    gpuParam->s2[2] = maskMode;
    gpuParam->s2[3] = mNeedKvCache ? mKVCache->maxLen : 0;
    gpuParam->f0[0] = _invSqrt((float)mHeadDim);
    gpuParam->f0[1] = inputs.size() > 4 ? 1.0f : 0.0f;
    gpuParam->f0[2] = mValueC4 ? 1.0f : 0.0f;
    gpuParam->f0[3] = mOutputC4 ? 1.0f : 0.0f;
    mParam->unmap();

    // Bind buffers (update + attention). Note: when hasMask == 0, bind query buffer as placeholder.
    auto queryBuf = vkBn->getTensorBuffer(query);
    auto keyBuf = vkBn->getTensorBuffer(key);
    auto valueBuf = vkBn->getTensorBuffer(value);
    auto outBuf = vkBn->getTensorBuffer(output);
    const VkDeviceSize queryOffset = queryBuf.second;

    const VulkanBuffer* cacheKeyBuf = nullptr;
    const VulkanBuffer* cacheValueBuf = nullptr;
    VkDeviceSize cacheKeyOffset = 0;
    VkDeviceSize cacheValueOffset = 0;
    size_t cacheKeySize = 0;
    size_t cacheValueSize = 0;

    if (mNeedKvCache) {
        cacheKeyBuf = mKVCache->key.get();
        cacheValueBuf = mKVCache->value.get();
        MNN_ASSERT(nullptr != cacheKeyBuf && nullptr != cacheValueBuf);
        cacheKeySize = cacheKeyBuf->size();
        cacheValueSize = cacheValueBuf->size();
    } else {
        // KV cache disabled: alias cache buffers to current K/V (shaders read only from cache bindings).
        cacheKeyBuf = keyBuf.first;
        cacheValueBuf = valueBuf.first;
        cacheKeyOffset = keyBuf.second;
        cacheValueOffset = valueBuf.second;
        cacheKeySize = vkBn->getTensorSize(key);
        cacheValueSize = vkBn->getTensorSize(value);
    }

    // Update set (only when KV cache is enabled; kv_cache=false uses legacy fused shader directly on input K/V).
    if (mNeedKvCache) {
        mUpdateSet->writeBuffer(keyBuf.first->buffer(), 0, vkBn->getTensorSize(key), keyBuf.second);
        mUpdateSet->writeBuffer(valueBuf.first->buffer(), 1, vkBn->getTensorSize(value), valueBuf.second);
        mUpdateSet->writeBuffer(cacheKeyBuf->buffer(), 2, cacheKeySize, cacheKeyOffset);
        mUpdateSet->writeBuffer(cacheValueBuf->buffer(), 3, cacheValueSize, cacheValueOffset);
        mUpdateSet->writeBuffer(mParam->buffer(), 4, mParam->size());
    }

    if (mPrefillCmd) {
        // K-block lengths are push constants. Equal input shapes can still have different KV lengths.
        if (totalLenForCompute != mPrefillTotalLen) {
            mPrefillCmd->begin(0);
            barrierInputs(inputs, mPrefillCmd);
            auto code = encode(inputs, outputs, mPrefillCmd, true);
            mPrefillCmd->end();
            if (code != NO_ERROR) {
                return code;
            }
        }
        MNN_ASSERT(mQueryLen4 == UP_DIV(mQueryLen, 4) * 4);
        auto sinks = inputs.size() > 4 ? inputs[4] : inputs[0];
        auto sinkBuffer = vkBn->getTensorBuffer(sinks);
        mInitStateSet->writeBuffer(sinkBuffer.first->buffer(), 5, vkBn->getTensorSize(sinks), sinkBuffer.second);

        // Only the bindings that may change between executes are rewritten below.

        MNN_ASSERT(nullptr != mRearrangeQSet);
        mRearrangeQSet->writeBuffer(queryBuf.first->buffer(), 1, vkBn->getTensorSize(query), queryBuf.second);

        mQKBlockSet->writeBuffer(cacheKeyBuf->buffer(), 2, cacheKeySize, cacheKeyOffset);
        mQKBlockFullSet->writeBuffer(cacheKeyBuf->buffer(), 2, cacheKeySize, cacheKeyOffset);
        if (maskMode == 1) {
            auto maskBuf = vkBn->getTensorBuffer(mask);
            mQKBlockSet->writeBuffer(maskBuf.first->buffer(), 3, vkBn->getTensorSize(mask), maskBuf.second);
            mQKBlockFullSet->writeBuffer(maskBuf.first->buffer(), 3, vkBn->getTensorSize(mask), maskBuf.second);
        } else {
            mQKBlockSet->writeBuffer(queryBuf.first->buffer(), 3, vkBn->getTensorSize(query), queryBuf.second);
            mQKBlockFullSet->writeBuffer(queryBuf.first->buffer(), 3, vkBn->getTensorSize(query), queryBuf.second);
        }

        mQKVAccSet->writeBuffer(cacheValueBuf->buffer(), 2, cacheValueSize, cacheValueOffset);
        mQKVAccFullSet->writeBuffer(cacheValueBuf->buffer(), 2, cacheValueSize, cacheValueOffset);

        mFinalizeSet->writeBuffer(outBuf.first->buffer(), 0, vkBn->getTensorSize(output), outBuf.second);

        // Bind coop matrix external buffers that may change between executes (cacheKey, cacheValue, mask).
        // Workspace buffers (qk, query, w, oAcc, alpha) were already bound in onEncode.
        if (mUseCoopMat && mCoopQKSet && mCoopQKVSet) {
            // Coop QK set: binding 2=cacheKey, 3=mask
            mCoopQKSet->writeBuffer(cacheKeyBuf->buffer(), 2, cacheKeySize, cacheKeyOffset);
            if (maskMode == 1) {
                auto maskBuf = vkBn->getTensorBuffer(mask);
                mCoopQKSet->writeBuffer(maskBuf.first->buffer(), 3, vkBn->getTensorSize(mask), maskBuf.second);
            } else {
                mCoopQKSet->writeBuffer(queryBuf.first->buffer(), 3, vkBn->getTensorSize(query), queryBuf.second);
            }

            // Coop QKV set: binding 2=cacheValue
            mCoopQKVSet->writeBuffer(cacheValueBuf->buffer(), 2, cacheValueSize, cacheValueOffset);
        }

        return NO_ERROR;
    }

    // Attention set (fused). Keep packed fused set for fallback even when decode-q1 subgroup is available.
    auto writeAttentionSet = [&](const std::shared_ptr<VulkanLayout::DescriptorSet>& set) {
        MNN_ASSERT(nullptr != set);
        set->writeBuffer(outBuf.first->buffer(), 0, vkBn->getTensorSize(output), outBuf.second);
        set->writeBuffer(queryBuf.first->buffer(), 1, vkBn->getTensorSize(query), queryBuf.second);
        set->writeBuffer(keyBuf.first->buffer(), 2, vkBn->getTensorSize(key), keyBuf.second);
        set->writeBuffer(valueBuf.first->buffer(), 3, vkBn->getTensorSize(value), valueBuf.second);
        set->writeBuffer(cacheKeyBuf->buffer(), 4, cacheKeySize, cacheKeyOffset);
        set->writeBuffer(cacheValueBuf->buffer(), 5, cacheValueSize, cacheValueOffset);
        if (maskMode == 1) {
            auto maskBuf = vkBn->getTensorBuffer(mask);
            set->writeBuffer(maskBuf.first->buffer(), 6, vkBn->getTensorSize(mask), maskBuf.second);
        } else {
            set->writeBuffer(queryBuf.first->buffer(), 6, vkBn->getTensorSize(query), queryBuf.second);
        }
        set->writeBuffer(mParam->buffer(), 7, mParam->size());
        if (!mNeedKvCache || set == mAttentionSet) {
            auto sinks = inputs.size() > 4 ? inputs[4] : inputs[0];
            auto sinkBuffer = vkBn->getTensorBuffer(sinks);
            set->writeBuffer(sinkBuffer.first->buffer(), 8, vkBn->getTensorSize(sinks), sinkBuffer.second);
        }
    };
    if (mNeedKvCache) {
        MNN_ASSERT(nullptr != mAttentionSet);
        writeAttentionSet(mAttentionSet);
        if (mQueryLen == 1 && nullptr != mDecodeQ1SubgroupSet) {
            writeAttentionSet(mDecodeQ1SubgroupSet);
        }
        if (mQueryLen == 1 && nullptr != mDecodeQ1SubgroupHD128Set) {
            writeAttentionSet(mDecodeQ1SubgroupHD128Set);
        }
    } else {
        MNN_ASSERT(nullptr != mAttentionLegacySet);
        writeAttentionSet(mAttentionLegacySet);
    }

    return NO_ERROR;
}

class VulkanSparseAttention : public VulkanBasicExecution {
    struct Cache {
        static constexpr const char* storageType = "MNN.Vulkan.Sparse";
        int length = 0;
        std::shared_ptr<VulkanBuffer> tokens;
        int capacity = 0;
        int kvDim = 0;
        size_t elemBytes = 0;
    };
    struct Dispatch {
        std::shared_ptr<VulkanLayout::DescriptorSet> descriptor;
        std::shared_ptr<VulkanBuffer> uniform;
    };
    struct Params {
        int p0[4]; // stage, length, heads, headDim
        int p1[4]; // kvHeads, retained, total, stride
        int p2[4]; // maskMode, maskStride, maskGap, intMask
        int p3[4]; // rowStride, 0, 0, 0
    };

public:
    VulkanSparseAttention(const Op* op, Backend* backend) : VulkanBasicExecution(backend), mOp(op) {
        auto vkBn = static_cast<VulkanBackend*>(backend);
        bindSparseAttentionState(mKVCache, backend, op);
        std::vector<VkDescriptorType> types(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        types.push_back(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        mPipeline = vkBn->getPipeline(vkBn->useFP16() ? "glsl_sparse_attention_FP16_comp"
                                                  : "glsl_sparse_attention_comp",
                                    types);
    }

    bool onBindState(StateEntry& entry) override { return mKVCache.bindAttentionState(entry); }

    bool onClone(Backend* bn, const Op* op, VulkanBasicExecution** dst) override {
        if (!dst) {
            return true;
        }
        auto execution = new VulkanSparseAttention(op, bn);
        *dst = execution;
        return true;
    }

    ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                       const VulkanCommandPool::Buffer* cmdBuffer) override {
        if (!mPipeline) {
            return NOT_SUPPORT;
        }
        if (outputs.size() != 1 || !validateIndexedSparseAttention(mOp, inputs)) {
            return INPUT_DATA_ERROR;
        }
        if (inputs[0]->length(3) > 1024) {
            return NOT_SUPPORT;
        }

        auto vkBn = static_cast<VulkanBackend*>(backend());
        const int length = inputs[0]->length(1);
        const int heads = inputs[0]->length(2);
        const int headDim = inputs[0]->length(3);
        const int kvHeads = inputs[1]->length(2);
        const int stride = 2 * kvHeads * headDim;

        mDispatches.clear();
        const int grids[3][2] = {
            {(length * stride + 63) / 64, 1}, // slot 0: append K/V
            {(length + 63) / 64, 1},          // slot 1: mask compaction (no-op if maskMode != 0)
            {heads, length},                  // slot 2: sparse attention
        };
        for (int s = 0; s < 3; ++s) {
            Params zero{};
            auto uniform = vkBn->allocUniform(&zero, sizeof(zero));
            if (!uniform || !uniform->valid()) {
                return OUT_OF_MEMORY;
            }
            std::shared_ptr<VulkanLayout::DescriptorSet> desc(mPipeline->createSet());
            mPipeline->bind(cmdBuffer->get(), desc->get());
            vkCmdDispatch(cmdBuffer->get(), static_cast<uint32_t>(grids[s][0]), static_cast<uint32_t>(grids[s][1]), 1);
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmdBuffer->get(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier,
                                 0, nullptr, 0, nullptr);
            mDispatches.push_back({std::move(desc), std::move(uniform)});
        }
        return NO_ERROR;
    }

    ErrorCode onBeforeExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        if (!mPipeline || mDispatches.size() != 3) {
            return NOT_SUPPORT;
        }
        auto vkBn = static_cast<VulkanBackend*>(backend());
        const int length = inputs[0]->length(1);
        const int heads = inputs[0]->length(2);
        const int headDim = inputs[0]->length(3);
        const int kvHeads = inputs[1]->length(2);
        const int kvDim = kvHeads * headDim;
        const int stride = 2 * kvDim;
        const int rowStride = inputs[4]->length(2);
        const bool intMask = inputs[3]->getType().code == halide_type_int;

        const size_t elemBytes = vkBn->useFP16() ? sizeof(uint16_t) : sizeof(float);
        SparseAttentionStep step;
        auto code = planSparseAttention(mKVCache.context(), mKVCache.length(), length, step);
        if (code != NO_ERROR) {
            return code;
        }
        const int retained = step.keptLen;
        const int total = step.committedLen;
        int maskMode = 0, maskStride = total, maskGap = 0;
        code = parseSparseAttentionMaskDims(inputs[3], length, total, maskMode, maskStride, maskGap);
        if (code != NO_ERROR) {
            return code;
        }
        if (int64_t(stride) > INT_MAX / total) {
            return NOT_SUPPORT;
        }
        const bool differentShape = mKVCache->kvDim != kvDim || mKVCache->elemBytes != elemBytes;
        if (retained > 0 && differentShape) {
            return INPUT_DATA_ERROR;
        }

        std::shared_ptr<VulkanBuffer> nextTokens = mKVCache->tokens;
        int capacity = differentShape ? 0 : mKVCache->capacity;
        if (!nextTokens || capacity < total || step.hasCompaction() || differentShape) {
            capacity = step.tokenCapacity(capacity, stride);
            nextTokens.reset(new VulkanBuffer(vkBn->getMemoryPool(), false, size_t(capacity) * stride * elemBytes, nullptr,
                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT));
            if (!nextTokens || !nextTokens->valid()) {
                return OUT_OF_MEMORY;
            }
            if (retained > 0 && mKVCache->tokens) {
                std::vector<VkBufferCopy> regions;
                regions.reserve(step.reserves.size() + (step.unchangedPrefixLen > 0));
                step.copyRetained([&](int src, int dst, int count) {
                    regions.push_back({VkDeviceSize(src) * stride * elemBytes, VkDeviceSize(dst) * stride * elemBytes,
                                       VkDeviceSize(count) * stride * elemBytes});
                });
                if (!regions.empty()) {
                    vkBn->copyGPUToGPUBufferRegions(mKVCache->tokens->buffer(), nextTokens->buffer(),
                                                  regions.data(), static_cast<uint32_t>(regions.size()));
                }
            }
        }
        mKVCache->tokens = nextTokens;
        mKVCache->capacity = capacity;
        mKVCache->kvDim = kvDim;
        mKVCache->elemBytes = elemBytes;

        const size_t visBytes = maskMode == 0 ? size_t(length) * total * sizeof(int) : 64;
        const size_t cntBytes = std::max<size_t>(size_t(length) * sizeof(int), 64);
        if (!mVisibleBuf || mVisibleBuf->size() < visBytes) {
            const size_t grown = std::max(visBytes, mVisibleBuf ? mVisibleBuf->size() + std::max<size_t>(mVisibleBuf->size() / 2, 4096) : visBytes);
            mVisibleBuf.reset(new VulkanBuffer(vkBn->getMemoryPool(), false, grown, nullptr, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
            if (!mVisibleBuf || !mVisibleBuf->valid()) {
                return OUT_OF_MEMORY;
            }
        }
        if (!mCountsBuf || mCountsBuf->size() < cntBytes) {
            const size_t grown = std::max(cntBytes, mCountsBuf ? mCountsBuf->size() + std::max<size_t>(mCountsBuf->size() / 2, 4096) : cntBytes);
            mCountsBuf.reset(new VulkanBuffer(vkBn->getMemoryPool(), false, grown, nullptr, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
            if (!mCountsBuf || !mCountsBuf->valid()) {
                return OUT_OF_MEMORY;
            }
        }

        auto maskBuf = vkBn->getBuffer(inputs[3]);
        for (int s = 0; s < 3; ++s) {
            Params p{};
            p.p0[0] = s; p.p0[1] = length; p.p0[2] = heads; p.p0[3] = headDim;
            p.p1[0] = kvHeads; p.p1[1] = retained; p.p1[2] = total; p.p1[3] = stride;
            p.p2[0] = maskMode; p.p2[1] = maskStride; p.p2[2] = maskGap; p.p2[3] = intMask ? 1 : 0;
            p.p3[0] = rowStride;
            auto& disp = mDispatches[s];
            auto* dst = disp.uniform->map();
            ::memcpy(dst, &p, sizeof(p));
            disp.uniform->unmap();

            disp.descriptor->writeBuffer(vkBn->getBuffer(inputs[0]), 0);
            disp.descriptor->writeBuffer(vkBn->getBuffer(inputs[1]), 1);
            disp.descriptor->writeBuffer(vkBn->getBuffer(inputs[2]), 2);
            disp.descriptor->writeBuffer(maskBuf, 3);
            disp.descriptor->writeBuffer(maskBuf, 4);
            disp.descriptor->writeBuffer(vkBn->getBuffer(inputs[4]), 5);
            disp.descriptor->writeBuffer(mKVCache->tokens->buffer(), 6, mKVCache->tokens->size());
            disp.descriptor->writeBuffer(mVisibleBuf->buffer(), 7, mVisibleBuf->size());
            disp.descriptor->writeBuffer(mCountsBuf->buffer(), 8, mCountsBuf->size());
            disp.descriptor->writeBuffer(vkBn->getBuffer(outputs[0]), 9);
            disp.descriptor->writeBuffer(disp.uniform->buffer(), 10, sizeof(p));
        }

        mKVCache.stage(total);
        return NO_ERROR;
    }

private:
    const Op* mOp;
    SparseCacheBinding<Cache> mKVCache;
    const VulkanPipeline* mPipeline = nullptr;
    std::shared_ptr<VulkanBuffer> mVisibleBuf;
    std::shared_ptr<VulkanBuffer> mCountsBuf;
    std::vector<Dispatch> mDispatches;
};

class VulkanAttentionCreator : public VulkanBackend::Creator {
public:
    VulkanBasicExecution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                   const MNN::Op* op, Backend* backend) const override {
        // attention_fused.comp, the kv_cache=false shader, still caps headDim at 256.
        auto param = op->main_as_AttentionParam();
        if (param && param->has_token_indices()) {
            if (inputs.size() == 6) {
                return nullptr;
            }
            if (backend->getRuntime()->hint().attention.quantizedKVCache()) {
                MNN_PRINT("Sparse attention: using native KV precision for quantized cache request.\n");
            }
            return new VulkanSparseAttention(op, backend);
        }
        const bool kvCache = nullptr != param && param->kv_cache();
        if (!kvCache && !inputs.empty() && inputs[0]->dimensions() == 4 && inputs[0]->length(3) > 256) {
            return nullptr;
        }
        return new VulkanAttention(op, backend);
    }
};

static bool gResistor = []() {
    VulkanBackend::addCreator(OpType_Attention, new VulkanAttentionCreator);
    return true;
}();

} // namespace MNN

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
