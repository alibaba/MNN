//
//  VulkanConv1x1NX.cpp
//  MNN
//
//  Created by MNN on 2026/11/18.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "VulkanConv1x1NX.hpp"
#include "VulkanConv1x1General.hpp"
#include "VulkanNXMatMul.hpp"
#include "VulkanShaderMap.hpp"
#include "backend/vulkan/runtime/VulkanRuntime.hpp"
#include "core/TensorUtils.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace MNN {
namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Two independent 64-bit hashes: a resident weight tensor is shared only when both match.
struct ContentHash {
    uint64_t h0 = 1469598103934665603ULL;
    uint64_t h1 = 0x9E3779B97F4A7C15ULL;

    void bytes(const void* data, size_t size) {
        const uint8_t* source = static_cast<const uint8_t*>(data);
        size_t i = 0;
        for (; i + sizeof(uint64_t) <= size; i += sizeof(uint64_t)) {
            uint64_t word;
            std::memcpy(&word, source + i, sizeof(word));
            h0 = (h0 ^ word) * 1099511628211ULL;
            h1 = (h1 ^ word) * 0x87C37B91114253D5ULL + 0xD6E8FEB86659FD93ULL;
        }
        for (; i < size; ++i) {
            h0 = (h0 ^ source[i]) * 1099511628211ULL;
            h1 = (h1 ^ source[i]) * 0x87C37B91114253D5ULL + 0xD6E8FEB86659FD93ULL;
        }
    }
    void value(uint64_t input) { bytes(&input, sizeof(input)); }
};

struct QuantPush {
    uint32_t M, rows, rowBase, K, padK;
};
struct EpiloguePush {
    uint32_t M, rows, rowBase, N, K, padN, co4, activation;
};
struct GemvPush {
    uint32_t N, K, padN4, co4, activation;
};
static_assert(sizeof(QuantPush) == 20 && sizeof(EpiloguePush) == 32 && sizeof(GemvPush) == 20,
              "NX convolution shader ABI");

// Adaptive power-of-two chunk ladder (128/256/512) reduces per-dispatch overhead on longer prompts
// while keeping shared data-graph pipeline/session/scratch allocations bounded to at most 3 shapes.
constexpr uint32_t kNxMinChunkRows = 128;
constexpr uint32_t kNxMaxChunkRows = 512;
// Single-row decode runs on nx_conv1x1_gemv reading the shared NX [padK, padN] weight tensor.
constexpr uint64_t kNxMinRows = 2;
// Must match ROWS in nx_conv1x1_quant.comp.
constexpr uint32_t kNxQuantRowsPerGroup = 8;
// Must match local_size_x in nx_conv1x1_epilogue.comp.
constexpr uint32_t kNxEpilogueRowsPerGroup = 32;
// Must match N4_PER_GROUP (small N) and 4 * local_size_x (large N >= 4096) in nx_conv1x1_gemv.comp.
constexpr uint32_t kNxGemvSmallColsPerGroup = 16;
constexpr uint32_t kNxGemvLargeColsPerGroup = 64;
constexpr uint32_t kNxGemvLargeThresholdCo4 = 1024;
// Shapes narrower than ci=640 measure slower on the data-graph path than VulkanConv1x1General.
constexpr int kNxMinChannels = 640;
// Arm NX MATMUL exhibits a 35-40% slowdown when K or N has a non-64-aligned tail.
constexpr uint32_t kNxTileAlign = 64;
constexpr uint32_t kNxMaxK = 131071;

uint32_t chunkIndex(uint32_t bucket) {
    return bucket <= 128 ? 0 : (bucket <= 256 ? 1 : 2);
}

uint32_t align4(uint32_t value) {
    return (value + 3u) & ~3u;
}

uint32_t alignNxK(uint32_t ci) {
    const uint32_t aligned = (ci + kNxTileAlign - 1u) & ~(kNxTileAlign - 1u);
    return aligned <= kNxMaxK ? aligned : align4(ci);
}

uint32_t alignNxN(uint32_t co, uint64_t padK, uint64_t maxRange) {
    const uint64_t aligned = (uint64_t(co) + kNxTileAlign - 1u) & ~uint64_t(kNxTileAlign - 1u);
    if (aligned <= uint64_t(std::numeric_limits<int>::max()) && padK * aligned <= maxRange) {
        return static_cast<uint32_t>(aligned);
    }
    return align4(co);
}

bool nxDeviceSupported(VulkanBackend* backend) {
    if (!backend || !backend->useFP16()) {
        return false;
    }
    const auto& device = backend->getDevice();
    const auto& graph = device.getDataGraphInfo();
    const auto& limits = device.proty().limits;
    return graph.supported && graph.nxInt8Candidate && graph.getBufferMemoryRequirements2 != nullptr &&
           device.getInt8Support() && device.getFP16Support() && limits.maxComputeWorkGroupInvocations >= 256 &&
           limits.maxComputeWorkGroupSize[0] >= 32 && limits.maxComputeWorkGroupSize[1] >= 64 &&
           limits.maxComputeWorkGroupSize[2] >= 1 && limits.maxComputeSharedMemorySize >= 4096 &&
           limits.maxPushConstantsSize >= sizeof(EpiloguePush) && limits.maxPerStageDescriptorStorageBuffers >= 5 &&
           limits.maxDescriptorSetStorageBuffers >= 5;
}

bool quantSupported(const Convolution2DCommon* common, const ConvolutionCommon::Int8Common* quant, int ci, int co) {
    if (!common || !quant || ci <= 0 || ci > int(kNxMaxK) || co <= 0 || co > std::numeric_limits<int>::max() - 3 ||
        common->group() != 1 || common->kernelX() != 1 || common->kernelY() != 1 || common->strideX() != 1 ||
        common->strideY() != 1 || common->dilateX() != 1 || common->dilateY() != 1 || common->padX() != 0 ||
        common->padY() != 0 || common->hasOutputShape() || common->outputCount() != co ||
        (common->inputCount() != 0 && common->inputCount() != ci)) {
        return false;
    }
    if (common->padMode() != PadMode_CAFFE && common->padMode() != PadMode_SAME && common->padMode() != PadMode_VALID) {
        return false;
    }
    auto pads = common->pads();
    if (pads && pads->size() != 0 && pads->size() != 2 && pads->size() != 4) {
        return false;
    }
    if (pads) {
        for (uint32_t i = 0; i < pads->size(); ++i) {
            if (pads->Get(i) != 0) {
                return false;
            }
        }
    }
    auto outPads = common->outPads();
    if (outPads) {
        for (uint32_t i = 0; i < outPads->size(); ++i) {
            if (outPads->Get(i) != 0) {
                return false;
            }
        }
    }
    const uint64_t alphaCount = uint64_t(co) * (quant->asymmetric ? 2u : 1u);
    if (quant->originBits != 8 || quant->canUseInt4 || quant->canUseInt3 || quant->canUseInt2 ||
        (quant->quan && quant->quan->has_scaleInt()) || !quant->weight.get() ||
        uint64_t(quant->weight.size()) != uint64_t(ci) * uint64_t(co) || alphaCount != uint64_t(quant->alphaSize)) {
        return false;
    }
    return quant->alpha.get() ? uint64_t(quant->alpha.size()) >= alphaCount
                              : quant->alphaHalf.get() && uint64_t(quant->alphaHalf.size()) >= alphaCount;
}

bool compatibleTensors(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                       const Convolution2DCommon* common, int ci, int co) {
    if (inputs.size() != 1 || outputs.size() != 1 || !inputs[0] || !outputs[0] || !common) {
        return false;
    }
    for (auto tensor : {inputs[0], outputs[0]}) {
        const auto type = tensor->getType();
        const auto des = TensorUtils::getDescribe(tensor);
        if (tensor->dimensions() != 4 || type.code != halide_type_float || type.lanes != 1 ||
            (type.bits != 16 && type.bits != 32) || des->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
            des->channel_pack_num != 4 || des->memoryType != Tensor::InsideDescribe::MEMORY_BACKEND ||
            des->applyQuant || !tensor->deviceId()) {
            return false;
        }
    }
    auto input = inputs[0];
    auto output = outputs[0];
    if (input->batch() <= 0 || input->width() <= 0 || input->height() <= 0 || input->channel() != ci ||
        output->channel() != co || input->batch() != output->batch() || input->width() != output->width() ||
        input->height() != output->height()) {
        return false;
    }
    const auto pad = ConvolutionCommon::convolutionPadFull(input, output, common);
    return std::get<0>(pad) == 0 && std::get<1>(pad) == 0 && std::get<2>(pad) == 0 && std::get<3>(pad) == 0;
}

bool multiply(uint64_t a, uint64_t b, uint64_t& result) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    result = a * b;
    return true;
}

bool bufferFits(const VulkanBuffer* buffer, VkDeviceSize offset, VkDeviceSize bytes,
                const VkPhysicalDeviceLimits& limits) {
    const VkDeviceSize alignment = limits.minStorageBufferOffsetAlignment;
    return buffer && buffer->valid() && buffer->buffer() && bytes && bytes <= limits.maxStorageBufferRange &&
           offset <= buffer->size() && bytes <= buffer->size() - offset && (!alignment || offset % alignment == 0) &&
           offset % 8 == 0;
}

void memoryBarrier(VkCommandBuffer command, VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                   VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(command, srcStage, dstStage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

struct ComputePipeline {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    VkResult create(VkDevice device, VulkanShaderMap& shaders, const char* name, uint32_t bindings, uint32_t pushBytes,
                    VkPipelineCache cache, const VkSpecializationInfo* specInfo = nullptr) {
        const auto source = shaders.search(name);
        if (!source.first || source.second == 0 || source.second % sizeof(uint32_t) != 0) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        std::array<VkDescriptorSetLayoutBinding, 5> bindingInfo{};
        for (uint32_t i = 0; i < bindings; ++i) {
            bindingInfo[i].binding = i;
            bindingInfo[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindingInfo[i].descriptorCount = 1;
            bindingInfo[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo setInfo{};
        setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        setInfo.bindingCount = bindings;
        setInfo.pBindings = bindingInfo.data();
        auto result = vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &setLayout);
        if (result != VK_SUCCESS) {
            return result;
        }
        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &setLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &push;
        result = vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout);
        if (result != VK_SUCCESS) {
            return result;
        }
        std::vector<uint32_t> code(source.second / sizeof(uint32_t));
        ::memcpy(code.data(), source.first, source.second);
        VkShaderModuleCreateInfo moduleInfo{};
        moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        moduleInfo.codeSize = source.second;
        moduleInfo.pCode = code.data();
        VkShaderModule module = VK_NULL_HANDLE;
        result = vkCreateShaderModule(device, &moduleInfo, nullptr, &module);
        if (result != VK_SUCCESS) {
            return result;
        }
        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipelineInfo.stage.module = module;
        pipelineInfo.stage.pName = "main";
        pipelineInfo.stage.pSpecializationInfo = specInfo;
        pipelineInfo.layout = layout;
        result = vkCreateComputePipelines(device, cache, 1, &pipelineInfo, nullptr, &pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        return result;
    }

    void destroy(VkDevice device) {
        if (pipeline) {
            vkDestroyPipeline(device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        if (layout) {
            vkDestroyPipelineLayout(device, layout, nullptr);
            layout = VK_NULL_HANDLE;
        }
        if (setLayout) {
            vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
            setLayout = VK_NULL_HANDLE;
        }
    }

    void dispatch(VkCommandBuffer command, VkDescriptorSet set, const void* push, uint32_t pushBytes, uint32_t x,
                  uint32_t y) const {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes, push);
        vkCmdDispatch(command, x, y, 1);
    }
};

// Shared quant/epilogue/gemv compute pipelines per VkDevice across all NX convolutions and buckets.
struct SharedNxCompute {
    explicit SharedNxCompute(VkDevice dev) : device(dev) {}
    ~SharedNxCompute() {
        if (device != VK_NULL_HANDLE) {
            quant.destroy(device);
            epilogue.destroy(device);
            gemvSmall.destroy(device);
            gemvLarge.destroy(device);
        }
    }
    VkDevice device = VK_NULL_HANDLE;
    ComputePipeline quant;
    ComputePipeline epilogue;
    ComputePipeline gemvSmall;
    ComputePipeline gemvLarge;
};

std::mutex& sharedComputeMutex() {
    static std::mutex guard;
    return guard;
}

std::unordered_map<VkDevice, std::weak_ptr<SharedNxCompute>>& sharedComputeEntries() {
    static std::unordered_map<VkDevice, std::weak_ptr<SharedNxCompute>> entries;
    return entries;
}

std::shared_ptr<SharedNxCompute> acquireSharedCompute(VkDevice device, VkPipelineCache cache, VkResult& error) {
    std::lock_guard<std::mutex> guard(sharedComputeMutex());
    auto& entries = sharedComputeEntries();
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->second.expired()) {
            it = entries.erase(it);
        } else {
            ++it;
        }
    }
    auto found = entries.find(device);
    if (found != entries.end()) {
        if (auto existing = found->second.lock()) {
            error = VK_SUCCESS;
            return existing;
        }
    }
    auto created = std::make_shared<SharedNxCompute>(device);
    VulkanShaderMap shaders;
    error = created->quant.create(device, shaders, "glsl_nx_conv1x1_quant_FP16_comp", 4, sizeof(QuantPush), cache);
    if (error == VK_SUCCESS) {
        error = created->epilogue.create(device, shaders, "glsl_nx_conv1x1_epilogue_FP16_comp", 5, sizeof(EpiloguePush),
                                         cache);
    }
    if (error == VK_SUCCESS) {
        const VkSpecializationMapEntry entries[2] = {
            {0u, 0u, sizeof(uint32_t)},
            {1u, sizeof(uint32_t), sizeof(uint32_t)},
        };
        const uint32_t smallData[2] = {16u, 0u};
        const VkSpecializationInfo smallSpec{2u, entries, sizeof(smallData), smallData};
        error = created->gemvSmall.create(device, shaders, "glsl_nx_conv1x1_gemv_FP16_comp", 4, sizeof(GemvPush), cache,
                                          &smallSpec);
        if (error == VK_SUCCESS) {
            const uint32_t largeData[2] = {1u, 1u};
            const VkSpecializationInfo largeSpec{2u, entries, sizeof(largeData), largeData};
            error = created->gemvLarge.create(device, shaders, "glsl_nx_conv1x1_gemv_FP16_comp", 4, sizeof(GemvPush),
                                              cache, &largeSpec);
        }
    }
    if (error != VK_SUCCESS) {
        return nullptr;
    }
    entries[device] = created;
    return created;
}

// Shared per-(VulkanBackend, bucket) activation-quantization scratch buffers (Params and SumAq).
struct SharedAuxScratch {
    std::shared_ptr<VulkanBuffer> params;
    std::shared_ptr<VulkanBuffer> sum;
};

struct AuxScratchKey {
    const void* backend;
    uint32_t bucket;
    bool operator==(const AuxScratchKey& other) const { return backend == other.backend && bucket == other.bucket; }
};

struct AuxScratchKeyHash {
    size_t operator()(const AuxScratchKey& key) const {
        return std::hash<const void*>()(key.backend) ^ (static_cast<size_t>(key.bucket) * 2654435761u);
    }
};

std::mutex& sharedAuxMutex() {
    static std::mutex guard;
    return guard;
}

std::unordered_map<AuxScratchKey, std::weak_ptr<SharedAuxScratch>, AuxScratchKeyHash>& sharedAuxEntries() {
    static std::unordered_map<AuxScratchKey, std::weak_ptr<SharedAuxScratch>, AuxScratchKeyHash> entries;
    return entries;
}

std::shared_ptr<SharedAuxScratch> acquireSharedAux(VulkanBackend* backend, uint32_t bucket) {
    const AuxScratchKey key{static_cast<const void*>(backend), bucket};
    std::lock_guard<std::mutex> guard(sharedAuxMutex());
    auto& entries = sharedAuxEntries();
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->second.expired()) {
            it = entries.erase(it);
        } else {
            ++it;
        }
    }
    auto found = entries.find(key);
    if (found != entries.end()) {
        if (auto existing = found->second.lock()) {
            return existing;
        }
    }
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    auto created = std::make_shared<SharedAuxScratch>();
    created->params = std::make_shared<VulkanBuffer>(backend->getMemoryPool(), false,
                                                     size_t(VkDeviceSize(bucket) * 2u * sizeof(float)), nullptr, usage,
                                                     VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    created->sum =
        std::make_shared<VulkanBuffer>(backend->getMemoryPool(), false, size_t(VkDeviceSize(bucket) * sizeof(int32_t)),
                                       nullptr, usage, VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!created->params->valid() || !created->sum->valid()) {
        return nullptr;
    }
    entries[key] = created;
    return created;
}

void writeStorageDescriptor(VkDevice device, VkDescriptorSet set, uint32_t binding, VkBuffer buffer, VkDeviceSize bytes,
                            VkDeviceSize offset = 0) {
    VkDescriptorBufferInfo info{buffer, offset, bytes};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}

struct BoundBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize bytes = 0;
    bool matches(VkBuffer b, VkDeviceSize off, VkDeviceSize sz) const {
        return buffer == b && offset == off && bytes == sz;
    }
    void set(VkBuffer b, VkDeviceSize off, VkDeviceSize sz) {
        buffer = b;
        offset = off;
        bytes = sz;
    }
};

} // namespace

struct VulkanConv1x1NX::Weights {
    std::vector<float> metadata;
    uint64_t hash0 = 0;
    uint64_t hash1 = 0;
    bool asymmetric = false;
};

struct VulkanConv1x1NX::Source {
    std::vector<uint8_t> commonData;
    std::vector<float> bias;
    int ci = 0;
    int co = 0;
    bool eligible = false;
    mutable std::mutex weightsMutex;
    mutable std::shared_ptr<const Weights> cachedWeights;

    const Convolution2DCommon* common() const {
        return commonData.empty() ? nullptr : flatbuffers::GetRoot<Convolution2DCommon>(commonData.data());
    }
};

struct VulkanConv1x1NX::GemvState {
    explicit GemvState(VulkanBackend* backend) : device(backend->getDevice().get()) {}
    ~GemvState() {
        if (pool) {
            vkDestroyDescriptorPool(device, pool, nullptr);
        }
        compute.reset();
    }
    VkDevice device;
    std::shared_ptr<SharedNxCompute> compute;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    BoundBuffer boundInput;
    BoundBuffer boundOutput;
    bool ready = false;
};

struct VulkanConv1x1NX::State {
    explicit State(VulkanBackend* backend) : device(backend->getDevice().get()), graph(new VulkanNXMatMul(backend)) {
        auto factory = backend->getPipelineFactory();
        if (factory && factory->pipelineCache()) {
            graph->setPipelineCache(factory->pipelineCache()->get());
        }
    }
    ~State() {
        // Destroy the data-graph handles (and wait for recorded work) before releasing shared scratch/pipelines.
        graph.reset();
        if (pool) {
            vkDestroyDescriptorPool(device, pool, nullptr);
        }
        compute.reset();
        aux.reset();
    }
    VkDevice device;
    std::shared_ptr<SharedAuxScratch> aux;
    std::shared_ptr<SharedNxCompute> compute;
    std::unique_ptr<VulkanNXMatMul> graph;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet quantSet = VK_NULL_HANDLE;
    VkDescriptorSet epilogueSet = VK_NULL_HANDLE;
    BoundBuffer boundInput;
    BoundBuffer boundOutput;
    uint32_t rows = 0;
    uint32_t padK = 0;
    uint32_t padN = 0;
    bool ready = false;
};

bool VulkanConv1x1NX::supported(VulkanBackend* backend, const Convolution2DCommon* common,
                                const ConvolutionCommon::Int8Common* quantCommon, int ci, int co) {
    if (!nxDeviceSupported(backend) || !quantSupported(common, quantCommon, ci, co)) {
        return false;
    }
    if (ci < kNxMinChannels) {
        return false;
    }
    const uint64_t range = backend->getDevice().proty().limits.maxStorageBufferRange;
    const uint64_t padK = alignNxK(uint32_t(ci));
    const uint64_t padN = alignNxN(uint32_t(co), padK, range);
    const uint64_t outPadN = align4(uint32_t(co));
    return padK * padN <= range && outPadN * 4u * sizeof(float) <= range;
}

VulkanConv1x1NX::VulkanConv1x1NX(VulkanBackend* backend, const Convolution2DCommon* common, const float* bias, int ci,
                                 int co, std::shared_ptr<ConvolutionCommon::Int8Common> quantCommon)
    : VulkanBasicExecution(backend), mBackend(backend), mQuantCommon(std::move(quantCommon)) {
    auto source = std::make_shared<Source>();
    source->ci = ci;
    source->co = co;
    source->eligible = quantSupported(common, mQuantCommon.get(), ci, co);
    if (common) {
        Convolution2DCommonT copy;
        common->UnPackTo(&copy);
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Convolution2DCommon::Pack(builder, &copy));
        source->commonData.assign(builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize());
    }
    if (co > 0) {
        source->bias.resize(co, 0.0f);
        if (bias) {
            ::memcpy(source->bias.data(), bias, size_t(co) * sizeof(float));
        }
    }
    mSource = std::move(source);
    if (mSource->eligible && nxDeviceSupported(mBackend)) {
        prepareResidentResources();
    }
}

VulkanConv1x1NX::VulkanConv1x1NX(VulkanBackend* backend, std::shared_ptr<const Source> source,
                                 std::shared_ptr<ConvolutionCommon::Int8Common> quantCommon)
    : VulkanBasicExecution(backend),
      mBackend(backend),
      mSource(std::move(source)),
      mQuantCommon(std::move(quantCommon)) {}

VulkanConv1x1NX::~VulkanConv1x1NX() {
    mBackend->finish();
    mGemvState.reset();
    mState.reset();
    for (auto& state : mCachedStates) {
        state.reset();
    }
    mMetadataBuffer.reset();
    mResidentWeight.reset();
    mFallback.reset();
}

bool VulkanConv1x1NX::onClone(Backend* backend, const Op* op, VulkanBasicExecution** dst) {
    if (!mSource || !mSource->eligible) {
        return false;
    }
    if (!dst) {
        return true;
    }
    if (!backend || backend->type() != MNN_FORWARD_VULKAN) {
        return false;
    }
    auto vkBackend = static_cast<VulkanBackend*>(backend);
    if (!nxDeviceSupported(vkBackend)) {
        return false;
    }
    const bool sameDevice = vkBackend->getDevice().get() == mBackend->getDevice().get();
    auto quantCommon = mQuantCommon;
    if (!sameDevice && !quantCommon) {
        quantCommon = reconstructQuantCommon();
    }
    if (!quantCommon && (!sameDevice || !mResidentWeight || !mMetadataBuffer)) {
        return false;
    }
    auto clone = new VulkanConv1x1NX(vkBackend, mSource, quantCommon);
    if (mWeights) {
        clone->mWeights = mWeights;
    } else {
        std::lock_guard<std::mutex> guard(mSource->weightsMutex);
        clone->mWeights = mSource->cachedWeights;
    }
    if (sameDevice && mResidentWeight && mMetadataBuffer) {
        clone->mResidentWeight = mResidentWeight;
        clone->mMetadataBuffer = mMetadataBuffer;
        clone->mResidentPadK = mResidentPadK;
        clone->mResidentPadN = mResidentPadN;
    } else if (!clone->prepareResidentResources()) {
        delete clone;
        return false;
    }
    if (mFallback && mFallback->initialized() && sameDevice && op && op->main_type() == OpParameter_Convolution2D) {
        VulkanBasicExecution* fallbackClone = nullptr;
        if (mFallback->onClone(vkBackend, op, &fallbackClone) && fallbackClone) {
            clone->mFallback.reset(static_cast<VulkanConv1x1General*>(fallbackClone));
        }
    }
    *dst = clone;
    return true;
}

bool VulkanConv1x1NX::prepareResidentResources() {
    if (mResidentWeight && mMetadataBuffer) {
        return true;
    }
    const uint64_t range = mBackend->getDevice().proty().limits.maxStorageBufferRange;
    const uint32_t padK = alignNxK(uint32_t(mSource->ci));
    const uint32_t padN = alignNxN(uint32_t(mSource->co), padK, range);
    const uint32_t outPadN = align4(uint32_t(mSource->co));
    if (!prepareWeights(padK, padN, outPadN)) {
        return false;
    }
    auto resident = adoptSharedWeights(padK, padN);
    if (!resident || !prepareMetadataBuffer(outPadN)) {
        return false;
    }
    mResidentWeight = std::move(resident);
    mResidentPadK = padK;
    mResidentPadN = padN;
    // Prefill (NX data graph) and decode (nx_conv1x1_gemv) share this single resident GPU weight
    // tensor and metadata buffer, so the host INT8 weight copy can be released immediately.
    mQuantCommon.reset();
    return true;
}

bool VulkanConv1x1NX::prepareWeights(uint32_t padK, uint32_t padN, uint32_t outPadN) {
    if (mWeights) {
        return true;
    }
    {
        std::lock_guard<std::mutex> guard(mSource->weightsMutex);
        if (mSource->cachedWeights) {
            mWeights = mSource->cachedWeights;
            return true;
        }
    }
    if (!mQuantCommon || !mQuantCommon->weight.get()) {
        mLastError = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    const float* alpha = mQuantCommon->getAlphaFloat();
    if (!alpha) {
        mLastError = VK_ERROR_OUT_OF_HOST_MEMORY;
        return false;
    }
    auto weights = std::make_shared<Weights>();
    weights->metadata.resize(size_t(outPadN) * 4u, 0.0f);
    const int ci = mSource->ci;
    const int co = mSource->co;
    const auto raw = mQuantCommon->weight.get();
    ContentHash hash;
    hash.value(uint64_t(padK));
    hash.value(uint64_t(padN));
    hash.value(uint64_t(ci));
    hash.value(uint64_t(co));
    hash.value(mQuantCommon->asymmetric ? 1ULL : 0ULL);
    for (int n = 0; n < co; ++n) {
        const int8_t* row = raw + size_t(n) * ci;
        hash.bytes(row, size_t(ci));
        int32_t sum = 0;
        for (int k = 0; k < ci; ++k) {
            sum += row[k];
        }
        const float scale = alpha[mQuantCommon->asymmetric ? size_t(n) * 2u + 1u : size_t(n)];
        const float offset = mQuantCommon->asymmetric ? alpha[size_t(n) * 2u] : 0.0f;
        hash.bytes(&scale, sizeof(scale));
        hash.bytes(&offset, sizeof(offset));
        hash.bytes(mSource->bias.data() + n, sizeof(float));
        float* meta = weights->metadata.data() + size_t(n) * 4u;
        meta[0] = scale;
        meta[1] = offset;
        meta[2] = mSource->bias[n];
        meta[3] = static_cast<float>(sum);
        if (!std::isfinite(meta[0]) || !std::isfinite(meta[1]) || !std::isfinite(meta[2])) {
            mLastError = VK_ERROR_FEATURE_NOT_PRESENT;
            return false;
        }
    }
    weights->hash0 = hash.h0;
    weights->hash1 = hash.h1;
    weights->asymmetric = mQuantCommon->asymmetric;
    {
        std::lock_guard<std::mutex> guard(mSource->weightsMutex);
        if (!mSource->cachedWeights) {
            mSource->cachedWeights = weights;
        }
        mWeights = mSource->cachedWeights;
    }
    return true;
}

bool VulkanConv1x1NX::prepareMetadataBuffer(uint32_t outPadN) {
    const size_t bytes = size_t(outPadN) * 4u * sizeof(float);
    if (mMetadataBuffer && mMetadataBuffer->valid() && mMetadataBuffer->size() >= bytes) {
        return true;
    }
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    // Prefer host-visible coherent UMA memory so metadata uploads avoid a staging copy and queue wait.
    auto direct = std::make_shared<VulkanBuffer>(
        mBackend->getMemoryPool(), false, bytes, nullptr, usage, VK_SHARING_MODE_EXCLUSIVE,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (direct->valid()) {
        if (void* mapped = direct->map()) {
            std::memcpy(mapped, mWeights->metadata.data(), bytes);
            direct->unmap();
            mMetadataBuffer = std::move(direct);
            return true;
        }
    }
    auto deviceBuf = std::make_shared<VulkanBuffer>(mBackend->getMemoryPool(), false, bytes, nullptr, usage,
                                                    VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!deviceBuf->valid()) {
        mLastError = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        return false;
    }
    auto staging = mBackend->createHostBuffer(bytes);
    void* mapped = staging && staging->valid() ? staging->map() : nullptr;
    if (!mapped) {
        mLastError = VK_ERROR_OUT_OF_HOST_MEMORY;
        return false;
    }
    std::memcpy(mapped, mWeights->metadata.data(), bytes);
    staging->unmap();
    mBackend->copyGPUToGPUBuffer(staging->buffer(), deviceBuf->buffer(), bytes, 0, 0);
    mLastError = vkQueueWaitIdle(mBackend->getDevice().acquireDefaultDevQueue());
    if (mLastError != VK_SUCCESS) {
        return false;
    }
    mMetadataBuffer = std::move(deviceBuf);
    return true;
}

void VulkanConv1x1NX::transposeWeights(int8_t* output, uint32_t padK, uint32_t padN) const {
    const int ci = mSource->ci;
    const int co = mSource->co;
    const auto raw = mQuantCommon->weight.get();
    for (uint32_t k = uint32_t(ci); k < padK; ++k) {
        std::memset(output + size_t(k) * padN, 0, padN);
    }
    for (uint32_t k = 0; k < uint32_t(ci) && co < int(padN); ++k) {
        std::memset(output + size_t(k) * padN + co, 0, padN - uint32_t(co));
    }
    constexpr int kBlock = 64;
    for (int n0 = 0; n0 < co; n0 += kBlock) {
        const int nEnd = std::min(n0 + kBlock, co);
        for (int k0 = 0; k0 < ci; k0 += kBlock) {
            const int kEnd = std::min(k0 + kBlock, ci);
            for (int k = k0; k < kEnd; ++k) {
                int8_t* target = output + size_t(k) * padN + n0;
                for (int n = n0; n < nEnd; ++n) {
                    target[n - n0] = raw[size_t(n) * ci + k];
                }
            }
        }
    }
}

std::shared_ptr<VulkanNXWeightTensor> VulkanConv1x1NX::adoptSharedWeights(uint32_t padK, uint32_t padN) {
    if (!mWeights || mWeights->metadata.empty()) {
        return nullptr;
    }
    auto runtime = static_cast<const VulkanRuntime*>(mBackend->getRuntime());
    if (!runtime) {
        return nullptr;
    }
    char key[80];
    std::snprintf(key, sizeof(key), "nxw1-%016llx-%016llx-%u-%u", static_cast<unsigned long long>(mWeights->hash0),
                  static_cast<unsigned long long>(mWeights->hash1), padK, padN);
    if (auto found = runtime->findResident(key)) {
        return std::static_pointer_cast<VulkanNXWeightTensor>(found);
    }
    const auto transposeStart = Clock::now();
    const size_t bytes = size_t(padK) * padN;
    const auto& device = mBackend->getDevice();
    auto& pool = const_cast<VulkanMemoryPool&>(mBackend->getMemoryPool());
    auto backend = mBackend;
    auto source = this;
    double transposeMs = 0.0;
    bool created = false;
    auto value = runtime->acquireResident(key, [&]() -> std::shared_ptr<void> {
        created = true;
        auto resident = std::shared_ptr<VulkanNXWeightTensor>(new VulkanNXWeightTensor(device, pool));
        if (!resident->create(int(padK), int(padN))) {
            return nullptr;
        }
        std::vector<int8_t> transposed(bytes);
        source->transposeWeights(transposed.data(), padK, padN);
        transposeMs = elapsedMs(transposeStart);
        if (!resident->upload(transposed.data(), bytes, backend)) {
            return nullptr;
        }
        return resident;
    });
    if (!value) {
        MNN_NX_LOG("NX_WEIGHT status=resident_unavailable padK=%u padN=%u fallback=per_shape_upload\n", padK, padN);
        return nullptr;
    }
    auto residentTensor = std::static_pointer_cast<VulkanNXWeightTensor>(value);
    (void)residentTensor;
    (void)created;
    (void)transposeMs;
    MNN_NX_LOG("NX_WEIGHT status=%s padK=%u padN=%u bytes=%zu host_mapped=%d transpose_ms=%.3f create_upload_ms=%.3f\n",
               created ? "resident_created" : "resident_reused", padK, padN, bytes, int(residentTensor->mapped()),
               transposeMs, elapsedMs(transposeStart) - transposeMs);
    return std::static_pointer_cast<VulkanNXWeightTensor>(value);
}

VulkanConv1x1NX::State* VulkanConv1x1NX::findPreparedState(uint32_t bucket, uint32_t padK, uint32_t padN) {
    if (mState && mState->ready && mState->rows == bucket && mState->padK == padK && mState->padN == padN) {
        return mState.get();
    }
    auto& cached = mCachedStates[chunkIndex(bucket)];
    if (!cached || !cached->ready || cached->rows != bucket || cached->padK != padK || cached->padN != padN) {
        return nullptr;
    }
    auto selected = std::move(cached);
    if (mState && mState->ready) {
        mCachedStates[chunkIndex(mState->rows)] = std::move(mState);
    }
    mState = std::move(selected);
    return mState.get();
}

bool VulkanConv1x1NX::prepare(uint32_t bucket, uint32_t padK, uint32_t padN, uint32_t outPadN, double& weightMs,
                              double& computeSetupMs) {
    const auto weightStart = Clock::now();
    if (!prepareResidentResources() || mResidentPadK != padK || mResidentPadN != padN) {
        weightMs = elapsedMs(weightStart);
        return false;
    }
    weightMs = elapsedMs(weightStart);
    MNN_NX_LOG("NX_WEIGHT_PHASE padK=%u padN=%u total_ms=%.3f resident=1\n", padK, padN, weightMs);

    std::unique_ptr<State> nextState(new State(mBackend));
    auto& state = *nextState;
    state.rows = bucket;
    state.padK = padK;
    state.padN = padN;
    if (!state.graph->prepareInt8(static_cast<int>(bucket), static_cast<int>(padK), static_cast<int>(padN),
                                  *mResidentWeight)) {
        mLastError = state.graph->lastError();
        if (mLastError == VK_SUCCESS) {
            mLastError = VK_ERROR_FEATURE_NOT_PRESENT;
        }
        return false;
    }
    const VkDeviceSize inputABytes = VkDeviceSize(bucket) * padK;
    const VkDeviceSize weightBytes = VkDeviceSize(padK) * padN;
    const VkDeviceSize outputCBytes = VkDeviceSize(bucket) * padN * sizeof(int32_t);
    if (!state.graph->inputABuffer() || state.graph->inputABytes() < inputABytes ||
        mResidentWeight->bytes() < weightBytes || !state.graph->outputCBuffer() ||
        state.graph->outputCBytes() < outputCBytes) {
        mLastError = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    auto start = Clock::now();
    state.aux = acquireSharedAux(mBackend, bucket);
    if (!state.aux) {
        mLastError = vkQueueWaitIdle(mBackend->getDevice().acquireDefaultDevQueue());
        if (mLastError == VK_SUCCESS) {
            mLastError = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        computeSetupMs = elapsedMs(start);
        return false;
    }
    auto factory = mBackend->getPipelineFactory();
    const VkPipelineCache pipelineCache =
        (factory && factory->pipelineCache()) ? factory->pipelineCache()->get() : VK_NULL_HANDLE;
    state.compute = acquireSharedCompute(state.device, pipelineCache, mLastError);
    if (!state.compute || mLastError != VK_SUCCESS) {
        computeSetupMs = elapsedMs(start);
        return false;
    }
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 2;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    mLastError = vkCreateDescriptorPool(state.device, &poolInfo, nullptr, &state.pool);
    if (mLastError == VK_SUCCESS) {
        VkDescriptorSetLayout layouts[2] = {state.compute->quant.setLayout, state.compute->epilogue.setLayout};
        VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkDescriptorSetAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocate.descriptorPool = state.pool;
        allocate.descriptorSetCount = 2;
        allocate.pSetLayouts = layouts;
        mLastError = vkAllocateDescriptorSets(state.device, &allocate, sets);
        if (mLastError == VK_SUCCESS) {
            state.quantSet = sets[0];
            state.epilogueSet = sets[1];
            // Write all invariant internal bindings once; only input (quant:0) and output (epilogue:4) vary per encode.
            const VkDeviceSize paramsBytes = VkDeviceSize(bucket) * 2u * sizeof(float);
            const VkDeviceSize sumBytes = VkDeviceSize(bucket) * sizeof(int32_t);
            const VkDeviceSize metaBytes = VkDeviceSize(outPadN) * 4u * sizeof(float);
            VkDescriptorBufferInfo infos[7] = {
                {state.graph->inputABuffer(), 0, inputABytes}, {state.aux->params->buffer(), 0, paramsBytes},
                {state.aux->sum->buffer(), 0, sumBytes},       {state.graph->outputCBuffer(), 0, outputCBytes},
                {state.aux->params->buffer(), 0, paramsBytes}, {state.aux->sum->buffer(), 0, sumBytes},
                {mMetadataBuffer->buffer(), 0, metaBytes},
            };
            const VkDescriptorSet dstSets[7] = {state.quantSet,    state.quantSet,    state.quantSet,
                                                state.epilogueSet, state.epilogueSet, state.epilogueSet,
                                                state.epilogueSet};
            const uint32_t dstBindings[7] = {1u, 2u, 3u, 0u, 1u, 2u, 3u};
            std::array<VkWriteDescriptorSet, 7> writes{};
            for (uint32_t i = 0; i < 7; ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = dstSets[i];
                writes[i].dstBinding = dstBindings[i];
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &infos[i];
            }
            vkUpdateDescriptorSets(state.device, 7, writes.data(), 0, nullptr);
        }
    }
    computeSetupMs = elapsedMs(start);
    if (mLastError != VK_SUCCESS) {
        return false;
    }
    state.ready = true;
    if (mState && mState->ready) {
        mCachedStates[chunkIndex(mState->rows)] = std::move(mState);
    }
    mCachedStates[chunkIndex(bucket)].reset();
    mState = std::move(nextState);
    return true;
}

ErrorCode VulkanConv1x1NX::fallback(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    const VulkanCommandPool::Buffer* command, const char* reason) {
    if (mState) {
        mBackend->finish();
        mState.reset();
    }
    for (auto& state : mCachedStates) {
        if (state) {
            mBackend->finish();
            state.reset();
        }
    }
    if (mLastError == VK_ERROR_DEVICE_LOST) {
        MNN_ERROR("NX_CONV_ROUTE route=error reason=device_lost phase=%s vk_result=%d\n", reason, mLastError);
        return NO_EXECUTION;
    }
    if (mLastError == VK_ERROR_OUT_OF_HOST_MEMORY || mLastError == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
        MNN_ERROR("NX_CONV_ROUTE route=error reason=out_of_memory phase=%s vk_result=%d\n", reason, mLastError);
        return OUT_OF_MEMORY;
    }
    return runGeneral(inputs, outputs, command, reason);
}

std::shared_ptr<ConvolutionCommon::Int8Common> VulkanConv1x1NX::reconstructQuantCommon() {
    if (mQuantCommon && mQuantCommon->weight.get()) {
        return mQuantCommon;
    }
    if (!mSource || !mWeights || !mResidentWeight || mResidentWeight->buffer() == VK_NULL_HANDLE ||
        mResidentPadK < uint32_t(mSource->ci) || mResidentPadN < uint32_t(mSource->co)) {
        return nullptr;
    }
    const int ci = mSource->ci;
    const int co = mSource->co;
    const size_t residentBytes = size_t(mResidentPadK) * size_t(mResidentPadN);
    if (mResidentWeight->bytes() < residentBytes || mWeights->metadata.size() < size_t(co) * 4u) {
        return nullptr;
    }
    const int8_t* transposed = static_cast<const int8_t*>(mResidentWeight->mappedData());
    std::shared_ptr<VulkanBuffer> staging;
    if (!transposed) {
        staging = mBackend->createHostBuffer(residentBytes);
        if (!staging || !staging->valid()) {
            return nullptr;
        }
        mBackend->copyGPUToGPUBuffer(mResidentWeight->buffer(), staging->buffer(), residentBytes, 0, 0);
        if (vkQueueWaitIdle(mBackend->getDevice().acquireDefaultDevQueue()) != VK_SUCCESS) {
            return nullptr;
        }
        transposed = static_cast<const int8_t*>(staging->map());
        if (!transposed) {
            return nullptr;
        }
    }
    auto quant = std::make_shared<ConvolutionCommon::Int8Common>();
    quant->asymmetric = mWeights->asymmetric;
    quant->originBits = 8;
    quant->weight.reset(ci * co);
    if (!quant->weight.get()) {
        if (staging) {
            staging->unmap();
        }
        return nullptr;
    }
    int8_t* dst = quant->weight.get();
    for (int k = 0; k < ci; ++k) {
        const int8_t* srcRow = transposed + size_t(k) * size_t(mResidentPadN);
        for (int n = 0; n < co; ++n) {
            dst[size_t(n) * size_t(ci) + size_t(k)] = srcRow[n];
        }
    }
    if (staging) {
        staging->unmap();
    }
    const int alphaCount = co * (quant->asymmetric ? 2 : 1);
    quant->alphaSize = alphaCount;
    quant->alpha.reset(alphaCount);
    if (!quant->alpha.get()) {
        return nullptr;
    }
    float* alpha = quant->alpha.get();
    for (int n = 0; n < co; ++n) {
        const float* meta = mWeights->metadata.data() + size_t(n) * 4u;
        if (quant->asymmetric) {
            alpha[size_t(n) * 2u] = meta[1];
            alpha[size_t(n) * 2u + 1u] = meta[0];
        } else {
            alpha[n] = meta[0];
        }
    }
    return quant;
}

ErrorCode VulkanConv1x1NX::runGeneral(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                      const VulkanCommandPool::Buffer* command, const char* reason) {
    (void)reason;
    if (!mSource->eligible || !compatibleTensors(inputs, outputs, mSource->common(), mSource->ci, mSource->co) ||
        (mSource->ci & 3) != 0) {
        MNN_NX_LOG("NX_CONV_ROUTE route=skipped reason=%s general_compatible=0 vk_result=%d\n", reason, mLastError);
        return NOT_SUPPORT;
    }
    uint64_t spatial = 0;
    uint64_t rows = 0;
    const auto& limits = mBackend->getDevice().proty().limits;
    const uint64_t padN = (uint64_t(mSource->co) + 31u) & ~uint64_t(31u);
    const uint64_t fpBytes = mBackend->useFP16() ? 2u : 4u;
    bool bounded =
        multiply(inputs[0]->width(), inputs[0]->height(), spatial) && multiply(spatial, inputs[0]->batch(), rows) &&
        rows <= uint64_t(std::numeric_limits<int>::max() - 63) && padN <= uint64_t(std::numeric_limits<int>::max() - 3);
    if (bounded) {
        for (auto tensor : {inputs[0], outputs[0]}) {
            const uint64_t channels = (uint64_t(tensor->channel()) + 3u) & ~uint64_t(3u);
            const uint64_t elements = rows * channels;
            const auto buffer = mBackend->getTensorBuffer(tensor);
            bounded = bounded && elements <= uint64_t(std::numeric_limits<int>::max()) / tensor->getType().bytes() &&
                      bufferFits(buffer.first, buffer.second, elements * fpBytes, limits);
        }
        const uint64_t padM = (rows + 63u) & ~uint64_t(63u);
        bounded = bounded && padN * mSource->ci <= limits.maxStorageBufferRange &&
                  padN * 2u * fpBytes <= limits.maxStorageBufferRange;
        if (rows == 1) {
            bounded = bounded && ((uint64_t(mSource->co) + 3u) & ~uint64_t(3u)) <= limits.maxComputeWorkGroupCount[0];
        } else {
            const uint64_t maxElements =
                std::min<uint64_t>(std::numeric_limits<int>::max(), limits.maxStorageBufferRange) / 4u;
            bounded = bounded && padM * mSource->ci <= maxElements && padN * mSource->ci <= maxElements &&
                      padM / 64u <= limits.maxComputeWorkGroupCount[1] &&
                      padN / 32u <= limits.maxComputeWorkGroupCount[0] &&
                      uint64_t(mSource->ci) / 4u <= limits.maxComputeWorkGroupCount[0];
        }
    }
    if (!bounded) {
        MNN_NX_LOG("NX_CONV_ROUTE route=skipped reason=%s general_buffer_or_dispatch_bounds=0 vk_result=%d\n", reason,
                   mLastError);
        return NOT_SUPPORT;
    }
    if (!mFallback) {
        auto quantCommon = reconstructQuantCommon();
        if (!quantCommon || !quantCommon->weight.get()) {
            MNN_NX_LOG("NX_CONV_ROUTE route=skipped reason=%s host_weights_unavailable=1\n", reason);
            return NOT_SUPPORT;
        }
        if (!quantCommon->getAlphaFloat()) {
            return OUT_OF_MEMORY;
        }
        mFallback.reset(new VulkanConv1x1General(mBackend, mSource->common(), mSource->bias.data(), mSource->ci,
                                                 mSource->co, quantCommon));
        const auto result = vkQueueWaitIdle(mBackend->getDevice().acquireDefaultDevQueue());
        if (result != VK_SUCCESS) {
            mLastError = result;
            MNN_ERROR("NX_CONV_ROUTE route=error reason=general_prepare vk_result=%d\n", result);
            return result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY ? OUT_OF_MEMORY
                                                                                                    : NO_EXECUTION;
        }
    }
    if (!mFallback->initialized()) {
        mFallback.reset();
        MNN_ERROR("NX_CONV_ROUTE route=error reason=general_init_failed\n");
        return NO_EXECUTION;
    }
    MNN_NX_LOG("NX_CONV_ROUTE route=General reason=%s vk_result=%d\n", reason, mLastError);
    return mFallback->onEncode(inputs, outputs, command);
}

ErrorCode VulkanConv1x1NX::runGemv(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                   const VulkanCommandPool::Buffer* command, uint32_t padK, uint32_t padN,
                                   uint32_t outPadN, uint32_t inPadK) {
    if (!prepareResidentResources() || mResidentPadK != padK || mResidentPadN != padN ||
        mResidentWeight->buffer() == VK_NULL_HANDLE) {
        return NOT_SUPPORT;
    }
    const auto& limits = mBackend->getDevice().proty().limits;
    const uint32_t outCo4 = outPadN / 4u;
    const bool largeN = outCo4 >= kNxGemvLargeThresholdCo4;
    const uint32_t colsPerGroup = largeN ? kNxGemvLargeColsPerGroup : kNxGemvSmallColsPerGroup;
    const uint32_t groupX = (outCo4 + colsPerGroup - 1u) / colsPerGroup;
    const uint64_t inBytes = uint64_t(inPadK) * 2u;
    const uint64_t outBytes = uint64_t(outPadN) * 2u;
    const uint64_t metaBytes = uint64_t(outPadN) * 4u * sizeof(float);
    const uint64_t weightBytes = uint64_t(padK) * padN;
    if (!groupX || groupX > limits.maxComputeWorkGroupCount[0] || weightBytes > limits.maxStorageBufferRange ||
        metaBytes > limits.maxStorageBufferRange || mResidentWeight->bytes() < weightBytes ||
        mMetadataBuffer->size() < metaBytes) {
        return NOT_SUPPORT;
    }
    const auto input = mBackend->getTensorBuffer(inputs[0]);
    const auto output = mBackend->getTensorBuffer(outputs[0]);
    if (!bufferFits(input.first, input.second, inBytes, limits) ||
        !bufferFits(output.first, output.second, outBytes, limits) || mBackend->getTensorSize(inputs[0]) < inBytes ||
        mBackend->getTensorSize(outputs[0]) < outBytes) {
        return NOT_SUPPORT;
    }

    const bool reused = mGemvState && mGemvState->ready;
    const bool inputChanged = !reused || !mGemvState->boundInput.matches(input.first->buffer(), input.second, inBytes);
    const bool outputChanged =
        !reused || !mGemvState->boundOutput.matches(output.first->buffer(), output.second, outBytes);
    if (!reused || inputChanged || outputChanged) {
        mBackend->finish();
    }
    if (!reused) {
        mGemvState.reset(new GemvState(mBackend));
        auto& gs = *mGemvState;
        auto factory = mBackend->getPipelineFactory();
        const VkPipelineCache pipelineCache =
            (factory && factory->pipelineCache()) ? factory->pipelineCache()->get() : VK_NULL_HANDLE;
        gs.compute = acquireSharedCompute(gs.device, pipelineCache, mLastError);
        if (!gs.compute || mLastError != VK_SUCCESS) {
            mGemvState.reset();
            return NOT_SUPPORT;
        }
        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        mLastError = vkCreateDescriptorPool(gs.device, &poolInfo, nullptr, &gs.pool);
        if (mLastError == VK_SUCCESS) {
            VkDescriptorSetAllocateInfo allocate{};
            allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            allocate.descriptorPool = gs.pool;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &(largeN ? gs.compute->gemvLarge : gs.compute->gemvSmall).setLayout;
            mLastError = vkAllocateDescriptorSets(gs.device, &allocate, &gs.set);
        }
        if (mLastError != VK_SUCCESS) {
            mGemvState.reset();
            return NOT_SUPPORT;
        }
        writeStorageDescriptor(gs.device, gs.set, 1, mResidentWeight->buffer(), weightBytes);
        writeStorageDescriptor(gs.device, gs.set, 2, mMetadataBuffer->buffer(), metaBytes);
        gs.ready = true;
    }
    auto& gs = *mGemvState;
    if (inputChanged) {
        writeStorageDescriptor(gs.device, gs.set, 0, input.first->buffer(), inBytes, input.second);
        gs.boundInput.set(input.first->buffer(), input.second, inBytes);
    }
    if (outputChanged) {
        writeStorageDescriptor(gs.device, gs.set, 3, output.first->buffer(), outBytes, output.second);
        gs.boundOutput.set(output.first->buffer(), output.second, outBytes);
    }

    const VkCommandBuffer cmd = command->get();
    const auto common = mSource->common();
    const uint32_t activation = common->relu6() ? 2u : (common->relu() ? 1u : 0u);
    const GemvPush push{uint32_t(mSource->co), uint32_t(mSource->ci), padN >> 2, outCo4, activation};
#ifdef ENABLE_VULKAN_TIME_PROFILE
    auto* profiler = mBackend->timeProfiler();
    std::unique_ptr<VulkanTimeProfileScope> stage;
    if (nullptr != profiler) {
        stage.reset(new VulkanTimeProfileScope(profiler, cmd, "nx_gemv", VulkanTimeProfiler::Kind::Shader));
    }
#endif
    const auto& gemvPipe = largeN ? gs.compute->gemvLarge : gs.compute->gemvSmall;
    gemvPipe.dispatch(cmd, gs.set, &push, sizeof(push), groupX, 1);
#ifdef ENABLE_VULKAN_TIME_PROFILE
    stage.reset();
#endif
    mBackend->invalidateNxQuantCache();
    MNN_NX_LOG("NX_CONV_ROUTE route=NX_GEMV M=1 K=%d N=%d padK=%u padN=%u reused=%d\n", mSource->ci, mSource->co, padK,
               padN, int(reused));
    return NO_ERROR;
}

ErrorCode VulkanConv1x1NX::onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    const VulkanCommandPool::Buffer* command) {
    const auto resizeStart = Clock::now();
    if (!command || !command->get()) {
        return INVALID_VALUE;
    }
    if (mLastError == VK_ERROR_DEVICE_LOST) {
        return NO_EXECUTION;
    }
    if (!mSource->eligible || !nxDeviceSupported(mBackend)) {
        return fallback(inputs, outputs, command, "device_or_quantization");
    }
    if (!compatibleTensors(inputs, outputs, mSource->common(), mSource->ci, mSource->co)) {
        return fallback(inputs, outputs, command, "tensor_layout_or_padding");
    }
    const auto& device = mBackend->getDevice();
    const auto& limits = device.proty().limits;
    const uint32_t inPadK = align4(uint32_t(mSource->ci));
    const uint32_t outPadN = align4(uint32_t(mSource->co));
    const uint32_t outCo4 = outPadN / 4u;
    const uint32_t padK = alignNxK(uint32_t(mSource->ci));
    const uint32_t padN = alignNxN(uint32_t(mSource->co), padK, limits.maxStorageBufferRange);
    uint64_t spatial = 0;
    uint64_t rows = 0;
    if (!multiply(inputs[0]->width(), inputs[0]->height(), spatial) || !multiply(spatial, inputs[0]->batch(), rows) ||
        rows == 0 || rows > uint64_t(std::numeric_limits<int>::max()) ||
        (uint64_t(outCo4) + 7u) / 8u > limits.maxComputeWorkGroupCount[1] || limits.maxComputeWorkGroupCount[2] == 0) {
        return fallback(inputs, outputs, command, "dispatch_bounds");
    }
    // Single-row decode reads the shared NX [padK, padN] resident weight tensor directly via
    // nx_conv1x1_gemv, avoiding a second [padN, padK] GPU weight allocation for decode.
    if (rows < kNxMinRows) {
        const ErrorCode gemvCode = runGemv(inputs, outputs, command, padK, padN, outPadN, inPadK);
        if (gemvCode != NOT_SUPPORT) {
            return gemvCode;
        }
        return runGeneral(inputs, outputs, command, "rows_below_nx_threshold");
    }
    uint64_t bucket = kNxMinChunkRows;
    while (bucket < rows && bucket < kNxMaxChunkRows) {
        bucket *= 2;
    }
    const auto& tensorLimits = device.getDataGraphInfo().tensorProperties;
    auto bucketFits = [&](uint64_t size) {
        return size <= tensorLimits.maxPerDimensionTensorElements && size * padK <= tensorLimits.maxTensorElements &&
               size * padN <= tensorLimits.maxTensorElements && size * padK <= tensorLimits.maxTensorSize &&
               size * padN * sizeof(int32_t) <= tensorLimits.maxTensorSize &&
               size * padK <= limits.maxStorageBufferRange &&
               size * padN * sizeof(int32_t) <= limits.maxStorageBufferRange &&
               (size + kNxQuantRowsPerGroup - 1) / kNxQuantRowsPerGroup <= limits.maxComputeWorkGroupCount[0] &&
               (size + kNxEpilogueRowsPerGroup - 1) / kNxEpilogueRowsPerGroup <= limits.maxComputeWorkGroupCount[0];
    };
    while (bucket > kNxMinChunkRows && !bucketFits(bucket)) {
        bucket /= 2;
    }
    if (!bucketFits(bucket)) {
        return fallback(inputs, outputs, command, "chunk_bounds");
    }
    const uint32_t chunks = uint32_t((rows + bucket - 1) / bucket);
    const uint64_t sizes[] = {bucket * padK,
                              uint64_t(padK) * padN,
                              bucket * padN * sizeof(int32_t),
                              bucket * 2u * sizeof(float),
                              bucket * sizeof(int32_t),
                              uint64_t(outPadN) * 4u * sizeof(float),
                              rows * inPadK * 2u,
                              rows * outPadN * 2u};
    uint64_t ownedBytes = 0;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        if (!sizes[i] || sizes[i] > limits.maxStorageBufferRange || sizes[i] > std::numeric_limits<size_t>::max()) {
            return fallback(inputs, outputs, command, "storage_bounds");
        }
        if (i < 6) {
            ownedBytes += sizes[i];
        }
    }
    if (sizes[6] / 2u > uint64_t(std::numeric_limits<int>::max()) / inputs[0]->getType().bytes() ||
        sizes[7] / 2u > uint64_t(std::numeric_limits<int>::max()) / outputs[0]->getType().bytes()) {
        return fallback(inputs, outputs, command, "tensor_index_overflow");
    }
    uint64_t largestHeap = 0;
    const auto& memory = device.memProty();
    for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
        if ((memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            memory.memoryHeaps[i].size > largestHeap) {
            largestHeap = memory.memoryHeaps[i].size;
        }
    }
    if (ownedBytes > largestHeap) {
        return fallback(inputs, outputs, command, "device_memory_bounds");
    }
    const auto input = mBackend->getTensorBuffer(inputs[0]);
    const auto output = mBackend->getTensorBuffer(outputs[0]);
    if (!bufferFits(input.first, input.second, sizes[6], limits) ||
        !bufferFits(output.first, output.second, sizes[7], limits) || mBackend->getTensorSize(inputs[0]) < sizes[6] ||
        mBackend->getTensorSize(outputs[0]) < sizes[7]) {
        return fallback(inputs, outputs, command, "external_buffer_bounds");
    }

    auto* prepared = findPreparedState(uint32_t(bucket), padK, padN);
    const bool reused = prepared != nullptr;
    const bool inputChanged = !reused || !prepared->boundInput.matches(input.first->buffer(), input.second, sizes[6]);
    const bool outputChanged =
        !reused || !prepared->boundOutput.matches(output.first->buffer(), output.second, sizes[7]);

    // Only drain prior submitted work when we are about to prepare a new state or rewrite descriptors.
    if (!reused || inputChanged || outputChanged) {
        mBackend->finish();
        mLastError = vkQueueWaitIdle(mBackend->getDevice().acquireDefaultDevQueue());
        if (mLastError != VK_SUCCESS) {
            return fallback(inputs, outputs, command, "queue_wait");
        }
    }

    double weightMs = 0.0;
    double computeSetupMs = 0.0;
    double prepareMs = 0.0;
    auto logSetup = [&](bool success, double recordMs) {
        (void)success;
        (void)recordMs;
        if (!mState) {
            return;
        }
#ifdef MNN_VULKAN_DEBUG
        const auto& setup = mState->graph->setupTimes();
        uint64_t auxiliaryBytes = 0;
        if (mState->aux) {
            if (mState->aux->params) {
                auxiliaryBytes += mState->aux->params->size();
            }
            if (mState->aux->sum) {
                auxiliaryBytes += mState->aux->sum->size();
            }
        }
        if (mMetadataBuffer) {
            auxiliaryBytes += mMetadataBuffer->size();
        }
        const uint64_t cpuBytes = mWeights ? uint64_t(padK) * padN + mWeights->metadata.size() * sizeof(float) : 0;
        MNN_NX_LOG(
            "NX_CONV_SETUP status=%s M=%u M_bucket=%u chunks=%u K=%d N=%d padK=%u padN=%u reused=%d "
            "shared_graph_reused=%d weight_resident=%d "
            "graph_build_ms=%.3f tensor_buffer_ms=%.3f shader_module_ms=%.3f "
            "pipeline_layout_descriptor_ms=%.3f pipeline_compile_ms=%.3f session_init_ms=%.3f "
            "graph_prepare_total_ms=%.3f compute_setup_ms=%.3f weight_prepare_upload_ms=%.3f "
            "prepare_total_ms=%.3f resize_total_ms=%.3f record_ms=%.3f spirv_bytes=%zu "
            "tensor_bytes=%llu session_bytes=%llu aux_buffer_bytes=%llu cpu_weight_meta_bytes=%llu "
            "owned_buffer_session_bytes=%llu activation_bytes=%llu weight_bytes=%llu accumulator_bytes=%llu "
            "vk_result=%d\n",
            success ? "ready" : "failed", uint32_t(rows), uint32_t(bucket), chunks, mSource->ci, mSource->co, padK,
            padN, int(reused), int(setup.sharedGraphReused), int(mResidentWeight != nullptr),
            reused ? 0.0 : setup.graphBuildMs, reused ? 0.0 : setup.tensorBufferMs, reused ? 0.0 : setup.shaderModuleMs,
            reused ? 0.0 : setup.pipelineLayoutDescriptorMs, reused ? 0.0 : setup.pipelineCompileMs,
            reused ? 0.0 : setup.sessionInitMs, reused ? 0.0 : setup.totalMs, computeSetupMs, weightMs, prepareMs,
            elapsedMs(resizeStart), recordMs, setup.spirvBytes, static_cast<unsigned long long>(setup.tensorBytes),
            static_cast<unsigned long long>(setup.sessionBytes), static_cast<unsigned long long>(auxiliaryBytes),
            static_cast<unsigned long long>(cpuBytes),
            static_cast<unsigned long long>(setup.tensorBytes + setup.sessionBytes + auxiliaryBytes),
            static_cast<unsigned long long>(bucket * padK), static_cast<unsigned long long>(uint64_t(padK) * padN),
            static_cast<unsigned long long>(bucket * padN * sizeof(int32_t)), mLastError);
#endif
    };
    if (!reused) {
        if (!prepare(uint32_t(bucket), padK, padN, outPadN, weightMs, computeSetupMs)) {
            prepareMs = elapsedMs(resizeStart);
            logSetup(false, 0.0);
            return fallback(inputs, outputs, command, "nx_prepare");
        }
    }
    auto& state = *mState;
    if (inputChanged) {
        writeStorageDescriptor(state.device, state.quantSet, 0, input.first->buffer(), sizes[6], input.second);
        state.boundInput.set(input.first->buffer(), input.second, sizes[6]);
    }
    if (outputChanged) {
        writeStorageDescriptor(state.device, state.epilogueSet, 4, output.first->buffer(), sizes[7], output.second);
        state.boundOutput.set(output.first->buffer(), output.second, sizes[7]);
    }
    prepareMs = elapsedMs(resizeStart);
    const auto recordStart = Clock::now();

    const VkCommandBuffer cmd = command->get();
    const VkBuffer quantBuffer = state.graph->inputABuffer();
    const VkBuffer paramsBuffer = state.aux->params->buffer();
    const VkBuffer sumBuffer = state.aux->sum->buffer();
    const auto& lastQuant = mBackend->nxQuantCache();
    const bool reuseQuant = chunks == 1u && lastQuant.valid && lastQuant.inputBuffer == input.first->buffer() &&
                            lastQuant.inputOffset == input.second && lastQuant.inputBytes == sizes[6] &&
                            lastQuant.quantBuffer == quantBuffer && lastQuant.paramsBuffer == paramsBuffer &&
                            lastQuant.sumBuffer == sumBuffer && lastQuant.rows == uint32_t(rows) &&
                            lastQuant.K == uint32_t(mSource->ci) && lastQuant.padK == padK;
    if (!reuseQuant) {
        memoryBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    const auto common = mSource->common();
    const uint32_t activation = common->relu6() ? 2u : (common->relu() ? 1u : 0u);
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t rowBase = chunk * uint32_t(bucket);
        const uint32_t chunkRows = uint32_t(std::min<uint64_t>(rows - rowBase, bucket));
        // Chunks share one bucket-sized Params/SumAq; serialize the next quant write behind the prior epilogue read.
        if (chunk > 0) {
            memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
#ifdef ENABLE_VULKAN_TIME_PROFILE
        auto* profiler = mBackend->timeProfiler();
        std::unique_ptr<VulkanTimeProfileScope> stage;
#endif
        if (!reuseQuant) {
            const QuantPush quant{uint32_t(rows), chunkRows, rowBase, uint32_t(mSource->ci), padK};
#ifdef ENABLE_VULKAN_TIME_PROFILE
            if (nullptr != profiler) {
                stage.reset(new VulkanTimeProfileScope(profiler, cmd, "nx_quant", VulkanTimeProfiler::Kind::Shader));
            }
#endif
            state.compute->quant.dispatch(cmd, state.quantSet, &quant, sizeof(quant),
                                          (uint32_t(bucket) + kNxQuantRowsPerGroup - 1) / kNxQuantRowsPerGroup, 1);
#ifdef ENABLE_VULKAN_TIME_PROFILE
            stage.reset();
#endif
        }
#ifdef ENABLE_VULKAN_TIME_PROFILE
        if (nullptr != profiler) {
            stage.reset(new VulkanTimeProfileScope(profiler, cmd, "nx_graph", VulkanTimeProfiler::Kind::Shader));
        }
#endif
        state.graph->encodeInt8(cmd);
#ifdef ENABLE_VULKAN_TIME_PROFILE
        stage.reset();
        if (nullptr != profiler) {
            stage.reset(new VulkanTimeProfileScope(profiler, cmd, "nx_epilogue", VulkanTimeProfiler::Kind::Shader));
        }
#endif
        const EpiloguePush epilogue{uint32_t(rows),        chunkRows, rowBase, uint32_t(mSource->co),
                                    uint32_t(mSource->ci), padN,      outCo4,  activation};
        state.compute->epilogue.dispatch(cmd, state.epilogueSet, &epilogue, sizeof(epilogue),
                                         (chunkRows + kNxEpilogueRowsPerGroup - 1) / kNxEpilogueRowsPerGroup,
                                         (outCo4 + 7u) / 8u);
#ifdef ENABLE_VULKAN_TIME_PROFILE
        stage.reset();
#endif
    }
    memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    const bool outputOverlapsInput = output.first->buffer() == input.first->buffer() &&
                                     output.second < input.second + sizes[6] && input.second < output.second + sizes[7];
    if (chunks == 1u && !outputOverlapsInput) {
        VulkanBackend::NxQuantCache nextCache;
        nextCache.valid = true;
        nextCache.inputBuffer = input.first->buffer();
        nextCache.inputOffset = input.second;
        nextCache.inputBytes = sizes[6];
        nextCache.quantBuffer = quantBuffer;
        nextCache.paramsBuffer = paramsBuffer;
        nextCache.sumBuffer = sumBuffer;
        nextCache.rows = uint32_t(rows);
        nextCache.K = uint32_t(mSource->ci);
        nextCache.padK = padK;
        mBackend->setNxQuantCache(nextCache);
    } else {
        mBackend->invalidateNxQuantCache();
    }
    logSetup(true, elapsedMs(recordStart));
    MNN_NX_LOG("NX_CONV_ROUTE route=NX M=%u M_bucket=%u chunks=%u K=%d N=%d padK=%u padN=%u reused=%d\n",
               uint32_t(rows), uint32_t(bucket), chunks, mSource->ci, mSource->co, padK, padN, int(reused));
    return NO_ERROR;
}

} // namespace MNN
