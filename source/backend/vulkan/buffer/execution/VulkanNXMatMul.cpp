//
//  VulkanNXMatMul.cpp
//  MNN
//
//  Created by MNN on 2026/11/18.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "VulkanNXMatMul.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <unordered_map>

namespace MNN {
namespace {

struct SharedInputAKey {
    const void* backend;
    int m;
    int k;
    bool operator==(const SharedInputAKey& other) const {
        return backend == other.backend && m == other.m && k == other.k;
    }
};

struct SharedInputAKeyHash {
    size_t operator()(const SharedInputAKey& key) const {
        size_t h = std::hash<const void*>()(key.backend);
        h ^= static_cast<size_t>(key.m) * 2654435761u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.k) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct SharedGraphKey {
    const void* backend;
    int m;
    int k;
    int n;
    bool operator==(const SharedGraphKey& other) const {
        return backend == other.backend && m == other.m && k == other.k && n == other.n;
    }
};

struct SharedGraphKeyHash {
    size_t operator()(const SharedGraphKey& key) const {
        size_t h = std::hash<const void*>()(key.backend);
        h ^= static_cast<size_t>(key.m) * 2654435761u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.k) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.n) * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

void destroyTensorResource(const VulkanDevice& device, const VulkanDevice::DataGraphInfo& api,
                           VulkanMemoryPool& memoryPool, VulkanNXTensorResource& resource) {
    if (VK_NULL_HANDLE == device.get()) {
        return;
    }
    if (resource.mapped && resource.memory.first) {
        vkUnmapMemory(device.get(), static_cast<VulkanMemory*>(resource.memory.first)->get());
        resource.mapped = nullptr;
    }
    if (resource.view) {
        api.destroyTensorView(device.get(), resource.view, nullptr);
        resource.view = VK_NULL_HANDLE;
    }
    if (resource.tensor) {
        api.destroyTensor(device.get(), resource.tensor, nullptr);
        resource.tensor = VK_NULL_HANDLE;
    }
    if (resource.buffer) {
        vkDestroyBuffer(device.get(), resource.buffer, nullptr);
        resource.buffer = VK_NULL_HANDLE;
    }
    if (resource.memory.first) {
        memoryPool.returnMemory(resource.memory);
        resource.memory = MemChunk();
    }
}

bool createLinearTensorResource(const VulkanDevice& device, const VulkanDevice::DataGraphInfo& api,
                                VulkanMemoryPool& memoryPool, VulkanNXTensorResource& resource, int rows, int columns,
                                VkFormat format, bool preferHostVisible, uint64_t* allocatedBytes, VkResult* outError) {
    auto fail = [&](VkResult err, const char* msg) {
        if (outError && err != VK_SUCCESS) {
            *outError = err;
        }
        if (msg) {
            MNN_ERROR("NX_TENSOR FAIL: %s (%d)\n", msg, err);
        }
        destroyTensorResource(device, api, memoryPool, resource);
        return false;
    };
    if (rows <= 0 || columns <= 0 || !api.supported || !api.nxInt8Candidate || !device.getInt8Support() ||
        !api.getBufferMemoryRequirements2) {
        return false;
    }
    resource.dimensions = {{1, rows, columns}};
    const uint64_t elements = static_cast<uint64_t>(rows) * columns;
    const uint32_t elementBytes = format == VK_FORMAT_R32_SINT ? 4u : 1u;
    resource.bytes = elements * elementBytes;
    const auto& limits = api.tensorProperties;
    if (limits.maxTensorDimensionCount < 3 || elements > limits.maxTensorElements ||
        static_cast<uint64_t>(rows) > limits.maxPerDimensionTensorElements ||
        static_cast<uint64_t>(columns) > limits.maxPerDimensionTensorElements ||
        resource.bytes > limits.maxTensorSize || resource.bytes > device.proty().limits.maxStorageBufferRange) {
        MNN_NX_LOG("NX_TENSOR SKIP: %dx%d elements=%llu exceeds device limits\n", rows, columns,
                   static_cast<unsigned long long>(elements));
        return false;
    }
    resource.description.sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM;
    resource.description.tiling = VK_TENSOR_TILING_LINEAR_ARM;
    resource.description.format = format;
    resource.description.dimensionCount = 3;
    resource.description.pDimensions = resource.dimensions.data();
    resource.description.usage = VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM;
    VkTensorCreateInfoARM tensorInfo{VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM};
    tensorInfo.pDescription = &resource.description;
    tensorInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult res = api.createTensor(device.get(), &tensorInfo, nullptr, &resource.tensor);
    if (res != VK_SUCCESS) {
        return fail(res, "create tensor");
    }
    VkMemoryDedicatedRequirements tensorDedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 tensorRequirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    tensorRequirements.pNext = &tensorDedicated;
    VkTensorMemoryRequirementsInfoARM tensorMemoryInfo{VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM};
    tensorMemoryInfo.tensor = resource.tensor;
    api.getTensorMemoryRequirements(device.get(), &tensorMemoryInfo, &tensorRequirements);
    if (tensorDedicated.requiresDedicatedAllocation) {
        MNN_NX_LOG("NX_TENSOR SKIP: tensor requires dedicated allocation\n");
        return fail(VK_SUCCESS, nullptr);
    }
    // The quant/epilogue/gemv compute shaders address the operands through this alias buffer.
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = resource.bytes;
    bufferInfo.usage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    res = vkCreateBuffer(device.get(), &bufferInfo, nullptr, &resource.buffer);
    if (res != VK_SUCCESS) {
        return fail(res, "create alias buffer");
    }
    VkMemoryDedicatedRequirements bufferDedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 bufferRequirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    bufferRequirements.pNext = &bufferDedicated;
    VkBufferMemoryRequirementsInfo2 bufferMemoryInfo{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
    bufferMemoryInfo.buffer = resource.buffer;
    api.getBufferMemoryRequirements2(device.get(), &bufferMemoryInfo, &bufferRequirements);
    if (bufferDedicated.requiresDedicatedAllocation) {
        MNN_NX_LOG("NX_TENSOR SKIP: buffer requires dedicated allocation\n");
        return fail(VK_SUCCESS, nullptr);
    }
    VkMemoryRequirements combined = tensorRequirements.memoryRequirements;
    combined.size = std::max(combined.size, bufferRequirements.memoryRequirements.size);
    combined.alignment = std::max(combined.alignment, bufferRequirements.memoryRequirements.alignment);
    combined.memoryTypeBits &= bufferRequirements.memoryRequirements.memoryTypeBits;
    if (combined.memoryTypeBits == 0 || combined.size == 0) {
        return fail(VK_ERROR_FEATURE_NOT_PRESENT, "no memory type satisfies tensor and alias buffer");
    }
    VkFlags request = 0;
    if (preferHostVisible) {
        // On UMA devices, host-visible coherent memory lets transposed weights be written directly
        // into the memory read by the data graph, avoiding a staging buffer copy and queue wait.
        const VkFlags hostMask = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < device.memProty().memoryTypeCount; ++i) {
            if ((combined.memoryTypeBits & (1u << i)) &&
                (device.memProty().memoryTypes[i].propertyFlags & hostMask) == hostMask) {
                request = hostMask;
                break;
            }
        }
    }
    resource.memory = memoryPool.allocMemory(combined, request, true);
    if (!resource.memory.first) {
        return fail(VK_ERROR_OUT_OF_DEVICE_MEMORY, "out of memory");
    }
    if (allocatedBytes) {
        *allocatedBytes += combined.size;
    }
    const VkDeviceMemory memory = static_cast<VulkanMemory*>(resource.memory.first)->get();
    const VkDeviceSize offset = resource.memory.second;
    res = vkBindBufferMemory(device.get(), resource.buffer, memory, offset);
    if (res != VK_SUCCESS) {
        return fail(res, "bind alias buffer");
    }
    VkBindTensorMemoryInfoARM bind{VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM};
    bind.tensor = resource.tensor;
    bind.memory = memory;
    bind.memoryOffset = offset;
    res = api.bindTensorMemory(device.get(), 1, &bind);
    if (res != VK_SUCCESS) {
        return fail(res, "bind tensor memory");
    }
    VkTensorViewCreateInfoARM view{VK_STRUCTURE_TYPE_TENSOR_VIEW_CREATE_INFO_ARM};
    view.tensor = resource.tensor;
    view.format = format;
    res = api.createTensorView(device.get(), &view, nullptr, &resource.view);
    if (res != VK_SUCCESS) {
        return fail(res, "create tensor view");
    }
    if (request && vkMapMemory(device.get(), memory, offset, resource.bytes, 0, &resource.mapped) != VK_SUCCESS) {
        resource.mapped = nullptr;
    }
    return true;
}

struct SharedInputA {
    SharedInputA(VulkanBackend* bk, const VulkanDevice& dev, const VulkanDevice::DataGraphInfo& dgApi,
                 VulkanMemoryPool& pool)
        : backend(bk), device(dev), api(dgApi), memoryPool(pool) {}

    ~SharedInputA() {
        if (VK_NULL_HANDLE == device.get()) {
            return;
        }
        backend->finish();
        destroyTensorResource(device, api, memoryPool, tensor);
    }

    VulkanBackend* backend;
    const VulkanDevice& device;
    const VulkanDevice::DataGraphInfo& api;
    VulkanMemoryPool& memoryPool;
    VulkanNXTensorResource tensor;
};

std::mutex& sharedInputAMutex() {
    static std::mutex guard;
    return guard;
}

std::unordered_map<SharedInputAKey, std::weak_ptr<SharedInputA>, SharedInputAKeyHash>& sharedInputAEntries() {
    static std::unordered_map<SharedInputAKey, std::weak_ptr<SharedInputA>, SharedInputAKeyHash> entries;
    return entries;
}

std::shared_ptr<SharedInputA> findSharedInputA(const SharedInputAKey& key) {
    std::lock_guard<std::mutex> guard(sharedInputAMutex());
    auto& entries = sharedInputAEntries();
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->second.expired()) {
            it = entries.erase(it);
        } else {
            ++it;
        }
    }
    auto found = entries.find(key);
    return found == entries.end() ? nullptr : found->second.lock();
}

void publishSharedInputA(const SharedInputAKey& key, const std::shared_ptr<SharedInputA>& inputA) {
    std::lock_guard<std::mutex> guard(sharedInputAMutex());
    sharedInputAEntries()[key] = inputA;
}

std::mutex& sharedGraphMutex() {
    static std::mutex guard;
    return guard;
}

std::unordered_map<SharedGraphKey, std::weak_ptr<VulkanNXMatMul::SharedGraph>, SharedGraphKeyHash>&
sharedGraphEntries() {
    static std::unordered_map<SharedGraphKey, std::weak_ptr<VulkanNXMatMul::SharedGraph>, SharedGraphKeyHash> entries;
    return entries;
}

std::shared_ptr<VulkanNXMatMul::SharedGraph> findSharedGraph(const SharedGraphKey& key) {
    std::lock_guard<std::mutex> guard(sharedGraphMutex());
    auto& entries = sharedGraphEntries();
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->second.expired()) {
            it = entries.erase(it);
        } else {
            ++it;
        }
    }
    auto found = entries.find(key);
    return found == entries.end() ? nullptr : found->second.lock();
}

void publishSharedGraph(const SharedGraphKey& key, const std::shared_ptr<VulkanNXMatMul::SharedGraph>& graph) {
    std::lock_guard<std::mutex> guard(sharedGraphMutex());
    sharedGraphEntries()[key] = graph;
}

} // namespace

struct VulkanNXMatMul::SharedGraph {
    SharedGraph(VulkanBackend* bk, const VulkanDevice& dev, const VulkanDevice::DataGraphInfo& dgApi,
                VulkanMemoryPool& pool)
        : backend(bk), device(dev), api(dgApi), memoryPool(pool) {}

    ~SharedGraph() {
        if (VK_NULL_HANDLE == device.get()) {
            return;
        }
        backend->finish();
        if (session) {
            api.destroySession(device.get(), session, nullptr);
        }
        for (auto memory : sessionMemory) {
            memoryPool.returnMemory(memory);
        }
        if (pipeline) {
            vkDestroyPipeline(device.get(), pipeline, nullptr);
        }
        if (layout) {
            vkDestroyPipelineLayout(device.get(), layout, nullptr);
        }
        if (setLayout) {
            vkDestroyDescriptorSetLayout(device.get(), setLayout, nullptr);
        }
        destroyTensorResource(device, api, memoryPool, outputC);
        inputA.reset();
    }

    VulkanBackend* backend;
    const VulkanDevice& device;
    const VulkanDevice::DataGraphInfo& api;
    VulkanMemoryPool& memoryPool;
    std::shared_ptr<SharedInputA> inputA;
    VulkanNXTensorResource outputC;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDataGraphPipelineSessionARM session = VK_NULL_HANDLE;
    std::vector<MemChunk> sessionMemory;
    SetupTimes setupTimes;
};

VulkanNXWeightTensor::VulkanNXWeightTensor(const VulkanDevice& device, VulkanMemoryPool& pool)
    : mDevice(device), mApi(mDevice.getDataGraphInfo()), mMemoryPool(pool) {}

VulkanNXWeightTensor::~VulkanNXWeightTensor() {
    destroyTensorResource(mDevice, mApi, mMemoryPool, mResource);
}

bool VulkanNXWeightTensor::create(int k, int n) {
    if (mResource.tensor || k <= 0 || n <= 0) {
        return false;
    }
    if (!createLinearTensorResource(mDevice, mApi, mMemoryPool, mResource, k, n, VK_FORMAT_R8_SINT, true, nullptr,
                                    nullptr)) {
        return false;
    }
    mK = k;
    mN = n;
    return true;
}

bool VulkanNXWeightTensor::upload(const void* data, size_t bytes, VulkanBackend* backend) {
    if (!mResource.tensor || mUploaded || !data || !backend || bytes != static_cast<size_t>(mResource.bytes)) {
        return false;
    }
    if (mResource.mapped) {
        ::memcpy(mResource.mapped, data, bytes);
        mUploaded = true;
        return true;
    }
    auto staging = backend->createHostBuffer(bytes);
    if (!staging || !staging->valid()) {
        MNN_ERROR("NX_WEIGHT FAIL: staging buffer unavailable\n");
        return false;
    }
    void* mapped = staging->map();
    if (!mapped) {
        MNN_ERROR("NX_WEIGHT FAIL: cannot map staging buffer\n");
        return false;
    }
    ::memcpy(mapped, data, bytes);
    staging->unmap();
    backend->copyGPUToGPUBuffer(staging->buffer(), mResource.buffer, mResource.bytes, 0, 0);
    const auto result = vkQueueWaitIdle(mDevice.acquireDefaultDevQueue());
    if (result != VK_SUCCESS) {
        MNN_ERROR("NX_WEIGHT FAIL: queue wait returned %d\n", result);
        return false;
    }
    mUploaded = true;
    return true;
}

VulkanNXMatMul::VulkanNXMatMul(VulkanBackend* backend)
    : mBackend(backend),
      mDevice(backend->getDevice()),
      mApi(mDevice.getDataGraphInfo()),
      mMemoryPool(const_cast<VulkanMemoryPool&>(backend->getMemoryPool())) {}

VulkanNXMatMul::~VulkanNXMatMul() {
    mBackend->finish();
    if (mDescriptorPool) {
        vkDestroyDescriptorPool(mDevice.get(), mDescriptorPool, nullptr);
    }
    mShared.reset();
}

VkBuffer VulkanNXMatMul::inputABuffer() const {
    return (mShared && mShared->inputA) ? mShared->inputA->tensor.buffer : VK_NULL_HANDLE;
}

VkDeviceSize VulkanNXMatMul::inputABytes() const {
    return (mShared && mShared->inputA) ? mShared->inputA->tensor.bytes : 0;
}

VkBuffer VulkanNXMatMul::outputCBuffer() const {
    return mShared ? mShared->outputC.buffer : VK_NULL_HANDLE;
}

VkDeviceSize VulkanNXMatMul::outputCBytes() const {
    return mShared ? mShared->outputC.bytes : 0;
}

bool VulkanNXMatMul::check(VkResult result, const char* operation) const {
    if (result != VK_SUCCESS) {
        mLastError = result;
        MNN_ERROR("GRAPH FAIL: %s returned %d\n", operation, result);
        return false;
    }
    return true;
}

#ifdef MNN_VULKAN_DEBUG
void VulkanNXMatMul::dumpTosaCapabilities() {
    uint32_t count = 0;
    if (mApi.getQueueFamilyProperties(mDevice.physicalDevice(), mDevice.queueFamilyIndex(), &count, nullptr) !=
        VK_SUCCESS) {
        MNN_NX_LOG("NX_TOSA_CAPS: queue family property query failed\n");
        return;
    }
    std::vector<VkQueueFamilyDataGraphPropertiesARM> properties(count);
    for (auto& property : properties) {
        property.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_PROPERTIES_ARM;
    }
    if (mApi.getQueueFamilyProperties(mDevice.physicalDevice(), mDevice.queueFamilyIndex(), &count,
                                      properties.data()) != VK_SUCCESS) {
        MNN_NX_LOG("NX_TOSA_CAPS: queue family property fetch failed\n");
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto& property = properties[i];
        MNN_NX_LOG("NX_TOSA_CAPS engine=%d foreign=%d operation=%s version=%u\n", property.engine.type,
                   property.engine.isForeign, property.operation.name, property.operation.version);
        VkQueueFamilyDataGraphTOSAPropertiesARM tosa{VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_TOSA_PROPERTIES_ARM};
        if (mApi.getEngineOperationProperties(mDevice.physicalDevice(), mDevice.queueFamilyIndex(), &property,
                                              reinterpret_cast<VkBaseOutStructure*>(&tosa)) != VK_SUCCESS) {
            MNN_NX_LOG("NX_TOSA_CAPS operation=%s tosa properties unavailable\n", property.operation.name);
            continue;
        }
        for (uint32_t index = 0; index < tosa.profileCount; ++index) {
            MNN_NX_LOG("NX_TOSA_CAPS operation=%s profile=%s quality=0x%x\n", property.operation.name,
                       tosa.pProfiles[index].name, tosa.pProfiles[index].qualityFlags);
        }
        for (uint32_t index = 0; index < tosa.extensionCount; ++index) {
            MNN_NX_LOG("NX_TOSA_CAPS operation=%s extension=%s quality=0x%x\n", property.operation.name,
                       tosa.pExtensions[index].name, tosa.pExtensions[index].qualityFlags);
        }
    }
    for (VkFormat type : {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R8_SINT, VK_FORMAT_R32_SINT}) {
        VkTensorFormatPropertiesARM tensorFormat{VK_STRUCTURE_TYPE_TENSOR_FORMAT_PROPERTIES_ARM};
        VkFormatProperties2 format{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
        format.pNext = &tensorFormat;
        mApi.getFormatProperties2(mDevice.physicalDevice(), type, &format);
        MNN_NX_LOG("NX_TENSOR_CAPS format=%d linear=0x%llx optimal=0x%llx\n", type,
                   static_cast<unsigned long long>(tensorFormat.linearTilingTensorFeatures),
                   static_cast<unsigned long long>(tensorFormat.optimalTilingTensorFeatures));
    }
}
#endif

bool VulkanNXMatMul::checkCapabilities() {
    if (!mApi.supported || !mApi.nxInt8Candidate || !mDevice.getInt8Support() || !mApi.getBufferMemoryRequirements2) {
        return false;
    }
#ifdef MNN_VULKAN_DEBUG
    dumpTosaCapabilities();
#endif
    return true;
}

bool VulkanNXMatMul::allocate(const VkMemoryRequirements& requirements, MemChunk& memory) {
    if (requirements.memoryTypeBits == 0 || requirements.size == 0) {
        MNN_ERROR("GRAPH FAIL: empty memory requirements\n");
        return false;
    }
    memory = mMemoryPool.allocMemory(requirements, 0, true);
    return memory.first != nullptr;
}

std::vector<uint32_t> VulkanNXMatMul::makeInt8Graph(int m, int k, int n) {
    if (m <= 0 || k <= 0 || n <= 0) {
        return {};
    }
    enum Id : uint32_t {
        Tosa = 1,
        UInt,
        Int8,
        Zero,
        One,
        Three,
        M,
        K,
        N,
        Int8Zero,
        Array1,
        Array3,
        ShapeZero,
        ShapeA,
        ShapeB,
        ShapeC,
        TensorZero,
        TensorA,
        TensorB,
        TensorC,
        PtrA,
        PtrB,
        PtrC,
        ZeroPoint,
        GraphType,
        InputA,
        InputB,
        Output,
        Graph,
        A,
        B,
        C,
        Bound
    };
    enum Op : uint32_t {
        Extension = 10,
        ExtInstImport = 11,
        ExtInst = 12,
        MemoryModel = 14,
        Capability = 17,
        TypeInt = 21,
        TypeArray = 28,
        TypePointer = 32,
        Constant = 43,
        ConstantComposite = 44,
        Variable = 59,
        Decorate = 71,
        TypeTensor = 4163,
        GraphEntryPoint = 4182,
        GraphBegin = 4183,
        GraphInput = 4184,
        GraphSetOutput = 4185,
        GraphEnd = 4186,
        TypeGraph = 4190
    };
    std::vector<uint32_t> code{0x07230203, 0x00010600, 0, Bound, 0};
    auto emit = [&](Op op, std::initializer_list<uint32_t> words) {
        code.push_back((static_cast<uint32_t>(words.size() + 1) << 16) | op);
        code.insert(code.end(), words.begin(), words.end());
    };
    auto emitString = [&](Op op, std::initializer_list<uint32_t> prefix, const char* text,
                          std::initializer_list<uint32_t> suffix) {
        const size_t words = (std::strlen(text) + 4) / 4;
        code.push_back((static_cast<uint32_t>(1 + prefix.size() + words + suffix.size()) << 16) | op);
        code.insert(code.end(), prefix.begin(), prefix.end());
        const size_t start = code.size();
        code.resize(start + words, 0);
        std::memcpy(code.data() + start, text, std::strlen(text));
        code.insert(code.end(), suffix.begin(), suffix.end());
    };
    emit(Capability, {1});
    emit(Capability, {39});
    emit(Capability, {4174});
    emit(Capability, {4191});
    emitString(Extension, {}, "SPV_ARM_tensors", {});
    emitString(Extension, {}, "SPV_ARM_graph", {});
    emitString(ExtInstImport, {Tosa}, "TOSA.001000.1", {});
    emit(MemoryModel, {0, 1});
    for (uint32_t binding = 0; binding < 3; ++binding) {
        emit(Decorate, {InputA + binding, 34, 0});
        emit(Decorate, {InputA + binding, 33, binding});
    }
    emit(TypeInt, {UInt, 32, 0});
    emit(TypeInt, {Int8, 8, 0});
    emit(Constant, {UInt, Zero, 0});
    emit(Constant, {UInt, One, 1});
    emit(Constant, {UInt, Three, 3});
    emit(Constant, {UInt, M, static_cast<uint32_t>(m)});
    emit(Constant, {UInt, K, static_cast<uint32_t>(k)});
    emit(Constant, {UInt, N, static_cast<uint32_t>(n)});
    emit(Constant, {Int8, Int8Zero, 0});
    emit(TypeArray, {Array1, UInt, One});
    emit(TypeArray, {Array3, UInt, Three});
    emit(ConstantComposite, {Array1, ShapeZero, One});
    emit(ConstantComposite, {Array3, ShapeA, One, M, K});
    emit(ConstantComposite, {Array3, ShapeB, One, K, N});
    emit(ConstantComposite, {Array3, ShapeC, One, M, N});
    emit(TypeTensor, {TensorZero, Int8, One, ShapeZero});
    emit(TypeTensor, {TensorA, Int8, Three, ShapeA});
    emit(TypeTensor, {TensorB, Int8, Three, ShapeB});
    emit(TypeTensor, {TensorC, UInt, Three, ShapeC});
    emit(TypePointer, {PtrA, 0, TensorA});
    emit(TypePointer, {PtrB, 0, TensorB});
    emit(TypePointer, {PtrC, 0, TensorC});
    emit(ConstantComposite, {TensorZero, ZeroPoint, Int8Zero});
    emit(TypeGraph, {GraphType, 2, TensorA, TensorB, TensorC});
    emit(Variable, {PtrA, InputA, 0});
    emit(Variable, {PtrB, InputB, 0});
    emit(Variable, {PtrC, Output, 0});
    emitString(GraphEntryPoint, {Graph}, "main", {InputA, InputB, Output});
    emit(GraphBegin, {GraphType, Graph});
    emit(GraphInput, {TensorA, A, Zero});
    emit(GraphInput, {TensorB, B, One});
    emit(ExtInst, {TensorC, C, Tosa, 6, A, B, ZeroPoint, ZeroPoint});
    emit(GraphSetOutput, {C, Zero});
    emit(GraphEnd, {});
    return code;
}

bool VulkanNXMatMul::prepareInt8(int m, int k, int n, const VulkanNXWeightTensor& weights) {
    if (mReady || m <= 0 || k <= 0 || n <= 0 || k > 131071 || !weights.uploaded() || weights.k() != k ||
        weights.n() != n || weights.view() == VK_NULL_HANDLE) {
        return false;
    }
    const auto prepareStart = std::chrono::steady_clock::now();
    auto milliseconds = [](std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };

    const SharedGraphKey key{static_cast<const void*>(mBackend), m, k, n};
    auto shared = findSharedGraph(key);
    if (!shared) {
        if (!checkCapabilities()) {
            return false;
        }
        shared = std::make_shared<SharedGraph>(mBackend, mDevice, mApi, mMemoryPool);
        const auto buildStart = std::chrono::steady_clock::now();
        const auto code = makeInt8Graph(m, k, n);
        mSetupTimes.graphBuildMs = milliseconds(buildStart);
        mSetupTimes.spirvBytes = code.size() * sizeof(uint32_t);

        const auto tensorStart = std::chrono::steady_clock::now();
        const SharedInputAKey inputAKey{static_cast<const void*>(mBackend), m, k};
        shared->inputA = findSharedInputA(inputAKey);
        if (!shared->inputA) {
            auto createdInputA = std::make_shared<SharedInputA>(mBackend, mDevice, mApi, mMemoryPool);
            if (!createLinearTensorResource(mDevice, mApi, mMemoryPool, createdInputA->tensor, m, k, VK_FORMAT_R8_SINT,
                                            false, &mSetupTimes.tensorBytes, &mLastError)) {
                return false;
            }
            publishSharedInputA(inputAKey, createdInputA);
            shared->inputA = std::move(createdInputA);
        }
        if (!createLinearTensorResource(mDevice, mApi, mMemoryPool, shared->outputC, m, n, VK_FORMAT_R32_SINT, false,
                                        &mSetupTimes.tensorBytes, &mLastError)) {
            return false;
        }
        mSetupTimes.tensorBufferMs = milliseconds(tensorStart);

        const auto layoutStart = std::chrono::steady_clock::now();
        std::array<VkDescriptorSetLayoutBinding, kGraphTensorSlots> bindings{};
        for (uint32_t i = 0; i < kGraphTensorSlots; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_TENSOR_ARM;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_ALL;
        }
        VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        setInfo.bindingCount = kGraphTensorSlots;
        setInfo.pBindings = bindings.data();
        if (!check(vkCreateDescriptorSetLayout(mDevice.get(), &setInfo, nullptr, &shared->setLayout),
                   "create set layout")) {
            return false;
        }
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &shared->setLayout;
        if (!check(vkCreatePipelineLayout(mDevice.get(), &layoutInfo, nullptr, &shared->layout),
                   "create pipeline layout")) {
            return false;
        }
        mSetupTimes.pipelineLayoutDescriptorMs = milliseconds(layoutStart);

        const auto shaderStart = std::chrono::steady_clock::now();
        VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shaderInfo.codeSize = code.size() * sizeof(uint32_t);
        shaderInfo.pCode = code.data();
        VkShaderModule shader = VK_NULL_HANDLE;
        if (!check(vkCreateShaderModule(mDevice.get(), &shaderInfo, nullptr, &shader), "create graph shader module")) {
            return false;
        }
        mSetupTimes.shaderModuleMs = milliseconds(shaderStart);

        std::array<int64_t, 3> weightDims{{1, k, n}};
        VkTensorDescriptionARM weightDesc{VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM};
        weightDesc.tiling = VK_TENSOR_TILING_LINEAR_ARM;
        weightDesc.format = VK_FORMAT_R8_SINT;
        weightDesc.dimensionCount = 3;
        weightDesc.pDimensions = weightDims.data();
        weightDesc.usage = VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM;

        std::array<VkDataGraphPipelineResourceInfoARM, kGraphTensorSlots> resources{};
        const VkTensorDescriptionARM* descs[kGraphTensorSlots] = {&shared->inputA->tensor.description, &weightDesc,
                                                                  &shared->outputC.description};
        for (uint32_t i = 0; i < kGraphTensorSlots; ++i) {
            resources[i].sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_ARM;
            resources[i].pNext = descs[i];
            resources[i].binding = i;
        }
        VkDataGraphPipelineShaderModuleCreateInfoARM moduleInfo{
            VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SHADER_MODULE_CREATE_INFO_ARM};
        moduleInfo.module = shader;
        moduleInfo.pName = "main";
        VkDataGraphPipelineCreateInfoARM pipelineInfo{VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CREATE_INFO_ARM};
        pipelineInfo.pNext = &moduleInfo;
        pipelineInfo.layout = shared->layout;
        pipelineInfo.resourceInfoCount = kGraphTensorSlots;
        pipelineInfo.pResourceInfos = resources.data();
        const auto compileStart = std::chrono::steady_clock::now();
        const VkResult compileResult = mApi.createPipelines(mDevice.get(), VK_NULL_HANDLE, mPipelineCache, 1,
                                                            &pipelineInfo, nullptr, &shared->pipeline);
        vkDestroyShaderModule(mDevice.get(), shader, nullptr);
        if (!check(compileResult, "create data graph pipeline")) {
            return false;
        }
        mSetupTimes.pipelineCompileMs = milliseconds(compileStart);
        MNN_NX_LOG("Graph shared_created M=%d K=%d N=%d compilation_ms=%.3f\n", m, k, n, mSetupTimes.pipelineCompileMs);

        const auto sessionStart = std::chrono::steady_clock::now();
        VkDataGraphPipelineSessionCreateInfoARM sessionInfo{
            VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_CREATE_INFO_ARM};
        sessionInfo.dataGraphPipeline = shared->pipeline;
        if (!check(mApi.createSession(mDevice.get(), &sessionInfo, nullptr, &shared->session), "create session")) {
            return false;
        }
        VkDataGraphPipelineSessionBindPointRequirementsInfoARM query{
            VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENTS_INFO_ARM};
        query.session = shared->session;
        uint32_t count = 0;
        if (!check(mApi.getSessionBindPointRequirements(mDevice.get(), &query, &count, nullptr),
                   "session bind point count")) {
            return false;
        }
        std::vector<VkDataGraphPipelineSessionBindPointRequirementARM> points(count);
        for (auto& point : points) {
            point.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENT_ARM;
        }
        if (count > 0 && !check(mApi.getSessionBindPointRequirements(mDevice.get(), &query, &count, points.data()),
                                "session bind points")) {
            return false;
        }
        for (uint32_t i = 0; i < count; ++i) {
            const auto& point = points[i];
            if (point.bindPointType != VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TYPE_MEMORY_ARM) {
                return false;
            }
            for (uint32_t object = 0; object < point.numObjects; ++object) {
                VkDataGraphPipelineSessionMemoryRequirementsInfoARM requirementInfo{
                    VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_MEMORY_REQUIREMENTS_INFO_ARM};
                requirementInfo.session = shared->session;
                requirementInfo.bindPoint = point.bindPoint;
                requirementInfo.objectIndex = object;
                VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
                mApi.getSessionMemoryRequirements(mDevice.get(), &requirementInfo, &requirements);
                if (requirements.memoryRequirements.size == 0) {
                    continue;
                }
                MemChunk memory;
                if (!allocate(requirements.memoryRequirements, memory)) {
                    return false;
                }
                shared->sessionMemory.push_back(memory);
                mSetupTimes.sessionBytes += requirements.memoryRequirements.size;
                VkBindDataGraphPipelineSessionMemoryInfoARM bind{
                    VK_STRUCTURE_TYPE_BIND_DATA_GRAPH_PIPELINE_SESSION_MEMORY_INFO_ARM};
                bind.session = shared->session;
                bind.bindPoint = point.bindPoint;
                bind.objectIndex = object;
                bind.memory = static_cast<VulkanMemory*>(memory.first)->get();
                bind.memoryOffset = memory.second;
                if (!check(mApi.bindSessionMemory(mDevice.get(), 1, &bind), "bind session memory")) {
                    return false;
                }
            }
        }
        mSetupTimes.sessionInitMs = milliseconds(sessionStart);
        shared->setupTimes = mSetupTimes;
        publishSharedGraph(key, shared);
    } else {
        mSetupTimes.sharedGraphReused = true;
        mSetupTimes.spirvBytes = shared->setupTimes.spirvBytes;
    }

    mShared = std::move(shared);

    const auto descriptorStart = std::chrono::steady_clock::now();
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_TENSOR_ARM, kGraphTensorSlots};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    if (!check(vkCreateDescriptorPool(mDevice.get(), &poolInfo, nullptr, &mDescriptorPool), "create descriptor pool")) {
        return false;
    }
    VkDescriptorSetAllocateInfo setAllocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setAllocate.descriptorPool = mDescriptorPool;
    setAllocate.descriptorSetCount = 1;
    setAllocate.pSetLayouts = &mShared->setLayout;
    if (!check(vkAllocateDescriptorSets(mDevice.get(), &setAllocate, &mSet), "allocate descriptor set")) {
        return false;
    }
    const VkTensorViewARM views[kGraphTensorSlots] = {mShared->inputA->tensor.view, weights.view(),
                                                      mShared->outputC.view};
    std::array<VkWriteDescriptorSetTensorARM, kGraphTensorSlots> tensorWrites{};
    std::array<VkWriteDescriptorSet, kGraphTensorSlots> writes{};
    for (uint32_t i = 0; i < kGraphTensorSlots; ++i) {
        tensorWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM;
        tensorWrites[i].tensorViewCount = 1;
        tensorWrites[i].pTensorViews = &views[i];
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].pNext = &tensorWrites[i];
        writes[i].dstSet = mSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_TENSOR_ARM;
    }
    vkUpdateDescriptorSets(mDevice.get(), kGraphTensorSlots, writes.data(), 0, nullptr);
    mSetupTimes.pipelineLayoutDescriptorMs += milliseconds(descriptorStart);
    mSetupTimes.totalMs = milliseconds(prepareStart);
    mReady = true;
    return true;
}

void VulkanNXMatMul::encodeInt8(VkCommandBuffer command) const {
    MNN_ASSERT(mReady && mShared);
    const VkPipelineStageFlags2 computeStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const VkAccessFlags2 computeAccess = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    barrier(command, computeStage, computeAccess, VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM,
            VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM | VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM, mShared->pipeline);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM, mShared->layout, 0, 1, &mSet, 0, nullptr);
    mApi.cmdDispatch(command, mShared->session, nullptr);
    barrier(command, VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM,
            VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM | VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM, computeStage, computeAccess);
}

void VulkanNXMatMul::barrier(VkCommandBuffer command, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                             VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) const {
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = srcStage;
    memory.srcAccessMask = srcAccess;
    memory.dstStageMask = dstStage;
    memory.dstAccessMask = dstAccess;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    mApi.cmdPipelineBarrier2(command, &dependency);
}

} // namespace MNN
