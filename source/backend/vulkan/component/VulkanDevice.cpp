//
//  VulkanDevice.cpp
//  MNN
//
//  Created by MNN on 2019/01/31.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "backend/vulkan/component/VulkanDevice.hpp"
#include <string.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
//#define MNN_VULKAN_PRINT_EXT
namespace MNN {
static uint32_t _getLocalMemorySize(const VkPhysicalDeviceMemoryProperties& memProty) {
#ifdef __APPLE__
    // For mac vulkan driver can not get correct local size
    return 16384;
#else
    int32_t localMemorySize = 0;
    for (int i=0; i<memProty.memoryHeapCount; ++i) {
        auto& heap = memProty.memoryHeaps[i];
        if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            auto size = (int32_t)heap.size;
            if (size > 0) {
                localMemorySize = size;
                break;
            }
        }
    }
    return localMemorySize;
#endif
}

static bool _hasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
    return std::any_of(exts.begin(), exts.end(), [&](const VkExtensionProperties& ext) {
        return std::strcmp(ext.extensionName, name) == 0;
    });
}

static VulkanDevice::SubgroupInfo _querySubgroupInfo(VkPhysicalDevice physicalDevice) {
    VulkanDevice::SubgroupInfo info;
    VkPhysicalDeviceProperties2 deviceProperties2 = {};
    deviceProperties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;

    VkPhysicalDeviceSubgroupProperties subgroupProperties = {};
    subgroupProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    deviceProperties2.pNext = &subgroupProperties;
    vkGetPhysicalDeviceProperties2(physicalDevice, &deviceProperties2);

    info.size = subgroupProperties.subgroupSize;
    info.stages = subgroupProperties.supportedStages;
    info.ops = subgroupProperties.supportedOperations;
    info.quadAllStages = subgroupProperties.quadOperationsInAllStages;
    return info;
}

#ifdef MNN_VULKAN_NX
static bool _queryDataGraphInfo(VkInstance instance, VkPhysicalDevice physicalDevice,
                                const std::vector<VkExtensionProperties>& extensions,
                                const std::vector<VkQueueFamilyProperties>& queues, VulkanDevice::DataGraphInfo& info,
                                uint32_t& queueFamilyIndex) {
    // Explicit KHR dependencies keep feature negotiation independent of core promotion.
    const char* requiredExtensions[] = {
        VK_ARM_DATA_GRAPH_EXTENSION_NAME,
        VK_ARM_TENSORS_EXTENSION_NAME,
        VK_ARM_DATA_GRAPH_INSTRUCTION_SET_TOSA_EXTENSION_NAME,
        VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
        VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    };
    for (const char* extension : requiredExtensions) {
        if (!_hasExtension(extensions, extension)) {
            return false;
        }
    }

    auto getFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2"));
    auto getProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"));
    info.getFormatProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFormatProperties2"));
    info.getQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM"));
    info.getEngineOperationProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyDataGraphEngineOperationPropertiesARM>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceQueueFamilyDataGraphEngineOperationPropertiesARM"));
    if (!getFeatures2 || !getProperties2 || !info.getFormatProperties2 || !info.getQueueFamilyProperties ||
        !info.getEngineOperationProperties) {
        return false;
    }
    VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    getProperties2(physicalDevice, &properties2);
    if (properties2.properties.apiVersion < VK_API_VERSION_1_3) {
        return false;
    }

    VkPhysicalDeviceDataGraphFeaturesARM graph{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM};
    VkPhysicalDeviceTensorFeaturesARM tensors{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM};
    VkPhysicalDeviceSynchronization2Features sync2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
    VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &graph;
    graph.pNext = &tensors;
    tensors.pNext = &sync2;
    sync2.pNext = &maintenance5;
    getFeatures2(physicalDevice, &features);
    if (!graph.dataGraph || !graph.dataGraphShaderModule || !tensors.tensors || !sync2.synchronization2 ||
        !maintenance5.maintenance5) {
        return false;
    }

    bool linearInt8Tensors = true;
    for (VkFormat type : {VK_FORMAT_R8_SINT, VK_FORMAT_R32_SINT}) {
        VkTensorFormatPropertiesARM tensorFormat{VK_STRUCTURE_TYPE_TENSOR_FORMAT_PROPERTIES_ARM};
        VkFormatProperties2 format{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
        format.pNext = &tensorFormat;
        info.getFormatProperties2(physicalDevice, type, &format);
        if (!(tensorFormat.linearTilingTensorFeatures & VK_FORMAT_FEATURE_2_TENSOR_DATA_GRAPH_BIT_ARM)) {
            linearInt8Tensors = false;
            break;
        }
    }

    // Foreign engines require external memory and semaphore interop.
    for (uint32_t family = 0; family < queues.size(); ++family) {
        const VkQueueFlags requiredFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_DATA_GRAPH_BIT_ARM;
        if (queues[family].queueCount == 0 || (queues[family].queueFlags & requiredFlags) != requiredFlags) {
            continue;
        }
        uint32_t count = 0;
        if (info.getQueueFamilyProperties(physicalDevice, family, &count, nullptr) != VK_SUCCESS || count == 0) {
            continue;
        }
        std::vector<VkQueueFamilyDataGraphPropertiesARM> graphProperties(count);
        for (auto& property : graphProperties) {
            property.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_PROPERTIES_ARM;
        }
        if (info.getQueueFamilyProperties(physicalDevice, family, &count, graphProperties.data()) != VK_SUCCESS) {
            continue;
        }
        bool matchedTosa = false;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& property = graphProperties[i];
            if (property.engine.isForeign ||
                property.engine.type != VK_PHYSICAL_DEVICE_DATA_GRAPH_PROCESSING_ENGINE_TYPE_DEFAULT_ARM ||
                property.operation.operationType !=
                    VK_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_TYPE_SPIRV_EXTENDED_INSTRUCTION_SET_ARM ||
                std::strncmp(property.operation.name, "TOSA.", 5) != 0) {
                continue;
            }
            VkQueueFamilyDataGraphTOSAPropertiesARM tosa{VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_TOSA_PROPERTIES_ARM};
            if (info.getEngineOperationProperties(physicalDevice, family, &property,
                                                  reinterpret_cast<VkBaseOutStructure*>(&tosa)) != VK_SUCCESS ||
                tosa.profileCount == 0) {
                continue;
            }
            matchedTosa = true;
            // Format and shape suitability remain per-graph checks; MNN_VULKAN_FORCE_NX=1 opts in
            // other TOSA 1.0 PRO-INT data-graph devices beyond the default Mali-G2-Ultra-NX allowlist.
            const char* forceNxEnv = std::getenv("MNN_VULKAN_FORCE_NX");
            const bool forceNx = forceNxEnv != nullptr && std::strcmp(forceNxEnv, "1") == 0;
            if (linearInt8Tensors && std::strcmp(property.operation.name, "TOSA.001000.1") == 0 &&
                (forceNx || std::strstr(properties2.properties.deviceName, "Mali-G2-Ultra-NX") != nullptr)) {
                for (uint32_t profile = 0; profile < tosa.profileCount; ++profile) {
                    if (std::strcmp(tosa.pProfiles[profile].name, "PRO-INT") == 0 &&
                        (tosa.pProfiles[profile].qualityFlags & VK_DATA_GRAPH_TOSA_QUALITY_ACCELERATED_ARM)) {
                        info.nxInt8Candidate = true;
                    }
                }
            }
            if (info.nxInt8Candidate) {
                break;
            }
        }
        if (matchedTosa) {
            info.tensorProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_PROPERTIES_ARM;
            properties2.pNext = &info.tensorProperties;
            getProperties2(physicalDevice, &properties2);
            queueFamilyIndex = family;
            return true;
        }
    }
    return false;
}

static bool _loadDataGraphFunctions(VkDevice device, VulkanDevice::DataGraphInfo& info) {
    bool loaded = true;
#define MNN_LOAD_DATA_GRAPH(field, function)                                               \
    info.field = reinterpret_cast<PFN_##function>(vkGetDeviceProcAddr(device, #function)); \
    loaded = loaded && info.field != nullptr;
    MNN_LOAD_DATA_GRAPH(createTensor, vkCreateTensorARM)
    MNN_LOAD_DATA_GRAPH(destroyTensor, vkDestroyTensorARM)
    MNN_LOAD_DATA_GRAPH(getTensorMemoryRequirements, vkGetTensorMemoryRequirementsARM)
    MNN_LOAD_DATA_GRAPH(bindTensorMemory, vkBindTensorMemoryARM)
    MNN_LOAD_DATA_GRAPH(createTensorView, vkCreateTensorViewARM)
    MNN_LOAD_DATA_GRAPH(destroyTensorView, vkDestroyTensorViewARM)
    MNN_LOAD_DATA_GRAPH(createPipelines, vkCreateDataGraphPipelinesARM)
    MNN_LOAD_DATA_GRAPH(createSession, vkCreateDataGraphPipelineSessionARM)
    MNN_LOAD_DATA_GRAPH(destroySession, vkDestroyDataGraphPipelineSessionARM)
    MNN_LOAD_DATA_GRAPH(getSessionBindPointRequirements, vkGetDataGraphPipelineSessionBindPointRequirementsARM)
    MNN_LOAD_DATA_GRAPH(getSessionMemoryRequirements, vkGetDataGraphPipelineSessionMemoryRequirementsARM)
    MNN_LOAD_DATA_GRAPH(bindSessionMemory, vkBindDataGraphPipelineSessionMemoryARM)
    MNN_LOAD_DATA_GRAPH(cmdDispatch, vkCmdDispatchDataGraphARM)
#undef MNN_LOAD_DATA_GRAPH
    info.cmdPipelineBarrier2 =
        reinterpret_cast<PFN_vkCmdPipelineBarrier2>(vkGetDeviceProcAddr(device, "vkCmdPipelineBarrier2"));
    if (!info.cmdPipelineBarrier2) {
        info.cmdPipelineBarrier2 =
            reinterpret_cast<PFN_vkCmdPipelineBarrier2>(vkGetDeviceProcAddr(device, "vkCmdPipelineBarrier2KHR"));
    }
    info.getBufferMemoryRequirements2 = reinterpret_cast<PFN_vkGetBufferMemoryRequirements2>(
        vkGetDeviceProcAddr(device, "vkGetBufferMemoryRequirements2"));
    if (!info.getBufferMemoryRequirements2) {
        info.getBufferMemoryRequirements2 = reinterpret_cast<PFN_vkGetBufferMemoryRequirements2>(
            vkGetDeviceProcAddr(device, "vkGetBufferMemoryRequirements2KHR"));
    }
    return loaded && info.cmdPipelineBarrier2 != nullptr && info.getBufferMemoryRequirements2 != nullptr;
}
#endif

VulkanDevice::VulkanDevice(std::shared_ptr<VulkanInstance> instance)
    : mOwner(true),
      mInstance(instance),
      mQueueFamilyIndex(0),
      mPhysicalDevice(VK_NULL_HANDLE),
      mDevice(VK_NULL_HANDLE),
      mQueue(VK_NULL_HANDLE) {
    // Find one GPU to use:
    // On Android, every GPU device is equal -- supporting
    // graphics/compute/present
    // for this sample, we use the very first GPU device found on the system
    uint32_t gpuCount = 0;
    CALL_VK(mInstance->enumeratePhysicalDevices(gpuCount, nullptr));
    MNN_ASSERT(0 != gpuCount);
    std::vector<VkPhysicalDevice> tmpGpus(gpuCount);
    CALL_VK(mInstance->enumeratePhysicalDevices(gpuCount, tmpGpus.data()));
    MNN_ASSERT(nullptr != tmpGpus[0]);
    mPhysicalDevice = tmpGpus[0];

    // Set queue.
    uint32_t queueFamilyCount = 1;
    uint32_t queueFamilyIndex = 0;
    mInstance->getPhysicalDeviceQueueFamilyProperties(mPhysicalDevice, queueFamilyCount, nullptr);
    MNN_ASSERT(queueFamilyCount);
    std::vector<VkQueueFamilyProperties> queueFamilyProperties(queueFamilyCount);
    mInstance->getPhysicalDeviceQueueFamilyProperties(mPhysicalDevice, queueFamilyCount, queueFamilyProperties.data());
    for (queueFamilyIndex = 0; queueFamilyIndex < queueFamilyCount; queueFamilyIndex++) {
        if (queueFamilyProperties[queueFamilyIndex].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            break;
        }
        if (!(queueFamilyProperties[queueFamilyIndex].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            MNN_PRINT("The queue can't support graphic render\n");
        }
    }
    MNN_ASSERT(queueFamilyIndex < queueFamilyCount);
    mQueueFamilyIndex = queueFamilyIndex;
    float priorities[] = {
        1.0f,
    };
    VkDeviceQueueCreateInfo queueCreateInfo{
        /* .sType            = */ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        /* .pNext            = */ nullptr,
        /* .flags            = */ 0,
        /* .queueFamilyIndex = */ mQueueFamilyIndex,
        /* .queueCount       = */ 1,
        /* .pQueuePriorities = */ priorities,
    };

    // Set device features.
    VkPhysicalDeviceFeatures deviceFeatures{};
    deviceFeatures.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    
    VkPhysicalDeviceFeatures2 deviceFeatures2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    deviceFeatures2.features = deviceFeatures;

    void* pNextChain = nullptr;

    // Set device extensions.
    std::vector<const char*> deviceExtensions;
    std::vector<VkExtensionProperties> availableDeviceExtensions;
    {
        uint32_t extCount = 0;
        CALL_VK(vkEnumerateDeviceExtensionProperties(mPhysicalDevice, nullptr, &extCount, nullptr));
        availableDeviceExtensions.resize(extCount);
        CALL_VK(vkEnumerateDeviceExtensionProperties(mPhysicalDevice, nullptr, &extCount, availableDeviceExtensions.data()));
    }

    // Configure VK_KHR_portability_subset
    const char * portabilityExtName = "VK_KHR_portability_subset";
    if (_hasExtension(availableDeviceExtensions, portabilityExtName)) {
        deviceExtensions.push_back(portabilityExtName);
    }

    // Configure FP16
    checkFP16(availableDeviceExtensions);
    if (mFP16Info.supportFP16) {
        if (mFP16Info.FP16FromExtension) {
            deviceExtensions.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            deviceExtensions.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);

            // Chain KHR structs
            mFP16Info.enabledShaderFloat16Int8Features.pNext = pNextChain;
            pNextChain = &mFP16Info.enabledShaderFloat16Int8Features;
            
            mFP16Info.enabled16BitStorageFeatures.pNext = pNextChain;
            pNextChain = &mFP16Info.enabled16BitStorageFeatures;
        } else {
            // Chain Core structs
            mFP16Info.enabledVulkan12Features.pNext = pNextChain;
            pNextChain = &mFP16Info.enabledVulkan12Features;

            mFP16Info.enabledVulkan11Features.pNext = pNextChain;
            pNextChain = &mFP16Info.enabledVulkan11Features;
        }
    }

    // Configure coopMat
    checkCoopMat(availableDeviceExtensions);
    if (mCoopMatInfo.supportCoopMat) {
        deviceExtensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        mCoopMatInfo.enabledCoopMatFeatures.pNext = pNextChain;
        pNextChain = &mCoopMatInfo.enabledCoopMatFeatures;
    }

    auto pushExtIfMissing = [&](const char* name) {
        for (const char* e : deviceExtensions) {
            if (std::strcmp(e, name) == 0) {
                return;
            }
        }
        deviceExtensions.push_back(name);
    };

    // Configure shaderInt8 + 8-bit storage (W8A8 cooperative-matrix path).
    // Chained after FP16 so we can merge into FP16's existing feature struct
    // when both succeed via the same path.
    checkInt8(availableDeviceExtensions);
    if (mInt8Info.supportInt8) {
        if (mInt8Info.int8FromExtension) {
            pushExtIfMissing(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            pushExtIfMissing(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
            if (mFP16Info.supportFP16 && mFP16Info.FP16FromExtension) {
                // FP16 already chained ShaderFloat16Int8Features; just merge.
                mFP16Info.enabledShaderFloat16Int8Features.shaderInt8 = VK_TRUE;
            } else {
                mInt8Info.enabledShaderInt8Features.pNext = pNextChain;
                pNextChain = &mInt8Info.enabledShaderInt8Features;
            }
            mInt8Info.enabled8BitStorageFeatures.pNext = pNextChain;
            pNextChain = &mInt8Info.enabled8BitStorageFeatures;
        } else {
            if (mFP16Info.supportFP16 && !mFP16Info.FP16FromExtension) {
                mFP16Info.enabledVulkan12Features.shaderInt8 = VK_TRUE;
                mFP16Info.enabledVulkan12Features.storageBuffer8BitAccess = VK_TRUE;
            } else {
                mInt8Info.enabledVulkan12Int8Features.pNext = pNextChain;
                pNextChain = &mInt8Info.enabledVulkan12Int8Features;
            }
        }
    }

#ifdef MNN_VULKAN_NX
    // Separate enable structs avoid accidentally enabling unrelated queried features.
    VkPhysicalDeviceDataGraphFeaturesARM graphFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM};
    VkPhysicalDeviceTensorFeaturesARM tensorFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM};
    VkPhysicalDeviceSynchronization2Features sync2Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
    VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    const bool enableDataGraph = _queryDataGraphInfo(mInstance->get(), mPhysicalDevice, availableDeviceExtensions,
                                                     queueFamilyProperties, mDataGraphInfo, mQueueFamilyIndex);
    if (enableDataGraph) {
        queueCreateInfo.queueFamilyIndex = mQueueFamilyIndex;
        pushExtIfMissing(VK_ARM_DATA_GRAPH_EXTENSION_NAME);
        pushExtIfMissing(VK_ARM_TENSORS_EXTENSION_NAME);
        pushExtIfMissing(VK_ARM_DATA_GRAPH_INSTRUCTION_SET_TOSA_EXTENSION_NAME);
        pushExtIfMissing(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
        pushExtIfMissing(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
        pushExtIfMissing(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        maintenance5Features.maintenance5 = VK_TRUE;
        maintenance5Features.pNext = pNextChain;
        sync2Features.synchronization2 = VK_TRUE;
        sync2Features.pNext = &maintenance5Features;
        tensorFeatures.tensors = VK_TRUE;
        tensorFeatures.pNext = &sync2Features;
        graphFeatures.dataGraph = VK_TRUE;
        graphFeatures.dataGraphShaderModule = VK_TRUE;
        graphFeatures.pNext = &tensorFeatures;
        pNextChain = &graphFeatures;
        // Guard against speculative/widened tail loads crossing a 4 KB page boundary on exact-page-sized SSBOs.
        VkPhysicalDeviceFeatures supportedFeatures{};
        vkGetPhysicalDeviceFeatures(mPhysicalDevice, &supportedFeatures);
        if (supportedFeatures.robustBufferAccess) {
            deviceFeatures2.features.robustBufferAccess = VK_TRUE;
        }
    } else {
        mDataGraphInfo = {};
    }
#endif

    deviceFeatures2.pNext = pNextChain;

    // Create Device. Get Queue.
    VkDeviceCreateInfo deviceCreateInfo{
        /* .sType                   = */ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        /* .pNext                   = */ nullptr,
        /* .flags                   = */ 0,
        /* .queueCreateInfoCount    = */ 1,
        /* .pQueueCreateInfos       = */ &queueCreateInfo,
        /* .enabledLayerCount       = */ 0,
        /* .ppEnabledLayerNames     = */ nullptr,
        /* .enabledExtensionCount   = */ static_cast<uint32_t>(deviceExtensions.size()),
        /* .ppEnabledExtensionNames = */ deviceExtensions.data(),
        /* .pEnabledFeatures        = */ nullptr,
    };
    deviceCreateInfo.pNext = &deviceFeatures2;
    mDevice = VK_NULL_HANDLE;
    CALL_VK(vkCreateDevice(mPhysicalDevice, &deviceCreateInfo, nullptr, &mDevice));
    if (VK_NULL_HANDLE == mDevice) {
#ifdef MNN_VULKAN_NX
        mDataGraphInfo = {};
#endif
        MNN_ERROR("Can't create vk device\n");
        return;
    }
#ifdef MNN_VULKAN_NX
    if (enableDataGraph) {
        mDataGraphInfo.supported = _loadDataGraphFunctions(mDevice, mDataGraphInfo);
    }
#endif
    getDeviceQueue(mQueueFamilyIndex, 0, mQueue);

    // Query device properties.
    vkGetPhysicalDeviceProperties(mPhysicalDevice, &mDeviceProty);
    vkGetPhysicalDeviceMemoryProperties(mPhysicalDevice, &mMemoryProty);
    mLocalMemorySize = _getLocalMemorySize(mMemoryProty);
    mSubgroupInfo = _querySubgroupInfo(mPhysicalDevice);
#ifdef MNN_VULKAN_PRINT_EXT
    uint32_t pPropertyCount;
    vkEnumerateInstanceExtensionProperties(nullptr, &pPropertyCount, nullptr);
    std::vector<VkExtensionProperties> properties(pPropertyCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &pPropertyCount, properties.data());
    for (int i=0; i<pPropertyCount; ++i) {
      auto& p = properties[i];
      FUNC_PRINT_ALL(p.extensionName, s);
    }
    FUNC_PRINT(mDeviceProty.limits.maxComputeWorkGroupSize[0]);
    FUNC_PRINT(mDeviceProty.limits.maxComputeWorkGroupCount[0]);
    FUNC_PRINT(mDeviceProty.limits.maxComputeWorkGroupInvocations);
    FUNC_PRINT(mDeviceProty.limits.maxComputeSharedMemorySize);
    FUNC_PRINT(mLocalMemorySize);
#endif

{
    uint32_t extensionCount = 0;
    vkEnumerateDeviceExtensionProperties(mPhysicalDevice, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> extensions(extensionCount);
    vkEnumerateDeviceExtensionProperties(mPhysicalDevice, nullptr, &extensionCount, extensions.data());
}
}

VulkanDevice::VulkanDevice(std::shared_ptr<VulkanInstance> instance, VkPhysicalDevice physicalDevice, VkDevice device,
                           uint32_t queueFamilyIndex, VkQueue queue)
    : mOwner(false),
      mInstance(instance),
      mQueueFamilyIndex(queueFamilyIndex),
      mPhysicalDevice(physicalDevice),
      mDevice(device),
      mQueue(queue) {
      vkGetPhysicalDeviceProperties(mPhysicalDevice, &mDeviceProty);
      vkGetPhysicalDeviceMemoryProperties(mPhysicalDevice, &mMemoryProty);
      mLocalMemorySize = _getLocalMemorySize(mMemoryProty);
      mSubgroupInfo = _querySubgroupInfo(mPhysicalDevice);
}

VulkanDevice::~VulkanDevice() {
    if (mOwner && (VK_NULL_HANDLE != mDevice)) {
        vkDestroyDevice(mDevice, nullptr);
        mDevice = VK_NULL_HANDLE;
    }
}

void VulkanDevice::getDeviceQueue(const uint32_t familyIndex, const uint32_t queueIndex, VkQueue& queue) {
    vkGetDeviceQueue(get(), familyIndex, queueIndex, &queue);
}

const VkQueue VulkanDevice::acquireDefaultDevQueue() const {
    return mQueue;
}

const VkResult VulkanDevice::createBuffer(VkBuffer& buffer, const size_t size, const VkBufferUsageFlags usage,
                                          const VkSharingMode shared, const VkAllocationCallbacks* allocator) const {
    VkBufferCreateInfo info    = {};
    info.sType                 = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.pNext                 = nullptr;
    info.flags                 = 0;
    info.size                  = (VkDeviceSize)size;
    info.usage                 = usage;
    info.sharingMode           = shared;
    info.pQueueFamilyIndices   = &mQueueFamilyIndex;
    info.queueFamilyIndexCount = 1;
    return vkCreateBuffer(mDevice, &info, allocator, &buffer);
}

const void VulkanDevice::getBufferMemoryRequirements(VkBuffer buffer, VkMemoryRequirements& memoryRequirements) const {
    vkGetBufferMemoryRequirements(mDevice, buffer, &memoryRequirements);
}

const VkResult VulkanDevice::allocMemory(VkDeviceMemory& memory, const VkMemoryAllocateInfo& allocateInfo,
                                         const VkAllocationCallbacks* allocator) const {
    return vkAllocateMemory(mDevice, &allocateInfo, allocator, &memory);
}

const void VulkanDevice::freeMemory(const VkDeviceMemory& memory, const VkAllocationCallbacks* allocator) const {
    vkFreeMemory(mDevice, memory, allocator);
}

const VkResult VulkanDevice::mapMemory(const VkDeviceMemory memory, const VkDeviceSize offset, const VkDeviceSize size,
                                       const VkMemoryMapFlags flags, void** ppData) const {
    return vkMapMemory(mDevice, memory, offset, size, flags, ppData);
}

const void VulkanDevice::unmapMemory(const VkDeviceMemory memory) const {
    vkUnmapMemory(mDevice, memory);
}

const VkResult VulkanDevice::bindBufferMemory(const VkBuffer buffer, const VkDeviceMemory memory,
                                              const VkDeviceSize memoryOffset) const {
    return vkBindBufferMemory(mDevice, buffer, memory, memoryOffset);
}

const void VulkanDevice::destroyBuffer(const VkBuffer buffer, const VkAllocationCallbacks* allocator) const {
    vkDestroyBuffer(mDevice, buffer, allocator);
}

const VkResult VulkanDevice::flushMappedMemoryRanges(const VkMappedMemoryRange* memoryRanges,
                                                     const uint32_t memoryRangeCount) const {
    return vkFlushMappedMemoryRanges(mDevice, memoryRangeCount, memoryRanges);
}

const VkResult VulkanDevice::invalidateMappedMemoryRanges(const VkMappedMemoryRange* memoryRanges,
                                                          const uint32_t memoryRangeCount) const {
    return vkInvalidateMappedMemoryRanges(mDevice, memoryRangeCount, memoryRanges);
}

const VkResult VulkanDevice::createCommandPool(VkCommandPool& cmdPool, const VkCommandPoolCreateFlags flags,
                                               const VkAllocationCallbacks* allocator) const {
    VkCommandPoolCreateInfo cmdPoolCreateInfo{
        /* .sType            = */ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        /* .pNext            = */ nullptr,
        /* .flags            = */ flags,
        /* .queueFamilyIndex = */ mQueueFamilyIndex,
    };
    return vkCreateCommandPool(mDevice, &cmdPoolCreateInfo, allocator, &cmdPool);
}

const void VulkanDevice::destroyCommandPool(const VkCommandPool& cmdPool,
                                            const VkAllocationCallbacks* allocator) const {
    vkDestroyCommandPool(mDevice, cmdPool, allocator);
}

const VkResult VulkanDevice::allocateCommandBuffers(const VkCommandPool& cmdPool, VkCommandBuffer* cmdBuffers,
                                                    const uint32_t cmdBufferCount,
                                                    const VkCommandBufferLevel level) const {
    VkCommandBufferAllocateInfo cmdBufferCreateInfo{
        /* .sType              = */ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        /* .pNext              = */ nullptr,
        /* .commandPool        = */ cmdPool,
        /* .level              = */ level,
        /* .commandBufferCount = */ cmdBufferCount,
    };
    return vkAllocateCommandBuffers(mDevice, &cmdBufferCreateInfo, cmdBuffers);
}

const void VulkanDevice::freeCommandBuffers(const VkCommandPool& cmdPool, const VkCommandBuffer* cmdBuffers,
                                            const uint32_t cmdBufferCount) const {
    vkFreeCommandBuffers(mDevice, cmdPool, cmdBufferCount, cmdBuffers);
}

const VkResult VulkanDevice::allocateCommandBuffer(const VkCommandPool& cmdPool, VkCommandBuffer& cmdBuffer,
                                                   const VkCommandBufferLevel level) const {
    return allocateCommandBuffers(cmdPool, &cmdBuffer, 1, level);
}
const void VulkanDevice::freeCommandBuffer(const VkCommandPool& cmdPool, const VkCommandBuffer& cmdBuffer) const {
    freeCommandBuffers(cmdPool, &cmdBuffer, 1);
}

const VkResult VulkanDevice::createFence(VkFence& fence, const VkAllocationCallbacks* allocator) const {
#ifdef VK_USE_PLATFORM_WIN32_KHR
    // which one is correct on windows ?
    VkExportFenceCreateInfoKHR efci;
    // VkExportFenceWin32HandleInfoKHR efci;
    efci.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO;
    efci.pNext = NULL;
    efci.sType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_WIN32_BIT_KHR;
#else
    VkExportFenceCreateInfoKHR efci;
    efci.sType       = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO;
    efci.pNext       = NULL;
#if VK_USE_PLATFORM_ANDROID_KHR // current android only support VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT
    efci.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
#else
    efci.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
#endif
    VkFenceCreateInfo fci{
        /* .sType = */ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        /* .pNext = */ nullptr,
        /* .flags = */ 0,
    };
    return vkCreateFence(mDevice, &fci, allocator, &fence);
}

const VkResult VulkanDevice::waitForFence(const VkFence& fence, const uint64_t timeout) const {
    return waitForFences(1, &fence, VK_TRUE, timeout);
}
const VkResult VulkanDevice::waitForFences(const uint32_t fenceCount, const VkFence* fences, const VkBool32 waitAll,
                                           const uint64_t timeout) const {
    return vkWaitForFences(mDevice, fenceCount, fences, waitAll, timeout);
}

void VulkanDevice::destroyFence(const VkFence& fence, const VkAllocationCallbacks* allocator) const {
    vkDestroyFence(mDevice, fence, allocator);
}

const VkResult VulkanDevice::resetFences(const uint32_t fenceCount, const VkFence* fences) const {
    return vkResetFences(mDevice, fenceCount, fences);
}
const VkResult VulkanDevice::resetFence(const VkFence& fence) const {
    return resetFences(1, &fence);
}

const VkResult VulkanDevice::createSemaphore(VkSemaphore& semaphore, const VkAllocationCallbacks* allocator) const {
    VkSemaphoreCreateInfo semaphoreInfo = {};
    semaphoreInfo.sType                 = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphoreInfo.flags                 = 0;
    semaphoreInfo.pNext                 = nullptr;
    return vkCreateSemaphore(mDevice, &semaphoreInfo, allocator, &semaphore);
}

const void VulkanDevice::destroySemaphore(const VkSemaphore& semaphore, const VkAllocationCallbacks* allocator) const {
    vkDestroySemaphore(mDevice, semaphore, allocator);
}

const VkResult VulkanDevice::createImage(VkImage& image, const VkImageType imageType, const uint32_t width,
                                         const uint32_t height, const uint32_t depth, const VkFormat format, VkImageUsageFlags usage,
                                         const VkAllocationCallbacks* allocator) const {
    VkImageCreateInfo info = {};
    info.sType             = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType         = imageType;
    info.extent.width      = width;
    info.extent.height     = height;
    info.extent.depth      = depth;
    info.mipLevels         = 1;
    info.arrayLayers       = 1;
    info.format            = format;
    info.tiling            = VK_IMAGE_TILING_OPTIMAL;
    info.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
    info.usage             = usage;
    info.samples           = VK_SAMPLE_COUNT_1_BIT;
    info.sharingMode       = VK_SHARING_MODE_EXCLUSIVE;
    info.pNext             = nullptr;
    return vkCreateImage(mDevice, &info, allocator, &image);
}

const void VulkanDevice::destroyImage(const VkImage& image, const VkAllocationCallbacks* allocator) const {
    vkDestroyImage(mDevice, image, allocator);
}

const void VulkanDevice::getImageMemoryRequirements(const VkImage& image,
                                                    VkMemoryRequirements& memoryRequirements) const {
    vkGetImageMemoryRequirements(mDevice, image, &memoryRequirements);
}

const void VulkanDevice::bindImageMemory(const VkImage& image, const VkDeviceMemory& memory,
                                         const VkDeviceSize& memoryOffset) const {
    vkBindImageMemory(mDevice, image, memory, memoryOffset);
}

const VkResult VulkanDevice::createImageView(VkImageView& view, const VkImage& image, const VkImageViewType& viewType,
                                             const VkFormat& format, const VkAllocationCallbacks* allocator) const {
    VkImageViewCreateInfo info           = {};
    info.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.image                           = image;
    info.viewType                        = viewType;
    info.format                          = format;
    info.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    info.subresourceRange.baseMipLevel   = 0;
    info.subresourceRange.levelCount     = 1;
    info.subresourceRange.baseArrayLayer = 0;
    info.subresourceRange.layerCount     = 1;

    return vkCreateImageView(mDevice, &info, allocator, &view);
}

const void VulkanDevice::destroyImageView(const VkImageView& imageView, const VkAllocationCallbacks* allocator) const {
    vkDestroyImageView(mDevice, imageView, allocator);
}

const VkResult VulkanDevice::createSampler(VkSampler& sampler, const VkFilter& filter, const VkSamplerAddressMode& mode,
                                           const VkAllocationCallbacks* allocator) const {
    VkSamplerCreateInfo samplerInfo;
    ::memset(&samplerInfo, 0, sizeof(samplerInfo));
    samplerInfo.sType            = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter        = filter;
    samplerInfo.minFilter        = filter;
    samplerInfo.mipmapMode       = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU     = mode;
    samplerInfo.addressModeV     = mode;
    samplerInfo.addressModeW     = mode;
    samplerInfo.mipLodBias       = 0.0f;
    samplerInfo.borderColor      = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    samplerInfo.anisotropyEnable = VK_FALSE;
    samplerInfo.maxAnisotropy    = 1.0f;
    samplerInfo.compareEnable    = VK_FALSE;
    samplerInfo.minLod           = 0.0f;
    samplerInfo.maxLod           = 0.0f;
    return vkCreateSampler(mDevice, &samplerInfo, allocator, &sampler);
}

const void VulkanDevice::destroySampler(const VkSampler& sampler, const VkAllocationCallbacks* allocator) const {
    vkDestroySampler(mDevice, sampler, allocator);
}

const VkResult VulkanDevice::createPipelineCache(VkPipelineCache& pipelineCache, const VkAllocationCallbacks* allocator,
                                                 const void* initialData, size_t initialDataSize) const {
    VkPipelineCacheCreateInfo pipelineCacheInfo{
        /* .sType           = */ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        /* .pNext           = */ nullptr,
        /* .flags           = */ 0, // reserved, must be 0
        /* .initialDataSize = */ initialData ? initialDataSize : 0,
        /* .pInitialData    = */ initialData,
    };
    return vkCreatePipelineCache(mDevice, &pipelineCacheInfo, allocator, &pipelineCache);
}

const VkResult VulkanDevice::getPipelineCacheData(const VkPipelineCache& pipelineCache, size_t& dataSize,
                                                  void* data) const {
    return vkGetPipelineCacheData(mDevice, pipelineCache, &dataSize, data);
}

const void VulkanDevice::destroyPipelineCache(const VkPipelineCache& pipelineCache,
                                              const VkAllocationCallbacks* allocator) const {
    vkDestroyPipelineCache(mDevice, pipelineCache, allocator);
}

const VkResult VulkanDevice::createShaderModule(VkShaderModule& shaderModule, const size_t codeSize,
                                                const uint32_t* pCode, const VkAllocationCallbacks* allocator) const {
    VkShaderModuleCreateInfo shaderModuleCreateInfo{
        /* .sType    = */ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        /* .pNext    = */ nullptr,
        /* .flags    = */ 0,
        /* .codeSize = */ codeSize,
        /* .pCode    = */ pCode,
    };
    return vkCreateShaderModule(mDevice, &shaderModuleCreateInfo, allocator, &shaderModule);
}

const void VulkanDevice::destroyShaderModule(const VkShaderModule& shaderModule,
                                             const VkAllocationCallbacks* allocator) const {
    vkDestroyShaderModule(mDevice, shaderModule, allocator);
}

const void VulkanDevice::updateDescriptorSets(uint32_t descriptorWriteCount,
                                              const VkWriteDescriptorSet* pDescriptorWrites,
                                              uint32_t descriptorCopyCount,
                                              const VkCopyDescriptorSet* pDescriptorCopies) const {
    vkUpdateDescriptorSets(mDevice, descriptorWriteCount, pDescriptorWrites, descriptorCopyCount, pDescriptorCopies);
}

const void VulkanDevice::updateWriteDescriptorSet(const VkWriteDescriptorSet& descriptorWrite) const {
    updateDescriptorSets(1, &descriptorWrite, 0, nullptr);
}

const VkResult VulkanDevice::createDescriptorSetLayout(VkDescriptorSetLayout& setLayout, const uint32_t bindingCount,
                                                       const VkDescriptorSetLayoutBinding* bindings,
                                                       const VkAllocationCallbacks* allocator) const {
    VkDescriptorSetLayoutCreateInfo info;
    info.bindingCount = bindingCount;
    info.pBindings    = bindings;
    info.pNext        = nullptr;
    info.flags        = 0;
    info.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;

    return vkCreateDescriptorSetLayout(mDevice, &info, allocator, &setLayout);
}

const VkResult VulkanDevice::createPipelineLayout(VkPipelineLayout& pipelineLayout,
                                                  const VkDescriptorSetLayout& setLayout,
                                                  const VkAllocationCallbacks* allocator) const {
    // Always provide a push-constant range. Some shaders rely on push constants, and Vulkan requires
    // the pipeline layout to declare supported ranges for vkCmdPushConstants.
    // Vulkan spec minimum maxPushConstantsSize is 128 bytes.
    VkPushConstantRange pcRange;
    pcRange.stageFlags = VK_SHADER_STAGE_ALL;
    pcRange.offset = 0;
    pcRange.size = 128;

    VkPipelineLayoutCreateInfo layoutInfo = {};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &setLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pcRange;
    return vkCreatePipelineLayout(mDevice, &layoutInfo, allocator, &pipelineLayout);
}

const void VulkanDevice::destroyPipelineLayout(const VkPipelineLayout& pipelineLayout,
                                               const VkAllocationCallbacks* allocator) const {
    vkDestroyPipelineLayout(mDevice, pipelineLayout, allocator);
}

const VkResult VulkanDevice::createComputePipelines(VkPipeline* pipelines,
                                                    const VkComputePipelineCreateInfo* createInfos,
                                                    const uint32_t createInfoCount,
                                                    const VkPipelineCache& pipelineCache,
                                                    const VkAllocationCallbacks* allocator) const {
    return vkCreateComputePipelines(mDevice, pipelineCache, createInfoCount, createInfos, allocator, pipelines);
}

const VkResult VulkanDevice::createComputePipeline(VkPipeline& pipeline, const VkShaderModule& shaderMoule,
                                                   const VkPipelineLayout& pipelineLayout,
                                                   const VkPipelineCache& pipelineCache,
                                                   const VkSpecializationInfo* pSpecializationInfo,
                                                   const VkAllocationCallbacks* allocator) const {
    VkComputePipelineCreateInfo info;
    ::memset(&info, 0, sizeof(info));
    info.sType                     = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module              = shaderMoule;
    info.stage.pName               = "main";
    info.layout                    = pipelineLayout;
    info.stage.pSpecializationInfo = pSpecializationInfo;

    return createComputePipelines(&pipeline, &info, 1, pipelineCache, allocator);
}

const void VulkanDevice::destroyDescriptorSetLayout(const VkDescriptorSetLayout& descriptorSetLayout,
                                                    const VkAllocationCallbacks* allocator) const {
    vkDestroyDescriptorSetLayout(mDevice, descriptorSetLayout, allocator);
}
const void VulkanDevice::destroyPipeline(const VkPipeline& pipeline, const VkAllocationCallbacks* allocator) const {
    vkDestroyPipeline(mDevice, pipeline, allocator);
}

const VkResult VulkanDevice::createDescriptorPool(VkDescriptorPool& descriptorPool, const uint32_t poolSizeCount,
                                                  const VkDescriptorPoolSize* pPoolSizes, const uint32_t maxSets,
                                                  const VkAllocationCallbacks* allocator) const {
    VkDescriptorPoolCreateInfo poolInfo = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.poolSizeCount              = poolSizeCount;
    poolInfo.pPoolSizes                 = pPoolSizes;
    poolInfo.maxSets = maxSets;
    poolInfo.flags                      = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    return vkCreateDescriptorPool(mDevice, &poolInfo, allocator, &descriptorPool);
}

const VkResult VulkanDevice::allocateDescriptorSet(VkDescriptorSet& descriptorSet, const VkDescriptorPool& descPool,
                                                   const VkDescriptorSetLayout& setLayout) const {
    VkDescriptorSetAllocateInfo allocInfo;
    ::memset(&allocInfo, 0, sizeof(allocInfo));
    allocInfo.pNext              = nullptr;
    allocInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool     = descPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts        = &setLayout;
    return vkAllocateDescriptorSets(mDevice, &allocInfo, &descriptorSet);
}

const VkResult VulkanDevice::freeDescriptorSets(const VkDescriptorPool& descriptorPool,
                                                const uint32_t descriptorSetCount,
                                                const VkDescriptorSet* pDescriptorSets) const {
    return vkFreeDescriptorSets(mDevice, descriptorPool, descriptorSetCount, pDescriptorSets);
}

const void VulkanDevice::destroyDescriptorPool(const VkDescriptorPool& descriptorPool,
                                               const VkAllocationCallbacks* allocator) const {
    vkDestroyDescriptorPool(mDevice, descriptorPool, allocator);
}

void VulkanDevice::checkFP16(const std::vector<VkExtensionProperties>& availableExts) {
    mFP16Info.supportFP16 = false;
    mFP16Info.FP16FromExtension = false;
    mFP16Info.enabledVulkan11Features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    mFP16Info.enabledVulkan12Features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    mFP16Info.enabledShaderFloat16Int8Features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    mFP16Info.enabled16BitStorageFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};

    VkInstance instance = mInstance->get();
    auto getFeatures2 =
        (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2");
    if (!getFeatures2) {
        getFeatures2 =
            (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2KHR");
    }
    if (!getFeatures2) {
        return;
    }

    // 1. Try Vulkan 1.2 Core approach
    {
        VkPhysicalDeviceVulkan11Features vk11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features vk12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        vk12.pNext = &vk11;

        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &vk12;
        getFeatures2(mPhysicalDevice, &features2);

        if (vk12.shaderFloat16 == VK_TRUE && vk11.storageBuffer16BitAccess == VK_TRUE) {
            mFP16Info.supportFP16 = true;
            mFP16Info.enabledVulkan12Features.shaderFloat16 = VK_TRUE;
            mFP16Info.enabledVulkan11Features.storageBuffer16BitAccess = VK_TRUE;
            return;
        }
    }

    // 2. Try KHR Extension approach
    {
        if (!_hasExtension(availableExts, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) ||
            !_hasExtension(availableExts, VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) {
            return;
        }

        VkPhysicalDeviceShaderFloat16Int8Features khrFloat16 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice16BitStorageFeatures khrStorage = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        khrFloat16.pNext = &khrStorage;

        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &khrFloat16;
        getFeatures2(mPhysicalDevice, &features2);

        if (khrFloat16.shaderFloat16 == VK_TRUE && khrStorage.storageBuffer16BitAccess == VK_TRUE) {
            mFP16Info.supportFP16 = true;
            mFP16Info.FP16FromExtension = true;
            mFP16Info.enabledShaderFloat16Int8Features.shaderFloat16 = VK_TRUE;
            mFP16Info.enabled16BitStorageFeatures.storageBuffer16BitAccess = VK_TRUE;
            return;
        }
    }
}

void VulkanDevice::checkCoopMat(const std::vector<VkExtensionProperties>& availableExts) {
    mCoopMatInfo.supportCoopMat = false;
    mCoopMatInfo.enabledCoopMatFeatures = {};
    mCoopMatInfo.enabledCoopMatFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    mCoopMatInfo.fp32CoopMatShape.clear();
    mCoopMatInfo.fp16CoopMatShape.clear();
    mCoopMatInfo.selectedFP32CoopMatShape.clear();
    mCoopMatInfo.selectedFP16CoopMatShape.clear();
    mCoopMatInfo.supportS8S8S32 = false;
    mCoopMatInfo.s8CoopMatShape.clear();
    mCoopMatInfo.selectedS8CoopMatShape.clear();

    VkInstance instance = mInstance->get();
    auto getFeatures2 =
        (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2");
    if (!getFeatures2) {
        getFeatures2 =
            (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2KHR");
    }
    if (!getFeatures2) {
        return;
    }

    if (!_hasExtension(availableExts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        return;
    }

    // 2. Check Feature
    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features2.pNext = &mCoopMatInfo.enabledCoopMatFeatures;
    
    getFeatures2(mPhysicalDevice, &features2);

    if (mCoopMatInfo.enabledCoopMatFeatures.cooperativeMatrix != VK_TRUE) return;

    // 3. Query Properties (Shapes)
    auto fpGetCoopMat = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));

    if (!fpGetCoopMat) return;

    uint32_t propCount = 0;
    if (fpGetCoopMat(mPhysicalDevice, &propCount, nullptr) != VK_SUCCESS || propCount == 0) return;

    std::vector<VkCooperativeMatrixPropertiesKHR> props(propCount);
    for (auto& p : props) {
        p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        p.pNext = nullptr;
    }
    fpGetCoopMat(mPhysicalDevice, &propCount, props.data());

    uint32_t maxFP16Size = 0;
    uint32_t maxFP32Size = 0;
    uint32_t maxS8Size = 0;

    for (const auto & p : props) {
        if (p.scope != VK_SCOPE_SUBGROUP_KHR || p.saturatingAccumulation != VK_FALSE) continue;

        bool isFP16 = (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR);
        bool isFP32 = (p.AType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.BType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR);
        bool isS8S8S32 = (p.AType == VK_COMPONENT_TYPE_SINT8_KHR && p.BType == VK_COMPONENT_TYPE_SINT8_KHR && p.CType == VK_COMPONENT_TYPE_SINT32_KHR && p.ResultType == VK_COMPONENT_TYPE_SINT32_KHR);

        uint32_t size = p.MSize * p.NSize * p.KSize;

        if (isFP16) {
            mCoopMatInfo.fp16CoopMatShape.push_back({p.MSize, p.NSize, p.KSize});
            if (size > maxFP16Size) {
                maxFP16Size = size;
                mCoopMatInfo.selectedFP16CoopMatShape = {p.MSize, p.NSize, p.KSize};
            }
        }
        if (isFP32) {
            mCoopMatInfo.fp32CoopMatShape.push_back({p.MSize, p.NSize, p.KSize});
            if (size > maxFP32Size) {
                maxFP32Size = size;
                mCoopMatInfo.selectedFP32CoopMatShape = {p.MSize, p.NSize, p.KSize};
            }
        }
        if (isS8S8S32) {
            mCoopMatInfo.s8CoopMatShape.push_back({p.MSize, p.NSize, p.KSize});
            if (size > maxS8Size) {
                maxS8Size = size;
                mCoopMatInfo.selectedS8CoopMatShape = {p.MSize, p.NSize, p.KSize};
            }
        }
    }

    mCoopMatInfo.supportCoopMat = true;
    mCoopMatInfo.supportS8S8S32 = !mCoopMatInfo.s8CoopMatShape.empty();
}

void VulkanDevice::checkInt8(const std::vector<VkExtensionProperties>& availableExts) {
    mInt8Info.supportInt8 = false;
    mInt8Info.int8FromExtension = false;
    mInt8Info.enabledShaderInt8Features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    mInt8Info.enabled8BitStorageFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
    mInt8Info.enabledVulkan12Int8Features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};

    VkInstance instance = mInstance->get();
    auto getFeatures2 =
        (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2");
    if (!getFeatures2) {
        getFeatures2 =
            (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2KHR");
    }
    if (!getFeatures2) {
        return;
    }

    // 1. Vulkan 1.2 core path
    {
        VkPhysicalDeviceVulkan12Features vk12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &vk12;
        getFeatures2(mPhysicalDevice, &features2);
        if (vk12.shaderInt8 == VK_TRUE && vk12.storageBuffer8BitAccess == VK_TRUE) {
            mInt8Info.supportInt8 = true;
            mInt8Info.enabledVulkan12Int8Features.shaderInt8 = VK_TRUE;
            mInt8Info.enabledVulkan12Int8Features.storageBuffer8BitAccess = VK_TRUE;
            return;
        }
    }

    // 2. KHR extension path
    {
        if (!_hasExtension(availableExts, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) ||
            !_hasExtension(availableExts, VK_KHR_8BIT_STORAGE_EXTENSION_NAME)) {
            return;
        }

        VkPhysicalDeviceShaderFloat16Int8Features khrFloat16Int8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice8BitStorageFeatures khr8Bit = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
        khrFloat16Int8.pNext = &khr8Bit;

        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &khrFloat16Int8;
        getFeatures2(mPhysicalDevice, &features2);

        if (khrFloat16Int8.shaderInt8 == VK_TRUE && khr8Bit.storageBuffer8BitAccess == VK_TRUE) {
            mInt8Info.supportInt8 = true;
            mInt8Info.int8FromExtension = true;
            mInt8Info.enabledShaderInt8Features.shaderInt8 = VK_TRUE;
            mInt8Info.enabled8BitStorageFeatures.storageBuffer8BitAccess = VK_TRUE;
            return;
        }
    }
}

} // namespace MNN
