//
//  VulkanBackend.cpp
//  MNN
//
//  Created by MNN on 2019/01/31.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "VulkanBackend.hpp"
#include <algorithm>
#include "core/Command.hpp"
#include "core/Execution.hpp"
#include "core/Macro.h"
#include <MNN/Tensor.hpp>
#include "core/TensorUtils.hpp"
#include "component/VulkanDevice.hpp"
#include "component/VulkanInstance.hpp"
#include "execution/VulkanBasicExecution.hpp"
//#define MNN_OPEN_TIME_TRACE
#include <MNN/AutoTime.hpp>
// #define MNN_OP_SUPPORT_LOG

#ifdef ENABLE_VULKAN_TIME_PROFILE
#include <chrono>
#endif
//#define MNN_VULKAN_DUMP_MEMORY_USAGE


namespace MNN {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
void registerVulkanIndexedLinearCreator();
void registerVulkanSparseAttentionIndexer();
void registerVulkanRoPECreator();
void registerVulkanHyperConnection();
#endif

static std::map<OpType, VulkanBackend::Creator*>* gCreator = nullptr;

// Creator
static inline std::map<OpType, VulkanBackend::Creator*>* getCreatorMap() {
    if (nullptr == gCreator) {
        gCreator = new std::map<OpType, VulkanBackend::Creator*>();
    }
    return gCreator;
}

template<typename T0, typename T1>
void _copy(const T0* src, T1* dst, size_t size) {
    for (int i=0; i<size; ++i) {
        dst[i] = src[i];
    }
}

#ifndef MNN_USE_ARMV82

void _VKFloatToHalf(const float* src, int16_t* dst, size_t size) {
    for (size_t i = 0; i < size; i++) {
        ((half_float::half *)dst)[i] = (half_float::half)(src[i]);
    }
    return;
}

void _VKHalfToFloat(const int16_t* src, float* dst, size_t size) {
    const size_t batchSize = 8;
    std::vector<half_float::half> halfBatch(batchSize);

    for (size_t i = 0; i < size; i += batchSize) {
        size_t currentBatchSize = std::min(batchSize, size - i);

        ::memcpy(halfBatch.data(), &(src[i]), currentBatchSize * sizeof(int16_t));

        for (size_t j = 0; j < currentBatchSize; ++j) {
            dst[i + j] = static_cast<float>(halfBatch[j]);
        }
    }

    return;
}

#endif

static void _copyBufferToTensor(const Tensor* dest, const VulkanBuffer* source, size_t offset, bool half2float = false) {
    auto sourcePtr   = (const float*)source->map(offset);
    if (half2float) {
        auto dstPtr = dest->host<float>();
        auto elementCount = static_cast<size_t>(dest->elementSize());
        HALF_TO_FLOAT(reinterpret_cast<const int16_t*>(sourcePtr), dstPtr, elementCount);
    } else {
        ::memcpy(dest->host<float>(), sourcePtr, dest->usize());
    }
    source->unmap();
}

static void _copyTensorToBuffer(const Tensor* source, const VulkanBuffer* dest, size_t offset, bool float2half = false) {
    auto destPtr = reinterpret_cast<uint8_t*>(dest->map(offset));
    if (float2half) {
        auto srcPtr = source->host<float>();
        auto elementCount = static_cast<size_t>(source->elementSize());
        FLOAT_TO_HALF(srcPtr, reinterpret_cast<int16_t*>(destPtr), elementCount);
    } else {
        ::memcpy(destPtr, source->host<float>(), source->usize());
    }
    dest->unmap();
}

VulkanBackend::VulkanBackend(const VulkanRuntime* runtime) : Backend(MNN_FORWARD_VULKAN) {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    registerVulkanIndexedLinearCreator();
    registerVulkanSparseAttentionIndexer();
    registerVulkanRoPECreator();
    registerVulkanHyperConnection();
#endif
    mRuntime = runtime;
    mDirect = (mRuntime->mGpuMode & MNNGpuMode::MNN_GPU_RECORD_BATCH) == 0;
    mUseFP16 = (mRuntime->mPrecision != BackendConfig::Precision_High && mRuntime->mDevice->getFP16Support());
    std::shared_ptr<BufferAllocator::Allocator> allocReal = BufferAllocator::Allocator::createRecurse(runtime->mBufferPool.get());
    mDynamicBufferPool.resize(2);
    mDynamicBufferPool[0].reset(new EagerBufferAllocator(allocReal, mRuntime->mDevice->proty().limits.nonCoherentAtomSize));
    mCurrentDynamicBufferPool = mDynamicBufferPool[0].get();

    auto& dev              = device();
    mFence                 = std::make_shared<VulkanFence>(dev);
#ifdef ENABLE_VULKAN_TIME_PROFILE
    mTimeProfiler = std::make_shared<VulkanTimeProfiler>(dev);
#endif
    std::string deviceName = dev.proty().deviceName;
    if(deviceName.find("Apple") != std::string::npos){
        mUseAutoTune = false;
    }
    mCmdBufferForCopy.reset(runtime->mCmdPool->allocBuffer());
}

VulkanBackend::~VulkanBackend() {
    /*keep release order*/
    mCmdBuffers.clear();
    mFence = nullptr;
}
void VulkanBackend::pushCommand(VkCommandBuffer buffer) const {
    mCmdBuffers.emplace_back(buffer);
}

const VulkanPipeline* VulkanBackend::getPipeline(const std::string& key, const std::vector<VkDescriptorType>& types,
                                                 const std::vector<uint32_t>& localSize,
                                                 const std::vector<uint32_t>& specConstants) const {
    return mRuntime->mPipelineFactory->getPipeline(key, types, localSize, specConstants);
}

SharedPtr<VulkanPipeline> VulkanBackend::getPrivatePipeline(const std::string& key, const std::vector<VkDescriptorType>& types, const std::vector<uint32_t>& specConstants) {
    return mRuntime->mPipelineFactory->getPrivatePipeline(key, types, specConstants);
}

void VulkanBackend::onResizeBegin() {
#ifdef ENABLE_VULKAN_TIME_PROFILE
    if (mTimeProfiler) {
        mTimeProfiler->reset();
    }
#endif
    mPendingOps.clear();
    invalidateNxQuantCache();
}
void VulkanBackend::onReallocResizeBegin() {
    mPendingOps.clear();
    invalidateNxQuantCache();
}
ErrorCode VulkanBackend::onResizeEnd() {
    mPendingOps.clear();
    mHostBuffer.reset();
    invalidateNxQuantCache();
    return NO_ERROR;
}

#ifdef MNN_VULKAN_NX
void VulkanBackend::invalidateNxQuantIfWritten(const std::vector<Tensor*>& outputs) {
    if (!mNxQuantCache.valid) {
        return;
    }
    for (auto* out : outputs) {
        if (nullptr == out || out->deviceId() == 0) {
            invalidateNxQuantCache();
            return;
        }
        const auto buf = getTensorBuffer(out);
        if (nullptr == buf.first || !buf.first->valid()) {
            invalidateNxQuantCache();
            return;
        }
        if (buf.first->buffer() != mNxQuantCache.inputBuffer) {
            continue;
        }
        const VkDeviceSize outSize = getTensorSize(out);
        if (outSize == 0 || (buf.second < mNxQuantCache.inputOffset + mNxQuantCache.inputBytes &&
                             mNxQuantCache.inputOffset < buf.second + outSize)) {
            invalidateNxQuantCache();
            return;
        }
    }
}
#endif

ErrorCode VulkanBackend::onResizeEnd(const std::vector<Command*>& commands) {
    if (mPendingOps.empty()) {
        return onResizeEnd();
    }
    // Pipeline has recycled graph tensors by now. Encoder scratch must not alias their bindings.
    auto graphPool = mCurrentDynamicBufferPool;
    auto& workspace = mWorkspace[graphPool == mDynamicBufferPool[1].get()];
    if (!workspace) {
        auto parent = BufferAllocator::Allocator::createRecurse(mRuntime->mBufferPool.get());
        workspace.reset(new EagerBufferAllocator(parent, device().proty().limits.nonCoherentAtomSize));
    }
    mCurrentDynamicBufferPool = workspace.get();
    auto code = _recordSegments(commands);
    mCurrentDynamicBufferPool = graphPool;
    onResizeEnd();
    return code;
}

ErrorCode VulkanBackend::_recordSegments(const std::vector<Command*>& commands) {
    invalidateNxQuantCache();
    std::shared_ptr<VulkanCommandPool::Buffer> segment;
    VulkanBasicExecutionInDirect* last = nullptr;
    int count = 0;
    auto seal = [&]() {
        if (segment) {
            segment->end();
            last->mSegment = std::move(segment);
            count = 0;
        }
    };
    size_t next = 0;
    std::shared_ptr<Execution> previous;
    for (auto cmd : commands) {
        // Copy wrappers can have this backend too. Only merge consecutive registered executions.
        if (next == mPendingOps.size() || cmd->execution.get() != mPendingOps[next]) {
            seal();
            invalidateNxQuantCache();
            previous.reset();
            continue;
        }
        auto op = mPendingOps[next++];
        // A fixed resize lists one group at a time. Only join neighbors from the full plan.
        if (!mDynamicBufferPool[1]) {
            op->mPrevious = previous;
        } else if (op->mPrevious.lock() != previous) {
            seal();
            invalidateNxQuantCache();
        }
        if (!segment) {
            segment.reset(getPool().allocBuffer());
            segment->begin(0);
        }
        auto code = op->record(cmd->workInputs, cmd->workOutputs, segment.get());
        if (code != NO_ERROR) {
            segment->end();
            return code;
        }
        last = op;
        previous = cmd->execution;
        if (++count >= kIndirectSegmentOpLimit) {
            seal();
        }
    }
    seal();
    return next == mPendingOps.size() ? NO_ERROR : INVALID_VALUE;
}

class VulkanMemRelease : public Backend::MemObj {
public:
    VulkanMemRelease(VulkanBackend* backend, BufferAllocator* allocator, MemChunk points, int size) {
#ifdef MNN_VULKAN_NX
        mBackend = backend;
#else
        (void)backend;
#endif
        mPoint = std::move(points);
        mAllocator = allocator;
        mSize = size;
    }
    virtual ~ VulkanMemRelease() {
#ifdef MNN_VULKAN_NX
        if (nullptr != mBackend) {
            const auto& cache = mBackend->nxQuantCache();
            auto vkBuf = reinterpret_cast<const VulkanBuffer*>(mPoint.first);
            if (cache.valid && nullptr != vkBuf && vkBuf->buffer() == cache.inputBuffer) {
                const VkDeviceSize off = static_cast<VkDeviceSize>(mPoint.second);
                const VkDeviceSize sz = static_cast<VkDeviceSize>(mSize > 0 ? mSize : 0);
                if (sz == 0 || (off < cache.inputOffset + cache.inputBytes && cache.inputOffset < off + sz)) {
                    mBackend->invalidateNxQuantCache();
                }
            }
        }
#endif
        mAllocator->free(mPoint);
    }
    inline int getSize() const {
        return mSize;
    }
    inline MemChunk points() const {
        return mPoint;
    }
private:
#ifdef MNN_VULKAN_NX
    VulkanBackend* mBackend;
#endif
    BufferAllocator* mAllocator;
    MemChunk mPoint;
    int mSize;
};
VULKAN_TENSOR VulkanBackend::getBuffer(const Tensor* tensor) const {
    auto b = getTensorBuffer(tensor);
    return std::make_tuple(b.first->buffer(), getTensorSize(tensor), b.second);
}

std::pair<const VulkanBuffer*, size_t> VulkanBackend::getTensorBuffer(const Tensor* tensor) const {
    auto mem = (VulkanBuffer*)(tensor->deviceId());
    MNN_ASSERT(nullptr != mem);
    return std::make_pair(mem, TensorUtils::getDescribeOrigin(tensor)->offset);
}

size_t VulkanBackend::getTensorSize(const Tensor* tensor) const {
    size_t alignElementSize = (size_t) UP_DIV(tensor->elementSize(), 4) * 4;
    size_t bytes = ((tensor->getType().code == halide_type_float) && mUseFP16) ? sizeof(uint16_t) : sizeof(float);
    size_t size = alignElementSize * bytes;
    return size;
}

Backend::MemObj* VulkanBackend::onAcquire(const Tensor* tensor, StorageType storageType) {
    MNN_ASSERT(tensor->getType().code == halide_type_float || tensor->getType().code == halide_type_int);
    //FUNC_PRINT_ALL(tensor, p);
    auto alignSize = getTensorSize(tensor);
    auto MTensor     = const_cast<Tensor*>(tensor);
    auto des = TensorUtils::getDescribeOrigin(tensor);
    if (Backend::STATIC == storageType) {
        auto newBuffer = mRuntime->mBufferPool->alloc(alignSize);
        if (nullptr == newBuffer.first) {
            MNN_ERROR("Vulkan alloc static buffer failed, size=%zu\n", alignSize);
            return nullptr;
        }
        auto mem = new VulkanMemRelease(nullptr, mRuntime->mBufferPool.get(), newBuffer, alignSize);
        MTensor->buffer().device = (uint64_t)(newBuffer.first);
        des->offset = newBuffer.second;
        invalidateNxQuantIfWritten({MTensor});
        return mem;
    }
    bool seperate  = storageType == Backend::DYNAMIC_SEPERATE;
    auto newBuffer = mCurrentDynamicBufferPool->alloc(alignSize, seperate);
    if (nullptr == newBuffer.first) {
        MNN_ERROR("Vulkan alloc dynamic buffer failed, size=%zu\n", alignSize);
        return nullptr;
    }
    auto mem = new VulkanMemRelease(this, mCurrentDynamicBufferPool, newBuffer, alignSize);
    MTensor->buffer().device = (uint64_t)(newBuffer.first);
    des->offset = newBuffer.second;
    invalidateNxQuantIfWritten({MTensor});
    return mem;
}
bool VulkanBackend::onSelectDynamicAllocator(int index, int maxIndex) {
    if (maxIndex > 2 || index >= 2 || index < 0) {
        return false;
    }
    if (mDynamicBufferPool[1].get() == nullptr) {
        std::shared_ptr<BufferAllocator::Allocator> allocReal = BufferAllocator::Allocator::createRecurse(mRuntime->mBufferPool.get());
        mDynamicBufferPool[1].reset(new EagerBufferAllocator(allocReal, mRuntime->mDevice->proty().limits.nonCoherentAtomSize));
    }
    mCurrentDynamicBufferPool = mDynamicBufferPool[index].get();
    return true;
}

std::shared_ptr<VulkanBuffer> VulkanBackend::allocUniform(const void* src, int size) {
    auto rt = const_cast<VulkanRuntime*>(mRuntime);
    return rt->allocUniform(src, size);
}
void VulkanBackend::recycleUniform(std::shared_ptr<VulkanBuffer> buffer) {
    auto rt = const_cast<VulkanRuntime*>(mRuntime);
    rt->recycleUniform(buffer);
}

bool VulkanBackend::onClearBuffer() {
    mCurrentDynamicBufferPool->release(false);
    mPendingOps.clear();
    invalidateNxQuantCache();
    if (mWorkspace[0]) {
        mWorkspace[0]->release(false);
    }
    return true;
}
Execution* VulkanBackend::onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                   const MNN::Op* op) {
    auto creator = getCreatorMap();
    auto iter    = creator->find(op->type());
    std::string name = "";
    if (nullptr != op->name()) {
        name = op->name()->str();
    }
    if (iter == creator->end()) {
#ifdef MNN_OP_SUPPORT_LOG
        MNN_PRINT("Vulkan don't support %d, %s: %s\n", op->type(), EnumNameOpType(op->type()),
                name.c_str());
#endif
        return nullptr;
    }
    std::shared_ptr<VulkanBasicExecution> originExecution ((VulkanBasicExecution*)iter->second->onCreate(inputs, outputs, op, this));
    if (nullptr == originExecution) {
#ifdef MNN_OP_SUPPORT_LOG
        MNN_ERROR("Vulkan don't support for %s, type=%s, Special case\n", name.c_str(), EnumNameOpType(op->type()));
#endif
        return nullptr;
    }

#ifdef ENABLE_VULKAN_TIME_PROFILE
    originExecution->setName(EnumNameOpType(op->type()));
#endif

    // Execute-time encoders own their command buffer. In batch mode this also
    // ends the preceding segment before onBeforeExecute can flush a cache copy.
    if (mDirect || originExecution->encodeOnExecute()) {
        return new VulkanBasicExecutionDirect(originExecution);
    }
    return new VulkanBasicExecutionInDirect(originExecution);
}

void VulkanBackend::onExecuteBegin() const {
    invalidateNxQuantCache();
#ifdef ENABLE_VULKAN_TIME_PROFILE
    if (mTimeProfiler) {
        mTimeProfiler->markDynamicScopes();
    }
#endif
}

void VulkanBackend::onExecuteEnd() const {
#ifdef ENABLE_VULKAN_TIME_PROFILE
    auto startTime = std::chrono::high_resolution_clock::now();
    _finish();
    auto endTime = std::chrono::high_resolution_clock::now();
    float totalTime = std::chrono::duration_cast<std::chrono::nanoseconds>(endTime - startTime).count() / (1e6f);
    if (mTimeProfiler) {
        // Store Execution-level GPU time so callers can query it via
        // Runtime::onGetLastGpuTimeMs() without parsing printed output.
        mRuntime->mLastGpuTimeMs = mTimeProfiler->getTotalTime(VulkanTimeProfiler::Kind::Execution);

#ifndef MNN_GPU_PROFILE_SILENT
        MNN_PRINT("\n=============== Vulkan Time Profiling (Begin) ===============\n");
        mTimeProfiler->printTimeProfile();
        MNN_PRINT("Total time calculated by CPU is %6.2f ms.\n", totalTime);
        MNN_PRINT("\n================ Vulkan Time Profiling (End) ================\n");
#endif
        mTimeProfiler->resetDynamicScopes();
    }
#else
    _finish();
#endif
}

void VulkanBackend::finish() {
    _finish();
}

void VulkanBackend::_finish() const {
    if (mCmdBuffers.empty()) {
        return;
    }
    constexpr size_t kAdrenoSubmitCBLimit = 128;
    const size_t commandBufferCount       = mCmdBuffers.size();
    size_t submitCBLimit                  = commandBufferCount;
    if (gpuType() == VulkanRuntime::ADRENO) {
        submitCBLimit = std::max<size_t>(1, mDirect ? kAdrenoSubmitCBLimit
                                                    : kAdrenoSubmitCBLimit / kIndirectSegmentOpLimit);
    }
    const auto queue = device().acquireDefaultDevQueue();
    for (size_t begin = 0; begin < commandBufferCount; begin += submitCBLimit) {
        const size_t count      = std::min(submitCBLimit, commandBufferCount - begin);
        const bool isLastSubmit = begin + count == commandBufferCount;
        VkSubmitInfo submit_info = {/* .sType                = */ VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                    /* .pNext                = */ nullptr,
                                    /* .waitSemaphoreCount   = */ 0,
                                    /* .pWaitSemaphores      = */ nullptr,
                                    /* .pWaitDstStageMask    = */ nullptr,
                                    /* .commandBufferCount   = */ (uint32_t)count,
                                    /* .pCommandBuffers      = */ mCmdBuffers.data() + begin,
                                    /* .signalSemaphoreCount = */ 0,
                                    /* .pSignalSemaphores    = */ nullptr};
        auto fenceReal = isLastSubmit ? mFence->get() : VK_NULL_HANDLE;
        if (isLastSubmit) {
            mFence->reset();
        }
        CALL_VK(vkQueueSubmit(queue, 1, &submit_info, fenceReal));
        if (isLastSubmit) {
            auto res = mFence->wait();
            MNN_VK_CHECK(res);
        }
    }
    mCmdBuffers.clear();
}

const VulkanDevice& VulkanBackend::device() const {
    return (* mRuntime->mDevice);
}
const VulkanPipelineFactory* VulkanBackend::getPipelineFactory() const {
    return mRuntime->mPipelineFactory.get();
}

static Tensor::DimensionType _convert(MNN_DATA_FORMAT format) {
    switch (format) {
        case MNN_DATA_FORMAT_NCHW:
            return Tensor::CAFFE;
        case MNN_DATA_FORMAT_NC4HW4:
            return Tensor::CAFFE_C4;
        case MNN_DATA_FORMAT_NHWC:
            return Tensor::TENSORFLOW;
        default:
            break;
    }
    return Tensor::CAFFE;
}
std::shared_ptr<VulkanBuffer> VulkanBackend::createHostBuffer(size_t size) const {
    std::shared_ptr<VulkanBuffer> res;
    res.reset(new VulkanBuffer(*mRuntime->mMemoryPool, false, size, nullptr, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
    return res;
}

void VulkanBackend::copyGPUToGPUBuffer(VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size, VkDeviceSize srcOffset, VkDeviceSize dstOffset) const {
    auto cmdbuffer = mCmdBufferForCopy;
    cmdbuffer->begin(0);
    VkBufferCopy bufferCopy;
    bufferCopy.size = size;
    bufferCopy.dstOffset = dstOffset;
    bufferCopy.srcOffset = srcOffset;
    vkCmdCopyBuffer(cmdbuffer->get(), srcBuffer, dstBuffer,
                    1, &bufferCopy);
    cmdbuffer->end();
    pushCommand(cmdbuffer->get());
    _finish();
}

void VulkanBackend::copyGPUToGPUBufferRegions(VkBuffer srcBuffer, VkBuffer dstBuffer, const VkBufferCopy* regions,
                                              uint32_t regionCount) const {
    if (regionCount == 0 || regions == nullptr) {
        return;
    }
    auto cmdbuffer = mCmdBufferForCopy;
    cmdbuffer->begin(0);
    vkCmdCopyBuffer(cmdbuffer->get(), srcBuffer, dstBuffer, regionCount, regions);
    cmdbuffer->end();
    pushCommand(cmdbuffer->get());
    _finish();
}

void VulkanBackend::copyToGPUBuffer(const void* src, VkBuffer buffer, VkDeviceSize size, VkDeviceSize offset) const {
    _requireHostBuffer(size);
    ::memcpy(mHostBuffer->map(), src, size);
    mHostBuffer->unmap();
    copyGPUToGPUBuffer(mHostBuffer->buffer(), buffer, size, 0, offset);
}
void VulkanBackend::_requireHostBuffer(size_t size) const {
    _finish();
    if (nullptr == mHostBuffer || mHostBuffer->size() < size) {
        mHostBuffer = createHostBuffer(size);
    }
}

void VulkanBackend::onCopyBuffer(const Tensor* srcTensor, const Tensor* dstTensor) const {
#ifdef MNN_VULKAN_DEBUG
    AUTOTIME;
    MNN_PRINT("Src: ");
    for (int i=0; i<srcTensor->dimensions(); ++i) {
        MNN_PRINT("%d , ", srcTensor->length(i));
    }
    MNN_PRINT("\n");
    MNN_PRINT("Dst: ");
    for (int i=0; i<dstTensor->dimensions(); ++i) {
        MNN_PRINT("%d , ", dstTensor->length(i));
    }
    MNN_PRINT("\n");
#endif

    auto calculateCpSize = [this] (const Tensor* tensor) -> size_t {
            size_t eleSize = (size_t) tensor->elementSize();
            return (tensor->getType().code == halide_type_float && this->mUseFP16) ?
                (eleSize * sizeof(uint16_t)) :
                (eleSize * sizeof(float));
        };

    std::shared_ptr<Tensor> tempTensor;
    invalidateNxQuantCache();
    if (srcTensor->host<float>() != nullptr) {
        _finish();
        auto format = TensorUtils::getDescribe(dstTensor)->dimensionFormat;
        auto buffer = reinterpret_cast<VulkanBuffer*>(dstTensor->deviceId());
        auto offset = TensorUtils::getDescribeOrigin(dstTensor)->offset;
        // host->gpu
        if(format != TensorUtils::getDescribe(srcTensor)->dimensionFormat) {
            tempTensor.reset(Tensor::create(dstTensor->shape(), dstTensor->getType(), nullptr, _convert(format)));
            MNNCPUCopyBuffer(srcTensor, tempTensor.get());
            srcTensor = tempTensor.get();
        }
        size_t cpSize = calculateCpSize(srcTensor);
        _requireHostBuffer(cpSize);
        _copyTensorToBuffer(srcTensor, mHostBuffer.get(), 0, srcTensor->getType().code == halide_type_float && mUseFP16);
        auto cmdbuffer = mCmdBufferForCopy;
        cmdbuffer->begin(0);
        VkBufferCopy bufferCopy;
        bufferCopy.size = cpSize;
        bufferCopy.dstOffset = offset;
        bufferCopy.srcOffset = 0;
        vkCmdCopyBuffer(cmdbuffer->get(), mHostBuffer->buffer(), buffer->buffer(),
                        1, &bufferCopy);
        cmdbuffer->end();
        pushCommand(cmdbuffer->get());
        _finish();
    } else if (dstTensor->host<float>() != nullptr) {
        // gpu->host
        _finish();
        auto format = TensorUtils::getDescribe(dstTensor)->dimensionFormat;
        if (format != TensorUtils::getDescribe(srcTensor)->dimensionFormat) {
            tempTensor.reset(Tensor::create(srcTensor->shape(), dstTensor->getType(), nullptr, _convert(TensorUtils::getDescribe(srcTensor)->dimensionFormat)), [dstTensor](void* t) {
                Tensor* temp = (Tensor*)t;
                MNNCPUCopyBuffer(temp, dstTensor);
                delete temp;
            });
            dstTensor = tempTensor.get();
        }
        size_t cpSize = calculateCpSize(dstTensor);
        _requireHostBuffer(cpSize);
        auto buffer = reinterpret_cast<VulkanBuffer*>(srcTensor->deviceId());
        auto offset = TensorUtils::getDescribeOrigin(srcTensor)->offset;
        auto cmdbuffer = mCmdBufferForCopy;
        cmdbuffer->begin(0);
        VkBufferCopy bufferCopy;
        bufferCopy.size = cpSize;
        bufferCopy.dstOffset = 0;
        bufferCopy.srcOffset = offset;
        vkCmdCopyBuffer(cmdbuffer->get(), buffer->buffer(), mHostBuffer->buffer(),
                        1, &bufferCopy);
        cmdbuffer->end();
        pushCommand(cmdbuffer->get());
        _finish();
        _copyBufferToTensor(dstTensor, mHostBuffer.get(), 0, dstTensor->getType().code == halide_type_float && mUseFP16);
    } else if (srcTensor->deviceId() != 0 && dstTensor->deviceId() != 0) {
        // gpu->gpu
        auto format = TensorUtils::getDescribe(dstTensor)->dimensionFormat;
        MNN_ASSERT(format == TensorUtils::getDescribe(srcTensor)->dimensionFormat);
        std::shared_ptr<VulkanCommandPool::Buffer> buffer( mRuntime->mCmdPool->allocBuffer());
        buffer->begin(0);
        VkBufferCopy bufferCopy;
        size_t cpSize = calculateCpSize(srcTensor);
        bufferCopy.size = cpSize;
        bufferCopy.dstOffset = TensorUtils::getDescribeOrigin(dstTensor)->offset;
        bufferCopy.srcOffset = TensorUtils::getDescribeOrigin(srcTensor)->offset;
        vkCmdCopyBuffer(buffer->get(), reinterpret_cast<VulkanBuffer*>(srcTensor->deviceId())->buffer(), reinterpret_cast<VulkanBuffer*>(dstTensor->deviceId())->buffer(),
                        1, &bufferCopy);
        buffer->end();
        pushCommand(buffer->get());
        _finish();
    }
}
int VulkanBackend::onSync(Tensor::MapType mtype, bool toCpu, const Tensor* dstTensor) {
    _finish();
    return 0;
}

bool VulkanBackend::addCreator(OpType t, Creator* c) {
    auto allKind = getCreatorMap();
    allKind->insert(std::make_pair(t, c));
    return true;
}

VulkanBackend::Creator* VulkanBackend::getCreator(OpType t) {
    auto allKind = getCreatorMap();
    auto iter = allKind->find(t);
    if (iter == allKind->end()) {
        return nullptr;
    }
    return iter->second;
}

bool VulkanBackend::onGetTensorInfo(const Tensor* tensor, void* dstInfo) {
    if (nullptr == dstInfo) {
        return true;
    }
    auto vkBuffer = getBuffer(tensor);
    auto dst = (MNNVulkanTensorContent*)dstInfo;
    dst->buffer = std::get<0>(vkBuffer);
    dst->offset = std::get<2>(vkBuffer);
    dst->size = std::get<1>(vkBuffer);
    return true;
}

float VulkanBackend::getPipelineTime(const VulkanPipeline* pipeline, SharedPtr<VulkanLayout::DescriptorSet> des, std::vector<int> groupSize){
    std::shared_ptr<VulkanCommandPool::Buffer> cmd;
    cmd.reset(const_cast<VulkanCommandPool::Buffer *>(getPool().allocBuffer()));
    cmd->begin(0);
    mRuntime->mQueryPool->VulkanCmdResetQueryPool(cmd.get()->get());
    mRuntime->mQueryPool->VulkanCmdWriteTimestamp(cmd.get()->get(), 0);
    pipeline->bind(cmd.get()->get(), des->get());
    vkCmdDispatch(cmd.get()->get(), groupSize[0], groupSize[1], groupSize[2]);
    mRuntime->mQueryPool->VulkanCmdWriteTimestamp(cmd.get()->get(), 1);
    cmd->end();
    getPool().submitAndWait(cmd.get()->get());
    float time = mRuntime->mQueryPool->VulkanGetQueryPoolResults();
    return time;
}

std::vector<uint32_t> VulkanBackend::autoTunePipeline(const VulkanPipeline* pipeline, SharedPtr<VulkanLayout::DescriptorSet> des, std::vector<int> gws){
    std::vector<uint32_t> lws(3, 1);
    std::vector<int> groupSize(3, 1);
    std::vector<int> maxGroups(3, 1);
    int maxGroupSize = mRuntime->mDevice->getMaxComputeWorkGroupInvocations();
    mRuntime->mDevice->getMaxComputeWorkGroupSize(maxGroups);
    
    std::vector<uint32_t> lws_prefer(3, 1);
    float min_cost = -1.0f;
    
    while(lws[2] <= gws[2] && lws[2] <= maxGroups[2]) {
        lws[1] = 1;
        while(lws[1] <= gws[1] && lws[1] <= maxGroups[1]) {
            lws[0] = 1;
            while(lws[0] <= gws[0] && lws[0] <= maxGroups[0]) {
                if(lws[0]*lws[1]*lws[2] <= maxGroupSize) {
                    groupSize[0] = UP_DIV(gws[0], lws[0]);
                    groupSize[1] = UP_DIV(gws[1], lws[1]);
                    groupSize[2] = UP_DIV(gws[2], lws[2]);
                    
                    pipeline->changePipeline(lws);
                    auto cost_time = getPipelineTime(pipeline, des, groupSize);
                    if(cost_time < min_cost || min_cost < 0.0f) {
                        min_cost = cost_time;
                        lws_prefer[0] = lws[0];
                        lws_prefer[1] = lws[1];
                        lws_prefer[2] = lws[2];
                    }
                }
                lws[0]*=2;
            }
            lws[1]*=2;
        }
        lws[2]*=2;
    }
    
    pipeline->changePipeline(lws_prefer);
    return lws_prefer;
}

} // namespace MNN
