//
//  OpenCLBackend.cpp
//  MNN
//
//  Created by MNN on 2019/02/28.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "backend/opencl/core/OpenCLBackend.hpp"
#if defined(MNN_EXPERT_STREAMING) && !defined(MNN_OPENCL_BUFFER_CLOSED)
#include "backend/opencl/execution/buffer/CLExpertStreaming.hpp"
#endif
#include "MNN_generated.h"

#include "core/BufferAllocator.hpp"
#include "core/TensorUtils.hpp"
#include "shape/SizeComputer.hpp"
#include <map>
#include <mutex>
#include <thread>
#include "core/Macro.h"
#include "runtime/OpenCLTuneInfo.hpp"
#include "core/MNNFileUtils.h"
#ifdef __ANDROID__
#include <GLES2/gl2.h>
#endif
// #define OPENCL_FALLBACK_LOG

namespace MNN {
namespace OpenCL {
#ifndef MNN_OPENCL_SEP_BUILD
void registerOpenCLOps();
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
void registerOpenCLHyperConnection();
#endif

CLRuntime::CLRuntime(const Backend::Info& info) {
    mInfo = info;
    int platform_id = 0;
    int device_id = 0;
    int platform_size = 0;
    void* context_ptr = nullptr;
    if (nullptr != info.user) {
        if (info.user->sharedContext != nullptr) {
            platform_id = ((MNNDeviceContext*)info.user->sharedContext)->platformId;
            device_id = ((MNNDeviceContext*)info.user->sharedContext)->deviceId;
            platform_size = ((MNNDeviceContext*)info.user->sharedContext)->platformSize;
            context_ptr = (((MNNDeviceContext*)info.user->sharedContext)->contextPtr);
        }
    }

    if (nullptr != mInfo.user) {
        mPrecision = mInfo.user->precision;
        mMemory = mInfo.user->memory;
    }

    // protect
    if (mPrecision > 2 || mPrecision < 0) {
        mPrecision = BackendConfig::Precision_High;
    }

    mOpenCLRuntime.reset(new OpenCLRuntime(platform_size, platform_id, device_id, context_ptr, hint()));

    // Whether runtimeError
    mCLRuntimeError = mOpenCLRuntime->isCreateError();
    mTunedInfo = new TuneInfo;

    mImagePool.reset(new ImagePool(mOpenCLRuntime->context()));
    mBufferPool.reset(new BufferPool(mOpenCLRuntime->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR));
}

CLRuntime::~CLRuntime() {
    mImagePool = nullptr;
    mBufferPool = nullptr;
    mMmapPool = nullptr;
    mOpenCLRuntime = nullptr;
    delete mTunedInfo;
}

static bool _checkTensorInfo(const CLCache::TensorInfoT* dst, const Tensor* src) {
    if (dst->shape.size() != src->dimensions()) {
        return false;
    }
    for (int j = 0; j < dst->shape.size(); ++j) {
        if (dst->shape[j] != src->length(j)) {
            return false;
        }
    }
    return true;
}

bool CLRuntime::onMeasure(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs, const MNN::Op* op,
                          Runtime::OpInfo& dstInfo) const {
    dstInfo.initCostLong = true;
    if (nullptr == op->name()) {
        dstInfo.initCostLong = false;
        return true;
    }
    for (auto& info : mTunedInfo->mInfos) {
        if (info->type != op->type()) {
            continue;
        }
        if (info->name != op->name()->str()) {
            continue;
        }
        if (info->inputs.size() != inputs.size() || info->outputs.size() != outputs.size()) {
            continue;
        }
        bool match = true;
        for (int i = 0; i < inputs.size(); ++i) {
            auto& dst = info->inputs[i];
            auto src = inputs[i];
            if (!_checkTensorInfo(dst.get(), src)) {
                match = false;
                break;
            }
        }
        if (!match) {
            continue;
        }
        for (int i = 0; i < outputs.size(); ++i) {
            auto& dst = info->outputs[i];
            auto src = outputs[i];
            if (!_checkTensorInfo(dst.get(), src)) {
                match = false;
                break;
            }
        }
        if (match) {
            // All Info is match
            dstInfo.initCostLong = false;
            break;
        }
    }
    return true;
}

int CLRuntime::onGetRuntimeStatus(RuntimeStatus statusEnum) const {
    switch (statusEnum) {
        case STATUS_SUPPORT_FP16: {
            return mOpenCLRuntime->isSupportedFP16();
            break;
        }
        case STATUS_SUPPORT_DOT_PRODUCT: {
            return 0;
            break;
        }
        case STATUS_SUPPORT_POWER_LOW: {
            return mOpenCLRuntime->isDeviceSupportedLowPower();
            break;
        }
        default: {
            MNN_ERROR("unsupported interface");
            break;
        }
    }
    return 0;
}
void CLRuntime::onMaskOpReady(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                              const MNN::Op* op) {
    if (nullptr != op->name()) {
        auto dstInfo = mTunedInfo;
        std::unique_ptr<CLCache::OpInfoT> opInfo(new CLCache::OpInfoT);
        ;
        opInfo->type = op->type();
        opInfo->name = op->name()->str();
        opInfo->inputs.resize(inputs.size());
        for (int v = 0; v < opInfo->inputs.size(); ++v) {
            opInfo->inputs[v].reset(new CLCache::TensorInfoT);
            opInfo->inputs[v]->shape.resize(inputs[v]->dimensions());
            for (int u = 0; u < opInfo->inputs[v]->shape.size(); ++u) {
                opInfo->inputs[v]->shape[u] = inputs[v]->length(u);
            }
        }
        opInfo->outputs.resize(outputs.size());
        for (int v = 0; v < opInfo->outputs.size(); ++v) {
            opInfo->outputs[v].reset(new CLCache::TensorInfoT);
            opInfo->outputs[v]->shape.resize(outputs[v]->dimensions());
            for (int u = 0; u < opInfo->outputs[v]->shape.size(); ++u) {
                opInfo->outputs[v]->shape[u] = outputs[v]->length(u);
            }
        }
        dstInfo->mInfos.emplace_back(std::move(opInfo));
    }
}
void CLRuntime::onReset(int numberThread, const BackendConfig* config, bool full) {
    // numberThread carries the GPU mode bits (memory type + tuning level).
    // A RuntimeManager created inside an existing executor scope shares this runtime
    // (reset=false); overwriting gpuMode here would silently switch the global
    // executor's memory mode (e.g. BUFFER -> AUTO/IMAGE) and tuning level.
    if (full) {
        mInfo.gpuMode = numberThread;
    }
}

bool CLRuntime::onSetCache(const void* buffer, size_t size) {
    if (nullptr == buffer) {
        return false;
    }
    auto cacheBuffer = CLCache::GetCache(buffer);
    flatbuffers::Verifier verify((const uint8_t*)buffer, size);
    if (false == CLCache::VerifyCacheBuffer(verify)) {
        return false;
    }
    if (nullptr != cacheBuffer->tuned()) {
        for (int i = 0; i < cacheBuffer->tuned()->size(); ++i) {
            auto srcInfo = cacheBuffer->tuned()->GetAs<CLCache::OpInfo>(i);
            std::unique_ptr<CLCache::OpInfoT> dst(srcInfo->UnPack());
            mTunedInfo->mInfos.emplace_back(std::move(dst));
        }
    }
    bool res = mOpenCLRuntime->setCache(std::make_pair(buffer, size));
    return res;
}

std::pair<const void*, size_t> CLRuntime::onGetCache() {
    return mOpenCLRuntime->makeCache(mTunedInfo);
}


Backend* CLRuntime::onCreate(const BackendConfig* config, Backend* origin) const {
    auto precision = mPrecision;
    auto memory = mMemory;
    if (nullptr != config) {
        precision = config->precision;
        memory = config->memory;
    }
    // protect
    if (precision > 2 || precision < 0) {
        precision = BackendConfig::Precision_High;
    }

    if (!hint().weightMemoryPath.empty() && mUseMmapPool && !mMmapPool) {
        // Only support set weightmap dir once
        // forward_type, precision_type, memory_type, power_type
        std::string prefix = "1_0_0_0_";
        std::string posfix = "opencl.weight";
        auto syncPath = prefix + "sync." + posfix;
        bool autoRemove = true;
        size_t mmapSize = static_cast<size_t>(hint().mmapFileSize) * 1024 * 1024;
        if (hint().useCachedMmap) {
            autoRemove = false;
            std::string fileName = MNNFilePathConcat(hint().weightMemoryPath, syncPath);
            if (MNNFileExist(fileName.c_str())) {
                auto file = MNNOpenFile(fileName.c_str(), MNN_FILE_READ);
                size_t oldMmapSize = 0;
                const bool sizeMatch = file != INVALID_FILE &&
                    MNNReadFile(file, &oldMmapSize, sizeof(oldMmapSize)) == sizeof(oldMmapSize) &&
                    oldMmapSize == mmapSize;
                if (file != INVALID_FILE) {
                    MNNCloseFile(file);
                }
                const bool syncValid = sizeMatch &&
                    BufferAllocator::Allocator::validateMmapSync(hint().weightMemoryPath.c_str(),
                                                                 prefix.c_str(), posfix.c_str());
                if (!syncValid && file != INVALID_FILE) {
                    // invalid sync file or missing/empty data file
                    if (oldMmapSize != mmapSize) {
                        MNN_ERROR("Invalid file size %zu, now need file size %zu\n", oldMmapSize, mmapSize);
                    }
                    MNNRemoveFile(fileName.c_str());
                    int allocTimes = 0;
                    std::string name = prefix + std::to_string(allocTimes) + "." + posfix;
                    std::string AllocfileName = MNNFilePathConcat(hint().weightMemoryPath, name);
                    while (MNNFileExist(AllocfileName.c_str())) {
                        MNNRemoveFile(AllocfileName.c_str());
                        allocTimes++;
                        name = prefix + std::to_string(allocTimes) + "." + posfix;
                        AllocfileName = MNNFilePathConcat(hint().weightMemoryPath, name);
                    }
                }
                const_cast<RuntimeHint&>(hint()).useCachedMmap += syncValid;
            }
        }
        std::shared_ptr<OpenCLMmapAllocator> mmap;
        mmap.reset(
            new OpenCLMmapAllocator(hint().weightMemoryPath.c_str(), prefix.c_str(), posfix.c_str(), autoRemove));
        mMmapPool.reset(new MmapPool(mmap, mOpenCLRuntime->context(), mOpenCLRuntime->commandQueue(),
                                     CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, hint().useCachedMmap, mmapSize));
    }
    return new OpenCLBackend(precision, memory, mInfo.gpuMode, this);
}

void CLRuntime::onGabageCollect(int level) {
    mImagePool->releaseFreeList();
    mBufferPool->releaseFreeList();
    if (mMmapPool.get() != nullptr) {
        mMmapPool->releaseFreeList();
    }
}

void CLRuntime::onBackendCreate(OpenCLBackend* backend) const {
    std::lock_guard<std::mutex> lock(mBackendMutex);
    mBackends.insert(backend);
}

void CLRuntime::onBackendRelease(OpenCLBackend* backend) const {
    std::lock_guard<std::mutex> lock(mBackendMutex);
    mBackends.erase(backend);
}

float CLRuntime::onGetMemoryInMB() {
    // Static pool holds the weights; the dynamic pools that hold activations belong to each
    // OpenCLBackend. Reporting only the former makes a session look two orders of magnitude
    // smaller than it is, and hides exactly the kind of blowup issue #4782 ran into.
    size_t total = mBufferPool->residentSize() + mImagePool->residentSize();
    if (nullptr != mMmapPool.get()) {
        total += mMmapPool->totalSize();
    }
    {
        std::lock_guard<std::mutex> lock(mBackendMutex);
        for (auto backend : mBackends) {
            total += backend->dynamicMemorySize();
        }
    }
    return total / 1024.0f / 1024.0f;
}

bool CLRuntime::isCLRuntimeError() {
    return mCLRuntimeError;
}

std::map<std::pair<OpType, GpuMemObject>, OpenCLBackend::Creator*>* gCreator() {
    static std::once_flag once;
    static std::map<std::pair<OpType, GpuMemObject>, OpenCLBackend::Creator*>* creators = nullptr;
    std::call_once(once, [&]() { creators = new std::map<std::pair<OpType, GpuMemObject>, OpenCLBackend::Creator*>; });
    return creators;
};

OpenCLBackend::OpenCLBackend(BackendConfig::PrecisionMode precision, BackendConfig::MemoryMode memory, int gpuMode,
                             const CLRuntime* runtime)
    : Backend(MNN_FORWARD_OPENCL) {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    registerOpenCLHyperConnection();
#endif
    mGpuMode = gpuMode;
    mCLRuntime = runtime;
    mOpenCLRuntime = mCLRuntime->mOpenCLRuntime;
    if (mOpenCLRuntime->isSupportedFP16()) {
        mPrecision = precision;
        if (precision == BackendConfig::Precision_Low_BF16) {
            mPrecision = BackendConfig::Precision_Low;
        }
    } else {
        mPrecision = BackendConfig::Precision_High;
    }
    // protect
    if (mPrecision > 2 || mPrecision < 0) {
        mPrecision = BackendConfig::Precision_High;
    }
    mMemory = memory;
    // set tuneLevel, memtype, record mode
    setGpuMode(gpuMode);
    if (mOpenCLRuntime.get()) {
        if (mOpenCLRuntime->isCreateError() == true) {
            mIsCreateError = true;
        }

        mImagePoolFirst.reset(new ImagePool(mOpenCLRuntime->context()));
        mBufferPoolFirst.reset(new BufferPool(mOpenCLRuntime->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR));
        mExecutionBufferPool.reset(new BufferExecutionPool(mOpenCLRuntime->context(), mOpenCLRuntime->commandQueue(),
                                                           CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR));
        mImagePool = mImagePoolFirst.get();
        mBufferPool = mBufferPoolFirst.get();
    }
    mMapBuffers.clear();
    mCLRuntime->onBackendCreate(this);
}

size_t OpenCLBackend::dynamicMemorySize() const {
    size_t total = 0;
    if (nullptr != mBufferPoolFirst.get()) {
        total += mBufferPoolFirst->residentSize();
    }
    if (nullptr != mBufferPoolSecond.get()) {
        total += mBufferPoolSecond->residentSize();
    }
    if (nullptr != mImagePoolFirst.get()) {
        total += mImagePoolFirst->residentSize();
    }
    if (nullptr != mImagePoolSecond.get()) {
        total += mImagePoolSecond->residentSize();
    }
    if (nullptr != mExecutionBufferPool.get()) {
        total += mExecutionBufferPool->residentSize();
    }
    return total;
}

OpenCLBackend::~OpenCLBackend() {
#ifdef LOG_VERBOSE
    MNN_PRINT("enter OpenCLBackend::~OpenCLBackend \n");
#endif
    mCLRuntime->onBackendRelease(this);
    releaseRecord();
    mRecordings.clear();
    mImagePool = nullptr;
    mBufferPool = nullptr;
    mExecutionBufferPool->clear();
    for (auto& mb : mMapBuffers) {
        freeMapBuffer(mb);
    }
    mMapBuffers.clear();
}

OpenCLRuntime* OpenCLBackend::getOpenCLRuntime() {
    return mOpenCLRuntime.get();
}

class CLReleaseExecutionBuffer : public Backend::MemObj {
public:
    CLReleaseExecutionBuffer(std::shared_ptr<OpenCLBufferNode> node, BufferExecutionPool* bufferPool) {
        mNode = node;
        mBufferPool = bufferPool;
    }
    virtual ~CLReleaseExecutionBuffer() { mBufferPool->recycle(mNode); }

private:
    std::shared_ptr<OpenCLBufferNode> mNode;
    BufferExecutionPool* mBufferPool;
};

class CLMemReleaseBuffer : public Backend::MemObj {
public:
    CLMemReleaseBuffer(cl::Buffer* bId, BufferPool* bufferPool) {
        mBuffer = bId;
        mBufferPool = bufferPool;
    }
    virtual ~CLMemReleaseBuffer() { mBufferPool->recycle(mBuffer); }

private:
    cl::Buffer* mBuffer;
    BufferPool* mBufferPool;
};

class CLMemReleaseMmapBuffer : public Backend::MemObj {
public:
    CLMemReleaseMmapBuffer(cl::Buffer* bId, MmapPool* mmapPool) {
        mBuffer = bId;
        mMmapPool = mmapPool;
    }
    CLMemReleaseMmapBuffer(cl::Image* bId, MmapPool* mmapPool) {
        mImage = bId;
        mMmapPool = mmapPool;
    }
    virtual ~CLMemReleaseMmapBuffer() {
        if (mBuffer != nullptr) {
            mMmapPool->recycle(mBuffer);
        }
        if (mImage != nullptr) {
            mMmapPool->recycle(mImage);
        }
    }

private:
    cl::Buffer* mBuffer = nullptr;
    cl::Image* mImage = nullptr;
    MmapPool* mMmapPool = nullptr;
};

class CLMemReleaseImage : public Backend::MemObj {
public:
    CLMemReleaseImage(cl::Image* bId, ImagePool* bufferPool) {
        mBuffer = bId;
        mBufferPool = bufferPool;
    }
    virtual ~CLMemReleaseImage() { mBufferPool->recycle(mBuffer); }

private:
    cl::Image* mBuffer;
    ImagePool* mBufferPool;
};

float OpenCLBackend::getBytes(const Tensor* tensor) {
    float bytes = (float)tensor->getType().bytes();
    if (mPrecision != BackendConfig::Precision_High) { // Fp16
        if (halide_type_float == tensor->getType().code) {
            bytes = 2.0;
        }
    }
    auto quant = TensorUtils::getDescribe(tensor)->quantAttr.get();
    if (nullptr != quant && TensorUtils::getDescribe(tensor)->applyQuant) {
        bytes = 1.0;
    }
    if (tensor->getType().bits == 4) {
        bytes = 0.5;
    }
    return bytes;
}

// Buffer-mode allocation in elements; NC4HW4 carries tail padding that kernels may touch.
static size_t _bufferElementCount(const Tensor* tensor) {
    auto tensorShape = OpenCL::tensorShapeFormat(tensor);
    int N = tensorShape.at(0);
    int H = tensorShape.at(1);
    int W = tensorShape.at(2);
    int C = tensorShape.at(3);
    size_t size;
    if (MNN_DATA_FORMAT_NC4HW4 == TensorUtils::getDescribe(tensor)->dimensionFormat && tensor->dimensions() >= 2) {
        auto alignC = ROUND_UP(C, 4);
        auto hR = ROUND_UP(H + 3, 4) - H;
        auto wR = ROUND_UP(W + 3, 4) - W;
        size = N * alignC * W * H;
        size = size + hR * W * 4 + wR * 4;
    } else {
        size = N * H * W * C;
        size = ROUND_UP(size, 4);
    }
    return size;
}

bool OpenCLBackend::onCanShareBuffer(const Tensor* source, const Tensor* view) const {
#ifndef MNN_OPENCL_BUFFER_CLOSED
    if (mMemType != BUFFER) {
        return false;
    }
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
    if (mOpenCLRuntime->isSupportedIntelSubgroup()) {
        return false;
    }
#endif
    return TensorUtils::isBufferLayoutCompatible(source, view, 4) &&
        _bufferElementCount(source) >= _bufferElementCount(view);
#else
    return false;
#endif
}

Backend::MemObj* OpenCLBackend::onAcquire(const Tensor* nativeTensor, StorageType storageType) {
#ifdef LOG_VERBOSE
    MNN_PRINT("Start OpenCLBackend::onAcquireBuffer !\n");
#endif

    auto tensorShape = OpenCL::tensorShapeFormat(nativeTensor);
    int N = tensorShape.at(0);
    int H = tensorShape.at(1);
    int W = tensorShape.at(2);
    int C = tensorShape.at(3);

#ifdef LOG_VERBOSE
    MNN_PRINT("OpenCLBackend::onAcquireBuffer: NHWC:[%d, %d, %d, %d]\n", N, H, W, C);
#endif

#ifndef MNN_OPENCL_BUFFER_CLOSED
    if (mMemType == BUFFER) {
        float typeSize = getBytes(nativeTensor);
        size_t size = _bufferElementCount(nativeTensor);
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
        if (mOpenCLRuntime->isSupportedIntelSubgroup()) {
            int cPack = TensorUtils::getTensorChannelPack(nativeTensor);
            auto pads = TensorUtils::getDescribe(nativeTensor)->mPads;
            size_t imageWidth = (size_t)ROUND_UP(UP_DIV(C, cPack), 2) *
                                ROUND_UP(pads.left + W + pads.right, 4); // C-round to 8,W-round to 4, for memory alloc
            size_t imageHeight = (size_t)N * H;
            size = imageWidth * imageHeight * cPack;
        }
#endif
        // Align when int4 memory
        size = ROUND_UP(size, 2);
        if (storageType == DYNAMIC_SEPERATE) {
            auto buffer = mBufferPool->alloc(size * typeSize, true);
            if (nullptr == buffer) {
                MNN_ERROR("OpenCL alloc buffer failed (DYNAMIC_SEPERATE), size=%zu\n", size * typeSize);
                return nullptr;
            }
            ((Tensor*)nativeTensor)->buffer().device = (uint64_t)buffer;
            return new CLMemReleaseBuffer(buffer, mBufferPool);
        }
        if (storageType == DYNAMIC) {
            auto buffer = mBufferPool->alloc(size * typeSize);
            if (nullptr == buffer) {
                MNN_ERROR("OpenCL alloc buffer failed (DYNAMIC), size=%zu\n", size * typeSize);
                return nullptr;
            }
            ((Tensor*)nativeTensor)->buffer().device = (uint64_t)buffer;
            return new CLMemReleaseBuffer(buffer, mBufferPool);
        }
        if (storageType == DYNAMIC_IN_EXECUTION) {
            auto node = mExecutionBufferPool->alloc(size * typeSize);
            if (nullptr == node.get()) {
                MNN_ERROR("OpenCL alloc exec buffer failed, size=%zu\n", size * typeSize);
                return nullptr;
            }
            ((Tensor*)nativeTensor)->buffer().device = reinterpret_cast<uint64_t>(node.get());
            return new CLReleaseExecutionBuffer(node, mExecutionBufferPool.get());
        }
        MNN_ASSERT(storageType == STATIC);
        if (mCLRuntime->hint().useCachedMmap && mCLRuntime->mMmapPool.get() != nullptr && mCLRuntime->mUseMmapPool) {
            auto buffer = mCLRuntime->mMmapPool->allocBuffer(size * typeSize);
            if (nullptr != buffer.get()) {
                ((Tensor*)nativeTensor)->buffer().device = (uint64_t)buffer.get();
                return new CLMemReleaseMmapBuffer(buffer.get(), mCLRuntime->mMmapPool.get());
            }
            MNN_ERROR("OpenCL mmap alloc failed, falling back to buffer pool, size=%zu\n", size * typeSize);
        }
        {
            auto buffer = mCLRuntime->mBufferPool->alloc(size * typeSize);
            if (nullptr == buffer) {
                MNN_ERROR("OpenCL alloc buffer failed (STATIC), size=%zu\n", size * typeSize);
                return nullptr;
            }
            ((Tensor*)nativeTensor)->buffer().device = (uint64_t)buffer;
            return new CLMemReleaseBuffer(buffer, mCLRuntime->mBufferPool.get());
        }
    } else
#endif /* MNN_OPENCL_BUFFER_CLOSED */
    {
        size_t imageWidth = (size_t)(UP_DIV(C, 4) * W); // image mode only C pack to 4
        size_t imageHeight = (size_t)N * H;
        cl_channel_type dataType = CL_HALF_FLOAT;
        if (nativeTensor->getType().code == halide_type_int) {
            if (nativeTensor->getType().bits == 8) {
                dataType = CL_SIGNED_INT8;
            } else if (nativeTensor->getType().bits == 32) {
                dataType = CL_SIGNED_INT32;
            }
        } else if (nativeTensor->getType().code == halide_type_uint) {
            if (nativeTensor->getType().bits == 8) {
                dataType = CL_UNSIGNED_INT8;
            } else if (nativeTensor->getType().bits == 32) {
                dataType = CL_UNSIGNED_INT32;
            }
        } else {
            // when user want high precision, use float datatype
            if (mPrecision == BackendConfig::Precision_High) {
                dataType = CL_FLOAT;
            }
        }

        if (storageType == DYNAMIC_SEPERATE) {
            auto image = mImagePool->alloc(imageWidth, imageHeight, dataType, true);
            if (nullptr == image) {
                MNN_ERROR("OpenCL alloc image failed (DYNAMIC_SEPERATE), %zux%zu\n", imageWidth, imageHeight);
                return nullptr;
            }
            ((Tensor*)nativeTensor)->buffer().device = (uint64_t)image;
            return new CLMemReleaseImage(image, mImagePool);
        }
        if (storageType == DYNAMIC) {
            auto image = mImagePool->alloc(imageWidth, imageHeight, dataType);
            if (nullptr == image) {
                MNN_ERROR("OpenCL alloc image failed (DYNAMIC), %zux%zu\n", imageWidth, imageHeight);
                return nullptr;
            }
            ((Tensor*)nativeTensor)->buffer().device = (uint64_t)image;
            return new CLMemReleaseImage(image, mImagePool);
        }
        MNN_ASSERT(storageType == STATIC);
        auto image = mCLRuntime->mImagePool->alloc(imageWidth, imageHeight, dataType);
        if (nullptr == image) {
            MNN_ERROR("OpenCL alloc image failed (STATIC), %zux%zu\n", imageWidth, imageHeight);
            return nullptr;
        }
        ((Tensor*)nativeTensor)->buffer().device = (uint64_t)image;
        return new CLMemReleaseImage(image, mCLRuntime->mImagePool.get());
    }
}

bool OpenCLBackend::onSelectDynamicAllocator(int index, int maxIndex) {
    if (mUseRecordQueue && false == mDivideOpRecord) {
        return false;
    }
    if (maxIndex > 2) {
        return false;
    }
    if (maxIndex > 1 && mImagePoolSecond.get() == nullptr) {
        mImagePoolSecond.reset(new ImagePool(mOpenCLRuntime->context()));
        mBufferPoolSecond.reset(new BufferPool(mOpenCLRuntime->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR));
    }
    if (index == 0) {
        mImagePool = mImagePoolFirst.get();
        mBufferPool = mBufferPoolFirst.get();
    } else if (index == 1) {
        mImagePool = mImagePoolSecond.get();
        mBufferPool = mBufferPoolSecond.get();
    }
    return true;
}

bool OpenCLBackend::onClearBuffer() {
    mImagePool->clear();
    mBufferPool->clear();
    if (mCLRuntime->mUseMmapPool && mCLRuntime->mMmapPool.get() != nullptr) {
        mCLRuntime->mMmapPool->sync();
        mCLRuntime->mUseMmapPool = false;
        // Later allocations bypass the sealed pool. Keep caching enabled,
        // but require new executions to initialize their own weights.
        if (mCLRuntime->hint().useCachedMmap > 1) {
            const_cast<RuntimeHint&>(mCLRuntime->hint()).useCachedMmap = 1;
        }
    }
    for (auto it = mMapBuffers.begin(); it != mMapBuffers.end();) {
        if (!it->inUse) {
            freeMapBuffer(*it);
            it = mMapBuffers.erase(it);
        } else {
            // Still handed out: freeing now would be a use-after-free for the holder.
            // Mark it so the memory is released when the holder unmaps.
            it->pendingRelease = true;
            ++it;
        }
    }
    return true;
}

Execution* OpenCLBackend::onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                   const MNN::Op* op) {
#ifdef LOG_VERBOSE
    MNN_PRINT("Start OpenCLBackend::onCreate \n");
#endif
    auto creators = gCreator();
    auto iter = creators->find(std::make_pair(op->type(), mMemType));
    if (0 != inputs.size() && (getDataType(inputs[0]) == DataType_DT_INT8 || inputs[0]->getType().bytes() == 1)) {
#ifdef OPENCL_FALLBACK_LOG
        MNN_PRINT("Don't support type %s for int8 input\n", EnumNameOpType(op->type()));
#endif
        for (int i = 0; i < inputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(inputs[i], false);
        }
        for (int i = 0; i < outputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(outputs[i], false);
        }
        return NULL;
    }
    if (iter == creators->end()) {
        mDivideOpRecord = true;
#ifdef OPENCL_FALLBACK_LOG
        if (nullptr != op->name()) {
            MNN_PRINT("Don't support type %s memObject:%d, %s\n", EnumNameOpType(op->type()), mMemType,
                      op->name()->c_str());
        } else {
            MNN_PRINT("Don't support type %s memObject:%d\n", EnumNameOpType(op->type()), mMemType);
        }
#endif
        for (int i = 0; i < inputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(inputs[i], false);
        }
        for (int i = 0; i < outputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(outputs[i], false);
        }
        return NULL;
    }

    if (mMemType == IMAGE) {
        auto maxImageSize = mOpenCLRuntime->getMaxImage2DSize();
        auto fitsImage = [&](const std::vector<Tensor*>& tensors) {
            for (auto t : tensors) {
                auto tensorShape = OpenCL::tensorShapeFormat(t);
                int imageHeight = tensorShape[0] * tensorShape[1];
                int imageWidth = tensorShape[2] * UP_DIV(tensorShape[3], 4);
                if (imageHeight > maxImageSize.at(0) || imageWidth > maxImageSize.at(1)) {
                    auto name = op->name();
                    MNN_ERROR("OpenCL op %s requires a %d x %d image, exceeding the device limit of %zu x %zu. "
                              "Falling back to CPU. Consider using MNN_GPU_MEMORY_BUFFER.\n",
                              name && name->size() ? name->c_str() : EnumNameOpType(op->type()),
                              imageWidth, imageHeight, maxImageSize.at(1), maxImageSize.at(0));
                    return false;
                }
            }
            return true;
        };

        if (!fitsImage(inputs) || !fitsImage(outputs)) {
            mDivideOpRecord = true;
#ifdef OPENCL_FALLBACK_LOG
            for (auto t : inputs) {
                auto tensorShape = OpenCL::tensorShapeFormat(t);
                MNN_PRINT("input n:%d, h:%d, w:%d, c:%d\n", tensorShape[0], tensorShape[1], tensorShape[2],
                          tensorShape[3]);
            }
            for (auto t : outputs) {
                auto tensorShape = OpenCL::tensorShapeFormat(t);
                MNN_PRINT("output n:%d, h:%d, w:%d, c:%d\n", tensorShape[0], tensorShape[1], tensorShape[2],
                          tensorShape[3]);
            }
#endif
            for (int i = 0; i < inputs.size(); ++i) {
                TensorUtils::setTensorSupportPack(inputs[i], false);
            }
            for (int i = 0; i < outputs.size(); ++i) {
                TensorUtils::setTensorSupportPack(outputs[i], false);
            }
            return NULL;
        }
    }

    auto exe = iter->second->onCreate(inputs, outputs, op, this);
    if (NULL == exe) {
        mDivideOpRecord = true;
#ifdef OPENCL_FALLBACK_LOG
        if (nullptr != op->name()) {
            MNN_PRINT("The Creator Don't support type %s, memObject:%d, %s\n", MNN::EnumNameOpType(op->type()),
                      mMemType, op->name()->c_str());
        } else {
            MNN_PRINT("The Creator Don't support type %s, memObject:%d,\n", EnumNameOpType(op->type()), mMemType);
        }
#endif
        for (int i = 0; i < inputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(inputs[i], false);
        }
        for (int i = 0; i < outputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(outputs[i], false);
        }
        return NULL;
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("End OpenCLBackend::onCreate \n");
#endif
    return exe;
}

#if defined(MNN_EXPERT_STREAMING) && !defined(MNN_OPENCL_BUFFER_CLOSED)
ErrorCode CLRuntime::onGetExpertWeightLayout(const BackendConfig&, ExpertWeightLayout& layout) const {
    layout.id = 1;
    return mCLRuntimeError || (mInfo.gpuMode & MNN_GPU_MEMORY_IMAGE) ? NOT_SUPPORT : NO_ERROR;
}

WeightStreamingResource* OpenCLBackend::onCreateWeightStreamingResource() {
    auto policy = WeightStreamingPolicy::fromBackend(this);
    return policy && getMemoryType() == BUFFER ? new CLStreamingResource(*policy) : nullptr;
}
#endif

void OpenCLBackend::onResizeBegin() {
#if defined(MNN_EXPERT_STREAMING) && !defined(MNN_OPENCL_BUFFER_CLOSED)
    // Routing reads must observe all preceding kernels, including on cloned backends.
    if (WeightStreamingPolicy::fromBackend(this)) {
        mUseRecordQueue = false;
    }
#endif
    // A new resize round starts fresh: drop the previous round's transient execution error so
    // onResizeEnd only reports this round's failures; a dead device/queue stays latched.
    if (NO_EXECUTION != mCLRuntime->pCurrentStatus) {
        mCLRuntime->pExecutionStatus = NO_ERROR;
    }
    mCLRuntime->mResetStatusOnNextExecute = true;
    // Resize rebuilds the device tensors and re-arms the framework's upload flags, so any
    // recorded upload debt refers to a layout that no longer exists.
    mUploadPending.clear();
    mOpenCLRuntime->setPrebuildResizeActive(true);
#ifndef ENABLE_OPENCL_TIME_PROFILER
    mOpenCLRuntime->setCommandQueueProfileEnable();
#endif
    // update mUseRecordableQueueSize if hint has changed
    const int commitNum = mCLRuntime->hint().encorderNumForCommit;
    uint32_t hintSize = commitNum >= 0 ? commitNum : 10;
    uint32_t maxSize = mOpenCLRuntime->getUseRecordableQueueSize();
    mUseRecordableQueueSize = hintSize < maxSize ? hintSize : maxSize;
    mUseRecordQueue &= mUseRecordableQueueSize > 0 ? true : false;
    releaseRecord();
}

ErrorCode OpenCLBackend::onResizeEnd() {
#ifndef ENABLE_OPENCL_TIME_PROFILER
    mOpenCLRuntime->setCommandQueueProfileDisable();
#endif
    if (!mRecordings.empty()) {
        endRecord(mRecordings.back().record, true);
    }
    mOpenCLRuntime->setPrebuildResizeActive(false);
    if (_drainDispatchError()) {
        // Latch so the mark survives the next onExecuteBegin reset and reaches the caller's readback.
        mCLRuntime->mResetStatusOnNextExecute = false;
        return NOT_SUPPORT;
    }
    if (NO_ERROR != mCLRuntime->pExecutionStatus) {
        // Resize-time failures marked elsewhere (record/map paths) must not be silently re-armed.
        mCLRuntime->mResetStatusOnNextExecute = false;
        return (ErrorCode)mCLRuntime->pExecutionStatus;
    }
    return NO_ERROR;
}

void OpenCLBackend::onExecuteBegin() const {
    _resetTransientStatusIfNeeded();
    // Self-heal after an aborted resize: an early return in the framework may skip onResizeEnd,
    // leaving prebuild latched. Executing must never run in resize-prebuild mode.
    mOpenCLRuntime->setPrebuildResizeActive(false);
    if (!mUploadPending.empty()) {
        // Some device inputs never received a successful upload; refuse the whole round instead
        // of computing over stale data. Cleared when the caller re-uploads them.
        markExecutionFailed("inputs pending re-upload");
    }
    mOpenCLRuntime->mQueueCount = 0;
    mOpenCLRuntime->clearEvent();
}

void OpenCLBackend::onExecuteEnd() const {
    _drainDispatchError();
    mCLRuntime->mResetStatusOnNextExecute = true;
    mOpenCLRuntime->mQueueCount = 0;
    enqeueRecord();
    mOpenCLRuntime->printEventTime();
#ifdef ENABLE_OPENCL_TIME_PROFILER
    // Store GPU kernel time so callers can query it via
    // Runtime::onGetLastGpuTimeMs() without parsing printed output.
    mCLRuntime->mLastGpuTimeMs = (float)mOpenCLRuntime->mKernelTime / 1000.0f;
#endif
}

bool OpenCLBackend::isCreateError() const {
    return mIsCreateError;
}

namespace {
bool _isFatalCLError(cl_int res) {
    switch (res) {
        case CL_INVALID_COMMAND_QUEUE:
        case CL_INVALID_CONTEXT:
        case CL_MEM_OBJECT_ALLOCATION_FAILURE:
        case CL_OUT_OF_RESOURCES:
        case CL_OUT_OF_HOST_MEMORY:
        case CL_MAP_FAILURE:
        case CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST:
            return true;
        default:
            return false;
    }
}
} // namespace

void OpenCLBackend::markExecutionFailed(const char* info) const {
    // Callers that must keep the error until readback (onResizeEnd, recordKernel2d/3d)
    // re-latch mResetStatusOnNextExecute to false right after.
    mCLRuntime->markExecutionFailed(info);
}

void OpenCLBackend::_recordCLError(cl_int res, const char* info) const {
    if (CL_SUCCESS == res) {
        return;
    }
    MNN_ERROR("CL ERROR CODE : %d, info:%s \n", (int)res, info);
    if (!_isFatalCLError(res)) {
        return;
    }
    markExecutionFailed(info);
    if (CL_INVALID_COMMAND_QUEUE == res || CL_INVALID_CONTEXT == res) {
        mCLRuntime->pCurrentStatus = NO_EXECUTION;
    }
}

void OpenCLBackend::_recordCLErrorStrict(cl_int res, const char* info) const {
    if (CL_SUCCESS == res) {
        return;
    }
    MNN_ERROR("CL ERROR CODE : %d, info:%s \n", (int)res, info);
    markExecutionFailed(info);
    if (CL_INVALID_COMMAND_QUEUE == res || CL_INVALID_CONTEXT == res) {
        mCLRuntime->pCurrentStatus = NO_EXECUTION;
    }
}

void OpenCLBackend::_resetTransientStatusIfNeeded() const {
    if (mCLRuntime->mResetStatusOnNextExecute) {
        if (NO_EXECUTION != mCLRuntime->pCurrentStatus) {
            mCLRuntime->pExecutionStatus = NO_ERROR;
        }
        mCLRuntime->mResetStatusOnNextExecute = false;
        return;
    }
    if (NO_ERROR != mCLRuntime->pExecutionStatus) {
        mCLRuntime->mResetStatusOnNextExecute = true;
    }
}

bool OpenCLBackend::_drainDispatchError() const {
    bool failed = false;
    // Transient, not terminal: nothing ever resets pCurrentStatus, so escalating would permanently
    // kill every session sharing this Runtime over one op's dispatch failure.
    if (mOpenCLRuntime->nullKernelError()) {
        markExecutionFailed("dispatch skipped: null kernel");
        mOpenCLRuntime->clearNullKernelError();
        failed = true;
    }
    if (mOpenCLRuntime->enqueueError()) {
        markExecutionFailed("kernel enqueue failed");
        mOpenCLRuntime->clearEnqueueError();
        failed = true;
    }
    return failed;
}

bool OpenCLBackend::_allocHostBuffer(int length, const Tensor* srcTensor) const {
    auto memType = srcTensor->buffer().flags;
    if (nullptr != mHostBuffer.second && length <= mHostBuffer.first && memType != MNN_MEMORY_AHARDWAREBUFFER) {
        return true;
    }
    cl_int error;
#ifdef __ANDROID__
    if (MNN_MEMORY_AHARDWAREBUFFER == memType) {
        if (mOpenCLRuntime->isSupportAHD()) {
            CLSharedMemReleaseBuffer* sharedMem = (CLSharedMemReleaseBuffer*)TensorUtils::getSharedMem(srcTensor);
            if (sharedMem == nullptr ||
                (sharedMem != nullptr && srcTensor->buffer().device != sharedMem->getSharedId())) {
                if (mOpenCLRuntime->getGpuType() == MALI) {
                    const cl_import_properties_arm properties[] = {CL_IMPORT_TYPE_ARM,
                                                                   CL_IMPORT_TYPE_ANDROID_HARDWARE_BUFFER_ARM, 0};
                    Backend::MemObj* SharedTmp = new CLSharedMemReleaseBuffer(
                        srcTensor->buffer().device,
                        new cl::Buffer(mOpenCLRuntime->context(), (cl_mem_flags)CL_MEM_READ_WRITE, properties,
                                       (void*)srcTensor->buffer().device, CL_IMPORT_MEMORY_WHOLE_ALLOCATION_ARM,
                                       &error));
                    TensorUtils::setSharedMem(srcTensor, SharedTmp);
                } else if (mOpenCLRuntime->getGpuType() == ADRENO) {
                    cl_mem_ahardwarebuffer_host_ptr myAHBmem = {0};
                    myAHBmem.ext_host_ptr.allocation_type = CL_MEM_ANDROID_AHARDWAREBUFFER_HOST_PTR_QCOM;
                    myAHBmem.ext_host_ptr.host_cache_policy = CL_MEM_HOST_WRITEBACK_QCOM;
                    myAHBmem.ahb_ptr = (AHardwareBuffer*)srcTensor->buffer().device;
                    Backend::MemObj* SharedTmp = new CLSharedMemReleaseBuffer(
                        srcTensor->buffer().device,
                        new cl::Buffer(mOpenCLRuntime->context(),
                                       (cl_mem_flags)(CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM), 0, &myAHBmem,
                                       &error));
                    TensorUtils::setSharedMem(srcTensor, SharedTmp);
                } else {
                    MNN_ERROR("This device not support AHardWareBuffer\n");
                    return false;
                }
                if (error != CL_SUCCESS) {
                    MNN_ERROR("Alloc mAHardWareBuffer error, code:%d \n", error);
                    return false;
                }
            }
        } else {
            MNN_ERROR("This device not support AHardWareBuffer\n");
            return false;
        }
    } else
#endif
    {
        MNN_ASSERT(length > 0);
        mHostBuffer.first = length;
        mHostBuffer.second.reset(new cl::Buffer(mOpenCLRuntime->context(),
                                                (cl_mem_flags)(CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR),
                                                (size_t)length, NULL, &error));
        if (nullptr == mHostBuffer.second.get() || error != CL_SUCCESS) {
            MNN_ERROR("Alloc mHostBuffer %d error, code:%d \n", length, error);
            mHostBuffer.first = 0;
            mHostBuffer.second.reset();
            return false;
        }
    }
    return true;
}

void OpenCLBackend::copyFromDeviceInt8(const Tensor* srcTensor, const Tensor* dstTensor) const {
    std::vector<int> bufferShape = MNN::OpenCL::tensorShapeFormat(dstTensor);

    auto needSize = dstTensor->size();
    auto hostPtr = dstTensor->host<int8_t>();
    auto DeviceBuffer = (cl::Buffer*)srcTensor->deviceId();
    cl_int error = CL_SUCCESS;

#ifndef MNN_OCL_QUANT_DUMP
    error = mOpenCLRuntime->commandQueue().enqueueReadBuffer(*DeviceBuffer, CL_TRUE, 0, needSize, hostPtr);
    _recordCLErrorStrict(error, "copyFromDeviceInt8 enqueueReadBuffer");
#else // for dump test
    int8_t* tmpPtr = (int8_t*)malloc(needSize);
    if (nullptr == tmpPtr) {
        MNN_ERROR("copyFromDeviceInt8: failed to allocate dump buffer\n");
        return;
    }
    error = mOpenCLRuntime->commandQueue().enqueueReadBuffer(*DeviceBuffer, CL_TRUE, 0, needSize, tmpPtr);
    _recordCLErrorStrict(error, "copyFromDeviceInt8 enqueueReadBuffer");
    if (CL_SUCCESS != error) {
        free(tmpPtr);
        return;
    }
    int C_4 = (bufferShape[3] + 3) / 4;
    for (int n = 0; n < bufferShape[0]; n++) {
        for (int c = 0; c < bufferShape[3]; c++) {
            for (int h = 0; h < bufferShape[1]; h++) {
                for (int w = 0; w < bufferShape[2]; w++) {
                    hostPtr[n * bufferShape[3] * bufferShape[1] * bufferShape[2] + c * bufferShape[1] * bufferShape[2] +
                            h * bufferShape[2] + w] =
                        tmpPtr[n * C_4 * bufferShape[1] * bufferShape[2] * 4 +
                               (c / 4) * bufferShape[1] * bufferShape[2] * 4 + h * bufferShape[2] * 4 + w * 4 + c % 4];
                }
            }
        }
    }
    if (tmpPtr != nullptr) {
        free(tmpPtr);
        tmpPtr = nullptr;
    }
#endif

#ifdef ENABLE_OPENCL_TIME_PROFILER
    // Store GPU kernel time so callers can query it via
    // Runtime::onGetLastGpuTimeMs() without parsing printed output.
    mCLRuntime->mLastGpuTimeMs = (float)mOpenCLRuntime->mKernelTime / 1000.0f;
#ifndef MNN_GPU_PROFILE_SILENT
    MNN_PRINT("total kernel time:%d us\n", (int)mOpenCLRuntime->mKernelTime);
#endif
#endif
}

void OpenCLBackend::copyToDeviceInt8(const Tensor* srcTensor, const Tensor* dstTensor) const {
    _resetTransientStatusIfNeeded();
    auto needSize = srcTensor->size();
    auto hostPtr = srcTensor->host<int8_t>();
    auto DeviceBuffer = (cl::Buffer*)dstTensor->deviceId();
    cl_int error = mOpenCLRuntime->commandQueue().enqueueWriteBuffer(*DeviceBuffer, CL_TRUE, 0, needSize, hostPtr);
    _recordCLErrorStrict(error, "copyToDeviceInt8 enqueueWriteBuffer");
}
int OpenCLBackend::onSync(Tensor::MapType mtype, bool toCpu, const Tensor* dstTensor) {
    if (NO_EXECUTION == mCLRuntime->pExecutionStatus) {
        mOpenCLRuntime->commandQueue().finish();
        return NO_EXECUTION;
    }
    if (toCpu || Tensor::MAP_TENSOR_READ == mtype) {
        _recordCLErrorStrict(mOpenCLRuntime->commandQueue().finish(), "onSync finish");
        if (NO_EXECUTION == mCLRuntime->pExecutionStatus) {
            return NO_EXECUTION;
        }
    }
    return 0;
}

bool CLRuntime::convertFromDevice(const Tensor* srcTensor, const Tensor* dstTensor, MNN_DATA_FORMAT data_format,
                                  int precision, int backend_memtype, bool svmFlag, int memtype) const {
#ifdef __ANDROID__
    if (MNN_MEMORY_AHARDWAREBUFFER == memtype) {
        if (!convertBetweenAHDandCLmem(const_cast<Tensor*>(srcTensor), const_cast<Tensor*>(dstTensor),
                                       mOpenCLRuntime.get(), precision, backend_memtype, false, true)) {
            markExecutionFailed("convertBetweenAHDandCLmem download");
            return false;
        }
        return true;
    }
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
    if (backend_memtype == BUFFER) {
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
        int cPack = TensorUtils::getTensorChannelPack(srcTensor);
        if (cPack == 16 && mOpenCLRuntime->isSupportedIntelSubgroup()) {
            bool converted = false;
            switch (data_format) {
                case MNN_DATA_FORMAT_NHWC:
                    converted = OpenCL::convertNC4HW4OrNC16HW16BufferToNCHWOrNHWCBuffer(
                        srcTensor, const_cast<Tensor*>(dstTensor), "nc16hw16_buffer_to_nhwc_buffer",
                        mOpenCLRuntime.get(), precision, true, false, svmFlag);
                    break;
                case MNN_DATA_FORMAT_NCHW:
                    converted = OpenCL::convertNC4HW4OrNC16HW16BufferToNCHWOrNHWCBuffer(
                        srcTensor, const_cast<Tensor*>(dstTensor), "nc16hw16_buffer_to_nchw_buffer",
                        mOpenCLRuntime.get(), precision, true, false, svmFlag);
                    break;
                case MNN_DATA_FORMAT_NC4HW4:
                    converted = OpenCL::convertNC4HW4BufferBetweenNC16HW16Buffer(
                        srcTensor, const_cast<Tensor*>(dstTensor), "nc16hw16_buffer_to_nc4hw4_buffer",
                        mOpenCLRuntime.get(), precision, OutTrans, false, svmFlag, false, true);
                    break;
                default:
                    MNN_PRINT("output data format not support for subgroup!\n");
                    break;
            }
            if (!converted) {
                markExecutionFailed("subgroup buffer download");
            }
            return converted;
        } else
#endif
            if (!OpenCL::convertBufferToBuffer(const_cast<Tensor*>(srcTensor), const_cast<Tensor*>(dstTensor),
                                               mOpenCLRuntime.get(), precision, precision, precision, false, true, true,
                                               svmFlag)) {
            markExecutionFailed("convertBufferToBuffer download");
            return false;
        }
        return true;
    } else
#endif /* MNN_OPENCL_BUFFER_CLOSED */
    {
        switch (data_format) {
            case MNN_DATA_FORMAT_NHWC:
                if (!OpenCL::convertImageToNHWCBuffer(srcTensor, const_cast<Tensor*>(dstTensor), mOpenCLRuntime.get(),
                                                      precision, false, svmFlag)) {
                    markExecutionFailed("convertImageToNHWCBuffer");
                    return false;
                }
                return true;
            case MNN_DATA_FORMAT_NCHW:
                if (!OpenCL::convertImageToNCHWBuffer(srcTensor, const_cast<Tensor*>(dstTensor), mOpenCLRuntime.get(),
                                                      precision, false, svmFlag)) {
                    markExecutionFailed("convertImageToNCHWBuffer");
                    return false;
                }
                return true;
            case MNN_DATA_FORMAT_NC4HW4:
                if (!OpenCL::convertImageToNC4HW4Buffer(srcTensor, const_cast<Tensor*>(dstTensor), mOpenCLRuntime.get(),
                                                        precision, false, svmFlag)) {
                    markExecutionFailed("convertImageToNC4HW4Buffer");
                    return false;
                }
                return true;
            default:
                markExecutionFailed("convertFromDevice unsupported format");
                return false;
        }
    }
}

void OpenCLBackend::copyFromDevice(const Tensor* srcTensor, const Tensor* dstTensor) const {
    if (NO_ERROR != mCLRuntime->pExecutionStatus) {
        MNN_ERROR("copyFromDevice skipped, runtime in error state %d\n", mCLRuntime->pExecutionStatus);
        return;
    }
    auto needSize = dstTensor->size();
    auto shape = tensorShapeFormat(srcTensor);
    auto srcDimensionFormat = TensorUtils::getDescribe(srcTensor)->dimensionFormat;
    auto dstDimensionFormat = TensorUtils::getDescribe(dstTensor)->dimensionFormat;
    auto memType = dstTensor->buffer().flags;
    bool directCopy =
        BUFFER == mMemType && (srcDimensionFormat == dstDimensionFormat || srcTensor->dimensions() <= 1) &&
        MNN::MNN_DATA_FORMAT_NC4HW4 != dstDimensionFormat && MNN_DATA_FORMAT_NC4HW4 != srcDimensionFormat &&
        (getDataType(srcTensor) == getDataType(dstTensor)) && memType != MNN_MEMORY_AHARDWAREBUFFER;
    if (mPrecision != BackendConfig::Precision_High) { // Fp16
        if (dstTensor->getType().code == halide_type_float) {
            directCopy = false;
        }
    }
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
    if (mOpenCLRuntime->isSupportedIntelSubgroup()) {
        int cPack = TensorUtils::getTensorChannelPack(srcTensor);
        if (cPack == 16) {
            directCopy = false;
        }
    }
#endif
    void* hostPtr = dstTensor->host<float>();
    if (directCopy) {
        _recordCLErrorStrict(
            mOpenCLRuntime->commandQueue().enqueueReadBuffer(openCLBuffer(srcTensor), CL_TRUE, 0, needSize, hostPtr),
            "copyFromDevice enqueueReadBuffer");
        return;
    }

    if (!_allocHostBuffer(needSize, dstTensor)) {
        markExecutionFailed("copyFromDevice allocHostBuffer");
        return;
    }

    MNN::Tensor interTensor(dstTensor, dstTensor->getDimensionType(), false);
    interTensor.buffer().device = (uint64_t)mHostBuffer.second.get();
    TensorUtils::getDescribe(&interTensor)->dimensionFormat = dstDimensionFormat;

    // Convert format; on failure markExecutionFailed already ran, and reading the stale
    // staging buffer would only hand the caller data that does not match this execution.
    if (!mCLRuntime->convertFromDevice(srcTensor, (const Tensor*)&interTensor, dstDimensionFormat, mPrecision, mMemType,
                                       false)) {
        return;
    }
    mOpenCLRuntime->printEventTime();

    cl_int res;
#if defined(ENABLE_OPENCL_TIME_PROFILER) && !defined(MNN_GPU_PROFILE_SILENT)
    mOpenCLRuntime->commandQueue().finish();
    {
        AUTOTIME;
        res = mOpenCLRuntime->commandQueue().enqueueReadBuffer(*mHostBuffer.second, CL_TRUE, 0, needSize, hostPtr);
    }
#else
    res = mOpenCLRuntime->commandQueue().enqueueReadBuffer(*mHostBuffer.second, CL_TRUE, 0, needSize, hostPtr);
#endif
    _recordCLErrorStrict(res, "copyFromDevice enqueueReadBuffer staging");
}

void CLRuntime::markExecutionFailed(const char* info) const {
    MNN_ERROR("CL execution failed, info:%s \n", info);
    pExecutionStatus = NO_EXECUTION;
    mResetStatusOnNextExecute = true;
}

void CLRuntime::convertToDevice(const Tensor* srcTensor, const Tensor* dstTensor, MNN_DATA_FORMAT data_format,
                                int precision, int backend_memtype, bool svmFlag, int memtype) const {
    // Format: Host -> OpenCL
#ifdef __ANDROID__
    if (MNN_MEMORY_AHARDWAREBUFFER == memtype) {
        convertBetweenAHDandCLmem(const_cast<Tensor*>(srcTensor), const_cast<Tensor*>(dstTensor), mOpenCLRuntime.get(),
                                  precision, backend_memtype, true, false);
        return;
    }
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
    if (backend_memtype == BUFFER) {
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
        int cPack = TensorUtils::getTensorChannelPack(dstTensor);
        if (cPack == 16 && mOpenCLRuntime->isSupportedIntelSubgroup()) {
            if (MNN_DATA_FORMAT_NHWC == data_format) {
                OpenCL::converNCHWOrNHWCBufferToNC4HW4OrNC16HW16Buffer(
                    srcTensor, const_cast<Tensor*>(dstTensor), "nhwc_buffer_to_nc16hw16_buffer", mOpenCLRuntime.get(),
                    precision, true, false, svmFlag);
            } else if (MNN_DATA_FORMAT_NCHW == data_format) {
                OpenCL::converNCHWOrNHWCBufferToNC4HW4OrNC16HW16Buffer(
                    srcTensor, const_cast<Tensor*>(dstTensor), "nchw_buffer_to_nc16hw16_buffer", mOpenCLRuntime.get(),
                    precision, true, false, svmFlag);
            } else if (MNN_DATA_FORMAT_NC4HW4 == data_format) {
                OpenCL::convertNC4HW4BufferBetweenNC16HW16Buffer(
                    srcTensor, const_cast<Tensor*>(dstTensor), "nc4hw4_buffer_to_nc16hw16_buffer", mOpenCLRuntime.get(),
                    precision, InpTrans, false, svmFlag, true, false);
            } else {
                MNN_PRINT("input data format not support or subgroup\n");
                MNN_ASSERT(false);
            }
        } else
#endif
            if (!OpenCL::convertBufferToBuffer(const_cast<Tensor*>(srcTensor), const_cast<Tensor*>(dstTensor),
                                               mOpenCLRuntime.get(), precision, precision, precision, true, false,
                                               false, svmFlag)) {
            markExecutionFailed("convertBufferToBuffer");
        }
    } else
#endif /* MNN_OPENCL_BUFFER_CLOSED */
    {
        if (MNN_DATA_FORMAT_NHWC == data_format) {
            if (!OpenCL::convertNHWCBufferToImage(srcTensor, const_cast<Tensor*>(dstTensor), mOpenCLRuntime.get(),
                                                  precision, false, svmFlag)) {
                markExecutionFailed("convertNHWCBufferToImage");
            }
        } else if (MNN_DATA_FORMAT_NCHW == data_format) {
            if (!OpenCL::convertNCHWBufferToImage(srcTensor, const_cast<Tensor*>(dstTensor), mOpenCLRuntime.get(),
                                                  precision, false, svmFlag)) {
                markExecutionFailed("convertNCHWBufferToImage");
            }
        } else if (MNN_DATA_FORMAT_NC4HW4 == data_format) {
            if (!OpenCL::convertNC4HW4BufferToImage(srcTensor, const_cast<Tensor*>(dstTensor), mOpenCLRuntime.get(),
                                                    precision, false, svmFlag)) {
                markExecutionFailed("convertNC4HW4BufferToImage");
            }
        } else {
            MNN_PRINT("data format not support\n");
            MNN_ASSERT(false);
        }
    }
}

void OpenCLBackend::copyToDevice(const Tensor* srcTensor, const Tensor* dstTensor) const {
    _resetTransientStatusIfNeeded();
    if (NO_ERROR != mCLRuntime->pExecutionStatus) {
        MNN_ERROR("copyToDevice skipped, runtime in error state %d\n", mCLRuntime->pExecutionStatus);
        mUploadPending.insert(dstTensor);
        return;
    }
    struct UploadGuard {
        const OpenCLBackend* self;
        const Tensor* dst;
        ~UploadGuard() {
            if (NO_ERROR != self->mCLRuntime->pExecutionStatus) {
                self->mCLRuntime->mResetStatusOnNextExecute = false;
                self->mUploadPending.insert(dst);
            } else {
                self->mUploadPending.erase(dst);
            }
        }
    } uploadGuard{this, dstTensor};
    auto needSize = srcTensor->size();
    auto shape = tensorShapeFormat(srcTensor);
    auto srcDimensionFormat = TensorUtils::getDescribe(srcTensor)->dimensionFormat;
    auto dstDimensionFormat = TensorUtils::getDescribe(dstTensor)->dimensionFormat;
    auto memType = srcTensor->buffer().flags;
    void* hostPtr = srcTensor->host<float>();
    // 1*1*1*1 don't need convert
    if (BUFFER == mMemType && srcTensor->getType().code == halide_type_float &&
        mPrecision != BackendConfig::Precision_High && 1 == shape[0] * shape[1] * shape[2] * shape[3]) {
        needSize /= 2;
        void* tmpPtr = malloc(needSize);
        if (nullptr == tmpPtr) {
            markExecutionFailed("copyToDevice malloc");
            return;
        }
        ((half_float::half*)tmpPtr)[0] = (half_float::half)(((float*)hostPtr)[0]);
        _recordCLErrorStrict(
            mOpenCLRuntime->commandQueue().enqueueWriteBuffer(openCLBuffer(dstTensor), CL_TRUE, 0, needSize, tmpPtr),
            "copyToDevice enqueueWriteBuffer half");
        free(tmpPtr);
        return;
    }

    bool directCopy = BUFFER == mMemType &&
                      (srcDimensionFormat == dstDimensionFormat || srcTensor->dimensions() <= 1) &&
                      MNN_DATA_FORMAT_NC4HW4 != dstDimensionFormat && MNN_DATA_FORMAT_NC4HW4 != srcDimensionFormat &&
                      (getDataType(srcTensor) == getDataType(dstTensor)) && memType != MNN_MEMORY_AHARDWAREBUFFER;
    if (mPrecision != BackendConfig::Precision_High) { // Fp16
        if (dstTensor->getType().code == halide_type_float) {
            directCopy = false;
        }
    }
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
    if (mOpenCLRuntime->isSupportedIntelSubgroup()) {
        int cPack = TensorUtils::getTensorChannelPack(dstTensor);
        if (cPack == 16) {
            directCopy = false;
        }
    }
#endif
    if (directCopy) {
        _recordCLErrorStrict(
            mOpenCLRuntime->commandQueue().enqueueWriteBuffer(openCLBuffer(dstTensor), CL_TRUE, 0, needSize, hostPtr),
            "copyToDevice enqueueWriteBuffer");
        return;
    }

    if (!_allocHostBuffer(needSize, srcTensor)) {
        markExecutionFailed("copyToDevice allocHostBuffer");
        return;
    }

    MNN::Tensor interTensor(srcTensor, srcTensor->getDimensionType(), false);
    interTensor.buffer().device = (uint64_t)mHostBuffer.second.get();
    TensorUtils::getDescribe(&interTensor)->dimensionFormat = srcDimensionFormat;

#if defined(ENABLE_OPENCL_TIME_PROFILER) && !defined(MNN_GPU_PROFILE_SILENT)
    mOpenCLRuntime->commandQueue().finish();
    {
        AUTOTIME;
        mOpenCLRuntime->commandQueue().enqueueWriteBuffer(*mHostBuffer.second, CL_TRUE, 0, needSize, hostPtr);
    }
#else
    auto res = mOpenCLRuntime->commandQueue().enqueueWriteBuffer(*mHostBuffer.second, CL_TRUE, 0, needSize, hostPtr);
    if (res != CL_SUCCESS) {
        _recordCLErrorStrict(res, "copyToDevice enqueueWriteBuffer staging");
        return;
    }
#endif

    // Covert format
    mCLRuntime->convertToDevice((const Tensor*)&interTensor, dstTensor, srcDimensionFormat, mPrecision, mMemType,
                                false);
}

void OpenCLBackend::copyBetweenDevice(const Tensor* srcTensor, const Tensor* dstTensor) const {
    int srcMemtype = srcTensor->buffer().flags;
    int dstMemtype = dstTensor->buffer().flags;
    if (MNN_FORWARD_CPU == srcMemtype && MNN_FORWARD_CPU == dstMemtype) {
        mCLRuntime->copyBetweenDevice(srcTensor, dstTensor, mPrecision, mMemType);
    } else {
        const Tensor* hostTensor = MNN_FORWARD_CPU != srcMemtype ? srcTensor : dstTensor;
        const Tensor* deviceTensor = MNN_FORWARD_CPU == srcMemtype ? srcTensor : dstTensor;
        MNN_DATA_FORMAT data_format = TensorUtils::getDescribe(deviceTensor)->dimensionFormat;

        bool alloc_error = _allocHostBuffer(0, hostTensor);
        if (false == alloc_error) {
            MNN_ERROR("Alloc _allocHostBuffer error\n");
            return;
        }

        // Covert format
        if (MNN_FORWARD_CPU != srcMemtype) {
            mCLRuntime->convertToDevice(hostTensor, deviceTensor, data_format, mPrecision, mMemType, false, srcMemtype);
        } else {
            mCLRuntime->convertFromDevice(deviceTensor, hostTensor, data_format, mPrecision, mMemType, false,
                                          dstMemtype);
        }
    }
}

void CLRuntime::copyBetweenDevice(const Tensor* srcTensor, const Tensor* dstTensor, int precision,
                                  int backend_memtype) const {
    int input_precision = ((OpenCLBackend*)(TensorUtils::getDescribeOrigin(srcTensor)->getBackend()))->getPrecision();
    int output_precision = ((OpenCLBackend*)(TensorUtils::getDescribeOrigin(dstTensor)->getBackend()))->getPrecision();
#ifndef MNN_OPENCL_BUFFER_CLOSED
    if (backend_memtype == BUFFER) {
        if (!OpenCL::convertBufferToBuffer(const_cast<Tensor*>(srcTensor), const_cast<Tensor*>(dstTensor),
                                           mOpenCLRuntime.get(), input_precision, output_precision, precision, true,
                                           true)) {
            markExecutionFailed("convertBufferToBuffer upload");
        }
    } else
#endif /* MNN_OPENCL_BUFFER_CLOSED */
        if (input_precision == output_precision) {
            std::vector<int> bufferShape = MNN::OpenCL::tensorShapeFormat(srcTensor);

            mOpenCLRuntime.get()->commandQueue().enqueueCopyImage(
                openCLImage(srcTensor), openCLImage(dstTensor), {0, 0, 0}, {0, 0, 0},
                {(size_t)bufferShape[2] * UP_DIV(bufferShape[3], 4), (size_t)bufferShape[0] * bufferShape[1], 1});
        } else {
            if (!OpenCL::convertImageToImage(const_cast<Tensor*>(srcTensor), const_cast<Tensor*>(dstTensor),
                                             mOpenCLRuntime.get(), input_precision, output_precision, precision)) {
                markExecutionFailed("convertImageToImage");
            }
        }
    return;
}

void OpenCLBackend::onCopyBuffer(const Tensor* srcTensor, const Tensor* dstTensor) const {
#ifdef LOG_VERBOSE
    MNN_PRINT("Start onCopyBuffer !\n");
#endif
    if (srcTensor->host<float>() != nullptr) {
        copyToDevice(srcTensor, dstTensor);
    } else if (dstTensor->host<void>() != nullptr) {
        copyFromDevice(srcTensor, dstTensor);
    } else {
        copyBetweenDevice(srcTensor, dstTensor);
    }

#ifdef LOG_VERBOSE
    MNN_PRINT("end onCopyBuffer !\n");
#endif
}

void OpenCLBackend::freeMapBuffer(MapBuffer& mb) {
#ifdef MNN_OPENCL_SVM_ENABLE
    if (mb.svm) {
        clSVMFree(mOpenCLRuntime->context().get(), mb.ptr);
        mb.ptr = nullptr;
        return;
    }
#endif
    free(mb.ptr);
    mb.ptr = nullptr;
}

void* OpenCLBackend::allocMapTensorMemory(int length, bool svmFlag, cl_device_svm_capabilities svm_cap_) {
    // Recycle only buffers whose holder already unmapped; an outstanding mapping keeps its
    // memory and the new map gets an independent buffer, so holders never alias each other.
    for (auto& mb : mMapBuffers) {
        if (!mb.inUse && !mb.pendingRelease && mb.svm == svmFlag && mb.size >= length) {
            mb.inUse = true;
            return mb.ptr;
        }
    }

    void* ptr = nullptr;
    bool actualSvm = false;
#ifdef MNN_OPENCL_SVM_ENABLE
    if (svmFlag) {
        cl_svm_mem_flags flags = CL_MEM_READ_WRITE;
        flags |= (svm_cap_ & CL_DEVICE_SVM_FINE_GRAIN_BUFFER) ? CL_MEM_SVM_FINE_GRAIN_BUFFER : 0;
        flags |= ((svm_cap_ & CL_DEVICE_SVM_FINE_GRAIN_BUFFER) && (svm_cap_ & CL_DEVICE_SVM_ATOMICS))
                     ? CL_MEM_SVM_ATOMICS
                     : 0;

        ptr = clSVMAlloc(mOpenCLRuntime->context().get(), flags, length, 0);
        if (nullptr == ptr) {
            MNN_PRINT("SVM Alloc Failed\n");
            return nullptr;
        }
        actualSvm = true;
    } else
#endif
    {
        ptr = malloc(length);
        if (nullptr == ptr) {
            // Don't poison pExecutionStatus; Tensor::map's fallback reports the failure.
            MNN_ERROR("allocMapTensorMemory malloc %d bytes failed\n", length);
            return nullptr;
        }
    }
    MapBuffer mb;
    mb.ptr = ptr;
    mb.size = length;
    mb.svm = actualSvm;
    mb.inUse = true;
    mMapBuffers.push_back(mb);
    return ptr;
}

void* OpenCLBackend::onMapTensor(Tensor::MapType mtype, Tensor::DimensionType dtype, const Tensor* srcTensor) {
    if (NO_EXECUTION == mCLRuntime->pExecutionStatus) {
        return nullptr;
    }
    auto needSize = srcTensor->size();
    auto returnToPool = [this](void* ptr) {
        for (auto& mb : mMapBuffers) {
            if (mb.ptr == ptr) {
                mb.inUse = false;
                return;
            }
        }
    };
    auto dropFromPool = [this](void* ptr) {
        for (auto it = mMapBuffers.begin(); it != mMapBuffers.end(); ++it) {
            if (it->ptr == ptr) {
                freeMapBuffer(*it);
                mMapBuffers.erase(it);
                return;
            }
        }
    };
#ifdef MNN_OPENCL_SVM_ENABLE
    auto svm_cap_ = mOpenCLRuntime->getSvmCapabilities();
    bool use_svm = (svm_cap_ & CL_DEVICE_SVM_FINE_GRAIN_BUFFER); // support fine grain svm
    use_svm |= ((svm_cap_ & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER) &&
                mOpenCLRuntime->getGpuType() == ADRENO); // support coarse grain svm and adreno gpu

    if (mOpenCLRuntime->getCLVersion() > 1.99f && use_svm) { // CL version beyond 2.0 & support svm
        void* svmPtr = allocMapTensorMemory(needSize, true, svm_cap_);
        if (nullptr == svmPtr) {
            return nullptr;
        }

        if (mtype == Tensor::MAP_TENSOR_READ) {
            // tmpTensor alloc
            MNN::Tensor tmpTensor(srcTensor, dtype, false);
            tmpTensor.buffer().device = (uint64_t)svmPtr;

            // Convert format
            MNN_DATA_FORMAT format_type = MNN_DATA_FORMAT_NCHW;
            if (dtype == MNN::Tensor::TENSORFLOW) {
                format_type = MNN_DATA_FORMAT_NHWC;
            } else if (dtype == MNN::Tensor::CAFFE_C4) {
                format_type = MNN_DATA_FORMAT_NC4HW4;
            }
            mCLRuntime->convertFromDevice(srcTensor, &tmpTensor, format_type, mPrecision, mMemType, true);
        }

        if (svm_cap_ & CL_DEVICE_SVM_FINE_GRAIN_BUFFER) {
            // Make sure command finished
            _recordCLErrorStrict(mOpenCLRuntime->commandQueue().finish(), "onMapTensor finish");
            if (_drainDispatchError()) {
                returnToPool(svmPtr);
                return nullptr;
            }
            if (NO_EXECUTION == mCLRuntime->pExecutionStatus) {
                returnToPool(svmPtr);
                return nullptr;
            }
            return svmPtr;
        }

        auto map_flag = CL_MAP_WRITE;
        if (mtype == Tensor::MAP_TENSOR_READ) {
            map_flag = CL_MAP_READ;
        }

        cl_int res = clEnqueueSVMMap(mOpenCLRuntime->commandQueue().get(), true, map_flag, svmPtr, needSize, 0, nullptr,
                                     nullptr);

        _recordCLError(res, "svm_map");
        if (CL_SUCCESS != res) {
            _recordCLError(mOpenCLRuntime->commandQueue().finish(), "svm_map fail finish");
            dropFromPool(svmPtr);
            return nullptr;
        }
        _drainDispatchError();
        if (NO_EXECUTION == mCLRuntime->pExecutionStatus) {
            _recordCLError(clEnqueueSVMUnmap(mOpenCLRuntime->commandQueue().get(), svmPtr, 0, nullptr, nullptr),
                           "svm_map abort unmap");
            _recordCLError(mOpenCLRuntime->commandQueue().finish(), "svm_map abort finish");
            dropFromPool(svmPtr);
            return nullptr;
        }
        return svmPtr;
    }
#endif

    /**
    Not Support Svm, Use onopyBuffer
     */
    void* hostBuf = allocMapTensorMemory(needSize, false);
    if (nullptr == hostBuf) {
        return nullptr;
    }

    if (mtype == Tensor::MAP_TENSOR_READ) {
        // tmpTensor alloc
        MNN::Tensor tmpTensor(srcTensor, dtype, false);
        tmpTensor.buffer().host = (uint8_t*)hostBuf;

        // use onCopyBuffer
        onCopyBuffer(srcTensor, &tmpTensor);
    }
    _drainDispatchError();
    if (NO_EXECUTION == mCLRuntime->pExecutionStatus) {
        returnToPool(hostBuf);
        return nullptr;
    }
    return hostBuf;
}

bool OpenCLBackend::onUnmapTensor(Tensor::MapType mtype, Tensor::DimensionType dtype, const Tensor* dstTensor,
                                  void* mapPtr) {
    size_t index = mMapBuffers.size();
    for (size_t i = 0; i < mMapBuffers.size(); ++i) {
        if (mMapBuffers[i].ptr == mapPtr) {
            index = i;
            break;
        }
    }
    if (index == mMapBuffers.size()) {
        // Never handed out by onMapTensor: it is the fallback buffer Tensor::map allocated
        // itself, so let Tensor::unmap free it.
        return false;
    }
    auto& mb = mMapBuffers[index];
    auto releaseIfPending = [this, &mb, index]() {
        if (mb.pendingRelease) {
            freeMapBuffer(mb);
            mMapBuffers.erase(mMapBuffers.begin() + index);
        }
    };
    if (!mb.inUse) {
        // Already returned by a previous unmap; nothing to write back.
        releaseIfPending();
        return true;
    }
    mb.inUse = false;

    if (NO_EXECUTION == mCLRuntime->pExecutionStatus) {
#ifdef MNN_OPENCL_SVM_ENABLE
        if (mb.svm && NO_EXECUTION != mCLRuntime->pCurrentStatus) {
            auto svm_cap_ = mOpenCLRuntime->getSvmCapabilities();
            if (!(svm_cap_ & CL_DEVICE_SVM_FINE_GRAIN_BUFFER)) {
                cl_int res = clEnqueueSVMUnmap(mOpenCLRuntime->commandQueue().get(), mapPtr, 0, nullptr, nullptr);
                _recordCLError(res, "svm_unmap (broken runtime)");
                _recordCLError(mOpenCLRuntime->commandQueue().finish(), "svm_unmap (broken runtime) finish");
            }
        }
#endif
        releaseIfPending();
        return true;
    }
#ifdef MNN_OPENCL_SVM_ENABLE
    auto svm_cap_ = mOpenCLRuntime->getSvmCapabilities();
    if (mb.svm) { // CL version beyond 2.0 & support svm

        // If COARSE_SVM, Unmap first
        if (!(svm_cap_ & CL_DEVICE_SVM_FINE_GRAIN_BUFFER)) {
            cl_int res = clEnqueueSVMUnmap(mOpenCLRuntime->commandQueue().get(), mapPtr, 0, nullptr, nullptr);
            _recordCLErrorStrict(res, "svm_unmap");
        }

        if (mtype == Tensor::MAP_TENSOR_WRITE) {
            // interTensor alloc
            MNN::Tensor interTensor(dstTensor, dtype, false);
            interTensor.buffer().device = (uint64_t)mapPtr;

            // Convert format
            MNN_DATA_FORMAT format_type = MNN_DATA_FORMAT_NCHW;
            if (dtype == MNN::Tensor::TENSORFLOW) {
                format_type = MNN_DATA_FORMAT_NHWC;
            } else if (dtype == MNN::Tensor::CAFFE_C4) {
                format_type = MNN_DATA_FORMAT_NC4HW4;
            }
            mCLRuntime->convertToDevice(&interTensor, dstTensor, format_type, mPrecision, mMemType, true);
        }
        _recordCLErrorStrict(mOpenCLRuntime->commandQueue().finish(), "onUnmapTensor finish");

        releaseIfPending();
        return true;
    }
#endif

    /**
    Not Support Svm, Use onopyBuffer
     */
    if (mtype == Tensor::MAP_TENSOR_WRITE) {
        // srcTensor alloc
        MNN::Tensor srcTensor(dstTensor, dtype, false);
        srcTensor.buffer().host = (uint8_t*)mapPtr;

        // use onCopyBuffer
        onCopyBuffer(&srcTensor, dstTensor);
    }
    releaseIfPending();
    return true;
}

bool OpenCLBackend::addCreator(std::pair<OpType, GpuMemObject> t, Creator* c) {
    auto map = gCreator();
    if (map->find(t) != map->end()) {
        MNN_PRINT("Error: %d type, %d GpuMemObject has be added\n", t.first, t.second);
        return false;
    }
    map->insert(std::make_pair(t, c));
    return true;
}

// -----------------------------------------------------------------------------
// Runtime Register
// -----------------------------------------------------------------------------
class CLRuntimeCreator : public RuntimeCreator {
    virtual Runtime* onCreate(const Backend::Info& info) const {
#ifdef MNN_USE_LIB_WRAPPER
        OpenCLSymbolsOperator::createOpenCLSymbolsOperatorSingleInstance();
        if (nullptr == OpenCLSymbolsOperator::getOpenclSymbolsPtr()) {
            MNN_PRINT("OpenCL init error, fallback ... \n");
            return nullptr;
        }
        if (true == OpenCLSymbolsOperator::getOpenclSymbolsPtr()->isError()) {
            MNN_PRINT("Parsing OpenCL symbols error !!! \n");
            return nullptr;
        }
#endif
        auto rt = new CLRuntime(info);
        if (rt->isCLRuntimeError() == true) {
            delete rt;
            return nullptr;
        }
        return rt;
    }
    virtual bool onValid(Backend::Info& info) const { return true; }
};

DataType OpenCLBackend::getDataType(const Tensor* tensor) const {
    auto des = TensorUtils::getDescribe(tensor);
    if (nullptr != des->quantAttr.get() && des->applyQuant) {
        return des->quantAttr->type;
    }
    return DataType_DT_FLOAT;
}

cl_channel_type OpenCLBackend::fpType() {
    if (mPrecision != BackendConfig::Precision_High) {
        return CL_HALF_FLOAT;
    }
    return CL_FLOAT;
}

int OpenCLBackend::fpBytes() {
    return (fpType() == CL_FLOAT ? sizeof(float) : sizeof(half_float::half));
}

void OpenCLBackend::enqeueRecord() const {
#if !defined(ENABLE_OPENCL_TIME_PROFILER) && defined(MNN_USE_LIB_WRAPPER)
    if (mUseRecordQueue && !mDivideOpRecord) {
        for (int i = 0; i < mRecordings.size(); ++i) {
            std::vector<cl_array_arg_qcom> update_kernel_args;
            std::vector<cl_workgroup_qcom> update_global_size;
            std::vector<cl_workgroup_qcom> update_local_size;
            for (int j = 0; j < mRecordings[i].updateInfo.size(); ++j) {
                for (int k = 0; k < mRecordings[i].updateInfo[j]->update_kernel_args.size(); ++k) {
                    update_kernel_args.emplace_back(mRecordings[i].updateInfo[j]->update_kernel_args[k]);
                }
                for (int k = 0; k < mRecordings[i].updateInfo[j]->update_global_size.size(); ++k) {
                    update_global_size.emplace_back(mRecordings[i].updateInfo[j]->update_global_size[k]);
                }
                for (int k = 0; k < mRecordings[i].updateInfo[j]->update_local_size.size(); ++k) {
                    update_local_size.emplace_back(mRecordings[i].updateInfo[j]->update_local_size[k]);
                }
            }
            cl_int res = mOpenCLRuntime->commandQueue().EnqueueRecordingQCOM(
                mRecordings[i].record, update_kernel_args.size(), update_kernel_args.data(), 0, nullptr,
                update_global_size.size(), update_global_size.data(), update_local_size.size(),
                update_local_size.data(), 0, nullptr, nullptr);
            // A failed replay means this frame never ran, so it must reach runSession's caller.
            _recordCLErrorStrict(res, "EnqueueRecordingQCOM");
        }
        // No finish() here: the queue is in-order, so this frame's replays run
        // after the previous frame's without CPU-side sync, and every point
        // that reads GPU results on the host (copyFromDevice / readMap) does
        // its own blocking transfer. Syncing per frame serialized the CPU
        // submit path against the whole GPU timeline (~7.6ms/token exposed
        // wait on 8gen4 decode); releaseRecord covers the resize path.
    }
#endif
}

void OpenCLBackend::releaseRecord() {
#if !defined(ENABLE_OPENCL_TIME_PROFILER) && defined(MNN_USE_LIB_WRAPPER)
    if (!mRecordings.empty()) {
        // enqeueRecord no longer syncs per frame; make sure nothing is still
        // in flight before the recordings (and later the buffers) go away.
        // This runs on resize only, so the stall is rare and cheap.
        mOpenCLRuntime->commandQueue().finish();
        for (int i = 0; i < mRecordings.size(); ++i) {
            cl_int res = clReleaseRecordingQCOM(mRecordings[i].record);
            MNN_CHECK_CL_SUCCESS(res, "clReleaseRecordingQCOM");
        }
        mRecordings.clear();
        // Reset alongside the container: a resize that bailed out early can be retried, and a stale
        // count would make the next recording call back() on the now-empty mRecordings.
        mRecordNums = 0;
    }
#endif
}

void OpenCLBackend::startRecord(cl_recording_qcom& recording) {
#if !defined(ENABLE_OPENCL_TIME_PROFILER) && defined(MNN_USE_LIB_WRAPPER)
    if (!mUseRecordQueue) {
        return;
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("start startRecord !\n");
#endif
    cl_int res = CL_SUCCESS;
    if (mDivideOpRecord) {
        if (recording != NULL) {
            clReleaseRecordingQCOM(recording);
        }
        recording = mOpenCLRuntime->recordableQueue().NewRecordingQCOM(&res);
        MNN_CHECK_CL_SUCCESS(res, "clNewRecordingQCOM");
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("end startRecord !\n");
#endif
#endif // ENABLE_OPENCL_TIME_PROFILER
}

void OpenCLBackend::endRecord(cl_recording_qcom& recording, bool flag) {
#if !defined(ENABLE_OPENCL_TIME_PROFILER) && defined(MNN_USE_LIB_WRAPPER)
    if (!mUseRecordQueue) {
        return;
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("start endRecord !\n");
#endif
    if (mDivideOpRecord) {
        cl_int res = CL_SUCCESS;
        res = clEndRecordingQCOM(recording);
        MNN_CHECK_CL_SUCCESS(res, "clEndRecordingQCOM");
    } else if (flag) {
        // endRecord for last kernel be recorded when record mode is MNN_GPU_RECORD_BATCH
        if (!mRecordings.empty()) {
            cl_int res = clEndRecordingQCOM(mRecordings.back().record);
            mRecordNums = 0;
            MNN_CHECK_CL_SUCCESS(res, "clEndRecordingQCOM");
        }
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("end endRecord !\n");
#endif
#endif // ENABLE_OPENCL_TIME_PROFILER
}

void OpenCLBackend::addRecord(cl_recording_qcom record, const std::vector<RecordUpdateInfo*>& updateInfo) {
#if !defined(ENABLE_OPENCL_TIME_PROFILER) && defined(MNN_USE_LIB_WRAPPER)
    if (mUseRecordQueue && mDivideOpRecord) {
        std::vector<cl_array_arg_qcom> args;
        std::vector<cl_workgroup_qcom> globalSizes;
        std::vector<cl_workgroup_qcom> localSizes;
        for (cl_uint dispatch = 0; dispatch < updateInfo.size(); ++dispatch) {
            for (auto arg : updateInfo[dispatch]->update_kernel_args) {
                arg.dispatch_index = dispatch;
                args.push_back(arg);
            }
            for (auto size : updateInfo[dispatch]->update_global_size) {
                size.dispatch_index = dispatch;
                globalSizes.push_back(size);
            }
            for (auto size : updateInfo[dispatch]->update_local_size) {
                size.dispatch_index = dispatch;
                localSizes.push_back(size);
            }
        }
        // Keep recorded kernels ordered with kernels submitted directly and with backend copies.
        const auto result = mOpenCLRuntime->commandQueue().EnqueueRecordingQCOM(
            record, args.size(), args.data(), 0, nullptr, globalSizes.size(), globalSizes.data(),
            localSizes.size(), localSizes.data(), 0, nullptr, nullptr);
        _recordCLErrorStrict(result, "EnqueueRecordingQCOM");
    }
#endif
}

void OpenCLBackend::recordKernel2d(const std::shared_ptr<KernelWrap>& kernelW, const std::vector<uint32_t>& gws,
                                   const std::vector<uint32_t>& lws, RecordUpdateInfo* updateInfo) {
#if !defined(ENABLE_OPENCL_TIME_PROFILER) && defined(MNN_USE_LIB_WRAPPER)
    if (!mUseRecordQueue) {
        return;
    }
    if (nullptr == kernelW) {
        markExecutionFailed("recordKernel2d: null kernel");
        mCLRuntime->mResetStatusOnNextExecute = false;
        return;
    }
    auto kernel = kernelW->get();
#ifdef LOG_VERBOSE
    MNN_PRINT("start record2dKernel !\n");
#endif
    cl_int res = CL_SUCCESS;
    if (!mDivideOpRecord) {
        RecordInfo info;
        int recordNum = mRecordNums == mUseRecordableQueueSize ? 0 : mRecordNums;
        if (updateInfo != nullptr) {
            for (int i = 0; i < updateInfo->update_kernel_args.size(); ++i) {
                updateInfo->update_kernel_args[i].dispatch_index = recordNum;
            }
            for (int i = 0; i < updateInfo->update_global_size.size(); ++i) {
                updateInfo->update_global_size[i].dispatch_index = recordNum;
            }
            for (int i = 0; i < updateInfo->update_local_size.size(); ++i) {
                updateInfo->update_local_size[i].dispatch_index = recordNum;
            }
            info.updateInfo.emplace_back(updateInfo);
        }
        if (mRecordNums == 0) {
            cl_recording_qcom recording = mOpenCLRuntime->recordableQueue().NewRecordingQCOM(&res);
            MNN_CHECK_CL_SUCCESS(res, "clNewRecordingQCOM");
            info.record = recording;
            mRecordings.emplace_back(info);
        } else if (mRecordNums == mUseRecordableQueueSize) {
            res = clEndRecordingQCOM(mRecordings.back().record);
            MNN_CHECK_CL_SUCCESS(res, "clEndRecordingQCOM");
            cl_recording_qcom recording = mOpenCLRuntime->recordableQueue().NewRecordingQCOM(&res);
            MNN_CHECK_CL_SUCCESS(res, "clNewRecordingQCOM");
            info.record = recording;
            mRecordings.emplace_back(info);
            mRecordNums = 0;
        } else if (updateInfo != nullptr) {
            auto& lastInfo = mRecordings.back();
            lastInfo.updateInfo.emplace_back(updateInfo);
        }
        mRecordNums++;
    }

    std::vector<uint32_t> internalGlobalWS = gws;
    for (size_t i = 0; i < 2; ++i) {
        internalGlobalWS[i] = ROUND_UP(gws[i], std::max((uint32_t)1, lws[i]));
    }

    if (lws[0] == 0 || lws[1] == 0) {
        res = mOpenCLRuntime->recordableQueue().enqueueNDRangeKernel(
            kernel, cl::NullRange, cl::NDRange(internalGlobalWS[0], internalGlobalWS[1]), cl::NullRange, nullptr,
            nullptr);

    } else {
        res = mOpenCLRuntime->recordableQueue().enqueueNDRangeKernel(
            kernel, cl::NullRange, cl::NDRange(internalGlobalWS[0], internalGlobalWS[1]), cl::NDRange(lws[0], lws[1]),
            nullptr, nullptr);
    }
    MNN_CHECK_CL_SUCCESS(res, "recordKernel2d");

#ifdef LOG_VERBOSE
    MNN_PRINT("end record2dKernel !\n");
#endif
#endif // ENABLE_OPENCL_TIME_PROFILER
}

void OpenCLBackend::recordKernel3d(const std::shared_ptr<KernelWrap>& kernelW, const std::vector<uint32_t>& gws,
                                   const std::vector<uint32_t>& lws, RecordUpdateInfo* updateInfo) {
#if !defined(ENABLE_OPENCL_TIME_PROFILER) && defined(MNN_USE_LIB_WRAPPER)
    if (!mUseRecordQueue) {
        return;
    }
    if (nullptr == kernelW) {
        markExecutionFailed("recordKernel3d: null kernel");
        mCLRuntime->mResetStatusOnNextExecute = false;
        return;
    }
    auto kernel = kernelW->get();
#ifdef LOG_VERBOSE
    MNN_PRINT("start record3dKernel !\n");
#endif
    cl_int res = CL_SUCCESS;
    std::vector<uint32_t> internalGlobalWS = gws;
    for (size_t i = 0; i < 3; ++i) {
        internalGlobalWS[i] = ROUND_UP(gws[i], std::max((uint32_t)1, lws[i]));
    }
    if (!mDivideOpRecord) {
        RecordInfo info;
        int recordNum = mRecordNums == mUseRecordableQueueSize ? 0 : mRecordNums;
        if (updateInfo != nullptr) {
            for (int i = 0; i < updateInfo->update_kernel_args.size(); ++i) {
                updateInfo->update_kernel_args[i].dispatch_index = recordNum;
            }
            for (int i = 0; i < updateInfo->update_global_size.size(); ++i) {
                updateInfo->update_global_size[i].dispatch_index = recordNum;
            }
            for (int i = 0; i < updateInfo->update_local_size.size(); ++i) {
                updateInfo->update_local_size[i].dispatch_index = recordNum;
            }
            info.updateInfo.emplace_back(updateInfo);
        }
        if (mRecordNums == 0) {
            cl_recording_qcom recording = mOpenCLRuntime->recordableQueue().NewRecordingQCOM(&res);
            MNN_CHECK_CL_SUCCESS(res, "clNewRecordingQCOM");
            info.record = recording;
            mRecordings.emplace_back(info);
        } else if (mRecordNums == mUseRecordableQueueSize) {
            res = clEndRecordingQCOM(mRecordings.back().record);
            MNN_CHECK_CL_SUCCESS(res, "clEndRecordingQCOM");
            cl_recording_qcom recording = mOpenCLRuntime->recordableQueue().NewRecordingQCOM(&res);
            MNN_CHECK_CL_SUCCESS(res, "clNewRecordingQCOM");
            info.record = recording;
            mRecordings.emplace_back(info);
            mRecordNums = 0;
        } else if (updateInfo != nullptr) {
            auto& lastInfo = mRecordings.back();
            lastInfo.updateInfo.emplace_back(updateInfo);
        }
        mRecordNums++;
    }

    if (lws[0] == 0 || lws[1] == 0 || lws[2] == 0) {
        res = mOpenCLRuntime->recordableQueue().enqueueNDRangeKernel(
            kernel, cl::NullRange, cl::NDRange(internalGlobalWS[0], internalGlobalWS[1], internalGlobalWS[2]),
            cl::NullRange, nullptr, nullptr);

    } else {
        res = mOpenCLRuntime->recordableQueue().enqueueNDRangeKernel(
            kernel, cl::NullRange, cl::NDRange(internalGlobalWS[0], internalGlobalWS[1], internalGlobalWS[2]),
            cl::NDRange(lws[0], lws[1], lws[2]), nullptr, nullptr);
    }
    MNN_CHECK_CL_SUCCESS(res, "recordKernel3d");

#ifdef LOG_VERBOSE
    MNN_PRINT("end record3dKernel !\n");
#endif
#endif // ENABLE_OPENCL_TIME_PROFILER
}

void OpenCLBackend::setGpuMode(const int cl_mode_num) {
    int totalSet = 0;
    bool isSet = (cl_mode_num & MNN_GPU_MEMORY_BUFFER);
    if (isSet) {
        mMemType = BUFFER;
        totalSet++;
    }
    isSet = (cl_mode_num & MNN_GPU_MEMORY_IMAGE);
    if (isSet) {
        mMemType = IMAGE;
        totalSet++;
    }
    auto gpuType = mOpenCLRuntime->getGpuType();
    if (mMemType == AUTO) {
        if (gpuType == MALI || gpuType == INTEL) {
            mMemType = BUFFER;
        } else {
            mMemType = IMAGE;
        }
    }
    if (totalSet > 1) {
        MNN_PRINT("set both BUFFER and IMAGE mode is not permitted, please check cl_mode:%x！\n", cl_mode_num);
    }
    totalSet = 0;
    isSet = (cl_mode_num & MNN_GPU_TUNING_NONE);
    if (isSet) {
        mTuneLevel = None;
        totalSet++;
    }
    isSet = (cl_mode_num & MNN_GPU_TUNING_FAST);
    if (isSet) {
        mTuneLevel = Fast;
        totalSet++;
    }
    isSet = (cl_mode_num & MNN_GPU_TUNING_NORMAL);
    if (isSet) {
        mTuneLevel = Normal;
        totalSet++;
    }
    isSet = (cl_mode_num & MNN_GPU_TUNING_HEAVY);
    if (isSet) {
        mTuneLevel = Heavy;
        totalSet++;
    }
    isSet = (cl_mode_num & MNN_GPU_TUNING_WIDE);
    if (isSet) {
        mTuneLevel = Wide;
        totalSet++;
    }
    if (totalSet != 1) {
        MNN_PRINT("set multi tuning mode is not permitted, please check cl_mode:%x！\n", cl_mode_num);
    }
    totalSet = 0;
    mUseRecordableQueueSize = mOpenCLRuntime->getUseRecordableQueueSize();
    mUseRecordQueue = ((cl_mode_num & MNN_GPU_RECORD_OP) || (cl_mode_num & MNN_GPU_RECORD_BATCH)) &&
                      mOpenCLRuntime->isSupportRecordQueue() && (mUseRecordableQueueSize > 0);
    isSet = (cl_mode_num & MNN_GPU_RECORD_OP);
    if (isSet) {
        mDivideOpRecord = true;
        totalSet++;
    }
    isSet = (cl_mode_num & MNN_GPU_RECORD_BATCH);
    if (isSet) {
        mDivideOpRecord = false;
        totalSet++;
    }
    if (totalSet > 1) {
        MNN_PRINT("set multi record kernel mode is not permitted, please check cl_mode:%x！\n", cl_mode_num);
    }
}
const Runtime* OpenCLBackend::getRuntime() {
    return mCLRuntime;
}

#ifdef MNN_OPENCL_SEP_BUILD
bool placeholder = []() {
    static std::once_flag createOnce;
    std::call_once(createOnce, []() { MNNInsertExtraRuntimeCreator(MNN_FORWARD_OPENCL, new CLRuntimeCreator, true); });
    return true;
}();
#else
void registerOpenCLRuntimeCreator() {
    registerOpenCLOps();
    MNNInsertExtraRuntimeCreator(MNN_FORWARD_OPENCL, new CLRuntimeCreator, true);
}
#endif
} // namespace OpenCL

} // namespace MNN
