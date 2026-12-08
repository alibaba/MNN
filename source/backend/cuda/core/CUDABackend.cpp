//
//  CUDABackend.cpp
//  MNN
//
//  Created by MNN on 2019/02/28.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "backend/cuda/core/CUDABackend.hpp"
#include "MNN_generated.h"
#include "CUDASmallUploadBytes.hpp"
#include "CUDADenseWeightCache.hpp"
#include <limits>
#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define MNN_CUDA_X86_HALF_UPLOAD
#include <cpuid.h>
#include <immintrin.h>
#endif
#include <algorithm>

#include <cstdlib>
#include <map>
#include <mutex>
#include "core/Macro.h"
#include "shape/SizeComputer.hpp"
#include "core/TensorUtils.hpp"
#include "execution/Raster.cuh"
#include "execution/Transpose.cuh"
#include "execution/MNNCUDADefine.hpp"
#include "execution/CastExecution.hpp"
#include "CUDATools.hpp"
#include "execution/FuseExecutionV2.hpp"
// #define MNN_CUDA_COPY_DEBUG

namespace MNN {
namespace CUDA {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
void registerCUDAIndexedLinear();
#endif

std::map<OpType, CUDABackend::Creator*>* gCreator() {
    static std::map<OpType, CUDABackend::Creator*>* creators = nullptr;
    static std::once_flag gOnce;
    std::call_once(gOnce, [&]() { creators = new std::map<OpType, CUDABackend::Creator*>; });
    return creators;
};
#ifdef MNN_CUDA_X86_HALF_UPLOAD
static bool supportsHalfUpload() {
    static const bool available = [] {
        unsigned a, b, c, d;
        return __builtin_cpu_supports("avx") && __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
    }();
    return available && (_mm_getcsr() & _MM_MASK_MASK) == _MM_MASK_MASK;
}

__attribute__((target("avx,f16c")))
static void packHalfUpload(const float* src, uint16_t* dst, size_t count) {
    const unsigned control = _mm_getcsr();
    const auto magnitude = _mm_set1_epi16(0x7fff), inf = _mm_set1_epi16(0x7c00);
    for (size_t i = 0; i < count; i += 8) {
        const auto h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        // cvt.rn.f16.f32 on CUDA produces 0x7fff for every NaN, including negative NaNs.
        const auto nan = _mm_cmpgt_epi16(_mm_and_si128(h, magnitude), inf);
        const auto bits = _mm_or_si128(_mm_and_si128(nan, magnitude), _mm_andnot_si128(nan, h));
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), bits);
    }
    _mm_sfence();
    _mm_setcsr(control);
}
#endif

class CUDADeviceScope {
public:
    explicit CUDADeviceScope(int device) {
        mStatus = cudaGetDevice(&mPreviousDevice);
        if (mStatus == cudaSuccess && mPreviousDevice != device) {
            mStatus = cudaSetDevice(device);
            mChanged = mStatus == cudaSuccess;
        }
    }
    ~CUDADeviceScope() {
        if (mChanged) {
            const auto error = cudaSetDevice(mPreviousDevice);
            if (error != cudaSuccess) {
                MNN_ERROR("CUDA copy device restoration failed: %s\n", cudaGetErrorString(error));
            }
        }
    }
    cudaError_t status() const { return mStatus; }
private:
    int mPreviousDevice = -1;
    bool mChanged = false;
    cudaError_t mStatus = cudaSuccess;
};
class CUDARuntimeAllocator : public BufferAllocator::Allocator {
public:
    CUDARuntimeAllocator(std::shared_ptr<CUDARuntime> rt) : mRuntime(std::move(rt)) {
        // Do nothing
    }
    virtual ~ CUDARuntimeAllocator() {
        CUDADeviceScope device(mRuntime->device_id());
        mRuntime.reset();
    }
    virtual MemChunk onAlloc(size_t size, size_t align) override {
        return MemChunk(mRuntime->alloc(size), 0);
    }
    virtual void onRelease(MemChunk ptr) override {
        CUDADeviceScope device(mRuntime->device_id());
        if (device.status() != cudaSuccess) {
            MNN_ERROR("CUDA allocator device selection failed: %s\n", cudaGetErrorString(device.status()));
            return;
        }
        mRuntime->free(ptr.first);
    }
private:
    std::shared_ptr<CUDARuntime> mRuntime;
};
class CUDACopyStaging {
public:
    explicit CUDACopyStaging(std::shared_ptr<CUDARuntime> runtime) : runtime(std::move(runtime)) {}
    ~CUDACopyStaging() {
        CUDADeviceScope device(runtime->device_id());
        if (device.status() != cudaSuccess) {
            MNN_ERROR("CUDA copy staging device selection failed: %s\n", cudaGetErrorString(device.status()));
            return;
        }
#ifdef MNN_CUDA_X86_HALF_UPLOAD
        if (hostHalf != nullptr) {
            cudaFreeHost(hostHalf);
        }
#endif
        if (storage != nullptr) {
            runtime->free(storage);
        }
        if (srcStorage != nullptr) {
            runtime->free(srcStorage);
        }
        runtime.reset();
    }
    std::shared_ptr<CUDARuntime> runtime;
    std::mutex mutex;
    uint8_t* storage = nullptr;
    size_t capacity = 0;
    uint8_t* srcStorage = nullptr;
    size_t srcCapacity = 0;
    CUDASmallUploadBytes srcBytes;
#ifdef MNN_CUDA_X86_HALF_UPLOAD
    uint16_t* hostHalf = nullptr;
    size_t hostHalfCapacity = 0;

    cudaError_t uploadHalf(const float* src, uint16_t* dst, size_t count) {
        std::lock_guard<std::mutex> lock(mutex);
        if (count > hostHalfCapacity) {
            uint16_t* buffer = nullptr;
            const auto status = cudaHostAlloc(reinterpret_cast<void**>(&buffer), count * sizeof(uint16_t),
                                              cudaHostAllocWriteCombined);
            if (status != cudaSuccess) {
                return status;
            }
            if (hostHalf) {
                cudaFreeHost(hostHalf);
            }
            hostHalf = buffer;
            hostHalfCapacity = count;
        }
        // Stream 0 copies one stripe while F16C packs the next. Wait before releasing the shared buffer.
        constexpr size_t stripe = 128 * 1024;
        cudaError_t copied = cudaSuccess;
        for (size_t i = 0; i < count; i += stripe) {
            const size_t n = std::min(stripe, count - i);
            packHalfUpload(src + i, hostHalf + i, n);
            copied = cudaMemcpyAsync(dst + i, hostHalf + i, n * sizeof(uint16_t), cudaMemcpyHostToDevice, 0);
            if (copied != cudaSuccess) {
                break;
            }
        }
        const auto completed = cudaStreamSynchronize(0);
        return completed == cudaSuccess ? copied : completed;
    }
#endif
    // POD-only optional policy: no default-path cache allocation or registry.
    bool denseCacheConfigured = false;
    bool denseCacheConfigValid = false;
    bool denseCachePoisoned = false;
    size_t denseCacheLimit = 0;
    size_t denseCacheUsed = 0;
    cudaError_t denseCacheFirstError = cudaSuccess;
};

bool CUDABackend::retainDenseWeightCacheOwners(DenseWeightCacheOwners* owners) const {
    if (!owners || !mStaticBufferPool || !mCUDARuntime || !mCopyStaging) {
        return false;
    }
    owners->staticPool = mStaticBufferPool;
    owners->runtime = mCUDARuntime;
    owners->state = mCopyStaging;
    owners->device = mCUDARuntime->device_id();
    return true;
}

DenseWeightCacheAdmission reserveDenseWeightCache(const DenseWeightCacheOwners& owners,
                                                  size_t bytes, size_t freeBytes, size_t totalBytes) {
    if (!owners.state || !owners.runtime || !owners.staticPool || bytes == 0 || totalBytes == 0) {
        return DenseWeightCacheAdmission::Declined;
    }
    auto& state = *owners.state;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.denseCachePoisoned) {
        return DenseWeightCacheAdmission::Poisoned;
    }
    if (!state.denseCacheConfigured) {
        state.denseCacheConfigured = true;
        const char* value = std::getenv("MNN_CUDA_DENSE_WEIGHT_CACHE_MB");
        if (!value) {
            const size_t eightGiB = size_t(8) * 1024 * 1024 * 1024;
            state.denseCacheLimit = std::min(eightGiB, totalBytes / 3);
            state.denseCacheConfigValid = true;
        } else if (value[0] != '\0') {
            size_t megabytes = 0;
            bool valid = true;
            for (const char* digit = value; *digit; ++digit) {
                if (*digit < '0' || *digit > '9' ||
                    megabytes > (std::numeric_limits<size_t>::max() - size_t(*digit - '0')) / 10) {
                    valid = false;
                    break;
                }
                megabytes = megabytes * 10 + size_t(*digit - '0');
            }
            const size_t mib = size_t(1024) * 1024;
            if (valid && megabytes <= std::numeric_limits<size_t>::max() / mib) {
                state.denseCacheLimit = megabytes * mib;
                state.denseCacheConfigValid = true;
            }
        }
    }
    if (!state.denseCacheConfigValid) {
        return DenseWeightCacheAdmission::InvalidConfiguration;
    }
    // This is logical aligned Tensor storage, not a bound on allocator fragmentation.
    if (state.denseCacheUsed > state.denseCacheLimit ||
        bytes > state.denseCacheLimit - state.denseCacheUsed ||
        bytes > freeBytes || freeBytes - bytes < totalBytes / 3) {
        return DenseWeightCacheAdmission::Declined;
    }
    state.denseCacheUsed += bytes;
    return DenseWeightCacheAdmission::Reserved;
}

void releaseDenseWeightCache(const DenseWeightCacheOwners& owners, size_t bytes) {
    if (!owners.state || bytes == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(owners.state->mutex);
    MNN_ASSERT(bytes <= owners.state->denseCacheUsed);
    if (bytes <= owners.state->denseCacheUsed) {
        owners.state->denseCacheUsed -= bytes;
    }
}

void poisonDenseWeightCache(const DenseWeightCacheOwners& owners, cudaError_t firstError) {
    if (!owners.state) {
        return;
    }
    std::lock_guard<std::mutex> lock(owners.state->mutex);
    owners.state->denseCachePoisoned = true;
    if (owners.state->denseCacheFirstError == cudaSuccess && firstError != cudaSuccess) {
        owners.state->denseCacheFirstError = firstError;
    }
}

bool denseWeightCachePoisoned(const DenseWeightCacheOwners& owners) {
    if (!owners.state) {
        return true;
    }
    std::lock_guard<std::mutex> lock(owners.state->mutex);
    return owners.state->denseCachePoisoned;
}

CUDARuntimeWrapper::CUDARuntimeWrapper(BackendConfig::PrecisionMode precision, BackendConfig::PowerMode power, BackendConfig::MemoryMode memory, int deviceId) {
    // TODO: Search CUDA Device info and use best one
    mCUDARuntime.reset(new CUDARuntime(deviceId));
#ifdef LOG_VERBOSE
    MNN_PRINT("create cuda runtime:%p\n", mCUDARuntime.get());
#endif
    if (mCUDARuntime.get()) {
        if (mCUDARuntime->isCreateError() == true) {
            mIsCreateError = true;
            return;
        }
        std::shared_ptr<BufferAllocator::Allocator> allocator(new CUDARuntimeAllocator(mCUDARuntime));
        const char* coalesce = std::getenv("MNN_CUDA_COALESCE_ALLOCATIONS");
        const bool coalesceEnabled = !coalesce || (coalesce[0] == '1' && coalesce[1] == '\0');
        const size_t minimumBlock = memory == BackendConfig::Memory_Low && coalesceEnabled
            ? size_t(8) * 1024 * 1024 : 0;
        mBufferPool.reset(new EagerBufferAllocator(allocator, MNN_MEMORY_ALIGN_DEFAULT, minimumBlock));
        mCopyStaging.reset(new CUDACopyStaging(mCUDARuntime));
        mSharedWorkspace.reset(new CUDASharedWorkspace(mCUDARuntime, mCUDARuntime->device_id()));
    }
    mDefaultPrecision = precision;
    mDefaultMemory = memory;
}
CUDARuntimeWrapper::~CUDARuntimeWrapper() {
    mCopyStaging.reset();
    mSharedWorkspace.reset();
}
float CUDARuntimeWrapper::onGetMemoryInMB() {
    size_t copyCapacity = 0;
    if (mCopyStaging) {
        std::lock_guard<std::mutex> lock(mCopyStaging->mutex);
        copyCapacity = mCopyStaging->capacity + mCopyStaging->srcCapacity;
    }
    const size_t workspaceCapacity = mSharedWorkspace ? mSharedWorkspace->capacity() : 0;
    return (mBufferPool->totalSize() + copyCapacity + workspaceCapacity) / 1024.0f / 1024.0f;
}

std::pair<const void*, size_t> CUDARuntimeWrapper::onGetCache() {//make Cache
    return mCUDARuntime->makeCache();
}

bool CUDARuntimeWrapper::onSetCache(const void* buffer, size_t size) {//set Cache
    return mCUDARuntime->setCache(std::make_pair(buffer, size));
}

int CUDARuntimeWrapper::onGetRuntimeStatus(RuntimeStatus statusEnum) const {
    switch (statusEnum) {
        case STATUS_SUPPORT_FUSED_PROJ:
            // FusedProjExecution (composite) is compiled with the transformer
            // fuse ops; without it the geometry must keep decomposing the op.
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
            return 1;
#else
            return 0;
#endif
        default:
            break;
    }
    return 0;
}

Backend* CUDARuntimeWrapper::onCreate(const BackendConfig* config, Backend* origin) const {
#ifdef LOG_VERBOSE
    MNN_PRINT("cudaruntime:%p, create CUDABackend\n", this);
#endif
    auto precision_mode = mDefaultPrecision;
    auto memory_mode = mDefaultMemory;
    if (nullptr != config) {
        precision_mode = config->precision;
        memory_mode = config->memory;
    }
    int precision = 0; 
    if(precision_mode == BackendConfig::Precision_Low) {
        precision = 2;
    } else if(precision_mode == BackendConfig::Precision_Normal) {
        precision = 0;
    } else if(precision_mode == BackendConfig::Precision_Low_BF16) {
        precision = 3;
    } else {
        precision = 1;
    }

    auto backend = new CUDABackend(this, mBufferPool, mCUDARuntime, precision, memory_mode);
    backend->setMetaPtr(pMeta);
    return backend;
}

void CUDARuntimeWrapper::onGabageCollect(int level) {
    mBufferPool->release(false);
}


CUDABackend::CUDABackend(const Runtime* runtime,
                        std::shared_ptr<BufferAllocator> st,
                        std::shared_ptr<CUDARuntime> rt,
                        int precision, BackendConfig::MemoryMode memory)
    : Backend(MNN_FORWARD_CUDA) {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    registerCUDAIndexedLinear();
#endif
#ifdef LOG_VERBOSE
        MNN_PRINT("cuda backend create\n");
#endif
    mBufferPool.reset(new EagerBufferAllocator(BufferAllocator::Allocator::createRecurse(st.get())));
    mRuntime = runtime;
    mStaticBufferPool = st;
    mCUDARuntime      = rt;
    const auto* wrapper = static_cast<const CUDARuntimeWrapper*>(runtime);
    mCopyStaging = wrapper->mCopyStaging;
    mSharedWorkspace = wrapper->mSharedWorkspace;
    mUseFp16AsFp32 = (precision == 2);
    mPrecision = precision;
    mMemory = memory;
}

CUDABackend::~CUDABackend() {
#ifdef LOG_VERBOSE
    MNN_PRINT("enter CUDABackend::~CUDABackend \n");
#endif
    // Return child arena chunks while the shared static parent still exists.
    mCache.release();
    mBufferPool.reset();
}

CUDARuntime* CUDABackend::getCUDARuntime() {
    MNN_ASSERT(nullptr != mCUDARuntime.get());
    return mCUDARuntime.get();
}
const Runtime* CUDABackend::getRuntime() {
    return (const Runtime*)mRuntime;
}
bool CUDABackend::useFp16() const {
    return mUseFp16AsFp32;
}

#ifdef MNN_CODEGEN_CUDA
std::map<std::pair<std::string, std:: string>, CUmodule> CUDABackend::kernelCuModuleMap() {
    return mKernelCuModuleMap;
}
#endif

int CUDABackend::getPrecision() const {
    return mPrecision;
}

BackendConfig::MemoryMode CUDABackend::getMemoryMode() const {
    return mMemory;
}
class CUDAMemObj : public Backend::MemObj {
public:
    CUDAMemObj(BufferAllocator* allocator, MemChunk points) {
        mPoint = std::move(points);
        mAllocator = allocator;
    }
    CUDAMemObj(std::shared_ptr<BufferAllocator> allocator, MemChunk points)
        : mPoint(std::move(points)), mAllocator(allocator.get()), mHoldAllocator(std::move(allocator)) {}
    virtual ~ CUDAMemObj() {
        mAllocator->free(mPoint);
    }
    MemChunk chunk() override {
        return mPoint;
    }
private:
    BufferAllocator* mAllocator;
    MemChunk mPoint;
    std::shared_ptr<BufferAllocator> mHoldAllocator;
};
size_t CUDABackend::getBytes(const Tensor* tensor) const {
    size_t bytes = tensor->getType().bytes();
    if (mPrecision == 2 || mPrecision == 3) {// Fp16 or Bf16
        if (halide_type_float == tensor->getType().code) {
            bytes = 2;
        }
    }
    auto quant = TensorUtils::getDescribe(tensor)->quantAttr.get();
    if (nullptr != quant && TensorUtils::getDescribe(tensor)->applyQuant) {
        bytes = 1;
    }
    return bytes;
}
CPUResizeCache* CUDABackend::getCache() {
    return &mCache;
}

Backend::MemObj* CUDABackend::onAcquire(const Tensor* nativeTensor, StorageType storageType) {
    // MNN_PRINT("onAcquire CUDA memory for tensor:%p\n", nativeTensor);
#ifdef LOG_VERBOSE
    MNN_PRINT("Start CUDABackend::onAcquireBuffer !\n");
#endif
    BufferAllocator* allocator = nullptr;
    auto bytes = getBytes(nativeTensor);
    size_t mallocSize = realSize(nativeTensor) * bytes;

    MemChunk buffer;
    if (storageType == DYNAMIC_SEPERATE) {
        buffer                              = mBufferPool->alloc(mallocSize, true);
        allocator = mBufferPool.get();
    } else if (storageType == DYNAMIC) {
        buffer                              = mBufferPool->alloc(mallocSize, false);
        allocator = mBufferPool.get();
    } else {
        MNN_ASSERT(storageType == STATIC);
        buffer                              = mStaticBufferPool->alloc(mallocSize, false);
        allocator = mStaticBufferPool.get();
    }
    if(nullptr == buffer.first) {
        return nullptr;
    };
    auto host = buffer.ptr();
    ((Tensor*)nativeTensor)->buffer().device = (uint64_t)host;
    auto des = TensorUtils::getDescribeOrigin(nativeTensor);
    des->offset = buffer.second;
    if (storageType == STATIC) return new CUDAMemObj(mStaticBufferPool, buffer);
    return new CUDAMemObj(allocator, buffer);
}

bool CUDABackend::onClearBuffer() {
    // release() not reset(): RasterExecution holds the cached mid tensors until its next
    // resize, so their MemObj must be freed while the pool still owns the chunks.
    mCache.release();
    mBufferPool->release(true);
    return true;
}

size_t CUDABackend::realSize(const Tensor* tensor) {
    auto dim = TensorUtils::getDescribe(tensor)->dimensionFormat;
    int pack = 1;
    if (dim == MNN_DATA_FORMAT_NC4HW4) {
        pack = PACK_NUMBER;
        if (getDataType(tensor) == DataType_DT_INT8 || tensor->getType().bytes() == 1) {
            pack = INT8_PACK_NUMBER;
        }
    }
    size_t res = 1;
    for (int i = 0; i < tensor->dimensions(); ++i) {
        size_t l = tensor->length(i);
        if (1 == i ) {
            l = UP_DIV(l, pack) * pack;
        }
        res *= l;
    }
    return res;
}

static OpType _getRealOpType(OpType opType) {
    switch (opType) {
        case OpType_Convolution:
            return OpType_ConvInt8;
        case OpType_ConvolutionDepthwise:
            return OpType_DepthwiseConvInt8;
        case OpType_BinaryOp:
        default:
            return opType;
    }
}

#ifdef MNN_CODEGEN_CUDA
void CUDABackend::compile(CUmodule* dst, std::pair<string, string> code, std::vector<const char*> compile_params) {
    std::vector<const char *> param;
    auto ptx_code =
        CUDANVRTCCompile(code, param, mCUDARuntime->compute_capability(), false);

    MNN_CUDA_SAFE_CALL(cuModuleLoadDataEx(dst, ptx_code.c_str(), 0, 0, 0));
}
#endif

Execution* CUDABackend::onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                 const MNN::Op* op) {
// #ifdef LOG_VERBOSE
    // MNN_PRINT("Start CUDABackend::onCreate useFp16:%d\n", useFp16());
// #endif
    auto opType = op->type();
    if (outputs.size() > 0) {
        if (TensorUtils::getDescribe(outputs[0])->quantAttr != nullptr && TensorUtils::getDescribe(outputs[0])->applyQuant) {
            opType = _getRealOpType(opType);
        }
    }
    // MNN_PRINT("CUDABackend support type %s\n", EnumNameOpType(opType));
    auto creators = gCreator();
    auto iter     = creators->find(opType);
    if (iter == creators->end()) {
        if (nullptr != op->name()) {
            MNN_PRINT("CUDABackend Don't support type %s, %s\n", EnumNameOpType(opType), op->name()->c_str());
        } else {
            MNN_PRINT("CUDABackend Don't support type %s\n", EnumNameOpType(opType));
        }
        return NULL;
    }

    #ifdef MNN_CODEGEN_CUDA
    if(op->type() == OpType_Extra) {
        if (!FuseExecutionV2::check(op)) {
            auto extra = op->main_as_Extra();
            std::string source(reinterpret_cast<const char*>(extra->info()->data()));
            auto kernel_name = extra->type()->c_str();
            std::string kernel_source = source;

            std::pair<std::string, std::string> kernelInfo = std::make_pair<std::string, std::string>(kernel_name, kernel_source.c_str());
            if(mKernelCuModuleMap.find(kernelInfo) == mKernelCuModuleMap.end()) {
                // printf("\n%s\n\n%s !!!!\n", kernel_source.c_str(), kernel_name);
                std::vector<const char *> param;
                bool includeHeadFile = mUseFp16AsFp32;
                auto ptx_code =
                    CUDANVRTCCompile(kernelInfo, param, mCUDARuntime->compute_capability(), includeHeadFile);
                
                MNN_CUDA_SAFE_CALL(cuModuleLoadDataEx(&mCuModule, ptx_code.c_str(), 0, 0, 0));
                mKernelCuModuleMap.insert(std::pair<std::pair<std::string, std:: string>, CUmodule>(kernelInfo, mCuModule));
            }
        }
    }
    #endif

    auto exe = iter->second->onCreate(inputs, outputs, op, this);
    if (NULL == exe) {
        if (nullptr != op->name()) {
            MNN_PRINT("CUDABackend The Creator Don't support type %s, %s\n", EnumNameOpType(opType), op->name()->c_str());
        } else {
            MNN_PRINT("CUDABackend The Creator Don't support type %s\n", EnumNameOpType(opType));
        }
        return NULL;
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("End CUDABackend::onCreate \n");
#endif

    return exe;
}

void CUDABackend::onResizeBegin() {
}

ErrorCode CUDABackend::onResizeEnd() {
    return NO_ERROR;
}

void CUDABackend::onExecuteBegin() const {
}

void CUDABackend::onExecuteEnd() const {
}

static void _computeStride(MNN_DATA_FORMAT srcDimensionFormat, int* srcStride, int batch, int plane, int channel, int srcPack) {
    if (srcDimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        srcStride[0] = plane * srcPack;
        srcStride[1] = plane * batch * PACK_NUMBER;
        srcStride[2] = srcPack;
    } else if (srcDimensionFormat == MNN_DATA_FORMAT_NCHW) {
        srcStride[0] = channel * plane;
        srcStride[1] = plane * PACK_NUMBER;
        srcStride[2] = 1;
    } else {
        srcStride[0] = channel * plane;
        srcStride[1] = PACK_NUMBER;
        srcStride[2] = channel;
    }
}

static void _computeBCA(int& batch, int& plane, int& channel, MNN_DATA_FORMAT srcDimensionFormat, const Tensor* srcTensor) {
    if(srcTensor->dimensions() == 0) {
        batch = 1;
        plane = 1;
        channel = 1;
        return;
    }

    if (srcDimensionFormat != MNN_DATA_FORMAT_NHWC) {
        batch = srcTensor->length(0);
        channel = 1;
        if(srcTensor->dimensions() > 1) {
            channel = srcTensor->length(1);
        }
        plane = 1;
        for (int i=2; i<srcTensor->dimensions(); ++i) {
            plane *= srcTensor->length(i);
        }
    } else {
        batch = srcTensor->length(0);
        channel = 1;
        if(srcTensor->dimensions() > 1) {
            channel = srcTensor->length(srcTensor->dimensions()-1);
        }
        plane = 1;
        for (int i=1; i<srcTensor->dimensions()-1; ++i) {
            plane *= srcTensor->length(i);
        }
    }
}

static PackInfo _computePackInfo(MNN_DATA_FORMAT srcDimensionFormat, int batch, int plane, int channel) {
    PackInfo pack;
    pack.inside = plane;
    pack.axis = channel;
    pack.unit = PACK_NUMBER;
    pack.outside = batch;
    if (srcDimensionFormat == MNN_DATA_FORMAT_NHWC) {
        pack.axisStride = 1;
        pack.insideStride = channel;
    } else {
        pack.axisStride = plane;
        pack.insideStride = 1;
    }
    return pack;
}

void CUDABackend::onCopyBuffer(const Tensor* srcTensor, const Tensor* dstTensor) const {
    CUDADeviceScope device(mCUDARuntime->device_id());
    if (device.status() != cudaSuccess) {
        MNN_ERROR("CUDA copy device selection failed: %s\n", cudaGetErrorString(device.status()));
        return;
    }


    auto srcDimensionFormat = TensorUtils::getDescribe(srcTensor)->dimensionFormat;
    auto dstDimensionFormat = TensorUtils::getDescribe(dstTensor)->dimensionFormat;
    auto srcIndex = TensorUtils::getDescribe(srcTensor)->index;
    auto dstIndex = TensorUtils::getDescribe(dstTensor)->index;
    auto srcDevice = (srcTensor->deviceId() != 0 && srcTensor->deviceId() != 1);
    auto dstDevice = (dstTensor->deviceId() != 0 && dstTensor->deviceId() != 1);    
    MNN_ASSERT(srcDevice || dstDevice);
    uint8_t* srcPtr = nullptr;
    MemChunk tempSrcStorage;
    auto bytes = getBytes(srcTensor);
    auto type = srcTensor->getType();

    //MNN_PRINT("%d-%d\n", srcTensor->dimensions(), dstTensor->dimensions());
    bool directCopy = ((srcDimensionFormat == dstDimensionFormat && dstDimensionFormat != MNN_DATA_FORMAT_NC4HW4) || srcTensor->dimensions() <= 1) && \
        (getDataType(srcTensor) == getDataType(dstTensor));

    // OPT: When converting between NC4HW4 and NCHW on device, if area=1 and channel%8==0,
    // the memory layouts are identical (NHWC8 = NCHW when spatial dims are 1). Skip format conversion.
    if (!directCopy && srcDevice && dstDevice && (getDataType(srcTensor) == getDataType(dstTensor))) {
        bool isNC4HW4_NCHW = (srcDimensionFormat == MNN_DATA_FORMAT_NC4HW4 && dstDimensionFormat == MNN_DATA_FORMAT_NCHW) ||
                             (srcDimensionFormat == MNN_DATA_FORMAT_NCHW && dstDimensionFormat == MNN_DATA_FORMAT_NC4HW4);
        if (isNC4HW4_NCHW) {
            int batch_tmp, plane_tmp, channel_tmp;
            _computeBCA(batch_tmp, plane_tmp, channel_tmp, srcDimensionFormat, srcTensor);
            if (plane_tmp == 1 && channel_tmp % 8 == 0) {
                directCopy = true;
            }
        }
    }

    if (mPrecision == 2 || mPrecision == 3) { // Fp16 or Bf16
        if (((!srcDevice) || (!dstDevice))){
            if (type.code == halide_type_float) {
                directCopy = false;
            }
        }
    }

#ifdef MNN_CUDA_COPY_DEBUG
    checkKernelErrors;
    MNN_PRINT("CUDA Bn copy tensor ptr:%p -> ptr:%p deviceId:%d -> %d, hostPtr:%p -> %p, graphIndex: %d -> %d, format %d -> %d, directCopy: %d, dims: [",
        srcTensor, dstTensor, srcTensor->deviceId(), dstTensor->deviceId(), srcTensor->host<void>(), dstTensor->host<void>(), srcIndex, dstIndex, srcDimensionFormat, dstDimensionFormat, directCopy);

    for (int i=0; i<srcTensor->dimensions(); ++i) {
        MNN_PRINT("%d ", srcTensor->length(i));
        if(srcDevice && !dstDevice) {
            MNN_PRINT("\n");
        }
    }
    MNN_PRINT("], ");
    MNN_PRINT("addr:%p %p\n", srcTensor->deviceId(), dstTensor->deviceId());
#endif

    // printf("MNN srcDevice:%d %llu, dstDevice:%d %llu, directCopy:%d\n", srcDevice, srcTensor->deviceId(), dstDevice, dstTensor->deviceId(), directCopy);
    if (directCopy) {
        auto gpuSize = realSize(srcTensor) * getBytes(srcTensor);
        if (srcDevice && dstDevice) {
            // Skip copy if src and dst point to same memory (aliased tensors)
            if (srcTensor->deviceId() == dstTensor->deviceId()) {
                return;
            }
            NVTX_PUSH("DtoD");
            mCUDARuntime->memcpy((void*)(dstTensor->deviceId()), (void*)(srcTensor->deviceId()), gpuSize,
                                MNNMemcpyDeviceToDevice, false);
            NVTX_POP();
        } else if (srcDevice && (!dstDevice)) {
            NVTX_PUSH("DtoH");
            mCUDARuntime->memcpy((void*)(dstTensor->host<void>()), (void*)(srcTensor->deviceId()), gpuSize,
                                MNNMemcpyDeviceToHost, true);
            NVTX_POP();
        } else if ((!srcDevice) && (dstDevice)) {
            NVTX_PUSH("HtoD");
            mCUDARuntime->memcpy((void*)(dstTensor->deviceId()), (void*)(srcTensor->host<void>()), gpuSize,
                                MNNMemcpyHostToDevice, true);
            NVTX_POP();
        }
        return;
    }
    const auto& copyStaging = mCopyStaging;
#ifdef MNN_CUDA_X86_HALF_UPLOAD
    if (!srcDevice && dstDevice && mPrecision == 2 && type == halide_type_of<float>() &&
        dstTensor->getType() == type && bytes == sizeof(uint16_t) && getBytes(dstTensor) == sizeof(uint16_t) &&
        srcDimensionFormat == dstDimensionFormat &&
        (srcDimensionFormat == MNN_DATA_FORMAT_NCHW || srcDimensionFormat == MNN_DATA_FORMAT_NHWC)) {
        const size_t count = realSize(srcTensor);
        if (count >= 65536 && count <= 4 * 1024 * 1024 && count % 8 == 0 && count == realSize(dstTensor) &&
            count * sizeof(float) == srcTensor->usize()) {
            const char* enabled = std::getenv("MNN_CUDA_FP16_HOST_UPLOAD");
            if (enabled && enabled[0] == '1' && supportsHalfUpload()) {
                const auto status = copyStaging->uploadHalf(srcTensor->host<float>(),
                                                            reinterpret_cast<uint16_t*>(dstTensor->deviceId()), count);
                if (status == cudaSuccess) {
                    return;
                }
                if (status != cudaErrorMemoryAllocation && status != cudaErrorNotSupported) {
                    MNN_ERROR("CUDA FP16 host upload failed: %s\n", cudaGetErrorString(status));
                    cuda_check(status);
                    return;
                }
                // With insufficient pinned memory, use the device-side conversion below.
                cudaGetLastError();
            }
        }
    }
#endif
    std::unique_lock<std::mutex> copySrcLock(copyStaging->mutex, std::defer_lock);
    bool cachedSrc = false;
    if (!srcDevice) {
        const auto cpuSize = srcTensor->size();
        constexpr size_t kCopySrcCacheLimit = 4 * 1024 * 1024;
        if (dstDevice && cpuSize > 0 && cpuSize <= kCopySrcCacheLimit) {
            // Upload and conversion both use the legacy stream. Keep their enqueue order shared across backends.
            copySrcLock.lock();
            if (copyStaging->srcStorage == nullptr || cpuSize > copyStaging->srcCapacity) {
                size_t capacity = std::max<size_t>(copyStaging->srcCapacity, 1);
                while (capacity < cpuSize) {
                    capacity *= 2;
                }
                uint8_t* storage = nullptr;
                const auto error = cudaMalloc(reinterpret_cast<void**>(&storage), capacity);
                if (error == cudaSuccess) {
                    if (copyStaging->srcStorage != nullptr) {
                        // cudaFree completes earlier legacy-stream conversions before replacing their input.
                        mCUDARuntime->free(copyStaging->srcStorage);
                    }
                    copyStaging->srcBytes.invalidate();
                    copyStaging->srcStorage = storage;
                    copyStaging->srcCapacity = capacity;
                } else if (error == cudaErrorMemoryAllocation) {
                    // The old pool may still have a reusable chunk when a new allocation fails.
                    cudaGetLastError();
                } else {
                    MNN_ERROR("CUDA H2D staging alloc failed: %s\n", cudaGetErrorString(error));
                    cudaGetLastError();
                    return;
                }
            }
            if (copyStaging->srcStorage != nullptr && cpuSize <= copyStaging->srcCapacity) {
                srcPtr = copyStaging->srcStorage;
                cachedSrc = true;
            } else {
                copySrcLock.unlock();
            }
        }
        if (!cachedSrc) {
            tempSrcStorage = mStaticBufferPool->alloc(cpuSize);
            if (nullptr == tempSrcStorage.first) { MNN_ERROR("CUDA alloc failed\n"); return; }
            srcPtr = tempSrcStorage.ptr();
        }
        const char* reuseUpload = std::getenv("MNN_CUDA_REUSE_SMALL_UPLOAD");
        const bool reuseSmall = cachedSrc && (!reuseUpload || reuseUpload[0] == '1') && cpuSize <= 64;
        if (reuseSmall) {
            const auto pendingError = cudaPeekAtLastError();
            if (pendingError != cudaSuccess) {
                copyStaging->srcBytes.invalidate();
                MNN_ERROR("CUDA small upload pending error: %s\n", cudaGetErrorString(pendingError));
                cuda_check(pendingError);
                return;
            }
            if (!copyStaging->srcBytes.matches(srcTensor->host<void>(), cpuSize)) {
                copyStaging->srcBytes.invalidate();
                const auto copyError = cudaMemcpy(srcPtr, srcTensor->host<void>(), cpuSize, cudaMemcpyHostToDevice);
                if (copyError != cudaSuccess) {
                    MNN_ERROR("CUDA small upload failed: %s\n", cudaGetErrorString(copyError));
                    cuda_check(copyError);
                    return;
                }
                copyStaging->srcBytes.remember(srcTensor->host<void>(), cpuSize);
            }
            checkKernelErrors;
        } else {
            if (cachedSrc) {
                copyStaging->srcBytes.invalidate();
            }
            mCUDARuntime->memcpy(srcPtr, srcTensor->host<void>(), cpuSize, MNNMemcpyHostToDevice, true);
        }
    } else {
        srcPtr = (uint8_t*)srcTensor->deviceId();
    }
    uint8_t* dstPtr = nullptr;
    MemChunk tempDstStorage;
    bool cachedDst = false;
    std::unique_lock<std::mutex> copyDstLock(copyStaging->mutex, std::defer_lock);
    if (!dstDevice) {
        const auto cpuSize = dstTensor->size();
        constexpr size_t kCopyDstCacheLimit = 4 * 1024 * 1024;
        if (cpuSize <= kCopyDstCacheLimit) {
            copyDstLock.lock();
            if (copyStaging->storage == nullptr || cpuSize > copyStaging->capacity) {
                size_t capacity = std::max<size_t>(copyStaging->capacity, 1);
                while (capacity < cpuSize) {
                    capacity *= 2;
                }
                uint8_t* storage = nullptr;
                const auto error = cudaMalloc(reinterpret_cast<void**>(&storage), capacity);
                if (error != cudaSuccess) {
                    MNN_ERROR("CUDA copy staging alloc failed: %s\n", cudaGetErrorString(error));
                    cudaGetLastError();
                    return;
                }
                if (copyStaging->storage != nullptr) {
                    mCUDARuntime->free(copyStaging->storage);
                }
                copyStaging->storage = storage;
                copyStaging->capacity = capacity;
            }
            // One live staging block per runtime survives resize GC; DtoH below synchronizes its use.
            dstPtr = copyStaging->storage;
            cachedDst = true;
        } else {
            tempDstStorage = mStaticBufferPool->alloc(cpuSize);
            if (nullptr == tempDstStorage.first) { MNN_ERROR("CUDA alloc failed\n"); return; }
            dstPtr = tempDstStorage.ptr();
        }
    } else {
        dstPtr = (uint8_t*)dstTensor->deviceId();
    }

    NVTX_PUSH("copy convert");
    // Format convert
    int batch, plane, channel;
    _computeBCA(batch, plane, channel, srcDimensionFormat, srcTensor);

    // for (int i=0; i<srcTensor->dimensions(); ++i) {
    //     MNN_PRINT("%d ", srcTensor->length(i));
    // }
    // MNN_PRINT("\n, batch:%d, plane:%d, channel:%d, dims:%d\n", batch, plane, channel, srcTensor->dimensions());
    // MNN_PRINT("oncopybuffer dateType:%d->%d  format:%d->%d\n", getDataType(srcTensor), getDataType(dstTensor), srcDimensionFormat, dstDimensionFormat);

    std::unique_ptr<Tensor> wrapTensor;
    MemChunk wrapSrcStorage;
    if (getDataType(srcTensor) != getDataType(dstTensor)) {
        auto dimType = Tensor::CAFFE;
        switch (TensorUtils::getDescribe(srcTensor)->dimensionFormat) {
            case MNN_DATA_FORMAT_NCHW:
                break;
            case MNN_DATA_FORMAT_NC4HW4:
                dimType = Tensor::CAFFE_C4;
                break;
            case MNN_DATA_FORMAT_NHWC:
                dimType = Tensor::TENSORFLOW;
                break;
            default:
                break;
        }

        auto convertType = CastCreator::FlOAT_TO_INT8;
        if (getDataType(srcTensor) == DataType_DT_INT8) {
            convertType = CastCreator::INT8_TO_FlOAT;
        }

        wrapTensor.reset(Tensor::createDevice(srcTensor->shape(), dstTensor->getType(), dimType));
        wrapSrcStorage = mStaticBufferPool->alloc(realSize(wrapTensor.get()) * getBytes(dstTensor));
        if (nullptr == wrapSrcStorage.first) { MNN_ERROR("CUDA alloc failed\n"); return; }
        // MNN_PRINT("warp:%d %d %d %d\n", realSize(wrapTensor.get()), getBytes(dstTensor), dstTensor->getType(), srcTensor->getDimensionType());
        wrapTensor.get()->buffer().device = (uint64_t)(wrapSrcStorage.ptr());

        auto dstType = getDataType(dstTensor);
        if (dstType != DataType_DT_FLOAT) {
            wrapTensor->setType(dstType);
        }

#ifdef LOG_VERBOSE
        MNN_PRINT("CPU backend copy tensor ptr:%p -> ptr:%p hostPtr:%p -> %p, format %d -> %d, dims: [",
        srcTensor, dstTensor, srcTensor->host<void>(), dstTensor->host<void>(), TensorUtils::getDescribe(srcTensor)->dimensionFormat, TensorUtils::getDescribe(dstTensor)->dimensionFormat);
        for (int i=0; i<srcTensor->dimensions(); ++i) {
            MNN_PRINT("%d ", srcTensor->length(i));
        }
        MNN_PRINT("]\n");
#endif

        auto code = CastCreator::cast(srcTensor, wrapTensor.get(), (Backend*)this, convertType);
        if (NO_ERROR != code) {
            MNN_ERROR("Error in CudaBackend::onCopyBuffer:cast\n");
        }
        srcTensor = wrapTensor.get();
        srcPtr = (uint8_t*)srcTensor->deviceId();
    }

    FormatConvert((float *)dstPtr, (float *)srcPtr, srcDimensionFormat, dstDimensionFormat, mCUDARuntime.get(), \
            plane, batch, channel, srcTensor, \
            mPrecision, srcDevice, dstDevice);

    if (!srcDevice && !cachedSrc) {
        mStaticBufferPool->free(tempSrcStorage);
    }
    if (!dstDevice) {
        auto cpuSize = dstTensor->size();
        mCUDARuntime->memcpy(dstTensor->host<void>(), dstPtr, cpuSize, MNNMemcpyDeviceToHost,
                             true);
        if (!cachedDst) {
            mStaticBufferPool->free(tempDstStorage);
        }
    }
    NVTX_POP();
    return;
}

int CUDABackend::onSync(Tensor::MapType mtype, bool toCpu, const Tensor* dstTensor) {
    if (toCpu) {
        mCUDARuntime->device_sync();
    }
    return 0;
}

DataType CUDABackend::getDataType(const Tensor* tensor) {
    auto des = TensorUtils::getDescribe(tensor);
    if (nullptr == des->quantAttr.get() || (!des->applyQuant)) {
        return DataType_DT_FLOAT;
    }
    return des->quantAttr->type;
}

ErrorCode CastWrapExecution::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto convertType = mRunType == DataType_DT_INT8 ? CastCreator::FlOAT_TO_INT8 : CastCreator::INT8_TO_FlOAT;
    auto cudaBackend = ((CUDABackend*)backend());
    CastCreator::cast(inputs[0], outputs[0], cudaBackend, convertType);
    return NO_ERROR;
}

bool CUDABackend::addCreator(OpType t, Creator* c) {
    auto map = gCreator();
    if (map->find(t) != map->end()) {
        MNN_PRINT("Error: %d type has be added\n", t);
        return false;
    }
    map->insert(std::make_pair(t, c));
    return true;
}

} // namespace CUDA
} // namespace MNN
