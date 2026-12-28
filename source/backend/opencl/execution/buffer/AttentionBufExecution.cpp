//
//  SoftmaxBufExecution.cpp
//  MNN
//
//  Created by MNN on 2024/04/11.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "core/StatePolicies.hpp"
#include "backend/opencl/execution/buffer/AttentionBufExecution.hpp"
#include "core/AttentionCommon.hpp"
#include "core/AttentionState.hpp"
#include "core/MNNFileUtils.h"
#include <fstream>
namespace MNN {
namespace OpenCL {

constexpr int AttentionBufExecution::kFdChunk;

// Which prefill implementation onResize picks. Persisted in the tune cache, so the
// values are part of the on-disk format: only append. 0 was short prefill, deleted --
// an older cache can still name it, which is why the mode read back gets validated.
enum PrefillMode { kPrefillLong = 1, kPrefillFlash = 2 };

// Measured winners for the kv-cache rearrange kernels; handing them to the tuner keeps Wide from
// sweeping the full grid on every kv-cache resize.
static LwsShortlist rearrangeKLwsShortlist(GpuType gpuType) {
    static const uint32_t adrenoPool[][3] = {{1, 8, 4}, {2, 4, 4}, {2, 8, 4}, {4, 8, 4}};
    static const uint32_t maliPool[][3] = {{1, 2, 2}, {1, 32, 2}};
    return makeLwsShortlist(gpuType, adrenoPool, maliPool);
}

static LwsShortlist rearrangeVLwsShortlist(GpuType gpuType) {
    static const uint32_t adrenoPool[][3] = {{8, 2, 1},  {8, 4, 1},  {8, 1, 2},  {4, 8, 1}, {2, 16, 1},
                                             {16, 2, 1}, {16, 4, 1}, {32, 1, 1}, {2, 32, 1}};
    static const uint32_t maliPool[][3] = {{1, 4, 1}, {2, 2, 1}, {1, 8, 1}};
    return makeLwsShortlist(gpuType, adrenoPool, maliPool);
}

OpenCLKVCache::OpenCLKVCache(Backend* backend)
    : mOpenCLBackend(static_cast<OpenCLBackend*>(backend)),
      mPrefixCacheDir(backend->getRuntime()->hint().prefixcacheDirPath) {}

KVBackendTraits OpenCLKVCache::traits() const {
    KVBackendTraits t;
    t.align = 4;
    t.prefixDir = &mPrefixCacheDir;
    t.fallbackOnPrefixLoadFailure = true;
    return t;
}

bool OpenCLKVCache::isAllocated() const {
    return mPastKey != nullptr && mPastValue != nullptr;
}

size_t OpenCLKVCache::physicalCapacity() const {
    return isAllocated() ? static_cast<size_t>(mMaxLength) : 0;
}

ErrorCode OpenCLKVCache::allocate(size_t targetCapacity, void* ctx) {
    (void)ctx;
    cl_int res = CL_SUCCESS;
    const size_t newMaxlen = ROUND_UP(targetCapacity, 4);
    const size_t bufferSize = UP_DIV(newMaxlen, 4) * mKvNumHead * mHeadDim * 4 * mByte;
    std::shared_ptr<cl::Buffer> newKey(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(),
                                                      CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bufferSize));
    std::shared_ptr<cl::Buffer> newValue(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(),
                                                        CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bufferSize));

    for (cl::Buffer* buf : {newKey.get(), newValue.get()}) {
        char* p = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            *buf, true, CL_MAP_WRITE, 0, bufferSize, nullptr, nullptr, &res);
        if (p != nullptr && res == CL_SUCCESS) {
            ::memset(p, 0, bufferSize);
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*buf, p);
        }
    }

    mMaxLength = static_cast<int>(newMaxlen);
    mPastKey = std::move(newKey);
    mPastValue = std::move(newValue);
    return NO_ERROR;
}

ErrorCode OpenCLKVCache::growAndCompact(size_t targetCapacity, size_t baseLength,
                                           const std::vector<ReserveSpan>& spans, void* ctx) {
    cl_int res = CL_SUCCESS;
    const size_t oldMaxlen = ROUND_UP(static_cast<size_t>(mMaxLength), 4);
    const size_t oldSize = mKvNumHead * UP_DIV(oldMaxlen, 4) * mHeadDim * 4 * mByte;
    const size_t newMaxlen = ROUND_UP(targetCapacity, 4);
    const size_t bufferSize = UP_DIV(newMaxlen, 4) * mKvNumHead * mHeadDim * 4 * mByte;

    size_t copyRows = baseLength;
    for (const auto& span : spans) {
        copyRows = std::max(copyRows, span.srcBegin + span.length);
    }
    copyRows = std::min(copyRows, oldMaxlen);
    const bool needCopy = copyRows > 0 && mPastKey != nullptr && mPastValue != nullptr;

    std::shared_ptr<cl::Buffer> newKey(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(),
                                                      CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bufferSize));
    std::shared_ptr<cl::Buffer> newValue(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(),
                                                        CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bufferSize));

    for (cl::Buffer* buf : {newKey.get(), newValue.get()}) {
        char* p = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            *buf, true, CL_MAP_WRITE, 0, bufferSize, nullptr, nullptr, &res);
        if (p != nullptr && res == CL_SUCCESS) {
            ::memset(p, 0, bufferSize);
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*buf, p);
        }
    }

    if (needCopy) {
        {
            const size_t oldMaxlenSize = oldMaxlen * mByte;
            const size_t newMaxlenSize = newMaxlen * mByte;
            char* newKeyPtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
                *newKey, true, CL_MAP_WRITE, 0, bufferSize, nullptr, nullptr, &res);
            char* keyPtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
                *mPastKey, true, CL_MAP_READ, 0, oldSize, nullptr, nullptr, &res);
            if (newKeyPtr != nullptr && keyPtr != nullptr && res == CL_SUCCESS) {
                for (int i = 0; i < mKvNumHead * mHeadDim; ++i) {
                    ::memcpy(newKeyPtr + i * newMaxlenSize, keyPtr + i * oldMaxlenSize, oldMaxlenSize);
                }
            } else {
                MNN_ERROR("Map error key_ptr == nullptr \n");
            }
            if (newKeyPtr != nullptr) {
                mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*newKey, newKeyPtr);
            }
            if (keyPtr != nullptr) {
                mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastKey, keyPtr);
            }
        }
        {
            char* newValuePtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
                *newValue, true, CL_MAP_WRITE, 0, bufferSize, nullptr, nullptr, &res);
            char* valuePtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
                *mPastValue, true, CL_MAP_READ, 0, oldSize, nullptr, nullptr, &res);
            if (newValuePtr != nullptr && valuePtr != nullptr && res == CL_SUCCESS) {
                for (int i = 0; i < mKvNumHead; ++i) {
                    for (size_t j = 0; j < copyRows; ++j) {
                        ::memcpy(newValuePtr + (i * newMaxlen + j) * mHeadDim * mByte,
                                 valuePtr + (i * oldMaxlen + j) * mHeadDim * mByte, mHeadDim * mByte);
                    }
                }
            } else {
                MNN_ERROR("Map error value_ptr == nullptr \n");
            }
            if (newValuePtr != nullptr) {
                mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*newValue, newValuePtr);
            }
            if (valuePtr != nullptr) {
                mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastValue, valuePtr);
            }
        }
    }

    mMaxLength = static_cast<int>(newMaxlen);
    mPastKey = std::move(newKey);
    mPastValue = std::move(newValue);

    if (!spans.empty()) {
        return compactOutOfPlace(baseLength, spans, ctx);
    }
    return NO_ERROR;
}

ErrorCode OpenCLKVCache::compactInPlace(const std::vector<ReserveSpan>& spans, void* ctx) {
    (void)ctx;
    if (spans.empty()) {
        return NO_ERROR;
    }
    cl_int res = CL_SUCCESS;
    const size_t curMaxlen = ROUND_UP(static_cast<size_t>(mMaxLength), 4);
    const size_t pastkvSize = mKvNumHead * UP_DIV(curMaxlen, 4) * mHeadDim * 4 * mByte;
    char* keyPtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
        *mPastKey, true, CL_MAP_READ | CL_MAP_WRITE, 0, pastkvSize, nullptr, nullptr, &res);
    char* valuePtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
        *mPastValue, true, CL_MAP_READ | CL_MAP_WRITE, 0, pastkvSize, nullptr, nullptr, &res);
    if (keyPtr == nullptr || valuePtr == nullptr || res != CL_SUCCESS) {
        if (keyPtr != nullptr) {
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastKey, keyPtr);
        }
        if (valuePtr != nullptr) {
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastValue, valuePtr);
        }
        return OUT_OF_MEMORY;
    }

    for (const auto& span : spans) {
        if (span.srcBegin == span.dstBegin) {
            continue;
        }
        for (int i = 0; i < mKvNumHead * mHeadDim; ++i) {
            ::memmove(keyPtr + (i * curMaxlen + span.dstBegin) * mByte,
                      keyPtr + (i * curMaxlen + span.srcBegin) * mByte, span.length * mByte);
        }
        for (int i = 0; i < mKvNumHead; ++i) {
            for (size_t j = 0; j < span.length; ++j) {
                ::memmove(valuePtr + (i * curMaxlen + span.dstBegin + j) * mHeadDim * mByte,
                          valuePtr + (i * curMaxlen + span.srcBegin + j) * mHeadDim * mByte, mHeadDim * mByte);
            }
        }
    }
    mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastKey, keyPtr);
    mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastValue, valuePtr);
    return NO_ERROR;
}

ErrorCode OpenCLKVCache::compactOutOfPlace(size_t baseLength, const std::vector<ReserveSpan>& spans, void* ctx) {
    (void)baseLength;
    (void)ctx;
    if (spans.empty()) {
        return NO_ERROR;
    }
    cl_int res = CL_SUCCESS;
    const size_t curMaxlen = ROUND_UP(static_cast<size_t>(mMaxLength), 4);
    const size_t pastkvSize = mKvNumHead * UP_DIV(curMaxlen, 4) * mHeadDim * 4 * mByte;
    char* keyPtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
        *mPastKey, true, CL_MAP_READ | CL_MAP_WRITE, 0, pastkvSize, nullptr, nullptr, &res);
    char* valuePtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
        *mPastValue, true, CL_MAP_READ | CL_MAP_WRITE, 0, pastkvSize, nullptr, nullptr, &res);
    if (keyPtr == nullptr || valuePtr == nullptr || res != CL_SUCCESS) {
        if (keyPtr != nullptr) {
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastKey, keyPtr);
        }
        if (valuePtr != nullptr) {
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastValue, valuePtr);
        }
        return OUT_OF_MEMORY;
    }

    size_t totalRows = 0;
    for (const auto& span : spans) {
        totalRows += span.length;
    }
    std::vector<char> tmpK(static_cast<size_t>(mKvNumHead) * mHeadDim * totalRows * mByte);
    std::vector<char> tmpV(static_cast<size_t>(mKvNumHead) * totalRows * mHeadDim * mByte);
    const size_t vRowBytes = static_cast<size_t>(mHeadDim) * mByte;

    size_t staged = 0;
    for (const auto& span : spans) {
        for (int i = 0; i < mKvNumHead * mHeadDim; ++i) {
            ::memcpy(tmpK.data() + (i * totalRows + staged) * mByte,
                     keyPtr + (i * curMaxlen + span.srcBegin) * mByte, span.length * mByte);
        }
        for (int i = 0; i < mKvNumHead; ++i) {
            ::memcpy(tmpV.data() + (i * totalRows + staged) * vRowBytes,
                     valuePtr + (i * curMaxlen + span.srcBegin) * vRowBytes, span.length * vRowBytes);
        }
        staged += span.length;
    }

    staged = 0;
    for (const auto& span : spans) {
        for (int i = 0; i < mKvNumHead * mHeadDim; ++i) {
            ::memcpy(keyPtr + (i * curMaxlen + span.dstBegin) * mByte,
                     tmpK.data() + (i * totalRows + staged) * mByte, span.length * mByte);
        }
        for (int i = 0; i < mKvNumHead; ++i) {
            ::memcpy(valuePtr + (i * curMaxlen + span.dstBegin) * vRowBytes,
                     tmpV.data() + (i * totalRows + staged) * vRowBytes, span.length * vRowBytes);
        }
        staged += span.length;
    }

    mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastKey, keyPtr);
    mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastValue, valuePtr);
    return NO_ERROR;
}

void OpenCLKVCache::clear(void* ctx) {
    (void)ctx;
    mPastKey.reset();
    mPastValue.reset();
    mMaxLength = 0;
}

ErrorCode OpenCLKVCache::loadPrefix(const std::string& keyPath, const std::string& valuePath, size_t diskSeqLen,
                                       size_t targetCapacity, void* ctx) {
    (void)ctx;
    const size_t expectKeyBytes = (size_t)mKvNumHead * mHeadDim * diskSeqLen * mByte;
    const size_t expectValueBytes = (size_t)mKvNumHead * diskSeqLen * mHeadDim * mByte;

    auto keyFd = MNNOpenFile(keyPath.c_str(), MNN_FILE_READ);
    auto valueFd = MNNOpenFile(valuePath.c_str(), MNN_FILE_READ);
    if (keyFd == INVALID_FILE || valueFd == INVALID_FILE) {
        MNN_PRINT("Prefix cache: failed to open %s / %s\n", keyPath.c_str(), valuePath.c_str());
        if (keyFd != INVALID_FILE) {
            MNNCloseFile(keyFd);
        }
        if (valueFd != INVALID_FILE) {
            MNNCloseFile(valueFd);
        }
        return FILE_OPEN_FAILED;
    }
    const size_t keyBytes = MNNGetFileSize(keyFd);
    const size_t valueBytes = MNNGetFileSize(valueFd);
    if (keyBytes < expectKeyBytes || valueBytes < expectValueBytes) {
        MNN_PRINT("Prefix cache size mismatch: key %zu(expect>=%zu) value %zu(expect>=%zu), rebuild cache\n", keyBytes,
                  expectKeyBytes, valueBytes, expectValueBytes);
        MNNCloseFile(keyFd);
        MNNCloseFile(valueFd);
        return INPUT_DATA_ERROR;
    }

    const size_t newMaxlen = ROUND_UP(targetCapacity, 4);
    const size_t bufferSize = UP_DIV(newMaxlen, 4) * mKvNumHead * mHeadDim * 4 * mByte;
    cl_int res = CL_SUCCESS;
    std::shared_ptr<cl::Buffer> newKey(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(),
                                                      CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bufferSize));
    std::shared_ptr<cl::Buffer> newValue(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(),
                                                        CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bufferSize));

    {
        char* keyPtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            *newKey, true, CL_MAP_WRITE, 0, bufferSize, nullptr, nullptr, &res);
        if (keyPtr != nullptr && res == CL_SUCCESS) {
            ::memset(keyPtr, 0, bufferSize);
            const size_t diskRow = diskSeqLen * mByte;
            const size_t bufRow = newMaxlen * mByte;
            for (int i = 0; i < mKvNumHead * mHeadDim; ++i) {
                MNNSetFilePointer(keyFd, (size_t)i * diskRow);
                MNNReadFile(keyFd, keyPtr + i * bufRow, diskRow);
            }
        } else {
            MNN_ERROR("Prefix cache: map new key failed\n");
        }
        if (keyPtr != nullptr) {
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*newKey, keyPtr);
        }
    }
    {
        char* valuePtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            *newValue, true, CL_MAP_WRITE, 0, bufferSize, nullptr, nullptr, &res);
        if (valuePtr != nullptr && res == CL_SUCCESS) {
            ::memset(valuePtr, 0, bufferSize);
            const size_t rowBytes = (size_t)mHeadDim * mByte;
            for (int h = 0; h < mKvNumHead; ++h) {
                MNNSetFilePointer(valueFd, (size_t)h * diskSeqLen * rowBytes);
                MNNReadFile(valueFd, valuePtr + (size_t)h * newMaxlen * rowBytes, diskSeqLen * rowBytes);
            }
        } else {
            MNN_ERROR("Prefix cache: map new value failed\n");
        }
        if (valuePtr != nullptr) {
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*newValue, valuePtr);
        }
    }

    MNNCloseFile(keyFd);
    MNNCloseFile(valueFd);
    mMaxLength = static_cast<int>(newMaxlen);
    mPastKey = std::move(newKey);
    mPastValue = std::move(newValue);
    return NO_ERROR;
}

ErrorCode OpenCLKVCache::savePrefix(const std::string& keyPath, const std::string& valuePath, size_t validLength) {
    if (validLength == 0 || mPastKey == nullptr || mPastValue == nullptr) {
        return NO_ERROR;
    }
    if (!mPrefixCacheDir.empty() && !MNNCreateDir(mPrefixCacheDir.c_str())) {
        MNN_PRINT("Failed to create prefix cache file dir: %s\n", mPrefixCacheDir.c_str());
    }
    mOpenCLBackend->getOpenCLRuntime()->commandQueue().finish();

    const size_t newMaxlen = ROUND_UP(static_cast<size_t>(mMaxLength), 4);
    const size_t bufferSize = UP_DIV(newMaxlen, 4) * mKvNumHead * mHeadDim * 4 * mByte;
    cl_int res = CL_SUCCESS;

    auto keyFd = MNNCreateFile(keyPath.c_str());
    auto valueFd = MNNCreateFile(valuePath.c_str());
    if (keyFd == INVALID_FILE || valueFd == INVALID_FILE) {
        MNN_PRINT("Prefix cache: failed to create %s / %s\n", keyPath.c_str(), valuePath.c_str());
        if (keyFd != INVALID_FILE) {
            MNNCloseFile(keyFd);
        }
        if (valueFd != INVALID_FILE) {
            MNNCloseFile(valueFd);
        }
        return FILE_CREATE_FAILED;
    }

    {
        char* keyPtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            *mPastKey, true, CL_MAP_READ, 0, bufferSize, nullptr, nullptr, &res);
        if (keyPtr != nullptr && res == CL_SUCCESS) {
            const size_t diskRow = validLength * mByte;
            const size_t bufRow = newMaxlen * mByte;
            for (int i = 0; i < mKvNumHead * mHeadDim; ++i) {
                MNNWriteFile(keyFd, keyPtr + i * bufRow, diskRow);
            }
        } else {
            MNN_ERROR("Prefix cache: map key for save failed\n");
        }
        if (keyPtr != nullptr) {
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastKey, keyPtr);
        }
    }
    {
        char* valuePtr = (char*)mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(
            *mPastValue, true, CL_MAP_READ, 0, bufferSize, nullptr, nullptr, &res);
        if (valuePtr != nullptr && res == CL_SUCCESS) {
            const size_t rowBytes = (size_t)mHeadDim * mByte;
            for (int h = 0; h < mKvNumHead; ++h) {
                MNNWriteFile(valueFd, valuePtr + (size_t)h * newMaxlen * rowBytes, validLength * rowBytes);
            }
        } else {
            MNN_ERROR("Prefix cache: map value for save failed\n");
        }
        if (valuePtr != nullptr) {
            mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*mPastValue, valuePtr);
        }
    }

    MNNCloseFile(keyFd);
    MNNCloseFile(valueFd);
    return NO_ERROR;
}

ErrorCode OpenCLKVCache::prepare(SequenceStatePolicy* meta, int seqlen) {
    mByte = (mOpenCLBackend->getPrecision() != BackendConfig::Precision_High) ? 2 : 4;
    const size_t inputRows = static_cast<size_t>(std::max(0, seqlen));
    // Kernels write in groups of 4 along seq_len, so require 4-aligned write capacity.
    const size_t writeRows = ROUND_UP(inputRows, 4);
    return KVCache::prepare(KVStepRequest(mOpenCLBackend, meta, inputRows, writeRows, nullptr));
}

float AttentionBufExecution::attentionScale(int headDim) const {
    return 1.0f / sqrt((float)headDim);
}

void AttentionBufExecution::handleKVCache(const std::vector<Tensor*>& inputs) {
    auto query = inputs[0];
    auto key = inputs[1];
    auto shape = query->shape();

    int kvInputLen = key->shape()[1];
    int kvNumHead = key->shape()[2];
    int headDim = shape[3];

    const auto& context = backend()->getModuleContext();
    if (!SequenceStatePolicy::fromBackend(backend())) {
        mPastKvSeqlen = 0;
        mKvSeqlen = kvInputLen;
        mKeyValueMaxlen = ROUND_UP(kvInputLen, 4);
        mDecodeTmpMaxlen = ROUND_UP(kvInputLen, 4);
        return;
    }
    if (!mIsKVShared) {
        mKVStorage->setArgs(kvNumHead, headDim);
    }
    if (NO_ERROR != mKVStorage->peekLengths(context.get(), mPastKvSeqlen)) {
        mPastKvSeqlen = 0;
    }
    mKvSeqlen = mPastKvSeqlen + kvInputLen;
    mKeyValueMaxlen = ROUND_UP(std::max<int>(mKVStorage->maxLength(), mKvSeqlen), 4);
    mDecodeTmpMaxlen = mKeyValueMaxlen;
}

ErrorCode AttentionBufExecution::init() {
    if (!SequenceStatePolicy::fromBackend(backend())) {
        return NO_ERROR;
    }
    // clear update arg vector, if prefill and decode use the same one
    mOpRecordUpdateInfo.clear();
    mRgUpdateInfo.update_kernel_args.clear();
    mRgUpdateInfo.update_global_size.clear();
    mRgUpdateInfo.update_local_size.clear();
    mRgVUpdateInfo.update_kernel_args.clear();
    mRgVUpdateInfo.update_global_size.clear();
    mRgVUpdateInfo.update_local_size.clear();
    mFaUpdateInfo.update_kernel_args.clear();
    mFaUpdateInfo.update_global_size.clear();
    mFaUpdateInfo.update_local_size.clear();
    mFdPartialUpdateInfo.update_kernel_args.clear();
    mFdPartialUpdateInfo.update_global_size.clear();
    mFdPartialUpdateInfo.update_local_size.clear();
    mFdReduceUpdateInfo.update_kernel_args.clear();
    mFdReduceUpdateInfo.update_global_size.clear();
    mFdReduceUpdateInfo.update_local_size.clear();

    return NO_ERROR;
}

ErrorCode AttentionBufExecution::UpdateArgs(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (mHasSinks) {
        mSinkBuffer = openCLBuffer(inputs[4])();
        auto kernel = mIsDecode ? mKernel_fdPartial : mKernel_fa;
        auto error = kernel->get().setArg(mSinkArgIndex, openCLBuffer(inputs[4]));
        MNN_CHECK_CL_SUCCESS(error, "update attention sinks");
    }
    if (!SequenceStatePolicy::fromBackend(backend())) {
        return NO_ERROR;
    }

    auto query = inputs[0];
    auto key = inputs[1];
    auto shape = query->shape();

    int kvInputLen = key->shape()[1];
    int numHead = shape[2];
    int headDim = shape[3];
    mPastKvSeqlen = static_cast<int>(mKVStorage->lastWriteOffset());
    mKvSeqlen = mPastKvSeqlen + kvInputLen;
    // Re-read the cache stride: onExecute can reallocate (growth) or replace (prefix load)
    // the buffers without a resize, and every kernel below is fed mKeyValueMaxlen.
    mKeyValueMaxlen = ROUND_UP(mKVStorage->maxLength(), 4);
    // prefill
    if (mIsDecode == false) {
#ifndef ENABLE_OPENCL_TIME_PROFILER
        if (mOpenCLBackend->isUseRecordQueue()) {
            if (mFlashPrefill) {
                if (!mIsKVShared) {
                    mRgUpdateInfo.update_kernel_args[0].arg_value = &(*(mKVStorage->key()))();
                    mRgVUpdateInfo.update_kernel_args[0].arg_value = &(*(mKVStorage->value()))();
                }
                mFaUpdateInfo.update_kernel_args[0].arg_value = &(*(mKVStorage->key()))();
                mFaUpdateInfo.update_kernel_args[1].arg_value = &(*(mKVStorage->value()))();
            } else {
                // Long prefill folds key and value into one rearrange_qkv launch.
                mRgUpdateInfo.update_kernel_args[0].arg_value = &(*(mKVStorage->key()))();
                mRgUpdateInfo.update_kernel_args[1].arg_value = &(*(mKVStorage->value()))();
            }
        } else {
#endif
            if (mFlashPrefill) {
                cl_int ret = CL_SUCCESS;
                if (!mIsKVShared) {
                    ret |= mKernel_rearrange->get().setArg(4, *mKVStorage->key());
                    ret |= mKernel_rearrange->get().setArg(5, mPastKvSeqlen);
                    ret |= mKernel_rearrange->get().setArg(6, mKeyValueMaxlen);
                    ret |= mKernel_rearrangeV->get().setArg(4, *mKVStorage->value());
                    ret |= mKernel_rearrangeV->get().setArg(5, mPastKvSeqlen);
                    ret |= mKernel_rearrangeV->get().setArg(6, mKeyValueMaxlen);
                }
                ret |= mKernel_fa->get().setArg(1, *mKVStorage->key());
                ret |= mKernel_fa->get().setArg(2, *mKVStorage->value());
                ret |= mKernel_fa->get().setArg(7, mKvSeqlen);
                ret |= mKernel_fa->get().setArg(9, mKeyValueMaxlen);
                MNN_CHECK_CL_SUCCESS(ret, "reSetArg flash_attention_prefill");
            } else {
                // rearrange key value
                cl_int ret = CL_SUCCESS;
                ret |= mKernel_rearrange_vec[0]->get().setArg(9, *mKVStorage->key());
                ret |= mKernel_rearrange_vec[0]->get().setArg(10, *mKVStorage->value());
                ret |= mKernel_rearrange_vec[0]->get().setArg(14, mKeyValueMaxlen);
                MNN_CHECK_CL_SUCCESS(ret, "reSetArg rearrange_k");
            }
#ifndef ENABLE_OPENCL_TIME_PROFILER
        }
#endif
        return NO_ERROR;
    }

    // Decode
    mKeyValueMaxlen = ROUND_UP(mKVStorage->maxLength(), 4);
    mFdNumChunk = UP_DIV(mKvSeqlen, mFdChunk);
    if (mKvSeqlen > mDecodeTmpMaxlen) {
        mDecodeTmpMaxlen = mKeyValueMaxlen;
        mFdMaxChunk = UP_DIV(mDecodeTmpMaxlen, mFdChunk);
        mTempPartialO.reset(Tensor::createDevice<int32_t>({numHead * mFdMaxChunk * headDim}));
        mTempPartialML.reset(Tensor::createDevice<int32_t>({numHead * mFdMaxChunk * 2}));
        mOpenCLBackend->onAcquireBuffer(mTempPartialO.get(), Backend::DYNAMIC_IN_EXECUTION);
        mOpenCLBackend->onAcquireBuffer(mTempPartialML.get(), Backend::DYNAMIC_IN_EXECUTION);
        mOpenCLBackend->onReleaseBuffer(mTempPartialO.get(), Backend::DYNAMIC_IN_EXECUTION);
        mOpenCLBackend->onReleaseBuffer(mTempPartialML.get(), Backend::DYNAMIC_IN_EXECUTION);
    }
    mFdPartialGlobal_size[0] = ROUND_UP((uint32_t)(mFdWgSize * mFdNumChunk), (uint32_t)mFdWgSize);
    mGwsFdPartial[0] = mFdPartialGlobal_size[0];
#ifndef ENABLE_OPENCL_TIME_PROFILER
    if (mOpenCLBackend->isUseRecordQueue()) {
        mFdPartialUpdateInfo.update_kernel_args[0].arg_value = &(*(mKVStorage->key()))();
        mFdPartialUpdateInfo.update_kernel_args[1].arg_value = &(*(mKVStorage->value()))();
        mFdPartialUpdateInfo.update_kernel_args[2].arg_value = &openCLDeferBuffer(mTempPartialO.get())();
        mFdPartialUpdateInfo.update_kernel_args[3].arg_value = &openCLDeferBuffer(mTempPartialML.get())();
        mFdPartialUpdateInfo.update_kernel_args[7].arg_value = &(*(mKVStorage->key()))();
        mFdPartialUpdateInfo.update_kernel_args[8].arg_value = &(*(mKVStorage->value()))();
        mFdReduceUpdateInfo.update_kernel_args[0].arg_value = &openCLDeferBuffer(mTempPartialO.get())();
        mFdReduceUpdateInfo.update_kernel_args[1].arg_value = &openCLDeferBuffer(mTempPartialML.get())();
    } else {
#endif
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_fdPartial->get().setArg(1, *mKVStorage->key());
        ret |= mKernel_fdPartial->get().setArg(2, *mKVStorage->value());
        ret |= mKernel_fdPartial->get().setArg(3, openCLDeferBuffer(mTempPartialO.get()));
        ret |= mKernel_fdPartial->get().setArg(4, openCLDeferBuffer(mTempPartialML.get()));
        ret |= mKernel_fdPartial->get().setArg(6, mKvSeqlen);
        ret |= mKernel_fdPartial->get().setArg(7, mKeyValueMaxlen);
        ret |= mKernel_fdPartial->get().setArg(9, mFdNumChunk);
        ret |= mKernel_fdPartial->get().setArg(13, *mKVStorage->key());
        ret |= mKernel_fdPartial->get().setArg(14, *mKVStorage->value());
        ret |= mKernel_fdReduce->get().setArg(0, openCLDeferBuffer(mTempPartialO.get()));
        ret |= mKernel_fdReduce->get().setArg(1, openCLDeferBuffer(mTempPartialML.get()));
        ret |= mKernel_fdReduce->get().setArg(4, mFdNumChunk);
        MNN_CHECK_CL_SUCCESS(ret, "reSetArg flash_decode");
#ifndef ENABLE_OPENCL_TIME_PROFILER
    }
#endif
    return NO_ERROR;
}

int AttentionBufExecution::getLocalSize(int size, int maxGroupSize) {
    int local_size = 1;
    while (local_size * 2 <= maxGroupSize && local_size * 2 <= size) {
        local_size *= 2;
    }
    return local_size;
}

ErrorCode AttentionBufExecution::longPrefillResize(const std::vector<Tensor*>& inputs,
                                                   const std::vector<Tensor*>& outputs) {
    auto query = inputs[0];
    auto key = inputs[1];
    auto value = inputs[2];
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    auto shape = query->shape();

    int batch = shape[0];
    int seqlen = shape[1];
    int kvInputLen = key->shape()[1];
    int numHead = shape[2];
    int kvNumHead = key->shape()[2];
    int headDim = shape[3];
    int group_size = numHead / kvNumHead;
    float scale = attentionScale(headDim);
    int maskQlen = seqlen;
    int maskKvlen = mKvSeqlen;
    if (mHasMask) {
        auto mask = inputs[3];
        auto maskShape = mask->shape();
        int dim = mask->dimensions();
        MNN_ASSERT(dim >= 2);
        maskQlen = maskShape[dim - 2];
        maskKvlen = maskShape[dim - 1];
    }

    mAlignQ = 32;
    mAlignKV = 32;
    mAlignHDK = 4;
    mAlignHDN = 32;

    float useMemorySize =
        1.0 * ROUND_UP(seqlen, mAlignQ) / 1024.0 * ROUND_UP(mKvSeqlen, mAlignKV) / 1024.0 * batch * numHead;
    // elementSize larger than 32M
    if (useMemorySize > 32.0) {
        mQseqSplitNum = useMemorySize >= 256.0 ? 8 : ((useMemorySize < 128.0) ? 2 : 4);
    }
    // splitPiecesSize need aligned to 32, make sure XgemmBatched globalsize be divisible by localsize
    int splitPiecesSize = ROUND_UP(seqlen, mAlignQ) / mQseqSplitNum;
    while ((splitPiecesSize % 32) != 0) {
        mAlignQ *= 2;
        splitPiecesSize = ROUND_UP(seqlen, mAlignQ) / mQseqSplitNum;
    }

    mKernel_rearrange_vec.resize(1);
    mGwsRearrgVec.resize(1);
    mLwsRearrgVec.resize(1);
    mKernel_mask_vec.resize(1);
    mGwsMaskVec.resize(1);
    mLwsMaskVec.resize(1);
    mKernel_qk_vec.resize(mQseqSplitNum);
    mGwsQkVec.resize(mQseqSplitNum);
    mLwsQkVec.resize(mQseqSplitNum);
    mKernel_softmax_vec.resize(mQseqSplitNum);
    mGwsSoftMaxVec.resize(mQseqSplitNum);
    mLwsSoftMaxVec.resize(mQseqSplitNum);
    mKernel_trans_vec.resize(mQseqSplitNum);
    mGwsTransVec.resize(mQseqSplitNum);
    mLwsTransVec.resize(mQseqSplitNum);
    mKernel_qkv_vec.resize(mQseqSplitNum);
    mGwsQkvVec.resize(mQseqSplitNum);
    mLwsQkvVec.resize(mQseqSplitNum);
    mKernel_clip_vec.resize(1);
    mGwsClipVec.resize(1);
    mLwsClipVec.resize(1);

    mTempQ.reset(
        Tensor::createDevice<float>({ROUND_UP(seqlen, mAlignQ) * ROUND_UP(headDim, mAlignHDK) * batch * numHead}));
    mTempK.reset(Tensor::createDevice<float>(
        {ROUND_UP(mKvSeqlen, mAlignKV) * ROUND_UP(headDim, mAlignHDK) * batch * kvNumHead}));
    mTempV.reset(Tensor::createDevice<float>(
        {ROUND_UP(mKvSeqlen, mAlignKV) * ROUND_UP(headDim, mAlignHDN) * batch * kvNumHead}));
    if (mHasMask) {
        if (mIsAddMask) {
            mTempMask.reset(
                Tensor::createDevice<float>({ROUND_UP(maskQlen, mAlignQ) * ROUND_UP(maskKvlen, mAlignKV) * batch}));
        } else {
            mTempMask.reset(
                Tensor::createDevice<uint32_t>({ROUND_UP(maskQlen, mAlignQ) * ROUND_UP(maskKvlen, mAlignKV) * batch}));
        }
    }
    mTempQK.reset(Tensor::createDevice<float>(
        {ROUND_UP(seqlen, mAlignQ) * ROUND_UP(mKvSeqlen, mAlignKV) * batch * numHead / mQseqSplitNum}));
    mTempSoftMax.reset(Tensor::createDevice<float>(
        {ROUND_UP(seqlen, mAlignQ) * ROUND_UP(mKvSeqlen, mAlignKV) * batch * numHead / mQseqSplitNum}));
    mTempQKV.reset(
        Tensor::createDevice<float>({ROUND_UP(seqlen, mAlignQ) * ROUND_UP(headDim, mAlignHDN) * batch * numHead}));

    mOpenCLBackend->onAcquireBuffer(mTempQ.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mTempK.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mTempV.get(), Backend::DYNAMIC);
    if (mHasMask) {
        mOpenCLBackend->onAcquireBuffer(mTempMask.get(), Backend::DYNAMIC);
    }
    mOpenCLBackend->onAcquireBuffer(mTempQK.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mTempSoftMax.get(), Backend::DYNAMIC);
    mOpenCLBackend->onAcquireBuffer(mTempQKV.get(), Backend::DYNAMIC);

    mOpenCLBackend->onReleaseBuffer(mTempQ.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mTempK.get(), Backend::DYNAMIC);
    if (mHasMask) {
        mOpenCLBackend->onReleaseBuffer(mTempMask.get(), Backend::DYNAMIC);
    }
    mOpenCLBackend->onReleaseBuffer(mTempSoftMax.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mTempV.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mTempQK.get(), Backend::DYNAMIC);
    mOpenCLBackend->onReleaseBuffer(mTempQKV.get(), Backend::DYNAMIC);

    // query: [batch, seqLenQ, headNum, headDim] -> mTempQ: [batch*headNum, ROUND_UP(headDim, mAlignHDK),
    // ROUND_UP(seqLenQ, mAlignQ)] key: [batch, seqLenKV/4, headNum/group, headDim, seqLenKV_4] -> mTempK:
    // [batch*headNum/group, ROUND_UP(headDim, mAlignHDK), ROUND_UP(seqLenKV, mAlignKV)] value: [batch, seqLenKV/4,
    // headNum/group, headDim, seqLenKV_4] -> mTempV: [batch*headNum/group, ROUND_UP(seqLenKV, mAlignKV),
    // ROUND_UP(headDim, mAlignHDK] key & value -> pastKey & pastValue (copy)
    int seq_idx = 0;
    // rearrange qkv
    {
        std::set<std::string> buildOption;
        if (TensorUtils::getDescribe(value)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
            buildOption.emplace("-DVALUE_C4");
        }
        if ((headDim % 4) != 0) {
            buildOption.emplace("-DHEADDIM_LEAVE");
        }
        // generate cache for every option
        {
            auto option = buildOption;
            auto kernel = runtime->buildKernel("attention_long_layout_buf", "rearrange_qkv", option,
                                               mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        }
        {
            auto option = buildOption;
            option.emplace("-DSEQLEN_LEAVE");
            auto kernel = runtime->buildKernel("attention_long_layout_buf", "rearrange_qkv", option,
                                               mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        }
        if ((seqlen % 4) != 0 || (kvInputLen % 4) != 0) {
            buildOption.emplace("-DSEQLEN_LEAVE");
        }
        if (SequenceStatePolicy::fromBackend(backend())) {
            buildOption.emplace("-DSAVE_KV");
        }
        int seq_len_pack_q = ROUND_UP(seqlen, mAlignQ);
        int seq_len_pack_kv = ROUND_UP(mKvSeqlen, mAlignKV);

        int head_dim_pack_qk = ROUND_UP(headDim, mAlignHDK);
        int head_dim_pack_v = ROUND_UP(headDim, mAlignHDN);

        int tile[4] = {mAlignQ, mAlignKV, mAlignHDK, mAlignHDN};
        int shape[4] = {seqlen, kvInputLen, numHead, headDim};
        int param[4] = {group_size, batch, 0, 0};
        mKernel_rearrange_vec[seq_idx] = runtime->buildKernel("attention_long_layout_buf", "rearrange_qkv", buildOption,
                                                              mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernel_rearrange_vec[seq_idx]));

        mGwsRearrgVec[seq_idx] = {
            static_cast<uint32_t>(ALIMAX(UP_DIV(seq_len_pack_q, 4), UP_DIV(seq_len_pack_kv, 4))),
            static_cast<uint32_t>(ALIMAX(UP_DIV(head_dim_pack_qk, 4), UP_DIV(head_dim_pack_v, 4))),
            static_cast<uint32_t>(batch * numHead)};

        uint32_t index = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, mGwsRearrgVec[seq_idx][0]);
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, mGwsRearrgVec[seq_idx][1]);
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, mGwsRearrgVec[seq_idx][2]);
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, openCLBuffer(query));
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, openCLBuffer(key));
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, openCLBuffer(value));
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempQ.get()));
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempK.get()));
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempV.get()));
        std::unique_ptr<Tensor> resizeKeyScratch, resizeValScratch;
        if (SequenceStatePolicy::fromBackend(backend())) {
            cl::Buffer keyCacheBuf, valCacheBuf;
            if (mKVStorage->key() != nullptr && mKVStorage->maxLength() >= mKeyValueMaxlen) {
                keyCacheBuf = *mKVStorage->key();
                valCacheBuf = *mKVStorage->value();
            } else {
                const int scratchElems = mKeyValueMaxlen * ROUND_UP(headDim, 4) * kvNumHead * batch;
                resizeKeyScratch.reset(Tensor::createDevice<float>({scratchElems}));
                resizeValScratch.reset(Tensor::createDevice<float>({scratchElems}));
                mOpenCLBackend->onAcquireBuffer(resizeKeyScratch.get(), Backend::DYNAMIC);
                mOpenCLBackend->onAcquireBuffer(resizeValScratch.get(), Backend::DYNAMIC);
                keyCacheBuf = openCLBuffer(resizeKeyScratch.get());
                valCacheBuf = openCLBuffer(resizeValScratch.get());
            }
            ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, keyCacheBuf);
            ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, valCacheBuf);
        }
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, tile);
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, shape);
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, param);
        ret |= mKernel_rearrange_vec[seq_idx]->get().setArg(index++, mKeyValueMaxlen);

        MNN_CHECK_CL_SUCCESS(ret, "setArg rearrange_qkv");
        mLwsRearrgVec[seq_idx] = localWS3DDefault(mGwsRearrgVec[seq_idx], maxWorkGroupSize, runtime, "rearrange_qkv",
                                                  mKernel_rearrange_vec[seq_idx], mOpenCLBackend->getCLTuneLevel(),
                                                  "attention_long_layout_buf")
                                     .first;
        mGwsRearrgVec[seq_idx][0] =
            ROUND_UP(mGwsRearrgVec[seq_idx][0], std::max((uint32_t)1, mLwsRearrgVec[seq_idx][0]));
        mGwsRearrgVec[seq_idx][1] =
            ROUND_UP(mGwsRearrgVec[seq_idx][1], std::max((uint32_t)1, mLwsRearrgVec[seq_idx][1]));
        mGwsRearrgVec[seq_idx][2] =
            ROUND_UP(mGwsRearrgVec[seq_idx][2], std::max((uint32_t)1, mLwsRearrgVec[seq_idx][2]));
        if (SequenceStatePolicy::fromBackend(backend())) {
            mRgUpdateInfo.update_kernel_args.push_back({0, 9, sizeof(cl_mem), nullptr});
            mRgUpdateInfo.update_kernel_args.push_back({0, 10, sizeof(cl_mem), nullptr});
        }
        mRgUpdateInfo.update_kernel_args.push_back({0, 14, sizeof(mKeyValueMaxlen), &mKeyValueMaxlen});
        mOpRecordUpdateInfo.emplace_back(&mRgUpdateInfo);
        mOpenCLBackend->recordKernel3d(mKernel_rearrange_vec[seq_idx], mGwsRearrgVec[seq_idx], mLwsRearrgVec[seq_idx],
                                       &mRgUpdateInfo);
        if (resizeKeyScratch) {
            mOpenCLBackend->onReleaseBuffer(resizeValScratch.get(), Backend::DYNAMIC);
            mOpenCLBackend->onReleaseBuffer(resizeKeyScratch.get(), Backend::DYNAMIC);
        }
    }

    // mask rearaange
    if (mHasMask) {
        std::set<std::string> buildOption;

        int seq_len_pack_q = ROUND_UP(maskQlen, mAlignQ);
        int seq_len_pack_kv = ROUND_UP(maskKvlen, mAlignKV);
        int shape[4] = {seqlen, maskKvlen, mAlignQ, mAlignKV};

        mKernel_mask_vec[seq_idx] = runtime->buildKernel("attention_long_layout_buf", "rearrange_mask", buildOption,
                                                         mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernel_mask_vec[seq_idx]));

        mGwsMaskVec[seq_idx] = {static_cast<uint32_t>(UP_DIV(seq_len_pack_q, 4)),
                                static_cast<uint32_t>(UP_DIV(seq_len_pack_kv, 4)), static_cast<uint32_t>(batch)};

        uint32_t index = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_mask_vec[seq_idx]->get().setArg(index++, mGwsMaskVec[seq_idx][0]);
        ret |= mKernel_mask_vec[seq_idx]->get().setArg(index++, mGwsMaskVec[seq_idx][1]);
        ret |= mKernel_mask_vec[seq_idx]->get().setArg(index++, mGwsMaskVec[seq_idx][2]);
        ret |= mKernel_mask_vec[seq_idx]->get().setArg(index++, openCLBuffer(inputs[3]));
        ret |= mKernel_mask_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempMask.get()));
        ret |= mKernel_mask_vec[seq_idx]->get().setArg(index++, shape);

        MNN_CHECK_CL_SUCCESS(ret, "setArg rearrange_mask");
        mLwsMaskVec[seq_idx] =
            localWS3DDefault(mGwsMaskVec[seq_idx], maxWorkGroupSize, runtime, "rearrange_mask",
                             mKernel_mask_vec[seq_idx], mOpenCLBackend->getCLTuneLevel(), "attention_long_layout_buf")
                .first;
        mGwsMaskVec[seq_idx][0] = ROUND_UP(mGwsMaskVec[seq_idx][0], std::max((uint32_t)1, mLwsMaskVec[seq_idx][0]));
        mGwsMaskVec[seq_idx][1] = ROUND_UP(mGwsMaskVec[seq_idx][1], std::max((uint32_t)1, mLwsMaskVec[seq_idx][1]));
        mGwsMaskVec[seq_idx][2] = ROUND_UP(mGwsMaskVec[seq_idx][2], std::max((uint32_t)1, mLwsMaskVec[seq_idx][2]));
        mOpenCLBackend->recordKernel3d(mKernel_mask_vec[seq_idx], mGwsMaskVec[seq_idx], mLwsMaskVec[seq_idx]);
    }

    for (int seq_idx = 0; seq_idx < mQseqSplitNum; seq_idx++) {
        // qk matmul
        {
            // Q : [batch*headNum, ROUND_UP(headDim, mAlignHDK), ROUND_UP(seqLenQ, mAlignQ) / mQseqSplitNum] -> [B, K,
            // M] K : [batch*headNum/group, ROUND_UP(headDim, mAlignHDK), ROUND_UP(seqLenKV, mAlignKV)] -> [B, K, N] QV:
            // [Batch * numHead, ROUND_UP(seqLenQ, mAlignQ) / mQseqSplitNum, ROUND_UP(seqLenKV, mAlignKV)]   -> [B, M,
            // N]
            int loop = batch * numHead;
            int e_pack = ROUND_UP(seqlen, mAlignQ);
            int e_pack_piece = e_pack / mQseqSplitNum;
            int h_pack = ROUND_UP(mKvSeqlen, mAlignKV);
            int l_pack = ROUND_UP(headDim, mAlignHDK);

            std::set<std::string> buildOptions;

            int biasType = 0;
            if (mIsAddMask) {
                biasType = 2;
            } else if (mHasMask) {
                biasType = 5; // int value mask
            }
            uint32_t layout = 14; // 10 means mix-precision, 4 means layout
            auto param = getGemmParams({(uint32_t)e_pack_piece, (uint32_t)h_pack, (uint32_t)l_pack, layout,
                                        (uint32_t)loop, (uint32_t)(biasType + 10 * (group_size - 1))},
                                       mOpenCLBackend->getOpenCLRuntime(), mOpenCLBackend->getPrecision(),
                                       mOpenCLBackend->getCLTuneLevel());

            int KWG = param[0], KWI = param[1], MDIMA = param[2], MDIMC = param[3], MWG = param[4], NDIMB = param[5],
                NDIMC = param[6], NWG = param[7], SA = param[8], SB = param[9], STRM = param[10], STRN = param[11],
                VWM = param[12], VWN = param[13];
            buildOptions.emplace("-DKWG=" + std::to_string(KWG));
            buildOptions.emplace("-DKWI=" + std::to_string(KWI));
            buildOptions.emplace("-DMDIMA=" + std::to_string(MDIMA));
            buildOptions.emplace("-DMDIMC=" + std::to_string(MDIMC));
            buildOptions.emplace("-DMWG=" + std::to_string(MWG));
            buildOptions.emplace("-DNDIMB=" + std::to_string(NDIMB));
            buildOptions.emplace("-DNDIMC=" + std::to_string(NDIMC));
            buildOptions.emplace("-DNWG=" + std::to_string(NWG));
            buildOptions.emplace("-DSA=" + std::to_string(SA));
            buildOptions.emplace("-DSB=" + std::to_string(SB));
            buildOptions.emplace("-DSTRM=" + std::to_string(STRM));
            buildOptions.emplace("-DSTRN=" + std::to_string(STRN));
            buildOptions.emplace("-DVWM=" + std::to_string(VWM));
            buildOptions.emplace("-DVWN=" + std::to_string(VWN));
            if (layout >= 4) {
                buildOptions.emplace("-DOUTPUTMN");
            }

            int tileM = MWG;
            int tileN = NWG;
            int localM = MDIMC;
            int localN = NDIMC;

            if (mOpenCLBackend->getOpenCLRuntime()->getGpuType() == GpuType::ADRENO) {
                buildOptions.emplace("-DUSE_CL_MAD=1");
                buildOptions.emplace("-DRELAX_WORKGROUP_SIZE=1");
            }
            buildOptions.emplace("-DONLY_HAVE_ALPHA");
            if (biasType >= 1) {
                buildOptions.emplace("-DBIAS_TYPE=" + std::to_string(biasType));
            }

            buildOptions.emplace("-DPRECISION_COMPUTE=float -DCONVERT_PRECISION_COMPUTE=convert_float");
            buildOptions.emplace("-DPRECISION_COMPUTE2=float2 -DCONVERT_PRECISION_COMPUTE2=convert_float2");
            buildOptions.emplace("-DPRECISION_COMPUTE4=float4 -DCONVERT_PRECISION_COMPUTE4=convert_float4");
            buildOptions.emplace("-DPRECISION_COMPUTE8=float8 -DCONVERT_PRECISION_COMPUTE8=convert_float8");
            buildOptions.emplace("-DPRECISION_COMPUTE16=float16 -DCONVERT_PRECISION_COMPUTE16=convert_float16");

            mKernel_qk_vec[seq_idx] = mOpenCLBackend->getOpenCLRuntime()->buildKernel(
                "matmul_params_buf", "XgemmBatched", buildOptions, mOpenCLBackend->getPrecision());

            int out_per_thread_m = tileM / localM;
            int out_per_thread_n = tileN / localN;

            mGwsQkVec[seq_idx] = {static_cast<uint32_t>(e_pack_piece / out_per_thread_m),
                                  static_cast<uint32_t>(h_pack / out_per_thread_n), static_cast<uint32_t>(loop)};
            mLwsQkVec[seq_idx] = {static_cast<uint32_t>(localM), static_cast<uint32_t>(localN), 1};

            float alpha = scale;
            float beta = 0.0f;
            int batch_offset_a = e_pack * l_pack;
            int batch_offset_b = h_pack * l_pack;
            int batch_offset_c = e_pack_piece * h_pack;

            int batch_offset[4] = {batch_offset_a, batch_offset_b, batch_offset_c, 0};
            int base_ptr_offset[4] = {e_pack_piece * seq_idx, 0, 0, batch_offset_c * seq_idx};
            int stride[4] = {e_pack, h_pack, h_pack, h_pack};
            int group[4] = {1, group_size, 1, loop};

            int idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, static_cast<int>(e_pack_piece));
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, static_cast<int>(h_pack));
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, static_cast<int>(l_pack));
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, alpha);
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, beta);
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, openCLBuffer(mTempQ.get()));
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, openCLBuffer(mTempK.get()));
            if (mHasMask) {
                // Only when biasType >= 1 does the kernel have the egm (bias) parameter;
                // maskless builds have no BIAS_TYPE, and setting an extra arg fails with
                // CL_INVALID_ARG_INDEX, silently skipping the QK matmul.
                ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, openCLBuffer(mTempMask.get()));
            }
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, openCLBuffer(mTempQK.get()));
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, batch_offset);
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, base_ptr_offset);
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, stride);
            ret |= mKernel_qk_vec[seq_idx]->get().setArg(idx++, group);
            MNN_CHECK_CL_SUCCESS(ret, "setArg Self-Attention batchmatmul qk Kernel");
            mOpenCLBackend->recordKernel3d(mKernel_qk_vec[seq_idx], mGwsQkVec[seq_idx], mLwsQkVec[seq_idx]);
        }

        // softmax
        {
            // QV:     [Batch * numHead, ROUND_UP(seqLenQ, mAlignQ) / mQseqSplitNum, ROUND_UP(seqLenKV, mAlignKV)]
            // Sotmax: [Batch * numHead, ROUND_UP(seqLenQ, mAlignQ) / mQseqSplitNum, ROUND_UP(seqLenKV, mAlignKV)]
            // axis  : 2 (last dim)
            int softmaxShape[4];
            softmaxShape[0] = batch * numHead;
            softmaxShape[1] = ROUND_UP(seqlen, mAlignQ) / mQseqSplitNum;
            softmaxShape[2] = ROUND_UP(mKvSeqlen, mAlignKV);

            auto MaxLocalSize =
                std::min(std::min(runtime->getMaxWorkItemSizes()[0], mMaxWorkGroupSize), static_cast<uint32_t>(256));
            auto floorPow2 = [](int v) {
                int p = 1;
                while ((p << 1) <= v) {
                    p <<= 1;
                }
                return p;
            };
            int localSize = floorPow2(std::min(64, static_cast<int>(MaxLocalSize)));
            auto buildSoftmaxKernel = [&](int ls) {
                std::set<std::string> buildOption;
                buildOption.emplace("-DSOFTMAX_LOCAL_SIZE=" + std::to_string(ls));
                return runtime->buildKernel("self_attention_buf", "softmax_inside", buildOption,
                                            mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
            };
            mKernel_softmax_vec[seq_idx] = buildSoftmaxKernel(localSize);
            while (mKernel_softmax_vec[seq_idx] != nullptr && localSize > 1) {
                const uint32_t kernelMaxWg =
                    static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernel_softmax_vec[seq_idx]));
                if (kernelMaxWg == 0 || static_cast<uint32_t>(localSize) <= kernelMaxWg) {
                    break;
                }
                mMaxWorkGroupSize = std::min(mMaxWorkGroupSize, kernelMaxWg);
                localSize = std::max(1, std::min(localSize >> 1, floorPow2(static_cast<int>(kernelMaxWg))));
                mKernel_softmax_vec[seq_idx] = buildSoftmaxKernel(localSize);
            }
            OPENCL_CHECK_KERNEL(mKernel_softmax_vec[seq_idx]);
            mGwsSoftMaxVec[seq_idx] = {static_cast<uint32_t>(localSize), static_cast<uint32_t>(softmaxShape[1]),
                                       static_cast<uint32_t>(softmaxShape[0])};

            uint32_t index = 0;
            cl_int ret = CL_SUCCESS;
            ret |= mKernel_softmax_vec[seq_idx]->get().setArg(index++, mGwsSoftMaxVec[seq_idx][0]);
            ret |= mKernel_softmax_vec[seq_idx]->get().setArg(index++, mGwsSoftMaxVec[seq_idx][1]);
            ret |= mKernel_softmax_vec[seq_idx]->get().setArg(index++, mGwsSoftMaxVec[seq_idx][2]);
            ret |= mKernel_softmax_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempQK.get()));
            ret |= mKernel_softmax_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempSoftMax.get()));
            ret |= mKernel_softmax_vec[seq_idx]->get().setArg(index++, mKvSeqlen);
            ret |= mKernel_softmax_vec[seq_idx]->get().setArg(index++, softmaxShape);
            MNN_CHECK_CL_SUCCESS(ret, "setArg Attention softmax");

            mLwsSoftMaxVec[seq_idx] = {static_cast<uint32_t>(localSize), 1, 1};
            mOpenCLBackend->recordKernel3d(mKernel_softmax_vec[seq_idx], mGwsSoftMaxVec[seq_idx],
                                           mLwsSoftMaxVec[seq_idx]);
        }
        {
            // Sotmax: [Batch * numHead, ROUND_UP(seqLenQ, mAlignQ) / mQseqSplitNum, ROUND_UP(seqLenKV, mAlignKV)]
            // Trans:  [Batch * numHead, ROUND_UP(seqLenKV, mAlignKV), ROUND_UP(seqLenQ, mAlignQ) / mQseqSplitNum]
            int loop = batch * numHead;
            int transDimW = ROUND_UP(seqlen, mAlignQ) / mQseqSplitNum;
            int transDimH = ROUND_UP(mKvSeqlen, mAlignKV);

            std::set<std::string> buildOptions;
            mKernel_trans_vec[seq_idx] = runtime->buildKernel("self_attention_buf", "trans_3d_buf", buildOptions,
                                                              mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
            uint32_t maxWorkGroupSize = static_cast<uint32_t>(
                mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(mKernel_trans_vec[seq_idx]));

            mGwsTransVec[seq_idx] = {(uint32_t)transDimW / 8, (uint32_t)transDimH / 8, (uint32_t)(loop)};

            uint32_t index = 0;
            cl_int ret = CL_SUCCESS;
            ret |= mKernel_trans_vec[seq_idx]->get().setArg(index++, mGwsTransVec[seq_idx][0]);
            ret |= mKernel_trans_vec[seq_idx]->get().setArg(index++, mGwsTransVec[seq_idx][1]);
            ret |= mKernel_trans_vec[seq_idx]->get().setArg(index++, mGwsTransVec[seq_idx][2]);
            ret |= mKernel_trans_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempSoftMax.get()));
            ret |= mKernel_trans_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempQK.get()));
            ret |= mKernel_trans_vec[seq_idx]->get().setArg(index++, loop);
            ret |= mKernel_trans_vec[seq_idx]->get().setArg(index++, transDimW);
            ret |= mKernel_trans_vec[seq_idx]->get().setArg(index++, transDimH);
            MNN_CHECK_CL_SUCCESS(ret, "setArg Attention transpose");
            mLwsTransVec[seq_idx] =
                localWS3DDefault(mGwsTransVec[seq_idx], maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                                 "trans_3d_buf", mKernel_trans_vec[seq_idx], mOpenCLBackend->getCLTuneLevel(),
                                 "self_attention_buf")
                    .first;

            mGwsTransVec[seq_idx][0] =
                ROUND_UP(mGwsTransVec[seq_idx][0], std::max((uint32_t)1, mLwsTransVec[seq_idx][0]));
            mGwsTransVec[seq_idx][1] =
                ROUND_UP(mGwsTransVec[seq_idx][1], std::max((uint32_t)1, mLwsTransVec[seq_idx][1]));
            mGwsTransVec[seq_idx][2] =
                ROUND_UP(mGwsTransVec[seq_idx][2], std::max((uint32_t)1, mLwsTransVec[seq_idx][2]));

            mOpenCLBackend->recordKernel3d(mKernel_trans_vec[seq_idx], mGwsTransVec[seq_idx], mLwsTransVec[seq_idx]);
        }

        // qk * value
        {
            // Trans: [Batch * numHead, ROUND_UP(seqLenKV, mAlignKV), ROUND_UP(seqLenQ, mAlignQ) / mQseqSplitNum]   ->
            // [B, K, M] V :     [Batch * numHead / group, ROUND_UP(seqLenKV, mAlignKV), ROUND_UP(headDim, mAlignHDN)]
            // -> [B, K, N] QKV :   [Batch * numHead, ROUND_UP(headDim, mAlignHDN), ROUND_UP(seqLenQ, mAlignQ) /
            // mQseqSplitNum] -> [B, N, M]

            int loop = batch * numHead;
            int e_pack = ROUND_UP(seqlen, mAlignQ);
            int e_pack_piece = e_pack / mQseqSplitNum;
            int l_pack = ROUND_UP(mKvSeqlen, mAlignKV);
            int h_pack = ROUND_UP(headDim, mAlignHDN);

            std::set<std::string> buildOptions;

            uint32_t layout = 0;
            // NOTE: mTempV holds only batch*kvNumHead heads (GQA). The tuning kernel must divide the
            // batch index by group_size when indexing V, otherwise it reads out of bounds (Mali
            // GROUP_ERROR_FATAL). Encode group_size into gemmSize[5] as the qk path does (biasType == 0 here).
            auto param = getGemmParams({(uint32_t)e_pack_piece, (uint32_t)h_pack, (uint32_t)l_pack, layout,
                                        (uint32_t)loop, (uint32_t)(10 * (group_size - 1))},
                                       mOpenCLBackend->getOpenCLRuntime(), mOpenCLBackend->getPrecision(),
                                       mOpenCLBackend->getCLTuneLevel());

            int KWG = param[0], KWI = param[1], MDIMA = param[2], MDIMC = param[3], MWG = param[4], NDIMB = param[5],
                NDIMC = param[6], NWG = param[7], SA = param[8], SB = param[9], STRM = param[10], STRN = param[11],
                VWM = param[12], VWN = param[13];
            buildOptions.emplace("-DKWG=" + std::to_string(KWG));
            buildOptions.emplace("-DKWI=" + std::to_string(KWI));
            buildOptions.emplace("-DMDIMA=" + std::to_string(MDIMA));
            buildOptions.emplace("-DMDIMC=" + std::to_string(MDIMC));
            buildOptions.emplace("-DMWG=" + std::to_string(MWG));
            buildOptions.emplace("-DNDIMB=" + std::to_string(NDIMB));
            buildOptions.emplace("-DNDIMC=" + std::to_string(NDIMC));
            buildOptions.emplace("-DNWG=" + std::to_string(NWG));
            buildOptions.emplace("-DSA=" + std::to_string(SA));
            buildOptions.emplace("-DSB=" + std::to_string(SB));
            buildOptions.emplace("-DSTRM=" + std::to_string(STRM));
            buildOptions.emplace("-DSTRN=" + std::to_string(STRN));
            buildOptions.emplace("-DVWM=" + std::to_string(VWM));
            buildOptions.emplace("-DVWN=" + std::to_string(VWN));
            if (layout >= 4) {
                buildOptions.emplace("-DOUTPUTMN");
            }

            int tileM = MWG;
            int tileN = NWG;
            int localM = MDIMC;
            int localN = NDIMC;

            if (mOpenCLBackend->getOpenCLRuntime()->getGpuType() == GpuType::ADRENO) {
                buildOptions.emplace("-DUSE_CL_MAD=1");
                buildOptions.emplace("-DRELAX_WORKGROUP_SIZE=1");
            }

            mKernel_qkv_vec[seq_idx] = mOpenCLBackend->getOpenCLRuntime()->buildKernel(
                "matmul_params_buf", "XgemmBatched", buildOptions, mOpenCLBackend->getPrecision());

            int out_per_thread_m = tileM / localM;
            int out_per_thread_n = tileN / localN;

            mGwsQkvVec[seq_idx] = {static_cast<uint32_t>(e_pack_piece / out_per_thread_m),
                                   static_cast<uint32_t>(h_pack / out_per_thread_n), static_cast<uint32_t>(loop)};
            mLwsQkvVec[seq_idx] = {static_cast<uint32_t>(localM), static_cast<uint32_t>(localN), 1};

            float alpha = 1.0f;
            float beta = 0.0f;
            int batch_offset_a = e_pack_piece * l_pack;
            int batch_offset_b = h_pack * l_pack;
            int batch_offset_c = e_pack * h_pack;
            int batch_offset[4] = {batch_offset_a, batch_offset_b, batch_offset_c, 0};
            int base_ptr_offset[4] = {0, 0, e_pack_piece * seq_idx, 0};
            int stride[4] = {e_pack_piece, h_pack, e_pack, h_pack};
            int group[4] = {1, group_size, 1, loop};

            int idx = 0;
            cl_int ret = CL_SUCCESS;
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, static_cast<int>(e_pack_piece));
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, static_cast<int>(h_pack));
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, static_cast<int>(l_pack));
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, alpha);
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, beta);
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, openCLBuffer(mTempQK.get()));
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, openCLBuffer(mTempV.get()));
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, openCLBuffer(mTempQKV.get()));
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, batch_offset);
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, base_ptr_offset);
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, stride);
            ret |= mKernel_qkv_vec[seq_idx]->get().setArg(idx++, group);
            MNN_CHECK_CL_SUCCESS(ret, "setArg Self-Attention batchmatmul qkv Kernel");
            mOpenCLBackend->recordKernel3d(mKernel_qkv_vec[seq_idx], mGwsQkvVec[seq_idx], mLwsQkvVec[seq_idx]);
        }
    }

    seq_idx = 0;
    // transpose to output
    {
        // QKV :   [Batch * numHead, ROUND_UP(headDim, mAlignHDN), ROUND_UP(seqLenQ, mAlignQ)] -> [B, N, M]
        // output: [batch, seqLenQ/4, headNum, headDim, seqLenQ_4]
        std::set<std::string> buildOption;
        if (mOutputC4) {
            buildOption.emplace("-DATTENTION_C4");
        }

        mKernel_clip_vec[seq_idx] =
            runtime->buildKernel("attention_long_layout_buf", "qkv_transpose_output", buildOption,
                                 mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernel_clip_vec[seq_idx]));

        mGwsClipVec[seq_idx] = {static_cast<uint32_t>(UP_DIV(seqlen, 4)), static_cast<uint32_t>(UP_DIV(headDim, 4)),
                                static_cast<uint32_t>(batch * numHead)};

        uint32_t index = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, mGwsClipVec[seq_idx][0]);
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, mGwsClipVec[seq_idx][1]);
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, mGwsClipVec[seq_idx][2]);
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, openCLBuffer(mTempQKV.get()));
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, openCLBuffer(outputs[0]));
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, mAlignQ);
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, mAlignHDN);
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, seqlen);
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, numHead);
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, headDim);
        ret |= mKernel_clip_vec[seq_idx]->get().setArg(index++, batch);

        mLwsClipVec[seq_idx] =
            localWS3DDefault(mGwsClipVec[seq_idx], maxWorkGroupSize, runtime, "qkv_transpose_output",
                             mKernel_clip_vec[seq_idx], mOpenCLBackend->getCLTuneLevel(), "attention_long_layout_buf")
                .first;
        mGwsClipVec[seq_idx][0] = ROUND_UP(mGwsClipVec[seq_idx][0], std::max((uint32_t)1, mLwsClipVec[seq_idx][0]));
        mGwsClipVec[seq_idx][1] = ROUND_UP(mGwsClipVec[seq_idx][1], std::max((uint32_t)1, mLwsClipVec[seq_idx][1]));
        mGwsClipVec[seq_idx][2] = ROUND_UP(mGwsClipVec[seq_idx][2], std::max((uint32_t)1, mLwsClipVec[seq_idx][2]));

        MNN_CHECK_CL_SUCCESS(ret, "setArg qkv_transpose_output");
        mOpenCLBackend->recordKernel3d(mKernel_clip_vec[seq_idx], mGwsClipVec[seq_idx], mLwsClipVec[seq_idx]);
    }
    mOpenCLBackend->endRecord(mRecording);

    return NO_ERROR;
}

// Select compile-time tiling that satisfies every kernel phase: the workgroup covers all
// output units, is a multiple of tileQ, and maps exactly to the QK micro-tiles. Keep smaller
// legal groups as fallbacks because register pressure may lower the kernel-specific limit.
bool AttentionBufExecution::flashPrefillEligible(const std::vector<Tensor*>& inputs,
                                                 const std::vector<Tensor*>& outputs) {
    auto shape = inputs[0]->shape();
    int seqlen = shape[1];
    int headDim = shape[3];
    if (headDim < 1 || seqlen < 1) {
        return false;
    }
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    const int maxWgSize = std::min((int)mMaxWorkGroupSize, 256);
    const uint64_t maxLocal = runtime->getMaxLocalMem();
    // lq is FLOAT and ls is COMPUTE_FLOAT, and the two widths only agree outside the Normal
    // level, which stores in half but computes in float. See the three buildOptionsStr
    // branches in OpenCLRuntime::buildKernelWithCache.
    const auto precision = flashPrefillPrecision();
    const int floatBytes =
        (BackendConfig::Precision_Normal == precision || BackendConfig::Precision_Low == precision) ? 2 : 4;
    const int computeBytes = (BackendConfig::Precision_Low == precision) ? 2 : 4;

    std::vector<FaTiling> legal;
    int bestIdx = -1, bestScore = 1 << 30;
    // Descending tileQ, so that a tie keeps the larger tile: it reuses each kv entry over more
    // query rows, and a group no larger than the phase-3 unit count also compiles out the
    // surplus-lane guard.
    for (int tileQ : {64, 32, 16, 8, 4}) {
        const int p3Units = tileQ / 4 * UP_DIV(headDim, 8);
        // Smallest legal group: a multiple of tileQ that covers every phase-3 unit. Then the
        // wave-aligned one. tileQ is a power of two, so lcm(tileQ, 32) is just the larger of
        // the two and both stay multiples of tileQ.
        const int minWg = ROUND_UP(p3Units, tileQ);
        const int waveAligned = ROUND_UP(p3Units, std::max(tileQ, 32));
        for (int wg : {waveAligned, minWg}) {
            // wg >= tileQ is what keeps the softmax phase's FA_TPR at least 1.
            if (wg > maxWgSize || wg < tileQ) {
                continue;
            }
            // Makes phase 1's (tileQ / 4) x (tileKV / 4) micro-tiles map exactly onto the
            // workgroup, and gives every softmax work-item 16 kv entries.
            const int tileKV = 16 * wg / tileQ;
            // lq[ROUND_UP(headDim,4) * tileQ] FLOAT, ls[tileKV * tileQ], then
            // lred[tileQ * tpr] + ll[tileQ] + la[tileQ] as float. ROUND_UP because phase 0 fills
            // lq four dim rows at a time, so the dim axis is padded when headDim % 4 != 0.
            const uint64_t localBytes = (uint64_t)ROUND_UP(headDim, 4) * tileQ * floatBytes +
                                        (uint64_t)tileKV * tileQ * computeBytes +
                                        (uint64_t)(wg / tileQ + 3) * tileQ * 4;
            if (localBytes > maxLocal) {
                continue;
            }
            // Prefer a workgroup near 64 lanes, and a multiple of the wave size. The penalty is
            // what keeps a sub-wave group -- only ever reached through minWg -- out of the
            // preferred slot while still leaving it available as a fallback.
            const int score = (wg > 64 ? wg - 64 : 64 - wg) + ((wg % 32) ? 1000 : 0);
            if (score < bestScore) {
                bestScore = score;
                bestIdx = (int)legal.size();
            }
            legal.push_back({tileQ, wg, tileKV});
            if (wg == minWg) {
                break; // waveAligned == minWg, do not enter it twice
            }
        }
    }
    mFaTilings.clear();
    if (bestIdx < 0) {
        return false;
    }
    mFaTilings.push_back(legal[bestIdx]);
    // Fallbacks, for the kernel-level work-group check in flashPrefillResize. Only smaller
    // groups: the local memory a tiling needs scales with it but the register pressure does not,
    // so a kernel that refuses this group size will refuse every larger one too. Descending, to
    // give up as little of the group as the driver forces.
    for (int wgLimit = mFaTilings[0].wgSize; wgLimit > 0;) {
        int pick = -1;
        for (int i = 0; i < (int)legal.size(); ++i) {
            if (legal[i].wgSize < wgLimit && (pick < 0 || legal[i].wgSize > legal[pick].wgSize)) {
                pick = i;
            }
        }
        if (pick < 0) {
            break;
        }
        wgLimit = legal[pick].wgSize;
        mFaTilings.push_back(legal[pick]);
    }
    mFaTileQ = mFaTilings[0].tileQ;
    mFaWgSize = mFaTilings[0].wgSize;
    mFaTileKV = mFaTilings[0].tileKV;
    return true;
}

int AttentionBufExecution::flashPrefillPrecision() const {
    const int precision = mOpenCLBackend->getPrecision();
    return mHasSinks && precision == BackendConfig::Precision_Low ? BackendConfig::Precision_Normal : precision;
}

std::set<std::string> AttentionBufExecution::flashPrefillBuildOptions(int headDim, int groupSize) const {
    std::set<std::string> buildOption;
    if (mIsAddMask) {
        buildOption.emplace("-DADD_MASK");
    } else if (mHasMask) {
        buildOption.emplace("-DSET_MASK");
    } else if (!mCausalLayout) {
        // No dense mask and not causal: a one-shot (kv_cache=false) or explicitly
        // bidirectional layer sees every key. This used to fall through to
        // -DDEFAULT_MASK, which no kernel ever tested -- the causal branch is the
        // bare #else -- so the no-mask state silently compiled to causal.
        buildOption.emplace("-DNO_MASK");
    }
    if (mHasSinks) {
        buildOption.emplace("-DATTENTION_SINKS");
    }
    buildOption.emplace("-DNUMHEAD_GROUP_SIZE=" + std::to_string(groupSize));
    buildOption.emplace("-DFA_TILE_Q=" + std::to_string(mFaTileQ));
    buildOption.emplace("-DFA_TILE_KV=" + std::to_string(mFaTileKV));
    buildOption.emplace("-DFA_HEAD_DIM=" + std::to_string(headDim));
    buildOption.emplace("-DFA_WG_SIZE=" + std::to_string(mFaWgSize));
    if (mOutputC4) {
        buildOption.emplace("-DATTENTION_C4");
    }
    return buildOption;
}

ErrorCode AttentionBufExecution::flashPrefillResize(const std::vector<Tensor*>& inputs,
                                                    const std::vector<Tensor*>& outputs) {
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    auto query = inputs[0];
    auto key = inputs[1];
    auto value = inputs[2];
    auto shape = query->shape();

    int batch = shape[0];
    int seqlen = shape[1];
    int kvInputLen = key->shape()[1];
    int numHead = shape[2];
    int kvNumHead = key->shape()[2];
    int headDim = shape[3];
    int groupSize = numHead / kvNumHead;
    float scale = attentionScale(headDim);
    int maskKvlen = mKvSeqlen;
    int maskQlen = seqlen;
    int maskBatchStride = 0;
    if (mHasMask) {
        auto mask = inputs[3];
        int dim = mask->dimensions();
        maskKvlen = mask->shape()[dim - 1];
        maskQlen = mask->shape()[dim - 2];
        // The plane is [batch, 1, maskQlen, maskKvlen] when it is per batch and broadcast over
        // batch otherwise; elementSize tells the two apart without having to guess which leading
        // axis carries the batch. Zero stride makes every batch read the one plane.
        if (mask->elementSize() == (int)batch * maskQlen * maskKvlen) {
            maskBatchStride = maskQlen * maskKvlen;
        }
    }

    // flashPrefillEligible sized the work groups against the device limit, but a kernel's own
    // CL_KERNEL_WORK_GROUP_SIZE can be lower once its register use is known, and the local size
    // here is not clamped -- that would be CL_INVALID_WORK_GROUP_SIZE at enqueue. Probe now,
    // before anything is recorded or allocated: backing out later would leave the rearrange
    // kernels sitting in the recording, to be replayed on top of the fallback path.
    //
    // A driver that refuses the preferred group still gets flash, on the next tiling down, rather
    // than dropping to short prefill. The first entry is the one the score picked, so the common
    // case builds exactly the program it always did and the retries never compile.
    {
        bool accepted = false;
        for (const auto& tiling : mFaTilings) {
            mFaTileQ = tiling.tileQ;
            mFaWgSize = tiling.wgSize;
            mFaTileKV = tiling.tileKV;
            auto probe = runtime->buildKernel("attention_flash_prefill_buf", "flash_attention_prefill",
                                              flashPrefillBuildOptions(headDim, groupSize),
                                              flashPrefillPrecision(), inputs[0], outputs[0]);
            if (nullptr != probe && (int)runtime->getMaxWorkGroupSize(probe) >= mFaWgSize) {
                accepted = true;
                break;
            }
        }
        if (!accepted) {
            return NOT_SUPPORT;
        }
    }

    cl::Buffer keyBuffer, valueBuffer;
    const bool hasContext = SequenceStatePolicy::fromBackend(backend()) != nullptr;
    if (hasContext && mKVStorage->key() != nullptr && mKVStorage->maxLength() >= mKeyValueMaxlen) {
        keyBuffer = *mKVStorage->key();
        valueBuffer = *mKVStorage->value();
    } else {
        const int scratchLen = hasContext ? mKeyValueMaxlen : ROUND_UP(kvInputLen, 4);
        mTempK.reset(Tensor::createDevice<float>({scratchLen * ROUND_UP(headDim, 4) * kvNumHead * batch}));
        mTempV.reset(Tensor::createDevice<float>({scratchLen * ROUND_UP(headDim, 4) * kvNumHead * batch}));
        mOpenCLBackend->onAcquireBuffer(mTempK.get(), Backend::DYNAMIC);
        mOpenCLBackend->onAcquireBuffer(mTempV.get(), Backend::DYNAMIC);
        mOpenCLBackend->onReleaseBuffer(mTempV.get(), Backend::DYNAMIC);
        mOpenCLBackend->onReleaseBuffer(mTempK.get(), Backend::DYNAMIC);
        keyBuffer = openCLBuffer(mTempK.get());
        valueBuffer = openCLBuffer(mTempV.get());
    }

    // A shared layer's key / value inputs are placeholders; the owning layer, which runs earlier
    // on the same in-order queue, already laid out the real rows.
    if (!mIsKVShared) {
        // rearrange key -> kv cache
        std::set<std::string> buildOption;
        mKernel_rearrange = runtime->buildKernel("attention_kv_rearrange_buf", "rearrange_k", buildOption,
                                                 mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernel_rearrange));
        mGlobalWorkSizeRearrg = {static_cast<uint32_t>(UP_DIV(kvInputLen, 4)),
                                 static_cast<uint32_t>(UP_DIV(headDim, 4)), static_cast<uint32_t>(kvNumHead * batch)};
        uint32_t index = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_rearrange->get().setArg(index++, mGlobalWorkSizeRearrg[0]);
        ret |= mKernel_rearrange->get().setArg(index++, mGlobalWorkSizeRearrg[1]);
        ret |= mKernel_rearrange->get().setArg(index++, mGlobalWorkSizeRearrg[2]);
        ret |= mKernel_rearrange->get().setArg(index++, openCLBuffer(key));
        ret |= mKernel_rearrange->get().setArg(index++, keyBuffer);
        ret |= mKernel_rearrange->get().setArg(index++, mPastKvSeqlen);
        ret |= mKernel_rearrange->get().setArg(index++, mKeyValueMaxlen);
        ret |= mKernel_rearrange->get().setArg(index++, kvInputLen);
        ret |= mKernel_rearrange->get().setArg(index++, kvNumHead);
        ret |= mKernel_rearrange->get().setArg(index++, numHead);
        ret |= mKernel_rearrange->get().setArg(index++, headDim);
        MNN_CHECK_CL_SUCCESS(ret, "setArg rearrange_k");
        mLocalWorkSizeRearrg =
            localWS3DDefault(mGlobalWorkSizeRearrg, maxWorkGroupSize, runtime, "rearrange_k", mKernel_rearrange,
                             mOpenCLBackend->getCLTuneLevel(), "attention_kv_rearrange_buf",
                             rearrangeKLwsShortlist(runtime->getGpuType()))
                .first;
        mGlobalWorkSizeRearrg[0] = ROUND_UP(mGlobalWorkSizeRearrg[0], std::max((uint32_t)1, mLocalWorkSizeRearrg[0]));
        mGlobalWorkSizeRearrg[1] = ROUND_UP(mGlobalWorkSizeRearrg[1], std::max((uint32_t)1, mLocalWorkSizeRearrg[1]));
        mGlobalWorkSizeRearrg[2] = ROUND_UP(mGlobalWorkSizeRearrg[2], std::max((uint32_t)1, mLocalWorkSizeRearrg[2]));
        if (hasContext) {
            mRgUpdateInfo.update_kernel_args.push_back({0, 4, sizeof(cl_mem), nullptr});
        }
        mRgUpdateInfo.update_kernel_args.push_back({0, 5, sizeof(mPastKvSeqlen), &mPastKvSeqlen});
        mRgUpdateInfo.update_kernel_args.push_back({0, 6, sizeof(mKeyValueMaxlen), &mKeyValueMaxlen});
        mOpRecordUpdateInfo.emplace_back(&mRgUpdateInfo);
        mOpenCLBackend->recordKernel3d(mKernel_rearrange, mGlobalWorkSizeRearrg, mLocalWorkSizeRearrg, &mRgUpdateInfo);
    }
    if (!mIsKVShared) {
        // rearrange value -> kv cache
        std::set<std::string> buildOption;
        if (TensorUtils::getDescribe(value)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
            buildOption.emplace("-DVALUE_C4");
        }
        mKernel_rearrangeV = runtime->buildKernel("attention_kv_rearrange_buf", "rearrange_v", buildOption,
                                                  mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernel_rearrangeV));
        mGlobalWorkSizeRearrgV = {static_cast<uint32_t>(UP_DIV(headDim, 4)),
                                  static_cast<uint32_t>(UP_DIV(kvInputLen, 4)),
                                  static_cast<uint32_t>(kvNumHead * batch)};
        uint32_t index = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_rearrangeV->get().setArg(index++, mGlobalWorkSizeRearrgV[0]);
        ret |= mKernel_rearrangeV->get().setArg(index++, mGlobalWorkSizeRearrgV[1]);
        ret |= mKernel_rearrangeV->get().setArg(index++, mGlobalWorkSizeRearrgV[2]);
        ret |= mKernel_rearrangeV->get().setArg(index++, openCLBuffer(value));
        ret |= mKernel_rearrangeV->get().setArg(index++, valueBuffer);
        ret |= mKernel_rearrangeV->get().setArg(index++, mPastKvSeqlen);
        ret |= mKernel_rearrangeV->get().setArg(index++, mKeyValueMaxlen);
        ret |= mKernel_rearrangeV->get().setArg(index++, kvInputLen);
        ret |= mKernel_rearrangeV->get().setArg(index++, kvNumHead);
        ret |= mKernel_rearrangeV->get().setArg(index++, headDim);
        MNN_CHECK_CL_SUCCESS(ret, "setArg rearrange_v");
        mLocalWorkSizeRearrgV =
            localWS3DDefault(mGlobalWorkSizeRearrgV, maxWorkGroupSize, runtime, "rearrange_v", mKernel_rearrangeV,
                             mOpenCLBackend->getCLTuneLevel(), "attention_kv_rearrange_buf",
                             rearrangeVLwsShortlist(runtime->getGpuType()))
                .first;
        mGlobalWorkSizeRearrgV[0] =
            ROUND_UP(mGlobalWorkSizeRearrgV[0], std::max((uint32_t)1, mLocalWorkSizeRearrgV[0]));
        mGlobalWorkSizeRearrgV[1] =
            ROUND_UP(mGlobalWorkSizeRearrgV[1], std::max((uint32_t)1, mLocalWorkSizeRearrgV[1]));
        mGlobalWorkSizeRearrgV[2] =
            ROUND_UP(mGlobalWorkSizeRearrgV[2], std::max((uint32_t)1, mLocalWorkSizeRearrgV[2]));
        if (hasContext) {
            mRgVUpdateInfo.update_kernel_args.push_back({0, 4, sizeof(cl_mem), nullptr});
        }
        mRgVUpdateInfo.update_kernel_args.push_back({0, 5, sizeof(mPastKvSeqlen), &mPastKvSeqlen});
        mRgVUpdateInfo.update_kernel_args.push_back({0, 6, sizeof(mKeyValueMaxlen), &mKeyValueMaxlen});
        mOpRecordUpdateInfo.emplace_back(&mRgVUpdateInfo);
        mOpenCLBackend->recordKernel3d(mKernel_rearrangeV, mGlobalWorkSizeRearrgV, mLocalWorkSizeRearrgV,
                                       &mRgVUpdateInfo);
    }
    {
        // fused qk + mask + softmax + qkv
        mKernel_fa = runtime->buildKernel("attention_flash_prefill_buf", "flash_attention_prefill",
                                          flashPrefillBuildOptions(headDim, groupSize), flashPrefillPrecision(),
                                          inputs[0], outputs[0]);
        mGlobalWorkSizeFa = {static_cast<uint32_t>(mFaWgSize * UP_DIV(seqlen, mFaTileQ)),
                             static_cast<uint32_t>(numHead * batch)};
        mLocalWorkSizeFa = {static_cast<uint32_t>(mFaWgSize), 1};

        uint32_t index = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_fa->get().setArg(index++, openCLBuffer(query));
        ret |= mKernel_fa->get().setArg(index++, keyBuffer);
        ret |= mKernel_fa->get().setArg(index++, valueBuffer);
        ret |= mKernel_fa->get().setArg(index++, mHasMask ? openCLBuffer(inputs[3]) : openCLBuffer(query));
        ret |= mKernel_fa->get().setArg(index++, openCLBuffer(outputs[0]));
        ret |= mKernel_fa->get().setArg(index++, scale);
        ret |= mKernel_fa->get().setArg(index++, seqlen);
        ret |= mKernel_fa->get().setArg(index++, mKvSeqlen);
        ret |= mKernel_fa->get().setArg(index++, maskKvlen);
        ret |= mKernel_fa->get().setArg(index++, mKeyValueMaxlen);
        ret |= mKernel_fa->get().setArg(index++, numHead);
        ret |= mKernel_fa->get().setArg(index++, kvNumHead);
        ret |= mKernel_fa->get().setArg(index++, batch);
        ret |= mKernel_fa->get().setArg(index++, maskQlen);
        ret |= mKernel_fa->get().setArg(index++, maskBatchStride);
        if (mHasSinks) {
            mSinkArgIndex = index;
            mSinkBuffer = openCLBuffer(inputs[4])();
            ret |= mKernel_fa->get().setArg(index++, openCLBuffer(inputs[4]));
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg flash_attention_prefill");

        if (hasContext) {
            mFaUpdateInfo.update_kernel_args.push_back({0, 1, sizeof(cl_mem), nullptr});
            mFaUpdateInfo.update_kernel_args.push_back({0, 2, sizeof(cl_mem), nullptr});
        }
        mFaUpdateInfo.update_kernel_args.push_back({0, 7, sizeof(mKvSeqlen), &mKvSeqlen});
        mFaUpdateInfo.update_kernel_args.push_back({0, 9, sizeof(mKeyValueMaxlen), &mKeyValueMaxlen});
        if (mHasSinks) {
            mFaUpdateInfo.update_kernel_args.push_back({0, mSinkArgIndex, sizeof(cl_mem), &mSinkBuffer});
        }
        mOpRecordUpdateInfo.emplace_back(&mFaUpdateInfo);
        mOpenCLBackend->recordKernel2d(mKernel_fa, mGlobalWorkSizeFa, mLocalWorkSizeFa, &mFaUpdateInfo);
    }
    mOpenCLBackend->endRecord(mRecording);

    return NO_ERROR;
}

// [Batch, q_seqlen, HeadNum, HeadDim] -> [Batch, kv_seqlen, HeadNum, HeadDim]
// Flash-decoding: a split-kv partial pass plus a reduce replaces matmul_qk + softmax + matmul_qkv,
// and the partial appends this step's kv row itself, so rearrange_k / rearrange_v are prefill-only
// now and decode is down to two launches. The three-stage path runs its
// P*V matmul on ceil(headDim/8) * headNum work-items -- 256 for headDim 128 with 16 heads
// -- while streaming the whole V cache, so it leaves most of the GPU idle at long kv.
ErrorCode AttentionBufExecution::flashDecodeResize(const std::vector<Tensor*>& inputs,
                                                   const std::vector<Tensor*>& outputs) {
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    auto query = inputs[0];
    auto shape = query->shape();

    int numHead = shape[2];
    int kvNumHead = inputs[1]->shape()[2];
    int headDim = shape[3];
    int group_size = numHead / kvNumHead;
    float scale = attentionScale(headDim);

    // Without a SequenceStatePolicy the cache manager never allocated anything (handleKVCache returns early),
    // so a caller without a KV plan needs scratch of its own -- same shape as the
    // three-stage path uses. kv length is then just this step's input, so nothing here has to be
    // re-patched later either.
    cl::Buffer keyBuffer, valueBuffer;
    const bool hasContext = SequenceStatePolicy::fromBackend(backend()) != nullptr;
    if (hasContext && mKVStorage->key() != nullptr && mKVStorage->maxLength() >= mKeyValueMaxlen) {
        keyBuffer = *mKVStorage->key();
        valueBuffer = *mKVStorage->value();
    } else {
        int seqlen = shape[1];
        int batch = shape[0];
        const int scratchLen = hasContext ? mKeyValueMaxlen : ROUND_UP(seqlen, 4);
        mTempK.reset(Tensor::createDevice<float>({scratchLen * ROUND_UP(headDim, 4) * numHead * batch}));
        mTempV.reset(Tensor::createDevice<float>({scratchLen * ROUND_UP(headDim, 4) * numHead * batch}));
        mOpenCLBackend->onAcquireBuffer(mTempK.get(), Backend::DYNAMIC);
        mOpenCLBackend->onAcquireBuffer(mTempV.get(), Backend::DYNAMIC);
        mOpenCLBackend->onReleaseBuffer(mTempV.get(), Backend::DYNAMIC);
        mOpenCLBackend->onReleaseBuffer(mTempK.get(), Backend::DYNAMIC);
        keyBuffer = openCLBuffer(mTempK.get());
        valueBuffer = openCLBuffer(mTempV.get());
    }

    // The group size follows the wave, and the kv chunk is its own choice: both phases of the
    // partial kernel walk their axis grid-stride. headDim=128 keeps the (64, 64) pair it derived
    // before, when one value had to serve as both.
    mFdChunk = kFdChunk;
    mFdWgSize = std::min(kFdChunk, (int)mMaxWorkGroupSize);
    mFdNumChunk = UP_DIV(mKvSeqlen, mFdChunk);
    mFdMaxChunk = UP_DIV(mDecodeTmpMaxlen, mFdChunk);
    // int32 rather than float: the backend stores float tensors as half in low precision,
    // and the partials want the wider accumulator.
    mTempPartialO.reset(Tensor::createDevice<int32_t>({numHead * mFdMaxChunk * headDim}));
    mTempPartialML.reset(Tensor::createDevice<int32_t>({numHead * mFdMaxChunk * 2}));
    mOpenCLBackend->onAcquireBuffer(mTempPartialO.get(), Backend::DYNAMIC_IN_EXECUTION);
    mOpenCLBackend->onAcquireBuffer(mTempPartialML.get(), Backend::DYNAMIC_IN_EXECUTION);
    mOpenCLBackend->onReleaseBuffer(mTempPartialO.get(), Backend::DYNAMIC_IN_EXECUTION);
    mOpenCLBackend->onReleaseBuffer(mTempPartialML.get(), Backend::DYNAMIC_IN_EXECUTION);

    // No rearrange_k / rearrange_v here: the partial kernel appends this step's kv row to the cache
    // itself, in the one workgroup that reads it. See the comment there for why that is safe.
    {
        // split-kv partial pass
        std::set<std::string> baseBuildOption;
        baseBuildOption.emplace("-DNUMHEAD_GROUP_SIZE=" + std::to_string(group_size));
        baseBuildOption.emplace("-DFD_HEAD_DIM=" + std::to_string(headDim));
        baseBuildOption.emplace("-DFD_CHUNK=" + std::to_string(mFdChunk));
        if (mHasSinks) {
            baseBuildOption.emplace("-DATTENTION_SINKS");
        }
        if (runtime->getGpuType() == MALI) {
            baseBuildOption.emplace("-DFD_QK_PAIR=1");
        }
        // The single-chunk path writes the output directly, so partial needs the same layout switch
        // reduce has.
        if (mOutputC4) {
            baseBuildOption.emplace("-DATTENTION_C4");
        }
        if (mIsKVShared) {
            baseBuildOption.emplace("-DFD_SKIP_KV_WRITE");
        }
        // Causal decode needs no mask, but a sliding window hides old keys.
        const bool addMask = mHasMask && mIsAddMask;
        if (addMask) {
            baseBuildOption.emplace("-DFD_ADD_MASK");
        }
        auto floorPow2 = [](int v) {
            int p = 1;
            while ((p << 1) <= v) {
                p <<= 1;
            }
            return p;
        };
        mFdWgSize = floorPow2(std::max(1, mFdWgSize));
        auto buildFdPartialKernel = [&](int wgSize) {
            auto opts = baseBuildOption;
            opts.emplace("-DFD_WG_SIZE=" + std::to_string(wgSize));
            return runtime->buildKernel("attention_flash_decode_partial_buf", "flash_decode_partial", opts,
                                        mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        };
        mKernel_fdPartial = buildFdPartialKernel(mFdWgSize);
        while (mKernel_fdPartial != nullptr && mFdWgSize > 1) {
            const uint32_t kernelMaxWg = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernel_fdPartial));
            if (kernelMaxWg == 0 || static_cast<uint32_t>(mFdWgSize) <= kernelMaxWg) {
                break;
            }
            mMaxWorkGroupSize = std::min(mMaxWorkGroupSize, kernelMaxWg);
            mFdWgSize = std::max(1, std::min(mFdWgSize >> 1, floorPow2(static_cast<int>(kernelMaxWg))));
            mKernel_fdPartial = buildFdPartialKernel(mFdWgSize);
        }
        OPENCL_CHECK_KERNEL(mKernel_fdPartial);
        mGwsFdPartial = {static_cast<uint32_t>(mFdWgSize * mFdNumChunk), static_cast<uint32_t>(numHead)};
        mLwsFdPartial = {static_cast<uint32_t>(mFdWgSize), 1};
        uint32_t index = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_fdPartial->get().setArg(index++, openCLBuffer(query));
        ret |= mKernel_fdPartial->get().setArg(index++, keyBuffer);
        ret |= mKernel_fdPartial->get().setArg(index++, valueBuffer);
        ret |= mKernel_fdPartial->get().setArg(index++, openCLDeferBuffer(mTempPartialO.get()));
        ret |= mKernel_fdPartial->get().setArg(index++, openCLDeferBuffer(mTempPartialML.get()));
        ret |= mKernel_fdPartial->get().setArg(index++, scale);
        ret |= mKernel_fdPartial->get().setArg(index++, mKvSeqlen);
        ret |= mKernel_fdPartial->get().setArg(index++, mKeyValueMaxlen);
        ret |= mKernel_fdPartial->get().setArg(index++, numHead);
        ret |= mKernel_fdPartial->get().setArg(index++, mFdNumChunk);
        ret |= mKernel_fdPartial->get().setArg(index++, openCLBuffer(outputs[0]));
        ret |= mKernel_fdPartial->get().setArg(index++, openCLBuffer(inputs[1]));
        ret |= mKernel_fdPartial->get().setArg(index++, openCLBuffer(inputs[2]));
        // Write aliases of args 1 / 2. Passing the cache twice keeps the read pointers const, which
        // the qk main loop needs; see the kernel comment.
        ret |= mKernel_fdPartial->get().setArg(index++, keyBuffer);
        ret |= mKernel_fdPartial->get().setArg(index++, valueBuffer);
        if (addMask) {
            auto mask = inputs[3];
            ret |= mKernel_fdPartial->get().setArg(index++, openCLBuffer(mask));
            ret |= mKernel_fdPartial->get().setArg(index++, mask->shape()[mask->dimensions() - 1]);
        }
        if (mHasSinks) {
            mSinkArgIndex = index;
            mSinkBuffer = openCLBuffer(inputs[4])();
            ret |= mKernel_fdPartial->get().setArg(index++, openCLBuffer(inputs[4]));
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg flash_decode_partial");
        if (hasContext) {
            mFdPartialUpdateInfo.update_kernel_args.push_back({0, 1, sizeof(cl_mem), nullptr});
            mFdPartialUpdateInfo.update_kernel_args.push_back({0, 2, sizeof(cl_mem), nullptr});
            mFdPartialUpdateInfo.update_kernel_args.push_back(
                {0, 3, sizeof(cl_mem), &openCLDeferBuffer(mTempPartialO.get())()});
            mFdPartialUpdateInfo.update_kernel_args.push_back(
                {0, 4, sizeof(cl_mem), &openCLDeferBuffer(mTempPartialML.get())()});
            mFdPartialUpdateInfo.update_kernel_args.push_back({0, 6, sizeof(mKvSeqlen), &mKvSeqlen});
            mFdPartialUpdateInfo.update_kernel_args.push_back({0, 7, sizeof(mKeyValueMaxlen), &mKeyValueMaxlen});
            mFdPartialUpdateInfo.update_kernel_args.push_back({0, 9, sizeof(mFdNumChunk), &mFdNumChunk});
            mFdPartialUpdateInfo.update_kernel_args.push_back({0, 13, sizeof(cl_mem), nullptr});
            mFdPartialUpdateInfo.update_kernel_args.push_back({0, 14, sizeof(cl_mem), nullptr});
        }
        mFdPartialGlobal_size[0] = mGwsFdPartial[0];
        mFdPartialGlobal_size[1] = mGwsFdPartial[1];
        mFdPartialUpdateInfo.update_global_size.push_back({0, mFdPartialGlobal_size});
        if (mHasSinks) {
            mFdPartialUpdateInfo.update_kernel_args.push_back({0, mSinkArgIndex, sizeof(cl_mem), &mSinkBuffer});
        }
        mOpRecordUpdateInfo.emplace_back(&mFdPartialUpdateInfo);
        mOpenCLBackend->recordKernel2d(mKernel_fdPartial, mGwsFdPartial, mLwsFdPartial, &mFdPartialUpdateInfo);
    }
    {
        // combine the per-chunk partials
        std::set<std::string> buildOption;
        buildOption.emplace("-DFD_HEAD_DIM=" + std::to_string(headDim));
        buildOption.emplace("-DFD_WG_SIZE=" + std::to_string(mFdWgSize));
        if (mOutputC4) {
            buildOption.emplace("-DATTENTION_C4");
        }
        mKernel_fdReduce = runtime->buildKernel("attention_flash_decode_reduce_buf", "flash_decode_reduce", buildOption,
                                                mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
        auto maxWorkGroupSize = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernel_fdReduce));
        mGwsFdReduce = {static_cast<uint32_t>(UP_DIV(headDim, 4)), static_cast<uint32_t>(numHead)};
        uint32_t index = 0;
        cl_int ret = CL_SUCCESS;
        ret |= mKernel_fdReduce->get().setArg(index++, openCLDeferBuffer(mTempPartialO.get()));
        ret |= mKernel_fdReduce->get().setArg(index++, openCLDeferBuffer(mTempPartialML.get()));
        ret |= mKernel_fdReduce->get().setArg(index++, openCLBuffer(outputs[0]));
        ret |= mKernel_fdReduce->get().setArg(index++, numHead);
        ret |= mKernel_fdReduce->get().setArg(index++, mFdNumChunk);
        MNN_CHECK_CL_SUCCESS(ret, "setArg flash_decode_reduce");
        mLwsFdReduce =
            localWS2DDefault(mGwsFdReduce, maxWorkGroupSize, runtime, "flash_decode_reduce", mKernel_fdReduce,
                             mOpenCLBackend->getCLTuneLevel(), "attention_flash_decode_reduce_buf")
                .first;
        mGwsFdReduce[0] = ROUND_UP(mGwsFdReduce[0], std::max((uint32_t)1, mLwsFdReduce[0]));
        mGwsFdReduce[1] = ROUND_UP(mGwsFdReduce[1], std::max((uint32_t)1, mLwsFdReduce[1]));
        mFdReduceUpdateInfo.update_kernel_args.push_back(
            {0, 0, sizeof(cl_mem), &openCLDeferBuffer(mTempPartialO.get())()});
        mFdReduceUpdateInfo.update_kernel_args.push_back(
            {0, 1, sizeof(cl_mem), &openCLDeferBuffer(mTempPartialML.get())()});
        mFdReduceUpdateInfo.update_kernel_args.push_back({0, 4, sizeof(mFdNumChunk), &mFdNumChunk});
        mOpRecordUpdateInfo.emplace_back(&mFdReduceUpdateInfo);
        mOpenCLBackend->recordKernel2d(mKernel_fdReduce, mGwsFdReduce, mLwsFdReduce, &mFdReduceUpdateInfo);
    }
    mOpenCLBackend->endRecord(mRecording);
    return NO_ERROR;
}

bool AttentionBufExecution::onBindState(StateEntry& entry) {
    return entry.acquireStorage(mKVStorage, createKVStorage<OpenCLKVCache>);
}

ErrorCode AttentionBufExecution::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!mKVStorage) {
        if (mKVCache) {
            return NOT_SUPPORT;
        }
        mKVStorage = std::make_shared<OpenCLKVCache>(backend());
    }
    // A rank-2 mask is dense on CPU / Metal, but the kernels here index the mask by its last
    // two axes without broadcasting a 1-row plane over the queries. Refuse it rather than drop it.
    if (inputs.size() > 3 && inputs[3]->dimensions() == 2) {
        MNN_ERROR("OpenCL attention: rank-2 mask is not supported, pass it as rank-4 [1, 1, q, kv]\n");
        return NOT_SUPPORT;
    }
    mOpenCLBackend->startRecord(mRecording);
    auto shape = inputs[0]->shape();

    int batch = shape[0];
    int seqlen = shape[1];
    int numHead = shape[2];
    int headDim = shape[3];
    int kvNumHead = inputs[1]->shape()[2];
    // Mask classification is by shape only (core/AttentionCommon.hpp): a dense
    // per-element plane (dims > 2) is read elementwise; anything of lower rank is a sentinel.
    const bool hasMaskInput = inputs.size() > 3;
    const int maskDims = hasMaskInput ? inputs[3]->dimensions() : 0;
    mHasSinks = inputs.size() > 4;
    mHasMask = hasMaskInput && maskDims > 2;
    mIsAddMask = mHasMask && inputs[3]->getType() == halide_type_of<float>();
    mCausalLayout = IsAttentionMaskCausal(hasMaskInput, maskDims, mKVCache);
    // Decode kernels have no batch axis, so batched single-token inputs use the prefill path.
    mIsDecode = seqlen == 1 && batch == 1;
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    if (mIsDecode && sequence) {
        mIsDecode = sequence->executing() ? sequence->step().appendLen == 1 : sequence->totalAppended() == 1;
    }

    init();
    handleKVCache(inputs);

    mLongPrefill = false;
    mFlashPrefill = false;
    if (mIsDecode) {
        return flashDecodeResize(inputs, outputs);
    } else {
        const bool flashOk = flashPrefillEligible(inputs, outputs);
        if (mHasSinks) {
            if (!flashOk) {
                return NOT_SUPPORT;
            }
            mFlashPrefill = true;
            return flashPrefillResize(inputs, outputs);
        }
        // Long prefill treats the mask as a full additive GEMM bias and only lays out incoming KV,
        // so it requires an exact float mask plane and an empty cache. It is also the one path
        // that lays out K and V from the op inputs rather than reading the cache, which a shared
        // layer cannot do.
        bool longOk = !mIsKVShared && mHasMask && mIsAddMask && 0 == mPastKvSeqlen;
        if (longOk) {
            auto mask = inputs[3];
            int dim = mask->dimensions();
            longOk = mask->shape()[dim - 2] == seqlen && mask->shape()[dim - 1] == mKvSeqlen;
        }
        if (!flashOk && !longOk) {
            // flash now declines on one thing only: a device whose local memory or work-group
            // limit rules out every tiling in the search. Mask shape no longer keeps it out.
            MNN_ERROR("OpenCL attention: no prefill path for this shape (headDim=%d seqLen=%d mask=%s)\n", headDim,
                      seqlen, mHasMask ? (mIsAddMask ? "float plane" : "int plane") : "sentinel");
            return NOT_SUPPORT;
        }
        uint32_t mode = flashOk ? kPrefillFlash : kPrefillLong;
        if (mPastKvSeqlen == 0) {
            std::pair<std::vector<uint32_t>, uint32_t> tuneInfo;
            std::string info = "attention_" + std::to_string(batch) + "_" + std::to_string(numHead) + "_" +
                               std::to_string(headDim) + "_" + std::to_string(kvNumHead);
            if (seqlen > 16) {
                if (getTunedInfo(info, {static_cast<unsigned int>(seqlen)}, tuneInfo,
                                 mOpenCLBackend->getOpenCLRuntime(), mOpenCLBackend->getCLTuneLevel())) {
                    mode = tuneInfo.first[0];
                    if ((kPrefillFlash != mode && kPrefillLong != mode) || (kPrefillFlash == mode && !flashOk) ||
                        (kPrefillLong == mode && !longOk)) {
                        mode = flashOk ? kPrefillFlash : kPrefillLong;
                    }
                } else if (flashOk && longOk) {
                    // Measure only when both implementations satisfy the input constraints.
                    if (mOpenCLBackend->getCLTuneLevel() != None) {
                        setRecordClose closeRecord(mOpenCLBackend);
                        mLongPrefill = true;
                        longPrefillResize(inputs, outputs);
                        auto bestTime = measureExecuteTime();
                        mLongPrefill = false;
                        mode = kPrefillLong;
                        init();
                        mFlashPrefill = true;
                        // Can decline on the work-group probe; then it is simply not a rival.
                        if (NO_ERROR == flashPrefillResize(inputs, outputs)) {
                            auto flashPrefillTime = measureExecuteTime();
                            if (flashPrefillTime < bestTime) {
                                mode = kPrefillFlash;
                            }
                        }
                        mFlashPrefill = false;
                        std::pair<std::vector<uint32_t>, uint32_t> tuneInfoTmp =
                            std::make_pair<std::vector<uint32_t>, uint32_t>({mode}, 0);
                        setTunedInfo(
                            info, {static_cast<unsigned int>(seqlen)}, tuneInfoTmp, mOpenCLBackend->getOpenCLRuntime(),
                            "attention_long_layout_buf;attention_kv_rearrange_buf;attention_flash_prefill_buf");
                        init();
                    } else if (seqlen > 512) {
                        // Tuning is off, so fall back to the branch the measurement lands on for
                        // all but the shortest sequences.
                        mode = kPrefillLong;
                    }
                }
            }
        }
        mLongPrefill = (kPrefillLong == mode);
        mFlashPrefill = (kPrefillFlash == mode);
        if (mFlashPrefill) {
            // The only way this fails is the work-group probe at the top of it, which happens
            // before any state is built up. Long can take over when the mask lets it.
            if (NO_ERROR != flashPrefillResize(inputs, outputs)) {
                if (!longOk) {
                    MNN_ERROR("OpenCL attention: flash prefill found no runnable work group\n");
                    return NOT_SUPPORT;
                }
                mFlashPrefill = false;
                mLongPrefill = true;
                init();
                longPrefillResize(inputs, outputs);
            }
        } else {
            longPrefillResize(inputs, outputs);
        }
    }

    return NO_ERROR;
}

int AttentionBufExecution::getExecuteTime() {
    int executeTime = 0;
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    if (mFlashPrefill) {
        cl::Event event0, event1, event2;
        run3DKernelDefault(mKernel_rearrange, mGlobalWorkSizeRearrg, mLocalWorkSizeRearrg, runtime, &event0);
        executeTime += runtime->getEventTime(event0);
        run3DKernelDefault(mKernel_rearrangeV, mGlobalWorkSizeRearrgV, mLocalWorkSizeRearrgV, runtime, &event1);
        executeTime += runtime->getEventTime(event1);
        runKernel2D(mKernel_fa, mGlobalWorkSizeFa, mLocalWorkSizeFa, runtime, &event2);
        executeTime += runtime->getEventTime(event2);
        return executeTime;
    }
    // Long prefill, the only other candidate the tuner ever measures.
    {
        int seq_idx = 0;
        cl::Event event0, event1, event2, event3, event4, event5, event6;
        run3DKernelDefault(mKernel_rearrange_vec[seq_idx], mGwsRearrgVec[seq_idx], mLwsRearrgVec[seq_idx],
                           mOpenCLBackend->getOpenCLRuntime(), &event0);
        executeTime += runtime->getEventTime(event0);
        if (mHasMask) {
            run3DKernelDefault(mKernel_mask_vec[seq_idx], mGwsMaskVec[seq_idx], mLwsMaskVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event1);
            executeTime += runtime->getEventTime(event1);
        }
        for (int seq_idx = 0; seq_idx < mQseqSplitNum; seq_idx++) {
            run3DKernelDefault(mKernel_qk_vec[seq_idx], mGwsQkVec[seq_idx], mLwsQkVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event2);
            executeTime += runtime->getEventTime(event2);
            run3DKernelDefault(mKernel_softmax_vec[seq_idx], mGwsSoftMaxVec[seq_idx], mLwsSoftMaxVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event3);
            executeTime += runtime->getEventTime(event3);
            run3DKernelDefault(mKernel_trans_vec[seq_idx], mGwsTransVec[seq_idx], mLwsTransVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event4);
            executeTime += runtime->getEventTime(event4);
            run3DKernelDefault(mKernel_qkv_vec[seq_idx], mGwsQkvVec[seq_idx], mLwsQkvVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event5);
            executeTime += runtime->getEventTime(event5);
        }
        seq_idx = 0;
        run3DKernelDefault(mKernel_clip_vec[seq_idx], mGwsClipVec[seq_idx], mLwsClipVec[seq_idx],
                           mOpenCLBackend->getOpenCLRuntime(), &event6);
        executeTime += runtime->getEventTime(event6);
    }
    return executeTime;
}

int AttentionBufExecution::measureExecuteTime() {
    return getExecuteTime();
}

ErrorCode AttentionBufExecution::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
#ifdef LOG_VERBOSE
    MNN_PRINT("start AttentionBufExecution onExecute !\n");
#endif
    // A shared layer must not touch the bookkeeping: the owning layer already sized the buffers
    // and applied Remove, and repeating it would re-trim the rows this layer is about to read.
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    if (nullptr != sequence && !mIsKVShared) {
        int kvInputLen = inputs[1]->shape()[1];
        ErrorCode code = mKVStorage->prepare(sequence, kvInputLen);
        if (NO_ERROR != code) {
            return code;
        }
    }
    UpdateArgs(inputs, outputs);
#ifdef ENABLE_OPENCL_TIME_PROFILER
    if (mFlashPrefill) {
        cl::Event event0, event1, event2;
        if (!mIsKVShared) {
            run3DKernelDefault(mKernel_rearrange, mGlobalWorkSizeRearrg, mLocalWorkSizeRearrg,
                               mOpenCLBackend->getOpenCLRuntime(), &event0);
            mOpenCLBackend->getOpenCLRuntime()->pushEvent({"rearrange_k", event0});
            run3DKernelDefault(mKernel_rearrangeV, mGlobalWorkSizeRearrgV, mLocalWorkSizeRearrgV,
                               mOpenCLBackend->getOpenCLRuntime(), &event1);
            mOpenCLBackend->getOpenCLRuntime()->pushEvent({"rearrange_v", event1});
        }
        runKernel2D(mKernel_fa, mGlobalWorkSizeFa, mLocalWorkSizeFa, mOpenCLBackend->getOpenCLRuntime(), &event2);
        mOpenCLBackend->getOpenCLRuntime()->pushEvent({"flash_attention_prefill", event2});
    } else if (mLongPrefill) {
        int seq_idx = 0;
        cl::Event event0, event1, event2, event3, event4, event5, event6;
        run3DKernelDefault(mKernel_rearrange_vec[seq_idx], mGwsRearrgVec[seq_idx], mLwsRearrgVec[seq_idx],
                           mOpenCLBackend->getOpenCLRuntime(), &event0);
        mOpenCLBackend->getOpenCLRuntime()->pushEvent({"rearrange_qkv", event0});
        if (mHasMask) {
            run3DKernelDefault(mKernel_mask_vec[seq_idx], mGwsMaskVec[seq_idx], mLwsMaskVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event1);
            mOpenCLBackend->getOpenCLRuntime()->pushEvent({"rearrange_mask", event1});
        }
        for (int seq_idx = 0; seq_idx < mQseqSplitNum; seq_idx++) {
            run3DKernelDefault(mKernel_qk_vec[seq_idx], mGwsQkVec[seq_idx], mLwsQkVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event2);
            mOpenCLBackend->getOpenCLRuntime()->pushEvent({"matmul_qk_div_mask", event2});
            run3DKernelDefault(mKernel_softmax_vec[seq_idx], mGwsSoftMaxVec[seq_idx], mLwsSoftMaxVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event3);
            mOpenCLBackend->getOpenCLRuntime()->pushEvent({"softmax", event3});
            run3DKernelDefault(mKernel_trans_vec[seq_idx], mGwsTransVec[seq_idx], mLwsTransVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event4);
            mOpenCLBackend->getOpenCLRuntime()->pushEvent({"transpose_softmax", event4});
            run3DKernelDefault(mKernel_qkv_vec[seq_idx], mGwsQkvVec[seq_idx], mLwsQkvVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime(), &event5);
            mOpenCLBackend->getOpenCLRuntime()->pushEvent({"matmul_qkv", event5});
        }
        seq_idx = 0;
        run3DKernelDefault(mKernel_clip_vec[seq_idx], mGwsClipVec[seq_idx], mLwsClipVec[seq_idx],
                           mOpenCLBackend->getOpenCLRuntime(), &event6);
        mOpenCLBackend->getOpenCLRuntime()->pushEvent({"rearrange_output", event6});
    } else {
        // Decode -- flash decoding, the only remaining non-prefill path. The kv rearrange is folded
        // into the partial kernel, so there is nothing to launch before it.
        cl::Event e2, e3;
        runKernel2D(mKernel_fdPartial, mGwsFdPartial, mLwsFdPartial, mOpenCLBackend->getOpenCLRuntime(), &e2);
        mOpenCLBackend->getOpenCLRuntime()->pushEvent({"flash_decode_partial", e2});
        runKernel2D(mKernel_fdReduce, mGwsFdReduce, mLwsFdReduce, mOpenCLBackend->getOpenCLRuntime(), &e3);
        mOpenCLBackend->getOpenCLRuntime()->pushEvent({"flash_decode_reduce", e3});
    }
#else
    if (mOpenCLBackend->isUseRecordQueue()) {
        mOpenCLBackend->addRecord(mRecording, mOpRecordUpdateInfo);
        if (nullptr != sequence && !mIsKVShared) {
            mKVStorage->commit();
        }
#ifdef LOG_VERBOSE
        MNN_PRINT("End AttentionBufExecution onExecute... \n");
#endif
        return NO_ERROR;
    }

    if (mFlashPrefill) {
        if (!mIsKVShared) {
            run3DKernelDefault(mKernel_rearrange, mGlobalWorkSizeRearrg, mLocalWorkSizeRearrg,
                               mOpenCLBackend->getOpenCLRuntime());
            run3DKernelDefault(mKernel_rearrangeV, mGlobalWorkSizeRearrgV, mLocalWorkSizeRearrgV,
                               mOpenCLBackend->getOpenCLRuntime());
        }
        runKernel2D(mKernel_fa, mGlobalWorkSizeFa, mLocalWorkSizeFa, mOpenCLBackend->getOpenCLRuntime());
    } else if (mLongPrefill) {
        int seq_idx = 0;
        run3DKernelDefault(mKernel_rearrange_vec[seq_idx], mGwsRearrgVec[seq_idx], mLwsRearrgVec[seq_idx],
                           mOpenCLBackend->getOpenCLRuntime());
        if (mHasMask) {
            run3DKernelDefault(mKernel_mask_vec[seq_idx], mGwsMaskVec[seq_idx], mLwsMaskVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime());
        }
        for (int seq_idx = 0; seq_idx < mQseqSplitNum; seq_idx++) {
            run3DKernelDefault(mKernel_qk_vec[seq_idx], mGwsQkVec[seq_idx], mLwsQkVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime());
            run3DKernelDefault(mKernel_softmax_vec[seq_idx], mGwsSoftMaxVec[seq_idx], mLwsSoftMaxVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime());
            run3DKernelDefault(mKernel_trans_vec[seq_idx], mGwsTransVec[seq_idx], mLwsTransVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime());
            run3DKernelDefault(mKernel_qkv_vec[seq_idx], mGwsQkvVec[seq_idx], mLwsQkvVec[seq_idx],
                               mOpenCLBackend->getOpenCLRuntime());
        }
        seq_idx = 0;
        run3DKernelDefault(mKernel_clip_vec[seq_idx], mGwsClipVec[seq_idx], mLwsClipVec[seq_idx],
                           mOpenCLBackend->getOpenCLRuntime());
    } else {
        // Decode -- flash decoding, the only remaining non-prefill path. The kv rearrange is folded
        // into the partial kernel, so there is nothing to launch before it.
        runKernel2D(mKernel_fdPartial, mGwsFdPartial, mLwsFdPartial, mOpenCLBackend->getOpenCLRuntime());
        runKernel2D(mKernel_fdReduce, mGwsFdReduce, mLwsFdReduce, mOpenCLBackend->getOpenCLRuntime());
    }
#endif

    if (nullptr != sequence && !mIsKVShared) {
        mKVStorage->commit();
    }

#ifdef LOG_VERBOSE
    MNN_PRINT("end AttentionBufExecution onExecute !\n");
#endif

    return NO_ERROR;
}

AttentionBufExecution::AttentionBufExecution(const MNN::Op* op, Backend* backend, bool outputC4)
    : CommonExecution(backend, op) {
    mOutputC4 = outputC4;
    mKVCache = op->main_as_AttentionParam()->kv_cache();
    mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
    mMaxWorkGroupSize = static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->MaxWorkGroupSize());
}

void AttentionBufExecution::prebuildOpenCLPrograms(const std::vector<Tensor*>& inputs,
                                                   const std::vector<Tensor*>& outputs) {
    if (inputs.size() < 3 || outputs.empty() || inputs[0]->dimensions() < 4 || inputs[1]->dimensions() < 3) {
        return;
    }
    // onResize rejects a rank-2 mask; nothing to compile for it.
    if (inputs.size() > 3 && inputs[3]->dimensions() == 2) {
        return;
    }
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    const int precision = mOpenCLBackend->getPrecision();
    const int numHead = inputs[0]->length(2);
    const int kvNumHead = inputs[1]->length(2);
    const int headDim = inputs[0]->length(3);
    if (numHead <= 0 || kvNumHead <= 0 || headDim <= 0 || numHead % kvNumHead != 0) {
        return;
    }
    const int groupSize = numHead / kvNumHead;

    runtime->submitPrebuild("attention_long_layout_buf", {}, precision, inputs[0], outputs[0], true);
    runtime->submitPrebuild("attention_kv_rearrange_buf", {}, precision, inputs[0], outputs[0], true);
    if (TensorUtils::getDescribe(inputs[2])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        runtime->submitPrebuild("attention_long_layout_buf", {"-DVALUE_C4"}, precision, inputs[0], outputs[0], true);
        runtime->submitPrebuild("attention_kv_rearrange_buf", {"-DVALUE_C4"}, precision, inputs[0], outputs[0], true);
    }

    mHasSinks = inputs.size() > 4;
    // Same shape-only classification as onResize; the prebuild must compile the same kernel
    // variant the real resize will pick.
    const bool hasMaskInput = inputs.size() > 3;
    const int maskDims = hasMaskInput ? inputs[3]->dimensions() : 0;
    mHasMask = hasMaskInput && maskDims > 2;
    mIsAddMask = mHasMask && inputs[3]->getType() == halide_type_of<float>();
    mCausalLayout = IsAttentionMaskCausal(hasMaskInput, maskDims, mKVCache);
    if (flashPrefillEligible(inputs, outputs)) {
        runtime->submitPrebuild("attention_flash_prefill_buf", flashPrefillBuildOptions(headDim, groupSize),
                                flashPrefillPrecision(), inputs[0], outputs[0], true);
    }

    const int fdWgSize = std::min(kFdChunk, static_cast<int>(mMaxWorkGroupSize));
    std::set<std::string> partialOptions = {
        "-DNUMHEAD_GROUP_SIZE=" + std::to_string(groupSize),
        "-DFD_HEAD_DIM=" + std::to_string(headDim),
        "-DFD_WG_SIZE=" + std::to_string(fdWgSize),
        "-DFD_CHUNK=" + std::to_string(kFdChunk),
    };
    if (mHasSinks) {
        partialOptions.emplace("-DATTENTION_SINKS");
    }
    if (runtime->getGpuType() == MALI) {
        partialOptions.emplace("-DFD_QK_PAIR=1");
    }
    if (mOutputC4) {
        partialOptions.emplace("-DATTENTION_C4");
    }
    if (mHasMask && mIsAddMask) {
        partialOptions.emplace("-DFD_ADD_MASK");
    }
    runtime->submitPrebuild("attention_flash_decode_partial_buf", partialOptions, precision, inputs[0], outputs[0],
                            true);

    std::set<std::string> reduceOptions = {"-DFD_HEAD_DIM=" + std::to_string(headDim),
                                           "-DFD_WG_SIZE=" + std::to_string(fdWgSize)};
    if (mOutputC4) {
        reduceOptions.emplace("-DATTENTION_C4");
    }
    runtime->submitPrebuild("attention_flash_decode_reduce_buf", reduceOptions, precision, inputs[0], outputs[0], true);
}

bool AttentionBufExecution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (nullptr == dst) {
        return true;
    }
    auto param = op->main_as_AttentionParam();
    const bool shared = param->kv_shared_layer_index() >= 0;
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    if (shared && (!sequence || SequenceStatePolicy::fromBackend(bn) != sequence)) {
        return false;
    }
    auto exe = new AttentionBufExecution(op, bn, param->output_c4());
    exe->mIsKVShared = shared;
    *dst = exe;
    return true;
}

class SparseAttentionBufExecution : public CommonExecution {
    struct Cache {
        static constexpr const char* storageType = "MNN.OpenCL.Sparse";
        int length = 0;
        std::shared_ptr<cl::Buffer> tokens;
        int capacity = 0;
        int kvDim = 0;
        size_t elemBytes = 0;
    };

public:
    SparseAttentionBufExecution(const MNN::Op* op, Backend* backend) : CommonExecution(backend, op) {
        mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
        // Keep recorded producers and consumers ordered with our direct kernel submissions.
        mOpenCLBackend->requirePerOpRecording();
        bindSparseAttentionState(mKVCache, backend, op);
    }

    bool onBindState(StateEntry& entry) override { return mKVCache.bindAttentionState(entry); }

    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override {
        if (!dst) {
            return true;
        }
        auto execution = new SparseAttentionBufExecution(op, bn);
        *dst = execution;
        return true;
    }

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        if (outputs.size() != 1 || !validateIndexedSparseAttention(mOp, inputs)) {
            return INPUT_DATA_ERROR;
        }
        if (inputs[0]->length(3) > 1024) {
            return NOT_SUPPORT;
        }
        const bool intMask = inputs[3]->getType().code == halide_type_int;
        if (mKernelsReady && mCachedIntMask == intMask) {
            return NO_ERROR;
        }
        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        std::set<std::string> buildOptions;
        if (intMask) {
            buildOptions.emplace("-DINTEGER_MASK=1");
            buildOptions.emplace("-DMASK_TYPE=int");
        } else {
            buildOptions.emplace("-DINTEGER_MASK=0");
            buildOptions.emplace("-DMASK_TYPE=FLOAT");
        }
        mKernelCopy = runtime->buildKernel("sparse_attention_buf", "sparse_copy", buildOptions, mOpenCLBackend->getPrecision());
        mKernelAppend = runtime->buildKernel("sparse_attention_buf", "sparse_append", buildOptions, mOpenCLBackend->getPrecision());
        mKernelVisible = runtime->buildKernel("sparse_attention_buf", "sparse_visible", buildOptions, mOpenCLBackend->getPrecision());
        mKernelAttention = runtime->buildKernel("sparse_attention_buf", "sparse_attention", buildOptions, mOpenCLBackend->getPrecision());
        if (!mKernelCopy || !mKernelAppend || !mKernelVisible || !mKernelAttention) {
            return NOT_SUPPORT;
        }
        mKernelsReady = true;
        mCachedIntMask = intMask;
        return NO_ERROR;
    }

    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        const int length = inputs[0]->length(1);
        const int heads = inputs[0]->length(2);
        const int headDim = inputs[0]->length(3);
        const int kvHeads = inputs[1]->length(2);
        const int kvDim = kvHeads * headDim;
        const int stride = 2 * kvDim;
        const int rowStride = inputs[4]->length(2);

        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        auto& queue = runtime->commandQueue();
        const size_t elemBytes = runtime->isSupportedFP16() && mOpenCLBackend->getPrecision() != BackendConfig::Precision_High ? 2 : 4;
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

        std::shared_ptr<cl::Buffer> nextTokens = mKVCache->tokens;
        int capacity = differentShape ? 0 : mKVCache->capacity;
        if (!nextTokens || capacity < total || step.hasCompaction() || differentShape) {
            capacity = step.tokenCapacity(capacity, stride);
            cl_int err = CL_SUCCESS;
            nextTokens.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, size_t(capacity) * stride * elemBytes, nullptr, &err));
            if (err != CL_SUCCESS || !nextTokens) {
                return OUT_OF_MEMORY;
            }
            if (retained > 0 && mKVCache->tokens) {
                auto runCopy = [&](int srcTok, int dstTok, int tokCount) {
                    if (err != CL_SUCCESS) {
                        return;
                    }
                    int cnt = tokCount * stride;
                    auto& k = mKernelCopy->get();
                    k.setArg(0, *mKVCache->tokens);
                    k.setArg(1, *nextTokens);
                    k.setArg(2, srcTok * stride);
                    k.setArg(3, dstTok * stride);
                    k.setArg(4, cnt);
                    err = queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(cnt), cl::NullRange);
                };
                step.copyRetained(runCopy);
                if (err != CL_SUCCESS) {
                    return INVALID_VALUE;
                }
            }
        }
        mKVCache->tokens = nextTokens;
        mKVCache->capacity = capacity;
        mKVCache->kvDim = kvDim;
        mKVCache->elemBytes = elemBytes;

        {
            auto& k = mKernelAppend->get();
            k.setArg(0, openCLBuffer(inputs[1]));
            k.setArg(1, openCLBuffer(inputs[2]));
            k.setArg(2, *mKVCache->tokens);
            k.setArg(3, length);
            k.setArg(4, retained);
            k.setArg(5, kvDim);
            k.setArg(6, stride);
            if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(size_t(length) * stride), cl::NullRange) != CL_SUCCESS) {
                return INVALID_VALUE;
            }
        }

        const size_t visBytes = maskMode == 0 ? size_t(length) * total * sizeof(int) : sizeof(int);
        const size_t cntBytes = size_t(length) * sizeof(int);
        if (!mVisibleBuf || mVisibleCap < visBytes) {
            cl_int err = CL_SUCCESS;
            const size_t grown = std::max(visBytes, mVisibleCap + std::max<size_t>(mVisibleCap / 2, 4096));
            mVisibleBuf.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, grown, nullptr, &err));
            if (err != CL_SUCCESS || !mVisibleBuf) {
                return OUT_OF_MEMORY;
            }
            mVisibleCap = grown;
        }
        if (!mCountsBuf || mCountsCap < cntBytes) {
            cl_int err = CL_SUCCESS;
            const size_t grown = std::max(cntBytes, mCountsCap + std::max<size_t>(mCountsCap / 2, 4096));
            mCountsBuf.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, grown, nullptr, &err));
            if (err != CL_SUCCESS || !mCountsBuf) {
                return OUT_OF_MEMORY;
            }
            mCountsCap = grown;
        }

        if (maskMode == 0) {
            auto& k = mKernelVisible->get();
            k.setArg(0, openCLBuffer(inputs[3]));
            k.setArg(1, *mVisibleBuf);
            k.setArg(2, *mCountsBuf);
            k.setArg(3, length);
            k.setArg(4, retained);
            k.setArg(5, total);
            k.setArg(6, maskMode);
            k.setArg(7, maskStride);
            k.setArg(8, maskGap);
            if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(length), cl::NullRange) != CL_SUCCESS) {
                return INVALID_VALUE;
            }
        }

        {
            auto& k = mKernelAttention->get();
            k.setArg(0, openCLBuffer(inputs[0]));
            k.setArg(1, *mKVCache->tokens);
            k.setArg(2, *mVisibleBuf);
            k.setArg(3, *mCountsBuf);
            k.setArg(4, openCLBuffer(inputs[4]));
            k.setArg(5, openCLBuffer(outputs[0]));
            k.setArg(6, length);
            k.setArg(7, heads);
            k.setArg(8, kvHeads);
            k.setArg(9, headDim);
            k.setArg(10, retained);
            k.setArg(11, total);
            k.setArg(12, stride);
            k.setArg(13, maskMode);
            k.setArg(14, rowStride);
            if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(size_t(heads) * 64, length), cl::NDRange(64, 1)) != CL_SUCCESS) {
                return INVALID_VALUE;
            }
        }

        mKVCache.stage(total);
        return NO_ERROR;
    }

private:
    OpenCLBackend* mOpenCLBackend;
    SparseCacheBinding<Cache> mKVCache;
    std::shared_ptr<cl::Buffer> mVisibleBuf;
    std::shared_ptr<cl::Buffer> mCountsBuf;
    size_t mVisibleCap = 0;
    size_t mCountsCap = 0;
    std::shared_ptr<KernelWrap> mKernelCopy;
    std::shared_ptr<KernelWrap> mKernelAppend;
    std::shared_ptr<KernelWrap> mKernelVisible;
    std::shared_ptr<KernelWrap> mKernelAttention;
    bool mKernelsReady = false;
    bool mCachedIntMask = false;
};

class AttentionBufCreator : public OpenCLBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        auto param = op->main_as_AttentionParam();
        if (!param) {
            return nullptr;
        }
        for (int i = 0; i < inputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(inputs[i], false);
        }
        for (int i = 0; i < outputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(outputs[i], false);
        }
        if (param && param->has_token_indices()) {
            if (inputs.size() == 6) {
                return nullptr;
            }
            if (backend->getRuntime()->hint().attention.quantizedKVCache()) {
                MNN_PRINT("Sparse attention: using native KV precision for quantized cache request.\n");
            }
            OPENCL_CREATOR_CHECK(new SparseAttentionBufExecution(op, backend));
        }
        OPENCL_CREATOR_CHECK(new AttentionBufExecution(op, backend, param->output_c4()));
    }
};
REGISTER_OPENCL_OP_CREATOR_TRANSFORMER(AttentionBufCreator, OpType_Attention, BUFFER);

} // namespace OpenCL
} // namespace MNN
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
