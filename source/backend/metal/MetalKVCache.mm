//
//  MetalKVCache.mm
//  MNN
//
//  Created by MNN on 2025/12/04.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#import "backend/metal/MetalBackend.hpp"
#import "backend/metal/MNNMetalContext.h"
#import "core/TensorUtils.hpp"
#import "MetalKVCache.hpp"
#import "MetalExecution.hpp"
#include <algorithm>
#include <memory>
#include <new>

namespace MNN {

namespace {
// Own the standalone buffer while keeping the deviceId format expected by MetalBackend.
class KVMemObj final : public Backend::MemObj {
public:
    explicit KVMemObj(id<MTLBuffer> buffer) : mBuffer(buffer) {}
    MemChunk chunk() override {
        return MemChunk(&mBuffer, 0);
    }

private:
    MetalRuntimeAllocator::MetalBufferAlloc mBuffer;
};

std::unique_ptr<Tensor> allocateKVBuffer(MetalBackend* backend, id<MTLDevice> device,
                                        const std::vector<int>& shape) {
    std::unique_ptr<Tensor> tensor(Tensor::createDevice<int8_t>(shape));
    const size_t size = backend->getTensorSizeInBytes(tensor.get());
    if (size == 0) {
        return nullptr;
    }
    auto buffer = [device newBufferWithLength:size options:MTLCPUCacheModeDefaultCache];
    if (buffer == nil && backend->getRuntime()->hint().weightMemoryPath.empty()) {
        // Drop pool ownership only for whole free chunks; a pending command buffer
        // retains the underlying MTLBuffer. Do not trim an mmap-backed weight pool
        // here, since dropping its ownership can also unmap the backing storage.
        auto pool = backend->getStaticBufferPool();
        const size_t before = pool->totalSize();
        pool->release(false);
        if (pool->totalSize() < before) {
            buffer = [device newBufferWithLength:size options:MTLCPUCacheModeDefaultCache];
        }
    }
    if (buffer == nil) {
        MNN_ERROR("MNN::Metal: OUT_OF_MEMORY allocating kv cache of %zu bytes\n", size);
        return nullptr;
    }
    auto mem = new KVMemObj(buffer);
    auto desc = TensorUtils::getDescribeOrigin(tensor.get());
    tensor->buffer().device = reinterpret_cast<uint64_t>(mem->chunk().first);
    desc->offset = 0;
    desc->mem = mem;
    desc->setBackend(backend);
    return tensor;
}

// Prefix files are only read during onAlloc; close them on every exit path, failures included.
struct ScopedPrefixFile {
    file_t fd;
    explicit ScopedPrefixFile(const std::string& path) : fd(MNNOpenFile(path.c_str(), MNN_FILE_READ | MNN_FILE_WRITE)) {
        if (fd == INVALID_FILE) {
            MNN_PRINT("Failed to open the file: %s\n", path.c_str());
        }
    }
    ~ScopedPrefixFile() {
        if (fd != INVALID_FILE) {
            MNNCloseFile(fd);
        }
    }
    ScopedPrefixFile(const ScopedPrefixFile&) = delete;
    ScopedPrefixFile& operator=(const ScopedPrefixFile&) = delete;
};
} // namespace

int MetalKVCache::keyBytes() const {
    if (mQuantKey || mFp8KV) {
        return 1;
    }
    return static_cast<MetalBackend *>(mBackend)->useFp16InsteadFp32() ? 2 : 4;
}

int MetalKVCache::valueBytes() const {
    if (mQuantValue || mFp8KV) {
        return 1;
    }
    return static_cast<MetalBackend *>(mBackend)->useFp16InsteadFp32() ? 2 : 4;
}

void MetalKVCache::addReplayUser(MetalExecution* execution) {
    mReplayUsers.emplace_back(execution);
}

void MetalKVCache::removeReplayUser(MetalExecution* execution) {
    auto iter = std::find(mReplayUsers.begin(), mReplayUsers.end(), execution);
    if (iter != mReplayUsers.end()) {
        mReplayUsers.erase(iter);
    }
}

void MetalKVCache::invalidateReplay() {
    for (auto execution : mReplayUsers) {
        execution->invalidateReplay();
    }
}

void MetalKVCache::onResize(int kv_num_head, int head_dim) {
    mKvNumHead = kv_num_head;
    mHeadDim = head_dim;
}

KVBackendTraits MetalKVCache::traits() const {
    KVBackendTraits t;
    t.align = kAlignment;
    t.supportsCapacityHint = !mFiles.mapped && mFiles.cacheDir.empty();
    t.prefixDir = &mFiles.prefixDir;
    return t;
}

bool MetalKVCache::isAllocated() const {
    if (mFiles.mapped) {
        return nil != mKeyBuffer && nil != mValueBuffer;
    }
    return nullptr != mPastKey && nullptr != mPastValue;
}

size_t MetalKVCache::physicalCapacity() const {
    return isAllocated() ? static_cast<size_t>(mMaxLength) : 0;
}

ErrorCode MetalKVCache::loadPrefix(const std::string& keyPath, const std::string& valuePath, size_t diskSeqLen,
                                          size_t targetCapacity, void* ctx) {
    (void)ctx;
    auto mtbn = static_cast<MetalBackend *>(mBackend);
    // On-disk prefix caches are always stored unquantized.
    const int keyByte = mtbn->useFp16InsteadFp32() ? 2 : 4;
    const int valueByte = keyByte;

    ScopedPrefixFile oldKeyFile(keyPath), oldValueFile(valuePath);
    if (oldKeyFile.fd == INVALID_FILE || oldValueFile.fd == INVALID_FILE) {
        return FILE_OPEN_FAILED;
    }

    auto oldKeySize = MNNGetFileSize(oldKeyFile.fd);
    auto oldValueSize = MNNGetFileSize(oldValueFile.fd);
    if (oldKeySize == INVALID_SIZE || oldValueSize == INVALID_SIZE) {
        return FILE_OPEN_FAILED;
    }
    const size_t keyRowBytes = (size_t)mBatch * mKvNumHead * mHeadDim * keyByte;
    const size_t valueRowBytes = (size_t)mBatch * mKvNumHead * mHeadDim * valueByte;
    size_t oldKeyMaxLength = oldKeySize / keyRowBytes;
    size_t oldValueMaxLength = oldValueSize / valueRowBytes;
    size_t oldMaxLength = ALIMIN(oldKeyMaxLength, oldValueMaxLength);
    if (oldMaxLength < diskSeqLen) {
        MNN_ERROR("[Error]: Kvcache in disk size smaller than saved lengthInDiskToload:%d\n", (int)diskSeqLen);
        return INPUT_DATA_ERROR;
    }

    clear(nullptr);
    mQuantKey = false;
    mQuantValue = false;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    mFp8KV = false;
#endif
    mMaxLength = static_cast<int>(std::max(targetCapacity, oldMaxLength));
    mCurrentKeySize = ALIMAX((size_t)mBatch * mKvNumHead * mMaxLength * mHeadDim * keyByte, (size_t)oldKeySize);
    mCurrentValueSize = ALIMAX((size_t)mBatch * mKvNumHead * mMaxLength * mHeadDim * valueByte, (size_t)oldValueSize);

    auto code = mFiles.create();
    if (code != NO_ERROR) {
        clear(nullptr);
        return code;
    }
    code = mFiles.resize(mCurrentKeySize, mCurrentValueSize);
    if (code != NO_ERROR) {
        clear(nullptr);
        return code;
    }
    code = expandKVCacheInDisk(oldKeySize, oldValueSize, mCurrentKeySize, mCurrentValueSize, (int)diskSeqLen, true,
                               (int)oldMaxLength, oldKeyFile.fd, oldValueFile.fd);
    if (code != NO_ERROR) {
        clear(nullptr);
        mCurrentKeySize = 0;
        mCurrentValueSize = 0;
        return code;
    }

    mFiles.mapped = true;
    return NO_ERROR;
}

ErrorCode MetalKVCache::allocate(size_t targetCapacity, void* ctx) {
    (void)ctx;
    auto mtbn = static_cast<MetalBackend *>(mBackend);
    auto context = (__bridge MNNMetalContext *)mtbn->context();
    const bool useDisk = mFiles.useDisk();
    if (!useDisk && mKVQuantParameter &&
        ((mWantQuantKey && mKVQuantParameter->kScale == 0.0f) ||
         (mWantQuantValue && mKVQuantParameter->vScale == 0.0f))) {
        MNN_ERROR("MNN::Metal Attention: mixing static and dynamic KV cache quantization is not supported.\n");
        return NOT_SUPPORT;
    }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    // A fresh allocation may switch between a floating-point disk prefix and in-memory E4M3.
    const bool prevFp8KV = mFp8KV;
    mFp8KV = !useDisk && mWantFp8KV;
#endif
    const bool prevQuantKey = mQuantKey;
    const bool prevQuantValue = mQuantValue;
    mQuantKey = !useDisk && mWantQuantKey;
    mQuantValue = !useDisk && mWantQuantValue;
    int keyByte = keyBytes();
    int valueByte = valueBytes();

    const int prevMaxLength = mMaxLength;
    const size_t prevKeySize = mCurrentKeySize;
    const size_t prevValueSize = mCurrentValueSize;

    mMaxLength = static_cast<int>(targetCapacity);
    size_t totalSize = (size_t)mBatch * mKvNumHead * mMaxLength * mHeadDim * keyByte;
    size_t valueTotalSize = (size_t)mBatch * mKvNumHead * mMaxLength * mHeadDim * valueByte;
    mCurrentKeySize = totalSize;
    mCurrentValueSize = valueTotalSize;

    if (useDisk) {
        auto abortAlloc = [&]() {
            clear(nullptr);
            mCurrentKeySize = 0;
            mCurrentValueSize = 0;
        };
        auto code = mFiles.create();
        if (code != NO_ERROR) {
            abortAlloc();
            return code;
        }
        code = mFiles.resize(totalSize, valueTotalSize);
        if (code != NO_ERROR) {
            abortAlloc();
            return code;
        }
        code = mFiles.map(totalSize, valueTotalSize);
        if (code != NO_ERROR) {
            abortAlloc();
            return code;
        }
        mFiles.mapped = true;
        mKeyBuffer = [[context device] newBufferWithBytesNoCopy:mFiles.key length:totalSize options:MTLResourceStorageModeShared deallocator:nil];
        if (nil == mKeyBuffer) {
            MNN_ERROR("MNN::Metal: OUT_OF_MEMORY wrapping on-disk kv cache of %zu bytes\n", totalSize);
            abortAlloc();
            return OUT_OF_MEMORY;
        }
        mValueBuffer = [[context device] newBufferWithBytesNoCopy:mFiles.value length:valueTotalSize options:MTLResourceStorageModeShared deallocator:nil];
        if (nil == mValueBuffer) {
            MNN_ERROR("MNN::Metal: OUT_OF_MEMORY wrapping on-disk kv cache of %zu bytes\n", valueTotalSize);
            abortAlloc();
            return OUT_OF_MEMORY;
        }
        if (useDynamicScaleBuffer()) {
            int scaleByte = mtbn->useFp16InsteadFp32() ? 2 : 4;
            const size_t scaleBytes = (size_t)mBatch * mMaxLength * scaleByte * 2;
            mKScaleBuffer = [[context device] newBufferWithLength:scaleBytes options:MTLResourceStorageModeShared];
            if (nil == mKScaleBuffer) {
                MNN_ERROR("MNN::Metal: OUT_OF_MEMORY allocating kv scale buffers for %d tokens\n", mMaxLength);
                abortAlloc();
                return OUT_OF_MEMORY;
            }
            mVScaleBuffer = [[context device] newBufferWithLength:scaleBytes options:MTLResourceStorageModeShared];
            if (nil == mVScaleBuffer) {
                MNN_ERROR("MNN::Metal: OUT_OF_MEMORY allocating kv scale buffers for %d tokens\n", mMaxLength);
                abortAlloc();
                return OUT_OF_MEMORY;
            }
            ::memset([mKScaleBuffer contents], 0, scaleBytes);
            ::memset([mVScaleBuffer contents], 0, scaleBytes);
        } else {
            mKScaleBuffer = nil;
            mVScaleBuffer = nil;
        }
        ::memset((uint8_t*)[mKeyBuffer contents], 0, totalSize);
        ::memset((uint8_t*)[mValueBuffer contents], 0, valueTotalSize);
    } else {
        auto new_key = allocateKVBuffer(mtbn, [context device], {mMaxLength, mBatch * mKvNumHead, mHeadDim * keyByte});
        auto new_value = new_key
            ? allocateKVBuffer(mtbn, [context device], {mMaxLength, mBatch * mKvNumHead, mHeadDim * valueByte})
            : nullptr;
        if (!new_value) {
            mMaxLength = prevMaxLength;
            mCurrentKeySize = prevKeySize;
            mCurrentValueSize = prevValueSize;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
            mFp8KV = prevFp8KV;
#endif
            mQuantKey = prevQuantKey;
            mQuantValue = prevQuantValue;
            return OUT_OF_MEMORY;
        }
        auto newKeyBuf = MetalBackend::getBuffer(new_key.get());
        ::memset((uint8_t*)[newKeyBuf.first contents] + newKeyBuf.second, 0, mCurrentKeySize);
        auto newValueBuf = MetalBackend::getBuffer(new_value.get());
        ::memset((uint8_t*)[newValueBuf.first contents] + newValueBuf.second, 0, mCurrentValueSize);

        id<MTLBuffer> newKScale = nil, newVScale = nil;
        if (useDynamicScaleBuffer()) {
            int scaleByte = mtbn->useFp16InsteadFp32() ? 2 : 4;
            const size_t scaleBytes = (size_t)mBatch * mMaxLength * scaleByte * 2;
            newKScale = [[context device] newBufferWithLength:scaleBytes options:MTLResourceStorageModeShared];
            if (newKScale != nil) {
                newVScale = [[context device] newBufferWithLength:scaleBytes options:MTLResourceStorageModeShared];
            }
            if (newVScale == nil) {
                MNN_ERROR("MNN::Metal: OUT_OF_MEMORY allocating kv scale buffers for %d tokens, keep old cache\n", mMaxLength);
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
                mFp8KV = prevFp8KV;
#endif
                mQuantKey = prevQuantKey;
                mQuantValue = prevQuantValue;
                mMaxLength = prevMaxLength;
                mCurrentKeySize = prevKeySize;
                mCurrentValueSize = prevValueSize;
                return OUT_OF_MEMORY;
            }
            ::memset([newKScale contents], 0, scaleBytes);
            ::memset([newVScale contents], 0, scaleBytes);
        }
        mPastKey.reset(new_key.release());
        mPastValue.reset(new_value.release());
        mKScaleBuffer = newKScale;
        mVScaleBuffer = newVScale;
    }
    invalidateReplay();
    return NO_ERROR;
}

ErrorCode MetalKVCache::growAndCompact(size_t targetCapacity, size_t baseLength,
                                              const std::vector<ReserveSpan>& spans, void* ctx) {
    int keyByte = keyBytes();
    int valueByte = valueBytes();

    // Copy all previously valid rows (including tail spans) before compacting in the new buffer.
    size_t copyLen = KVCache::logicalLength();
    for (const auto& span : spans) {
        copyLen = std::max(copyLen, span.srcBegin + span.length);
    }
    copyLen = std::min(copyLen, static_cast<size_t>(mMaxLength));
    const bool needCopy = copyLen > 0;
    const size_t oldKeyCopyBytes = (size_t)mBatch * mKvNumHead * copyLen * mHeadDim * keyByte;

    const auto oldKeyTotalSize = mCurrentKeySize;
    const auto oldValueTotalSize = mCurrentValueSize;
    const auto oldMaxLength = mMaxLength;
    mMaxLength = static_cast<int>(targetCapacity);
    mCurrentKeySize = (size_t)mBatch * mKvNumHead * mMaxLength * mHeadDim * keyByte;
    mCurrentValueSize = (size_t)mBatch * mKvNumHead * mMaxLength * mHeadDim * valueByte;

    auto rollback = [&]() {
        mMaxLength = oldMaxLength;
        mCurrentKeySize = oldKeyTotalSize;
        mCurrentValueSize = oldValueTotalSize;
    };

    if (mFiles.mapped) {
        auto code = expandKVCacheInDisk(oldKeyTotalSize, oldValueTotalSize, mCurrentKeySize, mCurrentValueSize,
                                        static_cast<int>(copyLen), needCopy, oldMaxLength);
        if (code != NO_ERROR) {
            rollback();
            return code;
        }
    } else if (!expandKVCacheInMem(oldKeyCopyBytes, static_cast<int>(copyLen), needCopy, oldMaxLength)) {
        rollback();
        return OUT_OF_MEMORY;
    }

    invalidateReplay();
    if (!spans.empty()) {
        return compactOutOfPlace(baseLength, spans, ctx);
    }
    return NO_ERROR;
}

ErrorCode MetalKVCache::compactInPlace(const std::vector<ReserveSpan>& spans, void* ctx) {
    (void)ctx;
    if (spans.empty()) {
        return NO_ERROR;
    }
    auto mtbn = static_cast<MetalBackend *>(mBackend);
    int keyByte = keyBytes();
    int valueByte = valueBytes();

    int8_t* key_ptr = nullptr;
    int8_t* value_ptr = nullptr;
    if (mFiles.mapped) {
        key_ptr = mFiles.key;
        value_ptr = mFiles.value;
        if (key_ptr == nullptr || value_ptr == nullptr) {
            return OUT_OF_MEMORY;
        }
    } else {
        auto keyBuf = MetalBackend::getBuffer(mPastKey.get());
        key_ptr = (int8_t*)[keyBuf.first contents] + keyBuf.second;
        auto valueBuf = MetalBackend::getBuffer(mPastValue.get());
        value_ptr = (int8_t*)[valueBuf.first contents] + valueBuf.second;
    }

    const size_t keyStep = (size_t)mBatch * mKvNumHead * mHeadDim * keyByte;
    const size_t valueStep = (size_t)mBatch * mKvNumHead * mHeadDim * valueByte;
    const int scaleByte = mtbn->useFp16InsteadFp32() ? 2 : 4;
    const size_t kScaleStep = (size_t)mBatch * 2 * scaleByte;
    const size_t vScalePair = (size_t)2 * scaleByte;
    auto* k_scale_bytes = mKScaleBuffer != nil ? (uint8_t*)[mKScaleBuffer contents] : nullptr;
    auto* v_scale_bytes = mVScaleBuffer != nil ? (uint8_t*)[mVScaleBuffer contents] : nullptr;

    for (const auto& span : spans) {
        if (span.srcBegin == span.dstBegin) {
            continue;
        }
        for (size_t i = 0; i < span.length; ++i) {
            ::memcpy(key_ptr + (span.dstBegin + i) * keyStep, key_ptr + (span.srcBegin + i) * keyStep, keyStep);
            ::memcpy(value_ptr + (span.dstBegin + i) * valueStep, value_ptr + (span.srcBegin + i) * valueStep,
                     valueStep);
            if (k_scale_bytes != nullptr && v_scale_bytes != nullptr) {
                ::memcpy(k_scale_bytes + (span.dstBegin + i) * kScaleStep,
                         k_scale_bytes + (span.srcBegin + i) * kScaleStep, kScaleStep);
                for (int b = 0; b < mBatch; ++b) {
                    const size_t batchBase = (size_t)b * mMaxLength;
                    ::memcpy(v_scale_bytes + (batchBase + span.dstBegin + i) * vScalePair,
                             v_scale_bytes + (batchBase + span.srcBegin + i) * vScalePair, vScalePair);
                }
            }
        }
    }
    return NO_ERROR;
}

ErrorCode MetalKVCache::compactOutOfPlace(size_t baseLength, const std::vector<ReserveSpan>& spans,
                                                 void* ctx) {
    (void)baseLength;
    (void)ctx;
    if (spans.empty()) {
        return NO_ERROR;
    }
    auto mtbn = static_cast<MetalBackend *>(mBackend);
    int keyByte = keyBytes();
    int valueByte = valueBytes();

    int8_t* key_ptr = nullptr;
    int8_t* value_ptr = nullptr;
    if (mFiles.mapped) {
        key_ptr = mFiles.key;
        value_ptr = mFiles.value;
        if (key_ptr == nullptr || value_ptr == nullptr) {
            return OUT_OF_MEMORY;
        }
    } else {
        auto keyBuf = MetalBackend::getBuffer(mPastKey.get());
        key_ptr = (int8_t*)[keyBuf.first contents] + keyBuf.second;
        auto valueBuf = MetalBackend::getBuffer(mPastValue.get());
        value_ptr = (int8_t*)[valueBuf.first contents] + valueBuf.second;
    }

    size_t totalRows = 0;
    for (const auto& span : spans) {
        totalRows += span.length;
    }
    const size_t keyStep = (size_t)mBatch * mKvNumHead * mHeadDim * keyByte;
    const size_t valueStep = (size_t)mBatch * mKvNumHead * mHeadDim * valueByte;
    std::vector<int8_t> tmpK(totalRows * keyStep);
    std::vector<int8_t> tmpV(totalRows * valueStep);

    const int scaleByte = mtbn->useFp16InsteadFp32() ? 2 : 4;
    const size_t kScaleStep = (size_t)mBatch * 2 * scaleByte;
    const size_t vScalePair = (size_t)2 * scaleByte;
    auto* k_scale_bytes = mKScaleBuffer != nil ? (uint8_t*)[mKScaleBuffer contents] : nullptr;
    auto* v_scale_bytes = mVScaleBuffer != nil ? (uint8_t*)[mVScaleBuffer contents] : nullptr;
    std::vector<uint8_t> tmpKS;
    std::vector<uint8_t> tmpVS;
    if (k_scale_bytes != nullptr && v_scale_bytes != nullptr) {
        tmpKS.resize(totalRows * kScaleStep);
        tmpVS.resize(totalRows * (size_t)mBatch * vScalePair);
    }

    size_t staged = 0;
    for (const auto& span : spans) {
        for (size_t i = 0; i < span.length; ++i, ++staged) {
            ::memcpy(tmpK.data() + staged * keyStep, key_ptr + (span.srcBegin + i) * keyStep, keyStep);
            ::memcpy(tmpV.data() + staged * valueStep, value_ptr + (span.srcBegin + i) * valueStep, valueStep);
            if (!tmpKS.empty()) {
                ::memcpy(tmpKS.data() + staged * kScaleStep, k_scale_bytes + (span.srcBegin + i) * kScaleStep,
                         kScaleStep);
                for (int b = 0; b < mBatch; ++b) {
                    const size_t batchBase = (size_t)b * mMaxLength;
                    ::memcpy(tmpVS.data() + (staged * (size_t)mBatch + (size_t)b) * vScalePair,
                             v_scale_bytes + (batchBase + span.srcBegin + i) * vScalePair, vScalePair);
                }
            }
        }
    }

    staged = 0;
    for (const auto& span : spans) {
        for (size_t i = 0; i < span.length; ++i, ++staged) {
            ::memcpy(key_ptr + (span.dstBegin + i) * keyStep, tmpK.data() + staged * keyStep, keyStep);
            ::memcpy(value_ptr + (span.dstBegin + i) * valueStep, tmpV.data() + staged * valueStep, valueStep);
            if (!tmpKS.empty()) {
                ::memcpy(k_scale_bytes + (span.dstBegin + i) * kScaleStep, tmpKS.data() + staged * kScaleStep,
                         kScaleStep);
                for (int b = 0; b < mBatch; ++b) {
                    const size_t batchBase = (size_t)b * mMaxLength;
                    ::memcpy(v_scale_bytes + (batchBase + span.dstBegin + i) * vScalePair,
                             tmpVS.data() + (staged * (size_t)mBatch + (size_t)b) * vScalePair, vScalePair);
                }
            }
        }
    }
    return NO_ERROR;
}

bool MetalKVCache::expandKVCacheInMem(size_t oldSize, int copy_len, bool need_copy, int oldMaxLength) {
    auto mtbn = static_cast<MetalBackend *>(mBackend);
    int keyByte = keyBytes();
    int valueByte = valueBytes();
    auto context = (__bridge MNNMetalContext *)mtbn->context();
    auto new_key = allocateKVBuffer(mtbn, [context device], {mMaxLength, mBatch * mKvNumHead, mHeadDim * keyByte});
    if (!new_key) {
        return false;
    }
    auto new_value = allocateKVBuffer(mtbn, [context device], {mMaxLength, mBatch * mKvNumHead, mHeadDim * valueByte});
    if (!new_value) {
        return false;
    }
    auto newKeyBuf = MetalBackend::getBuffer(new_key.get());
    auto newValueBuf = MetalBackend::getBuffer(new_value.get());

    // memset for qkv matmul mad, in case dirty data
    auto new_key_ptr = (uint8_t*)[newKeyBuf.first contents] + newKeyBuf.second;
    ::memset(new_key_ptr, 0, (size_t)mBatch * mMaxLength * mKvNumHead * mHeadDim * keyByte);

    auto new_value_ptr = (uint8_t*)[newValueBuf.first contents] + newValueBuf.second;
    ::memset(new_value_ptr, 0, (size_t)mBatch * mMaxLength * mKvNumHead * mHeadDim * valueByte);

    if (need_copy) {
        auto keyBuf = MetalBackend::getBuffer(mPastKey.get());
        auto key_ptr = (uint8_t*)[keyBuf.first contents] + keyBuf.second;
        ::memcpy(new_key_ptr, key_ptr, oldSize);

        auto valueBuf = MetalBackend::getBuffer(mPastValue.get());
        auto value_ptr = (uint8_t*)[valueBuf.first contents] + valueBuf.second;
        ::memcpy(new_value_ptr, value_ptr, (size_t)mBatch * copy_len * mKvNumHead * mHeadDim * valueByte);
    }

    id<MTLBuffer> newKScale = nil, newVScale = nil;
    if (useDynamicScaleBuffer()) {
        int scaleByte = mtbn->useFp16InsteadFp32() ? 2 : 4;
        const size_t scaleBytes = (size_t)mBatch * mMaxLength * scaleByte * 2;
        newKScale = [[context device] newBufferWithLength:scaleBytes options:MTLResourceStorageModeShared];
        if (newKScale != nil) {
            newVScale = [[context device] newBufferWithLength:scaleBytes options:MTLResourceStorageModeShared];
        }
        if (newVScale == nil) {
            MNN_ERROR("MNN::Metal: OUT_OF_MEMORY expanding kv scale to %d, keep old cache\n", mMaxLength);
            return false;
        }
        // Zero before the copy so the grown tail past copy_len is not left
        // uninitialized (padded tokens must dequantize to 0, see onAlloc).
        ::memset([newKScale contents], 0, scaleBytes);
        ::memset([newVScale contents], 0, scaleBytes);
        if (need_copy && mKScaleBuffer != nil) {
            ::memcpy([newKScale contents], [mKScaleBuffer contents], (size_t)mBatch * copy_len * scaleByte * 2);
            for (int b = 0; b < mBatch; ++b) {
                ::memcpy((uint8_t*)[newVScale contents] + (size_t)b * mMaxLength * scaleByte * 2,
                         (const uint8_t*)[mVScaleBuffer contents] + (size_t)b * oldMaxLength * scaleByte * 2,
                         (size_t)copy_len * scaleByte * 2);
            }
        }
    }
    mPastKey.reset(new_key.release());
    mPastValue.reset(new_value.release());
    mKScaleBuffer = newKScale;
    mVScaleBuffer = newVScale;
    return true;
}

ErrorCode MetalKVCache::expandKVCacheInDisk(size_t oldKeySize, size_t oldValueSize, size_t curKeySize,
                                                   size_t curValueSize, int copy_len, bool need_copy,
                                                   int oldMaxLength, file_t specKeyFile, file_t specValueFile) {
    auto mtbn = static_cast<MetalBackend *>(mBackend);
    auto context = (__bridge MNNMetalContext *)mtbn->context();

    auto code = mFiles.map(oldKeySize, oldValueSize, specKeyFile, specValueFile);
    if (code != NO_ERROR) {
        mKeyBuffer = nil;
        mValueBuffer = nil;
        return code;
    }
    std::unique_ptr<int8_t[]> prevKey, prevValue;
    if (need_copy) {
        prevKey.reset(new (std::nothrow) int8_t[oldKeySize]);
        prevValue.reset(new (std::nothrow) int8_t[oldValueSize]);
        if (nullptr == prevKey.get() || nullptr == prevValue.get()) {
            MNN_ERROR("MNN::Metal: OUT_OF_MEMORY backing up kv cache of %zu bytes\n", oldKeySize);
            mFiles.unmap(oldKeySize, oldValueSize);
            mKeyBuffer = nil;
            mValueBuffer = nil;
            return OUT_OF_MEMORY;
        }
        ::memcpy(prevKey.get(),   mFiles.key,   oldKeySize);
        ::memcpy(prevValue.get(), mFiles.value, oldValueSize);
    }

    mFiles.unmap(oldKeySize, oldValueSize);
    code = mFiles.resize(curKeySize, curValueSize);
    if (code != NO_ERROR) {
        mKeyBuffer = nil;
        mValueBuffer = nil;
        return code;
    }
    code = mFiles.map(curKeySize, curValueSize);
    if (code != NO_ERROR) {
        // The mapping helper already unmapped the half pair; drop the wrappers
        // here so no caller can encode against a stale MTLBuffer.
        mKeyBuffer = nil;
        mValueBuffer = nil;
        return code;
    }

    // reset id<MTLBuffer>: build every replacement first and only publish the
    // ones that exist; a nil buffer must never be handed to the shaders.
    auto newKeyBuffer = [[context device] newBufferWithBytesNoCopy:mFiles.key length:curKeySize options:MTLResourceStorageModeShared  deallocator:nil];
    if (nil == newKeyBuffer) {
        MNN_ERROR("MNN::Metal: OUT_OF_MEMORY expanding on-disk kv cache to %zu bytes\n", curKeySize);
        mFiles.unmap(curKeySize, curValueSize);
        mKeyBuffer = nil;
        mValueBuffer = nil;
        return OUT_OF_MEMORY;
    }
    auto newValueBuffer = [[context device] newBufferWithBytesNoCopy:mFiles.value length:curValueSize options:MTLResourceStorageModeShared  deallocator:nil];
    if (nil == newValueBuffer) {
        MNN_ERROR("MNN::Metal: OUT_OF_MEMORY expanding on-disk kv cache to %zu bytes\n", curValueSize);
        mFiles.unmap(curKeySize, curValueSize);
        mKeyBuffer = nil;
        mValueBuffer = nil;
        return OUT_OF_MEMORY;
    }
    id<MTLBuffer> newKScale = nil, newVScale = nil;
    if (useDynamicScaleBuffer()) {
        int scaleByte = mtbn->useFp16InsteadFp32() ? 2 : 4;
        const size_t scaleBytes = (size_t)mBatch * mMaxLength * scaleByte * 2;
        newKScale = [[context device] newBufferWithLength:scaleBytes options:MTLResourceStorageModeShared];
        newVScale = [[context device] newBufferWithLength:scaleBytes options:MTLResourceStorageModeShared];
        if (nil == newKScale || nil == newVScale) {
            MNN_ERROR("MNN::Metal: OUT_OF_MEMORY expanding on-disk kv scale to %d tokens\n", mMaxLength);
            mFiles.unmap(curKeySize, curValueSize);
            mKeyBuffer = nil;
            mValueBuffer = nil;
            return OUT_OF_MEMORY;
        }
    }
    mKeyBuffer   = newKeyBuffer;
    mValueBuffer = newValueBuffer;

    if (useDynamicScaleBuffer()) {
        int scaleByte = mtbn->useFp16InsteadFp32() ? 2 : 4;
        const size_t scaleBytes = (size_t)mBatch * mMaxLength * scaleByte * 2;
        // Zero before the copy so the grown tail past copy_len is not left
        // uninitialized (padded tokens must dequantize to 0, see onAlloc).
        ::memset([newKScale contents], 0, scaleBytes);
        ::memset([newVScale contents], 0, scaleBytes);
        if (need_copy && mKScaleBuffer != nil) {
            ::memcpy([newKScale contents], [mKScaleBuffer contents], (size_t)mBatch * copy_len * scaleByte * 2);
            for (int b = 0; b < mBatch; ++b) {
                ::memcpy((uint8_t*)[newVScale contents] + (size_t)b * mMaxLength * scaleByte * 2,
                         (const uint8_t*)[mVScaleBuffer contents] + (size_t)b * oldMaxLength * scaleByte * 2,
                         (size_t)copy_len * scaleByte * 2);
            }
        }
        mKScaleBuffer = newKScale;
        mVScaleBuffer = newVScale;
    } else {
        mKScaleBuffer = nil;
        mVScaleBuffer = nil;
    }

    // Step 3: Move the kvcache from temporary buffers in memory to disk
    memset(mFiles.key, 0, curKeySize);
    memset(mFiles.value, 0, curValueSize);

    if (need_copy) {
        ::memcpy(mFiles.key, prevKey.get(), oldKeySize);
        ::memcpy(mFiles.value, prevValue.get(), oldValueSize);
    }
    return NO_ERROR;
}

void MetalKVCache::clear(void* ctx) {
    (void)ctx;
    invalidateReplay();
    if (mFiles.mapped) {
        mKeyBuffer = nil;
        mValueBuffer = nil;

        mFiles.unmap(mCurrentKeySize, mCurrentValueSize);
    }
    mFiles.clear();
    mPastKey.reset();
    mPastValue.reset();
    mKScaleBuffer = nil;
    mVScaleBuffer = nil;
    mMaxLength = 0;
}

void MetalKVCache::onClear() {
    resetCache();
}
} // namespace MNN

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
