//
//  MetalKVCache.hpp
//  MNN
//
//  Created by MNN on 2025/12/04.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#ifndef METAL_KVCACHE_HPP
#define METAL_KVCACHE_HPP

#import "core/Macro.h"
#import "core/MNNFileUtils.h"
#include "core/AttentionState.hpp"
#import "core/OpCommonUtils.hpp"
#import "core/KVCache.hpp"

namespace MNN {

class MetalExecution;

class MetalKVCache : private KVCache {
private:
    Backend* mBackend;
    KVCacheFiles mFiles;
    std::shared_ptr<Tensor> mPastKey, mPastValue;
    int mMaxLength = 0;
    int keyBytes() const;
    int valueBytes() const;
    int mKvNumHead = 0, mHeadDim = 0;

    std::vector<MetalExecution*> mReplayUsers;
    void invalidateReplay();
    id<MTLBuffer> mKeyBuffer = nil;
    id<MTLBuffer> mValueBuffer = nil;
    id<MTLBuffer> mKScaleBuffer = nil;
    id<MTLBuffer> mVScaleBuffer = nil;
    // Only used when KV cache is stored on disk. K and V may have different element widths.
    size_t mCurrentKeySize = 0;
    size_t mCurrentValueSize = 0;

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    bool mWantFp8KV = false;
    bool mFp8KV = false;
#else
    static constexpr bool mFp8KV = false;
#endif
    bool mWantQuantValue = false; // requested V int8 quant when cache stays in memory
    bool mWantQuantKey = false;   // requested K int8 quant when cache stays in memory
    bool mQuantValue = false;     // active V int8 quant (disabled on disk)
    bool mQuantKey = false;       // active K int8 quant (disabled on disk)
    int mBatch = 1;
    std::shared_ptr<KVQuantParameter> mKVQuantParameter = nullptr;

private:
    ErrorCode expandKVCacheInDisk(size_t oldKeySize, size_t oldValueSize, size_t curKeySize, size_t curValueSize,
                                  int copy_len, bool need_copy, int oldMaxLength,
                                  file_t specKeyFile = INVALID_FILE, file_t specValueFile = INVALID_FILE);
    bool expandKVCacheInMem(size_t oldSize, int copy_len, bool need_copy, int oldMaxLength);

    // KVCache overrides
    KVBackendTraits traits() const override;
    bool isAllocated() const override;
    size_t physicalCapacity() const override;
    ErrorCode allocate(size_t targetCapacity, void* ctx) override;
    ErrorCode growAndCompact(size_t targetCapacity, size_t baseLength, const std::vector<ReserveSpan>& spans,
                             void* ctx) override;
    ErrorCode compactInPlace(const std::vector<ReserveSpan>& spans, void* ctx) override;
    ErrorCode compactOutOfPlace(size_t baseLength, const std::vector<ReserveSpan>& spans, void* ctx) override;
    void clear(void* ctx) override;
    ErrorCode loadPrefix(const std::string& keyPath, const std::string& valuePath, size_t diskSeqLen,
                         size_t targetCapacity, void* ctx) override;
    void preparePrefixWrite(const std::string& key, const std::string& value) override {
        mFiles.preparePrefixWrite(key, value);
    }
public:
    static constexpr const char* storageType = "MNN.Metal.KV";
    static constexpr int kAlignment = 32;
    void addReplayUser(MetalExecution* execution);
    void removeReplayUser(MetalExecution* execution);
    explicit MetalKVCache(Backend* backend) : mBackend(backend), mFiles(backend->getRuntime()->hint()) {}
    int maxLength() const { return mMaxLength; }
    bool inDisk() const { return mFiles.mapped; }
    ~MetalKVCache() {
        onClear();
    }
    bool prefixView(AttentionPrefixView& view) const {
        if (!mFiles.mapped || mQuantKey || mQuantValue || mFp8KV) {
            return false;
        }
        view.key = mFiles.key;
        view.value = mFiles.value;
        view.keyBytes = mCurrentKeySize;
        view.valueBytes = mCurrentValueSize;
        return true;
    }
    Tensor * getKeyTensor() {
        return mPastKey.get();
    }
    Tensor * getValueTensor() {
        return mPastValue.get();
    }
    id<MTLBuffer> getKeyBuffer() {
        return mKeyBuffer;
    }
    id<MTLBuffer> getKScaleBuffer() {
        return mKScaleBuffer;
    }
    id<MTLBuffer> getVScaleBuffer() {
        return mVScaleBuffer;
    }
    id<MTLBuffer> getValueBuffer() {
        return mValueBuffer;
    }

    void setBatch(int batch) {
        if (batch > 0 && batch != mBatch) {
            onClear();
            mBatch = batch;
        }
    }

    void setKVQuantParameter(std::shared_ptr<KVQuantParameter> p) {
        mKVQuantParameter = p;
    }
    void setAttenQuantKeyValue(bool quantKey, bool quantValue, bool fp8KV) {
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
        mWantFp8KV = fp8KV;
#endif
        mWantQuantKey = quantKey;
        mWantQuantValue = quantValue;
        mQuantKey = !mFiles.mapped && quantKey;
        mQuantValue = !mFiles.mapped && quantValue;
    }
    bool useDynamicScaleBuffer() const {
        return (mQuantKey || mQuantValue) && mKVQuantParameter == nullptr;
    }
    bool fp8KV() const {
        return mFp8KV;
    }
    bool quantValue() const {
        return mQuantValue;
    }
    bool quantKey() const {
        return mQuantKey;
    }

    using KVCache::lastWriteOffset;
    using KVCache::storageGeneration;
    using KVCache::prepare;
    using KVCache::commit;

    void onResize(int kv_num_head, int head_dim);
    void onClear();
};

} // namespace MNN

#endif // METAL_KVCACHE_HPP

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
