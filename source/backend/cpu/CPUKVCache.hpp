//
//  CPUKVCache.hpp
//  MNN
//
//  Created by MNN on 2024/08/05.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#ifndef CPU_KVCACHE_HPP
#define CPU_KVCACHE_HPP

#include "core/KVCache.hpp"
#include "core/AttentionState.hpp"
#include "backend/cpu/CPUBackend.hpp"
#include "backend/cpu/compute/CommonOptFunction.h"
#include "backend/cpu/compute/TurboQuant.hpp"

using KVQuantMode = MNN::AttentionConfig::Quant;

#if defined (__aarch64__)
#define FLOAT16_T __fp16
#else
#define FLOAT16_T float
#endif

typedef uint8_t fp8_t;

#define QUANT_INFO_BYTES 4

namespace MNN {

class CPUKVCache : private KVCache {
private:
    static constexpr int mBlockNum = 1;
    Backend* mBackend;
    KVCacheFiles mFiles;
    std::shared_ptr<Tensor> mPastKey, mPastValue;
    int mMaxLength = 0;
    int mBytes = 4;
    int mKvNumHead = 0, mHeadDim = 0;

    int  eP, lP, hP;                                // Packing mode for float matmul
    int  eP8, lP8, hP8;                             // Packing mode for int8 gemm kernel
    int  mThreadNum = 1;

    size_t mFlashAttentionUpperKv = 0;

    void computeSizesPerHead(size_t maxLen, size_t& keySizePerHead, size_t& valueSizePerHead) const;
    bool expandKVCacheInMem(int oldMaxLength);
    bool expandKVCacheInDisk(size_t oldMaxLength, size_t oldKeySize, size_t oldValueSize, size_t keySize,
                             size_t valueSize, file_t specKeyFile = INVALID_FILE, file_t specValueFile = INVALID_FILE);
    void copyQuantValueScaleBias(int8_t* valueBase, size_t headStride, int oldMaxLength);
    void rollbackQuantValue(int newPastLength);
    template <typename T> void ProcessKey(const Tensor* key, int seq_len, int kv_h);
    template <typename T> void ProcessValue(const Tensor* value, int seq_len, int kv_h);
    void writeKV(const Tensor* key, const Tensor* value, int add);
    template <typename T> void moveKV(int src, int dst, int size);
    template <typename T> void compactOutOfPlaceTyped(const std::vector<ReserveSpan>& spans);
    size_t keyIndex(int seq, int dim) const;
    size_t valueIndex(int seq, int dim) const;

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

    // The key/value size must be updated on every alloc or realloc call.
    size_t mCurrentKeySizePerHead = 0;
    size_t mCurrentValueSizePerHead = 0;

    // flash attention
    bool mUseFlashAttention = true;

    // KV cache quantization mode
    KVQuantMode mKeyQuantMode = KVQuantMode::None;
    KVQuantMode mValueQuantMode = KVQuantMode::None;
    std::shared_ptr<Tensor> mKeySum;                // numhead, [maxlen/hP8, hP8]
    std::shared_ptr<Tensor> mValueSum;              // numhead, [headDim/hP8, hP8]
    std::shared_ptr<Tensor> mKeyMax;                // {numhead, headDim}
    decltype(CoreFunctions::MNNQuantAttentionKey) mQuantKeyFunc;
    decltype(CoreFunctions::MNNQuantAttentionValue) mQuantValueFunc;
public:
    static constexpr const char* storageType = "MNN.CPU.KV";
    explicit CPUKVCache(Backend* backend) : mBackend(backend), mFiles(backend->getRuntime()->hint()) {}
    int maxLength() const { return mMaxLength; }
    ~CPUKVCache() {
        onClear();
    }
    const Backend* backend() const { return mBackend; }
    using KVCache::appendLength;
    int kvLength() const { return static_cast<int>(visibleLength()); }
    bool prefixView(AttentionPrefixView& view) const {
        if (!mFiles.mapped || mKeyQuantMode != KVQuantMode::None || mValueQuantMode != KVQuantMode::None) {
            return false;
        }
        view.key = mFiles.key;
        view.value = mFiles.value;
        view.keyBytes = mCurrentKeySizePerHead * mKvNumHead;
        view.valueBytes = mCurrentValueSizePerHead * mKvNumHead;
        return true;
    }
    int8_t * addrOfKey(int kv_h) {
        int8_t * baseAddr = mFiles.mapped ? mFiles.key : mPastKey->host<int8_t>();
        return baseAddr + kv_h * mCurrentKeySizePerHead;
    }
    int8_t * addrOfValue(int kv_h) {
        int8_t * baseAddr = mFiles.mapped ? mFiles.value : mPastValue->host<int8_t>();
        return baseAddr + kv_h * mCurrentValueSizePerHead;

    }
    void setFlashAttentionUpperKv(size_t upperKv) {
        mFlashAttentionUpperKv = upperKv;
    }
    size_t getFlashAttentionBlockKv() {
        return mFlashAttentionUpperKv;
    }
    // Physical V-cache chunk: single-threaded flash attention uses 2048 rows so decode can run
    // 2048-row logical blocks (64-row blocks also divide it). Covered: unquantized KV and
    // K-int8/V-float (-qa 1), whose int8 K layout is flat and float V read/write paths are
    // chunk-parameterized. Multithreaded and V-int8 stay at 64: the 2048-chunk layout regresses
    // multithreaded decode, and the V-int8 PV call sites hardcode MNN_FLASH_ATTENTION_BLOCK_SIZE.
    // Uses the backend thread count (not kv-head-clamped mThreadNum) to stay coupled with
    // CPUAttention's block-size choice.
    size_t flashAttentionChunkKv() const {
        bool decodeWide = static_cast<CPUBackend*>(mBackend)->threadNumber() == 1 &&
                          mValueQuantMode == KVQuantMode::None &&
                          (mKeyQuantMode == KVQuantMode::None || mKeyQuantMode == KVQuantMode::Int8);
        return decodeWide ? MNN_FLASH_ATTENTION_BLOCK_DECODE : MNN_FLASH_ATTENTION_BLOCK_SIZE;
    }

    void onDequantValue(Tensor * dequantedValues);

    // quant Key/Value
    int8_t * addrOfKeySum(int kv_h) {
        if (mKeyQuantMode == KVQuantMode::Int8) {
            return mKeySum->host<int8_t>() + kv_h * UP_DIV(mMaxLength, hP8) * hP8 * 4;
        } else {
            return nullptr;
        }
    }
    int8_t* addrOfKeyMax(int kvH) {
        if (mKeyQuantMode == KVQuantMode::Int8) {
            return mKeyMax->host<int8_t>() + kvH * mHeadDim * mBytes;
        } else {
            return nullptr;
        }
    }
    int8_t* addrOfValueSum(int kvH) {
        if (mValueQuantMode == KVQuantMode::Int8) {
            return mValueSum->host<int8_t>() + kvH * mValueSum->stride(0);
        } else {
            return nullptr;
        }
    }
    void setKVQuantMode(bool useFlashAttention, KVQuantMode keyMode, KVQuantMode valueMode) {
        mUseFlashAttention = useFlashAttention;
        mKeyQuantMode = keyMode;
        mValueQuantMode = valueMode;
    }

    ErrorCode update(SequenceStatePolicy* meta, const Tensor* key, const Tensor* value, int seqLen);

    void onResize(int kv_num_head, int head_dim);
    void onClear();

};

} // namespace MNN

#endif // CPU_KVCACHE_HPP

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
