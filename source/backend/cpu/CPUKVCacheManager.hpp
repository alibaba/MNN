//
//  CPUKVCacheManager.hpp
//  MNN
//
//  Created by MNN on 2024/08/05.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#ifndef CPU_KVCACHE_MANAGER_HPP
#define CPU_KVCACHE_MANAGER_HPP

#include "core/KVCacheManager.hpp"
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

class CPUKVCacheManager : public KVCacheManager{
private:
    int  eP, lP, hP;                                // Packing mode for float matmul
    int  eP8, lP8, hP8;                             // Packing mode for int8 gemm kernel
    int  mThreadNum = 1;
    
    size_t mFlashAttentionUpperKv = 0;
    
    bool expandKVCacheInMem(int oldMaxLength);
    void moveKVCacheFromMemToDisk(int oldMaxLength);
    bool expandKVCacheInDisk(size_t oldMaxLength, size_t oldKeySize, size_t oldValueSize, size_t keySize,
                             size_t valueSize, file_t specKeyFile = INVALID_FILE, file_t specValueFile = INVALID_FILE);
    void copyQuantValueScaleBias(int8_t* valueBase, size_t headStride, int oldMaxLength);
    void rollbackQuantValue(int newPastLength);
    template <typename T> void ProcessKey(const Tensor* key, int seq_len, int kv_h);
    template <typename T> void ProcessValue(const Tensor* value, int seq_len, int kv_h);
    template <typename T> void moveKV(int src, int dst, int size);
    size_t keyIndex(int seq, int dim) const;
    size_t valueIndex(int seq, int dim) const;
    void saveKVCacheInDisk();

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
    CPUKVCacheManager(Backend * backend, KVCacheConfig & kvConfig): KVCacheManager(backend, kvConfig) {
        // nothing todo
    }
    ~CPUKVCacheManager() {
        onClear();
    }
    const Tensor * keySum() {
        return mKeySum.get();
    }

    uint8_t* keyAddr() {
        int8_t * baseAddr = mKVCacheInDisk ? mMapKeyAddr : mPastKey->host<int8_t>();
        return (uint8_t*)baseAddr;
    }
    uint8_t* valudAddr() {
        int8_t * baseAddr = mKVCacheInDisk ? mMapValueAddr : mPastValue->host<int8_t>();
        return (uint8_t*)baseAddr;
    }
    int8_t * addrOfKey(int kv_h) {
        int8_t * baseAddr = mKVCacheInDisk ? mMapKeyAddr : mPastKey->host<int8_t>();
        return baseAddr + kv_h * mCurrentKeySizePerHead;
    }
    int8_t * addrOfValue(int kv_h) {
        int8_t * baseAddr = mKVCacheInDisk ? mMapValueAddr : mPastValue->host<int8_t>();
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
    
    void onPushBack(const Tensor * key, const Tensor * value, int add);
    void onDequantValue(Tensor * dequantedValues);
    void onUpdateKV(const Tensor * key, const Tensor * value, int add);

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

    virtual void onResize(int kv_num_head, int head_dim);
    virtual void onClear();
    virtual ErrorCode onAlloc(KVMeta* meta, int seq_len);
    virtual ErrorCode onRealloc(KVMeta* meta);

};

} // namespace MNN

#endif // CPU_KVCACHE_MANAGER_HPP

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
