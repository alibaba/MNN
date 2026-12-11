//
//  CPUAttention.hpp
//  MNN
//
//  Created by MNN on 2024/03/19.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#ifndef CPUATTENTION_HPP
#define CPUATTENTION_HPP

#include <functional>
#include "core/Execution.hpp"
#include "core/OpCommonUtils.hpp"
#include "CPUKVCacheManager.hpp"
#include "MNN/ErrorCode.hpp"

namespace MNN {

class CPUAttention : public Execution {
public:
    CPUAttention(Backend* backend, bool kvCache);
    virtual ~CPUAttention() = default;
    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

protected:
    using Int8Gemm = decltype(CoreInt8Functions::Int8GemmKernel);
    using W8AttentionTask = std::function<void(int, Int8Gemm)>;

    virtual bool tryExecuteFastPath(const int8_t* query, int8_t* output, int seqLen, int kvSeqLen, int paddingLength,
                                    float qScale, float attentionScale, bool lowerTriangular, bool hasSinks,
                                    bool outputC4, bool directC4Output);
    // Runs all tasks synchronously, or returns false without running any.
    virtual bool tryRunW8AttentionTasks(const W8AttentionTask& task, bool decode);
    virtual CPUAttention* createClone(Backend* backend) const;

#ifdef MNN_SME2
    bool mUseMixedSmeNeonMatMul = false;
    int mSmeThreadCount = 0;
#endif
    bool mKVCache        = true;
    bool mIsKVShared = false;
    bool mDecodeGqaBatch = false; // decode: batch query heads sharing one KV head into a single GEMM
    int mBytes = 4;
    int mThreadNum = 1;
    int mKvBlockSize = 512;
    int eP, lP, hP, mPack; // float matmul packing
    int eP8, lP8, hP8;    // GemmInt8 packing
    int mQNumHead, mKvNumHead, mHeadDim;
    KVMeta* mMeta;

    // common
    std::shared_ptr<Tensor> mPackQ, mPackQKV, mRunningMax, mRunningSum, mTempOut, mExpfDiffMax;
    // Decode scratch (flash path, seqLen==1) cached across onExecute calls; the
    // flash block cap bounds every shape by a per-phase constant, so steady-state
    // tokens reuse one allocation instead of five static-pool alloc/free cycles
    // per layer per token.
    std::shared_ptr<Tensor> mSoftmMaxQ, mNewPackQK, mQKBlockScratch, mKvSplitPartials, mPvSubBlockScratch;
    std::shared_ptr<CPUKVCacheManager> mKVCacheManager = nullptr;
    bool mUseFlashAttention = true;

    // KV cache quantization mode
    KVQuantMode mKeyQuantMode = KVQuantMode::None;
    KVQuantMode mValueQuantMode = KVQuantMode::None;
    std::shared_ptr<Tensor> mTQ3DequantBuf; // shared by TQ3 and TQ4
    int  mBlockNum   = 1;
    MemChunk mSumQ;
    MemChunk mQueryScale, mQueryZeroPoint, mQueryQuantScale, mQueryQuantZero;
    MemChunk mQuantQuery, mAccumBuffer;

    MemChunk mQuantQK, mQKScale, mQKBias, mSumQK, mArray;
    AutoStorage<int8_t> mGemmBias, mGemmRelu;

    std::function<void(const float*, int8_t*, size_t, const float*, ssize_t, ssize_t, const float*, ssize_t)> mQuantFunc;
    Int8Gemm mInt8GemmKernel = nullptr;
};

} // namespace MNN

#endif // CPUATTENTION_HPP

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
