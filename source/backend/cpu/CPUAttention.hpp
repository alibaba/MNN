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
#include "core/AttentionCommon.hpp"
#include "core/AttentionState.hpp"
#include "core/Execution.hpp"
#include "core/OpCommonUtils.hpp"
#include "CPUKVCache.hpp"
#include "MNN/ErrorCode.hpp"

namespace MNN {

class CPUAttention : public Execution {
public:
    CPUAttention(Backend* backend, bool kvCache);
    virtual ~CPUAttention() = default;
    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override;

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

    // common
    std::shared_ptr<Tensor> mPackQ, mPackQKV, mRunningMax, mRunningSum, mTempOut, mExpfDiffMax;
    // Decode scratch (flash path, seqLen==1) cached across onExecute calls; the
    // flash block cap bounds every shape by a per-phase constant, so steady-state
    // tokens reuse one allocation instead of five static-pool alloc/free cycles
    // per layer per token.
    std::shared_ptr<Tensor> mSoftmMaxQ, mNewPackQK, mQKBlockScratch, mKvSplitPartials, mPvSubBlockScratch;
    std::shared_ptr<CPUKVCache> mKVStorage;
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

inline void resizeSparseTokens(std::vector<uint8_t>& tokens, size_t rowBytes, const SparseAttentionStep& step) {
    if (step.hasCompaction()) {
        step.copyRetained([&](int src, int dst, int count) {
            if (src != dst) {
                ::memmove(tokens.data() + dst * rowBytes, tokens.data() + src * rowBytes, count * rowBytes);
            }
        });
    }
    tokens.resize(step.committedLen * rowBytes);
}

struct CPUSparseMask {
    bool causalSentinel = false;
    bool bidirectional = false;
    int maskStride = 0;
    int maskGap = 0;
    const float* floatMask = nullptr;
    const int* intMask = nullptr;

    bool visible(int query, int token, int retained) const {
        if (causalSentinel) {
            return token <= retained + query;
        }
        if (bidirectional || token < maskGap) {
            return true;
        }
        const size_t offset = static_cast<size_t>(query) * maskStride + (token - maskGap);
        return floatMask ? floatMask[offset] == 0.0f : intMask[offset] != 0;
    }
};

inline ErrorCode parseSparseMask(const Tensor* maskTensor, const float* floatMaskData, int length,
                                 const SparseAttentionStep& step, CPUSparseMask& out) {
    const int retained = step.keptLen;
    const int total = step.committedLen;
    int mode = 0;
    auto code = parseSparseAttentionMaskDims(maskTensor, length, total, mode, out.maskStride, out.maskGap);
    if (code != NO_ERROR) {
        return code;
    }
    out.causalSentinel = mode == 1;
    out.bidirectional = mode == 2;
    out.floatMask = floatMaskData;
    out.intMask = floatMaskData ? nullptr : maskTensor->host<int>();
    if (mode == 0) {
        for (int query = 0; query < length; ++query) {
            for (int token = retained + query + 1; token < total; ++token) {
                if (out.visible(query, token, retained)) {
                    return INPUT_DATA_ERROR;
                }
            }
        }
    }
    return NO_ERROR;
}

} // namespace MNN

#endif // CPUATTENTION_HPP

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
