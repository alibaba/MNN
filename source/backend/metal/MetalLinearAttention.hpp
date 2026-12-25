//
//  MetalLinearAttention.hpp
//  MNN
//
//  Created by MNN on 2026/02/12.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MetalLinearAttention_hpp
#define MetalLinearAttention_hpp

#import "core/Macro.h"
#include "core/AttentionState.hpp"
#import "MetalExecution.hpp"
#import "MetalBackend.hpp"
#include "MNN_generated.h"
#include "core/StatePolicies.hpp"

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

namespace MNN {

struct MetalStateCache {
    static constexpr const char* storageType = "MNN.Metal.Linear";
    std::shared_ptr<Tensor> mConvState;      // Conv1D padding state: [B, D, kernel_size - 1]
    std::shared_ptr<Tensor> mRecurrentState; // Gated Delta Rule recurrent state S: [B, H, d_k, d_v]
    // Reuse the first chunk's file index so dense and recurrent layers stay in sync.
    int mPrefixLayerIndex = -1;
    // Ping-pong slots: grow only the write side, never the block whose accepted prefix is still needed.
    struct PendingBlock {
        std::shared_ptr<Tensor> qkvRaw; // [B, D, L], before convolution
        std::shared_ptr<Tensor> k;      // [B, L, H, d_k]
        std::shared_ptr<Tensor> v;      // [B, L, H, d_v]
        std::shared_ptr<Tensor> gate;   // [B, L, H]
        std::shared_ptr<Tensor> beta;   // [B, L, H]
        int capacity = 0;              // allocation only; the shaders stride by the actual length L
    };
    PendingBlock mPending[2];
    int mPendingIdx = 0; // slot holding the most recent block
    int mPendingLen = 0; // actual length (0 = no pending block)
    __weak id<MTLCommandBuffer> mLastStateUse = nil;
    bool mLastUsedPending = false;
};

class MetalLinearAttention : public MetalExecution {
public:
    MetalLinearAttention(Backend* backend, const MNN::Op* op);
    virtual ~MetalLinearAttention() = default;
    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onBeforeExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual void onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                          id<MTLComputeCommandEncoder> encoder) override;
    // Prefill encode performs per-token CPU state management (state reset
    // memset) that binding replay cannot capture, so only the decode path
    // (seqLen == 1: no CPU-side state logic, constant param buffer) is
    // recordable. mLastSeqLen is set in onResize, which always precedes the
    // encode whose shape it describes. A live pending block is excluded too: it may emit a flush.
    virtual bool canRecordEncode() const override {
        const auto& context = backend()->getModuleContext();
        auto* recurrent = context ? context->get<RecurrentStatePolicy>() : nullptr;
        auto* sequence = SequenceStatePolicy::fromBackend(backend());
        return mLastSeqLen == 1 && mAttentionType == "gated_delta_rule" &&
               mStateCache->mPendingLen == 0 &&
               (!recurrent || recurrent->verifyLength == 0) &&
               (!sequence || sequence->prefixAction != SequenceStatePolicy::PrefixAction::Save);
    }
    // onResize re-creates mConvOut (and may re-plan the allocator), leaving
    // dangling Tensor* in recorded bindings. Bail out of replay whenever a
    // resize happened or speculative pending state became active.
    virtual bool onReplayUpdate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        return mRecordedGeneration == mResizeGeneration && canRecordEncode();
    }
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override;

private:
    std::string mAttentionType;
    int mNumKHeads;
    int mNumVHeads;
    int mHeadKDim;
    int mHeadVDim;
    bool mUseQKL2Norm;

    // Persistent state buffers shared between prefill and decode via onClone
    std::shared_ptr<MetalStateCache> mStateCache;

    std::string mPrefixCacheDir;

    // Replay guards (see canRecordEncode/onReplayUpdate above)
    int mLastSeqLen = 0;
    int mResizeGeneration = 0;
    int mRecordedGeneration = -1;

    // gate/beta elementwise-chain fold (see MetalBackend::matchLinearAttnGateFolds).
    // Results persist across the per-token forced re-resize; invalidated when
    // the gate/beta input tensors change.
    MetalBackend::LinearAttnFoldRequest mFoldReq;
    // Export-time gate/beta fold: when true, mFoldReq is populated from
    // LinearAttentionParam directly (no runtime chain matching needed).
    bool mGateFold = false;
    std::vector<float> mGateCoef;
    std::vector<float> mGateBias;

    // Temporary buffer (DYNAMIC)
    std::shared_ptr<Tensor> mConvOut; // [B, D, L]
    std::shared_ptr<Tensor> mQ;       // [B, L, H, d_k]
    std::shared_ptr<Tensor> mK;       // [B, L, H, d_k]
    std::shared_ptr<Tensor> mV;       // [B, L, H, d_v]
    // chunk64 per-token scalars produced by prep and consumed by the serial scan:
    // [B*H, 4, roundup(L, 64)] as {gate cumsum, beta, 1/|q|, 1/|k|}.  Declared
    // int32 so fp16 precision does not halve the storage — the gate cumsum
    // reaches -1920 within a chunk and needs fp32 exponent differences.
    std::shared_ptr<Tensor> mChunkStats;
    // Param buffer for shader
    id<MTLBuffer> mParamBuffer;
    // Flushes a pending block outside the verify path: seq_len = 0 plus the commit fields.
    id<MTLBuffer> mParamBufferFlush;

    // Pipeline states
    id<MTLComputePipelineState> mConvSiluPipeline;
    id<MTLComputePipelineState> mConvSiluRow4Pipeline = nil;
    id<MTLComputePipelineState> mConvSiluStateDecodePipeline = nil;
    id<MTLComputePipelineState> mConvStateUpdatePipeline;
    id<MTLComputePipelineState> mQKVPrepPipeline;
    id<MTLComputePipelineState> mQKVPrepSGPipeline        = nil;
    id<MTLComputePipelineState> mGatedDeltaRulePipeline;
    id<MTLComputePipelineState> mGatedDeltaRuleSGPipeline;
    id<MTLComputePipelineState> mGatedDeltaRuleSGV4Pipeline = nil;
    id<MTLComputePipelineState> mGatedDeltaRuleSGV2Pipeline = nil;
    id<MTLComputePipelineState> mGatedDeltaRuleFusedSGPipeline;
    id<MTLComputePipelineState> mFusedSGAlignPipeline     = nil;
    int mFusedSGAlignSimds = 4;

    id<MTLComputePipelineState> mFusedSGTGPipeline        = nil;
    int mFusedSGTGSimds = 4;
    id<MTLComputePipelineState> mFusedChunkSGPipeline     = nil;
    id<MTLComputePipelineState> mFlashChunkPrepPipeline   = nil;
    id<MTLComputePipelineState> mFlashChunkScanPipeline   = nil;
    id<MTLComputePipelineState> mFlashChunkSGMMPipeline   = nil;
    // Speculative-verify rollback pipelines
    id<MTLComputePipelineState> mConvCommitPipeline     = nil; // commit conv state from pending raw qkv
    id<MTLComputePipelineState> mQKVRawSavePipeline     = nil; // save raw qkv (unpacked) to pending
    // prep + delta + pending_save in one dispatch; seq_len = 0 runs the commit prologue alone
    id<MTLComputePipelineState> mVerifyFusedSGPipeline  = nil;
    id<MTLComputePipelineState> mShortConvPipeline;
    id<MTLComputePipelineState> mShortConvStateUpdatePipeline;
    id<MTLComputePipelineState> mShortConvOutputPipeline;
    bool mUseSimdGroupOpt   = false;
    bool mUseFusedChunkSG   = false;
    bool mUseFlashChunk     = false;
    bool mUseFlashChunkSGMM = false;
    int  mChunkTGThreads    = 0;
    int  mFlashDvBlock      = 32;
    int  mFlashSimdsPerTG   = 4;
    int  mSgmmDvBlock       = 16;
    int  mSgmmSimdsPerTG    = 16;
};

} // namespace MNN
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* MNN_METAL_ENABLED */
#endif /* MetalLinearAttention_hpp */
