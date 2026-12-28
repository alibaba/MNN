//
//  AttentionBufExecution.hpp
//  MNN
//
//  Created by MNN on 2024/04/11.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#ifndef AttentionBufExecution_hpp
#define AttentionBufExecution_hpp

#include "core/AttentionState.hpp"
#include "backend/opencl/execution/image/CommonExecution.hpp"
#include "core/KVCache.hpp"
#include "core/OpCommonUtils.hpp"

namespace MNN {
namespace OpenCL {

class OpenCLKVCache : private KVCache {
public:
    static constexpr const char* storageType = "MNN.OpenCL.KV";
    explicit OpenCLKVCache(Backend* backend);

    using KVCache::peekLengths;
    ErrorCode prepare(SequenceStatePolicy* meta, int seqlen);
    using KVCache::commit;
    void setArgs(int kvNumHead, int headDim) {
        mKvNumHead = kvNumHead;
        mHeadDim = headDim;
    }
    using KVCache::lastWriteOffset;
    int maxLength() const { return mMaxLength; }
    const cl::Buffer* key() const { return mPastKey.get(); }
    const cl::Buffer* value() const { return mPastValue.get(); }

private:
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
    ErrorCode savePrefix(const std::string& keyPath, const std::string& valuePath, size_t validLength) override;

    std::shared_ptr<cl::Buffer> mPastKey, mPastValue;
    int mMaxLength = 0, mKvNumHead = 0, mHeadDim = 0;
    OpenCLBackend* mOpenCLBackend;
    int mByte = 4;
    std::string mPrefixCacheDir;
};

class AttentionBufExecution : public CommonExecution {
public:
    AttentionBufExecution(const MNN::Op* op, Backend* backend, bool outputC4);
    ErrorCode longPrefillResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);
    ErrorCode flashPrefillResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);
    // Flash-decoding: split the kv axis across workgroups so the P*V matmul stops running
    // on ceil(headDim/8) * headNum work-items. The only decode path.
    ErrorCode flashDecodeResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);

    ErrorCode UpdateArgs(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);
    ErrorCode init();
    int getExecuteTime();
    int measureExecuteTime();
    virtual ~AttentionBufExecution() = default;
    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override;
    virtual void prebuildOpenCLPrograms(const std::vector<Tensor*>& inputs,
                                        const std::vector<Tensor*>& outputs) override;

private:
    bool mOutputC4 = false;
    int getLocalSize(int size, int maxGroupSize);
    bool mIsDecode = false;
    // Model attention scale if set, else 1/sqrt(headDim).
    float attentionScale(int headDim) const;
    // Reuses another layer's kvcache: reads the shared buffers, never writes or resizes them.
    bool mIsKVShared = false;
    void handleKVCache(const std::vector<Tensor*>& inputs);
    int mPastKvSeqlen = 0;
    int mKvSeqlen = 0;
    int mKeyValueMaxlen = 0;
    int mDecodeTmpMaxlen = 0;

    uint32_t mMaxWorkGroupSize;
    OpenCLBackend* mOpenCLBackend;
    RecordUpdateInfo mRgUpdateInfo;
    RecordUpdateInfo mRgVUpdateInfo;
    std::vector<RecordUpdateInfo*> mOpRecordUpdateInfo;
    std::shared_ptr<OpenCLKVCache> mKVStorage;
    std::shared_ptr<Tensor> mTempQK, mTempSoftMax;

private:
    // Fused flash-attention prefill: one kernel for qk + mask + softmax + qkv.
    bool flashPrefillEligible(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);
    // Shared by the real build and the work-group probe that runs before anything is recorded,
    // so the two cannot drift apart and select different program variants.
    std::set<std::string> flashPrefillBuildOptions(int headDim, int groupSize) const;
    int flashPrefillPrecision() const;
    bool mFlashPrefill = false;
    bool mHasSinks = false;
    cl_mem mSinkBuffer = nullptr;
    cl_uint mSinkArgIndex = 0;
    int mFaTileQ = 0, mFaTileKV = 0, mFaWgSize = 0;
    // Every legal tiling for this shape, preferred one first and the rest by shrinking work
    // group. flashPrefillEligible sizes them against the device limit; flashPrefillResize walks
    // the list until one clears the kernel's own CL_KERNEL_WORK_GROUP_SIZE.
    struct FaTiling {
        int tileQ;
        int wgSize;
        int tileKV;
    };
    std::vector<FaTiling> mFaTilings;
    std::shared_ptr<KernelWrap> mKernel_fa;
    std::vector<uint32_t> mGlobalWorkSizeFa;
    std::vector<uint32_t> mLocalWorkSizeFa;
    RecordUpdateInfo mFaUpdateInfo;

    // kv entries per workgroup in the flash-decode partial pass. A compile-time macro on the
    // kernel side, so it cannot be re-chosen per step -- only num_chunk and the global size get
    // patched as kv grows.
    static constexpr int kFdChunk = 64;
    int mFdWgSize = 0, mFdChunk = 0, mFdNumChunk = 0, mFdMaxChunk = 0;
    std::shared_ptr<KernelWrap> mKernel_fdPartial, mKernel_fdReduce;
    std::vector<uint32_t> mGwsFdPartial, mLwsFdPartial, mGwsFdReduce, mLwsFdReduce;
    RecordUpdateInfo mFdPartialUpdateInfo, mFdReduceUpdateInfo;
    size_t mFdPartialGlobal_size[2];
    std::shared_ptr<Tensor> mTempPartialO, mTempPartialML;

private:
    int mAlignQ, mAlignKV, mAlignHDK, mAlignHDN;
    bool mLongPrefill = false;
    int mQseqSplitNum = 1;
    std::shared_ptr<Tensor> mTempQ, mTempK, mTempV, mTempMask, mTempQKV;
    bool mIsAddMask = false;
    bool mNeedKvCache = true;
    bool mHasMask = false;
    // AttentionParam::kv_cache, the export-time attribute (schema default true) -- NOT the
    // meta-presence notion OpenCLKVCache is constructed with. Gates the causal default when
    // no dense mask is bound. Same source as CPUAttention::mKVCache / MetalAttention::mKVCache.
    bool mKVCache = true;
    // Shape-classified per resize (core/AttentionCommon.hpp): causal sentinel (absent
    // or rank-0 mask) AND kv_cache. Every non-dense case that is not causal -- a mask-less
    // one-shot attention (kv_cache=false) or the bidirectional sentinel -- compiles the flash
    // prefill kernel with -DNO_MASK, i.e. no masking at all.
    bool mCausalLayout = false;

private:
    std::vector<std::shared_ptr<KernelWrap>> mKernel_rearrange_vec;
    std::vector<std::shared_ptr<KernelWrap>> mKernel_mask_vec;
    std::vector<std::shared_ptr<KernelWrap>> mKernel_trans_vec;
    std::vector<std::shared_ptr<KernelWrap>> mKernel_clip_vec;
    std::vector<std::shared_ptr<KernelWrap>> mKernel_qk_vec;
    std::vector<std::shared_ptr<KernelWrap>> mKernel_softmax_vec;
    std::vector<std::shared_ptr<KernelWrap>> mKernel_qkv_vec;

    std::vector<std::vector<uint32_t>> mGwsQkVec;
    std::vector<std::vector<uint32_t>> mLwsQkVec;
    std::vector<std::vector<uint32_t>> mGwsSoftMaxVec;
    std::vector<std::vector<uint32_t>> mLwsSoftMaxVec;
    std::vector<std::vector<uint32_t>> mGwsQkvVec;
    std::vector<std::vector<uint32_t>> mLwsQkvVec;
    std::vector<std::vector<uint32_t>> mGwsRearrgVec;
    std::vector<std::vector<uint32_t>> mLwsRearrgVec;
    std::vector<std::vector<uint32_t>> mGwsMaskVec;
    std::vector<std::vector<uint32_t>> mLwsMaskVec;
    std::vector<std::vector<uint32_t>> mGwsTransVec;
    std::vector<std::vector<uint32_t>> mLwsTransVec;
    std::vector<std::vector<uint32_t>> mGwsClipVec;
    std::vector<std::vector<uint32_t>> mLwsClipVec;

private:
    // rearrange_k / rearrange_v, shared by flash prefill and flash decode.
    std::shared_ptr<KernelWrap> mKernel_rearrange;
    std::shared_ptr<KernelWrap> mKernel_rearrangeV;

    std::vector<uint32_t> mGlobalWorkSizeRearrg;
    std::vector<uint32_t> mLocalWorkSizeRearrg;
    std::vector<uint32_t> mGlobalWorkSizeRearrgV;
    std::vector<uint32_t> mLocalWorkSizeRearrgV;
};
} // namespace OpenCL
} // namespace MNN
#endif /* AttentionBufExecution_hpp */
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
