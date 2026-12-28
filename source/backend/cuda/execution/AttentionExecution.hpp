#ifndef MNN_ATTENTION_EXECUTION_HPP
#define MNN_ATTENTION_EXECUTION_HPP

#include "core/AttentionState.hpp"
#include "../../../core/OpCommonUtils.hpp"
#include "core/Execution.hpp"
#include "core/KVCache.hpp"
#include "backend/cuda/core/CUDABackend.hpp"

namespace MNN {
namespace CUDA {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
// CUDA Kernel 参数, 类似于 Metal 的 Param 结构体
// 这个结构体将被复制到 GPU 供 Kernel 使用
struct AttentionKernelParam {
    int query_seq_len;    // L_q (完整查询序列长度)
    int q_seq_piece_len;  // L_q_piece (当前正在处理的查询序列片段)
    int key_seq_len;      // L_k_total (KV Cache中或当前步骤的Key/Value的总当前长度)
    int head_num;         // H_q (查询头数量)
    int kv_head_num;      // H_kv (Key/Value头数量)
    int group;            // H_q / H_kv
    int head_dim;         // D (每个头的维度)
    float scale;          // 缩放因子
    int max_kv_len;       // L_kv_max (为KV Cache分配的长度, 或为当前步骤的临时V分配的长度)
    int batch;            // B (批次大小)
    int current_kv_seq_len_new; // 本步骤中新增的K/V的长度 (来自 AttentionExecution 类中的 mNewKvSeqLen)
    int past_kv_len;      // KV write offset (在此步骤之前KV Cache中已有的K/V长度)
    int mask_kv_len;      // mask 列数: L_q 或 L_k_total
};


class AttentionExecution : public Execution {
public:
    struct CudaKVContext {
        CUDABackend* backend;
        cudaStream_t stream;
        int batch;
        int kvNumHead;
        int headDim;
        int precision;
    };

    struct SharedCache : private KVCache {
        static constexpr const char* storageType = "MNN.CUDA.KV";
        std::shared_ptr<Tensor> mPastKey;   // 存储 K Cache, GPU Tensor. 布局: [L_kv_max, B, H_kv, D]
        std::shared_ptr<Tensor> mPastValue; // 存储 V Cache, GPU Tensor. 布局: [B, H_kv, D, L_kv_max]
        int mMaxLength = 0;                 // Cache的已分配容量 (L_kv_max)
        enum { ExpandChunk = 64 };

        using KVCache::lastWriteOffset;
        ErrorCode update(SequenceStatePolicy* meta, int newKvSeqLen, CudaKVContext& kvCtx);

    private:
        KVBackendTraits traits() const override;
        bool isAllocated() const override;
        size_t physicalCapacity() const override;
        ErrorCode allocate(size_t targetCapacity, void* ctx) override;
        ErrorCode growAndCompact(size_t targetCapacity, size_t baseLength, const std::vector<ReserveSpan>& spans,
                                 void* ctx) override;
        ErrorCode compactInPlace(const std::vector<ReserveSpan>& spans, void* ctx) override;
        ErrorCode compactOutOfPlace(size_t baseLength, const std::vector<ReserveSpan>& spans, void* ctx) override;
        void clear(void* ctx) override;
    };

    AttentionExecution(Backend* backend, bool kv_cache_op_param); // kv_cache_op_param 来自 Op 定义
    virtual ~AttentionExecution();

    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override { return entry.acquireStorage(mCache); }
    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;

private:
    ErrorCode init_cache_tensors(); // 如果需要，初始化 mPastKey/mPastValue为空Tensor
    ErrorCode ensureTempBuffers_gpu(int batch, int num_head, int q_seq_piece_len_max, int current_max_total_kv_len, int head_dim);
    ErrorCode ensureC4TailBuffers_gpu();

    CUDABackend* mCudaBackend;
    bool mIsKVCacheEnabled; // 基于 Op 参数
    bool mIsKVShared = false;
    std::shared_ptr<SharedCache> mCache;
    float mScale;

    // onResize/onExecute 中获取的参数
    int mBatch;
    int mQuerySeqLen;       // 当前输入的完整查询序列长度 (L_q)
    int mNumHead;           // 查询头数量 (H_q)
    int mHeadDim;           // 每个头的维度 (D)
    int mKvNumHead;         // KV头数量 (H_kv)
    int mNewKvSeqLen;       // 当前输入的K/V Tensor的序列长度 (L_k_new, 即将追加的长度)
    bool mValueC4HasTail = false;
    bool mOutputC4HasTail = false;

    int mQseqSplitNum;      // 查询序列分割数量

    // GPU上的临时Tensor
    std::shared_ptr<Tensor> mTempQK;        // 存储 (Q*K^T)/sqrt(d)。形状: [B, H_q, Max_L_q_piece, Max_L_k_total]
    std::shared_ptr<Tensor> mTempSoftmax;   // 存储 Softmax 输出。形状: [B, H_q, Max_L_q_piece, Max_L_k_total]

    // 如果 !mIsKVCacheEnabled, 用于存储当前步骤的K/V (类Cache格式)
    std::shared_ptr<Tensor> mTempK_current_step; // 布局: [Max_L_k_new_alloc, B, H_kv, D]
    std::shared_ptr<Tensor> mTempV_current_step; // 布局: [B, H_kv, D, Max_L_k_new_alloc]

    // CUDA NC4HW4 is stored as NHWC8. Tail channels are unpacked only when C is not 8-aligned.
    std::shared_ptr<Tensor> mC4ValueContiguous;
    std::shared_ptr<Tensor> mC4OutputContiguous;

    // Mask 相关
    bool mHasMask;
    bool mIsCausalMask;
    bool mIsAddMask; // 如果 mask 是 float 类型并相加则为 true, 如果是 int 类型并设为 -FLT_MAX 则为 false
    int mMaskKvLen = 0;

    AttentionKernelParam* mParam_gpu = nullptr; // Kernel参数的设备指针

    int mPrecision;              // 精度 (float或half)

    // OPT-2: Split-K Flash Decoding temporary buffers (raw cudaMalloc)
    float* mSplitKOutputPtr = nullptr;   // [parallel_blocks, batch*num_head, head_dim]
    float* mSplitKMetaPtr = nullptr;     // [parallel_blocks, batch*num_head, 2] (max, sum)
    int mMaxParallelBlocks = 0;
    std::shared_ptr<Tensor> mDecodeOutput;
    std::shared_ptr<Tensor> mDecodeMeta;
    std::shared_ptr<Tensor> mPrefillOutput;
    std::shared_ptr<Tensor> mPrefillFiniteKV;
    std::shared_ptr<Tensor> mPrefillRowLast; // Exact half-P suffix bounds for the measured early 2K piece.
};
#endif // MNN_SUPPORT_TRANSFORMER_FUSE

} // namespace CUDA
} // namespace MNN

#endif // MNN_ATTENTION_EXECUTION_HPP
