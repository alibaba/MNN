// Copyright (c) 2026 Alibaba Group Holding Limited.
#ifndef MNN_CUDA_ATTENTION_PREFILL_CUH
#define MNN_CUDA_ATTENTION_PREFILL_CUH

#include <climits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace MNN {
namespace CUDA {

// SM80+ FP16 attention. K is [Lkv, B, Hkv, D], V is [B, Hkv, Lmax, D].
// A supplied additive mask is [B, Lq, maskKvLen], shared by all heads.
// Returns false only before enqueueing when the shape or mask is unsupported.
// Optional finiteKVFlag is one writable device int; nullptr disables masked-tail pruning.
// headDim > 128 requires B * Lq * Hq * D floats in outputAccum.
bool launchAttentionPrefill(const __half* query, const __half* key, const __half* value, __half* output,
                            float* outputAccum, const __half* additiveMask, int batch, int querySeqLen, int keySeqLen,
                            int maxKvLen, int queryHeads, int kvHeads, int headDim, int maskKvLen, bool causal,
                            float scale, cudaStream_t stream, int* finiteKVFlag = nullptr);

// A block holds one 32-row query tile and up to two 256-column softmax partitions.
inline bool tiledPrefillLength(int length) {
    return length > 32 && length <= 2 * 256 && length % 32 == 0;
}

inline int tiledPrefillFlags(int length, int kvHeads) {
    const int64_t count = int64_t(length / 32) * (1LL + kvHeads);
    return (count > 0 && count < INT_MAX) ? int((count + 1) & ~1LL) : 1;
}

inline int tiledPrefillWorkspace(int length, int heads, int kvHeads) {
    const int flags = tiledPrefillFlags(length, kvHeads);
    const int64_t packed = int64_t(kvHeads) * length * 128 + flags;
    return heads > kvHeads && kvHeads > 0 && heads % kvHeads == 0 && packed <= INT_MAX ? int(packed) : flags;
}

// With both cache destinations present, new K and V are token-major rows at position zero.
bool launchTiledPrefill(const half* q, const half* k, const half* v, const half* mask, half* output, int* flags,
                        int flagCount, int length, int heads, int kvHeads, int maxKv, float scale, cudaStream_t stream,
                        half* keyCache = nullptr, half* valueCache = nullptr);

bool attentionPrefillPruningSupported(int batch, int querySeqLen, int queryOffset, int queryPiece, int keySeqLen,
                                      int queryHeads, int kvHeads, int headDim);

// Validate all active Q/K/V and the exact full causal mask, without inspecting V padding.
// Requires an aligned device flag integer; never allocates or synchronizes.
bool launchAttentionPrefillPruneValidation(const half* query, const half* key, const half* value, const half* mask,
                                           int* flags, int batch, int querySeqLen, int keySeqLen, int maxKvLen,
                                           int queryHeads, int kvHeads, int headDim, float scale, cudaStream_t stream);

// SM80+, B=1, full additive mask. Scores and normalized probabilities use FP16 storage.
// Call the existing softmax between QK and PV; neither helper allocates workspace.
bool launchAttentionPrefillQK(const __half* query, const __half* key, const __half* mask, __half* scores, int batch,
                              int querySeqLen, int queryOffset, int queryPiece, int keySeqLen, int queryHeads,
                              int kvHeads, int headDim, int maskKvLen, float scale, cudaStream_t stream,
                              const int* pruneFlags = nullptr);

bool launchAttentionPrefillPV(const __half* probabilities, const __half* value, __half* output, int batch,
                              int querySeqLen, int queryOffset, int queryPiece, int keySeqLen, int maxKvLen,
                              int queryHeads, int kvHeads, int headDim, cudaStream_t stream,
                              const int* pruneFlags = nullptr, const int* rowLast = nullptr);

} // namespace CUDA
} // namespace MNN

#endif
