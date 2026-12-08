// Copyright (c) 2026 Alibaba Group Holding Limited.
#include "AttentionPrefill.cuh"
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "AttentionPrefill512.cuh"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_clamp.h"
#include "cutlass/gemm/device/gemm_batched.h"
#include "plugin/FmhaCommon/fused_multi_head_attention/kernel_forward.h"

namespace MNN {
namespace CUDA {

constexpr bool kPrefillRoundScoresToHalf = true;
__global__ void initializeAttentionFiniteFlag(int* flag) {
    *flag = 1;
}
__device__ __forceinline__ bool finiteHalfPair(unsigned value) {
    return (value & 0x7c00u) != 0x7c00u && (value & 0x7c000000u) != 0x7c000000u;
}
__global__ void checkAttentionFiniteKV(const uint4* key, const uint4* value, int* flag, int64_t words,
                                       int64_t activeHeadWords, int64_t capacityHeadWords) {
    bool bad = false;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += int64_t(gridDim.x) * blockDim.x) {
        const auto k = key[i];
        const auto v = value[(i / activeHeadWords) * capacityHeadWords + i % activeHeadWords];
        bad |= !finiteHalfPair(k.x) || !finiteHalfPair(k.y) || !finiteHalfPair(k.z) || !finiteHalfPair(k.w) ||
               !finiteHalfPair(v.x) || !finiteHalfPair(v.y) || !finiteHalfPair(v.z) || !finiteHalfPair(v.w);
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) {
        atomicAnd(flag, 0);
    }
}

template <typename Attention, bool PruneMask>
__global__ void __launch_bounds__(Attention::kNumThreads, Attention::kMinBlocksPerSm)
    attentionPrefillKernel(typename Attention::Params p, int kvHeads, int maxKvLen, const int* finiteKVFlag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int batch = blockIdx.z;
    const int head = blockIdx.y;
    const int queryStart = blockIdx.x * Attention::kQueriesPerBlock;
    const int kvHead = head / (p.num_heads / kvHeads);
    if (queryStart >= p.num_queries) {
        return;
    }
    p.query_ptr += int64_t(batch) * p.q_strideB + queryStart * p.q_strideM + head * p.head_dim;
    p.key_ptr += (batch * kvHeads + kvHead) * p.head_dim;
    p.value_ptr += int64_t(batch * kvHeads + kvHead) * maxKvLen * p.head_dim;
    p.output_ptr += int64_t(batch * p.num_queries + queryStart) * p.o_strideM + head * p.head_dim;
    if (p.output_accum_ptr != nullptr) {
        p.output_accum_ptr += int64_t(batch * p.num_queries + queryStart) * p.o_strideM + head * p.head_dim;
    } else {
        p.output_accum_ptr = reinterpret_cast<float*>(p.output_ptr);
    }
    if (p.attn_bias_ptr != nullptr) {
        p.attn_bias_ptr += int64_t(batch) * p.bias_strideB;
    }
    p.num_keys_absolute = p.num_keys;
    if (p.custom_mask_type != Attention::NoCustomMask) {
        p.causal_diagonal_offset = p.num_keys - p.num_queries;
        p.num_keys = min(p.num_keys, queryStart + p.causal_diagonal_offset + Attention::kQueriesPerBlock);
    }

    // A visible last-column entry proves that no trailing key block can be removed.
    if (PruneMask && finiteKVFlag != nullptr && *finiteKVFlag != 0 && p.attn_bias_ptr != nullptr &&
        reinterpret_cast<const unsigned short*>(
            p.attn_bias_ptr)[int64_t(queryStart) * p.bias_strideM + p.num_keys - 1] == 0xfc00) {
        const int rowCount = min(p.num_queries - queryStart, Attention::kQueriesPerBlock);
        const int thread = threadIdx.x + blockDim.x * threadIdx.y;
        const int threads = blockDim.x * blockDim.y;
        bool canPrune = true;
        // A retained finite score makes clipped -inf tail weights underflow to exact zero.
        if (kPrefillRoundScoresToHalf) {
            const int lane = thread & 31;
            const int warp = thread / 32;
            int unsafe = 0;
            for (int row = warp; row < rowCount; row += threads / 32) {
                float dot = 0.0f, sumAbs = 0.0f;
                for (int d = lane; d < p.head_dim; d += 32) {
                    const float q = float(p.query_ptr[int64_t(row) * p.q_strideM + d]);
                    const float k = float(p.key_ptr[d]);
                    dot = fmaf(q, k, dot);
                    sumAbs = fmaf(fabsf(q), fabsf(k), sumAbs);
                }
                for (int distance = 16; distance > 0; distance >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, distance);
                    sumAbs += __shfl_xor_sync(0xffffffff, sumAbs, distance);
                }
                const float mask = float(p.attn_bias_ptr[int64_t(queryStart + row) * p.bias_strideM]);
                const float score = fmaf(dot, p.scale, mask);
                const float error = 4.0f * FLT_EPSILON * (p.head_dim * sumAbs * fabsf(p.scale) + fabsf(mask));
                if (lane == 0) {
                    unsafe |= !isfinite(score) || !isfinite(error) || score - error <= -65000.0f;
                }
            }
            canPrune = !__syncthreads_or(unsafe);
        }
        if (canPrune) {
            int keyBlockEnd = ((p.num_keys + 127) / 128) * 128;
            while (keyBlockEnd > 128) {
                int unmasked = 0;
                for (int i = thread; i < rowCount * 128; i += threads) {
                    const int row = i / 128;
                    const int col = keyBlockEnd - 128 + i % 128;
                    if (col < p.num_keys) {
                        const auto* mask = reinterpret_cast<const unsigned short*>(p.attn_bias_ptr);
                        // Only exact negative infinity is masked; finite values and NaNs retain the block.
                        unmasked |= mask[int64_t(queryStart + row) * p.bias_strideM + col] != 0xfc00;
                    }
                }
                if (__syncthreads_or(unmasked)) {
                    break;
                }
                keyBlockEnd -= 128;
            }
            p.num_keys = min(p.num_keys, keyBlockEnd);
        }
    }
    p.num_queries -= queryStart;
    p.num_batches = 0;
    Attention::attention_kernel(p);
#endif
}

template <int HeadDim, int TileQ, int TileK, bool PruneMask = false>
static bool runAttentionPrefill(const __half* query, const __half* key, const __half* value, __half* output,
                                float* outputAccum, const __half* additiveMask, int batch, int querySeqLen,
                                int keySeqLen, int maxKvLen, int queryHeads, int kvHeads, int maskKvLen, bool causal,
                                float scale, cudaStream_t stream, int* finiteKVFlag) {
    using Attention = AttentionKernel<cutlass::half_t, cutlass::arch::Sm80, true, TileQ, TileK, HeadDim, false, true,
                                      DefaultToBatchHook, kPrefillRoundScoresToHalf>;
    typename Attention::Params p;
    p.query_ptr = reinterpret_cast<cutlass::half_t*>(const_cast<__half*>(query));
    p.key_ptr = reinterpret_cast<cutlass::half_t*>(const_cast<__half*>(key));
    p.value_ptr = reinterpret_cast<cutlass::half_t*>(const_cast<__half*>(value));
    p.output_ptr = reinterpret_cast<cutlass::half_t*>(output);
    p.output_accum_ptr = Attention::kNeedsOutputAccumulatorBuffer ? outputAccum : nullptr;
    p.attn_bias_ptr = reinterpret_cast<cutlass::half_t*>(const_cast<__half*>(additiveMask));
    p.num_batches = batch;
    p.num_heads = queryHeads;
    p.num_queries = querySeqLen;
    p.num_keys = keySeqLen;
    p.head_dim = HeadDim;
    p.head_dim_value = HeadDim;
    p.scale = scale;
    p.custom_mask_type = causal ? Attention::CausalFromBottomRight : Attention::NoCustomMask;
    p.q_strideM = queryHeads * HeadDim;
    p.k_strideM = batch * kvHeads * HeadDim;
    p.v_strideM = HeadDim;
    p.o_strideM = queryHeads * HeadDim;
    p.q_strideB = int64_t(querySeqLen) * p.q_strideM;
    p.bias_strideM = additiveMask != nullptr ? maskKvLen : 0;
    p.bias_strideB = int64_t(querySeqLen) * p.bias_strideM;

    constexpr auto kernel = attentionPrefillKernel<Attention, PruneMask>;
    constexpr int sharedBytes = sizeof(typename Attention::SharedStorage);
    if (sharedBytes > 0xc000) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sharedBytes) != cudaSuccess) {
            return false;
        }
    }
    if (PruneMask) {
        const int64_t activeHeadWords = int64_t(keySeqLen) * HeadDim / 8;
        const int64_t words = int64_t(batch) * kvHeads * activeHeadWords;
        const int blocks = int((words + 255) / 256 < 1024 ? (words + 255) / 256 : 1024);
        initializeAttentionFiniteFlag<<<1, 1, 0, stream>>>(finiteKVFlag);
        checkAttentionFiniteKV<<<blocks, 256, 0, stream>>>(reinterpret_cast<const uint4*>(key),
                                                           reinterpret_cast<const uint4*>(value), finiteKVFlag, words,
                                                           activeHeadWords, int64_t(maxKvLen) * HeadDim / 8);
    }
    kernel<<<p.getBlocksGrid(), p.getThreadsGrid(), sharedBytes, stream>>>(p, kvHeads, maxKvLen, finiteKVFlag);
    return true;
}

bool launchAttentionPrefill(const __half* query, const __half* key, const __half* value, __half* output,
                            float* outputAccum, const __half* additiveMask, int batch, int querySeqLen, int keySeqLen,
                            int maxKvLen, int queryHeads, int kvHeads, int headDim, int maskKvLen, bool causal,
                            float scale, cudaStream_t stream, int* finiteKVFlag) {
    if (batch <= 0 || querySeqLen <= 1 || keySeqLen <= 0 || maxKvLen < keySeqLen || queryHeads <= 0 || kvHeads <= 0 ||
        queryHeads % kvHeads != 0 || (headDim != 128 && headDim != 256) || (headDim > 128 && outputAccum == nullptr) ||
        (causal && keySeqLen < querySeqLen)) {
        return false;
    }
    // CUTLASS's vectorized bias iterator requires full, eight-element aligned rows.
    if (additiveMask != nullptr && (maskKvLen != keySeqLen || maskKvLen % 8 != 0)) {
        return false;
    }

    const bool trimMaskedKeys = finiteKVFlag != nullptr && additiveMask != nullptr && querySeqLen >= 512 &&
                                keySeqLen > 128 && scale > 0.0f && scale <= 1.0f;
    if (headDim == 128) {
        if (trimMaskedKeys) {
            return runAttentionPrefill<128, 32, 128, true>(query, key, value, output, outputAccum, additiveMask, batch,
                                                           querySeqLen, keySeqLen, maxKvLen, queryHeads, kvHeads,
                                                           maskKvLen, causal, scale, stream, finiteKVFlag);
        }
        return runAttentionPrefill<128, 32, 128, false>(query, key, value, output, outputAccum, additiveMask, batch,
                                                        querySeqLen, keySeqLen, maxKvLen, queryHeads, kvHeads,
                                                        maskKvLen, causal, scale, stream, finiteKVFlag);
    }
    if (trimMaskedKeys) {
        return runAttentionPrefill<256, 32, 128, true>(query, key, value, output, outputAccum, additiveMask, batch,
                                                       querySeqLen, keySeqLen, maxKvLen, queryHeads, kvHeads, maskKvLen,
                                                       causal, scale, stream, finiteKVFlag);
    }
    return runAttentionPrefill<256, 32, 128, false>(query, key, value, output, outputAccum, additiveMask, batch,
                                                    querySeqLen, keySeqLen, maxKvLen, queryHeads, kvHeads, maskKvLen,
                                                    causal, scale, stream, finiteKVFlag);
}

template <typename Kernel>
__global__ void __launch_bounds__(Kernel::kThreadCount) attentionPrefillGemmKernel(typename Kernel::Params params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char storage[];
    Kernel kernel;
    kernel(params, *reinterpret_cast<typename Kernel::SharedStorage*>(storage));
#endif
}

// Bit 1 means all active Q/K/V are finite; bit 2 means an exact causal
// additive mask and an overflow-safe scale. Device flags avoid host readback.
__global__ void initializeAttentionPrefillPruneFlags(int* flags, int initial) {
    if (threadIdx.x == 0)
        *flags = initial;
}

__device__ __forceinline__ bool attentionPrefillFiniteWord(unsigned x) {
    return (x & 0x7c00u) != 0x7c00u && (x & 0x7c000000u) != 0x7c000000u;
}
__device__ __forceinline__ bool attentionPrefillFiniteVector(uint4 x) {
    return attentionPrefillFiniteWord(x.x) && attentionPrefillFiniteWord(x.y) && attentionPrefillFiniteWord(x.z) &&
           attentionPrefillFiniteWord(x.w);
}
__global__ void validateAttentionPrefillPruneInputs(const half* q, const half* k, const half* v, const half* mask,
                                                    int qCount, int kCount, int valueCount, int Q, int N, int maxKv,
                                                    int D, int* flags) {
    const int stride = blockDim.x * gridDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    bool badFinite = false, badMask = false;
    for (int i = tid; i < qCount / 8; i += stride)
        badFinite = badFinite || !attentionPrefillFiniteVector(reinterpret_cast<const uint4*>(q)[i]);
    for (int i = tid; i < kCount / 8; i += stride)
        badFinite = badFinite || !attentionPrefillFiniteVector(reinterpret_cast<const uint4*>(k)[i]);
    for (int i = tid; i < valueCount / 8; i += stride) {
        int h = i / (N * D / 8), p = i % (N * D / 8);
        badFinite =
            badFinite || !attentionPrefillFiniteVector(reinterpret_cast<const uint4*>(v)[h * maxKv * D / 8 + p]);
    }
    const int vectorsPerRow = N / 8;
    for (int i = tid; i < Q * vectorsPerRow; i += stride) {
        int row = i / vectorsPerRow, col = (i % vectorsPerRow) * 8, cutoff = row + N - Q;
        const uint4 x = reinterpret_cast<const uint4*>(mask)[i];
        if (col + 7 <= cutoff) {
            badMask = badMask || (((x.x | x.y | x.z | x.w) & 0x7fff7fffu) != 0);
        } else if (col > cutoff) {
            badMask =
                badMask || ((x.x ^ 0xfc00fc00u) | (x.y ^ 0xfc00fc00u) | (x.z ^ 0xfc00fc00u) | (x.w ^ 0xfc00fc00u)) != 0;
        } else {
            unsigned words[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned bits = (words[j / 2] >> (16 * (j % 2))) & 0xffff;
                badMask = badMask || (col + j <= cutoff ? ((bits & 0x7fff) != 0) : bits != 0xfc00);
            }
        }
    }
    int bits = (badFinite ? 1 : 0) | (badMask ? 2 : 0);
    if (bits)
        atomicAnd(flags, ~bits);
}

template <typename Kernel>
__global__ void __launch_bounds__(Kernel::kThreadCount)
    attentionPrefillPrunedGemmKernel(typename Kernel::Params params, const int* flags, const int* rowLast, int mode,
                                     int queryOffset, int querySeqLen, int group, int groupIndex, int queryPiece) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char storage[];
    typename Kernel::ThreadblockSwizzle swizzle;
    auto tile = swizzle.get_tile_offset(params.swizzle_log_tile);
    int row = tile.m() * Kernel::Mma::Shape::kM;
    int col = tile.n() * Kernel::Mma::Shape::kN;
    bool finite = flags && (*flags & 1);
    // QK future tiles contain only -Inf additive mask. Write exact clamp floor
    // directly; do not depend on zero-iteration multistage prologue behavior.
    if (mode == 1 && finite && (*flags & 2) &&
        col > queryOffset + min(row + Kernel::Mma::Shape::kM, params.problem_size.m()) - 1 + params.problem_size.n() -
                  querySeqLen) {
        for (int b = swizzle.get_batch_idx(); b < params.batch_count; b += gridDim.z)
            for (int i = threadIdx.x; i < Kernel::Mma::Shape::kM * Kernel::Mma::Shape::kN; i += blockDim.x) {
                int r = row + i / Kernel::Mma::Shape::kN;
                int c = col + i % Kernel::Mma::Shape::kN;
                if (r < params.problem_size.m() && c < params.problem_size.n())
                    params.ref_D.data()[b * params.stride_D + r * params.ref_D.layout().stride(0) + c] =
                        cutlass::half_t(-65504.f);
            }
        return;
    }
    // For current supported KV-head counts grid.z == batch count. This is
    // checked by the host helper before enabling this per-CTA K limit.
    if (mode == 2 && finite && rowLast) {
        __shared__ int last[Kernel::kThreadCount];
        int extent = 0;
        int head = swizzle.get_batch_idx() * group + groupIndex;
        for (int r = row + threadIdx.x; r < min(row + Kernel::Mma::Shape::kM, params.problem_size.m()); r += blockDim.x)
            extent = max(extent, rowLast[head * queryPiece + r]);
        last[threadIdx.x] = extent;
        __syncthreads();
        for (int step = blockDim.x / 2; step; step /= 2) {
            if (threadIdx.x < step)
                last[threadIdx.x] = max(last[threadIdx.x], last[threadIdx.x + step]);
            __syncthreads();
        }
        int keep = min(params.problem_size.k(), ((last[0] + 31) / 32) * 32);
        params.problem_size.k() = keep;
        params.gemm_k_iterations = (keep + 31) / 32;
    }
    Kernel kernel;
    kernel(params, *reinterpret_cast<typename Kernel::SharedStorage*>(storage));
#endif
}

template <typename LayoutB, typename OutputOp>
using PrefillGemm = cutlass::gemm::device::GemmBatched<
    cutlass::half_t, cutlass::layout::RowMajor, cutlass::half_t, LayoutB, cutlass::half_t, cutlass::layout::RowMajor,
    float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<64, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>, OutputOp,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, 3>;

using PrefillQkGemm = PrefillGemm<cutlass::layout::ColumnMajor,
                                  cutlass::epilogue::thread::LinearCombinationClamp<cutlass::half_t, 8, float, float>>;
using PrefillPvGemm = PrefillGemm<cutlass::layout::RowMajor,
                                  cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 8, float, float>>;

template <typename Gemm>
static bool launchPrefillGemm(const typename Gemm::Arguments& args, cudaStream_t stream,
                              const int* pruneFlags = nullptr, const int* rowLast = nullptr, int mode = 0,
                              int queryOffset = 0, int querySeqLen = 0, int group = 0, int groupIndex = 0,
                              int queryPiece = 0) {
    if (Gemm::can_implement(args) != cutlass::Status::kSuccess)
        return false;
    using Kernel = typename Gemm::GemmKernel;
    typename Gemm::ThreadblockSwizzle swizzle;
    const auto tiles = swizzle.get_tiled_shape(
        args.problem_size, {Gemm::ThreadblockShape::kM, Gemm::ThreadblockShape::kN, Gemm::ThreadblockShape::kK},
        args.batch_count);
    typename Kernel::Params params{args.problem_size,
                                   tiles,
                                   args.ref_A.non_const_ref(),
                                   args.stride_A,
                                   args.ref_B.non_const_ref(),
                                   args.stride_B,
                                   args.ref_C.non_const_ref(),
                                   args.stride_C,
                                   args.ref_D,
                                   args.stride_D,
                                   args.epilogue,
                                   args.batch_count};
    if (pruneFlags) {
        attentionPrefillPrunedGemmKernel<Kernel>
            <<<swizzle.get_grid_shape(tiles), Kernel::kThreadCount, sizeof(typename Kernel::SharedStorage), stream>>>(
                params, pruneFlags, rowLast, mode, queryOffset, querySeqLen, group, groupIndex, queryPiece);
    } else {
        attentionPrefillGemmKernel<Kernel>
            <<<swizzle.get_grid_shape(tiles), Kernel::kThreadCount, sizeof(typename Kernel::SharedStorage), stream>>>(
                params);
    }
    return true;
}

// Each CTA owns one query head/tile; grouped query heads share the same KV base.
template <typename Kernel>
__global__ void __launch_bounds__(Kernel::kThreadCount)
    attentionPrefillGqaGemmKernel(typename Kernel::Params params, int group, int64_t kvStride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char storage[];
    typename Kernel::ThreadblockSwizzle swizzle;
    const int queryHead = swizzle.get_batch_idx();
    params.ref_B.add_pointer_offset(int64_t(queryHead / group) * kvStride);
    Kernel kernel;
    kernel(params, *reinterpret_cast<typename Kernel::SharedStorage*>(storage));
#endif
}

template <typename Gemm>
static bool launchPrefillGqaGemm(const typename Gemm::Arguments& args, int group, int64_t kvStride,
                                 cudaStream_t stream) {
    if (Gemm::can_implement(args) != cutlass::Status::kSuccess)
        return false;
    using Kernel = typename Gemm::GemmKernel;
    typename Gemm::ThreadblockSwizzle swizzle;
    const auto tiles = swizzle.get_tiled_shape(
        args.problem_size, {Gemm::ThreadblockShape::kM, Gemm::ThreadblockShape::kN, Gemm::ThreadblockShape::kK},
        args.batch_count);
    const auto grid = swizzle.get_grid_shape(tiles);
    // The wrapper's KV base must serve exactly one batch index per CTA.
    if (grid.z != args.batch_count)
        return false;
    typename Kernel::Params params{args.problem_size,
                                   tiles,
                                   args.ref_A.non_const_ref(),
                                   args.stride_A,
                                   args.ref_B.non_const_ref(),
                                   args.stride_B,
                                   args.ref_C.non_const_ref(),
                                   args.stride_C,
                                   args.ref_D,
                                   args.stride_D,
                                   args.epilogue,
                                   args.batch_count};
    attentionPrefillGqaGemmKernel<Kernel>
        <<<grid, Kernel::kThreadCount, sizeof(typename Kernel::SharedStorage), stream>>>(params, group, kvStride);
    return true;
}

static bool prefillGqaBatchEnabled(int queryHeads, const int* pruneFlags) {
    const char* flag = std::getenv("MNN_CUDA_ATTENTION_GQA_BATCH");
    return flag && std::strcmp(flag, "1") == 0 && !pruneFlags && queryHeads <= 65535;
}

static bool validPruneInputs(int batch, int querySeqLen, int keySeqLen, int queryHeads, int kvHeads, int headDim) {
    return batch == 1 && querySeqLen == keySeqLen && keySeqLen > 0 && keySeqLen % 8 == 0 &&
           keySeqLen <= 256 * 16 && queryHeads > 0 && kvHeads > 0 && kvHeads <= 65535 &&
           queryHeads % kvHeads == 0 && (headDim == 128 || headDim == 256) &&
           int64_t(queryHeads) * querySeqLen * headDim <= INT_MAX;
}

bool attentionPrefillPruningSupported(int batch, int querySeqLen, int queryOffset, int queryPiece, int keySeqLen,
                                      int queryHeads, int kvHeads, int headDim) {
    return validPruneInputs(batch, querySeqLen, keySeqLen, queryHeads, kvHeads, headDim) &&
           queryOffset == 0 && queryPiece > 0 && queryPiece < querySeqLen &&
           int64_t(queryHeads) * queryPiece * keySeqLen <= INT_MAX;
}

bool launchAttentionPrefillPruneValidation(const half* query, const half* key, const half* value, const half* mask,
                                           int* flags, int batch, int querySeqLen, int keySeqLen, int maxKvLen,
                                           int queryHeads, int kvHeads, int headDim, float scale, cudaStream_t stream) {
    if (!validPruneInputs(batch, querySeqLen, keySeqLen, queryHeads, kvHeads, headDim) ||
        !query || !key || !value || !mask || !flags || maxKvLen < keySeqLen ||
        maxKvLen > INT_MAX / (kvHeads * headDim) ||
        (reinterpret_cast<uintptr_t>(query) | reinterpret_cast<uintptr_t>(key) | reinterpret_cast<uintptr_t>(value) |
         reinterpret_cast<uintptr_t>(mask)) %
                16 !=
            0 ||
        reinterpret_cast<uintptr_t>(flags) % alignof(int) != 0 || !std::isfinite(scale) ||
        double(std::abs(scale)) * headDim * 65504.0 * 65504.0 > double(FLT_MAX)) {
        return false;
    }
    initializeAttentionPrefillPruneFlags<<<1, 32, 0, stream>>>(flags, 3);
    validateAttentionPrefillPruneInputs<<<256, 256, 0, stream>>>(
        query, key, value, mask, querySeqLen * queryHeads * headDim, keySeqLen * kvHeads * headDim,
        kvHeads * keySeqLen * headDim, querySeqLen, keySeqLen, maxKvLen, headDim, flags);
    return true;
}

// A fully -Inf mask suffix clamps to -65504 for finite, infinite and NaN QK scores.
// PV may omit an all-zero probability suffix only when the corresponding value head is finite.
template <bool Packed, bool Append>
static __global__ void preparePrefillTiles(const half* mask, const half* key, const half* value, int length, int kvHeads,
                                             int maxKv, int* flags, uint2* packedKey, uint2* packedValue,
                                             half* keyCache, half* valueCache) {
    const int tile = blockIdx.x;
    bool invalid = false;
    const int tiles = length / 32;
    if (tile < tiles) {
        const int first = (tile + 1) * 32;
        for (int i = threadIdx.x; i < 32 * (length / 8); i += blockDim.x) {
            if ((i % (length / 8)) * 8 < first) continue;
            const uint4 values = reinterpret_cast<const uint4*>(mask + tile * 32 * length)[i];
            constexpr unsigned negInf = 0xfc00fc00u;
            invalid |= ((values.x ^ negInf) | (values.y ^ negInf) | (values.z ^ negInf) | (values.w ^ negInf)) != 0;
        }
    } else {
        const int head = (tile - tiles) / tiles, keyBase = ((tile - tiles) % tiles) * 32;
        __shared__ __align__(16) half keyTile[Packed ? 32 : 1][136];
        __shared__ __align__(16) half valueTile[Packed ? 32 : 1][136];
        for (int i = threadIdx.x; i < 32 * 128 / 8; i += blockDim.x) {
            const int row = i / 16, col = i % 16 * 8;
            const int src = ((keyBase + row) * kvHeads + head) * 128 + col;
            const int cache = (head * maxKv + keyBase + row) * 128 + col;
            const uint4 v = *reinterpret_cast<const uint4*>(value + (Append ? src : cache));
            invalid |= !attentionPrefillFiniteVector(v);
            if (Packed) {
                const uint4 k = *reinterpret_cast<const uint4*>(key + src);
                *reinterpret_cast<uint4*>(&keyTile[row][col]) = k;
                *reinterpret_cast<uint4*>(&valueTile[row][col]) = v;
                if (Append) {
                    *reinterpret_cast<uint4*>(keyCache + src) = k;
                    *reinterpret_cast<uint4*>(valueCache + cache) = v;
                }
            }
        }
        // Materialize each B fragment once across query heads sharing this KV head.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (Packed) {
            __syncthreads();
            const int lane = threadIdx.x % 32;
            for (int i = threadIdx.x; i < 32 * 128 / 4; i += blockDim.x) {
                const int fragment = i / 32;
                const int row = fragment / 8 * 8 + lane % 8, col = fragment % 8 * 16 + (lane / 8 % 2) * 8;
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&keyTile[row][col]));
                uint2 k, v;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(k.x), "=r"(k.y) : "r"(addr));
                addr = static_cast<unsigned>(__cvta_generic_to_shared(&valueTile[fragment / 16 * 16 + lane % 16]
                                                                                [fragment % 16 * 8]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(v.x), "=r"(v.y) : "r"(addr));
                const int dest = (head * length + keyBase) * 32 + i;
                packedKey[dest] = k;
                packedValue[dest] = v;
            }
        }
#endif
    }
    const int valid = !__syncthreads_or(invalid);
    if (threadIdx.x == 0) flags[tile] = valid;
}

bool launchTiledPrefill(const half* q, const half* k, const half* v, const half* mask, half* output, int* flags,
                               int flagCount, int length, int heads, int kvHeads, int maxKv, float scale, cudaStream_t stream,
                               half* keyCache, half* valueCache) {
    if (!q || !k || !v || !mask || !output || !flags || !tiledPrefillLength(length) || kvHeads <= 0 || heads <= 0 || heads % kvHeads ||
        heads > INT_MAX / (length * 128) || heads > 65535 || flagCount < tiledPrefillFlags(length, kvHeads) ||
        reinterpret_cast<uintptr_t>(flags) % alignof(int) || maxKv < length || maxKv > INT_MAX / (kvHeads * 128LL) ||
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v) |
          reinterpret_cast<uintptr_t>(output) | reinterpret_cast<uintptr_t>(mask)) & 15) ||
        !std::isfinite(scale) || std::abs(scale) > 1.0f) return false;
    const bool append = keyCache != nullptr;
    if (append != (valueCache != nullptr) ||
        ((reinterpret_cast<uintptr_t>(keyCache) | reinterpret_cast<uintptr_t>(valueCache)) & 15)) return false;
    const int tiles = (1 + kvHeads) * (length / 32);
    const int flagsSize = tiledPrefillFlags(length, kvHeads);
    const int workspace = tiledPrefillWorkspace(length, heads, kvHeads);
    if (workspace > flagsSize && flagCount >= workspace &&
        reinterpret_cast<uintptr_t>(flags) % alignof(uint2) == 0) {
        auto packedKey = reinterpret_cast<uint2*>(flags + flagsSize);
        auto packedValue = packedKey + kvHeads * length * 128 / 4;
        if (append) {
            preparePrefillTiles<true, true><<<tiles, 256, 0, stream>>>(
                mask, k, v, length, kvHeads, maxKv, flags, packedKey, packedValue, keyCache, valueCache);
        } else {
            preparePrefillTiles<true, false><<<tiles, 256, 0, stream>>>(
                mask, k, v, length, kvHeads, maxKv, flags, packedKey, packedValue, nullptr, nullptr);
        }
        attentionPrefillBlock<true><<<dim3(length / 32, heads), 256, 0, stream>>>(
            q, k, v, mask, output, length, heads, kvHeads, maxKv, scale, flags, packedKey, packedValue);
    } else {
        if (append) return false;
        preparePrefillTiles<false, false><<<tiles, 256, 0, stream>>>(
            mask, k, v, length, kvHeads, maxKv, flags, nullptr, nullptr, nullptr, nullptr);
        attentionPrefillBlock<false><<<dim3(length / 32, heads), 256, 0, stream>>>(
            q, k, v, mask, output, length, heads, kvHeads, maxKv, scale, flags, nullptr, nullptr);
    }
    return true;
}

static bool validGemmPrefill(int batch, int querySeqLen, int queryOffset, int queryPiece, int keySeqLen, int queryHeads,
                             int kvHeads, int headDim) {
    return batch == 1 && querySeqLen > 1 && queryOffset >= 0 && queryPiece > 0 &&
           queryOffset + queryPiece <= querySeqLen && keySeqLen > 0 && keySeqLen % 8 == 0 && queryHeads > 0 &&
           kvHeads > 0 && queryHeads % kvHeads == 0 && (headDim == 128 || headDim == 256);
}

bool launchAttentionPrefillQK(const __half* query, const __half* key, const __half* mask, __half* scores, int batch,
                              int querySeqLen, int queryOffset, int queryPiece, int keySeqLen, int queryHeads,
                              int kvHeads, int headDim, int maskKvLen, float scale, cudaStream_t stream,
                              const int* pruneFlags) {
    if (!validGemmPrefill(batch, querySeqLen, queryOffset, queryPiece, keySeqLen, queryHeads, kvHeads, headDim) ||
        query == nullptr || key == nullptr || mask == nullptr || scores == nullptr || maskKvLen != keySeqLen) {
        return false;
    }
    if (!attentionPrefillPruningSupported(batch, querySeqLen, queryOffset, queryPiece, keySeqLen, queryHeads, kvHeads,
                                          headDim)) {
        pruneFlags = nullptr;
    }
    const int group = queryHeads / kvHeads;
    if (prefillGqaBatchEnabled(queryHeads, pruneFlags)) {
        const auto* q = reinterpret_cast<const cutlass::half_t*>(query) + int64_t(queryOffset) * queryHeads * headDim;
        const auto* k = reinterpret_cast<const cutlass::half_t*>(key);
        const auto* c = reinterpret_cast<const cutlass::half_t*>(mask) + int64_t(queryOffset) * keySeqLen;
        auto* d = reinterpret_cast<cutlass::half_t*>(scores);
        typename PrefillQkGemm::Arguments args{{queryPiece, keySeqLen, headDim},
                                               {q, queryHeads * headDim},
                                               headDim,
                                               {k, kvHeads * headDim},
                                               0,
                                               {c, keySeqLen},
                                               0,
                                               {d, keySeqLen},
                                               int64_t(queryPiece) * keySeqLen,
                                               {scale, 1.0f},
                                               queryHeads};
        return launchPrefillGqaGemm<PrefillQkGemm>(args, group, headDim, stream);
    }
    for (int g = 0; g < group; ++g) {
        const auto* q =
            reinterpret_cast<const cutlass::half_t*>(query) + queryOffset * queryHeads * headDim + g * headDim;
        const auto* k = reinterpret_cast<const cutlass::half_t*>(key);
        const auto* c = reinterpret_cast<const cutlass::half_t*>(mask) + queryOffset * keySeqLen;
        auto* d = reinterpret_cast<cutlass::half_t*>(scores) + g * queryPiece * keySeqLen;
        typename PrefillQkGemm::Arguments args{{queryPiece, keySeqLen, headDim},
                                               {q, queryHeads * headDim},
                                               int64_t(group) * headDim,
                                               {k, kvHeads * headDim},
                                               headDim,
                                               {c, keySeqLen},
                                               0,
                                               {d, keySeqLen},
                                               int64_t(group) * queryPiece * keySeqLen,
                                               {scale, 1.0f},
                                               kvHeads};
        if (!launchPrefillGemm<PrefillQkGemm>(args, stream, pruneFlags, nullptr, 1, queryOffset, querySeqLen, group, g,
                                              queryPiece))
            return false;
    }
    return true;
}

bool launchAttentionPrefillPV(const __half* probabilities, const __half* value, __half* output, int batch,
                              int querySeqLen, int queryOffset, int queryPiece, int keySeqLen, int maxKvLen,
                              int queryHeads, int kvHeads, int headDim, cudaStream_t stream, const int* pruneFlags,
                              const int* rowLast) {
    if (!validGemmPrefill(batch, querySeqLen, queryOffset, queryPiece, keySeqLen, queryHeads, kvHeads, headDim) ||
        probabilities == nullptr || value == nullptr || output == nullptr || maxKvLen < keySeqLen) {
        return false;
    }
    if (!attentionPrefillPruningSupported(batch, querySeqLen, queryOffset, queryPiece, keySeqLen, queryHeads, kvHeads,
                                          headDim)) {
        pruneFlags = nullptr;
    }
    const int group = queryHeads / kvHeads;
    if (prefillGqaBatchEnabled(queryHeads, pruneFlags)) {
        const auto* a = reinterpret_cast<const cutlass::half_t*>(probabilities);
        const auto* b = reinterpret_cast<const cutlass::half_t*>(value);
        auto* d = reinterpret_cast<cutlass::half_t*>(output) + int64_t(queryOffset) * queryHeads * headDim;
        typename PrefillPvGemm::Arguments args{{queryPiece, headDim, keySeqLen},
                                               {a, keySeqLen},
                                               int64_t(queryPiece) * keySeqLen,
                                               {b, headDim},
                                               0,
                                               {d, queryHeads * headDim},
                                               headDim,
                                               {d, queryHeads * headDim},
                                               headDim,
                                               {1.0f, 0.0f},
                                               queryHeads};
        return launchPrefillGqaGemm<PrefillPvGemm>(args, group, int64_t(maxKvLen) * headDim, stream);
    }
    for (int g = 0; g < group; ++g) {
        const auto* a = reinterpret_cast<const cutlass::half_t*>(probabilities) + g * queryPiece * keySeqLen;
        const auto* b = reinterpret_cast<const cutlass::half_t*>(value);
        auto* d = reinterpret_cast<cutlass::half_t*>(output) + queryOffset * queryHeads * headDim + g * headDim;
        typename PrefillPvGemm::Arguments args{{queryPiece, headDim, keySeqLen},
                                               {a, keySeqLen},
                                               int64_t(group) * queryPiece * keySeqLen,
                                               {b, headDim},
                                               int64_t(maxKvLen) * headDim,
                                               {d, queryHeads * headDim},
                                               int64_t(group) * headDim,
                                               {d, queryHeads * headDim},
                                               int64_t(group) * headDim,
                                               {1.0f, 0.0f},
                                               kvHeads};
        if (!launchPrefillGemm<PrefillPvGemm>(args, stream, rowLast ? pruneFlags : nullptr, rowLast, 2, queryOffset,
                                              querySeqLen, group, g, queryPiece))
            return false;
    }
    return true;
}

} // namespace CUDA
} // namespace MNN
#endif
