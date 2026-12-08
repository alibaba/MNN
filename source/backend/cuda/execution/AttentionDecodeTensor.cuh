#ifndef MNN_CUDA_ATTENTION_DECODE_TENSOR_CUH
#define MNN_CUDA_ATTENTION_DECODE_TENSOR_CUH

#include "AttentionDecode.cuh"
#include <mma.h>

namespace MNN {
namespace CUDA {

template <int HeadDim, int Tokens = 64>
__global__ void attentionDecodeTensorKernel(
    const half* __restrict__ query, const half* __restrict__ key, const half* __restrict__ value, const void* mask,
    half* __restrict__ output, float* __restrict__ partialOutput, float* __restrict__ partialMeta,
    int batch, int queryHeads, int kvHeads, int kvLength, int kvCapacity,
    int maskLength, int maskType, float scale, int splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int batchIndex = blockIdx.x / kvHeads;
    const int kvHead = blockIdx.x % kvHeads;
    const int head = batchIndex * queryHeads + kvHead * 4 + warp;
    const int split = blockIdx.y;
    const int fullTiles = kvLength / 16;
    const int first = (split * fullTiles / splits) * 16;
    const int end = split + 1 == splits ? kvLength : ((split + 1) * fullTiles / splits) * 16;
    const int count = end - first;
    const half* q = query + (batchIndex * queryHeads + kvHead * 4) * HeadDim;
    const half* v = value + (batchIndex * kvHeads + kvHead) * kvCapacity * HeadDim;
    constexpr int ValueTile = HeadDim == 128 ? 64 : 32;
    __shared__ __align__(32) half sharedData[ValueTile * HeadDim];
    half* sharedQuery = sharedData;
    half* tailKey = sharedData + 16 * HeadDim;
    __shared__ __align__(32) float scores[16 * Tokens];
    __shared__ float weights[4 * Tokens];
    for (int i = threadIdx.x; i < 16 * HeadDim; i += blockDim.x)
        sharedQuery[i] = i < 4 * HeadDim ? q[i] : __float2half(0.0f);
    if (split + 1 == splits && kvLength % 16) {
        for (int i = threadIdx.x; i < 16 * HeadDim; i += blockDim.x) {
            const int token = (kvLength / 16) * 16 + i / HeadDim;
            tailKey[i] = token < kvLength
                ? key[((token * batch + batchIndex) * kvHeads + kvHead) * HeadDim + i % HeadDim]
                : __float2half(0.0f);
        }
    }
    __syncthreads();
    for (int tile = warp * 16; tile < count; tile += 64) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
        wmma::fill_fragment(c, 0.0f);
        const half* k = key + (((first + tile) * batch + batchIndex) * kvHeads + kvHead) * HeadDim;
        const bool tail = first + tile + 16 > end;
        #pragma unroll
        for (int d = 0; d < HeadDim; d += 16) {
            wmma::load_matrix_sync(a, sharedQuery + d, HeadDim);
            if (tail) wmma::load_matrix_sync(b, tailKey + d, HeadDim);
            else wmma::load_matrix_sync(b, k + d, batch * kvHeads * HeadDim);
            wmma::mma_sync(c, a, b, c);
        }
        wmma::store_matrix_sync(scores + tile, c, Tokens, wmma::mem_row_major);
    }
    __syncthreads();
    float localScores[(Tokens + 31) / 32];
    float maxScore = -CUDART_INF_F;
    #pragma unroll
    for (int t = 0; t < (Tokens + 31) / 32; ++t) {
        const int pos = lane + t * 32;
        const int token = first + pos;
        float score = pos < count ? scores[warp * Tokens + pos] * scale : -CUDART_INF_F;
        if (pos < count && maskType == 1 && token >= kvLength - maskLength)
            score += float(static_cast<const half*>(mask)[token - (kvLength - maskLength)]);
        else if (pos < count && maskType == 2 && static_cast<const int*>(mask)[token] == 0)
            score = -65504.0f;
        localScores[t] = score;
        maxScore = fmaxf(maxScore, score);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        maxScore = fmaxf(maxScore, __shfl_xor_sync(0xffffffff, maxScore, off));
    float sum = 0.0f;
    #pragma unroll
    for (int t = 0; t < (Tokens + 31) / 32; ++t) {
        const float w = maxScore == -CUDART_INF_F ? 0.0f : __expf(localScores[t] - maxScore);
        if (lane + t * 32 < Tokens) weights[warp * Tokens + lane + t * 32] = w;
        sum += w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, off);
    __syncwarp();
    float2 result[HeadDim / 64];
    #pragma unroll
    for (int i = 0; i < HeadDim / 64; ++i) result[i] = make_float2(0.0f, 0.0f);
    for (int begin = 0; begin < count; begin += ValueTile) {
        const int length = min(ValueTile, count - begin);
        for (int i = threadIdx.x; i < length * HeadDim / 8; i += blockDim.x) {
            reinterpret_cast<int4*>(sharedData)[i] =
                reinterpret_cast<const int4*>(v + (first + begin) * HeadDim)[i];
        }
        __syncthreads();
        #pragma unroll 4
        for (int t = 0; t < length; ++t) {
            const float w = weights[warp * Tokens + begin + t];
            #pragma unroll
            for (int i = 0; i < HeadDim / 64; ++i) {
                const half2 h = reinterpret_cast<const half2*>(sharedData + t * HeadDim)[lane + i * 32];
                const float2 x = __half22float2(h);
                result[i].x = fmaf(w, x.x, result[i].x);
                result[i].y = fmaf(w, x.y, result[i].y);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < HeadDim / 64; ++i) {
        const int d = lane * 2 + i * 64;
        if (splits == 1) {
            output[head * HeadDim + d] = __float2half(sum > 0 ? result[i].x / sum : 0.0f);
            output[head * HeadDim + d + 1] = __float2half(sum > 0 ? result[i].y / sum : 0.0f);
        } else {
            partialOutput[(split * batch * queryHeads + head) * HeadDim + d] = result[i].x;
            partialOutput[(split * batch * queryHeads + head) * HeadDim + d + 1] = result[i].y;
        }
    }
    if (splits > 1 && lane == 0) {
        const int index = (split * batch * queryHeads + head) * 2;
        partialMeta[index] = maxScore;
        partialMeta[index + 1] = sum;
    }
#endif
}

// The weights and denominator are identical for every output channel. Compute
// them once per head, preserving the original ascending split/FMA order.
template <int HeadDim>
__global__ void attentionDecodeTensorCombineKernel(
    const float* partialOutput, const float* partialMeta, half* output, int heads, int splits) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ float warpMax[HeadDim / 32];
    __shared__ float weights[128];
    __shared__ float localSums[128];
    __shared__ float maxScore;
    __shared__ float denominator;

    const float score = d < splits ? partialMeta[(d * heads + head) * 2] : -CUDART_INF_F;
    const float localSum = d < splits ? partialMeta[(d * heads + head) * 2 + 1] : 0.0f;
    float localMax = score;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffff, localMax, off));
    if (lane == 0) warpMax[warp] = localMax;
    __syncthreads();
    if (warp == 0) {
        float m = lane < HeadDim / 32 ? warpMax[lane] : -CUDART_INF_F;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
        if (lane == 0) maxScore = m;
    }
    __syncthreads();
    if (d < splits) {
        weights[d] = localSum == 0.0f ? 0.0f : __expf(score - maxScore);
        localSums[d] = localSum;
    }
    __syncthreads();
    if (d == 0) {
        float sum = 0.0f;
        for (int s = 0; s < splits; ++s) sum = fmaf(localSums[s], weights[s], sum);
        denominator = sum;
    }
    __syncthreads();
    float result = 0.0f;
    for (int s = 0; s < splits; ++s)
        result = fmaf(partialOutput[(s * heads + head) * HeadDim + d], weights[s], result);
    output[head * HeadDim + d] = __float2half(denominator > 0.0f ? result / denominator : 0.0f);
}

template <int HeadDim, int Tokens>
inline void launchAttentionDecodeTensorDim(
    const half* query, const half* key, const half* value, const void* mask, half* output,
    float* partialOutput, float* partialMeta, int batch, int queryHeads, int kvHeads,
    int kvLength, int kvCapacity, int maskLength, int maskType, float scale, int splits,
    cudaStream_t stream) {
    attentionDecodeTensorKernel<HeadDim, Tokens><<<dim3(batch * kvHeads, splits), 128, 0, stream>>>(
        query, key, value, mask, output, partialOutput, partialMeta, batch, queryHeads,
        kvHeads, kvLength, kvCapacity, maskLength, maskType, scale, splits);
    if (splits > 1)
        attentionDecodeTensorCombineKernel<HeadDim><<<batch * queryHeads, HeadDim, 0, stream>>>(
            partialOutput, partialMeta, output, batch * queryHeads, splits);
}



template <int HeadDim>
inline bool launchAttentionDecodeTensorHead(
    const half* query, const half* key, const half* value, const void* mask, half* output,
    float* partialOutput, float* partialMeta, int batch, int queryHeads, int kvHeads,
    int kvLength, int kvCapacity, int maskLength, int maskType, float scale,
    cudaStream_t stream, int maxSplits) {
    const int requestedSplits = HeadDim == 256 ? (kvLength <= 4096 ? 64 : 128) : 32;
    const int splits = std::min(std::min(requestedSplits, maxSplits), std::max(1, kvLength / 16));
    const int tiles = kvLength / 16;
    const int maxLength = ((tiles + splits - 1) / splits) * 16 + kvLength % 16;
    if (maxLength <= 64) {
        launchAttentionDecodeTensorDim<HeadDim, 64>(query, key, value, mask, output,
            partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
            maskLength, maskType, scale, splits, stream);
    } else if (HeadDim == 128 && maxLength <= 96) {
        launchAttentionDecodeTensorDim<HeadDim, 96>(query, key, value, mask, output,
            partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
            maskLength, maskType, scale, splits, stream);
    } else if (maxLength <= 128) {
        launchAttentionDecodeTensorDim<HeadDim, 128>(query, key, value, mask, output,
            partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
            maskLength, maskType, scale, splits, stream);
    } else if (maxLength <= 256) {
        launchAttentionDecodeTensorDim<HeadDim, 256>(query, key, value, mask, output,
            partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
            maskLength, maskType, scale, splits, stream);
    } else {
        return false;
    }
    return true;
}

// FP16 input/output, FP32 QK accumulation, softmax weights, and PV accumulation.
// Scratch capacity is explicit: old callers default to 32 splits; D256 can use
// 64/128 splits when the caller provides larger buffers. The existing generic
// decoder remains the fallback for unsupported layouts.
inline bool launchAttentionDecodeTensor(
    const half* query, const half* key, const half* value, const void* mask, half* output,
    float* partialOutput, float* partialMeta, int batch, int queryHeads, int kvHeads,
    int headDim, int kvLength, int kvCapacity, int maskLength, int maskType, float scale,
    int smVersion, cudaStream_t stream, int maxSplits = 32) {
    if (smVersion < 80 || maxSplits < 1 || batch != 1 || kvHeads <= 0 || queryHeads != 4 * kvHeads ||
        kvLength < 256 || kvLength > 8192 || kvCapacity < kvLength ||
        maskLength < 0 || maskLength > kvLength || maskType < 0 || maskType > 2 ||
        query == nullptr || key == nullptr || value == nullptr || output == nullptr ||
        partialOutput == nullptr || partialMeta == nullptr || (maskType != 0 && mask == nullptr)) {
        return false;
    }
    if (headDim == 128) {
        return launchAttentionDecodeTensorHead<128>(query, key, value, mask, output,
            partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
            maskLength, maskType, scale, stream, maxSplits);
    }
    if (headDim == 256) {
        return launchAttentionDecodeTensorHead<256>(query, key, value, mask, output,
            partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
            maskLength, maskType, scale, stream, maxSplits);
    }
    return false;
}

} // namespace CUDA
} // namespace MNN
#endif
