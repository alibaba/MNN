#ifndef MNN_CUDA_ATTENTION_DECODE_CUH
#define MNN_CUDA_ATTENTION_DECODE_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <climits>

namespace MNN {
namespace CUDA {

template <typename T, int HeadDim>
__global__ void attentionDecodeWarpKernel(const T* query, const T* key, const T* value, const void* mask, T* output,
                                          float* partialOutput, float* partialMeta, int batch, int queryHeads,
                                          int kvHeads, int kvLength, int kvCapacity, int maskLength, int maskType,
                                          float scale, int splits) {
    constexpr int Warps = 4;
    constexpr int Values = HeadDim / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int head = blockIdx.x;
    const int split = blockIdx.y;
    const int batchIndex = head / queryHeads;
    const int kvHead = (head % queryHeads) / (queryHeads / kvHeads);
    const T* q = query + head * HeadDim;
    const T* v = value + (batchIndex * kvHeads + kvHead) * kvCapacity * HeadDim;
    float qValues[Values], out[Values];
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        qValues[i] = float(q[lane + i * 32]);
        out[i] = 0.0f;
    }
    const int splitLength = (kvLength + splits - 1) / splits;
    const int end = min(kvLength, (split + 1) * splitLength);
    float maxScore = -CUDART_INF_F;
    float sum = 0.0f;
    for (int token = split * splitLength + warp; token < end; token += Warps) {
        const T* k = key + ((token * batch + batchIndex) * kvHeads + kvHead) * HeadDim;
        float score = 0.0f;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            score = fmaf(qValues[i], float(k[lane + i * 32]), score);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            score += __shfl_xor_sync(0xffffffff, score, offset);
        }
        score *= scale;
        if (maskType == 1 && token >= kvLength - maskLength) {
            score += float(static_cast<const T*>(mask)[token - (kvLength - maskLength)]);
        } else if (maskType == 2 && static_cast<const int*>(mask)[token] == 0) {
            score = sizeof(T) == 2 ? -65504.0f : -1.0e9f;
        }
        if (score == -CUDART_INF_F) {
            continue;
        }
        const float nextMax = fmaxf(maxScore, score);
        float rescale = 0.0f, weight = 0.0f;
        if (lane == 0) {
            rescale = __expf(maxScore - nextMax);
            weight = __expf(score - nextMax);
        }
        rescale = __shfl_sync(0xffffffff, rescale, 0);
        weight = __shfl_sync(0xffffffff, weight, 0);
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            out[i] = fmaf(weight, float(v[token * HeadDim + lane + i * 32]), out[i] * rescale);
        }
        sum = sum * rescale + weight;
        maxScore = nextMax;
    }

    __shared__ float warpMax[Warps];
    __shared__ float warpSum[Warps];
    __shared__ float warpOutput[Warps * HeadDim];
    if (lane == 0) {
        warpMax[warp] = maxScore;
        warpSum[warp] = sum;
    }
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        warpOutput[warp * HeadDim + lane + i * 32] = out[i];
    }
    __syncthreads();
    float blockMax = -CUDART_INF_F, blockSum = 0.0f;
    float weights[Warps];
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
        blockMax = fmaxf(blockMax, warpMax[w]);
    }
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
        weights[w] = warpSum[w] == 0.0f ? 0.0f : __expf(warpMax[w] - blockMax);
        blockSum += warpSum[w] * weights[w];
    }
    for (int d = threadIdx.x; d < HeadDim; d += blockDim.x) {
        float result = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            result = fmaf(warpOutput[w * HeadDim + d], weights[w], result);
        }
        if (splits == 1) {
            output[head * HeadDim + d] = T(blockSum > 0.0f ? result / blockSum : 0.0f);
        } else {
            partialOutput[(split * batch * queryHeads + head) * HeadDim + d] = result;
        }
    }
    if (splits > 1 && threadIdx.x == 0) {
        const int index = (split * batch * queryHeads + head) * 2;
        partialMeta[index] = blockMax;
        partialMeta[index + 1] = blockSum;
    }
}

template <typename T, int HeadDim>
__global__ void attentionDecodeCombineKernel(const float* partialOutput, const float* partialMeta, T* output, int heads,
                                             int splits) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= HeadDim) {
        return;
    }
    float maxScore = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) {
        maxScore = fmaxf(maxScore, partialMeta[(s * heads + head) * 2]);
    }
    float result = 0.0f, sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const int index = (s * heads + head) * 2;
        const float localSum = partialMeta[index + 1];
        const float weight = localSum == 0.0f ? 0.0f : __expf(partialMeta[index] - maxScore);
        sum += localSum * weight;
        result = fmaf(partialOutput[(s * heads + head) * HeadDim + d], weight, result);
    }
    output[head * HeadDim + d] = T(sum > 0.0f ? result / sum : 0.0f);
}

// Four query-head warps reuse the same KV positions; token tiles amortize online softmax updates.
template <typename T, int HeadDim, int Tokens = 8>
__global__ void attentionDecodeGqa4Kernel(const T* __restrict__ query, const T* __restrict__ key,
                                          const T* __restrict__ value, const void* mask, T* __restrict__ output,
                                          float* __restrict__ partialOutput, float* __restrict__ partialMeta, int batch,
                                          int queryHeads, int kvHeads, int kvLength, int kvCapacity, int maskLength,
                                          int maskType, float scale, int splits) {
    constexpr int Values = HeadDim / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int batchIndex = blockIdx.x / kvHeads;
    const int kvHead = blockIdx.x % kvHeads;
    const int head = batchIndex * queryHeads + kvHead * 4 + warp;
    const int split = blockIdx.y;
    const T* q = query + head * HeadDim;
    const T* v = value + (batchIndex * kvHeads + kvHead) * kvCapacity * HeadDim;
    float qValues[Values], out[Values];
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        qValues[i] = float(q[lane + i * 32]);
        out[i] = 0.0f;
    }
    const int splitLength = (kvLength + splits - 1) / splits;
    const int end = min(kvLength, (split + 1) * splitLength);
    float maxScore = -CUDART_INF_F, sum = 0.0f;
    for (int first = split * splitLength; first < end; first += Tokens) {
        float scores[Tokens], weights[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int token = first + t;
            float score = 0.0f;
            if (token < end) {
                const T* k = key + ((token * batch + batchIndex) * kvHeads + kvHead) * HeadDim;
#pragma unroll
                for (int i = 0; i < Values; ++i) {
                    score = fmaf(qValues[i], float(__ldg(k + lane + i * 32)), score);
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    score += __shfl_xor_sync(0xffffffff, score, offset);
                }
                score *= scale;
                if (maskType == 1 && token >= kvLength - maskLength) {
                    score += float(static_cast<const T*>(mask)[token - (kvLength - maskLength)]);
                } else if (maskType == 2 && static_cast<const int*>(mask)[token] == 0) {
                    score = sizeof(T) == 2 ? -65504.0f : -1.0e9f;
                }
            } else {
                score = -CUDART_INF_F;
            }
            scores[t] = score;
        }
        float nextMax = maxScore;
#pragma unroll
        for (int t = 0; t < Tokens; ++t)
            nextMax = fmaxf(nextMax, scores[t]);
        if (nextMax == -CUDART_INF_F)
            continue;
        float rescale = 0.0f;
        if (lane == 0)
            rescale = __expf(maxScore - nextMax);
        rescale = __shfl_sync(0xffffffff, rescale, 0);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float weight = lane == 0 ? __expf(scores[t] - nextMax) : 0.0f;
            weights[t] = __shfl_sync(0xffffffff, weight, 0);
        }
        sum *= rescale;
#pragma unroll
        for (int t = 0; t < Tokens; ++t)
            sum += weights[t];
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            out[i] *= rescale;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (first + t < end) {
                    out[i] = fmaf(weights[t], float(__ldg(v + (first + t) * HeadDim + lane + i * 32)), out[i]);
                }
            }
        }
        maxScore = nextMax;
    }
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        const int d = lane + i * 32;
        if (splits == 1) {
            output[head * HeadDim + d] = T(sum > 0.0f ? out[i] / sum : 0.0f);
        } else {
            partialOutput[(split * batch * queryHeads + head) * HeadDim + d] = out[i];
        }
    }
    if (splits > 1 && lane == 0) {
        const int index = (split * batch * queryHeads + head) * 2;
        partialMeta[index] = maxScore;
        partialMeta[index + 1] = sum;
    }
}

template <typename T, int HeadDim, int Tokens = 8>
inline void launchAttentionDecodeGqa4Dim(const T* query, const T* key, const T* value, const void* mask, T* output,
                                         float* partialOutput, float* partialMeta, int batch, int queryHeads,
                                         int kvHeads, int kvLength, int kvCapacity, int maskLength, int maskType,
                                         float scale, int smCount, cudaStream_t stream) {
    const int groups = batch * kvHeads;
    const int splits = std::min(32, std::min((kvLength + 1) / 2, std::max(1, (4 * smCount + groups - 1) / groups)));
    attentionDecodeGqa4Kernel<T, HeadDim, Tokens><<<dim3(groups, splits), 128, 0, stream>>>(
        query, key, value, mask, output, partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
        maskLength, maskType, scale, splits);
    if (splits > 1) {
        attentionDecodeCombineKernel<T, HeadDim><<<batch * queryHeads, HeadDim, 0, stream>>>(
            partialOutput, partialMeta, output, batch * queryHeads, splits);
    }
}

template <typename T, int HeadDim>
inline void launchAttentionDecodeDim(const T* query, const T* key, const T* value, const void* mask, T* output,
                                     float* partialOutput, float* partialMeta, int batch, int queryHeads, int kvHeads,
                                     int kvLength, int kvCapacity, int maskLength, int maskType, float scale,
                                     int smCount, cudaStream_t stream) {
    const int heads = batch * queryHeads;
    // Few KV groups need the generic path's extra token parallelism on long sequences.
    if (queryHeads == 4 * kvHeads &&
        ((HeadDim == 128 && batch * kvHeads >= 4) || ((HeadDim == 128 || HeadDim == 256) && kvLength <= 512))) {
        launchAttentionDecodeGqa4Dim<T, HeadDim>(query, key, value, mask, output, partialOutput, partialMeta, batch,
                                                 queryHeads, kvHeads, kvLength, kvCapacity, maskLength, maskType, scale,
                                                 smCount, stream);
        return;
    }
    const int splits = std::min(32, std::min((kvLength + 127) / 128, std::max(1, (2 * smCount + heads - 1) / heads)));
    attentionDecodeWarpKernel<T, HeadDim><<<dim3(heads, splits), 128, 0, stream>>>(
        query, key, value, mask, output, partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
        maskLength, maskType, scale, splits);
    if (splits > 1) {
        attentionDecodeCombineKernel<T, HeadDim>
            <<<heads, HeadDim, 0, stream>>>(partialOutput, partialMeta, output, heads, splits);
    }
}

template <typename T>
inline bool launchAttentionDecode(const T* query, const T* key, const T* value, const void* mask, T* output,
                                  float* partialOutput, float* partialMeta, int batch, int queryHeads, int kvHeads,
                                  int headDim, int kvLength, int kvCapacity, int maskLength, int maskType, float scale,
                                  int smCount, cudaStream_t stream) {
    if (headDim == 64) {
        launchAttentionDecodeDim<T, 64>(query, key, value, mask, output, partialOutput, partialMeta, batch, queryHeads,
                                        kvHeads, kvLength, kvCapacity, maskLength, maskType, scale, smCount, stream);
    } else if (headDim == 128) {
        launchAttentionDecodeDim<T, 128>(query, key, value, mask, output, partialOutput, partialMeta, batch, queryHeads,
                                         kvHeads, kvLength, kvCapacity, maskLength, maskType, scale, smCount, stream);
    } else if (headDim == 256) {
        launchAttentionDecodeDim<T, 256>(query, key, value, mask, output, partialOutput, partialMeta, batch, queryHeads,
                                         kvHeads, kvLength, kvCapacity, maskLength, maskType, scale, smCount, stream);
    } else {
        return false;
    }
    return true;
}

// Sequential fmaxf preserves signed-zero and NaN behavior within each token strand.
static __global__ void attentionDecodeCoefficientsKernel(const half* query, const half* key, const void* mask,
                                                  float2* coefficients, float* partialOutput, int queryHeads, int kvHeads, int kvLength,
                                                  int maskLength, int maskType, float scale, int splits) {
    const int head = blockIdx.x, split = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int splitLength = (kvLength + splits - 1) / splits;
    const int begin = split * splitLength, end = min(kvLength, begin + splitLength);
    extern __shared__ float smem[];
    float* scores = smem;
    float* prefix = scores + splitLength;
    float q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        q[i] = float(query[head * 128 + lane + i * 32]);
    for (int token = begin + warp; token < end; token += 8) {
        const half* k = key + (size_t(token) * kvHeads + head / (queryHeads / kvHeads)) * 128;
        float score = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            score = fmaf(q[i], float(k[lane + i * 32]), score);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            score += __shfl_xor_sync(0xffffffff, score, offset);
        score *= scale;
        if (maskType == 1 && token >= kvLength - maskLength)
            score += float(static_cast<const half*>(mask)[token - (kvLength - maskLength)]);
        else if (maskType == 2 && static_cast<const int*>(mask)[token] == 0)
            score = -65504.0f;
        if (lane == 0)
            scores[token - begin] = score;
    }
    __syncthreads();
    if (warp < 4 && lane == 0) {
        float maximum = -CUDART_INF_F;
        for (int token = begin + warp; token < end; token += 4) {
            const float score = scores[token - begin];
            if (score != -CUDART_INF_F)
                maximum = fmaxf(maximum, score);
            prefix[token - begin] = maximum;
        }
        partialOutput[(split * queryHeads + head) * 128 + warp] = maximum;
    }
    __syncthreads();
    for (int pos = threadIdx.x; begin + pos < end; pos += blockDim.x) {
        const float score = scores[pos];
        if (score == -CUDART_INF_F) {
            coefficients[head * kvLength + begin + pos] = make_float2(-1.0f, 0.0f);
        } else {
            const float previous = pos < 4 ? -CUDART_INF_F : prefix[pos - 4];
            const float maximum = prefix[pos];
            coefficients[head * kvLength + begin + pos] =
                make_float2(__expf(previous - maximum), __expf(score - maximum));
        }
    }
}
template <typename T, int HeadDim>
__global__ void attentionDecodeCoefficientPvKernel(const float2* coefficients, const T* value, const void* mask,
                                                   T* output, float* partialOutput, float* partialMeta, int batch,
                                                   int queryHeads, int kvHeads, int kvLength, int kvCapacity,
                                                   int maskLength, int maskType, float scale, int splits) {
    constexpr int Warps = 4;
    constexpr int Values = HeadDim / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int head = blockIdx.x;
    const int split = blockIdx.y;
    const int batchIndex = head / queryHeads;
    const int kvHead = (head % queryHeads) / (queryHeads / kvHeads);
    const T* v = value + (batchIndex * kvHeads + kvHead) * kvCapacity * HeadDim;
    float out[Values];
#pragma unroll
    for (int i = 0; i < Values; ++i)
        out[i] = 0.0f;
    const int splitLength = (kvLength + splits - 1) / splits;
    const int end = min(kvLength, (split + 1) * splitLength);
    float maxScore = partialOutput[(split * batch * queryHeads + head) * HeadDim + warp];
    float sum = 0.0f;
    for (int token = split * splitLength + warp; token < end; token += Warps) {
        const float2 coefficient = coefficients[head * kvLength + token];
        if (coefficient.x == -1.0f)
            continue;
        const float rescale = coefficient.x, weight = coefficient.y;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            out[i] = fmaf(weight, float(v[token * HeadDim + lane + i * 32]), out[i] * rescale);
        }
        sum = sum * rescale + weight;
    }

    __shared__ float warpMax[Warps];
    __shared__ float warpSum[Warps];
    __shared__ float warpOutput[Warps * HeadDim];
    if (lane == 0) {
        warpMax[warp] = maxScore;
        warpSum[warp] = sum;
    }
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        warpOutput[warp * HeadDim + lane + i * 32] = out[i];
    }
    __syncthreads();
    float blockMax = -CUDART_INF_F, blockSum = 0.0f;
    float weights[Warps];
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
        blockMax = fmaxf(blockMax, warpMax[w]);
    }
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
        weights[w] = warpSum[w] == 0.0f ? 0.0f : __expf(warpMax[w] - blockMax);
        blockSum += warpSum[w] * weights[w];
    }
    for (int d = threadIdx.x; d < HeadDim; d += blockDim.x) {
        float result = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            result = fmaf(warpOutput[w * HeadDim + d], weights[w], result);
        }
        if (splits == 1) {
            output[head * HeadDim + d] = T(blockSum > 0.0f ? result / blockSum : 0.0f);
        } else {
            partialOutput[(split * batch * queryHeads + head) * HeadDim + d] = result;
        }
    }
    if (splits > 1 && threadIdx.x == 0) {
        const int index = (split * batch * queryHeads + head) * 2;
        partialMeta[index] = blockMax;
        partialMeta[index + 1] = blockSum;
    }
}

inline bool useCoefficientDecode(int batch, int heads, int kvHeads, int headDim, int length, int capacity) {
    // GQA4 already has a separate tensor-core path. The coefficient and partial buffers use 32-bit indices.
    return batch == 1 && heads > 0 && kvHeads > 0 && heads % kvHeads == 0 && heads / kvHeads != 4 &&
           headDim == 128 && length >= 256 && length <= 8192 && capacity >= length &&
           heads <= INT_MAX / std::max(length, 32 * headDim) && int64_t(kvHeads) * capacity <= INT_MAX / headDim;
}

inline bool launchAttentionDecodeCoefficients(float2* coefficients, const half* query, const half* key,
                                              const half* value, const void* mask, half* output, float* partialOutput,
                                              float* partialMeta, int batch, int queryHeads, int kvHeads, int headDim,
                                              int kvLength, int kvCapacity, int maskLength, int maskType, float scale,
                                              int smCount, cudaStream_t stream, cudaError_t* launchError) {
    if (!useCoefficientDecode(batch, queryHeads, kvHeads, headDim, kvLength, kvCapacity) || maskLength < 0 || maskLength > kvLength || maskType < 0 ||
        maskType > 2 || (maskType == 2 && maskLength != kvLength) || !coefficients || !query || !key || !value ||
        !output || !partialOutput || !partialMeta || !launchError || (maskType && !mask))
        return false;
    if (smCount <= 0)
        return false;
    const int splits =
        std::min(32, std::min((kvLength + 127) / 128, std::max(1, (2 * smCount + queryHeads - 1) / queryHeads)));
    const int splitLength = (kvLength + splits - 1) / splits;
    // Keep the original partition and fall back when it exceeds default shared memory.
    if (size_t(2) * size_t(splitLength) * sizeof(float) > 48 * 1024)
        return false;
    *launchError = cudaSuccess;
    attentionDecodeCoefficientsKernel
        <<<dim3(queryHeads, splits), 256, 2 * splitLength * sizeof(float), stream>>>(
            query, key, mask, coefficients, partialOutput, queryHeads, kvHeads, kvLength, maskLength, maskType, scale, splits);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        *launchError = error;
        return true;
    }
    attentionDecodeCoefficientPvKernel<half, 128><<<dim3(queryHeads, splits), 128, 0, stream>>>(
        coefficients, value, mask, output, partialOutput, partialMeta, batch, queryHeads, kvHeads, kvLength, kvCapacity,
        maskLength, maskType, scale, splits);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        *launchError = error;
        return true;
    }
    if (splits > 1) {
        attentionDecodeCombineKernel<half, 128>
            <<<queryHeads, 128, 0, stream>>>(partialOutput, partialMeta, output, queryHeads, splits);
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            *launchError = error;
            return true;
        }
    }
    return true;
}

} // namespace CUDA
} // namespace MNN
#endif
