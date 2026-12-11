// Copyright (c) 2026 Alibaba Group Holding Limited.
#ifndef MNN_CUDA_ATTENTION_SOFTMAX_CUH
#define MNN_CUDA_ATTENTION_SOFTMAX_CUH

#include "MNNCUDAFunction.cuh"
#include <cfloat>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace MNN {
namespace CUDA {

// Cache the scores and exponentials for each contiguous row. Keep the legacy
// 256-thread partition, reduction order, exponential cutoff and FP16 probabilities.
template <int Parts, bool WriteRowLast = false>
__global__ void attentionSoftmaxCached(const half* input, half* output, int axis, int* rowLast = nullptr) {
    const int tid = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * axis;
    float values[Parts];
    float localMax = -FLT_MAX;
#pragma unroll
    for (int j = 0; j < Parts; ++j) {
        const int i = tid + j * 256;
        values[j] = i < axis ? float(input[base + i]) : -FLT_MAX;
        localMax = max(localMax, values[j]);
    }
    const float maximum = blockReduceMax<float>(localMax);
    __shared__ float maxValue;
    __shared__ float sumValue;
    if (tid == 0) {
        maxValue = maximum;
    }
    __syncthreads();
    float localExpSum = 0.0f;
#pragma unroll
    for (int j = 0; j < Parts; ++j) {
        if (tid + j * 256 >= axis) break;
        float value = values[j] - maxValue;
        value = value < -87.0 ? -87.0 : value;
        values[j] = exp(value);
        localExpSum += values[j];
    }
    const float sum = blockReduceSum<float>(localExpSum);
    if (tid == 0) {
        sumValue = sum;
    }
    __syncthreads();
    const float invSum = 1.0 / sumValue;
    int last = 0;
#pragma unroll
    for (int j = 0; j < Parts; ++j) {
        if (tid + j * 256 >= axis) break;
        const half probability = half(values[j] * invSum);
        output[base + tid + j * 256] = probability;
        if (WriteRowLast && (__half_as_ushort(probability) & 0x7fff) != 0) {
            last = tid + j * 256 + 1;
        }
    }
    if (WriteRowLast) {
        // NaNs count as nonzero. PV may omit only an exact-zero suffix.
        const int maximumLast = int(blockReduceMax<float>(float(last)));
        if (tid == 0) {
            rowLast[blockIdx.x] = maximumLast;
        }
    }
}

inline bool launchAttentionSoftmax(const half* input, half* output, int axis, int rows, cudaStream_t stream,
                                   int* rowLast = nullptr) {
    if (!input || !output || rows < 128 || axis <= 32 || axis > 16 * 256) return false;
    const int parts = (axis + 255) / 256;
    if (rowLast) {
        attentionSoftmaxCached<16, true><<<rows, 256, 0, stream>>>(input, output, axis, rowLast);
    } else if (parts <= 2) {
        attentionSoftmaxCached<2><<<rows, 256, 0, stream>>>(input, output, axis);
    } else if (parts <= 4) {
        attentionSoftmaxCached<4><<<rows, 256, 0, stream>>>(input, output, axis);
    } else if (parts <= 8) {
        attentionSoftmaxCached<8><<<rows, 256, 0, stream>>>(input, output, axis);
    } else {
        attentionSoftmaxCached<16><<<rows, 256, 0, stream>>>(input, output, axis);
    }
    return true;
}

} // namespace CUDA
} // namespace MNN
#endif
