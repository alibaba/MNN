//
//  TopK256.cuh
//  MNN
//
//  Copyright (c) 2018, Alibaba Group Holding Limited
//
#ifndef MNN_CUDA_TOPK256_CUH
#define MNN_CUDA_TOPK256_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
namespace MNN {
namespace CUDA {
__device__ __forceinline__ void topK256WarpMax(float& v, int& key) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, v, offset);
        int otherKey = __shfl_xor_sync(0xffffffff, key, offset);
        if (other > v || (other == v && otherKey > key)) {
            v = other;
            key = otherKey;
        }
    }
}
constexpr int kTopKWarpSize = 32;
constexpr int kTopKCandidatesPerLane = 8;

// The eight-bit bit-reversal key preserves the generic merge's tie order for up to 256 entries.
template <class T>
__global__ __launch_bounds__(32) void topK256Kernel(const T* input, int* indices, T* values, int width, int k, T minValue) {
    static_assert(kTopKWarpSize * kTopKCandidatesPerLane <= 256, "Tie keys must fit in eight bits");
    const int lane = threadIdx.x, row = blockIdx.x;
    const float lowest = float(minValue);
    float candidates[kTopKCandidatesPerLane];
#pragma unroll
    for (int j = 0; j < kTopKCandidatesPerLane; ++j) {
        const int column = lane + j * kTopKWarpSize;
        const float v = column < width ? float(input[size_t(row) * width + column]) : lowest;
        candidates[j] = v > lowest ? v : lowest;
    }
    for (int rank = 0; rank < k; ++rank) {
        float value = lowest;
        int key = -1;
#pragma unroll
        for (int j = 0; j < kTopKCandidatesPerLane; ++j) {
            const float other = candidates[j];
            // Keep the generic tree merge tie order: descending bit-reversed input index.
            const int otherKey = other > lowest ? int(__brev(unsigned(lane + j * 32)) >> 24) : -1;
            if (other > value || (other == value && otherKey > key)) {
                value = other;
                key = otherKey;
            }
        }
        topK256WarpMax(value, key);
        if (lane == 0) {
            values[size_t(row) * k + rank] = T(value);
            indices[size_t(row) * k + rank] = key < 0 ? -1 : int(__brev(unsigned(key)) >> 24);
        }
#pragma unroll
        for (int j = 0; j < kTopKCandidatesPerLane; ++j) {
            if (int(__brev(unsigned(lane + j * 32)) >> 24) == key) {
                candidates[j] = lowest;
            }
        }
    }
}
} // namespace CUDA
} // namespace MNN

#endif
