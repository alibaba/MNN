//
// V14Tuned.cuh
// MNN
//
// FP16 decode specialization of the V14 factored-dequant GEMV.
// The group64 input vector load retains the generic path's FP32 arithmetic order.
//
#ifndef MNN_CUDA_V14_TUNED_CUH
#define MNN_CUDA_V14_TUNED_CUH

#include <cuda_fp16.h>
#include "../HalfMath.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace MNN {
namespace CUDA {
namespace {

template <typename Bank, int Banks, int Rows = 4>
__device__ __forceinline__ void int4GemvTunedBlock(const Bank* banks, int outputBase, half* gateUpOutput) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ic = banks[0].ic;
    const half* input = static_cast<const half*>(banks[0].input);
    float accumulators[Banks * Rows];
#pragma unroll
    for (int i = 0; i < Banks * Rows; ++i) accumulators[i] = 0.0f;
#pragma unroll 4
    for (int k = tid * 8; k < ic; k += 128 * 8) {
        union InputPack { uint4 packed; half values[8]; };
        InputPack packedInput;
        packedInput.packed = __ldg(reinterpret_cast<const uint4*>(input + k));
        float values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) values[j] = float(packedInput.values[j]);
        const float inputSum = values[0] + values[1] + values[2] + values[3]
                             + values[4] + values[5] + values[6] + values[7];
        const int group = k >> 6;
#pragma unroll
        for (int i = 0; i < Banks * Rows; ++i) {
            const Bank& bank = banks[i / Rows];
            const int row = outputBase + i % Rows;
            const unsigned int word = __ldg(reinterpret_cast<const unsigned int*>(
                bank.filter + size_t(row) * (bank.icp / 2) + k / 2));
            const size_t index = size_t(row) * bank.numQg + group;
            const float scale = float(__ldg(static_cast<const half*>(bank.halfScale) + index));
            const float offset = float(__ldg(static_cast<const half*>(bank.halfOffset) + index)) - 8.0f * scale;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned int byte = (word >> (j * 8)) & 255;
                dot += values[j * 2] * float(byte >> 4);
                dot += values[j * 2 + 1] * float(byte & 15);
            }
            accumulators[i] = fmaf(offset, inputSum, fmaf(scale, dot, accumulators[i]));
        }
    }
#pragma unroll
    for (int i = 0; i < Banks * Rows; ++i) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            accumulators[i] += __shfl_xor_sync(0xffffffff, accumulators[i], offset);
    }
    __shared__ float partial[Banks * Rows][4];
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < Banks * Rows; ++i) partial[i][warp] = accumulators[i];
    }
    __syncthreads();
    if (tid < Rows && outputBase + tid < banks[0].oc) {
        half projection[Banks];
#pragma unroll
        for (int b = 0; b < Banks; ++b) {
            float result = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) result += partial[b * Rows + tid][w];
            result += float(__ldg(static_cast<const half*>(banks[b].bias) + outputBase + tid));
            result = fminf(fmaxf(result, banks[b].minValue), banks[b].maxValue);
            projection[b] = __float2half_rn(result);
        }
        if (Banks == 1) {
            static_cast<half*>(banks[0].output)[outputBase + tid] = projection[0];
        } else {
            const half silu = halfSiluRounded(projection[0]);
            gateUpOutput[outputBase + tid] = __float2half_rn(float(silu) * float(projection[1]));
        }
    }
}

template <typename Bank>
__global__ void __launch_bounds__(128, 8) int4GemvTunedKernel(const Bank bank) {
    int4GemvTunedBlock<Bank, 1>(&bank, blockIdx.x * 4, nullptr);
}

template <typename Bank>
struct Int4TunedGroup { Bank banks[4]; int count; };

template <typename Bank>
__global__ void __launch_bounds__(128, 8) int4GemvTunedGroupKernel(const Int4TunedGroup<Bank> group) {
    int tile = blockIdx.x, bank = 0;
    while (bank + 1 < group.count && tile >= (group.banks[bank].oc + 3) / 4) {
        tile -= (group.banks[bank].oc + 3) / 4;
        ++bank;
    }
    int4GemvTunedBlock<Bank, 1>(group.banks + bank, tile * 4, nullptr);
}

template <typename Bank>
struct Int4TunedPair { Bank banks[2]; half* output; };

template <typename Bank>
__global__ void __launch_bounds__(128, 8) int4GemvTunedGateUpKernel(const Int4TunedPair<Bank> pair) {
    int4GemvTunedBlock<Bank, 2>(pair.banks, blockIdx.x * 4, pair.output);
}

template <typename Bank>
inline bool supportsInt4GemvTuned(const Bank& bank) {
    return bank.input && bank.filter && bank.bias && bank.output &&
        bank.halfScale && bank.halfOffset &&
        bank.ic > 0 && bank.ic % 64 == 0 && bank.numQg == bank.ic / 64 &&
        bank.icp >= bank.ic && bank.icp % 8 == 0 && bank.oc > 0 && bank.oc % 8 == 0 &&
        bank.ocp >= bank.oc && (reinterpret_cast<uintptr_t>(bank.input) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(bank.filter) & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(bank.bias) & 1) == 0 &&
        (reinterpret_cast<uintptr_t>(bank.output) & 1) == 0;
}

} // namespace

// Call only for batch1. True means a launch was queued; inspect cudaPeekAtLastError at the caller.
template <typename Bank>
inline bool launchInt4GemvTuned(const Bank& bank, bool fp16, int sm, cudaStream_t stream = nullptr) {
    if (!fp16 || !supportsInt4GemvTuned(bank)) return false;
    const int blocks = bank.oc / 4;
    int4GemvTunedKernel<<<blocks, 128, 0, stream>>>(bank);
    return true;
}

template <typename Bank>
inline bool launchInt4GemvTunedGroup(const Bank* banks, int count, bool fp16, cudaStream_t stream = nullptr) {
    if (!fp16 || !banks || count < 2 || count > 4) return false;
    Int4TunedGroup<Bank> group = {};
    group.count = count;
    int blocks = 0;
    for (int i = 0; i < count; ++i) {
        if (!supportsInt4GemvTuned(banks[i])) return false;
        group.banks[i] = banks[i];
        blocks += (banks[i].oc + 3) / 4;
    }
    int4GemvTunedGroupKernel<<<blocks, 128, 0, stream>>>(group);
    return true;
}

template <typename Bank>
inline bool launchInt4GemvTunedGateUp(const Bank* banks, half* output, bool fp16, int sm,
                                    cudaStream_t stream = nullptr) {
    if (!fp16 || !banks || !output || (reinterpret_cast<uintptr_t>(output) & 1) != 0 ||
        !supportsInt4GemvTuned(banks[0]) || !supportsInt4GemvTuned(banks[1])) return false;
    if (banks[0].input != banks[1].input || banks[0].ic != banks[1].ic || banks[0].icp != banks[1].icp ||
        banks[0].oc != banks[1].oc || banks[0].ocp != banks[1].ocp) return false;
    const uintptr_t outputBegin = reinterpret_cast<uintptr_t>(output);
    const uintptr_t outputEnd = outputBegin + size_t(banks[0].ocp) * sizeof(half);
    const uintptr_t inputBegin = reinterpret_cast<uintptr_t>(banks[0].input);
    const uintptr_t inputEnd = inputBegin + size_t(banks[0].icp) * sizeof(half);
    if (!(outputEnd <= inputBegin || inputEnd <= outputBegin)) return false;
    Int4TunedPair<Bank> pair = {{banks[0], banks[1]}, output};
    const int blocks = banks[0].oc / 4;
    int4GemvTunedGateUpKernel<<<blocks, 128, 0, stream>>>(pair);
    return true;
}

} // namespace CUDA
} // namespace MNN
#endif
