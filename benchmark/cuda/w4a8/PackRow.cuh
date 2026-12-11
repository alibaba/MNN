#pragma once
#include "Head.cuh"
namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {
__global__ void packRowX(const half* input, HeadX* output, int groups) {
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (g >= groups)
        return;
    float x = float(input[g * 32 + lane]);
    float a = __uint_as_float(__reduce_max_sync(~0u, __float_as_uint(fmaxf(0.f, fabsf(x)))));
    float inv = a > 0.f ? 127.f / a : 0.f, d = a > 0.f ? 1.f / inv : 0.f;
    int q = int(roundf(x * inv)), sum = __reduce_add_sync(~0u, q);
    unsigned packed = unsigned(q) & 255;
    packed |= __shfl_down_sync(~0u, packed, 1) << 8;
    packed |= __shfl_down_sync(~0u, packed, 2) << 16;
    if (!(lane % 4))
        reinterpret_cast<unsigned*>(&output[g].q[0])[lane / 4] = packed;
    if (!lane)
        output[g].ds = __half22float2(__floats2half2_rn(d, d * sum));
}
} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
