#pragma once
#include "Head.cuh"
#include "graph_types.h"
namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {
__global__ void packSmall(PpBank bank, HeadPack dst, int k) {
    const int ng = k / 32;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < bank.cols * ng; i += blockDim.x * gridDim.x) {
        const uint8_t* p = bank.w + i * 16;
        uint4 z;
        unsigned* out = reinterpret_cast<unsigned*>(&z);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = fourNibbles(p + 2 * j) | (fourNibbles(p + 8 + 2 * j) << 4);
        dst.w[i] = z;
        if (!(i & 1))
            dst.meta[i / 2] = __halves2half2(bank.scale[i / 2], bank.offset[i / 2]);
    }
}
__device__ __forceinline__ float4 smallTerm(HeadPack w, int i, HeadX a) {
    float2 affine = __half22float2(w.meta[i / 2]);
    return make_float4(float(headDot(w.w[i], a)), a.ds.x * affine.x, a.ds.y, affine.y - 8.f * affine.x);
}
__device__ __forceinline__ float smallAcc(float sum, float4 z) {
    return fmaf(z.x, z.y, fmaf(z.z, z.w, sum));
}
} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
