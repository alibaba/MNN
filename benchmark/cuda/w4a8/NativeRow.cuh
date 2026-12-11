#pragma once
#include "graph_types.h"
#include "Head.cuh"
#include "Gate.cuh"
namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {
// Order the activation bytes to match the high and low nibbles of the model weights.
__global__ void nativeRowX(const half* input, HeadX* output, int groups) {
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (g >= groups)
        return;
    float x = float(input[g * 32 + lane]);
    float a = __uint_as_float(__reduce_max_sync(~0u, __float_as_uint(fmaxf(0.f, fabsf(x)))));
    float inv = a > 0 ? 127.f / a : 0.f, d = a > 0 ? 1.f / inv : 0.f;
    int v = int(roundf(x * inv)), s = __reduce_add_sync(~0u, v);
    unsigned q = unsigned(v) & 255;
    q |= __shfl_down_sync(~0u, q, 2) << 8;
    q |= __shfl_down_sync(~0u, q, 4) << 16;
    if ((lane % 8) < 2)
        reinterpret_cast<unsigned*>(output[g].q)[(lane % 2) * 4 + lane / 8] = q;
    if (!lane)
        output[g].ds = __half22float2(__floats2half2_rn(d, d * s));
}
__device__ __forceinline__ float4 nativeTerm(PpBank b, const HeadX& x, int i) {
    uint4 w = reinterpret_cast<const uint4*>(b.w)[i];
    const unsigned* p = reinterpret_cast<const unsigned*>(&w);
    const unsigned* v = reinterpret_cast<const unsigned*>(x.q);
    int z = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        z = __dp4a(int((p[j] >> 4) & 0x0f0f0f0f), int(v[j]), z);
        z = __dp4a(int(p[j] & 0x0f0f0f0f), int(v[j + 4]), z);
    }
    float s = float(b.scale[i / 2]), o = float(b.offset[i / 2]) - 8.f * s;
    return make_float4(float(z), x.ds.x * s, x.ds.y, o);
}
__device__ inline float nextSum(float sum, float4 v) {
    return fmaf(v.x, v.y, fmaf(v.z, v.w, sum));
}
template <int U, bool dual>
__global__ void nativeSerial(PpBank a, PpBank b, const HeadX* x, int n, int ng) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n)
        return;
    float g = 0, u = 0;
#pragma unroll U
    for (int i = 0; i < ng; ++i) {
        auto v = x[i];
        g = nextSum(g, nativeTerm(a, v, c * ng + i));
        if constexpr (dual)
            u = nextSum(u, nativeTerm(b, v, c * ng + i));
    }
    if constexpr (dual)
        a.dst[c] = gateProduct(g, u, float(a.bias[c]), float(b.bias[c]));
    else
        a.dst[c] = half(g + float(a.bias[c]));
}
// Parallelize the integer dots over K, then apply both affine FMAs in reference order.
template <int C, int W, bool dual>
__global__ void nativeTile(PpBank a, PpBank b, const HeadX* x, int n, int ng) {
    extern __shared__ float4 buf[];
    int first = blockIdx.x * C, tid = threadIdx.x, area = C * ng;
    for (int i = tid; i < area; i += W * 32) {
        int c = i / ng, g = i % ng;
        if (first + c >= n)
            continue;
        auto v = x[g];
        buf[g * C + c] = nativeTerm(a, v, (first + c) * ng + g);
        if constexpr (dual)
            buf[area + g * C + c] = nativeTerm(b, v, (first + c) * ng + g);
    }
    __syncthreads();
    if (tid < C && first + tid < n) {
        float g = 0, u = 0;
#pragma unroll 8
        for (int i = 0; i < ng; ++i) {
            g = nextSum(g, buf[i * C + tid]);
            if constexpr (dual)
                u = nextSum(u, buf[area + i * C + tid]);
        }
        if constexpr (dual)
            a.dst[first + tid] = gateProduct(g, u, float(a.bias[first + tid]), float(b.bias[first + tid]));
        else
            a.dst[first + tid] = half(g + float(a.bias[first + tid]));
    }
}
} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
