#pragma once
#include "GemmW4A8.cuh"
namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {

struct Members {
    Weights w[4];
    half* out[4];
    const half* b[4];
    int n[4], end[4];
};
template <bool tail>
__global__ void groupProject(Activations x, Members p, int m, int k) {
    constexpr int rows = 2, cols = 8;
    int lane = threadIdx.x % 32, warp = (threadIdx.x % 128) / 32, groups = k / 32;
    int i = 0, tile = blockIdx.y;
    while (i < 3 && tile >= p.end[i])
        ++i;
    if (i)
        tile -= p.end[i - 1];
    int r0 = (blockIdx.x * 4 + warp) * rows, c0 = tile * cols, n = p.n[i];
    Weights w = p.w[i];
    const half* bias = p.b[i];
    half* out = p.out[i];
    // Each warp reuses its two activation fragments across eight weight fragments.
    float4 sums[rows][cols] = {};
#pragma unroll 4
    for (int g = 0; g < groups; g += 2) {
        float4 scales[cols];
#pragma unroll
        for (int j = 0; j < cols; j++) {
            const int t = c0 + j;
            auto p = w.affine + ((t / 8 * (groups / 2) + g / 2) * 8 + t % 8) * 8;
            scales[j] = reinterpret_cast<const float4*>(p)[lane % 4];
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            uint4 a[rows];
            float4 ds[rows];
            uint32_t b[cols];
#pragma unroll
            for (int i = 0; i < rows; i++) {
                int p = (r0 + i) * groups + g + h;
                a[i] = x.values[p * 32 + lane];
                ds[i] = x.affine[p * 8 + lane / 4];
            }
#pragma unroll
            for (int j = 0; j < cols; j++) {
                int t = c0 + j;
                b[j] = w.values[((t / 8 * groups + g + h) * 8 + t % 8) * 32 + lane];
            }
#pragma unroll
            for (int i = 0; i < rows; i++)
#pragma unroll
                for (int j = 0; j < cols; j++)
                    accumulate(sums[i][j], dot32(a[i], b[j]), ds[i], scales[j]);
        }
    }

#pragma unroll
    for (int i = 0; i < rows; i++)
#pragma unroll
        for (int j = 0; j < cols; j++) {
            int r = (r0 + i) * 16 + lane / 4, c = (c0 + j) * 8 + 2 * (lane % 4);
            float4 v = sums[i][j];
            if constexpr (!tail) {
                float2 b = __half22float2(*reinterpret_cast<const half2*>(bias + c));
                *reinterpret_cast<half2*>(out + r * n + c) = __floats2half2_rn(v.x + b.x, v.y + b.y);
                *reinterpret_cast<half2*>(out + (r + 8) * n + c) = __floats2half2_rn(v.z + b.x, v.w + b.y);
            } else if (r < m && c < n) {
                const float b0 = float(bias[c]);
                out[r * n + c] = half(v.x + b0);
                if (r + 8 < m)
                    out[(r + 8) * n + c] = half(v.z + b0);
                if (c + 1 < n) {
                    const float b1 = float(bias[c + 1]);
                    out[r * n + c + 1] = half(v.y + b1);
                    if (r + 8 < m)
                        out[(r + 8) * n + c + 1] = half(v.w + b1);
                }
            }
        }
}
} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
