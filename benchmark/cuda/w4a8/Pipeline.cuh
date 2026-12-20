#pragma once
#include "Small.cuh"
namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {
template <int C, int G, int W>
__global__ void pipeGemv(HeadPack w, const HeadX* x, const half* b, half* out, int n, int k) {
    constexpr int pad = G + 1;
    __shared__ float4 tile[2][C][pad];
    int ng = k / 32, base = blockIdx.x * C, tid = threadIdx.x;
    float sum = 0;
    for (int iter = 0; iter <= (ng + G - 1) / G; iter++) {
        if (tid < 32) {
            if (iter && tid < C && base + tid < n) {
                int count = min(G, ng - (iter - 1) * G);
                const float4* data = tile[(iter - 1) & 1][tid];
#pragma unroll 8
                for (int g = 0; g < count; ++g)
                    sum = smallAcc(sum, data[g]);
            }
        } else {
            for (int i = tid - 32; i < C * G; i += 32 * W) {
                int c = i / G, g = iter * G + i % G;
                if (g < ng && base + c < n)
                    tile[iter & 1][c][i % G] = smallTerm(w, (base + c) * ng + g, x[g]);
            }
        }
        __syncthreads();
    }
    if (tid < C && base + tid < n)
        out[base + tid] = half(sum + float(b[base + tid]));
}
} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
