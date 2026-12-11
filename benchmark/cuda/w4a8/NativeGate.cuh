#pragma once
#include "graph_types.h"
#include "Gate.cuh"
#include "Head.cuh"
namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {
__device__ inline float4 nativeAffine(PpBank a, PpBank b, int i) {
    float s = float(a.scale[i]), t = float(b.scale[i]);
    return make_float4(s, float(a.offset[i]) - 8.f * s, t, float(b.offset[i]) - 8.f * t);
}
template <bool tail>
__global__ void nativePackX(const half* input, Activations dst, int m, int k) {
    const int lane = threadIdx.x % 32, g = (blockIdx.y * blockDim.x + threadIdx.x) / 32, groups = k / 32;
    if (g >= groups)
        return;
    int row = blockIdx.x * 16 + lane / 4;
    uint4 values;
    float4 meta;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        uint2 lo = {}, hi = {};
        if (!tail || row + h * 8 < m) {
            const uint2* p = reinterpret_cast<const uint2*>(input + (row + h * 8) * k + g * 32) + 2 * (lane % 4);
            lo = p[0];
            hi = p[1];
        }
        const float4 a = half4ToFloat(lo), b = half4ToFloat(hi);
        float mx = fmaxf(absMax(a), absMax(b));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
        const float inv = mx > 0 ? 127.f / mx : 0.f, d = mx > 0 ? 1.f / inv : 0.f;
        int sum = 0;
        const unsigned lo4 = quantize4(a, inv, sum), hi4 = quantize4(b, inv, sum);
        // Permuting K within the integer dot lets each IMMA lane read one native INT4 word.
        const unsigned first = __byte_perm(lo4, hi4, 0x6420), second = __byte_perm(lo4, hi4, 0x7531);
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        const float2 ds = __half22float2(__floats2half2_rn(d, d * sum));
        if (h == 0) {
            values.x = first;
            values.z = second;
            meta.x = ds.x;
            meta.y = ds.y;
        } else {
            values.y = first;
            values.w = second;
            meta.z = ds.x;
            meta.w = ds.y;
        }
    }
    const int index = blockIdx.x * groups + g;
    dst.values[index * 32 + lane] = values;
    if (!(lane % 4))
        dst.affine[index * 8 + lane / 4] = meta;
}
template <int R, int C, int WM, int WN, int U>
__global__ void nativeGate(Activations x, PpBank gw, PpBank uw, const half* bg, const half* bu, half* output, int rows,
                           int cols, int depth) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, ng = depth / 32;
    const int rt = (blockIdx.x * WM + warp / WN) * R, ct = (blockIdx.y * WN + warp % WN) * C;
    if (rt * 16 >= rows || ct * 8 >= cols)
        return;
    float4 gate[R][C] = {}, up[R][C] = {};
#pragma unroll U
    for (int group = 0; group < ng; group += 2) {
        float4 scales0[C], scales1[C];
#pragma unroll
        for (int j = 0; j < C; ++j) {
            int t = ct + j;
            const int si = (t * 8 + 2 * (lane % 4)) * (ng / 2) + group / 2;
            scales0[j] = nativeAffine(gw, uw, si);
            scales1[j] = nativeAffine(gw, uw, si + ng / 2);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 a[R];
            float4 ds[R];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                int t = (rt + i) * ng + group + h;
                a[i] = x.values[t * 32 + lane];
                ds[i] = x.affine[t * 8 + lane / 4];
            }
#pragma unroll
            for (int j = 0; j < C; ++j) {
                int t = ct + j;
                const int wi = ((t * 8 + lane / 4) * ng + group + h) * 4 + lane % 4;
                unsigned gword = reinterpret_cast<const unsigned*>(gw.w)[wi],
                         uword = reinterpret_cast<const unsigned*>(uw.w)[wi];
                uint4 b = make_uint4((gword >> 4) & 0x0f0f0f0f, gword & 0x0f0f0f0f, (uword >> 4) & 0x0f0f0f0f,
                                     uword & 0x0f0f0f0f);
                float4 sg = make_float4(scales0[j].x, scales0[j].y, scales1[j].x, scales1[j].y);
                float4 su = make_float4(scales0[j].z, scales0[j].w, scales1[j].z, scales1[j].w);
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    accumulate(gate[i][j], expandedDot(a[i], b.x, b.y), ds[i], sg);
                    accumulate(up[i][j], expandedDot(a[i], b.z, b.w), ds[i], su);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; i++) {
#pragma unroll
        for (int j = 0; j < C; j++) {
            int r = (rt + i) * 16 + lane / 4, c = (ct + j) * 8 + 2 * (lane % 4);
            float2 gb = __half22float2(*reinterpret_cast<const half2*>(bg + c));
            float2 ub = __half22float2(*reinterpret_cast<const half2*>(bu + c));
            auto g = gate[i][j], u = up[i][j];
            if (r < rows)
                *reinterpret_cast<half2*>(output + r * cols + c) =
                    __halves2half2(gateProduct(g.x, u.x, gb.x, ub.x), gateProduct(g.y, u.y, gb.y, ub.y));
            if (r + 8 < rows)
                *reinterpret_cast<half2*>(output + (r + 8) * cols + c) =
                    __halves2half2(gateProduct(g.z, u.z, gb.x, ub.x), gateProduct(g.w, u.w, gb.y, ub.y));
        }
    }
}
template <int R, int C, int WM, int WN, int U>
void launchNative(Activations x, PpBank gw, PpBank uw, const half* bg, const half* bu, half* out, int m, int n, int k) {
    nativeGate<R, C, WM, WN, U>
        <<<dim3(tiles(m, R * WM * 16), tiles(n, C * WN * 8)), WM * WN * 32>>>(x, gw, uw, bg, bu, out, m, n, k);
}
} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
