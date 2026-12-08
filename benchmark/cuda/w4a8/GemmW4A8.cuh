// Experimental SM80+ single projection, INT4 g64 weights and symmetric INT8 activations.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {

constexpr int kBlockRows = 128;
constexpr int kBlockCols = 64;

struct Weights {
    uint32_t* values;
    float2* affine;
};
struct Activations {
    uint4* values;
    float4* affine;
};

inline int tiles(int size, int tile) {
    return 1 + (size - 1) / tile;
}
inline bool supported(int sm, int m, int n, int k) {
    if (sm < 80 || m <= 0 || n <= 0 || k <= 0 || k % 64)
        return false;
    const int64_t rows = int64_t(tiles(m, kBlockRows)) * kBlockRows;
    const int64_t cols = int64_t(tiles(n, kBlockCols)) * kBlockCols;
    return rows * k <= INT_MAX && cols * k <= INT_MAX && rows * cols <= INT_MAX && tiles(n, kBlockCols) <= 65535 &&
           tiles(k / 32, 4) <= 65535;
}
// Check supported() once on resize. All buffer sizes below are element counts.
inline size_t weightWords(int n, int k) {
    return size_t(tiles(n, kBlockCols)) * kBlockCols * k / 8;
}
inline size_t weightScales(int n, int k) {
    return size_t(tiles(n, kBlockCols)) * kBlockCols * (k / 64);
}
inline size_t activationFragments(int m, int k) {
    return size_t(tiles(m, kBlockRows)) * kBlockRows * (k / 16);
}
inline size_t activationScales(int m, int k) {
    return size_t(tiles(m, kBlockRows)) * kBlockRows * (k / 64);
}

__device__ __forceinline__ uint32_t fourNibbles(const uint8_t* p) {
    return (p[0] >> 4) | ((p[0] & 15u) << 8) | ((p[1] >> 4) << 16) | ((p[1] & 15u) << 24);
}
template <bool tail>
__global__ void packWeights(const uint8_t* src, const half* scales, const half* offsets, Weights dst, int n, int k) {
    const int lane = threadIdx.x % 32, tile = blockIdx.x, groups = k / 32;
    const int g = (blockIdx.y * blockDim.x + threadIdx.x) / 32;
    if (g >= groups)
        return;
    const int col = tile * 8 + lane / 4;
    uint32_t packed = 0;
    if (!tail || col < n) {
        const uint8_t* p = src + col * (k / 2) + g * 16 + (lane % 4) * 2;
        packed = fourNibbles(p) | (fourNibbles(p + 8) << 4);
    }
    // Both nibbles of a byte feed the same IMMA lane, in different K halves.
    const int panel = tile / 8, within = tile % 8;
    dst.values[((panel * groups + g) * 8 + within) * 32 + lane] = packed;
    if (!(g & 1) && lane < 8) {
        const int c = tile * 8 + lane;
        float scale = 0, offset = 0;
        if (!tail || c < n) {
            int index = c * (k / 64) + g / 2;
            scale = float(scales[index]);
            offset = float(offsets[index]) - 8.f * scale;
        }
        dst.affine[((panel * (groups / 2) + g / 2) * 8 + within) * 8 + lane] = make_float2(scale, offset);
    }
}
inline cudaError_t pack(const uint8_t* src, const half* scales, const half* offsets, Weights dst, int n, int k,
                        cudaStream_t stream = nullptr) {
    dim3 grid(tiles(n, kBlockCols) * 8, tiles(k / 32, 4));
    if (n % kBlockCols)
        packWeights<true><<<grid, 128, 0, stream>>>(src, scales, offsets, dst, n, k);
    else
        packWeights<false><<<grid, 128, 0, stream>>>(src, scales, offsets, dst, n, k);
    return cudaGetLastError();
}
__device__ __forceinline__ float4 half4ToFloat(uint2 bits) {
    const float2 lo = __half22float2(__halves2half2(__ushort_as_half(bits.x), __ushort_as_half(bits.x >> 16)));
    const float2 hi = __half22float2(__halves2half2(__ushort_as_half(bits.y), __ushort_as_half(bits.y >> 16)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ uint32_t quantize4(float4 x, float inv, int& sum) {
    const int a = int(roundf(x.x * inv)), b = int(roundf(x.y * inv)), c = int(roundf(x.z * inv)),
              d = int(roundf(x.w * inv));
    sum += a + b + c + d;
    return (unsigned(a) & 255) | ((unsigned(b) & 255) << 8) | ((unsigned(c) & 255) << 16) | (unsigned(d) << 24);
}
__device__ __forceinline__ float absMax(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}
template <bool tail>
__global__ void fusedPackX(const half* input, Activations dst, int m, int k) {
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
            const uint2* p = reinterpret_cast<const uint2*>(input + (row + h * 8) * k + g * 32) + lane % 4;
            lo = p[0];
            hi = p[4];
        }
        const float4 a = half4ToFloat(lo), b = half4ToFloat(hi);
        float mx = fmaxf(absMax(a), absMax(b));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
        const float inv = mx > 0 ? 127.f / mx : 0.f, d = mx > 0 ? 1.f / inv : 0.f;
        int sum = 0;
        const uint32_t first = quantize4(a, inv, sum), second = quantize4(b, inv, sum);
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
__device__ __forceinline__ int4 dot32(uint4 a, uint32_t packed) {
    int4 dots = {};
#if __CUDA_ARCH__ >= 800
    uint32_t b0 = packed & 0x0f0f0f0f, b1 = (packed >> 4) & 0x0f0f0f0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(dots.x), "+r"(dots.y), "+r"(dots.z), "+r"(dots.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
    return dots;
}
__device__ __forceinline__ void accumulate(float4& v, int4 dot, float4 a, float4 w) {
    v.x = fmaf(a.x * w.x, float(dot.x), fmaf(a.y, w.y, v.x));
    v.y = fmaf(a.x * w.z, float(dot.y), fmaf(a.y, w.w, v.y));
    v.z = fmaf(a.z * w.x, float(dot.z), fmaf(a.w, w.y, v.z));
    v.w = fmaf(a.z * w.z, float(dot.w), fmaf(a.w, w.w, v.w));
}
template <bool tail>
__global__ void project(Activations x, Weights w, const half* bias, half* out, int m, int n, int k) {
    constexpr int rows = 2, cols = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, groups = k / 32;
    const int r0 = (blockIdx.x * 4 + warp) * rows, c0 = blockIdx.y * cols;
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
inline cudaError_t quantize(const half* input, Activations dst, int m, int k, cudaStream_t stream = nullptr) {
    dim3 grid(tiles(m, kBlockRows) * 8, tiles(k / 32, 4));
    if (m % kBlockRows)
        fusedPackX<true><<<grid, 128, 0, stream>>>(input, dst, m, k);
    else
        fusedPackX<false><<<grid, 128, 0, stream>>>(input, dst, m, k);
    return cudaGetLastError();
}
inline cudaError_t gemm(Activations x, Weights w, const half* bias, half* out, int m, int n, int k,
                        cudaStream_t stream = nullptr) {
    dim3 grid(tiles(m, kBlockRows), tiles(n, kBlockCols));
    if (m % kBlockRows || n % kBlockCols)
        project<true><<<grid, 128, 0, stream>>>(x, w, bias, out, m, n, k);
    else
        project<false><<<grid, 128, 0, stream>>>(x, w, bias, out, m, n, k);
    return cudaGetLastError();
}

} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
