// Copyright © 2018, Alibaba Group Holding Limited
#pragma once
#include <cfloat>
#include <cuda_fp16.h>
#include "MNNCUDAFunction.cuh"
namespace MNN {
namespace CUDA {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Keep each eight-half matrix row contiguous while spreading softmax accesses across shared-memory banks.
static __device__ __forceinline__ int probabilityColumn(int column) {
    return column ^ (((column >> 5) & 3) << 3);
}
static __device__ __forceinline__ unsigned halfPair(const half* laneColumn) {
    return *reinterpret_cast<const unsigned*>(laneColumn);
}
static __device__ __forceinline__ void prefillMma(float4& c, uint4 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
static __device__ __forceinline__ half clampPrefillScore(float score, float scale, half mask) {
    return __float2half_rn(fminf(65504.f, fmaxf(-65504.f, fmaf(scale, score, float(mask)))));
}
#endif
template <bool Packed>
__global__ void attentionPrefillBlock(const half* query, const half* key, const half* value, const half* mask, half* out,
                                  int length, int heads, int kvHeads, int maxKv, float scale, const int* pruneFlags,
                                  const uint2* packedKey, const uint2* packedValue) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int headDim = 128, scoreStride = 520;
    __shared__ __align__(16) half probability[32][scoreStride];
    constexpr int kvStride = 136;
    __shared__ __align__(16) half kvTile[Packed ? 1 : 32][kvStride];
    const int head = blockIdx.y, kvHead = head / (heads / kvHeads), queryBase = (Packed ? gridDim.x - 1 - blockIdx.x : blockIdx.x) * 32,
              lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int laneRow = lane / 4, laneColumn = 2 * (lane % 4), queryStride = heads * headDim;
    const int warpRow = (warp % 2) * 16;
    const half* q = query + ((queryBase + warpRow + laneRow) * heads + head) * headDim + laneColumn;
    uint4 queryFragment[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const half* a = q + 16 * i;
        queryFragment[i] =
            make_uint4(halfPair(a), halfPair(a + 8 * queryStride), halfPair(a + 8), halfPair(a + 8 * queryStride + 8));
    }
    const int activeKeys = pruneFlags[queryBase / 32] ? queryBase + 32 : length;
    for (int start = 0; start < activeKeys; start += 32) {
        const int base = (warp / 2) * 8, keyBase = start + base;
        if (!Packed) {
            for (int j = threadIdx.x; j < 32 * 16; j += blockDim.x) {
                const int row = j / 16, col = (j % 16) * 8;
                *reinterpret_cast<uint4*>(&kvTile[row][col]) =
                    *reinterpret_cast<const uint4*>(key + ((start + row) * kvHeads + kvHead) * headDim + col);
            }
            __syncthreads();
        }
        float4 c = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint2 keyFragment;
            if (Packed) {
                keyFragment = packedKey[(((kvHead * (length / 8) + keyBase / 8) * 8 + i) * 32) + lane];
            } else {
                unsigned addr =
                    static_cast<unsigned>(__cvta_generic_to_shared(&kvTile[base + lane % 8][16 * i + (lane / 8 % 2) * 8]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(keyFragment.x), "=r"(keyFragment.y)
                             : "r"(addr));
            }
            prefillMma(c, queryFragment[i], keyFragment);
        }
        const half* m = mask + (queryBase + warpRow + laneRow) * length + keyBase + laneColumn;
        *reinterpret_cast<half2*>(&probability[warpRow + laneRow][probabilityColumn(keyBase + laneColumn)]) =
            __halves2half2(clampPrefillScore(c.x, scale, m[0]), clampPrefillScore(c.y, scale, m[1]));
        *reinterpret_cast<half2*>(&probability[warpRow + laneRow + 8][probabilityColumn(keyBase + laneColumn)]) =
            __halves2half2(clampPrefillScore(c.z, scale, m[8 * length]), clampPrefillScore(c.w, scale, m[8 * length + 1]));
        if (!Packed) __syncthreads();
    }
    __syncthreads();
    // Match the two reductions of the 256-thread reference softmax before storing FP16 probabilities.
    bool needFullPV = threadIdx.x < gridDim.x && !pruneFlags[(1 + kvHead) * gridDim.x + threadIdx.x];
    for (int row = warp; row < 32; row += 8) {
        const int col = (lane / 4) * 32 + lane % 4;
        float scores[16], rowMax = -1e30f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = col + (i % 8) * 4 + (i / 8) * 256;
            scores[i] = idx < activeKeys ? float(probability[row][probabilityColumn(idx)]) : -65504.f;
            if (idx >= length) scores[i] = -FLT_MAX;
            rowMax = fmaxf(rowMax, scores[i]);
        }
        rowMax = warpReduceMax(rowMax);
        float part[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = scores[i] - rowMax, y = scores[i + 8] - rowMax;
            scores[i] = col + i * 4 < length ? expf(x < -87.f ? -87.f : x) : 0.f;
            scores[i + 8] = col + i * 4 + 256 < length ? expf(y < -87.f ? -87.f : y) : 0.f;
            part[i] = scores[i] + scores[i + 8];
        }
        float sum = ((part[0] + part[4]) + (part[2] + part[6])) + ((part[1] + part[5]) + (part[3] + part[7]));
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 16);
        sum += __shfl_xor_sync(0xffffffff, sum, 8);
        sum += __shfl_xor_sync(0xffffffff, sum, 4);
        float invSum = 1.0f / sum;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = col + (i % 8) * 4 + (i / 8) * 256;
            const half v = half(scores[i] * invSum);
            probability[row][probabilityColumn(idx)] = v;
            needFullPV |= idx >= queryBase + 32 && (__half_as_ushort(v) & 0x7fff) != 0;
        }
    }
    const bool includeSuffix = __syncthreads_or(needFullPV);
    // A skipped PV tile must have all-zero FP16 probabilities and finite values.
    const int end = includeSuffix ? length : queryBase + 32;

    float4 c[4] = {};
    const half* v = value + kvHead * maxKv * headDim;
    for (int start = 0; start < end; start += 32) {
        const int stop = min(32, end - start);
        if (!Packed) {
            for (int j = threadIdx.x; j < stop * (headDim / 8); j += blockDim.x) {
                const int row = j / (headDim / 8), col = (j % (headDim / 8)) * 8;
                *reinterpret_cast<uint4*>(&kvTile[row][col]) =
                    *reinterpret_cast<const uint4*>(v + (start + row) * headDim + col);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 32; j += 16) {
            if (j >= stop)
                break;
            const int col = probabilityColumn(start + j + (lane / 16) * 8);
            const unsigned addr =
                static_cast<unsigned>(__cvta_generic_to_shared(&probability[warpRow + lane % 16][col]));
            uint4 frag;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(frag.x), "=r"(frag.y), "=r"(frag.z), "=r"(frag.w)
                         : "r"(addr));
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int col = (warp / 2 + pair * 4) * 8;
                uint2 b;
                if (Packed) {
                    b = packedValue[(((kvHead * (length / 16) + (start + j) / 16) * 16 + col / 8) * 32) + lane];
                } else {
                    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&kvTile[j + lane % 16][col]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b.x), "=r"(b.y)
                                 : "r"(addr));
                }
                prefillMma(c[pair], frag, b);
            }
        }
        if (!Packed) __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        half* dst =
            out + ((queryBase + warpRow + laneRow) * heads + head) * headDim + (warp / 2 + i * 4) * 8 + laneColumn;
        *reinterpret_cast<half2*>(dst) = __floats2half2_rn(c[i].x, c[i].y);
        *reinterpret_cast<half2*>(dst + 8 * queryStride) = __floats2half2_rn(c[i].z, c[i].w);
    }
#endif
}
} // namespace CUDA
} // namespace MNN
