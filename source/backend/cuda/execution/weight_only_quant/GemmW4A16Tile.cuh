// Copyright © 2018, Alibaba Group Holding Limited
#ifndef MNN_CUDA_GEMM_W4A16_TILE_CUH
#define MNN_CUDA_GEMM_W4A16_TILE_CUH

// XOR the 16-byte groups so ldmatrix can read the rows of each fragment in parallel.
template <int KTile = 64>
__device__ __forceinline__ int w4TileOffset(int row, int column) {
    static_assert(KTile >= 16 && (KTile & (KTile - 1)) == 0, "Power-of-two K tile required");
    return row * KTile + (column ^ ((row & (KTile / 8 - 1)) * 8));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned w4SharedAddress(const half* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ uint4 w4LoadA(const half* pointer) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(w4SharedAddress(pointer)));
    return a;
}

__device__ __forceinline__ uint2 w4LoadB(const half* pointer) {
    uint2 b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.x), "=r"(b.y) : "r"(w4SharedAddress(pointer)));
    return b;
}

__device__ __forceinline__ void w4Mma(float4& d, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ uint4 w4ExpandEight(unsigned packed, float scale, float offset) {
    unsigned words[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int byte = (packed >> (8 * j)) & 255;
        half2 pair = __floats2half2_rn(fmaf(float((byte >> 4) - 8), scale, offset),
                                       fmaf(float((byte & 15) - 8), scale, offset));
        words[j] = __half_as_ushort(pair.x) | (unsigned(__half_as_ushort(pair.y)) << 16);
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
}

__device__ __forceinline__ bool w4ExactHalfFma(half scale, half offset) {
    // In this range q*scale+offset is a multiple of 2^-24 in [-1,1] and is exact in FP32.
    return (__half_as_ushort(scale) & 0x7fff) <= 0x2c00 && (__half_as_ushort(offset) & 0x7fff) <= 0x3800;
}

__device__ __forceinline__ uint4 w4ExpandEightHalf(unsigned packed, half scale, half offset) {
    unsigned pairs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned bits = 0x64006400u | (__byte_perm(packed >> 4, packed, 0x0400 + j * 0x0101) & 0x000f000fu);
        const half2 codes = __hsub2(__halves2half2(__ushort_as_half(bits & 0xffff), __ushort_as_half(bits >> 16)),
                                    __float2half2_rn(1032.0f));
        const half2 value = __hfma2(codes, __half2half2(scale), __half2half2(offset));
        pairs[j] = __half_as_ushort(value.x) | (unsigned(__half_as_ushort(value.y)) << 16);
    }
    return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

__device__ __forceinline__ uint4 w4ExpandEight(unsigned packed, half scale, half offset) {
    if (w4ExactHalfFma(scale, offset)) return w4ExpandEightHalf(packed, scale, offset);
    return w4ExpandEight(packed, float(scale), float(offset));
}

template <int Rows, int Cols, int KTile, int Threads, bool Async>
__device__ __forceinline__ void w4FillTile(half* tile, const half* input, const uint8_t* weights,
                                          const half* scales, const half* offsets, int depth, int k, int tid) {
#pragma unroll
    for (int i = tid; i < Rows * (KTile / 8); i += Threads) {
        const int row = i / (KTile / 8), col = (i % (KTile / 8)) * 8;
        half* dst = tile + w4TileOffset<KTile>(row, col);
        const half* src = input + row * depth + k + col;
        if (Async) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(w4SharedAddress(dst)), "l"(src) : "memory");
        } else {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        }
    }
    if (Async) asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
    for (int i = tid; i < Cols * (KTile / 8); i += Threads) {
        const int row = i / (KTile / 8), col = (i % (KTile / 8)) * 8;
        const int group = (row * depth + k) / 64 + (KTile > 64 ? col / 64 : 0);
        const float scale = float(scales[group]), offset = float(offsets[group]);
        const unsigned packed = *reinterpret_cast<const unsigned*>(weights + (row * depth + k + col) / 2);
        *reinterpret_cast<uint4*>(tile + Rows * KTile + w4TileOffset<KTile>(row, col)) = w4ExpandEight(packed, scale, offset);
    }
}

__device__ __forceinline__ half2 w4StorePair(float x, float y, float2 bias, float lo, float hi) {
    x += bias.x;
    y += bias.y;
    if (lo != -FLT_MAX) { x = fmaxf(x, lo); y = fmaxf(y, lo); }
    if (hi != FLT_MAX) { x = fminf(x, hi); y = fminf(y, hi); }
    return __floats2half2_rn(x, y);
}
#endif

template <int Rows, int Cols, int KTile, int WarpRows, int WarpCols, int Loaders, bool Paired>
__global__ __launch_bounds__(WarpRows * WarpCols * 32 + Loaders)
void w4FullTile(const half* input, const uint8_t* weights, const half* scales, const half* offsets,
                const half* bias, half* output, int columns, int depth, float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int threads = WarpRows * WarpCols * 32, warpHeight = Rows / WarpRows;
    constexpr int warpWidth = Cols / WarpCols, stageSize = (Rows + Cols) * KTile;
    static_assert(Rows % (WarpRows * 16) == 0 && Cols % (WarpCols * 8) == 0, "Incomplete MMA tile");
    static_assert(!Paired || warpWidth % 16 == 0, "Paired B fragments need 16 columns");
    constexpr int fillThreads = Loaders ? Loaders : threads;
    extern __shared__ __align__(32) half storage[];
    const int tid = threadIdx.x, lane = tid % 32, warpRow = tid / (WarpCols * 32), warpCol = (tid / 32) % WarpCols;
    const int firstRow = (Paired ? blockIdx.x : blockIdx.y) * Rows;
    const int firstCol = (Paired ? blockIdx.y : blockIdx.x) * Cols;
    input += size_t(firstRow) * depth;
    weights += size_t(firstCol) * (depth / 2);
    scales += firstCol * (depth / 64);
    offsets += firstCol * (depth / 64);
    float4 acc[warpHeight / 16][warpWidth / 8];
#pragma unroll
    for (int i = 0; i < warpHeight / 16; ++i) {
#pragma unroll
        for (int j = 0; j < warpWidth / 8; ++j) acc[i][j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    // Extra warps expand the next weight tile while the compute warps consume the current one.
    if (Loaders && tid >= threads) {
        w4FillTile<Rows, Cols, KTile, fillThreads, true>(storage, input, weights, scales, offsets,
                                                         depth, 0, tid - threads);
    }
    constexpr int unroll = Paired ? 2 : 1;
#pragma unroll unroll
    for (int k = 0; k < depth; k += KTile) {
        const int page = Loaders ? (k / KTile) % 2 : 0;
        half* tile = storage + page * stageSize;
        if (Loaders) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (tid >= threads) {
                if (k + KTile < depth) {
                    w4FillTile<Rows, Cols, KTile, fillThreads, true>(storage + (1 - page) * stageSize, input, weights,
                                                                     scales, offsets, depth, k + KTile, tid - threads);
                }
                continue;
            }
        } else {
            w4FillTile<Rows, Cols, KTile, threads, false>(tile, input, weights, scales, offsets, depth, k, tid);
            __syncthreads();
        }
#pragma unroll
        for (int q = 0; q < KTile; q += 16) {
            uint4 a[warpHeight / 16];
            uint2 b[warpWidth / 8];
#pragma unroll
            for (int i = 0; i < warpHeight / 16; ++i) {
                const int row = warpRow * warpHeight + i * 16 + lane % 16;
                a[i] = w4LoadA(tile + w4TileOffset<KTile>(row, q + (lane / 16) * 8));
            }
            if (Paired) {
#pragma unroll
                for (int j = 0; j < warpWidth / 8; j += 2) {
                    const int row = warpCol * warpWidth + j * 8 + lane % 8 + (lane / 16) * 8;
                    const auto v = w4LoadA(tile + Rows * KTile +
                                           w4TileOffset<KTile>(row, q + (lane / 8 % 2) * 8));
                    b[j] = make_uint2(v.x, v.y);
                    b[j + 1] = make_uint2(v.z, v.w);
                }
            } else {
#pragma unroll
                for (int j = 0; j < warpWidth / 8; ++j) {
                    const int row = warpCol * warpWidth + j * 8 + lane % 8;
                    b[j] = w4LoadB(tile + Rows * KTile + w4TileOffset<KTile>(row, q + (lane / 8 % 2) * 8));
                }
            }
#pragma unroll
            for (int i = 0; i < warpHeight / 16; ++i) {
#pragma unroll
                for (int j = 0; j < warpWidth / 8; ++j) w4Mma(acc[i][j], a[i], b[j]);
            }
        }
        if (!Loaders) __syncthreads();
    }
    if (tid >= threads) return;
#pragma unroll
    for (int i = 0; i < warpHeight / 16; ++i) {
#pragma unroll
        for (int j = 0; j < warpWidth / 8; ++j) {
            const int row = firstRow + warpRow * warpHeight + i * 16 + lane / 4;
            const int col = firstCol + warpCol * warpWidth + j * 8 + (lane % 4) * 2;
            const float2 b = __half22float2(*reinterpret_cast<const half2*>(bias + col));
            const float4 v = acc[i][j];
            half* dst = output + size_t(row) * columns + col;
            *reinterpret_cast<half2*>(dst) = w4StorePair(v.x, v.y, b, lo, hi);
            *reinterpret_cast<half2*>(dst + 8 * columns) = w4StorePair(v.z, v.w, b, lo, hi);
        }
    }
#endif
}
#endif
