// Copyright © 2018, Alibaba Group Holding Limited
#ifndef MNN_CUDA_GEMM_W4A16_GATE_UP_CUH
#define MNN_CUDA_GEMM_W4A16_GATE_UP_CUH

// The two weight banks share an activation tile and accumulate independently in FP32.
constexpr int kGateUpRows = 128, kGateUpCols = 32, kGateUpKTile = 64;
constexpr int kGateUpWarpRows = 4, kGateUpWarpCols = 2, kGateUpLoaders = 128;
constexpr int kGateUpStage = (kGateUpRows + 2 * kGateUpCols) * kGateUpKTile;
constexpr int kGateUpSharedBytes = 2 * kGateUpStage * sizeof(half);
constexpr int kGateUpComputeThreads = kGateUpWarpRows * kGateUpWarpCols * 32;
constexpr int kGateUpThreads = kGateUpComputeThreads + kGateUpLoaders;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int Rows, int KTile, int Loaders>
__device__ __forceinline__ void copyGateUpInput(half* tile, const half* input, int depth, int k, int tid) {
#pragma unroll
    for (int i = tid; i < Rows * (KTile / 8); i += Loaders) {
        const int row = i / (KTile / 8), col = (i % (KTile / 8)) * 8;
        const half* src = input + size_t(row) * depth + k + col;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(w4SharedAddress(tile + w4TileOffset<KTile>(row, col))), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Rows, int Cols, int KTile, int Loaders>
__device__ __forceinline__ void loadGateUpStage(half* tile, const half* input, const W4A16GateUp& pair,
                                                int depth, int k, int tid) {
    static_assert(KTile <= 64 && (64 % KTile) == 0, "One quant group per KTile chunk");
    copyGateUpInput<Rows, KTile, Loaders>(tile, input, depth, k, tid);
#pragma unroll
    for (int bank = 0; bank < 2; ++bank) {
        const auto& projection = bank == 0 ? pair.gate : pair.up;
#pragma unroll
        for (int i = tid; i < Cols * (KTile / 8); i += Loaders) {
            const int row = i / (KTile / 8), col = (i % (KTile / 8)) * 8;
            const size_t group = size_t(row) * (depth / 64) + k / 64;
            const auto src = projection.weights + (size_t(row) * depth + k + col) / 2;
            const auto packed = *reinterpret_cast<const unsigned*>(src);
            half* dst = tile + (Rows + bank * Cols) * KTile + w4TileOffset<KTile>(row, col);
            *reinterpret_cast<uint4*>(dst) = w4ExpandEight(packed, float(projection.scales[group]),
                                                           float(projection.offsets[group]));
        }
    }
}

template <int Rows, int Cols, int KTile, int Loaders>
__device__ __forceinline__ void loadPairedGateUp(half* storage, const half* input, const W4A16GateUp& pair,
                                                int depth, int tid) {
    static_assert(KTile == 64 && Loaders == Cols * 4, "Two loaders per row of each g64 projection");
    constexpr int stageSize = (Rows + 2 * Cols) * KTile;
    const int bank = tid / (Cols * 2), row = (tid / 2) % Cols, col = (tid % 2) * 32;
    const auto& projection = bank ? pair.up : pair.gate;
    const auto* weights = projection.weights + size_t(row) * (depth / 2) + col / 2;
    const auto* scales = projection.scales + size_t(row) * (depth / 64);
    const auto* offsets = projection.offsets + size_t(row) * (depth / 64);
    const bool aligned = (reinterpret_cast<uintptr_t>(weights) & 15) == 0;
    for (int k = 0; k < depth; k += KTile) {
        half* tile = storage + ((k / KTile) % 2) * stageSize;
        const auto* src = reinterpret_cast<const unsigned*>(weights + k / 2);
        // A weight view may start at any four-byte boundary.
        const uint4 packed = aligned ? *reinterpret_cast<const uint4*>(src)
                                     : make_uint4(src[0], src[1], src[2], src[3]);
        const half scale = scales[k / 64], offset = offsets[k / 64];
        copyGateUpInput<Rows, KTile, Loaders>(tile, input, depth, k, tid);
        const unsigned words[] = {packed.x, packed.y, packed.z, packed.w};
        half* dst = tile + (Rows + bank * Cols) * KTile;
        if (w4ExactHalfFma(scale, offset)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<uint4*>(dst + w4TileOffset<KTile>(row, col + j * 8)) =
                    w4ExpandEightHalf(words[j], scale, offset);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<uint4*>(dst + w4TileOffset<KTile>(row, col + j * 8)) =
                    w4ExpandEight(words[j], float(scale), float(offset));
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // Both warp roles rendezvous on barrier 1 from different instruction addresses.
        asm volatile("barrier.sync 1;" ::: "memory");
    }
}

__device__ __forceinline__ half2 roundedGateUp(half2 gate, half2 up, const half* table) {
    const half sg0 = __ldg(table + __half_as_ushort(gate.x)), sg1 = __ldg(table + __half_as_ushort(gate.y));
    return __floats2half2_rn(float(up.x) * float(sg0), float(up.y) * float(sg1));
}
#endif

template <int Rows, int Cols, int KTile, int WarpRows, int WarpCols, int Loaders, bool Paired = false>
__global__ __launch_bounds__(WarpRows * WarpCols * 32 + Loaders)
void w4GateUpTile(const half* input, W4A16GateUp pair, half* output, int columns, int depth) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int computeThreads = WarpRows * WarpCols * 32;
    constexpr int warpHeight = Rows / WarpRows, warpWidth = Cols / WarpCols;
    constexpr int stageSize = (Rows + 2 * Cols) * KTile;
    static_assert(Rows % (WarpRows * 16) == 0 && Cols % (WarpCols * 8) == 0, "Incomplete MMA tile");
    extern __shared__ __align__(32) half storage[];
    const int tid = threadIdx.x, lane = tid % 32;
    const int warpRow = tid / (WarpCols * 32), warpCol = (tid / 32) % WarpCols;
    const int firstRow = (Paired ? blockIdx.x : blockIdx.y) * Rows;
    const int firstCol = (Paired ? blockIdx.y : blockIdx.x) * Cols;
    static_assert(!Paired || warpWidth % 16 == 0, "Paired B fragments need 16 columns");
    input += size_t(firstRow) * depth;
    const size_t weightBase = size_t(firstCol) * (depth / 2), groupBase = size_t(firstCol) * (depth / 64);
    pair.gate.weights += weightBase;
    pair.up.weights += weightBase;
    pair.gate.scales += groupBase;
    pair.up.scales += groupBase;
    pair.gate.offsets += groupBase;
    pair.up.offsets += groupBase;
    float4 acc[2][warpHeight / 16][warpWidth / 8];
#pragma unroll
    for (int bank = 0; bank < 2; ++bank) {
#pragma unroll
        for (int i = 0; i < warpHeight / 16; ++i) {
#pragma unroll
            for (int j = 0; j < warpWidth / 8; ++j) acc[bank][i][j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    if constexpr (Paired) {
        // Loader warps publish the next page while MMA warps consume the current one.
        if (tid >= computeThreads) {
            loadPairedGateUp<Rows, Cols, KTile, Loaders>(storage, input, pair, depth, tid - computeThreads);
            return;
        }
    } else if (tid >= computeThreads) {
        loadGateUpStage<Rows, Cols, KTile, Loaders>(storage, input, pair, depth, 0, tid - computeThreads);
    }
    for (int k = 0; k < depth; k += KTile) {
        const int page = (k / KTile) % 2;
        if constexpr (Paired) {
            asm volatile("barrier.sync 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (tid >= computeThreads) {
                if (k + KTile < depth) {
                    loadGateUpStage<Rows, Cols, KTile, Loaders>(storage + (1 - page) * stageSize, input, pair,
                                                               depth, k + KTile, tid - computeThreads);
                }
                continue;
            }
        }
        const half* tile = storage + page * stageSize;
#pragma unroll
        for (int q = 0; q < KTile; q += 16) {
            uint4 a[warpHeight / 16];
#pragma unroll
            for (int i = 0; i < warpHeight / 16; ++i) {
                a[i] = w4LoadA(tile + w4TileOffset<KTile>(warpRow * warpHeight + i * 16 + lane % 16,
                                                          q + (lane / 16) * 8));
            }
            // Both projections consume the same A fragment and accumulate independently in K order.
#pragma unroll
            for (int bank = 0; bank < 2; ++bank) {
                uint2 b[warpWidth / 8];
                if (Paired) {
#pragma unroll
                    for (int j = 0; j < warpWidth / 8; j += 2) {
                        const int row = warpCol * warpWidth + j * 8 + lane % 8 + (lane / 16) * 8;
                        const auto v = w4LoadA(tile + (Rows + bank * Cols) * KTile +
                                               w4TileOffset<KTile>(row, q + (lane / 8 % 2) * 8));
                        b[j] = make_uint2(v.x, v.y);
                        b[j + 1] = make_uint2(v.z, v.w);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < warpWidth / 8; ++j) {
                        b[j] = w4LoadB(tile + (Rows + bank * Cols) * KTile +
                                       w4TileOffset<KTile>(warpCol * warpWidth + j * 8 + lane % 8,
                                                           q + (lane / 8 % 2) * 8));
                    }
                }
#pragma unroll
                for (int i = 0; i < warpHeight / 16; ++i) {
#pragma unroll
                    for (int j = 0; j < warpWidth / 8; ++j) w4Mma(acc[bank][i][j], a[i], b[j]);
                }
            }
        }
    }
    if (tid >= computeThreads) return;
#pragma unroll
    for (int i = 0; i < warpHeight / 16; ++i) {
#pragma unroll
        for (int j = 0; j < warpWidth / 8; ++j) {
            const int row = firstRow + warpRow * warpHeight + i * 16 + lane / 4;
            const int col = firstCol + warpCol * warpWidth + j * 8 + (lane % 4) * 2;
            const float2 gb = __half22float2(*reinterpret_cast<const half2*>(pair.gate.bias + col));
            const float2 ub = __half22float2(*reinterpret_cast<const half2*>(pair.up.bias + col));
            const float4 g = acc[0][i][j], u = acc[1][i][j];
            half* dst = output + size_t(row) * columns + col;
            *reinterpret_cast<half2*>(dst) = roundedGateUp(__floats2half2_rn(g.x + gb.x, g.y + gb.y),
                                                          __floats2half2_rn(u.x + ub.x, u.y + ub.y), pair.silu);
            *reinterpret_cast<half2*>(dst + size_t(8) * columns) = roundedGateUp(__floats2half2_rn(g.z + gb.x, g.w + gb.y),
                                                                        __floats2half2_rn(u.z + ub.x, u.w + ub.y),
                                                                        pair.silu);
        }
    }
#endif
}
#endif
