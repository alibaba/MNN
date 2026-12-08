#ifndef MNN_CUDA_GEMM_W4A16_SPLITK_CUH
#define MNN_CUDA_GEMM_W4A16_SPLITK_CUH

// K-split partial sums for the tail-wave hybrid schedule. Only the remainder columns
// of a projection are split, so the FP32 fixup workspace stays far smaller than a
// full split-K pass; whole waves still run the untouched single-pass tile.

#include <cfloat>

template <int Rows, int Cols, int KTile, int WarpRows, int WarpCols, int Loaders, bool Paired>
__global__ __launch_bounds__(WarpRows * WarpCols * 32 + Loaders)
void w4SplitK(const half* input, const uint8_t* weights, const half* scales, const half* offsets,
              float* partial, int columns, int depth, int rows, int split) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int threads = WarpRows * WarpCols * 32;
    constexpr int warpHeight = Rows / WarpRows, warpWidth = Cols / WarpCols;
    constexpr int stageSize = (Rows + Cols) * KTile;
    constexpr int fillThreads = Loaders ? Loaders : threads;
    static_assert(Rows % (WarpRows * 16) == 0 && Cols % (WarpCols * 8) == 0, "Incomplete MMA tile");
    extern __shared__ __align__(32) half storage[];
    const int tid = threadIdx.x, lane = tid % 32;
    const int warpRow = tid / (WarpCols * 32), warpCol = (tid / 32) % WarpCols;
    const int firstRow = (Paired ? blockIdx.x : blockIdx.y) * Rows;
    const int firstCol = (Paired ? blockIdx.y : blockIdx.x) * Cols;
    const int chunk = depth / split, kBegin = blockIdx.z * chunk, kEnd = kBegin + chunk;
    input += size_t(firstRow) * depth;
    weights += size_t(firstCol) * (depth / 2);
    scales += firstCol * (depth / 64);
    offsets += firstCol * (depth / 64);
    float4 acc[warpHeight / 16][warpWidth / 8];
#pragma unroll
    for (int i = 0; i < warpHeight / 16; ++i)
#pragma unroll
        for (int j = 0; j < warpWidth / 8; ++j) acc[i][j] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (Loaders && tid >= threads) {
        w4FillTile<Rows, Cols, KTile, fillThreads, true>(storage, input, weights, scales, offsets, depth, kBegin,
                                                       tid - threads);
    }
#pragma unroll 1
    for (int k = kBegin; k < kEnd; k += KTile) {
        const int page = Loaders ? ((k - kBegin) / KTile) % 2 : 0;
        half* tile = storage + page * stageSize;
        if (Loaders) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (tid >= threads) {
                if (k + KTile < kEnd) {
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
                    const auto v = w4LoadA(tile + Rows * KTile + w4TileOffset<KTile>(row, q + (lane / 8 % 2) * 8));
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
            for (int i = 0; i < warpHeight / 16; ++i)
#pragma unroll
                for (int j = 0; j < warpWidth / 8; ++j) w4Mma(acc[i][j], a[i], b[j]);
        }
        if (!Loaders) __syncthreads();
    }
    if (tid >= threads) return;
    float* dst = partial + size_t(blockIdx.z) * rows * columns;
#pragma unroll
    for (int i = 0; i < warpHeight / 16; ++i) {
#pragma unroll
        for (int j = 0; j < warpWidth / 8; ++j) {
            const int row = firstRow + warpRow * warpHeight + i * 16 + lane / 4;
            const int col = firstCol + warpCol * warpWidth + j * 8 + (lane % 4) * 2;
            const float4 v = acc[i][j];
            float* p = dst + size_t(row) * columns + col;
            p[0] = v.x; p[1] = v.y;
            p[8 * columns] = v.z; p[8 * columns + 1] = v.w;
        }
    }
#endif
}

__global__ void w4ReduceRegion(const float* partial, const half* bias, half* output, int remCols, int rows,
                               int outStride, int colBase, int split, float lo, float hi) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(rows) * remCols;
    if (idx >= total) return;
    const int r = int(idx / remCols), c = int(idx % remCols);
    float s = 0.f;
    for (int z = 0; z < split; ++z) s += partial[size_t(z) * total + idx];
    s += float(bias[colBase + c]);
    if (lo != -FLT_MAX) s = fmaxf(s, lo);
    if (hi != FLT_MAX) s = fminf(s, hi);
    output[size_t(r) * outStride + colBase + c] = __float2half(s);
}

#endif
