// Copyright © 2018, Alibaba Group Holding Limited
#include "GemmW4A16.cuh"
#include <cfloat>
#include "../../core/runtime/CUDASharedWorkspace.hpp"
#if CUDART_VERSION >= 11020
#include <cuda_fp16.h>
#include <mma.h>
#endif
namespace MNN {
namespace CUDA {
#if CUDART_VERSION >= 11020
namespace {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
namespace wmma = nvcuda::wmma;
#endif

#include "GemmW4A16Tile.cuh"
#include "GemmW4A16Down.cuh"
#include "GemmW4A16SplitK.cuh"

template <int BM, int BN, int BK, bool Down = false>
__device__ __forceinline__ void implicitW4Block(const half* __restrict__ a, const unsigned char* __restrict__ w, const half* __restrict__ s,
                           const half* __restrict__ o, const half* __restrict__ bias, half* out, int m, int n, int k,
                           float minValue, float maxValue) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WMC = BM < 64 ? BM / 16 : 4, WNC = BM < 64 ? (BN / 16 < 4 ? BN / 16 : 4) : 2, WC = WMC * WNC,
                  WM = BM / WMC, WN = BN / WNC, ST = BK + 8;
    static_assert(!Down || (BM == 256 && BN == 64 && BK == 32), "Unexpected down projection tile");
    constexpr int panelBytes = (BM * ST + BN * (Down ? 48 : ST)) * sizeof(half);
    constexpr int outputBytes = WC * 256 * sizeof(float);
    __shared__ __align__(32) unsigned char memory[panelBytes > outputBytes ? panelBytes : outputBytes];
    half* sa = reinterpret_cast<half*>(memory);
    half* sb = sa + BM * ST;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    int wr = warp / WNC, wc = warp % WNC;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WM / 16][WN / 16];
#pragma unroll
    for (int mi = 0; mi < WM / 16; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN / 16; ++ni)
            wmma::fill_fragment(acc[mi][ni], 0.0f);
    }
    for (int kk = 0; kk < k; kk += BK) {
        for (int t = tid; t < BM * BK / 8; t += WC * 32) {
            int r = t / (BK / 8), c = (t % (BK / 8)) * 8;
            if (Down || m0 + r < m) {
                reinterpret_cast<uint4*>(sa + r * ST + c)[0] =
                    reinterpret_cast<const uint4*>(a + (size_t)(m0 + r) * k + kk + c)[0];
            } else {
                reinterpret_cast<uint4*>(sa + r * ST + c)[0] = make_uint4(0, 0, 0, 0);
            }
        }
        if (Down) {
            loadDownWeights(sb, w + size_t(n0) * (k / 2), s + n0 * (k / 64), o + n0 * (k / 64), k, kk);
        } else {
            for (int t = tid; t < BN * BK / 8; t += WC * 32) {
                int r = t / (BK / 8), c = (t % (BK / 8)) * 8;
                uint32_t q = 0x88888888;
                float scale = 0, off = 0;
                if (n0 + r < n) {
                    q = *reinterpret_cast<const uint32_t*>(w + (size_t)(n0 + r) * (k / 2) + (kk + c) / 2);
                    int ix = (n0 + r) * (k / 64) + (kk + c) / 64;
                    scale = __half2float(s[ix]);
                    off = __half2float(o[ix]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int byte = (q >> (j * 8)) & 255;
                    sb[r * ST + c + 2 * j] = __float2half_rn(fmaf(float((byte >> 4) - 8), scale, off));
                    sb[r * ST + c + 2 * j + 1] = __float2half_rn(fmaf(float((byte & 15) - 8), scale, off));
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int qk = 0; qk < BK; qk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af[WM / 16];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf[WN / 16];
#pragma unroll
            for (int mi = 0; mi < WM / 16; ++mi)
                wmma::load_matrix_sync(af[mi], sa + (wr * WM + mi * 16) * ST + qk, ST);
#pragma unroll
            for (int ni = 0; ni < WN / 16; ++ni) {
                const int row = wc * WN + ni * 16;
                const int index = Down ? (qk / 16 * BN + row) * 24 : row * ST + qk;
                wmma::load_matrix_sync(bf[ni], sb + index, Down ? 24 : ST);
            }
#pragma unroll
            for (int mi = 0; mi < WM / 16; ++mi) {
#pragma unroll
                for (int ni = 0; ni < WN / 16; ++ni)
                    wmma::mma_sync(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
            }
        }
        __syncthreads();
    }
    float* tile = reinterpret_cast<float*>(memory) + warp * 256;
#pragma unroll
    for (int mi = 0; mi < WM / 16; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN / 16; ++ni) {
            wmma::store_matrix_sync(tile, acc[mi][ni], 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                int r = m0 + wr * WM + mi * 16 + i / 16, c = n0 + wc * WN + ni * 16 + i % 16;
                if (r < m && c < n) {
                    float value = tile[i] + __half2float(bias[c]);
                    if (minValue != -FLT_MAX)
                        value = fmaxf(value, minValue);
                    if (maxValue != FLT_MAX)
                        value = fminf(value, maxValue);
                    out[(size_t)r * n + c] = __float2half_rn(value);
                }
            }
            __syncwarp();
        }
    }
#endif
}
template <int BM, int BN, int BK>
__global__ void implicitW4(const half* __restrict__ a, const unsigned char* __restrict__ w, const half* __restrict__ s,
                           const half* __restrict__ o, const half* __restrict__ bias, half* out, int m, int n, int k,
                           float minValue, float maxValue) {
    implicitW4Block<BM, BN, BK>(a, w, s, o, bias, out, m, n, k, minValue, maxValue);
}

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
__global__ void narrowW4Pair(const half* input, W4A16Projection first, W4A16Projection second,
                             half* firstOutput, half* secondOutput, int rows, int columns, int depth) {
    const auto& p = blockIdx.z == 0 ? first : second;
    half* out = blockIdx.z == 0 ? firstOutput : secondOutput;
    implicitW4Block<32, 32, 128>(input, p.weights, p.scales, p.offsets, p.bias, out, rows, columns, depth,
                                -FLT_MAX, FLT_MAX);
}
#endif

template <int BM, int BN, int BK>
void launch(const half* a, const unsigned char* w, const half* s, const half* o, const half* b, half* out, int m, int n,
            int k, float minValue, float maxValue, cudaStream_t stream) {
    implicitW4<BM, BN, BK>
        <<<dim3((n + BN - 1) / BN, (m + BM - 1) / BM), (BM < 64 ? (BM / 16) * (BN / 16 < 4 ? BN / 16 : 4) : 8) * 32, 0,
           stream>>>(a, w, s, o, b, out, m, n, k, minValue, maxValue);
}

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "GemmW4A16GateUp.cuh"
#endif

struct FullTile {
    decltype(&w4FullTile<64, 64, 64, 2, 2, 0, false>) kernel;
    int rows, cols, ktile, threads, sharedBytes;
    bool weightMajor;
};

template <int Rows, int Cols, int KTile, int WarpRows, int WarpCols, int Loaders, bool Paired = false>
FullTile fullTile() {
    return {w4FullTile<Rows, Cols, KTile, WarpRows, WarpCols, Loaders, Paired>,
            Rows, Cols, KTile, WarpRows * WarpCols * 32 + Loaders,
            int((Loaders ? 2 : 1) * (Rows + Cols) * KTile * sizeof(half)), Paired};
}

struct DeviceSchedule {
    int device = -1;
    int numSM = 0;
    double dramBytesPerSec = 0;
    double macPerSec = 0;
};

const DeviceSchedule& currentDeviceSchedule() {
    static thread_local DeviceSchedule schedule;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        schedule = {};
    } else if (device != schedule.device) {
        schedule = {};
        int memoryClockKHz = 0, busBits = 0, coreClockKHz = 0;
        if (cudaDeviceGetAttribute(&schedule.numSM, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&memoryClockKHz, cudaDevAttrMemoryClockRate, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&coreClockKHz, cudaDevAttrClockRate, device) == cudaSuccess) {
            schedule.device = device;
            schedule.dramBytesPerSec = 2.0 * memoryClockKHz * 1e3 * (busBits / 8.0);
            // Scheduling estimate for the FP16-input, FP32-accumulate MMA kernel.
            constexpr double macPerSmClock = 256.0;
            schedule.macPerSec = double(schedule.numSM) * coreClockKHz * 1e3 * macPerSmClock;
        }
    }
    return schedule;
}

FullTile selectFullTile(int sm, int rows, int columns, int depth, int sms) {
    if (sm < 86 || rows % 16 || rows > 512 || columns % 8 || depth % 64) return {};
    const bool smallM = rows <= 32, midM = rows > 32 && rows <= 128;
    FullTile t{};
    if (columns <= 64) {
        // Narrow outputs: one column tile with a deep K pipeline once M is large.
        if (rows > 128) t = fullTile<32, 16, 256, 2, 1, 512>();
        else t = fullTile<16, 8, 512, 1, 1, 256>();
    } else if (columns <= 1024) {
        if (smallM) t = fullTile<32, 16, 256, 2, 1, 512>();
        else if (midM) t = fullTile<32, 32, 128, 1, 2, 256, true>();
        else if (rows % 128 == 0) t = fullTile<128, 64, 64, 4, 2, 512, true>();
        else t = fullTile<64, 64, 64, 2, 2, 256, true>();
    } else if (smallM) {
        t = fullTile<32, 32, 128, 1, 2, 256, true>();
    } else {
        // columns >= depth is the wide-output class (gate/up/in_proj); the opposite
        // ratio is down/o and keeps a squarer tile at mid M.
        const bool wide = columns >= depth;
        if (midM) {
            t = wide ? fullTile<128, 128, 64, 4, 4, 256, true>()
                     : fullTile<128, 64, 64, 4, 2, 512, true>();
        } else {
            t = fullTile<128, 128, 64, 4, 4, 256, true>();
            // Narrower column tiles can fill a mostly empty final wave.
            if (wide && sms > 0 && rows % t.rows == 0 && columns % t.cols == 0) {
                const int blocks = (rows / t.rows) * (columns / t.cols);
                const int waves = (blocks + sms - 1) / sms;
                if (double(blocks) / double(waves * sms) < 0.80) {
                    t = fullTile<128, 64, 64, 4, 2, 512, true>();
                }
            }
        }
    }
    // The grid is computed by integer division, so a tile that does not divide the
    // problem would silently drop rows/columns/K.
    if (t.kernel == nullptr || rows % t.rows || columns % t.cols || depth % t.ktile) return {};
    return t;
}

} // namespace
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
cudaError_t gemmW4A16NarrowPair(const half* input, const W4A16Projection& first, const W4A16Projection& second,
                                half* firstOutput, half* secondOutput, int rows, int columns, int depth,
                                cudaStream_t stream) {
#if CUDART_VERSION >= 11020
    narrowW4Pair<<<dim3((columns + 31) / 32, (rows + 31) / 32, 2), 128, 0, stream>>>(
        input, first, second, firstOutput, secondOutput, rows, columns, depth);
    return cudaPeekAtLastError();
#else
    return cudaErrorNotSupported;
#endif
}

#if CUDART_VERSION >= 11020
static bool usePairedGateUp(int rows, int columns, int depth) {
    // The weight-major grid reuses a panel across multiple activation tiles.
    return rows > kGateUpRows && columns >= depth && columns / kGateUpCols <= 65535;
}

template <bool Paired>
static bool configureGateUp() {
    auto kernel = w4GateUpTile<kGateUpRows, kGateUpCols, kGateUpKTile, kGateUpWarpRows, Paired ? 1 : kGateUpWarpCols,
                               kGateUpLoaders, Paired>;
    cudaFuncAttributes attr;
    return cudaFuncGetAttributes(&attr, kernel) == cudaSuccess && attr.binaryVersion >= 80 &&
           cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kGateUpSharedBytes) == cudaSuccess;
}
#endif

bool w4a16GateUpSupported(int sm, int rows, int columns, int depth) {
#if CUDART_VERSION >= 11020
    if (rows <= 0 || columns <= 0 || depth <= 0 || rows / kGateUpRows > 65535) return false;
    if (sm < 86 || rows % kGateUpRows || columns % kGateUpCols || depth % kGateUpKTile || depth % 64) return false;
    return usePairedGateUp(rows, columns, depth) ? configureGateUp<true>() : configureGateUp<false>();
#else
    return false;
#endif
}

cudaError_t gemmW4A16GateUp(const half* input, const W4A16GateUp& pair, half* output, int rows, int columns,
                            int depth, cudaStream_t stream) {
#if CUDART_VERSION >= 11020
    if (usePairedGateUp(rows, columns, depth)) {
        w4GateUpTile<kGateUpRows, kGateUpCols, kGateUpKTile, kGateUpWarpRows, 1, kGateUpLoaders, true>
            <<<dim3(rows / kGateUpRows, columns / kGateUpCols), kGateUpWarpRows * 32 + kGateUpLoaders, kGateUpSharedBytes, stream>>>(
                input, pair, output, columns, depth);
    } else {
        w4GateUpTile<kGateUpRows, kGateUpCols, kGateUpKTile, kGateUpWarpRows, kGateUpWarpCols, kGateUpLoaders>
            <<<dim3(columns / kGateUpCols, rows / kGateUpRows), kGateUpThreads, kGateUpSharedBytes, stream>>>(
                input, pair, output, columns, depth);
    }
    return cudaPeekAtLastError();
#else
    return cudaErrorNotSupported;
#endif
}
#endif

#if CUDART_VERSION >= 11020
// Tail-wave hybrid: run whole waves with the single-pass tile and K-split only the
// remainder columns, so the FP32 fixup traffic stays small. The split count minimises
// wave cost plus fixup traffic; both terms come from device properties, not a table.
static cudaError_t launchHybridTail(const DeviceSchedule& dv, CUDASharedWorkspace* workspace, bool& submitted,
                                    const half* a, const uint8_t* w, const half* s, const half* o, const half* b,
                                    half* out, int rows, int columns, int depth, float lo, float hi, cudaStream_t stream) {
    constexpr int R = 128, C = 128, KT = 64, WR = 4, WC = 4, L = 256;
    constexpr int th = WR * WC * 32 + L, smem = 2 * (R + C) * KT * int(sizeof(half));
    if (!workspace || dv.numSM <= 0 || dv.dramBytesPerSec <= 0 || dv.macPerSec <= 0) return cudaSuccess;
    if (rows % R || columns % C || depth % KT || depth % 64) return cudaSuccess;
    const int rowT = rows / R, colT = columns / C, total = rowT * colT;
    const int fullWaves = total / dv.numSM;
    const int fullCols = fullWaves * dv.numSM / rowT;
    const int remCols = colT - fullCols, remWidth = remCols * C, remTiles = remCols * rowT;
    if (fullCols <= 0 || remCols <= 0) return cudaSuccess;
    // Per-wave tile time and per-partial fixup time, both in seconds.
    const double tileSec = double(R) * C * depth * dv.numSM / dv.macPerSec;
    const double partialSec = double(R) * C * 8.0 / dv.dramBytesPerSec;
    const int chunks = depth / KT;
    int split = 0;
    double best = 1e300;
    for (int cand = 1; cand <= chunks; ++cand) {
        if (chunks % cand) continue;
        const int units = remTiles * cand;
        const int waves = (units + dv.numSM - 1) / dv.numSM;
        const double cost = fullWaves + double(waves) / cand + units * partialSec / tileSec;
        if (cost < best) { best = cost; split = cand; }
    }
    if (split < 2) return cudaSuccess;   // no tail to recover, or splitting never pays
    constexpr size_t maxScratchBytes = 16 * 1024 * 1024;
    const size_t tailElements = size_t(rows) * remWidth;
    if (tailElements > maxScratchBytes / sizeof(float) / split) return cudaSuccess;

    CUDASharedWorkspace::Lease scratch(workspace, tailElements * split * sizeof(float), stream);
    if (scratch.status() == cudaErrorMemoryAllocation) return cudaSuccess;
    if (scratch.status() != cudaSuccess) return scratch.status();
    float* ws = static_cast<float*>(scratch.data());
    auto error = cudaFuncSetAttribute(w4FullTile<R, C, KT, WR, WC, L, true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (error != cudaSuccess) return error;
    error = cudaFuncSetAttribute(w4SplitK<R, C, KT, WR, WC, L, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (error != cudaSuccess) return error;
    submitted = true;
    w4FullTile<R, C, KT, WR, WC, L, true><<<dim3(rowT, fullCols), th, smem, stream>>>(
        a, w, s, o, b, out, columns, depth, lo, hi);
    const size_t off = size_t(fullCols) * C;
    w4SplitK<R, C, KT, WR, WC, L, true><<<dim3(rowT, remCols, split), th, smem, stream>>>(
        a, w + off * (depth / 2), s + off * (depth / 64), o + off * (depth / 64),
        ws, remWidth, depth, rows, split);
    const size_t tot = size_t(rows) * remWidth;
    const int rt = 256, blocks = int((tot + rt - 1) / rt);
    w4ReduceRegion<<<blocks, rt, 0, stream>>>(ws, b, out, remWidth, rows, columns, int(off), split, lo, hi);
    error = cudaPeekAtLastError();
    const auto finished = scratch.finish();
    return error == cudaSuccess ? finished : error;
}

#endif

bool w4a16Supported(int computeCapability, int rows, int columns, int depth, int numQg) {
#if CUDART_VERSION >= 11020
    if (computeCapability < 80 || rows <= 4 || columns <= 0 || columns % 8 || depth <= 0 || depth % 64 ||
        numQg != depth / 64)
        return false;
    cudaFuncAttributes attributes;
    cudaError_t status;
    const auto& schedule = currentDeviceSchedule();
    const auto tile = selectFullTile(computeCapability, rows, columns, depth, schedule.numSM);
    if (tile.kernel) {
        status = cudaFuncGetAttributes(&attributes, tile.kernel);
        if (status == cudaSuccess && tile.sharedBytes > 48 * 1024) {
            status = cudaFuncSetAttribute(tile.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, tile.sharedBytes);
        }
    } else if (rows <= 128 || columns <= 2048) {
        status = cudaFuncGetAttributes(&attributes, implicitW4<32, 64, 64>);
    } else {
        status = cudaFuncGetAttributes(&attributes, implicitW4<256, 64, 32>);
    }
    // A library built only for an older GPU has no executable Ampere body.
    return status == cudaSuccess && attributes.binaryVersion >= 80;
#else
    return false;
#endif
}
cudaError_t gemmW4A16(int computeCapability, const void* input, const uint8_t* weights, const void* scales,
                      const void* offsets, const void* bias, void* output, int rows, int columns, int depth,
                      float minValue, float maxValue, CUDASharedWorkspace* workspace, cudaStream_t stream) {
#if CUDART_VERSION >= 11020
    if (!input || !weights || !scales || !offsets || !bias || !output || rows <= 4 || columns <= 0 || columns % 8 ||
        depth <= 0 || depth % 64)
        return cudaErrorInvalidValue;
    const auto a = static_cast<const half*>(input);
    const auto s = static_cast<const half*>(scales);
    const auto o = static_cast<const half*>(offsets);
    const auto b = static_cast<const half*>(bias);
    const auto out = static_cast<half*>(output);
    const auto& schedule = currentDeviceSchedule();
    const auto tile = selectFullTile(computeCapability, rows, columns, depth, schedule.numSM);
    if (tile.kernel && ((reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(out)) & 3) == 0) {
        bool submitted = false;
        const auto status = launchHybridTail(schedule, workspace, submitted, a, weights, s, o, b, out, rows,
                                             columns, depth, minValue, maxValue, stream);
        if (submitted || status != cudaSuccess) return status;
        // Schedule adjacent row tiles together for kernels that reuse a weight panel across CTAs.
        const int mTiles = rows / tile.rows, nTiles = (columns + tile.cols - 1) / tile.cols;
        const dim3 grid = tile.weightMajor ? dim3(mTiles, nTiles) : dim3(nTiles, mTiles);
        tile.kernel<<<grid, tile.threads, tile.sharedBytes, stream>>>(
            a, weights, s, o, b, out, columns, depth, minValue, maxValue);
    } else if (rows <= 128 || columns <= 2048) {
        launch<32, 64, 64>(a, weights, s, o, b, out, rows, columns, depth, minValue, maxValue, stream);
    } else {
        launch<256, 64, 32>(a, weights, s, o, b, out, rows, columns, depth, minValue, maxValue, stream);
    }
    return cudaPeekAtLastError();
#else
    return cudaErrorNotSupported;
#endif
}
} // namespace CUDA
} // namespace MNN
