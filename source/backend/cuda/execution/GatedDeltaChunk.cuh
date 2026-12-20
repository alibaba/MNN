#ifndef MNN_CUDA_GATED_DELTA_CHUNK_CUH
#define MNN_CUDA_GATED_DELTA_CHUNK_CUH

// Chunked Gated Delta Net prefill, ported from flash-linear-attention (MIT).
// Normalized Q/K are packed once per key head. Each value shard advances its own
// FP32 state across chunks, using FP16 matrix operands and FP32 accumulators.

#include <cuda_fp16.h>
#include <mma.h>
#include <type_traits>

namespace gdnchunk {

constexpr int BT = 64;                 // chunk length
constexpr int BC = 16;                 // sub-chunk for the blocked triangular inverse
constexpr int DK = 128;
constexpr int DV = 128;
constexpr float RCP_LN2 = 1.4426950408889634f;

// WMMA (and the nvcuda namespace itself) is unavailable below sm_80; the kernels keep
// their signatures so host launches still compile, and eligible() keeps hosts off them.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using namespace nvcuda;

// C[M,N] = A*B, fp16 operands, fp32 accumulation. TC=float stores directly; TC=__half
// routes through a per-warp shared tile because WMMA cannot narrow in-register.
template <int M, int N, int K, bool ADD, int MODE, typename TC, int NWP>
__device__ __forceinline__ void gemmH(const __half* A, const __half* B, TC* C,
                                      int lda, int ldb, int ldc, int tid, float os, float* stage) {
    constexpr int TM = M / 16, TN = N / 16;
    constexpr int G = TM, WPG = NWP / G, CPW = (TN + WPG - 1) / WPG;
    const int warp = tid / 32, lane = tid % 32, mi = warp % G, jw = warp / G;
    if (jw >= WPG) return;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) wmma::fill_fragment(acc[c], 0.0f);
#pragma unroll 4
    for (int k = 0; k < K; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> far;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fac;
        if (MODE == 2) wmma::load_matrix_sync(fac, A + (size_t)k * lda + mi * 16, lda);
        else wmma::load_matrix_sync(far, A + (size_t)(mi * 16) * lda + k, lda);
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            const int ni = jw * CPW + c;
            if (ni >= TN) continue;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fbr;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbc;
            if (MODE == 1) {
                wmma::load_matrix_sync(fbc, B + (size_t)(ni * 16) * ldb + k, ldb);
                if (MODE == 2) wmma::mma_sync(acc[c], fac, fbc, acc[c]);
                else wmma::mma_sync(acc[c], far, fbc, acc[c]);
            } else {
                wmma::load_matrix_sync(fbr, B + (size_t)k * ldb + ni * 16, ldb);
                if (MODE == 2) wmma::mma_sync(acc[c], fac, fbr, acc[c]);
                else wmma::mma_sync(acc[c], far, fbr, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
        const int ni = jw * CPW + c;
        if (ni >= TN) continue;
        TC* dst = C + (size_t)(mi * 16) * ldc + ni * 16;
        if constexpr (std::is_same<TC, float>::value) {
            if (ADD) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> old;
                wmma::load_matrix_sync(old, dst, ldc, wmma::mem_row_major);
#pragma unroll
                for (int i = 0; i < acc[c].num_elements; ++i) acc[c].x[i] += old.x[i] * os;
            }
            wmma::store_matrix_sync(dst, acc[c], ldc, wmma::mem_row_major);
        } else {
            float* st = stage + warp * 256;
            wmma::store_matrix_sync(st, acc[c], 16, wmma::mem_row_major);
            __syncwarp();
            for (int s = lane; s < 256; s += 32) {
                const int r = s / 16, cc = s % 16;
                float v = st[s];
                if (ADD) v += __half2float(dst[r * ldc + cc]) * os;
                dst[r * ldc + cc] = __float2half(v);
            }
            __syncwarp();
        }
    }
}

// One warp: C[16,16] fp32 = A[16,K] * B[16,K]^T.
__device__ __forceinline__ void blkAtH(const __half* A, const __half* B, float* C, int K,
                                       int lda, int ldb, int ldc) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, A + k, lda);
        wmma::load_matrix_sync(fb, B + k, ldb);
        wmma::mma_sync(acc, fa, fb, acc);
    }
    wmma::store_matrix_sync(C, acc, ldc, wmma::mem_row_major);
}
// One warp: C[16,16] = A[16,K] * B[K,16], TF32 on fp32 operands (FLA solve_tril precision).
template <bool NEG = false>
__device__ __forceinline__ void blkNN(const float* A, const float* B, float* C, int K,
                                      int lda, int ldb, int ldc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = 0; k < K; k += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fb;
        wmma::load_matrix_sync(fa, A + k, lda);
        wmma::load_matrix_sync(fb, B + (size_t)k * ldb, ldb);
#pragma unroll
        for (int i = 0; i < fa.num_elements; ++i) fa.x[i] = wmma::__float_to_tf32(fa.x[i]);
#pragma unroll
        for (int i = 0; i < fb.num_elements; ++i) fb.x[i] = wmma::__float_to_tf32(fb.x[i]);
        wmma::mma_sync(acc, fa, fb, acc);
    }
    if (NEG) {
#pragma unroll
        for (int i = 0; i < acc.num_elements; ++i) acc.x[i] = -acc.x[i];
    }
    wmma::store_matrix_sync(C, acc, ldc, wmma::mem_row_major);
#endif
}
__device__ __forceinline__ void blkMerge(const float* X, const float* Y, float* C, int ldx, int ldy, int ldc) {
    blkNN<true>(X, Y, C, BC, ldx, ldy, ldc);
}

#endif

// ------------------------------------------------------------------ prep
// grid = Hv*NT. The WY representation and the gate prefix sums depend on the value head.
template <int NWP>
__global__ __launch_bounds__(NWP * 32)
void prep(const float* __restrict__ prepared, const float* __restrict__ decayBeta,
          const float* __restrict__ gateLog,
          __half* __restrict__ W, __half* __restrict__ U, float* __restrict__ Gout,
          const __half* __restrict__ Kn, const __half* __restrict__ Qn, __half* __restrict__ Pout,
          int L, int Hv, int gqa, int D, int keyDim, int NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int idx = blockIdx.x, h = idx / NT, c = idx % NT;
    const int kh = h / gqa, t0 = c * BT, nt = min(BT, L - t0), tid = threadIdx.x;
    const size_t qkOffset = (size_t(kh) * NT + c) * BT * DK;
    const int warp = tid / 32, lane = tid % 32;
    extern __shared__ float sm[];
    __half* kk = (__half*)sm;
    __half* vv = kk + BT * DK;
    __half* T16 = vv + BT * DV;
    float* blk = (float*)(T16 + BT * BT);
    float* tmp = blk + 10 * BC * BC;
    float* T32 = tmp + 4 * BC * BC;
    float* stage = T32 + BT * BT;
    float* G = stage + NWP * 256;
    float* bb = G + BT;
    auto B = [&](int i) { return blk + i * BC * BC; };
    // Rows past nt stay zero so a straddling 16x16 block can still be computed and masked.
    for (int s = tid; s < BT * DK; s += blockDim.x) {
        kk[s] = Kn[qkOffset + s];
    }
    for (int s = tid; s < BT * DV; s += blockDim.x) {
        const int r = s / DV, j = s % DV;
        vv[s] = __float2half((r < nt) ? prepared[size_t(t0 + r) * D + 2 * keyDim + h * DV + j] : 0.f);
    }
    for (int s = tid; s < BT; s += blockDim.x) {
        const size_t p = 2 * (size_t(t0 + s) * Hv + h);
        // gate_fold in half can yield -inf ((half)expf(87) overflows, times -exp(A_log)).
        // The warp scan tolerates it because expf(-inf)=0; a log-space cumsum would form
        // -inf-(-inf)=NaN. Floor each step so any span crossing it underflows exp2 to 0,
        // which is exactly the product's semantics; spans not crossing it are unaffected.
        G[s] = (s < nt) ? fmaxf(gateLog[size_t(t0 + s) * Hv + h] * RCP_LN2, -1000.f) : 0.f;
        bb[s] = (s < nt) ? decayBeta[p + 1] : 0.f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.f;
        for (int r = 0; r < BT; ++r) { acc += G[r]; G[r] = acc; }
    }
    __syncthreads();
    const size_t base = ((size_t(h) * NT + c) * BT);
    // 10 lower-triangular 16x16 blocks of k k^T, one warp per block.
    const int pi[10] = {0,1,2,3,1,2,2,3,3,3}, pj[10] = {0,1,2,3,0,0,1,0,1,2};
    for (int b = warp; b < 10; b += NWP) {
        const int i = pi[b], j = pj[b];
        if (i * BC < nt) blkAtH(kk + i * BC * DK, kk + j * BC * DK, B(b), DK, DK, DK, BC);
        else for (int s = lane; s < BC * BC; s += 32) B(b)[s] = 0.f;
    }
    __syncthreads();
    for (int b = warp; b < 10; b += NWP) {
        const int i = pi[b], j = pj[b];
        float* p = B(b);
        for (int s = lane; s < BC * BC; s += 32) {
            const int r = s / BC, cc = s % BC;
            const int gr = i * BC + r, gc = j * BC + cc;
            bool ok = (gr < nt) && (gc < nt) && (i != j || r > cc);
            p[s] = ok ? p[s] * bb[gr] * exp2f(G[gr] - G[gc]) : 0.f;
        }
    }
    __syncthreads();
    // Diagonal blocks: Ai = -A, forward substitution with a zero diagonal, then +I.
    for (int d = warp; d < 4; d += NWP) {
        float* A = B(d); float* Ai = tmp + d * BC * BC;
        for (int s = lane; s < BC * BC; s += 32) Ai[s] = -A[s];
        __syncwarp();
        for (int i = 2; i < BC; ++i) {
            float aj = (lane < i) ? -A[i * BC + lane] : 0.f;
            float acc = 0.f;
            for (int l = 0; l < i; ++l) acc += __shfl_sync(0xffffffff, aj, l) * Ai[l * BC + lane];
            aj += acc;
            if (lane < BC) Ai[i * BC + lane] = aj;
            __syncwarp();
        }
        for (int s = lane; s < BC * BC; s += 32) Ai[s] += (s / BC == s % BC) ? 1.f : 0.f;
        __syncwarp();
        for (int s = lane; s < BC * BC; s += 32) A[s] = Ai[s];
    }
    __syncthreads();
    for (int s = tid; s < BT * BT; s += blockDim.x) T32[s] = 0.f;
    __syncthreads();
    auto AO = [&](int i) { return blk + (4 + i) * BC * BC; };
    auto TO = [&](int i, int j) { return T32 + i * BC * BT + j * BC; };
    for (int t = warp; t < 3; t += NWP) {
        float* o = tmp + t * BC * BC;
        if (t == 0) { blkNN(B(1), AO(0), o, BC, BC, BC, BC); blkMerge(o, B(0), TO(1,0), BC, BC, BT); }
        if (t == 1) { blkNN(B(2), AO(2), o, BC, BC, BC, BC); blkMerge(o, B(1), TO(2,1), BC, BC, BT); }
        if (t == 2) { blkNN(B(3), AO(5), o, BC, BC, BC, BC); blkMerge(o, B(2), TO(3,2), BC, BC, BT); }
    }
    __syncthreads();
    for (int t = warp; t < 2; t += NWP) {
        float* o = tmp + (2 * t) * BC * BC;
        float* o2 = tmp + (2 * t + 1) * BC * BC;
        if (t == 0) {
            blkNN(AO(1), B(0), o, BC, BC, BC, BC);
            blkNN(AO(2), TO(1,0), o2, BC, BC, BT, BC);
            for (int s = lane; s < BC*BC; s += 32) o[s] += o2[s];
            __syncwarp();
            blkMerge(B(2), o, TO(2,0), BC, BC, BT);
        } else {
            blkNN(AO(4), B(1), o, BC, BC, BC, BC);
            blkNN(AO(5), TO(2,1), o2, BC, BC, BT, BC);
            for (int s = lane; s < BC*BC; s += 32) o[s] += o2[s];
            __syncwarp();
            blkMerge(B(3), o, TO(3,1), BC, BC, BT);
        }
    }
    __syncthreads();
    if (warp == 0) {
        float* o = tmp; float* o2 = tmp + BC * BC;
        blkNN(AO(3), B(0), o, BC, BC, BC, BC);
        blkNN(AO(4), TO(1,0), o2, BC, BC, BT, BC);
        for (int s = lane; s < BC*BC; s += 32) o[s] += o2[s];
        __syncwarp();
        blkNN(AO(5), TO(2,0), o2, BC, BC, BT, BC);
        for (int s = lane; s < BC*BC; s += 32) o[s] += o2[s];
        __syncwarp();
        blkMerge(B(3), o, TO(3,0), BC, BC, BT);
    }
    __syncthreads();
    for (int d = warp; d < 4; d += NWP)
        for (int s = lane; s < BC * BC; s += 32)
            T32[(d * BC + s / BC) * BT + d * BC + s % BC] = B(d)[s];
    __syncthreads();
    for (int s = tid; s < BT * BT; s += blockDim.x) T16[s] = __float2half(T32[s]);
    __syncthreads();   // the P GEMM below reuses T32 as scratch
    // P = tril(q k^T exp2(G_r-G_c)), staged in the now-free T32 before narrowing to fp16.
    gemmH<BT, BT, DK, false, 1, float, NWP>(Qn + qkOffset, kk, T32, DK, DK, BT, tid, 1.f, stage);
    __syncthreads();
    for (int s = tid; s < BT * BT; s += blockDim.x) {
        const int i = s / BT, j = s % BT;
        float v = (j <= i && i < nt && j < nt) ? T32[s] * exp2f(G[i] - G[j]) : 0.f;
        Pout[base * BT + s] = __float2half(v);
    }
    for (int s = tid; s < nt * DK; s += blockDim.x)
        kk[s] = __float2half(__half2float(kk[s]) * bb[s / DK] * exp2f(G[s / DK]));
    for (int s = tid; s < nt * DV; s += blockDim.x)
        vv[s] = __float2half(__half2float(vv[s]) * bb[s / DV]);
    __syncthreads();
    gemmH<BT, DK, BT, false, 0, __half, NWP>(T16, kk, W + base * DK, BT, DK, DK, tid, 1.f, stage);
    gemmH<BT, DV, BT, false, 0, __half, NWP>(T16, vv, U + base * DV, BT, DV, DV, tid, 1.f, stage);
    if (tid < BT) Gout[base + tid] = (tid < nt) ? G[tid] : 0.f;
#endif
}

// ------------------------------------------------------------------ scan
// grid = Hv*(DV/VS). Sequential over chunks; h stays fp32, only the GEMM operands narrow.
template <int VS, int NWP, typename T = __half, bool Fuse = false>
__global__ __launch_bounds__(NWP * 32)
void scan(const __half* __restrict__ W, const __half* __restrict__ U, const __half* __restrict__ Kn,
          const float* __restrict__ Gout, float* __restrict__ state, __half* __restrict__ Hstore,
          __half* __restrict__ Vnew, int L, int Hv, int NT, int gqa,
          const __half* __restrict__ Qn = nullptr, const __half* __restrict__ P = nullptr,
          T* __restrict__ out = nullptr, bool outputC4 = false) {
    constexpr int NV = DV / VS;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int idx = blockIdx.x, h = idx / NV, vt = idx % NV, tid = threadIdx.x;
    const int j0 = vt * VS;
    extern __shared__ float sm[];
    float* hS = sm;
    float* vn = hS + DK * VS;
    __half* h16 = reinterpret_cast<__half*>(vn + BT * VS);
    __half* v16 = h16 + DK * VS;
    __half* rawValue = v16 + BT * VS;
    float* st = state + size_t(h) * DK * DV + j0;
    for (int s = tid; s < DK * VS; s += blockDim.x) hS[s] = st[(s / VS) * DV + s % VS];
    __syncthreads();
    for (int c = 0; c < NT; ++c) {
        const int t0 = c * BT, nt = min(BT, L - t0);
        const size_t base = ((size_t(h) * NT + c) * BT);
        const size_t qkOffset = (size_t(h / gqa) * NT + c) * BT * DK;
        for (int s = tid; s < DK * VS; s += blockDim.x) {
            h16[s] = __float2half(hS[s]);
            if constexpr (!Fuse) {
                Hstore[((size_t(h) * NT + c) * NV + vt) * DK * VS + s] = h16[s];
            }
        }
        __syncthreads();
        const float glast = Gout[base + nt - 1];
        gemmH<BT, VS, DK, false, 0, float, NWP>(W + base * DK, h16, vn, DK, VS, VS, tid, 1.f, nullptr);
        __syncthreads();
        // v_new = u - w*h is what output consumes; exp2(g_last-g) belongs only to the h update.
        for (int s = tid; s < BT * VS; s += blockDim.x) {
            const int r = s / VS, j = s % VS;
            float v = 0.f;
            if (r < nt) {
                v = __half2float(U[(base + r) * DV + j0 + j]) - vn[r * VS + j];
                if constexpr (Fuse) {
                    rawValue[s] = __float2half(v);
                } else {
                    Vnew[((base + r) * NV + vt) * VS + j] = __float2half(v);
                }
                v *= exp2f(glast - Gout[base + r]);
            }
            v16[r * VS + j] = __float2half(v);
        }
        __syncthreads();
        gemmH<DK, VS, BT, true, 2, float, NWP>(Kn + qkOffset, v16, hS, DK, VS, VS, tid, exp2f(glast), nullptr);
        __syncthreads();
        if constexpr (Fuse) {
            // Output uses the FP16 state from before the update and the value before decay.
            gemmH<BT, VS, DK, false, 0, float, NWP>(Qn + qkOffset, h16, vn, DK, VS, VS, tid, 1.f, nullptr);
            __syncthreads();
            for (int s = tid; s < BT * VS; s += blockDim.x) vn[s] *= exp2f(Gout[base + s / VS]);
            __syncthreads();
            gemmH<BT, VS, BT, true, 0, float, NWP>(P + base * BT, rawValue, vn, BT, VS, VS, tid, 1.f, nullptr);
            __syncthreads();
            for (int s = tid; s < BT * VS; s += blockDim.x) {
                write_token_channel(out, (t0 + s / VS) * Hv + h, j0 + s % VS, DV, outputC4, vn[s]);
            }
            __syncthreads();
        }
    }
    for (int s = tid; s < DK * VS; s += blockDim.x) st[(s / VS) * DV + s % VS] = hS[s];
#endif
}

// ------------------------------------------------------------------ output
// grid = Hv*NT*(DV/VS). Fully parallel across chunks.
template <int VS, int NWP, typename T>
__global__ __launch_bounds__(NWP * 32)
void output(const __half* __restrict__ Qn, const float* __restrict__ Gout, const __half* __restrict__ Pout,
            const __half* __restrict__ Hstore, const __half* __restrict__ Vnew, T* __restrict__ out,
            int L, int Hv, int NT, int dv, int gqa, bool outputC4) {
    constexpr int NV = DV / VS;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int idx = blockIdx.x, vt = idx % NV, rest = idx / NV;
    const int c = rest % NT, h = rest / NT;
    const int t0 = c * BT, nt = min(BT, L - t0), tid = threadIdx.x, j0 = vt * VS;
    extern __shared__ float sm[];
    float* o = sm;
    float* stage = o + BT * VS;
    __half* qq = (__half*)(stage + NWP * 256);
    __half* hh = qq + BT * DK;
    const size_t base = ((size_t(h) * NT + c) * BT);
    const __half* hs = Hstore + ((size_t(h) * NT + c) * NV + vt) * DK * VS;
    const size_t qkOffset = (size_t(h / gqa) * NT + c) * BT * DK;
    for (int s = tid; s < nt * DK; s += blockDim.x) qq[s] = Qn[qkOffset + s];
    for (int s = tid; s < DK * VS; s += blockDim.x) hh[s] = hs[s];
    __syncthreads();
    gemmH<BT, VS, DK, false, 0, float, NWP>(qq, hh, o, DK, VS, VS, tid, 1.f, stage);
    __syncthreads();
    for (int s = tid; s < BT * VS; s += blockDim.x) {
        const int r = s / VS;
        o[s] = (r < nt) ? o[s] * exp2f(Gout[base + r]) : 0.f;
    }
    __syncthreads();
    __half* vn = hh;
    for (int s = tid; s < nt * VS; s += blockDim.x)
        vn[s] = Vnew[((base + s / VS) * NV + vt) * VS + s % VS];
    __syncthreads();
    gemmH<BT, VS, BT, true, 0, float, NWP>(Pout + base * BT, vn, o, BT, VS, VS, tid, 1.f, stage);
    __syncthreads();
    for (int s = tid; s < nt * VS; s += blockDim.x) {
        const int r = s / VS, j = s % VS;
        write_token_channel(out, (t0 + r) * Hv + h, j0 + j, dv, outputC4, o[s]);
    }
#endif
}


// ------------------------------------------------------------------ host
constexpr int kPrepWarps = 16;
constexpr int kScanWarps = 8;
constexpr int kOutWarps = 16;
constexpr int kVS = 32;
constexpr int kNV = DV / kVS;

inline size_t gateLogBytes(int L, int Hv) { return (size_t(L) * Hv * 4 + 255) & ~size_t(255); }
inline float* gateLogOf(void* ws) { return (float*)ws; }

__host__ __device__ inline int paddedLength(int L) { return ((L + BT - 1) / BT) * BT; }
inline __half* packedKeysOf(void* ws, int L, int Hv) {
    return reinterpret_cast<__half*>(static_cast<char*>(ws) + gateLogBytes(L, Hv));
}

// Full chunks need no output mask. Small head counts benefit from parallel output across chunks.
inline bool fuseOutput(int L, int Hv) { return L % BT == 0 && Hv >= 32; }
inline size_t workspaceBytes(int Hk, int Hv, int NT, int L) {
    const size_t cn = size_t(Hv) * NT * BT;
    size_t b = gateLogBytes(L, Hv);
    b += size_t(Hk) * NT * BT * DK * 2 * sizeof(__half);  // K and Q shared by value heads
    b += cn * DK * 2;              // W
    b += cn * DV * 2;              // U
    b += cn * BT * 2;              // P
    b += cn * 4;                   // G
    if (!fuseOutput(L, Hv)) {
        b += size_t(Hv) * NT * DK * DV * 2;  // Hstore
        b += cn * DV * 2;                    // Vnew
    }
    return (b + 255) & ~size_t(255);
}
inline int prepShared() { return (BT*DK + BT*DV + BT*BT)*2 + (14*BC*BC + BT*BT + kPrepWarps*256 + 2*BT)*4; }
inline int scanShared() { return (DK*kVS + BT*kVS)*4 + (DK*kVS + BT*kVS)*2; }
inline int outShared()  { return (BT*kVS + kOutWarps*256)*4 + (BT*DK + DK*kVS)*2; }

// TF32 WMMA needs sm_80; below that the kernels compile to no-ops, so keep hosts off them.
inline bool eligible(int B, int L, int dk, int dv, int sm) {
    return sm >= 80 && B == 1 && L > 16 && dk == DK && dv == DV;
}

template <typename T>
static void launch(const float* prepared, const float* decayBeta, float* state, T* out,
                   void* workspace, int L, int Hk, int Hv, int dv, int D, bool outputC4,
                   cudaStream_t stream) {
    // Set per launch, not once: the attribute is per-device, matching AttentionPrefill.cu.
    cudaFuncSetAttribute(prep<kPrepWarps>, cudaFuncAttributeMaxDynamicSharedMemorySize, prepShared());
    const int NT = (L + BT - 1) / BT;
    const size_t cn = size_t(Hv) * NT * BT;
    const size_t qkElements = size_t(Hk) * NT * BT * DK;
    __half* Kn = packedKeysOf(workspace, L, Hv);
    __half* Qn = Kn + qkElements;
    char* ws = reinterpret_cast<char*>(Qn + qkElements);
    __half* W = (__half*)ws;      ws += cn * DK * 2;
    __half* U = (__half*)ws;      ws += cn * DV * 2;
    __half* P = (__half*)ws;      ws += cn * BT * 2;
    float* G = (float*)ws;        ws += cn * 4;
    const int keyDim = Hk * DK, gqa = (Hv > Hk) ? (Hv / Hk) : 1;
    prep<kPrepWarps><<<Hv*NT, kPrepWarps*32, prepShared(), stream>>>(
        prepared, decayBeta, gateLogOf(workspace), W, U, G, Kn, Qn, P, L, Hv, gqa, D, keyDim, NT);
    if (fuseOutput(L, Hv)) {
        const int bytes = scanShared() + BT * kVS * sizeof(__half);
        cudaFuncSetAttribute(scan<kVS, kScanWarps, T, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        scan<kVS, kScanWarps, T, true><<<Hv*kNV, kScanWarps*32, bytes, stream>>>(
            W, U, Kn, G, state, nullptr, nullptr, L, Hv, NT, gqa, Qn, P, out, outputC4);
        return;
    }
    cudaFuncSetAttribute(scan<kVS, kScanWarps>, cudaFuncAttributeMaxDynamicSharedMemorySize, scanShared());
    cudaFuncSetAttribute(output<kVS, kOutWarps, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, outShared());
    __half* Hs = (__half*)ws;     ws += size_t(Hv) * NT * DK * DV * 2;
    __half* Vn = (__half*)ws;
    scan<kVS, kScanWarps><<<Hv*kNV, kScanWarps*32, scanShared(), stream>>>(
        W, U, Kn, G, state, Hs, Vn, L, Hv, NT, gqa);
    output<kVS, kOutWarps, T><<<Hv*NT*kNV, kOutWarps*32, outShared(), stream>>>(
        Qn, G, P, Hs, Vn, out, L, Hv, NT, dv, gqa, outputC4);
}
} // namespace gdnchunk

#endif
