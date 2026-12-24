#include "LinearAttentionExecution.hpp"
#include "core/TensorUtils.hpp"
#include "core/AttentionCommon.hpp"
#include "MNNCUDADefine.hpp"
#include <cuda_fp16.h>
#include <float.h>
#include <cstdlib>
#include <limits>
#include "backend/cuda/core/runtime/CUDASharedWorkspace.hpp"

namespace MNN {
namespace CUDA {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

template<typename T = void>
static inline T* getDevPtr(const Tensor* t) {
    if (!t || t->deviceId() == 0) return nullptr;
    return reinterpret_cast<T*>(t->deviceId());
}

static inline bool isC4Tensor(const Tensor* tensor) {
    return TensorUtils::getDescribe(tensor)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
}

static inline void linearAttentionDims(const Tensor* qkv, int& batch, int& convDim, int& seqLen) {
    if (isC4Tensor(qkv)) {
        batch = 1;
        seqLen = qkv->length(0);
        convDim = qkv->length(1);
        return;
    }
    batch = qkv->length(0);
    convDim = qkv->length(1);
    seqLen = qkv->length(2);
}

template <typename T>
__device__ __forceinline__ float read_qkv(const T* input, int b, int d, int l, int D, int L, bool inputC4) {
    const int packedD = ((D + PACK_NUMBER - 1) / PACK_NUMBER) * PACK_NUMBER;
    const int offset = inputC4 ? (b * L + l) * packedD + d : (b * D + d) * L + l;
    return (float)input[offset];
}

template <typename T>
__device__ __forceinline__ float read_token_channel(const T* input, int b, int l, int c, int L, int C,
                                                    bool inputC4) {
    const int packedC = ((C + PACK_NUMBER - 1) / PACK_NUMBER) * PACK_NUMBER;
    const int offset = inputC4 ? (b * L + l) * packedC + c : (b * L + l) * C + c;
    return (float)input[offset];
}

template <typename T>
__device__ __forceinline__ void write_token_channel(T* output, int token, int c, int C, bool outputC4, float value) {
    const int packedC = ((C + PACK_NUMBER - 1) / PACK_NUMBER) * PACK_NUMBER;
    const int offset = outputC4 ? token * packedC + c : token * C + c;
    output[offset] = (T)value;
}

// gate/beta chain fold (gate_fold): replicates the unfused elementwise chain
// op-for-op — Binary ops compute in T (half on fp16 builds), Unary ops in fp32
// with the MNNEXP +-87 clamp — with a T store-rounding after every op, so the
// folded value matches the separate-op chain output (mirrors
// MetalLinearAttentionShader.hpp linear_attn_gate_fold). gateFoldConst holds
// the per-head -exp(A_log) at [0..63] and dt_bias at [64..127].
template <typename T>
__device__ __forceinline__ float linear_attn_gate_fold(float a, int h, const float* __restrict__ gateFoldConst) {
    T x = (T)((float)(T)a + (float)(T)gateFoldConst[64 + h]);        // ADD dt_bias  (Binary, T)
    x = (T)expf(fminf(fmaxf((float)x, -87.0f), 87.0f));              // EXP          (Unary, fp32)
    x = (T)((float)x + (float)(T)1.0f);                              // ADD +1       (Binary, T)
    x = (T)logf((float)x);                                           // LOG          (Unary, fp32)
    x = (T)((float)(T)gateFoldConst[h] * (float)x);                  // MUL -exp(A_log)
    return (float)x;
}
template <typename T>
__device__ __forceinline__ float linear_attn_beta_fold(float b) {
    return (float)(T)(1.0f / (1.0f + expf(fminf(fmaxf(-b, -87.0f), 87.0f))));
}

#include "GatedDeltaChunk.cuh"
#include "GatedDeltaWarp.cuh"

// Chunked GDN prefill is the default for the shapes it covers; MNN_CUDA_GDN_CHUNK=0 falls back.
static bool gdnChunkEnabled() {
    static const bool on = []() { const char* e = getenv("MNN_CUDA_GDN_CHUNK"); return !(e && e[0] == '0'); }();
    return on;
}

// The conv kernels stage at most this many tokens, plus the K-1 tokens before them, in shared memory per pass, so a
// long prefill stays under the 48 KiB of dynamic shared memory a block gets without an opt-in.
#define CONV_TILE_L 1024

// ============================================================================
// Kernel 1: Depthwise Conv1D + SiLU (fused)
// ============================================================================
template <typename T>
__global__ void conv1d_silu_kernel(const T* __restrict__ qkvInput,   // [B, D, L]
                                   const T* __restrict__ convWeight, // [D, 1, K]
                                   float* __restrict__ convState,    // [B, D, convStateSize]
                                   float* __restrict__ convOutFp32,  // [B, D, L]
                                   int B, int D, int L, int K_conv, int convStateSize, bool inputC4) {
    int channelIdx = blockIdx.x;
    if (channelIdx >= B * D) return;

    int d = channelIdx % D;
    int b = channelIdx / D;
    const T* weight = convWeight + d * K_conv;
    float* outFp32 = convOutFp32 + channelIdx * L;
    float* state = convState != nullptr ? convState + channelIdx * convStateSize : nullptr;

    extern __shared__ float smem[];
    float* wShared = smem;
    float* padded = smem + K_conv;

    for (int i = threadIdx.x; i < K_conv; i += blockDim.x)
        wShared[i] = (float)weight[i];

    int n = 0;
    for (int l0 = 0; l0 < L; l0 += n) {
        n = min(L - l0, CONV_TILE_L);
        // padded[0, convStateSize) holds the tokens before l0; before token 0 they come from the carried state.
        for (int i = threadIdx.x; i < convStateSize; i += blockDim.x) {
            const int l = l0 - convStateSize + i;
            if (l >= 0)
                padded[i] = read_qkv(qkvInput, b, d, l, D, L, inputC4);
            else if (state != nullptr)
                padded[i] = state[convStateSize + l];
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            padded[convStateSize + i] = read_qkv(qkvInput, b, d, l0 + i, D, L, inputC4);
        __syncthreads();

        for (int l = threadIdx.x; l < n; l += blockDim.x) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < K_conv; ++k)
                sum += padded[l + k] * wShared[k];
            float sigmoid_val = 1.0f / (1.0f + expf(-sum));
            outFp32[l0 + l] = sum * sigmoid_val;
        }
        __syncthreads();
    }

    // The last tile ends at token L - 1, so its last convStateSize entries are the new state.
    if (state != nullptr && L > 0) {
        for (int i = threadIdx.x; i < convStateSize; i += blockDim.x)
            state[i] = padded[n + i];
    }
}

template <typename T>
__global__ void short_conv_kernel(const T* __restrict__ qkvInput, const T* __restrict__ convWeight,
                                  float* __restrict__ convState, float* __restrict__ convOut, int B, int D, int L,
                                  int H, int K, int convStateSize, bool inputC4) {
    const int channelIdx = blockIdx.x;
    if (channelIdx >= B * H)
        return;
    const int b = channelIdx / H;
    const int h = channelIdx % H;
    float* state = convState + channelIdx * convStateSize;
    extern __shared__ float padded[];

    int n = 0;
    for (int l0 = 0; l0 < L; l0 += n) {
        n = min(L - l0, CONV_TILE_L);
        // padded[0, convStateSize) holds the tokens before l0; before token 0 they come from the carried state.
        for (int i = threadIdx.x; i < convStateSize; i += blockDim.x) {
            const int l = l0 - convStateSize + i;
            padded[i] =
                l < 0 ? state[convStateSize + l]
                      : read_qkv(qkvInput, b, h, l, D, L, inputC4) * read_qkv(qkvInput, b, 2 * H + h, l, D, L, inputC4);
        }
        for (int l = threadIdx.x; l < n; l += blockDim.x) {
            const float bValue = read_qkv(qkvInput, b, h, l0 + l, D, L, inputC4);
            const float xValue = read_qkv(qkvInput, b, 2 * H + h, l0 + l, D, L, inputC4);
            padded[convStateSize + l] = bValue * xValue;
        }
        __syncthreads();

        for (int l = threadIdx.x; l < n; l += blockDim.x) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += padded[l + k] * (float)convWeight[h * K + k];
            }
            convOut[channelIdx * L + l0 + l] = sum;
        }
        __syncthreads();
    }

    // The last tile ends at token L - 1, so its last convStateSize entries are the new state.
    if (L > 0) {
        for (int i = threadIdx.x; i < convStateSize; i += blockDim.x) {
            state[i] = padded[n + i];
        }
    }
}

template <typename T>
__global__ void short_conv_output_kernel(const T* __restrict__ qkvInput, const float* __restrict__ convOut,
                                         T* __restrict__ output, int B, int D, int L, int H, bool inputC4,
                                         bool outputC4) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * L * H;
    if (index >= total)
        return;
    const int h = index % H;
    const int token = index / H;
    const int l = token % L;
    const int b = token / L;
    const float cValue = read_qkv(qkvInput, b, H + h, l, D, L, inputC4);
    write_token_channel(output, token, h, H, outputC4, cValue * convOut[(b * H + h) * L + l]);
}

// ============================================================================
// Transpose kernel: [B, D, L] -> [B, L, D]
// ============================================================================
#define TILE_DIM 32
#define BLOCK_ROWS 8
__global__ void transpose_BDL_to_BLD(
    const float* __restrict__ input, float* __restrict__ output,
    int B, int D, int L
) {
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];
    int batchIdx = blockIdx.z;
    const float* in = input + batchIdx * D * L;
    float* out = output + batchIdx * L * D;
    int xBase = blockIdx.x * TILE_DIM;
    int yBase = blockIdx.y * TILE_DIM;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        int d = xBase + threadIdx.y + j;
        int l = yBase + threadIdx.x;
        if (d < D && l < L)
            tile[threadIdx.y + j][threadIdx.x] = in[d * L + l];
    }
    __syncthreads();
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        int l = yBase + threadIdx.y + j;
        int d = xBase + threadIdx.x;
        if (l < L && d < D)
            out[l * D + d] = tile[threadIdx.x][threadIdx.y + j];
    }
}

// ============================================================================
// Kernel 2: Gated Delta Rule - Decode (L=1)
// ============================================================================
template<typename T>
__global__ void gated_delta_rule_decode_kernel(
    const float* __restrict__ convOut,
    const T* __restrict__ gateInput,
    const T* __restrict__ betaInput,
    float* __restrict__ recurrentState,
    T* __restrict__ output,
    int B, int H_k, int H_v, int d_k, int d_v,
    int key_dim, int val_dim, int D,
    int gqa_factor, bool useL2Norm, float qScale,
    bool gateC4, bool betaC4, bool outputC4,
    const float* __restrict__ gateFoldConst
) {
    int idx = blockIdx.x;
    if (idx >= B * H_v) return;

    int b = idx / H_v;
    int h = idx % H_v;
    int k_head = h / gqa_factor;

    extern __shared__ float shared[];
    float* q_s = shared;
    float* k_s = q_s + d_k;

    const float* convBase = convOut + b * D;
    for (int i = threadIdx.x; i < d_k; i += blockDim.x) {
        q_s[i] = convBase[k_head * d_k + i];
        k_s[i] = convBase[key_dim + k_head * d_k + i];
    }
    __syncthreads();

    if (useL2Norm) {
        __shared__ float normQ, normK;
        float sumSqQ = 0.0f, sumSqK = 0.0f;
        for (int i = threadIdx.x; i < d_k; i += blockDim.x) {
            sumSqQ += q_s[i] * q_s[i];
            sumSqK += k_s[i] * k_s[i];
        }
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            sumSqQ += __shfl_down_sync(0xffffffff, sumSqQ, offset);
            sumSqK += __shfl_down_sync(0xffffffff, sumSqK, offset);
        }
        __shared__ float warpSumsQ[32], warpSumsK[32];
        int wid = threadIdx.x / warpSize, lid = threadIdx.x % warpSize;
        if (lid == 0) { warpSumsQ[wid] = sumSqQ; warpSumsK[wid] = sumSqK; }
        __syncthreads();
        if (threadIdx.x == 0) {
            int nw = (blockDim.x + warpSize - 1) / warpSize;
            float tQ = 0, tK = 0;
            for (int w = 0; w < nw; w++) { tQ += warpSumsQ[w]; tK += warpSumsK[w]; }
            normQ = 1.0f / sqrtf(tQ + 1e-6f);
            normK = 1.0f / sqrtf(tK + 1e-6f);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < d_k; i += blockDim.x) { q_s[i] *= normQ; k_s[i] *= normK; }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < d_k; i += blockDim.x) q_s[i] *= qScale;
    __syncthreads();

    float gRaw = read_token_channel(gateInput, b, 0, h, 1, H_v, gateC4);
    float bRaw = read_token_channel(betaInput, b, 0, h, 1, H_v, betaC4);
    if (gateFoldConst != nullptr) {
        gRaw = linear_attn_gate_fold<T>(gRaw, h, gateFoldConst);
        bRaw = linear_attn_beta_fold<T>(bRaw);
    }
    float decay = expf(gRaw);
    float beta_t = bRaw;
    float* state = recurrentState + (b * H_v + h) * d_k * d_v;
    // Each lane owns a column, including its update and readback. Adjacent lanes
    // access adjacent values even when the row stride is not float4-aligned.
    for (int j = threadIdx.x; j < d_v; j += blockDim.x) {
        float prediction = 0.0f;
        for (int i = 0; i < d_k; ++i) {
            float& value = state[i * d_v + j];
            value *= decay;
            prediction += value * k_s[i];
        }
        const float delta = beta_t * (convBase[2 * key_dim + h * d_v + j] - prediction);
        float sum = 0.0f;
        for (int i = 0; i < d_k; ++i) {
            float& value = state[i * d_v + j];
            value += k_s[i] * delta;
            sum += value * q_s[i];
        }
        write_token_channel(output, b * H_v + h, j, d_v, outputC4, sum);
    }
}

// ============================================================================
// Kernel 3: Gated Delta Rule - Prefill (L>1) — REGISTER-TILED STATE
//
// 256 threads = 2 * d_v. Each thread holds d_k/2 state elements in registers.
// Thread t: column j = t % d_v, rows = even (t < d_v) or odd (t >= d_v).
// State access is pure register ops — no shared/global memory for state!
// Only k_s, q_s, v_s, delta_s use shared memory (small vectors).
//
// Requires: d_k <= 128 (so d_k/2 <= 64 register floats per thread).
// ============================================================================
#define MAX_HALF_DK 64
// Two threads per value column share the even and odd rows in the 256-thread prefill CTA.
constexpr int kDeltaValueTile = 128;

template<typename T>
__global__ __launch_bounds__(256, 1)
void gated_delta_rule_prefill_kernel(
    const float* __restrict__ convOutTransposed,  // [B, L, D]
    const T* __restrict__ gateInput,              // [B, L, H_v]
    const T* __restrict__ betaInput,              // [B, L, H_v]
    float* __restrict__ recurrentState,           // [B, H_v, d_k, d_v]
    T* __restrict__ output,                       // [B, L, H_v, d_v]
    int B, int L, int H_k, int H_v, int d_k, int d_v,
    int key_dim, int val_dim, int D,
    int gqa_factor, bool useL2Norm, float qScale,
    bool gateC4, bool betaC4, bool outputC4,
    const float* __restrict__ gateFoldConst
) {
    int idx = blockIdx.x;
    if (idx >= B * H_v) return;

    int b = idx / H_v;
    int h = idx % H_v;
    int k_head = h / gqa_factor;

    const int firstCol = blockIdx.y * kDeltaValueTile;
    const int cols = min(d_v - firstCol, kDeltaValueTile);
    const bool stateThread = threadIdx.x < 2 * cols;
    int myJ = stateThread ? threadIdx.x % cols : 0;    // my column in state matrix
    int myPart = stateThread ? threadIdx.x / cols : 0; // 0 = even rows, 1 = odd rows

    // Shared memory: partial[blockDim] + q[dk] + k[dk] + v[dv] + delta[dv]
    extern __shared__ float smem[];
    float* partial_buf = smem;
    float* q_s = partial_buf + blockDim.x;
    float* k_s = q_s + d_k;
    float* v_s = k_s + d_k;
    float* delta_s = v_s + cols;

    // Load state into registers: thread holds state[myPart+0*2..myPart+63*2][myJ]
    float* globalState = recurrentState + (b * H_v + h) * d_k * d_v;
    float S[MAX_HALF_DK];
    #pragma unroll
    for (int e = 0; e < MAX_HALF_DK; e++) {
        int myI = myPart + e * 2;
        S[e] = (stateThread && myI < d_k) ? globalState[myI * d_v + firstCol + myJ] : 0.0f;
    }

    const float* convBase = convOutTransposed + b * L * D;

    for (int t = 0; t < L; ++t) {
        // Load q, k, v from transposed layout (coalesced)
        const float* convT = convBase + t * D;
        for (int i = threadIdx.x; i < d_k; i += blockDim.x) {
            q_s[i] = convT[k_head * d_k + i];
            k_s[i] = convT[key_dim + k_head * d_k + i];
        }
        for (int i = threadIdx.x; i < cols; i += blockDim.x)
            v_s[i] = convT[2 * key_dim + h * d_v + firstCol + i];
        __syncthreads();

        // L2 normalization
        if (useL2Norm) {
            __shared__ float normQ, normK;
            float sumSqQ = 0.0f, sumSqK = 0.0f;
            for (int i = threadIdx.x; i < d_k; i += blockDim.x) {
                sumSqQ += q_s[i] * q_s[i];
                sumSqK += k_s[i] * k_s[i];
            }
            for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
                sumSqQ += __shfl_down_sync(0xffffffff, sumSqQ, offset);
                sumSqK += __shfl_down_sync(0xffffffff, sumSqK, offset);
            }
            __shared__ float warpSumsQ[8], warpSumsK[8];
            int wid = threadIdx.x / warpSize, lid = threadIdx.x % warpSize;
            if (lid == 0) { warpSumsQ[wid] = sumSqQ; warpSumsK[wid] = sumSqK; }
            __syncthreads();
            if (threadIdx.x == 0) {
                int nw = (blockDim.x + warpSize - 1) / warpSize;
                float tQ = 0, tK = 0;
                for (int w = 0; w < nw; w++) { tQ += warpSumsQ[w]; tK += warpSumsK[w]; }
                normQ = 1.0f / sqrtf(tQ + 1e-6f);
                normK = 1.0f / sqrtf(tK + 1e-6f);
            }
            __syncthreads();
            for (int i = threadIdx.x; i < d_k; i += blockDim.x) { q_s[i] *= normQ; k_s[i] *= normK; }
            __syncthreads();
        }

        for (int i = threadIdx.x; i < d_k; i += blockDim.x) q_s[i] *= qScale;
        __syncthreads();

        float gRaw = read_token_channel(gateInput, b, t, h, L, H_v, gateC4);
        float bRaw = read_token_channel(betaInput, b, t, h, L, H_v, betaC4);
        if (gateFoldConst != nullptr) {
            gRaw = linear_attn_gate_fold<T>(gRaw, h, gateFoldConst);
            bRaw = linear_attn_beta_fold<T>(bRaw);
        }
        float decay = expf(gRaw);
        float beta_t = bRaw;

        // Preload k vector into registers (eliminates shared memory reads in inner loops)
        float vec_reg[MAX_HALF_DK];
        #pragma unroll
        for (int e = 0; e < MAX_HALF_DK; e++) {
            int myI = myPart + e * 2;
            vec_reg[e] = (stateThread && myI < d_k) ? k_s[myI] : 0.0f;
        }

        // 5.1 Decay: pure register ops!
        #pragma unroll
        for (int e = 0; e < MAX_HALF_DK; e++)
            S[e] *= decay;

        // 5.2 Read: v_pred[j] = sum_i S[i][j] * k[i] — all register ops
        float partial_read = 0.0f;
        #pragma unroll
        for (int e = 0; e < MAX_HALF_DK; e++)
            partial_read += S[e] * vec_reg[e];
        partial_buf[threadIdx.x] = partial_read;
        __syncthreads();

        // Combine + delta
        float vpred;
        if (threadIdx.x < cols)
            vpred = partial_buf[threadIdx.x] + partial_buf[threadIdx.x + cols];
        if (threadIdx.x < cols)
            delta_s[threadIdx.x] = beta_t * (v_s[threadIdx.x] - vpred);
        __syncthreads();

        // 5.4 Write: S[i][j] += k[i] * delta[j] — register ops
        if (stateThread) {
            float my_delta = delta_s[myJ];
            #pragma unroll
            for (int e = 0; e < MAX_HALF_DK; e++)
                S[e] += vec_reg[e] * my_delta;
        }

        // Preload q vector (reuse vec_reg)
        #pragma unroll
        for (int e = 0; e < MAX_HALF_DK; e++) {
            int myI = myPart + e * 2;
            vec_reg[e] = (stateThread && myI < d_k) ? q_s[myI] : 0.0f;
        }

        // 5.5 Query: o[j] = sum_i S[i][j] * q[i] — all register ops
        float partial_query = 0.0f;
        #pragma unroll
        for (int e = 0; e < MAX_HALF_DK; e++)
            partial_query += S[e] * vec_reg[e];
        partial_buf[threadIdx.x] = partial_query;
        __syncthreads();

        if (threadIdx.x < cols) {
            float result = partial_buf[threadIdx.x] + partial_buf[threadIdx.x + cols];
            const int outputToken = (b * L + t) * H_v + h;
            write_token_channel(output, outputToken, firstCol + threadIdx.x, d_v, outputC4, result);
        }
        __syncthreads();
    }

    // Store state back to global (once at end)
    #pragma unroll
    for (int e = 0; e < MAX_HALF_DK; e++) {
        int myI = myPart + e * 2;
        if (stateThread && myI < d_k)
            globalState[myI * d_v + firstCol + myJ] = S[e];
    }
}

// ============================================================================
// CUDALinearAttention Implementation
// ============================================================================

CUDALinearAttention::CUDALinearAttention(Backend* backend, const MNN::Op* op) : Execution(backend) {
    mCudaBackend = static_cast<CUDABackend*>(backend);
    mMeta = (KVMeta*)(backend->getMetaPtr());
    auto param = op->main_as_LinearAttentionParam();
    mAttentionType = param->attn_type()->str();
    mNumKHeads = param->num_k_heads();
    mNumVHeads = param->num_v_heads();
    mHeadKDim = param->head_k_dim();
    mHeadVDim = param->head_v_dim();
    mUseQKL2Norm = param->use_qk_l2norm();
    mPrecision = mCudaBackend->getPrecision();
    mGateFold = param->gate_fold() && mAttentionType != "short_conv";
    if (mGateFold) {
        // The creator validated the arrays; upload -exp(A_log) at [0..63] and
        // dt_bias at [64..127] once.
        float host[128] = {0.0f};
        for (int h = 0; h < mNumVHeads; ++h) {
            host[h]      = param->gate_coef()->Get(h);
            host[64 + h] = param->gate_bias()->Get(h);
        }
        mGateFoldConst.reset(Tensor::createDevice<int32_t>({128}));
        if (backend->onAcquireBuffer(mGateFoldConst.get(), Backend::STATIC)) {
            cudaMemcpy(getDevPtr<void>(mGateFoldConst.get()), host, sizeof(host), cudaMemcpyHostToDevice);
        } else {
            MNN_ERROR("LinearAttention: gate fold const STATIC alloc failed\n");
            mGateFold = false;
        }
    }
    mStateCache.reset(new CUDAStateCache);
}

CUDALinearAttention::~CUDALinearAttention() {
}

ErrorCode CUDALinearAttention::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    const int weightIndex = linearAttentionWeightIndex(mAttentionType == "short_conv", inputs.size());
    if (weightIndex < 0 || outputs.empty())
        return INVALID_VALUE;
    mUseSharedWorkspace = false;
    mConvWorkspaceBytes = 0;
    auto qkv = inputs[0];
    auto convWeight = inputs[weightIndex];

    int batch = 0, convDim = 0, seqLen = 0;
    linearAttentionDims(qkv, batch, convDim, seqLen);
    int K_conv = convWeight->length(2);
    int convStateSize = K_conv - 1;
    int H = mNumVHeads;
    int dk = mHeadKDim;
    int dv = mHeadVDim;
    const bool shortConv = mAttentionType == "short_conv";
    const bool gatedDelta = mAttentionType == "gated_delta_rule";
    const bool inputC4 = isC4Tensor(qkv);
    const int convChannels = shortConv ? convDim / 3 : convDim;

    if ((!shortConv && !gatedDelta) || batch <= 0 || convDim <= 0 || seqLen <= 0 || K_conv <= 0 || H <= 0 || dk <= 0 ||
        dv <= 0 || (gatedDelta && dk > 2 * MAX_HALF_DK) ||
        (shortConv && (mNumKHeads != 1 || mNumVHeads != 1 || convDim % 3 != 0 || convDim / 3 != dv))) {
        MNN_ERROR("CUDA LinearAttention: invalid type, shape, or head configuration.\n");
        return INVALID_VALUE;
    }
    if (inputC4) {
        const bool outputC4 = isC4Tensor(outputs[0]);
        const bool validPackedShape =
            qkv->dimensions() == 4 && qkv->length(2) == 1 && qkv->length(3) == 1 && outputC4;
        bool validAux = true;
        if (gatedDelta) {
            validAux = isC4Tensor(inputs[1]) && isC4Tensor(inputs[2]);
        }
        if (!validPackedShape || !validAux) {
            MNN_ERROR("CUDA LinearAttention: invalid C4 input/output layout.\n");
            return INVALID_VALUE;
        }
    }

    // Use int32_t to ensure 4 bytes/element in fp16 mode
    const bool needConvStateInit = mStateCache->mConvState.get() == nullptr;
    const bool needRecurrentStateInit = gatedDelta && mStateCache->mRecurrentState.get() == nullptr;
    if (needConvStateInit || needRecurrentStateInit) {
        if (needConvStateInit) {
            int convStateTotal = ALIMAX(batch * convChannels * convStateSize, 1);
            mStateCache->mConvState.reset(Tensor::createDevice<int32_t>({convStateTotal}));
            bool success = backend()->onAcquireBuffer(mStateCache->mConvState.get(), Backend::STATIC);
            if (!success) { MNN_ERROR("LinearAttention: convState STATIC alloc failed\n"); return OUT_OF_MEMORY; }
            cudaMemset(getDevPtr<void>(mStateCache->mConvState.get()), 0, convStateTotal * sizeof(float));
        }
        if (needRecurrentStateInit) {
            int rnnStateTotal = batch * H * dk * dv;
            mStateCache->mRecurrentState.reset(Tensor::createDevice<int32_t>({rnnStateTotal}));
            bool success = backend()->onAcquireBuffer(mStateCache->mRecurrentState.get(), Backend::STATIC);
            if (!success) {
                MNN_ERROR("LinearAttention: recurrentState STATIC alloc failed\n");
                return OUT_OF_MEMORY;
            }
            cudaMemset(getDevPtr<void>(mStateCache->mRecurrentState.get()), 0, rnnStateTotal * sizeof(float));
        }
    } else if (seqLen > 1) {
        // Prefill: reset state for new sequence, UNLESS:
        // 1. Loading from prefix cache (PendingRead), or
        // 2. Reusing KV from previous inference (reuse_kv=true, i.e. previous != remove)
        bool loadingFromDisk = (mMeta != nullptr && mMeta->file_flag == KVMeta::PendingRead && mMeta->file_name.size() > 0);
        bool reusingKV = (mMeta != nullptr && mMeta->previous != mMeta->remove);
        if (!loadingFromDisk && !reusingKV) {
            if (mStateCache->mConvState.get() != nullptr)
                cudaMemset(getDevPtr<void>(mStateCache->mConvState.get()), 0,
                           mStateCache->mConvState->elementSize() * sizeof(float));
            if (mStateCache->mRecurrentState.get() != nullptr)
                cudaMemset(getDevPtr<void>(mStateCache->mRecurrentState.get()), 0,
                           mStateCache->mRecurrentState->elementSize() * sizeof(float));
        }
    }

    mChunkWorkspace.reset();
    if (gdnChunkEnabled() && gatedDelta && gdnchunk::eligible(batch, seqLen, dk, dv, mCudaBackend->getCUDARuntime()->compute_capability())) {
        const int nt = (seqLen + gdnchunk::BT - 1) / gdnchunk::BT;
        const size_t bytes = gdnchunk::workspaceBytes(mNumKHeads, H, nt, seqLen);
        mChunkWorkspace.reset(Tensor::createDevice<int32_t>({int(bytes / sizeof(int32_t))}));
        if (backend()->onAcquireBuffer(mChunkWorkspace.get(), Backend::DYNAMIC)) {
            backend()->onReleaseBuffer(mChunkWorkspace.get(), Backend::DYNAMIC);
        } else {
            mChunkWorkspace.reset();
        }
    }

    const char* lowMemoryEnv = std::getenv("MNN_CUDA_LOW_MEMORY_GEMM");
    const bool lowMemory = lowMemoryEnv ? lowMemoryEnv[0] == '1' :
        static_cast<CUDABackend*>(backend())->getMemoryMode() == BackendConfig::Memory_Low;
    if (lowMemory && gatedDelta && seqLen > 1 &&
        (dk == 64 || dk == 128) && dv % 32 == 0) {
        const size_t channels = size_t(convDim) + 2 * size_t(H);
        const size_t maxElements = (std::numeric_limits<size_t>::max() / 2 - 255) / sizeof(float);
        if (size_t(batch) > maxElements / size_t(seqLen) / channels) {
            return OUT_OF_MEMORY;
        }
        const size_t bytes = size_t(batch) * size_t(seqLen) * channels * sizeof(float);
        mConvWorkspaceBytes = (bytes + 255) & ~size_t(255);
        mConvOut.reset();
        mConvOutTransposed.reset();
        mUseSharedWorkspace = true;
        return NO_ERROR;
    }

    int convOutSize = batch * seqLen * (convChannels + (gatedDelta ? 2 * H : 0));
    mConvOut.reset(Tensor::createDevice<int32_t>({convOutSize}));
    bool success = backend()->onAcquireBuffer(mConvOut.get(), Backend::DYNAMIC);
    if (!success) { MNN_ERROR("LinearAttention: convOut DYNAMIC alloc failed\n"); return OUT_OF_MEMORY; }

    if (gatedDelta && seqLen > 1) {
        mConvOutTransposed.reset(Tensor::createDevice<int32_t>({batch * seqLen * (convDim + 2 * H)}));
        success = backend()->onAcquireBuffer(mConvOutTransposed.get(), Backend::DYNAMIC);
        if (!success) return OUT_OF_MEMORY;
        backend()->onReleaseBuffer(mConvOutTransposed.get(), Backend::DYNAMIC);
    }
    backend()->onReleaseBuffer(mConvOut.get(), Backend::DYNAMIC);

    return NO_ERROR;
}

ErrorCode CUDALinearAttention::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    const bool loadingFromDisk =
        mMeta != nullptr && mMeta->file_flag == KVMeta::PendingRead && mMeta->file_name.size() > 0;
    // The recurrent state folds every past token, so it can only continue, reset, or be restored from disk.
    if (mMeta != nullptr && mMeta->remove > 0 && (mMeta->previous != mMeta->remove || mMeta->n_reserve > 0) &&
        !loadingFromDisk) {
        MNN_ERROR("CUDA LinearAttention: cannot erase part of the %zu-token history; reset all of it instead\n",
                  mMeta->previous);
        return NOT_SUPPORT;
    }
    // onResize() may be skipped when shapes are unchanged. Ensure state is reset here too.
    if (mMeta != nullptr && mMeta->previous == mMeta->remove && !loadingFromDisk) {
        if (mStateCache->mConvState.get() != nullptr) {
            cudaMemset(getDevPtr<void>(mStateCache->mConvState.get()), 0,
                       mStateCache->mConvState->elementSize() * sizeof(float));
        }
        if (mStateCache->mRecurrentState.get() != nullptr) {
            cudaMemset(getDevPtr<void>(mStateCache->mRecurrentState.get()), 0,
                       mStateCache->mRecurrentState->elementSize() * sizeof(float));
        }
    }
    if (mMeta != nullptr && !mMeta->file_name.empty() &&
        (mMeta->file_flag == KVMeta::PendingWrite || mMeta->file_flag == KVMeta::PendingRead) &&
        mMeta->previous == mMeta->remove && mMeta->layer_nums > 0) {
        // Keep the shared prefix index aligned with full-attention layers in hybrid models.
        mMeta->layer_index = (mMeta->layer_index + 1) % mMeta->layer_nums;
    }

    auto qkvTensor = inputs[0];
    const bool shortConv = mAttentionType == "short_conv";
    auto gateTensor = shortConv ? nullptr : inputs[1];
    auto betaTensor = shortConv ? nullptr : inputs[2];
    auto convWTensor = inputs[linearAttentionWeightIndex(shortConv, inputs.size())];
    auto outTensor = outputs[0];

    int B = 0, D = 0, L = 0;
    linearAttentionDims(qkvTensor, B, D, L);
    int H_k = mNumKHeads;
    int H_v = mNumVHeads;
    int dk = mHeadKDim;
    int dv = mHeadVDim;
    int key_dim = H_k * dk;
    int val_dim = H_v * dv;
    int K_conv = convWTensor->length(2);
    int convStateSize = K_conv - 1;
    int gqa_factor = (H_v > H_k) ? (H_v / H_k) : 1;
    float qScale = 1.0f / sqrtf((float)dk);

    cudaStream_t stream = 0;
    CUDASharedWorkspace::Lease scratch(mUseSharedWorkspace ? mCudaBackend->sharedWorkspace() : nullptr,
                                       2 * mConvWorkspaceBytes, stream);
    if (scratch.status() != cudaSuccess) {
        MNN_ERROR("CUDA LinearAttention shared workspace failed: %s\n", cudaGetErrorString(scratch.status()));
        return scratch.status() == cudaErrorMemoryAllocation ? OUT_OF_MEMORY : INVALID_VALUE;
    }
    float* convBuffer =
        mUseSharedWorkspace ? static_cast<float*>(scratch.data()) : getDevPtr<float>(mConvOut.get());
    float* transposedBuffer = mUseSharedWorkspace
        ? reinterpret_cast<float*>(static_cast<uint8_t*>(scratch.data()) + mConvWorkspaceBytes)
        : getDevPtr<float>(mConvOutTransposed.get());
    bool useFp16 = (mPrecision == 2);
    const bool inputC4 = isC4Tensor(qkvTensor);
    const bool gateC4 = !shortConv && isC4Tensor(gateTensor);
    const bool betaC4 = !shortConv && isC4Tensor(betaTensor);
    const bool outputC4 = isC4Tensor(outTensor);

    if (mAttentionType == "short_conv") {
        const int shortHeads = D / 3;
        const int blockSize = L == 1 ? 32 : 128;
        const int sharedBytes = (convStateSize + ALIMIN(L, CONV_TILE_L)) * sizeof(float);
        float* convStatePtr =
            mStateCache->mConvState.get() != nullptr ? getDevPtr<float>(mStateCache->mConvState.get()) : nullptr;
        float* convOutPtr = convBuffer;
        if (useFp16) {
            short_conv_kernel<half><<<B * shortHeads, blockSize, sharedBytes, stream>>>(
                getDevPtr<half>(qkvTensor), getDevPtr<half>(convWTensor), convStatePtr, convOutPtr, B, D, L, shortHeads,
                K_conv, convStateSize, inputC4);
        } else {
            short_conv_kernel<float><<<B * shortHeads, blockSize, sharedBytes, stream>>>(
                getDevPtr<float>(qkvTensor), getDevPtr<float>(convWTensor), convStatePtr, convOutPtr, B, D, L,
                shortHeads, K_conv, convStateSize, inputC4);
        }
        checkKernelErrors;

        const int total = B * L * shortHeads;
        const int outputBlock = 256;
        if (useFp16) {
            short_conv_output_kernel<half><<<UP_DIV(total, outputBlock), outputBlock, 0, stream>>>(
                getDevPtr<half>(qkvTensor), convOutPtr, getDevPtr<half>(outTensor), B, D, L, shortHeads, inputC4,
                outputC4);
        } else {
            short_conv_output_kernel<float><<<UP_DIV(total, outputBlock), outputBlock, 0, stream>>>(
                getDevPtr<float>(qkvTensor), convOutPtr, getDevPtr<float>(outTensor), B, D, L, shortHeads, inputC4,
                outputC4);
        }
        checkKernelErrors;
        return NO_ERROR;
    }

    // Step 1: Conv1D + SiLU -> [B, D, L]
    {
        int totalChannels = B * D;
        int smemSize = (K_conv + convStateSize + ALIMIN(L, CONV_TILE_L)) * sizeof(float);
        int blockSize = (L == 1) ? 32 : 128;

        float* convStatePtr = (mStateCache->mConvState.get() != nullptr) ?
                               getDevPtr<float>(mStateCache->mConvState.get()) : nullptr;
        float* convOutPtr = convBuffer;

        if (L == 1 && (dk == 64 || dk == 128) && dv % 32 == 0) {
            const int blocks = UP_DIV(B * D, 128);
            if (useFp16) {
                gated_delta_conv_decode<half><<<blocks, 128, 0, stream>>>(
                    getDevPtr<half>(qkvTensor), getDevPtr<half>(convWTensor), convStatePtr, convOutPtr,
                    B, D, K_conv, inputC4);
            } else {
                gated_delta_conv_decode<float><<<blocks, 128, 0, stream>>>(
                    getDevPtr<float>(qkvTensor), getDevPtr<float>(convWTensor), convStatePtr, convOutPtr,
                    B, D, K_conv, inputC4);
            }
        } else if (useFp16) {
            conv1d_silu_kernel<half><<<totalChannels, blockSize, smemSize, stream>>>(
                getDevPtr<half>(qkvTensor), getDevPtr<half>(convWTensor), convStatePtr, convOutPtr, B, D, L, K_conv,
                convStateSize, inputC4);
        } else {
            conv1d_silu_kernel<float><<<totalChannels, blockSize, smemSize, stream>>>(
                getDevPtr<float>(qkvTensor), getDevPtr<float>(convWTensor), convStatePtr, convOutPtr, B, D, L, K_conv,
                convStateSize, inputC4);
        }
        checkKernelErrors;
    }

    // Steps 2-5: Gated Delta Rule
    {
        int totalHeads = B * H_v;
        float* convOutPtr = convBuffer;
        float* rnnStatePtr = getDevPtr<float>(mStateCache->mRecurrentState.get());

        if ((dk == 64 || dk == 128) && dv % 32 == 0) {
            float* prepared = convOutPtr;
            if (L > 1) {
                prepared = transposedBuffer;
                dim3 block(TILE_DIM, BLOCK_ROWS);
                dim3 grid(UP_DIV(D, TILE_DIM), UP_DIV(L, TILE_DIM), B);
                transpose_BDL_to_BLD<<<grid, block, 0, stream>>>(convOutPtr, prepared, B, D, L);
            }
            const float* fold = mGateFold ? getDevPtr<float>(mGateFoldConst.get()) : nullptr;
            if (useFp16 && dk == 128) {
                launch_gated_delta_warp<half, 128>(
                    prepared, getDevPtr<half>(gateTensor), getDevPtr<half>(betaTensor), rnnStatePtr,
                    getDevPtr<half>(outTensor), B, L, H_k, H_v, dv, D, mUseQKL2Norm, qScale,
                    gateC4, betaC4, outputC4, fold, stream, mCudaBackend->getCUDARuntime()->compute_capability(),
                    mChunkWorkspace.get() ? getDevPtr<void>(mChunkWorkspace.get()) : nullptr);
            } else if (useFp16) {
                launch_gated_delta_warp<half, 64>(
                    prepared, getDevPtr<half>(gateTensor), getDevPtr<half>(betaTensor), rnnStatePtr,
                    getDevPtr<half>(outTensor), B, L, H_k, H_v, dv, D, mUseQKL2Norm, qScale,
                    gateC4, betaC4, outputC4, fold, stream);
            } else if (dk == 128) {
                launch_gated_delta_warp<float, 128>(
                    prepared, getDevPtr<float>(gateTensor), getDevPtr<float>(betaTensor), rnnStatePtr,
                    getDevPtr<float>(outTensor), B, L, H_k, H_v, dv, D, mUseQKL2Norm, qScale,
                    gateC4, betaC4, outputC4, fold, stream, mCudaBackend->getCUDARuntime()->compute_capability(),
                    mChunkWorkspace.get() ? getDevPtr<void>(mChunkWorkspace.get()) : nullptr);
            } else {
                launch_gated_delta_warp<float, 64>(
                    prepared, getDevPtr<float>(gateTensor), getDevPtr<float>(betaTensor), rnnStatePtr,
                    getDevPtr<float>(outTensor), B, L, H_k, H_v, dv, D, mUseQKL2Norm, qScale,
                    gateC4, betaC4, outputC4, fold, stream);
            }
            checkKernelErrors;
            const auto workspaceStatus = scratch.finish();
            return workspaceStatus == cudaSuccess ? NO_ERROR : INVALID_VALUE;
        }

        if (L == 1) {
            // Decode: state in global memory
            const int smemSize = 2 * dk * sizeof(float);
            int blockSize = (max(dk, dv) <= 64) ? 64 : 128;

            if (useFp16) {
                gated_delta_rule_decode_kernel<half><<<totalHeads, blockSize, smemSize, stream>>>(
                    convOutPtr, getDevPtr<half>(gateTensor), getDevPtr<half>(betaTensor),
                    rnnStatePtr, getDevPtr<half>(outTensor),
                    B, H_k, H_v, dk, dv, key_dim, val_dim, D,
                    gqa_factor, mUseQKL2Norm, qScale, gateC4, betaC4, outputC4,
                    mGateFold ? getDevPtr<float>(mGateFoldConst.get()) : nullptr);
            } else {
                gated_delta_rule_decode_kernel<float><<<totalHeads, blockSize, smemSize, stream>>>(
                    convOutPtr, getDevPtr<float>(gateTensor), getDevPtr<float>(betaTensor),
                    rnnStatePtr, getDevPtr<float>(outTensor),
                    B, H_k, H_v, dk, dv, key_dim, val_dim, D,
                    gqa_factor, mUseQKL2Norm, qScale, gateC4, betaC4, outputC4,
                    mGateFold ? getDevPtr<float>(mGateFoldConst.get()) : nullptr);
            }
        } else {
            // Prefill: transpose + register-tiled kernel
            float* convOutTransPtr = transposedBuffer;
            {
                dim3 block(TILE_DIM, BLOCK_ROWS);
                dim3 grid((D + TILE_DIM - 1) / TILE_DIM, (L + TILE_DIM - 1) / TILE_DIM, B);
                transpose_BDL_to_BLD<<<grid, block, 0, stream>>>(convOutPtr, convOutTransPtr, B, D, L);
            }

            // smem: partial[blockSize] + q[dk] + k[dk] + v[dv] + delta[dv]
            const int cols = std::min(dv, kDeltaValueTile);
            const int blockSize = UP_DIV(2 * cols, 32) * 32;
            const int smemSize = (blockSize + 2 * dk + 2 * cols) * sizeof(float);
            const dim3 grid(totalHeads, UP_DIV(dv, kDeltaValueTile));

            if (useFp16) {
                gated_delta_rule_prefill_kernel<half><<<grid, blockSize, smemSize, stream>>>(
                    convOutTransPtr, getDevPtr<half>(gateTensor), getDevPtr<half>(betaTensor),
                    rnnStatePtr, getDevPtr<half>(outTensor),
                    B, L, H_k, H_v, dk, dv, key_dim, val_dim, D,
                    gqa_factor, mUseQKL2Norm, qScale, gateC4, betaC4, outputC4,
                    mGateFold ? getDevPtr<float>(mGateFoldConst.get()) : nullptr);
            } else {
                gated_delta_rule_prefill_kernel<float><<<grid, blockSize, smemSize, stream>>>(
                    convOutTransPtr, getDevPtr<float>(gateTensor), getDevPtr<float>(betaTensor),
                    rnnStatePtr, getDevPtr<float>(outTensor),
                    B, L, H_k, H_v, dk, dv, key_dim, val_dim, D,
                    gqa_factor, mUseQKL2Norm, qScale, gateC4, betaC4, outputC4,
                    mGateFold ? getDevPtr<float>(mGateFoldConst.get()) : nullptr);
            }
        }
    }

    return NO_ERROR;
}

bool CUDALinearAttention::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (nullptr == dst) return true;
    auto tmp = new CUDALinearAttention(bn, op);
    tmp->mStateCache = mStateCache;
    *dst = tmp;
    return true;
}

class LinearAttentionCreator : public CUDABackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        auto param = op->main_as_LinearAttentionParam();
        if (param == nullptr || param->attn_type() == nullptr)
            return nullptr;
        const auto type = param->attn_type()->str();
        if (type != "gated_delta_rule" && type != "short_conv")
            return nullptr;
        // gate_fold changes the meaning of inputs 1/2 (raw a/b projections instead of
        // the computed gate/beta) and needs valid per-head constants; malformed params
        // fall back to the backup backend, which validates and errors the same way.
        if (param->gate_fold() && type == "gated_delta_rule") {
            const int numVHeads = param->num_v_heads();
            if (numVHeads <= 0 || numVHeads > 64 || param->gate_coef() == nullptr ||
                param->gate_bias() == nullptr || (int)param->gate_coef()->size() != numVHeads ||
                (int)param->gate_bias()->size() != numVHeads) {
                return nullptr;
            }
        }
        return new CUDALinearAttention(backend, op);
    }
};

static CUDACreatorRegister<LinearAttentionCreator> __init_linear_attention(OpType_LinearAttention);

#endif // MNN_SUPPORT_TRANSFORMER_FUSE

} // namespace CUDA
} // namespace MNN
