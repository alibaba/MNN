#ifndef MNN_CUDA_GATED_DELTA_WARP_CUH
#define MNN_CUDA_GATED_DELTA_WARP_CUH

__device__ __forceinline__ float delta_warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return __shfl_sync(0xffffffff, value, 0);
}

template <typename T>
__global__ void gated_delta_conv_decode(
    const T* input, const T* weight, float* convState, float* output,
    int B, int D, int K, bool inputC4) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= B * D) return;
    const int d = channel % D, b = channel / D;
    float* history = convState + channel * (K - 1);
    const float current = read_qkv(input, b, d, 0, D, 1, inputC4);
    float sum = 0.0f;
    for (int k = 0; k < K - 1; ++k) {
        sum += history[k] * (float)weight[d * K + k];
    }
    sum += current * (float)weight[d * K + K - 1];
    output[channel] = sum * (1.0f / (1.0f + expf(-sum)));
    for (int k = 0; k < K - 2; ++k) history[k] = history[k + 1];
    if (K > 1) history[K - 2] = current;
}

// Q/K normalization is shared by every value column of a head.
template <typename T, int DK, bool PackQK = false>
__global__ void gated_delta_qk_prepare(
    float* qkv, const T* gate, const T* beta, int B, int L, int Hk, int Hv, int D,
    bool normalize, float qScale, bool gateC4, bool betaC4, const float* gateFoldConst,
    float* gateLog = nullptr, __half* packedK = nullptr) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int paddedL = PackQK ? gdnchunk::paddedLength(L) : L;
    if (row >= B * paddedL * Hk) return;
    const int token = row / Hk, h = row % Hk;
    const size_t keyOffset = (size_t(h) * paddedL + token) * DK;
    __half* packedQ = PackQK ? packedK + size_t(Hk) * paddedL * DK : nullptr;
    if (PackQK && token >= L) {
        // The state update reads all rows of the final chunk, including padding.
#pragma unroll
        for (int e = 0; e < DK / 32; ++e) {
            packedK[keyOffset + lane + e * 32] = __float2half(0.0f);
            packedQ[keyOffset + lane + e * 32] = __float2half(0.0f);
        }
        return;
    }
    float* decayBeta = qkv + B * L * D;
    for (int vh = h + lane * Hk; vh < Hv; vh += 32 * Hk) {
        float g = read_token_channel(gate, token / L, token % L, vh, L, Hv, gateC4);
        float bt = read_token_channel(beta, token / L, token % L, vh, L, Hv, betaC4);
        if (gateFoldConst != nullptr) {
            g = linear_attn_gate_fold<T>(g, vh, gateFoldConst);
            bt = linear_attn_beta_fold<T>(bt);
        }
        decayBeta[2 * (token * Hv + vh)] = expf(g);
        decayBeta[2 * (token * Hv + vh) + 1] = bt;
        // Chunked GDN cumsums log-space g directly; recovering it via log2f(expf(g)) would
        // lose the saturated gates that the half fold can turn into -inf.
        if (gateLog != nullptr) gateLog[token * Hv + vh] = g;
    }
    float* q = qkv + token * D + h * DK;
    float* k = q + Hk * DK;
    float qr[DK / 32], kr[DK / 32];
    float q2 = 0.0f, k2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < DK / 32; ++e) {
        qr[e] = q[lane + e * 32];
        kr[e] = k[lane + e * 32];
        q2 += qr[e] * qr[e];
        k2 += kr[e] * kr[e];
    }
    float qNorm = 1.0f, kNorm = 1.0f;
    if (normalize) {
        qNorm = 1.0f / sqrtf(delta_warp_sum(q2) + 1e-6f);
        kNorm = 1.0f / sqrtf(delta_warp_sum(k2) + 1e-6f);
    }
    #pragma unroll
    for (int e = 0; e < DK / 32; ++e) {
        const float qValue = (qr[e] * qNorm) * qScale;
        const float kValue = kr[e] * kNorm;
        if constexpr (PackQK) {
            packedQ[keyOffset + lane + e * 32] = __float2half(qValue);
            packedK[keyOffset + lane + e * 32] = __float2half(kValue);
        } else {
            q[lane + e * 32] = qValue;
            k[lane + e * 32] = kValue;
        }
    }
}

// Four lanes handle four columns. Keep the original four-element partials and the same five reduction levels.
template <bool Grouped, int Elements>
__device__ __forceinline__ float delta_column_dot(const float (&state)[Elements], const float (&vector)[Elements]) {
    constexpr int groups = Grouped ? 4 : 1;
    float partial[groups] = {};
#pragma unroll
    for (int g = 0; g < groups; ++g) {
#pragma unroll
        for (int i = 0; i < Elements / groups; ++i) {
            const int e = g * (Elements / groups) + i;
            partial[g] += state[e] * vector[e];
        }
    }
#pragma unroll
    for (int d = groups / 2; d > 0; d /= 2) {
#pragma unroll
        for (int g = 0; g < d; ++g) partial[g] += partial[g + d];
    }
    return partial[0];
}

template <int Values, int DK, bool Grouped>
__device__ __forceinline__ int delta_key_row(int lane, int e) {
    constexpr int rows = 32 / Values;
    if (Grouped) return ((lane / Values) + (e / 4) * rows) * 4 + e % 4;
    return Values == 1 ? lane * (DK / rows) + e : lane / Values + e * rows;
}

// Each warp owns independent value columns; recurrent state stays in FP32 registers.
template <typename T, int DK, int VALUES, bool Grouped = false>
__global__ void gated_delta_warp_scan(
    const float* __restrict__ qkv, float* __restrict__ state, T* __restrict__ output,
    int B, int L, int Hk, int Hv, int dv, int D, bool outputC4) {
    const int lane = threadIdx.x & 31;
    const int valueTiles = (dv + VALUES - 1) / VALUES;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int bh = warp / valueTiles;
    if (bh >= B * Hv) return;
    const int b = bh / Hv, h = bh % Hv;
    const int j = (warp % valueTiles) * VALUES + lane % VALUES;
    constexpr int ROWS = 32 / VALUES;
    constexpr int ELEMENTS = DK / ROWS;
    const int kh = h / ((Hv > Hk) ? Hv / Hk : 1);
    const float* decayBeta = qkv + B * L * D;
    float* headState = state + bh * DK * dv;
    float s[ELEMENTS];
    #pragma unroll
    for (int e = 0; e < ELEMENTS; ++e) {
        s[e] = j < dv ? headState[delta_key_row<VALUES, DK, Grouped>(lane, e) * dv + j] : 0.0f;
    }
    for (int t = 0; t < L; ++t) {
        const float* token = qkv + (b * L + t) * D;
        const float* q = token + kh * DK;
        const float* k = q + Hk * DK;
        const float decay = decayBeta[2 * ((b * L + t) * Hv + h)];
        const float bt = decayBeta[2 * ((b * L + t) * Hv + h) + 1];
        float kval[ELEMENTS], qval[ELEMENTS];
        if (VALUES == 1 && DK == 128) {
            float4 kv = reinterpret_cast<const float4*>(k)[lane];
            float4 qv = reinterpret_cast<const float4*>(q)[lane];
            kval[0] = kv.x; kval[1] = kv.y; kval[2] = kv.z; kval[3] = kv.w;
            qval[0] = qv.x; qval[1] = qv.y; qval[2] = qv.z; qval[3] = qv.w;
        } else {
            #pragma unroll
            for (int e = 0; e < ELEMENTS; ++e) {
                const int i = delta_key_row<VALUES, DK, Grouped>(lane, e);
                kval[e] = k[i];
                qval[e] = q[i];
            }
        }
        #pragma unroll
        for (int e = 0; e < ELEMENTS; ++e) {
            s[e] *= decay;
        }
        float predicted = delta_column_dot<Grouped>(s, kval);
        for (int offset = 16; offset >= VALUES; offset >>= 1) {
            predicted += __shfl_down_sync(0xffffffff, predicted, offset);
        }
        predicted = __shfl_sync(0xffffffff, predicted, lane % VALUES);
        const float v = j < dv ? token[2 * Hk * DK + h * dv + j] : 0.0f;
        const float delta = bt * (v - predicted);
        #pragma unroll
        for (int e = 0; e < ELEMENTS; ++e) {
            s[e] += kval[e] * delta;
        }
        float result = delta_column_dot<Grouped>(s, qval);
        for (int offset = 16; offset >= VALUES; offset >>= 1) {
            result += __shfl_down_sync(0xffffffff, result, offset);
        }
        if (lane < VALUES && j < dv) {
            write_token_channel(output, (b * L + t) * Hv + h, j, dv, outputC4, result);
        }
    }
    #pragma unroll
    for (int e = 0; e < ELEMENTS; ++e) {
        if (j < dv) headState[delta_key_row<VALUES, DK, Grouped>(lane, e) * dv + j] = s[e];
    }
}


template <typename T, int DK>
static void launch_gated_delta_warp(
    float* prepared, const T* gate, const T* beta, float* state, T* output,
    int B, int L, int Hk, int Hv, int dv, int D, bool normalize, float qScale,
    bool gateC4, bool betaC4, bool outputC4, const float* fold, cudaStream_t stream, int sm = 0,
    void* chunkWorkspace = nullptr) {
    if (chunkWorkspace != nullptr && gdnchunk::eligible(B, L, DK, dv, sm)) {
        const int rows = gdnchunk::paddedLength(L) * Hk;
        gated_delta_qk_prepare<T, DK, true><<<(rows + 3) / 4, 128, 0, stream>>>(
            prepared, gate, beta, B, L, Hk, Hv, D, normalize, qScale, gateC4, betaC4, fold,
            gdnchunk::gateLogOf(chunkWorkspace), gdnchunk::packedKeysOf(chunkWorkspace, L, Hv));
        gdnchunk::launch<T>(prepared, prepared + size_t(B) * L * D, state, output, chunkWorkspace,
                            L, Hk, Hv, dv, D, outputC4, stream);
        return;
    }
    gated_delta_qk_prepare<T, DK><<<(B * L * Hk * 32 + 127) / 128, 128, 0, stream>>>(
        prepared, gate, beta, B, L, Hk, Hv, D, normalize, qScale, gateC4, betaC4, fold);
    if (L <= 2 || (L <= 16 && B * Hv >= 16)) {
        const int blocks = (B * Hv * ((dv + 3) / 4) * 32 + 127) / 128;
        gated_delta_warp_scan<T, DK, 4><<<blocks, 128, 0, stream>>>(
            prepared, state, output, B, L, Hk, Hv, dv, D, outputC4);
    } else if (DK == 128 && L > 16 && dv % 4 == 0 && (B * Hv * (dv / 4)) % 4 == 0) {
        const int blocks = B * Hv * (dv / 4) / 4;
        gated_delta_warp_scan<T, DK, 4, true><<<blocks, 128, 0, stream>>>(
            prepared, state, output, B, L, Hk, Hv, dv, D, outputC4);
    } else {
        const int blocks = (B * Hv * dv * 32 + 127) / 128;
        gated_delta_warp_scan<T, DK, 1><<<blocks, 128, 0, stream>>>(
            prepared, state, output, B, L, Hk, Hv, dv, D, outputC4);
    }
}

#endif
