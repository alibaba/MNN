#pragma once
#include "HalfMath.cuh"

// Isolated SM86 numerical experiment. Each warp owns one 16x8 output tile.
struct AuditBank {
    const unsigned char* w;
    const void* scale;
    const void* offset;
    const void* bias;
};
struct AuditQ8 {
    signed char* values;
    half2* ds;
};

template <class T>
__global__ void auditQuantizeQ81(const T* input, AuditQ8 q, int totalGroups) {
    const int lane = threadIdx.x % 32;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (group >= totalGroups)
        return;
    const float x = float(input[group * 32 + lane]);
    float a = fabsf(x);
    for (int i = 16; i; i /= 2)
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, i));
    const float inv = a > 0.f ? 127.f / a : 0.f;
    const float d = a > 0.f ? 1.f / inv : 0.f;
    const signed char value = static_cast<signed char>(roundf(x * inv));
    q.values[group * 32 + lane] = value;
    int sum = value;
    for (int i = 16; i; i /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, i);
    if (lane == 0)
        q.ds[group] = __floats2half2_rn(d, d * sum);
}

__device__ __forceinline__ unsigned auditExpand4(const unsigned char* src) {
    const int a = src[0], b = src[1];
    return (a >> 4) | ((a & 15) << 8) | ((b >> 4) << 16) | (unsigned(b & 15) << 24);
}

__device__ __forceinline__ int4 auditDot32(uint4 a, unsigned b0, unsigned b1) {
    int4 dot = make_int4(0, 0, 0, 0);
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(dot.x), "+r"(dot.y), "+r"(dot.z), "+r"(dot.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
    return dot;
}

template <class T>
__global__ void auditGateUpIMMA(AuditQ8 q, AuditBank gate, AuditBank up, T* output, int rows, int cols, int depth,
                                int groupSize, float* rawGate, float* rawUp) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x % 32, quad = lane / 4, part = lane % 4;
    const int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int col0 = (tile % (cols / 8)) * 8, row0 = (tile / (cols / 8)) * 16;
    if (row0 >= rows)
        return;
    const int groups = depth / 32, metaGroups = depth / groupSize;
    float acc[2][4] = {};
    for (int g = 0; g < groups; ++g) {
        uint4 a = make_uint4(0, 0, 0, 0);
        if (row0 + quad < rows) {
            const unsigned* v = reinterpret_cast<const unsigned*>(q.values + (row0 + quad) * depth + g * 32);
            a.x = v[part];
            a.z = v[part + 4];
        }
        if (row0 + quad + 8 < rows) {
            const unsigned* v = reinterpret_cast<const unsigned*>(q.values + (row0 + quad + 8) * depth + g * 32);
            a.y = v[part];
            a.w = v[part + 4];
        }
#pragma unroll
        for (int bank = 0; bank < 2; ++bank) {
            const auto& b = bank ? up : gate;
            const auto* pack = b.w + size_t(col0 + quad) * (depth / 2) + g * 16 + part * 2;
            const int4 dot = auditDot32(a, auditExpand4(pack), auditExpand4(pack + 8));
            const int dots[] = {dot.x, dot.y, dot.z, dot.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = row0 + quad + (j / 2) * 8, col = col0 + 2 * part + (j % 2);
                if (row >= rows)
                    continue;
                const float2 ds = __half22float2(q.ds[row * groups + g]);
                const int idx = col * metaGroups + (g * 32) / groupSize;
                const float sw = float(static_cast<const T*>(b.scale)[idx]);
                const float off = float(static_cast<const T*>(b.offset)[idx]) - 8.f * sw;
                acc[bank][j] = fmaf(ds.x * sw, float(dots[j]), fmaf(ds.y, off, acc[bank][j]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = row0 + quad + (j / 2) * 8, col = col0 + 2 * part + (j % 2);
        if (row >= rows)
            continue;
        const size_t idx = size_t(row) * cols + col;
        if (rawGate)
            rawGate[idx] = acc[0][j];
        if (rawUp)
            rawUp[idx] = acc[1][j];
        const T g = T(acc[0][j] + float(static_cast<const T*>(gate.bias)[col]));
        const T u = T(acc[1][j] + float(static_cast<const T*>(up.bias)[col]));
        if constexpr (sizeof(T) == 2)
            output[idx] = T(float(u) * float(MNN::CUDA::halfSiluRounded(half(g))));
        else
            output[idx] = T(float(u) * float(double(float(g)) / (1. + double(expf(-float(g))))));
    }
#endif
}

template <class T>
cudaError_t runAuditGate(const T* x, AuditBank gate, AuditBank up, T* y, int m, int n, int k, int gs,
                         float* rg = nullptr, float* ru = nullptr) {
    if (m < 1 || n % 8 || k % 32 || gs % 32 || k % gs)
        return cudaErrorInvalidValue;
    const size_t bytes = size_t(m) * k;
    unsigned char* mem = nullptr;
    cudaError_t error = cudaMalloc(&mem, bytes + bytes / 32 * sizeof(half2));
    if (error != cudaSuccess)
        return error;
    AuditQ8 q{reinterpret_cast<signed char*>(mem), reinterpret_cast<half2*>(mem + bytes)};
    auditQuantizeQ81<<<(bytes / 32 + 7) / 8, 256>>>(x, q, static_cast<int>(bytes / 32));
    error = cudaGetLastError();
    if (error == cudaSuccess) {
        const int tiles = ((m + 15) / 16) * (n / 8);
        auditGateUpIMMA<<<(tiles + 3) / 4, 128>>>(q, gate, up, y, m, n, k, gs, rg, ru);
        error = cudaGetLastError();
    }
    const auto release = cudaFree(mem);
    return error == cudaSuccess ? release : error;
}
