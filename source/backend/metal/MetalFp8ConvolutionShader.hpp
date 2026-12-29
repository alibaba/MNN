//
//  MetalFp8ConvolutionShader.hpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_METAL_FP8_CONVOLUTION_SHADER_HPP
#define MNN_METAL_FP8_CONVOLUTION_SHADER_HPP

#if MNN_METAL_ENABLED && defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)

#include "MetalShaderSource.hpp"

static inline MNN_METAL_FP8_SHADER(gMetalFp8Convolution, R"metal(
#include <metal_stdlib>
using namespace metal;

struct fp8_conv_constants {
    int input_width;
    int input_height;
    int input_channels;
    int output_width;
    int output_height;
    int output_channels;
    int batch;
    int kernel_x;
    int kernel_y;
    int stride_x;
    int stride_y;
    int dilate_x;
    int dilate_y;
    int pad_x;
    int pad_y;
    int padded_m;
    int padded_k;
    int padded_n;
    int activation;
};

inline uchar fp_to_e4m3(float value) {
    const uint bits = as_type<uint>(value);
    const uint magnitude = bits & 0x7fffffff;
    const uchar sign = uchar((bits >> 24) & 0x80);
    if (magnitude > 0x7f800000) {
        return 0x7f;
    }
    if (magnitude >= 0x43e00000) {
        return sign | 0x7e;
    }
    if (magnitude < 0x3c800000) {
        return sign | uchar(rint(abs(value) * 512.0f));
    }
    uint code = (magnitude - 0x3c000000) >> 20;
    const uint remainder = magnitude & 0xfffff;
    code += remainder > 0x80000 || (remainder == 0x80000 && (code & 1));
    return sign | uchar(code);
}

kernel void conv_im2col_fp8(const device ftype* input [[buffer(0)]],
                            device uchar* packed [[buffer(1)]],
                            constant fp8_conv_constants& p [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.padded_k) || gid.y >= uint(p.padded_m)) {
        return;
    }
    const int row = int(gid.y);
    const int inner = int(gid.x);
    const int output_area = p.output_width * p.output_height;
    const int kernel_area = p.kernel_x * p.kernel_y;
    uchar value = 0;
    if (row < p.batch * output_area && inner < p.input_channels * kernel_area) {
        const int batch = row / output_area;
        const int position = row % output_area;
        const int channel = inner / kernel_area;
        const int kernelOffset = inner % kernel_area;
        const int x = (position % p.output_width) * p.stride_x + (kernelOffset % p.kernel_x) * p.dilate_x - p.pad_x;
        const int y = (position / p.output_width) * p.stride_y + (kernelOffset / p.kernel_x) * p.dilate_y - p.pad_y;
        if (x >= 0 && x < p.input_width && y >= 0 && y < p.input_height) {
            const int index = (((channel / 4) * p.batch + batch) * p.input_height * p.input_width +
                               y * p.input_width + x) * 4 + channel % 4;
            value = fp_to_e4m3(float(input[index]));
        }
    }
    packed[row * p.padded_k + inner] = value;
}

kernel void conv_fp8_output(const device float* accumulator [[buffer(0)]],
                            device ftype* output [[buffer(1)]],
                            constant fp8_conv_constants& p [[buffer(2)]],
                            const device ftype* bias [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int output_area = p.output_width * p.output_height;
    const int row = int(gid.y);
    const int channel = int(gid.x);
    if (row >= p.batch * output_area || channel >= ((p.output_channels + 3) / 4) * 4) {
        return;
    }
    ftype value = 0;
    if (channel < p.output_channels) {
        float sum = accumulator[row * p.padded_n + channel] + float(bias[channel]);
        if (p.activation == 1) {
            sum = max(sum, 0.0f);
        } else if (p.activation == 2) {
            sum = clamp(sum, 0.0f, 6.0f);
        }
        value = ftype(sum);
    }
    const int index = (((channel / 4) * p.batch + row / output_area) * output_area + row % output_area) * 4 +
                      channel % 4;
    output[index] = value;
}
)metal");

// conv1x1_fp8_dequant_gemm — fused int4/int8-dequant + FP8 (E4M3) tensor-ops GEMM.
// A arrives E4M3-prepacked in [M, K] row-major from conv1x1_fp8_pack_input and is
// read straight from device memory by the tensor pipe; only the dequantized B
// operand stages in threadgroup memory (double-buffered, one barrier per K window).
// FP8xFP8 matmul with an FP32 accumulator.
//
// This string is NOT self-contained: conv1x1ShaderSource concatenates it after
// gBasicConvPrefix and the Metal 4 tensor/numeric headers (under USE_METAL_TENSOR_OPS).
//
// Macros: W_QUANT_4 or W_QUANT_8 (weight storage), FQ8_TILE_M = 8/32/64/128
// (M rows per threadgroup, default 64), FQ8_TILE_K = 64/128, FQ8_M_MULT = 1/2,
// FQ8_SILU_MUL (gate/up epilogue).
// The host gates this route on icDiv4 % 16 == 0 and quadsPerBlock % 8 == 0, so K windows never overhang
// the weight rows and each staged 32-K chunk stays inside one quant block.
static inline MNN_METAL_FP8_SHADER(gMetalFp8DequantGemm, R"metal(
#if defined(USE_METAL_TENSOR_OPS)
// [K4, area] ftype4 -> [area, K] E4M3 bytes; the smem tile transpose keeps both
// global sides coalesced (paired ftype4 loads, 16-byte uint4 stores). TG tile: 64 M x 16 K4.
kernel void conv1x1_fp8_pack_input(const device ftype4 *in         [[buffer(0)]],
                                   device uint4 *out16             [[buffer(1)]],
                                   constant conv1x1_constants& cst [[buffer(2)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tiitg [[thread_index_in_threadgroup]]) {
    const int area = cst.inputSize * cst.batch;
    const int K4 = cst.inputDepthQuad;
    const int packedK4 = (K4 + 31) / 32 * 32;
    const int m0 = int(tgid.x) * 64, k0 = int(tgid.y) * 16;
    threadgroup uint st[64][17];
    {
        const int ml = int(tiitg & 31), kl = int(tiitg >> 5);
        const int m0Idx = min(m0 + ml * 2, area - 1);
        const int m1Idx = min(m0 + ml * 2 + 1, area - 1);
        const bool pairInBounds = (m0 + ml * 2 + 1 < area);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k4 = k0 + kl + i * 4;
            uchar4 v0 = uchar4(0), v1 = uchar4(0);
            if (k4 < K4) {
                if (pairInBounds) {
                    const device ftype4* ptr = in + (long)k4 * area + m0 + ml * 2;
                    v0 = pack<metal_fp8_e4m3_format>(float4(ptr[0])).as_storage_type();
                    v1 = pack<metal_fp8_e4m3_format>(float4(ptr[1])).as_storage_type();
                } else {
                    v0 = pack<metal_fp8_e4m3_format>(float4(in[(long)k4 * area + m0Idx])).as_storage_type();
                    v1 = pack<metal_fp8_e4m3_format>(float4(in[(long)k4 * area + m1Idx])).as_storage_type();
                }
            }
            st[ml * 2 + 0][kl + i * 4] = as_type<uint>(v0);
            st[ml * 2 + 1][kl + i * 4] = as_type<uint>(v1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int ml = int(tiitg >> 2), k16 = int(tiitg & 3);
        const int packedK16 = packedK4 >> 2;
        const int k16Base = (k0 >> 2) + k16;
        const int sBase = k16 * 4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = ml + i * 32;
            const int m = m0 + row;
            if (m < area) {
                out16[(long)m * packedK16 + k16Base] = uint4(st[row][sBase + 0], st[row][sBase + 1],
                                                             st[row][sBase + 2], st[row][sBase + 3]);
            }
        }
    }
}
#if defined(W_QUANT_4) || defined(W_QUANT_8)
#ifndef FQ8_TILE_M
#define FQ8_TILE_M 64
#endif
#ifndef FQ8_TILE_N
#define FQ8_TILE_N 64
#endif
#ifndef FQ8_TILE_K
#define FQ8_TILE_K 64
#endif
#ifndef FQ8_M_MULT
#define FQ8_M_MULT 1
#endif
kernel void conv1x1_fp8_dequant_gemm(
                            const device uchar *in8mk          [[buffer(0)]],
                            device ftype4 *out                 [[buffer(1)]],
                            constant conv1x1_constants& cst    [[buffer(2)]],
                        #ifdef W_QUANT_4
                            const device MNN::uchar4x2 *wt_int4 [[buffer(3)]],
                        #else
                            const device MNN::char4x4  *wt_int8 [[buffer(3)]],
                        #endif
                            const device ftype4 *biasTerms     [[buffer(4)]],
                            const device ftype *dequantScale   [[buffer(5)]],
                        #ifdef FQ4_GATEUP_DUAL
                            const device uint4 *gateWeight    [[buffer(7)]],
                            const device ftype4 *gateBias     [[buffer(8)]],
                            const device ftype *gateScale     [[buffer(9)]],
                            constant float& gateCoef          [[buffer(10)]],
                        #elif defined(FQ8_SILU_MUL)
                            const device ftype4 *gateIn        [[buffer(7)]],
                        #endif
                            uint3 gid                          [[threadgroup_position_in_grid]],
                            uint                  tiitg [[thread_index_in_threadgroup]]) {
    constexpr int M = FQ8_TILE_M, N = FQ8_TILE_N, K_TILE = FQ8_TILE_K;
    // Split K128 across two sets of 64 threads for the B64 fast paths.
#ifdef FQ4_B64_K16
    constexpr int LANES = 4, LOAD_GROUPS = 2;
#else
    constexpr int LANES = 8, LOAD_GROUPS = M == 128 ? 2 : 1;
#endif
    constexpr int N4 = N / 4;
    constexpr int LOAD_N4 = M == 128 ? 8 : N4;
    constexpr int THREADS = LOAD_N4 * LANES * LOAD_GROUPS;
    constexpr int K_QUADS = K_TILE / 4;
    constexpr int K_HALVES = K_TILE / 64;
    // Packed FP8 tensor rows require a 128-byte stride, including threadgroup operands.
    constexpr int W_RS = 128;
    constexpr int SBUF_BYTES = N * W_RS;
#ifdef FQ4_B64_SPLIT
    // Only complete tiles use this geometry. The accumulator is stored directly from registers.
    constexpr int SMEM4 = 2 * SBUF_BYTES / sizeof(FLOAT4);
    constexpr int sw = 4;
#elif defined(FQ4_GATEUP_DUAL)
    constexpr int SMEM4 = 4 * SBUF_BYTES / sizeof(FLOAT4);
    constexpr int sw = 4;
#else
    constexpr int SMEM4 = (2 * SBUF_BYTES > M * N * (int)sizeof(FLOAT) ? 2 * SBUF_BYTES : M * N * (int)sizeof(FLOAT)) / (int)sizeof(FLOAT4);
    constexpr int sw = 8;
#endif
    threadgroup FLOAT4 sdata[SMEM4];

    const int area = cst.inputSize * cst.batch;
    const int gridX = (area + M * FQ8_M_MULT - 1) / (M * FQ8_M_MULT);
    const int gridY = (cst.outputDepthQuad + N4 - 1) / N4;
    int rx = int(gid.x); // M tile index
    int uz = int(gid.y); // N tile index
    if (gridX >= 2 && gridY >= sw) {
        const int tileId = uz * gridX + rx;
        const int groupY = tileId / (gridX * sw);
        const int rem = tileId % (gridX * sw);
        const int yBase = groupY * sw;
        const int ySpan = min(sw, gridY - yBase);
        rx = rem / ySpan;
        uz = yBase + rem % ySpan;
    }
    const int mBase = rx * (M * FQ8_M_MULT);
#if FQ8_M_MULT == 2
    const bool hasM1 = (mBase + M < area);
#endif
    const int quadsPerBlock = (cst.inputDepthQuad + cst.blockCount - 1) / cst.blockCount;
    const int Ktot = cst.inputDepthQuad * 4;
#ifdef FQ4_B64_SPLIT
    // Full M and K tiles let the entire dequantization loop reuse one row-aligned input view.
    constexpr int sliceM = 0;
    auto tA = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar*)in8mk + (long)mBase * Ktot, dextents<int32_t, 2>(Ktot, M), array<int, 2>{1, Ktot});
#else
    const int sliceM = mBase;
    const int areaPad = (area + M - 1) / M * M;
    const int packedK = (Ktot + 127) / 128 * 128;
    auto tA = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar*)in8mk, dextents<int32_t, 2>(Ktot, areaPad), array<int, 2>{1, packedK});
#endif
    auto tW = tensor<threadgroup metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        (threadgroup uchar*)sdata, dextents<int32_t, 2>(K_TILE, N), array<int, 2>{1, W_RS});

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, N, K_TILE, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<THREADS / 32>> mmOps;

    auto cT0 = mmOps.get_destination_cooperative_tensor<decltype(tA), decltype(tW), FLOAT>();
#if FQ8_M_MULT == 2 || defined(FQ4_GATEUP_DUAL)
    auto cT1 = mmOps.get_destination_cooperative_tensor<decltype(tA), decltype(tW), FLOAT>();
#endif

    const int no     = LOAD_GROUPS == 2 ? (tiitg / LANES) % LOAD_N4 : tiitg / LANES;
    const int k4p    = (tiitg % LANES) * (8 / LANES);
    const int weightQuad = min(uz * N4 + no, cst.outputDepthQuad - 1);
#ifdef W_QUANT_4
    const device uint4 *weights = (const device uint4 *)wt_int4;
#else
    const device uint4 *weights = (const device uint4 *)wt_int8;
#endif

    // Scale/bias layout: [N/4, blockCount, 2, N4]; looked up per 32-K chunk,
    // so a K64/K128 window may straddle quant block boundaries (the host gates
    // quadsPerBlock to a multiple of 8).
    int bi = 0, biEnd = quadsPerBlock; // current block covers [biEnd-quadsPerBlock, biEnd)
    auto stageWeights = [&](int z, int bufB, int idx_n4, const device uint4 *packed,
                            const device ftype *params, float coef) {
        const FLOAT invScaleCoef = FLOAT(1.0) / FLOAT(coef);
        auto loadParam = [&](int block, int offset) {
            return FLOAT4(((const device ftype4*)params)[(idx_n4 * cst.blockCount + block) * 2 + offset]) * invScaleCoef;
        };
        #pragma unroll
        for (int kh = LOAD_GROUPS == 2 ? tiitg / (LOAD_N4 * LANES) : 0; kh < K_HALVES; kh += LOAD_GROUPS) {
            const int zHalf = z + kh * 16;
#ifdef W_QUANT_4
            // icDiv4 % 16 == 0 guarantees even pair offsets and quadsPerBlock % 8 == 0
            // keeps each adjacent K4 pair inside one quant block.
            const int bic = LOAD_GROUPS == 2 ? zHalf / 16 : bi + (int)(zHalf + k4p * 2 >= biEnd);
            // Keep nibbles exact. A UNORM round trip can move an E4M3 midpoint to the wrong side.
            const FLOAT4 scale = loadParam(bic, 0);
            const FLOAT4 adjF = loadParam(bic, 1) - FLOAT(8.0) * scale;
            constexpr int K4_PER_THREAD = 16 / LANES;
#if defined(FQ4_GATEUP_DUAL) || defined(FQ4_B64_K16) || defined(FQ4_B64_SPLIT)
            using Row = vec<uint, K4_PER_THREAD>;
            Row rows[4];
#endif
            const int base = (idx_n4 * cst.inputDepthQuad + zHalf + k4p * 2) / 2;
            uint4 words[K4_PER_THREAD / 2];
            #pragma unroll
            for (int j = 0; j < K4_PER_THREAD / 2; ++j) {
                words[j] = packed[base + j];
            }
            #pragma unroll
            for (int kc = 0; kc < K4_PER_THREAD; ++kc) {
                const uint4 word = words[kc / 2];
                const uint2 w2 = (kc & 1) == 0 ? word.xy : word.zw;
                auto store = [&](int channel, FLOAT4 value) {
                    const auto bytes = pack<metal_fp8_e4m3_format>(float4(value)).as_storage_type();
#if defined(FQ4_GATEUP_DUAL) || defined(FQ4_B64_K16) || defined(FQ4_B64_SPLIT)
                    rows[channel][kc] = as_type<uint>(bytes);
#else
                    // Keep the scalar K4 address in quad units until the last multiply.
                    const int k4 = kh * 16 + k4p * 2 + kc;
                    threadgroup uchar *sb = (threadgroup uchar*)sdata + bufB + (no * 4) * W_RS + k4 * 4;
                    *((threadgroup packed_vec<uchar, 4>*)(sb + channel * W_RS)) = bytes;
#endif
                };
                {
                    const FLOAT4 hi = FLOAT4(as_type<uchar4>((w2.x >> 4) & 0x0F0F0F0Fu));
                    const FLOAT4 lo = FLOAT4(as_type<uchar4>(w2.x & 0x0F0F0F0Fu));
                    const FLOAT4 r0 = FLOAT4(hi[0], lo[0], hi[1], lo[1]) * scale[0] + adjF[0];
                    const FLOAT4 r1 = FLOAT4(hi[2], lo[2], hi[3], lo[3]) * scale[1] + adjF[1];
                    store(0, r0);
                    store(1, r1);
                }
                {
                    const FLOAT4 hi = FLOAT4(as_type<uchar4>((w2.y >> 4) & 0x0F0F0F0Fu));
                    const FLOAT4 lo = FLOAT4(as_type<uchar4>(w2.y & 0x0F0F0F0Fu));
                    const FLOAT4 r2 = FLOAT4(hi[0], lo[0], hi[1], lo[1]) * scale[2] + adjF[2];
                    const FLOAT4 r3 = FLOAT4(hi[2], lo[2], hi[3], lo[3]) * scale[3] + adjF[3];
                    store(2, r2);
                    store(3, r3);
                }
            }
#if defined(FQ4_GATEUP_DUAL) || defined(FQ4_B64_K16) || defined(FQ4_B64_SPLIT)
            threadgroup uchar *sb = (threadgroup uchar*)sdata + bufB + no * 4 * W_RS + kh * 64 + k4p * 8;
            for (int v = 0; v < 4; ++v) {
                *((threadgroup Row*)(sb + v * W_RS)) = rows[v];
            }
#endif
#else
            const int bic = bi + (int)(zHalf + k4p * 2 >= biEnd);
            const FLOAT4 sc4 = loadParam(bic, 0);
            const FLOAT4 db4 = loadParam(bic, 1);
            #pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k4 = kh * 16 + k4p * 2 + kc;
                const uint4 w = packed[idx_n4 * cst.inputDepthQuad + zHalf + k4p * 2 + kc];
                threadgroup uchar *sb = (threadgroup uchar*)sdata + bufB + (no * 4) * W_RS + k4 * 4;
                *((threadgroup packed_vec<uchar, 4>*)(sb + 0 * W_RS)) = pack<metal_fp8_e4m3_format>(float4(as_type<char4>(w.x)) * sc4[0] + db4[0]).as_storage_type();
                *((threadgroup packed_vec<uchar, 4>*)(sb + 1 * W_RS)) = pack<metal_fp8_e4m3_format>(float4(as_type<char4>(w.y)) * sc4[1] + db4[1]).as_storage_type();
                *((threadgroup packed_vec<uchar, 4>*)(sb + 2 * W_RS)) = pack<metal_fp8_e4m3_format>(float4(as_type<char4>(w.z)) * sc4[2] + db4[2]).as_storage_type();
                *((threadgroup packed_vec<uchar, 4>*)(sb + 3 * W_RS)) = pack<metal_fp8_e4m3_format>(float4(as_type<char4>(w.w)) * sc4[3] + db4[3]).as_storage_type();
            }
#endif
            const int adv = (int)(zHalf + 16 >= biEnd) + (int)(zHalf + 16 >= biEnd + quadsPerBlock);
            bi += adv; biEnd += adv * quadsPerBlock;
        }
    };
    auto weightTile = [&](int offset) {
        return tensor<threadgroup metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
            (threadgroup uchar*)sdata + offset, dextents<int32_t, 2>(K_TILE, N), array<int, 2>{1, W_RS});
    };
#if defined(FQ4_GATEUP_DUAL) || defined(FQ4_B64_SPLIT)
    // Split B64 uses one N64 multiply. Gate and Up use independent N32 accumulators.
    constexpr int panelBytes = 32 * W_RS;
    constexpr int pairBytes = 2 * panelBytes;
#ifdef FQ4_B64_SPLIT
    stageWeights(0, 0, weightQuad, weights, dequantScale, cst.scaleCoef);
#endif
    for (int z = 0; z < cst.inputDepthQuad; z += K_QUADS) {
        const int offset = ((z / K_QUADS) & 1) * pairBytes;
#ifdef FQ4_B64_SPLIT
        stageWeights(z, offset + panelBytes, weightQuad + LOAD_N4, weights, dequantScale, cst.scaleCoef);
#else
        stageWeights(z, offset, weightQuad, weights, dequantScale, cst.scaleCoef);
        stageWeights(z, offset + panelBytes, weightQuad, gateWeight, gateScale, gateCoef);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<(size_t)K_TILE, (size_t)M>(z * 4, sliceM);
        auto first = weightTile(offset);
        auto sB = first.slice(0, 0);
        mmOps.run(sA, sB, cT0);
#ifdef FQ4_B64_SPLIT
        if (z + K_QUADS < cst.inputDepthQuad) {
            stageWeights(z + K_QUADS, pairBytes - offset, weightQuad, weights, dequantScale, cst.scaleCoef);
        }
#else
        auto gate = weightTile(offset + panelBytes);
        auto sGate = gate.slice(0, 0);
        mmOps.run(sA, sGate, cT1);
#endif
    }
#else
    // With two MMA tiles, prime the first window and issue both multiplies before
    // staging the next one. Single-tile kernels keep the shorter loop body.
#ifdef W_QUANT_4
    constexpr bool pipelineWeights = FQ8_M_MULT == 2 && K_TILE == 128;
#else
    constexpr bool pipelineWeights = false;
#endif
    if (pipelineWeights) {
        stageWeights(0, 0, weightQuad, weights, dequantScale, cst.scaleCoef);
    }
    for (int z = 0; z < cst.inputDepthQuad; z += K_QUADS) {
        const int bufB = ((z / K_QUADS) & 1) * SBUF_BYTES;
        if (!pipelineWeights) {
            stageWeights(z, bufB, weightQuad, weights, dequantScale, cst.scaleCoef);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tWb = weightTile(bufB);
        auto sB = tWb.slice(0, 0);
        auto sA0 = tA.slice<(size_t)K_TILE, (size_t)M>(z * 4, sliceM);
        mmOps.run(sA0, sB, cT0);
#if FQ8_M_MULT == 2
        if (hasM1) {
            auto sA1 = tA.slice<(size_t)K_TILE, (size_t)M>(z * 4, mBase + M);
            mmOps.run(sA1, sB, cT1);
        }
#endif
        if (pipelineWeights && z + K_QUADS < cst.inputDepthQuad) {
            stageWeights(z + K_QUADS, SBUF_BYTES - bufB, weightQuad, weights, dequantScale, cst.scaleCoef);
        }
    }

#endif
    // Epilogue: [N/4, M, N4] NC4HW4 stores with bias + activation.
    const int outStride = cst.outputSize * cst.batch;
    auto storeTile = [&](thread auto& cT, int tileMBase) {
#if defined(FQ4_B64_K16) && FQ8_TILE_M == 64
        // The condition is uniform across the threadgroup. Tails still use the guarded C4 transpose.
        if (area % M == 0 && cst.outputDepthQuad % N4 == 0) {
            #pragma unroll
            for (ushort i = 0; i < cT.get_capacity(); i += 4) {
                const auto pos = cT.get_multidimensional_index(i);
                const int gm = tileMBase + pos[1], n4 = uz * N4 + pos[0] / 4;
                const FLOAT4 v = FLOAT4(cT[i], cT[i + 1], cT[i + 2], cT[i + 3]) + FLOAT4(biasTerms[n4]);
                out[n4 * outStride + gm] = activate(ftype4(v), cst.activation);
            }
            return;
        }
#endif
#if defined(FQ4_GATEUP_DUAL) || defined(FQ4_B64_SPLIT)
        #pragma unroll
        for (ushort i = 0; i < cT.get_capacity(); i += 4) {
            const auto pos = cT.get_multidimensional_index(i);
            const int gm = tileMBase + pos[1], n4 = uz * N4 + pos[0] / 4;
            const FLOAT4 v = FLOAT4(cT[i], cT[i+1], cT[i+2], cT[i+3]) + FLOAT4(biasTerms[n4]);
#ifdef FQ4_GATEUP_DUAL
            const FLOAT4 g = FLOAT4(cT1[i], cT1[i+1], cT1[i+2], cT1[i+3]) + FLOAT4(gateBias[n4]);
            const float4 gate = float4(activate(ftype4(g), cst.activation));
#endif
#else
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tC = tensor<threadgroup FLOAT, dextents<int32_t, 2>, tensor_inline>(
            (threadgroup FLOAT*)sdata, dextents<int32_t, 2>(N, M));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = (int)tiitg; e < M * N4; e += THREADS) {
            const int m = e / N4, n4l = e % N4;
            const int gm = tileMBase + m;
            if (gm >= area) continue;
            const int n4 = uz * N4 + n4l;
            if (n4 >= cst.outputDepthQuad) continue;
            const FLOAT4 v = ((threadgroup FLOAT4*)sdata)[m * N4 + n4l] + FLOAT4(biasTerms[n4]);
#endif
            ftype4 result = activate(ftype4(v), cst.activation);
        #ifdef FQ8_SILU_MUL
            // Preserve the standalone projection's rounding before MUL_SILU.
            const float4 gate = float4(gateIn[n4 * outStride + gm]);
        #endif
        #if defined(FQ8_SILU_MUL) || defined(FQ4_GATEUP_DUAL)
            result = ftype4(float4(result) * (gate / (1.0f + exp(-gate))));
        #endif
        #ifdef FQ8_PACK_SILU
            // Match the half rounding of the standalone pack before converting to E4M3.
            ((device uchar4*)out)[(long)gm * cst.outputDepthQuad + n4] =
                pack<metal_fp8_e4m3_format>(float4(result)).as_storage_type();
        #elif defined(FQ8_ROW_OUTPUT)
            out[(long)gm * cst.outputDepthQuad + n4] = result;
        #else
            out[n4 * outStride + gm] = result;
        #endif
        }
    };
    storeTile(cT0, mBase);
#if FQ8_M_MULT == 2
    if (hasM1) {
        storeTile(cT1, mBase + M);
    }
#endif
}
#endif // W_QUANT_4 || W_QUANT_8
#endif // USE_METAL_TENSOR_OPS
)metal");

#endif // MNN_METAL_ENABLED && MNN_METAL_FP8

#endif
