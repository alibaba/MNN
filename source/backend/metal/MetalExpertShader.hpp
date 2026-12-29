//
//  MetalExpertShader.hpp
//  MNN
//
//  Created by MNN on 2026/12/18.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#ifndef MNN_METAL_EXPERT_SHADER_HPP
#define MNN_METAL_EXPERT_SHADER_HPP

#include "MetalShaderSource.hpp"

namespace MNN {
static inline MNN_METAL_SHADER(gTopKV2SmallRowSimdTemplate, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;

struct TopKParam {
    int4 size; // rowSize, k, numRows, pad
};

inline bool better(T aValue, int aIndex, T bValue, int bIndex) {
    if (bIndex < 0) {
        return true;
    }
    if (aIndex < 0) {
        return false;
    }
#ifdef SORT_DESC
    if (aValue > bValue) return true;
    if (aValue < bValue) return false;
#else
    if (aValue < bValue) return true;
    if (aValue > bValue) return false;
#endif
    return aIndex < bIndex;
}

kernel void topkv2(device T* outValue [[buffer(0)]],
                   device int* outIndex [[buffer(1)]],
                   const device T* inValue [[buffer(2)]],
                   constant TopKParam& p [[buffer(3)]],
                   uint3 tgp [[threadgroup_position_in_grid]],
                   uint tiisg [[thread_index_in_simdgroup]]) {
    const uint row = tgp.x;
    const int rowSize = p.size.x;
    const int k = p.size.y;
    const int numRows = p.size.z;
    if ((int)row >= numRows) {
        return;
    }
#ifdef IS_INT
    const T initWorst = (T)(2147483647);
    const T initBestWorst = (T)(-2147483648);
#else
    const T initWorst = T(INFINITY);
    const T initBestWorst = T(-INFINITY);
#endif
#ifdef SORT_DESC
    const T emptyVal = initBestWorst;
#else
    const T emptyVal = initWorst;
#endif
    const device T* rowIn = inValue + row * (uint)rowSize;
    thread T regVal[8];
    thread int regIdx[8];
    for (int j = 0; j < 8; ++j) {
        const int idx = (int)tiisg + j * 32;
        if (idx < rowSize) {
            regVal[j] = rowIn[idx];
            regIdx[j] = idx;
        } else {
            regVal[j] = emptyVal;
            regIdx[j] = -1;
        }
    }
    device T* rowOut = outValue + row * (uint)k;
    device int* rowIdx = outIndex + row * (uint)k;
    const int realK = min(k, rowSize);
    const int INF_IDX = 2147483647;
    for (int step = 0; step < realK; ++step) {
        T bestVal = emptyVal;
        int bestIdx = -1;
        int bestSlot = -1;
        for (int j = 0; j < 8; ++j) {
            if (regIdx[j] >= 0 && better(regVal[j], regIdx[j], bestVal, bestIdx)) {
                bestVal = regVal[j];
                bestIdx = regIdx[j];
                bestSlot = j;
            }
        }
#ifdef SORT_DESC
        const T sgBestVal = simd_max(bestVal);
#else
        const T sgBestVal = simd_min(bestVal);
#endif
        const int cand = (bestIdx >= 0 && bestVal == sgBestVal) ? bestIdx : INF_IDX;
        const int winIdx = simd_min(cand);
        if (bestIdx == winIdx && bestSlot >= 0) {
            regIdx[bestSlot] = -1;
            regVal[bestSlot] = emptyVal;
        }
        if (tiisg == 0) {
            rowOut[step] = sgBestVal;
            rowIdx[step] = winIdx;
        }
    }
}
)metal");

static inline MNN_METAL_SHADER(gIndexedLinearExpert, R"metal(
// Each dispatch reads one expert, or a batch of independently bound experts.
// The worklist maps each projection back to its original route row.
#if IDX_BATCH_SLOT
struct indexed_linear_batch_slot {
    const device uchar* weights;
    const device float2* scales;
    const device float* bias;
    int route;
    int _pad;
};

struct indexed_linear_batch_scales {
    static int lanes(int quadsPerBlock, int blockCount) {
#if WEIGHT_BITS == 4
        if (blockCount >= 16 && quadsPerBlock >= 8) {
            return 2;
        }
#endif
        return indexed_linear_lanes(quadsPerBlock);
    }
    static float2 load(const device float2* scales, ulong index, int laneInBlock, uint lane) {
        const float2 value = laneInBlock == 0 ? scales[index] : float2(0.0f);
        return simd_shuffle(value, ushort(lane - laneInBlock));
    }
};
using indexed_expert_scales = indexed_linear_batch_scales;
#else
using indexed_expert_scales = indexed_linear_scales;
#endif

// NC4HW4 interleaves tokens within each group of four channels.
inline const device ftype* indexed_expert_row(const device ftype* input, constant indexed_linear_params& p,
                                              int route) {
    const int sourceRow = p.inputMode == 0 ? route / p.topK : route;
    return input + (p.xC4 ? ulong(sourceRow) * 4 : ulong(sourceRow) * p.inputChannels);
}

kernel void indexed_expert_gemv(const device ftype* input [[buffer(0)]],
                                const device int* ids [[buffer(1)]],
                                device ftype* output [[buffer(2)]],
                                constant indexed_linear_params& p [[buffer(3)]],
                                const device uchar* weights [[buffer(4)]],
                                const device float2* scales [[buffer(5)]],
                                const device float* bias [[buffer(6)]],
                                const device int* worklist [[buffer(8)]],
                                uint3 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    const int route = int(worklist[group.y]);
    const int firstOutput = (int(group.x) * 4 + int(simdgroup)) * 4;
    const int resultChannels = p.outputChannels / (FUSE_SILU_MUL ? 2 : 1);
    if (route >= p.routes || firstOutput >= resultChannels) {
        return;
    }
    indexed_linear_gemv_row(indexed_expert_row(input, p, route), p.xC4 ? p.tokens : 1,
                            output, p, weights, bias, route, 0, firstOutput, lane);
}

#if WEIGHT_BITS == 4 || WEIGHT_BITS == 8
kernel void indexed_expert_gemv_packed(const device ftype* input [[buffer(0)]],
                                       const device int* ids [[buffer(1)]],
                                       device ftype* output [[buffer(2)]],
                                       constant indexed_linear_params& p [[buffer(3)]],
#if IDX_BATCH_SLOT
                                       const device indexed_linear_batch_slot* batchSlots [[buffer(4)]],
#else
                                       const device uchar* weights [[buffer(4)]],
                                       const device float2* scales [[buffer(5)]],
                                       const device float* bias [[buffer(6)]],
                                       const device int* worklist [[buffer(8)]],
#endif
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint simdgroup [[simdgroup_index_in_threadgroup]]) {
#if IDX_BATCH_SLOT
    const device indexed_linear_batch_slot& bslot = batchSlots[group.y];
    const device uchar* weights = bslot.weights;
    const device float2* scales = bslot.scales;
    const device float* bias = bslot.bias;
    const int route = bslot.route;
#else
    const int route = int(worklist[group.y]);
#endif
    const int firstResult = (int(group.x) * 2 + int(simdgroup)) * 4;
    const int resultChannels = p.outputChannels / (FUSE_SILU_MUL ? 2 : 1);
    if (route >= p.routes || firstResult >= resultChannels) {
        return;
    }
    indexed_linear_packed_row<indexed_expert_scales>(indexed_expert_row(input, p, route), p.xC4 ? p.tokens : 1,
                                                    output, p, weights, scales, bias, route, 0, firstResult, lane);
}
#endif

kernel void indexed_expert_gemv_rw(const device ftype* input [[buffer(0)]],
                                   const device int* ids [[buffer(1)]],
                                   device ftype* output [[buffer(2)]],
                                   constant indexed_linear_params& p [[buffer(3)]],
#if IDX_BATCH_SLOT
                                   const device indexed_linear_batch_slot* batchSlots [[buffer(4)]],
#else
                                   const device uchar* weights [[buffer(4)]],
                                   const device float2* scales [[buffer(5)]],
                                   const device float* bias [[buffer(6)]],
#endif
                                   const device ftype* routeWeights [[buffer(7)]],
#if !IDX_BATCH_SLOT
                                   const device int* worklist [[buffer(8)]],
#endif
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simdgroup [[simdgroup_index_in_threadgroup]]) {
#if IDX_BATCH_SLOT
    const device indexed_linear_batch_slot& bslot = batchSlots[group.y];
    const device uchar* weights = bslot.weights;
    const device float2* scales = bslot.scales;
    const device float* bias = bslot.bias;
    const int route = bslot.route;
#else
    const int route = int(worklist[group.y]);
#endif
    const int firstResult = (int(group.x) * 2 + int(simdgroup)) * 4;
    if (route >= p.routes || firstResult >= p.outputChannels) {
        return;
    }
    // The reduction after the last wave applies the route weights.
    const device ftype* row = input + ulong(route) * p.inputChannels;
    const float4 projection = indexed_linear_projection<indexed_expert_scales>(row, p, weights, scales,
                                                                              0, firstResult, lane);
    if (lane == 0) {
        for (int o = 0; o < 4; ++o) {
            const int c = firstResult + o;
            if (c < p.outputChannels) {
                output[ulong(route) * p.outputChannels + c] = ftype(projection[o] + bias[c]);
            }
        }
    }
}

#if !IDX_BATCH_SLOT && (WEIGHT_BITS == 4 || WEIGHT_BITS == 8)
// 2-route weight-sharing kernel for gate_up (scalar accumulators to avoid array spilling).
kernel void indexed_linear_slot_m4_packed(const device ftype* input [[buffer(0)]],
                                          const device int* ids [[buffer(1)]],
                                          device ftype* output [[buffer(2)]],
                                          constant indexed_linear_params& p [[buffer(3)]],
                                          const device uchar* weights [[buffer(4)]],
                                          const device float2* scales [[buffer(5)]],
                                          const device float* bias [[buffer(6)]],
                                          const device int* worklist [[buffer(8)]],
                                          constant int& routeCount [[buffer(9)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    const int baseIdx = int(group.y) * 2;
    const int firstResult = (int(group.x) * 2 + int(simdgroup)) * 4;
    const int resultChannels = p.outputChannels / (FUSE_SILU_MUL ? 2 : 1);
    const int resultQuads = (resultChannels + 3) / 4;
    const int inputQuads = (p.inputChannels + 3) / 4;
    const bool alignedInput = (p.inputChannels % 4) == 0;
    if (baseIdx >= routeCount || firstResult >= resultChannels) {
        return;
    }
    const int r0 = worklist[baseIdx];
    const int r1 = (baseIdx + 1 < routeCount) ? worklist[baseIdx + 1] : -1;
    const bool v0 = (r0 >= 0 && r0 < p.routes);
    const bool v1 = (r1 >= 0 && r1 < p.routes);
    if (!v0 && !v1) {
        return;
    }
    const int sr0 = v0 ? (p.inputMode == 0 ? r0 / p.topK : r0) : (p.inputMode == 0 ? r1 / p.topK : r1);
    const int sr1 = v1 ? (p.inputMode == 0 ? r1 / p.topK : r1) : sr0;
    const uint rowStride = p.xC4 ? uint(p.tokens) : 1u;
    const device ftype4* row0 = p.xC4 ? reinterpret_cast<const device ftype4*>(input) + uint(sr0)
                                      : reinterpret_cast<const device ftype4*>(input + ulong(sr0) * p.inputChannels);
    const device ftype4* row1 = p.xC4 ? reinterpret_cast<const device ftype4*>(input) + uint(sr1)
                                      : reinterpret_cast<const device ftype4*>(input + ulong(sr1) * p.inputChannels);
#if WEIGHT_BITS == 4
    const device ushort4* bank = reinterpret_cast<const device ushort4*>(weights);
#if FUSE_SILU_MUL
    const device ushort4* upBank = bank + resultQuads * inputQuads;
#endif
#else
    const device indexed_char4x4* bank = reinterpret_cast<const device indexed_char4x4*>(weights);
#if FUSE_SILU_MUL
    const device indexed_char4x4* upBank = bank + resultQuads * inputQuads;
#endif
#endif
    const int quad = firstResult / 4;
    const uint tileBase = uint(quad) * uint(inputQuads);
    float4 gSum0 = 0.0f, gSum1 = 0.0f;
#if FUSE_SILU_MUL
    float4 uSum0 = 0.0f, uSum1 = 0.0f;
#endif
    const int quadsPerBlock = p.blockSize / 4;
    const int lanesPerBlock = indexed_linear_lanes(quadsPerBlock);
    const int blocksInFlight = 32 / lanesPerBlock;
    const int laneInBlock = int(lane) % lanesPerBlock;
    const int blockSlot = int(lane) / lanesPerBlock;
    for (int block = blockSlot; block < p.blockCount; block += blocksInFlight) {
        const int blockInputEnd = min((block + 1) * p.blockSize, p.inputChannels);
        const int zEnd = min((block + 1) * quadsPerBlock, (blockInputEnd + 3) / 4);
        float4 gRaw0 = 0.0f, gRaw1 = 0.0f;
#if FUSE_SILU_MUL
        float4 uRaw0 = 0.0f, uRaw1 = 0.0f;
#endif
        float inSum0 = 0.0f, inSum1 = 0.0f;
        for (int z = block * quadsPerBlock + laneInBlock; z < zEnd; z += lanesPerBlock) {
            float4 x0, x1;
            if (alignedInput) {
                x0 = float4(row0[uint(z) * rowStride]);
                x1 = float4(row1[uint(z) * rowStride]);
            } else {
                const int c = z * 4;
                const ulong b0 = ulong(sr0) * p.inputChannels + c;
                const ulong b1 = ulong(sr1) * p.inputChannels + c;
                x0 = float4(c < p.inputChannels ? float(input[b0]) : 0.0f,
                            c + 1 < p.inputChannels ? float(input[b0 + 1]) : 0.0f,
                            c + 2 < p.inputChannels ? float(input[b0 + 2]) : 0.0f,
                            c + 3 < p.inputChannels ? float(input[b0 + 3]) : 0.0f);
                x1 = float4(c < p.inputChannels ? float(input[b1]) : 0.0f,
                            c + 1 < p.inputChannels ? float(input[b1 + 1]) : 0.0f,
                            c + 2 < p.inputChannels ? float(input[b1 + 2]) : 0.0f,
                            c + 3 < p.inputChannels ? float(input[b1 + 3]) : 0.0f);
            }
            inSum0 += dot(x0, float4(1.0f));
            inSum1 += dot(x1, float4(1.0f));
#if WEIGHT_BITS == 4
            const ushort4 gw = bank[tileBase + uint(z)];
            const float4 gw0 = float4(gw & ushort4(0x00F0u));
            const float4 gw1 = float4(gw & ushort4(0x000Fu));
            const float4 gw2 = float4(gw & ushort4(0xF000u));
            const float4 gw3 = float4(gw & ushort4(0x0F00u));
            const float4 in0_0 = x0.xxxx * (1.0f / 16.0f), in2_0 = x0.zzzz * (1.0f / 4096.0f), in3_0 = x0.wwww * (1.0f / 256.0f);
            const float4 in0_1 = x1.xxxx * (1.0f / 16.0f), in2_1 = x1.zzzz * (1.0f / 4096.0f), in3_1 = x1.wwww * (1.0f / 256.0f);
            gRaw0 += in0_0 * gw0 + x0.yyyy * gw1 + in2_0 * gw2 + in3_0 * gw3;
            gRaw1 += in0_1 * gw0 + x1.yyyy * gw1 + in2_1 * gw2 + in3_1 * gw3;
#if FUSE_SILU_MUL
            const ushort4 uw = upBank[tileBase + uint(z)];
            const float4 uw0 = float4(uw & ushort4(0x00F0u));
            const float4 uw1 = float4(uw & ushort4(0x000Fu));
            const float4 uw2 = float4(uw & ushort4(0xF000u));
            const float4 uw3 = float4(uw & ushort4(0x0F00u));
            uRaw0 += in0_0 * uw0 + x0.yyyy * uw1 + in2_0 * uw2 + in3_0 * uw3;
            uRaw1 += in0_1 * uw0 + x1.yyyy * uw1 + in2_1 * uw2 + in3_1 * uw3;
#endif
#else
            const indexed_char4x4 gw = bank[tileBase + uint(z)];
            gRaw0 += float4(dot(x0, float4(gw.rows[0])), dot(x0, float4(gw.rows[1])),
                            dot(x0, float4(gw.rows[2])), dot(x0, float4(gw.rows[3])));
            gRaw1 += float4(dot(x1, float4(gw.rows[0])), dot(x1, float4(gw.rows[1])),
                            dot(x1, float4(gw.rows[2])), dot(x1, float4(gw.rows[3])));
#if FUSE_SILU_MUL
            const indexed_char4x4 uw = upBank[tileBase + uint(z)];
            uRaw0 += float4(dot(x0, float4(uw.rows[0])), dot(x0, float4(uw.rows[1])),
                            dot(x0, float4(uw.rows[2])), dot(x0, float4(uw.rows[3])));
            uRaw1 += float4(dot(x1, float4(uw.rows[0])), dot(x1, float4(uw.rows[1])),
                            dot(x1, float4(uw.rows[2])), dot(x1, float4(uw.rows[3])));
#endif
#endif
        }
        float4 scale = 0.0f, offset = 0.0f;
#if FUSE_SILU_MUL
        float4 upScale = 0.0f, upOffset = 0.0f;
#endif
        if (laneInBlock == 0) {
            for (int o = 0; o < 4; ++o) {
                if (firstResult + o >= resultChannels) {
                    break;
                }
#if FUSE_SILU_MUL
                const int channel = (firstResult + o) * 2;
                const uint gateIndex = uint(channel) * uint(p.blockCount) + uint(block);
                const uint upIndex = gateIndex + uint(p.blockCount);
                const float2 gs = scales[gateIndex];
                const float2 us = scales[upIndex];
                scale[o] = gs.x;
                offset[o] = gs.y;
                upScale[o] = us.x;
                upOffset[o] = us.y;
#else
                const uint index = uint(firstResult + o) * uint(p.blockCount) + uint(block);
                const float2 gs = scales[index];
                scale[o] = gs.x;
                offset[o] = gs.y;
#endif
            }
        }
        const ushort srcLane = ushort(blockSlot * lanesPerBlock);
        scale = simd_shuffle(scale, srcLane);
        offset = simd_shuffle(offset, srcLane);
#if FUSE_SILU_MUL
        upScale = simd_shuffle(upScale, srcLane);
        upOffset = simd_shuffle(upOffset, srcLane);
#endif
#if WEIGHT_BITS == 4
        offset -= 8.0f * scale;
#if FUSE_SILU_MUL
        upOffset -= 8.0f * upScale;
#endif
#endif
        gSum0 += gRaw0 * scale + inSum0 * offset;
        gSum1 += gRaw1 * scale + inSum1 * offset;
#if FUSE_SILU_MUL
        uSum0 += uRaw0 * upScale + inSum0 * upOffset;
        uSum1 += uRaw1 * upScale + inSum1 * upOffset;
#endif
    }
    gSum0 = float4(simd_sum(gSum0.x), simd_sum(gSum0.y), simd_sum(gSum0.z), simd_sum(gSum0.w));
    gSum1 = float4(simd_sum(gSum1.x), simd_sum(gSum1.y), simd_sum(gSum1.z), simd_sum(gSum1.w));
#if FUSE_SILU_MUL
    uSum0 = float4(simd_sum(uSum0.x), simd_sum(uSum0.y), simd_sum(uSum0.z), simd_sum(uSum0.w));
    uSum1 = float4(simd_sum(uSum1.x), simd_sum(uSum1.y), simd_sum(uSum1.z), simd_sum(uSum1.w));
#endif
    if (lane == 0) {
        for (int o = 0; o < 4; ++o) {
            const int resultChannel = firstResult + o;
            if (resultChannel >= resultChannels) {
                break;
            }
            const int weightChannel = FUSE_SILU_MUL ? resultChannel * 2 : resultChannel;
            const float gBias = bias[weightChannel];
#if FUSE_SILU_MUL
            const float uBias = bias[weightChannel + 1];
            if (v0) {
                output[ulong(r0) * resultChannels + resultChannel] = indexed_linear_swiglu(gSum0[o] + gBias, uSum0[o] + uBias);
            }
            if (v1) {
                output[ulong(r1) * resultChannels + resultChannel] = indexed_linear_swiglu(gSum1[o] + gBias, uSum1[o] + uBias);
            }
#else
            if (v0) {
                output[ulong(r0) * resultChannels + resultChannel] = ftype(gSum0[o] + gBias);
            }
            if (v1) {
                output[ulong(r1) * resultChannels + resultChannel] = ftype(gSum1[o] + gBias);
            }
#endif
        }
    }
}

// 4-route weight-sharing kernel for down projection (pure scalar registers, zero array spilling).
kernel void indexed_linear_slot_m4_rw(const device ftype* input [[buffer(0)]],
                                      const device int* ids [[buffer(1)]],
                                      device ftype* output [[buffer(2)]],
                                      constant indexed_linear_params& p [[buffer(3)]],
                                      const device uchar* weights [[buffer(4)]],
                                      const device float2* scales [[buffer(5)]],
                                      const device float* bias [[buffer(6)]],
                                      const device ftype* routeWeights [[buffer(7)]],
                                      const device int* worklist [[buffer(8)]],
                                      constant int& routeCount [[buffer(9)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    const int baseIdx = int(group.y) * 4;
    const int firstResult = (int(group.x) * 2 + int(simdgroup)) * 4;
    const int resultChannels = p.outputChannels;
    const int inputQuads = (p.inputChannels + 3) / 4;
    const bool alignedInput = (p.inputChannels % 4) == 0;
    if (baseIdx >= routeCount || firstResult >= resultChannels) {
        return;
    }
    const int r0 = worklist[baseIdx];
    const int r1 = (baseIdx + 1 < routeCount) ? worklist[baseIdx + 1] : -1;
    const int r2 = (baseIdx + 2 < routeCount) ? worklist[baseIdx + 2] : -1;
    const int r3 = (baseIdx + 3 < routeCount) ? worklist[baseIdx + 3] : -1;
    const bool v0 = (r0 >= 0 && r0 < p.routes);
    const bool v1 = (r1 >= 0 && r1 < p.routes);
    const bool v2 = (r2 >= 0 && r2 < p.routes);
    const bool v3 = (r3 >= 0 && r3 < p.routes);
    if (!v0 && !v1 && !v2 && !v3) {
        return;
    }
    const int s0 = v0 ? r0 : (v1 ? r1 : (v2 ? r2 : r3));
    const int s1 = v1 ? r1 : s0;
    const int s2 = v2 ? r2 : s0;
    const int s3 = v3 ? r3 : s0;
    const device ftype* raw0 = input + ulong(s0) * p.inputChannels;
    const device ftype* raw1 = input + ulong(s1) * p.inputChannels;
    const device ftype* raw2 = input + ulong(s2) * p.inputChannels;
    const device ftype* raw3 = input + ulong(s3) * p.inputChannels;
    const device ftype4* row0 = reinterpret_cast<const device ftype4*>(raw0);
    const device ftype4* row1 = reinterpret_cast<const device ftype4*>(raw1);
    const device ftype4* row2 = reinterpret_cast<const device ftype4*>(raw2);
    const device ftype4* row3 = reinterpret_cast<const device ftype4*>(raw3);
#if WEIGHT_BITS == 4
    const device ushort4* bank = reinterpret_cast<const device ushort4*>(weights);
#else
    const device indexed_char4x4* bank = reinterpret_cast<const device indexed_char4x4*>(weights);
#endif
    const int quad = firstResult / 4;
    const uint tileBase = uint(quad) * uint(inputQuads);
    float4 sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const int quadsPerBlock = p.blockSize / 4;
    const int lanesPerBlock = indexed_linear_lanes(quadsPerBlock);
    const int blocksInFlight = 32 / lanesPerBlock;
    const int laneInBlock = int(lane) % lanesPerBlock;
    const int blockSlot = int(lane) / lanesPerBlock;
    for (int block = blockSlot; block < p.blockCount; block += blocksInFlight) {
        const int blockInputEnd = min((block + 1) * p.blockSize, p.inputChannels);
        const int zEnd = min((block + 1) * quadsPerBlock, (blockInputEnd + 3) / 4);
        float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float inSum0 = 0.0f, inSum1 = 0.0f, inSum2 = 0.0f, inSum3 = 0.0f;
        for (int z = block * quadsPerBlock + laneInBlock; z < zEnd; z += lanesPerBlock) {
            float4 x0, x1, x2, x3;
            if (alignedInput) {
                x0 = float4(row0[z]);
                x1 = float4(row1[z]);
                x2 = float4(row2[z]);
                x3 = float4(row3[z]);
            } else {
                const int c = z * 4;
                x0 = float4(c < p.inputChannels ? float(raw0[c]) : 0.0f,
                            c + 1 < p.inputChannels ? float(raw0[c + 1]) : 0.0f,
                            c + 2 < p.inputChannels ? float(raw0[c + 2]) : 0.0f,
                            c + 3 < p.inputChannels ? float(raw0[c + 3]) : 0.0f);
                x1 = float4(c < p.inputChannels ? float(raw1[c]) : 0.0f,
                            c + 1 < p.inputChannels ? float(raw1[c + 1]) : 0.0f,
                            c + 2 < p.inputChannels ? float(raw1[c + 2]) : 0.0f,
                            c + 3 < p.inputChannels ? float(raw1[c + 3]) : 0.0f);
                x2 = float4(c < p.inputChannels ? float(raw2[c]) : 0.0f,
                            c + 1 < p.inputChannels ? float(raw2[c + 1]) : 0.0f,
                            c + 2 < p.inputChannels ? float(raw2[c + 2]) : 0.0f,
                            c + 3 < p.inputChannels ? float(raw2[c + 3]) : 0.0f);
                x3 = float4(c < p.inputChannels ? float(raw3[c]) : 0.0f,
                            c + 1 < p.inputChannels ? float(raw3[c + 1]) : 0.0f,
                            c + 2 < p.inputChannels ? float(raw3[c + 2]) : 0.0f,
                            c + 3 < p.inputChannels ? float(raw3[c + 3]) : 0.0f);
            }
            inSum0 += dot(x0, float4(1.0f));
            inSum1 += dot(x1, float4(1.0f));
            inSum2 += dot(x2, float4(1.0f));
            inSum3 += dot(x3, float4(1.0f));
#if WEIGHT_BITS == 4
            const ushort4 gw = bank[tileBase + uint(z)];
            const float4 gw0 = float4(gw & ushort4(0x00F0u));
            const float4 gw1 = float4(gw & ushort4(0x000Fu));
            const float4 gw2 = float4(gw & ushort4(0xF000u));
            const float4 gw3 = float4(gw & ushort4(0x0F00u));
            acc0 += (x0.xxxx * (1.0f / 16.0f)) * gw0 + x0.yyyy * gw1 + (x0.zzzz * (1.0f / 4096.0f)) * gw2 + (x0.wwww * (1.0f / 256.0f)) * gw3;
            acc1 += (x1.xxxx * (1.0f / 16.0f)) * gw0 + x1.yyyy * gw1 + (x1.zzzz * (1.0f / 4096.0f)) * gw2 + (x1.wwww * (1.0f / 256.0f)) * gw3;
            acc2 += (x2.xxxx * (1.0f / 16.0f)) * gw0 + x2.yyyy * gw1 + (x2.zzzz * (1.0f / 4096.0f)) * gw2 + (x2.wwww * (1.0f / 256.0f)) * gw3;
            acc3 += (x3.xxxx * (1.0f / 16.0f)) * gw0 + x3.yyyy * gw1 + (x3.zzzz * (1.0f / 4096.0f)) * gw2 + (x3.wwww * (1.0f / 256.0f)) * gw3;
#else
            const indexed_char4x4 gw = bank[tileBase + uint(z)];
            acc0 += float4(dot(x0, float4(gw.rows[0])), dot(x0, float4(gw.rows[1])),
                           dot(x0, float4(gw.rows[2])), dot(x0, float4(gw.rows[3])));
            acc1 += float4(dot(x1, float4(gw.rows[0])), dot(x1, float4(gw.rows[1])),
                           dot(x1, float4(gw.rows[2])), dot(x1, float4(gw.rows[3])));
            acc2 += float4(dot(x2, float4(gw.rows[0])), dot(x2, float4(gw.rows[1])),
                           dot(x2, float4(gw.rows[2])), dot(x2, float4(gw.rows[3])));
            acc3 += float4(dot(x3, float4(gw.rows[0])), dot(x3, float4(gw.rows[1])),
                           dot(x3, float4(gw.rows[2])), dot(x3, float4(gw.rows[3])));
#endif
        }
        float4 scale = 0.0f, offset = 0.0f;
        if (laneInBlock == 0) {
            for (int o = 0; o < 4; ++o) {
                if (firstResult + o >= resultChannels) {
                    break;
                }
                const uint index = uint(firstResult + o) * uint(p.blockCount) + uint(block);
                const float2 gs = scales[index];
                scale[o] = gs.x;
                offset[o] = gs.y;
            }
        }
        const ushort srcLane = ushort(blockSlot * lanesPerBlock);
        scale = simd_shuffle(scale, srcLane);
        offset = simd_shuffle(offset, srcLane);
#if WEIGHT_BITS == 4
        offset -= 8.0f * scale;
#endif
        sum0 += acc0 * scale + inSum0 * offset;
        sum1 += acc1 * scale + inSum1 * offset;
        sum2 += acc2 * scale + inSum2 * offset;
        sum3 += acc3 * scale + inSum3 * offset;
    }
    sum0 = float4(simd_sum(sum0.x), simd_sum(sum0.y), simd_sum(sum0.z), simd_sum(sum0.w));
    sum1 = float4(simd_sum(sum1.x), simd_sum(sum1.y), simd_sum(sum1.z), simd_sum(sum1.w));
    sum2 = float4(simd_sum(sum2.x), simd_sum(sum2.y), simd_sum(sum2.z), simd_sum(sum2.w));
    sum3 = float4(simd_sum(sum3.x), simd_sum(sum3.y), simd_sum(sum3.z), simd_sum(sum3.w));
    if (lane == 0) {
        for (int o = 0; o < 4; ++o) {
            const int c = firstResult + o;
            if (c >= resultChannels) {
                break;
            }
            const float b = bias[c];
            if (v0) output[ulong(r0) * resultChannels + c] = ftype(sum0[o] + b);
            if (v1) output[ulong(r1) * resultChannels + c] = ftype(sum1[o] + b);
            if (v2) output[ulong(r2) * resultChannels + c] = ftype(sum2[o] + b);
            if (v3) output[ulong(r3) * resultChannels + c] = ftype(sum3[o] + b);
        }
    }
}
#endif

)metal");
} // namespace MNN
#endif
