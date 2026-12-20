//
//  MetalHyperConnectionShader.hpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MetalHyperConnectionShader_hpp
#define MetalHyperConnectionShader_hpp

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

static constexpr const char* gHyperConnection = R"metal(
#include <metal_stdlib>
using namespace metal;

struct HyperConnectionParams {
    int streams;
    int hidden;
    int rank;
    int tokens;
    float epsilon;
    int has_inject;
};

// Unpadded rows can start at scalar alignment even when the next four values are valid.
inline float4 load_quad(const device ftype* address) {
    return float4(*reinterpret_cast<const device packed_ftype4*>(address));
}

inline void store_quad(device ftype* address, float4 value) {
    *reinterpret_cast<device packed_ftype4*>(address) = packed_ftype4(ftype4(value));
}

kernel void hyper_connection_norm(
    const device ftype* input [[buffer(0)]],
    const device ftype* gamma [[buffer(1)]],
    device ftype* output [[buffer(2)]],
    constant HyperConnectionParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int offset = (group.y * p.streams + group.x) * p.hidden;
    const int gammaOffset = group.x * p.hidden;
    const int quads = p.hidden / 4;
    const int tail = quads * 4;
    float sum = 0.0f;
    for (int c = tid; c < quads; c += HC_NORM_THREADS) {
        const float4 value = load_quad(input + offset + c * 4);
        sum += dot(value, value);
    }
    if (tid < uint(p.hidden - tail)) {
        const float value = float(input[offset + tail + tid]);
        sum += value * value;
    }
#ifdef HAS_SIMD_GROUP_REDUCE
    sum = simd_sum(sum);
#if HC_NORM_THREADS > 32
    threadgroup float partial[HC_NORM_THREADS / 32];
    if (tid % 32 == 0) {
        partial[tid / 32] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = partial[0];
    for (int i = 1; i < HC_NORM_THREADS / 32; ++i) {
        sum += partial[i];
    }
#endif
#else
    threadgroup float partial[HC_NORM_THREADS];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = HC_NORM_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = partial[0];
#endif
    const float inverse = rsqrt(sum / float(p.hidden) + p.epsilon);
    for (int c = tid; c < quads; c += HC_NORM_THREADS) {
        const int h = c * 4;
        const float4 value = load_quad(input + offset + h) * inverse * load_quad(gamma + gammaOffset + h);
        store_quad(output + offset + h, value);
    }
    if (tid < uint(p.hidden - tail)) {
        const int h = tail + tid;
        output[offset + h] = ftype(float(input[offset + h]) * inverse * float(gamma[gammaOffset + h]));
    }
}

kernel void hyper_connection_prepare(
    const device ftype* down [[buffer(0)]],
    device ftype* activated [[buffer(2)]],
    device ftype* injection [[buffer(3)]],
    constant HyperConnectionParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int width = p.rank + p.has_inject * p.streams;
    if (gid.x >= uint(width) || gid.y >= uint(p.tokens)) {
        return;
    }
    const float x = float(down[gid.y * width + gid.x]) / float(p.streams);
    if (gid.x < uint(p.rank)) {
        activated[gid.y * p.rank + gid.x] = ftype(x / (1.0f + exp(-x)));
    } else {
        injection[gid.y * p.streams + gid.x - p.rank] = ftype(2.0f / (1.0f + exp(-x)));
    }
}

kernel void hyper_connection_mix(
    const device ftype* normed [[buffer(0)]],
    const device ftype* logits [[buffer(1)]],
    device ftype* output [[buffer(2)]],
    constant HyperConnectionParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint((p.hidden - 1) / 4 + 1) || gid.y >= uint(p.tokens)) {
        return;
    }
    const int h = gid.x * 4;
    const int base = gid.y * p.streams * p.hidden;
    const int dst = gid.y * p.hidden + h;
    if (h <= p.hidden - 4) {
        float4 sum = 0.0f;
        for (int stream = 0; stream < p.streams; ++stream) {
            const int offset = base + stream * p.hidden + h;
            sum += load_quad(normed + offset) / (1.0f + exp(-load_quad(logits + offset)));
        }
        store_quad(output + dst, sum / float(p.streams));
    } else {
        for (int i = 0; i < p.hidden - h; ++i) {
            float sum = 0.0f;
            for (int stream = 0; stream < p.streams; ++stream) {
                const int offset = base + stream * p.hidden + h + i;
                sum += float(normed[offset]) / (1.0f + exp(-float(logits[offset])));
            }
            output[dst + i] = ftype(sum / float(p.streams));
        }
    }
}

kernel void hyper_connection_combine(
    const device ftype* residual [[buffer(0)]],
    const device ftype* block [[buffer(1)]],
    const device ftype* injection [[buffer(2)]],
    device ftype* output [[buffer(3)]],
    constant HyperConnectionParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int quads = (p.hidden - 1) / 4 + 1;
    if (gid.x >= uint(quads * p.streams) || gid.y >= uint(p.tokens)) {
        return;
    }
    const int stream = gid.x / quads;
    const int h = (gid.x % quads) * 4;
    const int group = gid.y * p.streams + stream;
    const int offset = group * p.hidden + h;
    const int blockOffset = gid.y * p.hidden + h;
    const float gate = float(injection[group]);
    if (h <= p.hidden - 4) {
        store_quad(output + offset, load_quad(residual + offset) + load_quad(block + blockOffset) * gate);
    } else {
        for (int i = 0; i < p.hidden - h; ++i) {
            output[offset + i] = ftype(float(residual[offset + i]) + float(block[blockOffset + i]) * gate);
        }
    }
}
)metal";

#endif
#endif
#endif
