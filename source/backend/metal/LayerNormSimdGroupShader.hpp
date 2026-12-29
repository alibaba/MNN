//
//  layerNormSimdGroupShader.hpp
//  MNN
//
//  Created by MNN on b'2024/12/30'.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#if MNN_METAL_ENABLED

#include "MetalShaderSource.hpp"

static inline MNN_METAL_SHADER(gLayerNormSgReduce, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef LN_FP8_OUTPUT
#include <metal_tensor>
#define LN_RMS_OUT4 uchar4
#define binary_layernorm_c4_rms_sg binary_layernorm_c4_rms_fp8_sg
#define binary_layernorm_c4_rms_row_sg binary_layernorm_c4_rms_row_fp8_sg)metal", "#if 0") R"metal(
#else
#define LN_RMS_OUT4 ftype4
#endif
using namespace metal;
struct layernorm_constants {
    int inside;
    int outside;
    float eps;
    int has_gamma_beta;
};

#define SIMD_GROUP_WIDTH 32
#define CONV_UNROLL (4)
#define CONV_UNROLL_L (8)

kernel void layernorm_in_all_sg(const device ftype *in       [[buffer(0)]],
                         device ftype *out            [[buffer(1)]],
                         constant layernorm_constants& cst  [[buffer(2)]],
                         const device float *gamma    [[buffer(3)]],
                         const device float *beta     [[buffer(4)]],
                         uint3  gid  [[threadgroup_position_in_grid]],
                         uint  tiisg[[thread_index_in_simdgroup]],
                         uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    if ((int)gid.y >= cst.outside) {
        return;
    }
    auto in_data = in + gid.y * cst.inside;
    auto out_data = out + gid.y * cst.inside;

    float mean;
    float sum = 0.0f;
    float square_sum = 0.0f;

    for(int i = tiisg; i < cst.inside; i+=SIMD_GROUP_WIDTH) {
        sum += in_data[i];
    }
    sum = simd_sum(sum);
    mean = sum / cst.inside;

    for(int i = tiisg; i < cst.inside; i+=SIMD_GROUP_WIDTH) {
        float dis = (in_data[i] - mean);
        square_sum += dis * dis;
    }
    square_sum = simd_sum(square_sum);
    float var = 1.0 / sqrt(square_sum / cst.inside + cst.eps);

    for(int i = tiisg; i < cst.inside; i+=SIMD_GROUP_WIDTH) {
        float norm = var * ((float)in_data[i] - mean);
        if(cst.has_gamma_beta) {
            out_data[i] = (ftype)(norm * gamma[i] + beta[i]);
        } else {
            out_data[i] = (ftype)(norm);
        }
    }
}

kernel void layernorm_in_all_rms_sg(const device ftype *in       [[buffer(0)]],
                            device ftype *out            [[buffer(1)]],
                            constant layernorm_constants& cst  [[buffer(2)]],
                            const device float *gamma    [[buffer(3)]],
                            const device float *beta     [[buffer(4)]],
                            uint3  gid  [[threadgroup_position_in_grid]],
                            uint  tiisg[[thread_index_in_simdgroup]],
                            uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    if ((int)gid.y >= cst.outside) {
        return;
    }
    auto in_data = in + gid.y * cst.inside;
    auto out_data = out + gid.y * cst.inside;

    float square_sum = 0.0f;

    for(int i = tiisg; i < cst.inside; i+=SIMD_GROUP_WIDTH) {
        float dis = in_data[i];
        square_sum += dis * dis;
    }

    square_sum = simd_sum(square_sum);
    float var = 1.0 / sqrt(square_sum / cst.inside + cst.eps);

    for(int i = tiisg; i < cst.inside; i+=SIMD_GROUP_WIDTH) {

        float norm = var * ((float)in_data[i]);
        if(cst.has_gamma_beta) {
            out_data[i] = (ftype)(norm * gamma[i] + beta[i]);
        } else {
            out_data[i] = (ftype)(norm);
        }
    }
}

kernel void layernorm_x1_sg(const device ftype *in       [[buffer(0)]],
                         device ftype *out            [[buffer(1)]],
                         constant layernorm_constants& cst  [[buffer(2)]],
                         const device float *gamma    [[buffer(3)]],
                         const device float *beta     [[buffer(4)]],
                         uint3  gid  [[threadgroup_position_in_grid]],
                         uint  tiisg[[thread_index_in_simdgroup]],
                         uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    if ((int)gid.x >= cst.inside || (int)gid.y >= cst.outside) {
        return;
    }
    auto in_data = in + gid.y * cst.inside;
    auto out_data = out + gid.y * cst.inside;

    float mean;
    float sum = 0.0f;
    float square_sum = 0.0f;

    for(int i = tiisg; i < cst.inside; i+=SIMD_GROUP_WIDTH) {
        sum += in_data[i];
    }
    sum = simd_sum(sum);
    mean = sum / cst.inside;

    for(int i = tiisg; i < cst.inside; i+=SIMD_GROUP_WIDTH) {
        float dis = (in_data[i] - mean);
        square_sum += dis * dis;
    }
    square_sum = simd_sum(square_sum);

    if(tiisg == 0) {
        float var = 1.0 / sqrt(square_sum / cst.inside + cst.eps);

        float norm = var * ((float)in_data[gid.x] - mean);
        if(cst.has_gamma_beta) {
            out_data[gid.x] = (ftype)(norm * gamma[gid.x] + beta[gid.x]);
        } else {
            out_data[gid.x] = (ftype)(norm);
        }
    }
}

kernel void layernorm_x4_sg(const device ftype4 *in       [[buffer(0)]],
                         device ftype4 *out            [[buffer(1)]],
                         constant layernorm_constants& cst  [[buffer(2)]],
                         const device float4 *gamma    [[buffer(3)]],
                         const device float4 *beta     [[buffer(4)]],
                         uint3  gid  [[threadgroup_position_in_grid]],
                         uint  tiisg[[thread_index_in_simdgroup]],
                         uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    if ((int)gid.x >= cst.inside/4 || (int)gid.y >= cst.outside) {
        return;
    }
    auto in_data = in + gid.y * cst.inside/4;
    auto out_data = out + gid.y * cst.inside/4;

    float mean;
    float sum = 0.0f;
    float square_sum = 0.0f;

    for(int i = tiisg; i < cst.inside/4; i+=SIMD_GROUP_WIDTH) {
        sum += in_data[i].x;
        sum += in_data[i].y;
        sum += in_data[i].z;
        sum += in_data[i].w;
    }
    sum = simd_sum(sum);
    mean = sum / cst.inside;

    for(int i = tiisg; i < cst.inside/4; i+=SIMD_GROUP_WIDTH) {
        float dis = (in_data[i].x - mean);
        square_sum += dis * dis;
        dis = (in_data[i].y - mean);
        square_sum += dis * dis;
        dis = (in_data[i].z - mean);
        square_sum += dis * dis;
        dis = (in_data[i].w - mean);
        square_sum += dis * dis;
    }
    square_sum = simd_sum(square_sum);

    if(tiisg == 0) {
        float var = 1.0 / sqrt(square_sum / cst.inside + cst.eps);

        float4 norm = var * ((float4)in_data[gid.x] - mean);
        if(cst.has_gamma_beta) {
            out_data[gid.x] = (ftype4)(norm * gamma[gid.x] + beta[gid.x]);
        } else {
            out_data[gid.x] = (ftype4)(norm);
        }
    }
}


kernel void layernorm_x1_rms_sg(const device ftype *in       [[buffer(0)]],
                            device ftype *out            [[buffer(1)]],
                            constant layernorm_constants& cst  [[buffer(2)]],
                            const device float *gamma    [[buffer(3)]],
                            const device float *beta     [[buffer(4)]],
                            uint3  gid  [[threadgroup_position_in_grid]],
                            uint  tiisg[[thread_index_in_simdgroup]],
                            uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    if ((int)gid.x >= cst.inside || (int)gid.y >= cst.outside) {
        return;
    }
    auto in_data = in + gid.y * cst.inside;
    auto out_data = out + gid.y * cst.inside;

    float square_sum = 0.0f;

    for(int i = tiisg; i < cst.inside; i+=SIMD_GROUP_WIDTH) {
        float dis = in_data[i];
        square_sum += dis * dis;
    }

    square_sum = simd_sum(square_sum);

    if(tiisg == 0) {
        float var = 1.0 / sqrt(square_sum / cst.inside + cst.eps);

        float norm = var * ((float)in_data[gid.x]);
        if(cst.has_gamma_beta) {
            out_data[gid.x] = (ftype)(norm * gamma[gid.x] + beta[gid.x]);
        } else {
            out_data[gid.x] = (ftype)(norm);
        }
    }
}

kernel void layernorm_x4_rms_sg(const device ftype4 *in       [[buffer(0)]],
                             device ftype4 *out            [[buffer(1)]],
                             constant layernorm_constants& cst  [[buffer(2)]],
                             const device float4 *gamma    [[buffer(3)]],
                             const device float4 *beta     [[buffer(4)]],
                             uint3  gid  [[threadgroup_position_in_grid]],
                             uint  tiisg[[thread_index_in_simdgroup]],
                             uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    if ((int)gid.x >= cst.inside/4 || (int)gid.y >= cst.outside) {
        return;
    }

    int in_idx = gid.x;
    int out_idx = gid.y;

    auto in_data = in + out_idx * cst.inside/4;
    auto out_data = out + out_idx * cst.inside/4;

    float4 square_sum = 0.0f;
    float square_sum_all = 0.0f;
    for(int i = tiisg; i < cst.inside/4; i+=SIMD_GROUP_WIDTH) {
        float4 data = float4(in_data[i]);
        square_sum += data * data;
    }
    square_sum_all += (square_sum[0] + square_sum[1] + square_sum[2] + square_sum[3]);
    square_sum_all = simd_sum(square_sum_all);

    if(tiisg == 0) {
        float var = 1.0 / sqrt(square_sum_all / cst.inside + cst.eps);

        float4 norm = var * ((float4)in_data[in_idx]);
        if(cst.has_gamma_beta) {
            out_data[in_idx] = (ftype4)(norm * gamma[in_idx] + beta[in_idx]);
        } else {
            out_data[in_idx] = (ftype4)(norm);
        }
    }
}

kernel void binary_layernorm_x4_sg(const device ftype4 *in0       [[buffer(0)]],
                         const device ftype4 *in1            [[buffer(1)]],
                         device ftype4 *out0            [[buffer(2)]],
                         device ftype4 *out1            [[buffer(3)]],
                         constant layernorm_constants& cst  [[buffer(4)]],
                         const device float4 *gamma    [[buffer(5)]],
                         const device float4 *beta     [[buffer(6)]],
                         uint3  gid  [[threadgroup_position_in_grid]],
                         uint  tiisg[[thread_index_in_simdgroup]],
                         uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    if ((int)gid.y >= cst.outside) {
        return;
    }
    int channelUnit = cst.inside / 4;
    auto in0_data = in0 + gid.y * channelUnit;
    auto in1_data = in1 + gid.y * channelUnit;
    auto out0_data = out0 + gid.y * channelUnit;
    auto out1_data = out1 + gid.y * channelUnit;

    float4 sum4 = 0.0f;
    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += 64) {
        sum4 += float4(in0_data[c]) + float4(in1_data[c]);
    }
    sum4 = simd_sum(sum4);

    threadgroup float4 sg_sum[2];
    if(tiisg == 0) {
        sg_sum[sgitg] = sum4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total_sum4 = sg_sum[0] + sg_sum[1];
    float mean = (total_sum4.x + total_sum4.y + total_sum4.z + total_sum4.w) / cst.inside;
    float4 mean4 = mean;

    float4 square_sum4 = 0.0f;
    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += 64) {
        float4 data = float4(in0_data[c]) + float4(in1_data[c]);
        float4 diff = data - mean4;
        square_sum4 += diff * diff;
    }
    square_sum4 = simd_sum(square_sum4);

    threadgroup float4 sg_square_sum[2];
    if(tiisg == 0) {
        sg_square_sum[sgitg] = square_sum4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total_square_sum4 = sg_square_sum[0] + sg_square_sum[1];
    float square_sum = total_square_sum4.x + total_square_sum4.y + total_square_sum4.z + total_square_sum4.w;
    float var = 1.0f / sqrt(square_sum / cst.inside + cst.eps);
    float4 var4 = var;

    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += 64) {
        float4 data = float4(in0_data[c]) + float4(in1_data[c]);
        out0_data[c] = (ftype4)data;
        float4 norm = var4 * (data - mean4);
        if(cst.has_gamma_beta) {
            out1_data[c] = (ftype4)(norm * gamma[c] + beta[c]);
        } else {
            out1_data[c] = (ftype4)norm;
        }
    }
}

kernel void binary_layernorm_x4_rms_sg(const device ftype4 *in0       [[buffer(0)]],
                            const device ftype4 *in1            [[buffer(1)]],
                            device ftype4 *out0            [[buffer(2)]],
                            device ftype4 *out1            [[buffer(3)]],
                            constant layernorm_constants& cst  [[buffer(4)]],
                            const device float4 *gamma    [[buffer(5)]],
                            const device float4 *beta     [[buffer(6)]],
                            uint3  gid  [[threadgroup_position_in_grid]],
                            uint  tiisg[[thread_index_in_simdgroup]],
                            uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    if ((int)gid.y >= cst.outside) {
        return;
    }
    int channelUnit = cst.inside / 4;
    auto in0_data = in0 + gid.y * channelUnit;
    auto in1_data = in1 + gid.y * channelUnit;
    auto out0_data = out0 + gid.y * channelUnit;
    auto out1_data = out1 + gid.y * channelUnit;

    float4 square_sum4 = 0.0f;
    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += 64) {
        float4 data = float4(in0_data[c]) + float4(in1_data[c]);
        square_sum4 += data * data;
    }
    square_sum4 = simd_sum(square_sum4);

    threadgroup float4 sg_square_sum[2];
    if(tiisg == 0) {
        sg_square_sum[sgitg] = square_sum4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total_square_sum4 = sg_square_sum[0] + sg_square_sum[1];
    float square_sum = total_square_sum4.x + total_square_sum4.y + total_square_sum4.z + total_square_sum4.w;
    float var = 1.0f / sqrt(square_sum / cst.inside + cst.eps);
    float4 var4 = var;

    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += 64) {
        float4 data = float4(in0_data[c]) + float4(in1_data[c]);
        out0_data[c] = (ftype4)data;
        float4 norm = var4 * data;
        if(cst.has_gamma_beta) {
            out1_data[c] = (ftype4)(norm * gamma[c] + beta[c]);
        } else {
            out1_data[c] = (ftype4)norm;
        }
    }
}

kernel void layernorm_x16_rms_sg(const device ftype4 *in       [[buffer(0)]],
                             device ftype4 *out            [[buffer(1)]],
                             constant layernorm_constants& cst  [[buffer(2)]],
                             const device float4 *gamma    [[buffer(3)]],
                             const device float4 *beta     [[buffer(4)]],
                             uint3  gid  [[threadgroup_position_in_grid]],
                             uint  tiisg[[thread_index_in_simdgroup]],
                             uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    int in_idx = gid.x * 4;
    int out_idx = gid.y;

    auto in_data = in + out_idx * cst.inside/4;
    auto out_data = out + out_idx * cst.inside/4;

    float4 square_sum = 0.0f;
    float square_sum_all = 0.0f;
    for(int i = tiisg; i < cst.inside/4; i+=SIMD_GROUP_WIDTH) {
        float4 data = float4(in_data[i]);
        square_sum += data * data;
    }
    square_sum_all += (square_sum[0] + square_sum[1] + square_sum[2] + square_sum[3]);
    square_sum_all = simd_sum(square_sum_all);
    float var = 1.0 / sqrt(square_sum_all / cst.inside + cst.eps);

    if(tiisg == 0) {
        float4 norm = var * ((float4)in_data[in_idx]);
        if(cst.has_gamma_beta) {
            out_data[in_idx] = (ftype4)(norm * gamma[in_idx] + beta[in_idx]);
        } else {
            out_data[in_idx] = (ftype4)(norm);
        }
    }
    if(tiisg == 1 && in_idx + 1 < cst.inside/4) {
        float4 norm = var * ((float4)in_data[in_idx+1]);
        if(cst.has_gamma_beta) {
            out_data[in_idx+1] = (ftype4)(norm * gamma[in_idx+1] + beta[in_idx+1]);
        } else {
            out_data[in_idx+1] = (ftype4)(norm);
        }
    }
    if(tiisg == 2 && in_idx + 2 < cst.inside/4) {
        float4 norm = var * ((float4)in_data[in_idx+2]);
        if(cst.has_gamma_beta) {
            out_data[in_idx+2] = (ftype4)(norm * gamma[in_idx+2] + beta[in_idx+2]);
        } else {
            out_data[in_idx+2] = (ftype4)(norm);
        }
    }
    if(tiisg == 3 && in_idx + 3 < cst.inside/4) {
        float4 norm = var * ((float4)in_data[in_idx+3]);
        if(cst.has_gamma_beta) {
            out_data[in_idx+3] = (ftype4)(norm * gamma[in_idx+3] + beta[in_idx+3]);
        } else {
            out_data[in_idx+3] = (ftype4)(norm);
        }
    }
}

kernel void layernorm_c4_sg(const device ftype4 *in       [[buffer(0)]],
                         device ftype4 *out            [[buffer(1)]],
                         constant layernorm_constants& cst  [[buffer(2)]],
                         const device float4 *gamma    [[buffer(3)]],
                         const device float4 *beta     [[buffer(4)]],
                         uint3  gid  [[threadgroup_position_in_grid]],
                         uint  tiisg[[thread_index_in_simdgroup]],
                         uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    int batch = cst.outside;
    int channelUnit = cst.inside / 4;

    if ((int)gid.y >= batch) {
        return;
    }

    float mean1 = 0.0f;
    float4 sum4 = 0.0f;

    for(int c = tiisg; c < channelUnit; c += SIMD_GROUP_WIDTH) {
        int idx = c * batch + gid.y;
        sum4 += float4(in[idx]);
    }

    sum4 = simd_sum(sum4);
    float sum = sum4[0] + sum4[1] + sum4[2] + sum4[3];
    mean1 = sum / (channelUnit * 4);
    float4 mean4 = mean1;

    float4 square_sum4 = 0.0f;
    for(int c = tiisg; c < channelUnit; c += SIMD_GROUP_WIDTH) {
        int idx = c * batch + gid.y;
        float4 diff = float4(in[idx]) - mean4;
        square_sum4 += diff * diff;
    }

    square_sum4 = simd_sum(square_sum4);
    float square_sum = square_sum4[0] + square_sum4[1] + square_sum4[2] + square_sum4[3];
    float var = 1.0f / sqrt(square_sum / (channelUnit * 4) + cst.eps);
    float4 var4 = var;

    for(int c = tiisg; c < channelUnit; c += SIMD_GROUP_WIDTH) {
        int idx = c * batch + gid.y;
        float4 norm = var4 * (float4(in[idx]) - mean4);
        if(cst.has_gamma_beta) {
            out[idx] = (ftype4)(norm * gamma[c] + beta[c]);
        } else {
            out[idx] = (ftype4)(norm);
        }
    }
}

kernel void binary_layernorm_c4_sg(const device ftype4 *in0       [[buffer(0)]],
                         const device ftype4 *in1            [[buffer(1)]],
                         device ftype4 *out0            [[buffer(2)]],
                         device ftype4 *out1            [[buffer(3)]],
                         constant layernorm_constants& cst  [[buffer(4)]],
                         const device float4 *gamma    [[buffer(5)]],
                         const device float4 *beta     [[buffer(6)]],
                         uint3  gid  [[threadgroup_position_in_grid]],
                         uint  tiisg[[thread_index_in_simdgroup]],
                         uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    int batch = cst.outside;
    int channelUnit = cst.inside / 4;

    if ((int)gid.y >= batch) {
        return;
    }

    float mean1 = 0.0f;
    float4 sum4 = 0.0f;

    for(int c = sgitg * 32 + tiisg; c < channelUnit; c += 64) {
        int idx = c * batch + gid.y;
        float4 data = float4(in0[idx]) + float4(in1[idx]);
        sum4 += data;
    }

    sum4 = simd_sum(sum4);

    // cross simd group communication for threadgroup size 64
    threadgroup float4 sg_sum[2];
    if(tiisg == 0) {
        sg_sum[sgitg] = sum4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total_sum4 = sg_sum[0] + sg_sum[1];

    float sum = total_sum4[0] + total_sum4[1] + total_sum4[2] + total_sum4[3];
    mean1 = sum / (channelUnit * 4);
    float4 mean4 = mean1;

    float4 square_sum4 = 0.0f;
    for(int c = sgitg * 32 + tiisg; c < channelUnit; c += 64) {
        int idx = c * batch + gid.y;
        float4 data = float4(in0[idx]) + float4(in1[idx]);
        float4 diff = data - mean4;
        square_sum4 += diff * diff;
    }

    square_sum4 = simd_sum(square_sum4);

    threadgroup float4 sg_square_sum[2];
    if(tiisg == 0) {
        sg_square_sum[sgitg] = square_sum4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total_square_sum4 = sg_square_sum[0] + sg_square_sum[1];

    float square_sum = total_square_sum4[0] + total_square_sum4[1] + total_square_sum4[2] + total_square_sum4[3];
    float var = 1.0f / sqrt(square_sum / (channelUnit * 4) + cst.eps);
    float4 var4 = var;

    for(int c = sgitg * 32 + tiisg; c < channelUnit; c += 64) {
        int idx = c * batch + gid.y;
        float4 my_data = float4(in0[idx]) + float4(in1[idx]);
        out0[idx] = (ftype4)my_data;
        float4 norm = var4 * (my_data - mean4);
        if(cst.has_gamma_beta) {
            out1[idx] = (ftype4)(norm * gamma[c] + beta[c]);
        } else {
            out1[idx] = (ftype4)(norm);
        }
    }
}

// LN_SIMDS = simdgroups per threadgroup for the two RMS reduction kernels below. One
// row is one threadgroup, so widening it is the only way to add parallelism at decode
// (outside == 1). The host always passes the macro for the pipelines it owns (see
// MetalLayerNorm::rmsSimdGroups); the default below only guards a stray compile.
#ifndef LN_SIMDS
#define LN_SIMDS 1
#endif

kernel void layernorm_c4_rms_sg(const device ftype4 *in       [[buffer(0)]],
                            device ftype4 *out            [[buffer(1)]],
                            constant layernorm_constants& cst  [[buffer(2)]],
                            const device float4 *gamma    [[buffer(3)]],
                            const device float4 *beta     [[buffer(4)]],
                            uint3  gid  [[threadgroup_position_in_grid]],
                            uint  tiisg[[thread_index_in_simdgroup]],
                            uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    int batch = cst.outside;
    int channelUnit = cst.inside / 4;

    if ((int)gid.y >= batch) {
        return;
    }

    float4 square_sum4 = 0.0f;

    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += LN_SIMDS * SIMD_GROUP_WIDTH) {
        int idx = c * batch + gid.y;
        float4 data = float4(in[idx]);
        square_sum4 += data * data;
    }

    square_sum4 = simd_sum(square_sum4);

#if LN_SIMDS > 1
    threadgroup float4 sg_square_sum[LN_SIMDS];
    if(tiisg == 0) {
        sg_square_sum[sgitg] = square_sum4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    square_sum4 = sg_square_sum[0];
    for(int s = 1; s < LN_SIMDS; s++) {
        square_sum4 += sg_square_sum[s];
    }
#endif

    float square_sum = square_sum4[0] + square_sum4[1] + square_sum4[2] + square_sum4[3];
    float var = 1.0f / sqrt(square_sum / (channelUnit * 4) + cst.eps);
    float4 var4 = var;

    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += LN_SIMDS * SIMD_GROUP_WIDTH) {
        int idx = c * batch + gid.y;
        float4 norm = var4 * float4(in[idx]);
        if(cst.has_gamma_beta) {
            out[idx] = (ftype4)(norm * gamma[c] + beta[c]);
        } else {
            out[idx] = (ftype4)(norm);
        }
    }
}

kernel void binary_layernorm_c4_rms_sg(const device ftype4 *in0       [[buffer(0)]],
                            const device ftype4 *in1            [[buffer(1)]],
                            device ftype4 *out0            [[buffer(2)]],
                            device LN_RMS_OUT4 *out1            [[buffer(3)]],
                            constant layernorm_constants& cst  [[buffer(4)]],
                            const device float4 *gamma    [[buffer(5)]],
                            const device float4 *beta     [[buffer(6)]],
                            uint3  gid  [[threadgroup_position_in_grid]],
                            uint  tiisg[[thread_index_in_simdgroup]],
                            uint  sgitg[[simdgroup_index_in_threadgroup]]) {
    int batch = cst.outside;
    int channelUnit = cst.inside / 4;

    if ((int)gid.y >= batch) {
        return;
    }

    float4 square_sum4 = 0.0f;

    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += LN_SIMDS * SIMD_GROUP_WIDTH) {
        int idx = c * batch + gid.y;
        float4 data = float4(in0[idx]) + float4(in1[idx]);
        // The normalize pass below needs this row again; reading back the sum we
        // just wrote costs one DRAM read instead of re-adding both inputs.
        out0[idx] = (ftype4)data;
        square_sum4 += data * data;
    }

    square_sum4 = simd_sum(square_sum4);

    float4 total_square_sum4 = square_sum4;
#if LN_SIMDS > 1
    threadgroup float4 sg_square_sum[LN_SIMDS];
    if(tiisg == 0) {
        sg_square_sum[sgitg] = square_sum4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total_square_sum4 = sg_square_sum[0];
    for(int s = 1; s < LN_SIMDS; s++) {
        total_square_sum4 += sg_square_sum[s];
    }
#endif

    float square_sum = total_square_sum4[0] + total_square_sum4[1] + total_square_sum4[2] + total_square_sum4[3];
    float var = 1.0f / sqrt(square_sum / (channelUnit * 4) + cst.eps);
    float4 var4 = var;

    for(int c = sgitg * SIMD_GROUP_WIDTH + tiisg; c < channelUnit; c += LN_SIMDS * SIMD_GROUP_WIDTH) {
        int idx = c * batch + gid.y;
        float4 my_data = float4(out0[idx]);
        float4 norm = var4 * my_data;
        ftype4 result = cst.has_gamma_beta ? ftype4(norm * gamma[c] + beta[c]) : ftype4(norm);
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef LN_FP8_OUTPUT
        // Keep the FP16 rounding of the materialized norm before E4M3 conversion.
        const int packedK4 = (channelUnit + 31) / 32 * 32;
        out1[gid.y * packedK4 + c] = pack<metal_fp8_e4m3_format>(float4(result)).as_storage_type();)metal", "#if 0") R"metal(
#else
        out1[idx] = result;
#endif
    }
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef LN_FP8_OUTPUT
    const int packedK4 = (channelUnit + 31) / 32 * 32;
    for (int c = channelUnit + sgitg * SIMD_GROUP_WIDTH + tiisg; c < packedK4; c += LN_SIMDS * SIMD_GROUP_WIDTH) {
        out1[gid.y * packedK4 + c] = uchar4(0);
    }
#endif)metal", "") R"metal(
}

// Multi-token RMSNorm, for prefill where `outside` is the token count. Same per-lane
// work as the channel-parallel kernels above, one simdgroup per token with the
// reduction inside simd_sum, but LN_SIMDS tokens share a threadgroup, which costs no
// barrier (the simdgroups never talk) and stops the dispatch from burning a threadgroup
// slot per token. Decode (outside == 1) keeps one threadgroup per token.
kernel void layernorm_c4_rms_row_sg(const device ftype4 *in      [[buffer(0)]],
                                    device ftype4 *out            [[buffer(1)]],
                                    constant layernorm_constants& cst  [[buffer(2)]],
                                    const device float4 *gamma    [[buffer(3)]],
                                    const device float4 *beta     [[buffer(4)]],
                                    uint3  gid  [[threadgroup_position_in_grid]],
                                    uint   tiisg[[thread_index_in_simdgroup]],
                                    uint   sgitg[[simdgroup_index_in_threadgroup]]) {
    const int batch = cst.outside;
    const int channelUnit = cst.inside / 4;
    const int row = int(gid.y) * LN_SIMDS + int(sgitg);

    if (row >= batch) {
        return;
    }

    float4 square_sum4 = 0.0f;
    for(int c = tiisg; c < channelUnit; c += SIMD_GROUP_WIDTH) {
        float4 data = float4(in[c * batch + row]);
        square_sum4 += data * data;
    }
    square_sum4 = simd_sum(square_sum4);

    float square_sum = square_sum4[0] + square_sum4[1] + square_sum4[2] + square_sum4[3];
    float4 var4 = 1.0f / sqrt(square_sum / (channelUnit * 4) + cst.eps);

    for(int c = tiisg; c < channelUnit; c += SIMD_GROUP_WIDTH) {
        int idx = c * batch + row;
        float4 norm = var4 * float4(in[idx]);
        if(cst.has_gamma_beta) {
            out[idx] = (ftype4)(norm * gamma[c] + beta[c]);
        } else {
            out[idx] = (ftype4)(norm);
        }
    }
}

kernel void binary_layernorm_c4_rms_row_sg(const device ftype4 *in0  [[buffer(0)]],
                                           const device ftype4 *in1  [[buffer(1)]],
                                           device ftype4 *out0       [[buffer(2)]],
                                           device LN_RMS_OUT4 *out1       [[buffer(3)]],
                                           constant layernorm_constants& cst  [[buffer(4)]],
                                           const device float4 *gamma    [[buffer(5)]],
                                           const device float4 *beta     [[buffer(6)]],
                                           uint3  gid  [[threadgroup_position_in_grid]],
                                           uint   tiisg[[thread_index_in_simdgroup]],
                                           uint   sgitg[[simdgroup_index_in_threadgroup]]) {
    const int batch = cst.outside;
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if LN_FP8_RESIDUAL_QUADS
    constexpr int channelUnit = LN_FP8_RESIDUAL_QUADS;
    ftype4 residual[channelUnit / SIMD_GROUP_WIDTH];)metal", "#if 0") R"metal(
#else
    const int channelUnit = cst.inside / 4;
#endif
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if LN_FP8_TRANSPOSE
    // Adjacent lanes access consecutive tokens of the same C4 plane.
    const int tid = sgitg * SIMD_GROUP_WIDTH + tiisg;
    const int token = tid % LN_SIMDS;
    const int lane = tid / LN_SIMDS;
    const int row = int(gid.y) * LN_SIMDS + token;)metal", "#if 0") R"metal(
#else
    const int lane = tiisg;
    const int row = int(gid.y) * LN_SIMDS + int(sgitg);

    if (row >= batch) {
        return;
    }
#endif

    float4 square_sum4 = 0.0f;
    for(int c = lane; c < channelUnit; c += SIMD_GROUP_WIDTH) {
        int idx = c * batch + row;
        float4 data = float4(in0[idx]) + float4(in1[idx]);
        out0[idx] = (ftype4)data;
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if LN_FP8_RESIDUAL_QUADS
        residual[c / SIMD_GROUP_WIDTH] = (ftype4)data;
#endif)metal", "") R"metal(
        square_sum4 += data * data;
    }
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if LN_FP8_TRANSPOSE
    // Restore the original channel order for simd_sum, then broadcast one scalar per row.
    threadgroup float4 partials[LN_SIMDS * SIMD_GROUP_WIDTH];
    threadgroup float norms[LN_SIMDS];
    partials[token * SIMD_GROUP_WIDTH + lane] = square_sum4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    square_sum4 = partials[tid];
#endif)metal", "") R"metal(
    square_sum4 = simd_sum(square_sum4);

    float square_sum = square_sum4[0] + square_sum4[1] + square_sum4[2] + square_sum4[3];
    float4 var4 = 1.0f / sqrt(square_sum / (channelUnit * 4) + cst.eps);
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if LN_FP8_TRANSPOSE
    if (tiisg == 0) norms[sgitg] = var4.x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    var4 = norms[token];
#endif)metal", "") R"metal(

    for(int c = lane; c < channelUnit; c += SIMD_GROUP_WIDTH) {
        int idx = c * batch + row;
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if LN_FP8_RESIDUAL_QUADS
        float4 my_data = float4(residual[c / SIMD_GROUP_WIDTH]);)metal", "#if 0") R"metal(
#else
        float4 my_data = float4(out0[idx]);
#endif
        float4 norm = var4 * my_data;
        ftype4 result = cst.has_gamma_beta ? ftype4(norm * gamma[c] + beta[c]) : ftype4(norm);
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef LN_FP8_OUTPUT
        // Keep the FP16 rounding of the materialized norm before E4M3 conversion.
        const int packedK4 = (channelUnit + 31) / 32 * 32;
        out1[row * packedK4 + c] = pack<metal_fp8_e4m3_format>(float4(result)).as_storage_type();)metal", "#if 0") R"metal(
#else
        out1[idx] = result;
#endif
    }
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef LN_FP8_OUTPUT
    const int packedK4 = (channelUnit + 31) / 32 * 32;
    for (int c = channelUnit + lane; c < packedK4; c += SIMD_GROUP_WIDTH) {
        out1[row * packedK4 + c] = uchar4(0);
    }
#endif)metal", "") R"metal(
}

)metal");

#endif
