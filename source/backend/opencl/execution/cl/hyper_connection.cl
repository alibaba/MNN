//
//  hyper_connection.cl
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

#ifdef HC_IMAGE
#define IN_STORAGE read_only image2d_t
#define OUT_STORAGE write_only image2d_t

const sampler_t hcSampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;

inline float hcImageLane(float4 value, int lane) {
    return lane < 2 ? (lane == 0 ? value.x : value.y) : (lane == 2 ? value.z : value.w);
}

inline float hcLoad(IN_STORAGE input, int row, int col, int width, int seq, int nhwc) {
    if (nhwc) {
        return read_imagef(input, hcSampler, (int2)(col, row)).x;
    }
    const int token = row % seq;
    const float4 value = read_imagef(input, hcSampler, (int2)(token / 4, (row / seq) * width + col));
    return hcImageLane(value, token % 4);
}
#else
#define IN_STORAGE __global const FLOAT*
#define OUT_STORAGE __global FLOAT*

inline float hcLoad(IN_STORAGE input, int row, int col, int width, int seq, int nhwc) {
    return (float)input[row * width + col];
}
#endif

__kernel void hc_norm(IN_STORAGE input, IN_STORAGE gamma, OUT_STORAGE output,
                      int streams, int hidden, int seq, int nhwc, float epsilon) {
    __local float4 partial[HC_LOCAL_SIZE];
    const int lane = get_local_id(0);
    const int job = get_group_id(1);
    const int stream = job % streams;
    const int rowGroup = job / streams;
    const int width = streams * hidden;
    const int streamBase = stream * hidden;
#ifdef HC_IMAGE
    const int seqBlocks = (seq - 1) / 4 + 1;
    const int column = rowGroup % seqBlocks;
    const int batchBase = (rowGroup / seqBlocks) * width;
#endif
    float4 squares = (float4)(0.0f);
    for (int h = lane; h < hidden; h += HC_LOCAL_SIZE) {
        const int col = streamBase + h;
#ifdef HC_IMAGE
        const int2 pos = nhwc ? (int2)(col, rowGroup) : (int2)(column, batchBase + col);
        const float4 value = read_imagef(input, hcSampler, pos);
#else
        const float4 value = (float4)((float)input[rowGroup * width + col], 0.0f, 0.0f, 0.0f);
#endif
        squares += value * value;
    }
    partial[lane] = squares;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = HC_LOCAL_SIZE / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float4 inverse = rsqrt(partial[0] / (float)hidden + epsilon);
    for (int h = lane; h < hidden; h += HC_LOCAL_SIZE) {
        const int col = streamBase + h;
#ifdef HC_IMAGE
        const int2 pos = nhwc ? (int2)(col, rowGroup) : (int2)(column, batchBase + col);
        const float4 gammaPixel = read_imagef(gamma, hcSampler, (int2)(col / 4, 0));
        const float scale = hcImageLane(gammaPixel, col % 4);
        const float4 normalized = read_imagef(input, hcSampler, pos) * inverse * scale;
        const int lanes = nhwc ? 1 : min(4, seq - column * 4);
        write_imagef(output, pos, select(normalized, (float4)(0.0f), (int4)(0, 1, 2, 3) >= lanes));
#else
        const int offset = rowGroup * width + col;
        output[offset] = CONVERT_FLOAT((float)input[offset] * inverse.x * (float)gamma[col]);
#endif
    }
}

inline float hcValue(IN_STORAGE input, IN_STORAGE auxiliary, IN_STORAGE injection, int row, int col,
                     int phase, int streams, int hidden, int rank, int hasInject, int target, int seq,
                     int inputNHWC, int auxiliaryNHWC, int injectionNHWC) {
    const int width = streams * hidden;
    if (phase == 1) {
        const int downWidth = rank + hasInject * streams;
        const float value = hcLoad(input, row, col + target * rank, downWidth, seq, inputNHWC) / (float)streams;
        return (target ? 2.0f : value) / (1.0f + exp(-value));
    }
    if (phase == 2) {
        float sum = 0.0f;
        for (int stream = 0; stream < streams; ++stream) {
            const int index = stream * hidden + col;
            const float score = hcLoad(auxiliary, row, index, width, seq, auxiliaryNHWC);
            sum += hcLoad(input, row, index, width, seq, inputNHWC) / (1.0f + exp(-score));
        }
        return sum / (float)streams;
    }
    const float residual = hcLoad(input, row, col, width, seq, inputNHWC);
    const float block = hcLoad(auxiliary, row, col % hidden, hidden, seq, auxiliaryNHWC);
    const float gate = hcLoad(injection, row, col / hidden, streams, seq, injectionNHWC);
    return residual + block * gate;
}

__kernel void hc_pointwise(IN_STORAGE input, IN_STORAGE auxiliary, IN_STORAGE injection, OUT_STORAGE output,
                           int phase, int streams, int hidden, int rank, int hasInject, int target, int seq,
                           int inputNHWC, int auxiliaryNHWC, int injectionNHWC, int outWidth, int jobs) {
    const int index = get_global_id(0);
    if (index >= jobs) {
        return;
    }
    const int col = index % outWidth;
    const int rowGroup = index / outWidth;
#ifdef HC_IMAGE
    const int seqBlocks = (seq - 1) / 4 + 1;
    const int seqBlock = rowGroup % seqBlocks;
    const int batch = rowGroup / seqBlocks;
    float4 result = (float4)(0.0f);
    if (inputNHWC) {
        result.x = hcValue(input, auxiliary, injection, rowGroup, col, phase, streams, hidden, rank, hasInject,
                           target, seq, inputNHWC, auxiliaryNHWC, injectionNHWC);
        write_imagef(output, (int2)(col, rowGroup), result);
    } else {
        const int row = batch * seq + seqBlock * 4;
        const int lanes = seq - seqBlock * 4;
        result.x = hcValue(input, auxiliary, injection, row, col, phase, streams, hidden, rank,
                           hasInject, target, seq, inputNHWC, auxiliaryNHWC, injectionNHWC);
        if (lanes > 1) {
            result.y = hcValue(input, auxiliary, injection, row + 1, col, phase, streams, hidden, rank,
                               hasInject, target, seq, inputNHWC, auxiliaryNHWC, injectionNHWC);
        }
        if (lanes > 2) {
            result.z = hcValue(input, auxiliary, injection, row + 2, col, phase, streams, hidden, rank,
                               hasInject, target, seq, inputNHWC, auxiliaryNHWC, injectionNHWC);
        }
        if (lanes > 3) {
            result.w = hcValue(input, auxiliary, injection, row + 3, col, phase, streams, hidden, rank,
                               hasInject, target, seq, inputNHWC, auxiliaryNHWC, injectionNHWC);
        }
        write_imagef(output, (int2)(seqBlock, batch * outWidth + col), result);
    }
#else
    output[index] = CONVERT_FLOAT(hcValue(input, auxiliary, injection, rowGroup, col, phase, streams, hidden, rank,
                                         hasInject, target, seq, inputNHWC, auxiliaryNHWC, injectionNHWC));
#endif
}
