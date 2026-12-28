//
//  HyperConnection.glsl
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

layout(local_size_x = 64) in;
layout(set = 0, binding = 4) uniform Parameters {
    ivec4 shape;  // streams, hidden, rank, hasInject
    ivec4 phase;  // phase, target, seq, outWidth
    ivec4 flags;  // inputNHWC, auxiliaryNHWC, injectionNHWC, jobs
    vec4 options; // epsilon
} p;

#ifdef HC_IMAGE
layout(set = 0, binding = 0) uniform sampler2D a;
layout(set = 0, binding = 1) uniform sampler2D b;
layout(set = 0, binding = 2) uniform sampler2D c;
layout(set = 0, binding = 3) writeonly uniform image2D outputImage;
layout(set = 0, binding = 5) buffer NormScales { float values[]; } scales;

float hcLoad(sampler2D source, int row, int col, int width, bool nhwc) {
    if (nhwc) {
        return texelFetch(source, ivec2(col / 4, row), 0)[col % 4];
    }
    int token = row % p.phase.z;
    return texelFetch(source, ivec2(token / 4, (row / p.phase.z) * width + col), 0)[token % 4];
}
#define LOAD_A(row, col, width) hcLoad(a, row, col, width, p.flags.x != 0)
#define LOAD_B(row, col, width) hcLoad(b, row, col, width, p.flags.y != 0)
#define LOAD_C(row, col, width) hcLoad(c, row, col, width, p.flags.z != 0)
#else
layout(set = 0, binding = 0) readonly buffer Input { HC_STORAGE values[]; } a;
layout(set = 0, binding = 1) readonly buffer Auxiliary { HC_STORAGE values[]; } b;
layout(set = 0, binding = 2) readonly buffer Injection { HC_STORAGE values[]; } c;
layout(set = 0, binding = 3) writeonly buffer Output { HC_STORAGE values[]; } outputBuffer;
#define LOAD_A(row, col, width) float(a.values[(row) * (width) + (col)])
#define LOAD_B(row, col, width) float(b.values[(row) * (width) + (col)])
#define LOAD_C(row, col, width) float(c.values[(row) * (width) + (col)])
#endif

shared float squares[64];

float hcValue(int row, int col) {
    int streams = p.shape.x;
    int hidden = p.shape.y;
    int width = streams * hidden;
    if (p.phase.x == 1) {
        int rank = p.shape.z;
        int target = p.phase.y;
        int downWidth = rank + p.shape.w * streams;
        float value = LOAD_A(row, col + target * rank, downWidth) / float(streams);
        return (target == 0 ? value : 2.0) / (1.0 + exp(-value));
    }
    if (p.phase.x == 2) {
        float sum = 0.0;
        for (int stream = 0; stream < streams; ++stream) {
            int index = stream * hidden + col;
            sum += LOAD_A(row, index, width) / (1.0 + exp(-LOAD_B(row, index, width)));
        }
        return sum / float(streams);
    }
#ifdef HC_IMAGE
    if (p.phase.x == 0) {
        float gamma = texelFetch(b, ivec2(col / 4, 0), 0)[col % 4];
        return LOAD_A(row, col, width) * scales.values[row * streams + col / hidden] * gamma;
    }
#endif
    return LOAD_A(row, col, width) + LOAD_B(row, col % hidden, hidden) * LOAD_C(row, col / hidden, streams);
}

void main() {
    uint group = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    int lane = int(gl_LocalInvocationID.x);
    int streams = p.shape.x;
    int hidden = p.shape.y;
    int width = streams * hidden;
#ifdef HC_IMAGE
    bool reduce = p.phase.x == 0 && p.phase.y < 0;
#else
    bool reduce = p.phase.x == 0;
#endif
    if (reduce) {
        if (group >= uint(p.flags.w)) {
            return;
        }
        int row = int(group) / streams;
        int stream = int(group) % streams;
        float sum = 0.0;
        for (int h = lane; h < hidden; h += 64) {
            float value = LOAD_A(row, stream * hidden + h, width);
            sum += value * value;
        }
        squares[lane] = sum;
        barrier();
        for (int stride = 32; stride > 0; stride /= 2) {
            if (lane < stride) {
                squares[lane] += squares[lane + stride];
            }
            barrier();
        }
        float inverse = inversesqrt(squares[0] / float(hidden) + p.options.x);
#ifdef HC_IMAGE
        if (lane == 0) {
            scales.values[group] = inverse;
        }
#else
        for (int h = lane; h < hidden; h += 64) {
            int col = stream * hidden + h;
            int index = row * width + col;
            outputBuffer.values[index] = HC_STORAGE(float(a.values[index]) * inverse * float(b.values[col]));
        }
#endif
        return;
    }
    uint index = group * 64u + uint(lane);
    if (index >= uint(p.flags.w)) {
        return;
    }
    int outWidth = p.phase.w;
#ifdef HC_IMAGE
    int seq = p.phase.z;
    bool nhwc = p.flags.x != 0;
    int pixels = nhwc ? (outWidth - 1) / 4 + 1 : (seq - 1) / 4 + 1;
    ivec2 pos = ivec2(int(index) % pixels, int(index) / pixels);
    vec4 value = vec4(0.0);
    for (int i = 0; i < 4; ++i) {
        int token = pos.x * 4 + i;
        int row = nhwc ? pos.y : pos.y / outWidth * seq + token;
        int col = nhwc ? token : pos.y % outWidth;
        if (token < (nhwc ? outWidth : seq)) {
            value[i] = hcValue(row, col);
        }
    }
    imageStore(outputImage, pos, value);
#else
    outputBuffer.values[index] = HC_STORAGE(hcValue(int(index) / outWidth, int(index) % outWidth));
#endif
}
