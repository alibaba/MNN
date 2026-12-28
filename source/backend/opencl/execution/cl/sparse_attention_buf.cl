//
//  sparse_attention_buf.cl
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

inline int sparse_visible_count(int maskMode, int retained, int total, int query) {
    return maskMode == 1 ? retained + query + 1 : total;
}

__kernel void sparse_copy(__global const FLOAT* source,
                       __global FLOAT* destination,
                       const int srcOffset,
                       const int dstOffset,
                       const int count) {
    const int idx = get_global_id(0);
    if (idx >= count) {
        return;
    }
    destination[dstOffset + idx] = source[srcOffset + idx];
}

__kernel void sparse_append(__global const FLOAT* key,
                         __global const FLOAT* value,
                         __global FLOAT* cache,
                         const int length,
                         const int retained,
                         const int kvDim,
                         const int stride) {
    const int elem = get_global_id(0);
    if (elem >= length * stride) {
        return;
    }
    const int token = elem / stride;
    const int channel = elem % stride;
    const FLOAT val = channel < kvDim ? key[token * kvDim + channel] : value[token * kvDim + channel - kvDim];
    cache[(size_t)retained * stride + elem] = val;
}

__kernel void sparse_visible(__global const MASK_TYPE* mask,
                          __global int* visible,
                          __global int* counts,
                          const int length,
                          const int retained,
                          const int total,
                          const int maskMode,
                          const int maskStride,
                          const int maskGap) {
    const int query = get_global_id(0);
    if (query >= length) {
        return;
    }
    int count = 0;
    int invalid = 0;
    __global int* visRow = visible + (size_t)query * total;
    for (int token = 0; token < total; ++token) {
        int keep = 0;
        if (maskMode == 1) {
            keep = token <= retained + query ? 1 : 0;
        } else if (maskMode == 2 || token < maskGap) {
            keep = 1;
        } else {
            const size_t off = (size_t)query * maskStride + (token - maskGap);
#if INTEGER_MASK
            keep = mask[off] != 0 ? 1 : 0;
#else
            keep = mask[off] == (MASK_TYPE)0 ? 1 : 0;
#endif
        }
        if (keep && token > retained + query) {
            invalid = 1;
        }
        if (keep) {
            visRow[count++] = token;
        }
    }
    counts[query] = invalid ? 0 : count;
}

// One 64-thread workgroup per (head, query): single-pass online softmax over selected tokens.
#define SPARSE_WG_SIZE 64
#define SPARSE_MAX_ROUNDS 16

__kernel void sparse_attention(__global const FLOAT* queryData,
                            __global const FLOAT* cache,
                            __global const int* visible,
                            __global const int* counts,
                            __global const int* sparseIndices,
                            __global FLOAT* output,
                            const int length,
                            const int heads,
                            const int kvHeads,
                            const int headDim,
                            const int retained,
                            const int total,
                            const int stride,
                            const int maskMode,
                            const int rowStride) {
    const int head = get_group_id(0);
    const int query = get_group_id(1);
    const int tid = get_local_id(0);
    if (head >= heads || query >= length) {
        return;
    }
    const int group = heads / kvHeads;
    const int kvHead = head / group;
    const int kvOffset = kvHead * headDim;
    const int kvDim = kvHeads * headDim;
    __global const int* selRow = sparseIndices + (size_t)query * rowStride;
    const int selCount = selRow[0];
    const int useDense = selCount < 0 ? 1 : 0;
    const int tokens = useDense
        ? (maskMode != 0 ? sparse_visible_count(maskMode, retained, total, query) : counts[query])
        : min(selCount, rowStride - 1);
    __global FLOAT* outPtr = output + ((size_t)query * heads + head) * headDim;
    if (tokens <= 0) {
        for (int c = tid; c < headDim; c += SPARSE_WG_SIZE) {
            outPtr[c] = (FLOAT)0.0f;
        }
        return;
    }
    __global const FLOAT* qPtr = queryData + ((size_t)query * heads + head) * headDim;
    const float scale = rsqrt((float)headDim);
    const int rounds = (headDim + SPARSE_WG_SIZE - 1) / SPARSE_WG_SIZE;
    float qReg[SPARSE_MAX_ROUNDS];
    float acc[SPARSE_MAX_ROUNDS];
    for (int r = 0; r < rounds; ++r) {
        const int c = tid + r * SPARSE_WG_SIZE;
        qReg[r] = c < headDim ? (float)qPtr[c] * scale : 0.0f;
        acc[r] = 0.0f;
    }
    __local float lsum[SPARSE_WG_SIZE];
    float maximum = -INFINITY;
    float denom = 0.0f;
    for (int slot = 0; slot < tokens; ++slot) {
        const int token = useDense
            ? (maskMode != 0 ? slot : visible[(size_t)query * total + slot])
            : selRow[1 + slot];
        if (token < 0 || token >= total) {
            continue;
        }
        __global const FLOAT* kPtr = cache + (size_t)token * stride + kvOffset;
        __global const FLOAT* vPtr = kPtr + kvDim;
        float partial = 0.0f;
        for (int r = 0; r < rounds; ++r) {
            const int c = tid + r * SPARSE_WG_SIZE;
            if (c < headDim) {
                partial += qReg[r] * (float)kPtr[c];
            }
        }
        lsum[tid] = partial;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = SPARSE_WG_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                lsum[tid] += lsum[tid + s];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float dot = lsum[0];
        const float nextMax = fmax(maximum, dot);
        const float corr = maximum == -INFINITY ? 0.0f : exp(maximum - nextMax);
        const float weight = exp(dot - nextMax);
        denom = denom * corr + weight;
        for (int r = 0; r < rounds; ++r) {
            const int c = tid + r * SPARSE_WG_SIZE;
            if (c < headDim) {
                acc[r] = acc[r] * corr + weight * (float)vPtr[c];
            }
        }
        maximum = nextMax;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float invDenom = denom > 0.0f ? (1.0f / denom) : 0.0f;
    for (int r = 0; r < rounds; ++r) {
        const int c = tid + r * SPARSE_WG_SIZE;
        if (c < headDim) {
            outPtr[c] = (FLOAT)(acc[r] * invDenom);
        }
    }
}
