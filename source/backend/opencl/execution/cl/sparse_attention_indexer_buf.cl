//
//  sparse_attention_indexer_buf.cl
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

inline int qsa_idx_visible_count(int maskMode, int retained, int total, int query) {
    return maskMode == 1 ? retained + query + 1 : total;
}

__kernel void qsa_idx_copy(__global const FLOAT* source,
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

__kernel void qsa_idx_append(__global const FLOAT* indexKey,
                             __global const FLOAT* cosine,
                             __global const FLOAT* sine,
                             __global FLOAT* cache,
                             const int length,
                             const int retained,
                             const int indexDim,
                             const int ropeDim,
                             const int stride) {
    const int elem = get_global_id(0);
    if (elem >= length * stride) {
        return;
    }
    const int token = elem / stride;
    const int channel = elem % stride;
    FLOAT val;
    if (channel < indexDim) {
        val = indexKey[token * indexDim + channel];
    } else if (channel < indexDim + ropeDim) {
        val = cosine[token * ropeDim + channel - indexDim];
    } else {
        val = sine[token * ropeDim + channel - indexDim - ropeDim];
    }
    cache[(size_t)retained * stride + elem] = val;
}

__kernel void qsa_idx_visible(__global const MASK_TYPE* mask,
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

__kernel void qsa_idx_pool(__global const FLOAT* cache,
                           __global const FLOAT* gamma,
                           __global FLOAT* blocks,
                           const int poolBegin,
                           const int poolEnd,
                           const int ratio,
                           const int indexDim,
                           const int ropeDim,
                           const int stride,
                           const float epsilon) {
    const int block = poolBegin + get_global_id(0);
    if (block >= poolEnd) {
        return;
    }
    const size_t base = (size_t)(block * ratio) * stride;
    float sqSum = 0.0f;
    const float invRatio = 1.0f / (float)ratio;
    for (int c = 0; c < indexDim; ++c) {
        float mean = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            mean += (float)cache[base + (size_t)r * stride + c];
        }
        mean *= invRatio;
        sqSum += mean * mean;
    }
    const float scale = rsqrt(sqSum / (float)indexDim + epsilon);
    __global const FLOAT* cosPtr = cache + base + indexDim;
    __global const FLOAT* sinPtr = cosPtr + ropeDim;
    __global FLOAT* out = blocks + (size_t)block * indexDim;
    const int halfRope = ropeDim / 2;
    for (int c = 0; c < halfRope; ++c) {
        const int other = c + halfRope;
        float m0 = 0.0f, m1 = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            m0 += (float)cache[base + (size_t)r * stride + c];
            m1 += (float)cache[base + (size_t)r * stride + other];
        }
        m0 = m0 * invRatio * scale * (float)gamma[c];
        m1 = m1 * invRatio * scale * (float)gamma[other];
        out[c] = (FLOAT)(m0 * (float)cosPtr[c] - m1 * (float)sinPtr[c]);
        out[other] = (FLOAT)(m1 * (float)cosPtr[other] + m0 * (float)sinPtr[other]);
    }
    for (int c = ropeDim; c < indexDim; ++c) {
        float mean = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            mean += (float)cache[base + (size_t)r * stride + c];
        }
        out[c] = (FLOAT)(mean * invRatio * scale * (float)gamma[c]);
    }
}

__kernel void qsa_idx_score_pooled(__global const FLOAT* blocks,
                                   __global const FLOAT* indexQuery,
                                   __global float* scores,
                                   const int length,
                                   const int retained,
                                   const int total,
                                   const int maskMode,
                                   const int ratio,
                                   const int topK,
                                   const int blockCount,
                                   const int indexHeads,
                                   const int indexDim) {
    const int block = get_global_id(0);
    const int query = get_global_id(1);
    if (block >= blockCount || query >= length) {
        return;
    }
    const int complete = qsa_idx_visible_count(maskMode, retained, total, query) / ratio;
    if (complete <= topK || block >= complete) {
        return;
    }
    __global const FLOAT* compressed = blocks + (size_t)block * indexDim;
    float score = 0.0f;
    for (int h = 0; h < indexHeads; ++h) {
        __global const FLOAT* qPtr = indexQuery + ((size_t)query * indexHeads + h) * indexDim;
        float d = 0.0f;
        int c = 0;
        for (; c + 4 <= indexDim; c += 4) {
            FLOAT4 qv = vload4(0, qPtr + c);
            FLOAT4 bv = vload4(0, compressed + c);
            d += (float)qv.x * (float)bv.x + (float)qv.y * (float)bv.y +
                 (float)qv.z * (float)bv.z + (float)qv.w * (float)bv.w;
        }
        for (; c < indexDim; ++c) {
            d += (float)qPtr[c] * (float)compressed[c];
        }
        score += fmax(d, 0.0f);
    }
    scores[(size_t)query * blockCount + block] = score;
}

__kernel void qsa_idx_score_dense(__global const FLOAT* cache,
                                  __global const FLOAT* indexQuery,
                                  __global const FLOAT* gamma,
                                  __global const int* visible,
                                  __global const int* counts,
                                  __global float* scores,
                                  const int length,
                                  const int total,
                                  const int ratio,
                                  const int topK,
                                  const int blockCount,
                                  const int indexHeads,
                                  const int indexDim,
                                  const int ropeDim,
                                  const int stride,
                                  const float epsilon) {
    const int block = get_global_id(0);
    const int query = get_global_id(1);
    if (block >= blockCount || query >= length) {
        return;
    }
    const int complete = max(counts[query], 0) / ratio;
    if (complete <= topK || block >= complete) {
        return;
    }
    __global const int* indices = visible + (size_t)query * total + block * ratio;
    const float invRatio = 1.0f / (float)ratio;
    float sqSum = 0.0f;
    for (int c = 0; c < indexDim; ++c) {
        float mean = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            mean += (float)cache[(size_t)indices[r] * stride + c];
        }
        mean *= invRatio;
        sqSum += mean * mean;
    }
    const float scale = rsqrt(sqSum / (float)indexDim + epsilon);
    __global const FLOAT* cosPtr = cache + (size_t)indices[0] * stride + indexDim;
    __global const FLOAT* sinPtr = cosPtr + ropeDim;
    const int halfRope = ropeDim / 2;
    float score = 0.0f;
    for (int h = 0; h < indexHeads; ++h) {
        __global const FLOAT* qPtr = indexQuery + ((size_t)query * indexHeads + h) * indexDim;
        float d = 0.0f;
        for (int c = 0; c < halfRope; ++c) {
            const int other = c + halfRope;
            float m0 = 0.0f, m1 = 0.0f;
            for (int r = 0; r < ratio; ++r) {
                m0 += (float)cache[(size_t)indices[r] * stride + c];
                m1 += (float)cache[(size_t)indices[r] * stride + other];
            }
            m0 = m0 * invRatio * scale * (float)gamma[c];
            m1 = m1 * invRatio * scale * (float)gamma[other];
            const float k0 = m0 * (float)cosPtr[c] - m1 * (float)sinPtr[c];
            const float k1 = m1 * (float)cosPtr[other] + m0 * (float)sinPtr[other];
            d += (float)qPtr[c] * k0 + (float)qPtr[other] * k1;
        }
        for (int c = ropeDim; c < indexDim; ++c) {
            float mean = 0.0f;
            for (int r = 0; r < ratio; ++r) {
                mean += (float)cache[(size_t)indices[r] * stride + c];
            }
            d += (float)qPtr[c] * (mean * invRatio * scale * (float)gamma[c]);
        }
        score += fmax(d, 0.0f);
    }
    scores[(size_t)query * blockCount + block] = score;
}

inline int qsa_idx_worse(int left, int right, __global const float* scores) {
    return scores[left] != scores[right] ? (scores[left] < scores[right]) : (left > right);
}

__kernel void qsa_idx_select_emit(__global const float* scores,
                                  __global const int* visible,
                                  __global const int* counts,
                                  __global int* selected,
                                  __global int* output,
                                  const int length,
                                  const int retained,
                                  const int total,
                                  const int maskMode,
                                  const int ratio,
                                  const int topK,
                                  const int blockCount,
                                  const int selectedStride,
                                  const int rowStride) {
    const int query = get_global_id(0);
    if (query >= length) {
        return;
    }
    __global int* row = output + (size_t)query * rowStride;
    const int count = maskMode != 0 ? qsa_idx_visible_count(maskMode, retained, total, query) : counts[query];
    if (count <= 0) {
        row[0] = 0;
        return;
    }
    const int complete = count / ratio;
    if (complete <= topK) {
        row[0] = -1;
        return;
    }
    __global const float* rowScores = scores + (size_t)query * blockCount;
    __global int* heap = selected + (size_t)query * selectedStride;
    for (int block = 0; block < complete; ++block) {
        if (block < topK) {
            int pos = block;
            while (pos > 0) {
                const int parent = (pos - 1) / 2;
                if (!qsa_idx_worse(block, heap[parent], rowScores)) {
                    break;
                }
                heap[pos] = heap[parent];
                pos = parent;
            }
            heap[pos] = block;
        } else if (qsa_idx_worse(heap[0], block, rowScores)) {
            int pos = 0;
            while (2 * pos + 1 < topK) {
                int child = 2 * pos + 1;
                if (child + 1 < topK && qsa_idx_worse(heap[child + 1], heap[child], rowScores)) {
                    ++child;
                }
                if (!qsa_idx_worse(heap[child], block, rowScores)) {
                    break;
                }
                heap[pos] = heap[child];
                pos = child;
            }
            heap[pos] = block;
        }
    }
    int outCount = 0;
    if (maskMode != 0) {
        for (int b = 0; b < topK; ++b) {
            const int baseTok = heap[b] * ratio;
            for (int r = 0; r < ratio; ++r) {
                row[1 + outCount++] = baseTok + r;
            }
        }
        for (int tok = complete * ratio; tok < count; ++tok) {
            row[1 + outCount++] = tok;
        }
    } else {
        __global const int* visRow = visible + (size_t)query * total;
        for (int b = 0; b < topK; ++b) {
            const int baseSlot = heap[b] * ratio;
            for (int r = 0; r < ratio; ++r) {
                row[1 + outCount++] = visRow[baseSlot + r];
            }
        }
        for (int slot = complete * ratio; slot < count; ++slot) {
            row[1 + outCount++] = visRow[slot];
        }
    }
    row[0] = outCount;
}

__kernel void sparse_emit_indices(__global int* output, int length, int rowStride, int retained) {
    const size_t tid = get_global_id(0);
    if (retained < 0) {
        if (tid < length) {
            output[tid * rowStride] = -1;
        }
        return;
    }
    const int query = tid / 32;
    const int end = retained + query + 1;
    const int count = min(end, rowStride - 1);
    __global int* row = output + (size_t)query * rowStride;
    const int lane = tid % 32;
    if (lane == 0) {
        row[0] = count;
    }
    for (int i = lane; i < count; i += 32) row[i + 1] = end - count + i;
}
