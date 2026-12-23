//
//  MetalSparseAttentionIndexerShader.hpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MetalSparseAttentionIndexerShader_hpp
#define MetalSparseAttentionIndexerShader_hpp

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "MetalShaderSource.hpp"

static inline MNN_METAL_SHADER(gSparseAttentionIndexer, R"metal(
#include <metal_stdlib>
using namespace metal;

struct QsaIndexerParams {
    int length, indexHeads, indexDim, ropeDim;
    int ratio, topK, retained, total, stride;
    int queryOffset, queryCount, selectedStride, blockCount;
    int maskStride, maskGap, maskMode;
    int sortN;
    int poolBegin, poolEnd;
    int rowStride;
    float epsilon;
};

inline int qsaIdxVisibleCount(constant QsaIndexerParams& params, int query) {
    return params.maskMode == 1 ? params.retained + params.queryOffset + query + 1 : params.total;
}

kernel void qsa_idx_append(const device ftype* indexKey [[buffer(0)]], const device ftype* cosine [[buffer(1)]],
                           const device ftype* sine [[buffer(2)]], device ftype* cache [[buffer(3)]],
                           constant QsaIndexerParams& params [[buffer(4)]], uint element [[thread_position_in_grid]]) {
    if (((params.indexDim | params.ropeDim) & 3) == 0) {
        const int stride4 = params.stride / 4;
        if (element >= uint(params.length * stride4)) {
            return;
        }
        const int token = element / stride4;
        const int channel = element % stride4;
        const int index4 = params.indexDim / 4;
        const int rope4 = params.ropeDim / 4;
        ftype4 result;
        if (channel < index4) {
            result = ((const device ftype4*)indexKey)[size_t(token) * index4 + channel];
        } else if (channel < index4 + rope4) {
            result = ((const device ftype4*)cosine)[size_t(token) * rope4 + channel - index4];
        } else {
            result = ((const device ftype4*)sine)[size_t(token) * rope4 + channel - index4 - rope4];
        }
        ((device ftype4*)cache)[size_t(params.retained) * stride4 + element] = result;
        return;
    }
    if (element >= uint(params.length * params.stride)) {
        return;
    }
    const int token = element / params.stride;
    const int channel = element % params.stride;
    ftype result;
    if (channel < params.indexDim) {
        result = indexKey[token * params.indexDim + channel];
    } else if (channel < params.indexDim + params.ropeDim) {
        result = cosine[token * params.ropeDim + channel - params.indexDim];
    } else {
        result = sine[token * params.ropeDim + channel - params.indexDim - params.ropeDim];
    }
    cache[size_t(params.retained) * params.stride + element] = result;
}

// Store pooled block keys in ftype (half in fp16 mode) to halve scoring bandwidth.
kernel void qsa_idx_pool(const device ftype* cache [[buffer(0)]], const device ftype* gamma [[buffer(1)]],
                         device ftype* blocks [[buffer(2)]], constant QsaIndexerParams& params [[buffer(3)]],
                         threadgroup float* pooled [[threadgroup(0)]],
                         uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int block = params.poolBegin + int(group);
    if (block >= params.poolEnd) {
        return;
    }
    const size_t base = size_t(block * params.ratio) * params.stride;
    float squareSum = 0.0f;
    for (int channel = lane; channel < params.indexDim; channel += 32) {
        float mean = 0.0f;
        for (int offset = 0; offset < params.ratio; ++offset) {
            mean += float(cache[base + size_t(offset) * params.stride + channel]);
        }
        mean /= float(params.ratio);
        pooled[channel] = mean;
        squareSum += mean * mean;
    }
    const float scale = rsqrt(simd_sum(squareSum) / float(params.indexDim) + params.epsilon);
    for (int channel = lane; channel < params.indexDim; channel += 32) {
        pooled[channel] *= scale * float(gamma[channel]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device ftype* cosine = cache + base + params.indexDim;
    const device ftype* sine = cosine + params.ropeDim;
    device ftype* out = blocks + size_t(block) * params.indexDim;
    for (int channel = lane; channel < params.indexDim; channel += 32) {
        float value = pooled[channel];
        if (channel < params.ropeDim) {
            const int halfRope = params.ropeDim / 2;
            const int other = channel < halfRope ? channel + halfRope : channel - halfRope;
            const float sign = channel < halfRope ? -1.0f : 1.0f;
            value = value * float(cosine[channel]) + sign * pooled[other] * float(sine[channel]);
        }
        out[channel] = ftype(value);
    }
}

kernel void qsa_idx_score(const device ftype* cache [[buffer(0)]], const device ftype* indexQuery [[buffer(1)]],
                          const device ftype* gamma [[buffer(2)]], const device int* visible [[buffer(3)]],
                          const device int* counts [[buffer(4)]], device float* scores [[buffer(5)]],
                          constant QsaIndexerParams& params [[buffer(6)]], threadgroup float* pooled [[threadgroup(0)]],
                          uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int block = group.x;
    const int query = group.y;
    const int complete = max(counts[query], 0) / params.ratio;
    if (complete <= params.topK || block >= complete) {
        return;
    }
    const device int* indices = visible + size_t(query) * params.total + block * params.ratio;
    float squareSum = 0.0f;
    for (int channel = lane; channel < params.indexDim; channel += 32) {
        float mean = 0.0f;
        for (int offset = 0; offset < params.ratio; ++offset) {
            mean += float(cache[size_t(indices[offset]) * params.stride + channel]);
        }
        mean /= float(params.ratio);
        pooled[channel] = mean;
        squareSum += mean * mean;
    }
    const float scale = rsqrt(simd_sum(squareSum) / float(params.indexDim) + params.epsilon);
    for (int channel = lane; channel < params.indexDim; channel += 32) {
        pooled[channel] *= scale * float(gamma[channel]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device ftype* cosine = cache + size_t(indices[0]) * params.stride + params.indexDim;
    const device ftype* sine = cosine + params.ropeDim;
    float score = 0.0f;
    for (int head = 0; head < params.indexHeads; ++head) {
        float dot = 0.0f;
        const device ftype* queryData = indexQuery +
            (size_t(params.queryOffset + query) * params.indexHeads + head) * params.indexDim;
        for (int channel = lane; channel < params.indexDim; channel += 32) {
            float compressed = pooled[channel];
            if (channel < params.ropeDim) {
                const int halfRope = params.ropeDim / 2;
                const int other = channel < halfRope ? channel + halfRope : channel - halfRope;
                const float sign = channel < halfRope ? -1.0f : 1.0f;
                compressed = compressed * float(cosine[channel]) + sign * pooled[other] * float(sine[channel]);
            }
            dot += float(queryData[channel]) * compressed;
        }
        score += max(simd_sum(dot), 0.0f);
    }
    if (lane == 0) {
        scores[size_t(query) * params.blockCount + block] = score;
    }
}

// Multi-block pooled scoring: each simdgroup scores 8 blocks while keeping
// indexQuery cached in threadgroup memory, cutting query loads by 8x.
kernel void qsa_idx_score_pooled(const device ftype* blocks [[buffer(0)]], const device ftype* indexQuery [[buffer(1)]],
                                 device float* scores [[buffer(2)]], constant QsaIndexerParams& params [[buffer(3)]],
                                 threadgroup float* qShared [[threadgroup(0)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int query = int(group.y);
    const int complete = qsaIdxVisibleCount(params, query) / params.ratio;
    const int blockBase = int(group.x) * 8;
    if (complete <= params.topK || blockBase >= complete) {
        return;
    }
    const int blockEnd = min(blockBase + 8, complete);
    const int qElems = params.indexHeads * params.indexDim;
    const device ftype* qBase = indexQuery + size_t(params.queryOffset + query) * qElems;
    for (int i = int(lane); i < qElems; i += 32) {
        qShared[i] = float(qBase[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool vec4 = (params.indexDim & 3) == 0;
    const int dim4 = params.indexDim >> 2;
    for (int block = blockBase; block < blockEnd; ++block) {
        const device ftype* compressed = blocks + size_t(block) * params.indexDim;
        float score = 0.0f;
        if (vec4) {
            const device ftype4* b4 = (const device ftype4*)compressed;
            for (int head = 0; head < params.indexHeads; ++head) {
                const threadgroup float4* q4 = (const threadgroup float4*)(qShared + head * params.indexDim);
                float d = 0.0f;
                for (int c = int(lane); c < dim4; c += 32) {
                    d += dot(q4[c], float4(b4[c]));
                }
                score += max(simd_sum(d), 0.0f);
            }
        } else {
            for (int head = 0; head < params.indexHeads; ++head) {
                const threadgroup float* qh = qShared + head * params.indexDim;
                float d = 0.0f;
                for (int c = int(lane); c < params.indexDim; c += 32) {
                    d += qh[c] * float(compressed[c]);
                }
                score += max(simd_sum(d), 0.0f);
            }
        }
        if (lane == 0) {
            scores[size_t(query) * params.blockCount + block] = score;
        }
    }
}

#if IDX_MMA
#define IMMA_BQ 8
#define IMMA_BK 16
#define IMMA_LD (IDX_DIM + 8)
#define IMMA_ND (IDX_DIM / 8)

static inline short2 immaFragCoord(ushort lane) {
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + short(lane % 2) * 2;
    return short2(fn, fm);
}
static inline thread float2& immaElems(thread simdgroup_float8x8& m) {
    return reinterpret_cast<thread float2&>(m.thread_elements());
}

// Prefill MMA block scoring: 1 simdgroup scores an 8-query x 16-block tile
// using simdgroup_half8x8 MMA, reusing Bs across all indexHeads and 8 queries.
kernel void qsa_idx_score_mma(const device ftype* blocks [[buffer(0)]], const device ftype* indexQuery [[buffer(1)]],
                              device float* scores [[buffer(2)]], constant QsaIndexerParams& params [[buffer(3)]],
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const int b0 = int(tgpig.x) * IMMA_BK;
    const int q0 = int(tgpig.y) * IMMA_BQ;
    const int qLast = min(q0 + IMMA_BQ - 1, params.queryCount - 1);
    const int maxComplete = qsaIdxVisibleCount(params, qLast) / params.ratio;
    if (maxComplete <= params.topK || b0 >= maxComplete) {
        return;
    }

    threadgroup half Qs[IMMA_BQ * IMMA_LD];
    threadgroup half Bs[IMMA_BK * IMMA_LD];

    const int dim4 = IDX_DIM / 4;
    for (int i = int(lane); i < IMMA_BK * dim4; i += 32) {
        const int bi = i / dim4;
        const int d = (i % dim4) * 4;
        const int block = b0 + bi;
        half4 v = half4(0.0h);
        if (block < maxComplete) {
            v = half4(*(const device ftype4*)(blocks + size_t(block) * IDX_DIM + d));
        }
        *((threadgroup half4*)&Bs[bi * IMMA_LD + d]) = v;
    }

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int head = 0; head < params.indexHeads; ++head) {
        for (int i = int(lane); i < IMMA_BQ * dim4; i += 32) {
            const int qi = i / dim4;
            const int d = (i % dim4) * 4;
            const int qLocal = q0 + qi;
            half4 v = half4(0.0h);
            if (qLocal < params.queryCount) {
                const size_t off = (size_t(params.queryOffset + qLocal) * params.indexHeads + head) * IDX_DIM + d;
                v = half4(*(const device ftype4*)(indexQuery + off));
            }
            *((threadgroup half4*)&Qs[qi * IMMA_LD + d]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 mS0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 mS1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
#pragma clang loop unroll(full)
        for (int dd = 0; dd < IMMA_ND; ++dd) {
            simdgroup_half8x8 mQ, mB0, mB1;
            simdgroup_load(mQ, Qs + dd * 8, IMMA_LD);
            simdgroup_load(mB0, Bs + dd * 8, IMMA_LD, ulong2(0, 0), true);
            simdgroup_load(mB1, Bs + 8 * IMMA_LD + dd * 8, IMMA_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mS0, mQ, mB0, mS0);
            simdgroup_multiply_accumulate(mS1, mQ, mB1, mS1);
        }
        immaElems(acc0) += fmax(immaElems(mS0), float2(0.0f));
        immaElems(acc1) += fmax(immaElems(mS1), float2(0.0f));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 fc = immaFragCoord(lane);
    const int qLocal = q0 + int(fc.y);
    if (qLocal >= params.queryCount) {
        return;
    }
    const int complete = qsaIdxVisibleCount(params, qLocal) / params.ratio;
    if (complete <= params.topK) {
        return;
    }
    device float* outRow = scores + size_t(qLocal) * params.blockCount;
    const float2 s0 = immaElems(acc0);
    const float2 s1 = immaElems(acc1);
    const int c0 = b0 + int(fc.x);
    if (c0 < complete) {
        outRow[c0] = s0.x;
    }
    if (c0 + 1 < complete) {
        outRow[c0 + 1] = s0.y;
    }
    const int c1 = b0 + 8 + int(fc.x);
    if (c1 < complete) {
        outRow[c1] = s1.x;
    }
    if (c1 + 1 < complete) {
        outRow[c1 + 1] = s1.y;
    }
}
#endif

inline bool qsaIdxWorse(int left, int right, const device float* scores) {
    return scores[left] != scores[right] ? scores[left] < scores[right] : left > right;
}

kernel void qsa_idx_select(const device float* scores [[buffer(0)]], const device int* counts [[buffer(1)]],
                           device int* selected [[buffer(2)]], constant QsaIndexerParams& params [[buffer(3)]],
                           uint query [[thread_position_in_grid]]) {
    if (query >= uint(params.queryCount)) {
        return;
    }
    const int complete = (params.maskMode != 0 ? qsaIdxVisibleCount(params, query) : max(counts[query], 0)) / params.ratio;
    if (complete <= params.topK) {
        return;
    }
    const device float* rowScores = scores + size_t(query) * params.blockCount;
    device int* heap = selected + size_t(query) * params.selectedStride;
    for (int block = 0; block < complete; ++block) {
        if (block < params.topK) {
            int position = block;
            while (position > 0) {
                const int parent = (position - 1) / 2;
                if (!qsaIdxWorse(block, heap[parent], rowScores)) {
                    break;
                }
                heap[position] = heap[parent];
                position = parent;
            }
            heap[position] = block;
        } else if (qsaIdxWorse(heap[0], block, rowScores)) {
            int position = 0;
            while (2 * position + 1 < params.topK) {
                int child = 2 * position + 1;
                if (child + 1 < params.topK && qsaIdxWorse(heap[child + 1], heap[child], rowScores)) {
                    ++child;
                }
                if (!qsaIdxWorse(heap[child], block, rowScores)) {
                    break;
                }
                heap[position] = heap[child];
                position = child;
            }
            heap[position] = block;
        }
    }
}

kernel void qsa_idx_select_sort(const device float* scores [[buffer(0)]], const device int* counts [[buffer(1)]],
                                device int* selected [[buffer(2)]], constant QsaIndexerParams& params [[buffer(3)]],
                                threadgroup ulong* keys [[threadgroup(0)]],
                                uint query [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint tgSize [[threads_per_threadgroup]]) {
    const int complete = (params.maskMode != 0 ? qsaIdxVisibleCount(params, query) : max(counts[query], 0)) / params.ratio;
    if (complete <= params.topK) {
        return;
    }
    const device float* rowScores = scores + size_t(query) * params.blockCount;
    const int N = params.sortN;
    const int stride = int(tgSize);
    for (int i = int(tid); i < N; i += stride) {
        ulong key = 0;
        if (i < complete) {
            uint bits = as_type<uint>(rowScores[i]);
            bits ^= (bits >> 31) ? 0xFFFFFFFFu : 0x80000000u;
            key = (ulong(bits) << 32) | ulong(uint(~uint(i)));
        }
        keys[i] = key;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = int(tid); i < N; i += stride) {
                const int l = i ^ j;
                if (l > i) {
                    const ulong a = keys[i], b = keys[l];
                    const bool swap = ((i & k) == 0) ? (a > b) : (a < b);
                    if (swap) { keys[i] = b; keys[l] = a; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device int* out = selected + size_t(query) * params.selectedStride;
    for (int i = int(tid); i < N; i += stride) {
        const int rank = N - 1 - i;
        if (rank < params.topK) {
            out[rank] = int(~uint(keys[i] & 0xFFFFFFFFu));
        }
    }
}

kernel void qsa_idx_emit(const device int* visible [[buffer(0)]], const device int* counts [[buffer(1)]],
                         const device int* selected [[buffer(2)]], device int* output [[buffer(3)]],
                         constant QsaIndexerParams& params [[buffer(4)]],
                         uint query [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int qAbs = params.queryOffset + int(query);
    const int count = params.maskMode != 0 ? qsaIdxVisibleCount(params, int(query)) : counts[query];
    device int* row = output + size_t(qAbs) * params.rowStride;
    if (count <= 0) {
        if (lane == 0) {
            row[0] = 0;
        }
        return;
    }
    const int complete = count / params.ratio;
    if (complete <= params.topK) {
        if (lane == 0) {
            row[0] = -1;
        }
        return;
    }
    const int chosenTokens = params.topK * params.ratio;
    const int totalOut = chosenTokens + (count % params.ratio);
    if (lane == 0) {
        row[0] = totalOut;
    }
    const device int* sel = selected + size_t(query) * params.selectedStride;
    if (params.maskMode != 0) {
        for (int b = int(lane); b < params.topK; b += 32) {
            const int baseTok = sel[b] * params.ratio;
            const int outOff = 1 + b * params.ratio;
            if (params.ratio == 4) {
                // The count header can leave the token list aligned to only one int.
                *((device packed_int4*)(row + outOff)) = packed_int4(baseTok, baseTok + 1, baseTok + 2, baseTok + 3);
            } else {
                for (int r = 0; r < params.ratio; ++r) {
                    row[outOff + r] = baseTok + r;
                }
            }
        }
        for (int rem = int(lane); rem < (count % params.ratio); rem += 32) {
            row[1 + chosenTokens + rem] = complete * params.ratio + rem;
        }
    } else {
        const device int* visRow = visible + size_t(query) * params.total;
        for (int slot = int(lane); slot < totalOut; slot += 32) {
            const int visibleSlot = slot < chosenTokens
                ? sel[slot / params.ratio] * params.ratio + (slot % params.ratio)
                : complete * params.ratio + (slot - chosenTokens);
            row[1 + slot] = visRow[visibleSlot];
        }
    }
}

kernel void sparse_emit_indices(device int* output [[buffer(0)]], constant QsaIndexerParams& params [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    if (params.ratio > 0) {
        if (tid < uint(params.length)) {
            output[size_t(tid) * params.rowStride] = -1;
        }
        return;
    }
    int query = int(tid / 32);
    int end = params.retained + query + 1;
    int count = min(end, params.rowStride - 1);
    device int* row = output + size_t(query) * params.rowStride;
    int lane = int(tid % 32);
    if (lane == 0) {
        row[0] = count;
    }
    for (int i = lane; i < count; i += 32) row[i + 1] = end - count + i;
}
)metal");

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif
#endif /* MetalSparseAttentionIndexerShader_hpp */
