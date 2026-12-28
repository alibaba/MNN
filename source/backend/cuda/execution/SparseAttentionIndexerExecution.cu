//
//  SparseAttentionIndexerExecution.cu
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include <cuda_fp16.h>
#include <algorithm>
#include <climits>
#include <limits>
#include <memory>
#include "backend/cuda/core/CUDABackend.hpp"
#include "core/StatePolicies.hpp"
#include "core/AttentionCommon.hpp"
#include "core/AttentionState.hpp"

namespace MNN {
namespace CUDA {

namespace {

template <typename T>
__device__ __forceinline__ float qsaToFloat(T v);

template <>
__device__ __forceinline__ float qsaToFloat<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float qsaToFloat<half>(half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T qsaFromFloat(float v);

template <>
__device__ __forceinline__ float qsaFromFloat<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ half qsaFromFloat<half>(float v) {
    return __float2half(v);
}

__device__ __forceinline__ int qsaIdxVisibleCount(int maskMode, int retained, int total, int query) {
    return maskMode == 1 ? retained + query + 1 : total;
}

template <typename T>
__global__ void qsaIdxAppendKernel(const T* indexKey, const T* cosine, const T* sine, T* cache,
                                   int length, int retained, int indexDim, int ropeDim, int stride) {
    const int elem = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem >= length * stride) {
        return;
    }
    const int token = elem / stride;
    const int ch = elem % stride;
    T val;
    if (ch < indexDim) {
        val = indexKey[token * indexDim + ch];
    } else if (ch < indexDim + ropeDim) {
        val = cosine[token * ropeDim + (ch - indexDim)];
    } else {
        val = sine[token * ropeDim + (ch - indexDim - ropeDim)];
    }
    cache[size_t(retained) * stride + elem] = val;
}

template <typename MaskT>
__global__ void qsaIdxVisibleKernel(const MaskT* mask, int* visible, int* counts,
                                    int length, int retained, int total,
                                    int maskMode, int maskStride, int maskGap, bool intMask) {
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= length) {
        return;
    }
    int count = 0;
    bool invalid = false;
    int* visRow = visible + size_t(query) * total;
    for (int token = 0; token < total; ++token) {
        bool keep = false;
        if (maskMode == 1) {
            keep = token <= retained + query;
        } else if (maskMode == 2 || token < maskGap) {
            keep = true;
        } else {
            const size_t off = size_t(query) * maskStride + (token - maskGap);
            keep = intMask ? (static_cast<int>(qsaToFloat(mask[off])) != 0) : (qsaToFloat(mask[off]) == 0.0f);
        }
        if (keep && token > retained + query) {
            invalid = true;
        }
        if (keep) {
            visRow[count++] = token;
        }
    }
    counts[query] = invalid ? 0 : count;
}

template <>
__global__ void qsaIdxVisibleKernel<int>(const int* mask, int* visible, int* counts,
                                         int length, int retained, int total,
                                         int maskMode, int maskStride, int maskGap, bool) {
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= length) {
        return;
    }
    int count = 0;
    bool invalid = false;
    int* visRow = visible + size_t(query) * total;
    for (int token = 0; token < total; ++token) {
        bool keep = false;
        if (maskMode == 1) {
            keep = token <= retained + query;
        } else if (maskMode == 2 || token < maskGap) {
            keep = true;
        } else {
            const size_t off = size_t(query) * maskStride + (token - maskGap);
            keep = mask[off] != 0;
        }
        if (keep && token > retained + query) {
            invalid = true;
        }
        if (keep) {
            visRow[count++] = token;
        }
    }
    counts[query] = invalid ? 0 : count;
}

template <typename T>
__global__ void qsaIdxPoolKernel(const T* cache, const T* gamma, T* blocks,
                                 int poolBegin, int poolEnd, int ratio,
                                 int indexDim, int ropeDim, int stride, float epsilon) {
    const int block = poolBegin + blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= poolEnd) {
        return;
    }
    const size_t base = size_t(block * ratio) * stride;
    const float invRatio = 1.0f / float(ratio);
    float sqSum = 0.0f;
    for (int c = 0; c < indexDim; ++c) {
        float m = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            m += qsaToFloat(cache[base + size_t(r) * stride + c]);
        }
        m *= invRatio;
        sqSum += m * m;
    }
    const float scale = rsqrtf(sqSum / float(indexDim) + epsilon);
    const T* cosPtr = cache + base + indexDim;
    const T* sinPtr = cosPtr + ropeDim;
    T* out = blocks + size_t(block) * indexDim;
    const int halfRope = ropeDim / 2;
    for (int c = 0; c < halfRope; ++c) {
        const int other = c + halfRope;
        float m0 = 0.0f, m1 = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            m0 += qsaToFloat(cache[base + size_t(r) * stride + c]);
            m1 += qsaToFloat(cache[base + size_t(r) * stride + other]);
        }
        m0 = m0 * invRatio * scale * qsaToFloat(gamma[c]);
        m1 = m1 * invRatio * scale * qsaToFloat(gamma[other]);
        out[c] = qsaFromFloat<T>(m0 * qsaToFloat(cosPtr[c]) - m1 * qsaToFloat(sinPtr[c]));
        out[other] = qsaFromFloat<T>(m1 * qsaToFloat(cosPtr[other]) + m0 * qsaToFloat(sinPtr[other]));
    }
    for (int c = ropeDim; c < indexDim; ++c) {
        float m = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            m += qsaToFloat(cache[base + size_t(r) * stride + c]);
        }
        out[c] = qsaFromFloat<T>(m * invRatio * scale * qsaToFloat(gamma[c]));
    }
}

template <typename T>
__global__ void qsaIdxScorePooledKernel(const T* blocks, const T* indexQuery, float* scores,
                                        int length, int retained, int total, int maskMode,
                                        int ratio, int topK, int blockCount, int indexHeads, int indexDim) {
    const int block = blockIdx.x * blockDim.x + threadIdx.x;
    const int query = blockIdx.y;
    if (block >= blockCount || query >= length) {
        return;
    }
    const int complete = qsaIdxVisibleCount(maskMode, retained, total, query) / ratio;
    if (complete <= topK || block >= complete) {
        return;
    }
    const T* compressed = blocks + size_t(block) * indexDim;
    float score = 0.0f;
    for (int h = 0; h < indexHeads; ++h) {
        const T* qPtr = indexQuery + (size_t(query) * indexHeads + h) * indexDim;
        float d = 0.0f;
        for (int c = 0; c < indexDim; ++c) {
            d += qsaToFloat(qPtr[c]) * qsaToFloat(compressed[c]);
        }
        score += fmaxf(d, 0.0f);
    }
    scores[size_t(query) * blockCount + block] = score;
}

template <typename T>
__global__ void qsaIdxScoreDenseKernel(const T* cache, const T* indexQuery, const T* gamma,
                                       const int* visible, const int* counts, float* scores,
                                       int length, int total, int ratio, int topK, int blockCount,
                                       int indexHeads, int indexDim, int ropeDim, int stride, float epsilon) {
    const int block = blockIdx.x * blockDim.x + threadIdx.x;
    const int query = blockIdx.y;
    if (block >= blockCount || query >= length) {
        return;
    }
    const int complete = max(counts[query], 0) / ratio;
    if (complete <= topK || block >= complete) {
        return;
    }
    const int* indices = visible + size_t(query) * total + block * ratio;
    const float invRatio = 1.0f / float(ratio);
    float sqSum = 0.0f;
    for (int c = 0; c < indexDim; ++c) {
        float m = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            m += qsaToFloat(cache[size_t(indices[r]) * stride + c]);
        }
        m *= invRatio;
        sqSum += m * m;
    }
    const float scale = rsqrtf(sqSum / float(indexDim) + epsilon);
    const T* cosPtr = cache + size_t(indices[0]) * stride + indexDim;
    const T* sinPtr = cosPtr + ropeDim;
    const int halfRope = ropeDim / 2;
    float score = 0.0f;
    for (int h = 0; h < indexHeads; ++h) {
        const T* qPtr = indexQuery + (size_t(query) * indexHeads + h) * indexDim;
        float d = 0.0f;
        for (int c = 0; c < halfRope; ++c) {
            const int other = c + halfRope;
            float m0 = 0.0f, m1 = 0.0f;
            for (int r = 0; r < ratio; ++r) {
                m0 += qsaToFloat(cache[size_t(indices[r]) * stride + c]);
                m1 += qsaToFloat(cache[size_t(indices[r]) * stride + other]);
            }
            m0 = m0 * invRatio * scale * qsaToFloat(gamma[c]);
            m1 = m1 * invRatio * scale * qsaToFloat(gamma[other]);
            const float k0 = m0 * qsaToFloat(cosPtr[c]) - m1 * qsaToFloat(sinPtr[c]);
            const float k1 = m1 * qsaToFloat(cosPtr[other]) + m0 * qsaToFloat(sinPtr[other]);
            d += qsaToFloat(qPtr[c]) * k0 + qsaToFloat(qPtr[other]) * k1;
        }
        for (int c = ropeDim; c < indexDim; ++c) {
            float m = 0.0f;
            for (int r = 0; r < ratio; ++r) {
                m += qsaToFloat(cache[size_t(indices[r]) * stride + c]);
            }
            d += qsaToFloat(qPtr[c]) * (m * invRatio * scale * qsaToFloat(gamma[c]));
        }
        score += fmaxf(d, 0.0f);
    }
    scores[size_t(query) * blockCount + block] = score;
}

__device__ __forceinline__ bool qsaIdxWorse(int left, int right, const float* scores) {
    return scores[left] != scores[right] ? (scores[left] < scores[right]) : (left > right);
}

__global__ void qsaIdxSelectEmitKernel(const float* scores, const int* visible, const int* counts,
                                       int* selected, int* output, int length, int retained, int total,
                                       int maskMode, int ratio, int topK, int blockCount,
                                       int selectedStride, int rowStride) {
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= length) {
        return;
    }
    int* row = output + size_t(query) * rowStride;
    const int count = maskMode != 0 ? qsaIdxVisibleCount(maskMode, retained, total, query) : counts[query];
    if (count <= 0) {
        row[0] = 0;
        return;
    }
    const int complete = count / ratio;
    if (complete <= topK) {
        row[0] = -1;
        return;
    }
    const float* rowScores = scores + size_t(query) * blockCount;
    int* heap = selected + size_t(query) * selectedStride;
    for (int block = 0; block < complete; ++block) {
        if (block < topK) {
            int pos = block;
            while (pos > 0) {
                const int parent = (pos - 1) / 2;
                if (!qsaIdxWorse(block, heap[parent], rowScores)) {
                    break;
                }
                heap[pos] = heap[parent];
                pos = parent;
            }
            heap[pos] = block;
        } else if (qsaIdxWorse(heap[0], block, rowScores)) {
            int pos = 0;
            while (2 * pos + 1 < topK) {
                int child = 2 * pos + 1;
                if (child + 1 < topK && qsaIdxWorse(heap[child + 1], heap[child], rowScores)) {
                    ++child;
                }
                if (!qsaIdxWorse(heap[child], block, rowScores)) {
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
        const int* visRow = visible + size_t(query) * total;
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

__global__ void sparseEmitIndicesKernel(int* output, int length, int rowStride, int retained) {
    if (retained >= 0) {
        const int end = retained + int(blockIdx.x) + 1;
        const int count = min(end, rowStride - 1);
        int* row = output + size_t(blockIdx.x) * rowStride;
        if (threadIdx.x == 0) {
            row[0] = count;
        }
        for (int i = threadIdx.x; i < count; i += blockDim.x) row[i + 1] = end - count + i;
        return;
    }
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= length) {
        return;
    }
    output[size_t(query) * rowStride] = -1;
}

static bool ensureCudaBuf(void*& ptr, size_t& cap, size_t bytes) {
    if (bytes == 0) {
        bytes = 16;
    }
    if (ptr && cap >= bytes) {
        return true;
    }
    const size_t grown = std::max(bytes, cap + std::max<size_t>(cap / 2, 4096));
    void* next = nullptr;
    if (cudaMalloc(&next, grown) != cudaSuccess) {
        return false;
    }
    if (ptr) {
        cudaFree(ptr);
    }
    ptr = next;
    cap = grown;
    return true;
}

} // namespace

class SparseAttentionIndexerExecution : public Execution {
    struct Cache {
        static constexpr const char* storageType = "MNN.CUDA.Index";
        int length = 0;
        void* tokens = nullptr;
        void* blocks = nullptr;
        int capacity = 0;
        int blockCount = 0;
        int blockCapacity = 0;
        int indexDim = 0;
        int ropeDim = 0;
        bool fp16 = false;
        ~Cache() {
            if (tokens) {
                cudaFree(tokens);
            }
            if (blocks) {
                cudaFree(blocks);
            }
        }
    };

public:
    SparseAttentionIndexerExecution(const Op* op, Backend* backend) : Execution(backend), mOp(op) {
        bindSparseAttentionState(mIndexerCache, backend, op);
    }

    ~SparseAttentionIndexerExecution() override {
        if (mVisibleBuf) {
            cudaFree(mVisibleBuf);
        }
        if (mCountsBuf) {
            cudaFree(mCountsBuf);
        }
        if (mScoresBuf) {
            cudaFree(mScoresBuf);
        }
        if (mSelectedBuf) {
            cudaFree(mSelectedBuf);
        }
    }

    bool onBindState(StateEntry& entry) override { return mIndexerCache.bindAttentionState(entry); }

    bool onClone(Backend* bn, const Op* op, Execution** dst) override {
        if (!dst) {
            return true;
        }
        auto execution = new SparseAttentionIndexerExecution(op, bn);
        *dst = execution;
        return true;
    }

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        return outputs.size() == 1 && sparseIndexerRowStride(mOp, inputs) ? NO_ERROR : INPUT_DATA_ERROR;
    }

    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        const int length = inputs[0]->length(1);
        SparseAttentionStep step;
        auto code = planSparseAttention(mIndexerCache.context(), mIndexerCache.length(), length, step);
        if (code != NO_ERROR) {
            return code;
        }
        if (mOp->main_as_SparseAttentionIndexerParam()->algorithm() == SparseAttentionAlgorithm_SlidingWindow) {
            sparseEmitIndicesKernel<<<length, 128>>>(reinterpret_cast<int*>(outputs[0]->deviceId()),
                                                    length, outputs[0]->length(2), step.keptLen);
            if (cudaPeekAtLastError() != cudaSuccess) {
                return INVALID_VALUE;
            }
            mIndexerCache.stage(step.committedLen);
            return NO_ERROR;
        }
        auto cudaBn = static_cast<CUDABackend*>(backend());
        return cudaBn->useFp16() ? runTyped<half>(inputs, outputs, step)
                                 : runTyped<float>(inputs, outputs, step);
    }

private:
    template <typename T>
    ErrorCode runTyped(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                       const SparseAttentionStep& step) {
        const int length = step.appendLen;
        const QSAConfig config(mOp->main_as_SparseAttentionIndexerParam());
        const int indexHeads = inputs[0]->length(2);
        const int indexDim = inputs[0]->length(3);
        const int ropeDim = inputs[3]->length(2);
        const int ratio = config.ratio;
        const int topK = config.topK;
        const float epsilon = config.epsilon;
        const int rowStride = outputs[0]->length(2);
        const bool intMask = inputs[5]->getType().code == halide_type_int;
        const bool isFp16 = sizeof(T) == 2;

        const int retained = step.keptLen;
        const int64_t stride64 = int64_t(indexDim) + 2 * int64_t(ropeDim);
        const int total = step.committedLen;
        int maskMode = 0, maskStride = total, maskGap = 0;
        auto code = parseSparseAttentionMaskDims(inputs[5], length, total, maskMode, maskStride, maskGap);
        if (code != NO_ERROR) {
            return code;
        }
        if (stride64 > INT_MAX / total) {
            return NOT_SUPPORT;
        }
        const bool differentShape = mIndexerCache->indexDim != indexDim || mIndexerCache->ropeDim != ropeDim ||
                                    mIndexerCache->fp16 != isFp16;
        if (retained > 0 && differentShape) {
            return INPUT_DATA_ERROR;
        }
        const int stride = static_cast<int>(stride64);

        int capacity = differentShape ? 0 : mIndexerCache->capacity;
        if (!mIndexerCache->tokens || capacity < total || step.hasCompaction() || differentShape) {
            capacity = step.tokenCapacity(capacity, stride);
            void* nextTokens = nullptr;
            if (cudaMalloc(&nextTokens, size_t(capacity) * stride * sizeof(T)) != cudaSuccess) {
                return OUT_OF_MEMORY;
            }
            if (retained > 0 && mIndexerCache->tokens) {
                cudaError_t err = cudaSuccess;
                step.copyRetained([&](int src, int dst, int count) {
                    if (err != cudaSuccess) {
                        return;
                    }
                    err = cudaMemcpy(static_cast<T*>(nextTokens) + size_t(dst) * stride,
                                     static_cast<const T*>(mIndexerCache->tokens) + size_t(src) * stride,
                                     size_t(count) * stride * sizeof(T), cudaMemcpyDeviceToDevice);
                });
                if (err != cudaSuccess) {
                    cudaFree(nextTokens);
                    return INVALID_VALUE;
                }
            }
            if (mIndexerCache->tokens) {
                cudaFree(mIndexerCache->tokens);
            }
            mIndexerCache->tokens = nextTokens;
            mIndexerCache->capacity = capacity;
        }
        mIndexerCache->indexDim = indexDim;
        mIndexerCache->ropeDim = ropeDim;
        mIndexerCache->fp16 = isFp16;

        if (differentShape) {
            mIndexerCache->blockCapacity = 0;
        }
        mIndexerCache->blockCount = validQSABlocks(step, mIndexerCache->blockCount, ratio);

        const T* indexQuery = reinterpret_cast<const T*>(inputs[0]->deviceId());
        const T* indexKey = reinterpret_cast<const T*>(inputs[1]->deviceId());
        const T* gamma = reinterpret_cast<const T*>(inputs[2]->deviceId());
        const T* cosine = reinterpret_cast<const T*>(inputs[3]->deviceId());
        const T* sine = reinterpret_cast<const T*>(inputs[4]->deviceId());
        int* output = reinterpret_cast<int*>(outputs[0]->deviceId());

        const int appendElems = length * stride;
        qsaIdxAppendKernel<T><<<(appendElems + 255) / 256, 256>>>(
            indexKey, cosine, sine, static_cast<T*>(mIndexerCache->tokens), length, retained, indexDim, ropeDim, stride);

        const int completeBlocks = total / ratio;
        const bool needsSelection = completeBlocks > topK;
        const bool fastDense = maskMode != 0 && !needsSelection;
        if (fastDense) {
            sparseEmitIndicesKernel<<<(length + 255) / 256, 256>>>(output, length, rowStride, -1);
            if (cudaPeekAtLastError() != cudaSuccess) {
                return INVALID_VALUE;
            }
            mIndexerCache.stage(total);
            return NO_ERROR;
        }

        const int blockCount = std::max(1, completeBlocks);
        const int selectedStride = std::min(topK, blockCount);
        const bool pooledBlocks = maskMode != 0 && needsSelection;
        if (pooledBlocks && completeBlocks > mIndexerCache->blockCount) {
            if (!mIndexerCache->blocks || mIndexerCache->blockCapacity < completeBlocks) {
                const int grown = std::max(completeBlocks, mIndexerCache->blockCapacity + std::max(mIndexerCache->blockCapacity / 2, 256));
                void* nextBlocks = nullptr;
                if (cudaMalloc(&nextBlocks, size_t(grown) * indexDim * sizeof(T)) != cudaSuccess) {
                    return OUT_OF_MEMORY;
                }
                if (mIndexerCache->blocks && mIndexerCache->blockCount > 0) {
                    if (cudaMemcpy(nextBlocks, mIndexerCache->blocks, size_t(mIndexerCache->blockCount) * indexDim * sizeof(T),
                                   cudaMemcpyDeviceToDevice) != cudaSuccess) {
                        cudaFree(nextBlocks);
                        return INVALID_VALUE;
                    }
                }
                if (mIndexerCache->blocks) {
                    cudaFree(mIndexerCache->blocks);
                }
                mIndexerCache->blocks = nextBlocks;
                mIndexerCache->blockCapacity = grown;
            }
            const int newBlocks = completeBlocks - mIndexerCache->blockCount;
            qsaIdxPoolKernel<T><<<(newBlocks + 255) / 256, 256>>>(
                static_cast<const T*>(mIndexerCache->tokens), gamma, static_cast<T*>(mIndexerCache->blocks),
                mIndexerCache->blockCount, completeBlocks, ratio, indexDim, ropeDim, stride, epsilon);
            mIndexerCache->blockCount = completeBlocks;
        }

        if (!ensureCudaBuf(mVisibleBuf, mVisibleCap, maskMode == 0 ? size_t(length) * total * sizeof(int) : 16) ||
            !ensureCudaBuf(mCountsBuf, mCountsCap, size_t(length) * sizeof(int)) ||
            !ensureCudaBuf(mScoresBuf, mScoresCap, needsSelection ? size_t(length) * blockCount * sizeof(float) : 16) ||
            !ensureCudaBuf(mSelectedBuf, mSelectedCap, needsSelection ? size_t(length) * selectedStride * sizeof(int) : 16)) {
            return OUT_OF_MEMORY;
        }

        if (maskMode == 0) {
            if (intMask) {
                qsaIdxVisibleKernel<int><<<(length + 255) / 256, 256>>>(
                    reinterpret_cast<const int*>(inputs[5]->deviceId()),
                    static_cast<int*>(mVisibleBuf), static_cast<int*>(mCountsBuf),
                    length, retained, total, maskMode, maskStride, maskGap, true);
            } else {
                qsaIdxVisibleKernel<T><<<(length + 255) / 256, 256>>>(
                    reinterpret_cast<const T*>(inputs[5]->deviceId()),
                    static_cast<int*>(mVisibleBuf), static_cast<int*>(mCountsBuf),
                    length, retained, total, maskMode, maskStride, maskGap, false);
            }
        }

        if (needsSelection) {
            dim3 grid((blockCount + 255) / 256, length);
            if (pooledBlocks) {
                qsaIdxScorePooledKernel<T><<<grid, 256>>>(
                    static_cast<const T*>(mIndexerCache->blocks), indexQuery, static_cast<float*>(mScoresBuf),
                    length, retained, total, maskMode, ratio, topK, blockCount, indexHeads, indexDim);
            } else {
                qsaIdxScoreDenseKernel<T><<<grid, 256>>>(
                    static_cast<const T*>(mIndexerCache->tokens), indexQuery, gamma,
                    static_cast<const int*>(mVisibleBuf), static_cast<const int*>(mCountsBuf),
                    static_cast<float*>(mScoresBuf), length, total, ratio, topK, blockCount,
                    indexHeads, indexDim, ropeDim, stride, epsilon);
            }
        }

        qsaIdxSelectEmitKernel<<<(length + 255) / 256, 256>>>(
            static_cast<const float*>(mScoresBuf), static_cast<const int*>(mVisibleBuf),
            static_cast<const int*>(mCountsBuf), static_cast<int*>(mSelectedBuf), output,
            length, retained, total, maskMode, ratio, topK, blockCount, selectedStride, rowStride);

        if (cudaPeekAtLastError() != cudaSuccess) {
            return INVALID_VALUE;
        }
        mIndexerCache.stage(total);
        return NO_ERROR;
    }

    const Op* mOp;
    SparseCacheBinding<Cache> mIndexerCache;
    void* mVisibleBuf = nullptr;
    void* mCountsBuf = nullptr;
    void* mScoresBuf = nullptr;
    void* mSelectedBuf = nullptr;
    size_t mVisibleCap = 0;
    size_t mCountsCap = 0;
    size_t mScoresCap = 0;
    size_t mSelectedCap = 0;
};

class SparseAttentionIndexerCreator : public CUDABackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        if (!op->main_as_SparseAttentionIndexerParam()) {
            return nullptr;
        }
        return new SparseAttentionIndexerExecution(op, backend);
    }
};

static CUDACreatorRegister<SparseAttentionIndexerCreator> __init_sparse_attn_indexer(OpType_SparseAttentionIndexer);

} // namespace CUDA
} // namespace MNN
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
