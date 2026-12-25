//
//  CPUSparseAttentionIndexer.cpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include "CPUAttention.hpp"
#include "CPUBackend.hpp"
#include "compute/CommonOptFunction.h"
#include "core/Concurrency.h"
#include "core/StatePolicies.hpp"
#include "core/AttentionState.hpp"

namespace MNN {

static constexpr int kIndexerQueryTile = 8;

static void appendIndexerTokens(std::vector<uint8_t>& tokens, const uint8_t* key, const uint8_t* cosine,
                                const uint8_t* sine, const SparseAttentionStep& step,
                                int indexDim, int ropeDim, size_t elemBytes) {
    const int stride = indexDim + 2 * ropeDim;
    const size_t rowBytes = static_cast<size_t>(stride) * elemBytes;
    const size_t keyBytes = static_cast<size_t>(indexDim) * elemBytes;
    const size_t ropeBytes = static_cast<size_t>(ropeDim) * elemBytes;
    resizeSparseTokens(tokens, rowBytes, step);
    for (int token = 0; token < step.appendLen; ++token) {
        uint8_t* row = tokens.data() + static_cast<size_t>(step.keptLen + token) * rowBytes;
        ::memcpy(row, key + static_cast<size_t>(token) * keyBytes, keyBytes);
        ::memcpy(row + keyBytes, cosine + static_cast<size_t>(token) * ropeBytes, ropeBytes);
        ::memcpy(row + keyBytes + ropeBytes, sine + static_cast<size_t>(token) * ropeBytes, ropeBytes);
    }
}

static void poolIndexerBlock(const uint8_t* tokens, const CoreFunctions* core, bool useLowp, const int* indices,
                             int first, int ratio, int indexDim, int ropeDim, const float* gamma, float epsilon,
                             float* pooled, float* rowScratch) {
    const int stride = indexDim + 2 * ropeDim;
    const size_t elemBytes = useLowp ? 2 : 4;
    const size_t rowBytes = static_cast<size_t>(stride) * elemBytes;
    std::fill(pooled, pooled + indexDim, 0.0f);
    for (int offset = 0; offset < ratio; ++offset) {
        const int token = indices ? indices[offset] : first + offset;
        const uint8_t* rawBytes = tokens + static_cast<size_t>(token) * rowBytes;
        const float* raw = reinterpret_cast<const float*>(rawBytes);
        if (useLowp) {
            core->MNNLowpToFp32(reinterpret_cast<const int16_t*>(rawBytes), rowScratch, indexDim);
            raw = rowScratch;
        }
        for (int channel = 0; channel < indexDim; ++channel) {
            pooled[channel] += raw[channel];
        }
    }
    float squareSum = 0.0f;
    const float invRatio = 1.0f / static_cast<float>(ratio);
    for (int channel = 0; channel < indexDim; ++channel) {
        pooled[channel] *= invRatio;
        squareSum += pooled[channel] * pooled[channel];
    }
    const float scale = 1.0f / std::sqrt(squareSum / indexDim + epsilon);
    for (int channel = 0; channel < indexDim; ++channel) {
        pooled[channel] *= scale * gamma[channel];
    }
    const uint8_t* firstRowBytes = tokens + static_cast<size_t>(indices ? indices[0] : first) * rowBytes;
    const float* cosine = reinterpret_cast<const float*>(firstRowBytes) + indexDim;
    const float* sine = cosine + ropeDim;
    if (useLowp) {
        core->MNNLowpToFp32(reinterpret_cast<const int16_t*>(firstRowBytes) + indexDim, rowScratch, 2 * ropeDim);
        cosine = rowScratch;
        sine = rowScratch + ropeDim;
    }
    for (int channel = 0; channel < ropeDim / 2; ++channel) {
        const int other = channel + ropeDim / 2;
        const float a = pooled[channel];
        const float b = pooled[other];
        pooled[channel] = a * cosine[channel] - b * sine[channel];
        pooled[other] = b * cosine[other] + a * sine[other];
    }
}

static float scoreIndexerBlock(const CoreFunctions* core, const float* query, const void* block, int heads, int dim) {
    float score = 0.0f;
    int head = 0;
    for (; head + 4 <= heads; head += 4) {
        const float* q0 = query + static_cast<size_t>(head) * dim;
        float dots[4];
        core->MNNSparseAttnDot4(q0, block, dim, dots);
        score += std::max(dots[0], 0.0f) + std::max(dots[1], 0.0f) +
                 std::max(dots[2], 0.0f) + std::max(dots[3], 0.0f);
    }
    for (; head < heads; ++head) {
        score += std::max(core->MNNSparseAttnDot(query + static_cast<size_t>(head) * dim, block, dim), 0.0f);
    }
    return score;
}

class CPUSparseAttentionIndexer : public Execution {
    using Rank = std::pair<float, int>;
    struct Cache {
        static constexpr const char* storageType = "MNN.CPU.Index";
        int length = 0;
        int indexDim = 0;
        int ropeDim = 0;
        size_t elemBytes = 0;
        std::vector<uint8_t> tokens;
        std::vector<uint8_t> blocks;
    };

public:
    CPUSparseAttentionIndexer(Backend* backend, const Op* op) : Execution(backend), mOp(op) {
        bindSparseAttentionState(mIndexerCache, backend, op);
        if (op->main_as_SparseAttentionIndexerParam()->algorithm() == SparseAttentionAlgorithm_SlidingWindow) {
            return;
        }
        const QSAConfig config(op->main_as_SparseAttentionIndexerParam());
        mRatio = config.ratio;
        mTopK = config.topK;
        mEpsilon = config.epsilon;
    }

    bool onBindState(StateEntry& entry) override { return mIndexerCache.bindAttentionState(entry); }

    bool onClone(Backend* target, const Op* op, Execution** destination) override {
        if (!destination) {
            return true;
        }
        auto execution = new CPUSparseAttentionIndexer(target, op);
        *destination = execution;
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
            const int stride = outputs[0]->length(2);
            int* row = outputs[0]->host<int>();
            for (int q = 0; q < length; ++q, row += stride) {
                const int end = step.keptLen + q + 1;
                row[0] = std::min(end, stride - 1);
                for (int i = 1; i <= row[0]; ++i) row[i] = end - row[0] + i - 1;
            }
            mIndexerCache.stage(step.committedLen);
            return NO_ERROR;
        }
        const int indexHeads = inputs[0]->length(2);
        const int indexDim = inputs[0]->length(3);
        const int ropeDim = inputs[3]->length(2);
        const int rowStride = outputs[0]->length(2);

        auto cpuBn = static_cast<CPUBackend*>(backend());
        auto core = cpuBn->functions();
        const bool useFp16Cache = core->bytes == 2;
        const CoreFunctions* fp32Core = useFp16Cache ? MNNGetCoreFunctions() : core;
        const size_t elemBytes = core->bytes;
        const int retained = step.keptLen;
        if (retained > 0 &&
            (mIndexerCache->indexDim != indexDim || mIndexerCache->ropeDim != ropeDim || mIndexerCache->elemBytes != elemBytes)) {
            return INPUT_DATA_ERROR;
        }
        const int total = step.committedLen;

        std::array<const float*, 6> data;
        for (int input = 0; input < 6; ++input) {
            data[input] = nullptr;
            if (inputs[input]->getType().code != halide_type_float ||
                (useFp16Cache && (input == 1 || input == 3 || input == 4))) {
                continue;
            }
            data[input] = inputs[input]->host<float>();
            if (core->bytes == 2) {
                const size_t elemSize = inputs[input]->elementSize();
                if (mConverted[input].size() < elemSize) {
                    mConverted[input].resize(elemSize);
                }
                core->MNNLowpToFp32(inputs[input]->host<int16_t>(), mConverted[input].data(), elemSize);
                data[input] = mConverted[input].data();
            }
        }

        CPUSparseMask mask;
        code = parseSparseMask(inputs[5], data[5], length, step, mask);
        if (code != NO_ERROR) {
            return code;
        }

        const size_t blockBytes = static_cast<size_t>(indexDim) * elemBytes;
        mIndexerCache->indexDim = indexDim;
        mIndexerCache->ropeDim = ropeDim;
        mIndexerCache->elemBytes = elemBytes;
        const int totalCompleteBlocks = total / mRatio;
        const bool needsSelection = totalCompleteBlocks > mTopK;
        const bool identityVisible = mask.causalSentinel || mask.bidirectional;
        const int threads = cpuBn->threadNumber();
        int* output = outputs[0]->host<int>();
        const float indexScale = 1.0f / std::sqrt(static_cast<float>(indexDim));
        const size_t queryStride = static_cast<size_t>(indexHeads) * indexDim;

        // A restored cursor can already be shorter than the derived block cache.
        const int cachedBlocks = validQSABlocks(step, static_cast<int>(mIndexerCache->blocks.size() / blockBytes), mRatio);
        mIndexerCache->blocks.resize(size_t(cachedBlocks) * blockBytes);
        const uint8_t* keyIn =
            useFp16Cache ? inputs[1]->host<uint8_t>() : reinterpret_cast<const uint8_t*>(data[1]);
        const uint8_t* cosIn =
            useFp16Cache ? inputs[3]->host<uint8_t>() : reinterpret_cast<const uint8_t*>(data[3]);
        const uint8_t* sinIn =
            useFp16Cache ? inputs[4]->host<uint8_t>() : reinterpret_cast<const uint8_t*>(data[4]);
        appendIndexerTokens(mIndexerCache->tokens, keyIn, cosIn, sinIn, step, indexDim, ropeDim, elemBytes);
        if (needsSelection) {
            mIndexerCache->blocks.resize(static_cast<size_t>(totalCompleteBlocks) * blockBytes);
        }

        const int newBlocks = totalCompleteBlocks - cachedBlocks;
        const size_t rowScratchStride = static_cast<size_t>(std::max(indexDim, 2 * ropeDim));
        if (needsSelection && (!identityVisible || (useFp16Cache && newBlocks > 0))) {
            const size_t scratchSize = static_cast<size_t>(threads) * indexDim;
            if (mPooledScratch.size() < scratchSize) {
                mPooledScratch.resize(scratchSize);
            }
        }
        if (useFp16Cache && needsSelection && (!identityVisible || newBlocks > 0)) {
            const size_t rowSize = static_cast<size_t>(threads) * rowScratchStride;
            if (mRowScratch.size() < rowSize) {
                mRowScratch.resize(rowSize);
            }
        }
        auto poolBlock = [&](const int* indices, int first, float* pooled, int thread) {
            float* rowScratch = useFp16Cache ? (mRowScratch.data() + static_cast<size_t>(thread) * rowScratchStride)
                                                   : nullptr;
            poolIndexerBlock(mIndexerCache->tokens.data(), core, useFp16Cache, indices, first, mRatio, indexDim, ropeDim,
                             data[2], mEpsilon, pooled, rowScratch);
        };
        if (needsSelection && newBlocks > 0) {
            const int poolThreads = std::min(threads, newBlocks);
            auto poolBlocks = [&](int thread) {
                for (int block = cachedBlocks + thread; block < totalCompleteBlocks; block += poolThreads) {
                    uint8_t* dstBlock = mIndexerCache->blocks.data() + static_cast<size_t>(block) * blockBytes;
                    if (useFp16Cache) {
                        float* pooled = mPooledScratch.data() + static_cast<size_t>(thread) * indexDim;
                        poolBlock(nullptr, block * mRatio, pooled, thread);
                        core->MNNFp32ToLowp(pooled, reinterpret_cast<int16_t*>(dstBlock), indexDim);
                    } else {
                        poolBlock(nullptr, block * mRatio, reinterpret_cast<float*>(dstBlock), thread);
                    }
                }
            };
            MNN_CONCURRENCY_BEGIN(thread, poolThreads) {
                poolBlocks(thread);
            }
            MNN_CONCURRENCY_END();
        }

        auto scoreBlock = [&](const float* query, int block, const int* poolIndices, int thread) {
            if (poolIndices) {
                float* pooled = mPooledScratch.data() + static_cast<size_t>(thread) * indexDim;
                poolBlock(poolIndices + block * mRatio, 0, pooled, thread);
                return scoreIndexerBlock(fp32Core, query, pooled, indexHeads, indexDim);
            }
            const void* blockPtr = mIndexerCache->blocks.data() + static_cast<size_t>(block) * blockBytes;
            return scoreIndexerBlock(core, query, blockPtr, indexHeads, indexDim);
        };
        auto getVisibleCount = [&](int query, std::vector<int>& visible) {
            if (identityVisible) {
                return mask.causalSentinel ? retained + query + 1 : total;
            }
            visible.clear();
            for (int token = 0; token <= retained + query; ++token) {
                if (mask.visible(query, token, retained)) {
                    visible.push_back(token);
                }
            }
            return static_cast<int>(visible.size());
        };
        auto emitSelected = [&](int* row, int visibleCount, const int* visible, Rank* ranking, int* topBlocks) {
            const int complete = visibleCount / mRatio;
            std::nth_element(ranking, ranking + mTopK, ranking + complete, [](const Rank& left, const Rank& right) {
                return left.first != right.first ? left.first > right.first : left.second < right.second;
            });
            for (int b = 0; b < mTopK; ++b) {
                topBlocks[b] = ranking[b].second;
            }
            std::sort(topBlocks, topBlocks + mTopK);
            int outCount = 0;
            for (int b = 0; b < mTopK; ++b) {
                const int first = topBlocks[b] * mRatio;
                for (int slot = first; slot < first + mRatio; ++slot) {
                    row[1 + outCount++] = visible ? visible[slot] : slot;
                }
            }
            for (int slot = complete * mRatio; slot < visibleCount; ++slot) {
                row[1 + outCount++] = visible ? visible[slot] : slot;
            }
            row[0] = outCount;
        };

        if (!needsSelection && identityVisible) {
            for (int query = 0; query < length; ++query) {
                output[static_cast<size_t>(query) * rowStride] = -1;
            }
        } else if (length == 1) {
            if (!identityVisible) {
                mVisibleTokens.reserve(total);
            }
            const int visibleCount = getVisibleCount(0, mVisibleTokens);
            const int complete = visibleCount / mRatio;
            if (complete <= mTopK) {
                output[0] = visibleCount > 0 ? -1 : 0;
            } else {
                mRanking.resize(complete);
                mTopBlocks.resize(mTopK);
                const int* visible = identityVisible ? nullptr : mVisibleTokens.data();
                const int* poolIndices = visible && visible[visibleCount - 1] + 1 != visibleCount ? visible : nullptr;
                auto scoreBlocks = [&](int thread) {
                    for (int block = thread; block < complete; block += threads) {
                        mRanking[block] = {scoreBlock(data[0], block, poolIndices, thread) * indexScale, block};
                    }
                };
                MNN_CONCURRENCY_BEGIN(thread, threads) {
                    scoreBlocks(thread);
                }
                MNN_CONCURRENCY_END();
                emitSelected(output, visibleCount, visible, mRanking.data(), mTopBlocks.data());
            }
        } else if (identityVisible) {
            const int firstSparse = mask.causalSentinel ? std::max(0, (mTopK + 1) * mRatio - retained - 1) : 0;
            for (int query = 0; query < firstSparse; ++query) {
                output[static_cast<size_t>(query) * rowStride] = -1;
            }
            const int tiles = (length - firstSparse - 1) / kIndexerQueryTile + 1;
            const int tileThreads = std::min(threads, tiles);
            MNN_CONCURRENCY_BEGIN(thread, tileThreads) {
                std::vector<float> packedQuery(queryStride * kIndexerQueryTile);
                std::vector<Rank> ranking(static_cast<size_t>(kIndexerQueryTile) * totalCompleteBlocks);
                std::vector<int> topBlocks(mTopK);
                float scores[kIndexerQueryTile];
                for (int tile = static_cast<int>(thread); tile < tiles; tile += tileThreads) {
                    const int first = firstSparse + tile * kIndexerQueryTile;
                    const int count = std::min(kIndexerQueryTile, length - first);
                    const int complete = (mask.causalSentinel ? retained + first + count : total) / mRatio;
                    for (size_t channel = 0; channel < queryStride; ++channel) {
                        float* packed = packedQuery.data() + channel * kIndexerQueryTile;
                        const float* query = data[0] + static_cast<size_t>(first) * queryStride + channel;
                        for (int q = 0; q < count; ++q) {
                            packed[q] = query[static_cast<size_t>(q) * queryStride];
                        }
                        std::fill(packed + count, packed + kIndexerQueryTile, 0.0f);
                    }
                    for (int block = 0; block < complete; ++block) {
                        const void* blockPtr = mIndexerCache->blocks.data() + static_cast<size_t>(block) * blockBytes;
                        core->MNNQSAIndexerScoreTile(packedQuery.data(), blockPtr, indexHeads, indexDim,
                                                            scores);
                        for (int q = 0; q < count; ++q) {
                            ranking[static_cast<size_t>(q) * complete + block] = {scores[q] * indexScale, block};
                        }
                    }
                    for (int q = 0; q < count; ++q) {
                        const int query = first + q;
                        const int visibleCount = mask.causalSentinel ? retained + query + 1 : total;
                        emitSelected(output + static_cast<size_t>(query) * rowStride, visibleCount, nullptr,
                                     ranking.data() + static_cast<size_t>(q) * complete, topBlocks.data());
                    }
                }
            }
            MNN_CONCURRENCY_END();
        } else {
            MNN_CONCURRENCY_BEGIN(thread, threads) {
                std::vector<int> localVisible;
                localVisible.reserve(total);
                std::vector<Rank> ranking(needsSelection ? totalCompleteBlocks : 0);
                std::vector<int> topBlocks(needsSelection ? mTopK : 0);
                for (int query = static_cast<int>(thread); query < length; query += threads) {
                    int* row = output + static_cast<size_t>(query) * rowStride;
                    const int visibleCount = getVisibleCount(query, localVisible);
                    const int complete = visibleCount / mRatio;
                    if (complete <= mTopK) {
                        row[0] = visibleCount > 0 ? -1 : 0;
                        continue;
                    }
                    const int* visible = localVisible.data();
                    const bool contiguous = visible[visibleCount - 1] + 1 == visibleCount;
                    const int* poolIndices = contiguous ? nullptr : visible;
                    const float* queryData = data[0] + static_cast<size_t>(query) * queryStride;
                    for (int block = 0; block < complete; ++block) {
                        ranking[block] = {scoreBlock(queryData, block, poolIndices, thread) * indexScale, block};
                    }
                    emitSelected(row, visibleCount, visible, ranking.data(), topBlocks.data());
                }
            }
            MNN_CONCURRENCY_END();
        }

        mIndexerCache.stage(total);
        if (!mIndexerCache.enabled()) {
            mIndexerCache->tokens.clear();
            mIndexerCache->blocks.clear();
        }
        return NO_ERROR;
    }

private:
    const Op* mOp;
    SparseCacheBinding<Cache> mIndexerCache;
    std::array<std::vector<float>, 6> mConverted;
    std::vector<int> mVisibleTokens;
    std::vector<Rank> mRanking;
    std::vector<int> mTopBlocks;
    std::vector<float> mPooledScratch;
    std::vector<float> mRowScratch;
    int mRatio;
    int mTopK;
    float mEpsilon;
};

class CPUSparseAttentionIndexerCreator : public CPUBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        if (!op->main_as_SparseAttentionIndexerParam()) {
            return nullptr;
        }
        return new CPUSparseAttentionIndexer(backend, op);
    }
};

REGISTER_CPU_OP_CREATOR_TRANSFORMER(CPUSparseAttentionIndexerCreator, OpType_SparseAttentionIndexer);

} // namespace MNN
#endif
