//
//  MetalSparseAttentionIndexer.mm
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#import "MetalBackend.hpp"
#import "MetalExecution.hpp"
#import "MNNMetalContext.h"
#import "MetalSparseAttentionIndexerShader.hpp"
#include "core/StatePolicies.hpp"
#include "core/AttentionCommon.hpp"
#include "core/AttentionState.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <limits>

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
namespace MNN {

class MetalSparseAttentionIndexer : public MetalExecution {
    struct Cache {
        static constexpr const char* storageType = "MNN.Metal.Index";
        int length = 0;
        id<MTLBuffer> tokens = nil;
        id<MTLBuffer> blocks = nil;
        int capacity = 0;
        int blockCount = 0;
        int blockCapacity = 0;
        int indexDim = 0;
        int ropeDim = 0;
        size_t elemBytes = 0;
    };
    struct Params {
        int length, indexHeads, indexDim, ropeDim;
        int ratio, topK, retained, total, stride;
        int queryOffset, queryCount, selectedStride, blockCount;
        int maskStride, maskGap, maskMode;
        int sortN;
        int poolBegin, poolEnd;
        int rowStride;
        float epsilon;
    };

public:
    MetalSparseAttentionIndexer(Backend* backend, const Op* op) : MetalExecution(backend), mOp(op) {
        bindSparseAttentionState(mIndexerCache, backend, op);
    }

    bool onBindState(StateEntry& entry) override { return mIndexerCache.bindAttentionState(entry); }

    bool onClone(Backend* target, const Op* op, Execution** destination) override {
        if (!destination) {
            return true;
        }
        auto execution = new MetalSparseAttentionIndexer(target, op);
        *destination = execution;
        return true;
    }

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        if (outputs.size() != 1 || !sparseIndexerRowStride(mOp, inputs)) {
            return INPUT_DATA_ERROR;
        }
        auto mtbn = static_cast<MetalBackend*>(backend());
        const bool useFp16 = mtbn->useFp16InsteadFp32();
        const bool sliding = mOp->main_as_SparseAttentionIndexerParam()->algorithm() ==
                             SparseAttentionAlgorithm_SlidingWindow;
        const bool integerMask = !sliding && inputs[5]->getType().code == halide_type_int;
        const int indexDim = inputs[0]->length(3);
        const int indexHeads = inputs[0]->length(2);
        if (mPipelinesReady && mCachedFp16 == useFp16 && mCachedIntMask == integerMask &&
            mCachedIndexDim == indexDim && mCachedIndexHeads == indexHeads) {
            return NO_ERROR;
        }
        auto runtime = const_cast<MetalRuntime*>(mtbn->runtime());
        auto context = (__bridge MNNMetalContext*)mtbn->context();
        const size_t qSharedBytes = size_t(indexHeads) * indexDim * sizeof(float);
        if (!sliding && (!runtime->supportSimdGroupReduce() ||
            std::max(size_t(indexDim) * sizeof(float), qSharedBytes) > context.device.maxThreadgroupMemoryLength)) {
            return NOT_SUPPORT;
        }
        const std::string scalar = useFp16 ? "half" : "float";
        const std::string scalar4 = useFp16 ? "half4" : "float4";
        const std::string maskType = integerMask ? "int" : scalar;
        const char* names[] = {"sparse_copy",         "qsa_idx_append", "sparse_visible",     "qsa_idx_score",
                               "qsa_idx_select",       "qsa_idx_select_sort", "qsa_idx_pool",   "qsa_idx_score_pooled",
                               "qsa_idx_emit",         "sparse_emit_indices", "qsa_idx_score_mma"};
        mScoreMmaCapable = useFp16 && runtime->supportSimdGroupMatrix() &&
                           indexDim % 32 == 0 && indexDim <= 256;
        const std::string idxDimStr = std::to_string(indexDim);
        for (int index = 0; index < 11; ++index) {
            if (sliding && index != 9) {
                continue;
            }
            if (index == 0 || index == 2) {
                auto pipeline = mtbn->sparseCacheUtilityPipeline(names[index], index == 2 && integerMask);
                if (pipeline == nil || pipeline.threadExecutionWidth != 32 ||
                    pipeline.maxTotalThreadsPerThreadgroup < 32) {
                    return NOT_SUPPORT;
                }
                mPipelines[index] = pipeline;
                continue;
            }
            const bool mma = index == 10;
            if (mma && !mScoreMmaCapable) {
                mPipelines[index] = nil;
                continue;
            }
            std::vector<std::string> keys = {names[index], scalar, maskType};
            if (mma) {
                keys.emplace_back("imma");
                keys.emplace_back(idxDimStr);
            }
            auto pipeline = runtime->findPipeline(keys);
            if (pipeline == nil) {
                if (runtime->pipelineCompileFailed(keys)) {
                    if (mma) { mScoreMmaCapable = false; mPipelines[index] = nil; continue; }
                    return NOT_SUPPORT;
                }
                MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
                NSMutableDictionary* macros = [@{
                    @"ftype" : @(scalar.c_str()),
                    @"ftype4" : @(scalar4.c_str()),
                    @"masktype" : @(maskType.c_str()),
                    @"INTEGER_MASK" : @(integerMask ? 1 : 0),
                    @"IDX_MMA" : @(mma ? 1 : 0),
                } mutableCopy];
                if (mma) {
                    [macros setValue:@(idxDimStr.c_str()) forKey:@"IDX_DIM"];
                }
                options.preprocessorMacros = macros;
                pipeline = mtbn->makeComputePipelineWithSourceOption(gSparseAttentionIndexer(), names[index], options);
                runtime->insertPipeline(keys, pipeline);
            }
            if (pipeline == nil || pipeline.threadExecutionWidth != 32 ||
                pipeline.maxTotalThreadsPerThreadgroup < 32) {
                if (mma) { mScoreMmaCapable = false; mPipelines[index] = nil; continue; }
                return NOT_SUPPORT;
            }
            mPipelines[index] = pipeline;
        }
        mScoreMmaCapable = mScoreMmaCapable && mPipelines[10] != nil;
        mPipelinesReady = true;
        mCachedFp16 = useFp16;
        mCachedIntMask = integerMask;
        mCachedIndexDim = indexDim;
        mCachedIndexHeads = indexHeads;
        return NO_ERROR;
    }

    ErrorCode onBeforeExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        mParams.length = inputs[0]->length(1);
        mParams.rowStride = outputs[0]->length(2);
        SparseAttentionStep step;
        auto code = planSparseAttention(mIndexerCache.context(), mIndexerCache.length(), mParams.length, step);
        if (code != NO_ERROR) {
            return code;
        }
        mParams.retained = step.keptLen;
        mParams.total = step.committedLen;
        if (mOp->main_as_SparseAttentionIndexerParam()->algorithm() == SparseAttentionAlgorithm_SlidingWindow) {
            return NO_ERROR;
        }
        const QSAConfig config(mOp->main_as_SparseAttentionIndexerParam());
        mParams.indexHeads = inputs[0]->length(2);
        mParams.indexDim = inputs[0]->length(3);
        mParams.ropeDim = inputs[3]->length(2);
        mParams.ratio = config.ratio;
        mParams.topK = config.topK;
        mParams.epsilon = config.epsilon;

        auto mtbn = static_cast<MetalBackend*>(backend());
        const size_t bytes = mtbn->useFp16InsteadFp32() ? 2 : 4;
        const int retained = step.keptLen;
        const int64_t stride = int64_t(mParams.indexDim) + 2 * int64_t(mParams.ropeDim);
        code = parseSparseAttentionMaskDims(inputs[5], mParams.length, mParams.total,
                              mParams.maskMode, mParams.maskStride, mParams.maskGap);
        if (code != NO_ERROR) {
            return code;
        }
        if (stride > INT_MAX / mParams.total) {
            return NOT_SUPPORT;
        }
        const bool differentShape = mIndexerCache->indexDim != mParams.indexDim || mIndexerCache->ropeDim != mParams.ropeDim ||
                                    mIndexerCache->elemBytes != bytes;
        if (retained > 0 && differentShape) {
            return INPUT_DATA_ERROR;
        }
        mParams.stride = int(stride);
        mParams.blockCount = std::max(1, mParams.total / mParams.ratio);
        mParams.selectedStride = std::min(mParams.topK, mParams.blockCount);
        int sortN = 1;
        while (sortN < mParams.blockCount) sortN <<= 1;
        mParams.sortN = sortN;

        auto context = (__bridge MNNMetalContext*)mtbn->context();
        mUseSort = sortN <= 4096 &&
            size_t(sortN) * sizeof(uint64_t) <= context.device.maxThreadgroupMemoryLength;
        id<MTLBuffer> next = mIndexerCache->tokens;
        int capacity = differentShape ? 0 : mIndexerCache->capacity;
        if (next == nil || capacity < mParams.total || step.hasCompaction() || differentShape) {
            capacity = step.tokenCapacity(capacity, stride);
            next = [context newDeviceBuffer:size_t(capacity) * stride * bytes access:CPUTransparent];
            if (next == nil) {
                return OUT_OF_MEMORY;
            }
        }
        if (differentShape) {
            mIndexerCache->blockCapacity = 0;
        }
        mIndexerCache->blockCount = validQSABlocks(step, mIndexerCache->blockCount, mParams.ratio);
        const int completeBlocks = mParams.total / mParams.ratio;
        const bool needsSelection = completeBlocks > mParams.topK;
        mFastDense = mParams.maskMode != 0 && !needsSelection;
        mPooledBlocks = mParams.maskMode != 0 && needsSelection;
        mParams.poolEnd = completeBlocks;
        mParams.poolBegin = mPooledBlocks ? mIndexerCache->blockCount : completeBlocks;
        mBlocksCopyFrom = nil;
        mBlocksCopyCount = 0;
        if (mPooledBlocks && mParams.poolEnd > mParams.poolBegin &&
            (mIndexerCache->blocks == nil || mIndexerCache->blockCapacity < completeBlocks)) {
            const int grown =
                std::max(completeBlocks, mIndexerCache->blockCapacity + std::max(mIndexerCache->blockCapacity / 2, 256));
            auto pooled = [context newDeviceBuffer:size_t(grown) * mParams.indexDim * bytes access:CPUTransparent];
            if (pooled == nil) {
                return OUT_OF_MEMORY;
            }
            if (mIndexerCache->blocks != nil && mIndexerCache->blockCount > 0) {
                mBlocksCopyFrom = mIndexerCache->blocks;
                mBlocksCopyCount = mIndexerCache->blockCount;
            } else {
                mIndexerCache->blockCount = 0;
                mParams.poolBegin = 0;
            }
            mIndexerCache->blocks = pooled;
            mIndexerCache->blockCapacity = grown;
        }

        mTile = std::min(mParams.length, 64);
        const size_t visibleBytes = mParams.maskMode != 0 ? 0 : size_t(mTile) * mParams.total * sizeof(int);
        const size_t countBytes = mFastDense ? 0 : size_t(mTile) * sizeof(int);
        const size_t scoreBytes = needsSelection ? size_t(mTile) * mParams.blockCount * sizeof(float) : 0;
        const size_t selectedBytes = needsSelection ? size_t(mTile) * mParams.selectedStride * sizeof(int) : 0;
        const size_t scratchBytes = visibleBytes + countBytes + scoreBytes + selectedBytes;
        if (scratchBytes > 0 && (mScratch == nil || mScratch.length < scratchBytes)) {
            const size_t allocation =
                std::max(scratchBytes, size_t(mScratch.length) + std::max<size_t>(mScratch.length / 2, 4096));
            mScratch = [context newDeviceBuffer:allocation access:CPUTransparent];
            if (mScratch == nil) {
                return OUT_OF_MEMORY;
            }
        }
        mCountsOffset = visibleBytes;
        mScoresOffset = visibleBytes + countBytes;
        mSelectedOffset = visibleBytes + countBytes + scoreBytes;
        mCopyFrom = retained > 0 && next != mIndexerCache->tokens ? mIndexerCache->tokens : nil;
        if (mCopyFrom != nil) {
            mCopyStep = std::move(step);
        }
        mIndexerCache->tokens = next;
        mIndexerCache->capacity = capacity;
        mIndexerCache->indexDim = mParams.indexDim;
        mIndexerCache->ropeDim = mParams.ropeDim;
        mIndexerCache->elemBytes = bytes;
        return NO_ERROR;
    }

    void onAfterExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                        ErrorCode status) override {
        mCopyFrom = nil;
        mBlocksCopyFrom = nil;
        if (status == NO_ERROR) {
            mIndexerCache.stage(mParams.total);
            if (mPooledBlocks) {
                mIndexerCache->blockCount = mParams.poolEnd;
            }
        }
    }

    void onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                  id<MTLComputeCommandEncoder> encoder) override {
        auto dispatch = [&](int pipeline, int groupsX, int groupsY = 1) {
            [encoder setComputePipelineState:mPipelines[pipeline]];
            [encoder dispatchThreadgroups:MTLSizeMake(groupsX, groupsY, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };
        if (mOp->main_as_SparseAttentionIndexerParam()->algorithm() == SparseAttentionAlgorithm_SlidingWindow) {
            MetalBackend::setTensor(outputs[0], encoder, 0);
            [encoder setBytes:&mParams length:sizeof(mParams) atIndex:1];
            dispatch(9, mParams.length);
            return;
        }
        if (mCopyFrom != nil) {
            [encoder setBuffer:mCopyFrom offset:0 atIndex:0];
            [encoder setBuffer:mIndexerCache->tokens offset:0 atIndex:1];
            std::array<int, 4> offsets{};
            auto copy = [&](int source, int destination, int count) {
                offsets = {source * mParams.stride, destination * mParams.stride, count * mParams.stride, 0};
                [encoder setBytes:offsets.data() length:sizeof(offsets) atIndex:2];
                dispatch(0, (offsets[2] - 1) / 32 + 1);
            };
            mCopyStep.copyRetained(copy);
        }
        if (mBlocksCopyFrom != nil && mBlocksCopyCount > 0) {
            [encoder setBuffer:mBlocksCopyFrom offset:0 atIndex:0];
            [encoder setBuffer:mIndexerCache->blocks offset:0 atIndex:1];
            int offsets[] = {0, 0, mBlocksCopyCount * mParams.indexDim, 0};
            [encoder setBytes:offsets length:sizeof(offsets) atIndex:2];
            dispatch(0, (offsets[2] - 1) / 32 + 1);
        }
        MetalBackend::setTensor(inputs[1], encoder, 0);
        MetalBackend::setTensor(inputs[3], encoder, 1);
        MetalBackend::setTensor(inputs[4], encoder, 2);
        [encoder setBuffer:mIndexerCache->tokens offset:0 atIndex:3];
        [encoder setBytes:&mParams length:sizeof(mParams) atIndex:4];
        const int appendWidth = ((mParams.indexDim | mParams.ropeDim) & 3) == 0 ? 4 : 1;
        dispatch(1, (mParams.length * mParams.stride - 1) / (32 * appendWidth) + 1);

        if (mFastDense) {
            MetalBackend::setTensor(outputs[0], encoder, 0);
            [encoder setBytes:&mParams length:sizeof(mParams) atIndex:1];
            dispatch(9, (mParams.length + 31) / 32);
            return;
        }

        if (mParams.poolEnd > mParams.poolBegin) {
            [encoder setBuffer:mIndexerCache->tokens offset:0 atIndex:0];
            MetalBackend::setTensor(inputs[2], encoder, 1);
            [encoder setBuffer:mIndexerCache->blocks offset:0 atIndex:2];
            [encoder setBytes:&mParams length:sizeof(mParams) atIndex:3];
            [encoder setThreadgroupMemoryLength:((mParams.indexDim * sizeof(float) + 15) / 16) * 16 atIndex:0];
            dispatch(6, mParams.poolEnd - mParams.poolBegin);
        }

        const int sortThreads = std::min(1024, std::max(32, mParams.sortN));
        int maskParams[] = {mParams.total, mParams.retained, 0, mParams.maskStride, mParams.maskGap, mParams.maskMode};
        for (int offset = 0; offset < mParams.length; offset += mTile) {
            mParams.queryOffset = offset;
            mParams.queryCount = std::min(mTile, mParams.length - offset);
            if (mParams.maskMode == 0) {
                MetalBackend::setTensor(inputs[5], encoder, 0);
                [encoder setBuffer:mScratch offset:0 atIndex:1];
                [encoder setBuffer:mScratch offset:mCountsOffset atIndex:2];
                maskParams[2] = offset;
                [encoder setBytes:maskParams length:sizeof(maskParams) atIndex:3];
                dispatch(2, mParams.queryCount);
            }
            if (mParams.total / mParams.ratio > mParams.topK) {
                if (mPooledBlocks) {
                    if (mScoreMmaCapable && mParams.queryCount > 1) {
                        [encoder setBuffer:mIndexerCache->blocks offset:0 atIndex:0];
                        MetalBackend::setTensor(inputs[0], encoder, 1);
                        [encoder setBuffer:mScratch offset:mScoresOffset atIndex:2];
                        [encoder setBytes:&mParams length:sizeof(mParams) atIndex:3];
                        dispatch(10, (mParams.blockCount + 15) / 16, (mParams.queryCount + 7) / 8);
                    } else {
                        [encoder setBuffer:mIndexerCache->blocks offset:0 atIndex:0];
                        MetalBackend::setTensor(inputs[0], encoder, 1);
                        [encoder setBuffer:mScratch offset:mScoresOffset atIndex:2];
                        [encoder setBytes:&mParams length:sizeof(mParams) atIndex:3];
                        const size_t qSharedBytes =
                            ((size_t(mParams.indexHeads) * mParams.indexDim * sizeof(float) + 15) / 16) * 16;
                        [encoder setThreadgroupMemoryLength:qSharedBytes atIndex:0];
                        dispatch(7, (mParams.blockCount + 7) / 8, mParams.queryCount);
                    }
                } else {
                    [encoder setBuffer:mIndexerCache->tokens offset:0 atIndex:0];
                    MetalBackend::setTensor(inputs[0], encoder, 1);
                    MetalBackend::setTensor(inputs[2], encoder, 2);
                    [encoder setBuffer:mScratch offset:0 atIndex:3];
                    [encoder setBuffer:mScratch offset:mCountsOffset atIndex:4];
                    [encoder setBuffer:mScratch offset:mScoresOffset atIndex:5];
                    [encoder setBytes:&mParams length:sizeof(mParams) atIndex:6];
                    [encoder setThreadgroupMemoryLength:((mParams.indexDim * sizeof(float) + 15) / 16) * 16 atIndex:0];
                    dispatch(3, mParams.blockCount, mParams.queryCount);
                }
                [encoder setBuffer:mScratch offset:mScoresOffset atIndex:0];
                [encoder setBuffer:mScratch offset:mCountsOffset atIndex:1];
                [encoder setBuffer:mScratch offset:mSelectedOffset atIndex:2];
                [encoder setBytes:&mParams length:sizeof(mParams) atIndex:3];
                if (mUseSort) {
                    [encoder setComputePipelineState:mPipelines[5]];
                    [encoder setThreadgroupMemoryLength:size_t(mParams.sortN) * sizeof(uint64_t) atIndex:0];
                    [encoder dispatchThreadgroups:MTLSizeMake(mParams.queryCount, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(sortThreads, 1, 1)];
                } else {
                    dispatch(4, (mParams.queryCount + 31) / 32);
                }
            }
            [encoder setBuffer:mScratch offset:0 atIndex:0];
            [encoder setBuffer:mScratch offset:mCountsOffset atIndex:1];
            [encoder setBuffer:mScratch offset:mSelectedOffset atIndex:2];
            MetalBackend::setTensor(outputs[0], encoder, 3);
            [encoder setBytes:&mParams length:sizeof(mParams) atIndex:4];
            dispatch(8, mParams.queryCount);
        }
    }

protected:
    bool canRecordEncode() const override { return false; }

private:
    const Op* mOp;
    SparseCacheBinding<Cache> mIndexerCache;
    Params mParams = {};
    std::array<id<MTLComputePipelineState>, 11> mPipelines;
    id<MTLBuffer> mScratch = nil;
    id<MTLBuffer> mCopyFrom = nil;
    id<MTLBuffer> mBlocksCopyFrom = nil;
    size_t mCountsOffset = 0, mScoresOffset = 0, mSelectedOffset = 0;
    SparseAttentionStep mCopyStep;
    int mBlocksCopyCount = 0;
    int mTile = 64;
    bool mUseSort = false;
    bool mPooledBlocks = false;
    bool mFastDense = false;
    bool mScoreMmaCapable = false;
    bool mPipelinesReady = false;
    bool mCachedFp16 = false;
    bool mCachedIntMask = false;
    int mCachedIndexDim = 0;
    int mCachedIndexHeads = 0;
};

class MetalSparseAttentionIndexerCreator : public MetalBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const MNN::Op* op, Backend* backend,
                                const std::vector<Tensor*>& outputs) const override {
        if (!op->main_as_SparseAttentionIndexerParam()) {
            return nullptr;
        }
        return new MetalSparseAttentionIndexer(backend, op);
    }
};

REGISTER_METAL_OP_TRANSFORMER_CREATOR(MetalSparseAttentionIndexerCreator, OpType_SparseAttentionIndexer);

}
#endif
#endif
