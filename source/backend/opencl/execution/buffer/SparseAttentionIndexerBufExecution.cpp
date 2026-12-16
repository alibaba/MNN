//
//  SparseAttentionIndexerBufExecution.cpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED

#include "SparseAttentionIndexerBufExecution.hpp"
#include "core/AttentionCommon.hpp"
#include <algorithm>
#include <climits>
#include <limits>
#include <set>

namespace MNN {
namespace OpenCL {

static bool ensureOpenCLBuffer(OpenCLRuntime* runtime, std::shared_ptr<cl::Buffer>& buf, size_t& cap, size_t bytes) {
    if (bytes == 0) {
        return true;
    }
    if (buf && cap >= bytes) {
        return true;
    }
    const size_t grown = std::max(bytes, cap + std::max<size_t>(cap / 2, 4096));
    cl_int err = CL_SUCCESS;
    std::shared_ptr<cl::Buffer> next(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, grown, nullptr, &err));
    if (err != CL_SUCCESS || !next) {
        return false;
    }
    buf = next;
    cap = grown;
    return true;
}

SparseAttentionIndexerBufExecution::SparseAttentionIndexerBufExecution(const MNN::Op* op, Backend* backend)
    : CommonExecution(backend, op) {
    mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
    mOpenCLBackend->requirePerOpRecording();
    bindSparseAttentionState(mIndexerCache, backend, op, backend->getRuntime());
}

bool SparseAttentionIndexerBufExecution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!dst) {
        return true;
    }
    auto execution = new SparseAttentionIndexerBufExecution(op, bn);
    execution->mIndexerCache.shareFrom(mIndexerCache);
    *dst = execution;
    return true;
}

ErrorCode SparseAttentionIndexerBufExecution::onResize(const std::vector<Tensor*>& inputs,
                                                       const std::vector<Tensor*>& outputs) {
    if (outputs.size() != 1 || !sparseIndexerRowStride(mOp, inputs)) {
        return INPUT_DATA_ERROR;
    }
    const bool sliding = mOp->main_as_SparseAttentionIndexerParam()->algorithm() == SparseAttentionAlgorithm_SlidingWindow;
    const bool intMask = !sliding && inputs[5]->getType().code == halide_type_int;
    if (mKernelsReady && mCachedIntMask == intMask) {
        return NO_ERROR;
    }
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    std::set<std::string> buildOptions;
    if (intMask) {
        buildOptions.emplace("-DINTEGER_MASK=1");
        buildOptions.emplace("-DMASK_TYPE=int");
    } else {
        buildOptions.emplace("-DINTEGER_MASK=0");
        buildOptions.emplace("-DMASK_TYPE=FLOAT");
    }
    mKernelEmitIndices = runtime->buildKernel("sparse_attention_indexer_buf", "sparse_emit_indices", buildOptions, mOpenCLBackend->getPrecision());
    if (sliding) {
        mKernelsReady = mKernelEmitIndices != nullptr;
        return mKernelsReady ? NO_ERROR : NOT_SUPPORT;
    }
    mKernelCopy = runtime->buildKernel("sparse_attention_indexer_buf", "qsa_idx_copy", buildOptions, mOpenCLBackend->getPrecision());
    mKernelAppend = runtime->buildKernel("sparse_attention_indexer_buf", "qsa_idx_append", buildOptions, mOpenCLBackend->getPrecision());
    mKernelVisible = runtime->buildKernel("sparse_attention_indexer_buf", "qsa_idx_visible", buildOptions, mOpenCLBackend->getPrecision());
    mKernelPool = runtime->buildKernel("sparse_attention_indexer_buf", "qsa_idx_pool", buildOptions, mOpenCLBackend->getPrecision());
    mKernelScorePooled = runtime->buildKernel("sparse_attention_indexer_buf", "qsa_idx_score_pooled", buildOptions, mOpenCLBackend->getPrecision());
    mKernelScoreDense = runtime->buildKernel("sparse_attention_indexer_buf", "qsa_idx_score_dense", buildOptions, mOpenCLBackend->getPrecision());
    mKernelSelectEmit = runtime->buildKernel("sparse_attention_indexer_buf", "qsa_idx_select_emit", buildOptions, mOpenCLBackend->getPrecision());
    if (!mKernelCopy || !mKernelAppend || !mKernelVisible || !mKernelPool ||
        !mKernelScorePooled || !mKernelScoreDense || !mKernelSelectEmit || !mKernelEmitIndices) {
        return NOT_SUPPORT;
    }
    mKernelsReady = true;
    mCachedIntMask = intMask;
    return NO_ERROR;
}

ErrorCode SparseAttentionIndexerBufExecution::onExecute(const std::vector<Tensor*>& inputs,
                                                        const std::vector<Tensor*>& outputs) {
    const int length = inputs[0]->length(1);
    auto& queue = mOpenCLBackend->getOpenCLRuntime()->commandQueue();
    const int rowStride = outputs[0]->length(2);
    auto emit = [&](int retained) {
        auto& k = mKernelEmitIndices->get();
        k.setArg(0, openCLBuffer(outputs[0]));
        k.setArg(1, length);
        k.setArg(2, rowStride);
        k.setArg(3, retained);
        const size_t threads = retained < 0 ? length : size_t(length) * 32;
        return queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(threads), cl::NullRange);
    };
    SparseAttentionStep step;
    auto code = planSparseAttention(mIndexerCache.meta(), mIndexerCache.length(), length, step);
    if (code != NO_ERROR) {
        return code;
    }
    if (mOp->main_as_SparseAttentionIndexerParam()->algorithm() == SparseAttentionAlgorithm_SlidingWindow) {
        if (emit(step.keptLen) != CL_SUCCESS) {
            return INVALID_VALUE;
        }
        mIndexerCache.stage(step.committedLen);
        return NO_ERROR;
    }
    const QSAConfig config(mOp->main_as_SparseAttentionIndexerParam());
    const int indexHeads = inputs[0]->length(2);
    const int indexDim = inputs[0]->length(3);
    const int ropeDim = inputs[3]->length(2);
    const int ratio = config.ratio;
    const int topK = config.topK;
    const float epsilon = config.epsilon;

    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    const size_t elemBytes = runtime->isSupportedFP16() && mOpenCLBackend->getPrecision() != BackendConfig::Precision_High ? 2 : 4;
    const int retained = step.keptLen;
    const int64_t stride64 = int64_t(indexDim) + 2 * int64_t(ropeDim);
    const int total = step.committedLen;
    int maskMode = 0, maskStride = total, maskGap = 0;
    code = parseSparseAttentionMaskDims(inputs[5], length, total, maskMode, maskStride, maskGap);
    if (code != NO_ERROR) {
        return code;
    }
    if (stride64 > INT_MAX / total) {
        return NOT_SUPPORT;
    }
    const bool differentShape = mIndexerCache->indexDim != indexDim || mIndexerCache->ropeDim != ropeDim ||
                                mIndexerCache->elemBytes != elemBytes;
    if (retained > 0 && differentShape) {
        return INPUT_DATA_ERROR;
    }
    const int stride = static_cast<int>(stride64);

    std::shared_ptr<cl::Buffer> nextTokens = mIndexerCache->tokens;
    int capacity = differentShape ? 0 : mIndexerCache->capacity;
    if (!nextTokens || capacity < total || step.hasCompaction() || differentShape) {
        capacity = step.tokenCapacity(capacity, stride);
        cl_int err = CL_SUCCESS;
        nextTokens.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, size_t(capacity) * stride * elemBytes, nullptr, &err));
        if (err != CL_SUCCESS || !nextTokens) {
            return OUT_OF_MEMORY;
        }
        if (retained > 0 && mIndexerCache->tokens) {
            auto runCopy = [&](int srcTok, int dstTok, int tokCount) {
                if (err != CL_SUCCESS) {
                    return;
                }
                int cnt = tokCount * stride;
                int srcOff = srcTok * stride;
                int dstOff = dstTok * stride;
                auto& k = mKernelCopy->get();
                k.setArg(0, *mIndexerCache->tokens);
                k.setArg(1, *nextTokens);
                k.setArg(2, srcOff);
                k.setArg(3, dstOff);
                k.setArg(4, cnt);
                err = queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(cnt), cl::NullRange);
            };
            step.copyRetained(runCopy);
            if (err != CL_SUCCESS) {
                return INVALID_VALUE;
            }
        }
    }
    mIndexerCache->tokens = nextTokens;
    mIndexerCache->capacity = capacity;
    mIndexerCache->indexDim = indexDim;
    mIndexerCache->ropeDim = ropeDim;
    mIndexerCache->elemBytes = elemBytes;

    if (differentShape) {
        mIndexerCache->blockCapacity = 0;
    }
    mIndexerCache->blockCount = validQSABlocks(step, mIndexerCache->blockCount, ratio);

    // 1. Append [indexKey, cos, sin]
    {
        auto& k = mKernelAppend->get();
        k.setArg(0, openCLBuffer(inputs[1]));
        k.setArg(1, openCLBuffer(inputs[3]));
        k.setArg(2, openCLBuffer(inputs[4]));
        k.setArg(3, *mIndexerCache->tokens);
        k.setArg(4, length);
        k.setArg(5, retained);
        k.setArg(6, indexDim);
        k.setArg(7, ropeDim);
        k.setArg(8, stride);
        if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(size_t(length) * stride), cl::NullRange) != CL_SUCCESS) {
            return INVALID_VALUE;
        }
    }

    const int completeBlocks = total / ratio;
    const bool needsSelection = completeBlocks > topK;
    const bool fastDense = maskMode != 0 && !needsSelection;
    if (fastDense) {
        if (emit(-1) != CL_SUCCESS) {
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
            cl_int err = CL_SUCCESS;
            std::shared_ptr<cl::Buffer> nextBlocks(
                new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, size_t(grown) * indexDim * elemBytes, nullptr, &err));
            if (err != CL_SUCCESS || !nextBlocks) {
                return OUT_OF_MEMORY;
            }
            if (mIndexerCache->blocks && mIndexerCache->blockCount > 0) {
                int cnt = mIndexerCache->blockCount * indexDim;
                auto& k = mKernelCopy->get();
                k.setArg(0, *mIndexerCache->blocks);
                k.setArg(1, *nextBlocks);
                k.setArg(2, 0);
                k.setArg(3, 0);
                k.setArg(4, cnt);
                if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(cnt), cl::NullRange) != CL_SUCCESS) {
                    return INVALID_VALUE;
                }
            }
            mIndexerCache->blocks = nextBlocks;
            mIndexerCache->blockCapacity = grown;
        }
        auto& k = mKernelPool->get();
        k.setArg(0, *mIndexerCache->tokens);
        k.setArg(1, openCLBuffer(inputs[2]));
        k.setArg(2, *mIndexerCache->blocks);
        k.setArg(3, mIndexerCache->blockCount);
        k.setArg(4, completeBlocks);
        k.setArg(5, ratio);
        k.setArg(6, indexDim);
        k.setArg(7, ropeDim);
        k.setArg(8, stride);
        k.setArg(9, epsilon);
        if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(completeBlocks - mIndexerCache->blockCount), cl::NullRange) != CL_SUCCESS) {
            return INVALID_VALUE;
        }
        mIndexerCache->blockCount = completeBlocks;
    }

    if (!ensureOpenCLBuffer(runtime, mVisibleBuf, mVisibleCap,
                            maskMode == 0 ? size_t(length) * total * sizeof(int) : sizeof(int)) ||
        !ensureOpenCLBuffer(runtime, mCountsBuf, mCountsCap, size_t(length) * sizeof(int)) ||
        !ensureOpenCLBuffer(runtime, mScoresBuf, mScoresCap,
                            needsSelection ? size_t(length) * blockCount * sizeof(float) : sizeof(float)) ||
        !ensureOpenCLBuffer(runtime, mSelectedBuf, mSelectedCap,
                            needsSelection ? size_t(length) * selectedStride * sizeof(int) : sizeof(int))) {
        return OUT_OF_MEMORY;
    }

    if (maskMode == 0) {
        auto& k = mKernelVisible->get();
        k.setArg(0, openCLBuffer(inputs[5]));
        k.setArg(1, *mVisibleBuf);
        k.setArg(2, *mCountsBuf);
        k.setArg(3, length);
        k.setArg(4, retained);
        k.setArg(5, total);
        k.setArg(6, maskMode);
        k.setArg(7, maskStride);
        k.setArg(8, maskGap);
        if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(length), cl::NullRange) != CL_SUCCESS) {
            return INVALID_VALUE;
        }
    }

    if (needsSelection) {
        if (pooledBlocks) {
            auto& k = mKernelScorePooled->get();
            k.setArg(0, *mIndexerCache->blocks);
            k.setArg(1, openCLBuffer(inputs[0]));
            k.setArg(2, *mScoresBuf);
            k.setArg(3, length);
            k.setArg(4, retained);
            k.setArg(5, total);
            k.setArg(6, maskMode);
            k.setArg(7, ratio);
            k.setArg(8, topK);
            k.setArg(9, blockCount);
            k.setArg(10, indexHeads);
            k.setArg(11, indexDim);
            if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(blockCount, length), cl::NullRange) != CL_SUCCESS) {
                return INVALID_VALUE;
            }
        } else {
            auto& k = mKernelScoreDense->get();
            k.setArg(0, *mIndexerCache->tokens);
            k.setArg(1, openCLBuffer(inputs[0]));
            k.setArg(2, openCLBuffer(inputs[2]));
            k.setArg(3, *mVisibleBuf);
            k.setArg(4, *mCountsBuf);
            k.setArg(5, *mScoresBuf);
            k.setArg(6, length);
            k.setArg(7, total);
            k.setArg(8, ratio);
            k.setArg(9, topK);
            k.setArg(10, blockCount);
            k.setArg(11, indexHeads);
            k.setArg(12, indexDim);
            k.setArg(13, ropeDim);
            k.setArg(14, stride);
            k.setArg(15, epsilon);
            if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(blockCount, length), cl::NullRange) != CL_SUCCESS) {
                return INVALID_VALUE;
            }
        }
    }

    {
        auto& k = mKernelSelectEmit->get();
        k.setArg(0, *mScoresBuf);
        k.setArg(1, *mVisibleBuf);
        k.setArg(2, *mCountsBuf);
        k.setArg(3, *mSelectedBuf);
        k.setArg(4, openCLBuffer(outputs[0]));
        k.setArg(5, length);
        k.setArg(6, retained);
        k.setArg(7, total);
        k.setArg(8, maskMode);
        k.setArg(9, ratio);
        k.setArg(10, topK);
        k.setArg(11, blockCount);
        k.setArg(12, selectedStride);
        k.setArg(13, rowStride);
        if (queue.enqueueNDRangeKernel(k, cl::NullRange, cl::NDRange(length), cl::NullRange) != CL_SUCCESS) {
            return INVALID_VALUE;
        }
    }

    mIndexerCache.stage(total);
    return NO_ERROR;
}

class SparseAttentionIndexerBufCreator : public OpenCLBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        if (!op->main_as_SparseAttentionIndexerParam()) {
            return nullptr;
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(inputs[i], false);
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            TensorUtils::setTensorSupportPack(outputs[i], false);
        }
        OPENCL_CREATOR_CHECK(new SparseAttentionIndexerBufExecution(op, backend));
    }
};

REGISTER_OPENCL_OP_CREATOR_TRANSFORMER(SparseAttentionIndexerBufCreator, OpType_SparseAttentionIndexer, BUFFER);

} // namespace OpenCL
} // namespace MNN
#endif /* MNN_OPENCL_BUFFER_CLOSED */
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
