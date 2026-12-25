//
//  SparseAttentionIndexerBufExecution.hpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#ifndef SparseAttentionIndexerBufExecution_hpp
#define SparseAttentionIndexerBufExecution_hpp

#include <memory>
#include "backend/opencl/execution/image/CommonExecution.hpp"
#include "core/StatePolicies.hpp"
#include "core/AttentionState.hpp"

namespace MNN {
namespace OpenCL {

struct OpenCLSparseIndexCache {
    static constexpr const char* storageType = "MNN.OpenCL.Index";
    int length = 0;
    std::shared_ptr<cl::Buffer> tokens;
    std::shared_ptr<cl::Buffer> blocks;
    int capacity = 0;
    int blockCount = 0;
    int blockCapacity = 0;
    int indexDim = 0;
    int ropeDim = 0;
    size_t elemBytes = 0;
};

class SparseAttentionIndexerBufExecution : public CommonExecution {
public:
    SparseAttentionIndexerBufExecution(const MNN::Op* op, Backend* backend);
    virtual ~SparseAttentionIndexerBufExecution() = default;
    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onBindState(StateEntry& entry) override { return mIndexerCache.bindAttentionState(entry); }
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    OpenCLBackend* mOpenCLBackend;
    SparseCacheBinding<OpenCLSparseIndexCache> mIndexerCache;
    std::shared_ptr<cl::Buffer> mVisibleBuf;
    std::shared_ptr<cl::Buffer> mCountsBuf;
    std::shared_ptr<cl::Buffer> mScoresBuf;
    std::shared_ptr<cl::Buffer> mSelectedBuf;
    size_t mVisibleCap = 0;
    size_t mCountsCap = 0;
    size_t mScoresCap = 0;
    size_t mSelectedCap = 0;
    std::shared_ptr<KernelWrap> mKernelCopy;
    std::shared_ptr<KernelWrap> mKernelAppend;
    std::shared_ptr<KernelWrap> mKernelVisible;
    std::shared_ptr<KernelWrap> mKernelPool;
    std::shared_ptr<KernelWrap> mKernelScorePooled;
    std::shared_ptr<KernelWrap> mKernelScoreDense;
    std::shared_ptr<KernelWrap> mKernelSelectEmit;
    std::shared_ptr<KernelWrap> mKernelEmitIndices;
    bool mKernelsReady = false;
    bool mCachedIntMask = false;
};

} // namespace OpenCL
} // namespace MNN
#endif /* SparseAttentionIndexerBufExecution_hpp */
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
