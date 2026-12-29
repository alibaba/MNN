//
//  IndexedLinearBufExecution.hpp
//  MNN
//
//  Created by MNN on 2026/09/29.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef IndexedLinearBufExecution_hpp
#define IndexedLinearBufExecution_hpp
#if defined(MNN_SUPPORT_TRANSFORMER_FUSE) && !defined(MNN_OPENCL_BUFFER_CLOSED)
#include "backend/opencl/execution/image/CommonExecution.hpp"

namespace MNN {
namespace OpenCL {
#ifdef MNN_EXPERT_STREAMING
struct CLExpertPool;
#endif

class IndexedLinearBufExecution : public CommonExecution {
public:
    IndexedLinearBufExecution(const Op* op, Backend* backend);
    ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    bool onClone(Backend* backend, const Op* op, Execution** dst) override;
#ifdef MNN_EXPERT_STREAMING
    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
#endif

private:
    struct Resource {
        int experts = 0, inputChannels = 0, outputChannels = 0;
        int weightBits = 0, groups = 1, groupSize = 1, weightStride = 0;
        std::shared_ptr<cl::Buffer> weights, alpha, bias;
#ifdef MNN_EXPERT_STREAMING
        std::shared_ptr<CLExpertPool> pool;
        int bank = -1;
#endif
    };
    IndexedLinearBufExecution(const Op* op, Backend* backend, std::shared_ptr<Resource> resource);
    bool initResource(const Op* op);
    std::shared_ptr<Resource> mResource;
    int mInputMode = 0;
    bool mFuseSwiGLU = false;
    int mRouteWeight = 0;
    float mRouteEps = 0.0f;
    float mRouteScale = 1.0f;
    int mRowsCapacity = 0;
    std::shared_ptr<cl::Buffer> mCounts, mOffsets, mSortedRows, mTiles;
    std::shared_ptr<cl::Buffer> mRouteTmp;
#ifdef MNN_EXPERT_STREAMING
    std::shared_ptr<cl::Buffer> mSlotIds;
    int mStreamTile = 0;
#endif
};

} // namespace OpenCL
} // namespace MNN
#endif
#endif
