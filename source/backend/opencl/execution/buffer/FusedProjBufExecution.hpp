//
//  FusedProjBufExecution.hpp
//  MNN
//
//  OpenCL execution for the export-time fused projection op
//  (OpType_FusedLinear): both the gate/up flavour (act_silu_mul, 2 convs)
//  and the QKV flavour (2-5 convs writing straight to the outputs).
//
//  See FusedProjBufExecution.cpp for why this container exists.
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef FusedProjBufExecution_hpp
#define FusedProjBufExecution_hpp

#include <vector>
#include "backend/opencl/execution/buffer/ConvBufExecution.hpp"
#include "backend/opencl/execution/image/CommonExecution.hpp"
#include "core/AutoStorage.h"

namespace MNN {
namespace OpenCL {

struct ConvBufResource;

// The synthetic member ops. Shared across clones: each clone's child
// executions keep raw `const Op*` pointers into these buffers, and
// re-serializing them per clone would copy every folded weight blob again.
struct FusedProjSubOps {
    std::vector<std::shared_ptr<BufferStorage>> convs;
    std::shared_ptr<BufferStorage> mulSilu;
    std::shared_ptr<BufferStorage> layerNorm;
};

class FusedProjBufExecution : public CommonExecution {
public:
    FusedProjBufExecution(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                          const MNN::Op *op, Backend *backend);
    FusedProjBufExecution(std::shared_ptr<FusedProjSubOps> subOps, const MNN::Op *op, Backend *backend);
    virtual ~FusedProjBufExecution() = default;

    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    // Encodes the group's single fused GEMV; only reached on the fused path.
    virtual ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend *bn, const Op *op, Execution **dst) override;

private:
    bool _createWeightedChildren(Backend* backend);
    bool _createMulSilu(Backend* backend, const std::vector<Tensor*>& outputs);
    static bool _cloneChild(const std::shared_ptr<Execution>& src, Backend* bn,
                            const std::shared_ptr<BufferStorage>& op, std::shared_ptr<Execution>& dst);
    template <typename F>
    ErrorCode _forEachChild(F run, const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);
    // Whether this shape can run as one GEMV dispatch over all members; collects
    // the member conv resources it would bind into mConvRes.
    bool _fusedGemvUsable(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);

    // Declared before the children so it outlives them: the child executions
    // hold raw `const Op*` pointers into these buffers.
    std::shared_ptr<FusedProjSubOps> mSubOps;
    std::vector<Tensor*> mConvInput{nullptr}, mConvOutput{nullptr};
    std::vector<std::shared_ptr<Execution>> mConvs;
    // gate/up only: the SiLU-mul child and the two projection intermediates.
    std::shared_ptr<Execution> mMulSilu;
    std::shared_ptr<Tensor> mGate;
    std::shared_ptr<Tensor> mUp;
    std::shared_ptr<Execution> mLn;
    std::shared_ptr<Tensor> mNormalized;
    std::shared_ptr<Tensor> mProjected;
    const FusedLinearParam *mParam = nullptr;
    // Fused decode path: one GEMV dispatch for the whole group, reading the
    // member convs' packed weights directly (see _fusedGemvUsable).
    bool mUseFusedGemv = false;
    std::vector<std::shared_ptr<ConvBufResource>> mConvRes;
    std::vector<uint32_t> mFusedGws{1, 1};
    std::vector<uint32_t> mFusedLws{1, 1};
    bool mIsGateUp = false;
    bool mHasLn    = false;
    int mNumConvs  = 0;
    // Projection outputs the group produces: 1 for gate/up (the SiLU-mul
    // result), otherwise one per conv. Also the index of residual_out.
    int mNumProjOut = 0;
};

} // namespace OpenCL
} // namespace MNN

#endif /* FusedProjBufExecution_hpp */
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
