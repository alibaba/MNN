#ifndef MNN_CUDA_LINEAR_ATTENTION_EXECUTION_HPP
#define MNN_CUDA_LINEAR_ATTENTION_EXECUTION_HPP

#include "core/AttentionState.hpp"
#include "core/Execution.hpp"
#include "backend/cuda/core/CUDABackend.hpp"
#include "core/StatePolicies.hpp"

namespace MNN {
namespace CUDA {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

struct CUDAStateCache {
    static constexpr const char* storageType = "MNN.CUDA.Linear";
    std::shared_ptr<Tensor> mConvState;      // [B, D, convStateSize] on GPU, float32
    std::shared_ptr<Tensor> mRecurrentState; // [B, H, d_k, d_v] on GPU, float32
};

class CUDALinearAttention : public Execution {
public:
    CUDALinearAttention(Backend* backend, const MNN::Op* op);
    virtual ~CUDALinearAttention();
    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override { return bindLinearState(entry, mStateCache); }

private:
    CUDABackend* mCudaBackend;
    std::string mAttentionType;
    int mNumKHeads;
    int mNumVHeads;
    int mHeadKDim;
    int mHeadVDim;
    bool mUseQKL2Norm;
    bool mGateFold = false;
    int mPrecision;

    // gate/beta chain fold (gate_fold): per-head -exp(A_log) at [0..63] and
    // dt_bias at [64..127] on device, uploaded once at construction.
    std::shared_ptr<Tensor> mGateFoldConst;

    // Persistent state shared between prefill/decode via onClone
    std::shared_ptr<CUDAStateCache> mStateCache;

    bool mUseSharedWorkspace = false;
    size_t mConvWorkspaceBytes = 0;

    // Temporary GPU buffers (DYNAMIC)
    std::shared_ptr<Tensor> mConvOut;           // [B, D, L] conv output after SiLU
    std::shared_ptr<Tensor> mConvOutTransposed; // [B, L, D] transposed for coalesced prefill access
    std::shared_ptr<Tensor> mChunkWorkspace;    // chunked GDN prefill intermediates (fp16)
};

#endif // MNN_SUPPORT_TRANSFORMER_FUSE

} // namespace CUDA
} // namespace MNN

#endif // MNN_CUDA_LINEAR_ATTENTION_EXECUTION_HPP
