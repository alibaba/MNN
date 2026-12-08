//
//  GatedRMSNormExecution.hpp
//  MNN
//
//  Fused out = (RMSNorm(x) * gamma + beta) * silu(z) for the CUDA backend.
//

#ifndef GatedRMSNormExecution_hpp
#define GatedRMSNormExecution_hpp

#include "core/Execution.hpp"
#include "backend/cuda/core/CUDABackend.hpp"
#include <vector>
#include <memory>

namespace MNN {
namespace CUDA {

class GatedRMSNormExecution : public Execution {
public:
    GatedRMSNormExecution(const LayerNorm* param, Backend* backend, int outside, int inside, int heads);
    virtual ~GatedRMSNormExecution();

    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;

private:
    CUDARuntime* mRuntime;
    int mOutside;
    int mInside;
    int mHeads;
    int mGammaSize = 0;
    float mEps;
    bool mHasGamma;
    std::unique_ptr<Tensor> mGammaTensor;
    std::unique_ptr<Tensor> mBetaTensor;
};

} // namespace CUDA
} // namespace MNN
#endif