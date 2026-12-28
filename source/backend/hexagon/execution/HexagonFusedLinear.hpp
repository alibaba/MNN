//
//  HexagonFusedLinear.hpp
//  MNN
//
//  Decode groups compatible GEMVs into one DSP command over the existing weight buffers.
//

#ifndef HexagonFusedLinear_hpp
#define HexagonFusedLinear_hpp

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include <memory>
#include <vector>

#include "HexagonConvolution.hpp"
#include "core/AutoStorage.h"
#include "core/Execution.hpp"

namespace MNN {

class HexagonFusedLinear : public Execution {
public:
    static HexagonFusedLinear* create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                      const std::vector<Tensor*>& outputs);
    ~HexagonFusedLinear() override = default;

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    // Immutable state shared by clones: serialized member ops (children reference into them) and
    // the conv resources the fused decode launch reads.
    struct Shared {
        std::vector<std::shared_ptr<BufferStorage>> convOps;
        std::shared_ptr<BufferStorage> mulOp;
        std::shared_ptr<BufferStorage> layerNormOp;
        std::vector<std::shared_ptr<HexagonConvolution::Resource>> convResources; // empty: no fused decode
        bool gateUp = false;
        bool hasLn = false;
        int inputCount = 0;
    };

    HexagonFusedLinear(Backend* backend, std::shared_ptr<Shared> shared);
    bool fusedDecodeOk(int rows) const;
    bool fusedPrefillGateUpOk(int rows) const;

    std::shared_ptr<Shared> mShared;
    std::vector<Tensor*> mConvInput{nullptr}, mConvOutput{nullptr};
    std::vector<std::shared_ptr<Execution>> mConvs;
    std::shared_ptr<Execution> mMul;
    std::shared_ptr<Execution> mLn;

    std::shared_ptr<Tensor> mNormalized;
    std::shared_ptr<Tensor> mGate;
    std::shared_ptr<Tensor> mUp;
    bool mUseFused = false;
    std::vector<HexagonCommand> mFusedCmds;
};

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* HexagonFusedLinear_hpp */
