#pragma once

#include <memory>
#include <vector>

#include "CANNExecutionBackend.hpp"
#include "core/AutoStorage.h"
#include "core/Execution.hpp"

namespace MNN {
namespace CANN {

class CANNFusedProj : public Execution {
public:
    struct Shared {
        bool gateUp = false;
        bool hasLn = false;
        int inputCount = 0;
        std::vector<std::shared_ptr<BufferStorage>> convOps;
        std::shared_ptr<BufferStorage> mulSiluOp;
        std::shared_ptr<BufferStorage> layerNormOp;
    };

    static CANNFusedProj* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs);

    CANNFusedProj(CANNExecutionBackend* backend, std::shared_ptr<Shared> shared);
    virtual ~CANNFusedProj() = default;

    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;

private:
    std::shared_ptr<Shared> mShared;
    std::vector<std::shared_ptr<Execution>> mConvs;
    std::shared_ptr<Execution> mFusedGateUp;
    std::shared_ptr<Execution> mMulSilu;
    std::shared_ptr<Execution> mLn;
    std::shared_ptr<Tensor> mNormalized;
    std::shared_ptr<Tensor> mGate;
    std::shared_ptr<Tensor> mUp;
    std::vector<Tensor*> mConvInput{nullptr};
    std::vector<Tensor*> mConvOutput{nullptr};
};

} // namespace CANN
} // namespace MNN
