#ifndef MNN_CANN_LINEAR_ATTENTION_HPP
#define MNN_CANN_LINEAR_ATTENTION_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../backend/CANNExecutionBackend.hpp"
#include "core/Execution.hpp"
#include "core/OpCommonUtils.hpp"
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "core/AttentionState.hpp"
#endif

namespace MNN {
namespace CANN {

class CANNLinearAttention : public Execution {
public:
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    struct LinearAttnState {
        static constexpr const char* storageType = "MNN.CANN.Linear";
        const CANNRuntime* runtime = nullptr;
        CANNKvSlice paramSlice;     // [4, D_conv] FP16 convW (tap-major) + 64 FP32 gate_coef + 64 FP32 gate_bias
        CANNKvSlice convStateSlice; // [3, D_conv] FP16 persistent conv state (tap-major)
        CANNKvSlice rnnStateSlice;  // [H_v, d_k, d_v] FP16 persistent recurrent state
        size_t convStateBytes = 0;
        size_t rnnStateBytes = 0;
        int convDim = 0;
        int numVHeads = 0;
        int headKDim = 0;
        int headVDim = 0;
        bool convWeightPacked = false;
        bool needZero = true;

        ~LinearAttnState() {
            if (runtime) {
                runtime->freeKv(paramSlice);
                runtime->freeKv(convStateSlice);
                runtime->freeKv(rnnStateSlice);
            }
        }
    };

    struct SharedScratch {
        const CANNRuntime* runtime = nullptr;
        CANNKvSlice slice;
        int maxChunkS = 0;
        int convDim = 0;

        ~SharedScratch() {
            if (runtime) {
                runtime->freeKv(slice);
            }
        }
    };

    struct Config {
        int numKHeads = 0;
        int numVHeads = 0;
        int headKDim = 0;
        int headVDim = 0;
        bool useQkL2Norm = false;
        bool gateFold = false;
        std::vector<float> gateCoef;
        std::vector<float> gateBias;
    };
#endif

    static CANNLinearAttention* create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                       const std::vector<Tensor*>& outputs);

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    CANNLinearAttention(CANNExecutionBackend* backend, Config cfg);
    ~CANNLinearAttention() override = default;

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override;

private:
    ErrorCode ensureAllocated(int convDim);
    ErrorCode ensureScratch(int convDim);
    void packConvWeightOnce(const Tensor* convWeightTensor, int convDim);

    Config mCfg;
    std::shared_ptr<LinearAttnState> mState;
    std::shared_ptr<SharedScratch> mScratch;
#endif
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_LINEAR_ATTENTION_HPP
