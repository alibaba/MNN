//
//  HexagonLinearAttention.hpp
//  MNN
//
//  OpType_LinearAttention on the DSP (DSP_OP_LINEAR_ATTN): gated_delta_rule (Qwen3.5) and short_conv
//  (LFM2) in the packed C4 LLM layout. Parameters the kernel does not cover are refused at creation, so
//  the op stays on the CPU backup. Layouts cannot be refused there: StaticModule pre-creates this op
//  with no tensors (see _tensorsSupported), so that check runs in onBuildCmd and fails resize instead.
//

#ifndef HexagonLinearAttention_hpp
#define HexagonLinearAttention_hpp

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "core/AttentionState.hpp"
#include <memory>
#include <vector>

#include "HexagonExecution.hpp"
#include "htp_command.h"

namespace MNN {
struct SequenceStatePolicy;

class HexagonLinearAttention : public HexagonExecution {
public:
    static HexagonLinearAttention* create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                          const std::vector<Tensor*>& outputs);
    ~HexagonLinearAttention() override = default;

    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    bool onClone(Backend* bn, const Op* op, Execution** dst) override;
    bool onBindState(StateEntry& entry) override {
        if (!bindLinearState(entry, mState)) {
            return false;
        }
        mState->allocBackend = entry.backend();
        return true;
    }

private:
    // A clone can resize first and die first. Allocate STATIC buffers on the backend retained by Storage.
    struct State {
        static constexpr const char* storageType = "MNN.Hexagon.Linear";
        ~State();
        Backend* allocBackend = nullptr;
        std::shared_ptr<Tensor> mConvState;
        std::shared_ptr<Tensor> mRecurrentState;
        std::shared_ptr<Tensor> gateConst;
        bool needZero = true; // freshly allocated memory is undefined
    };

    HexagonLinearAttention(Backend* backend, const DSPLinearAttnParam& param, std::vector<float> gateConst);
    ErrorCode onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                         std::vector<HexagonCommand>& dst) override;

    DSPLinearAttnParam mParam;
    std::vector<float> mGateConstHost; // [coef[Hv], bias[Hv]] when gate_fold
    std::shared_ptr<State> mState;
    std::vector<HexagonCommand> mZeroCmd;
    std::shared_ptr<Tensor> mWorkspace;
};

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* HexagonLinearAttention_hpp */
