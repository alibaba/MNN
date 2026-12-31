#include "HexagonExecutionFactory.hpp"

#include "HexagonConvolution.hpp"
#include "HexagonConvolutionInt8.hpp"
#include "HexagonQuantization.hpp"
#include "HexagonQuantize.hpp"
#include "HexagonDeconvolution.hpp"
#include "HexagonTMac.hpp"
#include "HexagonConvolutionDepthwise.hpp"
#include "HexagonPooling.hpp"
#include "HexagonRaster.hpp"
#include "HexagonScale.hpp"
#include "HexagonLoop.hpp"
#include "HexagonUnary.hpp"
#include "HexagonBinary.hpp"
#include "HexagonCast.hpp"
#include "HexagonLayerNorm.hpp"
#include "HexagonGatedRMSNorm.hpp"
#include "HexagonRoPE.hpp"
#include "HexagonSelect.hpp"
#include "HexagonTopKV2.hpp"
#include "HexagonSoftmax.hpp"
#include "HexagonReduction.hpp"
#include "HexagonRelu.hpp"
#include "HexagonInterp.hpp"
#include "HexagonRelu6.hpp"
#include "HexagonPRelu.hpp"
#include "HexagonLSTM.hpp"
#include "HexagonIndexedLinear.hpp"
#include "HexagonFusedLinear.hpp"
#include "core/Macro.h"
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "HexagonAttention.hpp"
#include "HexagonLinearAttention.hpp"
#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include "core/AttentionCommon.hpp"
#include "htp_command.h"
#endif

namespace MNN {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
class HexagonHyperConnection : public HexagonExecution {
public:
    HexagonHyperConnection(Backend* backend, const HyperConnectionConfig& config)
        : HexagonExecution(backend), mConfig(config) {}

    ErrorCode onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                         std::vector<HexagonCommand>& dst) override {
        DSPHyperConnectionParam p = {mConfig.phase, inputs[0]->length(0) * inputs[0]->length(1),
            mConfig.streams, mConfig.hiddenSize, mConfig.rank, mConfig.hasInject, mConfig.epsilon};
        std::vector<std::pair<int, int>> src(inputs.size()), dest(outputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            src[i] = HexagonBackend::getDevicePtr(inputs[i]);
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            dest[i] = HexagonBackend::getDevicePtr(outputs[i]);
        }
        dst.emplace_back();
        dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_HYPER_CONNECTION,
                         &p, sizeof(p), src, dest, inputs, outputs);
        return NO_ERROR;
    }

private:
    HyperConnectionConfig mConfig;
};
#endif

static void logUnsupportedOp(const Op* op, const std::vector<Tensor*>& inputs,
                             const std::vector<Tensor*>& outputs) {
    if (op == nullptr) {
        MNN_PRINT("[MNN::Hexagon] create unsupported: null op, inputs=%zu, outputs=%zu\n", inputs.size(),
                  outputs.size());
        return;
    }
    const char* opName = op->name() == nullptr ? "" : op->name()->c_str();
    MNN_PRINT("[MNN::Hexagon] create unsupported: type=%d, name=%s, inputs=%zu, outputs=%zu\n",
              static_cast<int>(op->type()), opName, inputs.size(), outputs.size());
}

Execution* HexagonExecutionFactory::create(const Op* op, const std::vector<Tensor*>& inputs,
                                          const std::vector<Tensor*>& outputs, Backend* backend) {
    if (op == nullptr) {
        logUnsupportedOp(op, inputs, outputs);
        return nullptr;
    }
    Execution* execution = nullptr;
    switch (op->type()) {
        case OpType_LayerNorm:
            execution = HexagonLayerNorm::create(backend, op);
            break;
        case OpType_GatedRMSNorm:
            execution = HexagonGatedRMSNorm::create(backend, op, inputs, outputs);
            break;
        case OpType_Convolution: {
            if (inputs.size() > 1) {
                break;
            }
            auto conv2d = op->main_as_Convolution2D();
            if (conv2d == nullptr || conv2d->common() == nullptr || conv2d->common()->group() != 1) {
                break;
            }
            if (supportsW8A8Conv1x1(op, inputs, outputs)) {
                return HexagonConvolutionInt8::create(backend, op, inputs, outputs);
            }
            if (auto exe = HexagonTMac::create(backend, op, inputs, outputs)) {
                return exe;
            }
            execution = HexagonConvolution::create(backend, op);
            break;
        }
        case OpType_ConvolutionDepthwise:
            execution = HexagonConvolutionDepthwise::create(backend, op);
            break;
        case OpType_Deconvolution:
            execution = HexagonDeconvolution::create(backend, op, inputs, outputs);
            break;
        case OpType_Scale:
            execution = HexagonScale::create(backend, op);
            break;
        case OpType_Pooling:
            if (outputs.size() > 1) {
                break;
            }
            execution = HexagonPooling::create(backend, op);
            break;
        case OpType_Raster:
            execution = HexagonRaster::create(backend, op);
            break;
        case OpType_While:
            execution = HexagonLoop::create(backend, op);
            break;
        case OpType_UnaryOp:
            execution = HexagonUnary::create(backend, op);
            break;
        case OpType_Reduction:
            execution = HexagonReduction::create(backend, op, inputs, outputs);
            break;
        case OpType_ReLU:
            execution = HexagonRelu::create(backend, op);
            break;
        case OpType_ReLU6:
            execution = HexagonRelu6::create(backend, op);
            break;
        case OpType_Interp:
            execution = HexagonInterp::create(backend, op, inputs, outputs);
            break;
        case OpType_PReLU:
            execution = HexagonPRelu::create(backend, op, inputs, outputs);
            break;
        case OpType_BinaryOp:
            execution = HexagonBinary::create(backend, op);
            break;
        case OpType_Eltwise:
            // The DSP path folds exactly two inputs; N-ary Eltwise stays on CPU.
            if (inputs.size() == 2) {
                execution = HexagonBinary::create(backend, op);
            }
            break;
        case OpType_Cast:
            execution = HexagonCast::create(backend, op, inputs, outputs);
            break;
        case OpType_FloatToInt8:
        case OpType_Int8ToFloat:
            execution = HexagonQuantize::create(backend, op, inputs, outputs);
            break;
        case OpType_RoPE:
            execution = HexagonRoPE::create(backend, op);
            break;
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
        case OpType_Attention: {
            auto param = op->main_as_AttentionParam();
            if (param && !param->has_token_indices()) {
                execution = HexagonAttention::create(backend, op, inputs, outputs);
            }
            break;
        }
#endif
        case OpType_Select:
            execution = HexagonSelect::create(backend, op);
            break;
        case OpType_TopKV2:
            execution = HexagonTopKV2::create(backend, op, inputs, outputs);
            break;
        case OpType_ArgMax:
            execution = HexagonArgMax::create(backend, op, inputs, outputs);
            break;
        case OpType_Softmax:
            execution = HexagonSoftmax::create(backend, op, inputs, outputs);
            break;
        case OpType_LSTM:
            execution = HexagonLSTM::create(backend, op, inputs, outputs);
            break;
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
        case OpType_IndexedLinear:
            execution = HexagonIndexedLinear::create(backend, op, inputs, outputs);
            break;
        case OpType_HyperConnection: {
            auto runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
            HyperConnectionConfig config;
            if ((runtime->info().capabilities & DSP_CAP_HYPER_CONNECTION) &&
                validateHyperConnection(op, inputs, outputs, &config)) {
                execution = new HexagonHyperConnection(backend, config);
            }
            break;
        }
        case OpType_FusedLinear:
            execution = HexagonFusedLinear::create(backend, op, inputs, outputs);
            break;
        case OpType_LinearAttention:
            execution = HexagonLinearAttention::create(backend, op, inputs, outputs);
            break;
#endif
        default:
            break;
    }
    if (execution == nullptr) {
        logUnsupportedOp(op, inputs, outputs);
    }
    return execution;
}

} // namespace MNN
