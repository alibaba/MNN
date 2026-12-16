//
//  ShapeAttention.cpp
//  MNN
//
//  Created by MNN on 2023/09/10.
//  Copyright © 2018, Alibaba Group Holding Limited
//
#include "shape/SizeComputer.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include "core/AttentionCommon.hpp"

namespace MNN {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
class RoPESizeComputer : public SizeComputer {
    virtual bool onComputeSize(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) const override {
        auto param = op->main_as_RoPEParam();
        MNN_ASSERT(inputs.size() == 4);
        MNN_ASSERT(outputs.size() == 2);
        if (param == nullptr || param->num_head() <= 0 || param->kv_num_head() <= 0 || param->head_dim() <= 0) {
            MNN_ERROR("RoPE: invalid C4 head config.\n");
            return false;
        }
        auto q = inputs[0], k = inputs[1];
        if (TensorUtils::getDescribe(q)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
            TensorUtils::getDescribe(k)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 || q->dimensions() < 2 ||
            k->dimensions() < 2 || q->length(1) != param->num_head() * param->head_dim() ||
            k->length(1) != param->kv_num_head() * param->head_dim()) {
            MNN_ERROR("RoPE: input must be C4 packed q/k tensors.\n");
            return false;
        }
        auto qo = outputs[0], ko = outputs[1];
        qo->buffer().dimensions = 4;
        qo->buffer().dim[0].extent = 1;
        qo->buffer().dim[1].extent = q->length(0);
        qo->buffer().dim[2].extent = param->num_head();
        qo->buffer().dim[3].extent = param->head_dim();
        qo->buffer().type = q->buffer().type;
        TensorUtils::getDescribe(qo)->dimensionFormat = MNN_DATA_FORMAT_NHWC;
        ko->buffer().dimensions = 4;
        ko->buffer().dim[0].extent = 1;
        ko->buffer().dim[1].extent = k->length(0);
        ko->buffer().dim[2].extent = param->kv_num_head();
        ko->buffer().dim[3].extent = param->head_dim();
        ko->buffer().type = k->buffer().type;
        TensorUtils::getDescribe(ko)->dimensionFormat = MNN_DATA_FORMAT_NHWC;
        return true;
    }
};

class FmhaV2SizeComputer : public SizeComputer {
    virtual bool onComputeSize(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) const override {
        auto input0 = inputs[0], output0 = outputs[0];
        MNN_ASSERT(inputs.size() == 1);
        MNN_ASSERT(input0->buffer().dimensions == 3);

        output0->buffer().dim[0].extent = input0->buffer().dim[0].extent;
        output0->buffer().dim[1].extent = input0->buffer().dim[1].extent;
        output0->buffer().dim[2].extent = input0->buffer().dim[2].extent / 3;
        output0->buffer().dimensions = 3;
        // MNN_PRINT("fmhaV2 shape:%d %d, %d %d %d %d %d\n", input0->buffer().dimensions, output0->buffer().dimensions,
        // input0->buffer().dim[0].extent, input0->buffer().dim[1].extent, input0->buffer().dim[2].extent,
        // input0->buffer().dim[3].extent, input0->buffer().dim[4].extent); MNN_ASSERT(input0->buffer().dim[3].extent ==
        // 3);
        output0->buffer().type = input0->buffer().type;
        TensorUtils::getDescribe(output0)->dimensionFormat = TensorUtils::getDescribe(input0)->dimensionFormat;
        // printf("fmhaV2 shape:%d %d, %d %d %d\n", input0->buffer().dimensions, output0->buffer().dimensions,
        // input0->buffer().dim[0].extent, input0->buffer().dim[1].extent, input0->buffer().dim[2].extent);
        return true;
    }
};

class FmhcaSizeComputer : public SizeComputer {
    virtual bool onComputeSize(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) const override {
        MNN_ASSERT(inputs.size() == 2);
        MNN_ASSERT(outputs.size() == 1);
        auto input0 = inputs[0];
        auto input1 = inputs[1];
        auto output0 = outputs[0];
        MNN_ASSERT(input0->buffer().dimensions == 3);
        MNN_ASSERT(input1->buffer().dimensions == 3);

        output0->buffer().dim[0].extent = input0->buffer().dim[0].extent;
        output0->buffer().dim[1].extent = input0->buffer().dim[1].extent;
        output0->buffer().dim[2].extent = input0->buffer().dim[2].extent;
        output0->buffer().dimensions = 3;
        // MNN_ASSERT(input1->buffer().dim[0].extent == input0->buffer().dim[0].extent);
        // MNN_ASSERT(input1->buffer().dim[2].extent == input0->buffer().dim[2].extent);
        // MNN_ASSERT(input1->buffer().dim[4].extent == input0->buffer().dim[3].extent);
        output0->buffer().type = input0->buffer().type;
        TensorUtils::getDescribe(output0)->dimensionFormat = TensorUtils::getDescribe(input0)->dimensionFormat;
        // printf("fmhca shape:%d %d %d, %d %d %d\n", input0->buffer().dimensions, input1->buffer().dimensions,
        // output0->buffer().dimensions, input0->buffer().dim[0].extent, input0->buffer().dim[1].extent,
        // input0->buffer().dim[2].extent);
        return true;
    }
};

class AttentionSizeComputer : public SizeComputer {
public:
    virtual bool onComputeSize(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) const override {
        auto param = op->main_as_AttentionParam();
        if (!param || outputs.size() != 1 || !outputs[0]) {
            return false;
        }
        const bool indexed = param->has_token_indices();
        if (indexed) {
            if (!validateIndexedSparseAttention(op, inputs)) {
                MNN_ERROR("Indexed sparse attention: invalid parameters or inputs.\n");
                return false;
            }
        } else if (inputs.size() < 3 || inputs.size() > 5 || !inputs[0] || inputs[0]->dimensions() != 4) {
            return false;
        }
        auto input = inputs[0], output = outputs[0];
        if (!indexed && inputs.size() == 5 && (inputs[4] == nullptr || inputs[4]->dimensions() != 1 ||
            inputs[4]->length(0) != input->length(2) || inputs[4]->getType() != halide_type_of<float>() ||
            TensorUtils::getDescribe(inputs[4])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4)) {
            return false;
        }
        if (param->output_c4()) {
            output->buffer().dim[0].extent = input->buffer().dim[0].extent * input->buffer().dim[1].extent;
            output->buffer().dim[1].extent = input->buffer().dim[2].extent * input->buffer().dim[3].extent;
            output->buffer().dim[2].extent = 1;
            output->buffer().dim[3].extent = 1;
            output->buffer().dimensions = 4;
            output->buffer().type = input->buffer().type;
            TensorUtils::getDescribe(output)->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        } else {
            output->buffer().dim[0].extent = input->buffer().dim[0].extent;
            output->buffer().dim[1].extent = input->buffer().dim[1].extent;
            output->buffer().dim[2].extent = input->buffer().dim[2].extent * input->buffer().dim[3].extent;
            output->buffer().dimensions = 3;
            output->buffer().type = input->buffer().type;
            // Indexed attention returns flattened rows even when RoPE labels Q as NHWC.
            TensorUtils::getDescribe(output)->dimensionFormat =
                indexed ? MNN_DATA_FORMAT_NCHW : TensorUtils::getDescribe(input)->dimensionFormat;
        }
        return true;
    }
    virtual float onComputeFlops(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs) const override {
        auto param = op->main_as_AttentionParam();
        if (param && param->has_token_indices()) {
            return SizeComputer::onComputeFlops(op, inputs, outputs);
        }
        if (inputs.size() < 2 || inputs[0] == nullptr || inputs[1] == nullptr || inputs[0]->dimensions() != 4 ||
            inputs[1]->dimensions() != 4) {
            return 0.f;
        }
        auto seqLen = static_cast<float>(inputs[0]->length(1));
        auto kvSeqLen = static_cast<float>(inputs[1]->length(1));
        auto headDim = static_cast<float>(inputs[0]->length(3));
        auto numHead = static_cast<float>(inputs[0]->length(2));
        float flops = 0.f;
        // qk + qkv
        flops += (2 * numHead * seqLen * headDim * kvSeqLen);
        // softmax
        flops += (numHead * seqLen * kvSeqLen);
        return flops / FLOPS_M;
    }
};

class LinearAttentionSizeComputer : public SizeComputer {
public:
    virtual bool onComputeSize(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) const override {
        if (op == nullptr || outputs.empty() || outputs[0] == nullptr) {
            return false;
        }
        auto param = op->main_as_LinearAttentionParam();
        if (param == nullptr) {
            return false;
        }
        const bool shortConv = param->attn_type() != nullptr && param->attn_type()->str() == "short_conv";
        const int weightIndex = linearAttentionWeightIndex(shortConv, inputs.size());
        if (weightIndex < 0 || inputs[0] == nullptr || inputs[weightIndex] == nullptr ||
            (!shortConv && (inputs[1] == nullptr || inputs[2] == nullptr))) {
            return false;
        }
        auto input = inputs[0];
        auto output = outputs[0];

        auto inputFormat = TensorUtils::getDescribe(input)->dimensionFormat;
        if (inputFormat == MNN_DATA_FORMAT_NC4HW4) {
            // LLM Linear projections flatten batch and sequence into N. The
            // packed path currently supports the batch=1 LLM execution model.
            // Keep head_v_dim as C so per-head RMSNorm can remain packed.
            if (input->dimensions() != 4 || input->length(0) <= 0 || input->length(1) <= 0 || input->length(2) != 1 ||
                input->length(3) != 1 || param->num_v_heads() <= 0 || param->head_v_dim() <= 0) {
                MNN_ERROR("LinearAttention: invalid C4 input or head configuration.\n");
                return false;
            }
            output->buffer().dimensions = 4;
            output->buffer().dim[0].extent = input->length(0) * param->num_v_heads();
            output->buffer().dim[1].extent = param->head_v_dim();
            output->buffer().dim[2].extent = 1;
            output->buffer().dim[3].extent = 1;
            output->buffer().type = input->buffer().type;
            TensorUtils::getDescribe(output)->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
            return true;
        }

        int batch = input->length(0);
        int seq_len = input->length(2);
        int num_v_heads = param->num_v_heads();
        int head_v_dim = param->head_v_dim();

        // Output: [Batch, SeqLen, NumVHeads, HeadVDim]
        output->buffer().dimensions = 4;
        output->buffer().dim[0].extent = batch;
        output->buffer().dim[1].extent = seq_len;
        output->buffer().dim[2].extent = num_v_heads;
        output->buffer().dim[3].extent = head_v_dim;

        output->buffer().type = input->buffer().type;
        TensorUtils::getDescribe(output)->dimensionFormat = TensorUtils::getDescribe(input)->dimensionFormat;
        return true;
    }
    virtual float onComputeFlops(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs) const override {
        if (op == nullptr) {
            return 0.f;
        }
        auto param = op->main_as_LinearAttentionParam();
        if (param == nullptr) {
            return 0.f;
        }
        const bool shortConv = param->attn_type() != nullptr && param->attn_type()->str() == "short_conv";
        const int weightIndex = linearAttentionWeightIndex(shortConv, inputs.size());
        if (weightIndex < 0 || inputs[0] == nullptr || inputs[weightIndex] == nullptr) {
            return 0.f;
        }
        auto input = inputs[0];
        float L = static_cast<float>(TensorUtils::getDescribe(input)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4
                                         ? input->length(0)
                                         : input->length(2));
        float D = static_cast<float>(input->length(1));
        int H = param->num_v_heads();
        int dk = param->head_k_dim();
        int dv = param->head_v_dim();
        int K = inputs[weightIndex]->length(2);
        float flops = 0.f;
        // Conv1D + SiLU: D * L * (2*K + 4)
        flops += D * L * (2.f * K + 4.f);
        // Per timestep per head: DualMatVec (4*dk*dv) + DecayRankOneUpdate (3*dk*dv) + delta (3*dv)
        flops += L * H * (7.f * dk * dv + 3.f * dv);
        return flops / FLOPS_M;
    }
};

class SparseAttentionIndexerSizeComputer : public SizeComputer {
public:
    virtual bool onComputeSize(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) const override {
        const int rowStride = sparseIndexerRowStride(op, inputs);
        if (outputs.size() != 1 || !outputs[0] || !rowStride) {
            return false;
        }
        auto output = outputs[0];
        output->buffer().dimensions = 3;
        output->buffer().dim[0].extent = 1;
        output->buffer().dim[1].extent = inputs[0]->length(1);
        output->buffer().dim[2].extent = rowStride;
        output->buffer().type = halide_type_of<int>();
        TensorUtils::getDescribe(output)->dimensionFormat = MNN_DATA_FORMAT_NCHW;
        return true;
    }
};

REGISTER_SHAPE_INPUTS_TRANSFORMER_FUSE(FmhaV2SizeComputer, OpType_FmhaV2);
REGISTER_SHAPE_INPUTS_TRANSFORMER_FUSE(FmhcaSizeComputer, OpType_Fmhca);
REGISTER_SHAPE_INPUTS_TRANSFORMER_FUSE(RoPESizeComputer, OpType_RoPE);
REGISTER_SHAPE_INPUTS_TRANSFORMER_FUSE(AttentionSizeComputer, OpType_Attention);
REGISTER_SHAPE_INPUTS_TRANSFORMER_FUSE(SparseAttentionIndexerSizeComputer, OpType_SparseAttentionIndexer);
REGISTER_SHAPE_INPUTS_TRANSFORMER_FUSE(LinearAttentionSizeComputer, OpType_LinearAttention);
#endif

} // namespace MNN
