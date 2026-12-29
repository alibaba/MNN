//
//  FuseTransformerC4.cpp
//  MNNConverter
//
//  Created by MNN on 2026/06/23.
//

#include <MNN/MNNDefine.h>
#include "../PostTreatUtils.hpp"
#include "../Global.hpp"
#include "config.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using namespace MNN;

namespace {

static bool supportsAttentionC4(const OpT* op) {
    auto param = op && op->type == OpType_Attention ? op->main.AsAttentionParam() : nullptr;
    return param && !param->has_token_indices;
}

static bool sameConsumers(const std::unordered_map<int, std::vector<int>>& consumers, int tensor, int opIdx) {
    auto iter = consumers.find(tensor);
    return iter != consumers.end() && iter->second.size() == 1 && iter->second[0] == opIdx;
}

static std::unique_ptr<OpT> cloneOp(const OpT* op) {
    if (op == nullptr) {
        return nullptr;
    }
    flatbuffers::FlatBufferBuilder builder(1024);
    builder.Finish(Op::Pack(builder, op));
    return std::unique_ptr<OpT>(flatbuffers::GetRoot<Op>(builder.GetBufferPointer())->UnPack());
}

static std::vector<std::unique_ptr<OpT>> cloneOps(const std::vector<std::unique_ptr<OpT>>& ops) {
    std::vector<std::unique_ptr<OpT>> copy;
    copy.reserve(ops.size());
    for (auto& op : ops) {
        copy.emplace_back(cloneOp(op.get()));
    }
    return copy;
}

struct PreConvertMatch {
    bool valid;
    int reshapeIdx;
    int convertIdx;
    int convertOut;
    int inputTensor;
    int hiddenSize;
    std::vector<int> convUsers;
    PreConvertMatch() : valid(false), reshapeIdx(-1), convertIdx(-1), convertOut(-1), inputTensor(-1), hiddenSize(0) {}
};

struct PostConvertMatch {
    bool valid;
    int convIdx;
    int convertIdx;
    int reshapeIdx;
    int convOut;
    int reshapeOut;
    int channel;
    PostConvertMatch()
        : valid(false), convIdx(-1), convertIdx(-1), reshapeIdx(-1), convOut(-1), reshapeOut(-1), channel(0) {}
};

struct RopeInputMatch {
    bool valid;
    int input;
    int channel;
    std::vector<int> removeIndexes;
    RopeInputMatch() : valid(false), input(-1), channel(0) {}
};

struct ProjectionExpressionMatch {
    bool valid;
    PostConvertMatch projection;
    std::vector<int> c4Ops;
    std::map<int, int> c4Constants;
    ProjectionExpressionMatch() : valid(false) {}
};

struct TensorReplacement {
    int oldTensor;
    int newTensor;
    TensorReplacement(int oldValue, int newValue) : oldTensor(oldValue), newTensor(newValue) {}
};

struct LinearAttentionC4Plan {
    bool valid;
    bool shortConv;
    int attentionIdx;
    int outputConvIdx;
    int outputPreConvertOut;
    int outputInputC4;
    int finalReshapeIdx;
    int finalValueDim;
    // Legacy Reshape/Cast*/RMSNorm/SILU/MUL chain folded into one GatedRMSNorm:
    // the LayerNorm op at this index is morphed in the apply phase.
    int gatedNormConstructIdx;
    int gatedNormX;
    int gatedNormZ;
    int gatedNormOut;
    std::vector<TensorReplacement> replacements;
    std::vector<int> c4Ops;
    std::map<int, int> c4Constants;
    std::set<int> removeIndexes;
    LinearAttentionC4Plan()
        : valid(false),
          shortConv(false),
          attentionIdx(-1),
          outputConvIdx(-1),
          outputPreConvertOut(-1),
          outputInputC4(-1),
          finalReshapeIdx(-1),
          finalValueDim(0),
          gatedNormConstructIdx(-1),
          gatedNormX(-1),
          gatedNormZ(-1),
          gatedNormOut(-1) {}
};

class TransformerC4Graph {
public:
    // No defaults on the fuse switches: every caller must pass the ones read
    // from modelConfig, so a new graph site cannot silently opt back into
    // fusion the user disabled.
    TransformerC4Graph(std::vector<std::unique_ptr<OpT>>& ops, std::vector<std::string>& tensors,
                       const std::set<int>& graphOutputs, bool fuseQkvProj, bool fuseGateUpProj, bool fuseLnProj)
        : mOps(ops),
          mTensors(tensors),
          mGraphOutputs(graphOutputs),
          mFuseQkvProj(fuseQkvProj),
          mFuseGateUpProj(fuseGateUpProj),
          mFuseLnProj(fuseLnProj) {}

    bool run() {
        auto optimizedOps = cloneOps(mOps);
        auto optimizedTensors = mTensors;
        TransformerC4Graph optimizedGraph(optimizedOps, optimizedTensors, mGraphOutputs, mFuseQkvProj, mFuseGateUpProj,
                                          mFuseLnProj);
        if (optimizedGraph.runFusePipeline() && optimizedGraph.validateOptimizedGraph()) {
            mOps.swap(optimizedOps);
            mTensors.swap(optimizedTensors);
            return true;
        }
        if (!hasRoPE()) {
            return false;
        }

        auto fallbackOps = cloneOps(mOps);
        auto fallbackTensors = mTensors;
        TransformerC4Graph fallbackGraph(fallbackOps, fallbackTensors, mGraphOutputs, mFuseQkvProj, mFuseGateUpProj,
                                         mFuseLnProj);
        fallbackGraph.ensureRoPEInputsC4();
        if (!fallbackGraph.validateOptimizedGraph()) {
            MNN_ERROR("FuseTransformerC4: unable to build a valid C4 RoPE fallback graph.\n");
            return false;
        }
        MNN_PRINT("FuseTransformerC4: use the C4 RoPE fallback graph.\n");
        mOps.swap(fallbackOps);
        mTensors.swap(fallbackTensors);
        return true;
    }

private:
    bool runFusePipeline() {
        bool changed = false;
        changed |= fuseProjGroups();
        changed |= fuseAttentionOutputC4();
        changed |= fuseMulSilu();
        changed |= fuseMlpOutputC4();
        changed |= fuseFusedGateUpOutputC4();
        changed |= fuseRoPEInputC4();
        changed |= fuseAttentionValueC4();
        changed |= ensureRoPEInputsC4();
        changed |= fuseHiddenStateC4Regions();
        changed |= fuseBinaryLayerNormC4();
        changed |= foldBinaryLnIntoFusedProj();
        return changed;
    }

    std::vector<std::unique_ptr<OpT>>& mOps;
    std::vector<std::string>& mTensors;
    const std::set<int> mGraphOutputs;
    bool mFuseQkvProj;
    bool mFuseGateUpProj;
    bool mFuseLnProj;
    std::unordered_map<int, int> mProducer;
    std::unordered_map<int, std::vector<int>> mConsumers;

    bool hasRoPE() const {
        for (const auto& op : mOps) {
            if (op != nullptr && op->type == OpType_RoPE) {
                return true;
            }
        }
        return false;
    }

    void rebuildMaps() {
        mProducer.clear();
        mConsumers.clear();
        for (int i = 0; i < (int)mOps.size(); ++i) {
            auto op = mOps[i].get();
            if (op == nullptr) {
                continue;
            }
            for (auto output : op->outputIndexes) {
                mProducer[output] = i;
            }
            for (auto input : op->inputIndexes) {
                mConsumers[input].push_back(i);
            }
        }
    }

    int producerOf(int tensor) const {
        auto iter = mProducer.find(tensor);
        if (iter == mProducer.end()) {
            return -1;
        }
        return iter->second;
    }

    bool replaceInput(int opIdx, int oldTensor, int newTensor) {
        if (opIdx < 0 || opIdx >= (int)mOps.size()) {
            return false;
        }
        bool changed = false;
        auto& inputs = mOps[opIdx]->inputIndexes;
        for (int i = 0; i < (int)inputs.size(); ++i) {
            if (inputs[i] == oldTensor) {
                inputs[i] = newTensor;
                changed = true;
            }
        }
        return changed;
    }

    int buildTensor(const std::string& name) {
        for (int i = 0; i < (int)mTensors.size(); ++i) {
            if (mTensors[i] == name) {
                return i;
            }
        }
        int index = (int)mTensors.size();
        mTensors.push_back(name);
        return index;
    }

    int buildUniqueTensor(const std::string& prefix) {
        int suffix = (int)mTensors.size();
        while (true) {
            auto name = prefix + "_" + std::to_string(suffix++);
            bool exists = false;
            for (int i = 0; i < (int)mTensors.size(); ++i) {
                if (mTensors[i] == name) {
                    exists = true;
                    break;
                }
            }
            if (exists) {
                continue;
            }
            int index = (int)mTensors.size();
            mTensors.push_back(name);
            return index;
        }
    }

    void removeOps(const std::set<int>& removeIndexes) {
        if (removeIndexes.empty()) {
            return;
        }
        std::vector<std::unique_ptr<OpT>> newOps;
        newOps.reserve(mOps.size() - removeIndexes.size());
        for (int i = 0; i < (int)mOps.size(); ++i) {
            if (removeIndexes.find(i) == removeIndexes.end()) {
                newOps.emplace_back(std::move(mOps[i]));
            }
        }
        mOps.swap(newOps);
    }

    static bool isReshape(OpT* op) {
        return op != nullptr && op->type == OpType_Reshape && op->main.type == OpParameter_Reshape &&
               op->main.AsReshape() != nullptr;
    }

    static bool isConvert(OpT* op, MNN_DATA_FORMAT source, MNN_DATA_FORMAT dest) {
        if (op == nullptr || op->type != OpType_ConvertTensor || op->main.type != OpParameter_TensorConvertInfo ||
            op->main.AsTensorConvertInfo() == nullptr) {
            return false;
        }
        auto convert = op->main.AsTensorConvertInfo();
        return convert->source == source && convert->dest == dest;
    }

    static bool isConvolution(OpT* op) {
        return op != nullptr && op->type == OpType_Convolution && op->main.type == OpParameter_Convolution2D &&
               op->main.AsConvolution2D() != nullptr;
    }

    static bool isFusedProj(OpT* op) {
        return op != nullptr && op->type == OpType_FusedLinear && op->main.type == OpParameter_FusedLinearParam &&
               op->main.AsFusedLinearParam() != nullptr;
    }

    static int fusedProjOutputChannel(OpT* op, int tensor) {
        if (!isFusedProj(op)) {
            return 0;
        }
        auto param = op->main.AsFusedLinearParam();
        for (int i = 0; i < (int)op->outputIndexes.size(); ++i) {
            if (op->outputIndexes[i] != tensor) {
                continue;
            }
            if (param->act_silu_mul) {
                if (param->convs.empty() || param->convs[0] == nullptr || param->convs[0]->common == nullptr) {
                    return 0;
                }
                return param->convs[0]->common->outputCount;
            }
            if (i < (int)param->convs.size() && param->convs[i] != nullptr && param->convs[i]->common != nullptr) {
                return param->convs[i]->common->outputCount;
            }
            return 0;
        }
        return 0;
    }

    static bool isLayerNorm(OpT* op) {
        return op != nullptr && op->type == OpType_LayerNorm && op->main.type == OpParameter_LayerNorm &&
               op->main.AsLayerNorm() != nullptr;
    }

    static bool isBinaryOp(OpT* op, BinaryOpOperation opType) {
        return op != nullptr && op->type == OpType_BinaryOp && op->main.type == OpParameter_BinaryOp &&
               op->main.AsBinaryOp() != nullptr && op->main.AsBinaryOp()->opType == opType;
    }

    static int convolutionOutputCount(OpT* op) {
        if (!isConvolution(op) || op->main.AsConvolution2D()->common == nullptr) {
            return 0;
        }
        return op->main.AsConvolution2D()->common->outputCount;
    }

    static bool dimsEqual(const std::vector<int>& dims, const std::vector<int>& expected) { return dims == expected; }

    int singleConsumer(int tensor) const {
        auto iter = mConsumers.find(tensor);
        if (iter == mConsumers.end() || iter->second.size() != 1) {
            return -1;
        }
        return iter->second[0];
    }

    std::vector<int> constInt32s(int tensorIdx) const {
        std::vector<int> values;
        int opIdx = producerOf(tensorIdx);
        if (opIdx < 0) {
            return values;
        }
        auto op = mOps[opIdx].get();
        if (op == nullptr || op->type != OpType_Const || op->main.type != OpParameter_Blob ||
            op->main.AsBlob() == nullptr) {
            return values;
        }
        auto blob = op->main.AsBlob();
        if (blob->int32s.empty()) {
            return values;
        }
        values.reserve(blob->int32s.size());
        for (auto value : blob->int32s) {
            values.push_back(value);
        }
        return values;
    }

    bool constScalarFloat(int tensorIdx, float* value) const {
        int opIdx = producerOf(tensorIdx);
        if (opIdx < 0) {
            return false;
        }
        auto op = mOps[opIdx].get();
        if (op == nullptr || op->type != OpType_Const || op->main.type != OpParameter_Blob ||
            op->main.AsBlob() == nullptr) {
            return false;
        }
        auto blob = op->main.AsBlob();
        if (blobElementCount(blob) != 1) {
            return false;
        }
        if (!blob->float32s.empty()) {
            *value = blob->float32s[0];
            return true;
        }
        if (!blob->int32s.empty()) {
            *value = (float)blob->int32s[0];
            return true;
        }
        return false;
    }

    int findConstIntTensor(int value) const {
        for (auto& opPtr : mOps) {
            auto op = opPtr.get();
            if (op == nullptr || op->outputIndexes.size() != 1) {
                continue;
            }
            auto values = constInt32s(op->outputIndexes[0]);
            if (values.size() == 1 && values[0] == value) {
                return op->outputIndexes[0];
            }
        }
        return -1;
    }

    RoPEParamT* ropeParam(OpT* op) const {
        if (op == nullptr || op->type != OpType_RoPE || op->main.type != OpParameter_RoPEParam) {
            return nullptr;
        }
        return op->main.AsRoPEParam();
    }

    RoPEParamT* attentionRoPEParam(OpT* attention) const {
        if (attention == nullptr || attention->inputIndexes.size() < 2) {
            return nullptr;
        }
        int ropeIdx = ropeBehindNorm(attention->inputIndexes[0]);
        if (ropeIdx < 0 || ropeIdx != ropeBehindNorm(attention->inputIndexes[1])) {
            return nullptr;
        }
        return ropeParam(mOps[ropeIdx].get());
    }

    int ropeBehindNorm(int tensor) const {
        int p = producerOf(tensor);
        if (p < 0) {
            return -1;
        }
        auto op = mOps[p].get();
        if (op->type == OpType_RoPE) {
            return p;
        }
        if (isLayerNorm(op) && op->inputIndexes.size() == 1) {
            auto ln = op->main.AsLayerNorm();
            if (ln->useRMSNorm && ln->gamma.empty()) {
                int rp = producerOf(op->inputIndexes[0]);
                if (rp >= 0 && mOps[rp]->type == OpType_RoPE) {
                    return rp;
                }
            }
        }
        return -1;
    }

    std::unique_ptr<OpT> makeReshape(const std::string& name, int input, int output, const std::vector<int>& dims) {
        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_Reshape;
        op->name = name;
        op->inputIndexes = {input};
        op->outputIndexes = {output};
        op->main.type = OpParameter_Reshape;
        op->main.value = new ReshapeT;
        op->main.AsReshape()->dims = dims;
        op->main.AsReshape()->dimType = MNN_DATA_FORMAT_NCHW;
        op->defaultDimentionFormat = MNN_DATA_FORMAT_NCHW;
        return op;
    }

    std::unique_ptr<OpT> makeConvert(const std::string& name, int input, int output, MNN_DATA_FORMAT source,
                                     MNN_DATA_FORMAT dest) {
        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_ConvertTensor;
        op->name = name;
        op->inputIndexes = {input};
        op->outputIndexes = {output};
        op->main.type = OpParameter_TensorConvertInfo;
        op->main.value = new TensorConvertInfoT;
        op->main.AsTensorConvertInfo()->source = source;
        op->main.AsTensorConvertInfo()->dest = dest;
        op->defaultDimentionFormat = MNN_DATA_FORMAT_NCHW;
        return op;
    }

    bool fuseAttentionOutputC4() {
        rebuildMaps();
        std::set<int> removeIndexes;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (!supportsAttentionC4(op) || op->main.AsAttentionParam()->output_c4 ||
                op->outputIndexes.size() != 1) {
                continue;
            }
            int attentionOut = op->outputIndexes[0];
            auto reshapeUsers = mConsumers[attentionOut];
            if (reshapeUsers.size() == 1) {
                int reshapeIdx = reshapeUsers[0];
                auto reshape = mOps[reshapeIdx].get();
                if (isReshape(reshape) && reshape->outputIndexes.size() == 1) {
                    auto dims = reshape->main.AsReshape()->dims;
                    auto convertUsers = mConsumers[reshape->outputIndexes[0]];
                    if (dims.size() == 4 && dims[2] == 1 && dims[3] == 1 && convertUsers.size() == 1) {
                        int convertIdx = convertUsers[0];
                        auto convert = mOps[convertIdx].get();
                        if (isConvert(convert, MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4) &&
                            convert->outputIndexes.size() == 1) {
                            auto convUsers = mConsumers[convert->outputIndexes[0]];
                            if (convUsers.size() == 1 && isConvolution(mOps[convUsers[0]].get())) {
                                op->main.AsAttentionParam()->output_c4 = true;
                                op->outputIndexes = convert->outputIndexes;
                                removeIndexes.insert(reshapeIdx);
                                removeIndexes.insert(convertIdx);
                                continue;
                            }
                        }
                    }
                }
            }

            int mulIdx = singleConsumer(attentionOut);
            if (mulIdx < 0 || !isBinaryOp(mOps[mulIdx].get(), BinaryOpOperation_MUL)) {
                continue;
            }
            auto mul = mOps[mulIdx].get();
            if (mul->inputIndexes.size() != 2 || mul->outputIndexes.size() != 1) {
                continue;
            }
            int gateTensor = mul->inputIndexes[0] == attentionOut ? mul->inputIndexes[1] : mul->inputIndexes[0];
            auto ropeConfig = attentionRoPEParam(op);
            int outputChannels = ropeConfig == nullptr ? 0 : ropeConfig->num_head * ropeConfig->head_dim;
            if (outputChannels <= 0 || outputChannels % 4 != 0) {
                continue;
            }
            auto gateExpression = matchProjectionExpression(gateTensor, mulIdx, outputChannels);
            PreConvertMatch outputPre;
            int outputConvIdx = -1;
            if (!gateExpression.valid ||
                !findOutputProjection(mul->outputIndexes[0], outputChannels, &outputPre, &outputConvIdx)) {
                continue;
            }

            for (int opIdx = 0; opIdx < (int)mOps.size(); ++opIdx) {
                replaceInput(opIdx, gateExpression.projection.reshapeOut, gateExpression.projection.convOut);
            }
            for (int opIdx : gateExpression.c4Ops) {
                mOps[opIdx]->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
            }
            for (auto& constant : gateExpression.c4Constants) {
                auto constOp = mOps[constant.first].get();
                if (constOp == nullptr || constOp->main.type != OpParameter_Blob || constOp->main.AsBlob() == nullptr) {
                    continue;
                }
                auto blob = constOp->main.AsBlob();
                blob->dims = {1, constant.second, 1, 1};
                blob->dataFormat = MNN_DATA_FORMAT_NC4HW4;
                constOp->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
            }
            replaceInput(outputConvIdx, outputPre.convertOut, mul->outputIndexes[0]);
            op->main.AsAttentionParam()->output_c4 = true;
            op->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
            mul->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
            removeIndexes.insert(gateExpression.projection.convertIdx);
            removeIndexes.insert(gateExpression.projection.reshapeIdx);
            removeIndexes.insert(outputPre.reshapeIdx);
            removeIndexes.insert(outputPre.convertIdx);
        }
        bool changed = !removeIndexes.empty();
        removeOps(removeIndexes);
        return changed;
    }

    bool fuseMulSilu() {
        rebuildMaps();
        std::set<int> siluIndexes;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (op->type != OpType_BinaryOp || op->main.type != OpParameter_BinaryOp ||
                op->main.AsBinaryOp()->opType != BinaryOpOperation_MUL || op->inputIndexes.size() != 2) {
                continue;
            }
            int siluPos = -1;
            OpT* siluOp = nullptr;
            for (int i = 0; i < 2; ++i) {
                int producerIdx = producerOf(op->inputIndexes[i]);
                if (producerIdx < 0) {
                    continue;
                }
                auto candidate = mOps[producerIdx].get();
                if (candidate->type == OpType_UnaryOp && candidate->main.type == OpParameter_UnaryOp &&
                    candidate->main.AsUnaryOp() != nullptr &&
                    candidate->main.AsUnaryOp()->opType == UnaryOpOperation_SILU &&
                    candidate->inputIndexes.size() == 1 && candidate->outputIndexes.size() == 1) {
                    siluPos = i;
                    siluOp = candidate;
                    break;
                }
            }
            if (siluOp == nullptr || siluOp->inputIndexes.empty() || siluOp->outputIndexes.empty()) {
                continue;
            }
            int gateInput = siluOp->inputIndexes[0];
            int upInput = op->inputIndexes[1 - siluPos];
            int gateProducerIdx = producerOf(gateInput);
            int upProducerIdx = producerOf(upInput);
            if (gateProducerIdx < 0 || upProducerIdx < 0) {
                continue;
            }
            auto gateProducer = mOps[gateProducerIdx].get();
            auto upProducer = mOps[upProducerIdx].get();
            if (!isReshape(gateProducer) || !isReshape(upProducer) ||
                gateProducer->main.AsReshape()->dims != upProducer->main.AsReshape()->dims) {
                continue;
            }
            op->inputIndexes = {upInput, gateInput};
            op->main.AsBinaryOp()->opType = BinaryOpOperation_MUL_SILU;
            int siluIdx = producerOf(siluOp->outputIndexes[0]);
            if (siluIdx >= 0) {
                siluIndexes.insert(siluIdx);
            }
        }
        if (siluIndexes.empty()) {
            return false;
        }
        rebuildMaps();
        std::set<int> removeIndexes;
        for (int siluIdx : siluIndexes) {
            int output = mOps[siluIdx]->outputIndexes[0];
            if (mConsumers.find(output) == mConsumers.end() && mGraphOutputs.find(output) == mGraphOutputs.end()) {
                removeIndexes.insert(siluIdx);
            }
        }
        removeOps(removeIndexes);
        return true;
    }

    // ---- Convert-time FusedLinear construction -------------------------------
    //
    // The exporter emits every projection as an individually quantized 1x1
    // Convolution wrapped in its own pre Reshape/Convert and post
    // Convert/Reshape. These passes run first in the pipeline and rebuild the
    // shared-input projection groups as one FusedLinear op — the same graph the
    // exporter's FusedLinear custom op used to produce — by moving each member's
    // Convolution2D descriptor (external offsets, bias, quant parameters)
    // verbatim into FusedLinearParam.convs.

    struct ProjMember {
        bool valid;
        int convIdx;
        PreConvertMatch pre;
        ProjMember() : valid(false), convIdx(-1) {}
    };

    // A fusable member: a plain rebuilt 1x1 Convolution behind a pre
    // Reshape/Convert pair. Anything already fused or structurally different
    // (expert projections reshape to 2-D, grouped convs, multi-output ops)
    // fails here and keeps the group unfused.
    ProjMember matchProjMember(int convIdx) const {
        ProjMember member;
        if (convIdx < 0 || convIdx >= (int)mOps.size()) {
            return member;
        }
        auto conv = mOps[convIdx].get();
        if (!isConvolution(conv) || conv->inputIndexes.size() != 1 || conv->outputIndexes.size() != 1) {
            return member;
        }
        auto common = conv->main.AsConvolution2D()->common.get();
        if (common == nullptr || common->group > 1 || common->kernelX != 1 || common->kernelY != 1 ||
            common->strideX != 1 || common->strideY != 1 || common->padX != 0 || common->padY != 0 ||
            common->relu || common->relu6) {
            return member;
        }
        member.pre = matchPreConvertFromConv(convIdx);
        if (!member.pre.valid) {
            return member;
        }
        member.valid = true;
        member.convIdx = convIdx;
        return member;
    }

    // Like matchLinearPost, but tolerates the view Reshapes the traced model
    // inserts between a projection and its consumer (e.g. the per-head views in
    // front of RoPE); those may carry their target shape as a second input.
    PostConvertMatch matchLinearPostThroughViews(int tensor) const {
        int current = tensor;
        for (int depth = 0; depth < 8; ++depth) {
            auto post = matchLinearPost(current);
            if (post.valid) {
                return post;
            }
            int producerIdx = producerOf(current);
            if (producerIdx < 0) {
                break;
            }
            auto producer = mOps[producerIdx].get();
            if (!isReshape(producer) || producer->inputIndexes.empty() || producer->outputIndexes.size() != 1) {
                break;
            }
            current = producer->inputIndexes[0];
        }
        return PostConvertMatch();
    }

    // Same as matchLinearPostThroughViews, plus the case where the post chain is
    // already gone: FuseDecomposedRoPE rewires RoPE onto the projection's C4
    // output and leaves the Convert/Reshape pair dead. The projection is then the
    // direct producer of the tensor RoPE reads.
    PostConvertMatch matchProjectionOutput(int tensor) const {
        auto post = matchLinearPostThroughViews(tensor);
        if (post.valid) {
            return post;
        }
        int convIdx = producerOf(tensor);
        if (convIdx < 0) {
            return PostConvertMatch();
        }
        auto conv = mOps[convIdx].get();
        if (!isConvolution(conv) || conv->outputIndexes.size() != 1 || conv->outputIndexes[0] != tensor) {
            return PostConvertMatch();
        }
        int channel = convolutionOutputCount(conv);
        if (channel <= 0) {
            return PostConvertMatch();
        }
        PostConvertMatch match;
        match.valid = true;
        match.convIdx = convIdx;
        match.convOut = tensor;
        match.reshapeOut = tensor;
        match.channel = channel;
        return match;
    }

    // Morph the group into one FusedLinear on the earliest member, so the op
    // stays after its own pre chain and before every member's post chain.
    // outputs[i] must carry the value convs[i] produces. Validates everything
    // before mutating; returns the morphed op index or -1 leaving the graph
    // untouched.
    int buildFusedProj(const std::vector<ProjMember>& members, bool actSiluMul, const std::vector<int>& outputs,
                       std::set<int>& removeIndexes) {
        if (members.size() < 2 || outputs.empty()) {
            return -1;
        }
        for (auto& member : members) {
            if (!member.valid) {
                return -1;
            }
        }
        for (size_t i = 0; i < members.size(); ++i) {
            for (size_t j = i + 1; j < members.size(); ++j) {
                if (members[i].convIdx == members[j].convIdx) {
                    return -1;
                }
            }
            if (members[i].pre.inputTensor != members[0].pre.inputTensor ||
                members[i].pre.hiddenSize != members[0].pre.hiddenSize ||
                mOps[members[i].convIdx]->externalPath != mOps[members[0].convIdx]->externalPath) {
                return -1;
            }
            // Removed members must not leave graph outputs unproduced.
            if (i > 0 && mGraphOutputs.find(mOps[members[i].convIdx]->outputIndexes[0]) != mGraphOutputs.end() &&
                std::find(outputs.begin(), outputs.end(), mOps[members[i].convIdx]->outputIndexes[0]) ==
                    outputs.end()) {
                return -1;
            }
        }
        size_t morphPos = 0;
        for (size_t i = 1; i < members.size(); ++i) {
            if (members[i].convIdx < members[morphPos].convIdx) {
                morphPos = i;
            }
        }
        std::unique_ptr<FusedLinearParamT> fused(new FusedLinearParamT);
        fused->act_silu_mul = actSiluMul;
        fused->ln_fold = mFuseLnProj;
        for (auto& member : members) {
            auto conv = mOps[member.convIdx].get();
            fused->convs.emplace_back(conv->main.AsConvolution2D());
            conv->main.value = nullptr;
            conv->main.type = OpParameter_NONE;
        }
        auto morph = mOps[members[morphPos].convIdx].get();
        morph->type = OpType_FusedLinear;
        morph->main.type = OpParameter_FusedLinearParam;
        morph->main.value = fused.release();
        morph->inputIndexes = {members[morphPos].pre.convertOut};
        morph->outputIndexes = outputs;
        // The member convs are deleted below, so record their names in convs
        // order inside the op name. Downstream tooling (e.g. the split-LoRA
        // exporter) uses this to map outputs[i] back to its projection.
        std::string fusedName;
        for (auto& member : members) {
            if (!fusedName.empty()) {
                fusedName += "+";
            }
            fusedName += mOps[member.convIdx]->name;
        }
        morph->name = std::move(fusedName);
        for (size_t i = 0; i < members.size(); ++i) {
            if (i == morphPos) {
                continue;
            }
            removeIndexes.insert(members[i].convIdx);
            // A pre chain shared with other consumers stays; a private one goes
            // with its conv.
            const auto& pre = members[i].pre;
            if (pre.convertIdx != members[morphPos].pre.convertIdx &&
                sameConsumers(mConsumers, pre.convertOut, members[i].convIdx) &&
                !mGraphOutputs.count(pre.convertOut) &&
                !mGraphOutputs.count(mOps[pre.reshapeIdx]->outputIndexes[0])) {
                removeIndexes.insert(pre.convertIdx);
                removeIndexes.insert(pre.reshapeIdx);
            }
        }
        return members[morphPos].convIdx;
    }

    bool fuseProjGroups() {
        bool changed = false;
        if (mFuseQkvProj) {
            changed |= fuseAttentionProjGroups();
        }
        // The LinearAttention runtime op only runs correctly when its
        // qkv/z/b/a projections are C4-fused; unlike regular Attention it cannot
        // consume raw (unfused) projection outputs, so this fusion is mandatory
        // and must not be gated by the optional mFuseQkvProj flag.
        changed |= fuseLinearAttentionProjGroups();
        if (mFuseGateUpProj) {
            changed |= fuseGateUpProjGroups();
        }
        return changed;
    }

    // Attention q/k/v(+output gate) projections: q/k feed the RoPE inputs, v
    // feeds the attention, the optional gate feeds the MUL on the attention
    // output. Joining the gate keeps the input norm single-consumer so the LN
    // fold downstream still applies.
    bool fuseAttentionProjGroups() {
        rebuildMaps();
        std::set<int> removeIndexes;
        bool changed = false;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto attention = mOps[idx].get();
            auto param = attention && attention->type == OpType_Attention ? attention->main.AsAttentionParam() : nullptr;
            if (!param || attention->inputIndexes.size() < 3 || attention->outputIndexes.size() != 1) {
                continue;
            }
            int ropeIdx = ropeBehindNorm(attention->inputIndexes[0]);
            if (ropeIdx < 0 || ropeIdx != ropeBehindNorm(attention->inputIndexes[1])) {
                continue;
            }
            auto rope = mOps[ropeIdx].get();
            if (rope == nullptr || rope->type != OpType_RoPE || rope->inputIndexes.size() < 2) {
                continue;
            }
            auto qPost = matchProjectionOutput(rope->inputIndexes[0]);
            auto kPost = matchProjectionOutput(rope->inputIndexes[1]);
            auto vPost = matchLinearPostThroughViews(attention->inputIndexes[2]);
            if (!qPost.valid || !kPost.valid || !vPost.valid) {
                continue;
            }
            std::vector<ProjMember> members = {matchProjMember(qPost.convIdx), matchProjMember(kPost.convIdx),
                                               matchProjMember(vPost.convIdx)};
            if (!members[0].valid || !members[1].valid || !members[2].valid) {
                continue;
            }
            // The raw index key is the second output of the split index Q/K projection.
            if (param->has_token_indices && attention->inputIndexes.size() > 4) {
                int indexerIdx = producerOf(attention->inputIndexes[4]);
                auto indexer = indexerIdx >= 0 ? mOps[indexerIdx].get() : nullptr;
                if (indexer && indexer->type == OpType_SparseAttentionIndexer && indexer->inputIndexes.size() > 1) {
                    int splitIdx = producerOf(indexer->inputIndexes[1]);
                    auto split = splitIdx >= 0 ? mOps[splitIdx].get() : nullptr;
                    if (split && split->type == OpType_Slice && !split->inputIndexes.empty() &&
                        split->outputIndexes.size() == 2 && split->outputIndexes[1] == indexer->inputIndexes[1]) {
                        auto post = matchProjectionOutput(split->inputIndexes[0]);
                        auto member = matchProjMember(post.convIdx);
                        if (member.valid && member.pre.inputTensor == members[0].pre.inputTensor) {
                            members.push_back(member);
                        }
                    }
                }
            }
            int mulIdx = singleConsumer(attention->outputIndexes[0]);
            if (mulIdx >= 0 && isBinaryOp(mOps[mulIdx].get(), BinaryOpOperation_MUL) &&
                mOps[mulIdx]->inputIndexes.size() == 2 && mOps[mulIdx]->outputIndexes.size() == 1) {
                int gateTensor = mOps[mulIdx]->inputIndexes[0] == attention->outputIndexes[0]
                                     ? mOps[mulIdx]->inputIndexes[1]
                                     : mOps[mulIdx]->inputIndexes[0];
                auto gateExpression = matchProjectionExpression(gateTensor, mulIdx, qPost.channel);
                if (gateExpression.valid) {
                    auto gateMember = matchProjMember(gateExpression.projection.convIdx);
                    if (gateMember.valid && gateMember.pre.inputTensor == members[0].pre.inputTensor) {
                        members.push_back(gateMember);
                    }
                }
            }
            std::vector<int> outputs;
            for (auto& member : members) {
                outputs.push_back(mOps[member.convIdx]->outputIndexes[0]);
            }
            if (buildFusedProj(members, false, outputs, removeIndexes) >= 0) {
                changed = true;
            }
        }
        removeOps(removeIndexes);
        return changed;
    }

    // Linear-attention qkv/z/b/a projections. z sits behind the spelled-out
    // gated-norm segment (Reshape/Cast*/RMSNorm/MUL); a and b feed the gate and
    // beta expressions on the LinearAttention inputs.
    bool fuseLinearAttentionProjGroups() {
        rebuildMaps();
        std::set<int> removeIndexes;
        bool changed = false;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto attention = mOps[idx].get();
            if (attention == nullptr || attention->type != OpType_LinearAttention ||
                attention->main.type != OpParameter_LinearAttentionParam ||
                attention->main.AsLinearAttentionParam() == nullptr || attention->inputIndexes.size() != 4 ||
                attention->outputIndexes.size() != 1) {
                continue;
            }
            auto param = attention->main.AsLinearAttentionParam();
            if (param->attn_type != "gated_delta_rule" || param->num_v_heads <= 0 || param->head_v_dim <= 0) {
                continue;
            }
            int keyDim = param->num_k_heads * param->head_k_dim;
            int valueDim = param->num_v_heads * param->head_v_dim;
            int expectedQKV = 2 * keyDim + valueDim;
            if (expectedQKV <= 0) {
                continue;
            }
            int permuteIdx = producerOf(attention->inputIndexes[0]);
            if (permuteIdx < 0) {
                continue;
            }
            auto permute = mOps[permuteIdx].get();
            if (permute == nullptr || permute->type != OpType_Permute || permute->main.type != OpParameter_Permute ||
                permute->main.AsPermute() == nullptr || permute->inputIndexes.size() != 1 ||
                !dimsEqual(permute->main.AsPermute()->dims, std::vector<int>{0, 2, 1})) {
                continue;
            }
            auto qkvPost = matchLinearPost(permute->inputIndexes[0]);
            if (!qkvPost.valid || qkvPost.channel != expectedQKV) {
                continue;
            }
            auto aExpression = matchProjectionExpression(attention->inputIndexes[1], idx, param->num_v_heads);
            auto bExpression = matchProjectionExpression(attention->inputIndexes[2], idx, param->num_v_heads);
            if (!aExpression.valid || !bExpression.valid) {
                continue;
            }
            int headReshapeIdx = singleConsumer(attention->outputIndexes[0]);
            if (headReshapeIdx < 0 || !isReshape(mOps[headReshapeIdx].get()) ||
                mOps[headReshapeIdx]->outputIndexes.size() != 1) {
                continue;
            }
            int currentTensor = mOps[headReshapeIdx]->outputIndexes[0];
            int currentUser = singleConsumer(currentTensor);
            while (currentUser >= 0 && mOps[currentUser]->type == OpType_Cast &&
                   mOps[currentUser]->inputIndexes.size() == 1 && mOps[currentUser]->outputIndexes.size() == 1) {
                currentTensor = mOps[currentUser]->outputIndexes[0];
                currentUser = singleConsumer(currentTensor);
            }
            ProjectionExpressionMatch zExpression;
            if (currentUser >= 0 && isLayerNorm(mOps[currentUser].get()) &&
                mOps[currentUser]->inputIndexes.size() == 1 && mOps[currentUser]->outputIndexes.size() == 1) {
                int normOutput = mOps[currentUser]->outputIndexes[0];
                int normBinaryIdx = singleConsumer(normOutput);
                if (normBinaryIdx >= 0 && isBinaryOp(mOps[normBinaryIdx].get(), BinaryOpOperation_MUL) &&
                    mOps[normBinaryIdx]->inputIndexes.size() == 2) {
                    int zTensor = mOps[normBinaryIdx]->inputIndexes[0] == normOutput
                                      ? mOps[normBinaryIdx]->inputIndexes[1]
                                      : mOps[normBinaryIdx]->inputIndexes[0];
                    zExpression = matchProjectionExpression(zTensor, normBinaryIdx, valueDim);
                }
            }
            if (!zExpression.valid) {
                continue;
            }
            std::vector<ProjMember> members = {
                matchProjMember(qkvPost.convIdx), matchProjMember(zExpression.projection.convIdx),
                matchProjMember(bExpression.projection.convIdx), matchProjMember(aExpression.projection.convIdx)};
            bool membersValid = true;
            std::vector<int> outputs;
            for (auto& member : members) {
                if (!member.valid) {
                    membersValid = false;
                    break;
                }
                outputs.push_back(mOps[member.convIdx]->outputIndexes[0]);
            }
            if (!membersValid) {
                continue;
            }
            if (buildFusedProj(members, false, outputs, removeIndexes) >= 0) {
                changed = true;
            }
        }
        removeOps(removeIndexes);
        return changed;
    }

    // Dense SwiGLU gate/up: two equal-width projections off one input where one
    // side runs through SILU into a MUL. The pair becomes an act_silu_mul
    // FusedLinear whose single output takes over the gate-side post chain; the
    // up-side post chain, the SILU and the MUL disappear.
    bool fuseGateUpProjGroups() {
        rebuildMaps();
        std::set<int> removeIndexes;
        bool changed = false;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (op == nullptr || op->type != OpType_BinaryOp || op->main.type != OpParameter_BinaryOp ||
                op->main.AsBinaryOp() == nullptr || op->main.AsBinaryOp()->opType != BinaryOpOperation_MUL ||
                op->inputIndexes.size() != 2 || op->outputIndexes.size() != 1) {
                continue;
            }
            int siluIdx = -1;
            int siluPos = -1;
            for (int i = 0; i < 2; ++i) {
                int producerIdx = producerOf(op->inputIndexes[i]);
                if (producerIdx < 0 || !sameConsumers(mConsumers, op->inputIndexes[i], idx)) {
                    continue;
                }
                auto candidate = mOps[producerIdx].get();
                if (candidate->type == OpType_UnaryOp && candidate->main.type == OpParameter_UnaryOp &&
                    candidate->main.AsUnaryOp() != nullptr &&
                    candidate->main.AsUnaryOp()->opType == UnaryOpOperation_SILU &&
                    candidate->inputIndexes.size() == 1 && candidate->outputIndexes.size() == 1) {
                    siluIdx = producerIdx;
                    siluPos = i;
                    break;
                }
            }
            if (siluIdx < 0) {
                continue;
            }
            auto gatePost = matchLinearPost(mOps[siluIdx]->inputIndexes[0]);
            auto upPost = matchLinearPost(op->inputIndexes[1 - siluPos]);
            if (!gatePost.valid || !upPost.valid || gatePost.channel != upPost.channel ||
                gatePost.convIdx == upPost.convIdx) {
                continue;
            }
            auto gateMember = matchProjMember(gatePost.convIdx);
            auto upMember = matchProjMember(upPost.convIdx);
            if (!gateMember.valid || !upMember.valid) {
                continue;
            }
            // The whole gate/up glue must be private to this SwiGLU: the gate
            // tensors change value and the up tensors disappear.
            if (!sameConsumers(mConsumers, gatePost.reshapeOut, siluIdx) ||
                !sameConsumers(mConsumers, upPost.reshapeOut, idx) ||
                !sameConsumers(mConsumers, gatePost.convOut, gatePost.convertIdx) ||
                !sameConsumers(mConsumers, upPost.convOut, upPost.convertIdx) ||
                !sameConsumers(mConsumers, mOps[gatePost.convertIdx]->outputIndexes[0], gatePost.reshapeIdx) ||
                !sameConsumers(mConsumers, mOps[upPost.convertIdx]->outputIndexes[0], upPost.reshapeIdx)) {
                continue;
            }
            bool touchesGraphOutput = false;
            for (int tensor : {gatePost.convOut, mOps[gatePost.convertIdx]->outputIndexes[0], gatePost.reshapeOut,
                               mOps[siluIdx]->outputIndexes[0], upPost.convOut,
                               mOps[upPost.convertIdx]->outputIndexes[0], upPost.reshapeOut, op->outputIndexes[0]}) {
                if (mGraphOutputs.find(tensor) != mGraphOutputs.end()) {
                    touchesGraphOutput = true;
                    break;
                }
            }
            if (touchesGraphOutput) {
                continue;
            }
            if (buildFusedProj({gateMember, upMember}, true, {gatePost.convOut}, removeIndexes) < 0) {
                continue;
            }
            removeIndexes.insert(upPost.convertIdx);
            removeIndexes.insert(upPost.reshapeIdx);
            removeIndexes.insert(siluIdx);
            removeIndexes.insert(idx);
            int mulOut = op->outputIndexes[0];
            for (int opIdx = 0; opIdx < (int)mOps.size(); ++opIdx) {
                replaceInput(opIdx, mulOut, gatePost.reshapeOut);
            }
            changed = true;
        }
        removeOps(removeIndexes);
        return changed;
    }

    PostConvertMatch matchLinearPost(int tensorIdx) const {
        PostConvertMatch match;
        int reshapeIdx = producerOf(tensorIdx);
        if (reshapeIdx < 0) {
            return match;
        }
        auto reshape = mOps[reshapeIdx].get();
        if (!isReshape(reshape) || reshape->inputIndexes.size() != 1 || reshape->main.AsReshape()->dims.size() != 3) {
            return match;
        }
        int convertIdx = producerOf(reshape->inputIndexes[0]);
        if (convertIdx < 0) {
            return match;
        }
        auto convert = mOps[convertIdx].get();
        if (!isConvert(convert, MNN_DATA_FORMAT_NC4HW4, MNN_DATA_FORMAT_NCHW) || convert->inputIndexes.size() != 1) {
            return match;
        }
        int convIdx = producerOf(convert->inputIndexes[0]);
        if (convIdx < 0) {
            return match;
        }
        auto conv = mOps[convIdx].get();
        // A fused projection produces one output per member, so the channel count
        // must be resolved from the specific output slot feeding this Convert.
        int channel =
            isFusedProj(conv) ? fusedProjOutputChannel(conv, convert->inputIndexes[0]) : convolutionOutputCount(conv);
        if (channel <= 0) {
            return match;
        }
        match.valid = true;
        match.convIdx = convIdx;
        match.convertIdx = convertIdx;
        match.reshapeIdx = reshapeIdx;
        match.convOut = convert->inputIndexes[0];
        match.reshapeOut = tensorIdx;
        match.channel = channel;
        return match;
    }

    bool fuseMlpOutputC4() {
        rebuildMaps();
        std::set<int> removeIndexes;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (op->type != OpType_BinaryOp || op->main.type != OpParameter_BinaryOp ||
                op->main.AsBinaryOp()->opType != BinaryOpOperation_MUL_SILU || op->inputIndexes.size() != 2 ||
                op->outputIndexes.size() != 1) {
                continue;
            }
            auto upPost = matchLinearPost(op->inputIndexes[0]);
            auto gatePost = matchLinearPost(op->inputIndexes[1]);
            if (!upPost.valid || !gatePost.valid) {
                continue;
            }
            auto downUsers = mConsumers[op->outputIndexes[0]];
            if (downUsers.size() != 1) {
                continue;
            }
            int downReshapeIdx = downUsers[0];
            auto downReshape = mOps[downReshapeIdx].get();
            if (!isReshape(downReshape) || downReshape->outputIndexes.size() != 1) {
                continue;
            }
            auto downConvertUsers = mConsumers[downReshape->outputIndexes[0]];
            if (downConvertUsers.size() != 1) {
                continue;
            }
            int downConvertIdx = downConvertUsers[0];
            auto downConvert = mOps[downConvertIdx].get();
            if (!isConvert(downConvert, MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4) ||
                downConvert->outputIndexes.size() != 1) {
                continue;
            }
            auto downConvUsers = mConsumers[downConvert->outputIndexes[0]];
            if (downConvUsers.size() != 1 || mOps[downConvUsers[0]]->type != OpType_Convolution) {
                continue;
            }
            op->inputIndexes = {upPost.convOut, gatePost.convOut};
            op->outputIndexes = downConvert->outputIndexes;
            removeIndexes.insert(upPost.convertIdx);
            removeIndexes.insert(upPost.reshapeIdx);
            removeIndexes.insert(gatePost.convertIdx);
            removeIndexes.insert(gatePost.reshapeIdx);
            removeIndexes.insert(downReshapeIdx);
            removeIndexes.insert(downConvertIdx);
        }
        bool changed = !removeIndexes.empty();
        removeOps(removeIndexes);
        return changed;
    }

    bool fuseFusedGateUpOutputC4() {
        rebuildMaps();
        std::set<int> removeIndexes;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (!isFusedProj(op) || !op->main.AsFusedLinearParam()->act_silu_mul || op->outputIndexes.size() != 1) {
                continue;
            }
            int channel = fusedProjOutputChannel(op, op->outputIndexes[0]);
            if (channel <= 0) {
                continue;
            }
            int postConvertIdx = singleConsumer(op->outputIndexes[0]);
            if (postConvertIdx < 0) {
                continue;
            }
            auto postConvert = mOps[postConvertIdx].get();
            if (!isConvert(postConvert, MNN_DATA_FORMAT_NC4HW4, MNN_DATA_FORMAT_NCHW) ||
                postConvert->inputIndexes.size() != 1 || postConvert->outputIndexes.size() != 1) {
                continue;
            }
            int postReshapeIdx = singleConsumer(postConvert->outputIndexes[0]);
            if (postReshapeIdx < 0) {
                continue;
            }
            auto postReshape = mOps[postReshapeIdx].get();
            if (!isReshape(postReshape) || postReshape->outputIndexes.size() != 1 ||
                postReshape->main.AsReshape()->dims.size() != 3 || postReshape->main.AsReshape()->dims[2] != channel) {
                continue;
            }
            int downReshapeIdx = singleConsumer(postReshape->outputIndexes[0]);
            if (downReshapeIdx < 0) {
                continue;
            }
            auto downReshape = mOps[downReshapeIdx].get();
            if (!isReshape(downReshape) || downReshape->outputIndexes.size() != 1 ||
                !dimsEqual(downReshape->main.AsReshape()->dims, std::vector<int>{-1, channel, 1, 1})) {
                continue;
            }
            int downConvertIdx = singleConsumer(downReshape->outputIndexes[0]);
            if (downConvertIdx < 0) {
                continue;
            }
            auto downConvert = mOps[downConvertIdx].get();
            if (!isConvert(downConvert, MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4) ||
                downConvert->outputIndexes.size() != 1) {
                continue;
            }
            int downConvIdx = singleConsumer(downConvert->outputIndexes[0]);
            if (downConvIdx < 0 || !isConvolution(mOps[downConvIdx].get())) {
                continue;
            }
            op->outputIndexes = downConvert->outputIndexes;
            removeIndexes.insert(postConvertIdx);
            removeIndexes.insert(postReshapeIdx);
            removeIndexes.insert(downReshapeIdx);
            removeIndexes.insert(downConvertIdx);
        }
        bool changed = !removeIndexes.empty();
        removeOps(removeIndexes);
        return changed;
    }

    bool fuseBinaryLayerNormC4() {
        rebuildMaps();
        std::set<int> removeIndexes;
        std::set<int> fusedLayerNorms;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (!isBinaryOp(op, BinaryOpOperation_ADD) || op->inputIndexes.size() != 2 ||
                op->outputIndexes.size() != 1 || op->defaultDimentionFormat != MNN_DATA_FORMAT_NC4HW4) {
                continue;
            }
            int layerNormIdx = -1;
            auto users = mConsumers[op->outputIndexes[0]];
            for (int i = 0; i < (int)users.size(); ++i) {
                int userIdx = users[i];
                if (fusedLayerNorms.find(userIdx) != fusedLayerNorms.end()) {
                    continue;
                }
                auto user = mOps[userIdx].get();
                if (!isLayerNorm(user) || user->inputIndexes != op->outputIndexes || user->outputIndexes.size() != 1) {
                    continue;
                }
                if (user->defaultDimentionFormat != MNN_DATA_FORMAT_NC4HW4) {
                    continue;
                }
                layerNormIdx = userIdx;
                break;
            }
            if (layerNormIdx < 0 || layerNormIdx <= idx) {
                continue;
            }
            bool hasEarlierUser = false;
            for (int userIdx : users) {
                if (userIdx != layerNormIdx && userIdx < layerNormIdx) {
                    hasEarlierUser = true;
                    break;
                }
            }
            if (hasEarlierUser) {
                continue;
            }
            auto layerNorm = mOps[layerNormIdx].get();
            int normOutput = layerNorm->outputIndexes[0];
            layerNorm->inputIndexes = op->inputIndexes;
            layerNorm->outputIndexes = {op->outputIndexes[0], normOutput};
            layerNorm->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
            removeIndexes.insert(idx);
            fusedLayerNorms.insert(layerNormIdx);
        }
        bool changed = !removeIndexes.empty();
        removeOps(removeIndexes);
        return changed;
    }

    bool foldBinaryLnIntoFusedProj() {
        rebuildMaps();
        std::set<int> removeIndexes;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto layerNorm = mOps[idx].get();
            if (!isLayerNorm(layerNorm) || layerNorm->inputIndexes.size() != 2 ||
                layerNorm->outputIndexes.size() != 2 || layerNorm->defaultDimentionFormat != MNN_DATA_FORMAT_NC4HW4) {
                continue;
            }
            int sumOutput = layerNorm->outputIndexes[0];
            int normOutput = layerNorm->outputIndexes[1];
            // The normalized stream must drive exactly one fused projection. Extra
            // shape-only readers (Shape/Rank/Size, e.g. leftovers of the exported
            // view chains) are rewired to the residual-sum output: both outputs of
            // a binary LayerNorm have identical extents, so their value is kept.
            int fusedIdx = -1;
            bool unsupported = false;
            std::vector<int> shapeOnlyConsumers;
            auto consumers = mConsumers.find(normOutput);
            if (consumers != mConsumers.end()) {
                for (int userIdx : consumers->second) {
                    auto user = mOps[userIdx].get();
                    if (isFusedProj(user) && user->inputIndexes.size() == 1 && user->inputIndexes[0] == normOutput) {
                        if (fusedIdx >= 0) {
                            unsupported = true;
                            break;
                        }
                        fusedIdx = userIdx;
                        continue;
                    }
                    if (user != nullptr &&
                        (user->type == OpType_Shape || user->type == OpType_Rank || user->type == OpType_Size)) {
                        shapeOnlyConsumers.push_back(userIdx);
                        continue;
                    }
                    unsupported = true;
                    break;
                }
            }
            if (unsupported || fusedIdx < 0) {
                continue;
            }
            auto fused = mOps[fusedIdx].get();
            auto param = fused->main.AsFusedLinearParam();
            if (!param->ln_fold || param->has_ln) {
                continue;
            }
            for (int userIdx : shapeOnlyConsumers) {
                replaceInput(userIdx, normOutput, sumOutput);
            }
            param->has_ln = true;
            param->ln.reset(new LayerNormT(*layerNorm->main.AsLayerNorm()));
            fused->inputIndexes = layerNorm->inputIndexes;
            fused->outputIndexes.push_back(sumOutput);
            fused->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
            removeIndexes.insert(idx);
        }
        bool changed = !removeIndexes.empty();
        removeOps(removeIndexes);
        return changed;
    }

    RopeInputMatch matchRoPEInput(int tensorIdx, int ropeIdx) const {
        RopeInputMatch match;
        std::vector<int> removeChain;
        int current = tensorIdx;
        while (true) {
            int opIdx = producerOf(current);
            if (opIdx < 0) {
                return match;
            }
            auto op = mOps[opIdx].get();
            if (!isReshape(op)) {
                break;
            }
            if (removeChain.empty()) {
                if (!sameConsumers(mConsumers, current, ropeIdx)) {
                    return match;
                }
            } else if (mConsumers.find(current) == mConsumers.end() || mConsumers.at(current).size() != 1) {
                return match;
            }
            if (op->inputIndexes.empty()) {
                return match;
            }
            removeChain.push_back(opIdx);
            current = op->inputIndexes[0];
        }
        if (removeChain.empty()) {
            return match;
        }
        int convertIdx = producerOf(current);
        if (convertIdx < 0) {
            return match;
        }
        auto convert = mOps[convertIdx].get();
        if (!isConvert(convert, MNN_DATA_FORMAT_NC4HW4, MNN_DATA_FORMAT_NCHW) ||
            mConsumers.find(current) == mConsumers.end() || mConsumers.at(current).size() != 1 ||
            convert->inputIndexes.size() != 1 || convert->outputIndexes.size() != 1) {
            return match;
        }
        int convIdx = producerOf(convert->inputIndexes[0]);
        if (convIdx < 0) {
            return match;
        }
        auto conv = mOps[convIdx].get();
        int outputCount = 0;
        int packedInput = -1;
        if (conv->type == OpType_Convolution && conv->outputIndexes.size() == 1 &&
            sameConsumers(mConsumers, conv->outputIndexes[0], convertIdx)) {
            outputCount = convolutionOutputCount(conv);
            packedInput = conv->outputIndexes[0];
        } else if (isFusedProj(conv) && sameConsumers(mConsumers, convert->inputIndexes[0], convertIdx)) {
            outputCount = fusedProjOutputChannel(conv, convert->inputIndexes[0]);
            packedInput = convert->inputIndexes[0];
        }
        if (outputCount <= 0) {
            return match;
        }
        auto postReshape = mOps[removeChain.back()].get();
        auto postDims = postReshape->main.AsReshape()->dims;
        if (postDims.size() != 3 || postDims[0] != 1 || postDims[2] != outputCount) {
            return match;
        }
        match.valid = true;
        match.input = packedInput;
        match.channel = outputCount;
        match.removeIndexes = removeChain;
        match.removeIndexes.push_back(convertIdx);
        return match;
    }

    RopeInputMatch matchAttentionValue(int tensorIdx, int attentionIdx) const {
        RopeInputMatch match;
        std::vector<int> removeChain;
        int current = tensorIdx;
        while (true) {
            int opIdx = producerOf(current);
            if (opIdx < 0) {
                return match;
            }
            auto op = mOps[opIdx].get();
            if (!isReshape(op)) {
                break;
            }
            if (removeChain.empty()) {
                if (!sameConsumers(mConsumers, current, attentionIdx)) {
                    return match;
                }
            } else if (mConsumers.find(current) == mConsumers.end() || mConsumers.at(current).size() != 1) {
                return match;
            }
            if (op->inputIndexes.empty()) {
                return match;
            }
            removeChain.push_back(opIdx);
            current = op->inputIndexes[0];
        }
        if (removeChain.empty()) {
            return match;
        }
        int convertIdx = producerOf(current);
        if (convertIdx < 0) {
            return match;
        }
        auto convert = mOps[convertIdx].get();
        if (!isConvert(convert, MNN_DATA_FORMAT_NC4HW4, MNN_DATA_FORMAT_NCHW) ||
            mConsumers.find(current) == mConsumers.end() || mConsumers.at(current).size() != 1 ||
            convert->inputIndexes.size() != 1 || convert->outputIndexes.size() != 1) {
            return match;
        }
        int convIdx = producerOf(convert->inputIndexes[0]);
        if (convIdx < 0) {
            return match;
        }
        auto conv = mOps[convIdx].get();
        int outputCount = 0;
        int packedInput = -1;
        if (conv->type == OpType_Convolution && conv->outputIndexes.size() == 1 &&
            sameConsumers(mConsumers, conv->outputIndexes[0], convertIdx)) {
            outputCount = convolutionOutputCount(conv);
            packedInput = conv->outputIndexes[0];
        } else if (isFusedProj(conv) && sameConsumers(mConsumers, convert->inputIndexes[0], convertIdx)) {
            outputCount = fusedProjOutputChannel(conv, convert->inputIndexes[0]);
            packedInput = convert->inputIndexes[0];
        }
        if (outputCount <= 0) {
            return match;
        }
        auto postReshape = mOps[removeChain.back()].get();
        auto postDims = postReshape->main.AsReshape()->dims;
        if (postDims.size() != 3 || postDims[0] != 1 || postDims[2] != outputCount) {
            return match;
        }
        match.valid = true;
        match.input = packedInput;
        match.channel = outputCount;
        match.removeIndexes = removeChain;
        match.removeIndexes.push_back(convertIdx);
        return match;
    }

    bool fuseRoPEInputC4() {
        rebuildMaps();
        std::set<int> removeIndexes;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto rope = mOps[idx].get();
            auto ropeConfig = ropeParam(rope);
            if (ropeConfig == nullptr || rope->inputIndexes.size() < 2) {
                continue;
            }
            auto qMatch = matchRoPEInput(rope->inputIndexes[0], idx);
            auto kMatch = matchRoPEInput(rope->inputIndexes[1], idx);
            int headDim = ropeConfig->head_dim > 0 ? ropeConfig->head_dim : ropeConfig->rope_cut_head_dim;
            if (!qMatch.valid || !kMatch.valid || headDim <= 0 || qMatch.channel % headDim != 0 ||
                kMatch.channel % headDim != 0) {
                continue;
            }
            int numHead = qMatch.channel / headDim;
            int kvNumHead = kMatch.channel / headDim;
            if ((ropeConfig->num_head > 0 && ropeConfig->num_head != numHead) ||
                (ropeConfig->kv_num_head > 0 && ropeConfig->kv_num_head != kvNumHead)) {
                continue;
            }

            rope->inputIndexes[0] = qMatch.input;
            rope->inputIndexes[1] = kMatch.input;
            ropeConfig->num_head = numHead;
            ropeConfig->kv_num_head = kvNumHead;
            ropeConfig->head_dim = headDim;
            removeIndexes.insert(qMatch.removeIndexes.begin(), qMatch.removeIndexes.end());
            removeIndexes.insert(kMatch.removeIndexes.begin(), kMatch.removeIndexes.end());
        }
        bool changed = !removeIndexes.empty();
        removeOps(removeIndexes);
        return changed;
    }

    bool fuseAttentionValueC4() {
        rebuildMaps();
        std::set<int> removeIndexes;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto attention = mOps[idx].get();
            if (!supportsAttentionC4(attention) || attention->inputIndexes.size() < 3) {
                continue;
            }
            auto match = matchAttentionValue(attention->inputIndexes[2], idx);
            if (!match.valid) {
                continue;
            }
            attention->inputIndexes[2] = match.input;
            removeIndexes.insert(match.removeIndexes.begin(), match.removeIndexes.end());
        }
        bool changed = !removeIndexes.empty();
        removeOps(removeIndexes);
        return changed;
    }

    bool ensureRoPEInputsC4() {
        rebuildMaps();
        std::set<int> removeIndexes;
        std::map<int, std::vector<std::unique_ptr<OpT>>> insertBefore;
        bool changed = false;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto rope = mOps[idx].get();
            auto param = ropeParam(rope);
            if (param == nullptr || rope->inputIndexes.size() < 4 || rope->outputIndexes.size() != 2 ||
                param->num_head <= 0 || param->kv_num_head <= 0 || param->head_dim <= 0) {
                continue;
            }
            const int qChannels = param->num_head * param->head_dim;
            const int kChannels = param->kv_num_head * param->head_dim;
            auto qMatch = matchRoPEInput(rope->inputIndexes[0], idx);
            auto kMatch = matchRoPEInput(rope->inputIndexes[1], idx);
            auto prepareInput = [&](int inputPosition, int channels, const RopeInputMatch& match,
                                    const std::string& prefix) {
                if (match.valid && match.channel == channels) {
                    rope->inputIndexes[inputPosition] = match.input;
                    removeIndexes.insert(match.removeIndexes.begin(), match.removeIndexes.end());
                    return;
                }
                int originalInput = rope->inputIndexes[inputPosition];
                if (isPackedRoPEInput(originalInput, channels)) {
                    return;
                }
                int reshaped = buildUniqueTensor(prefix + "_reshape");
                int packed = buildUniqueTensor(prefix + "_convert");
                insertBefore[idx].push_back(
                    makeReshape(mTensors[reshaped], originalInput, reshaped, {-1, channels, 1, 1}));
                insertBefore[idx].push_back(
                    makeConvert(mTensors[packed], reshaped, packed, MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4));
                rope->inputIndexes[inputPosition] = packed;
            };
            prepareInput(0, qChannels, qMatch, "FuseTransformerC4_rope_q_input");
            prepareInput(1, kChannels, kMatch, "FuseTransformerC4_rope_k_input");

            changed = true;
        }
        if (!changed) {
            return false;
        }

        std::vector<std::unique_ptr<OpT>> newOps;
        newOps.reserve(mOps.size() + insertBefore.size() * 4);
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto beforeIter = insertBefore.find(idx);
            if (beforeIter != insertBefore.end()) {
                for (auto& op : beforeIter->second) {
                    newOps.emplace_back(std::move(op));
                }
            }
            if (removeIndexes.find(idx) == removeIndexes.end()) {
                newOps.emplace_back(std::move(mOps[idx]));
            }
        }
        mOps.swap(newOps);
        return true;
    }

    bool isPackedRoPEInput(int tensor, int channels) const {
        int producerIdx = producerOf(tensor);
        if (producerIdx < 0) {
            return false;
        }
        auto producer = mOps[producerIdx].get();
        if (isConvolution(producer)) {
            return convolutionOutputCount(producer) == channels;
        }
        if (isFusedProj(producer)) {
            return fusedProjOutputChannel(producer, tensor) == channels;
        }
        if (!isConvert(producer, MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4) || producer->inputIndexes.size() != 1) {
            return false;
        }
        int reshapeIdx = producerOf(producer->inputIndexes[0]);
        if (reshapeIdx < 0 || !isReshape(mOps[reshapeIdx].get())) {
            return false;
        }
        const auto& dims = mOps[reshapeIdx]->main.AsReshape()->dims;
        return dimsEqual(dims, {-1, channels, 1, 1});
    }

    PreConvertMatch matchPreConvertFromConv(int convIdx) const {
        PreConvertMatch match;
        if (convIdx < 0 || convIdx >= (int)mOps.size()) {
            return match;
        }
        auto conv = mOps[convIdx].get();
        if ((!isConvolution(conv) && !isFusedProj(conv)) || conv->inputIndexes.empty()) {
            return match;
        }
        int convertIdx = producerOf(conv->inputIndexes[0]);
        if (convertIdx < 0) {
            return match;
        }
        auto convert = mOps[convertIdx].get();
        if (!isConvert(convert, MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4) || convert->inputIndexes.size() != 1 ||
            convert->outputIndexes.size() != 1 || convert->outputIndexes[0] != conv->inputIndexes[0]) {
            return match;
        }
        int reshapeIdx = producerOf(convert->inputIndexes[0]);
        if (reshapeIdx < 0) {
            return match;
        }
        auto reshape = mOps[reshapeIdx].get();
        if (!isReshape(reshape) || reshape->inputIndexes.size() != 1 || reshape->outputIndexes.size() != 1 ||
            reshape->outputIndexes[0] != convert->inputIndexes[0]) {
            return match;
        }
        const auto& dims = reshape->main.AsReshape()->dims;
        if (dims.size() != 4 || dims[0] != -1 || dims[1] <= 0 || dims[2] != 1 || dims[3] != 1 || dims[1] % 4 != 0) {
            return match;
        }
        int convertOut = convert->outputIndexes[0];
        if (!sameConsumers(mConsumers, reshape->outputIndexes[0], convertIdx)) {
            return match;
        }
        auto consumers = mConsumers.find(convertOut);
        if (consumers != mConsumers.end()) {
            for (int userIdx : consumers->second) {
                if (isConvolution(mOps[userIdx].get()) || isFusedProj(mOps[userIdx].get())) {
                    match.convUsers.push_back(userIdx);
                }
            }
        }
        if (match.convUsers.empty()) {
            return match;
        }
        match.valid = true;
        match.reshapeIdx = reshapeIdx;
        match.convertIdx = convertIdx;
        match.convertOut = convertOut;
        match.inputTensor = reshape->inputIndexes[0];
        match.hiddenSize = dims[1];
        return match;
    }

    std::vector<PreConvertMatch> findPreConvertMatchesFromInput(int inputTensor, int hiddenSize) const {
        std::vector<PreConvertMatch> matches;
        std::set<int> seenConvert;
        auto consumers = mConsumers.find(inputTensor);
        if (consumers == mConsumers.end()) {
            return matches;
        }
        for (int reshapeIdx : consumers->second) {
            auto reshape = mOps[reshapeIdx].get();
            if (!isReshape(reshape) || reshape->inputIndexes.size() != 1 || reshape->outputIndexes.size() != 1) {
                continue;
            }
            const auto& dims = reshape->main.AsReshape()->dims;
            if (!dimsEqual(dims, std::vector<int>{-1, hiddenSize, 1, 1})) {
                continue;
            }
            int convertIdx = singleConsumer(reshape->outputIndexes[0]);
            if (convertIdx < 0 || seenConvert.find(convertIdx) != seenConvert.end()) {
                continue;
            }
            auto convert = mOps[convertIdx].get();
            if (!isConvert(convert, MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4) ||
                convert->inputIndexes.size() != 1 || convert->outputIndexes.size() != 1) {
                continue;
            }
            PreConvertMatch match;
            match.reshapeIdx = reshapeIdx;
            match.convertIdx = convertIdx;
            match.convertOut = convert->outputIndexes[0];
            match.inputTensor = inputTensor;
            match.hiddenSize = hiddenSize;
            auto convUsers = mConsumers.find(match.convertOut);
            if (convUsers == mConsumers.end()) {
                continue;
            }
            for (int userIdx : convUsers->second) {
                if (isConvolution(mOps[userIdx].get())) {
                    match.convUsers.push_back(userIdx);
                }
            }
            if (match.convUsers.empty()) {
                continue;
            }
            match.valid = true;
            seenConvert.insert(convertIdx);
            matches.push_back(match);
        }
        return matches;
    }

    bool findPreConvertForConv(const std::vector<PreConvertMatch>& matches, int convIdx, PreConvertMatch* match) const {
        for (auto& candidate : matches) {
            for (int userIdx : candidate.convUsers) {
                if (userIdx == convIdx) {
                    if (match != nullptr) {
                        *match = candidate;
                    }
                    return true;
                }
            }
        }
        return false;
    }

    PostConvertMatch matchPostConvertFromConv(int convIdx, int hiddenSize) const {
        PostConvertMatch match;
        if (convIdx < 0 || convIdx >= (int)mOps.size()) {
            return match;
        }
        auto conv = mOps[convIdx].get();
        if (!isConvolution(conv) || conv->outputIndexes.size() != 1) {
            return match;
        }
        int convOut = conv->outputIndexes[0];
        int convertIdx = singleConsumer(convOut);
        if (convertIdx < 0) {
            return match;
        }
        auto convert = mOps[convertIdx].get();
        if (!isConvert(convert, MNN_DATA_FORMAT_NC4HW4, MNN_DATA_FORMAT_NCHW) || convert->inputIndexes.size() != 1 ||
            convert->inputIndexes[0] != convOut || convert->outputIndexes.size() != 1) {
            return match;
        }
        int reshapeIdx = singleConsumer(convert->outputIndexes[0]);
        if (reshapeIdx < 0) {
            return match;
        }
        auto reshape = mOps[reshapeIdx].get();
        if (!isReshape(reshape) || reshape->inputIndexes.size() != 1 ||
            reshape->inputIndexes[0] != convert->outputIndexes[0] || reshape->outputIndexes.size() != 1 ||
            !dimsEqual(reshape->main.AsReshape()->dims, std::vector<int>{1, -1, hiddenSize})) {
            return match;
        }
        match.valid = true;
        match.convIdx = convIdx;
        match.convertIdx = convertIdx;
        match.reshapeIdx = reshapeIdx;
        match.convOut = convOut;
        match.reshapeOut = reshape->outputIndexes[0];
        return match;
    }

    int blobElementCount(const BlobT* blob) const {
        if (blob == nullptr) {
            return 0;
        }
        if (blob->dims.empty()) {
            return 1;
        }
        int count = 1;
        for (int dim : blob->dims) {
            if (dim <= 0) {
                return 0;
            }
            count *= dim;
        }
        return count;
    }

    bool matchC4Constant(int tensor, int consumerIdx, int expectedChannels, ProjectionExpressionMatch* match) const {
        int constIdx = producerOf(tensor);
        if (constIdx < 0) {
            return false;
        }
        auto op = mOps[constIdx].get();
        if (op == nullptr || op->type != OpType_Const || op->main.type != OpParameter_Blob ||
            op->main.AsBlob() == nullptr) {
            return false;
        }
        int elementCount = blobElementCount(op->main.AsBlob());
        if (elementCount == 1) {
            return true;
        }
        if (elementCount != expectedChannels || match == nullptr) {
            return false;
        }
        if (consumerIdx < 0 || consumerIdx >= (int)mOps.size()) {
            return false;
        }
        auto consumer = mOps[consumerIdx].get();
        if (consumer == nullptr || consumer->type != OpType_BinaryOp || consumer->main.type != OpParameter_BinaryOp ||
            consumer->main.AsBinaryOp() == nullptr || !sameConsumers(mConsumers, tensor, consumerIdx)) {
            return false;
        }
        match->c4Constants[constIdx] = expectedChannels;
        return true;
    }

    ProjectionExpressionMatch matchProjectionExpression(int tensor, int consumerIdx, int expectedChannels) const {
        ProjectionExpressionMatch result;
        if (expectedChannels <= 0) {
            return result;
        }

        std::function<bool(int, int, ProjectionExpressionMatch*)> walk;
        walk = [&](int currentTensor, int currentConsumer, ProjectionExpressionMatch* current) -> bool {
            if (current == nullptr || !sameConsumers(mConsumers, currentTensor, currentConsumer)) {
                return false;
            }
            auto post = matchLinearPost(currentTensor);
            if (post.valid) {
                if (post.channel != expectedChannels) {
                    return false;
                }
                current->projection = post;
                current->valid = true;
                return true;
            }

            int producerIdx = producerOf(currentTensor);
            if (producerIdx < 0) {
                return false;
            }
            auto producer = mOps[producerIdx].get();
            if (producer == nullptr || producer->outputIndexes.size() != 1 ||
                producer->outputIndexes[0] != currentTensor) {
                return false;
            }
            if (producer->type == OpType_UnaryOp || producer->type == OpType_Cast) {
                if (producer->inputIndexes.size() != 1 || !walk(producer->inputIndexes[0], producerIdx, current)) {
                    return false;
                }
                current->c4Ops.push_back(producerIdx);
                return true;
            }
            if (isReshape(producer)) {
                auto reshape = producer->main.AsReshape();
                if (producer->inputIndexes.empty() || reshape->dimType == MNN_DATA_FORMAT_NHWC ||
                    !walk(producer->inputIndexes[0], producerIdx, current)) {
                    return false;
                }
                current->c4Ops.push_back(producerIdx);
                return true;
            }
            if (producer->type != OpType_BinaryOp || producer->main.type != OpParameter_BinaryOp ||
                producer->inputIndexes.size() != 2) {
                return false;
            }

            ProjectionExpressionMatch first;
            if (walk(producer->inputIndexes[0], producerIdx, &first) &&
                matchC4Constant(producer->inputIndexes[1], producerIdx, expectedChannels, &first)) {
                first.c4Ops.push_back(producerIdx);
                *current = first;
                return true;
            }
            ProjectionExpressionMatch second;
            if (walk(producer->inputIndexes[1], producerIdx, &second) &&
                matchC4Constant(producer->inputIndexes[0], producerIdx, expectedChannels, &second)) {
                second.c4Ops.push_back(producerIdx);
                *current = second;
                return true;
            }
            return false;
        };

        walk(tensor, consumerIdx, &result);
        return result;
    }

    // Whether the spelled-out RMSNorm(x)*silu(z) chain can be folded into one
    // GatedRMSNorm op: the LayerNorm must be a plain last-axis RMSNorm over
    // head_v_dim (gamma inline or external), and the z-side glue must be
    // value-preserving (Cast/Reshape) around exactly one SILU.
    bool canFoldGatedNorm(int layerNormIdx, const ProjectionExpressionMatch& expression, int headDim) const {
        if (!expression.valid || !expression.c4Constants.empty()) {
            return false;
        }
        auto ln = mOps[layerNormIdx]->main.AsLayerNorm();
        if (!ln->useRMSNorm || ln->group > 1 || ln->axis.size() != 1 || (ln->axis[0] != -1 && ln->axis[0] != 1)) {
            return false;
        }
        int64_t gammaSize = (int64_t)ln->gamma.size();
        int64_t betaSize = (int64_t)ln->beta.size();
        if (gammaSize == 0 && ln->external.size() >= 3) {
            gammaSize = ln->external[1] / (int64_t)sizeof(float);
            betaSize = ln->external[2] / (int64_t)sizeof(float);
        }
        if (headDim <= 0 || gammaSize != headDim || betaSize != gammaSize) {
            return false;
        }
        int siluCount = 0;
        for (int opIdx : expression.c4Ops) {
            auto op = mOps[opIdx].get();
            if (op->type == OpType_UnaryOp) {
                if (op->main.type != OpParameter_UnaryOp || op->main.AsUnaryOp() == nullptr ||
                    op->main.AsUnaryOp()->opType != UnaryOpOperation_SILU) {
                    return false;
                }
                ++siluCount;
                continue;
            }
            if (op->type == OpType_Cast || isReshape(op)) {
                continue;
            }
            return false;
        }
        return siluCount == 1;
    }

    bool findOutputProjection(int inputTensor, int inputChannels, PreConvertMatch* preMatch, int* convIdx) const {
        auto matches = findPreConvertMatchesFromInput(inputTensor, inputChannels);
        int matchedConv = -1;
        PreConvertMatch matchedPre;
        for (auto& candidate : matches) {
            for (int candidateConv : candidate.convUsers) {
                if (matchedConv >= 0 && matchedConv != candidateConv) {
                    return false;
                }
                matchedConv = candidateConv;
                matchedPre = candidate;
            }
        }
        if (matchedConv < 0) {
            return false;
        }
        if (preMatch != nullptr) {
            *preMatch = matchedPre;
        }
        if (convIdx != nullptr) {
            *convIdx = matchedConv;
        }
        return true;
    }

    int findAddConsumerWithInputs(int tensor, int otherTensor) const {
        auto consumers = mConsumers.find(tensor);
        if (consumers == mConsumers.end()) {
            return -1;
        }
        int matched = -1;
        for (int userIdx : consumers->second) {
            auto user = mOps[userIdx].get();
            if (!isBinaryOp(user, BinaryOpOperation_ADD) || user->inputIndexes.size() != 2 ||
                user->outputIndexes.size() != 1) {
                continue;
            }
            bool hasTensor = user->inputIndexes[0] == tensor || user->inputIndexes[1] == tensor;
            bool hasOther = user->inputIndexes[0] == otherTensor || user->inputIndexes[1] == otherTensor;
            if (!hasTensor || !hasOther) {
                continue;
            }
            if (matched >= 0) {
                return -1;
            }
            matched = userIdx;
        }
        return matched;
    }

    int findLayerNormConsumer(int tensor) const {
        auto consumers = mConsumers.find(tensor);
        if (consumers == mConsumers.end()) {
            return -1;
        }
        int matched = -1;
        for (int userIdx : consumers->second) {
            auto user = mOps[userIdx].get();
            if (!isLayerNorm(user) || user->inputIndexes.size() != 1 || user->inputIndexes[0] != tensor ||
                user->outputIndexes.size() != 1) {
                continue;
            }
            if (matched >= 0) {
                return -1;
            }
            matched = userIdx;
        }
        return matched;
    }

    // Sandwich-norm decoders such as LFM3 normalize a branch output before its residual add;
    // that norm then runs in C4 and the add is matched behind it.
    int findResidualAdd(int branchTensor, int residual, int* normIdx) const {
        *normIdx = findLayerNormConsumer(branchTensor);
        if (*normIdx >= 0 && !sameConsumers(mConsumers, branchTensor, *normIdx)) {
            *normIdx = -1;
        }
        int branch = *normIdx < 0 ? branchTensor : mOps[*normIdx]->outputIndexes[0];
        return findAddConsumerWithInputs(branch, residual);
    }

    // Per-head output gate (LFM3): view, MUL by the gate, view back. The chain stays plain and
    // o_proj keeps its own pre-convert.
    int findHeadGatedOutputProjection(int attentionOutput, int channels, int* viewBackIdx) const {
        int viewIdx = singleConsumer(attentionOutput);
        if (viewIdx < 0 || !isReshape(mOps[viewIdx].get()) || mOps[viewIdx]->outputIndexes.size() != 1) {
            return -1;
        }
        int mulIdx = singleConsumer(mOps[viewIdx]->outputIndexes[0]);
        if (mulIdx < 0 || !isBinaryOp(mOps[mulIdx].get(), BinaryOpOperation_MUL) ||
            mOps[mulIdx]->outputIndexes.size() != 1) {
            return -1;
        }
        int backIdx = singleConsumer(mOps[mulIdx]->outputIndexes[0]);
        if (backIdx < 0 || !isReshape(mOps[backIdx].get()) || mOps[backIdx]->outputIndexes.size() != 1) {
            return -1;
        }
        int convIdx = -1;
        if (!findOutputProjection(mOps[backIdx]->outputIndexes[0], channels, nullptr, &convIdx)) {
            return -1;
        }
        *viewBackIdx = backIdx;
        return convIdx;
    }

    int findLayerNormConsumerWithInputs(int tensor, int otherTensor) const {
        auto consumers = mConsumers.find(tensor);
        if (consumers == mConsumers.end()) {
            return -1;
        }
        int matched = -1;
        for (int userIdx : consumers->second) {
            auto user = mOps[userIdx].get();
            if (!isLayerNorm(user) || user->inputIndexes.size() != 2 || user->outputIndexes.size() != 2) {
                continue;
            }
            bool hasTensor = user->inputIndexes[0] == tensor || user->inputIndexes[1] == tensor;
            bool hasOther = user->inputIndexes[0] == otherTensor || user->inputIndexes[1] == otherTensor;
            if (!hasTensor || !hasOther) {
                continue;
            }
            if (matched >= 0) {
                return -1;
            }
            matched = userIdx;
        }
        return matched;
    }

    int findSingleConvolutionConsumer(int tensor) const {
        auto consumers = mConsumers.find(tensor);
        if (consumers == mConsumers.end()) {
            return -1;
        }
        int matched = -1;
        for (int userIdx : consumers->second) {
            if (!isConvolution(mOps[userIdx].get())) {
                continue;
            }
            if (matched >= 0) {
                return -1;
            }
            matched = userIdx;
        }
        return matched;
    }

    int findSliceConsumer(int tensor) const {
        auto consumers = mConsumers.find(tensor);
        if (consumers == mConsumers.end() || consumers->second.size() != 1) {
            return -1;
        }
        int userIdx = consumers->second[0];
        auto user = mOps[userIdx].get();
        if (user == nullptr || user->type != OpType_StridedSlice || user->main.type != OpParameter_StridedSliceParam ||
            user->main.AsStridedSliceParam() == nullptr || user->inputIndexes.empty() ||
            user->inputIndexes[0] != tensor || user->outputIndexes.size() != 1) {
            return -1;
        }
        return userIdx;
    }
    enum class MoeStructure { None, RoutedOnly, SharedRouted };

    struct HiddenBlockPlan {
        int blockIdx;
        int attentionIdx;
        int ropeIdx;
        int hiddenSize;
        int blockHidden;
        int blockInputSource;
        int inputLnIdx;
        int inputLnOut;
        int blockReshapeIdx;
        std::vector<PreConvertMatch> attentionPre;
        PostConvertMatch attentionPost;
        int attentionAddIdx;
        int attentionAddOut;
        bool attentionAddFused;
        int postLnIdx;
        int postLnOut;
        PreConvertMatch gatePre;
        PreConvertMatch upPre;
        int fusedGateUpIdx;
        int mlpBinaryIdx;
        PostConvertMatch downPost;
        int mlpAddIdx;
        int mlpAddOut;
        int attentionNormIdx = -1;
        int mlpNormIdx = -1;
        int headGateReshapeIdx = -1;
        LinearAttentionC4Plan linearAttention;
        MoeStructure moe;
        int moeDispatchReshapeIdx;
        int moeSharedTailReshapeIdx;
        int moeSharedMulIdx = -1;
        int moeSharedGateTensor = -1;
        int moeRoutedReshapeIdx;
        int moeAdd2Idx;
        int moeGateUpIndexedIdx;
        int moeRwMulIdx;
        int moeRwReduceIdx;
        int moeWeightsTensor;
        int moeDownIndexedIdx;
        int moeProbsTensor;
        int moeRwGatherIdx;
        int moeRwSumIdx;
        int moeRwEpsAddIdx;
        int moeRwDivIdx;
        int moeRwScaleMulIdx;
        int moeRwCastIdx;
        int moeRwWeightsReshapeIdx;
        int moeRwUnsqueezeIdx;
        float moeRouteEps;
        float moeRouteScale;
        HiddenBlockPlan()
            : blockIdx(0),
              attentionIdx(-1),
              ropeIdx(-1),
              hiddenSize(0),
              blockHidden(-1),
              blockInputSource(-1),
              inputLnIdx(-1),
              inputLnOut(-1),
              blockReshapeIdx(-1),
              attentionAddIdx(-1),
              attentionAddOut(-1),
              attentionAddFused(false),
              postLnIdx(-1),
              postLnOut(-1),
              fusedGateUpIdx(-1),
              mlpBinaryIdx(-1),
              mlpAddIdx(-1),
              mlpAddOut(-1),
              moe(MoeStructure::None),
              moeDispatchReshapeIdx(-1),
              moeSharedTailReshapeIdx(-1),
              moeRoutedReshapeIdx(-1),
              moeAdd2Idx(-1),
              moeGateUpIndexedIdx(-1),
              moeRwMulIdx(-1),
              moeRwReduceIdx(-1),
              moeWeightsTensor(-1),
              moeDownIndexedIdx(-1),
              moeProbsTensor(-1),
              moeRwGatherIdx(-1),
              moeRwSumIdx(-1),
              moeRwEpsAddIdx(-1),
              moeRwDivIdx(-1),
              moeRwScaleMulIdx(-1),
              moeRwCastIdx(-1),
              moeRwWeightsReshapeIdx(-1),
              moeRwUnsqueezeIdx(-1),
              moeRouteEps(0.0f),
              moeRouteScale(1.0f) {}
    };

    bool matchMoeGatherRouteWeights(HiddenBlockPlan* plan, int wReshapeIdx, int unsqIdx, int downIdsTensor) const {
        if (wReshapeIdx < 0 || unsqIdx < 0) {
            return false;
        }
        auto dataInputOf = [&](int opIdx) -> int {
            auto op = mOps[opIdx].get();
            return op->inputIndexes.empty() ? -1 : op->inputIndexes[0];
        };
        int scaleOut = dataInputOf(wReshapeIdx);
        int castIdx = -1;
        int mulIdx = producerOf(scaleOut);
        if (mulIdx >= 0 && mOps[mulIdx]->type == OpType_Cast && mOps[mulIdx]->inputIndexes.size() == 1) {
            if (mOps[mulIdx]->main.AsCastParam() == nullptr ||
                mOps[mulIdx]->main.AsCastParam()->dstT != DataType_DT_FLOAT) {
                return false;
            }
            castIdx = mulIdx;
            scaleOut = mOps[mulIdx]->inputIndexes[0];
            mulIdx = producerOf(scaleOut);
        }
        float scale = 1.0f;
        int divOut = scaleOut;
        if (mulIdx >= 0 && isBinaryOp(mOps[mulIdx].get(), BinaryOpOperation_MUL)) {
            auto mul = mOps[mulIdx].get();
            if (mul->inputIndexes.size() != 2 || mul->main.AsBinaryOp()->activationType != 0 ||
                mul->main.AsBinaryOp()->T != DataType_DT_FLOAT) {
                return false;
            }
            if (constScalarFloat(mul->inputIndexes[0], &scale)) {
                divOut = mul->inputIndexes[1];
            } else if (constScalarFloat(mul->inputIndexes[1], &scale)) {
                divOut = mul->inputIndexes[0];
            } else {
                return false;
            }
        } else {
            mulIdx = -1;
        }
        int divIdx = producerOf(divOut);
        if (divIdx < 0 || !(isBinaryOp(mOps[divIdx].get(), BinaryOpOperation_DIV) ||
                            isBinaryOp(mOps[divIdx].get(), BinaryOpOperation_REALDIV))) {
            return false;
        }
        auto div = mOps[divIdx].get();
        if (div->inputIndexes.size() != 2) {
            return false;
        }
        const int gatheredOut = div->inputIndexes[0];
        const int denomOut = div->inputIndexes[1];
        int epsAddIdx = producerOf(denomOut);
        if (epsAddIdx < 0 || !isBinaryOp(mOps[epsAddIdx].get(), BinaryOpOperation_ADD)) {
            return false;
        }
        float eps = 0.0f;
        int sumOut = -1;
        {
            auto add = mOps[epsAddIdx].get();
            if (add->inputIndexes.size() != 2) {
                return false;
            }
            if (constScalarFloat(add->inputIndexes[0], &eps)) {
                sumOut = add->inputIndexes[1];
            } else if (constScalarFloat(add->inputIndexes[1], &eps)) {
                sumOut = add->inputIndexes[0];
            } else {
                return false;
            }
        }
        int sumIdx = producerOf(sumOut);
        if (sumIdx < 0 || mOps[sumIdx]->type != OpType_Reduction) {
            return false;
        }
        auto sum = mOps[sumIdx].get();
        if (sum->main.type != OpParameter_ReductionParam || sum->main.AsReductionParam() == nullptr ||
            sum->main.AsReductionParam()->operation != ReductionType_SUM || sum->inputIndexes.empty() ||
            sum->inputIndexes[0] != gatheredOut) {
            return false;
        }
        int gatherIdx = producerOf(gatheredOut);
        if (gatherIdx < 0 || mOps[gatherIdx]->type != OpType_GatherElements) {
            return false;
        }
        auto gather = mOps[gatherIdx].get();
        if (gather->inputIndexes.size() != 3) {
            return false;
        }
        auto axis = constInt32s(gather->inputIndexes[2]);
        if (axis.size() != 1 || axis[0] != -1) {
            return false;
        }
        const int probsTensor = gather->inputIndexes[0];
        const int topkIdsTensor = gather->inputIndexes[1];
        int topkIdx = producerOf(topkIdsTensor);
        if (topkIdx < 0 || mOps[topkIdx]->type != OpType_TopKV2 || mOps[topkIdx]->inputIndexes.empty()) {
            return false;
        }
        int topkDataIdx = producerOf(mOps[topkIdx]->inputIndexes[0]);
        if (topkDataIdx < 0 || !isBinaryOp(mOps[topkDataIdx].get(), BinaryOpOperation_ADD)) {
            return false;
        }
        bool addUsesProbs = false;
        for (int in : mOps[topkDataIdx]->inputIndexes) {
            addUsesProbs |= (in == probsTensor);
        }
        if (!addUsesProbs) {
            return false;
        }
        int idsReshapeIdx = producerOf(downIdsTensor);
        if (idsReshapeIdx < 0 || !isReshape(mOps[idsReshapeIdx].get()) ||
            dataInputOf(idsReshapeIdx) != topkIdsTensor) {
            return false;
        }
        const int scaleConsumer = castIdx >= 0 ? castIdx : wReshapeIdx;
        if (singleConsumer(sumOut) != epsAddIdx || singleConsumer(denomOut) != divIdx ||
            singleConsumer(divOut) != (mulIdx >= 0 ? mulIdx : scaleConsumer)) {
            return false;
        }
        if (singleConsumer(scaleOut) != scaleConsumer) {
            return false;
        }
        if (castIdx >= 0 && singleConsumer(mOps[castIdx]->outputIndexes[0]) != wReshapeIdx) {
            return false;
        }
        auto gatherConsumers = mConsumers.find(gatheredOut);
        if (gatherConsumers == mConsumers.end()) {
            return false;
        }
        for (int consumer : gatherConsumers->second) {
            if (consumer != sumIdx && consumer != divIdx) {
                return false;
            }
        }
        if (!isMoeSum(sumIdx, gatheredOut, 0, -1, true)) {
            return false;
        }
        for (int idx : {gatherIdx, sumIdx, epsAddIdx, divIdx, mulIdx, castIdx}) {
            if (idx >= 0) {
                for (int out : mOps[idx]->outputIndexes) {
                    if (mGraphOutputs.count(out)) {
                        return false;
                    }
                }
            }
        }
        plan->moeProbsTensor = probsTensor;
        plan->moeRwGatherIdx = gatherIdx;
        plan->moeRwSumIdx = sumIdx;
        plan->moeRwEpsAddIdx = epsAddIdx;
        plan->moeRwDivIdx = divIdx;
        plan->moeRwScaleMulIdx = mulIdx;
        plan->moeRwCastIdx = castIdx;
        plan->moeRwWeightsReshapeIdx = wReshapeIdx;
        plan->moeRwUnsqueezeIdx = unsqIdx;
        plan->moeRouteEps = eps;
        plan->moeRouteScale = scale;
        return true;
    }

    bool matchMoeTopKRouteWeights(HiddenBlockPlan* plan, int wReshapeIdx, int unsqIdx, int downIdsTensor) const {
        int divIdx = producerOf(mOps[wReshapeIdx]->inputIndexes[0]);
        auto div = divIdx < 0 ? nullptr : mOps[divIdx].get();
        if (!(isBinaryOp(div, BinaryOpOperation_REALDIV) || isBinaryOp(div, BinaryOpOperation_DIV)) ||
            div->inputIndexes.size() != 2 || div->outputIndexes.size() != 1 ||
            div->main.AsBinaryOp()->T != DataType_DT_FLOAT) {
            return false;
        }
        int values = div->inputIndexes[0];
        int topkIdx = producerOf(values);
        auto topk = topkIdx < 0 ? nullptr : mOps[topkIdx].get();
        if (topk == nullptr || topk->type != OpType_TopKV2 || topk->inputIndexes.size() < 2 ||
            topk->outputIndexes.size() != 2 || topk->outputIndexes[0] != values ||
            topk->main.AsTopKV2() == nullptr || topk->main.AsTopKV2()->T != DataType_DT_FLOAT) {
            return false;
        }
        if (topk->inputIndexes.size() == 3) {
            auto axis = constInt32s(topk->inputIndexes[2]);
            if (axis.size() != 1 || axis[0] != -1) {
                return false;
            }
        }
        int idsIdx = producerOf(downIdsTensor);
        if (idsIdx < 0 || !isReshape(mOps[idsIdx].get()) || mOps[idsIdx]->inputIndexes.empty() ||
            mOps[idsIdx]->inputIndexes[0] != topk->outputIndexes[1]) {
            return false;
        }
        int sumIdx = producerOf(div->inputIndexes[1]);
        if (!isMoeSum(sumIdx, values, 0, -1, true) ||
            !hasOnlyMoeConsumers(div->inputIndexes[1], {divIdx}) ||
            !hasOnlyMoeConsumers(div->outputIndexes[0], {wReshapeIdx})) {
            return false;
        }
        plan->moeProbsTensor = topk->inputIndexes[0];
        plan->moeRwSumIdx = sumIdx;
        plan->moeRwDivIdx = divIdx;
        plan->moeRwWeightsReshapeIdx = wReshapeIdx;
        plan->moeRwUnsqueezeIdx = unsqIdx;
        return true;
    }

    bool matchMoeRawRouteWeights(HiddenBlockPlan* plan, int wReshapeIdx, int unsqIdx, int downIdsTensor) const {
        if (wReshapeIdx < 0 || unsqIdx < 0 || mOps[wReshapeIdx]->inputIndexes.empty() ||
            mOps[wReshapeIdx]->outputIndexes.size() != 1 ||
            !hasOnlyMoeConsumers(mOps[wReshapeIdx]->outputIndexes[0], {unsqIdx}) ||
            !hasOnlyMoeConsumers(mOps[unsqIdx]->outputIndexes[0], {plan->moeRwMulIdx})) {
            return false;
        }
        return matchMoeTopKRouteWeights(plan, wReshapeIdx, unsqIdx, downIdsTensor) ||
            matchMoeGatherRouteWeights(plan, wReshapeIdx, unsqIdx, downIdsTensor);
    }

    bool isMoeSum(int opIdx, int input, int rank, int axis, bool keepDims) const {
        auto op = opIdx < 0 ? nullptr : mOps[opIdx].get();
        if (op == nullptr || op->type != OpType_Reduction || op->main.AsReductionParam() == nullptr ||
            op->inputIndexes.empty() || op->inputIndexes[0] != input || op->outputIndexes.size() != 1) {
            return false;
        }
        auto param = op->main.AsReductionParam();
        auto dims = op->inputIndexes.size() == 2 ? constInt32s(op->inputIndexes[1]) : param->dim;
        return param->operation == ReductionType_SUM && param->keepDims == keepDims &&
            param->dType == DataType_DT_FLOAT && dims.size() == 1 &&
            (dims[0] == axis || dims[0] == axis - rank);
    }

    bool hasOnlyMoeConsumers(int tensor, const std::set<int>& expected) const {
        if (mGraphOutputs.count(tensor)) {
            return false;
        }
        auto iter = mConsumers.find(tensor);
        if (iter == mConsumers.end()) {
            return false;
        }
        return std::set<int>(iter->second.begin(), iter->second.end()) == expected;
    }

    bool matchMoeMlpFromPostLayerNorm(HiddenBlockPlan* plan) const {
        auto postConsumers = mConsumers.find(plan->postLnOut);
        if (postConsumers == mConsumers.end()) {
            return false;
        }
        int dispatchIdx = -1;
        for (int userIdx : postConsumers->second) {
            auto user = mOps[userIdx].get();
            if (!isReshape(user) || user->inputIndexes.empty() || user->inputIndexes[0] != plan->postLnOut ||
                user->outputIndexes.size() != 1) {
                continue;
            }
            int dispatchOut = user->outputIndexes[0];
            bool feedsIndexed = false;
            auto dispatchConsumers = mConsumers.find(dispatchOut);
            if (dispatchConsumers != mConsumers.end()) {
                for (int consumerIdx : dispatchConsumers->second) {
                    auto indexed = mOps[consumerIdx].get();
                    if (indexed != nullptr && indexed->type == OpType_IndexedLinear &&
                        !indexed->inputIndexes.empty() && indexed->inputIndexes[0] == dispatchOut) {
                        feedsIndexed = true;
                        break;
                    }
                }
            }
            if (!feedsIndexed) {
                continue;
            }
            if (dispatchIdx >= 0) {
                return false;
            }
            dispatchIdx = userIdx;
        }
        if (dispatchIdx < 0) {
            return false;
        }
        int dispatchOut = mOps[dispatchIdx]->outputIndexes[0];

        int gateUpIndexedIdx = -1;
        for (int idx : mConsumers.at(dispatchOut)) {
            auto op = mOps[idx].get();
            if (op->type == OpType_IndexedLinear && op->inputIndexes[0] == dispatchOut) {
                if (gateUpIndexedIdx >= 0) {
                    return false;
                }
                gateUpIndexedIdx = idx;
            }
        }
        auto gateUpIndexed = mOps[gateUpIndexedIdx].get();
        auto gateParam = gateUpIndexed->main.AsIndexedLinearParam();
        if (gateParam == nullptr || gateParam->inputMode != 0 || gateParam->routeWeight != 0 ||
            gateUpIndexed->inputIndexes.size() != 2 || gateUpIndexed->outputIndexes.size() != 1) {
            return false;
        }
        int downIndexedIdx = singleConsumer(gateUpIndexed->outputIndexes[0]);
        auto downIndexed = downIndexedIdx < 0 ? nullptr : mOps[downIndexedIdx].get();
        if (downIndexed == nullptr || downIndexed->type != OpType_IndexedLinear ||
            downIndexed->main.AsIndexedLinearParam() == nullptr || downIndexed->inputIndexes.size() != 2 ||
            downIndexed->outputIndexes.size() != 1 || downIndexed->main.AsIndexedLinearParam()->inputMode != 1 ||
            downIndexed->main.AsIndexedLinearParam()->fusedActivation != -1 ||
            downIndexed->main.AsIndexedLinearParam()->routeWeight != 0 ||
            downIndexed->inputIndexes[1] != gateUpIndexed->inputIndexes[1]) {
            return false;
        }
        int downOut = downIndexed->outputIndexes[0];
        int mulIdx = singleConsumer(downOut);
        if (mulIdx < 0 || !isBinaryOp(mOps[mulIdx].get(), BinaryOpOperation_MUL) ||
            mOps[mulIdx]->inputIndexes.size() != 2 || mOps[mulIdx]->outputIndexes.size() != 1) {
            return false;
        }
        auto mul = mOps[mulIdx].get();
        int weightsOut = mul->inputIndexes[0] == downOut ? mul->inputIndexes[1] : mul->inputIndexes[0];
        int weightsUnsqIdx = producerOf(weightsOut);
        auto unsq = weightsUnsqIdx < 0 ? nullptr : mOps[weightsUnsqIdx].get();
        if (unsq == nullptr || unsq->type != OpType_Unsqueeze || unsq->inputIndexes.size() != 2 ||
            unsq->outputIndexes.size() != 1) {
            return false;
        }
        auto unsqAxis = constInt32s(unsq->inputIndexes[1]);
        if (unsqAxis.size() != 1 || (unsqAxis[0] != -1 && unsqAxis[0] != 2)) {
            return false;
        }
        int weightsTensor = unsq->inputIndexes[0];
        int weightsReshapeIdx = producerOf(weightsTensor);
        if (weightsReshapeIdx < 0 || !isReshape(mOps[weightsReshapeIdx].get())) {
            return false;
        }
        int reduceIdx = singleConsumer(mul->outputIndexes[0]);
        if (!isMoeSum(reduceIdx, mul->outputIndexes[0], 3, 1, false)) {
            return false;
        }
        int reduceOut = mOps[reduceIdx]->outputIndexes[0];
        int routedReshapeIdx = singleConsumer(reduceOut);
        auto routedReshape = routedReshapeIdx < 0 ? nullptr : mOps[routedReshapeIdx].get();
        if (!isReshape(routedReshape) || routedReshape->inputIndexes.empty() ||
            routedReshape->inputIndexes[0] != reduceOut || routedReshape->outputIndexes.size() != 1 ||
            !hasOnlyMoeConsumers(downOut, {mulIdx}) ||
            !hasOnlyMoeConsumers(mul->outputIndexes[0], {reduceIdx}) ||
            !hasOnlyMoeConsumers(reduceOut, {routedReshapeIdx})) {
            return false;
        }
        int routedOut = routedReshape->outputIndexes[0];
        int mergeIdx = singleConsumer(routedOut);
        if (mergeIdx < 0 || !isBinaryOp(mOps[mergeIdx].get(), BinaryOpOperation_ADD) ||
            !hasOnlyMoeConsumers(routedOut, {mergeIdx})) {
            return false;
        }
        int mlpAddIdx = findAddConsumerWithInputs(routedOut, plan->attentionAddOut);
        plan->moe = MoeStructure::RoutedOnly;
        if (mlpAddIdx < 0) {
            if (!matchMoeSharedBranch(plan, dispatchOut, routedOut, mergeIdx)) {
                return false;
            }
            mlpAddIdx = plan->mlpAddIdx;
        }
        plan->moeDispatchReshapeIdx = dispatchIdx;
        plan->moeRoutedReshapeIdx = routedReshapeIdx;
        plan->moeGateUpIndexedIdx = gateUpIndexedIdx;
        plan->moeRwMulIdx = mulIdx;
        plan->moeRwReduceIdx = reduceIdx;
        plan->moeWeightsTensor = weightsTensor;
        plan->moeDownIndexedIdx = downIndexedIdx;
        matchMoeRawRouteWeights(plan, weightsReshapeIdx, weightsUnsqIdx, downIndexed->inputIndexes[1]);
        plan->mlpAddIdx = mlpAddIdx;
        plan->mlpAddOut = mOps[mlpAddIdx]->outputIndexes[0];
        return true;
    }

    bool matchMoeSharedBranch(HiddenBlockPlan* plan, int dispatchOut, int routedOut, int mergeIdx) const {
        int fusedGateUpIdx = -1;
        PreConvertMatch fusedGateUpPre;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (!isFusedProj(op) || !op->main.AsFusedLinearParam()->act_silu_mul || op->outputIndexes.size() != 1) {
                continue;
            }
            auto pre = matchPreConvertFromConv(idx);
            if (!pre.valid || pre.inputTensor != dispatchOut || pre.hiddenSize != plan->hiddenSize) {
                continue;
            }
            if (fusedGateUpIdx >= 0) {
                return false;
            }
            fusedGateUpIdx = idx;
            fusedGateUpPre = pre;
        }
        if (fusedGateUpIdx < 0) {
            return false;
        }
        int downConvIdx = findSingleConvolutionConsumer(mOps[fusedGateUpIdx]->outputIndexes[0]);
        if (downConvIdx < 0) {
            return false;
        }
        auto downPost = matchPostConvertFromConv(downConvIdx, plan->hiddenSize);
        if (!downPost.valid) {
            return false;
        }
        int sharedTailIdx = singleConsumer(downPost.reshapeOut);
        if (sharedTailIdx < 0) {
            return false;
        }
        int sharedInput = downPost.reshapeOut;
        int sharedMulIdx = -1;
        int sharedGateTensor = -1;
        auto sharedTail = mOps[sharedTailIdx].get();
        if (isBinaryOp(sharedTail, BinaryOpOperation_MUL) && sharedTail->inputIndexes.size() == 2 &&
            sharedTail->outputIndexes.size() == 1) {
            if (sharedTail->main.AsBinaryOp()->activationType != 0 ||
                sharedTail->main.AsBinaryOp()->T != DataType_DT_FLOAT) {
                return false;
            }
            sharedMulIdx = sharedTailIdx;
            sharedGateTensor = sharedTail->inputIndexes[0] == sharedInput ?
                sharedTail->inputIndexes[1] : sharedTail->inputIndexes[0];
            int sigmoidIdx = producerOf(sharedGateTensor);
            auto sigmoid = sigmoidIdx < 0 ? nullptr : mOps[sigmoidIdx].get();
            if (sigmoid == nullptr || sigmoid->type != OpType_UnaryOp ||
                sigmoid->main.AsUnaryOp() == nullptr || sigmoid->main.AsUnaryOp()->opType != UnaryOpOperation_SIGMOID ||
                sigmoid->inputIndexes.size() != 1 || sigmoid->outputIndexes.size() != 1) {
                return false;
            }
            int gateReshapeIdx = producerOf(sigmoid->inputIndexes[0]);
            auto gateReshape = gateReshapeIdx < 0 ? nullptr : mOps[gateReshapeIdx].get();
            if (!isReshape(gateReshape) || gateReshape->inputIndexes.empty()) {
                return false;
            }
            int gateConvertIdx = producerOf(gateReshape->inputIndexes[0]);
            auto gateConvert = gateConvertIdx < 0 ? nullptr : mOps[gateConvertIdx].get();
            if (gateConvert == nullptr || gateConvert->inputIndexes.size() != 1) {
                return false;
            }
            int gateConvIdx = producerOf(gateConvert->inputIndexes[0]);
            if (gateConvIdx < 0 || !isConvolution(mOps[gateConvIdx].get()) ||
                convolutionOutputCount(mOps[gateConvIdx].get()) != 1) {
                return false;
            }
            auto gatePre = matchPreConvertFromConv(gateConvIdx);
            auto gatePost = matchPostConvertFromConv(gateConvIdx, 1);
            if (!gatePre.valid || gatePre.inputTensor != dispatchOut || gatePre.hiddenSize != plan->hiddenSize ||
                !gatePost.valid || gatePost.reshapeOut != sigmoid->inputIndexes[0] ||
                !hasOnlyMoeConsumers(downPost.convOut, {downPost.convertIdx}) ||
                !hasOnlyMoeConsumers(mOps[downPost.convertIdx]->outputIndexes[0], {downPost.reshapeIdx}) ||
                !hasOnlyMoeConsumers(downPost.reshapeOut, {sharedMulIdx})) {
                return false;
            }
            sharedInput = sharedTail->outputIndexes[0];
            sharedTailIdx = singleConsumer(sharedInput);
            if (sharedTailIdx < 0 || !hasOnlyMoeConsumers(sharedInput, {sharedTailIdx})) {
                return false;
            }
            sharedTail = mOps[sharedTailIdx].get();
        }
        if (!isReshape(sharedTail) || sharedTail->inputIndexes.empty() ||
            sharedTail->inputIndexes[0] != sharedInput || sharedTail->outputIndexes.size() != 1) {
            return false;
        }
        int sharedTailOut = sharedTail->outputIndexes[0];
        auto sharedTailConsumers = mConsumers.find(sharedTailOut);
        if (sharedTailConsumers == mConsumers.end() || sharedTailConsumers->second.size() != 1) {
            return false;
        }
        int add2Idx = sharedTailConsumers->second[0];
        auto add2 = mOps[add2Idx].get();
        if (!isBinaryOp(add2, BinaryOpOperation_ADD) || add2->inputIndexes.size() != 2 ||
            add2->outputIndexes.size() != 1 || add2Idx != mergeIdx) {
            return false;
        }
        int routedReshapeOut = add2->inputIndexes[0] == sharedTailOut ? add2->inputIndexes[1] : add2->inputIndexes[0];
        if (routedReshapeOut != routedOut || !hasOnlyMoeConsumers(sharedTailOut, {add2Idx}) ||
            !hasOnlyMoeConsumers(sharedInput, {sharedTailIdx})) {
            return false;
        }
        int add2Out = add2->outputIndexes[0];
        auto add2Consumers = mConsumers.find(add2Out);
        if (add2Consumers == mConsumers.end() || add2Consumers->second.size() != 1) {
            return false;
        }
        int mlpAddIdx = findAddConsumerWithInputs(add2Out, plan->attentionAddOut);
        if (mlpAddIdx < 0 || add2Consumers->second[0] != mlpAddIdx || mGraphOutputs.count(add2Out)) {
            return false;
        }
        plan->moe = MoeStructure::SharedRouted;
        plan->moeSharedTailReshapeIdx = sharedTailIdx;
        plan->moeSharedMulIdx = sharedMulIdx;
        plan->moeSharedGateTensor = sharedGateTensor;
        plan->moeAdd2Idx = add2Idx;
        plan->fusedGateUpIdx = fusedGateUpIdx;
        plan->gatePre = fusedGateUpPre;
        plan->downPost = downPost;
        plan->mlpAddIdx = mlpAddIdx;
        plan->mlpAddOut = mOps[mlpAddIdx]->outputIndexes[0];
        return true;
    }

    bool matchMlpFromPostLayerNorm(HiddenBlockPlan* plan) const {
        return matchDenseMlpFromPostLayerNorm(plan) || matchMoeMlpFromPostLayerNorm(plan);
    }

    bool matchDenseMlpFromPostLayerNorm(HiddenBlockPlan* plan) const {
        int fusedGateUpIdx = -1;
        PreConvertMatch fusedGateUpPre;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (!isFusedProj(op) || !op->main.AsFusedLinearParam()->act_silu_mul || op->outputIndexes.size() != 1) {
                continue;
            }
            auto pre = matchPreConvertFromConv(idx);
            if (!pre.valid || pre.inputTensor != plan->postLnOut || pre.hiddenSize != plan->hiddenSize) {
                continue;
            }
            if (fusedGateUpIdx >= 0) {
                return false;
            }
            fusedGateUpIdx = idx;
            fusedGateUpPre = pre;
        }
        if (fusedGateUpIdx >= 0) {
            int downConvIdx = findSingleConvolutionConsumer(mOps[fusedGateUpIdx]->outputIndexes[0]);
            if (downConvIdx < 0) {
                return false;
            }
            auto downPost = matchPostConvertFromConv(downConvIdx, plan->hiddenSize);
            if (!downPost.valid) {
                return false;
            }
            int mlpNormIdx = -1;
            int mlpAddIdx = findResidualAdd(downPost.reshapeOut, plan->attentionAddOut, &mlpNormIdx);
            if (mlpAddIdx < 0) {
                return false;
            }
            plan->mlpNormIdx = mlpNormIdx;
            plan->fusedGateUpIdx = fusedGateUpIdx;
            plan->gatePre = fusedGateUpPre;
            plan->downPost = downPost;
            plan->mlpAddIdx = mlpAddIdx;
            plan->mlpAddOut = mOps[mlpAddIdx]->outputIndexes[0];
            return true;
        }
        auto preMatches = findPreConvertMatchesFromInput(plan->postLnOut, plan->hiddenSize);
        if (preMatches.empty()) {
            return false;
        }
        int mulSiluIdx = -1;
        PreConvertMatch firstPre;
        PreConvertMatch secondPre;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto op = mOps[idx].get();
            if (op == nullptr || op->type != OpType_BinaryOp || op->main.type != OpParameter_BinaryOp ||
                op->main.AsBinaryOp() == nullptr ||
                (op->main.AsBinaryOp()->opType != BinaryOpOperation_MUL_SILU &&
                 op->main.AsBinaryOp()->opType != BinaryOpOperation_MUL) ||
                op->inputIndexes.size() != 2 || op->outputIndexes.size() != 1) {
                continue;
            }
            int firstConv = producerOf(op->inputIndexes[0]);
            int secondConv = producerOf(op->inputIndexes[1]);
            PreConvertMatch candidateFirst;
            PreConvertMatch candidateSecond;
            if (firstConv < 0 || secondConv < 0 || firstConv == secondConv ||
                !findPreConvertForConv(preMatches, firstConv, &candidateFirst) ||
                !findPreConvertForConv(preMatches, secondConv, &candidateSecond)) {
                continue;
            }
            if (mulSiluIdx >= 0) {
                return false;
            }
            mulSiluIdx = idx;
            firstPre = candidateFirst;
            secondPre = candidateSecond;
        }
        if (mulSiluIdx < 0) {
            return false;
        }
        auto mulSilu = mOps[mulSiluIdx].get();
        int downConvIdx = findSingleConvolutionConsumer(mulSilu->outputIndexes[0]);
        if (downConvIdx < 0) {
            return false;
        }
        auto downPost = matchPostConvertFromConv(downConvIdx, plan->hiddenSize);
        if (!downPost.valid) {
            return false;
        }
        int mlpNormIdx = -1;
        int mlpAddIdx = findResidualAdd(downPost.reshapeOut, plan->attentionAddOut, &mlpNormIdx);
        if (mlpAddIdx < 0) {
            return false;
        }
        plan->mlpNormIdx = mlpNormIdx;
        plan->gatePre = firstPre;
        plan->upPre = secondPre;
        plan->mlpBinaryIdx = mulSiluIdx;
        plan->downPost = downPost;
        plan->mlpAddIdx = mlpAddIdx;
        plan->mlpAddOut = mOps[mlpAddIdx]->outputIndexes[0];
        return true;
    }

    bool matchHiddenBlockFromAttention(int attentionIdx, HiddenBlockPlan* plan) const {
        if (attentionIdx < 0 || attentionIdx >= (int)mOps.size() || plan == nullptr) {
            return false;
        }
        auto attention = mOps[attentionIdx].get();
        if (!supportsAttentionC4(attention) || attention->inputIndexes.size() < 3 ||
            attention->outputIndexes.size() != 1) {
            return false;
        }
        int ropeIdx = ropeBehindNorm(attention->inputIndexes[0]);
        if (ropeIdx < 0 || ropeIdx != ropeBehindNorm(attention->inputIndexes[1])) {
            return false;
        }
        auto rope = mOps[ropeIdx].get();
        if (rope == nullptr || rope->type != OpType_RoPE || rope->inputIndexes.size() < 2) {
            return false;
        }
        int qConvIdx = producerOf(rope->inputIndexes[0]);
        int kConvIdx = producerOf(rope->inputIndexes[1]);
        int vConvIdx = producerOf(attention->inputIndexes[2]);
        if (qConvIdx < 0 || kConvIdx < 0 || vConvIdx < 0) {
            return false;
        }
        auto qPre = matchPreConvertFromConv(qConvIdx);
        auto kPre = matchPreConvertFromConv(kConvIdx);
        auto vPre = matchPreConvertFromConv(vConvIdx);
        if (!qPre.valid || !kPre.valid || !vPre.valid || qPre.inputTensor != kPre.inputTensor ||
            qPre.inputTensor != vPre.inputTensor || qPre.hiddenSize != kPre.hiddenSize ||
            qPre.hiddenSize != vPre.hiddenSize) {
            return false;
        }
        int inputLnIdx = producerOf(qPre.inputTensor);
        if (inputLnIdx < 0) {
            return false;
        }
        auto inputLn = mOps[inputLnIdx].get();
        if (!isLayerNorm(inputLn) || inputLn->inputIndexes.size() != 1 || inputLn->outputIndexes.size() != 1 ||
            inputLn->outputIndexes[0] != qPre.inputTensor) {
            return false;
        }
        int attentionOutput = attention->outputIndexes[0];
        PreConvertMatch gatePre;
        int oConvIdx = findSingleConvolutionConsumer(attentionOutput);
        auto ropeConfig = ropeParam(rope);
        int headGateReshapeIdx = -1;
        if (oConvIdx < 0 && ropeConfig != nullptr) {
            oConvIdx = findHeadGatedOutputProjection(attentionOutput, ropeConfig->num_head * ropeConfig->head_dim,
                                                     &headGateReshapeIdx);
        }
        if (oConvIdx < 0) {
            int mulIdx = singleConsumer(attentionOutput);
            auto mul = mulIdx < 0 ? nullptr : mOps[mulIdx].get();
            if (!isBinaryOp(mul, BinaryOpOperation_MUL) || mul->defaultDimentionFormat != MNN_DATA_FORMAT_NC4HW4 ||
                mul->inputIndexes.size() != 2 || mul->outputIndexes.size() != 1) {
                return false;
            }
            int gateTensor = mul->inputIndexes[0] == attentionOutput ? mul->inputIndexes[1] : mul->inputIndexes[0];
            int gateUnaryIdx = producerOf(gateTensor);
            auto gateUnary = gateUnaryIdx < 0 ? nullptr : mOps[gateUnaryIdx].get();
            if (gateUnary == nullptr || gateUnary->type != OpType_UnaryOp || gateUnary->inputIndexes.size() != 1 ||
                gateUnary->outputIndexes.size() != 1 || gateUnary->defaultDimentionFormat != MNN_DATA_FORMAT_NC4HW4) {
                return false;
            }
            int gateConvIdx = producerOf(gateUnary->inputIndexes[0]);
            gatePre = matchPreConvertFromConv(gateConvIdx);
            if (!gatePre.valid || gatePre.inputTensor != qPre.inputTensor || gatePre.hiddenSize != qPre.hiddenSize) {
                return false;
            }
            oConvIdx = findSingleConvolutionConsumer(mul->outputIndexes[0]);
        }
        if (oConvIdx < 0) {
            return false;
        }
        auto attentionPost = matchPostConvertFromConv(oConvIdx, qPre.hiddenSize);
        if (!attentionPost.valid) {
            return false;
        }
        int blockHidden = inputLn->inputIndexes[0];
        int attentionNormIdx = -1;
        int attentionAddIdx = findResidualAdd(attentionPost.reshapeOut, blockHidden, &attentionNormIdx);
        int attentionAddOut = -1;
        int postLnIdx = -1;
        bool attentionAddFused = false;
        if (attentionAddIdx >= 0) {
            attentionAddOut = mOps[attentionAddIdx]->outputIndexes[0];
            postLnIdx = findLayerNormConsumer(attentionAddOut);
            if (postLnIdx < 0) {
                return false;
            }
        } else {
            postLnIdx = findLayerNormConsumerWithInputs(attentionPost.reshapeOut, blockHidden);
            if (postLnIdx < 0) {
                return false;
            }
            attentionAddFused = true;
            attentionAddOut = mOps[postLnIdx]->outputIndexes[0];
        }

        plan->hiddenSize = qPre.hiddenSize;
        plan->attentionIdx = attentionIdx;
        plan->ropeIdx = ropeIdx;
        plan->headGateReshapeIdx = headGateReshapeIdx;
        plan->blockHidden = blockHidden;
        plan->inputLnIdx = inputLnIdx;
        plan->inputLnOut = qPre.inputTensor;
        plan->attentionPre.push_back(qPre);
        if (kPre.convertIdx != qPre.convertIdx) {
            plan->attentionPre.push_back(kPre);
        }
        if (vPre.convertIdx != qPre.convertIdx && vPre.convertIdx != kPre.convertIdx) {
            plan->attentionPre.push_back(vPre);
        }
        if (gatePre.valid && gatePre.convertIdx != qPre.convertIdx && gatePre.convertIdx != kPre.convertIdx &&
            gatePre.convertIdx != vPre.convertIdx) {
            plan->attentionPre.push_back(gatePre);
        }
        plan->attentionPost = attentionPost;
        plan->attentionAddIdx = attentionAddIdx;
        plan->attentionNormIdx = attentionNormIdx;
        plan->attentionAddOut = attentionAddOut;
        plan->attentionAddFused = attentionAddFused;
        plan->postLnIdx = postLnIdx;
        plan->postLnOut = attentionAddFused ? mOps[postLnIdx]->outputIndexes[1] : mOps[postLnIdx]->outputIndexes[0];
        int blockHiddenProducer = producerOf(blockHidden);
        if (blockHiddenProducer >= 0 && isReshape(mOps[blockHiddenProducer].get()) &&
            !mOps[blockHiddenProducer]->inputIndexes.empty()) {
            plan->blockReshapeIdx = blockHiddenProducer;
            plan->blockInputSource = mOps[blockHiddenProducer]->inputIndexes[0];
        } else {
            plan->blockInputSource = blockHidden;
        }
        return matchMlpFromPostLayerNorm(plan);
    }

    bool matchHiddenBlockFromLinearAttention(int attentionIdx, HiddenBlockPlan* plan) const {
        if (attentionIdx < 0 || attentionIdx >= (int)mOps.size() || plan == nullptr) {
            return false;
        }
        auto attention = mOps[attentionIdx].get();
        if (attention == nullptr || attention->type != OpType_LinearAttention ||
            attention->main.type != OpParameter_LinearAttentionParam ||
            attention->main.AsLinearAttentionParam() == nullptr ||
            attention->outputIndexes.size() != 1) {
            return false;
        }
        auto param = attention->main.AsLinearAttentionParam();
        bool shortConv = param->attn_type == "short_conv";
        bool gatedDelta = param->attn_type == "gated_delta_rule";
        if ((!shortConv && !gatedDelta) ||
            (attention->inputIndexes.size() != 4 && !(shortConv && attention->inputIndexes.size() == 2))) {
            return false;
        }
        int keyDim = param->num_k_heads * param->head_k_dim;
        int valueDim = param->num_v_heads * param->head_v_dim;
        int expectedQKV = shortConv ? 3 * param->head_v_dim : 2 * keyDim + valueDim;
        if (param->num_v_heads <= 0 || param->head_v_dim <= 0 || expectedQKV <= 0) {
            return false;
        }

        int permuteIdx = producerOf(attention->inputIndexes[0]);
        if (permuteIdx < 0) {
            return false;
        }
        auto permute = mOps[permuteIdx].get();
        if (permute == nullptr || permute->type != OpType_Permute || permute->main.type != OpParameter_Permute ||
            permute->main.AsPermute() == nullptr || permute->inputIndexes.size() != 1 ||
            permute->outputIndexes.size() != 1 ||
            !dimsEqual(permute->main.AsPermute()->dims, std::vector<int>{0, 2, 1}) ||
            !sameConsumers(mConsumers, permute->outputIndexes[0], attentionIdx)) {
            return false;
        }
        auto qkvPost = matchLinearPost(permute->inputIndexes[0]);
        if (!qkvPost.valid || qkvPost.channel != expectedQKV ||
            !sameConsumers(mConsumers, qkvPost.reshapeOut, permuteIdx)) {
            return false;
        }
        auto qkvPre = matchPreConvertFromConv(qkvPost.convIdx);
        if (!qkvPre.valid) {
            return false;
        }

        LinearAttentionC4Plan linearPlan;
        linearPlan.shortConv = shortConv;
        linearPlan.attentionIdx = attentionIdx;
        linearPlan.replacements.emplace_back(attention->inputIndexes[0], qkvPost.convOut);
        linearPlan.removeIndexes.insert(permuteIdx);
        linearPlan.removeIndexes.insert(qkvPost.convertIdx);
        linearPlan.removeIndexes.insert(qkvPost.reshapeIdx);

        std::vector<PreConvertMatch> projectionPre = {qkvPre};
        auto appendExpression = [&](const ProjectionExpressionMatch& expression, bool keepChain) -> bool {
            if (!expression.valid) {
                return false;
            }
            auto pre = matchPreConvertFromConv(expression.projection.convIdx);
            if (!pre.valid || pre.inputTensor != qkvPre.inputTensor || pre.hiddenSize != qkvPre.hiddenSize) {
                return false;
            }
            // Members of one fused projection share a single pre Reshape/Convert,
            // so they all resolve to the same match; keep it once.
            bool seen = false;
            for (auto& existing : projectionPre) {
                if (existing.convertIdx == pre.convertIdx) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                projectionPre.push_back(pre);
            }
            linearPlan.replacements.emplace_back(expression.projection.reshapeOut, expression.projection.convOut);
            linearPlan.removeIndexes.insert(expression.projection.convertIdx);
            linearPlan.removeIndexes.insert(expression.projection.reshapeIdx);
            if (keepChain) {
                linearPlan.c4Ops.insert(linearPlan.c4Ops.end(), expression.c4Ops.begin(), expression.c4Ops.end());
                linearPlan.c4Constants.insert(expression.c4Constants.begin(), expression.c4Constants.end());
            } else {
                // The folded GatedRMSNorm absorbs the whole chain.
                linearPlan.removeIndexes.insert(expression.c4Ops.begin(), expression.c4Ops.end());
            }
            return true;
        };

        int outputConvIdx = -1;
        PreConvertMatch outputPre;
        if (shortConv) {
            int outputViewIdx = singleConsumer(attention->outputIndexes[0]);
            if (outputViewIdx < 0 || !isReshape(mOps[outputViewIdx].get()) ||
                mOps[outputViewIdx]->outputIndexes.size() != 1 ||
                !findOutputProjection(mOps[outputViewIdx]->outputIndexes[0], valueDim, &outputPre, &outputConvIdx)) {
                return false;
            }
            linearPlan.outputInputC4 = attention->outputIndexes[0];
            linearPlan.removeIndexes.insert(outputViewIdx);
        } else {
            auto gateExpression =
                matchProjectionExpression(attention->inputIndexes[1], attentionIdx, param->num_v_heads);
            auto betaExpression =
                matchProjectionExpression(attention->inputIndexes[2], attentionIdx, param->num_v_heads);
            if (!appendExpression(gateExpression, true) || !appendExpression(betaExpression, true)) {
                return false;
            }

            int headReshapeIdx = singleConsumer(attention->outputIndexes[0]);
            if (headReshapeIdx < 0 || !isReshape(mOps[headReshapeIdx].get()) ||
                mOps[headReshapeIdx]->outputIndexes.size() != 1) {
                return false;
            }
            linearPlan.c4Ops.push_back(headReshapeIdx);
            int currentTensor = mOps[headReshapeIdx]->outputIndexes[0];
            int currentUser = singleConsumer(currentTensor);
            int gatedSegmentOut = -1;
            int gatedNormIdx = -1;
            // A GatedRMSNorm here collapses Cast/LayerNorm/MUL into one op (kept
            // for models exported before the fold moved into this pass); its
            // second input is z. The tail Reshape into out_proj is unchanged,
            // so only the segment differs from the legacy chain below.
            if (currentUser >= 0 && mOps[currentUser]->type == OpType_GatedRMSNorm &&
                mOps[currentUser]->inputIndexes.size() == 2 && mOps[currentUser]->outputIndexes.size() == 1) {
                gatedNormIdx = currentUser;
                auto zExpression =
                    matchProjectionExpression(mOps[gatedNormIdx]->inputIndexes[1], gatedNormIdx, valueDim);
                if (!appendExpression(zExpression, true)) {
                    return false;
                }
                linearPlan.c4Ops.push_back(gatedNormIdx);
                gatedSegmentOut = mOps[gatedNormIdx]->outputIndexes[0];
            } else {
                std::vector<int> xCasts;
                while (currentUser >= 0 && mOps[currentUser]->type == OpType_Cast &&
                       mOps[currentUser]->inputIndexes.size() == 1 && mOps[currentUser]->outputIndexes.size() == 1) {
                    xCasts.push_back(currentUser);
                    currentTensor = mOps[currentUser]->outputIndexes[0];
                    currentUser = singleConsumer(currentTensor);
                }
                if (currentUser < 0 || !isLayerNorm(mOps[currentUser].get()) ||
                    mOps[currentUser]->inputIndexes.size() != 1 || mOps[currentUser]->outputIndexes.size() != 1) {
                    return false;
                }
                int attentionNormIdx = currentUser;
                int normOutput = mOps[attentionNormIdx]->outputIndexes[0];
                int normBinaryIdx = singleConsumer(normOutput);
                if (normBinaryIdx < 0 || !isBinaryOp(mOps[normBinaryIdx].get(), BinaryOpOperation_MUL) ||
                    mOps[normBinaryIdx]->inputIndexes.size() != 2 || mOps[normBinaryIdx]->outputIndexes.size() != 1) {
                    return false;
                }
                int zTensor = mOps[normBinaryIdx]->inputIndexes[0] == normOutput ? mOps[normBinaryIdx]->inputIndexes[1]
                                                                                 : mOps[normBinaryIdx]->inputIndexes[0];
                auto zExpression = matchProjectionExpression(zTensor, normBinaryIdx, valueDim);
                gatedSegmentOut = mOps[normBinaryIdx]->outputIndexes[0];
                if (canFoldGatedNorm(attentionNormIdx, zExpression, param->head_v_dim)) {
                    // Fold the spelled-out RMSNorm(x)*silu(z) segment into one
                    // GatedRMSNorm: the LayerNorm op is morphed in the apply
                    // phase, the Cast/SILU/Reshape glue and the MUL disappear.
                    if (!appendExpression(zExpression, false)) {
                        return false;
                    }
                    gatedNormIdx = attentionNormIdx;
                    linearPlan.gatedNormConstructIdx = attentionNormIdx;
                    linearPlan.gatedNormX = mOps[headReshapeIdx]->outputIndexes[0];
                    linearPlan.gatedNormZ = zExpression.projection.reshapeOut;
                    linearPlan.gatedNormOut = gatedSegmentOut;
                    linearPlan.removeIndexes.insert(xCasts.begin(), xCasts.end());
                    linearPlan.removeIndexes.insert(normBinaryIdx);
                    linearPlan.c4Ops.push_back(attentionNormIdx);
                } else {
                    if (!appendExpression(zExpression, true)) {
                        return false;
                    }
                    linearPlan.c4Ops.insert(linearPlan.c4Ops.end(), xCasts.begin(), xCasts.end());
                    linearPlan.c4Ops.push_back(attentionNormIdx);
                    linearPlan.c4Ops.push_back(normBinaryIdx);
                }
            }

            int finalReshapeIdx = singleConsumer(gatedSegmentOut);
            if (finalReshapeIdx < 0 || !isReshape(mOps[finalReshapeIdx].get()) ||
                mOps[finalReshapeIdx]->outputIndexes.size() != 1 ||
                !findOutputProjection(mOps[finalReshapeIdx]->outputIndexes[0], valueDim, &outputPre, &outputConvIdx)) {
                return false;
            }
            if (gatedNormIdx >= 0) {
                // The fused kernel's index math already absorbs both C4 repacks,
                // so the bracketing reshapes are identity copies: feed the op
                // straight from LinearAttention and out_proj straight from it.
                linearPlan.replacements.emplace_back(mOps[headReshapeIdx]->outputIndexes[0],
                                                     attention->outputIndexes[0]);
                linearPlan.removeIndexes.insert(headReshapeIdx);
                linearPlan.removeIndexes.insert(finalReshapeIdx);
                linearPlan.c4Ops.erase(std::remove(linearPlan.c4Ops.begin(), linearPlan.c4Ops.end(), headReshapeIdx),
                                       linearPlan.c4Ops.end());
                linearPlan.finalReshapeIdx = -1;
                linearPlan.finalValueDim = valueDim;
                linearPlan.outputInputC4 = gatedSegmentOut;
            } else {
                linearPlan.finalReshapeIdx = finalReshapeIdx;
                linearPlan.finalValueDim = valueDim;
                linearPlan.outputInputC4 = mOps[finalReshapeIdx]->outputIndexes[0];
                linearPlan.c4Ops.push_back(finalReshapeIdx);
            }
        }

        if (outputConvIdx < 0 || !outputPre.valid) {
            return false;
        }
        linearPlan.outputConvIdx = outputConvIdx;
        linearPlan.outputPreConvertOut = outputPre.convertOut;
        linearPlan.removeIndexes.insert(outputPre.reshapeIdx);
        linearPlan.removeIndexes.insert(outputPre.convertIdx);

        auto attentionPost = matchPostConvertFromConv(outputConvIdx, qkvPre.hiddenSize);
        if (!attentionPost.valid) {
            return false;
        }
        int inputLnIdx = producerOf(qkvPre.inputTensor);
        if (inputLnIdx < 0) {
            return false;
        }
        auto inputLn = mOps[inputLnIdx].get();
        if (!isLayerNorm(inputLn) || inputLn->inputIndexes.size() != 1 || inputLn->outputIndexes.size() != 1 ||
            inputLn->outputIndexes[0] != qkvPre.inputTensor) {
            return false;
        }

        int blockHidden = inputLn->inputIndexes[0];
        int attentionNormIdx = -1;
        int attentionAddIdx = findResidualAdd(attentionPost.reshapeOut, blockHidden, &attentionNormIdx);
        int attentionAddOut = -1;
        int postLnIdx = -1;
        bool attentionAddFused = false;
        if (attentionAddIdx >= 0) {
            attentionAddOut = mOps[attentionAddIdx]->outputIndexes[0];
            postLnIdx = findLayerNormConsumer(attentionAddOut);
            if (postLnIdx < 0) {
                return false;
            }
        } else {
            postLnIdx = findLayerNormConsumerWithInputs(attentionPost.reshapeOut, blockHidden);
            if (postLnIdx < 0) {
                return false;
            }
            attentionAddFused = true;
            attentionAddOut = mOps[postLnIdx]->outputIndexes[0];
        }

        linearPlan.valid = true;
        plan->hiddenSize = qkvPre.hiddenSize;
        plan->blockHidden = blockHidden;
        plan->inputLnIdx = inputLnIdx;
        plan->inputLnOut = qkvPre.inputTensor;
        plan->attentionPre = projectionPre;
        plan->attentionPost = attentionPost;
        plan->attentionAddIdx = attentionAddIdx;
        plan->attentionNormIdx = attentionNormIdx;
        plan->attentionAddOut = attentionAddOut;
        plan->attentionAddFused = attentionAddFused;
        plan->postLnIdx = postLnIdx;
        plan->postLnOut = attentionAddFused ? mOps[postLnIdx]->outputIndexes[1] : mOps[postLnIdx]->outputIndexes[0];
        plan->linearAttention = linearPlan;
        int blockHiddenProducer = producerOf(blockHidden);
        if (blockHiddenProducer >= 0 && isReshape(mOps[blockHiddenProducer].get()) &&
            !mOps[blockHiddenProducer]->inputIndexes.empty()) {
            plan->blockReshapeIdx = blockHiddenProducer;
            plan->blockInputSource = mOps[blockHiddenProducer]->inputIndexes[0];
        } else {
            plan->blockInputSource = blockHidden;
        }
        return matchMlpFromPostLayerNorm(plan);
    }

    bool canLinkHiddenBlocks(const HiddenBlockPlan& current, const HiddenBlockPlan& next) const {
        if (current.mlpAddOut != next.blockInputSource || current.hiddenSize != next.hiddenSize) {
            return false;
        }
        if (mGraphOutputs.find(current.mlpAddOut) != mGraphOutputs.end()) {
            return false;
        }
        std::set<int> allowedConsumers;
        if (next.blockReshapeIdx >= 0) {
            allowedConsumers.insert(next.blockReshapeIdx);
        } else {
            allowedConsumers.insert(next.inputLnIdx);
            allowedConsumers.insert(next.attentionAddFused ? next.postLnIdx : next.attentionAddIdx);
        }
        auto consumers = mConsumers.find(current.mlpAddOut);
        if (consumers == mConsumers.end() || consumers->second.empty()) {
            return false;
        }
        for (int consumer : consumers->second) {
            if (allowedConsumers.find(consumer) == allowedConsumers.end()) {
                return false;
            }
        }
        return true;
    }

    bool buildHiddenBlockRegions(std::vector<std::vector<HiddenBlockPlan>>* regions) const {
        if (regions == nullptr) {
            return false;
        }
        std::vector<HiddenBlockPlan> candidates;
        int attentionCount = 0;
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            if (mOps[idx] != nullptr &&
                (supportsAttentionC4(mOps[idx].get()) || mOps[idx]->type == OpType_LinearAttention)) {
                attentionCount++;
            }
            HiddenBlockPlan plan;
            if (!matchHiddenBlockFromAttention(idx, &plan) && !matchHiddenBlockFromLinearAttention(idx, &plan)) {
                continue;
            }
            candidates.push_back(plan);
        }
        // Unmatched blocks keep their per-layer convert/reshape chains and split the region into
        // runs (-6% end-to-end on Qwen3-0.6B when a graph change broke the matcher), so make it loud.
        if (attentionCount > 0 && (int)candidates.size() < attentionCount) {
            MNN_PRINT("FuseTransformerC4: hidden-state C4 region matched only %d / %d attention blocks - %s, "
                      "expect slower inference\n",
                      (int)candidates.size(), attentionCount,
                      candidates.empty() ? "region fusion skipped" : "unmatched blocks stay outside the region");
        }
        if (candidates.empty()) {
            return false;
        }
        int count = (int)candidates.size();
        std::vector<int> previous(count, -1);
        std::vector<int> next(count, -1);
        std::vector<bool> valid(count, true);
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < count; ++j) {
                if (i == j || !canLinkHiddenBlocks(candidates[i], candidates[j])) {
                    continue;
                }
                if (next[i] >= 0 || previous[j] >= 0) {
                    valid[i] = false;
                    valid[j] = false;
                    if (next[i] >= 0) {
                        valid[next[i]] = false;
                    }
                    if (previous[j] >= 0) {
                        valid[previous[j]] = false;
                    }
                    continue;
                }
                next[i] = j;
                previous[j] = i;
            }
        }

        std::vector<bool> visited(count, false);
        for (int i = 0; i < count; ++i) {
            if (!valid[i] || visited[i]) {
                continue;
            }
            int prev = previous[i];
            if (prev >= 0 && valid[prev] && candidates[prev].hiddenSize == candidates[i].hiddenSize) {
                continue;
            }
            if (candidates[i].hiddenSize <= 0 || candidates[i].hiddenSize % 4 != 0) {
                continue;
            }
            std::vector<HiddenBlockPlan> region;
            int current = i;
            while (current >= 0 && valid[current] && !visited[current] &&
                   candidates[current].hiddenSize == candidates[i].hiddenSize) {
                visited[current] = true;
                candidates[current].blockIdx = (int)region.size();
                region.push_back(candidates[current]);
                int nextIndex = next[current];
                if (nextIndex >= 0 && candidates[nextIndex].hiddenSize != candidates[i].hiddenSize) {
                    break;
                }
                current = nextIndex;
            }
            if (!region.empty()) {
                regions->emplace_back(std::move(region));
            }
        }
        return !regions->empty();
    }

    struct C4TailPlan {
        bool useC4Tail;
        int finalSliceIdx;
        int finalLayerNormIdx;
        int lmHeadPreReshapeIdx;
        int lmHeadPreConvertIdx;
        int lmHeadConvIdx;
        int constAxis0;
        C4TailPlan()
            : useC4Tail(false),
              finalSliceIdx(-1),
              finalLayerNormIdx(-1),
              lmHeadPreReshapeIdx(-1),
              lmHeadPreConvertIdx(-1),
              lmHeadConvIdx(-1),
              constAxis0(-1) {}
    };

    C4TailPlan matchC4Tail(int tensor) const {
        C4TailPlan plan;
        if (mGraphOutputs.find(tensor) != mGraphOutputs.end()) {
            return plan;
        }
        plan.finalSliceIdx = findSliceConsumer(tensor);
        plan.constAxis0 = findConstIntTensor(0);
        if (plan.finalSliceIdx < 0 || plan.constAxis0 < 0) {
            return plan;
        }
        auto finalSlice = mOps[plan.finalSliceIdx].get();
        if (finalSlice->outputIndexes.size() != 1 || finalSlice->inputIndexes.size() != 5) {
            return plan;
        }
        auto sliceParam = finalSlice->main.AsStridedSliceParam();
        auto axes = constInt32s(finalSlice->inputIndexes[3]);
        auto steps = constInt32s(finalSlice->inputIndexes[4]);
        if (sliceParam == nullptr || sliceParam->fromType != 1 || axes.size() != 1 || axes[0] != 1 ||
            steps.size() != 1 || steps[0] != 1) {
            return plan;
        }
        auto finalLayerNormUsers = mConsumers.find(finalSlice->outputIndexes[0]);
        if (finalLayerNormUsers == mConsumers.end() || finalLayerNormUsers->second.size() != 1) {
            return plan;
        }
        plan.finalLayerNormIdx = finalLayerNormUsers->second[0];
        auto finalLayerNorm = mOps[plan.finalLayerNormIdx].get();
        if (!isLayerNorm(finalLayerNorm) || finalLayerNorm->outputIndexes.size() != 1 ||
            mGraphOutputs.count(finalLayerNorm->outputIndexes[0]) ||
            mGraphOutputs.count(finalSlice->outputIndexes[0])) {
            return plan;
        }
        auto preReshapeUsers = mConsumers.find(finalLayerNorm->outputIndexes[0]);
        if (preReshapeUsers == mConsumers.end() || preReshapeUsers->second.size() != 1) {
            return plan;
        }
        plan.lmHeadPreReshapeIdx = preReshapeUsers->second[0];
        auto preReshape = mOps[plan.lmHeadPreReshapeIdx].get();
        if (!isReshape(preReshape) || preReshape->outputIndexes.size() != 1) {
            return plan;
        }
        auto preConvertUsers = mConsumers.find(preReshape->outputIndexes[0]);
        if (preConvertUsers == mConsumers.end() || preConvertUsers->second.size() != 1) {
            return plan;
        }
        plan.lmHeadPreConvertIdx = preConvertUsers->second[0];
        auto preConvert = mOps[plan.lmHeadPreConvertIdx].get();
        if (!isConvert(preConvert, MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4) ||
            preConvert->outputIndexes.size() != 1) {
            return plan;
        }
        auto lmHeadUsers = mConsumers.find(preConvert->outputIndexes[0]);
        if (lmHeadUsers == mConsumers.end() || lmHeadUsers->second.size() != 1 ||
            !isConvolution(mOps[lmHeadUsers->second[0]].get())) {
            return plan;
        }
        plan.lmHeadConvIdx = lmHeadUsers->second[0];
        plan.useC4Tail = true;
        return plan;
    }

    void fuseMoeDown(const HiddenBlockPlan& plan, int output,
                     std::map<int, std::vector<std::unique_ptr<OpT>>>& insertAfter,
                     std::set<int>& removeIndexes) {
        auto down = mOps[plan.moeDownIndexedIdx].get();
        const bool raw = plan.moeProbsTensor >= 0;
        int weights = raw ? plan.moeProbsTensor : plan.moeWeightsTensor;
        down->inputIndexes.push_back(weights);
        auto param = down->main.AsIndexedLinearParam();
        param->routeWeight = raw ? 2 : 1;
        if (raw) {
            param->routeEps = plan.moeRouteEps;
            param->routeScale = plan.moeRouteScale;
            for (int idx : {plan.moeRwUnsqueezeIdx, plan.moeRwWeightsReshapeIdx, plan.moeRwScaleMulIdx,
                            plan.moeRwDivIdx, plan.moeRwEpsAddIdx, plan.moeRwSumIdx, plan.moeRwGatherIdx,
                            plan.moeRwCastIdx}) {
                if (idx >= 0) {
                    removeIndexes.insert(idx);
                }
            }
        }
        down->outputIndexes = {output};
        int position = std::max(plan.moeDownIndexedIdx, producerOf(weights));
        if (position != plan.moeDownIndexedIdx) {
            insertAfter[position].push_back(cloneOp(down));
            removeIndexes.insert(plan.moeDownIndexedIdx);
        }
        removeIndexes.insert(plan.moeRwMulIdx);
        removeIndexes.insert(plan.moeRwReduceIdx);
    }

    bool fuseHiddenStateC4Regions() {
        rebuildMaps();
        std::vector<std::vector<HiddenBlockPlan>> regions;
        if (!buildHiddenBlockRegions(&regions)) {
            return false;
        }

        std::map<int, std::vector<std::unique_ptr<OpT>>> insertBefore;
        std::map<int, std::vector<std::unique_ptr<OpT>>> insertAfter;
        std::set<int> removeIndexes;
        for (auto& plans : regions) {
            int hiddenSize = plans[0].hiddenSize;
            int firstHidden = plans[0].blockHidden;
            int firstLayerNormIdx = plans[0].inputLnIdx;
            auto tailPlan = matchC4Tail(plans.back().mlpAddOut);

            int initialReshape = buildUniqueTensor("FuseTransformerC4_region_pre_reshape");
            int initialC4 = buildUniqueTensor("FuseTransformerC4_region_pre_convert");
            insertBefore[firstLayerNormIdx].push_back(
                makeReshape(mTensors[initialReshape], firstHidden, initialReshape, {-1, hiddenSize, 1, 1}));
            insertBefore[firstLayerNormIdx].push_back(makeConvert(mTensors[initialC4], initialReshape, initialC4,
                                                                  MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4));

            int currentC4 = initialC4;
            for (auto& plan : plans) {
                auto inputLayerNorm = mOps[plan.inputLnIdx].get();
                inputLayerNorm->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                replaceInput(plan.inputLnIdx, plan.blockHidden, currentC4);
                if (plan.blockIdx > 0 && plan.blockReshapeIdx >= 0) {
                    removeIndexes.insert(plan.blockReshapeIdx);
                }
                if (plan.headGateReshapeIdx >= 0) {
                    // Its runtime shape is read from the input norm output, which is now C4.
                    auto rope = ropeParam(mOps[plan.ropeIdx].get());
                    auto viewBack = mOps[plan.headGateReshapeIdx].get();
                    viewBack->inputIndexes.resize(1);
                    viewBack->main.AsReshape()->dims = {1, -1, rope->num_head * rope->head_dim};
                }
                for (auto& pre : plan.attentionPre) {
                    for (int convIdx : pre.convUsers) {
                        replaceInput(convIdx, pre.convertOut, plan.inputLnOut);
                    }
                    removeIndexes.insert(pre.reshapeIdx);
                    removeIndexes.insert(pre.convertIdx);
                }

                if (plan.linearAttention.valid) {
                    auto& linear = plan.linearAttention;
                    auto linearAttention = mOps[linear.attentionIdx].get();
                    linearAttention->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                    if (linear.gatedNormConstructIdx >= 0) {
                        // Morph the matched RMSNorm into the GatedRMSNorm op (the
                        // LayerNorm parameter travels as-is, gamma inline or
                        // external) before the replacements below rewire x/z to
                        // the C4 attention output and the raw projection output.
                        auto gatedNorm = mOps[linear.gatedNormConstructIdx].get();
                        gatedNorm->type = OpType_GatedRMSNorm;
                        gatedNorm->inputIndexes = {linear.gatedNormX, linear.gatedNormZ};
                        gatedNorm->outputIndexes = {linear.gatedNormOut};
                    }
                    for (auto& replacement : linear.replacements) {
                        for (int opIdx = 0; opIdx < (int)mOps.size(); ++opIdx) {
                            replaceInput(opIdx, replacement.oldTensor, replacement.newTensor);
                        }
                    }
                    for (int opIdx : linear.c4Ops) {
                        if (opIdx >= 0 && opIdx < (int)mOps.size()) {
                            mOps[opIdx]->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                        }
                    }
                    for (auto& constant : linear.c4Constants) {
                        auto constOp = mOps[constant.first].get();
                        if (constOp == nullptr || constOp->main.type != OpParameter_Blob ||
                            constOp->main.AsBlob() == nullptr) {
                            continue;
                        }
                        auto blob = constOp->main.AsBlob();
                        blob->dims = {1, constant.second, 1, 1};
                        blob->dataFormat = MNN_DATA_FORMAT_NC4HW4;
                        constOp->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                    }
                    if (linear.finalReshapeIdx >= 0) {
                        auto finalReshape = mOps[linear.finalReshapeIdx].get();
                        finalReshape->inputIndexes.resize(1);
                        finalReshape->main.AsReshape()->dims = {-1, linear.finalValueDim, 1, 1};
                        finalReshape->main.AsReshape()->dimType = MNN_DATA_FORMAT_NCHW;
                        finalReshape->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                    }
                    replaceInput(linear.outputConvIdx, linear.outputPreConvertOut, linear.outputInputC4);
                    removeIndexes.insert(linear.removeIndexes.begin(), linear.removeIndexes.end());
                }

                int attentionC4 = plan.attentionPost.convOut;
                if (plan.attentionNormIdx >= 0) {
                    auto norm = mOps[plan.attentionNormIdx].get();
                    norm->inputIndexes = {attentionC4};
                    norm->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                    attentionC4 = norm->outputIndexes[0];
                }
                if (plan.attentionAddFused) {
                    auto& layerNormInputs = mOps[plan.postLnIdx]->inputIndexes;
                    layerNormInputs = {currentC4, attentionC4};
                } else {
                    auto attentionAdd = mOps[plan.attentionAddIdx].get();
                    attentionAdd->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                    replaceInput(plan.attentionAddIdx, plan.blockHidden, currentC4);
                    replaceInput(plan.attentionAddIdx, plan.attentionPost.reshapeOut, attentionC4);
                    auto& addInputs = attentionAdd->inputIndexes;
                    if (addInputs.size() != 2 || addInputs[0] != currentC4) {
                        addInputs = {currentC4, attentionC4};
                    }
                }
                mOps[plan.postLnIdx]->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                removeIndexes.insert(plan.attentionPost.convertIdx);
                removeIndexes.insert(plan.attentionPost.reshapeIdx);

                for (int convIdx : plan.gatePre.convUsers) {
                    replaceInput(convIdx, plan.gatePre.convertOut, plan.postLnOut);
                }
                removeIndexes.insert(plan.gatePre.reshapeIdx);
                removeIndexes.insert(plan.gatePre.convertIdx);
                if (plan.moe == MoeStructure::None && plan.fusedGateUpIdx < 0) {
                    for (int convIdx : plan.upPre.convUsers) {
                        replaceInput(convIdx, plan.upPre.convertOut, plan.postLnOut);
                    }
                    removeIndexes.insert(plan.upPre.reshapeIdx);
                    removeIndexes.insert(plan.upPre.convertIdx);
                }

                if (plan.mlpBinaryIdx >= 0) {
                    mOps[plan.mlpBinaryIdx]->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                }
                if (plan.moe != MoeStructure::None) {
                    int dispatchOut = mOps[plan.moeDispatchReshapeIdx]->outputIndexes[0];
                    replaceInput(plan.moeGateUpIndexedIdx, dispatchOut, plan.postLnOut);
                    bool keepDispatch = mGraphOutputs.count(dispatchOut) != 0;
                    for (int idx : mConsumers[dispatchOut]) {
                        if (!removeIndexes.count(idx) &&
                            std::find(mOps[idx]->inputIndexes.begin(), mOps[idx]->inputIndexes.end(), dispatchOut) !=
                                mOps[idx]->inputIndexes.end()) {
                            keepDispatch = true;
                        }
                    }
                    if (!keepDispatch) {
                        removeIndexes.insert(plan.moeDispatchReshapeIdx);
                    }
                    bool keepPlain = mGraphOutputs.count(plan.postLnOut) != 0;
                    for (int idx : mConsumers[plan.postLnOut]) {
                        keepPlain |= !removeIndexes.count(idx);
                    }
                    if (keepPlain) {
                        int postC4 = buildUniqueTensor("FuseTransformerC4_moe_post_norm_c4");
                        int postPlain4 = buildUniqueTensor("FuseTransformerC4_moe_post_norm_plain");
                        for (auto& output : mOps[plan.postLnIdx]->outputIndexes) {
                            if (output == plan.postLnOut) {
                                output = postC4;
                            }
                        }
                        replaceInput(plan.moeGateUpIndexedIdx, plan.postLnOut, postC4);
                        for (int idx : plan.gatePre.convUsers) {
                            replaceInput(idx, plan.postLnOut, postC4);
                        }
                        insertAfter[plan.postLnIdx].push_back(makeConvert(mTensors[postPlain4], postC4, postPlain4,
                                                                         MNN_DATA_FORMAT_NC4HW4, MNN_DATA_FORMAT_NCHW));
                        insertAfter[plan.postLnIdx].push_back(makeReshape(mTensors[plan.postLnOut], postPlain4,
                                                                     plan.postLnOut, {1, -1, plan.hiddenSize}));
                    }

                    int downC4 = buildUniqueTensor("FuseTransformerC4_moe_down_c4");
                    fuseMoeDown(plan, downC4, insertAfter, removeIndexes);

                    int mlpOut = downC4;
                    if (plan.moe == MoeStructure::SharedRouted) {
                        if (plan.moeSharedMulIdx >= 0) {
                            int gatePlain = buildUniqueTensor("FuseTransformerC4_shared_gate_reshape");
                            int gateC4 = buildUniqueTensor("FuseTransformerC4_shared_gate_c4");
                            auto& inserts = insertBefore[plan.moeSharedMulIdx];
                            inserts.push_back(makeReshape(mTensors[gatePlain], plan.moeSharedGateTensor,
                                                          gatePlain, {-1, 1, 1, 1}));
                            inserts.push_back(makeConvert(mTensors[gateC4], gatePlain, gateC4,
                                                          MNN_DATA_FORMAT_NCHW, MNN_DATA_FORMAT_NC4HW4));
                            auto down = mOps[plan.downPost.convIdx].get();
                            std::unique_ptr<OpT> fused(new OpT);
                            fused->name = down->name;
                            fused->type = OpType_FusedLinear;
                            fused->main.type = OpParameter_FusedLinearParam;
                            auto param = new FusedLinearParamT;
                            param->row_mul = true;
                            auto copied = cloneOp(down);
                            param->convs.emplace_back(copied->main.AsConvolution2D());
                            copied->main.value = nullptr;
                            fused->main.value = param;
                            fused->inputIndexes = {down->inputIndexes[0], gateC4};
                            fused->outputIndexes = {plan.downPost.convOut};
                            fused->externalPath = down->externalPath;
                            fused->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                            inserts.emplace_back(std::move(fused));
                            removeIndexes.insert(plan.downPost.convIdx);
                            removeIndexes.insert(plan.moeSharedMulIdx);
                        }
                        auto add2 = mOps[plan.moeAdd2Idx].get();
                        add2->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                        add2->inputIndexes = {plan.downPost.convOut, downC4};
                        mlpOut = add2->outputIndexes[0];
                        removeIndexes.insert(plan.moeSharedTailReshapeIdx);
                        removeIndexes.insert(plan.downPost.convertIdx);
                        removeIndexes.insert(plan.downPost.reshapeIdx);
                    }

                    auto mlpAdd = mOps[plan.mlpAddIdx].get();
                    mlpAdd->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                    mlpAdd->inputIndexes = {plan.attentionAddOut, mlpOut};
                    removeIndexes.insert(plan.moeRwMulIdx);
                    removeIndexes.insert(plan.moeRwReduceIdx);
                    removeIndexes.insert(plan.moeRoutedReshapeIdx);
                } else {
                    int mlpC4 = plan.downPost.convOut;
                    if (plan.mlpNormIdx >= 0) {
                        auto norm = mOps[plan.mlpNormIdx].get();
                        norm->inputIndexes = {mlpC4};
                        norm->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                        mlpC4 = norm->outputIndexes[0];
                    }
                    auto mlpAdd = mOps[plan.mlpAddIdx].get();
                    mlpAdd->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                    replaceInput(plan.mlpAddIdx, plan.downPost.reshapeOut, mlpC4);
                    auto& addInputs = mlpAdd->inputIndexes;
                    if (addInputs.size() != 2 || addInputs[0] != plan.attentionAddOut) {
                        addInputs = {plan.attentionAddOut, mlpC4};
                    }
                    removeIndexes.insert(plan.downPost.convertIdx);
                    removeIndexes.insert(plan.downPost.reshapeIdx);
                }
                currentC4 = plan.mlpAddOut;
            }

            if (tailPlan.useC4Tail) {
                auto finalLayerNorm = mOps[tailPlan.finalLayerNormIdx].get();
                auto lmHeadPreConvert = mOps[tailPlan.lmHeadPreConvertIdx].get();
                mOps[tailPlan.finalSliceIdx]->inputIndexes[0] = currentC4;
                mOps[tailPlan.finalSliceIdx]->inputIndexes[3] = tailPlan.constAxis0;
                mOps[tailPlan.finalSliceIdx]->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                finalLayerNorm->defaultDimentionFormat = MNN_DATA_FORMAT_NC4HW4;
                replaceInput(tailPlan.lmHeadConvIdx, lmHeadPreConvert->outputIndexes[0],
                             finalLayerNorm->outputIndexes[0]);
                removeIndexes.insert(tailPlan.lmHeadPreReshapeIdx);
                removeIndexes.insert(tailPlan.lmHeadPreConvertIdx);
                continue;
            }

            auto& lastPlan = plans.back();
            int plainOutput = lastPlan.mlpAddOut;
            int c4Output = buildUniqueTensor("FuseTransformerC4_region_output");
            auto& mlpOutputs = mOps[lastPlan.mlpAddIdx]->outputIndexes;
            for (auto& output : mlpOutputs) {
                if (output == plainOutput) {
                    output = c4Output;
                }
            }
            int finalNchw4 = buildUniqueTensor("FuseTransformerC4_region_post_convert");
            insertAfter[lastPlan.mlpAddIdx].push_back(
                makeConvert(mTensors[finalNchw4], c4Output, finalNchw4, MNN_DATA_FORMAT_NC4HW4, MNN_DATA_FORMAT_NCHW));
            auto postReshape =
                makeReshape(mTensors[c4Output] + "_post_reshape", finalNchw4, plainOutput, {1, -1, hiddenSize});
            postReshape->defaultDimentionFormat = MNN_DATA_FORMAT_NHWC;
            insertAfter[lastPlan.mlpAddIdx].push_back(std::move(postReshape));
        }

        std::vector<std::unique_ptr<OpT>> newOps;
        newOps.reserve(mOps.size() + regions.size() * 4);
        for (int idx = 0; idx < (int)mOps.size(); ++idx) {
            auto beforeIter = insertBefore.find(idx);
            if (beforeIter != insertBefore.end()) {
                for (auto& insertOp : beforeIter->second) {
                    newOps.emplace_back(std::move(insertOp));
                }
            }
            if (removeIndexes.find(idx) == removeIndexes.end()) {
                newOps.emplace_back(std::move(mOps[idx]));
            }
            auto afterIter = insertAfter.find(idx);
            if (afterIter != insertAfter.end()) {
                for (auto& insertOp : afterIter->second) {
                    newOps.emplace_back(std::move(insertOp));
                }
            }
        }
        mOps.swap(newOps);
        return true;
    }

    bool validateOptimizedGraph() {
        rebuildMaps();
        // Producer-before-consumer. The fusions re-home producer slots — the LN
        // fold in particular moves the residual-sum output forward onto the
        // fused projection — so a consumer left between the old and new slot
        // reads a tensor written later. Requiring every input to be defined
        // already also catches inputs that lost their producer entirely.
        std::vector<bool> defined(mTensors.size(), false);
        for (auto& opPtr : mOps) {
            auto op = opPtr.get();
            if (op == nullptr) {
                return false;
            }
            for (int input : op->inputIndexes) {
                if (input < 0) {
                    continue; // absent optional input
                }
                if (input >= (int)mTensors.size() || !defined[input]) {
                    return false;
                }
            }
            for (int output : op->outputIndexes) {
                if (output < 0 || output >= (int)mTensors.size()) {
                    return false;
                }
                defined[output] = true;
            }
        }
        std::vector<int> producerCount(mTensors.size(), 0);
        for (auto& opPtr : mOps) {
            auto op = opPtr.get();
            if (op == nullptr) {
                return false;
            }
            for (int input : op->inputIndexes) {
                if (input >= (int)mTensors.size()) {
                    return false;
                }
            }
            for (int output : op->outputIndexes) {
                if (output < 0 || output >= (int)mTensors.size() || ++producerCount[output] != 1) {
                    return false;
                }
            }

            auto param = ropeParam(op);
            if (param != nullptr) {
                if (op->inputIndexes.size() < 2 || param->num_head <= 0 || param->kv_num_head <= 0 ||
                    param->head_dim <= 0 || param->rope_cut_head_dim <= 0 ||
                    param->rope_cut_head_dim > param->head_dim || param->rope_cut_head_dim % 2 != 0) {
                    return false;
                }
                auto normGammaOk = [param](const std::unique_ptr<LayerNormT>& norm) {
                    if (norm == nullptr) {
                        return true;
                    }
                    if ((int)norm->gamma.size() == param->head_dim) {
                        return true;
                    }
                    return norm->gamma.empty() && norm->useRMSNorm;
                };
                if (!normGammaOk(param->q_norm) || !normGammaOk(param->k_norm)) {
                    return false;
                }
                if (!isPackedRoPEInput(op->inputIndexes[0], param->num_head * param->head_dim) ||
                    !isPackedRoPEInput(op->inputIndexes[1], param->kv_num_head * param->head_dim)) {
                    return false;
                }
            }

            if (op->type == OpType_Attention && op->main.type == OpParameter_AttentionParam &&
                op->main.AsAttentionParam() != nullptr) {
                auto param = op->main.AsAttentionParam();
                if (op->outputIndexes.size() != 1) {
                    return false;
                }
                if (!param->output_c4) {
                    continue;
                }
                auto consumers = mConsumers.find(op->outputIndexes[0]);
                if (consumers == mConsumers.end() || consumers->second.empty()) {
                    return false;
                }
                for (int consumer : consumers->second) {
                    auto user = mOps[consumer].get();
                    bool gatedOutput = isBinaryOp(user, BinaryOpOperation_MUL) &&
                                       user->defaultDimentionFormat == MNN_DATA_FORMAT_NC4HW4;
                    if (!isConvolution(user) && !gatedOutput) {
                        return false;
                    }
                }
            }
        }
        for (int output : mGraphOutputs) {
            if (output < 0 || output >= (int)producerCount.size() || producerCount[output] != 1) {
                return false;
            }
        }
        return true;
    }
};

} // namespace

class FuseTransformerC4 : public PostConverter {
public:
    virtual bool onExecute(std::unique_ptr<MNN::NetT>& net) const override {
        if (net == nullptr) {
            return true;
        }
        // Read once here rather than per graph: the subgraphs below must honour
        // the same switches as the main graph, or --transformerFuseGateUpProj=0
        // (which lora_split relies on) would still fuse inside MoE expert
        // subgraphs, whose bodies are exactly the SwiGLU gate/up pattern.
        auto config = Global<modelConfig>::Get();
        const bool fuseQkvProj = config == nullptr || config->transformerFuseQkvProj;
        const bool fuseGateUpProj = config == nullptr || config->transformerFuseGateUpProj;
        const bool fuseLnProj = config == nullptr || config->transformerFuseLnProj;
        std::set<int> mainOutputs;
        bool validOutputNames = true;
        for (auto& outputName : net->outputName) {
            int outputIndex = -1;
            for (int i = 0; i < (int)net->tensorName.size(); ++i) {
                if (net->tensorName[i] == outputName) {
                    if (outputIndex >= 0) {
                        validOutputNames = false;
                        break;
                    }
                    outputIndex = i;
                }
            }
            if (outputIndex < 0) {
                validOutputNames = false;
            } else {
                mainOutputs.insert(outputIndex);
            }
        }
        if (validOutputNames) {
            TransformerC4Graph mainGraph(net->oplists, net->tensorName, mainOutputs, fuseQkvProj, fuseGateUpProj,
                                         fuseLnProj);
            mainGraph.run();
        }
        for (auto& subgraph : net->subgraphs) {
            if (subgraph == nullptr) {
                continue;
            }
            std::set<int> subgraphOutputs(subgraph->outputs.begin(), subgraph->outputs.end());
            TransformerC4Graph subGraph(subgraph->nodes, subgraph->tensors, subgraphOutputs, fuseQkvProj,
                                        fuseGateUpProj, fuseLnProj);
            subGraph.run();
        }
        return true;
    }
};

static PostConverterRegister<FuseTransformerC4> __l("FuseTransformerC4");
