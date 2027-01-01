//
//  FuseAttention.cpp
//  MNNConverter
//
//  Created by MNN on 2024/03/18.
//  Copyright © 2018, Alibaba Group Holding Limited
//
#include <unordered_map>

#include "../TemplateMerge.hpp"
#include "MNN/expr/ExprCreator.hpp"
#include "MNN_generated.h"
#include "MergeHelpers.hpp"

namespace MNN {
namespace Express {

class FuseAttention {
public:
    FuseAttention();
private:
    VARP query, key, value, mask, sinks;
    bool kvcache;
    bool has_sinks;
};

static EXPRP is_gqa(const VARP& result) {
    auto x = result->expr().first;
    if (!helpers::IsReshape(x)) {
        return x;
    }
    auto y = x->inputs().at(0)->expr().first;
    if (!helpers::IsBroadcastTo(y)) {
        return x;
    }
    auto expand = y;
    y = y->inputs().at(0)->expr().first;
    if (!helpers::IsUnsqueeze(y)) {
        return x;
    }
    // Fused GQA repeats each KV head contiguously (0,0,1,1). Expanding
    // before the head axis instead tiles the whole head list (0,1,0,1).
    const int* axis = nullptr;
    if (y->inputs().size() == 2) {
        auto axes = y->inputs()[1];
        if (!helpers::IsConstant(axes->expr().first)) {
            return x;
        }
        auto info = axes->getInfo();
        if (!info || info->size != 1 || info->type != halide_type_of<int>()) {
            return x;
        }
        axis = axes->readMap<int>();
    } else {
        auto param = y->get()->main_as_SqueezeParam();
        if (param && param->squeezeDims() && param->squeezeDims()->size() == 1) {
            axis = param->squeezeDims()->data();
        }
    }
    // Unsqueeze produces [B, Hkv, 1, ..., ...] from a rank-four transpose.
    if (!axis || (*axis != 2 && *axis != -3)) {
        return x;
    }
    // Folding the repeat may only change the head axis. A reshape can
    // instead distribute the copies across sequence or feature dimensions.
    auto source = y->inputs().at(0);
    auto before = source->getInfo();
    auto after = result->getInfo();
    if (before && after) {
        if (before->dim.size() != 4 || after->dim.size() != 4) {
            return x;
        }
        for (int i : {0, 2, 3}) {
            if (before->dim[i] > 0 && after->dim[i] > 0 && before->dim[i] != after->dim[i]) {
                return x;
            }
        }
    }
    // With symbolic sequence lengths the tensor shapes may be unavailable,
    // but constant shape operands still specify the repeat and head counts.
    auto shapeData = [](const EXPRP& op, int rank) -> const int* {
        if (op->inputs().size() != 2 || !helpers::IsConstant(op->inputs()[1]->expr().first)) {
            return nullptr;
        }
        auto shape = op->inputs()[1];
        auto info = shape->getInfo();
        return info && info->size == rank && info->type == halide_type_of<int>() ? shape->readMap<int>() : nullptr;
    };
    auto expanded = shapeData(expand, 5);
    auto target = shapeData(x, 4);
    if (expanded && target && expanded[2] > 0 && target[1] > 0) {
        // A singleton Expand dimension may broadcast to the original KV head count.
        int heads = expanded[1];
        auto transpose = source->expr().first;
        if (heads == 1 && helpers::IsTranspose(transpose)) {
            auto input = transpose->inputs()[0]->getInfo();
            if (input && input->dim.size() == 4) {
                heads = input->dim[2];
            }
        }
        if (target[1] % expanded[2] != 0 || (heads > 0 && target[1] / expanded[2] != heads)) {
            return x;
        }
    }
    return source->expr().first;
}

// Attention takes [batch, sequence, heads, head_dim]. Q and V move heads
// before sequence, while K also swaps the matrix axes for Q @ K^T.
static bool isAttentionTranspose(const EXPRP& expr, bool swapMatrixAxes = false) {
    if (!helpers::IsTranspose(expr)) {
        return false;
    }
    const int* order = nullptr;
    if (expr->get()->type() == OpType_Permute) {
        auto param = expr->get()->main_as_Permute();
        if (!param || !param->dims() || param->dims()->size() != 4) {
            return false;
        }
        order = param->dims()->data();
    } else {
        if (expr->inputs().size() != 2) {
            return false;
        }
        auto perm = expr->inputs()[1];
        if (!helpers::IsConstant(perm->expr().first)) {
            return false;
        }
        auto info = perm->getInfo();
        if (!info || info->size != 4 || info->type != halide_type_of<int>()) {
            return false;
        }
        order = perm->readMap<int>();
    }
    return order && order[0] == 0 && order[1] == 2 &&
           order[2] == (swapMatrixAxes ? 3 : 1) && order[3] == (swapMatrixAxes ? 1 : 3);
}

FuseAttention::FuseAttention() {
    auto match = [this](EXPRP expr) -> bool {
        auto config = Global<modelConfig>::Get();
        if(!config->transformerFuse) {
            return false;
        }
        // transpose
        if (!helpers::IsReshape(expr)) {
            return false;
        }

        expr = expr->inputs().at(0)->expr().first;
        if (!isAttentionTranspose(expr)) {
            return false;
        }

        EXPRP x, y, z;
        // softmax @ v
        auto matmul = expr->inputs().at(0)->expr().first;
        if (!helpers::IsMatMul(matmul)) {
            return false;
        }
        auto context = matmul->get()->main_as_MatMul();
        if (!context || context->transposeA()) {
            return false;
        }
        y = is_gqa(matmul->inputs().at(1));
        // transpose
        if (!isAttentionTranspose(y, context->transposeB())) {
            return false;
        }
        // concat
        z = y->inputs().at(0)->expr().first;
        if (helpers::IsConcat(z)) {
            kvcache = true;
            value = z->inputs().at(1);
        } else {
            kvcache = false;
            value = y->inputs().at(0);
        }

        x = matmul->inputs().at(0)->expr().first;
        // sinks post
        if (helpers::IsSlice(x)) {
            x = x->inputs().at(0)->expr().first;
            if (helpers::IsCast(x)) {
                x = x->inputs().at(0)->expr().first;
            }
        }
        // softmax
        if (helpers::IsCast(x)) {
            x = x->inputs().at(0)->expr().first;
        }
        if (!helpers::IsSoftmax(x)) {
            return false;
        }
        x = x->inputs().at(0)->expr().first;
        // sinks pre
        if (helpers::IsBinarySub(x)) {
            x = x->inputs().at(0)->expr().first;
            if (helpers::IsConcat(x)) {
                y = x->inputs().at(1)->expr().first;
                x = x->inputs().at(0)->expr().first;
                if (helpers::IsCast(y)) {
                    y = y->inputs().at(0)->expr().first;
                }
                if (helpers::IsBroadcastTo(y)) {
                    has_sinks = true;
                    sinks = y->inputs().at(0);
                }
            }
        } else {
            has_sinks = false;
        }
        // mask
        if (helpers::IsSelect(x)) {
            mask = x->inputs().at(0);
            x = x->inputs().at(1)->expr().first;
        } else if (helpers::IsBinaryAdd(x)) {
            mask = x->inputs().at(1);
            x = x->inputs().at(0)->expr().first;
        } else {
            return false;
        }

        // div
        if (helpers::IsCast(x)) {
            x = x->inputs().at(0)->expr().first;
        }
        if (!helpers::IsBinaryOp(x)) {
            return false;
        }
        // q @ k
        x = x->inputs().at(0)->expr().first;
        if (!helpers::IsMatMul(x)) {
            return false;
        }
        auto scores = x->get()->main_as_MatMul();
        if (!scores) {
            return false;
        }
        // Account for transposes already represented by MatMul flags.
        z = x->inputs().at(0)->expr().first;
        if (!isAttentionTranspose(z, scores->transposeA())) {
            return false;
        }
        // query
        query = z->inputs().at(0);

        y = is_gqa(x->inputs().at(1));
        if (!isAttentionTranspose(y, !scores->transposeB())) {
            return false;
        }
        if (!kvcache) {
            key = y->inputs().at(0);
            return true;
        }
        // concat
        y = y->inputs().at(0)->expr().first;
        if (!helpers::IsConcat(y)) {
            return false;
        }
        // key
        key = y->inputs().at(1);
        return true;
    };

    auto fold = [this](EXPRP expr) -> bool {
        auto config = Global<modelConfig>::Get();
        auto version = config->targetVersion;
        if (version < 2.8f) {
            // For target version < 2.8 , don't support fmha_v2
            return false;
        }
        // ONNX can repeat K and V independently and use a different width
        // for V. Fused Attention shares the KV head mapping and uses the
        // Q/K head width for its output.
        auto qInfo = query->getInfo();
        auto kInfo = key->getInfo();
        auto vInfo = value->getInfo();
        if (kInfo && vInfo && kInfo->dim.size() == 4 && vInfo->dim.size() == 4 &&
            (kInfo->dim[2] != vInfo->dim[2] || kInfo->dim[3] != vInfo->dim[3])) {
            return false;
        }
        // A Reshape after expansion can also split the original width into heads.
        if (qInfo && kInfo && qInfo->dim.size() == 4 && kInfo->dim.size() == 4 && qInfo->dim[3] != kInfo->dim[3]) {
            return false;
        }
        if (expr->name().size() > 0) {
            MNN_PRINT("Fuse Attention as %s [kvcache: %d, has_sinks: %d]\n", expr->name().c_str(), kvcache, has_sinks);
        }

        std::unique_ptr<OpT> attention(new OpT);
        attention->name       = "Attention" + expr->name();
        attention->type       = OpType_Attention;
        attention->main.type  = OpParameter_AttentionParam;
        auto param            = new AttentionParamT;
        param->kv_cache       = kvcache;
        attention->main.value = param;

        VARPS inputs = {query, key, value, mask};
        if (has_sinks) {
            inputs.push_back(sinks);
        }
        auto attention_expr = Variable::create(Expr::create(attention.get(), inputs, 1));

        // Attention returns [B, S, H*D]. Only zeros after B and S need
        // the original [B, S, H, D] dimensions for Reshape's copy semantics.
        auto reshapeInputs = expr->inputs();
        const int* dims = nullptr;
        int rank = 0;
        if (reshapeInputs.size() == 2) {
            auto shape = reshapeInputs[1];
            if (helpers::IsConstant(shape->expr().first)) {
                auto info = shape->getInfo();
                if (info && info->type == halide_type_of<int>()) {
                    dims = shape->readMap<int>();
                    rank = info->size;
                }
            }
        } else if (auto param = expr->get()->main_as_Reshape()) {
            if (param->dims()) {
                dims = param->dims()->data();
                rank = param->dims()->size();
            }
        }
        bool restoreHeads = !dims;
        for (int i = 2; dims && i < rank; ++i) {
            restoreHeads |= dims[i] == 0;
        }
        reshapeInputs[0] = restoreHeads ? _Reshape(attention_expr, _Shape(query, true)) : attention_expr;
        auto result = Expr::create(std::unique_ptr<OpT>(expr->get()->UnPack()), reshapeInputs);
        result->setName(expr->name());
        Expr::replace(expr, result);
        return true /*modified*/;
    };
    TemplateMerge::getInstance("Merge").insertTemplate("FuseAttention", match, fold);
}

class RemovePastKeyValue {
public:
    RemovePastKeyValue();
private:
    VARP kv_in;
};

RemovePastKeyValue::RemovePastKeyValue() {
    auto match = [this](EXPRP expr) -> bool {
        auto config = Global<modelConfig>::Get();
        if(!config->transformerFuse) {
            return false;
        }
        /*
           llm: out <- stack [concat + unsqueeze] <- stack [concat + unsqueeze] <- concat <- gatherv2 <- gatherv2 <- in
         block: out <------------------------------- stack [concat + unsqueeze] <- concat <- gatherv2 <------------- in
         */
        if (!helpers::IsConcat(expr) || expr->inputs().empty()) {
            return false;
        }
        expr = expr->inputs().at(0)->expr().first;
        if (!helpers::IsUnsqueeze(expr) || expr->inputs().empty()) {
            return false;
        }
        expr = expr->inputs().at(0)->expr().first;
        if (!(helpers::IsConcat(expr) && expr->inputs().size() == 2)) {
            return false;
        }
        expr = expr->inputs().at(0)->expr().first;
        // llm model
        if (helpers::IsUnsqueeze(expr)) {
            // concat [past_k, k]
            expr = expr->inputs().at(0)->expr().first;
            if (!helpers::IsConcat(expr) && expr->inputs().size() == 2) {
                return false;
            }
            // gatherv2
            expr = expr->inputs().at(0)->expr().first;
            if (!helpers::IsGatherV2(expr)) {
                return false;
            }
            // gatherv2
            expr = expr->inputs().at(0)->expr().first;
            if (!helpers::IsGatherV2(expr)) {
                return false;
            }
            kv_in = expr->inputs().at(0);
            if (!kv_in->expr().first->inputs().empty()) {
                return false;
            }
            return true;
        }
        // block model
        if (helpers::IsGatherV2(expr)) {
            kv_in = expr->inputs().at(0);
            if (!kv_in->expr().first->inputs().empty()) {
                return false;
            }
            return true;
        }
        return false;
    };

    auto fold = [this](EXPRP expr) -> bool {
        auto config = Global<modelConfig>::Get();
        auto version = config->targetVersion;
        if (version < 2.8f) {
            // For target version < 2.8 , don't support fmha_v2
            return false;
        }
        if (!expr->name().empty()) {
            MNN_PRINT("Remove past KV for %s\n", expr->name().c_str());
        }

        // past-kv remove
        std::unique_ptr<OpT> reshape(new OpT);
        reshape->name       = expr->name();
        reshape->type       = OpType_Reshape;
        reshape->main.type  = OpParameter_Reshape;
        auto reshape_t = new ReshapeT;
        reshape_t->dims = {-1};
        reshape->main.value = reshape_t;
        auto copy_expr = Variable::create(Expr::create(reshape.get(), {kv_in}, 1));
        Expr::replace(expr, copy_expr->expr().first);
        return true /*modified*/;
    };
    TemplateMerge::getInstance("Merge").insertTemplate("RemovePastKeyValue", match, fold);
}


static FuseAttention g_fuse_attenion;
static RemovePastKeyValue g_remove_kv;

} // namespace Express
} // namespace MNN
