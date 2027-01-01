//
//  FuseAttention.cpp
//  MNNConverter
//
//  Created by MNN on 2024/03/18.
//  Copyright © 2018, Alibaba Group Holding Limited
//
#include <unordered_map>
#include <limits>

#include "../TemplateMerge.hpp"
#include "MNN/expr/ExprCreator.hpp"
#include "MNN_generated.h"
#include "MergeHelpers.hpp"

namespace MNN {
namespace Express {

// Dense attention uses one mask matrix shared by all heads.
static bool isSharedMask(const std::vector<int>& dims) {
    for (size_t i = 0; i + 2 < dims.size(); ++i) {
        if (dims[i] != 1) {
            return false;
        }
    }
    return dims.size() <= 4;
}

class FuseAttention {
public:
    FuseAttention();
private:
    VARP query, key, value, mask, sinks;
    bool kvcache;
    bool has_sinks;
};

static EXPRP is_gqa(EXPRP& x) {
    if (!helpers::IsReshape(x)) {
        return x;
    }
    auto y = x->inputs().at(0)->expr().first;
    if (!helpers::IsBroadcastTo(y)) {
        return x;
    }
    y = y->inputs().at(0)->expr().first;
    if (!helpers::IsUnsqueeze(y)) {
        return x;
    }
    y = y->inputs().at(0)->expr().first;
    return y;
}

// Attention takes [batch, sequence, heads, head_dim]. Q and V move heads
// before sequence, while K also swaps the matrix axes for Q @ K^T.
static bool isAttentionTranspose(const EXPRP& expr, bool swapMatrixAxes = false) {
    if (!helpers::IsTranspose(expr)) {
        return false;
    }
    // The dense CPU kernel processes one batch. A shared mask alone
    // does not guarantee that Q, K and V have a singleton batch.
    if (auto info = expr->inputs().at(0)->getInfo()) {
        if (info->dim.size() != 4 || info->dim[0] != 1) {
            return false;
        }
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
        y = matmul->inputs().at(1)->expr().first;
        y = is_gqa(y);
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
        // Fused attention normalizes [B, H, Q, K] over keys only.
        auto axis = x->get()->main_as_Axis();
        if (!axis || (axis->axis() != -1 && axis->axis() != 3)) {
            return false;
        }
        x = x->inputs().at(0)->expr().first;
        has_sinks = false;
        VARP penalty;
        // sinks pre
        if (helpers::IsBinarySub(x)) {
            auto shift = x->inputs()[1];
            x = x->inputs()[0]->expr().first;
            // Subtracting the row maximum cancels in Softmax. A key-dependent
            // penalty must instead be included in the additive mask.
            auto rhs = shift->expr().first;
            auto reduce = rhs->get() ? rhs->get()->main_as_ReductionParam() : nullptr;
            auto axes = reduce ? reduce->dim() : nullptr;
            const bool rowMax = reduce && reduce->operation() == ReductionType_MAXIMUM && reduce->keepDims() &&
                                rhs->inputs().size() == 1 && rhs->inputs()[0]->expr().first == x &&
                                axes && axes->size() == 1 && (axes->Get(0) == -1 || axes->Get(0) == 3);
            if (!rowMax) {
                penalty = shift;
            } else if (helpers::IsConcat(x)) {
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
        }
        // mask
        VARP maskSource;
        if (helpers::IsSelect(x)) {
            // Only a hard exclusion can be expressed as a score-independent additive mask.
            auto fill = x->inputs().at(2);
            if (!helpers::IsConstant(fill->expr().first)) {
                return false;
            }
            auto info = fill->getInfo();
            if (!info || info->type != halide_type_of<float>() || info->size != 1 || info->dim.size() > 4) {
                return false;
            }
            const float* value = fill->readMap<float>();
            if (!value || *value != -std::numeric_limits<float>::infinity()) {
                return false;
            }
            maskSource = x->inputs().at(0);
            mask = _Select(maskSource, _Scalar<float>(0.0f), fill);
            x = x->inputs().at(1)->expr().first;
        } else if (helpers::IsBinaryAdd(x)) {
            mask = x->inputs().at(1);
            maskSource = mask;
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
        // Dense Attention reads a shared Q x K matrix. A singleton row
        // or column needs broadcasting before it can be used.
        // A comparison with a scalar preserves the other operand's shape
        // even when dynamic dimensions prevent shape inference.
        auto producer = maskSource->expr().first;
        if (helpers::IsBinaryOp(producer)) {
            for (int i = 0; i < 2; ++i) {
                auto operand = producer->inputs()[i];
                if (helpers::IsConstant(operand->expr().first)) {
                    auto info = operand->getInfo();
                    if (info && info->dim.empty()) {
                        maskSource = producer->inputs()[1 - i];
                        break;
                    }
                }
            }
        }
        if (auto info = maskSource->getInfo()) {
            const auto& dims = info->dim;
            if (!isSharedMask(dims) || dims.size() == 1 ||
                (dims.size() >= 2 && (dims[dims.size() - 2] == 1 || dims.back() == 1))) {
                return false;
            }
        }

        if (penalty.get()) {
            auto info = penalty->getInfo();
            if (!info || info->type != halide_type_of<float>() || !isSharedMask(info->dim)) {
                return false;
            }
            mask = mask - penalty;
        }

        // Account for transposes already represented by MatMul flags.
        z = x->inputs().at(0)->expr().first;
        if (!isAttentionTranspose(z, scores->transposeA())) {
            return false;
        }
        // query
        query = z->inputs().at(0);

        y = x->inputs().at(1)->expr().first;
        // transpose
        y = is_gqa(y);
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
