#include <algorithm>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/ExecutorScope.hpp>
namespace MNN {
namespace Express {
// A reverse-only ONNX node uses weight slot 0, just like a forward node.
struct OnnxRNNSequence {
    bool reverse = false;
    bool batchFirst = false;

    bool prepare(VARPS& inputs) const {
        if (!reverse) {
            return true;
        }
        // Subgraphs can retain empty trailing ONNX inputs. Keep interior holes such as an omitted initial_h.
        while (inputs.size() > 3 && nullptr == inputs.back()) {
            inputs.pop_back();
        }
        if (batchFirst) {
            // The converter and native recurrent ops expect time-major input and direction-major states.
            for (size_t i : {0, 5, 6}) {
                if (i < inputs.size() && nullptr != inputs[i]) {
                    inputs[i] = _Transpose(inputs[i], {1, 0, 2});
                }
            }
        }
        if (inputs.size() > 4 && nullptr != inputs[4]) {
            // Reversing a padded batch would process the padding before the first valid step.
            auto x = inputs[0]->getInfo();
            auto lens = inputs[4]->getInfo();
            auto lengths = inputs[4]->readMap<int>();
            if (!x || x->dim.size() != 3 || !lens || lens->type != halide_type_of<int>() || lens->dim.size() != 1 ||
                lens->dim[0] != x->dim[1] || !lengths ||
                !std::all_of(lengths, lengths + lens->size, [x](int n) { return n == x->dim[0]; })) {
                MNN_ERROR("ONNX reverse RNN requires sequence_lens to match the full sequence length\n");
                return false;
            }
            inputs[4] = nullptr;
        }
        return true;
    }

    EXPRP makeNative(const EXPRP& expr, OpT* op, VARPS& inputs, int count) const {
        if (reverse) {
            inputs[0] = _Reverse(inputs[0], _Scalar<int>(0));
            op->name.clear(); // Reserve the ONNX output name for the restored sequence.
        }
        return finish(expr, Expr::create(op, inputs, count), true);
    }

    EXPRP finish(const EXPRP& expr, EXPRP result, bool native = false) const {
        if (reverse && (native || batchFirst)) {
            VARPS outputs;
            for (int i = 0; i < expr->outputSize(); ++i) {
                auto output = Variable::create(result, i);
                // The While path already restores time order. Native ops run forward on reversed X.
                if (native && i == 0) {
                    output = _Reverse(output, _Scalar<int>(0));
                }
                if (batchFirst) {
                    output = i == 0 ? _Transpose(output, {2, 0, 1, 3}) : _Transpose(output, {1, 0, 2});
                }
                outputs.emplace_back(output);
            }
            result->setName("");
            OpT copy;
            copy.type = OpType_Identity;
            result = Expr::create(&copy, outputs, expr->outputSize());
        }
        result->setName(expr->name());
        for (int i = 0; i < expr->outputSize(); ++i) {
            Variable::create(result, i)->setName(expr->outputName(i));
        }
        return result;
    }
};

static VARP _makeConvForRStep(VARP O, VARP R, int hiddenSize, int direction, VARP Bias) {
    auto rInfo = R->getInfo();
    auto directionStride = rInfo->dim[1] * rInfo->dim[2];
    std::unique_ptr<OpT> matmulOp(new OpT);
    matmulOp->type = OpType_Convolution;
    matmulOp->main.value = new Convolution2DT;
    matmulOp->main.type = OpParameter_Convolution2D;
    matmulOp->main.AsConvolution2D()->common.reset(new Convolution2DCommonT);
    matmulOp->main.AsConvolution2D()->common->outputCount = rInfo->dim[1];
    matmulOp->main.AsConvolution2D()->common->inputCount = rInfo->dim[2];
    matmulOp->main.AsConvolution2D()->weight.resize(rInfo->dim[1] * rInfo->dim[2]);
    ::memcpy(matmulOp->main.AsConvolution2D()->weight.data(), R->readMap<float>() + directionStride * direction, matmulOp->main.AsConvolution2D()->weight.size() * sizeof(float));
    matmulOp->main.AsConvolution2D()->bias.resize(matmulOp->main.AsConvolution2D()->common->outputCount);
    ::memset(matmulOp->main.AsConvolution2D()->bias.data(), 0, matmulOp->main.AsConvolution2D()->bias.size() * sizeof(float));
    if (nullptr != Bias) {
        ::memcpy(matmulOp->main.AsConvolution2D()->bias.data(), Bias->readMap<float>() + direction * matmulOp->main.AsConvolution2D()->bias.size(), matmulOp->main.AsConvolution2D()->bias.size() * sizeof(float));
    }
    auto convX = _Reshape(O, {-1, hiddenSize, 1, 1});
    return Variable::create(Expr::create(matmulOp.get(), {convX}));
}
static VARP _makeConvForW(VARP W, VARP B, VARP X_Input, int inputSize, int direction) {
    auto convX = _Reshape(X_Input, {-1, inputSize, 1, 1});
    auto wInfo = W->getInfo();
    auto directionStride = wInfo->dim[1] * wInfo->dim[2];
    std::unique_ptr<OpT> matmulOp(new OpT);
    matmulOp->type = OpType_Convolution;
    matmulOp->main.value = new Convolution2DT;
    matmulOp->main.type = OpParameter_Convolution2D;
    matmulOp->main.AsConvolution2D()->common.reset(new Convolution2DCommonT);
    matmulOp->main.AsConvolution2D()->common->outputCount = wInfo->dim[1];
    matmulOp->main.AsConvolution2D()->common->inputCount = wInfo->dim[2];
    matmulOp->main.AsConvolution2D()->weight.resize(wInfo->dim[1] * wInfo->dim[2]);
    ::memcpy(matmulOp->main.AsConvolution2D()->weight.data(), W->readMap<float>() + direction * directionStride, matmulOp->main.AsConvolution2D()->weight.size() * sizeof(float));
    matmulOp->main.AsConvolution2D()->bias.resize(matmulOp->main.AsConvolution2D()->common->outputCount);
    if (nullptr != B) {
        ::memcpy(matmulOp->main.AsConvolution2D()->bias.data(), B->readMap<float>() + matmulOp->main.AsConvolution2D()->common->outputCount * direction, matmulOp->main.AsConvolution2D()->bias.size() * sizeof(float));
    } else {
        ::memset(matmulOp->main.AsConvolution2D()->bias.data(), 0, matmulOp->main.AsConvolution2D()->bias.size() * sizeof(float));
    }
    return Variable::create(Expr::create(matmulOp.get(), {convX}));
}
}
};
