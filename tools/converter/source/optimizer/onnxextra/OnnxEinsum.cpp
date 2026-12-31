//
//  OnnxEinsum.cpp
//  MNNConverter
//
//  Created by MNN on 2021/03/24.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "MNN_generated.h"
#include "OnnxExtraManager.hpp"
#include <MNN/expr/ExprCreator.hpp>
#include <algorithm>
namespace MNN {
namespace Express {

class OnnxEinsumTransform : public OnnxExtraManager::Transform {
    // Gather a diagonal for each repeated label before reducing or permuting the result.
    static VARP gatherDiagonals(VARP input, std::string& left, std::string& right) {
        for (size_t i = 0; i < left.size(); ++i) {
            const char label = left[i];
            if (left.find(label, i + 1) == std::string::npos) {
                continue;
            }
            auto info = input->getInfo();
            const auto ellipsis = left.find('.');
            if (ellipsis != std::string::npos) {
                if (!info || info->dim.size() + 1 < left.size()) {
                    MNN_ERROR("Can't infer Einsum diagonal axes for %s\n", left.c_str());
                    return nullptr;
                }
                // ONNX subscripts are letters, so digits can stand for the unnamed axes.
                std::string batch;
                for (size_t j = left.size() - 1; j < info->dim.size(); ++j) {
                    batch += static_cast<char>('0' + batch.size());
                }
                left.replace(ellipsis, 1, batch);
                if (right.find('.') != std::string::npos) {
                    right.replace(right.find('.'), 1, batch);
                }
                i = left.find(label);
            }
            // GatherND indexes leading axes. Each tuple uses the same coordinate
            // for every occurrence of this label, e.g. (0,0), (1,1), ... for ii.
            std::vector<int> order;
            for (size_t j = i; j < left.size(); ++j) {
                if (left[j] != label) {
                    continue;
                }
                // Expr::create represents a dynamic batch as 1 during conversion.
                if (info && info->dim.size() == left.size() && info->dim[i] > 1 &&
                    info->dim[j] > 1 && info->dim[i] != info->dim[j]) {
                    MNN_ERROR("Einsum axes for %c must have equal sizes\n", label);
                    return nullptr;
                }
                order.emplace_back(j);
            }
            const auto depth = order.size();
            std::string remaining(1, label);
            for (size_t j = 0; j < left.size(); ++j) {
                if (left[j] != label) {
                    order.emplace_back(j);
                    remaining += left[j];
                }
            }
            if (!std::is_sorted(order.begin(), order.end())) {
                input = _Permute(input, order);
            }
            auto width = _GatherV2(_Shape(input, true), _Scalar<int>(0));
            auto positions = _Range(_Scalar<int>(0), width, _Scalar<int>(1));
            input = _GatherND(input, _Stack(VARPS(depth, positions), 1));
            left.swap(remaining);
        }
        return input;
    }

public:
    virtual EXPRP onExecute(EXPRP expr) const override {
        auto inputs = expr->inputs();
        auto op = expr->get();
        auto extraParam = op->main_as_Extra();
        std::string equation;
        if (nullptr != extraParam->attr()) {
            const int attrSize = extraParam->attr()->size();
            for (int i = 0; i < attrSize; ++i) {
                auto attr = extraParam->attr()->GetAs<Attribute>(i);
                const auto& key = attr->key()->str();
                if (key == "equation") {
                    equation = attr->s()->str();
                }
            }
        }
        if (equation.empty()) {
            MNN_ERROR("Can't convert Einsum for invalid Equation\n");
            return nullptr;
        }
        std::string rawEquation = equation;
        // Turn ... to .
        bool hasPrefix = false;
        {
            auto pos = equation.find("...");
            while (pos != std::string::npos) {
                equation = equation.replace(pos, 3, ".");
                pos = equation.find("...");
                hasPrefix = true;
            }
        }
        // Remove space
        std::vector<char> valid;
        std::vector<char> rawValid;
        for (int i = 0; i < equation.size(); ++i) {
            if (equation[i] != ' ') {
                valid.emplace_back(equation[i]);
            }
        }
        for (int i = 0; i < rawEquation.size(); ++i) {
            if (rawEquation[i] != ' ') {
                rawValid.emplace_back(rawEquation[i]);
            }
        }
        valid.emplace_back('\0');
        rawValid.emplace_back('\0');
        equation = std::string(valid.data());
        rawEquation = std::string(rawValid.data());
        auto pos = equation.find("->");
        if (pos == std::string::npos) {
            MNN_ERROR("Can't convert Einsum for no support Equation:%s\n", equation.c_str());
            return nullptr;
        }
        auto left = equation.substr(0, pos);
        auto right = equation.substr(pos + 2, equation.size());
        if (inputs.size() == 1) {
            auto currentVar = inputs[0];
            if (left.size() == 3 && left[1] == left[2] && left[0] != left[1] &&
                right.size() == 1 && right[0] == left[0]) {
                auto info = currentVar->getInfo();
                if (info && info->dim.size() == 3 && info->dim[0] > 0 &&
                    info->dim[1] > 0 && info->dim[1] <= 46340 && info->dim[1] == info->dim[2]) {
                    const int width = info->dim[1];
                    std::vector<int> diagonal(width);
                    for (int i = 0; i < width; ++i) {
                        diagonal[i] = i * (width + 1);
                    }
                    auto flat = _Reshape(currentVar, {-1, width * width});
                    auto indices = _Const(diagonal.data(), {width}, NCHW, halide_type_of<int>());
                    auto selected = _GatherV2(flat, indices, _Scalar<int>(1));
                    auto result = _ReduceSum(selected, {1}, false);
                    result->setName(expr->name());
                    return result->expr().first;
                }
            }
            currentVar = gatherDiagonals(currentVar, left, right);
            if (nullptr == currentVar.get()) {
                return nullptr;
            }
            std::map<char, int> outputPos;
            for (int i = 0; i < right.size(); ++i) {
                outputPos.insert(std::make_pair(right[i], i));
            }
            std::vector<int> reduceAxis;
            std::map<char, int> inputPosRemap;
            int pos = 0;
            for (int i = 0; i < left.size(); ++i) {
                if (outputPos.find(left[i]) == outputPos.end()) {
                    reduceAxis.emplace_back(i);
                    continue;
                }
                inputPosRemap.insert(std::make_pair(left[i], pos));
                pos++;
            }
            if (!reduceAxis.empty()) {
                currentVar = _ReduceSum(currentVar, reduceAxis, false);
            }
            std::vector<int> permuteDims;
            for (int i = 0; i < right.size(); ++i) {
                permuteDims.emplace_back(inputPosRemap[right[i]]);
            }
            currentVar = _Permute(currentVar, permuteDims);
            currentVar->setName(expr->name());
            return currentVar->expr().first;
        }
        if (inputs.size() != 2) {
            MNN_ERROR("Can't convert Einsum for input size = %d\n", (int)inputs.size());
            return nullptr;
        }
        auto iPos = left.find(",");
        auto input0 = left.substr(0, iPos);
        auto input1 = left.substr(iPos + 1, left.size());
        auto var0 = inputs[0];
        auto var1 = inputs[1];
        if (rawEquation == "i,i...->...") {
            auto concatExpr = var1->expr().first;
            auto weightExpr = var0->expr().first;
            if (concatExpr != nullptr && weightExpr != nullptr && weightExpr->get() != nullptr) {
                auto concatOp = concatExpr->get();
                auto weightOp = weightExpr->get();
                if (concatOp != nullptr && concatOp->type() == OpType_Concat && concatOp->main_as_Axis() != nullptr &&
                    concatOp->main_as_Axis()->axis() == 0 && weightOp->type() == OpType_Const &&
                    weightOp->main_as_Blob() != nullptr) {
                    auto weightBlob = weightOp->main_as_Blob();
                    auto weightPtr = weightBlob->float32s() != nullptr ? weightBlob->float32s()->data() : nullptr;
                    auto terms = concatExpr->inputs();
                    int weightSize = 1;
                    if (weightBlob->dims() != nullptr) {
                        for (int i = 0; i < weightBlob->dims()->size(); ++i) {
                            weightSize *= weightBlob->dims()->data()[i];
                        }
                    }
                    if (weightPtr != nullptr && weightSize == terms.size()) {
                        VARP output;
                        for (int i = 0; i < terms.size(); ++i) {
                            auto term = terms[i];
                            auto termExpr = term->expr().first;
                            if (termExpr != nullptr) {
                                auto termOp = termExpr->get();
                                if (termOp != nullptr && termOp->type() == OpType_Unsqueeze &&
                                    !termExpr->inputs().empty()) {
                                    term = termExpr->inputs()[0];
                                }
                            }
                            auto current = term * _Scalar<float>(weightPtr[i]);
                            output = (output == nullptr) ? current : (output + current);
                        }
                        if (output.get() != nullptr) {
                            output->setName(expr->name());
                            return output->expr().first;
                        }
                    }
                }
            }
            VARP scale;
            auto input0Info = var0->getInfo();
            auto input1Info = var1->getInfo();
            if (input0Info != nullptr && input1Info != nullptr) {
                std::vector<int> scaleShape = input0Info->dim;
                scaleShape.resize(input1Info->dim.size(), 1);
                scale = _Reshape(var0, scaleShape);
            } else {
                auto one = _Unsqueeze(_Scalar<int>(1), {0});
                auto rank = _Rank(var1);
                auto ones = _Fill(_Unsqueeze(rank - _Scalar<int>(1), {0}), one);
                auto dynamicShape = _Concat({_Shape(var0, NCHW), ones}, 0);
                scale = _Reshape(var0, dynamicShape);
            }
            auto output = _ReduceSum(scale * var1, {0}, false);
            output->setName(expr->name());
            return output->expr().first;
        }
        // dim = 4
        if (right.size() == 4 && input0.size() == 4 && input1.size() == 4) {
            // batch align:
            // bhwc,bhkc -> bhwk  batch = `bh`, reduce_dim = `c`

            // find reduce dim
            char reduce_dim = 0;
            int reduce_dim_pos = -1;
            for (int i = 0; i < (int)input0.size(); ++i) {
                auto c = input0[i];
                if (right.find(c) == std::string::npos) {
                    reduce_dim = c;
                    reduce_dim_pos = i;
                    break;
                }
            }
            // Verify the fast path produces correct output order:
            // MatMul output dims = input0 dims (minus reduce) + input1's unique dim appended.
            // Only valid when this matches `right` without needing permutation.
            std::string expectedOutput;
            for (int i = 0; i < (int)input0.size(); ++i) {
                if (i != reduce_dim_pos) {
                    expectedOutput += input0[i];
                }
            }
            for (int i = 0; i < (int)input1.size(); ++i) {
                char c = input1[i];
                if (c != reduce_dim && expectedOutput.find(c) == std::string::npos) {
                    expectedOutput += c;
                }
            }
            if (reduce_dim_pos >= 0 && right == expectedOutput) {
                bool needTransposeA = false;
                if (input0.size() >= 2 && reduce_dim_pos == (int)input0.size() - 2) {
                    needTransposeA = true;
                }
                auto need_transpose = input1.find(reduce_dim) == (input1.size() - 1);
                auto output = _MatMul(var0, var1, needTransposeA, need_transpose);
                output->setName(expr->name());
                return output->expr().first;
            }
            // Fall through to general path when output order doesn't match
        }

        if (right.size() == 3) {
            // bid, bjd -> bij
            if (input0.size() == 3 && input1.size() == 3) {
                if (input0[0] == input1[0] && input0[0] == right[0]) {
                    if (input0[2] == input1[2] && right[1] == input0[1] && right[2] == input1[1]) { // bid, bjd
                        auto output = _MatMul(var0, var1, false, true);
                        output->setName(expr->name());
                        return output->expr().first;
                    } else if (input0[2] == input1[1] && right[1] == input0[1] && right[2] == input1[2]) { // bid, bdj
                        auto output = _MatMul(var0, var1, false, false);
                        output->setName(expr->name());
                        return output->expr().first;
                    } else if (input0[1] == input1[1] && right[1] == input0[2] && right[2] == input1[2]) { // bdi, bdj
                        auto output = _MatMul(var0, var1, true, false);
                        output->setName(expr->name());
                        return output->expr().first;
                    } else if (input0[1] == input1[2] && right[1] == input0[2] && right[2] == input1[1]) { // bdi, bjd
                        auto output = _MatMul(var0, var1, true, true);
                        output->setName(expr->name());
                        return output->expr().first;
                    }
                }
            }
        }
        auto aShape = _Shape(var0, NCHW);
        auto bShape = _Shape(var1, NCHW);
        VARP prefixshape;
        VARP prefixSize;
        auto preFixPostTreat = [&](VARP output) {
            if (right[0] != '.') {
                return output;
            }
            auto oShape = _Shape(output, NCHW);
            auto oRemainShape =
                _Slice(oShape, _Unsqueeze(_Scalar<int>(1), {0}), _Unsqueeze(_Rank(output) - _Scalar<int>(1), {0}));
            auto oPostShape = _Concat({prefixshape, oRemainShape}, 0);
            return OnnxExtraManager::_ReshapeF(output, oPostShape, MNN::MNN_DATA_FORMAT_NCHW);
        };
        if (hasPrefix) {
            // Seperate prefix shape
            if (input0[0] == '.') {
                auto remainA = _Scalar<int>((int)input0.size() - 1);
                auto rankA = _Rank(var0);
                prefixSize = rankA - remainA;
                auto aShapeRemain = _Slice(aShape, _Unsqueeze(prefixSize, {0}), _Unsqueeze(remainA, {0}));
                prefixshape = _Slice(aShape, _Unsqueeze(_Scalar<int>(0), {0}), _Unsqueeze(rankA - remainA, {0}));
                auto newAShape = _Concat({_Unsqueeze(_Scalar<int>(-1), {0}), aShapeRemain}, 0);
                var0 = OnnxExtraManager::_ReshapeF(var0, newAShape, MNN::MNN_DATA_FORMAT_NCHW);
                aShape = _Shape(var0, NCHW);
            }
            if (input1[0] == '.') {
                auto rankB = _Rank(var1);
                auto remainB = _Scalar<int>((int)input1.size() - 1);
                auto bShapeRemain = _Slice(bShape, _Unsqueeze(prefixSize, {0}), _Unsqueeze(remainB, {0}));
                if (nullptr == prefixshape) {
                    prefixshape = _Slice(bShape, _Unsqueeze(_Scalar<int>(0), {0}), _Unsqueeze(rankB - remainB, {0}));
                }
                auto newBShape = _Concat({_Unsqueeze(_Scalar<int>(-1), {0}), bShapeRemain}, 0);
                var1 = OnnxExtraManager::_ReshapeF(var1, newBShape, MNN::MNN_DATA_FORMAT_NCHW);
                bShape = _Shape(var1, NCHW);
            }
        }
        std::map<char, int> input0Pos;
        for (int i = 0; i < input0.size(); ++i) {
            input0Pos.insert(std::make_pair(input0[i], i));
        }
        std::map<char, int> input1Pos;
        for (int i = 0; i < input1.size(); ++i) {
            input1Pos.insert(std::make_pair(input1[i], i));
        }
        std::map<char, int> outputPos;
        std::vector<char> sumPos;
        std::vector<char> bothPos;
        std::vector<char> aPos;
        std::vector<char> bPos;
        for (int i = 0; i < right.size(); ++i) {
            auto c = right[i];
            outputPos.insert(std::make_pair(c, i));
            bool i0Find = input0Pos.find(c) != input0Pos.end();
            bool i1Find = input1Pos.find(c) != input1Pos.end();
            if (i0Find && i1Find) {
                bothPos.emplace_back(c);
                continue;
            }
            if ((!i0Find) && i1Find) {
                bPos.emplace_back(c);
                continue;
            }
            if (i0Find && (!i1Find)) {
                aPos.emplace_back(c);
                continue;
            }
            MNN_ASSERT(false);
        }

        for (int i = 0; i < input0.size(); ++i) {
            if (outputPos.find(input0[i]) == outputPos.end()) {
                sumPos.emplace_back(input0[i]);
            }
        }
        // dim < 4
        if (sumPos.empty()) {
            // Broadcast Mul
            {
                // Reshape + Transpose
                std::vector<int> reshapeDims(outputPos.size(), 0);
                int insertPos = (int)input0Pos.size();
                std::vector<int> transpose;
                for (int i = 0; i < right.size(); ++i) {
                    auto iter = input0Pos.find(right[i]);
                    if (iter == input0Pos.end()) {
                        reshapeDims[insertPos] = 1;
                        transpose.emplace_back(insertPos);
                        insertPos++;
                    } else {
                        transpose.emplace_back(iter->second);
                    }
                }
                auto _shape =
                    _Const(reshapeDims.data(), {static_cast<int32_t>(right.size())}, NHWC, halide_type_of<int>());
                var0 = OnnxExtraManager::_ReshapeF(var0, _shape, MNN::MNN_DATA_FORMAT_NCHW);
                var0 = _Permute(var0, transpose);
            }
            {
                // Reshape + Transpose
                std::vector<int> reshapeDims(outputPos.size(), 0);
                int insertPos = (int)input1Pos.size();
                std::vector<int> transpose;
                for (int i = 0; i < right.size(); ++i) {
                    auto iter = input1Pos.find(right[i]);
                    if (iter == input1Pos.end()) {
                        reshapeDims[insertPos] = 1;
                        transpose.emplace_back(insertPos);
                        insertPos++;
                    } else {
                        transpose.emplace_back(iter->second);
                    }
                }
                auto _shape = _Const(reshapeDims.data(), {static_cast<int>(right.size())}, NHWC, halide_type_of<int>());
                var1 = OnnxExtraManager::_ReshapeF(var1, _shape, MNN::MNN_DATA_FORMAT_NCHW);
                var1 = _Permute(var1, transpose);
            }
            auto output = var0 * var1;
            if (hasPrefix) {
                output = preFixPostTreat(output);
            }
            output->setName(expr->name());
            return output->expr().first;
        }
        auto one = _Unsqueeze(_Scalar<int>(1), {0});

        // MatMul
        // Remove sum pos from aPos and bPos
        std::vector<char> tempA;
        for (int i = 0; i < aPos.size(); ++i) {
            bool find = false;
            for (int j = 0; j < sumPos.size(); ++j) {
                if (sumPos[j] == aPos[i]) {
                    find = true;
                    break;
                }
            }
            if (!find) {
                tempA.emplace_back(aPos[i]);
            }
        }
        aPos = tempA;
        std::vector<char> tempB;
        for (int i = 0; i < bPos.size(); ++i) {
            bool find = false;
            for (int j = 0; j < sumPos.size(); ++j) {
                if (sumPos[j] == bPos[i]) {
                    find = true;
                    break;
                }
            }
            if (!find) {
                tempB.emplace_back(bPos[i]);
            }
        }
        bPos = tempB;
        // outside and sum is common for A and B
        VARP outsideLength = _Unsqueeze(_Scalar<int>(1), {0});
        for (int i = 0; i < bothPos.size(); ++i) {
            auto size0 = _Slice(aShape, _Unsqueeze(_Scalar<int>(input0Pos[bothPos[i]]), {0}), one);
            auto size1 = _Slice(bShape, _Unsqueeze(_Scalar<int>(input1Pos[bothPos[i]]), {0}), one);
            auto bothsize = size0;
            outsideLength = outsideLength * bothsize;
        }

        VARP sumLength = _Unsqueeze(_Scalar<int>(1), {0});
        for (int i = 0; i < sumPos.size(); ++i) {
            sumLength = sumLength * _Slice(aShape, _Unsqueeze(_Scalar<int>(input0Pos[sumPos[i]]), {0}), one);
        }
        {
            // Transpose and reshape as 3 dimension
            // AB -> A -> sum
            std::vector<int> transpose;
            for (int i = 0; i < bothPos.size(); ++i) {
                transpose.emplace_back(input0Pos[bothPos[i]]);
            }
            VARP ALength = _Unsqueeze(_Scalar<int>(1), {0});
            for (int i = 0; i < aPos.size(); ++i) {
                transpose.emplace_back(input0Pos[aPos[i]]);
                ALength = ALength * _Slice(aShape, _Unsqueeze(_Scalar<int>(input0Pos[aPos[i]]), {0}), one);
            }
            for (int i = 0; i < sumPos.size(); ++i) {
                transpose.emplace_back(input0Pos[sumPos[i]]);
            }
            var0 = _Permute(var0, transpose);
            var0 = OnnxExtraManager::_ReshapeF(
                var0, _Concat({outsideLength, _Unsqueeze(_Scalar<int>(-1), {0}), sumLength}, 0),
                MNN::MNN_DATA_FORMAT_NCHW);
        }
        {
            // Transpose
            // AB -> B -> sum
            std::vector<int> transpose;
            for (int i = 0; i < bothPos.size(); ++i) {
                transpose.emplace_back(input1Pos[bothPos[i]]);
            }
            VARP BLength = _Unsqueeze(_Scalar<int>(1), {0});
            for (int i = 0; i < bPos.size(); ++i) {
                transpose.emplace_back(input1Pos[bPos[i]]);
                BLength = BLength * _Slice(bShape, _Unsqueeze(_Scalar<int>(input1Pos[bPos[i]]), {0}), one);
            }
            for (int i = 0; i < sumPos.size(); ++i) {
                transpose.emplace_back(input1Pos[sumPos[i]]);
            }
            var1 = _Permute(var1, transpose);
            var1 = OnnxExtraManager::_ReshapeF(
                var1, _Concat({outsideLength, _Unsqueeze(_Scalar<int>(-1), {0}), sumLength}, 0),
                MNN::MNN_DATA_FORMAT_NCHW);
        }
        auto output = _MatMul(var0, var1, false, true);
        std::vector<VARP> cShapeGroup;

        // Permute output if needed, origin dimension pos is AB - A - B
        std::map<char, int> originOutputPos;
        for (int i = 0; i < bothPos.size(); ++i) {
            originOutputPos.insert(std::make_pair(bothPos[i], i));
            cShapeGroup.emplace_back(_Slice(aShape, _Unsqueeze(_Scalar<int>(input0Pos[bothPos[i]]), {0}), one));
        }
        for (int i = 0; i < aPos.size(); ++i) {
            originOutputPos.insert(std::make_pair(aPos[i], i + bothPos.size()));
            cShapeGroup.emplace_back(_Slice(aShape, _Unsqueeze(_Scalar<int>(input0Pos[aPos[i]]), {0}), one));
        }
        for (int i = 0; i < bPos.size(); ++i) {
            originOutputPos.insert(std::make_pair(bPos[i], i + bothPos.size() + aPos.size()));
            cShapeGroup.emplace_back(_Slice(bShape, _Unsqueeze(_Scalar<int>(input1Pos[bPos[i]]), {0}), one));
        }
        auto cShape = _Concat(cShapeGroup, 0);
        output = OnnxExtraManager::_ReshapeF(output, cShape, MNN::MNN_DATA_FORMAT_NCHW);
        bool needPermute = false;
        std::vector<int> transpose(right.size());
        for (int i = 0; i < right.size(); ++i) {
            transpose[i] = originOutputPos[right[i]];
            if (transpose[i] != i) {
                needPermute = true;
            }
        }
        if (needPermute) {
            output = _Permute(output, transpose);
        }
        if (hasPrefix) {
            output = preFixPostTreat(output);
        }
        output->setName(expr->name());
        return output->expr().first;
    }
};

static auto gRegister = []() {
    OnnxExtraManager::get()->insert("Einsum", std::shared_ptr<OnnxExtraManager::Transform>(new OnnxEinsumTransform));
    return true;
}();

} // namespace Express
} // namespace MNN
