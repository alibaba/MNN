//
//  BinaryOpOnnx.cpp
//  MNNConverter
//
//  Created by MNN on 2019/01/31.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <stdio.h>
#include <string>
#include "onnxOpConverter.hpp"

DECLARE_OP_CONVERTER(BinaryOpOnnx);

MNN::OpType BinaryOpOnnx::opType() {
    return MNN::OpType_BinaryOp;
}

MNN::OpParameter BinaryOpOnnx::type() {
    return MNN::OpParameter_BinaryOp;
}

// Mod's operands and result have the same element type, even when their shapes
// depend on runtime tensors. Follow the data input, never the shape input.
static MNN::DataType modInputType(OnnxScope* scope, int index) {
    const auto& ops = scope->oplists();
    for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
        const auto& op = *it;
        if (!op || op->outputIndexes.empty() || op->outputIndexes[0] != index) {
            continue;
        }
        switch (op->type) {
            case MNN::OpType_Input:
                return op->main.AsInput()->dtype;
            case MNN::OpType_Const:
                return op->main.AsBlob()->dataType;
            case MNN::OpType_Cast:
                return op->main.AsCastParam()->dstT;
            case MNN::OpType_Extra: {
                const auto* extra = op->main.AsExtra();
                if (!extra || extra->engine != "ONNX" || (extra->type != "Gather" && extra->type != "Slice")) {
                    return MNN::DataType_DT_INVALID;
                }
                // These are lowered after the ONNX converter. Fall through.
            }
            case MNN::OpType_Reshape:
            case MNN::OpType_BroadcastTo:
            case MNN::OpType_Tile:
            case MNN::OpType_Squeeze:
            case MNN::OpType_Unsqueeze:
            case MNN::OpType_Concat:
            case MNN::OpType_ReLU:
            case MNN::OpType_Identity:
            case MNN::OpType_Transpose:
            case MNN::OpType_UnaryOp:
            case MNN::OpType_BinaryOp:
                if (op->inputIndexes.empty()) {
                    return MNN::DataType_DT_INVALID;
                }
                index = op->inputIndexes[0];
                break;
            default:
                return MNN::DataType_DT_INVALID;
        }
    }
    return MNN::DataType_DT_INVALID;
}

void BinaryOpOnnx::run(MNN::OpT* dstOp, const onnx::NodeProto* onnxNode, OnnxScope* scope) {
    const auto &originalType = onnxNode->op_type();
    const int inputSize = static_cast<int>(dstOp->inputIndexes.size());
    const bool variadic = originalType == "Max" || originalType == "Min" || originalType == "Sum";
    if (variadic && inputSize == 1) {
        dstOp->type = MNN::OpType_Identity;
        dstOp->main.type = MNN::OpParameter_NONE;
        return;
    }
    if (inputSize < 2 || (inputSize > 2 && !variadic)) {
        DLOG(FATAL) << "Unsupported input count " << inputSize << " for " << originalType;
        return;
    }

    auto param = new MNN::BinaryOpT;
    dstOp->main.value = param;
#define TO_BINARY_OP(src, dst) \
    if (originalType == src) { \
        param->opType = dst;   \
    }

    TO_BINARY_OP("Add", MNN::BinaryOpOperation_ADD);
    TO_BINARY_OP("And", MNN::BinaryOpOperation_MUL);
    TO_BINARY_OP("Div", MNN::BinaryOpOperation_REALDIV);
    TO_BINARY_OP("Mul", MNN::BinaryOpOperation_MUL);
    TO_BINARY_OP("Equal", MNN::BinaryOpOperation_EQUAL);
    TO_BINARY_OP("Less", MNN::BinaryOpOperation_LESS);
    TO_BINARY_OP("LessOrEqual", MNN::BinaryOpOperation_LESS_EQUAL);
    TO_BINARY_OP("Greater", MNN::BinaryOpOperation_GREATER);
    TO_BINARY_OP("GreaterOrEqual", MNN::BinaryOpOperation_GREATER_EQUAL);
    TO_BINARY_OP("Max", MNN::BinaryOpOperation_MAXIMUM);
    TO_BINARY_OP("Min", MNN::BinaryOpOperation_MINIMUM);
    if (originalType == "Mod") {
        int fmod = 0;
        for (const auto& attrProto : onnxNode->attribute()) {
            if (attrProto.name() == "fmod") {
                fmod = attrProto.i();
            }
        }
        param->opType = MNN::BinaryOpOperation_MOD;
        if (fmod != 0) {
            auto type = MNN::DataType_DT_INVALID;
            const auto output = scope->mOutputs.find(onnxNode->output(0));
            if (output != scope->mOutputs.end()) {
                type = convertDataType(output->second->type().tensor_type().elem_type());
            }
            for (auto index : dstOp->inputIndexes) {
                if (type != MNN::DataType_DT_INVALID) {
                    break;
                }
                type = modInputType(scope, index);
            }
            // MOD uses fmod for floats. Preserve the integer truncating path and
            // the original converter mapping when neither operand has a known type.
            if (type != MNN::DataType_DT_FLOAT && type != MNN::DataType_DT_HALF && type != MNN::DataType_DT_BFLOAT16) {
                param->opType = MNN::BinaryOpOperation_FLOORMOD;
            }
        }
    }
    TO_BINARY_OP("Pow", MNN::BinaryOpOperation_POW);
    TO_BINARY_OP("Sub", MNN::BinaryOpOperation_SUB);
    TO_BINARY_OP("Sum", MNN::BinaryOpOperation_ADD);
    TO_BINARY_OP("Or", MNN::BinaryOpOperation_LOGICALOR);
    TO_BINARY_OP("Xor", MNN::BinaryOpOperation_LOGICALXOR);
#undef TO_BINARY_OP

    if (originalType == "BitShift") {
        for (int i = 0; i < onnxNode->attribute_size(); ++i) {
            const auto& attributeProto = onnxNode->attribute(i);
            const auto& attributeName  = attributeProto.name();
            if (attributeName == "direction") {
                if (attributeProto.s() == "LEFT") {
                    param->opType = MNN::BinaryOpOperation_LEFTSHIFT;
                } else {
                    param->opType = MNN::BinaryOpOperation_RIGHTSHIFT;
                }
            }
        }
    }

    // Pack requires identical shapes. Fold variadic inputs in order so that
    // each binary operation can broadcast its operands independently.
    if (inputSize > 2) {
        int lhs = dstOp->inputIndexes[0];
        for (int i = 1; i < inputSize - 1; ++i) {
            std::unique_ptr<MNN::OpT> step(new MNN::OpT);
            step->name = dstOp->name + "/binary_" + std::to_string(i);
            while (scope->lookupTensor(step->name) >= 0 || scope->mInitializers.count(step->name)) {
                step->name += "_";
            }
            step->type = MNN::OpType_BinaryOp;
            step->main.type = MNN::OpParameter_BinaryOp;
            step->main.value = new MNN::BinaryOpT(*param);
            step->inputIndexes = {lhs, dstOp->inputIndexes[i]};
            lhs = scope->declareTensor(step->name);
            step->outputIndexes = {lhs};
            scope->oplists().emplace_back(std::move(step));
        }
        dstOp->inputIndexes = {lhs, dstOp->inputIndexes.back()};
    }
}

REGISTER_CONVERTER(BinaryOpOnnx, Add);
REGISTER_CONVERTER(BinaryOpOnnx, And);
REGISTER_CONVERTER(BinaryOpOnnx, Sum);
REGISTER_CONVERTER(BinaryOpOnnx, Sub);
REGISTER_CONVERTER(BinaryOpOnnx, Div);
REGISTER_CONVERTER(BinaryOpOnnx, Mul);
REGISTER_CONVERTER(BinaryOpOnnx, Pow);
REGISTER_CONVERTER(BinaryOpOnnx, Equal);
REGISTER_CONVERTER(BinaryOpOnnx, Less);
REGISTER_CONVERTER(BinaryOpOnnx, LessOrEqual);
REGISTER_CONVERTER(BinaryOpOnnx, Greater);
REGISTER_CONVERTER(BinaryOpOnnx, GreaterOrEqual);
REGISTER_CONVERTER(BinaryOpOnnx, Max);
REGISTER_CONVERTER(BinaryOpOnnx, Min);
REGISTER_CONVERTER(BinaryOpOnnx, Mod);
REGISTER_CONVERTER(BinaryOpOnnx, Or);
REGISTER_CONVERTER(BinaryOpOnnx, Xor);
REGISTER_CONVERTER(BinaryOpOnnx, BitShift);
