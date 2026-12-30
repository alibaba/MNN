//
//  EyeLikeOnnx.cpp
//  MNNConverter
//
//  Created by MNN on 2019/05/22.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "onnxOpConverter.hpp"

DECLARE_OP_CONVERTER(EyeLikeOnnx);

MNN::OpType EyeLikeOnnx::opType() {
    return MNN::OpType_EyeLike;
}
MNN::OpParameter EyeLikeOnnx::type() {
    return MNN::OpParameter_NONE;
}

void EyeLikeOnnx::run(MNN::OpT *dstOp, const onnx::NodeProto *onnxNode, OnnxScope* scope) {
    int k = 0;
    auto dtype = MNN::DataType_DT_INVALID;
    for (int i = 0; i < onnxNode->attribute_size(); ++i) {
        const auto &attr = onnxNode->attribute(i);
        const auto &attrName  = attr.name();
        if (attrName == "k") {
            k = attr.i();
        } else if (attrName == "dtype") {
            dtype = convertDataType(attr.i());
            if (dtype == MNN::DataType_DT_HALF) {
                dtype = MNN::DataType_DT_FLOAT;
            }
        }
    }
    dstOp->inputIndexes.push_back(scope->buildIntConstOp({k}, dstOp->name + "/k"));
    if (dtype == MNN::DataType_DT_INVALID) {
        return;
    }

    // EyeLike inherits its input type. Apply dtype to the generated zeros and ones.
    std::unique_ptr<MNN::OpT> eye(new MNN::OpT);
    eye->type = MNN::OpType_EyeLike;
    eye->name = dstOp->name + "/eye";
    while (scope->lookupTensor(eye->name) >= 0) {
        eye->name += "_";
    }
    eye->inputIndexes = std::move(dstOp->inputIndexes);
    eye->outputIndexes = {scope->declareTensor(eye->name)};
    dstOp->inputIndexes = eye->outputIndexes;
    scope->oplists().emplace_back(std::move(eye));

    dstOp->type = MNN::OpType_Cast;
    dstOp->main.type = MNN::OpParameter_CastParam;
    auto cast = new MNN::CastParamT;
    cast->srcT = MNN::DataType_MAX;
    cast->dstT = dtype;
    dstOp->main.value = cast;
}

REGISTER_CONVERTER(EyeLikeOnnx, EyeLike);
