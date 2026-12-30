//
//  OnnxQuantizeLinear.cpp
//  MNNConverter
//
//  Created by MNN on 2023/03/03.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/expr/Expr.hpp>
#include "MNN_generated.h"
#include "OnnxExtraManager.hpp"
#include "onnx.pb.h"

namespace MNN {
namespace Express {

static VARP _Float2Int8(VARP x, VARP scale, VARP zero, DataType outputType) {
    int size = 1;
    if (scale->getInfo()->size > 1) {
        size = scale->getInfo()->size;
    }
    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_FloatToInt8;
    op->main.type = OpParameter_QuantizedFloatParam;
    op->main.value = new QuantizedFloatParamT;
    auto param = op->main.AsQuantizedFloatParam();
    // Keep the ONNX element type for DequantizeLinear. FloatToInt8 stores both types as signed bytes.
    param->outputDataType = outputType;
    auto scales = scale->readMap<float>();
    param->tensorScale.assign(scales, scales + size);
    auto zeros = zero->readMap<float>();
    if (zero->getInfo()->size == 1) {
        param->floatzeros.assign(size, zeros[0]);
    } else {
        param->floatzeros.assign(zeros, zeros + size);
    }
    return Variable::create(Expr::create(op.get(), {x}));
}

/* Given a float input value x, it quantizes x to corresponding int8 value quant_x using scales and zeroPoint. */
class OnnxQuantizeLinearTransform : public OnnxExtraManager::Transform {
public:
    virtual EXPRP onExecute(EXPRP expr) const override {
        auto op = expr->get();
        MNN_ASSERT(op->type() == OpType_Extra);
        auto inputs = expr->inputs();
        if (inputs.size() < 2) {
            MNN_ERROR("Onnx QuantizeLinear input error: inputs size<2\n");
            return nullptr;
        }
        auto input = inputs[0];
        auto scale = inputs[1];
        // Without y_zero_point or output_dtype, ONNX specifies uint8 with zero point 0.
        auto outputType = DataType_DT_UINT8;
        VARP zeropoint = _Const(0.f);
        if (inputs.size() > 2 && nullptr != inputs[2]) {
            zeropoint = _Cast<float>(inputs[2]);
            auto info = inputs[2]->getInfo();
            outputType = info && info->type.code == halide_type_uint ? DataType_DT_UINT8 : DataType_DT_INT8;
        } else if (auto attrs = op->main_as_Extra()->attr()) {
            for (auto attr : *attrs) {
                if (attr->key()->str() == "output_dtype" && attr->i() != onnx::TensorProto_DataType_UNDEFINED) {
                    outputType = attr->i() == onnx::TensorProto_DataType_UINT8 ? DataType_DT_UINT8 : DataType_DT_INT8;
                    break;
                }
            }
        }
        if (outputType == DataType_DT_UINT8) {
            zeropoint = zeropoint - _Const(128.f);
        }
        MNN_ASSERT(scale->readMap<float>() != nullptr);
        auto newvar = _Float2Int8(input, _Reciprocal(scale), zeropoint, outputType);
        newvar->expr().first->setName(expr->name());
        return newvar->expr().first;
    }
};

static auto gRegister = []() {
    OnnxExtraManager::get()->insert("QuantizeLinear",
                                    std::shared_ptr<OnnxExtraManager::Transform>(new OnnxQuantizeLinearTransform));
    return true;
}();

} // namespace Express
} // namespace MNN
