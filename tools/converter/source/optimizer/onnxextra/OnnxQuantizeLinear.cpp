//
//  OnnxQuantizeLinear.cpp
//  MNNConverter
//
//  Created by MNN on 2023/03/03.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/expr/Expr.hpp>
#include <algorithm>
#include "MNN_generated.h"
#include "OnnxExtraManager.hpp"

namespace MNN {
namespace Express {

static VARP _Float2Int8(VARP x, VARP scale, VARP zero) {
    int size = 1;
    if (scale->getInfo()->size > 1) {
        size = scale->getInfo()->size;
    }
    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_FloatToInt8;
    op->main.type = OpParameter_QuantizedFloatParam;
    op->main.value = new QuantizedFloatParamT;
    op->main.AsQuantizedFloatParam()->tensorScale.resize(size);
    ::memcpy(op->main.AsQuantizedFloatParam()->tensorScale.data(), scale->readMap<float>(), size * sizeof(float));
    auto& zeros = op->main.AsQuantizedFloatParam()->floatzeros;
    zeros.resize(size);
    auto zeroInfo = zero->getInfo();
    auto zeroPtr  = zero->readMap<float>();
    if (nullptr != zeroInfo && nullptr != zeroPtr) {
        // ONNX allows a scalar zero point with a per-axis scale, so replicate it instead of reading past its end.
        if (zeroInfo->size == 1) {
            std::fill(zeros.begin(), zeros.end(), zeroPtr[0]);
        } else {
            ::memcpy(zeros.data(), zeroPtr, std::min(static_cast<int>(zeroInfo->size), size) * sizeof(float));
        }
    }
    return Variable::create(Expr::create(op.get(), {x}));
}

// Reads the optional ONNX "axis" attribute, returns false when the node does not carry it.
static bool _readQuantAxis(EXPRP expr, int& axis) {
    auto extra = expr->get()->main_as_Extra();
    if (nullptr == extra || nullptr == extra->attr()) {
        return false;
    }
    for (int i = 0; i < extra->attr()->size(); ++i) {
        auto attr = extra->attr()->GetAs<Attribute>(i);
        if (nullptr != attr->key() && attr->key()->str() == "axis") {
            axis = attr->i();
            return true;
        }
    }
    return false;
}

// Normalizes an explicit per-axis quantization axis and checks it against the input rank and scale length.
// An unknown rank is accepted only for axis 1, which is the channel the quantize kernels already use. Dims of
// size 1 are not checked because the converter uses 1 as placeholder for dynamic dims.
static bool _resolveQuantAxis(VARP input, int scaleSize, int& axis, int& rank, const char* opName) {
    rank      = -1;
    auto info = input->getInfo();
    if (nullptr == info) {
        if (axis == 1) {
            return true;
        }
        MNN_ERROR("Onnx %s: per-axis axis=%d needs a known input rank\n", opName, axis);
        return false;
    }
    rank = static_cast<int>(info->dim.size());
    if (axis < -rank || axis >= rank) {
        MNN_ERROR("Onnx %s: axis=%d is out of range for rank %d\n", opName, axis, rank);
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    if (scaleSize > 1 && info->dim[axis] > 1 && info->dim[axis] != scaleSize) {
        MNN_ERROR("Onnx %s: scale length %d does not match input dim %d at axis %d\n", opName, scaleSize,
                  info->dim[axis], axis);
        return false;
    }
    return true;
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
        auto dataType = halide_type_int;
        VARP zeropoint = _Const(0.f);
        auto offset = _Const(0.f);
        if (inputs.size() > 2) {
            zeropoint = _Cast<float>(inputs[2]);
            if (inputs[2]->getInfo()) {
                dataType = static_cast<halide_type_code_t>(inputs[2]->getInfo()->type.code);
            }
        }
        if (dataType == halide_type_uint) {
            offset = _Const(128.f);
        }
        MNN_ASSERT(scale->readMap<float>() != nullptr);
        int axis     = 1;
        int rank     = -1;
        bool perAxis = _readQuantAxis(expr, axis) && scale->getInfo() && scale->getInfo()->size > 1;
        if (perAxis && !_resolveQuantAxis(input, scale->getInfo()->size, axis, rank, "QuantizeLinear")) {
            return nullptr;
        }
        // FloatToInt8 applies vector scales along dim 1 (dim 0 for 1-D input), so swap the ONNX axis into dim 1
        // and swap the int8 result back to the original layout.
        std::vector<int> perm;
        if (perAxis && rank >= 2 && axis != 1) {
            for (int i = 0; i < rank; ++i) {
                perm.push_back(i);
            }
            perm[1]    = axis;
            perm[axis] = 1;
            input      = _Permute(input, perm);
        }
        auto newvar = _Float2Int8(input, _Reciprocal(scale), zeropoint - offset);
        if (!perm.empty()) {
            newvar = _Permute(newvar, perm);
        }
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
