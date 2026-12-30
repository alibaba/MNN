//
//  OnnxDequantizeLinear.cpp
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

static VARP _Int8ToFloat(VARP x, VARP scale, VARP zero) {
    MNN_ASSERT(scale->getInfo() && zero->getInfo());
    MNN_ASSERT(scale->getInfo()->size == zero->getInfo()->size || zero->getInfo()->size <= 1);
    auto size = 1;
    if (scale->getInfo()->size > 1) {
        size = scale->getInfo()->size;
    }
    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_Int8ToFloat;
    op->main.type = OpParameter_QuantizedFloatParam;
    op->main.value = new QuantizedFloatParamT;
    op->main.AsQuantizedFloatParam()->tensorScale.resize(size);
    if (scale->readMap<float>()) {
        ::memcpy(op->main.AsQuantizedFloatParam()->tensorScale.data(), scale->readMap<float>(), size * sizeof(float));
    }
    op->main.AsQuantizedFloatParam()->floatzeros.resize(size);
    if (zero->readMap<float>()) {
        auto zerosize = 1;
        if (zero->getInfo()->size > 1) {
            zerosize = zero->getInfo()->size;
        }
        ::memcpy(op->main.AsQuantizedFloatParam()->floatzeros.data(), zero->readMap<float>(), zerosize * sizeof(float));
        // A scalar zero point applies to every channel of a per-axis scale.
        if (zerosize == 1) {
            auto& zeros = op->main.AsQuantizedFloatParam()->floatzeros;
            std::fill(zeros.begin(), zeros.end(), zero->readMap<float>()[0]);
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

class OnnxDequantizeLinearTransform : public OnnxExtraManager::Transform {
public:
    virtual EXPRP onExecute(EXPRP expr) const override {
        auto op = expr->get();
        MNN_ASSERT(op->type() == OpType_Extra);
        auto inputs = expr->inputs();
        if (inputs.size() < 2) {
            MNN_ERROR("Onnx QuantizeLinear input error: inputs size<2\n");
            return nullptr;
        }
        bool int32Dequant = false;
        auto input = inputs[0];
        auto scale = inputs[1];

        // The zero point type selects the uint8 offset for runtime inputs. ONNX requires it to match the input type,
        // so they only differ when the input is MNN's own QuantizeLinear output, which stores uint8 as int8 - 128.
        auto dataType      = halide_type_int;
        bool zeroTypeKnown = false;
        VARP zeropoint = _Const(0.f);
        if (inputs.size() > 2) {
            if (inputs[2]->getInfo()) {
                dataType      = static_cast<halide_type_code_t>(inputs[2]->getInfo()->type.code);
                zeroTypeKnown = true;
            }
            zeropoint = _Cast<float>(inputs[2]);

        }
        int axis      = 1;
        int rank      = -1;
        int scaleSize = scale->getInfo() ? scale->getInfo()->size : -1;
        // A dynamic scale of unknown length is broadcast along the axis when the input rank is known.
        bool perAxis = _readQuantAxis(expr, axis) && (scaleSize > 1 || (scaleSize < 0 && input->getInfo()));
        if (perAxis && !_resolveQuantAxis(input, scaleSize, axis, rank, "DequantizeLinear")) {
            return nullptr;
        }
        // Broadcast view of a per-axis parameter: its length at axis and 1 elsewhere. Scalars stay unchanged.
        auto broadcast = [perAxis, axis, rank](VARP v) -> VARP {
            if (!perAxis || rank < 0 || (v->getInfo() && v->getInfo()->size <= 1)) {
                return v;
            }
            std::vector<int> shape(rank, 1);
            shape[axis] = -1;
            return _Reshape(v, shape);
        };
        
        std::vector<int32_t> inputDim = {};
        if (input->getInfo()) {
            inputDim       = input->getInfo()->dim;
            auto inputType = static_cast<halide_type_code_t>(input->getInfo()->type.code);
            if (input->getInfo()->type.bits == 32) {
                // from onnx document.
                auto floatinput = _Cast<float>(input);
                auto output = floatinput * broadcast(scale);
                output->expr().first->setName(expr->name());
                return output->expr().first;
            }
            // Constant inputs keep the input type: a QuantizeLinear output folded on an x86 converter host already
            // holds int8 + 128 (the x86 int8 storage), and existing constant chains rely on the zero offset.
            if (!zeroTypeKnown || nullptr != input->readMap<int8_t>()) {
                dataType = inputType;
            }
            if (inputType == halide_type_uint && input->readMap<uint8_t>()) {
                auto floatinput = _Cast<float>(input);
                auto output = (floatinput - broadcast(zeropoint)) * broadcast(scale);
                output->expr().first->setName(expr->name());
                return output->expr().first;
            }
        }
        auto offset = _Const(0.f);
        if (dataType == halide_type_uint) {
            offset = _Const(128.f);
        }
        std::unique_ptr<MNN::OpT> iden(new MNN::OpT);
        iden->type = OpType_Int8ToFloat;

        // Legacy per-oc convolution weight, also taken when the axis attribute is absent.
        if (input->getInfo() && input->getInfo()->dim.size() == 4 && input->readMap<int8_t>() != nullptr &&
            (!perAxis || axis == 0)) { // convolution weight
            auto shape_ = input->getInfo()->dim;
            int size = scale->getInfo()->dim[0];
            // [oc,ic,kx,ky] -> [ic,oc,kx,ky]
            auto x = _Permute(input, {1, 0, 2, 3});
            auto y = _Int8ToFloat(x, scale, zeropoint - offset);
            y->expr().first->setName(expr->name());
            return y->expr().first;
        }
        if (perAxis && rank >= 0 && scale->readMap<float>() != nullptr) {
            // Int8ToFloat scales dim 1 (dim 0 for 1-D) at runtime, but constant folding broadcasts its scale on
            // the last axis, so it is only exact for constants when both agree with the ONNX axis.
            const int kernelAxis = rank >= 2 ? 1 : 0;
            bool constInput      = input->getInfo()->type.bits == 8 && input->readMap<int8_t>() != nullptr;
            if (constInput && (axis != kernelAxis || axis != rank - 1)) {
                auto output = (_Cast<float>(input) - broadcast(zeropoint)) * broadcast(scale);
                output->expr().first->setName(expr->name());
                return output->expr().first;
            }
            if (!constInput && axis != kernelAxis) {
                // Swap the ONNX axis into dim 1 for the kernel and swap the result back to the original layout.
                std::vector<int> perm;
                for (int i = 0; i < rank; ++i) {
                    perm.push_back(i);
                }
                perm[1]     = axis;
                perm[axis]  = 1;
                auto output = _Permute(_Int8ToFloat(_Permute(input, perm), scale, zeropoint - offset), perm);
                output->expr().first->setName(expr->name());
                return output->expr().first;
            }
        }
        if (scale->readMap<float>() && input->getInfo() && input->getInfo()->type.bits == 8) { // matmul B const
            auto newvar = _Int8ToFloat(input, scale, (zeropoint- offset));
            newvar->expr().first->setName(expr->name());
            return newvar->expr().first;
        }
        
        if (scale->readMap<float>() == nullptr) { // dynamic layer's input
            auto int8ToFloatvar = _Int8ToFloat(input, _Const(1.0f), _Const(0.f));
            auto output = (int8ToFloatvar - broadcast(zeropoint)) * broadcast(scale);
            output->expr().first->setName(expr->name());
            return output->expr().first;
        }
        auto newvar = _Int8ToFloat(input, scale, (zeropoint- offset));
        newvar->expr().first->setName(expr->name());
        return newvar->expr().first;
        
        
    }
};

static auto gRegister = []() {
    OnnxExtraManager::get()->insert("DequantizeLinear",
                                    std::shared_ptr<OnnxExtraManager::Transform>(new OnnxDequantizeLinearTransform));
    return true;
}();

} // namespace Express
} // namespace MNN