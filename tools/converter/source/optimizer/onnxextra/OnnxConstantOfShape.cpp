//
//  OnnxConstantOfShape.cpp
//  MNNConverter
//
//  Created by MNN on 2019/10/31.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "MNN_generated.h"
#include "OnnxExtraManager.hpp"
#include "half.hpp"

namespace MNN {
namespace Express {

template <typename T>
static void ResizeAndCopyData(std::vector<uint8_t> *vec_data, const T *src, const std::vector<int> &shape) {
    int64_t count = sizeof(T);
    for (const auto &d : shape) {
        count *= d;
    }
    MNN_ASSERT(count > 0);

    vec_data->resize(count);
    memcpy(vec_data->data(), src, count);
}

class OnnxConstantOfShapeTransform : public OnnxExtraManager::Transform {
public:
    virtual EXPRP onExecute(EXPRP expr) const override {
        auto inputs = expr->inputs();
        MNN_THROW_CHECK(1 == inputs.size(), "Onnx ConstantOfShape should have one input!");

        std::unique_ptr<OpT> mnnFill(new OpT);
        mnnFill->name                   = expr->name();
        mnnFill->defaultDimentionFormat = MNN_DATA_FORMAT_NCHW;
        mnnFill->type                   = OpType_Fill;
        mnnFill->main.type              = OpParameter_NONE;
        mnnFill->main.value             = nullptr;

        std::vector<uint8_t> tensor_data;
        std::vector<int> tensor_shape;
        halide_type_t data_type = halide_type_of<float>();
        auto extraParam         = expr->get()->main_as_Extra();
        // https://github.com/onnx/onnx/blob/master/docs/Operators.md#attributes-12
        VARP const_shape = _Scalar<float>(0.0f);
        if (extraParam->attr() != nullptr) {
            for (int i = 0; i < extraParam->attr()->size(); ++i) {
                auto attr       = extraParam->attr()->GetAs<Attribute>(i);
                const auto &key = attr->key()->str();
                if (key == "value") {
                    auto blob = attr->tensor();
                    if (blob == nullptr) {
                        MNN_ERROR("ConstantOfShape value tensor is missing.");
                        return nullptr;
                    }
                    // Process tensor shape.
                    if (blob->dims() != nullptr) {
                        tensor_shape.resize(blob->dims()->size());
                        for (int j = 0; j < tensor_shape.size(); ++j) {
                            tensor_shape[j] = blob->dims()->Get(j);
                        }
                    }

                    if (blob->dataType() == DataType_DT_INT32 && blob->int32s() != nullptr) {
                        data_type = halide_type_of<int32_t>();
                        ResizeAndCopyData<int32_t>(&tensor_data, blob->int32s()->data(), tensor_shape);
                    } else if (blob->dataType() == DataType_DT_INT64 && blob->int64s() != nullptr) {
                        data_type = halide_type_of<int64_t>();
                        ResizeAndCopyData<int64_t>(&tensor_data, blob->int64s()->data(), tensor_shape);
                    } else if (blob->dataType() == DataType_DT_FLOAT && blob->float32s() != nullptr) {
                        data_type = halide_type_of<float>();
                        ResizeAndCopyData<float>(&tensor_data, blob->float32s()->data(), tensor_shape);
                    } else if (blob->dataType() == DataType_DT_INT8 && blob->int8s() != nullptr) {
                        data_type = halide_type_of<int8_t>();
                        ResizeAndCopyData<int8_t>(&tensor_data, blob->int8s()->data(), tensor_shape);
                    } else if (blob->dataType() == DataType_DT_UINT8 && blob->uint8s() != nullptr) {
                        data_type = halide_type_of<uint8_t>();
                        ResizeAndCopyData<uint8_t>(&tensor_data, blob->uint8s()->data(), tensor_shape);
                    } else if (blob->dataType() == DataType_DT_BFLOAT16 && blob->uint8s() != nullptr) {
                        data_type = halide_type_t(halide_type_bfloat, 16);
                        ResizeAndCopyData<uint16_t>(
                            &tensor_data, reinterpret_cast<const uint16_t*>(blob->uint8s()->data()), tensor_shape);
                    } else if (blob->dataType() == DataType_DT_HALF && blob->uint8s() != nullptr) {
                        int64_t count = 1;
                        for (const auto& d : tensor_shape) {
                            count *= d;
                        }
                        data_type = halide_type_of<float>();
                        tensor_data.resize(count * sizeof(float));
                        auto dst = reinterpret_cast<float*>(tensor_data.data());
                        auto src = reinterpret_cast<const half_float::half*>(blob->uint8s()->data());
                        for (int64_t j = 0; j < count; ++j) {
                            dst[j] = static_cast<float>(src[j]);
                        }
                    } else {
                        MNN_ERROR("ConstantOfShape: unsupported value data type %d.", (int)blob->dataType());
                        return nullptr;
                    }
                    const_shape = _Const(static_cast<const void *>(tensor_data.data()), tensor_shape, NCHW, data_type);
                    break; // Break out of the loop if value has been processed.
                }
            }
        }
        return Expr::create(mnnFill.get(), {inputs[0], const_shape});
    }
};

static auto gRegister = []() {
    OnnxExtraManager::get()->insert("ConstantOfShape",
                                    std::shared_ptr<OnnxExtraManager::Transform>(new OnnxConstantOfShapeTransform));
    return true;
}();

} // namespace Express
} // namespace MNN
