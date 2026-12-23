//
//  ShapeHyperConnection.cpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "core/AttentionCommon.hpp"
#include "shape/SizeComputer.hpp"

namespace MNN {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
class HyperConnectionSizeComputer : public SizeComputer {
    bool onComputeSize(const Op* op, const std::vector<Tensor*>& inputs,
                       const std::vector<Tensor*>& outputs) const override {
        HyperConnectionConfig config;
        if (!validateHyperConnection(op, inputs, &config) ||
            outputs.size() != (config.phase == 1 ? 1 + config.hasInject : 1)) {
            return false;
        }
        for (int i = 0; i < outputs.size(); ++i) {
            auto output = outputs[i];
            if (!output) {
                return false;
            }
            int width = config.streams * config.hiddenSize;
            if (config.phase == 1) {
                width = i == 0 ? config.rank : config.streams;
            } else if (config.phase == 2) {
                width = config.hiddenSize;
            }
            TensorUtils::getDescribe(output)->dimensionFormat = TensorUtils::getDescribe(inputs[0])->dimensionFormat;
            output->buffer().type = inputs[0]->getType();
            TensorUtils::setShape(output, {inputs[0]->length(0), inputs[0]->length(1), width});
        }
        return validateHyperConnection(op, inputs, outputs);
    }
};
#endif
REGISTER_SHAPE_INPUTS_TRANSFORMER_FUSE(HyperConnectionSizeComputer, OpType_HyperConnection);
} // namespace MNN
