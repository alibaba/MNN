//
//  OnnxConvolutionMerge.cpp
//  MNNConverter
//
//  Created by MNN on 2019/10/16.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "MNN_generated.h"
#include "OnnxExtraManager.hpp"
#include "core/OpCommonUtils.hpp"

namespace MNN {
namespace Express {

static int convSpatialDim(EXPRP expr) {
    auto attrs = expr->get()->main_as_Extra()->attr();
    for (int i = 0; i < attrs->size(); ++i) {
        auto attr = attrs->GetAs<Attribute>(i);
        if (attr->key()->str() == "kernel_shape") {
            return attr->list()->i()->size();
        }
    }
    return -1;
}

static EXPRP _transformConv3D(EXPRP expr) {
    auto inputs         = expr->inputs();
    const int inputSize = inputs.size();
    if (inputSize != 3 && inputSize != 2) {
        MNN_ERROR("Convolution3D Input ERROR!\n");
        return nullptr;
    }
    auto weight = inputs[1];
    
    auto weightInfo = weight->getInfo();
    auto weightPtr = weight->readMap<float>();
    if (nullptr == weightInfo || nullptr == weightPtr) {
        MNN_ERROR("Convolution3D should has constant weight!\n");
        return nullptr;
    }
    auto& weightShape = weightInfo->dim;
    
    auto extraParam = expr->get()->main_as_Extra();
    std::string originalOpType(extraParam->type()->c_str());
    bool isDeconv = originalOpType == "ConvTranspose";
    int co    = weightShape[0];
    int ci    = weightShape[1];
    int depth = weightShape[2];
    int kh    = weightShape[3];
    int kw    = weightShape[4];
    if (isDeconv) {
        co = weightShape[1];
        ci = weightShape[0];
    }
    std::unique_ptr<MNN::Convolution3DCommonT> common(new MNN::Convolution3DCommonT);
    common->pads = {0, 0, 0, 0, 0, 0};
    common->dilates = {1, 1, 1};
    common->kernels = {1, 1, 1};
    common->strides = {1, 1, 1};
    const int attrSize = extraParam->attr()->size();
    std::vector<int> outputPadding;
    bool autoPadOverridePads = false;
    MNN::PadMode autoPadMode = MNN::PadMode_CAFFE;
    for (int i = 0; i < attrSize; ++i) {
        auto attr       = extraParam->attr()->GetAs<Attribute>(i);
        const auto& key = attr->key()->str();
        if (key == "auto_pad") {
            const auto& autoPad = attr->s()->str();
            if (autoPad == "NOTSET") {
                common->padMode = MNN::PadMode_CAFFE;
            } else if (autoPad == "SAME_UPPER" || autoPad == "SAME_LOWER") {
                autoPadMode = MNN::PadMode_SAME;
                autoPadOverridePads = true;
            } else if (autoPad == "VALID") {
                autoPadMode = MNN::PadMode_VALID;
                autoPadOverridePads = true;
            } else {
                MNN_ERROR("Conv3D auto_pad not support %s\n", autoPad.c_str());
                return nullptr;
            }
        } else if (key == "dilations") {
            auto values     = attr->list()->i()->data();
            common->dilates = std::vector<int>({values[0], values[1], values[2]});
        } else if (key == "group") {
            common->group = attr->i();
        } else if (key == "strides") {
            auto values     = attr->list()->i()->data();
            common->strides = std::vector<int>({values[0], values[1], values[2]});
        } else if (key == "pads") {
            auto values     = attr->list()->i()->data();
            common->padMode = MNN::PadMode_CAFFE;
            const int size = attr->list()->i()->size();
            MNN_ASSERT(size == 6);
            for (int k = 0; k < size; ++k) {
                common->pads[k] = values[k];
            }
        } else if (key == "output_padding") {
            // only valid in ConvTranspose
            auto dataList  = attr->list();
            const int size = dataList->i()->size();
            for (int k = 0; k < size; ++k) {
                outputPadding.push_back(dataList->i()->data()[k]);
            }
        } else if (key == "output_shape") {
            // TODO: Support outputshape
            MNN_ERROR("ConvTranspose3d currently not support output_shape");
        }
    }
    common->outPads = outputPadding;
    if (autoPadOverridePads) {
        // ONNX spec: explicit pads are ignored when auto_pad is SAME_* or VALID, regardless of attribute order.
        // For SAME, the real pads are derived later from the shapes (Convolution3DTurn2D / GeometryConv3D).
        common->padMode = autoPadMode;
        common->pads    = {0, 0, 0, 0, 0, 0};
    }

    common->relu = common->relu6 = false;
    if (isDeconv) {
        common->outputCount = co * common->group; // deconv set inputCount to be ci, dw to be group
        common->inputCount = ci;
    } else {
        common->outputCount = co;
        common->inputCount  = ci * common->group; // conv set inputCount to be ci, dw to be group
    }
    common->kernels = std::vector<int>({depth, kh, kw});
    std::unique_ptr<Convolution3DT> conv3d(new MNN::Convolution3DT);
    conv3d->weight.resize(weightInfo->size);
    ::memcpy(conv3d->weight.data(), weightPtr, weightInfo->size * sizeof(float));
    conv3d->bias.resize(co);
    std::fill(conv3d->bias.begin(), conv3d->bias.end(), 0.0f);
    bool needExtraBias = false;
    if (inputSize == 3) {
        auto biasDataPtr = inputs[2]->readMap<float>();
        if (nullptr != biasDataPtr) {
            ::memcpy(conv3d->bias.data(), biasDataPtr, co * sizeof(float));
        } else {
            needExtraBias = true;
        }
    }
    conv3d->common.reset(common.release());;

    std::unique_ptr<OpT> newOp(new OpT);
    newOp->name       = expr->name();
    newOp->type       = isDeconv ? OpType_ConvTranspose3D : OpType_Convolution3D;
    newOp->main.type  = OpParameter_Convolution3D;
    newOp->main.value = conv3d.release();

    auto newExpr = Expr::create(newOp.get(), {inputs[0]}, 1);
    if (needExtraBias) {
        auto newVar = _Add(Variable::create(newExpr), inputs[2]);
        newExpr = newVar->expr().first;
    }
    return newExpr;
}

class OnnxConvolutionTransform : public OnnxExtraManager::Transform {
public:
    virtual EXPRP onExecute(EXPRP expr) const override {
        if (convSpatialDim(expr) == 3) {
            return _transformConv3D(expr);
        }
        auto inputs         = expr->inputs();
        const int inputSize = static_cast<int32_t>(inputs.size());
        auto x            = inputs[0];
        if (inputSize != 3 && inputSize != 2) {
            MNN_ERROR("Convolution Input ERROR!\n");
            return nullptr;
        }
        auto weight = inputs[1];
        auto weight_expr = weight->expr().first;
        bool weightIden = false;
        bool xIden = false;
        if (weight_expr->get()) {
            weightIden = weight_expr->get()->type() == OpType_Int8ToFloat;
        }
        if (inputs[0]->expr().first->get()) {
            xIden = inputs[0]->expr().first->get()->type() == OpType_Int8ToFloat;
        }
        if (false == weightIden && nullptr == weight->getInfo()) {
            MNN_ERROR("Convolution should know weight shape infromation!\n");
            return nullptr;
        }
        INTS weightShape = weight->getInfo()->dim;
        
        bool convertToConvint8 = false;

        auto op         = expr->get();
        auto extraParam = op->main_as_Extra();
        std::string originalOpType(extraParam->type()->c_str());
        bool isDeconv = originalOpType == "ConvTranspose";

        int co = weightShape[0];
        int ci = weightShape[1];
        int kh = weightShape[2];
        int kw = 1;
        if (weightShape.size() >= 4) {
            kw = weightShape[3];
        }

        if (isDeconv) {
            co = weightShape[1];
            ci = weightShape[0];
        }
        if (weightIden) {
            co = weightShape[1];
            ci = weightShape[0];
        }

        int group           = 1;
        int dilation_h      = 1;
        int dilation_w      = 1;
        int stride_h        = 1;
        int stride_w        = 1;
        PadMode modePadding = PadMode_CAFFE;
        std::string autoPad = "NOTSET";
        std::vector<int> outputPadding;
        std::vector<int> inputPadding;
        std::vector<int> outputShape;

        const int attrSize = extraParam->attr()->size();
        for (int i = 0; i < attrSize; ++i) {
            auto attr       = extraParam->attr()->GetAs<Attribute>(i);
            const auto& key = attr->key()->str();
            if (key == "dilations") {
                auto dataList = attr->list();
                dilation_h    = dataList->i()->data()[0];
                if (dataList->i()->size() >= 2) {
                    dilation_w      = dataList->i()->data()[1];
                }
            } else if (key == "group") {
                group = attr->i();
            } else if (key == "strides") {
                auto dataList = attr->list();
                stride_h      = dataList->i()->data()[0];
                if (dataList->i()->size() >= 2) {
                    stride_w      = dataList->i()->data()[1];
                }
            } else if (key == "auto_pad") {
                autoPad = attr->s()->str();
                if (autoPad == "NOTSET") {
                    modePadding = PadMode_CAFFE;
                } else if (autoPad == "SAME_UPPER" || autoPad == "SAME_LOWER") {
                    modePadding = PadMode_SAME;
                } else if (autoPad == "VALID") {
                    modePadding = PadMode_VALID;
                } else {
                    MNN_ERROR("Conv auto_pad not support %s\n", attr->s()->c_str());
                    return nullptr;
                }
            } else if (key == "pads") {
                auto dataList = attr->list();
                inputPadding.resize(dataList->i()->size());
                for (int v = 0; v < inputPadding.size(); v++) {
                    inputPadding[v] = dataList->i()->data()[v];
                }
                // Support Convolution 1D
                if (inputPadding.size() == 2) {
                    inputPadding = {inputPadding[0], 0, inputPadding[1], 0};
                }
            } else if (key == "output_padding") {
                // only valid in ConvTranspose
                auto dataList  = attr->list();
                const int size = dataList->i()->size();
                for (int k = 0; k < size; ++k) {
                    outputPadding.push_back(dataList->i()->data()[k]);
                }
                if (outputPadding.size() == 1) {
                    outputPadding = {outputPadding[0], 0};
                }
            } else if (key == "output_shape") {
                auto dataList = attr->list();
                outputShape.resize(dataList->i()->size());
                for (int v = 0; v < outputShape.size(); v++) {
                    outputShape[v] = dataList->i()->data()[v];
                }
            }
        }

        if (group < 1 || stride_h < 1 || stride_w < 1 || dilation_h < 1 || dilation_w < 1) {
            MNN_ERROR("%s has invalid parameters, group:%d, strides:[%d,%d], dilations:[%d,%d], all must be positive\n",
                      originalOpType.c_str(), group, stride_h, stride_w, dilation_h, dilation_w);
            return nullptr;
        }

        std::unique_ptr<Convolution2DT> convParam(new MNN::Convolution2DT);
        convParam->common.reset(new MNN::Convolution2DCommonT);
        auto common = convParam->common.get();

        // For old mnn compability
        if (inputPadding.size() >= 4) {
            common->padY = inputPadding[0];
            common->padX = inputPadding[1];
        }
        common->padMode = modePadding;

        // set param
        common->relu  = false;
        common->group = group;
        if (isDeconv) {
            common->outputCount = co * group; // deconv set inputCount to be ci, dw to be group
            common->inputCount = ci;
        } else {
            common->outputCount = co;
            common->inputCount  = ci * group; // conv set inputCount to be ci, dw to be group
        }
        common->kernelX = kw;
        common->kernelY = kh;
        common->dilateX = dilation_w;
        common->dilateY = dilation_h;
        common->strideX = stride_w;
        common->strideY = stride_h;
        common->pads    = inputPadding;
        common->outPads = outputPadding;
        if (!outputShape.empty()) {
            if (outputShape.size() == 1) {
                outputShape = {1, outputShape[0], 1, 1};
            } else if (outputShape.size() == 2) {
                outputShape = {1, outputShape[0], outputShape[1], 1};
            } else if (outputShape.size() == 3) {
                outputShape = {outputShape[0], outputShape[2], 1, outputShape[1]};
            } else if (outputShape.size() == 4) {
                outputShape = {outputShape[0], outputShape[2], outputShape[3], outputShape[1]};
            } else {
                MNN_ERROR("ConvTranspose output_shape has unsupported length %zu\n", outputShape.size());
                return nullptr;
            }
            // Resolve static ConvTranspose output_shape into explicit ONNX pads so auto_pad semantics match ONNX
            // Runtime.
            bool resolvedStaticPads = false;
            auto xInfo = x->getInfo();
            if (isDeconv && xInfo != nullptr && (xInfo->dim.size() == 3 || xInfo->dim.size() == 4)) {
                const int ih = xInfo->dim[2];
                const int iw = (xInfo->dim.size() == 4) ? xInfo->dim[3] : 1;
                if (ih > 0 && iw > 0) {
                    const int kernelH = (kh - 1) * dilation_h + 1;
                    const int kernelW = (kw - 1) * dilation_w + 1;
                    const int outPadH = outputPadding.size() >= 1 ? outputPadding[0] : 0;
                    const int outPadW = outputPadding.size() >= 2 ? outputPadding[1] : 0;
                    const int totalPadH = (ih - 1) * stride_h + outPadH + kernelH - outputShape[1];
                    const int totalPadW = (iw - 1) * stride_w + outPadW + kernelW - outputShape[2];
                    if (totalPadH >= 0 && totalPadW >= 0) {
                        int padTop = 0, padBottom = 0, padLeft = 0, padRight = 0;
                        if (autoPad == "SAME_UPPER") {
                            padTop = totalPadH / 2;
                            padBottom = totalPadH - padTop;
                            padLeft = totalPadW / 2;
                            padRight = totalPadW - padLeft;
                        } else {
                            padTop = totalPadH - totalPadH / 2;
                            padBottom = totalPadH / 2;
                            padLeft = totalPadW - totalPadW / 2;
                            padRight = totalPadW / 2;
                        }
                        common->padMode = PadMode_CAFFE;
                        common->pads = {padTop, padLeft, padBottom, padRight};
                        common->padY = padTop;
                        common->padX = padLeft;
                        common->hasOutputShape = false;
                        outputShape.clear();
                        resolvedStaticPads = true;
                    }
                }
            }
            if (!resolvedStaticPads) {
                common->hasOutputShape = true;
                common->padMode = PadMode_SAME;
            }
        }
        auto config = Global<modelConfig>::Get();
        // read weight data
        const float* weightDataPtr = nullptr;
        int limitNumber = 4;
        if (config->optimizePrefer == 1) {
            // Smallest
            limitNumber = 1;
        } else if (config->optimizePrefer == 2) {
            // Fastest
            limitNumber = 100;
        }
        VARP wf = weight;
        if ( weight->linkNumber() <= limitNumber && !convertToConvint8) {
            if (!weightIden) {
                weightDataPtr = weight->readMap<float>();
            }
            else {
                auto yy = weight->expr().first->inputs()[0]; // weight shape: [ic,oc,kh,kw]
                auto ss = _Const(weight->expr().first->get()->main_as_QuantizedFloatParam()->tensorScale()->data(), {co});
                auto zz = _Const(weight->expr().first->get()->main_as_QuantizedFloatParam()->floatzeros()->data(), {co});
                wf = (_Cast<float>(_Permute(yy, {0, 2, 3, 1})) - zz) * ss;
                wf = _Permute(wf, {3, 0, 1, 2});
                weightDataPtr = wf->readMap<float>();
            }
        }
        EXPRP reluExpr;
        bool hasRelu = false;
        if (weightDataPtr) {
            if (weight->linkNumber() > 1) {
                static bool gPrint = false;
                if (!gPrint) {
                    MNN_PRINT("The Convolution use shared weight, may increase the model size\n");
                    gPrint = true;
                }
            }

            // MNN_PRINT("MNNCountNNZBlock:%p\n", MNNCountNNZBlock);
            const size_t weightSize = co * ci * kh * kw;
            convParam->weight.resize(weightSize);
                ::memcpy(convParam->weight.data(), weightDataPtr, weightSize * sizeof(float));
            convParam->bias.resize(common->outputCount);
            if (inputSize == 3) {
                // read bias data
                auto bias          = inputs[2];
                const int biasNums = bias->getInfo()->size;
                if (biasNums != common->outputCount) {
                    // TODO broacast
                    MNN_ERROR("[TODO] Conv's bias support broadcast!\n");
                    return nullptr;
                }
                
                auto biasDataPtr = bias->readMap<float>();
                if (!biasDataPtr) {
                    MNN_ERROR("Conv's bias input should be Constant!\n");
                    return nullptr;
                }
                ::memcpy(convParam->bias.data(), biasDataPtr, common->outputCount * sizeof(float));
                
            } else {
                ::memset(convParam->bias.data(), 0, common->outputCount * sizeof(float));
            }
        }

        std::unique_ptr<OpT> newOp(new OpT);
        newOp->name = expr->name();

        if (isDeconv) {
            newOp->type = OpType_Deconvolution;
            if (group > 1 && group == ci * co) {
                newOp->type = OpType_DeconvolutionDepthwise;
            }
        } else {
            newOp->type = OpType_Convolution;
            if (group > 1 && group == ci * co) {
                newOp->type = OpType_ConvolutionDepthwise;
            }
        }
        
        if (!isDeconv && true == weightIden && true == xIden && weight_expr->inputs().size() == 5) {
            newOp->type = OpType_ConvInt8;
            if (common->inputCount == common->outputCount && common->outputCount == common->group) {
                newOp->type = OpType_DepthwiseConvInt8;
            }
        }
        
        newOp->main.type  = OpParameter_Convolution2D;
        newOp->main.value = convParam.release();
        
        bool needSqueeze  = false;
        if (nullptr != x->getInfo()) {
            if (x->getInfo()->dim.size() == 3) {
                x           = _Unsqueeze(x, {3});
                needSqueeze = true;
            }
        }
        EXPRP convolutionExpr;
        if (!outputShape.empty()) {
            auto output_shape = _Const(outputShape.data(), {4}, NHWC, halide_type_of<int>());
            if (weightDataPtr || convertToConvint8) {
                // merge weight(bias) node to Conv parameter
                convolutionExpr = Expr::create(newOp.get(), {x, output_shape});
            } else {
                // construct bias input, because mnn runtime constrain that conv should have 3 inputs when weight is not
                // Constant
                if (inputs.size() > 2) {
                    convolutionExpr = Expr::create(newOp.get(), {x, inputs[1], inputs[2], output_shape});
                } else {
                    convolutionExpr = Expr::create(newOp.get(), {x, inputs[1], output_shape});
                }
            }
        } else if (weightDataPtr || convertToConvint8) {
            // merge weight(bias) node to Conv parameter
            convolutionExpr = Expr::create(newOp.get(), {x});
        } else {
            // construct bias input, because mnn runtime constrain that conv should have 3 inputs when weight is not
            // Constant
            if (inputs.size() > 2) {
                convolutionExpr = Expr::create(newOp.get(), {x, inputs[1], inputs[2]});
            } else {
                convolutionExpr = Expr::create(newOp.get(), {x, inputs[1]});
            }
        }
        convolutionExpr->setName(expr->name());
        auto res = Variable::create(convolutionExpr);

        if (needSqueeze) {
            res = _Squeeze(res, {3});
        }
        
        return res->expr().first;
    }
};

static auto gRegister = []() {
    OnnxExtraManager::get()->insert("Conv", std::shared_ptr<OnnxExtraManager::Transform>(new OnnxConvolutionTransform));

    OnnxExtraManager::get()->insert("ConvTranspose",
                                    std::shared_ptr<OnnxExtraManager::Transform>(new OnnxConvolutionTransform));
    return true;
}();

} // namespace Express
} // namespace MNN
