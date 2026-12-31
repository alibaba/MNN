#include <algorithm>
#include <stdio.h>
#include "onnxOpConverter.hpp"
#include "logkit.h"

DECLARE_OP_CONVERTER(ResizeOnnx);

MNN::OpType ResizeOnnx::opType() {
    return MNN::OpType_Interp;
}

MNN::OpParameter ResizeOnnx::type() {
    return MNN::OpParameter_Interp;
}

static int resizeTensorRank(OnnxScope* scope, const std::string& name, std::vector<int>* dims) {
    dims->clear();
    auto readValueInfo = [&](const onnx::ValueInfoProto* info) -> int {
        if (nullptr == info) {
            return -1;
        }
        const auto& tensorType = info->type().tensor_type();
        if (!tensorType.has_shape()) {
            return -1;
        }
        const auto& shape = tensorType.shape();
        dims->resize(shape.dim_size());
        for (int i = 0; i < shape.dim_size(); ++i) {
            (*dims)[i] = shape.dim(i).has_dim_value() ? static_cast<int>(shape.dim(i).dim_value()) : -1;
        }
        return static_cast<int>(dims->size());
    };
    auto input = scope->mInputs.find(name);
    if (input != scope->mInputs.end()) {
        int rank = readValueInfo(input->second);
        if (rank >= 0) {
            return rank;
        }
    }
    auto output = scope->mOutputs.find(name);
    if (output != scope->mOutputs.end()) {
        int rank = readValueInfo(output->second);
        if (rank >= 0) {
            return rank;
        }
    }
    auto initializer = scope->mInitializers.find(name);
    if (initializer != scope->mInitializers.end()) {
        const auto* tensor = initializer->second;
        dims->resize(tensor->dims_size());
        for (int i = 0; i < tensor->dims_size(); ++i) {
            (*dims)[i] = static_cast<int>(tensor->dims(i));
        }
        return static_cast<int>(dims->size());
    }
    return -1;
}

static const MNN::BlobT* resizeConstBlob(OnnxScope* scope, int tensorIndex) {
    if (tensorIndex < 0) {
        return nullptr;
    }
    const auto& ops = scope->oplists();
    for (auto iter = ops.rbegin(); iter != ops.rend(); ++iter) {
        const auto* op = iter->get();
        if (op->type != MNN::OpType_Const || op->outputIndexes.empty() || op->outputIndexes[0] != tensorIndex) {
            continue;
        }
        if (op->main.type != MNN::OpParameter_Blob) {
            return nullptr;
        }
        return op->main.AsBlob();
    }
    return nullptr;
}

static bool resizeReadInts(const MNN::BlobT* blob, std::vector<int>* values) {
    values->clear();
    if (nullptr == blob) {
        return false;
    }
    if (blob->dataType == MNN::DataType_DT_INT32) {
        values->assign(blob->int32s.begin(), blob->int32s.end());
    } else if (blob->dataType == MNN::DataType_DT_INT64) {
        for (auto value : blob->int64s) {
            values->push_back(static_cast<int>(value));
        }
    } else {
        return false;
    }
    if (values->empty()) {
        return false;
    }
    int count = 1;
    for (auto dim : blob->dims) {
        count *= dim;
    }
    return count == static_cast<int>(values->size());
}

static bool resizeReadFloats(const MNN::BlobT* blob, std::vector<float>* values) {
    values->clear();
    if (nullptr == blob || blob->dataType != MNN::DataType_DT_FLOAT) {
        return false;
    }
    values->assign(blob->float32s.begin(), blob->float32s.end());
    if (values->empty()) {
        return false;
    }
    int count = 1;
    for (auto dim : blob->dims) {
        count *= dim;
    }
    return count == static_cast<int>(values->size());
}

static void resizeConfigureInterp(MNN::OpT* op, int dataIndex, int shapeIndex, const MNN::InterpT* param) {
    op->type = MNN::OpType_Interp;
    op->main.type = MNN::OpParameter_Interp;
    op->main.value = new MNN::InterpT(*param);
    op->inputIndexes = {dataIndex, shapeIndex};
    op->defaultDimentionFormat = MNN::MNN_DATA_FORMAT_NCHW;
}

static void resizeConfigurePermute(MNN::OpT* op, int dataIndex, const std::vector<int>& perm) {
    op->type = MNN::OpType_Permute;
    op->main.type = MNN::OpParameter_Permute;
    auto param = new MNN::PermuteT;
    param->dims = perm;
    op->main.value = param;
    op->inputIndexes = {dataIndex};
    op->defaultDimentionFormat = MNN::MNN_DATA_FORMAT_NCHW;
}

static bool lowerResizeAxes(MNN::OpT* dstOp, const onnx::NodeProto* onnxNode, OnnxScope* scope,
                            const MNN::InterpT* interpParam, int dataIndex, int shapeInputIdx,
                            const std::vector<int>& axes) {
    std::vector<int> inputDims;
    int rank = resizeTensorRank(scope, onnxNode->input(0), &inputDims);
    if (rank < 0) {
        rank = resizeTensorRank(scope, onnxNode->output(0), &inputDims);
    }
    if (rank != 4) {
        LOG(ERROR) << "Resize with axes requires a known 4D input shape, got rank " << rank;
        return false;
    }
    if (axes.empty() || axes.size() > 4) {
        LOG(ERROR) << "Resize axes length " << axes.size() << " is not supported";
        return false;
    }
    std::vector<int> normAxes;
    for (int axis : axes) {
        int normalized = axis < 0 ? axis + rank : axis;
        if (normalized < 0 || normalized >= rank ||
            std::find(normAxes.begin(), normAxes.end(), normalized) != normAxes.end()) {
            LOG(ERROR) << "Invalid Resize axes attribute";
            return false;
        }
        normAxes.push_back(normalized);
    }
    bool isSizes = shapeInputIdx == 3;
    std::string shapeName = onnxNode->input(shapeInputIdx);
    int shapeTensorIdx = scope->lookupTensor(shapeName);
    if (shapeTensorIdx < 0) {
        LOG(ERROR) << "Resize shape input is missing";
        return false;
    }
    std::vector<int> sizesValues;
    std::vector<float> scalesValues;
    const MNN::BlobT* shapeBlob = resizeConstBlob(scope, shapeTensorIdx);
    if (isSizes) {
        if (nullptr != shapeBlob && !resizeReadInts(shapeBlob, &sizesValues)) {
            LOG(ERROR) << "Resize sizes input must be an integer tensor";
            return false;
        }
        if (sizesValues.empty()) {
            if (normAxes.size() != 2) {
                LOG(ERROR) << "Resize with axes requires constant sizes";
                return false;
            }
        } else if (sizesValues.size() != normAxes.size()) {
            LOG(ERROR) << "Resize sizes length does not match axes";
            return false;
        }
    } else {
        if (!resizeReadFloats(shapeBlob, &scalesValues)) {
            LOG(ERROR) << "Resize with axes requires a constant scales input";
            return false;
        }
        if (scalesValues.size() != normAxes.size()) {
            LOG(ERROR) << "Resize scales length does not match axes";
            return false;
        }
    }

    struct ResizeStep {
        std::vector<int> pair;
        std::vector<int> sizes;
        std::vector<float> scales;
        bool reuseShapeInput = false;
    };
    std::vector<ResizeStep> steps;
    auto otherAxis = [](int axis) {
        for (int i = 0; i < 4; ++i) {
            if (i != axis) {
                return i;
            }
        }
        return 0;
    };
    auto addScaleStep = [&](int axis0, float scale0, int axis1, float scale1) {
        ResizeStep step;
        step.pair = {axis0, axis1};
        step.scales.assign(4, 1.0f);
        step.scales[axis0] = scale0;
        step.scales[axis1] = scale1;
        steps.push_back(step);
    };
    if (isSizes) {
        if (normAxes.size() == 1) {
            int axis = normAxes[0];
            int other = -1;
            for (int i = 0; i < 4; ++i) {
                if (i != axis && i < static_cast<int>(inputDims.size()) && inputDims[i] > 0) {
                    other = i;
                    break;
                }
            }
            if (other < 0) {
                LOG(ERROR) << "Resize with a single axis requires a static input shape";
                return false;
            }
            ResizeStep step;
            step.pair = {axis, other};
            step.sizes = {sizesValues[0], inputDims[other]};
            steps.push_back(step);
        } else if (normAxes.size() == 2) {
            ResizeStep step;
            step.pair = {normAxes[0], normAxes[1]};
            if (!sizesValues.empty()) {
                step.sizes = {sizesValues[0], sizesValues[1]};
            }
            step.reuseShapeInput = true;
            steps.push_back(step);
        } else if (normAxes.size() == 3) {
            ResizeStep first;
            first.pair = {normAxes[0], normAxes[1]};
            first.sizes = {sizesValues[0], sizesValues[1]};
            steps.push_back(first);
            ResizeStep second;
            second.pair = {normAxes[2], normAxes[0]};
            second.sizes = {sizesValues[2], sizesValues[0]};
            steps.push_back(second);
        } else {
            ResizeStep first;
            first.pair = {normAxes[0], normAxes[1]};
            first.sizes = {sizesValues[0], sizesValues[1]};
            steps.push_back(first);
            ResizeStep second;
            second.pair = {normAxes[2], normAxes[3]};
            second.sizes = {sizesValues[2], sizesValues[3]};
            steps.push_back(second);
        }
    } else {
        if (normAxes.size() == 1) {
            int other = otherAxis(normAxes[0]);
            addScaleStep(normAxes[0], scalesValues[0], other, 1.0f);
        } else if (normAxes.size() == 2) {
            addScaleStep(normAxes[0], scalesValues[0], normAxes[1], scalesValues[1]);
        } else if (normAxes.size() == 3) {
            addScaleStep(normAxes[0], scalesValues[0], normAxes[1], scalesValues[1]);
            int other = otherAxis(normAxes[2]);
            addScaleStep(normAxes[2], scalesValues[2], other, 1.0f);
        } else {
            addScaleStep(normAxes[0], scalesValues[0], normAxes[1], scalesValues[1]);
            addScaleStep(normAxes[2], scalesValues[2], normAxes[3], scalesValues[3]);
        }
    }

    auto uniqueName = [&](const std::string& base) {
        std::string name = base;
        while (scope->lookupTensor(name) >= 0) {
            name += "_";
        }
        return name;
    };
    auto appendOp = [&](std::unique_ptr<MNN::OpT> op) {
        int out = scope->declareTensor(op->name);
        op->outputIndexes = {out};
        scope->oplists().emplace_back(std::move(op));
        return out;
    };
    auto addInterp = [&](int data, int shape, const std::string& suffix) {
        std::unique_ptr<MNN::OpT> op(new MNN::OpT);
        op->name = uniqueName(dstOp->name + suffix);
        resizeConfigureInterp(op.get(), data, shape, interpParam);
        return appendOp(std::move(op));
    };
    auto addPermute = [&](int data, const std::vector<int>& perm, const std::string& suffix) {
        std::unique_ptr<MNN::OpT> op(new MNN::OpT);
        op->name = uniqueName(dstOp->name + suffix);
        resizeConfigurePermute(op.get(), data, perm);
        return appendOp(std::move(op));
    };
    auto addConst = [&](const std::string& suffix, const std::vector<int>& intValues,
                        const std::vector<float>& floatValues) {
        std::unique_ptr<MNN::OpT> op(new MNN::OpT);
        op->name = uniqueName(dstOp->name + suffix);
        op->type = MNN::OpType_Const;
        op->main.type = MNN::OpParameter_Blob;
        auto blob = new MNN::BlobT;
        blob->dataFormat = MNN::MNN_DATA_FORMAT_NCHW;
        if (!intValues.empty()) {
            blob->dims = {static_cast<int>(intValues.size())};
            blob->dataType = MNN::DataType_DT_INT32;
            blob->int32s = intValues;
        } else {
            blob->dims = {static_cast<int>(floatValues.size())};
            blob->dataType = MNN::DataType_DT_FLOAT;
            blob->float32s = floatValues;
        }
        op->main.value = blob;
        return appendOp(std::move(op));
    };

    int current = dataIndex;
    for (size_t stepIndex = 0; stepIndex < steps.size(); ++stepIndex) {
        const auto& step = steps[stepIndex];
        std::vector<int> perm;
        for (int axis = 0; axis < 4; ++axis) {
            if (axis != step.pair[0] && axis != step.pair[1]) {
                perm.push_back(axis);
            }
        }
        perm.push_back(step.pair[0]);
        perm.push_back(step.pair[1]);
        std::vector<int> inverse(4);
        for (int i = 0; i < 4; ++i) {
            inverse[perm[i]] = i;
        }
        bool identity = perm[0] == 0 && perm[1] == 1 && perm[2] == 2 && perm[3] == 3;
        bool last = stepIndex + 1 == steps.size();
        if (!identity) {
            current = addPermute(current, perm, "/resize_perm_" + std::to_string(stepIndex));
        }
        int shapeIndex = shapeTensorIdx;
        if (isSizes) {
            if (!step.reuseShapeInput) {
                shapeIndex = addConst("/resize_sizes_" + std::to_string(stepIndex), step.sizes, {});
            }
        } else {
            std::vector<float> fullScales(4, 1.0f);
            for (int i = 0; i < 4; ++i) {
                fullScales[i] = step.scales[perm[i]];
            }
            shapeIndex = addConst("/resize_scales_" + std::to_string(stepIndex), {}, fullScales);
        }
        if (last && identity) {
            resizeConfigureInterp(dstOp, current, shapeIndex, interpParam);
            return true;
        }
        current = addInterp(current, shapeIndex, "/resize_interp_" + std::to_string(stepIndex));
        if (last) {
            resizeConfigurePermute(dstOp, current, inverse);
            return true;
        }
        if (!identity) {
            current = addPermute(current, inverse, "/resize_unperm_" + std::to_string(stepIndex));
        }
    }
    return false;
}

void ResizeOnnx::run(MNN::OpT* dstOp, const onnx::NodeProto* onnxNode, OnnxScope* scope) {
    std::unique_ptr<MNN::InterpT> resizeParam(new MNN::InterpT);
    const bool legacy = scope->mOpsetVersion < 11;
    std::string resizeMode = "nearest";
    std::string coordMode = legacy ? "asymmetric" : "half_pixel";
    std::string nearestMode = legacy ? "floor" : "round_prefer_floor";
    float cubicFactor = -0.75f;
    std::vector<int> axes;
    bool hasAxes = false;
    for (int i = 0; i < onnxNode->attribute_size(); ++i) {
        const auto& attr = onnxNode->attribute(i);
        const auto& key = attr.name();
        if (key == "mode") {
            resizeMode = attr.s();
        } else if (key == "coordinate_transformation_mode") {
            coordMode = attr.s();
        } else if (key == "nearest_mode") {
            nearestMode = attr.s();
        } else if (key == "cubic_coeff_a") {
            cubicFactor = attr.f();
        } else if (key == "axes") {
            hasAxes = true;
            axes.resize(attr.ints_size());
            for (int k = 0; k < attr.ints_size(); ++k) {
                axes[k] = attr.ints(k);
            }
        }
    }

    if (resizeMode == "nearest") {
        if (nearestMode == "round_prefer_floor") {
            resizeParam->resizeType = 4;
        } else if (nearestMode == "floor") {
            resizeParam->resizeType = 1;
        } else {
            LOG(ERROR) << "Don't support " << nearestMode << " nearest mode, use round_prefer_floor instead";
            resizeParam->resizeType = 4;
        }
    } else if (resizeMode == "bilinear" || resizeMode == "linear") {
        resizeParam->resizeType = 2;
    } else if (resizeMode == "cubic") {
        resizeParam->resizeType = 3;
        resizeParam->cubicCoeffA = cubicFactor;
    } else {
        LOG(ERROR) << "Unsupported Resize mode " << resizeMode << ", use bilinear instead";
        resizeParam->resizeType = 2;
    }

    resizeParam->alignCorners = (coordMode == "align_corners");
    resizeParam->halfPixelCenters = (coordMode == "half_pixel");
#define SET_MODE(str, c)  \
    if (coordMode == str) \
    resizeParam->ctm = MNN::CoordinateTransformationMode_##c
    SET_MODE("align_corners", AlignCorners);
    SET_MODE("half_pixel", HalfPixels);
    SET_MODE("pytorch_half_pixel", PytorchHalfPixels);
    SET_MODE("tf_half_pixel_for_nn", TensorflowHalfPixels);
    SET_MODE("tf_crop_and_resize", TensorflowCropAndResize);
    SET_MODE("asymmetric", Asymmetric);
#undef SET_MODE

    // Treat an ONNX optional input as "absent" if its name is empty OR it points to a
    // named-but-empty initializer (shape produces zero elements) — both conventions are
    // valid ONNX. Otherwise fall back to whatever the producer emits (constant or dynamic).
    auto isOptionalInputProvided = [&](int idx) -> bool {
        if (idx >= onnxNode->input_size()) {
            return false;
        }
        const auto& name = onnxNode->input(idx);
        if (name.empty()) {
            return false;
        }
        auto iter = scope->mInitializers.find(name);
        if (iter == scope->mInitializers.end()) {
            return true;
        }
        int64_t numel = 1;
        for (int i = 0; i < iter->second->dims_size(); ++i) {
            numel *= iter->second->dims(i);
        }
        return numel > 0;
    };

    // ONNX opset 10 Resize has only (X, scales). Opset 11+ uses (X, roi, scales, sizes).
    // sizes (when given) takes precedence over scales.
    int shapeInputIdx = -1;
    if (isOptionalInputProvided(3)) {
        shapeInputIdx = 3;
    } else if (isOptionalInputProvided(2)) {
        shapeInputIdx = 2;
    } else if (onnxNode->input_size() == 2 && isOptionalInputProvided(1)) {
        shapeInputIdx = 1; // opset 10
    }

    auto dataIndex = scope->lookupTensor(onnxNode->input(0));
    bool lowered = false;
    if (hasAxes && dataIndex >= 0 && shapeInputIdx >= 0) {
        lowered = lowerResizeAxes(dstOp, onnxNode, scope, resizeParam.get(), dataIndex, shapeInputIdx, axes);
    }
    if (!lowered) {
        std::vector<int> inputIndexes;
        if (dataIndex >= 0) {
            inputIndexes.emplace_back(dataIndex);
        }
        if (shapeInputIdx >= 0) {
            auto shapeIndex = scope->lookupTensor(onnxNode->input(shapeInputIdx));
            if (shapeIndex >= 0) {
                inputIndexes.emplace_back(shapeIndex);
            }
        }
        dstOp->inputIndexes = std::move(inputIndexes);
        dstOp->main.value = resizeParam.release();
        dstOp->defaultDimentionFormat = MNN::MNN_DATA_FORMAT_NCHW;
    }
}

REGISTER_CONVERTER(ResizeOnnx, Resize);
