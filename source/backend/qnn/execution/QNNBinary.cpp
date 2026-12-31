//
//  QNNBinary.cpp
//  MNN
//
//  Created by MNN on b'2025/04/10'.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "QNNBinary.hpp"
#include <algorithm>

namespace MNN {
namespace QNN {
#ifdef ENABLE_QNN_ONLINE_FINALIZE

static bool needChangeInputOrder(const std::string& binaryTypeName) {
    std::set<std::string> NoneedChangeSet = {"ElementWiseAdd",     "ElementWiseMultiply", "ElementWiseMinimum",
                                             "ElementWiseMaximum", "ElementWiseOr",       "ElementWiseEqual",
                                             "ElementWiseNotEqual"};
    return NoneedChangeSet.find(binaryTypeName) == NoneedChangeSet.end();
}

void QNNBinary::addBinaryNode(const Qnn_Tensor_t& input0, const Qnn_Tensor_t& input1, const Qnn_Tensor_t& output) {
    // QNN HTP does not provide an OpValidator/implementation for INT32 ElementWiseMod
    // (or ElementWiseFloorDiv). Decompose INT32 mod to match MNN's BinaryModInt (fmod=0)
    // semantics:
    //   rem = a - ElementWiseDivide(a, b) * b
    //   adj = (rem < 0 && b > 0) || (rem > 0 && b < 0)
    //   out = adj ? (rem + b) : rem
    if (mBinaryTypeName == "ElementWiseMod" &&
        input0.v1.dataType == QNN_DATATYPE_INT_32 &&
        input1.v1.dataType == QNN_DATATYPE_INT_32 &&
        output.v1.dataType == QNN_DATATYPE_INT_32) {
        auto getShape = [](const Qnn_Tensor_t& t) {
            std::vector<uint32_t> shape;
            if (t.v1.dimensions != nullptr && t.v1.rank > 0) {
                shape.assign(t.v1.dimensions, t.v1.dimensions + t.v1.rank);
            } else {
                shape.push_back(1);
            }
            return shape;
        };
        const std::vector<uint32_t> outShape = getShape(output);
        const std::vector<uint32_t> in1Shape = getShape(input1);
        const std::vector<uint32_t> zeroShape(in1Shape.size() == outShape.size() ? outShape.size() : 1, 1);
        const int32_t zeroVal = 0;

        auto zeroTensor = this->createStaticTensor("mod_zero", QNN_DATATYPE_INT_32, zeroShape, &zeroVal);
        auto divStage = this->createStageTensor("mod_div", QNN_DATATYPE_INT_32, outShape, nullptr);
        auto mulStage = this->createStageTensor("mod_mul", QNN_DATATYPE_INT_32, outShape, nullptr);
        auto remStage = this->createStageTensor("mod_rem", QNN_DATATYPE_INT_32, outShape, nullptr);
        auto remLt0Stage = this->createStageTensor("mod_rem_lt0", QNN_DATATYPE_BOOL_8, outShape, nullptr);
        auto bGt0Stage = this->createStageTensor("mod_b_gt0", QNN_DATATYPE_BOOL_8, in1Shape, nullptr);
        auto cond1Stage = this->createStageTensor("mod_cond1", QNN_DATATYPE_BOOL_8, outShape, nullptr);
        auto remGt0Stage = this->createStageTensor("mod_rem_gt0", QNN_DATATYPE_BOOL_8, outShape, nullptr);
        auto bLt0Stage = this->createStageTensor("mod_b_lt0", QNN_DATATYPE_BOOL_8, in1Shape, nullptr);
        auto cond2Stage = this->createStageTensor("mod_cond2", QNN_DATATYPE_BOOL_8, outShape, nullptr);
        auto adjStage = this->createStageTensor("mod_adj", QNN_DATATYPE_BOOL_8, outShape, nullptr);
        auto remAddBStage = this->createStageTensor("mod_rem_add_b", QNN_DATATYPE_INT_32, outShape, nullptr);

        auto addOp = [&](const std::string& name, const char* opType,
                         const std::vector<Qnn_Tensor_t>& opInputs, const Qnn_Tensor_t& opOutput) {
            CLEAR_BEFORE_ADDING_NODE;
            mNodeType = opType;
            mInputs = opInputs;
            mOutputs.push_back(opOutput);
            mBackend->addNodeToGraph(mOpConfigVersion, name.c_str(), mPackageName.c_str(),
                                     mNodeType.c_str(), mParams, mInputs, mOutputs);
        };

        const Qnn_Tensor_t& zero = *(zeroTensor->getNativeTensor());
        const Qnn_Tensor_t& divT = *(divStage->getNativeTensor());
        const Qnn_Tensor_t& mulT = *(mulStage->getNativeTensor());
        const Qnn_Tensor_t& remT = *(remStage->getNativeTensor());
        const Qnn_Tensor_t& remLt0T = *(remLt0Stage->getNativeTensor());
        const Qnn_Tensor_t& bGt0T = *(bGt0Stage->getNativeTensor());
        const Qnn_Tensor_t& cond1T = *(cond1Stage->getNativeTensor());
        const Qnn_Tensor_t& remGt0T = *(remGt0Stage->getNativeTensor());
        const Qnn_Tensor_t& bLt0T = *(bLt0Stage->getNativeTensor());
        const Qnn_Tensor_t& cond2T = *(cond2Stage->getNativeTensor());
        const Qnn_Tensor_t& adjT = *(adjStage->getNativeTensor());
        const Qnn_Tensor_t& remAddBT = *(remAddBStage->getNativeTensor());

        addOp(mNodeName + "_ModDiv", "ElementWiseDivide", {input0, input1}, divT);
        addOp(mNodeName + "_ModMul", "ElementWiseMultiply", {divT, input1}, mulT);
        addOp(mNodeName + "_ModRem", "ElementWiseSubtract", {input0, mulT}, remT);
        addOp(mNodeName + "_ModRemLt0", "ElementWiseLess", {remT, zero}, remLt0T);
        addOp(mNodeName + "_ModBGt0", "ElementWiseGreater", {input1, zero}, bGt0T);
        addOp(mNodeName + "_ModCond1", "ElementWiseAnd", {remLt0T, bGt0T}, cond1T);
        addOp(mNodeName + "_ModRemGt0", "ElementWiseGreater", {remT, zero}, remGt0T);
        addOp(mNodeName + "_ModBLt0", "ElementWiseLess", {input1, zero}, bLt0T);
        addOp(mNodeName + "_ModCond2", "ElementWiseAnd", {remGt0T, bLt0T}, cond2T);
        addOp(mNodeName + "_ModAdj", "ElementWiseOr", {cond1T, cond2T}, adjT);
        addOp(mNodeName + "_ModAddB", "ElementWiseAdd", {remT, input1}, remAddBT);
        addOp(mNodeName, "ElementWiseSelect", {adjT, remAddBT, remT}, output);
        return;
    }

    CLEAR_BEFORE_ADDING_NODE;
    mNodeType = mBinaryTypeName;
    mInputs.push_back(input0);
    mInputs.push_back(input1);
    mOutputs.push_back(output);
    mBackend->addNodeToGraph(mOpConfigVersion, mNodeName.c_str(), mPackageName.c_str(),
                             mNodeType.c_str(), mParams, mInputs, mOutputs);
}

ErrorCode QNNBinary::onEncode(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
    int dim0 = inputs[0]->dimensions();
    int dim1 = inputs[1]->dimensions();
    int minDim = dim0 > dim1 ? dim1 : dim0;
    int fullIndex = dim0 > dim1 ? 0 : 1;

    // Broadcast binary with scalar.
    // By our experiments, this branch is faster than using Qnn binary operations directly, although Qnn binary operations supports scalar broadcasting.
    if(dim0 != dim1 && minDim == 0) {
        if (mBackend->requiresQuantizedGraph() &&
            !mBackend->isDspBackend()) {
            // HTP accepts native scalar broadcasting for quantized binary
            // operators. Avoid the float-era Reshape+Tile optimization: Tile
            // rejects fixed-point inputs and would materialize a large tensor.
            this->addBinaryNode(*(mBackend->getNativeTensor(inputs[0])),
                                *(mBackend->getNativeTensor(inputs[1])),
                                *(mBackend->getNativeTensor(outputs[0])));
            return NO_ERROR;
        }
        if (mBackend->isDspBackend()) {
            // V66 rejects the Reshape+Tile expansion used by the HTP
            // optimization, and it also requires broadcast inputs to have the
            // same rank. Reshape the scalar to [1, ..., 1] while preserving
            // the scalar's own quantization parameters, then let the binary
            // operator perform native broadcasting without materializing the
            // full tensor.
            const int idleIndex = 1 - fullIndex;
            const std::vector<uint32_t> scalarShape(
                inputs[fullIndex]->dimensions(), 1);
            const Qnn_DataType_t scalarType =
                mBackend->getNativeTensor(inputs[idleIndex])->v1.dataType;
            const auto scalarStage = this->createStageTensor(
                "dsp_scalar", scalarType, scalarShape, inputs[idleIndex]);
            {
                CLEAR_BEFORE_ADDING_NODE;
                mNodeType = "Reshape";
                mInputs.push_back(
                    *(mBackend->getNativeTensor(inputs[idleIndex])));
                mOutputs.push_back(*(scalarStage->getNativeTensor()));
                mBackend->addNodeToGraph(
                    mOpConfigVersion,
                    (mNodeName + "_DspScalarReshape").c_str(),
                    mPackageName.c_str(), mNodeType.c_str(), mParams, mInputs,
                    mOutputs);
            }
            if (fullIndex == 0) {
                this->addBinaryNode(*(mBackend->getNativeTensor(inputs[0])),
                                    *(scalarStage->getNativeTensor()),
                                    *(mBackend->getNativeTensor(outputs[0])));
            } else {
                this->addBinaryNode(*(scalarStage->getNativeTensor()),
                                    *(mBackend->getNativeTensor(inputs[1])),
                                    *(mBackend->getNativeTensor(outputs[0])));
            }
            return NO_ERROR;
        }
        return this->onEncodeScalarOptimize(inputs, outputs, fullIndex);
    }
    
    if (dim0 != dim1 && TensorUtils::getDimType(inputs[0]) != TensorUtils::getDimType(inputs[1])) {
        fullIndex = TensorUtils::getDimType(inputs[0]) != TensorUtils::getDimType(outputs[0]) ? 1 : 0;
        return this->onEncodeBroadcast(inputs, outputs, fullIndex);
    }

    this->addBinaryNode(*(mBackend->getNativeTensor(inputs[0])),
                        *(mBackend->getNativeTensor(inputs[1])),
                        *(mBackend->getNativeTensor(outputs[0])));

    return NO_ERROR;
}

ErrorCode QNNBinary::onEncodeScalarOptimize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs, int fullIndex) {
    std::vector<uint32_t> shape = getNHWCShape(inputs[fullIndex]);
    int idleIndex = 1 - fullIndex;
    Qnn_DataType_t dataType = mBackend->getNativeTensor(inputs[fullIndex])->v1.dataType;

    std::vector<uint32_t> dim(inputs[fullIndex]->dimensions(), 1);

    this->createStageTensor("stage_0", dataType, dim, inputs[fullIndex]); // mTempTensorWrappers[0]
    this->createStageTensor("stage_1", dataType, shape, inputs[fullIndex]); // mTempTensorWrappers[1]

    this->createParamTensor("multiples", QNN_DATATYPE_UINT_32, {(uint32_t)shape.size()},
                            shape.data()); // mParamTensorWrappers[0]

    // Reshape
    {
        CLEAR_BEFORE_ADDING_NODE;

        std::string name = mNodeName + "_Reshape";
        mNodeType = "Reshape";

        mInputs.push_back(*(mBackend->getNativeTensor(inputs[idleIndex]))); // idle input
        mOutputs.push_back(*(mTempTensorWrappers[0]->getNativeTensor())); // stage 0

        mBackend->addNodeToGraph(mOpConfigVersion, name.c_str(), mPackageName.c_str(), mNodeType.c_str(), mParams, mInputs, mOutputs);
    }

    // Tile
    {
        CLEAR_BEFORE_ADDING_NODE;

        std::string name = mNodeName + "_Tile";
        mNodeType = "Tile";

        mInputs.push_back(*(mTempTensorWrappers[0]->getNativeTensor())); // stage 0
        mParams.push_back(*(mParamTensorWrappers[0]->getNativeParam())); // multiples
        mOutputs.push_back(*(mTempTensorWrappers[1]->getNativeTensor())); // stage 1

        mBackend->addNodeToGraph(mOpConfigVersion, name.c_str(), mPackageName.c_str(), mNodeType.c_str(), mParams, mInputs, mOutputs);
    }

    // Binary
    // Ensure correct input order for non-commutative operations (Sub, Div, Pow, etc.)
    // input0Tensor corresponds to original inputs[0], input1Tensor corresponds to original inputs[1]
    const auto& input0Tensor = (fullIndex == 0) ? *(mBackend->getNativeTensor(inputs[fullIndex]))
                                                : *(mTempTensorWrappers[1]->getNativeTensor());
    const auto& input1Tensor = (fullIndex == 0) ? *(mTempTensorWrappers[1]->getNativeTensor())
                                                : *(mBackend->getNativeTensor(inputs[fullIndex]));
    if (needChangeInputOrder(mBinaryTypeName)) {
        this->addBinaryNode(input0Tensor, input1Tensor, *(mBackend->getNativeTensor(outputs[0])));
    } else {
        this->addBinaryNode(*(mBackend->getNativeTensor(inputs[fullIndex])),
                            *(mTempTensorWrappers[1]->getNativeTensor()),
                            *(mBackend->getNativeTensor(outputs[0])));
    }
    return NO_ERROR;
}

ErrorCode QNNBinary::onEncodeBroadcast(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs, int fullIndex) {
    // Create resources.
    int idleIndex = 1 - fullIndex;
    int fullDim = inputs[fullIndex]->dimensions();
    int idleDim = inputs[idleIndex]->dimensions();
    int offset = fullDim - idleDim;
    std::vector<uint32_t> idleShape = getNHWCShape(inputs[idleIndex]);
    std::vector<uint32_t> permData(fullDim);
    Qnn_DataType_t dataType = mBackend->getNativeTensor(inputs[fullIndex])->v1.dataType;
    if(TensorUtils::getDescribe(inputs[idleIndex])->dimensionFormat == MNN_DATA_FORMAT_NCHW){
        permData[0] = 0;
        permData[fullDim - 1] = 1;
        for(int i = 1; i < fullDim - 1; ++i){
            permData[i] = i + 1;
        }
    } else{
        permData[0] = 0;
        permData[1] = fullDim - 1;
        for(int i = 2; i < fullDim; ++i){
            permData[i] = i - 1;
        }
    }
    this->createParamTensor("perm", QNN_DATATYPE_UINT_32, {(uint32_t) fullDim}, (void *) permData.data()); // mParamTensorWrappers[0]
    std::vector<uint32_t> shapeStageReshape(fullDim, 1);
    for (int i = 0; i < idleDim; i++) {shapeStageReshape[i + offset] = idleShape[i];}
    this->createStageTensor("stage_reshape", dataType, shapeStageReshape, inputs[idleIndex]); // mTempTensorWrappers[0]
    
    std::vector<uint32_t> shapeStagePerm(fullDim);
    for (int i = 0; i < fullDim; i++) {shapeStagePerm[i] = shapeStageReshape[permData[i]];}
    this->createStageTensor("stage_perm", dataType, shapeStagePerm, inputs[idleIndex]); // mTempTensorWrappers[1]
    // Reshape.
    this->addNodeCommonReshape("Reshape",
                               *(mBackend->getNativeTensor(inputs[idleIndex])),
                               *(mTempTensorWrappers[0]->getNativeTensor()));
    
    // Permute.
    this->addNodeCommonPermute("Permute",
                               *(mTempTensorWrappers[0]->getNativeTensor()),
                               *(mParamTensorWrappers[0]->getNativeParam()),
                               *(mTempTensorWrappers[1]->getNativeTensor()));
    // Binary broadcast.
    // Ensure correct input order for non-commutative operations (Sub, Div, Pow, etc.)
    if (needChangeInputOrder(mBinaryTypeName) && fullIndex == 1) {
        this->addBinaryNode(*(mTempTensorWrappers[1]->getNativeTensor()),
                            *(mBackend->getNativeTensor(inputs[fullIndex])),
                            *(mBackend->getNativeTensor(outputs[0])));
    } else {
        this->addBinaryNode(*(mBackend->getNativeTensor(inputs[fullIndex])),
                            *(mTempTensorWrappers[1]->getNativeTensor()),
                            *(mBackend->getNativeTensor(outputs[0])));
    }
    return NO_ERROR;
}

class QNNBinaryCreator : public QnnBackend::Creator {
public:
    virtual QNNCommonExecution * onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs, const MNN::Op* op,
                                Backend* backend) const override {
        MNN_ASSERT(inputs.size() == 2 && outputs.size() == 1);

        std::map<BinaryOpOperation, std::string> binaryMap{{BinaryOpOperation_ADD, "ElementWiseAdd"},
                                                           {BinaryOpOperation_SUB, "ElementWiseSubtract"},
                                                           {BinaryOpOperation_MUL, "ElementWiseMultiply"},
                                                           {BinaryOpOperation_DIV, "ElementWiseDivide"},
                                                           {BinaryOpOperation_POW, "ElementWisePower"},
                                                           {BinaryOpOperation_REALDIV, "ElementWiseDivide"},
                                                           {BinaryOpOperation_MINIMUM, "ElementWiseMinimum"},
                                                           {BinaryOpOperation_MAXIMUM, "ElementWiseMaximum"},
                                                           {BinaryOpOperation_GREATER, "ElementWiseGreater"},
                                                           {BinaryOpOperation_GREATER_EQUAL, "ElementWiseGreaterEqual"},
                                                           {BinaryOpOperation_LESS, "ElementWiseLess"},
                                                           {BinaryOpOperation_FLOORDIV, "ElementWiseFloorDiv"},
                                                           {BinaryOpOperation_LESS_EQUAL, "ElementWiseLessEqual"},
                                                           {BinaryOpOperation_FLOORMOD, "ElementWiseFmod"},
                                                           {BinaryOpOperation_EQUAL, "ElementWiseEqual"},
                                                           {BinaryOpOperation_MOD, "ElementWiseMod"},
                                                           {BinaryOpOperation_LOGICALOR, "ElementWiseOr"},
                                                           {BinaryOpOperation_NOTEQUAL, "ElementWiseNotEqual"}};

        std::map<EltwiseType, std::string> eltwiseMap {
            {EltwiseType_PROD, "ElementWiseMultiply"},
            {EltwiseType_SUM, "ElementWiseAdd"},
            {EltwiseType_SUB, "ElementWiseSubtract"},
            {EltwiseType_MAXIMUM, "ElementWiseMaximum"}
        };

        std::string binaryTypeName;
        if (op->type() == OpType_BinaryOp) {
            auto iter = binaryMap.find(static_cast<BinaryOpOperation>(op->main_as_BinaryOp()->opType()));
            if (iter == binaryMap.end()) {
                MNN_ERROR("MNN_QNN: Not supported Binary type.\n");
                return nullptr;
            }
            binaryTypeName = iter->second;
        } else {
            auto iter = eltwiseMap.find(op->main_as_Eltwise()->type());
            if (iter == eltwiseMap.end()) {
                MNN_ERROR("MNN_QNN: Not supported Eltwise type.\n");
                return nullptr;
            }
            binaryTypeName = iter->second;
        }

        return new QNNBinary(backend, op, binaryTypeName);
    }
};

REGISTER_QNN_OP_CREATOR(QNNBinaryCreator, OpType_BinaryOp)
REGISTER_QNN_OP_CREATOR(QNNBinaryCreator, OpType_Eltwise)
#endif
} // end namespace QNN
} // end namespace MNN
