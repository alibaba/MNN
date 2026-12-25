//
//  InitNetTest.cpp
//  MNNTests
//
//  Created by MNN on 2026/12/01.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/Interpreter.hpp>
#include <memory>
#include <vector>
#include "MNNTestSuite.h"
#include "MNN_generated.h"
#include "utils/InitNet.hpp"

using namespace MNN;

namespace {

std::vector<uint8_t> packNet(const NetT& net) {
    flatbuffers::FlatBufferBuilder builder(256);
    builder.Finish(Net::Pack(builder, &net));
    const uint8_t* ptr = builder.GetBufferPointer();
    return std::vector<uint8_t>(ptr, ptr + builder.GetSize());
}

std::vector<uint8_t> buildNetWithOpIndexes(OpType opType, const std::vector<int32_t>& inputIndexes,
                                           const std::vector<int32_t>& outputIndexes, bool addBlobMain,
                                           const std::vector<int32_t>& blobDims = {1, 4}) {
    NetT net;
    net.tensorName = {"in", "out"};

    std::unique_ptr<OpT> op(new OpT);
    op->type = opType;
    op->name = "test_op";
    op->inputIndexes = inputIndexes;
    op->outputIndexes = outputIndexes;
    if (addBlobMain) {
        op->main.type = OpParameter_Blob;
        auto* blob = new BlobT;
        blob->dataFormat = MNN_DATA_FORMAT_NCHW;
        blob->dataType = DataType_DT_FLOAT;
        blob->dims = blobDims;
        int total = 1;
        for (int d : blobDims) {
            total *= d;
        }
        blob->float32s.assign(total, 1.0f);
        op->main.value = blob;
    }
    net.oplists.emplace_back(std::move(op));
    return packNet(net);
}

std::vector<uint8_t> buildNetWithEmptyOutputVector(OpType opType) {
    flatbuffers::FlatBufferBuilder builder(256);
    std::vector<flatbuffers::Offset<flatbuffers::String>> tensorNames = {
        builder.CreateString("in"),
        builder.CreateString("out"),
    };
    auto tensorNameVec = builder.CreateVector(tensorNames);
    auto emptyOutputs = builder.CreateVector(std::vector<int32_t>{});
    auto opName = builder.CreateString("empty_out_op");
    OpParameter mainType = OpParameter_NONE;
    flatbuffers::Offset<void> mainOffset = 0;
    if (opType == OpType_Const) {
        BlobT blob;
        blob.dataFormat = MNN_DATA_FORMAT_NCHW;
        blob.dataType = DataType_DT_FLOAT;
        blob.dims = {1, 4};
        blob.float32s = {1.0f, 2.0f, 3.0f, 4.0f};
        mainType = OpParameter_Blob;
        mainOffset = Blob::Pack(builder, &blob).Union();
    } else if (opType == OpType_Input) {
        InputT input;
        input.dims = {1, 4};
        input.dtype = DataType_DT_FLOAT;
        input.dformat = MNN_DATA_FORMAT_NCHW;
        mainType = OpParameter_Input;
        mainOffset = Input::Pack(builder, &input).Union();
    }
    auto op = CreateOp(builder, 0, mainType, mainOffset, opName, emptyOutputs, opType);
    std::vector<flatbuffers::Offset<Op>> ops = {op};
    auto opVec = builder.CreateVector(ops);
    auto net = CreateNet(builder, 0, 0, 0, opVec, 0, ForwardType_CPU, NetSource_CAFFE, tensorNameVec);
    builder.Finish(net);
    const uint8_t* ptr = builder.GetBufferPointer();
    return std::vector<uint8_t>(ptr, ptr + builder.GetSize());
}

std::vector<uint8_t> buildNetWithInputOp(bool addInputMain, const std::vector<int32_t>& dims) {
    NetT net;
    net.tensorName = {"in"};

    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_Input;
    op->name = "input_op";
    op->outputIndexes = {0};
    if (addInputMain) {
        op->main.type = OpParameter_Input;
        auto* inputParam = new InputT;
        inputParam->dims = dims;
        inputParam->dtype = DataType_DT_FLOAT;
        inputParam->dformat = MNN_DATA_FORMAT_NCHW;
        op->main.value = inputParam;
    }
    net.oplists.emplace_back(std::move(op));
    return packNet(net);
}

std::vector<uint8_t> buildNetWithExtraDescribe(int desIndex, bool isStatic, const std::vector<int32_t>& blobDims,
                                               bool addBadRegion) {
    NetT net;
    net.tensorName = {"in", "out"};
    if (isStatic) {
        net.usage = Usage_INFERENCE_STATIC;
    }

    std::unique_ptr<OpT> inputOp(new OpT);
    inputOp->type = OpType_Input;
    inputOp->name = "input";
    inputOp->outputIndexes = {0};
    inputOp->main.type = OpParameter_Input;
    auto* inputParam = new InputT;
    inputParam->dims = {1, 4};
    inputParam->dtype = DataType_DT_FLOAT;
    inputParam->dformat = MNN_DATA_FORMAT_NCHW;
    inputOp->main.value = inputParam;
    net.oplists.emplace_back(std::move(inputOp));

    std::unique_ptr<OpT> reluOp(new OpT);
    reluOp->type = OpType_ReLU;
    reluOp->name = "relu";
    reluOp->inputIndexes = {0};
    reluOp->outputIndexes = {1};
    net.oplists.emplace_back(std::move(reluOp));

    std::unique_ptr<TensorDescribeT> des(new TensorDescribeT);
    des->index = desIndex;
    des->name = "out";
    if (!blobDims.empty()) {
        des->blob.reset(new BlobT);
        des->blob->dataFormat = MNN_DATA_FORMAT_NCHW;
        des->blob->dataType = DataType_DT_FLOAT;
        des->blob->dims = blobDims;
    }
    if (addBadRegion) {
        std::unique_ptr<RegionT> reg(new RegionT);
        reg->origin = 99;
        reg->size = {1, 1, 4};
        reg->src.reset(new ViewT);
        reg->src->stride = {4, 4, 1};
        reg->dst.reset(new ViewT);
        reg->dst->stride = {4, 4, 1};
        des->regions.emplace_back(std::move(reg));
    }
    net.extraTensorDescribe.emplace_back(std::move(des));
    return packNet(net);
}

bool expectSessionCreateFails(const std::vector<uint8_t>& buffer) {
    std::unique_ptr<Interpreter, void (*)(Interpreter*)> interp(
        Interpreter::createFromBuffer(buffer.data(), buffer.size()), Interpreter::destroy);
    if (!interp) {
        return false;
    }
    ScheduleConfig config;
    config.type = MNN_FORWARD_CPU;
    Session* session = interp->createSession(config);
    if (session != nullptr) {
        interp->releaseSession(session);
        return false;
    }
    return true;
}

bool expectInitTensorsInvalid(const std::vector<uint8_t>& buffer) {
    const Net* net = GetNet(buffer.data());
    if (nullptr == net || nullptr == net->tensorName()) {
        return false;
    }
    std::vector<std::shared_ptr<Tensor>> tensors(net->tensorName()->size());
    return !initTensors(tensors, net);
}

} // namespace

class InitNetInvalidIndexTest : public MNNTestCase {
public:
    virtual ~InitNetInvalidIndexTest() = default;
    virtual bool run(int precision) {
        // Non-const op with out-of-range positive and negative output/input indices.
        MNNTEST_ASSERT(expectSessionCreateFails(buildNetWithOpIndexes(OpType_ReLU, {0}, {99}, false)));
        MNNTEST_ASSERT(expectSessionCreateFails(buildNetWithOpIndexes(OpType_ReLU, {0}, {-1}, false)));
        MNNTEST_ASSERT(expectSessionCreateFails(buildNetWithOpIndexes(OpType_ReLU, {99}, {1}, false)));
        MNNTEST_ASSERT(expectSessionCreateFails(buildNetWithOpIndexes(OpType_ReLU, {-1}, {1}, false)));

        // Const op with out-of-range output index, explicit 0-length outputIndexes, missing Blob, and >9 dims.
        MNNTEST_ASSERT(expectSessionCreateFails(buildNetWithOpIndexes(OpType_Const, {}, {99}, true)));
        MNNTEST_ASSERT(expectSessionCreateFails(buildNetWithEmptyOutputVector(OpType_Const)));
        MNNTEST_ASSERT(expectSessionCreateFails(buildNetWithOpIndexes(OpType_Const, {}, {0}, false)));
        MNNTEST_ASSERT(expectSessionCreateFails(
            buildNetWithOpIndexes(OpType_Const, {}, {0}, true, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1})));

        // Input op with explicit 0-length outputIndexes, missing Input parameter, and >9 dims.
        auto emptyInputOut = buildNetWithEmptyOutputVector(OpType_Input);
        auto missingInputMain = buildNetWithInputOp(false, {});
        auto tooManyInputDims = buildNetWithInputOp(true, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
        MNNTEST_ASSERT(expectSessionCreateFails(emptyInputOut));
        MNNTEST_ASSERT(expectSessionCreateFails(missingInputMain));
        MNNTEST_ASSERT(expectSessionCreateFails(tooManyInputDims));

        // extraTensorDescribe out-of-range index, >9 static dims, and out-of-range static region origin.
        auto oobDesPos = buildNetWithExtraDescribe(99, false, {}, false);
        auto oobDesNeg = buildNetWithExtraDescribe(-1, false, {}, false);
        auto staticTooManyDims = buildNetWithExtraDescribe(1, true, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false);
        auto staticBadRegion = buildNetWithExtraDescribe(1, true, {1, 4}, true);
        MNNTEST_ASSERT(expectSessionCreateFails(oobDesPos));
        MNNTEST_ASSERT(expectSessionCreateFails(oobDesNeg));
        MNNTEST_ASSERT(expectSessionCreateFails(staticTooManyDims));
        MNNTEST_ASSERT(expectSessionCreateFails(staticBadRegion));

        // Direct initTensors() calls must also guard malformed inputs without OOB or null dereference.
        MNNTEST_ASSERT(expectInitTensorsInvalid(emptyInputOut));
        MNNTEST_ASSERT(expectInitTensorsInvalid(missingInputMain));
        MNNTEST_ASSERT(expectInitTensorsInvalid(tooManyInputDims));
        MNNTEST_ASSERT(expectInitTensorsInvalid(oobDesPos));
        MNNTEST_ASSERT(expectInitTensorsInvalid(oobDesNeg));
        MNNTEST_ASSERT(expectInitTensorsInvalid(staticTooManyDims));
        MNNTEST_ASSERT(expectInitTensorsInvalid(staticBadRegion));

        // Static model with null extraTensorDescribe must not dereference null in initTensors().
        {
            NetT staticNoDes;
            staticNoDes.tensorName = {"in"};
            staticNoDes.usage = Usage_INFERENCE_STATIC;
            std::unique_ptr<OpT> op(new OpT);
            op->type = OpType_Input;
            op->name = "input";
            op->outputIndexes = {0};
            op->main.type = OpParameter_Input;
            auto* inputParam = new InputT;
            inputParam->dims = {1, 4};
            inputParam->dtype = DataType_DT_FLOAT;
            inputParam->dformat = MNN_DATA_FORMAT_NCHW;
            op->main.value = inputParam;
            staticNoDes.oplists.emplace_back(std::move(op));
            auto buf = packNet(staticNoDes);
            std::vector<std::shared_ptr<Tensor>> tensors(1);
            MNNTEST_ASSERT(initTensors(tensors, GetNet(buf.data())));
        }

        return true;
    }
};

MNNTestSuiteRegister(InitNetInvalidIndexTest, "core/init_net_invalid_index");
