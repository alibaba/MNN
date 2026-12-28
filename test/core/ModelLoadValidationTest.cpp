//
//  ModelLoadValidationTest.cpp
//  MNNTests
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <climits>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "MNNTestSuite.h"
#include "MNN_generated.h"
#include "core/ConvolutionCommon.hpp"
#include "core/FileLoader.hpp"
#include "core/OpCommonUtils.hpp"
#include "geometry/GeometryComputer.hpp"
#include "shape/SizeComputer.hpp"

using namespace MNN;

namespace {

std::vector<uint8_t> buildSingleConstNet(const std::vector<int>& dims, const std::vector<float>& values,
                                         bool includeValues, int outputIndex = 0, int tensorCount = 1,
                                         const std::vector<int64_t>& external = {}) {
    flatbuffers::FlatBufferBuilder builder;
    auto dimsOffset = builder.CreateVector(dims);
    flatbuffers::Offset<flatbuffers::Vector<float>> floatsOffset;
    if (includeValues) {
        floatsOffset = builder.CreateVector(values);
    }
    flatbuffers::Offset<flatbuffers::Vector<int64_t>> extOffset;
    if (!external.empty()) {
        extOffset = builder.CreateVector(external);
    }
    BlobBuilder blob(builder);
    blob.add_dims(dimsOffset);
    blob.add_dataFormat(MNN_DATA_FORMAT_NCHW);
    blob.add_dataType(DataType_DT_FLOAT);
    if (includeValues) {
        blob.add_float32s(floatsOffset);
    }
    if (!external.empty()) {
        blob.add_external(extOffset);
    }
    auto blobOffset = blob.Finish();

    auto outIdx = builder.CreateVector(std::vector<int>{outputIndex});
    OpBuilder op(builder);
    op.add_type(OpType_Const);
    op.add_main_type(OpParameter_Blob);
    op.add_main(blobOffset.Union());
    op.add_outputIndexes(outIdx);
    auto opOffset = op.Finish();

    std::vector<flatbuffers::Offset<flatbuffers::String>> names;
    for (int i = 0; i < tensorCount; ++i) {
        names.push_back(builder.CreateString("t" + std::to_string(i)));
    }
    auto opsVec = builder.CreateVector(std::vector<flatbuffers::Offset<Op>>{opOffset});
    auto namesVec = builder.CreateVector(names);
    NetBuilder net(builder);
    net.add_oplists(opsVec);
    net.add_tensorName(namesVec);
    net.add_tensorNumber(tensorCount);
    builder.Finish(net.Finish());
    return std::vector<uint8_t>(builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize());
}

std::vector<uint8_t> buildInvalidOpTypeNet(int rawOpType) {
    flatbuffers::FlatBufferBuilder builder;
    auto outIdx = builder.CreateVector(std::vector<int>{0});
    OpBuilder op(builder);
    op.add_type(static_cast<OpType>(rawOpType));
    op.add_outputIndexes(outIdx);
    auto opOffset = op.Finish();

    auto opsVec = builder.CreateVector(std::vector<flatbuffers::Offset<Op>>{opOffset});
    auto namesVec = builder.CreateVector(std::vector<flatbuffers::Offset<flatbuffers::String>>{
        builder.CreateString("t0"),
    });
    NetBuilder net(builder);
    net.add_oplists(opsVec);
    net.add_tensorName(namesVec);
    net.add_tensorNumber(1);
    builder.Finish(net.Finish());
    return std::vector<uint8_t>(builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize());
}

} // namespace

class ModelLoadValidationTest : public MNNTestCase {
public:
    virtual ~ModelLoadValidationTest() = default;
    virtual bool run(int precision) {
        // 1. Valid Const model control
        {
            auto buf = buildSingleConstNet({4}, {1.f, 2.f, 3.f, 4.f}, true);
            std::unique_ptr<Interpreter> net(Interpreter::createFromBuffer(buf.data(), buf.size()));
            MNNTEST_ASSERT(net != nullptr);
            ScheduleConfig cfg;
            auto session = net->createSession(cfg);
            MNNTEST_ASSERT(session != nullptr);
            net->releaseSession(session);
        }

        // 2. Oversized Blob dimensions (> MNN_MAX_TENSOR_DIM)
        {
            std::vector<int> dims(MNN_MAX_TENSOR_DIM + 4, 1);
            auto buf = buildSingleConstNet(dims, {1.f}, true);
#ifndef MNN_SKIPBUILD_GEOMETRY
            MNNTEST_ASSERT(!OpCommonUtils::checkNet(buf.data(), buf.size()));
            std::unique_ptr<Interpreter> net(Interpreter::createFromBuffer(buf.data(), buf.size()));
            MNNTEST_ASSERT(net == nullptr);
#endif
        }

        // 3. Out-of-range tensor index
        {
            auto buf = buildSingleConstNet({1}, {1.f}, true, 10, 1);
#ifndef MNN_SKIPBUILD_GEOMETRY
            MNNTEST_ASSERT(!OpCommonUtils::checkNet(buf.data(), buf.size()));
            std::unique_ptr<Interpreter> net(Interpreter::createFromBuffer(buf.data(), buf.size()));
            MNNTEST_ASSERT(net == nullptr);
#endif
        }

        // 4. Out-of-range OpType in net and lookup tables
        {
            auto buf = buildInvalidOpTypeNet(OpType_MAX + 50);
#ifndef MNN_SKIPBUILD_GEOMETRY
            MNNTEST_ASSERT(!OpCommonUtils::checkNet(buf.data(), buf.size()));
            std::unique_ptr<Interpreter> net(Interpreter::createFromBuffer(buf.data(), buf.size()));
            MNNTEST_ASSERT(net == nullptr);
#endif

            // Test #1's createSession already initialized SizeComputerSuite and GeometryComputer.
            MNNTEST_ASSERT(SizeComputerSuite::get()->search(static_cast<OpType>(OpType_MAX + 50)) == nullptr);
            MNNTEST_ASSERT(SizeComputerSuite::get()->search(static_cast<OpType>(-1)) == nullptr);
            MNNTEST_ASSERT(GeometryComputer::search(OpType_MAX + 50, Runtime::Compiler_Geometry) != nullptr);
            MNNTEST_ASSERT(GeometryComputer::search(-1, Runtime::Compiler_Loop) != nullptr);
        }

        // 5. createFromBuffer size > INT_MAX truncation guard
        if (sizeof(size_t) > sizeof(int)) {
            uint8_t dummy = 0;
            const size_t hugeSize = static_cast<size_t>(INT_MAX) + 16;
            MNNTEST_ASSERT(Interpreter::createFromBuffer(&dummy, hugeSize) == nullptr);
        }

        // 6. Short inline Blob vector & missing inline vector (heap over-read / null-Data SEGV)
        {
            auto shortBuf = buildSingleConstNet({64}, {1.f}, true);
            std::unique_ptr<Interpreter> net(Interpreter::createFromBuffer(shortBuf.data(), shortBuf.size()));
            MNNTEST_ASSERT(net != nullptr);
            ScheduleConfig cfg;
            MNNTEST_ASSERT(net->createSession(cfg) == nullptr);

            auto nullBuf = buildSingleConstNet({4}, {}, false);
            std::unique_ptr<Interpreter> netNull(Interpreter::createFromBuffer(nullBuf.data(), nullBuf.size()));
            MNNTEST_ASSERT(netNull != nullptr);
            MNNTEST_ASSERT(netNull->createSession(cfg) == nullptr);
        }

        // 7. External Blob length exceeding destination buffer size
        {
            flatbuffers::FlatBufferBuilder builder;
            auto dims = builder.CreateVector(std::vector<int>{1});
            auto ext = builder.CreateVector(std::vector<int64_t>{0, 4096});
            BlobBuilder blob(builder);
            blob.add_dims(dims);
            blob.add_dataType(DataType_DT_FLOAT);
            blob.add_external(ext);
            auto blobOff = blob.Finish();
            OpBuilder op(builder);
            op.add_type(OpType_Const);
            op.add_main_type(OpParameter_Blob);
            op.add_main(blobOff.Union());
            builder.Finish(op.Finish());
            auto opPtr = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
            float dst = 0.f;
            MNNTEST_ASSERT(!OpCommonUtils::loadBlobData(nullptr, opPtr, reinterpret_cast<char*>(&dst), sizeof(dst)));
        }

        // 8. Tensor::usize() / size() overflow and zero/negative handling
        {
            std::unique_ptr<Tensor> normal(Tensor::createDevice<float>({2, 3, 4}));
            MNNTEST_ASSERT(normal->usize() == 2 * 3 * 4 * sizeof(float));
            MNNTEST_ASSERT(normal->size() == static_cast<int>(2 * 3 * 4 * sizeof(float)));

            std::unique_ptr<Tensor> overflow(Tensor::createDevice<float>({1 << 16, 1 << 16, 4}));
            MNNTEST_ASSERT(overflow->size() == 0);

            std::unique_ptr<Tensor> negDim(Tensor::createDevice<float>({-1, 4}));
            MNNTEST_ASSERT(negDim->usize() == 0 && negDim->size() == 0);
        }

        // 9. Sparse IDSTQuan index OOB & truncated MemoryLoader
        {
            OpT opT;
            opT.type = OpType_Convolution;
            opT.main.type = OpParameter_Convolution2D;
            auto* conv = new Convolution2DT;
            conv->quanParameter.reset(new IDSTQuanT);
            conv->quanParameter->weightSize = 4;
            conv->quanParameter->index = {100};
            conv->quanParameter->alpha = {1.5f};
            opT.main.value = conv;

            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Op::Pack(builder, &opT));
            auto opPtr = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
            MNNTEST_ASSERT(ConvolutionCommon::load(opPtr, nullptr, true, false) == nullptr);

            uint8_t smallBuf[4] = {1, 2, 3, 4};
            MemoryLoader loader(smallBuf, sizeof(smallBuf));
            char out[8] = {};
            MNNTEST_ASSERT(!loader.read(out, 8));
            MNNTEST_ASSERT(loader.read(out, 4));
            MNNTEST_ASSERT(!loader.read(out, 1));
        }

        // 10. getConvInt8Parameters alpha length > ocUpHp
        {
            OpT opT;
            opT.type = OpType_ConvolutionDepthwise;
            opT.main.type = OpParameter_Convolution2D;
            auto* conv = new Convolution2DT;
            conv->common.reset(new Convolution2DCommonT);
            conv->common->outputCount = 1;
            conv->symmetricQuan.reset(new QuantizedFloatParamT);
            conv->symmetricQuan->weight = {1, 2, 3, 4};
            conv->quanParameter.reset(new IDSTQuanT);
            conv->quanParameter->alpha.assign(64, 1.0f);
            opT.main.value = conv;

            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Op::Pack(builder, &opT));
            auto opPtr = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
            std::shared_ptr<ConvolutionCommon::Int8Common> quanCommon;
            const int8_t* weight = nullptr;
            int weightSize = 0;
            float scale[8] = {};
            int32_t bias[4] = {};
            MNNTEST_ASSERT(!ConvolutionCommon::getConvInt8Parameters(opPtr, quanCommon, nullptr, weight, weightSize,
                                                                     scale, bias, 4));
        }

        // 11. ReshapeComputer oversized dims (> MNN_MAX_TENSOR_DIM)
        {
            std::unique_ptr<Tensor> input(Tensor::createDevice<float>({4}));
            std::unique_ptr<Tensor> output(Tensor::createDevice<float>({4}));
            OpT opT;
            opT.type = OpType_Reshape;
            opT.main.type = OpParameter_Reshape;
            auto* reshape = new ReshapeT;
            reshape->dims.assign(MNN_MAX_TENSOR_DIM + 4, 1);
            reshape->dims[0] = 4;
            opT.main.value = reshape;
            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Op::Pack(builder, &opT));
            auto opPtr = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
            MNNTEST_ASSERT(!SizeComputer::computeOutputSize(opPtr, {input.get()}, {output.get()}));

            // 2-input runtime int32 shape tensor with oversized length
            std::unique_ptr<Tensor> shapeTensor(Tensor::create<int32_t>({MNN_MAX_TENSOR_DIM + 4}));
            for (int i = 0; i < MNN_MAX_TENSOR_DIM + 4; ++i) {
                shapeTensor->host<int32_t>()[i] = (i == 0) ? 4 : 1;
            }
            OpT dynOpT;
            dynOpT.type = OpType_Reshape;
            flatbuffers::FlatBufferBuilder dynBuilder;
            dynBuilder.Finish(Op::Pack(dynBuilder, &dynOpT));
            auto dynOpPtr = flatbuffers::GetRoot<Op>(dynBuilder.GetBufferPointer());
            MNNTEST_ASSERT(
                !SizeComputer::computeOutputSize(dynOpPtr, {input.get(), shapeTensor.get()}, {output.get()}));
        }

        // 12. ReductionComputer out-of-range axis
        {
            std::unique_ptr<Tensor> input(Tensor::createDevice<float>({2, 4}));
            std::unique_ptr<Tensor> output(Tensor::createDevice<float>({2}));
            for (int badAxis : {20, -20}) {
                OpT opT;
                opT.type = OpType_Reduction;
                opT.main.type = OpParameter_ReductionParam;
                auto* reduce = new ReductionParamT;
                reduce->operation = ReductionType_SUM;
                reduce->dim = {badAxis};
                opT.main.value = reduce;
                flatbuffers::FlatBufferBuilder builder;
                builder.Finish(Op::Pack(builder, &opT));
                auto opPtr = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
                MNNTEST_ASSERT(!SizeComputer::computeOutputSize(opPtr, {input.get()}, {output.get()}));
            }
        }

        // 13. CPULoop (While/LoopParam) initCommand region exceeding tensor bounds
        {
            NetT netT;
            netT.tensorName = {"in", "out"};
            netT.tensorNumber = 2;

            std::unique_ptr<OpT> inOp(new OpT);
            inOp->type = OpType_Input;
            inOp->main.type = OpParameter_Input;
            auto* inParam = new InputT;
            inParam->dims = {4};
            inParam->dtype = DataType_DT_FLOAT;
            inParam->dformat = MNN_DATA_FORMAT_NCHW;
            inOp->main.value = inParam;
            inOp->outputIndexes = {0};
            netT.oplists.emplace_back(std::move(inOp));

            std::unique_ptr<OpT> loopOp(new OpT);
            loopOp->type = OpType_While;
            loopOp->main.type = OpParameter_LoopParam;
            loopOp->inputIndexes = {0};
            loopOp->outputIndexes = {1};
            auto* loop = new LoopParamT;
            loop->tensorNumber = 2;
            loop->outputIndexes = {1};
            loop->inputIndexes = {0};
            loop->loopNumber = 1;
            loop->parallel = false;

            std::unique_ptr<TensorDescribeT> outDesc(new TensorDescribeT);
            outDesc->blob.reset(new BlobT);
            outDesc->blob->dims = {4};
            outDesc->blob->dataType = DataType_DT_FLOAT;
            outDesc->blob->dataFormat = MNN_DATA_FORMAT_NCHW;
            loop->extraTensorInfos.emplace_back(std::move(outDesc));

            std::unique_ptr<RegionCommandT> initCmd(new RegionCommandT);
            initCmd->op.reset(new OpT);
            initCmd->op->type = OpType_UnaryOp;
            initCmd->indexes = {1, 0};
            initCmd->size = {1, 1, 1024};
            std::unique_ptr<ViewT> dstView(new ViewT);
            dstView->stride = {1, 1, 1};
            std::unique_ptr<ViewT> srcView(new ViewT);
            srcView->stride = {1, 1, 1};
            initCmd->view.emplace_back(std::move(dstView));
            initCmd->view.emplace_back(std::move(srcView));
            loop->initCommand.emplace_back(std::move(initCmd));

            std::unique_ptr<RegionCommandT> bodyCmd(new RegionCommandT);
            bodyCmd->op.reset(new OpT);
            bodyCmd->op->type = OpType_UnaryOp;
            bodyCmd->indexes = {1, 0};
            bodyCmd->iterIndexes = {-1, -1};
            bodyCmd->steps = {0, 0};
            bodyCmd->size = {1, 1, 4};
            bodyCmd->fuse = -1;
            std::unique_ptr<ViewT> bodyDstView(new ViewT);
            bodyDstView->stride = {1, 1, 1};
            std::unique_ptr<ViewT> bodySrcView(new ViewT);
            bodySrcView->stride = {1, 1, 1};
            bodyCmd->view.emplace_back(std::move(bodyDstView));
            bodyCmd->view.emplace_back(std::move(bodySrcView));
            loop->commands.emplace_back(std::move(bodyCmd));

            loopOp->main.value = loop;
            netT.oplists.emplace_back(std::move(loopOp));

            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Net::Pack(builder, &netT));
            std::unique_ptr<Interpreter> net(
                Interpreter::createFromBuffer(builder.GetBufferPointer(), builder.GetSize()));
            MNNTEST_ASSERT(net != nullptr);
            ScheduleConfig cfg;
            auto session = net->createSession(cfg);
            if (session != nullptr) {
                MNNTEST_ASSERT(net->runSession(session) != NO_ERROR);
                net->releaseSession(session);
            }
        }

        // 14. Const-folded 1x1 Convolution (NHWC -> NC4HW4 convert + Strassen) DeferBufferAllocator lifetime
        {
            NetT netT;
            netT.tensorName = {"c0", "conv_out", "x", "y"};
            netT.tensorNumber = 4;

            std::unique_ptr<OpT> constOp(new OpT);
            constOp->type = OpType_Const;
            constOp->main.type = OpParameter_Blob;
            auto* blob = new BlobT;
            blob->dims = {1, 8, 8, 8};
            blob->dataFormat = MNN_DATA_FORMAT_NHWC;
            blob->dataType = DataType_DT_FLOAT;
            blob->float32s.assign(1 * 8 * 8 * 8, 0.25f);
            constOp->main.value = blob;
            constOp->outputIndexes = {0};
            netT.oplists.emplace_back(std::move(constOp));

            std::unique_ptr<OpT> convOp(new OpT);
            convOp->type = OpType_Convolution;
            convOp->main.type = OpParameter_Convolution2D;
            auto* conv = new Convolution2DT;
            conv->common.reset(new Convolution2DCommonT);
            conv->common->inputCount = 8;
            conv->common->outputCount = 8;
            conv->common->kernelX = 1;
            conv->common->kernelY = 1;
            conv->common->strideX = 1;
            conv->common->strideY = 1;
            conv->common->dilateX = 1;
            conv->common->dilateY = 1;
            conv->common->padMode = PadMode_SAME;
            conv->weight.assign(8 * 8, 0.1f);
            conv->bias.assign(8, 0.5f);
            convOp->main.value = conv;
            convOp->inputIndexes = {0};
            convOp->outputIndexes = {1};
            netT.oplists.emplace_back(std::move(convOp));

            std::unique_ptr<OpT> inOp(new OpT);
            inOp->type = OpType_Input;
            inOp->main.type = OpParameter_Input;
            auto* inParam = new InputT;
            inParam->dims = {1, 8, 8, 8};
            inParam->dtype = DataType_DT_FLOAT;
            inParam->dformat = MNN_DATA_FORMAT_NCHW;
            inOp->main.value = inParam;
            inOp->outputIndexes = {2};
            netT.oplists.emplace_back(std::move(inOp));

            std::unique_ptr<OpT> addOp(new OpT);
            addOp->type = OpType_BinaryOp;
            addOp->main.type = OpParameter_BinaryOp;
            auto* bin = new BinaryOpT;
            bin->opType = BinaryOpOperation_ADD;
            addOp->main.value = bin;
            addOp->inputIndexes = {1, 2};
            addOp->outputIndexes = {3};
            netT.oplists.emplace_back(std::move(addOp));

            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Net::Pack(builder, &netT));
            std::unique_ptr<Interpreter> net(
                Interpreter::createFromBuffer(builder.GetBufferPointer(), builder.GetSize()));
            MNNTEST_ASSERT(net != nullptr);
            ScheduleConfig cfg;
            auto session = net->createSession(cfg);
            MNNTEST_ASSERT(session != nullptr);
            MNNTEST_ASSERT(net->runSession(session) == NO_ERROR);
            net->releaseSession(session);
        }

        // 15. CPULoop zero-iteration (loopNumber == 0) succeeds cleanly
        {
            NetT netT;
            netT.tensorName = {"in", "idx", "out"};
            netT.tensorNumber = 3;

            std::unique_ptr<OpT> inOp(new OpT);
            inOp->type = OpType_Input;
            inOp->main.type = OpParameter_Input;
            auto* inParam = new InputT;
            inParam->dims = {4};
            inParam->dtype = DataType_DT_FLOAT;
            inParam->dformat = MNN_DATA_FORMAT_NCHW;
            inOp->main.value = inParam;
            inOp->outputIndexes = {0};
            netT.oplists.emplace_back(std::move(inOp));

            std::unique_ptr<OpT> idxOp(new OpT);
            idxOp->type = OpType_Input;
            idxOp->main.type = OpParameter_Input;
            auto* idxParam = new InputT;
            idxParam->dims = {1};
            idxParam->dtype = DataType_DT_INT32;
            idxParam->dformat = MNN_DATA_FORMAT_NCHW;
            idxOp->main.value = idxParam;
            idxOp->outputIndexes = {1};
            netT.oplists.emplace_back(std::move(idxOp));

            std::unique_ptr<OpT> loopOp(new OpT);
            loopOp->type = OpType_While;
            loopOp->main.type = OpParameter_LoopParam;
            loopOp->inputIndexes = {0, 1};
            loopOp->outputIndexes = {2};
            auto* loop = new LoopParamT;
            loop->tensorNumber = 3;
            loop->inputIndexes = {0, 1};
            loop->outputIndexes = {2};
            loop->loopNumber = 0;
            loop->parallel = false;

            std::unique_ptr<TensorDescribeT> outDesc(new TensorDescribeT);
            outDesc->blob.reset(new BlobT);
            outDesc->blob->dims = {4};
            outDesc->blob->dataType = DataType_DT_FLOAT;
            outDesc->blob->dataFormat = MNN_DATA_FORMAT_NCHW;
            loop->extraTensorInfos.emplace_back(std::move(outDesc));

            std::unique_ptr<RegionCommandT> bodyCmd(new RegionCommandT);
            bodyCmd->op.reset(new OpT);
            bodyCmd->op->type = OpType_UnaryOp;
            bodyCmd->indexes = {2, 0};
            bodyCmd->iterIndexes = {-1, 1};
            bodyCmd->steps = {1, 1};
            bodyCmd->size = {1, 1, 1};
            bodyCmd->fuse = -1;
            std::unique_ptr<ViewT> bodyDstView(new ViewT);
            bodyDstView->stride = {1, 1, 1};
            std::unique_ptr<ViewT> bodySrcView(new ViewT);
            bodySrcView->stride = {1, 1, 1};
            bodyCmd->view.emplace_back(std::move(bodyDstView));
            bodyCmd->view.emplace_back(std::move(bodySrcView));
            loop->commands.emplace_back(std::move(bodyCmd));

            loopOp->main.value = loop;
            netT.oplists.emplace_back(std::move(loopOp));

            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Net::Pack(builder, &netT));
            std::unique_ptr<Interpreter> net(
                Interpreter::createFromBuffer(builder.GetBufferPointer(), builder.GetSize()));
            MNNTEST_ASSERT(net != nullptr);
            ScheduleConfig cfg;
            auto session = net->createSession(cfg);
            MNNTEST_ASSERT(session != nullptr);
            MNNTEST_ASSERT(net->runSession(session) == NO_ERROR);
            net->releaseSession(session);
        }

        // 16. Scalar (0D) Reduction with axis 0 or -1 remains valid
        {
            std::unique_ptr<Tensor> input(Tensor::createDevice<float>({}));
            std::unique_ptr<Tensor> output(Tensor::createDevice<float>({}));
            for (int scalarAxis : {0, -1}) {
                OpT opT;
                opT.type = OpType_Reduction;
                opT.main.type = OpParameter_ReductionParam;
                auto* reduce = new ReductionParamT;
                reduce->operation = ReductionType_SUM;
                reduce->dim = {scalarAxis};
                opT.main.value = reduce;
                flatbuffers::FlatBufferBuilder builder;
                builder.Finish(Op::Pack(builder, &opT));
                auto opPtr = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
                MNNTEST_ASSERT(SizeComputer::computeOutputSize(opPtr, {input.get()}, {output.get()}));
            }
        }

        // 17. CPULoop fused (ScatterND reduction) general path skips out-of-bounds indices without heap OOB
        {
            NetT netT;
            netT.tensorName = {"src", "idx", "out"};
            netT.tensorNumber = 3;

            std::unique_ptr<OpT> srcOp(new OpT);
            srcOp->type = OpType_Input;
            srcOp->main.type = OpParameter_Input;
            auto* srcParam = new InputT;
            srcParam->dims = {2};
            srcParam->dtype = DataType_DT_FLOAT;
            srcParam->dformat = MNN_DATA_FORMAT_NCHW;
            srcOp->main.value = srcParam;
            srcOp->outputIndexes = {0};
            netT.oplists.emplace_back(std::move(srcOp));

            std::unique_ptr<OpT> idxOp(new OpT);
            idxOp->type = OpType_Input;
            idxOp->main.type = OpParameter_Input;
            auto* idxParam = new InputT;
            idxParam->dims = {2};
            idxParam->dtype = DataType_DT_INT32;
            idxParam->dformat = MNN_DATA_FORMAT_NCHW;
            idxOp->main.value = idxParam;
            idxOp->outputIndexes = {1};
            netT.oplists.emplace_back(std::move(idxOp));

            std::unique_ptr<OpT> loopOp(new OpT);
            loopOp->type = OpType_While;
            loopOp->main.type = OpParameter_LoopParam;
            loopOp->inputIndexes = {0, 1};
            loopOp->outputIndexes = {2};
            auto* loop = new LoopParamT;
            loop->tensorNumber = 3;
            loop->inputIndexes = {0, 1};
            loop->outputIndexes = {2};
            loop->loopNumber = 2;
            loop->parallel = false;

            std::unique_ptr<TensorDescribeT> outDesc(new TensorDescribeT);
            outDesc->blob.reset(new BlobT);
            outDesc->blob->dims = {4};
            outDesc->blob->dataType = DataType_DT_FLOAT;
            outDesc->blob->dataFormat = MNN_DATA_FORMAT_NCHW;
            loop->extraTensorInfos.emplace_back(std::move(outDesc));

            std::unique_ptr<RegionCommandT> zeroCmd(new RegionCommandT);
            zeroCmd->indexes = {2};
            loop->initCommand.emplace_back(std::move(zeroCmd));

            std::unique_ptr<RegionCommandT> bodyCmd(new RegionCommandT);
            bodyCmd->op.reset(new OpT);
            bodyCmd->op->type = OpType_UnaryOp;
            bodyCmd->indexes = {2, 0};
            bodyCmd->iterIndexes = {1, -1};
            bodyCmd->steps = {1, 1};
            bodyCmd->size = {1, 1, 1};
            bodyCmd->fuse = BinaryOpOperation_ADD;
            std::unique_ptr<ViewT> bodyDstView(new ViewT);
            bodyDstView->stride = {1, 1, 1};
            std::unique_ptr<ViewT> bodySrcView(new ViewT);
            bodySrcView->stride = {1, 1, 1};
            bodyCmd->view.emplace_back(std::move(bodyDstView));
            bodyCmd->view.emplace_back(std::move(bodySrcView));
            loop->commands.emplace_back(std::move(bodyCmd));

            loopOp->main.value = loop;
            netT.oplists.emplace_back(std::move(loopOp));

            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Net::Pack(builder, &netT));
            std::unique_ptr<Interpreter> net(
                Interpreter::createFromBuffer(builder.GetBufferPointer(), builder.GetSize()));
            MNNTEST_ASSERT(net != nullptr);
            ScheduleConfig cfg;
            auto session = net->createSession(cfg);
            MNNTEST_ASSERT(session != nullptr);
            auto* idxTensor = net->getSessionInput(session, "idx");
            auto* srcTensor = net->getSessionInput(session, "src");
            MNNTEST_ASSERT(idxTensor != nullptr && srcTensor != nullptr);
            idxTensor->host<int32_t>()[0] = 9999;
            idxTensor->host<int32_t>()[1] = -5;
            srcTensor->host<float>()[0] = 1.f;
            srcTensor->host<float>()[1] = 2.f;
            MNNTEST_ASSERT(net->runSession(session) == NO_ERROR);
            net->releaseSession(session);
        }

        return true;
    }
};
MNNTestSuiteRegister(ModelLoadValidationTest, "core/model_load_validation");
