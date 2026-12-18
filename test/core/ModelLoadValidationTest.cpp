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
            MNNTEST_ASSERT(!OpCommonUtils::checkNet(buf.data(), buf.size()));
            std::unique_ptr<Interpreter> net(Interpreter::createFromBuffer(buf.data(), buf.size()));
            MNNTEST_ASSERT(net == nullptr);
        }

        // 3. Out-of-range tensor index
        {
            auto buf = buildSingleConstNet({1}, {1.f}, true, 10, 1);
            MNNTEST_ASSERT(!OpCommonUtils::checkNet(buf.data(), buf.size()));
            std::unique_ptr<Interpreter> net(Interpreter::createFromBuffer(buf.data(), buf.size()));
            MNNTEST_ASSERT(net == nullptr);
        }

        // 4. Out-of-range OpType in net and lookup tables
        {
            auto buf = buildInvalidOpTypeNet(OpType_MAX + 50);
            MNNTEST_ASSERT(!OpCommonUtils::checkNet(buf.data(), buf.size()));
            std::unique_ptr<Interpreter> net(Interpreter::createFromBuffer(buf.data(), buf.size()));
            MNNTEST_ASSERT(net == nullptr);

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

            uint8_t small[4] = {1, 2, 3, 4};
            MemoryLoader loader(small, sizeof(small));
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

        return true;
    }
};
MNNTestSuiteRegister(ModelLoadValidationTest, "core/model_load_validation");
