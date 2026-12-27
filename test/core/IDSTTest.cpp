//
//  IDSTTest.cpp
//  MNNTests
//
//  Created by MNN on 2021/04/21.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "MNNTestSuite.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <MNN/Tensor.hpp>
#include "core/IDSTEncoder.hpp"
#include "core/ConvolutionCommon.hpp"
#include "core/FileLoader.hpp"
using namespace MNN;

class IDSTTest : public MNNTestCase {
public:
    virtual ~IDSTTest() = default;
    virtual bool run(int precision) {
        int kernelNum = 2, kernelSize = 8;
        std::vector<float> weight(kernelNum * kernelSize, 0.f);
        std::vector<float> scale(kernelNum, 0.f);
        std::vector<int8_t> quantWeight(kernelNum * kernelSize, 0);
        // IDST encode
        std::unique_ptr<IDSTQuanT> idstQuantT = IDSTEncoder::encode(weight.data(), scale, kernelSize, kernelNum, false, quantWeight.data(), -127);
        Convolution2DT* conv2dT = new Convolution2DT;
        std::unique_ptr<OpT> opT(new OpT);
        conv2dT->quanParameter = std::move(idstQuantT);
        opT->type = OpType_Convolution;
        opT->main.type = OpParameter_Convolution2D;
        opT->main.value = conv2dT;
        flatbuffers::FlatBufferBuilder builder;
        auto lastOffset = Op::Pack(builder, opT.get());
        builder.Finish(lastOffset);
        auto op = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
        // IDST decode
        std::shared_ptr<ConvolutionCommon::Int8Common> common = ConvolutionCommon::load(op);
        // is input == output ?
        bool res = (0 == memcmp(common->weightFloat.get(), weight.data(), weight.size()));
        return res;
    }
};
MNNTestSuiteRegister(IDSTTest, "core/idst");

class IDSTFp16MetadataTest : public MNNTestCase {
    static bool checkCase(bool asymmetric, int aMin, float quantScale) {
        const int blockSize = 8, blockCount = 4;
        std::vector<float> alpha(asymmetric ? 2 * blockCount : blockCount);
        std::vector<int8_t> codes(blockSize * blockCount);
        for (int b = 0; b < blockCount; ++b) {
            const float scale = 0.0137f + 0.0031f * b;
            if (asymmetric) {
                alpha[2 * b] = -0.1937f + 0.0413f * b + (aMin == 1 ? 128 * scale : 0);
                alpha[2 * b + 1] = scale;
            } else {
                alpha[b] = scale;
            }
        }
        for (int i = 0; i < codes.size(); ++i) {
            codes[i] = (i * 7) % 256 - 128;
        }
        OpT opT;
        opT.type = OpType_Convolution;
        opT.main.type = OpParameter_Convolution2D;
        opT.main.value = new Convolution2DT;
        auto conv = opT.main.AsConvolution2D();
        conv->quanParameter = IDSTEncoder::encode(nullptr, alpha, blockSize, blockCount, asymmetric, codes.data(),
                                                 aMin, {8, false, 16});
        auto quan = conv->quanParameter.get();
        quan->quantScale = quantScale;
        MNNTEST_ASSERT(quan->scaleStorage == ScaleStorageType_FP16 && quan->alpha.empty());
        MNNTEST_ASSERT(quan->alphaFp16.size() == alpha.size());
        // The oracle starts from serialized half bits, not the unrounded source metadata.
        for (int i = 0; i < alpha.size(); ++i) {
            half_float::half h;
            ::memcpy(&h, &quan->alphaFp16[i], sizeof(uint16_t));
            alpha[i] = float(h);
        }
        if (asymmetric && aMin <= 0) {
            for (int b = 0; b < blockCount; ++b) {
                alpha[2 * b] -= (aMin == 0 ? -128 : aMin) * alpha[2 * b + 1];
            }
        }
        for (auto& v : alpha) {
            v *= quantScale;
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Op::Pack(builder, &opT));
        auto op = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
        auto lazy = ConvolutionCommon::load(op, nullptr, false, true, nullptr, true);
        auto eager = ConvolutionCommon::load(op, nullptr, false, true, nullptr);
        const bool halfOnly = (!asymmetric || aMin > 0) && quantScale == 1.0f;
        MNNTEST_ASSERT(lazy && eager && lazy->alphaIsFp16 && lazy->alphaHalf.get());
        MNNTEST_ASSERT(lazy->alphaSize == alpha.size() && eager->alphaSize == alpha.size());
        MNNTEST_ASSERT((lazy->alpha.get() == nullptr) == halfOnly && eager->alpha.get());
        MNNTEST_ASSERT(lazy->asymmetric == asymmetric && eager->asymmetric == asymmetric);
        MNNTEST_ASSERT(0 == ::memcmp(lazy->alphaHalf.get(), quan->alphaFp16.data(), alpha.size() * sizeof(uint16_t)));
        MNNTEST_ASSERT(lazy->weight.get() && eager->weight.get());
        MNNTEST_ASSERT(lazy->weight.size() == codes.size() && eager->weight.size() == codes.size());
        MNNTEST_ASSERT(0 == ::memcmp(lazy->weight.get(), codes.data(), codes.size()));
        MNNTEST_ASSERT(0 == ::memcmp(eager->weight.get(), codes.data(), codes.size()));
        for (int i = 0; i < alpha.size(); ++i) {
            MNNTEST_ASSERT(eager->alpha.get()[i] == alpha[i]);
            MNNTEST_ASSERT(halfOnly || lazy->alpha.get()[i] == alpha[i]);
        }
        auto floats = ConvolutionCommon::load(op, nullptr, true, false, nullptr, true);
        MNNTEST_ASSERT(floats && floats->weightFloat.get() && floats->weightFloat.size() == codes.size());
        for (int i = 0; i < codes.size(); ++i) {
            const int b = i / blockSize;
            const float expected = asymmetric ? codes[i] * alpha[2 * b + 1] + alpha[2 * b] : codes[i] * alpha[b];
            MNNTEST_ASSERT(std::isfinite(floats->weightFloat.get()[i]));
            MNNTEST_ASSERT(std::fabs(floats->weightFloat.get()[i] - expected) < 1e-6f);
        }
        // Verify externalized weight + FP16 scales (buffer/alphaFp16 cleared, only scaleStorage remains).
        const char* extPath = "./idst_ext_fp16_test.weight";
        struct TempFileGuard {
            const char* path;
            ~TempFileGuard() {
                std::remove(path);
            }
        } guard{extPath};
        const auto savedAlphaFp16 = quan->alphaFp16;
        const size_t bufBytes = quan->buffer.size();
        const size_t alphaBytes = savedAlphaFp16.size() * sizeof(savedAlphaFp16[0]);
        {
            std::ofstream out(extPath, std::ios::binary | std::ios::trunc);
            MNNTEST_ASSERT(out.is_open());
            out.write(reinterpret_cast<const char*>(quan->buffer.data()), static_cast<std::streamsize>(bufBytes));
            out.write(reinterpret_cast<const char*>(savedAlphaFp16.data()), static_cast<std::streamsize>(alphaBytes));
            MNNTEST_ASSERT(out.good());
        }
        quan->buffer.clear();
        quan->alphaFp16.clear();
        conv->external = {0, static_cast<int64_t>(bufBytes), static_cast<int64_t>(alphaBytes)};
        opT.externalPath = extPath;
        flatbuffers::FlatBufferBuilder extBuilder;
        extBuilder.Finish(Op::Pack(extBuilder, &opT));
        auto extOp = flatbuffers::GetRoot<Op>(extBuilder.GetBufferPointer());
        auto extLazy = ConvolutionCommon::load(extOp, nullptr, false, true, nullptr, true);
        MNNTEST_ASSERT(extLazy && extLazy->alphaIsFp16 && extLazy->alphaHalf.get());
        MNNTEST_ASSERT(extLazy->alphaSize == alpha.size());
        MNNTEST_ASSERT(0 == ::memcmp(extLazy->alphaHalf.get(), savedAlphaFp16.data(), alphaBytes));
        MNNTEST_ASSERT(extLazy->weight.get() && extLazy->weight.size() == codes.size());
        MNNTEST_ASSERT(0 == ::memcmp(extLazy->weight.get(), codes.data(), codes.size()));
        auto extFloats = ConvolutionCommon::load(extOp, nullptr, true, false, nullptr, true);
        MNNTEST_ASSERT(extFloats && extFloats->weightFloat.get() && extFloats->weightFloat.size() == codes.size());
        for (int i = 0; i < codes.size(); ++i) {
            const int b = i / blockSize;
            const float expected = asymmetric ? codes[i] * alpha[2 * b + 1] + alpha[2 * b] : codes[i] * alpha[b];
            MNNTEST_ASSERT(std::isfinite(extFloats->weightFloat.get()[i]));
            MNNTEST_ASSERT(std::fabs(extFloats->weightFloat.get()[i] - expected) < 1e-6f);
        }
        return true;
    }

public:
    bool run(int precision) override {
        MNNTEST_ASSERT(checkCase(false, 1, 1.0f));
        MNNTEST_ASSERT(checkCase(true, 1, 1.0f));
        MNNTEST_ASSERT(checkCase(true, -128, 1.0f));
        MNNTEST_ASSERT(checkCase(true, 0, 1.0f));
        MNNTEST_ASSERT(checkCase(false, 1, 1.7f));
        MNNTEST_ASSERT(checkCase(true, 1, 1.7f));
        MNNTEST_ASSERT(checkCase(true, -128, 1.7f));
        return true;
    }
};
MNNTestSuiteRegister(IDSTFp16MetadataTest, "core/idst/fp16_metadata");

class IDSTNullAndTruncatedBufferTest : public MNNTestCase {
public:
    bool run(int precision) override {
        char dst[8] = {0};
        MemoryLoader nullLoader(nullptr, 0);
        MNNTEST_ASSERT(!nullLoader.read(dst, 1));
        unsigned char smallBuf[2] = {1, 2};
        MemoryLoader smallLoader(smallBuf, 2);
        MNNTEST_ASSERT(!smallLoader.read(dst, -1));
        MNNTEST_ASSERT(!smallLoader.read(dst, 4));
        MNNTEST_ASSERT(smallLoader.read(dst, 2));
        MNNTEST_ASSERT(!smallLoader.read(dst, 1));

        // Null/empty buffer without externalPath and truncated IDST type-1/type-2 buffers must fail cleanly.
        for (int qtype : {1, 2}) {
            for (const auto& payload : std::vector<std::vector<int8_t>>{{}, {2}}) {
                OpT opT;
                opT.type = OpType_Convolution;
                opT.main.type = OpParameter_Convolution2D;
                auto conv = new Convolution2DT;
                conv->common.reset(new Convolution2DCommonT);
                conv->common->outputCount = 1;
                conv->quanParameter.reset(new IDSTQuanT);
                conv->quanParameter->type = qtype;
                conv->quanParameter->buffer = payload;
                opT.main.value = conv;
                flatbuffers::FlatBufferBuilder builder;
                builder.Finish(Op::Pack(builder, &opT));
                auto op = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
                MNNTEST_ASSERT(ConvolutionCommon::load(op) == nullptr);
                std::shared_ptr<ConvolutionCommon::Int8Common> quanCommon;
                const float* originWeight = nullptr;
                int originWeightSize = 0;
                ConvolutionCommon::getConvParameters(&quanCommon, nullptr, op, &originWeight, &originWeightSize);
                MNNTEST_ASSERT(originWeight == nullptr && originWeightSize == 0);
                const int8_t* int8Weight = nullptr;
                int int8WeightSize = 0;
                float scale = 0.0f;
                int32_t bias = 0;
                MNNTEST_ASSERT(!ConvolutionCommon::getConvInt8Parameters(op, quanCommon, nullptr, int8Weight, int8WeightSize, &scale, &bias, 1));
            }
        }
        // type-4 with forceFloat=true and empty alpha must fail cleanly instead of dividing by zero.
        {
            OpT opT;
            opT.type = OpType_Convolution;
            opT.main.type = OpParameter_Convolution2D;
            auto conv = new Convolution2DT;
            conv->common.reset(new Convolution2DCommonT);
            conv->common->outputCount = 1;
            conv->quanParameter.reset(new IDSTQuanT);
            conv->quanParameter->type = 4;
            conv->quanParameter->buffer = {1, 2, 3, 4};
            opT.main.value = conv;
            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Op::Pack(builder, &opT));
            auto op = flatbuffers::GetRoot<Op>(builder.GetBufferPointer());
            MNNTEST_ASSERT(ConvolutionCommon::load(op, nullptr, true) == nullptr);
        }
        return true;
    }
};
MNNTestSuiteRegister(IDSTNullAndTruncatedBufferTest, "core/idst/null_buffer");
