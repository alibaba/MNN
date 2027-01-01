//
//  FloatToInt8Test.cpp
//  MNNTests
//
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <cmath>
#include <vector>
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include "MNNTestSuite.h"
#include "MNN_generated.h"

using namespace MNN;
using namespace MNN::Express;

// Build a FloatToInt8 op directly, because the _FloatToInt8 helpers cannot carry
// per-channel floatzeros.
static VARP floatToInt8WithZeros(VARP x, const std::vector<float>& scales, const std::vector<float>& zeros) {
    std::unique_ptr<OpT> op(new OpT);
    op->type       = OpType_FloatToInt8;
    op->main.type  = OpParameter_QuantizedFloatParam;
    op->main.value = new QuantizedFloatParamT;
    auto param     = op->main.AsQuantizedFloatParam();
    param->tensorScale = scales;
    param->floatzeros  = zeros;
    param->clampMin    = -128;
    param->clampMax    = 127;
    return Variable::create(Expr::create(op.get(), {x}));
}

// channels must cover more than one pack so that channel 0's zero point cannot
// stand in for the others.
static const int kChannels = 8;
static const int kWidth    = 2;

static bool checkPerChannelZeroPoints(const std::vector<float>& zeros, const char* name) {
    auto input = _Input({1, kChannels, 1, kWidth}, NCHW, halide_type_of<float>());
    auto data  = input->writeMap<float>();
    for (int i = 0; i < kChannels * kWidth; ++i) {
        data[i] = 1.0f;
    }
    input->unMap();

    const std::vector<float> scales(kChannels, 1.0f);
    auto quantized = floatToInt8WithZeros(_Convert(input, NC4HW4), scales, zeros);
    // Read the logical int8 values back; on x86 the storage is biased by +128.
    auto logical = _Convert(_Int8ToFloat(quantized, _Scalar<float>(1.0f)), NCHW);

    auto ptr = logical->readMap<float>();
    if (nullptr == ptr) {
        MNN_ERROR("FloatToInt8 %s: null output\n", name);
        return false;
    }
    bool pass = true;
    for (int c = 0; c < kChannels; ++c) {
        const float expected = std::round(1.0f * 1.0f + zeros[c]);
        for (int w = 0; w < kWidth; ++w) {
            const float got = ptr[c * kWidth + w];
            if (std::fabs(got - expected) > 1e-4f) {
                MNN_ERROR("FloatToInt8 %s: channel %d pos %d got %f, expected %f (zero=%f)\n", name, c, w, got,
                          expected, zeros[c]);
                pass = false;
            }
        }
    }
    return pass;
}

// Every channel keeps its own zero point. Before the fix only floatzeros[0] was
// kept, so channels 4..7 were quantized with channel 0's zero point.
class FloatToInt8PerChannelZeroTest : public MNNTestCase {
    bool run(int precision) override {
        return checkPerChannelZeroPoints({0, 0, 0, 0, 10, 10, 10, 10}, "per_channel");
    }
};

// Control: a zero point that is the same everywhere already worked.
class FloatToInt8UniformZeroTest : public MNNTestCase {
    bool run(int precision) override {
        return checkPerChannelZeroPoints(std::vector<float>(kChannels, 10.0f), "uniform");
    }
};

// Control: no floatzeros at all, so the scalar zeroPoint field applies.
class FloatToInt8NoFloatZeroTest : public MNNTestCase {
    bool run(int precision) override {
        auto input = _Input({1, kChannels, 1, kWidth}, NCHW, halide_type_of<float>());
        auto data  = input->writeMap<float>();
        for (int i = 0; i < kChannels * kWidth; ++i) {
            data[i] = 1.0f;
        }
        input->unMap();

        auto quantized = _FloatToInt8(_Convert(input, NC4HW4), _Scalar<float>(1.0f), -128, 127, int8_t(5));
        auto logical   = _Convert(_Int8ToFloat(quantized, _Scalar<float>(1.0f)), NCHW);
        auto ptr       = logical->readMap<float>();
        if (nullptr == ptr) {
            MNN_ERROR("FloatToInt8 no_float_zero: null output\n");
            return false;
        }
        for (int i = 0; i < kChannels * kWidth; ++i) {
            if (std::fabs(ptr[i] - 6.0f) > 1e-4f) {
                MNN_ERROR("FloatToInt8 no_float_zero: index %d got %f, expected 6\n", i, ptr[i]);
                return false;
            }
        }
        return true;
    }
};

MNNTestSuiteRegister(FloatToInt8PerChannelZeroTest, "op/float_to_int8/per_channel_zero");
MNNTestSuiteRegister(FloatToInt8UniformZeroTest, "op/float_to_int8/uniform_zero");
MNNTestSuiteRegister(FloatToInt8NoFloatZeroTest, "op/float_to_int8/no_float_zero");
