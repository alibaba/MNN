//
//  CastTest.cpp
//  MNNTests
//
//  Created by MNN on 2019/01/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include "MNNTestSuite.h"
#include "TestUtils.h"

using namespace MNN::Express;

static bool int32ToInt8() {
    auto input = _Input({4, 1, 1, 3}, NHWC, halide_type_of<int32_t>());
    input->setName("input_tensor");
    // set input data
    const int inpudata[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    auto inputPtr          = input->writeMap<int32_t>();
    memcpy(inputPtr, inpudata, 12 * sizeof(int32_t));
    input->unMap();
    auto output                              = _Cast<int8_t>(input);
    const std::vector<int8_t> expectedOutput = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    {
        auto gotOutput = output->readMap<int8_t>();
        if (!checkVector<int8_t>(gotOutput, expectedOutput.data(), 12, 0)) {
            FUNC_PRINT(1);
            for (int i = 0; i < 12; ++i) {
                MNN_PRINT("Correct: %d - Compute: %d\n", expectedOutput[i], gotOutput[i]);
            }
            return false;
        }
    }
    output = _Cast<int32_t>(output);
    {
        auto gotOutput = output->readMap<int32_t>();
        if (!checkVector<int32_t>(gotOutput, inpudata, 12, 0)) {
            FUNC_PRINT(1);
            for (int i = 0; i < 12; ++i) {
                MNN_PRINT("Correct: %d - Compute: %d\n", inpudata[i], gotOutput[i]);
            }
            return false;
        }
    }
    return true;
}
static bool int32ToFloat32() {
    auto input = _Input({4, 1, 1, 3}, NHWC);
    input->setName("input_tensor");
    // set input data
    const float inpudata[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    auto inputPtr          = input->writeMap<float>();
    memcpy(inputPtr, inpudata, 12 * sizeof(float));
    input->unMap();
    auto output                              = _Cast<int32_t>(input);
    const std::vector<int32_t> expectedOutput = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    {
        auto gotOutput = output->readMap<int32_t>();
        if (!checkVector<int32_t>(gotOutput, expectedOutput.data(), 12, 0)) {
            FUNC_PRINT(1);
            for (int i = 0; i < 12; ++i) {
                MNN_PRINT("Correct: %d - Compute: %d\n", expectedOutput[i], gotOutput[i]);
            }
            return false;
        }
    }
    output = _Cast<float>(output);
    {
        auto gotOutput = output->readMap<float>();
        if (!checkVector<float>(gotOutput, inpudata, 12, 0.01)) {
            FUNC_PRINT(1);
            for (int i = 0; i < 12; ++i) {
                MNN_PRINT("Correct: %f - Compute: %f\n", inpudata[i], gotOutput[i]);
            }
            return false;
        }
    }
    return true;
}
static bool int8ToFloat32() {
    auto input = _Input({4, 1, 1, 3}, NHWC);
    input->setName("input_tensor");
    // set input data
    const float inpudata[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    auto inputPtr          = input->writeMap<float>();
    memcpy(inputPtr, inpudata, 12 * sizeof(float));
    input->unMap();
    auto output                              = _Cast<int8_t>(input);
    const std::vector<int8_t> expectedOutput = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    {
        auto gotOutput = output->readMap<int8_t>();
        if (!checkVector<int8_t>(gotOutput, expectedOutput.data(), 12, 0)) {
            FUNC_PRINT(1);
            for (int i = 0; i < 12; ++i) {
                MNN_PRINT("Correct: %d - Compute: %d\n", expectedOutput[i], gotOutput[i]);
            }
            return false;
        }
    }
    output = _Cast<float>(output);
    {
        auto gotOutput = output->readMap<float>();
        if (!checkVector<float>(gotOutput, inpudata, 12, 0.01)) {
            FUNC_PRINT(1);
            for (int i = 0; i < 12; ++i) {
                MNN_PRINT("Correct: %f - Compute: %f\n", inpudata[i], gotOutput[i]);
            }
            return false;
        }
    }
    return true;
}

static bool uint8ToFloat32() {
    auto input = _Input({4, 1, 1, 3}, NHWC);
    input->setName("input_tensor");
    // set input data
    const float inpudata[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    auto inputPtr          = input->writeMap<float>();
    memcpy(inputPtr, inpudata, 12 * sizeof(float));
    input->unMap();
    auto output                              = _Cast<uint8_t>(input);
    const std::vector<uint8_t> expectedOutput = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    {
        auto gotOutput = output->readMap<uint8_t>();
        if (!checkVector<uint8_t>(gotOutput, expectedOutput.data(), 12, 0)) {
            FUNC_PRINT(1);
            for (int i = 0; i < 12; ++i) {
                MNN_PRINT("Correct: %d - Compute: %d\n", expectedOutput[i], gotOutput[i]);
            }
            return false;
        }
    }
    output = _Cast<float>(output);
    {
        auto gotOutput = output->readMap<float>();
        if (!checkVector<float>(gotOutput, inpudata, 12, 0.01)) {
            FUNC_PRINT(1);
            for (int i = 0; i < 12; ++i) {
                MNN_PRINT("Correct: %f - Compute: %f\n", inpudata[i], gotOutput[i]);
            }
            return false;
        }
    }
    return true;
}

static bool floatToBool() {
    // GPU backends still cast to bool as `value > 0` (and only for 4-byte sources).
    MNNTEST_CPU_ONLY();
    auto input = _Input({1, 5}, NCHW, halide_type_of<float>());
    input->setName("input_tensor");
    const float inpudata[] = {0.0f, -0.0f, 0.5f, -2.0f, 3.0f};
    auto inputPtr          = input->writeMap<float>();
    memcpy(inputPtr, inpudata, 5 * sizeof(float));
    input->unMap();
    std::unique_ptr<MNN::OpT> op(new MNN::OpT);
    op->main.type  = MNN::OpParameter_CastParam;
    op->type       = MNN::OpType_Cast;
    op->main.value = new MNN::CastParamT;
    op->main.AsCastParam()->dstT = MNN::DataType_DT_BOOL;
    auto output                  = Variable::create(Expr::create(std::move(op), {input}));
    const int32_t expectedOutput[] = {0, 0, 1, 1, 1};
    auto gotOutput                 = output->readMap<int32_t>();
    if (!checkVector<int32_t>(gotOutput, expectedOutput, 5, 0)) {
        FUNC_PRINT(1);
        for (int i = 0; i < 5; ++i) {
            MNN_PRINT("Correct: %d - Compute: %d\n", expectedOutput[i], gotOutput[i]);
        }
        return false;
    }
    return true;
}

static bool int8ToBool() {
    MNNTEST_CPU_ONLY();
    auto input = _Input({2, 3}, NCHW, halide_type_of<int8_t>());
    input->setName("input_tensor");
    const int8_t inpudata[] = {0, 1, -1, 3, -128, 0};
    auto inputPtr           = input->writeMap<int8_t>();
    memcpy(inputPtr, inpudata, 6 * sizeof(int8_t));
    input->unMap();
    std::unique_ptr<MNN::OpT> op(new MNN::OpT);
    op->main.type  = MNN::OpParameter_CastParam;
    op->type       = MNN::OpType_Cast;
    op->main.value = new MNN::CastParamT;
    op->main.AsCastParam()->dstT = MNN::DataType_DT_BOOL;
    auto output                  = Variable::create(Expr::create(std::move(op), {input}));
    const int32_t expectedOutput[] = {0, 1, 1, 1, 1, 0};
    auto gotOutput                 = output->readMap<int32_t>();
    if (!checkVector<int32_t>(gotOutput, expectedOutput, 6, 0)) {
        FUNC_PRINT(1);
        for (int i = 0; i < 6; ++i) {
            MNN_PRINT("Correct: %d - Compute: %d\n", expectedOutput[i], gotOutput[i]);
        }
        return false;
    }
    return true;
}

class CastTest : public MNNTestCase {
public:
    virtual ~CastTest() = default;
    virtual bool run(int precision) {
        auto res = int8ToFloat32();
        res = res && int32ToFloat32();
        res = res && int32ToInt8();
        res = res && uint8ToFloat32();
        res = res && floatToBool();
        res = res && int8ToBool();
        return res;
    }
};
MNNTestSuiteRegister(CastTest, "op/cast");
