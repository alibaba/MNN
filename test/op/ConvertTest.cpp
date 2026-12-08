//
//  ConvertTest.cpp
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
class ConvertTest : public MNNTestCase {
public:
    virtual ~ConvertTest() = default;
    virtual bool run(int precision) {
        auto input = _Input({4, 1, 1, 3}, NHWC);
        input->setName("input_tensor");
        // set input data
        const float inpudata[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
        auto inputPtr          = input->writeMap<float>();
        memcpy(inputPtr, inpudata, 12 * sizeof(float));
        input->unMap();
        auto output                             = _Convert(input, NC4HW4);
        const std::vector<float> expectedOutput = {1.0f, 2.0f, 3.0f, 0.0f, 4.0f,  5.0f,  6.0f,  0.0f,
                                                   7.0f, 8.0f, 9.0f, 0.0f, 10.0f, 11.0f, 12.0f, 0.0f};
        {
            auto gotOutput = output->readMap<float>();
            if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.01)) {
                FUNC_PRINT(1);
                MNN_ERROR("ConvertTest test failed!\n");
                for (int i = 0; i < 16; ++i) {
                    MNN_PRINT("Correct: %f - Compute: %f\n", expectedOutput[i], gotOutput[i]);
                }
                return false;
            }
        }
        output = _Convert(output, NHWC);
        {
            auto gotOutput = output->readMap<float>();
            if (!checkVector<float>(gotOutput, inpudata, 12, 0.01)) {
                FUNC_PRINT(1);
                MNN_ERROR("ConvertTest test failed!\n");
                for (int i = 0; i < 12; ++i) {
                    MNN_PRINT("Correct: %f - Compute: %f\n", inpudata[i], gotOutput[i]);
                }
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(ConvertTest, "op/convert");

class Convert5DTest : public MNNTestCase {
public:
    virtual ~Convert5DTest() = default;
    bool runOnce(int precision) {
        std::vector<std::vector<int>> shapes = {
            {1, 4, 4, 8, 8},
            {2, 5, 3, 7, 9},
        };
        for (const auto& shape : shapes) {
            int total = 1;
            for (int d : shape) {
                total *= d;
            }
            auto input = _Input(shape, NCHW);
            auto inputPtr = input->writeMap<float>();
            std::vector<float> expected(total);
            for (int i = 0; i < total; ++i) {
                float v = (float)((i % 97) + 1) * 0.125f;
                inputPtr[i] = v;
                expected[i] = v;
            }
            input->unMap();

            // Round-trip NCHW -> NC4HW4 -> Relu (materialize on device) -> NCHW
            auto c4 = _Convert(input, NC4HW4);
            auto mat = _Relu(c4);
            auto out = _Convert(mat, NCHW);
            auto outPtr = out->readMap<float>();
            if (!checkVector<float>(outPtr, expected.data(), total, 0.01f)) {
                MNN_ERROR("Convert5DTest failed for shape {%d,%d,%d,%d,%d}!\n",
                          shape[0], shape[1], shape[2], shape[3], shape[4]);
                return false;
            }
        }
        return true;
    }
    virtual bool run(int precision) {
        if (!runOnce(precision)) {
            return false;
        }
        if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_OPENCL &&
            MNNTestSuite::get()->pStaus.thread == 0) {
            MNN::BackendConfig config;
            config.precision = (MNN::BackendConfig::PrecisionMode)precision;
            config.memory = (MNN::BackendConfig::MemoryMode)MNNTestSuite::get()->pStaus.memory;
            for (int mode : {MNN_GPU_MEMORY_IMAGE, MNN_GPU_MEMORY_BUFFER}) {
                auto exe = MNN::Express::Executor::newExecutor(MNN_FORWARD_OPENCL, config, mode);
                if (exe == nullptr) {
                    continue;
                }
                MNN::Express::ExecutorScope scope(exe);
                if (!runOnce(precision)) {
                    MNN_ERROR("Convert5DTest failed in OpenCL mode %d!\n", mode);
                    return false;
                }
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(Convert5DTest, "op/convert_5d");
