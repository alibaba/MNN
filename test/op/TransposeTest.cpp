//
//  TransposeTest.cpp
//  MNNTests
//
//  Created by MNN on 2020/07/29.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <cstring>
#include <memory>
#include <vector>
#include "MNNTestSuite.h"
#include "TestUtils.h"

using namespace MNN;
using namespace MNN::Express;
class TransposeTest : public MNNTestCase {
public:
    virtual ~TransposeTest() = default;
    virtual bool run(int precision) {
        const int n = 2, c = 3, h = 4, w = 4;
        const std::vector<float> inputData      = {0.5488,
                                              0.7152,
                                              0.6028,
                                              0.5449,
                                              0.4237,
                                              0.6459,
                                              0.4376,
                                              0.8918,
                                              0.9637,
                                              0.3834,
                                              0.7917,
                                              0.5289,
                                              0.568,
                                              0.9256,
                                              0.071,
                                              0.0871,

                                              0.0202,
                                              0.8326,
                                              0.7782,
                                              0.87,
                                              0.9786,
                                              0.7992,
                                              0.4615,
                                              0.7805,
                                              0.1183,
                                              0.6399,
                                              0.1434,
                                              0.9447,
                                              0.5218,
                                              0.4147,
                                              0.2646,
                                              0.7742,

                                              0.4562,
                                              0.5684,
                                              0.0188,
                                              0.6176,
                                              0.6121,
                                              0.6169,
                                              0.9437,
                                              0.6818,
                                              0.3595,
                                              0.437,
                                              0.6976,
                                              0.0602,
                                              0.6668,
                                              0.6706,
                                              0.2104,
                                              0.1289

                                              ,
                                              0.5488,
                                              0.7152,
                                              0.6028,
                                              0.5449,
                                              0.4237,
                                              0.6459,
                                              0.4376,
                                              0.8918,
                                              0.9637,
                                              0.3834,
                                              0.7917,
                                              0.5289,
                                              0.568,
                                              0.9256,
                                              0.071,
                                              0.0871,

                                              0.0202,
                                              0.8326,
                                              0.7782,
                                              0.87,
                                              0.9786,
                                              0.7992,
                                              0.4615,
                                              0.7805,
                                              0.1183,
                                              0.6399,
                                              0.1434,
                                              0.9447,
                                              0.5218,
                                              0.4147,
                                              0.2646,
                                              0.7742,

                                              0.4562,
                                              0.5684,
                                              0.0188,
                                              0.6176,
                                              0.6121,
                                              0.6169,
                                              0.9437,
                                              0.6818,
                                              0.3595,
                                              0.437,
                                              0.6976,
                                              0.0602,
                                              0.6668,
                                              0.6706,
                                              0.2104,
                                              0.1289};
        const std::vector<float> expectedOutput = {
            0.5488, 0.0202, 0.4562, 0.4237, 0.9786, 0.6121, 0.9637, 0.1183, 0.3595, 0.5680, 0.5218, 0.6668,

            0.7152, 0.8326, 0.5684, 0.6459, 0.7992, 0.6169, 0.3834, 0.6399, 0.4370, 0.9256, 0.4147, 0.6706,

            0.6028, 0.7782, 0.0188, 0.4376, 0.4615, 0.9437, 0.7917, 0.1434, 0.6976, 0.0710, 0.2646, 0.2104,

            0.5449, 0.8700, 0.6176, 0.8918, 0.7805, 0.6818, 0.5289, 0.9447, 0.0602, 0.0871, 0.7742, 0.1289,

            0.5488, 0.0202, 0.4562, 0.4237, 0.9786, 0.6121, 0.9637, 0.1183, 0.3595, 0.5680, 0.5218, 0.6668,

            0.7152, 0.8326, 0.5684, 0.6459, 0.7992, 0.6169, 0.3834, 0.6399, 0.4370, 0.9256, 0.4147, 0.6706,

            0.6028, 0.7782, 0.0188, 0.4376, 0.4615, 0.9437, 0.7917, 0.1434, 0.6976, 0.0710, 0.2646, 0.2104,

            0.5449, 0.8700, 0.6176, 0.8918, 0.7805, 0.6818, 0.5289, 0.9447, 0.0602, 0.0871, 0.7742, 0.1289};
        auto input = _Input({n, c, h, w}, NCHW, halide_type_of<float>());
        input->setName("input_tensor");
        auto inputPtr = input->writeMap<float>();
        memcpy(inputPtr, inputData.data(), inputData.size() * sizeof(float));
        input->unMap();
        auto output    = _Transpose(input, {0, 3, 2, 1});
        auto gotOutput = output->readMap<float>();
        if (!checkVector<float>(gotOutput, expectedOutput.data(), 5, 0.01)) {
            MNN_ERROR("TransposeTest test failed!\n");
            return false;
        }
        return true;
    }
};
MNNTestSuiteRegister(TransposeTest, "op/transpose");

class TransposeAfterPoolTest : public MNNTestCase {
public:
    virtual ~TransposeAfterPoolTest() = default;

    virtual bool run(int precision) override {
        const std::vector<std::vector<int>> shapes = {{1, 4, 4, 4}, {1, 4, 4, 8}, {1, 8, 8, 8}};
        for (const auto& shape : shapes) {
            const int count = shape[0] * shape[1] * shape[2] * shape[3];
            std::vector<float> inputData(count);
            for (int i = 0; i < count; ++i) {
                inputData[i] = static_cast<float>(i);
            }
            auto input = _Input(shape, NCHW, halide_type_of<float>());
            input->setName("input_tensor");
            auto inputPtr = input->writeMap<float>();
            memcpy(inputPtr, inputData.data(), inputData.size() * sizeof(float));
            input->unMap();

            std::unique_ptr<OpT> poolOp(new OpT);
            poolOp->type = OpType_Pooling;
            poolOp->main.type = OpParameter_Pool;
            poolOp->main.value = new PoolT;
            auto pool = poolOp->main.AsPool();
            pool->type = PoolType_AVEPOOL;
            pool->kernelX = pool->kernelY = 1;
            pool->strideX = pool->strideY = 1;
            pool->padX = pool->padY = 0;
            pool->padType = PoolPadType_CAFFE;
            pool->countType = AvgPoolCountType_DEFAULT;
            pool->ceilModel = false;

            auto pooled = Variable::create(Expr::create(poolOp.get(), {_Convert(input, NC4HW4)}));
            auto transposed = _Transpose(pooled, {0, 3, 1, 2});
            auto output = _Convert(transposed, NCHW);
            auto info = output->getInfo();
            auto actual = output->readMap<float>();
            const std::vector<int> expectedShape = {shape[0], shape[3], shape[1], shape[2]};
            if (info == nullptr || actual == nullptr || info->dim != expectedShape) {
                MNN_ERROR("TransposeAfterPool: invalid output shape\n");
                return false;
            }
            for (int n = 0; n < shape[0]; ++n) {
                for (int w = 0; w < shape[3]; ++w) {
                    for (int c = 0; c < shape[1]; ++c) {
                        for (int h = 0; h < shape[2]; ++h) {
                            const int sourceIndex = ((n * shape[1] + c) * shape[2] + h) * shape[3] + w;
                            const int outputIndex = ((n * shape[3] + w) * shape[1] + c) * shape[2] + h;
                            if (actual[outputIndex] != inputData[sourceIndex]) {
                                MNN_ERROR("TransposeAfterPool: shape %d %d %d %d at %d: %f != %f\n", shape[0],
                                          shape[1], shape[2], shape[3], outputIndex, actual[outputIndex],
                                          inputData[sourceIndex]);
                                return false;
                            }
                        }
                    }
                }
            }
        }
        return true;
    }
};

MNNTestSuiteRegister(TransposeAfterPoolTest, "op/transpose_after_pool");
