//
//  InnerProductTest.cpp
//  MNNTests
//
//  Created by MNN on 2020/07/16.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/Interpreter.hpp>
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <string>
#include <vector>
#include "MNNTestSuite.h"
#include "MNN_generated.h"
#include "TestUtils.h"
using namespace MNN::Express;
class InnerProductTest : public MNNTestCase {
public:
    virtual ~InnerProductTest() = default;
    virtual bool run(int precision) {
        int batch         = 1;
        int outputChannel = 2;
        auto input        = _Input({batch, 4 * 2 * 3}, NCHW, halide_type_of<float>());

        std::vector<float> inputData = {// inputChannel 0
                                        1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                                        // inputChannel 1
                                        1.1, 2.1, 3.1, 4.1, 5.1, 6.1,
                                        // inputChannel 2
                                        1.2, 2.2, 3.2, 4.2, 5.2, 6.2,
                                        // inputChannel 3
                                        1.3, 2.3, 3.3, 4.3, 5.3, 6.3};

        std::vector<float> weightData = {/* outputChannel 0*/
                                         // inputChannel 0
                                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                         // inputChannel 1
                                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                         // inputChannel 2
                                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                         // inputChannel 3
                                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0,

                                         /* outputChannel 1*/
                                         // inputChannel 0
                                         4.3, 1.3, 6.3, 0.0, -2.3, 3.3,
                                         // inputChannel 1
                                         -4.0, 5.0, 6.0, 1.0, 2.0, 3.0,
                                         // inputChannel 2
                                         4.1, 5.1, 6.1, 1.1, 2.1, 3.1,
                                         // inputChannel 3
                                         4.2, 5.2, -6.2, 1.2, 2.2, 0.2};
        std::vector<float> biasData = {1.0, 0.0};
        std::vector<float> outputData = {88.6, 176.86};

        INTS outputShape = {batch, outputChannel};
        ::memcpy(input->writeMap<float>(), inputData.data(), inputData.size() * sizeof(float));
        auto output = _InnerProduct(std::move(weightData), std::move(biasData), input, outputShape);
        auto outPtr = output->readMap<float>();

        if (!checkVectorByRelativeError<float>(outPtr, outputData.data(), outputData.size(), 0.005)) {
            MNN_ERROR("InnerProductTest test failed!\n");
            return false;
        }
        return true;
    }
};
MNNTestSuiteRegister(InnerProductTest, "op/InnerProduct");

// Starts at batch 3, then resizes the Session to batch 1, which reuses the cached bias.
class InnerProductBatchBiasTest : public MNNTestCase {
public:
    virtual ~InnerProductBatchBiasTest() = default;
    virtual bool run(int precision) {
        const int inputCount = 2, outputCount = 2;
        auto input = _Input({3, inputCount}, NCHW, halide_type_of<float>());
        auto output = _InnerProduct({1.0f, 0.0f, 0.0f, 1.0f}, {10.0f, 20.0f}, input, {3, outputCount});
        std::unique_ptr<MNN::NetT> net(new MNN::NetT);
        Variable::save({output}, net.get());
        flatbuffers::FlatBufferBuilder builder(1024);
        builder.Finish(MNN::Net::Pack(builder, net.get()));
        std::shared_ptr<MNN::Interpreter> interp(
            MNN::Interpreter::createFromBuffer(builder.GetBufferPointer(), builder.GetSize()));
        if (interp == nullptr) {
            return false;
        }
        MNN::BackendConfig backendConfig;
        backendConfig.precision = (MNN::BackendConfig::PrecisionMode)precision;
        MNN::ScheduleConfig config;
        config.type = (MNNForwardType)MNNTestSuite::get()->pStaus.forwardType;
        config.backendConfig = &backendConfig;
        if (config.type == MNN_FORWARD_OPENCL) {
            config.mode = (MNNGpuMode)MNNTestSuite::get()->pStaus.thread;
        }
        auto session = interp->createSession(config);
        if (session == nullptr) {
            return false;
        }
        std::vector<float> inputData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        std::vector<float> expect = {11.0f, 22.0f, 13.0f, 24.0f, 15.0f, 26.0f};
        for (int batch : {3, 1}) {
            auto tensor = interp->getSessionInput(session, nullptr);
            interp->resizeTensor(tensor, {batch, inputCount});
            interp->resizeSession(session);
            std::shared_ptr<MNN::Tensor> given(
                MNN::Tensor::create<float>({batch, inputCount}, inputData.data(), MNN::Tensor::CAFFE));
            if (!tensor->copyFromHostTensor(given.get()) || interp->runSession(session) != MNN::NO_ERROR) {
                return false;
            }
            std::shared_ptr<MNN::Tensor> got(
                MNN::Tensor::create<float>({batch, outputCount}, nullptr, MNN::Tensor::CAFFE));
            if (!interp->getSessionOutput(session, nullptr)->copyToHostTensor(got.get())) {
                return false;
            }
            if (!checkVectorByRelativeError<float>(got->host<float>(), expect.data(), batch * outputCount, 0.005)) {
                MNN_ERROR("InnerProductBatchBiasTest failed at batch %d\n", batch);
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(InnerProductBatchBiasTest, "op/InnerProductBatchBias");
