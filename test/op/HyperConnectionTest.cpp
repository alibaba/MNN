//
//  HyperConnectionTest.cpp
//  MNNTests
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/Interpreter.hpp>
#include <cmath>
#include <cstring>
#include "MNNTestSuite.h"
#include "TestUtils.h"
#include "MNN_generated.h"

using namespace MNN;
using namespace MNN::Express;

class HyperConnectionTest : public MNNTestCase {
    static std::unique_ptr<OpT> makeOp(int phase, int streams, int hidden, int rank, bool hasInject, float epsilon,
                                     Dimensionformat format = NCHW) {
        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_HyperConnection;
        op->main.type = OpParameter_Extra;
        op->main.value = new ExtraT;
        op->main.AsExtra()->type = "HyperConnection";
        op->defaultDimentionFormat = format == NHWC ? MNN_DATA_FORMAT_NHWC : MNN_DATA_FORMAT_NCHW;
        const char* keys[] = {"phase", "streams", "hidden_size", "rank", "has_inject", "epsilon"};
        const int values[] = {phase, streams, hidden, rank, hasInject ? 1 : 0, 0};
        for (int i = 0; i < 6; ++i) {
            std::unique_ptr<AttributeT> attr(new AttributeT);
            attr->key = keys[i];
            attr->i = values[i];
            if (i == 5) {
                attr->f = epsilon;
            }
            op->main.AsExtra()->attr.emplace_back(std::move(attr));
        }
        return op;
    }

    static VARP input(const std::vector<int>& shape, const std::vector<float>& values, Dimensionformat format) {
        auto variable = _Input(shape, format, halide_type_of<float>());
        std::memcpy(variable->writeMap<float>(), values.data(), values.size() * sizeof(float));
        variable->unMap();
        return variable;
    }

    static bool check(VARP output, const std::vector<int>& shape, const std::vector<float>& expected,
                      Dimensionformat format, int phase) {
        auto info = output->getInfo();
        const auto precision = MNNTestSuite::get()->pStaus.precision;
        if (!info || info->dim != shape || info->order != format || info->type != halide_type_of<float>()) {
            MNN_ERROR("HyperConnection phase %d has unexpected output metadata\n", phase);
            return false;
        }
        auto result = output->readMap<float>();
        // The decomposed combine rounds the product and sum separately and can receive already rounded gates.
        const bool lowPrecisionCombine = phase == 3 && precision != BackendConfig::Precision_High;
        const bool matched = lowPrecisionCombine
                                 ? checkVectorByRelativeError(result, expected.data(), expected.size(), 0.0025f)
                                 : checkVector(result, expected.data(), expected.size(), 0.005f);
        if (!matched) {
            MNN_ERROR("HyperConnection phase %d failed\n", phase);
            return false;
        }
        return true;
    }

    static bool runCase(int batch, int seq, int streams, int hidden, int rank, bool hasInject,
                        Dimensionformat format) {
        const int rows = batch * seq;
        const int width = streams * hidden;
        const float epsilon = 1.0e-5f;
        std::vector<float> residual(rows * width), logits(rows * width), gamma(width), block(rows * hidden);
        std::vector<float> down(rows * (rank + (hasInject ? streams : 0))), injection(rows * streams);
        for (int i = 0; i < residual.size(); ++i) {
            residual[i] = ((i % 17) - 8) * 0.13f * (1 + (i / hidden) % streams);
            logits[i] = ((i % 13) - 6) * 0.37f;
        }
        for (int i = 0; i < gamma.size(); ++i) {
            gamma[i] = 0.73f + (i % 9) * 0.04f;
        }
        for (int i = 0; i < block.size(); ++i) {
            block[i] = ((i % 11) - 5) * 0.21f;
        }
        for (int i = 0; i < down.size(); ++i) {
            down[i] = ((i % 19) - 9) * 0.29f;
        }
        for (int i = 0; i < injection.size(); ++i) {
            injection[i] = 0.2f + (i % 7) * 0.17f;
        }
        for (int i = 0; i < hidden; ++i) {
            residual[i] = 0.0f;
        }
        auto x = input({batch, seq, width}, residual, format);
        auto g = input({width}, gamma, format);
        auto l = input({batch, seq, width}, logits, format);
        auto d = input({batch, seq, rank + (hasInject ? streams : 0)}, down, format);
        auto b = input({batch, seq, hidden}, block, format);
        auto j = input({batch, seq, streams}, injection, format);

        std::vector<float> normed(residual.size());
        for (int row = 0; row < rows; ++row) {
            for (int stream = 0; stream < streams; ++stream) {
                double sum = 0.0;
                const int base = row * width + stream * hidden;
                for (int h = 0; h < hidden; ++h) {
                    const double value = residual[base + h];
                    sum += value * value;
                }
                const double inverse = 1.0 / std::sqrt(sum / hidden + epsilon);
                for (int h = 0; h < hidden; ++h) {
                    normed[base + h] = residual[base + h] * inverse * gamma[stream * hidden + h];
                }
            }
        }
        auto normalize = Variable::create(
            Expr::create(makeOp(0, streams, hidden, rank, hasInject, epsilon, format), {x, g}, 1));
        if (!check(normalize, {batch, seq, width}, normed, format, 0)) {
            return false;
        }

        std::vector<float> act(rows * rank), preparedInjection(rows * streams);
        const int downWidth = rank + (hasInject ? streams : 0);
        for (int row = 0; row < rows; ++row) {
            for (int r = 0; r < rank; ++r) {
                const double value = double(down[row * downWidth + r]) / streams;
                act[row * rank + r] = value / (1.0 + std::exp(-value));
            }
            if (hasInject) {
                for (int stream = 0; stream < streams; ++stream) {
                    const double value = double(down[row * downWidth + rank + stream]) / streams;
                    preparedInjection[row * streams + stream] = 2.0 / (1.0 + std::exp(-value));
                }
            }
        }
        auto prepare = Expr::create(makeOp(1, streams, hidden, rank, hasInject, epsilon, format), {d},
                                    1 + (hasInject ? 1 : 0));
        if (!check(Variable::create(prepare, 0), {batch, seq, rank}, act, format, 1) ||
            (hasInject && !check(Variable::create(prepare, 1), {batch, seq, streams}, preparedInjection, format, 1))) {
            return false;
        }

        auto normalizedInput = input({batch, seq, width}, normed, format);
        std::vector<float> mixed(rows * hidden);
        for (int row = 0; row < rows; ++row) {
            for (int h = 0; h < hidden; ++h) {
                double sum = 0.0;
                for (int stream = 0; stream < streams; ++stream) {
                    const int index = row * width + stream * hidden + h;
                    sum += normed[index] / (1.0 + std::exp(-double(logits[index])));
                }
                mixed[row * hidden + h] = sum / streams;
            }
        }
        auto mix = Variable::create(
            Expr::create(makeOp(2, streams, hidden, rank, hasInject, epsilon, format), {normalizedInput, l}, 1));
        if (!check(mix, {batch, seq, hidden}, mixed, format, 2)) {
            return false;
        }

        std::vector<float> combined(residual.size());
        for (int row = 0; row < rows; ++row) {
            for (int stream = 0; stream < streams; ++stream) {
                for (int h = 0; h < hidden; ++h) {
                    const int index = row * width + stream * hidden + h;
                    combined[index] = residual[index] +
                                      double(block[row * hidden + h]) * injection[row * streams + stream];
                }
            }
        }
        auto combine = Variable::create(
            Expr::create(makeOp(3, streams, hidden, rank, true, epsilon, format), {x, b, j}, 1));
        if (!check(combine, {batch, seq, width}, combined, format, 3)) {
            return false;
        }
        if (hasInject) {
            auto chainMix = Variable::create(
                Expr::create(makeOp(2, streams, hidden, rank, true, epsilon, format), {normalize, l}, 1));
            auto chainInjection = Variable::create(prepare, 1);
            auto chain = Variable::create(Expr::create(makeOp(3, streams, hidden, rank, true, epsilon, format),
                                                     {x, chainMix, chainInjection}, 1));
            for (int row = 0; row < rows; ++row) {
                for (int stream = 0; stream < streams; ++stream) {
                    for (int h = 0; h < hidden; ++h) {
                        const int index = row * width + stream * hidden + h;
                        combined[index] = residual[index] +
                                          double(mixed[row * hidden + h]) * preparedInjection[row * streams + stream];
                    }
                }
            }
            return check(chain, {batch, seq, width}, combined, format, 3);
        }
        return true;
    }

    static bool runStaticPrepare() {
        const std::vector<int> inputShape = {2, 1, 5};
        const std::vector<int> actShape = {2, 1, 3};
        const std::vector<int> gateShape = {2, 1, 2};
        auto down = input(inputShape, std::vector<float>(10, 0.0f), NCHW);
        down->setName("down");
        auto op = Expr::create(makeOp(1, 2, 7, 3, true, 1.0e-5f), {down}, 2);
        auto activation = Variable::create(op, 0);
        auto gate = Variable::create(op, 1);
        activation->setName("activation");
        gate->setName("gate");

        NetT net;
        Variable::save({activation, gate}, &net);
        net.usage = Usage_INFERENCE_STATIC;
        const std::vector<std::vector<int>> shapes = {inputShape, actShape, gateShape};
        for (int i = 0; i < net.tensorName.size(); ++i) {
            std::unique_ptr<TensorDescribeT> description(new TensorDescribeT);
            description->index = i;
            description->blob.reset(new BlobT);
            description->blob->dims = shapes[i];
            description->blob->dataType = DataType_DT_FLOAT;
            description->blob->dataFormat = MNN_DATA_FORMAT_NCHW;
            net.extraTensorDescribe.emplace_back(std::move(description));
        }

        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Net::Pack(builder, &net));
        std::unique_ptr<Interpreter, decltype(&Interpreter::destroy)> interpreter(
            Interpreter::createFromBuffer(builder.GetBufferPointer(), builder.GetSize()), Interpreter::destroy);
        if (!interpreter) {
            return false;
        }
        const auto& status = MNNTestSuite::get()->pStaus;
        BackendConfig backendConfig;
        backendConfig.precision = static_cast<BackendConfig::PrecisionMode>(status.precision);
        ScheduleConfig config;
        config.type = static_cast<MNNForwardType>(status.forwardType);
        config.numThread = status.thread > 0 ? status.thread : 1;
        config.backendConfig = &backendConfig;
        auto session = interpreter->createSession(config);
        if (!session) {
            return false;
        }
        auto downTensor = interpreter->getSessionInput(session, "down");
        auto actTensor = interpreter->getSessionOutput(session, "activation");
        auto gateTensor = interpreter->getSessionOutput(session, "gate");
        if (!downTensor || !actTensor || !gateTensor) {
            return false;
        }
        Tensor hostDown(downTensor, Tensor::CAFFE);
        std::fill_n(hostDown.host<float>(), hostDown.elementSize(), 0.0f);
        if (!downTensor->copyFromHostTensor(&hostDown) || interpreter->runSession(session) != NO_ERROR) {
            return false;
        }
        int32_t primary;
        if (!interpreter->getSessionInfo(session, Interpreter::BACKENDS, &primary)) {
            return false;
        }
        const bool cudaNative = config.type == MNN_FORWARD_CUDA &&
                                backendConfig.precision != BackendConfig::Precision_Low_BF16;
        const bool requireNative = config.type == MNN_FORWARD_CPU || config.type == MNN_FORWARD_METAL || cudaNative ||
                                   config.type == MNN_FORWARD_OPENCL || config.type == MNN_FORWARD_VULKAN;
        if (requireNative) {
            const auto backend = interpreter->getBackend(session, actTensor);
            if (!backend || backend->type() != primary ||
                (primary != config.type && (config.type != MNN_FORWARD_CPU || primary != MNN_FORWARD_CPU_EXTENSION))) {
                MNN_ERROR("HyperConnection prepare did not execute on the primary backend\n");
                return false;
            }
        }
        std::unique_ptr<Tensor> actHost(Tensor::createHostTensorFromDevice(actTensor, true));
        std::unique_ptr<Tensor> gateHost(Tensor::createHostTensorFromDevice(gateTensor, true));
        const std::vector<float> expectedAct(6, 0.0f), expectedGate(4, 1.0f);
        return actHost && gateHost && actHost->shape() == actShape && gateHost->shape() == gateShape &&
               checkVector(actHost->host<float>(), expectedAct.data(), expectedAct.size(), 0.005f) &&
               checkVector(gateHost->host<float>(), expectedGate.data(), expectedGate.size(), 0.005f);
    }

    static bool runLowPrecisionRange() {
        const std::vector<int> shape = {1, 1, 10};
        const std::vector<float> values = {512, -512, 256, -256, 1024, 0, 256, -512, 1024, -512};
        const std::vector<float> scales = {1, 2, 0.5f, 1, 2, 1, 0.5f, 2, 1, 2};
        auto x = input(shape, values, NCHW);
        auto gamma = input({10}, scales, NCHW);
        constexpr float epsilon = 1.0e-5f;
        std::vector<float> expected(values.size());
        for (int base : {0, 5}) {
            float squares = 0.0f;
            for (int i = base; i < base + 5; ++i) {
                squares += values[i] * values[i];
            }
            for (int i = base; i < base + 5; ++i) {
                expected[i] = values[i] * scales[i] / std::sqrt(squares / 5 + epsilon);
            }
        }
        auto output = Variable::create(Expr::create(makeOp(0, 2, 5, 1, false, epsilon), {x, gamma}, 1));
        if (!check(output, shape, expected, NCHW, 0)) {
            return false;
        }
        auto residual = input(shape, std::vector<float>(10, -40000.0f), NCHW);
        auto block = input({1, 1, 5}, std::vector<float>(5, 40000.0f), NHWC);
        auto gate = input({1, 1, 2}, {2.0f, 2.0f}, NHWC);
        auto combine = Variable::create(
            Expr::create(makeOp(3, 2, 5, 1, true, epsilon), {residual, block, gate}, 1));
        return check(combine, shape, std::vector<float>(10, 40000.0f), NCHW, 3);
    }

public:
    bool run(int precision) override {
        static_assert(OpType_HyperConnection == 401, "HyperConnection operator ID changed");
        return runStaticPrepare() && runLowPrecisionRange() &&
               runCase(1, 1, 1, 4, 3, false, NCHW) && runCase(1, 1, 4, 8, 5, true, NCHW) &&
               runCase(2, 3, 3, 2561, 65, true, NHWC) &&
               runCase(1, 17, 2, 1024, 65, true, NCHW);
    }
};
MNNTestSuiteRegister(HyperConnectionTest, "op/hyper_connection");
#endif
