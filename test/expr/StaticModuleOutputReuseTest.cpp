#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>

#include "MNNTestSuite.h"
#include "TestUtils.h"
#include "core/TensorUtils.hpp"

using namespace MNN;
using namespace MNN::Express;

static VARPS makeComplexGraph(VARP x) {
    // Input: NCHW float, shape {1, 4, 32, 32}
    // Graph intent:
    // - Introduce multiple ops (convert/conv/pool/concat/transpose) to increase
    //   intermediate allocations.
    // - Keep an early large tensor as an output (Aux) to make later output tensor
    //   more likely to be allocated with non-zero offset on Metal.

    auto x4 = _Convert(x, NC4HW4);

    auto c0 = _Conv(0.01f, 0.0f, x4, {4, 8}, {3, 3}, SAME, {1, 1}, {1, 1}, 1);
    c0      = _Relu(c0);

    auto maxP = _MaxPool(c0, {2, 2}, {2, 2}, VALID);
    auto aveP = _AvePool(c0, {2, 2}, {2, 2}, VALID);

    auto aux = _Concat({maxP, aveP}, 1);
    aux->setName("Aux");

    auto c1 = _Conv(0.02f, 0.01f, aux, {16, 4}, {1, 1}, SAME, {1, 1}, {1, 1}, 1);
    c1      = _Relu6(c1);

    auto y = _Convert(c1, NCHW);
    y      = _Transpose(y, {0, 2, 3, 1});
    y      = _Transpose(y, {0, 3, 1, 2});
    y      = y + _Scalar<float>(1.0f);
    y = _ReduceSum(y, {2}, true);
    y->setName("Output");

    auto s = _Shape(y);
    s->setName("Shape");

    return {aux, y, s};
}

static VARP makeInput(float base) {
    auto x   = _Input({1, 4, 32, 32}, NCHW, halide_type_of<float>());
    auto ptr = x->writeMap<float>();
    for (int i = 0; i < x->getInfo()->size; ++i) {
        ptr[i] = base + (float)i * 0.001f;
    }
    x->unMap();
    return x;
}

static bool isMetalRuntime() {
    auto rtInfo = Express::ExecutorScope::Current()->getRuntime();
    if (rtInfo.first.empty()) {
        return false;
    }
    return rtInfo.first.begin()->first == MNN_FORWARD_METAL;
}

class StaticModuleOutputReuseTest : public MNNTestCase {
public:
    bool run(int precision) override {
        auto executor = cloneCurrentExecutor();
        ExecutorScope scope(executor);

        std::vector<int8_t> buffer;
        {
            auto x = _Input({1, 4, 32, 32}, NCHW, halide_type_of<float>());
            x->setName("Input");
            auto outputs = makeComplexGraph(x);
            buffer       = Variable::save(outputs);
        }

        Module::Config config;
        config.shapeMutable = true;

        std::shared_ptr<Module> module(
            Module::load({"Input"}, {"Aux", "Output", "Shape"}, (const uint8_t*)buffer.data(), buffer.size(), &config),
            Module::destroy);
        if (nullptr == module) {
            return false;
        }
        {
            auto x   = _Input({1, 4, 320, 320}, NCHW, halide_type_of<float>());
            auto ptr = x->writeMap<float>();
            module->onForward({x});
        }

        auto input0   = makeInput(0.0f);
        auto outputs0 = module->onForward({input0});
        if (outputs0.size() != 3) {
            return false;
        }

        auto aux0Info   = outputs0[0]->getInfo();
        auto output0Info = outputs0[1]->getInfo();
        auto shape0Info = outputs0[2]->getInfo();
        if (nullptr == aux0Info || nullptr == output0Info || nullptr == shape0Info) {
            return false;
        }
        if (aux0Info->dim != std::vector<int>({1, 16, 16, 16})) {
            return false;
        }
        if (output0Info->dim != std::vector<int>({1, 4, 1, 16})) {
            return false;
        }
        if (shape0Info->dim != std::vector<int>({4})) {
            return false;
        }

        int expectedShape[4] = {1, 4, 1, 16};
        auto shapeResult0    = outputs0[2]->readMap<int>();
        if (!checkVector(shapeResult0, expectedShape, 4, 0)) {
            return false;
        }

        // Snapshot first inference results. We'll verify they remain unchanged after
        // the next inference (to catch output buffer reuse issues).
        std::vector<float> aux0Snapshot(aux0Info->size);
        std::vector<float> output0Snapshot(output0Info->size);
        std::vector<int> shape0Snapshot(4);
        {
            auto auxPtr = outputs0[0]->readMap<float>();
            auto outPtr = outputs0[1]->readMap<float>();
            for (int i = 0; i < aux0Info->size; ++i) {
                aux0Snapshot[i] = auxPtr[i];
            }
            for (int i = 0; i < output0Info->size; ++i) {
                output0Snapshot[i] = outPtr[i];
            }
            for (int i = 0; i < 4; ++i) {
                shape0Snapshot[i] = shapeResult0[i];
            }
        }

        auto aux0Tensor    = outputs0[0]->getTensor();
        auto output0Tensor = outputs0[1]->getTensor();
        auto shape0Tensor  = outputs0[2]->getTensor();
        if (nullptr == aux0Tensor || nullptr == output0Tensor || nullptr == shape0Tensor) {
            return false;
        }

        auto aux0DescribeOrigin    = TensorUtils::getDescribeOrigin(aux0Tensor);
        auto output0DescribeOrigin = TensorUtils::getDescribeOrigin(output0Tensor);
        auto shape0DescribeOrigin  = TensorUtils::getDescribeOrigin(shape0Tensor);
        if (nullptr == aux0DescribeOrigin || nullptr == output0DescribeOrigin || nullptr == shape0DescribeOrigin) {
            return false;
        }

        int aux0Offset    = aux0DescribeOrigin->offset;
        int output0Offset = output0DescribeOrigin->offset;
        int shape0Offset  = shape0DescribeOrigin->offset;

        if (isMetalRuntime() && output0Offset <= 0) {
            // Not a hard assert: offset depends on allocator strategy / platform.
            // But the model is designed to make output buffer more likely to be a
            // non-zero slice inside a shared MTLBuffer.
            MNN_PRINT("[StaticModuleOutputReuseTest] Metal output offset=%d (aux=%d, shape=%d)\n", output0Offset, aux0Offset,
                      shape0Offset);
        }

        auto input1   = makeInput(10.0f);
        auto outputs1 = module->onForward({input1});
        for (int i=0; i<10; ++i) {
            outputs1 = module->onForward({input1});
        }
        if (outputs1.size() != 3) {
            return false;
        }

        auto aux1Info    = outputs1[0]->getInfo();
        auto output1Info = outputs1[1]->getInfo();
        auto shape1Info  = outputs1[2]->getInfo();
        if (nullptr == aux1Info || nullptr == output1Info || nullptr == shape1Info) {
            return false;
        }
        if (aux1Info->dim != std::vector<int>({1, 16, 16, 16})) {
            return false;
        }
        if (output1Info->dim != std::vector<int>({1, 4, 1, 16})) {
            return false;
        }
        if (shape1Info->dim != std::vector<int>({4})) {
            return false;
        }

        auto shapeResult1 = outputs1[2]->readMap<int>();
        if (!checkVector(shapeResult1, expectedShape, 4, 0)) {
            return false;
        }


        // Ensure the previous forward's outputs are still valid, and their offsets
        // stay unchanged after the next forward.
        auto aux0InfoAfter    = outputs0[0]->getInfo();
        auto output0InfoAfter = outputs0[1]->getInfo();
        auto shape0InfoAfter  = outputs0[2]->getInfo();
        if (nullptr == aux0InfoAfter || nullptr == output0InfoAfter || nullptr == shape0InfoAfter) {
            return false;
        }
        if (aux0InfoAfter->dim != std::vector<int>({1, 16, 16, 16})) {
            return false;
        }
        if (output0InfoAfter->dim != std::vector<int>({1, 4, 1, 16})) {
            return false;
        }
        if (shape0InfoAfter->dim != std::vector<int>({4})) {
            return false;
        }

        // Ensure the previous inference results remain unchanged after the next forward.
        if (!checkVector(outputs0[0]->readMap<float>(), aux0Snapshot.data(), (int)aux0Snapshot.size(), 1e-4f)) {
            return false;
        }
        if (!checkVector(outputs0[1]->readMap<float>(), output0Snapshot.data(), (int)output0Snapshot.size(), 1e-4f)) {
            return false;
        }
        if (!checkVector(outputs0[2]->readMap<int>(), shape0Snapshot.data(), (int)shape0Snapshot.size(), 0)) {
            return false;
        }

        auto aux0DescribeAfterOrigin    = TensorUtils::getDescribeOrigin(outputs0[0]->getTensor());
        auto output0DescribeAfterOrigin = TensorUtils::getDescribeOrigin(outputs0[1]->getTensor());
        auto shape0DescribeAfterOrigin  = TensorUtils::getDescribeOrigin(outputs0[2]->getTensor());
        if (nullptr == aux0DescribeAfterOrigin || nullptr == output0DescribeAfterOrigin || nullptr == shape0DescribeAfterOrigin) {
            return false;
        }

        if (aux0Offset != aux0DescribeAfterOrigin->offset) {
            return false;
        }
        if (output0Offset != output0DescribeAfterOrigin->offset) {
            return false;
        }
        if (shape0Offset != shape0DescribeAfterOrigin->offset) {
            return false;
        }

        return true;
    }
};

MNNTestSuiteRegister(StaticModuleOutputReuseTest, "expr/StaticModuleOutputReuseTest");

class StaticModuleOutputStackTest : public MNNTestCase {
public:
    bool run(int precision) override {
        std::vector<int8_t> buffer;
        {
            auto x = _Input({1, 4}, NCHW, halide_type_of<float>());
            x->setName("Input");
            auto y = x * _Scalar<float>(2.0f);
            y->setName("Output");
            buffer = Variable::save({y});
        }
        std::shared_ptr<Module> module(
            Module::load({"Input"}, {"Output"}, (const uint8_t*)buffer.data(), buffer.size()), Module::destroy);
        if (nullptr == module) {
            return false;
        }
        const int step = 3;
        VARPS outputs;
        std::vector<float> expected;
        for (int i = 0; i < step; ++i) {
            auto x = _Input({1, 4}, NCHW, halide_type_of<float>());
            auto ptr = x->writeMap<float>();
            for (int j = 0; j < 4; ++j) {
                ptr[j] = (float)(i * 4 + j);
                expected.emplace_back(ptr[j] * 2.0f);
            }
            auto result = module->onForward({x});
            if (result.size() != 1) {
                return false;
            }
            outputs.emplace_back(result[0]);
        }
        // Stack in a normal CPU executor, so every output has to be copied from the tested backend.
        BackendConfig config;
        ExecutorScope scope(Executor::newExecutor(MNN_FORWARD_CPU, config, 1));
        auto stacked = _Stack(outputs);
        auto ptr = stacked->readMap<float>();
        return nullptr != ptr && checkVector(ptr, expected.data(), (int)expected.size(), 1e-3f);
    }
};

MNNTestSuiteRegister(StaticModuleOutputStackTest, "expr/StaticModuleOutputStackTest");

class StaticModuleOutputDropTest : public MNNTestCase {
public:
    bool testDrop(bool fix, bool resize) {
        std::vector<int8_t> buffer;
        {
            auto x = _Input({64, 64}, NCHW, halide_type_of<float>());
            x->setName("Input");
            auto w = _Input({1, 8}, NCHW, halide_type_of<float>());
            w->setName("Other");
            auto y = _Concat({_Transpose(x, {1, 0}), x}, 0);
            y->setName("Output");
            auto z = w * _Scalar<float>(2.0f);
            z->setName("OtherOutput");
            buffer = Variable::save({y, z});
        }
        std::shared_ptr<Module> module(
            Module::load({"Input", "Other"}, {"Output", "OtherOutput"}, (const uint8_t*)buffer.data(), buffer.size()),
            Module::destroy);
        if (nullptr == module) {
            return false;
        }
        if (fix) {
            module->traceOrOptimize(Interpreter::Session_Resize_Check);
        }
        VARP last;
        std::vector<std::vector<int>> reuse;
        for (int i = 0; i < 24; ++i) {
            if (fix && i == 3) {
                // Sets up the module again, and later resizes leave the fixed parts as they are.
                module->traceOrOptimize(Interpreter::Session_Resize_Fix);
            }
            auto x = _Input({64, 64}, NCHW, halide_type_of<float>());
            auto ptr = x->writeMap<float>();
            for (int j = 0; j < 64 * 64; ++j) {
                ptr[j] = (float)((i + j) % 1000);
            }
            if (!fix && i >= 5 && i < 10) {
                // An input from another backend, the module is set up again without a resize.
                x = _Add(x, _Scalar<float>(0.0f));
            }
            int size = resize && i / 2 % 2 ? 16 : 8;
            auto w = _Input({1, size}, NCHW, halide_type_of<float>());
            auto other = w->writeMap<float>();
            for (int j = 0; j < size; ++j) {
                other[j] = (float)(i + j);
            }
            if (resize && i % 2 == 0) {
                last = nullptr;
            }
            auto result = module->onForward({x, w});
            if (result.size() != 2) {
                return false;
            }
            // Drops the output before, but not until this one was computed.
            last = result[0];
            // Overwrite what was released with it.
            for (int j = 1; j <= 64; ++j) {
                reuse.emplace_back(j * 4, 0x7fffffff);
            }
            auto out = last->readMap<float>();
            if (nullptr == out) {
                return false;
            }
            for (int u = 0; u < 64; ++u) {
                for (int v = 0; v < 64; ++v) {
                    if (out[u * 64 + v] != (float)((i + v * 64 + u) % 1000) ||
                        out[(u + 64) * 64 + v] != (float)((i + u * 64 + v) % 1000)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
    bool run(int precision) override {
        return testDrop(false, false) && testDrop(false, true) && testDrop(true, false) && testDrop(true, true);
    }
};

MNNTestSuiteRegister(StaticModuleOutputDropTest, "expr/StaticModuleOutputDropTest");

class StaticModuleOutputViewTest : public MNNTestCase {
public:
    bool run(int precision) override {
        std::vector<int8_t> buffer;
        {
            auto x = _Input({4, 16}, NCHW, halide_type_of<float>());
            x->setName("Input");
            auto y = x * _Scalar<float>(2.0f);
            y->setName("Output");
            // The reshape can use the memory of the output above.
            auto z = _Reshape(y, {16, 4}) + _Scalar<float>(1.0f);
            z->setName("Reshaped");
            buffer = Variable::save({y, z});
        }
        for (bool release : {false, true}) {
            std::shared_ptr<Module> module(
                Module::load({"Input"}, {"Output", "Reshaped"}, (const uint8_t*)buffer.data(), buffer.size()),
                Module::destroy);
            if (nullptr == module) {
                return false;
            }
            VARPS outputs;
            std::vector<float> expected;
            for (int i = 0; i < 3; ++i) {
                auto x = _Input({4, 16}, NCHW, halide_type_of<float>());
                auto ptr = x->writeMap<float>();
                for (int j = 0; j < 64; ++j) {
                    ptr[j] = (float)(i * 64 + j);
                    expected.emplace_back(ptr[j] * 2.0f);
                }
                auto result = module->onForward({x});
                if (result.size() != 2) {
                    return false;
                }
                outputs.emplace_back(result[0]);
            }
            if (release) {
                module.reset();
            }
            BackendConfig config;
            ExecutorScope scope(Executor::newExecutor(MNN_FORWARD_CPU, config, 1));
            auto stacked = _Stack(outputs);
            auto ptr = stacked->readMap<float>();
            if (nullptr == ptr || !checkVector(ptr, expected.data(), (int)expected.size(), 1e-3f)) {
                return false;
            }
        }
        return true;
    }
};

MNNTestSuiteRegister(StaticModuleOutputViewTest, "expr/StaticModuleOutputViewTest");
