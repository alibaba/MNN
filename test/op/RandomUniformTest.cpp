//
//  RandomUniformTest.cpp
//  MNNTests
//
//  Created by MNN on 2021/10/12.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include "MNNTestSuite.h"
#include "TestUtils.h"
#include "MNN_generated.h"
using namespace MNN::Express;
class RandomUniformTest : public MNNTestCase {
public:
    virtual ~RandomUniformTest() = default;
    virtual bool run(int precision) {
        std::vector<int> shapeValue = {2, 4};
        auto input = _Const(shapeValue.data(), {2}, NHWC, halide_type_of<int>());
        auto random0 = _RandomUnifom(input, halide_type_of<float>(), -1.0f, 1.0f);
        auto random1 = _RandomUnifom(input, halide_type_of<float>(), 0.0f, 1.0f);
        auto size = random0->getInfo()->size;
        auto p0 = random0->readMap<float>();
        for (int i=0; i<size; ++i) {
            if (p0[i] < -1.0f || p0[i] > 1.0f) {
                FUNC_PRINT(1);
                return false;
            }
        }
        auto p1 = random1->readMap<float>();
        for (int i=0; i<size; ++i) {
            if (p1[i] < 0.0f || p1[i] > 1.0f) {
                FUNC_PRINT(1);
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(RandomUniformTest, "op/randomuniform");

class RandomSeedTest : public MNNTestCase {
public:
    virtual bool run(int precision) override {
        MNNTEST_CPU_ONLY();
        int length = 32;
        auto shape = _Const(&length, {1}, NHWC, halide_type_of<int>());
        bool passed = true;
        for (auto type : {MNN::OpType_RandomUniform, MNN::OpType_RandomNormal}) {
            auto sample = [&](int seed, int seed2) {
                std::unique_ptr<MNN::OpT> op(new MNN::OpT);
                op->type = type;
                op->main.type = MNN::OpParameter_RandomUniform;
                auto param = new MNN::RandomUniformT;
                param->seed = seed;
                param->seed2 = seed2;
                op->main.value = param;
                auto result = Variable::create(Expr::create(std::move(op), {shape}));
                auto data = result->readMap<float>();
                if (data == nullptr || result->getInfo()->size != 32) {
                    return std::vector<float>();
                }
                return std::vector<float>(data, data + 32);
            };
            auto a = sample(7, 11);
            auto b = sample(7, 11);
            auto c = sample(8, 11);
            auto d = sample(7, 12);
            if (a.empty() || b.empty() || c.empty() || d.empty() || a != b || a == c || a == d) {
                MNN_ERROR("Random seeds do not distinguish numerical sample sequences for op %d\n", (int)type);
                passed = false;
            }
        }
        return passed;
    }
};
MNNTestSuiteRegister(RandomSeedTest, "op/randomuniform/seed");
