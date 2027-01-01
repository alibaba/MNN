//
//  ResizeTest.cpp
//  MNNTests
//
//  Created by MNN on 2019/01/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include "MNNTestSuite.h"
#include "MNN_generated.h"
#include "TestUtils.h"
#include <algorithm>
using namespace MNN::Express;
class ResizeTest : public MNNTestCase {
public:
    virtual ~ResizeTest() = default;
    virtual bool run(int precision) {
        auto input = _Input({1, 2, 2, 1}, NHWC);
        input->setName("input_tensor");
        // set input data
        const float inpudata[] = {-1.0, -2.0, 3.0, 4.0};
        auto inputPtr          = input->writeMap<float>();
        memcpy(inputPtr, inpudata, 4 * sizeof(float));
        input->unMap();
        input                                   = _Convert(input, NC4HW4);
        auto output                             = _Resize(input, 2.0, 2.0);
        output                                  = _Convert(output, NHWC);
        const std::vector<float> expectedOutput = {-1.0, -1.5, -2.0, -2.0, 1.0, 1.0, 1.0, 1.0,
                                                   3.0,  3.5,  4.0,  4.0,  3.0, 3.5, 4.0, 4.0};
        auto gotOutput                          = output->readMap<float>();
        if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.01)) {
            MNN_ERROR("ResizeTest test failed!\n");
            return false;
        }
        const std::vector<int> expectedDim = {1, 4, 4, 1};
        auto gotDim                        = output->getInfo()->dim;
        if (!checkVector<int>(gotDim.data(), expectedDim.data(), 4, 0)) {
            MNN_ERROR("ResizeTest test failed!\n");
            return false;
        }
        return true;
    }
};
class Interp2DTest : public MNNTestCase {
public:
    virtual ~Interp2DTest() = default;
    virtual bool run(int precision) {
        auto input = _Input({2, 2}, NCHW);
        input->setName("input_tensor");
        // set input data
        const float inpudata[] = {-1.0, -2.0, 3.0, 4.0};
        auto inputPtr          = input->writeMap<float>();
        memcpy(inputPtr, inpudata, 4 * sizeof(float));
        input->unMap();
        input                                   = _Convert(input, NC4HW4);
        
        float hScale = 2.0;
        float wScale = 2.0;
        float scales[] = {hScale, wScale};
        auto scaleVar = _Const((void*)scales, {2}, NCHW);
        int outW = int(wScale * 2);
        int outH = int(hScale * 2);
        
        //Interp Type:1
        {
            auto output                             = _Interp({input, scaleVar}, wScale, hScale, outW, outH, 1, false);
            output                                  = _Convert(output, NHWC);
            const std::vector<float> expectedOutput = {-1.0, -1.0, -2.0, -2.0, -1.0, -1.0, -2.0, -2.0,
                3.0,  3.0,  4.0,  4.0,  3.0, 3.0, 4.0, 4.0};
            auto gotOutput                          = output->readMap<float>();
            
            if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.01)) {
                MNN_ERROR("Interp2D Type:1 test failed!\n");
                return false;
            }
            
            const std::vector<int> expectedDim = {4, 4};
            auto gotDim                        = output->getInfo()->dim;
            if (!checkVector<int>(gotDim.data(), expectedDim.data(), 2, 0)) {
                MNN_ERROR("Interp2D Type:1 test failed!\n");
                return false;
            }
        }
        return true;
    }
};

class InterpTest : public MNNTestCase {
public:
    virtual ~InterpTest() = default;
    virtual bool run(int precision) {
        auto input = _Input({1, 2, 2, 1}, NHWC);
        input->setName("input_tensor");
        // set input data
        const float inpudata[] = {-1.0, -2.0, 3.0, 4.0};
        auto inputPtr          = input->writeMap<float>();
        memcpy(inputPtr, inpudata, 4 * sizeof(float));
        input->unMap();
        input                                   = _Convert(input, NC4HW4);

        float hScale = 2.0;
        float wScale = 2.0;
        float scales[] = {1.0, 1.0, hScale, wScale};
        auto scaleVar = _Const((void*)scales, {4}, NCHW);
        int outW = int(wScale * 2);
        int outH = int(hScale * 2);

        //Interp Type:1
        {
            auto output                             = _Interp({input, scaleVar}, wScale, hScale, outW, outH, 1, false);
            output                                  = _Convert(output, NHWC);
            const std::vector<float> expectedOutput = {-1.0, -1.0, -2.0, -2.0, -1.0, -1.0, -2.0, -2.0,
                                                        3.0,  3.0,  4.0,  4.0,  3.0, 3.0, 4.0, 4.0};
            auto gotOutput                          = output->readMap<float>();

            if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.01)) {
                MNN_ERROR("InterpType:1 test failed!\n");
                return false;
            }

            const std::vector<int> expectedDim = {1, 4, 4, 1};
            auto gotDim                        = output->getInfo()->dim;
            if (!checkVector<int>(gotDim.data(), expectedDim.data(), 4, 0)) {
                MNN_ERROR("InterpType:1 test failed!\n");
                return false;
            }
        }

        //Interp Type:2
        {
            auto output                             = _Interp({input, scaleVar}, wScale, hScale, outW, outH, 2, false);
            output                                  = _Convert(output, NHWC);
            const std::vector<float> expectedOutput = { -1.0000, -1.2500, -1.7500, -2.0000,  0.0000, -0.1250, -0.3750, -0.5000,
                                                        2.0000,  2.1250,  2.3750,  2.5000,  3.0000,  3.2500,  3.7500,  4.0000};
            auto gotOutput                          = output->readMap<float>();
            if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.01)) {
                MNN_ERROR("InterpType:2 test failed!\n");
                return false;
            }

            const std::vector<int> expectedDim = {1, 4, 4, 1};
            auto gotDim                        = output->getInfo()->dim;
            if (!checkVector<int>(gotDim.data(), expectedDim.data(), 4, 0)) {
                MNN_ERROR("InterpType:2 test failed!\n");
                return false;
            }
        }

        //Interp Type:3
        {
            auto output                             = _Interp({input, scaleVar}, wScale, hScale, outW, outH, 3, false);
            output                                  = _Convert(output, NHWC);
            const std::vector<float> expectedOutput = {-1.294159, -1.696228, -2.358460, -2.760528, -0.036072, -0.217651,
                                                       -0.516724, -0.698303, 2.036072,  2.217651,  2.516724,  2.698303,
                                                       3.294159,  3.696228,  4.358460,  4.760528};
            auto gotOutput                          = output->readMap<float>();
            if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.01)) {
                MNN_ERROR("InterpType:3 test failed!\n");
                return false;
            }

            const std::vector<int> expectedDim = {1, 4, 4, 1};
            auto gotDim                        = output->getInfo()->dim;
            if (!checkVector<int>(gotDim.data(), expectedDim.data(), 4, 0)) {
                MNN_ERROR("InterpType:3 test failed!\n");
                return false;
            }
        }
        return true;
    }
};

class Interp3DLinearTest : public MNNTestCase {
public:
    virtual ~Interp3DLinearTest() = default;
    virtual bool run(int precision) {
        // Upsample, downsample and keep size in turn on each axis
        return check({2, 5, 3, 4, 5}, {7, 2, 5}) && check({1, 3, 5, 2, 3}, {2, 2, 8}) && check({1, 4, 1, 3, 6}, {3, 7, 1});
    }

private:
    bool check(const std::vector<int>& inDim, const std::vector<int>& outSize) {
        const int plane = inDim[2] * inDim[3] * inDim[4];
        const int count = inDim[0] * inDim[1];
        std::vector<float> src(count * plane);
        for (int i = 0; i < (int)src.size(); ++i) {
            src[i] = (float)((i * 37) % 101) / 25.0f - 2.0f;
        }
        std::vector<float> expected;
        for (int n = 0; n < count; ++n) {
            for (int i = 0; i < outSize[0] * outSize[1] * outSize[2]; ++i) {
                const int dst[3] = {i / (outSize[1] * outSize[2]), i / outSize[2] % outSize[1], i % outSize[2]};
                int low[3], high[3];
                float weight[3];
                for (int a = 0; a < 3; ++a) {
                    const int size = inDim[2 + a];
                    float pos = (dst[a] + 0.5f) * size / outSize[a] - 0.5f;
                    pos = std::min(std::max(pos, 0.0f), (float)(size - 1));
                    low[a] = (int)pos;
                    high[a] = std::min(low[a] + 1, size - 1);
                    weight[a] = pos - low[a];
                }
                float sum = 0.0f;
                for (int corner = 0; corner < 8; ++corner) {
                    float w = 1.0f;
                    int index = 0;
                    for (int a = 0; a < 3; ++a) {
                        const bool useHigh = (corner >> a) & 1;
                        w *= useHigh ? weight[a] : 1.0f - weight[a];
                        index = index * inDim[2 + a] + (useHigh ? high[a] : low[a]);
                    }
                    sum += w * src[n * plane + index];
                }
                expected.emplace_back(sum);
            }
        }
        std::unique_ptr<MNN::OpT> op(new MNN::OpT);
        op->type = MNN::OpType_Interp;
        op->main.type = MNN::OpParameter_Interp;
        auto param = new MNN::InterpT;
        param->resizeType = 2;
        param->ctm = MNN::CoordinateTransformationMode_HalfPixels;
        op->main.value = param;
        const int sizes[] = {inDim[0], inDim[1], outSize[0], outSize[1], outSize[2]};
        auto x = _Input(inDim, NCHW);
        memcpy(x->writeMap<float>(), src.data(), src.size() * sizeof(float));
        x->unMap();
        auto y = Variable::create(Expr::create(op.get(), {x, _Const(sizes, {5}, NCHW, halide_type_of<int>())}));
        auto info = y->getInfo();
        auto got = y->readMap<float>();
        if (nullptr == info || nullptr == got || info->size != (int)expected.size() ||
            !checkVector<float>(got, expected.data(), (int)expected.size(), 0.01)) {
            MNN_ERROR("Interp3DLinear test failed!\n");
            return false;
        }
        return true;
    }
};

class InterpInt8Test : public MNNTestCase {
public:
    virtual ~InterpInt8Test() = default;
    virtual bool run(int precision) {
        auto input = _Input({1, 2, 2, 1}, NHWC);
        input->setName("input_tensor");
        input->writeScaleMap(0.032, 1.f);
        // set input data
        const float inpudata[] = {-1.0, -2.0, 3.0, 4.0};
        auto inputPtr          = input->writeMap<float>();
        memcpy(inputPtr, inpudata, 4 * sizeof(float));
        input->unMap();
        input                                   = _Convert(input, NC4HW4);

        float hScale = 2.0;
        float wScale = 2.0;
        float scales[] = {1.0, 1.0, hScale, wScale};
        auto scaleVar = _Const((void*)scales, {4}, NCHW);
        int outW = int(wScale * 2);
        int outH = int(hScale * 2);

        //Interp Type:1
        {
            printf("InterpInt8 test: Type=1\n");
            auto output                             = _Interp({input, scaleVar}, wScale, hScale, outW, outH, 1, false);
            output                                  = _Convert(output, NHWC);
            output->writeScaleMap(0.031372549, 0.f);
            const std::vector<float> expectedOutput = {-1.0, -1.0, -2.0, -2.0, -1.0, -1.0, -2.0, -2.0,
                                                        3.0,  3.0,  4.0,  4.0,  3.0, 3.0, 4.0, 4.0};
            auto gotOutput                          = output->readMap<float>();

            if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.05)) {
                MNN_ERROR("InterpInt8 ResizeType=1 :test failed!\n");
                return false;
            }

            const std::vector<int> expectedDim = {1, 4, 4, 1};
            auto gotDim                        = output->getInfo()->dim;
            if (!checkVector<int>(gotDim.data(), expectedDim.data(), 4, 0)) {
                MNN_ERROR("InterpInt8 ResizeType=1: test failed!\n");
                return false;
            }
        }

        //Interp Type:2
        {
            printf("InterpInt8 test: Type=2\n");
            auto output                             = _Interp({input, scaleVar}, wScale, hScale, outW, outH, 2, false);
            output                                  = _Convert(output, NHWC);
            output->writeScaleMap(0.031372549, 2.);
            const std::vector<float> expectedOutput = { -1.0000, -1.2500, -1.7500, -2.0000,  0.0000, -0.1250, -0.3750, -0.5000,
                                                        2.0000,  2.1250,  2.3750,  2.5000,  3.0000,  3.2500,  3.7500,  4.0000};
            auto gotOutput                          = output->readMap<float>();
            if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.05)) {
                MNN_ERROR("InterpInt8 ResizeType=2 test failed!\n");
                return false;
            }

            const std::vector<int> expectedDim = {1, 4, 4, 1};
            auto gotDim                        = output->getInfo()->dim;
            if (!checkVector<int>(gotDim.data(), expectedDim.data(), 4, 0)) {
                MNN_ERROR("InterpInt8 ResizeType=2 test failed!\n");
                return false;
            }
        }

        // Interp Type:3
        {
            printf("InterpInt8 test: Type=3\n");
            auto input0 = _Input({1, 2, 2, 1}, NHWC);
            input0->setName("input_tensor");
            input0->writeScaleMap(0.05, 1.f); // Fix quant scale.
            // set input data
            const float inpudata[] = {-1.0, -2.0, 3.0, 4.0};
            auto inputPtr          = input0->writeMap<float>();
            memcpy(inputPtr, inpudata, 4 * sizeof(float));
            input0->unMap();
            input0                                   = _Convert(input0, NC4HW4);
            auto output                             = _Interp({input0, scaleVar}, wScale, hScale, outW, outH, 3, false);
            output                                  = _Convert(output, NHWC);
            output->writeScaleMap(0.03967, 1.);
            const std::vector<float> expectedOutput = {-1.294159, -1.696228, -2.358460, -2.760528, -0.036072, -0.217651,
                                                       -0.516724, -0.698303, 2.036072,  2.217651,  2.516724,  2.698303,
                                                       3.294159,  3.696228,  4.358460,  4.760528};
            auto gotOutput                          = output->readMap<float>();
            if (!checkVector<float>(gotOutput, expectedOutput.data(), 16, 0.02)) {
                MNN_ERROR("InterpType:3 test failed!\n");
                return false;
            }

            const std::vector<int> expectedDim = {1, 4, 4, 1};
            auto gotDim                        = output->getInfo()->dim;
            if (!checkVector<int>(gotDim.data(), expectedDim.data(), 4, 0)) {
                MNN_ERROR("InterpType:3 test failed!\n");
                return false;
            }
        }
        return true;
    }
};

MNNTestSuiteRegister(ResizeTest, "op/resize");
MNNTestSuiteRegister(Interp3DLinearTest, "op/Interp3DLinear");
MNNTestSuiteRegister(InterpTest, "op/Interp");
MNNTestSuiteRegister(Interp2DTest, "op/Interp2D");
MNNTestSuiteRegister(InterpInt8Test, "op/InterpInt8");
