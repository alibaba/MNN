//
//  RasrerTest.cpp
//  MNNTests
//
//  Created by MNN on 2021/12/23.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include "MNNTestSuite.h"
#include "TestUtils.h"

using namespace MNN::Express;
class RasrerTest : public MNNTestCase {
public:
    virtual ~RasrerTest() = default;
    bool _run(int precision, bool lazy) {
        auto input = _Input({2, 2}, NCHW);
        input->setName("input_tensor");
        // set input data
        const float inpudata[] = {1, 2, 3, 4};
        auto inputPtr          = input->writeMap<float>();
        memcpy(inputPtr, inpudata, 4 * sizeof(float));
        // transpose
        auto output                             = _Raster({input}, {0, 4, 1, 2, 0, 4, 2, 1, 1, 2, 2}, {2, 2});
        const std::vector<float> expectedOutput = {1, 3, 2, 4};
        auto gotOutput                          = output->readMap<float>();
        if (!checkVector<float>(gotOutput, expectedOutput.data(), 4, 0.01)) {
            MNN_ERROR("RasterTest transpose test failed!\n");
            return false;
        }
        auto output0                             = _Raster({input}, {2, 4, 2, 1, 0, 4, 2, 1, 1, 1, 2}, {2});
        const std::vector<float> expectedOutput0 = {3, 4};
        auto gotOutput0                          = output0->readMap<float>();
        if (!checkVector<float>(gotOutput0, expectedOutput0.data(), 2, 0.01)) {
            MNN_ERROR("RasterTest slice test failed!\n");
            return false;
        }
        return true;
    }
    virtual bool run(int precision) {
        ExecutorScope::Current()->lazyEval = false;
        auto res = _run(precision, false);
        if (!res) {
            FUNC_PRINT(1);
            return false;
        }
        ExecutorScope::Current()->lazyEval = true;
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_CONTENT);
        res = _run(precision, true);
        if (!res) {
            FUNC_PRINT(1);
            return false;
        }
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_FULL);
        res = _run(precision, true);
        return res;
    }

};
MNNTestSuiteRegister(RasrerTest, "op/raster");

class BlitC4Test : public MNNTestCase {
public:
    virtual ~BlitC4Test() = default;
    bool _run(int precision, bool lazy) {
        int w = 1;
        int h = 1;
        int n = 16;
        int c = 5;
        auto input0 = _Input({n, c, h, w}, NCHW);
        auto input1 = _Input({n, c, h, w}, NCHW);
        auto input2 = _Input({n, c, h, w}, NCHW);
        std::vector<float*> inputPtr = {
            input0->writeMap<float>(),
            input1->writeMap<float>(),
            input2->writeMap<float>(),
        };

        int p = (int)inputPtr.size();
        std::vector<float> outputData(n * c * h * w * p);
        float current = 0.0f;
        for (int pp=0; pp<p; ++pp) {
            auto ptr = inputPtr[pp];
            auto dstptr = outputData.data() + (p-pp-1) * n * c * h * w;
            for (int u=0; u<n; ++u) {
                auto ptrn = ptr + u * c * h * w;
                auto dstptrn = dstptr + u * c * h * w;
                for (int v=0; v<c; ++v) {
                    auto ptrv = ptrn + v * h * w;
                    auto dstptrv = dstptrn + v * h * w;
                    for (int y=0; y<h; ++y) {
                        for (int x=0; x<w; ++x) {
                            ptrv[y*w+x] = current;
                            dstptrv[y*w+x] = current;
                            current = current + 0.01f;
                        }
                    }
                }
            }
        }
        
        input0 = _Convert(input0, NC4HW4);
        input1 = _Convert(input1, NC4HW4);
        input2 = _Convert(input2, NC4HW4);
        auto output = _RasterRaw({input0, input1, input2}, {
            /**
             region.src.offset = _GET(0);
             region.src.stride[0] = _GET(1);
             region.src.stride[1] = _GET(2);
             region.src.stride[2] = _GET(3);
             region.dst.offset = _GET(4);
             region.dst.stride[0] = _GET(5);
             region.dst.stride[1] = _GET(6);
             region.dst.stride[2] = _GET(7);
             region.size[0] = _GET(8);
             region.size[1] = _GET(9);
             region.size[2] = _GET(10);
             region.origin = inputs[j];
             */
            0, w*h, 0, 0,   0, w*h, 0, 0, n * c, 1, 1,
            0, w*h, 0, 0,   n * c * w * h, w*h, 0, 0, n * c, 1, 1,
            0, w*h, 0, 0,   2 * n * c * w * h, w*h, 0, 0, n * c, 1, 1
        }, {p*n, c, h, w}, halide_type_of<float>(), NC4HW4);
        output = _Convert(output, NCHW);
        output = _Reshape(output, {p, -1});
        output = _Reverse(output, _Scalar<int>(0));
        auto outputPtr = output->readMap<float>();
        if (!checkVector<float>(outputPtr, outputData.data(), n * c * h * w * p, 0.01f)) {
            MNN_ERROR("blitc4 test failed!\n");
            return false;
        }
        return true;
    }
    virtual bool run(int precision) {
        ExecutorScope::Current()->lazyEval = false;
        auto res = _run(precision, false);
        if (!res) {
            FUNC_PRINT(1);
            return false;
        }
        ExecutorScope::Current()->lazyEval = true;
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_CONTENT);
        res = _run(precision, true);
        if (!res) {
            FUNC_PRINT(1);
            return false;
        }
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_FULL);
        res = _run(precision, true);
        return res;
    }

};
MNNTestSuiteRegister(BlitC4Test, "op/blitc4");

class RasterC4ToNCHWRegionTest : public MNNTestCase {
public:
    virtual ~RasterC4ToNCHWRegionTest() = default;
    bool _run(int precision, bool lazy) {
        const int n = 2;
        const int c = 4;
        auto input = _Input({n, c, 1, 1}, NCHW);
        auto inputPtr = input->writeMap<float>();
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < c; ++j) {
                inputPtr[i * c + j] = (float)(i * 10 + j);
            }
        }

        input = _Convert(input, NC4HW4);
        auto output = _RasterRaw({input}, {
            0, c, 1, 1, 0, 1, n, 1, n, c, 1,
        }, {c, n, 1, 1}, halide_type_of<float>(), NCHW);
        const std::vector<float> expected = {
            0.0f, 10.0f, 1.0f, 11.0f, 2.0f, 12.0f, 3.0f, 13.0f,
        };
        auto outputPtr = output->readMap<float>();
        if (!checkVector<float>(outputPtr, expected.data(), expected.size(), 0.01f)) {
            MNN_ERROR("raster c4 to nchw region test failed!\n");
            return false;
        }
        return true;
    }
    virtual bool run(int precision) {
        ExecutorScope::Current()->lazyEval = false;
        auto res = _run(precision, false);
        if (!res) {
            FUNC_PRINT(1);
            return false;
        }
        ExecutorScope::Current()->lazyEval = true;
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_CONTENT);
        res = _run(precision, true);
        if (!res) {
            FUNC_PRINT(1);
            return false;
        }
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_FULL);
        res = _run(precision, true);
        return res;
    }
};
MNNTestSuiteRegister(RasterC4ToNCHWRegionTest, "op/raster_c4_to_nchw_region");

class RasterC4ReshapeTest : public MNNTestCase {
public:
    bool run(int) override {
        const int rows = 3, heads = 2, width = 8;
        auto input = _Input({rows * heads, width, 1, 1}, NCHW);
        auto data = input->writeMap<float>();
        for (int i = 0; i < rows * heads * width; ++i) data[i] = float(i + 1);
        auto packed = _Convert(input, NC4HW4);
        for (bool transpose : {false, true}) {
            auto out = _RasterRaw({packed}, {0, heads * width, width, 1,
                0, transpose ? width : heads * width, transpose ? rows * width : width, 1, rows, heads, width},
                {rows, heads * width, 1, 1}, halide_type_of<float>(), NC4HW4);
            auto logical = _Convert(out, NCHW);
            const float* got = logical->readMap<float>();
            MNNTEST_ASSERT(got != nullptr);
            for (int r = 0; r < rows; ++r)
                for (int h = 0; h < heads; ++h)
                    for (int c = 0; c < width; ++c) {
                        const int dst = ((transpose ? h * rows + r : r * heads + h) * width) + c;
                        MNNTEST_ASSERT(got[dst] == float((r * heads + h) * width + c + 1));
                    }
        }
        return true;
    }
};
MNNTestSuiteRegister(RasterC4ReshapeTest, "op/raster_c4_reshape");

class ReduceBlitTest : public MNNTestCase {
public:
    virtual ~ReduceBlitTest() = default;
    bool _run(int precision, bool lazy) {
        int w = 1;
        int h = 1;
        int n = 16;
        int c = 5;
        auto input0 = _Input({n, c, h, w}, NCHW);
        auto inputPtr = input0->writeMap<float>();

        std::vector<float> outputData(n * h * w);
        float current = 0.0f;
        auto dstptr = outputData.data();
        for (int u=0; u<n; ++u) {
            auto ptrn = inputPtr + u * c * h * w;
            auto dstptrn = dstptr + u * h * w;
            auto dstptrv = dstptrn;
            dstptrv[0] = 0.0f;
            for (int v=0; v<c; ++v) {
                auto ptrv = ptrn + v * h * w;
                for (int y=0; y<h; ++y) {
                    for (int x=0; x<w; ++x) {
                        ptrv[y*w+x] = current;
                        dstptrv[y*w+x] += current;
                        current = current + 0.01f;
                    }
                }
            }
        }
        
        auto output = _RasterRaw({input0}, {
            /**
             region.src.offset = _GET(0);
             region.src.stride[0] = _GET(1);
             region.src.stride[1] = _GET(2);
             region.src.stride[2] = _GET(3);
             region.dst.offset = _GET(4);
             region.dst.stride[0] = _GET(5);
             region.dst.stride[1] = _GET(6);
             region.dst.stride[2] = _GET(7);
             region.size[0] = _GET(8);
             region.size[1] = _GET(9);
             region.size[2] = _GET(10);
             region.origin = inputs[j];
             */
            0, w*h*c, w*h, 1,   0, w*h, 0, 1, n,c,w*h,
        }, {n, h, w}, halide_type_of<float>(), NCHW);
        auto outputPtr = output->readMap<float>();
        if (!checkVector<float>(outputPtr, outputData.data(), n * h * w, 0.01f)) {
            MNN_ERROR("reduce blit test failed!\n");
            return false;
        }
        return true;
    }
    virtual bool run(int precision) {
        // TODO: Other Backend Support Reduce Blit
        auto type = getCurrentType();
        if (type != MNN_FORWARD_CPU) {
            MNN_ERROR("Currently only cpu backend support reduce blit\n");
            return true;
        }
        ExecutorScope::Current()->lazyEval = false;
        auto res = _run(precision, false);
        if (!res) {
            FUNC_PRINT(1);
            return false;
        }
        ExecutorScope::Current()->lazyEval = true;
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_CONTENT);
        res = _run(precision, true);
        if (!res) {
            FUNC_PRINT(1);
            return false;
        }
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_FULL);
        res = _run(precision, true);
        return res;
    }

};
MNNTestSuiteRegister(ReduceBlitTest, "op/reduce_blit");

class ConcatSliceTest : public MNNTestCase {
public:
    virtual ~ConcatSliceTest() = default;
    bool _run(int precision, bool lazy) {
        int n = 20;
        int c = 32;
        auto input0 = _Input({n, c}, NCHW, halide_type_of<int>());
        auto input1 = _Input({n, c}, NCHW, halide_type_of<int>());
        std::vector<int*> inputPtr = {
            input0->writeMap<int>(),
            input1->writeMap<int>(),
        };
        for (int p=0; p<inputPtr.size(); ++p) {
            auto srcPtr = inputPtr[p];
            for (int v=0; v<n*c; ++v) {
                srcPtr[v] = 1000 * p + v;
            }
        }
        std::vector<int> output0(n*c);
        {
            // Split Compute
            auto o0 = _RasterRaw({input0, input1}, {
                0, c, 1, 1, 0, c*2, 1, 1, n,c,1,
                0, c, 1, 1, 32, c*2, 1, 1, n,c,1,
            }, {n, c*2}, halide_type_of<int>(), NCHW);
            o0.fix(MNN::Express::VARP::CONSTANT);
            o0 = _RasterRaw({o0}, {
                0, 0, n*c*2, 1, 0, 1, n*c, 1, 1,1,n*c
            }, {n, c}, halide_type_of<int>(), NCHW);
            auto ptr = o0->readMap<int>();
            ::memcpy(output0.data(), ptr, n*c*sizeof(int));
        }
        std::vector<int> output1(n*c);
        {
            // Fuse Compute
            auto o0 = _RasterRaw({input0, input1}, {
                0, c, 1, 1, 0, c*2, 1, 1, n,c,1,
                0, c, 1, 1, 32, c*2, 1, 1, n,c,1,
            }, {n, c*2}, halide_type_of<int>(), NCHW);
            o0 = _RasterRaw({o0}, {
                0, 0, n*c*2, 1, 0, 1, n*c, 1, 1,1,n*c,
            }, {n, c}, halide_type_of<int>(), NCHW);
            auto ptr = o0->readMap<int>();
            ::memcpy(output1.data(), ptr, n*c*sizeof(int));
        }
        if (output0 != output1) {
            return false;
        }
        return true;
    }
    virtual bool run(int precision) {
        ExecutorScope::Current()->lazyEval = true;
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_FULL);
        auto res = _run(precision, true);
        return res;
    }

};
MNNTestSuiteRegister(ConcatSliceTest, "op/concat_slice");

class TransposeC4Test : public MNNTestCase {
public:
    virtual ~TransposeC4Test() = default;
    bool _run(int precision, bool lazy) {
        int n = 32;
        int c = 32;
        auto input = _Input({n, c, 1, 1}, NCHW, halide_type_of<int>());
        auto inputPtr = input->writeMap<int>();
        for (int i=0; i<n; ++i) {
            for (int j=0; j<c; ++j) {
                inputPtr[c*i+j] = 1000 * i + j;
            }
        }
        input = _Convert(input, NC4HW4);
        input.fix(MNN::Express::VARP::CONSTANT);
        std::vector<int> output0(n*c);
        {
            // Split Compute
            auto o0 = _RasterRaw({input}, {
                0, 0, 1, 1, 0, 0, 1, 1, 1,1,n*c,
            }, {1, c, 1, n}, halide_type_of<int>(), NC4HW4);
            o0.fix(MNN::Express::VARP::CONSTANT);
            o0 = _Convert(o0, NCHW);
            auto ptr = o0->readMap<int>();
            ::memcpy(output0.data(), ptr, n*c*sizeof(int));
        }
        for (int i=0; i<n; ++i) {
            for (int j=0; j<c; ++j) {
                int value = 1000 * i + j;
                if (output0[i*c+j] != value) {
                    MNN_PRINT("%d - %d, %d : %d\n", i,j,output0[i*c+j], value);
                    return false;
                }
            }
        }
        return true;
    }
    virtual bool run(int precision) {
        ExecutorScope::Current()->lazyEval = true;
        ExecutorScope::Current()->setLazyComputeMode(MNN::Express::Executor::LAZY_FULL);
        auto res = _run(precision, true);
        return res;
    }

};
MNNTestSuiteRegister(TransposeC4Test, "op/transpose_c4");

class Transpose5DC4Test : public MNNTestCase {
public:
    virtual ~Transpose5DC4Test() = default;
    bool runCase(int C, int D, int H, int W) {
        int total = C * D * H * W;
        auto input = _Input({1, C, D, H, W}, NCHW);
        auto inputPtr = input->writeMap<float>();
        std::vector<float> srcData(total);
        for (int i = 0; i < total; ++i) {
            float v = (float)((i % 113) + 1) * 0.0625f;
            inputPtr[i] = v;
            srcData[i] = v;
        }
        input->unMap();

        // 5D [1, C, D, H, W] (NC4HW4) -> Transpose {0,2,1,3,4} -> Reshape [D, C, H, W] (NC4HW4).
        // Both src and dst have channel = C, so canBlitFast passes; when D % 8 == 0 and C % 8 != 0,
        // region.size = {C, D, H*W} with dst.stride[1] = C*H*W != size[2], which must not take
        // CUDA _directBlitC4 fast path.
        auto x = _Convert(input, NC4HW4);
        x = _Relu(x);
        x = _Transpose(x, {0, 2, 1, 3, 4});
        x = _Reshape(x, {D, C, H, W}, NCHW);
        x = _Relu(x);
        auto out = _Convert(x, NCHW);
        auto outPtr = out->readMap<float>();

        std::vector<float> expected(total);
        for (int c = 0; c < C; ++c) {
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        int srcIdx = ((c * D + d) * H + h) * W + w;
                        int dstIdx = ((d * C + c) * H + h) * W + w;
                        expected[dstIdx] = srcData[srcIdx];
                    }
                }
            }
        }
        if (!checkVector<float>(outPtr, expected.data(), total, 0.01f)) {
            MNN_ERROR("Transpose5DC4Test failed for C=%d, D=%d, H=%d, W=%d!\n", C, D, H, W);
            return false;
        }
        return true;
    }
    virtual bool run(int precision) {
        // C % 8 != 0 with D % 8 == 0 (Convolution3DTurn2D pattern), plus odd and aligned channels.
        if (!runCase(4, 16, 8, 8)) return false;
        if (!runCase(3, 8, 6, 6)) return false;
        if (!runCase(8, 8, 4, 4)) return false;
        return true;
    }
};
MNNTestSuiteRegister(Transpose5DC4Test, "op/transpose_5d_c4");
