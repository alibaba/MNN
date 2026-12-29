//
//  MetalMatMulFp8Test.mm
//  MNNTests
//
//  Created by MNN on 2026/12/28.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "MNNTestSuite.h"
#include "MetalFp8Reference.hpp"
#ifdef MNN_TEST_METAL_FP8_SDK_AVAILABLE
#import <Metal/Metal.h>
#endif
namespace MNN {
namespace MetalFp8 {
bool deviceSupported() {
#ifdef MNN_TEST_METAL_FP8_SDK_AVAILABLE
    if (@available(macOS 27.0, iOS 27.0, *)) {
        return [MTLCreateSystemDefaultDevice() supportsFamily:MTLGPUFamilyApple11];
    }
#endif
    return false;
}
} // namespace MetalFp8
} // namespace MNN
#if MNN_TEST_METAL_MATMUL_ENABLED && defined(MNN_TEST_METAL_FP8_SDK_AVAILABLE)
#import <Foundation/Foundation.h>
#include "backend/metal/MetalMatMul.hpp"
#include "backend/metal/MNNMetalContext.h"
#include <MNN/expr/Executor.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace MNN;

namespace {
int envInt(const char* name, int fallback, int maxValue) {
    const char* value = getenv(name);
    if (!value) {
        return fallback;
    }
    char* end = nullptr;
    long result = strtol(value, &end, 10);
    return *end == 0 && result > 0 && result <= maxValue ? int(result) : 0;
}
bool runGemm(MetalBackend* backend, id<MTLCommandQueue> queue, int tileM, bool benchmark) {
    const int m = benchmark ? envInt("MNN_FP8_GEMM_M", 512, 4096) : 256;
    const int n = benchmark ? envInt("MNN_FP8_GEMM_N", 4096, 16384) : 256;
    const int k = benchmark ? envInt("MNN_FP8_GEMM_K", 4096, 16384) : 256;
    const int rounds = benchmark ? envInt("MNN_FP8_GEMM_ROUNDS", 7, 100) : 2;
    if (!m || !n || !k || !rounds || m % tileM || n % 64 || k % 128) {
        return false;
    }
    std::unique_ptr<Tensor> input(Tensor::createDevice<uint8_t>({m * k}));
    std::unique_ptr<Tensor> weight(Tensor::createDevice<uint8_t>({n * k + 127}));
    std::unique_ptr<Tensor> output(Tensor::createDevice<uint8_t>({int(m * n * sizeof(float)) + 128}));
    for (auto t : {input.get(), weight.get(), output.get()}) {
        if (!backend->onAcquireBuffer(t, Backend::STATIC)) {
            return false;
        }
    }
    auto data = [](const Tensor* t, int alignment) {
        auto storage = MetalBackend::getBuffer(t);
        return static_cast<uint8_t*>(storage.first.contents) + ROUND_UP(storage.second, alignment);
    };
    auto a = data(input.get(), 1);
    auto b = data(weight.get(), 128);
    auto c = reinterpret_cast<float*>(data(output.get(), 1));
    MetalMatMul gemm(backend);
    if (gemm.onResizeGemm(input.get(), weight.get(), input.get(), m, n, k, tileM) != NOT_SUPPORT ||
        gemm.onResizeGemm(input.get(), weight.get(), output.get(), m, n, k + 128, tileM) != NOT_SUPPORT ||
        gemm.onResizeGemm(input.get(), weight.get(), output.get(), m, n, k, tileM) != NO_ERROR) {
        return false;
    }
    for (int i = 0; i < m * k; ++i) {
        a[i] = MetalFp8::encode((i % 29 - 14) / 16.0f);
    }
    for (int i = 0; i < n * k; ++i) {
        b[i] = MetalFp8::encode((i % 37 - 18) / 32.0f);
    }
    std::vector<double> times;
    for (int r = 0; r < rounds; ++r) {
        if (!benchmark && r == 1) {
            // Change both operands without resizing and exercise every E4M3 encoding.
            memset(a, 0, m * k);
            memset(b, 0, n * k);
            for (int i = 0; i < 256; ++i) {
                a[i * k] = b[i * k] = uint8_t(i);
            }
        }
        memset(c, 0xa5, m * n * sizeof(float) + 128);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        const int count = benchmark ? 10 : 1;
        for (int i = 0; i < count; ++i) {
            gemm.onEncodeGemm(encoder);
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            return false;
        }
        auto guard = reinterpret_cast<uint8_t*>(c + m * n);
        if (!std::all_of(guard, guard + 128, [](uint8_t v) { return v == 0xa5; })) {
            return false;
        }
        if (benchmark) {
            times.push_back((command.GPUEndTime - command.GPUStartTime) * 1000 / count);
            continue;
        }
        std::vector<float> lhs(m * k), rhs(n * k);
        std::transform(a, a + m * k, lhs.begin(), MetalFp8::decode);
        std::transform(b, b + n * k, rhs.begin(), MetalFp8::decode);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                float expected = 0;
                for (int l = 0; l < (r == 0 ? k : 1); ++l) {
                    expected += lhs[i * k + l] * rhs[j * k + l];
                }
                float actual = c[i * n + j];
                if (actual != expected && !(std::isnan(actual) && std::isnan(expected))) {
                    MNN_ERROR("FP8 GEMM tile=%d [%d,%d] got %g expected %g\n", tileM, i, j, actual, expected);
                    return false;
                }
            }
        }
    }
    if (benchmark) {
        std::sort(times.begin(), times.end());
        MNN_PRINT("FP8 GEMM M=%d N=%d K=%d median=%.4f ms\n", m, n, k, times[times.size() / 2]);
    }
    return true;
}
} // namespace
#endif

static bool testGemm(bool benchmark) {
#if MNN_TEST_METAL_MATMUL_ENABLED && defined(MNN_TEST_METAL_FP8_SDK_AVAILABLE)
    if (MNNTestSuite::get()->pStaus.forwardType == MNN_FORWARD_METAL && MetalFp8::deviceSupported()) {
        @autoreleasepool {
            auto runtimes = Express::Executor::getRuntime();
            auto it = runtimes.first.find(MNN_FORWARD_METAL);
            if (it == runtimes.first.end()) {
                return false;
            }
            std::unique_ptr<Backend> backend(it->second->onCreate());
            auto metal = static_cast<MetalBackend*>(backend.get());
            if (!metal) {
                return false;
            }
            auto context = (__bridge MNNMetalContext*)metal->context();
            id<MTLCommandQueue> queue = [context.device newCommandQueue];
            if (!queue) {
                return false;
            }
            if (benchmark) {
                return runGemm(metal, queue, 128, true);
            }
            for (int tile : {16, 32, 64, 128}) {
                if (!runGemm(metal, queue, tile, false)) {
                    return false;
                }
            }
            return true;
        }
    }
#endif
    ++MNNTestSuite::get()->skipped;
    MNN_PRINT("skip: native FP8 GEMM requires static Metal build, SDK/OS 27 and Apple11\n");
    return true;
}

class MetalMatMulFp8Test : public MNNTestCase {
public:
    bool run(int) override { return testGemm(false); }
};
MNNTestSuiteRegister(MetalMatMulFp8Test, "metal/fp8/matmul");

class MetalMatMulFp8SpeedTest : public MNNTestCase {
public:
    bool run(int) override { return testGemm(true); }
};
MNNTestSuiteRegister(MetalMatMulFp8SpeedTest, "speed/metal/fp8/matmul");
