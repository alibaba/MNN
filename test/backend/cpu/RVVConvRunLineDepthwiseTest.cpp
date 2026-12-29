// Verification for the RVV depthwise line-convolution kernel.
//
// Two things are checked, and the second is the one that matters:
//
//  1. The registered line kernel reproduces the scalar reference in
//     compute/ConvOpt.cpp over a sweep of widths, filter sizes, strides and
//     dilations, including widths either side of the LMUL=8 vector length.
//  2. CoreFunctions::MNNConvRunForLineDepthwise points at the selected RVV implementation
//     at runtime. A correct kernel that is never registered changes nothing, and
//     a same-named definition would have C++ linkage while ConvOpt.h declares the
//     generic entry point extern "C" -- both copies end up in the library and
//     every call site keeps resolving to the generic one. Only the table check
//     can tell those two situations apart.
//
// This file registers no test case of its own: MNNTestRVVLineDepthwiseFunctions()
// is called from the already-registered "op/convolution/depthwise_conv" case in
// test/op/ConvolutionTest.cpp, so the checks run on the normal run_test.out path
// in both MNN_USE_RVV=ON and OFF builds.
//
// MNNConvRunForLineDepthwise_RVV only exists in the MNNRVV object library, so the
// kernel call and the table comparison live under MNN_TEST_RVV_ENABLED. An
// MNN_USE_RVV=OFF build still compiles and links; it reports the checks as skipped.
#if defined(MNN_BUILD_STATIC_LIBS) && defined(__riscv)

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "MNNTestSuite.h"
#include "backend/cpu/compute/CommonOptFunction.h"
#include "backend/cpu/compute/ConvOpt.h"
#ifdef MNN_TEST_TORQ_TILE_ENABLED
#include "backend/cpu/riscv/xuantie/torq-tile/MNNTorqTileOps.hpp"
#endif

#if MNN_TEST_RVV_ENABLED
void MNNConvRunForLineDepthwise_RVV(float* dst, const float* src, const float* weight, size_t width,
                                    size_t src_w_setup, size_t fw, size_t fh, size_t dilateX_step, size_t dilateY_step,
                                    size_t height, size_t srcHStep, size_t dstHStep, const float* bias,
                                    const float* parameters);

static float nextValue(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>((state >> 8) % 2001) * 0.001f - 1.0f;
}

static bool checkShape(size_t width, size_t fw, size_t fh, size_t dilateX, size_t dilateY, size_t srcWSetup,
                       size_t height) {
    const size_t dstHStep = width * 4 + 8;
    const size_t srcHStep = (width - 1) * srcWSetup + (fh - 1) * dilateY + (fw - 1) * dilateX + 8;
    const size_t srcSize = height * srcHStep;
    const size_t dstSize = (height - 1) * dstHStep + width * 4 + 4;
    const size_t weightSize = fh * fw * 4;

    std::vector<float> src(srcSize), weight(weightSize), bias(4), params(2);
    std::vector<float> expected(dstSize, 0.0f), actual(dstSize, 0.0f);

    uint32_t state = 12345u + static_cast<uint32_t>(width * 31 + fw * 7 + fh * 3 + dilateX * 11 + dilateY * 13);
    for (size_t i = 0; i < srcSize; ++i) {
        src[i] = nextValue(state);
    }
    for (size_t i = 0; i < weightSize; ++i) {
        weight[i] = nextValue(state);
    }
    for (int i = 0; i < 4; ++i) {
        bias[i] = nextValue(state);
    }
    // Clamp both ends so the min/max pair is actually exercised.
    params[0] = -1.5f;
    params[1] = 1.5f;

    MNNConvRunForLineDepthwise(expected.data(), src.data(), weight.data(), width, srcWSetup, fw, fh, dilateX, dilateY,
                               height, srcHStep, dstHStep, bias.data(), params.data());
    MNN::MNNGetCoreFunctions()->MNNConvRunForLineDepthwise(actual.data(), src.data(), weight.data(), width, srcWSetup,
                                                           fw, fh, dilateX, dilateY, height, srcHStep, dstHStep,
                                                           bias.data(), params.data());

    // The RVV kernel accumulates with a fused multiply-add, the scalar reference
    // rounds after every multiply, so the two agree only to a relative tolerance.
    for (size_t i = 0; i < dstSize; ++i) {
        const float ref = expected[i];
        const float got = actual[i];
        const float tol = 1e-4f * (1.0f + std::fabs(ref) + std::fabs(got));
        if (!(std::fabs(ref - got) <= tol)) {
            MNN_ERROR("RVV depthwise mismatch: width=%zu fw=%zu fh=%zu dx=%zu dy=%zu sws=%zu height=%zu index=%zu "
                      "scalar=%f rvv=%f\n",
                      width, fw, fh, dilateX, dilateY, srcWSetup, height, i, ref, got);
            return false;
        }
    }
    return true;
}

static bool checkClampWithNaN() {
    const float inf = std::numeric_limits<float>::infinity();
    const float src[] = {std::numeric_limits<float>::quiet_NaN(), -inf, inf, 1.0f};
    const float weight[] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float bias[4] = {};
    const float bounds[][2] = {{-2.0f, 2.0f}, {-inf, inf}};
    for (const auto& clamp : bounds) {
        float actual[4] = {};
        // RVV vfmax maps a NaN accumulator to the lower bound even for [-Inf, +Inf].
        const float expected[] = {clamp[0], clamp[0], clamp[1], 1.0f};
        MNN::MNNGetCoreFunctions()->MNNConvRunForLineDepthwise(actual, src, weight, 1, 4, 1, 1, 4, 4, 1, 4, 4, bias,
                                                               clamp);
        for (size_t c = 0; c < 4; ++c) {
            if (std::memcmp(&actual[c], &expected[c], sizeof(float)) != 0) {
                MNN_ERROR("RVV depthwise clamp [%g, %g] channel %zu: expected %g, got %g\n", clamp[0], clamp[1], c,
                          expected[c], actual[c]);
                return false;
            }
        }
    }
    return true;
}

static bool check() {
    const size_t widths[] = {1, 2, 3, 7, 8, 13, 16, 31, 33, 64, 129};
    const size_t heights[] = {1, 3};
    const size_t kernels[] = {1, 2, 3, 4};
    const size_t dilates[] = {1, 2};
    const size_t setups[] = {4, 8};
    for (size_t height : heights) {
        for (size_t fw : kernels) {
            for (size_t fh : kernels) {
                for (size_t dilateX : dilates) {
                    for (size_t setup : setups) {
                        for (size_t width : widths) {
                            if (!checkShape(width, fw, fh, dilateX, 2, setup, height)) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }
    return checkClampWithNaN();
}
#endif

bool MNNTestRVVLineDepthwiseFunctions() {
    auto core = MNN::MNNGetCoreFunctions();
    if (!core) {
        MNN_ERROR("RVV depthwise test requires an initialized CPU backend\n");
        return false;
    }
#if MNN_TEST_RVV_ENABLED
    if (core->supportRVV) {
#ifdef MNN_TEST_TORQ_TILE_ENABLED
        const auto expectedKernel = MNN::MNNTorqTileDepthwise;
#else
        const auto expectedKernel = MNNConvRunForLineDepthwise_RVV;
#endif
        if (core->MNNConvRunForLineDepthwise != expectedKernel) {
            MNN_ERROR("RVV depthwise kernel is not registered on CoreFunctions\n");
            return false;
        }
        if (!check()) {
            return false;
        }
        MNN_PRINT("RVV depthwise line conv: scalar-oracle sweep matched, table dispatch confirmed (RVV=%d)\n",
                  static_cast<int>(core->supportRVV));
    } else {
        MNN_PRINT("RVV depthwise line conv: skipped, runtime reports supportRVV=0\n");
    }
#else
    MNN_PRINT("RVV depthwise line conv: skipped, MNN_USE_RVV=OFF (RVV=%d)\n", static_cast<int>(core->supportRVV));
#endif
    return true;
}

#else

bool MNNTestRVVLineDepthwiseFunctions() {
    return true;
}

#endif
