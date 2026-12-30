//
//  SpacemitIme2W4BatchTest.cpp
//  MNN
//
//  Copyright © 2026, Alibaba Group Holding Limited
//

#ifdef MNN_TEST_SPACEMIT_IME2_GEMM
#include "MNNTestSuite.h"
#include "backend/cpu/compute/Int8FunctionsOpt.h"
#include "backend/cpu/riscv/spacemit_ime2/MNNSpacemitIme2W4OutputTail.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

void MNNSpacemitIme2GemmInt8AddBiasScaleW4OnWorker(int8_t*, const int8_t*, const int8_t*, size_t, size_t, size_t,
                                                   const QuanPostTreatParameters*, size_t);

using WorkerTask = void (*)(size_t, void*, size_t, void*);
extern "C" size_t MNNSpacemitIme2RunTcmTasks(size_t, WorkerTask, void*);

namespace {
bool check(size_t rows, size_t depth, size_t blocks, bool asymmetric) {
    constexpr size_t groups = 3;
    const size_t weightBytes = depth * 32;
    const size_t stride = rows * 4 + 5;
    std::vector<int8_t> src(blocks * depth * rows * 16), weight(groups * blocks * (weightBytes + 32));
    std::vector<float> scales(blocks * rows), sums(blocks * rows), bias(groups * 4), scratch(rows * 4);
    std::vector<float> inputBias(blocks * rows), weightSums(groups * blocks * 4);
    std::vector<float> expected(groups * stride + 2, -9999.0f), ime(expected);
    float clamp[] = {-2400.0f, 2400.0f};
    const bool wideDot = !asymmetric && rows == 1 && depth == 128;
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = wideDot ? 127 : int(i * 7 % 256) - 128;
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = float((i % rows + i / rows) % 3 + 1) / 8;
        sums[i] = float(int(i % 11) - 5);
        inputBias[i] = float(int(i % 7) - 3) / 4;
    }
    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = float(int(i % 5) - 2);
    }
    for (size_t i = 0; i < weightSums.size(); ++i) {
        weightSums[i] = float(int(i % 13) - 6);
    }
    for (size_t i = 0; i < groups * blocks; ++i) {
        auto w = weight.data() + i * (weightBytes + 32);
        for (size_t j = 0; j < weightBytes; ++j) {
            w[j] = wideDot ? -1 : int((i * 3 + j * 17) % 256) - 128;
        }
        float metadata[] = {0.125f, -0.25f, 0.5f, -0.125f, 0.5f, 0.25f, -0.5f, -0.25f};
        std::memcpy(w + weightBytes, metadata, sizeof(metadata));
    }
    QuanPostTreatParameters post = {};
    post.blockNum = blocks;
    post.inputScale = scales.data();
    post.inputBias = asymmetric ? inputBias.data() : nullptr;
    post.weightKernelSum = asymmetric ? weightSums.data() : nullptr;
    post.srcKernelSum = sums.data();
    post.biasFloat = bias.data();
    post.accumBuffer = scratch.data();
    post.fp32minmax = clamp;
    post.useInt8 = 0;
    for (size_t g = 0; g < groups; ++g) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < 4; ++c) {
                float result = 0.0f;
                for (size_t b = 0; b < blocks; ++b) {
                    const auto w = weight.data() + (g * blocks + b) * (weightBytes + 32);
                    float metadata[8];
                    std::memcpy(metadata, w + weightBytes, sizeof(metadata));
                    int32_t dot = 0;
                    for (size_t k = 0; k < depth * 16; ++k) {
                        const int a = src[((b * depth + k / 16) * rows + r) * 16 + k % 16];
                        const uint8_t packed = w[(k / 16 * 2 + c % 2) * 16 + k % 16];
                        dot += a * (c < 2 ? packed >> 4 : packed & 15);
                    }
                    const size_t input = b * rows + r;
                    const float value =
                        dot * metadata[c] * scales[asymmetric ? input : r] + sums[input] * metadata[c + 4];
                    result += asymmetric ? value + inputBias[input] * weightSums[(g * blocks + b) * 4 + c] : value;
                }
                expected[1 + g * stride + r * 4 + c] = std::min(clamp[1], std::max(clamp[0], result + bias[g * 4 + c]));
            }
        }
    }
    MNNSpacemitIme2GemmInt8AddBiasScaleW4OnWorker(reinterpret_cast<int8_t*>(ime.data() + 1), src.data(), weight.data(),
                                                  depth, stride * sizeof(float), groups, &post, rows);
    return ime == expected;
}

bool checkCases() {
    for (size_t rows : {1, 3, 4, 5, 6, 7, 8, 9}) {
        for (size_t depth : {2, 4, 7, 8, 16, 32, 64, 128}) {
            for (size_t blocks : {1, 3}) {
                for (bool asymmetric : {false, true}) {
                    if (!check(rows, depth, blocks, asymmetric)) {
                        MNN_ERROR("W4 batch mismatch: rows=%zu, depth quads=%zu, blocks=%zu, asymmetric=%d\n", rows,
                                  depth, blocks, asymmetric);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

class SpacemitIme2W4BatchTest : public MNNTestCase {
public:
    bool run(int) override {
        MNNTEST_CPU_ONLY();
        bool matched = false;
        auto run = [](size_t, void*, size_t, void* context) { *static_cast<bool*>(context) = checkCases(); };
        // The calling thread can have a different vector length from the A100 worker.
        return MNNSpacemitIme2RunTcmTasks(1, run, &matched) == 1 && matched && check(8, 4, 3, false) &&
               check(1, 128, 1, false) && check(8, 4, 3, true);
    }
};
} // namespace
MNNTestSuiteRegister(SpacemitIme2W4BatchTest, "backend/riscv/ime2/w4_batch");

#ifdef MNN_LOW_MEMORY
class SpacemitIme2W4TailBudgetTest : public MNNTestCase {
public:
    bool run(int) override {
        MNNTEST_CPU_ONLY();
        // 8,191 C4 groups round up to 4,096 pairs and exactly 20 MiB; 8,193 need one more pair.
        return MNNSpacemitIme2LinearTailWorkspaceBytes(2, 8191, 16, 8, 4) != 0 &&
               MNNSpacemitIme2LinearTailWorkspaceBytes(2, 8193, 16, 8, 4) == 0;
    }
};
MNNTestSuiteRegister(SpacemitIme2W4TailBudgetTest, "backend/riscv/ime2/w4_tail_cache_budget");
#endif
#endif
