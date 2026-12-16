//
//  CPUHyperConnection.cpp
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <algorithm>
#include "backend/cpu/CPUBackend.hpp"
#include "backend/cpu/compute/CommonOptFunction.h"
#include "core/Concurrency.h"
#include "core/AttentionCommon.hpp"
#include "math/Vec.hpp"

namespace MNN {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
class CPUHyperConnection : public Execution {
public:
    CPUHyperConnection(Backend* backend, const HyperConnectionConfig& config) : Execution(backend), mConfig(config) {}

    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        const auto core = static_cast<CPUBackend*>(backend())->functions();
        return core->bytes == 2 ? execute<int16_t>(inputs, outputs, core) : execute<float>(inputs, outputs, core);
    }

private:
    using Vec = Math::Vec<float, 4>;
    static constexpr int elementsPerBlock = 128;

    static const float* read(const float* src, float*, int, const CoreFunctions*) {
        return src;
    }
    static const float* read(const int16_t* src, float* scratch, int size, const CoreFunctions* core) {
        core->MNNLowpToFp32(src, scratch, size);
        return scratch;
    }
    static float* accumulator(float* dst, float*) {
        return dst;
    }
    static float* accumulator(int16_t*, float* scratch) {
        return scratch;
    }
    static void write(float* dst, const float* src, int size, const CoreFunctions*) {
        if (dst != src) {
            std::copy_n(src, size, dst);
        }
    }
    static void write(int16_t* dst, const float* src, int size, const CoreFunctions* core) {
        core->MNNFp32ToLowp(src, dst, size);
    }

    template <typename T>
    ErrorCode execute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                      const CoreFunctions* core) {
        const int rows = inputs[0]->length(0) * inputs[0]->length(1);
        const int streams = mConfig.streams;
        const int hidden = mConfig.hiddenSize;
        const int width = streams * hidden;
        const auto input = inputs[0]->host<T>();
        auto output = outputs[0]->host<T>();
        const auto cpuBn = static_cast<CPUBackend*>(backend());
        const int threads = cpuBn->computeThreadNumber(outputs[0]->elementSize());
        const float inverseStreams = 1.0f / streams;
        switch (mConfig.phase) {
            case 0: {
                const auto gamma = inputs[1]->host<T>();
                const int groups = rows * streams;
                MNN_CONCURRENCY_BEGIN(thread, threads) {
                    for (int64_t group = thread; group < groups; group += threads) {
                        normalize(input + group * hidden, gamma + (group % streams) * hidden,
                                  output + group * hidden, hidden, mConfig.epsilon, core);
                    }
                }
                MNN_CONCURRENCY_END();
                break;
            }
            case 1: {
                const int rank = mConfig.rank;
                const int downWidth = rank + mConfig.hasInject * streams;
                auto injection = mConfig.hasInject ? outputs[1]->host<T>() : nullptr;
                MNN_CONCURRENCY_BEGIN(thread, threads) {
                    float inputScratch[elementsPerBlock], resultScratch[elementsPerBlock];
                    for (int64_t row = thread; row < rows; row += threads) {
                        const auto down = input + row * downWidth;
                        auto act = output + row * rank;
                        for (int r = 0; r < downWidth;) {
                            const bool isGate = r >= rank;
                            const int count = std::min(elementsPerBlock, (isGate ? downWidth : rank) - r);
                            const auto values = read(down + r, inputScratch, count, core);
                            auto dst = isGate ? injection + row * streams + (r - rank) : act + r;
                            auto result = accumulator(dst, resultScratch);
                            for (int i = 0; i < count; ++i) {
                                const float value = values[i] * inverseStreams;
                                result[i] = (isGate ? 2.0f : value) * sigmoid(value);
                            }
                            write(dst, result, count, core);
                            r += count;
                        }
                    }
                }
                MNN_CONCURRENCY_END();
                break;
            }
            case 2: {
                const auto logits = inputs[1]->host<T>();
                MNN_CONCURRENCY_BEGIN(thread, threads) {
                    float values[elementsPerBlock], scores[elementsPerBlock], gates[elementsPerBlock];
                    float sumScratch[elementsPerBlock];
                    for (int64_t row = thread; row < rows; row += threads) {
                        const auto normalizedRow = input + row * width;
                        const auto logitsRow = logits + row * width;
                        auto dst = output + row * hidden;
                        for (int h = 0; h < hidden;) {
                            const int count = std::min(elementsPerBlock, hidden - h);
                            auto sum = accumulator(dst + h, sumScratch);
                            std::fill_n(sum, count, 0.0f);
                            for (int stream = 0; stream < streams; ++stream) {
                                const int offset = stream * hidden + h;
                                MNNSigmoid(gates, read(logitsRow + offset, scores, count, core), count);
                                const auto normalized = read(normalizedRow + offset, values, count, core);
                                for (int i = 0; i < count; ++i) {
                                    sum[i] += normalized[i] * gates[i];
                                }
                            }
                            for (int i = 0; i < count; ++i) {
                                sum[i] *= inverseStreams;
                            }
                            write(dst + h, sum, count, core);
                            h += count;
                        }
                    }
                }
                MNN_CONCURRENCY_END();
                break;
            }
            case 3: {
                const auto block = inputs[1]->host<T>();
                const auto injection = inputs[2]->host<T>();
                const int groups = rows * streams;
                MNN_CONCURRENCY_BEGIN(thread, threads) {
                    float residualScratch[elementsPerBlock], blockScratch[elementsPerBlock];
                    float resultScratch[elementsPerBlock];
                    for (int64_t group = thread; group < groups; group += threads) {
                        const auto residual = input + group * hidden;
                        const auto blockRow = block + (group / streams) * hidden;
                        float gateScratch;
                        const float gate = *read(injection + group, &gateScratch, 1, core);
                        auto dst = output + group * hidden;
                        for (int h = 0; h < hidden;) {
                            const int count = std::min(elementsPerBlock, hidden - h);
                            const auto x = read(residual + h, residualScratch, count, core);
                            const auto delta = read(blockRow + h, blockScratch, count, core);
                            auto result = accumulator(dst + h, resultScratch);
                            for (int i = 0; i < count; ++i) {
                                result[i] = x[i] + delta[i] * gate;
                            }
                            write(dst + h, result, count, core);
                            h += count;
                        }
                    }
                }
                MNN_CONCURRENCY_END();
                break;
            }
        }
        return NO_ERROR;
    }

    static void normalize(const float* src, const float* gamma, float* dst, int size, float epsilon,
                          const CoreFunctions* core) {
        core->MNNRMSNormWithGamma(dst, src, gamma, size, epsilon);
    }

    static void normalize(const int16_t* src, const int16_t* gamma, int16_t* dst, int size, float epsilon,
                          const CoreFunctions* core) {
        if (core->MNNRMSNormWithGamma) {
            core->MNNRMSNormWithGamma(dst, src, gamma, size, epsilon);
            return;
        }
        float values[elementsPerBlock], scales[elementsPerBlock];
        Vec sum(0.0f);
        float tailSum = 0.0f;
        for (int h = 0; h < size;) {
            const int count = std::min(elementsPerBlock, size - h);
            read(src + h, values, count, core);
            int i = 0;
            for (; i <= count - 4; i += 4) {
                const auto value = Vec::load(values + i);
                sum = sum + value * value;
            }
            for (; i < count; ++i) {
                tailSum += values[i] * values[i];
            }
            h += count;
        }
        float lanes[4];
        Vec::save(lanes, sum);
        const float inverse = 1.0f / std::sqrt((lanes[0] + lanes[1] + lanes[2] + lanes[3] + tailSum) / size +
                                               epsilon);
        for (int h = 0; h < size;) {
            const int count = std::min(elementsPerBlock, size - h);
            read(src + h, values, count, core);
            read(gamma + h, scales, count, core);
            int i = 0;
            for (; i <= count - 4; i += 4) {
                Vec::save(values + i, Vec::load(values + i) * inverse * Vec::load(scales + i));
            }
            for (; i < count; ++i) {
                values[i] = values[i] * inverse * scales[i];
            }
            write(dst + h, values, count, core);
            h += count;
        }
    }

    static float sigmoid(float x) {
        return 1.0f / (1.0f + std::exp(-x));
    }

    HyperConnectionConfig mConfig;
};
constexpr int CPUHyperConnection::elementsPerBlock;

class CPUHyperConnectionCreator : public CPUBackend::Creator {
public:
    Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs, const Op* op,
                        Backend* backend) const override {
        HyperConnectionConfig config;
        const auto core = static_cast<CPUBackend*>(backend)->functions();
        if ((core->bytes != 4 && (core->bytes != 2 || !core->MNNLowpToFp32 || !core->MNNFp32ToLowp)) ||
            !validateHyperConnection(op, inputs, outputs, &config)) {
            return nullptr;
        }
        return new CPUHyperConnection(backend, config);
    }
};

REGISTER_CPU_OP_CREATOR_TRANSFORMER(CPUHyperConnectionCreator, OpType_HyperConnection);
#else
void ___CPUHyperConnectionCreator__OpType_HyperConnection__() {}
#endif
} // namespace MNN
