//
//  HyperConnectionExecution.cu
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "MNNCUDAFunction.cuh"
#include "backend/cuda/core/CUDABackend.hpp"
#include "core/AttentionCommon.hpp"

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
namespace MNN {
namespace CUDA {

template <typename T>
__global__ void hyperConnectionNorm(const T* input, const T* gamma, T* output, int hidden, int streams,
                                    float epsilon) {
    const int base = blockIdx.x * hidden;
    const int gammaBase = (blockIdx.x % streams) * hidden;
    float squares = 0.0f;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        const float value = float(input[base + h]);
        squares += value * value;
    }
    __shared__ float inverse;
    const float total = blockReduceSum<float>(squares);
    if (threadIdx.x == 0) {
        inverse = rsqrtf(total / hidden + epsilon);
    }
    __syncthreads();
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        output[base + h] = T(float(input[base + h]) * inverse * float(gamma[gammaBase + h]));
    }
}

template <typename T>
__global__ void hyperConnectionPointwise(const T* input, const T* auxiliary, const T* gate, T* output,
                                         T* preparedGate, HyperConnectionConfig config, int count) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<unsigned int>(count)) {
        return;
    }
    const int streams = config.streams;
    const int hidden = config.hiddenSize;
    const int width = streams * hidden;
    if (config.phase == 1) {
        const int downWidth = config.rank + config.hasInject * streams;
        const int row = index / downWidth;
        const int col = index % downWidth;
        const float value = float(input[index]) / streams;
        const float sigmoid = 1.0f / (1.0f + expf(-value));
        if (col < config.rank) {
            output[row * config.rank + col] = T(value * sigmoid);
        } else {
            preparedGate[row * streams + col - config.rank] = T(2.0f * sigmoid);
        }
    } else if (config.phase == 2) {
        const int row = index / hidden;
        const int h = index % hidden;
        float value = 0.0f;
        for (int stream = 0; stream < streams; ++stream) {
            const int offset = row * width + stream * hidden + h;
            value += float(input[offset]) / (1.0f + expf(-float(auxiliary[offset])));
        }
        output[index] = T(value / streams);
    } else {
        const int group = index / hidden;
        const int row = group / streams;
        const float delta = float(auxiliary[row * hidden + index % hidden]) * float(gate[group]);
        output[index] = T(float(input[index]) + delta);
    }
}

class CUDAHyperConnection : public Execution {
public:
    CUDAHyperConnection(Backend* backend, const HyperConnectionConfig& config)
        : Execution(backend), mConfig(config) {}

    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        if (static_cast<CUDABackend*>(backend())->useFp16()) {
            launch<half>(inputs, outputs);
        } else {
            launch<float>(inputs, outputs);
        }
        return cudaPeekAtLastError() == cudaSuccess ? NO_ERROR : INVALID_VALUE;
    }

private:
    template <typename T>
    void launch(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
        const auto input = reinterpret_cast<const T*>(inputs[0]->deviceId());
        const auto auxiliary = inputs.size() > 1 ? reinterpret_cast<const T*>(inputs[1]->deviceId()) : nullptr;
        const auto gate = inputs.size() > 2 ? reinterpret_cast<const T*>(inputs[2]->deviceId()) : nullptr;
        auto output = reinterpret_cast<T*>(outputs[0]->deviceId());
        auto preparedGate = outputs.size() > 1 ? reinterpret_cast<T*>(outputs[1]->deviceId()) : nullptr;
        constexpr int threads = 128;
        if (mConfig.phase == 0) {
            const int groups = outputs[0]->elementSize() / mConfig.hiddenSize;
            hyperConnectionNorm<<<groups, threads>>>(input, auxiliary, output, mConfig.hiddenSize, mConfig.streams,
                                                      mConfig.epsilon);
        } else {
            const int count = mConfig.phase == 1 ? inputs[0]->elementSize() : outputs[0]->elementSize();
            hyperConnectionPointwise<<<(count - 1) / threads + 1, threads>>>(input, auxiliary, gate, output,
                                                                           preparedGate, mConfig, count);
        }
    }

    HyperConnectionConfig mConfig;
};

class CUDAHyperConnectionCreator : public CUDABackend::Creator {
public:
    Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs, const Op* op,
                        Backend* backend) const override {
        HyperConnectionConfig config;
        auto cudaBn = static_cast<CUDABackend*>(backend);
        if (cudaBn->getPrecision() == BackendConfig::Precision_Low_BF16 ||
            !validateHyperConnection(op, inputs, outputs, &config)) {
            return nullptr;
        }
        return new CUDAHyperConnection(backend, config);
    }
};

void registerCUDAHyperConnection() {
    static CUDAHyperConnectionCreator creator;
    static const bool registered = CUDABackend::addCreator(OpType_HyperConnection, &creator);
    (void)registered;
}
} // namespace CUDA
} // namespace MNN
#endif
