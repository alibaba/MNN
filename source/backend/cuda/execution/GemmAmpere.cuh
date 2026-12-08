// Copyright © 2018, Alibaba Group Holding Limited
#pragma once

#include <cuda_runtime.h>
#include <memory>

namespace MNN {
namespace CUDA {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
struct DenseProjection {
    const void* weight;
    const void* bias;
    void* output;
    int columns;
};

bool runDenseQkv(const void* input, const DenseProjection (&projections)[3], int rows, int depth, cudaStream_t stream);
bool runDenseGateUp(const void* input, const void* gate, const void* gateBias, const void* up, const void* upBias,
                    const void* siluTable, void* output, int rows, int columns, int depth, cudaStream_t stream);
#endif

class GemmAmpere {
public:
    GemmAmpere();
    ~GemmAmpere();
    bool initialize(const void* input, const void* weight, const void* bias, void* output,
                    int rows, int columns, int depth);
    bool run(cudaStream_t stream = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace CUDA
} // namespace MNN
