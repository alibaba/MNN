// Copyright © 2018, Alibaba Group Holding Limited
#ifndef MNN_CUDA_GEMM_W4A16_CUH
#define MNN_CUDA_GEMM_W4A16_CUH
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace MNN {
namespace CUDA {
class CUDASharedWorkspace;
struct W4A16Projection {
    const uint8_t* weights;
    const __half* scales;
    const __half* offsets;
    const __half* bias;
};
struct W4A16GateUp {
    W4A16Projection gate, up;
    const __half* silu;
};
// Two narrow projections sharing the input and using independent output buffers.
cudaError_t gemmW4A16NarrowPair(const __half* input, const W4A16Projection& first, const W4A16Projection& second,
                                __half* firstOutput, __half* secondOutput, int rows, int columns, int depth,
                                cudaStream_t stream = nullptr);
bool w4a16GateUpSupported(int sm, int rows, int columns, int depth);
cudaError_t gemmW4A16GateUp(const __half* input, const W4A16GateUp& pair, __half* output, int rows, int columns,
                            int depth, cudaStream_t stream = nullptr);
// Call on resize to verify the selected kernel and configure its shared memory before gemmW4A16.
bool w4a16Supported(int computeCapability, int rows, int columns, int depth, int numQg);
cudaError_t gemmW4A16(int computeCapability, const void* input, const uint8_t* weights, const void* scales,
                      const void* offsets, const void* bias, void* output, int rows, int columns, int depth,
                      float minValue, float maxValue, CUDASharedWorkspace* workspace, cudaStream_t stream = nullptr);
} // namespace CUDA
} // namespace MNN
#endif
