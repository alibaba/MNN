// Copyright © 2018, Alibaba Group Holding Limited
#ifndef MNN_CUDA_GEMM_W4A16_DOWN_CUH
#define MNN_CUDA_GEMM_W4A16_DOWN_CUH

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// The expanded B tile consists of two K=16 panels. Adjacent lanes deposit eight FP16 weights at a time.
__device__ __forceinline__ void loadDownWeights(half* dst, const uint8_t* weights, const half* scales,
                                                const half* offsets, int depth, int k) {
    const int row = threadIdx.x / 4, col = (threadIdx.x % 4) * 8;
    const int group = row * (depth / 64) + k / 64;
    const unsigned q = *reinterpret_cast<const unsigned*>(weights + (row * depth + k + col) / 2);
    const int index = ((col / 16) * 64 + row) * 24 + col % 16;
    *reinterpret_cast<uint4*>(dst + index) = w4ExpandEight(q, scales[group], offsets[group]);
}
#endif
#endif
