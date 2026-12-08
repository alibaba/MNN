#pragma once
#include "GemmW4A8.cuh"
namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {
struct HeadPack {
    uint4* w;
    half2* meta;
};
struct HeadX {
    uint4 q[2];
    float2 ds;
};
__device__ __forceinline__ int headDot(uint4 w, HeadX a) {
    int d = 0;
    const unsigned *p = reinterpret_cast<const unsigned*>(&w), *x = reinterpret_cast<const unsigned*>(a.q);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        d = __dp4a(int(p[j] & 0x0f0f0f0f), int(x[j]), d);
        d = __dp4a(int((p[j] >> 4) & 0x0f0f0f0f), int(x[4 + j]), d);
    }
    return d;
}
} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
