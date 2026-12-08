#pragma once
#include "GemmW4A8.cuh"
#include "HalfMath.cuh"
namespace MNN {
namespace CUDA {
namespace ExperimentalW4A8 {
__device__ __forceinline__ int4 expandedDot(uint4 a, unsigned lo, unsigned hi) {
    int4 d = {};
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(lo), "r"(hi));
    return d;
}
__device__ __forceinline__ half gateProduct(float g, float u, float bg, float bu) {
    return half(float(half(u + bu)) * float(halfSiluRounded(half(g + bg))));
}
} // namespace ExperimentalW4A8
} // namespace CUDA
} // namespace MNN
