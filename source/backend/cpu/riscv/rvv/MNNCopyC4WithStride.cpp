#include "MNNRvvC4Functions.hpp"
#include <riscv_vector.h>

extern "C" void MNNCopyC4WithStride(const float*, float*, size_t, size_t, size_t);

static inline void copyC4(const float* source, float* dest, ptrdiff_t srcStride, ptrdiff_t dstStride, ptrdiff_t count) {
    // Each C4 group is contiguous even when consecutive groups are not.
    const size_t vl = __riscv_vsetvl_e32m1(4);
    for (ptrdiff_t i = 0; i < count; ++i) {
        auto data = __riscv_vle32_v_f32m1(source + i * srcStride, vl);
        __riscv_vse32_v_f32m1(dest + i * dstStride, data, vl);
    }
}

void MNNBlitC4_RVV(uint8_t* dst, const uint8_t* src, int size, int stride, int ds) {
    // Raster strides are signed and count C4 groups.
    copyC4((const float*)src, (float*)dst, (ptrdiff_t)stride * 4, (ptrdiff_t)ds * 4, size);
}

void MNNCopyC4WithStride_RVV(const float* source, float* dest, size_t srcStride, size_t dstStride, size_t count) {
    if (srcStride == 4 && dstStride == 4) {
        for (size_t i = 0; i < count * 4;) {
            size_t vl = __riscv_vsetvl_e32m8(count * 4 - i);
            auto data = __riscv_vle32_v_f32m8(source + i, vl);
            __riscv_vse32_v_f32m8(dest + i, data, vl);
            i += vl;
        }
        return;
    }

    // Misaligned strided vectors can be slower than the scalar copy.
    if ((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(dest)) & 15) {
        MNNCopyC4WithStride(source, dest, srcStride, dstStride, count);
        return;
    }

    copyC4(source, dest, srcStride, dstStride, count);
}
