#include <riscv_vector.h>

void MNNTranspose16Bit_RVV(int16_t* dst, const int16_t* src, int32_t* dim) {
    const int w = dim[0];
    const int h = dim[1];
    const ptrdiff_t srcStride = dim[2];
    const ptrdiff_t dstStride = dim[3];

    // Finish adjacent source columns before moving to the next group of rows.
    for (int j = 0; j < w;) {
        size_t vl = __riscv_vsetvl_e16m2(w - j);
        for (int i = 0; i < h; ++i) {
            auto data = __riscv_vlse16_v_i16m2(src + j * srcStride + i, srcStride * 2, vl);
            __riscv_vse16_v_i16m2(dst + i * dstStride + j, data, vl);
        }
        j += vl;
    }
}
