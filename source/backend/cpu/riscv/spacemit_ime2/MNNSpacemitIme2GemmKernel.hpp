//
//  MNNSpacemitIme2GemmKernel.hpp
//  MNN
//
//  Copyright © 2026, Alibaba Group Holding Limited
//

#ifndef MNN_SPACEMIT_IME2_GEMM_KERNEL_HPP
#define MNN_SPACEMIT_IME2_GEMM_KERNEL_HPP

#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

namespace MNN {
namespace SpacemitIme2 {

// A[blocks][8][8], B[blocks][64][8], out[8][8][8]. One active depth
// per instruction preserves RVV's FP32 rounding after every product.
// Requires VLENB=128, FP16 mode, blocks > 0, and finite normal operands or zeros.
static inline void MNNSpacemitIme2GemmFp16_8x64(const uint16_t* a, const uint16_t* b, float* out, size_t blocks) {
    alignas(8) static constexpr uint64_t masks[] = {0x0101010101010101ULL, 0x0202020202020202ULL, 0x0404040404040404ULL,
                                                    0x0808080808080808ULL, 0x1010101010101010ULL, 0x2020202020202020ULL,
                                                    0x4040404040404040ULL, 0x8080808080808080ULL};
    asm volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        ".irp acc,16,18,20,22,24,26,28,30\n\t"
        "vmv.v.i v\\acc, 0\n\t"
        ".endr\n\t"
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "vmv.v.i v3, 0\n\t"
        "1:\n\t"
        "vle16.v v12, (%[a])\n\t"
        ".irp key,4,5,6,7,8,9,10,11\n\t"
        "vle16.v v\\key, (%[b])\n\t"
        "addi %[b], %[b], 128\n\t"
        ".endr\n\t"
        "mv t1, %[masks]\n\t"
        ".rept 8\n\t"
        "vlm.v v0, (t1)\n\t"
        "vmerge.vvm v2, v3, v12, v0\n\t"
        ".irp col,0,1,2,3,4,5,6,7\n\t"
        // smt.vfwmadot v(16 + 2*col), v2, v(4 + col)
        ".word 0x9e01402b | ((16 + 2 * \\col) << 7) | ((4 + \\col) << 20)\n\t"
        ".endr\n\t"
        "addi t1, t1, 8\n\t"
        ".endr\n\t"
        "addi %[a], %[a], 128\n\t"
        "addi %[blocks], %[blocks], -1\n\t"
        "bnez %[blocks], 1b\n\t"
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        ".irp acc,16,18,20,22,24,26,28,30\n\t"
        "vse32.v v\\acc, (%[out])\n\t"
        "addi %[out], %[out], 256\n\t"
        ".endr"
        : [a] "+&r"(a), [b] "+&r"(b), [out] "+&r"(out), [blocks] "+&r"(blocks)
        : [masks] "r"(masks)
        : "t0", "t1", "v0", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "vl", "vtype",
          "memory");
}

} // namespace SpacemitIme2
} // namespace MNN
#endif
