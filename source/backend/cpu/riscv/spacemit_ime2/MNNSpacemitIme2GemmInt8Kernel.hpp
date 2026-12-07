//
//  MNNSpacemitIme2GemmInt8Kernel.hpp
//  MNN
//
//  Copyright © 2026, Alibaba Group Holding Limited
//
#pragma once

#include <cstddef>
#include <cstdint>

namespace MNN {
namespace SpacemitIme2 {

// Same packed layout as gemmW8Packed8x8, with one row and a positive, even depth block count.
static inline void gemmW8Packed8x8SingleRow(const int8_t* a, const int8_t* b, int32_t* out, size_t blocks,
                                            size_t /*rows*/) {
    // Two depth quads fit into the unused rows and columns of a single IME tile.
    // Their four useful sums are at offsets 0..3 and 12..15 of the accumulator.
    size_t pairs = blocks / 2;
    asm volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vmv.v.i v16, 0\n\t"
        "vmv.v.i v20, 0\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "1:\n\t"
        "vle8.v v2, (%[a])\n\t"
        "vl1re8.v v8, (%[b])\n\t"
        ".word 0xe281382b\n\t" // smt.vmadot v16, v2, v8, i8
        "addi %[a], %[a], 32\n\t"
        "addi %[b], %[b], 128\n\t"
        "addi %[pairs], %[pairs], -1\n\t"
        "bnez %[pairs], 1b\n\t"
        "vsetivli zero, 4, e32, m2, tu, ma\n\t"
        "vslidedown.vi v18, v16, 12\n\t"
        "vadd.vv v20, v16, v18\n\t"
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vse32.v v20, (%[out])"
        : [a] "+&r"(a), [b] "+&r"(b), [pairs] "+&r"(pairs)
        : [out] "r"(out)
        : "t0", "v2", "v8", "v16", "v17", "v18", "v19", "v20", "v21", "vl", "vtype", "memory");
}

// A[blocks][rows][16], B[blocks][4][16], signed INT8. The leading rows x 4
// entries of row-major out[8][8] are valid. Requires A100, 1..8 rows and positive blocks.
static inline void gemmW8Packed8x8(const int8_t* a, const int8_t* b, int32_t* out, size_t blocks, size_t rows) {
    const size_t aStride = rows * 16;
    asm volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vmv.v.i v16, 0\n\t"
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "vmv.v.i v2, 0\n\t"
        "vmv.v.i v8, 0\n\t"
        "li t1, 64\n\t"
        "1:\n\t"
        "vsetvli t0, %[stride], e8, m1, tu, ma\n\t"
        "vle8.v v2, (%[a])\n\t"
        "vsetvli t0, t1, e8, m1, tu, ma\n\t"
        "vle8.v v8, (%[b])\n\t"
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        ".word 0xe281382b\n\t" // smt.vmadot v16, v2, v8, i8
        "add %[a], %[a], %[stride]\n\t"
        "addi %[b], %[b], 64\n\t"
        "addi %[blocks], %[blocks], -1\n\t"
        "bnez %[blocks], 1b\n\t"
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vse32.v v16, (%[out])"
        : [a] "+&r"(a), [b] "+&r"(b), [blocks] "+&r"(blocks)
        : [out] "r"(out), [stride] "r"(aStride)
        : "t0", "t1", "v2", "v8", "v16", "v17", "vl", "vtype", "memory");
}

} // namespace SpacemitIme2
} // namespace MNN
