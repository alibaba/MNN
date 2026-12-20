//
//  MNNRMSNormWithGammaFP16.S
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#if defined(__aarch64__) && defined(MNN_SUPPORT_TRANSFORMER_FUSE)
#include "MNNAsmGlobal.h"

.text
.align 4

// x0: dst, x1: src, x2: gamma, w3: elements, s0: epsilon.
asm_function MNNRMSNormWithGammaFP16
    cbz w3, .LDone
    mov x4, x1
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    lsr w5, w3, #4
    cbz w5, .LSumRemain
.LSum16:
    ldp q16, q17, [x4], #32
    fcvtl2 v18.4s, v16.8h
    fcvtl2 v19.4s, v17.8h
    fcvtl v16.4s, v16.4h
    fcvtl v17.4s, v17.4h
    fmla v1.4s, v16.4s, v16.4s
    fmla v2.4s, v18.4s, v18.4s
    fmla v3.4s, v17.4s, v17.4s
    fmla v4.4s, v19.4s, v19.4s
    subs w5, w5, #1
    b.ne .LSum16
.LSumRemain:
    and w5, w3, #15
    fadd v1.4s, v1.4s, v2.4s
    fadd v3.4s, v3.4s, v4.4s
    fadd v1.4s, v1.4s, v3.4s
    lsr w6, w5, #2
    cbz w6, .LSumReduce
.LSum4:
    ldr d16, [x4], #8
    fcvtl v16.4s, v16.4h
    fmla v1.4s, v16.4s, v16.4s
    subs w6, w6, #1
    b.ne .LSum4
.LSumReduce:
    faddp v1.4s, v1.4s, v1.4s
    faddp s1, v1.2s
    ands w5, w5, #3
    b.eq .LScale
.LSum1:
    ldr h16, [x4], #2
    fcvt s16, h16
    fmadd s1, s16, s16, s1
    subs w5, w5, #1
    b.ne .LSum1
.LScale:
    ucvtf s2, w3
    fdiv s1, s1, s2
    fadd s1, s1, s0
    fsqrt s1, s1
    fmov s2, #1.0
    fdiv s1, s2, s1
    dup v1.4s, v1.s[0]
    // Match the ARM82 FP32-to-FP16 store's saturation to [-65504, 65504].
    mov w5, #0xe000
    movk w5, #0x477f, lsl #16
    dup v21.4s, w5
    fneg v22.4s, v21.4s

    lsr w5, w3, #3
    cbz w5, .LStoreRemain
.LStore8:
    ldr q16, [x1], #16
    ldr q17, [x2], #16
    fcvtl2 v18.4s, v16.8h
    fcvtl2 v19.4s, v17.8h
    fcvtl v16.4s, v16.4h
    fcvtl v17.4s, v17.4h
    fmul v16.4s, v16.4s, v1.4s
    fmul v18.4s, v18.4s, v1.4s
    fmul v16.4s, v16.4s, v17.4s
    fmul v18.4s, v18.4s, v19.4s
    fmax v16.4s, v16.4s, v22.4s
    fmax v18.4s, v18.4s, v22.4s
    fmin v16.4s, v16.4s, v21.4s
    fmin v18.4s, v18.4s, v21.4s
    fcvtn v20.4h, v16.4s
    fcvtn2 v20.8h, v18.4s
    str q20, [x0], #16
    subs w5, w5, #1
    b.ne .LStore8
.LStoreRemain:
    tbz w3, #2, .LStoreTail
    ldr d16, [x1], #8
    ldr d17, [x2], #8
    fcvtl v16.4s, v16.4h
    fcvtl v17.4s, v17.4h
    fmul v16.4s, v16.4s, v1.4s
    fmul v16.4s, v16.4s, v17.4s
    fmax v16.4s, v16.4s, v22.4s
    fmin v16.4s, v16.4s, v21.4s
    fcvtn v20.4h, v16.4s
    str d20, [x0], #8
.LStoreTail:
    ands w5, w3, #3
    b.eq .LDone
.LStore1:
    ldr h16, [x1], #2
    ldr h17, [x2], #2
    fcvt s16, h16
    fcvt s17, h17
    fmul s16, s16, s1
    fmul s16, s16, s17
    fmax s16, s16, s22
    fmin s16, s16, s21
    fcvt h20, s16
    str h20, [x0], #2
    subs w5, w5, #1
    b.ne .LStore1
.LDone:
    ret
#endif
