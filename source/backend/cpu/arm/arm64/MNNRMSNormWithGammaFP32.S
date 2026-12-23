//
//  MNNRMSNormWithGammaFP32.S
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
asm_function MNNRMSNormWithGammaFP32
    cbz w3, .LDone
    mov x4, x1
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    lsr w5, w3, #4
    cbz w5, .LSumRemain
.LSum16:
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x4], #64
    fmla v1.4s, v16.4s, v16.4s
    fmla v2.4s, v17.4s, v17.4s
    fmla v3.4s, v18.4s, v18.4s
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
    ldr q16, [x4], #16
    fmla v1.4s, v16.4s, v16.4s
    subs w6, w6, #1
    b.ne .LSum4
.LSumReduce:
    faddp v1.4s, v1.4s, v1.4s
    faddp s1, v1.2s
    ands w5, w5, #3
    b.eq .LScale
.LSum1:
    ldr s16, [x4], #4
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

    lsr w5, w3, #4
    cbz w5, .LStoreRemain
.LStore16:
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x1], #64
    ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x2], #64
    fmul v16.4s, v16.4s, v1.4s
    fmul v17.4s, v17.4s, v1.4s
    fmul v18.4s, v18.4s, v1.4s
    fmul v19.4s, v19.4s, v1.4s
    fmul v16.4s, v16.4s, v20.4s
    fmul v17.4s, v17.4s, v21.4s
    fmul v18.4s, v18.4s, v22.4s
    fmul v19.4s, v19.4s, v23.4s
    st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x0], #64
    subs w5, w5, #1
    b.ne .LStore16
.LStoreRemain:
    and w5, w3, #15
    lsr w6, w5, #2
    cbz w6, .LStoreTail
.LStore4:
    ldr q16, [x1], #16
    ldr q17, [x2], #16
    fmul v16.4s, v16.4s, v1.4s
    fmul v16.4s, v16.4s, v17.4s
    str q16, [x0], #16
    subs w6, w6, #1
    b.ne .LStore4
.LStoreTail:
    ands w5, w5, #3
    b.eq .LDone
.LStore1:
    ldr s16, [x1], #4
    ldr s17, [x2], #4
    fmul s16, s16, s1
    fmul s16, s16, s17
    str s16, [x0], #4
    subs w5, w5, #1
    b.ne .LStore1
.LDone:
    ret
#endif
