//
//  MNNGemmInt8AddBiasScale_ARMV82_w4_Unit_FP16.S
//  MNN
//
//  Created by MNN on 2019/12/17.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#if defined(__aarch64__)
#include "MNNAsmGlobal.h"

.text
.align 5

.macro ADD_BIAS_FLOAT d0, d1, d2, d3, z0
    fadd \d0\().4s, \d0\().4s, \z0\().4s
    fadd \d1\().4s, \d1\().4s, \z0\().4s
    fadd \d2\().4s, \d2\().4s, \z0\().4s
    fadd \d3\().4s, \d3\().4s, \z0\().4s
.endm

.macro SET_BIAS d0, d1, d2, d3
    movi \d0\().16b, #0
    movi \d1\().16b, #0
    movi \d2\().16b, #0
    movi \d3\().16b, #0
.endm
.macro MLA_WEIGHTZERO d0, s0, s1, idx // idx for xKernelSum
    fmla \d0\().4s, \s1\().4s, \s0\().s[\idx]
.endm
// Process four rows at a time so even the 12-row tile can keep its SDOT results in registers.
// Match SME2's FP32 order: previous sum, weight offset, input bias, then the scaled dot.
.macro ACCUMULATE_4 d0, d1, d2, d3, scale, offset, row, channel, acc
    scvtf v4.4s, v\d0\().4s
    scvtf v5.4s, v\d1\().4s
    scvtf v6.4s, v\d2\().4s
    scvtf v7.4s, v\d3\().4s
    ldr q2, [x8, #\row]
    cbz x19, .LAcc4ZeroSum_\@
    ldp q\d0, q\d1, [x10, #\acc]
    ldp q\d2, q\d3, [x10, #(\acc + 32)]
    b .LAcc4ApplyWeightOffset_\@
.LAcc4ZeroSum_\@:
    SET_BIAS v\d0, v\d1, v\d2, v\d3
.LAcc4ApplyWeightOffset_\@:
    MLA_WEIGHTZERO v\d0, v2, \offset, 0
    MLA_WEIGHTZERO v\d1, v2, \offset, 1
    MLA_WEIGHTZERO v\d2, v2, \offset, 2
    MLA_WEIGHTZERO v\d3, v2, \offset, 3
    cbz x27, .LAcc4AddScaledDot_\@
    ldr q2, [x27, #\row]
    ldr q3, [x28, #\channel]
    MLA_WEIGHTZERO v\d0, v2, v3, 0
    MLA_WEIGHTZERO v\d1, v2, v3, 1
    MLA_WEIGHTZERO v\d2, v2, v3, 2
    MLA_WEIGHTZERO v\d3, v2, v3, 3
.LAcc4AddScaledDot_\@:
    ldr q2, [x24, #\row]
    fmul v3.4s, \scale\().4s, v2.s[0]
    fmla v\d0\().4s, v4.4s, v3.4s
    fmul v3.4s, \scale\().4s, v2.s[1]
    fmla v\d1\().4s, v5.4s, v3.4s
    fmul v3.4s, \scale\().4s, v2.s[2]
    fmla v\d2\().4s, v6.4s, v3.4s
    fmul v3.4s, \scale\().4s, v2.s[3]
    fmla v\d3\().4s, v7.4s, v3.4s
.endm

.macro ReLU_FP16 s0, s1, s2, s3, z0, z1 // z0:min z1:max
    fmin \s0\().8h, \s0\().8h, \z1\().8h
    fmin \s1\().8h, \s1\().8h, \z1\().8h
    fmin \s2\().8h, \s2\().8h, \z1\().8h
    fmin \s3\().8h, \s3\().8h, \z1\().8h
    fmax \s0\().8h, \s0\().8h, \z0\().8h
    fmax \s1\().8h, \s1\().8h, \z0\().8h
    fmax \s2\().8h, \s2\().8h, \z0\().8h
    fmax \s3\().8h, \s3\().8h, \z0\().8h
.endm

.macro Float32ToHalf s0, s1, s2, s3, d0, d1
    fcvtn \d0\().4h,  \s0\().4s
    fcvtn2 \d0\().8h, \s1\().4s
    fcvtn \d1\().4h,  \s2\().4s
    fcvtn2 \d1\().8h, \s3\().4s
.endm
.macro REVERT_INPUT_DEQUANT_BIAS rg0, rg1, rg2, rg3
mul \rg1, \rg2, \rg3
sub \rg0, \rg0, \rg1
.endm

.macro REVERT_WEIGHT_KERNEL_SUM rg0, rg1, rg2, rg3
mul \rg1, \rg2, \rg3 // blocknum * ocUp4 * sizeof(float)
sub \rg0, \rg0, \rg1, LSL #5 // revert weight kernel sum
.endm

asm_function MNNGemmInt8AddBiasScale_ARMV82_w4_Unit_FP16
/*
Mirror of QuanPostTreatParameters in source/backend/cpu/compute/Int8FunctionsOpt.h; keep in sync.
struct QuanPostTreatParameters {
    const float* scale;
    const float* biasFloat;
    int32_t maxValue;
    int32_t minValue;
    int32_t useInt8 = 1; // Save result as int8_t dataType; otherwise float32.
    float roundValuePos = 0.5f;
    float roundValueNeg = -0.5f;
    float* srcKernelSum;
    float* weightKernelSum;
    float* fp32minmax;
    ssize_t blockNum = 1;
    const int32_t* bias = nullptr;
    const float* inputScale = nullptr;
    const float* inputBias = nullptr;
    float* accumBuffer = nullptr;
    int32_t* indices = nullptr;
    int32_t weightQuantInfoMode = 0; // #112: 0 FP32 scale/offset, 1 FP16 scale/sourceBias.
};
*/

//void MNNGemmInt8AddBiasScale_ARMV82_w4_Unit_FP16(int8_t* dst, const int8_t* src, 
//    const int8_t* weight, size_t src_depth_quad, size_t dst_step, size_t dst_depth_quad,
// const QuanPostTreatParameters* parameters, size_t realDstCount);

//Auto: x0:dst, x1:src, x2:weight, x3:src_depth_quad, x4:dst_step
//x5:dst_depth_quad, x6: parameters, x7: realDstCount

//Load from x6: x9: bias, x8: xKernelSum, x23: fp32minmax
ldr x9, [x6, #8]

stp d14, d15, [sp, #(-16 * 12)]!
stp d12, d13, [sp, #(16 * 1)]
stp d10, d11, [sp, #(16 * 2)]
stp d8,  d9,  [sp, #(16 * 3)]
stp x21, x22, [sp, #(16 * 4)]
stp x19, x20, [sp, #(16 * 5)]
stp x23, x24, [sp, #(16 * 6)]
stp x25, x26, [sp, #(16 * 7)]
stp x27, x28, [sp, #(16 * 8)]

ldr w13, [x6, #112] // Metadata mode; keep it on the stack, x16/x17 are linker-scratch.
str w13, [sp, #(16 * 9)]

ldr x8, [x6, #40]  // srcKernelSum
ldr x28, [x6, #48] // weightKernelSum
ldr x24, [x6, #80]  // inputScale
ldr x27, [x6, #88]  // inputBias
ldr x10, [x6, #96]  // accumBuffer

ldr x23, [x6, #56]  // fp32minmax
ldr x26, [x6, #64]  // blockNum
lsl x22, x7, #2 // eDest * SRC_UNIT

cmp x27, #0
csel x25, xzr, x22, eq

TILE_12:
    cmp x7, #12
    blt TILE_8
    sub x4, x4, #128
    mov x12, x2
    mov x6, x0
    mov x14, x5
    mov x20, x9
    mov x15, x8 // input kernel sum
    mov x21, x24 // input dequant scale
L8LoopDz_TILE_12:
    mov x11, x1
    mov x19, #0
TILE12_BLOCKNUM:
    mov x13, x3
    movi v7.16b, #15

    SET_BIAS v8, v9, v10, v11
    SET_BIAS v12, v13, v14, v15
    SET_BIAS v16, v17, v18, v19
    SET_BIAS v20, v21, v22, v23
    SET_BIAS v24, v25, v26, v27
    SET_BIAS v28, v29, v30, v31

    L8LoopSz_TILE_12:
        ld1 {v5.16b}, [x12], #16 // weight
        ld1 {v0.16b, v1.16b, v2.16b}, [x11], x22 // src
        // int4->int8
        ushr v3.16b, v5.16b, #4
        and v4.16b, v5.16b, v7.16b

        .inst 0x4f80e068 // sdot v8.4s, v3.16b, v0.4b[0]
        .inst 0x4fa0e069 // sdot v9.4s, v3.16b, v0.4b[1]
        .inst 0x4f80e86a // sdot v10.4s, v3.16b, v0.4b[2]
        .inst 0x4fa0e86b // sdot v11.4s, v3.16b, v0.4b[3]

        .inst 0x4f81e06c // sdot v12.4s, v3.16b, v1.4b[0]
        .inst 0x4fa1e06d // sdot v13.4s, v3.16b, v1.4b[1]
        .inst 0x4f81e86e // sdot v14.4s, v3.16b, v1.4b[2]
        .inst 0x4fa1e86f // sdot v15.4s, v3.16b, v1.4b[3]

        .inst 0x4f82e070 // sdot v16.4s, v3.16b, v2.4b[0]
        .inst 0x4fa2e071 // sdot v17.4s, v3.16b, v2.4b[1]
        .inst 0x4f82e872 // sdot v18.4s, v3.16b, v2.4b[2]
        .inst 0x4fa2e873 // sdot v19.4s, v3.16b, v2.4b[3]
        .inst 0x4f80e094 // sdot v20.4s, v4.16b, v0.4b[0]
        .inst 0x4fa0e095 // sdot v21.4s, v4.16b, v0.4b[1]
        .inst 0x4f80e896 // sdot v22.4s, v4.16b, v0.4b[2]
        .inst 0x4fa0e897 // sdot v23.4s, v4.16b, v0.4b[3]

        .inst 0x4f81e098 // sdot v24.4s, v4.16b, v1.4b[0]
        .inst 0x4fa1e099 // sdot v25.4s, v4.16b, v1.4b[1]
        .inst 0x4f81e89a // sdot v26.4s, v4.16b, v1.4b[2]
        .inst 0x4fa1e89b // sdot v27.4s, v4.16b, v1.4b[3]
        subs x13, x13, #1
        .inst 0x4f82e09c // sdot v28.4s, v4.16b, v2.4b[0]
        .inst 0x4fa2e09d // sdot v29.4s, v4.16b, v2.4b[1]
        .inst 0x4f82e89e // sdot v30.4s, v4.16b, v2.4b[2]
        .inst 0x4fa2e89f // sdot v31.4s, v4.16b, v2.4b[3]
        bne L8LoopSz_TILE_12

    L8LoopSzEnd_TILE_12:

    L8Tile12Quan:
    ldr w13, [sp, #(16 * 9)] // x13 (lu counter) is dead here; reloaded per block.
    cmp w13, #1
    bne .LTile12MetadataFP32
    // Widen fp16 scale/sourceBias to the fp32 scale (v0/v1) and offset (v2/v3) layout,
    // then re-center the offset by -8*scale (originOffset=-8). fmul then fadd, not fma,
    // to bit-match the loader-time fold's separate rounding. v6/v7 are reloaded later.
    ld1 {v0.8h}, [x12], #16 // UNIT half scales
    fcvtl2 v1.4s, v0.8h
    fcvtl v0.4s, v0.4h
    ld1 {v2.8h}, [x12], #16 // UNIT half sourceBias (not final offsets)
    fcvtl2 v3.4s, v2.8h
    fcvtl v2.4s, v2.4h
    fmov v6.4s, #-8.0
    fmul v7.4s, v6.4s, v0.4s
    fmul v5.4s, v6.4s, v1.4s
    fadd v2.4s, v2.4s, v7.4s // sourceBias + (-8)*scale, separate rounding/signed zero
    fadd v3.4s, v3.4s, v5.4s
    b .LTile12MetadataReady
.LTile12MetadataFP32:
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x12], #64 // weight scale&bias
.LTile12MetadataReady:
    stp q1, q3, [sp, #160]
    mov v1.16b, v2.16b
    ACCUMULATE_4 8, 9, 10, 11, v0, v1, 0, 0, 0
    ACCUMULATE_4 12, 13, 14, 15, v0, v1, 16, 0, 64
    ACCUMULATE_4 16, 17, 18, 19, v0, v1, 32, 0, 128
    ldp q0, q1, [sp, #160]
    ACCUMULATE_4 20, 21, 22, 23, v0, v1, 0, 16, 192
    ACCUMULATE_4 24, 25, 26, 27, v0, v1, 16, 16, 256
    ACCUMULATE_4 28, 29, 30, 31, v0, v1, 32, 16, 320
    add x8, x8, x22
    add x24, x24, x25
    cbz x27, TILE12_L8_ACCUM_BUFFER
    add x27, x27, x25
    add x28, x28, #32

    TILE12_L8_ACCUM_BUFFER:
    add x19, x19, #1
    cmp x19, x26
    beq TILE12_POST
    st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x10], #64
    st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x10], #64
    st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x10], #64
    st1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x10], #64
    st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x10], #64
    st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x10]
    sub x10, x10, #320
    b TILE12_BLOCKNUM

    TILE12_POST:
    sub x14, x14, #1
    cbz x9, TILE12_CVT_FP16
    ld1 {v0.4s, v1.4s}, [x20], #32
    ADD_BIAS_FLOAT v8, v9, v10, v11, v0
    ADD_BIAS_FLOAT v12, v13, v14, v15, v0
    ADD_BIAS_FLOAT v16, v17, v18, v19, v0
    ADD_BIAS_FLOAT v20, v21, v22, v23, v1
    ADD_BIAS_FLOAT v24, v25, v26, v27, v1
    ADD_BIAS_FLOAT v28, v29, v30, v31, v1

    TILE12_CVT_FP16:
    Float32ToHalf v8, v20, v9, v21, v0, v1
    Float32ToHalf v10, v22, v11, v23, v2, v3
    Float32ToHalf v12, v24, v13, v25, v4, v5
    Float32ToHalf v14, v26, v15, v27, v6, v7
    Float32ToHalf v16, v28, v17, v29, v8, v9
    Float32ToHalf v18, v30, v19, v31, v10, v11
    cbz x23, TILE12_STORE
    ld1r {v24.8h}, [x23], #2 // f32 min
    ld1r {v25.8h}, [x23] // f32 max

    ReLU_FP16 v0, v1, v2, v3, v24, v25
    ReLU_FP16 v4, v5, v6, v7, v24, v25
    ReLU_FP16 v8, v9, v10, v11, v24, v25   
    sub x23, x23, #2

    TILE12_STORE:

    st1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x6], #64
    st1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x6], #64
    st1 {v8.8h, v9.8h, v10.8h, v11.8h}, [x6], x4
    L8Tile12LoopCheck:
    cbz x14, Tile12End
    mov x8, x15 // revert input kernel sum
    mov x24, x21 // revert input dequant scale
    cbz x27, L8LoopDz_TILE_12
    REVERT_INPUT_DEQUANT_BIAS x27, x19, x26, x22
    b L8LoopDz_TILE_12

Tile12End:

    add x0, x0, #192
    sub x7, x7, #12
    cbz x7, End
    add x1, x1, #48
    add x8, x15, #48
    add x24, x21, #48
    add x4, x4, #128 // revert x4

    cbz x27, TILE_8
    REVERT_INPUT_DEQUANT_BIAS x27, x19, x26, x22
    REVERT_WEIGHT_KERNEL_SUM x28, x14, x26, x5
    add x27, x27, #48

TILE_8:
    cmp x7, #8
    blt TILE_4
    sub x4, x4, #64
    mov x6, x0
    mov x12, x2
    mov x14, x5
    mov x20, x9 // bias
    mov x15, x8 // input kernel sum
    mov x21, x24 // input dequant scale

L8LoopDz_TILE_8:
    mov x11, x1
    mov x19, #0
TILE8_BLOCKNUM:
    mov x13, x3
    movi v7.16b, #15

    SET_BIAS v8, v9, v10, v11
    SET_BIAS v12, v13, v14, v15
    SET_BIAS v16, v17, v18, v19
    SET_BIAS v20, v21, v22, v23

    L8LoopSz_TILE_8:
        ld1 {v5.16b}, [x12], #16 // weight
        ld1 {v0.16b, v1.16b}, [x11], x22 // src
        // int4->int8
        ushr v3.16b, v5.16b, #4
        and v4.16b, v5.16b, v7.16b

        .inst 0x4f80e068 // sdot v8.4s, v3.16b, v0.4b[0]
        .inst 0x4fa0e069 // sdot v9.4s, v3.16b, v0.4b[1]
        .inst 0x4f80e86a // sdot v10.4s, v3.16b, v0.4b[2]
        .inst 0x4fa0e86b // sdot v11.4s, v3.16b, v0.4b[3]

        .inst 0x4f81e06c // sdot v12.4s, v3.16b, v1.4b[0]
        .inst 0x4fa1e06d // sdot v13.4s, v3.16b, v1.4b[1]
        .inst 0x4f81e86e // sdot v14.4s, v3.16b, v1.4b[2]
        .inst 0x4fa1e86f // sdot v15.4s, v3.16b, v1.4b[3]

        .inst 0x4f80e090 // sdot v16.4s, v4.16b, v0.4b[0]
        .inst 0x4fa0e091 // sdot v17.4s, v4.16b, v0.4b[1]
        .inst 0x4f80e892 // sdot v18.4s, v4.16b, v0.4b[2]
        .inst 0x4fa0e893 // sdot v19.4s, v4.16b, v0.4b[3]
        subs x13, x13, #1
        .inst 0x4f81e094 // sdot v20.4s, v4.16b, v1.4b[0]
        .inst 0x4fa1e095 // sdot v21.4s, v4.16b, v1.4b[1]
        .inst 0x4f81e896 // sdot v22.4s, v4.16b, v1.4b[2]
        .inst 0x4fa1e897 // sdot v23.4s, v4.16b, v1.4b[3]
        bne L8LoopSz_TILE_8

    L8LoopSzEnd_TILE_8:

    L8Tile8Quan:
    ldr w13, [sp, #(16 * 9)] // x13 (lu counter) is dead here; reloaded per block.
    cmp w13, #1
    bne .LTile8MetadataFP32
    // Widen fp16 scale/sourceBias to the fp32 scale (v0/v1) and offset (v24/v25) layout,
    // then re-center the offset by -8*scale (originOffset=-8). fmul then fadd, not fma,
    // to bit-match the loader-time fold's separate rounding. v6/v7 are dead here; the
    // kernel-sum load simply moves after the convergence label.
    ld1 {v0.8h}, [x12], #16 // UNIT half scales
    fcvtl2 v1.4s, v0.8h
    fcvtl v0.4s, v0.4h
    ld1 {v24.8h}, [x12], #16 // UNIT half sourceBias (not final offsets)
    fcvtl2 v25.4s, v24.8h
    fcvtl v24.4s, v24.4h
    fmov v6.4s, #-8.0
    fmul v7.4s, v6.4s, v0.4s
    fmul v3.4s, v6.4s, v1.4s
    fadd v24.4s, v24.4s, v7.4s // sourceBias + (-8)*scale, separate rounding/signed zero
    fadd v25.4s, v25.4s, v3.4s
    b .LTile8MetadataReady
.LTile8MetadataFP32:
    ld1 {v0.4s, v1.4s}, [x12], #32 // scale
    ld1 {v24.4s, v25.4s}, [x12], #32 // weight quan zeropoint
.LTile8MetadataReady:
    ACCUMULATE_4 8, 9, 10, 11, v0, v24, 0, 0, 0
    ACCUMULATE_4 12, 13, 14, 15, v0, v24, 16, 0, 64
    ACCUMULATE_4 16, 17, 18, 19, v1, v25, 0, 16, 128
    ACCUMULATE_4 20, 21, 22, 23, v1, v25, 16, 16, 192
    add x8, x8, x22
    add x24, x24, x25
    cbz x27, TILE8_L8_ACCUM_BUFFER
    add x27, x27, x25
    add x28, x28, #32

    TILE8_L8_ACCUM_BUFFER:
    add x19, x19, #1
    cmp x19, x26
    beq TILE8_POST
    st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x10], #64
    st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x10], #64
    st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x10], #64
    st1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x10]
    sub x10, x10, #192
    b TILE8_BLOCKNUM

    TILE8_POST:
    sub x14, x14, #1
    cbz x9, TILE8_CVT_FP16
    ld1 {v0.4s, v1.4s}, [x20], #32
    ADD_BIAS_FLOAT v8, v9, v10, v11, v0
    ADD_BIAS_FLOAT v12, v13, v14, v15, v0
    ADD_BIAS_FLOAT v16, v17, v18, v19, v1
    ADD_BIAS_FLOAT v20, v21, v22, v23, v1

    TILE8_CVT_FP16:
    Float32ToHalf v8, v16, v9, v17, v0, v1
    Float32ToHalf v10, v18, v11, v19, v2, v3
    Float32ToHalf v12, v20, v13, v21, v4, v5
    Float32ToHalf v14, v22, v15, v23, v6, v7
    cbz x23, TILE8_STORE
    ld1r {v24.8h}, [x23], #2 // f16 min
    ld1r {v25.8h}, [x23] // f16 max
    ReLU_FP16 v0, v1, v2, v3, v24, v25
    ReLU_FP16 v4, v5, v6, v7, v24, v25
    sub x23, x23, #2

    TILE8_STORE:
    st1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x6], #64
    st1 {v4.8h, v5.8h, v6.8h, v7.8h}, [x6], x4

    L8Tile8LoopCheck:
    cbz x14, Tile8End
    mov x8, x15 // revert input kernel sum
    mov x24, x21 // revert input dequant scale
    cbz x27, L8LoopDz_TILE_8
    REVERT_INPUT_DEQUANT_BIAS x27, x19, x26, x22
    b L8LoopDz_TILE_8

Tile8End:
    add x0, x0, #128
    sub x7, x7, #8
    cbz x7, End
    add x1, x1, #32
    add x8, x15, #32
    add x24, x21, #32
    add x4, x4, #64
    cbz x27, TILE_4
    REVERT_INPUT_DEQUANT_BIAS x27, x19, x26, x22
    REVERT_WEIGHT_KERNEL_SUM x28, x14, x26, x5
    add x27, x27, #32

TILE_4:
    movi v7.16b, #15
    cmp x7, #4
    blt TILE_1
    mov x6, x0
    mov x12, x2
    mov x14, x5
    mov x20, x9
    mov x15, x8 // input kernel sum
    mov x21, x24 // input dequant scale

L8LoopDz_TILE_4:
    mov x11, x1
    mov x19, #0
TILE4_BLOCKNUM:
    mov x13, x3
    SET_BIAS v8, v9, v10, v11
    SET_BIAS v12, v13, v14, v15

    L8LoopSz_TILE_4:
        ld1 {v5.16b}, [x12], #16 // weight
        ld1 {v0.16b}, [x11], x22 // src
        // int4->int8
        ushr v3.16b, v5.16b, #4
        and v4.16b, v5.16b, v7.16b

        .inst 0x4f80e068 // sdot v8.4s, v3.16b, v0.4b[0]
        .inst 0x4fa0e069 // sdot v9.4s, v3.16b, v0.4b[1]
        .inst 0x4f80e86a // sdot v10.4s, v3.16b, v0.4b[2]
        .inst 0x4fa0e86b // sdot v11.4s, v3.16b, v0.4b[3]

        subs x13, x13, #1
        .inst 0x4f80e08c // sdot v12.4s, v4.16b, v0.4b[0]
        .inst 0x4fa0e08d // sdot v13.4s, v4.16b, v0.4b[1]
        .inst 0x4f80e88e // sdot v14.4s, v4.16b, v0.4b[2]
        .inst 0x4fa0e88f // sdot v15.4s, v4.16b, v0.4b[3]
        bne L8LoopSz_TILE_4

    L8LoopSzEnd_TILE_4:

    L8Tile4Quan:
    ldr w13, [sp, #(16 * 9)] // x13 (lu counter) is dead here; reloaded per block.
    cmp w13, #1
    bne .LTile4MetadataFP32
    // Widen fp16 scale/sourceBias to the fp32 scale (v0/v1) and offset (v24/v25) layout,
    // then re-center the offset by -8*scale (originOffset=-8). fmul then fadd, not fma,
    // to bit-match the loader-time fold's separate rounding. v3/v5/v6 are dead here; v7
    // is the nibble mask, set once at TILE_4 entry and inherited by TILE_1. The
    // kernel-sum load simply moves after the convergence label.
    ld1 {v0.8h}, [x12], #16 // UNIT half scales
    fcvtl2 v1.4s, v0.8h
    fcvtl v0.4s, v0.4h
    ld1 {v24.8h}, [x12], #16 // UNIT half sourceBias (not final offsets)
    fcvtl2 v25.4s, v24.8h
    fcvtl v24.4s, v24.4h
    fmov v6.4s, #-8.0
    fmul v5.4s, v6.4s, v0.4s
    fmul v3.4s, v6.4s, v1.4s
    fadd v24.4s, v24.4s, v5.4s // sourceBias + (-8)*scale, separate rounding/signed zero
    fadd v25.4s, v25.4s, v3.4s
    b .LTile4MetadataReady
.LTile4MetadataFP32:
    ld1 {v0.4s, v1.4s}, [x12], #32 // scale
    ld1 {v24.4s, v25.4s}, [x12], #32 // weight quan zeropoint
.LTile4MetadataReady:
    ld1 {v2.4s}, [x8], x22 // x kernel sum
    ld1 {v4.4s}, [x24], x25
    // Preserve the dots while the offset and input bias FMAs update the running sum.
    scvtf v16.4s, v8.4s
    scvtf v17.4s, v9.4s
    scvtf v18.4s, v10.4s
    scvtf v19.4s, v11.4s
    scvtf v20.4s, v12.4s
    scvtf v21.4s, v13.4s
    scvtf v22.4s, v14.4s
    scvtf v23.4s, v15.4s
    cbnz x19, .LLoadSum4
    SET_BIAS v8, v9, v10, v11
    SET_BIAS v12, v13, v14, v15
    b TILE4_L8_MLA_TERM
.LLoadSum4:
    ldp q8, q9, [x10]
    ldp q10, q11, [x10, #32]
    ldp q12, q13, [x10, #64]
    ldp q14, q15, [x10, #96]
    TILE4_L8_MLA_TERM:
    MLA_WEIGHTZERO v8, v2, v24, 0 // tile:0, oc:0-3
    MLA_WEIGHTZERO v9, v2, v24, 1 // tile:1, oc:0-3
    MLA_WEIGHTZERO v10, v2, v24, 2 // tile:2, oc:0-3
    MLA_WEIGHTZERO v11, v2, v24, 3 // tile:3, oc:0-3
    MLA_WEIGHTZERO v12, v2, v25, 0 // tile:0, oc:4-7
    MLA_WEIGHTZERO v13, v2, v25, 1 // tile:1, oc:4-7
    MLA_WEIGHTZERO v14, v2, v25, 2 // tile:2, oc:4-7
    MLA_WEIGHTZERO v15, v2, v25, 3 // tile:3, oc:4-7

    cbz x27, TILE4_ADD_DSTV
    ld1 {v2.4s}, [x27], x25
    ld1 {v24.4s, v25.4s}, [x28], #32
    MLA_WEIGHTZERO v8, v2, v24, 0 // tile:0, oc:0-3
    MLA_WEIGHTZERO v9, v2, v24, 1 // tile:1, oc:0-3
    MLA_WEIGHTZERO v10, v2, v24, 2 // tile:2, oc:0-3
    MLA_WEIGHTZERO v11, v2, v24, 3 // tile:3, oc:0-3
    MLA_WEIGHTZERO v12, v2, v25, 0 // tile:0, oc:4-7
    MLA_WEIGHTZERO v13, v2, v25, 1 // tile:1, oc:4-7
    MLA_WEIGHTZERO v14, v2, v25, 2 // tile:2, oc:4-7
    MLA_WEIGHTZERO v15, v2, v25, 3 // tile:3, oc:4-7

    TILE4_ADD_DSTV:
    fmul v24.4s, v0.4s, v4.s[0]
    fmul v25.4s, v0.4s, v4.s[1]
    fmul v26.4s, v0.4s, v4.s[2]
    fmul v27.4s, v0.4s, v4.s[3]
    fmul v28.4s, v1.4s, v4.s[0]
    fmul v29.4s, v1.4s, v4.s[1]
    fmul v30.4s, v1.4s, v4.s[2]
    fmul v31.4s, v1.4s, v4.s[3]
    fmla v8.4s, v16.4s, v24.4s
    fmla v9.4s, v17.4s, v25.4s
    fmla v10.4s, v18.4s, v26.4s
    fmla v11.4s, v19.4s, v27.4s
    fmla v12.4s, v20.4s, v28.4s
    fmla v13.4s, v21.4s, v29.4s
    fmla v14.4s, v22.4s, v30.4s
    fmla v15.4s, v23.4s, v31.4s
    add x19, x19, #1
    cmp x19, x26
    beq TILE4_POST
    st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x10], #64
    st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x10]
    sub x10, x10, #64
    b TILE4_BLOCKNUM

    TILE4_POST:
    sub x14, x14, #1
    cbz x9, TILE4_CVT_FP16
    ld1 {v4.4s, v5.4s}, [x20], #32
    ADD_BIAS_FLOAT v8, v9, v10, v11, v4
    ADD_BIAS_FLOAT v12, v13, v14, v15, v5

    TILE4_CVT_FP16:
    Float32ToHalf v8, v12, v9, v13, v0, v1
    Float32ToHalf v10, v14, v11, v15, v2, v3
    cbz x23, TILE4_STORE
    ld1r {v24.8h}, [x23], #2 // f16 min
    ld1r {v25.8h}, [x23] // f16 max
    sub x23, x23, #2
    ReLU_FP16 v0, v1, v2, v3, v24, v25
    

    TILE4_STORE:
    st1 {v0.8h, v1.8h, v2.8h, v3.8h}, [x6], x4

    L8Tile4LoopCheck:
    cbz x14, Tile4End
    mov x8, x15
    mov x24, x21 // revert input dequant scale
    cbz x27, L8LoopDz_TILE_4
    REVERT_INPUT_DEQUANT_BIAS x27, x19, x26, x22
    b L8LoopDz_TILE_4

Tile4End:
    add x0, x0, #64
    sub x7, x7, #4
    cbz x7, End
    add x1, x1, #16
    add x8, x15, #16
    add x24, x21, #16
    cbz x27, TILE_4
    REVERT_INPUT_DEQUANT_BIAS x27, x19, x26, x22
    REVERT_WEIGHT_KERNEL_SUM x28, x14, x26, x5
    add x27, x27, #16
    b TILE_4

TILE_1:
    // Already execute: [movi v7.16b, #15] in TILE_4
    mov x6, x0
    mov x12, x2
    mov x14, x5
    mov x20, x9
    mov x15, x8 // input kernel sum
    mov x21, x24 // input dequant scale
L8LoopDz_TILE_1:
    mov x11, x1
    mov x19, #0
TILE1_BLOCKNUM:
    mov x13, x3

    movi v8.16b, #0
    movi v9.16b, #0

    cmp x22, #8
    bgt L8LoopSz_TILE_1_lu1
    cmp x13, #4
    blt L8LoopSz_TILE_1_lu1
    cmp x13, #8
    blt .LTile1InitLu4

    movi v30.16b, #0
    movi v31.16b, #0
    L8LoopSz_TILE_1_lu8:
        ld1 {v3.16b, v4.16b, v5.16b, v6.16b}, [x12], #64 // weight: hu=0,1,2,3,pack=0~7
        ld1 {v10.16b, v11.16b, v12.16b, v13.16b}, [x12], #64
        cmp x22, #4
        beq .LContiguous8
        // For two interleaved rows, load from the start of the pair even on the last iteration.
        cmp x7, #2
        b.eq .LFirstRow
        sub x11, x11, #4
        ld2 {v16.4s, v17.4s}, [x11], #32
        ld2 {v18.4s, v19.4s}, [x11], #32
        mov v0.16b, v17.16b
        mov v1.16b, v19.16b
        add x11, x11, #4
        b .LInputsReady
.LFirstRow:
        ld2 {v0.4s, v1.4s}, [x11], #32
        ld2 {v1.4s, v2.4s}, [x11], #32
        b .LInputsReady
.LContiguous8:
        ld1 {v0.4s, v1.4s}, [x11], #32 // src
.LInputsReady:

        sub x13, x13, #8
        // int4->int8
        ushr v14.16b, v3.16b, #4
        and v22.16b, v3.16b, v7.16b

        ushr v15.16b, v4.16b, #4
        and v23.16b, v4.16b, v7.16b

        ushr v18.16b, v5.16b, #4
        and v24.16b, v5.16b, v7.16b

        ushr v21.16b, v6.16b, #4
        and v25.16b, v6.16b, v7.16b

        ushr v16.16b, v10.16b, #4
        and v17.16b, v10.16b, v7.16b

        ushr v19.16b, v11.16b, #4
        and v20.16b, v11.16b, v7.16b

        ushr v26.16b, v12.16b, #4
        and v27.16b, v12.16b, v7.16b

        ushr v28.16b, v13.16b, #4
        and v29.16b, v13.16b, v7.16b

        cmp x13, #8
        .inst 0x4f80e1c8 // sdot v8.4s, v14.16b, v0.4b[0]
        .inst 0x4f80e2c9 // sdot v9.4s, v22.16b, v0.4b[0]
        .inst 0x4fa0e1fe // sdot v30.4s, v15.16b, v0.4b[1]
        .inst 0x4fa0e2ff // sdot v31.4s, v23.16b, v0.4b[1]
        .inst 0x4f80ea48 // sdot v8.4s, v18.16b, v0.4b[2]
        .inst 0x4f80eb09 // sdot v9.4s, v24.16b, v0.4b[2]
        .inst 0x4fa0eabe // sdot v30.4s, v21.16b, v0.4b[3]
        .inst 0x4fa0eb3f // sdot v31.4s, v25.16b, v0.4b[3]

        .inst 0x4f81e208 // sdot v8.4s, v16.16b, v1.4b[0]
        .inst 0x4f81e229 // sdot v9.4s, v17.16b, v1.4b[0]
        .inst 0x4fa1e27e // sdot v30.4s, v19.16b, v1.4b[1]
        .inst 0x4fa1e29f // sdot v31.4s, v20.16b, v1.4b[1]
        .inst 0x4f81eb48 // sdot v8.4s, v26.16b, v1.4b[2]
        .inst 0x4f81eb69 // sdot v9.4s, v27.16b, v1.4b[2]
        .inst 0x4fa1eb9e // sdot v30.4s, v28.16b, v1.4b[3]
        .inst 0x4fa1ebbf // sdot v31.4s, v29.16b, v1.4b[3]
        bge L8LoopSz_TILE_1_lu8
    add v8.4s, v8.4s, v30.4s
    add v9.4s, v9.4s, v31.4s

    cbz x13, L8LoopSzEnd_TILE_1
    cmp x13, #4
    blt L8LoopSz_TILE_1_lu1

.LTile1InitLu4:
    cmp x22, #4
    bne L8LoopSz_TILE_1_lu1
    movi v30.16b, #0
    movi v31.16b, #0
    L8LoopSz_TILE_1_lu4:
        ld1 {v3.16b, v4.16b, v5.16b, v6.16b}, [x12], #64 // weight: hu=0,1,2,3,pack=0~7
        ld1 {v0.4s}, [x11], #16 // src

        sub x13, x13, #4
        // int4->int8
        ushr v12.16b, v3.16b, #4
        and v22.16b, v3.16b, v7.16b

        ushr v15.16b, v4.16b, #4
        and v23.16b, v4.16b, v7.16b

        ushr v18.16b, v5.16b, #4
        and v24.16b, v5.16b, v7.16b

        ushr v21.16b, v6.16b, #4
        and v25.16b, v6.16b, v7.16b

        cmp x13, #4
        .inst 0x4f80e188 // sdot v8.4s, v12.16b, v0.4b[0]
        .inst 0x4f80e2c9 // sdot v9.4s, v22.16b, v0.4b[0]
        .inst 0x4fa0e1fe // sdot v30.4s, v15.16b, v0.4b[1]
        .inst 0x4fa0e2ff // sdot v31.4s, v23.16b, v0.4b[1]
        .inst 0x4f80ea48 // sdot v8.4s, v18.16b, v0.4b[2]
        .inst 0x4f80eb09 // sdot v9.4s, v24.16b, v0.4b[2]
        .inst 0x4fa0eabe // sdot v30.4s, v21.16b, v0.4b[3]
        .inst 0x4fa0eb3f // sdot v31.4s, v25.16b, v0.4b[3]
        bge L8LoopSz_TILE_1_lu4
    add v8.4s, v8.4s, v30.4s
    add v9.4s, v9.4s, v31.4s

    cbz x13, L8LoopSzEnd_TILE_1

    L8LoopSz_TILE_1_lu1:
        ld1 {v4.16b}, [x12], #16 // weight
        ld1 {v0.s}[0], [x11], x22 // src
        subs x13, x13, #1
        // int4->int8
        ushr v3.16b, v4.16b, #4
        and v12.16b, v4.16b, v7.16b

        .inst 0x4f80e068 // sdot v8.4s, v3.16b, v0.4b[0]
        .inst 0x4f80e189 // sdot v9.4s, v12.16b, v0.4b[0]
        bne L8LoopSz_TILE_1_lu1

    L8LoopSzEnd_TILE_1:

    L8Tile1Quan:
    ldr w13, [sp, #(16 * 9)] // x13 (dz counter) is dead here; reloaded per block.
    cmp w13, #1
    bne .LTile1MetadataFP32
    // Dot inputs are dead: v3/v5/v6 are scratch. Keep v8/v9 accumulators and v7 mask.
    // v0/v1 scales and v24/v25 offsets live through dequant; input scale/bias load later.
    // Clamp reloads at store; no new callee-saved registers or cross-block constants.
    ld1 {v3.8h}, [x12], #16 // UNIT half scales
    ld1 {v5.8h}, [x12], #16 // UNIT half sourceBias (not final offsets)
    fcvtl v0.4s, v3.4h
    fcvtl2 v1.4s, v3.8h
    fcvtl v24.4s, v5.4h
    fcvtl2 v25.4s, v5.8h
    fmov v6.4s, #-8.0
    fmul v3.4s, v6.4s, v0.4s
    fmul v5.4s, v6.4s, v1.4s
    fadd v24.4s, v24.4s, v3.4s // sourceBias + (-8)*scale, separate rounding/signed zero
    fadd v25.4s, v25.4s, v5.4s
    b .LTile1MetadataReady
.LTile1MetadataFP32:
    ld1 {v0.4s, v1.4s}, [x12], #32 // scale
    ld1 {v24.4s, v25.4s}, [x12], #32 // weight quan zeropoint
.LTile1MetadataReady:
    ld1 {v2.s}[0], [x8], x22 // x kernel sum
    ld1 {v4.s}[0], [x24], x25
    fmul v0.4s, v0.4s, v4.s[0]
    fmul v1.4s, v1.4s, v4.s[0]
    scvtf v10.4s, v8.4s
    scvtf v11.4s, v9.4s
    movi v8.16b, #0
    movi v9.16b, #0
    cbz x19, TILE1_L8_MLA_TERM
    ldp q8, q9, [x10]
    TILE1_L8_MLA_TERM:
    MLA_WEIGHTZERO v8, v2, v24, 0 // tile:0, oc:0-3
    MLA_WEIGHTZERO v9, v2, v25, 0 // tile:0, oc:4-7

    // SME2 applies the dot before input bias only for one- and two-row tiles.
    cmp x22, #8
    b.hi .LInputBias1
    fmla v8.4s, v10.4s, v0.4s
    fmla v9.4s, v11.4s, v1.4s
.LInputBias1:
    cbz x27, TILE1_ADD_DSTV
    ld1 {v2.s}[0], [x27], x25
    ld1 {v24.4s, v25.4s}, [x28], #32
    MLA_WEIGHTZERO v8, v2, v24, 0 // tile:0, oc:0-3
    MLA_WEIGHTZERO v9, v2, v25, 0 // tile:0, oc:4-7

    TILE1_ADD_DSTV:
    cmp x22, #8
    b.ls TILE1_L8_ACCUM_BUFFER
    fmla v8.4s, v10.4s, v0.4s
    fmla v9.4s, v11.4s, v1.4s

    TILE1_L8_ACCUM_BUFFER:
    add x19, x19, #1
    cmp x19, x26
    beq TILE1_POST
    st1 {v8.4s, v9.4s}, [x10]
    b TILE1_BLOCKNUM

    TILE1_POST:
    sub x14, x14, #1
    cbz x9, TILE1_CVT_FP16
    ld1 {v10.4s, v11.4s}, [x20], #32
    fadd v8.4s, v8.4s, v10.4s
    fadd v9.4s, v9.4s, v11.4s

    TILE1_CVT_FP16:
    fcvtn v0.4h, v8.4s
    fcvtn2 v0.8h, v9.4s
    cbz x23, TILE1_STORE
    ld1r {v24.8h}, [x23], #2 // f16 min
    ld1r {v25.8h}, [x23] // f16 max
    sub x23, x23, #2
    fmax v0.8h, v24.8h, v0.8h
    fmin v0.8h, v25.8h, v0.8h
    TILE1_STORE:
    st1 {v0.8h}, [x6], x4

    L8Tile1LoopCheck:
    cbz x14, Tile1End
    mov x8, x15
    mov x24, x21 // revert input dequant scale
    cbz x27, L8LoopDz_TILE_1
    REVERT_INPUT_DEQUANT_BIAS x27, x19, x26, x22
    b L8LoopDz_TILE_1
Tile1End:
    subs x7, x7, #1
    beq End

    add x0, x0, #16
    add x24, x21, #4
    add x1, x1, #4
    add x8, x15, #4
    cbz x27, TILE_1
    REVERT_INPUT_DEQUANT_BIAS x27, x19, x26, x22
    REVERT_WEIGHT_KERNEL_SUM x28, x14, x26, x5
    add x27, x27, #4
    b TILE_1

End:
ldp x27, x28, [sp, #(16 * 8)]
ldp x25, x26, [sp, #(16 * 7)]
ldp x23, x24, [sp, #(16 * 6)]
ldp x19, x20, [sp, #(16 * 5)]
ldp x21, x22, [sp, #(16 * 4)]
ldp d8,  d9,  [sp, #(16 * 3)]
ldp d10, d11, [sp, #(16 * 2)]
ldp d12, d13, [sp, #(16 * 1)]
ldp d14, d15, [sp], #(16 * 12)
ret

#endif // __aarch64__
