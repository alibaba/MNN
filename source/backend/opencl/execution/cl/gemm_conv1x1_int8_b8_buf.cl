#ifdef MNN_SUPPORT_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

#define GLOBAL_SIZE_DIM2 \
    __private int global_size_dim0, __private int global_size_dim1,

#define UNIFORM_BOUNDRY_CHECK(index0, index1) \
    if(index0 >= global_size_dim0 || index1 >= global_size_dim1) { \
        return; \
    }
__constant sampler_t SAMPLER = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;

#ifdef USE_IMAGE1D_INPUT
#ifdef MNN_SUPPORT_FP16
#define RI_F(i, coord) read_imageh(i, coord)
#else
#define RI_F(i, coord) read_imagef(i, coord)
#endif
#define LOAD_INPUT4(offset) CONVERT_COMPUTE_FLOAT4(RI_F(input, (offset) >> 2))
#define LOAD_INPUT16(offset) (COMPUTE_FLOAT16)(LOAD_INPUT4(offset), LOAD_INPUT4((offset) + 4), LOAD_INPUT4((offset) + 8), LOAD_INPUT4((offset) + 12))
#else
#define LOAD_INPUT4(offset) CONVERT_COMPUTE_FLOAT4(vload4(0, input + (offset)))
#define LOAD_INPUT16(offset) CONVERT_COMPUTE_FLOAT16(vload16(0, input + (offset)))
#endif

__kernel void gemm_b8_c8_int8_buf(GLOBAL_SIZE_DIM2
#ifdef USE_IMAGE1D_INPUT
                        __read_only image1d_buffer_t input,
#else
                        __global const FLOAT* input,
#endif
#ifdef USE_IMAGE
                        __read_only image2d_t weight,
#else
                        __global const char *weight,
#endif
                        __global const FLOAT *dequantScaleOffset,
                        __global const FLOAT *bias,
                        __global FLOAT* output,
                        __private const int bhw,
                        __private const int dstChannelAlign,
                        __private const int srcChannelAlign,
                        __private const int blockNum,
                        __private const int blockDim,
                        __private const float coef) {
    const int x = get_global_id(0); // b/8
    const int y = get_global_id(1); // c/8

    UNIFORM_BOUNDRY_CHECK(x, y);

    const int out_b_idx = x << 3;
    const int out_c_idx = y << 1;

    COMPUTE_FLOAT8 out0 = CONVERT_COMPUTE_FLOAT8(vload8(0, bias + (out_c_idx << 2)));
    COMPUTE_FLOAT8 out1 = out0;
    COMPUTE_FLOAT8 out2 = out0;
    COMPUTE_FLOAT8 out3 = out0;
    COMPUTE_FLOAT8 out4 = out0;
    COMPUTE_FLOAT8 out5 = out0;
    COMPUTE_FLOAT8 out6 = out0;
    COMPUTE_FLOAT8 out7 = out0;

    const int bhw4 = bhw << 2;
    const int input_offset = out_b_idx * 4;
    int out_offset = out_c_idx * bhw4 + out_b_idx * 4;
#ifndef USE_IMAGE
    const int weight_offset = y * srcChannelAlign * 8;
#endif
    const int loop = (blockDim + 4 - 1) / 4;
#if INPUT_CHANNEL_LEAVES_NUM != 0
    const int loop_end = max(loop - 1, 0);
#else
    const int loop_end = loop;
#endif

#if INPUT_BATCH_LEAVES_NUM != 0
    if (out_b_idx + 7 >= bhw) {
        for (int i = 0; i < blockNum; i++) {
            COMPUTE_FLOAT16 scale, offset;
            {
                #ifdef ASYMMETRIC
                COMPUTE_FLOAT16 scaleOffset = CONVERT_COMPUTE_FLOAT16(convert_float16(vload16(0, dequantScaleOffset + (out_c_idx << 3) + i * dstChannelAlign * 2)) / coef);
                scale = (COMPUTE_FLOAT16)(scaleOffset.s02468ace, scaleOffset.s02468ace);
                offset = (COMPUTE_FLOAT16)(scaleOffset.s13579bdf, scaleOffset.s13579bdf);
                #else
                scale.s01234567 = CONVERT_COMPUTE_FLOAT8(convert_float8(vload8(0, dequantScaleOffset + (out_c_idx << 2) + i * dstChannelAlign)) / coef);
                scale.s89abcdef = scale.s01234567;
                offset = 0;
                #endif
            }
            for (int j = 0; j < loop_end; j++) {
                int k = i * loop + j;
                int k2 = k << 1;
                #ifdef USE_IMAGE
                COMPUTE_FLOAT16 wei0 = CONVERT_COMPUTE_FLOAT16(as_char16(read_imagei(weight, SAMPLER, (int2)(k2, y)))) * scale + offset;
                COMPUTE_FLOAT16 wei1 = CONVERT_COMPUTE_FLOAT16(as_char16(read_imagei(weight, SAMPLER, (int2)(k2 + 1, y)))) * scale + offset;
                #else
                COMPUTE_FLOAT16 wei0 = CONVERT_COMPUTE_FLOAT16(vload16(k2, weight + weight_offset)) * scale + offset;
                COMPUTE_FLOAT16 wei1 = CONVERT_COMPUTE_FLOAT16(vload16(k2 + 1, weight + weight_offset)) * scale + offset;
                #endif
                COMPUTE_FLOAT4 in0 = LOAD_INPUT4(input_offset + k * bhw4);
                #if INPUT_BATCH_LEAVES_NUM >= 2
                COMPUTE_FLOAT4 in1 = LOAD_INPUT4(input_offset + k * bhw4 + 4);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 3
                COMPUTE_FLOAT4 in2 = LOAD_INPUT4(input_offset + k * bhw4 + 8);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 4
                COMPUTE_FLOAT4 in3 = LOAD_INPUT4(input_offset + k * bhw4 + 12);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 5
                COMPUTE_FLOAT4 in4 = LOAD_INPUT4(input_offset + k * bhw4 + 16);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 6
                COMPUTE_FLOAT4 in5 = LOAD_INPUT4(input_offset + k * bhw4 + 20);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 7
                COMPUTE_FLOAT4 in6 = LOAD_INPUT4(input_offset + k * bhw4 + 24);
                #endif
                out0 = mad((COMPUTE_FLOAT8)in0.s0, wei0.s01234567, out0);
                out0 = mad((COMPUTE_FLOAT8)in0.s1, wei0.s89abcdef, out0);
                out0 = mad((COMPUTE_FLOAT8)in0.s2, wei1.s01234567, out0);
                out0 = mad((COMPUTE_FLOAT8)in0.s3, wei1.s89abcdef, out0);
                #if INPUT_BATCH_LEAVES_NUM >= 2
                out1 = mad((COMPUTE_FLOAT8)in1.s0, wei0.s01234567, out1);
                out1 = mad((COMPUTE_FLOAT8)in1.s1, wei0.s89abcdef, out1);
                out1 = mad((COMPUTE_FLOAT8)in1.s2, wei1.s01234567, out1);
                out1 = mad((COMPUTE_FLOAT8)in1.s3, wei1.s89abcdef, out1);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 3
                out2 = mad((COMPUTE_FLOAT8)in2.s0, wei0.s01234567, out2);
                out2 = mad((COMPUTE_FLOAT8)in2.s1, wei0.s89abcdef, out2);
                out2 = mad((COMPUTE_FLOAT8)in2.s2, wei1.s01234567, out2);
                out2 = mad((COMPUTE_FLOAT8)in2.s3, wei1.s89abcdef, out2);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 4
                out3 = mad((COMPUTE_FLOAT8)in3.s0, wei0.s01234567, out3);
                out3 = mad((COMPUTE_FLOAT8)in3.s1, wei0.s89abcdef, out3);
                out3 = mad((COMPUTE_FLOAT8)in3.s2, wei1.s01234567, out3);
                out3 = mad((COMPUTE_FLOAT8)in3.s3, wei1.s89abcdef, out3);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 5
                out4 = mad((COMPUTE_FLOAT8)in4.s0, wei0.s01234567, out4);
                out4 = mad((COMPUTE_FLOAT8)in4.s1, wei0.s89abcdef, out4);
                out4 = mad((COMPUTE_FLOAT8)in4.s2, wei1.s01234567, out4);
                out4 = mad((COMPUTE_FLOAT8)in4.s3, wei1.s89abcdef, out4);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 6
                out5 = mad((COMPUTE_FLOAT8)in5.s0, wei0.s01234567, out5);
                out5 = mad((COMPUTE_FLOAT8)in5.s1, wei0.s89abcdef, out5);
                out5 = mad((COMPUTE_FLOAT8)in5.s2, wei1.s01234567, out5);
                out5 = mad((COMPUTE_FLOAT8)in5.s3, wei1.s89abcdef, out5);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 7
                out6 = mad((COMPUTE_FLOAT8)in6.s0, wei0.s01234567, out6);
                out6 = mad((COMPUTE_FLOAT8)in6.s1, wei0.s89abcdef, out6);
                out6 = mad((COMPUTE_FLOAT8)in6.s2, wei1.s01234567, out6);
                out6 = mad((COMPUTE_FLOAT8)in6.s3, wei1.s89abcdef, out6);
                #endif
            }
            #if INPUT_CHANNEL_LEAVES_NUM != 0
            {
                int k = i * loop + loop_end;
                int k2 = k << 1;
                #ifdef USE_IMAGE
                COMPUTE_FLOAT16 wei0 = CONVERT_COMPUTE_FLOAT16(as_char16(read_imagei(weight, SAMPLER, (int2)(k2, y)))) * scale + offset;
                COMPUTE_FLOAT16 wei1 = CONVERT_COMPUTE_FLOAT16(as_char16(read_imagei(weight, SAMPLER, (int2)(k2 + 1, y)))) * scale + offset;
                #else
                COMPUTE_FLOAT16 wei0 = CONVERT_COMPUTE_FLOAT16(vload16(k2, weight + weight_offset)) * scale + offset;
                COMPUTE_FLOAT16 wei1 = CONVERT_COMPUTE_FLOAT16(vload16(k2 + 1, weight + weight_offset)) * scale + offset;
                #endif
                COMPUTE_FLOAT4 in0 = LOAD_INPUT4(input_offset + k * bhw4);
                #if INPUT_BATCH_LEAVES_NUM >= 2
                COMPUTE_FLOAT4 in1 = LOAD_INPUT4(input_offset + k * bhw4 + 4);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 3
                COMPUTE_FLOAT4 in2 = LOAD_INPUT4(input_offset + k * bhw4 + 8);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 4
                COMPUTE_FLOAT4 in3 = LOAD_INPUT4(input_offset + k * bhw4 + 12);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 5
                COMPUTE_FLOAT4 in4 = LOAD_INPUT4(input_offset + k * bhw4 + 16);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 6
                COMPUTE_FLOAT4 in5 = LOAD_INPUT4(input_offset + k * bhw4 + 20);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 7
                COMPUTE_FLOAT4 in6 = LOAD_INPUT4(input_offset + k * bhw4 + 24);
                #endif
                out0 = mad((COMPUTE_FLOAT8)in0.s0, wei0.s01234567, out0);
                #if INPUT_BATCH_LEAVES_NUM >= 2
                out1 = mad((COMPUTE_FLOAT8)in1.s0, wei0.s01234567, out1);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 3
                out2 = mad((COMPUTE_FLOAT8)in2.s0, wei0.s01234567, out2);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 4
                out3 = mad((COMPUTE_FLOAT8)in3.s0, wei0.s01234567, out3);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 5
                out4 = mad((COMPUTE_FLOAT8)in4.s0, wei0.s01234567, out4);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 6
                out5 = mad((COMPUTE_FLOAT8)in5.s0, wei0.s01234567, out5);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 7
                out6 = mad((COMPUTE_FLOAT8)in6.s0, wei0.s01234567, out6);
                #endif
                #if INPUT_CHANNEL_LEAVES_NUM >= 2
                out0 = mad((COMPUTE_FLOAT8)in0.s1, wei0.s89abcdef, out0);
                #if INPUT_BATCH_LEAVES_NUM >= 2
                out1 = mad((COMPUTE_FLOAT8)in1.s1, wei0.s89abcdef, out1);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 3
                out2 = mad((COMPUTE_FLOAT8)in2.s1, wei0.s89abcdef, out2);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 4
                out3 = mad((COMPUTE_FLOAT8)in3.s1, wei0.s89abcdef, out3);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 5
                out4 = mad((COMPUTE_FLOAT8)in4.s1, wei0.s89abcdef, out4);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 6
                out5 = mad((COMPUTE_FLOAT8)in5.s1, wei0.s89abcdef, out5);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 7
                out6 = mad((COMPUTE_FLOAT8)in6.s1, wei0.s89abcdef, out6);
                #endif
                #endif
                #if INPUT_CHANNEL_LEAVES_NUM >= 3
                out0 = mad((COMPUTE_FLOAT8)in0.s2, wei1.s01234567, out0);
                #if INPUT_BATCH_LEAVES_NUM >= 2
                out1 = mad((COMPUTE_FLOAT8)in1.s2, wei1.s01234567, out1);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 3
                out2 = mad((COMPUTE_FLOAT8)in2.s2, wei1.s01234567, out2);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 4
                out3 = mad((COMPUTE_FLOAT8)in3.s2, wei1.s01234567, out3);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 5
                out4 = mad((COMPUTE_FLOAT8)in4.s2, wei1.s01234567, out4);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 6
                out5 = mad((COMPUTE_FLOAT8)in5.s2, wei1.s01234567, out5);
                #endif
                #if INPUT_BATCH_LEAVES_NUM >= 7
                out6 = mad((COMPUTE_FLOAT8)in6.s2, wei1.s01234567, out6);
                #endif
                #endif
            }
            #endif
        }
    } else {
#endif
    for (int i = 0; i < blockNum; i++) {
        COMPUTE_FLOAT16 scale, offset;
        {
            #ifdef ASYMMETRIC
            COMPUTE_FLOAT16 scaleOffset = CONVERT_COMPUTE_FLOAT16(convert_float16(vload16(0, dequantScaleOffset + (out_c_idx << 3) + i * dstChannelAlign * 2)) / coef);
            scale = (COMPUTE_FLOAT16)(scaleOffset.s02468ace, scaleOffset.s02468ace);
            offset = (COMPUTE_FLOAT16)(scaleOffset.s13579bdf, scaleOffset.s13579bdf);
            #else
            scale.s01234567 = CONVERT_COMPUTE_FLOAT8(convert_float8(vload8(0, dequantScaleOffset + (out_c_idx << 2) + i * dstChannelAlign)) / coef);
            scale.s89abcdef = scale.s01234567;
            offset = 0;
            #endif
        }
        for (int j = 0; j < loop_end; j++) {
            int k = i * loop + j;
            int k2 = k << 1;
            COMPUTE_FLOAT16 in_lo = LOAD_INPUT16(input_offset + k * bhw4);
            COMPUTE_FLOAT16 in_hi = LOAD_INPUT16(input_offset + k * bhw4 + 16);
            #ifdef USE_IMAGE
            COMPUTE_FLOAT16 wei0 = CONVERT_COMPUTE_FLOAT16(as_char16(read_imagei(weight, SAMPLER, (int2)(k2, y)))) * scale + offset;
            COMPUTE_FLOAT16 wei1 = CONVERT_COMPUTE_FLOAT16(as_char16(read_imagei(weight, SAMPLER, (int2)(k2 + 1, y)))) * scale + offset;
            #else
            COMPUTE_FLOAT16 wei0 = CONVERT_COMPUTE_FLOAT16(vload16(k2, weight + weight_offset)) * scale + offset;
            COMPUTE_FLOAT16 wei1 = CONVERT_COMPUTE_FLOAT16(vload16(k2 + 1, weight + weight_offset)) * scale + offset;
            #endif
            out0 = mad((COMPUTE_FLOAT8)in_lo.s0, wei0.s01234567, out0);
            out1 = mad((COMPUTE_FLOAT8)in_lo.s4, wei0.s01234567, out1);
            out2 = mad((COMPUTE_FLOAT8)in_lo.s8, wei0.s01234567, out2);
            out3 = mad((COMPUTE_FLOAT8)in_lo.sc, wei0.s01234567, out3);
            out4 = mad((COMPUTE_FLOAT8)in_hi.s0, wei0.s01234567, out4);
            out5 = mad((COMPUTE_FLOAT8)in_hi.s4, wei0.s01234567, out5);
            out6 = mad((COMPUTE_FLOAT8)in_hi.s8, wei0.s01234567, out6);
            out7 = mad((COMPUTE_FLOAT8)in_hi.sc, wei0.s01234567, out7);

            out0 = mad((COMPUTE_FLOAT8)in_lo.s1, wei0.s89abcdef, out0);
            out1 = mad((COMPUTE_FLOAT8)in_lo.s5, wei0.s89abcdef, out1);
            out2 = mad((COMPUTE_FLOAT8)in_lo.s9, wei0.s89abcdef, out2);
            out3 = mad((COMPUTE_FLOAT8)in_lo.sd, wei0.s89abcdef, out3);
            out4 = mad((COMPUTE_FLOAT8)in_hi.s1, wei0.s89abcdef, out4);
            out5 = mad((COMPUTE_FLOAT8)in_hi.s5, wei0.s89abcdef, out5);
            out6 = mad((COMPUTE_FLOAT8)in_hi.s9, wei0.s89abcdef, out6);
            out7 = mad((COMPUTE_FLOAT8)in_hi.sd, wei0.s89abcdef, out7);

            out0 = mad((COMPUTE_FLOAT8)in_lo.s2, wei1.s01234567, out0);
            out1 = mad((COMPUTE_FLOAT8)in_lo.s6, wei1.s01234567, out1);
            out2 = mad((COMPUTE_FLOAT8)in_lo.sa, wei1.s01234567, out2);
            out3 = mad((COMPUTE_FLOAT8)in_lo.se, wei1.s01234567, out3);
            out4 = mad((COMPUTE_FLOAT8)in_hi.s2, wei1.s01234567, out4);
            out5 = mad((COMPUTE_FLOAT8)in_hi.s6, wei1.s01234567, out5);
            out6 = mad((COMPUTE_FLOAT8)in_hi.sa, wei1.s01234567, out6);
            out7 = mad((COMPUTE_FLOAT8)in_hi.se, wei1.s01234567, out7);

            out0 = mad((COMPUTE_FLOAT8)in_lo.s3, wei1.s89abcdef, out0);
            out1 = mad((COMPUTE_FLOAT8)in_lo.s7, wei1.s89abcdef, out1);
            out2 = mad((COMPUTE_FLOAT8)in_lo.sb, wei1.s89abcdef, out2);
            out3 = mad((COMPUTE_FLOAT8)in_lo.sf, wei1.s89abcdef, out3);
            out4 = mad((COMPUTE_FLOAT8)in_hi.s3, wei1.s89abcdef, out4);
            out5 = mad((COMPUTE_FLOAT8)in_hi.s7, wei1.s89abcdef, out5);
            out6 = mad((COMPUTE_FLOAT8)in_hi.sb, wei1.s89abcdef, out6);
            out7 = mad((COMPUTE_FLOAT8)in_hi.sf, wei1.s89abcdef, out7);
        }
        #if INPUT_CHANNEL_LEAVES_NUM != 0
        {
            int k = i * loop + loop_end;
            int k2 = k << 1;
            COMPUTE_FLOAT16 in_lo = LOAD_INPUT16(input_offset + k * bhw4);
            COMPUTE_FLOAT16 in_hi = LOAD_INPUT16(input_offset + k * bhw4 + 16);
            #ifdef USE_IMAGE
            COMPUTE_FLOAT16 wei0 = CONVERT_COMPUTE_FLOAT16(as_char16(read_imagei(weight, SAMPLER, (int2)(k2, y)))) * scale + offset;
            COMPUTE_FLOAT16 wei1 = CONVERT_COMPUTE_FLOAT16(as_char16(read_imagei(weight, SAMPLER, (int2)(k2 + 1, y)))) * scale + offset;
            #else
            COMPUTE_FLOAT16 wei0 = CONVERT_COMPUTE_FLOAT16(vload16(k2, weight + weight_offset)) * scale + offset;
            COMPUTE_FLOAT16 wei1 = CONVERT_COMPUTE_FLOAT16(vload16(k2 + 1, weight + weight_offset)) * scale + offset;
            #endif
            out0 = mad((COMPUTE_FLOAT8)in_lo.s0, wei0.s01234567, out0);
            out1 = mad((COMPUTE_FLOAT8)in_lo.s4, wei0.s01234567, out1);
            out2 = mad((COMPUTE_FLOAT8)in_lo.s8, wei0.s01234567, out2);
            out3 = mad((COMPUTE_FLOAT8)in_lo.sc, wei0.s01234567, out3);
            out4 = mad((COMPUTE_FLOAT8)in_hi.s0, wei0.s01234567, out4);
            out5 = mad((COMPUTE_FLOAT8)in_hi.s4, wei0.s01234567, out5);
            out6 = mad((COMPUTE_FLOAT8)in_hi.s8, wei0.s01234567, out6);
            out7 = mad((COMPUTE_FLOAT8)in_hi.sc, wei0.s01234567, out7);
            #if INPUT_CHANNEL_LEAVES_NUM >= 2
            out0 = mad((COMPUTE_FLOAT8)in_lo.s1, wei0.s89abcdef, out0);
            out1 = mad((COMPUTE_FLOAT8)in_lo.s5, wei0.s89abcdef, out1);
            out2 = mad((COMPUTE_FLOAT8)in_lo.s9, wei0.s89abcdef, out2);
            out3 = mad((COMPUTE_FLOAT8)in_lo.sd, wei0.s89abcdef, out3);
            out4 = mad((COMPUTE_FLOAT8)in_hi.s1, wei0.s89abcdef, out4);
            out5 = mad((COMPUTE_FLOAT8)in_hi.s5, wei0.s89abcdef, out5);
            out6 = mad((COMPUTE_FLOAT8)in_hi.s9, wei0.s89abcdef, out6);
            out7 = mad((COMPUTE_FLOAT8)in_hi.sd, wei0.s89abcdef, out7);
            #endif
            #if INPUT_CHANNEL_LEAVES_NUM >= 3
            out0 = mad((COMPUTE_FLOAT8)in_lo.s2, wei1.s01234567, out0);
            out1 = mad((COMPUTE_FLOAT8)in_lo.s6, wei1.s01234567, out1);
            out2 = mad((COMPUTE_FLOAT8)in_lo.sa, wei1.s01234567, out2);
            out3 = mad((COMPUTE_FLOAT8)in_lo.se, wei1.s01234567, out3);
            out4 = mad((COMPUTE_FLOAT8)in_hi.s2, wei1.s01234567, out4);
            out5 = mad((COMPUTE_FLOAT8)in_hi.s6, wei1.s01234567, out5);
            out6 = mad((COMPUTE_FLOAT8)in_hi.sa, wei1.s01234567, out6);
            out7 = mad((COMPUTE_FLOAT8)in_hi.se, wei1.s01234567, out7);
            #endif
        }
        #endif
    }
#if INPUT_BATCH_LEAVES_NUM != 0
    }
#endif

#ifdef RELU
    out0 = fmax(out0, (COMPUTE_FLOAT8)0); out1 = fmax(out1, (COMPUTE_FLOAT8)0);
    out2 = fmax(out2, (COMPUTE_FLOAT8)0); out3 = fmax(out3, (COMPUTE_FLOAT8)0);
    out4 = fmax(out4, (COMPUTE_FLOAT8)0); out5 = fmax(out5, (COMPUTE_FLOAT8)0);
    out6 = fmax(out6, (COMPUTE_FLOAT8)0); out7 = fmax(out7, (COMPUTE_FLOAT8)0);
#endif

#ifdef RELU6
    out0 = clamp(out0, (COMPUTE_FLOAT8)0, (COMPUTE_FLOAT8)6); out1 = clamp(out1, (COMPUTE_FLOAT8)0, (COMPUTE_FLOAT8)6);
    out2 = clamp(out2, (COMPUTE_FLOAT8)0, (COMPUTE_FLOAT8)6); out3 = clamp(out3, (COMPUTE_FLOAT8)0, (COMPUTE_FLOAT8)6);
    out4 = clamp(out4, (COMPUTE_FLOAT8)0, (COMPUTE_FLOAT8)6); out5 = clamp(out5, (COMPUTE_FLOAT8)0, (COMPUTE_FLOAT8)6);
    out6 = clamp(out6, (COMPUTE_FLOAT8)0, (COMPUTE_FLOAT8)6); out7 = clamp(out7, (COMPUTE_FLOAT8)0, (COMPUTE_FLOAT8)6);
#endif

#if INPUT_BATCH_LEAVES_NUM != 0
    if (out_b_idx + 7 >= bhw) {
        vstore4(CONVERT_FLOAT4(out0.s0123), 0, output + out_offset);
        #if INPUT_BATCH_LEAVES_NUM >= 2
        vstore4(CONVERT_FLOAT4(out1.s0123), 0, output + out_offset + 4);
        #endif
        #if INPUT_BATCH_LEAVES_NUM >= 3
        vstore4(CONVERT_FLOAT4(out2.s0123), 0, output + out_offset + 8);
        #endif
        #if INPUT_BATCH_LEAVES_NUM >= 4
        vstore4(CONVERT_FLOAT4(out3.s0123), 0, output + out_offset + 12);
        #endif
        #if INPUT_BATCH_LEAVES_NUM >= 5
        vstore4(CONVERT_FLOAT4(out4.s0123), 0, output + out_offset + 16);
        #endif
        #if INPUT_BATCH_LEAVES_NUM >= 6
        vstore4(CONVERT_FLOAT4(out5.s0123), 0, output + out_offset + 20);
        #endif
        #if INPUT_BATCH_LEAVES_NUM >= 7
        vstore4(CONVERT_FLOAT4(out6.s0123), 0, output + out_offset + 24);
        #endif
        if ((out_c_idx << 2) + 4 < dstChannelAlign) {
            vstore4(CONVERT_FLOAT4(out0.s4567), 0, output + out_offset + bhw4);
            #if INPUT_BATCH_LEAVES_NUM >= 2
            vstore4(CONVERT_FLOAT4(out1.s4567), 0, output + out_offset + bhw4 + 4);
            #endif
            #if INPUT_BATCH_LEAVES_NUM >= 3
            vstore4(CONVERT_FLOAT4(out2.s4567), 0, output + out_offset + bhw4 + 8);
            #endif
            #if INPUT_BATCH_LEAVES_NUM >= 4
            vstore4(CONVERT_FLOAT4(out3.s4567), 0, output + out_offset + bhw4 + 12);
            #endif
            #if INPUT_BATCH_LEAVES_NUM >= 5
            vstore4(CONVERT_FLOAT4(out4.s4567), 0, output + out_offset + bhw4 + 16);
            #endif
            #if INPUT_BATCH_LEAVES_NUM >= 6
            vstore4(CONVERT_FLOAT4(out5.s4567), 0, output + out_offset + bhw4 + 20);
            #endif
            #if INPUT_BATCH_LEAVES_NUM >= 7
            vstore4(CONVERT_FLOAT4(out6.s4567), 0, output + out_offset + bhw4 + 24);
            #endif
        }
    } else {
#endif
        vstore16(CONVERT_FLOAT16((COMPUTE_FLOAT16)(out0.s0123, out1.s0123, out2.s0123, out3.s0123)), 0, output + out_offset);
        vstore16(CONVERT_FLOAT16((COMPUTE_FLOAT16)(out4.s0123, out5.s0123, out6.s0123, out7.s0123)), 0, output + out_offset + 16);
        if ((out_c_idx << 2) + 4 < dstChannelAlign) {
            vstore16(CONVERT_FLOAT16((COMPUTE_FLOAT16)(out0.s4567, out1.s4567, out2.s4567, out3.s4567)), 0, output + out_offset + bhw4);
            vstore16(CONVERT_FLOAT16((COMPUTE_FLOAT16)(out4.s4567, out5.s4567, out6.s4567, out7.s4567)), 0, output + out_offset + bhw4 + 16);
        }
#if INPUT_BATCH_LEAVES_NUM != 0
    }
#endif
}
