#pragma once

#include <stdint.h>

#ifndef restrict
#  define restrict __restrict
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TEST_M_PACK 32
#define TEST_N_PACK 32
#define TEST_K_PACK 32

#define __vtcm  // only a hint, no real effect

// Monotonic index of the command being executed, bumped once per htp_execute_command. Kernels use it to
// tell whether the previous command was adjacent to them, which is how matmul decides it may reuse the
// activation another command already staged into VTCM.
unsigned long htp_ops_command_seq(void);

// weight_is_vrmpy (Path A): when nonzero, `b` holds the vrmpy-layout int4 weight and
// `b_scale` the fp32 vrmpy block scales; the kernel reorders each tile to HMX and
// repacks the scale on-DSP. 0 = classic HMX-layout weight + fp16 scales.
int hmx_matmulq4fp16(uint8_t *c, const uint8_t *a, const uint8_t *b, const uint8_t *b_scale, const uint8_t *bias, int m,
                     int k, int n, int mp, int np, int kp, int scale_block_num, int scale_asymmetric,
                     int weight_is_vrmpy, int ms);
int hmx_matmulq4fp16_mle32(uint8_t *c, const uint8_t *a, const uint8_t *b, const uint8_t *b_scale, const uint8_t *bias,
                           int m, int k, int n, int mp, int np, int kp, int scale_block_num, int scale_asymmetric,
                           int weight_is_vrmpy);
int hmx_matmulq4blockfp16_mle32(uint8_t *c, const uint8_t *a, const uint8_t *b, const uint8_t *b_scale,
                                const uint8_t *bias, int m, int k, int n, int mp, int np, int kp, int scale_block_num,
                                int scale_asymmetric, int weight_is_vrmpy);
// Decode GEMV (M=1) integer path: symmetric int8 activation x int4 weight (vrmpy).
// b = vrmpy-packed int4 weight; b_scale = per-oc-tile fp32 block scales; output fp16 linear.
// scale_asymmetric: each scale entry carries 32 fp32 qbias after its 32 fp32 scale, and the kernel
// adds sum_b qbias[oc][b] * (sum of activations in block b).
int hmx_matmulq4block_gemv_i8(uint8_t *c, const uint8_t *a, const uint8_t *b, const uint8_t *b_scale,
                              const uint8_t *bias, int K, int N, int scale_block_num, int scale_asymmetric);
// FusedLinear decode: one GEMV over the members' own weight blobs with split outputs or a gate/up
// SiLU epilogue; see DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED in htp_command.h.
#define GEMV_I8_MAX_SEGMENTS 4
int hmx_matmulq4block_gemv_i8_fused(uint8_t *const *outs, const uint8_t *const *weights, const uint8_t *const *biases,
                                    const int32_t *n, int nmem, int gate_up, const uint8_t *a, int K,
                                    int scale_block_num, int scale_asymmetric);
// Decode GEMV (M=1) W8A16 integer path: symmetric int8 activation x symmetric int8 block-64 weight (vrmpy).
// b = int8 weight in the existing HMX tile layout (host reorderInt8SymWeightForHmx);
// b_scale = separate per-oc-tile fp32 block scales; output fp16 linear.
int hmx_matmulw8a16block_gemv_i8(uint8_t *c, const uint8_t *a, const uint8_t *b, const uint8_t *b_scale,
                                 const uint8_t *bias, int K, int N, int scale_block_num);
int hvx_tmac_a16w1_fp16(uint8_t *dst, const uint8_t *src, const uint8_t *weight, const float *scale,
                        const uint8_t *bias, int m, int ic, int oc, int scale_block_num,
                        int scale_asymmetric, int output_bytes);
typedef struct Im2ColParameter {
    int32_t padX;
    int32_t padY;
    int32_t dilateX;
    int32_t dilateY;
    int32_t strideX;
    int32_t strideY;
    int32_t kernelX;
    int32_t kernelY;
    int32_t icDiv4;
    int32_t kernelCountUnit;
    int32_t iw;
    int32_t ih;
    int32_t ow;
    int32_t oh;
    int32_t srcZStep;
    int32_t srcYStep;
    int32_t packCUnit;
    int32_t destICStride;
    int32_t ic;
    int32_t icup4;
    // Stride-2 deconvolution as conv over a virtual 2x zero-inserted source: even (sy, sx) taps
    // read real (sy >> 1, sx >> 1), everything else is zero; ih/iw hold the virtual size while
    // srcYStep/srcZStep/destICStride stay real. Must mirror ConvolutionCommon::Im2ColParameter.
    int32_t srcZeroInsert2;
    // Small-ic conv with dense K (kernelX*kernelY*ic, padded to 32): source is NCHW fp16 with
    // 512B slack on both sides (the aligned 384B tap-window trio may overread a row end by ~380B);
    // kernelCountUnit = dense K-tile count; destICStride = channel plane size (elements);
    // srcYStep = iw. Must mirror ConvolutionCommon::Im2ColParameter.
    int32_t denseKSmallIc;
} Im2ColParameter;

typedef struct HmxIm2ColConvParam {
    Im2ColParameter im2col;
    int32_t oc;
    int32_t mp;
    int32_t np;
    int32_t relu;
    int32_t relu6;
    int32_t batch;
    int32_t outputBytes;
    int32_t         scaleBlockNum;
    int32_t         scaleAsymmetric;
    // Parity-phase store for stride-2 deconvolution (DSP_CAP_DECONV_S2_PHASE). outPixStep 2 scatters
    // each class pixel (yc, xc) to real (2yc + dy, 2xc + dx); 0/1 keeps the contiguous store.
    // outMReal/outRealOw describe the real grid, outClassPlane/outClassOw the class grid.
    int32_t outPixStep;
    int32_t outRealOw;
    int32_t outMReal;
    int32_t outClassPlane;
    int32_t outClassOw;
    int32_t outPhaseDy;
    int32_t outPhaseDx;
    // Crouton tap-window conv (DSP_CAP_CONV_CROUTON): activations are staged once per (32-chunk,
    // 32-position) tile over a virtual row space (SR = roundUp(ow + 2*padX, 32) positions per
    // output row, zero slack absorbing the taps); HMX expands taps by windowed single-tile reads
    // instead of a replicated im2col fill. np carries the oc-tile chunk count; mp is unused (the
    // host sends 0).
    int32_t croutonMode;
} HmxIm2ColConvParam;

typedef struct WeightReorderParam {
    int32_t ic;
    int32_t oc;
    int32_t kernelX;
    int32_t kernelY;
} WeightReorderParam;

int hmx_im2col_convolution_fp16(uint8_t *dst, const uint8_t *src, const uint8_t *weight, const uint8_t *bias,
                                const HmxIm2ColConvParam* params);
int hmx_conv1x1_direct_w8a16_sym_per_channel(uint8_t *dst, const uint8_t *src, const uint8_t *weight,
                                             const uint8_t *bias, const HmxIm2ColConvParam* params);
int hmx_matmul_w8a16_block_fp16(uint8_t *dst, const uint8_t *src, const uint8_t *weight, const uint8_t *bias,
                                const HmxIm2ColConvParam *params);
int htp_ops_conv1x1_direct_fp16(uint8_t* output, uint8_t* input, uint8_t* weight, uint8_t* bias,
                                const HmxIm2ColConvParam* params);
int htp_ops_vision_attention_fp16(uint8_t *output, const uint8_t *query, const uint8_t *key, const uint8_t *value,
                                  const uint8_t *mask, uint8_t *workspace, int batch, int tokens, int heads,
                                  int headDim, float scale, int maskStride, int workspaceBytes);
int htp_ops_vision_flash_attention_fp16(uint8_t *output, const uint8_t *query, const uint8_t *key, const uint8_t *value,
                                        const uint8_t *mask, uint8_t *workspace, int batch, int tokens, int heads,
                                        int headDim, float scale, int maskStride, int workspaceBytes);
#if defined(__hexagon__) || defined(__arm__) || defined(__aarch64__)
int hvx_pool2d_fp16(__fp16 *restrict dst, const __fp16 *restrict src,
                   int batch, int ih, int iw, int oh, int ow, int c4,
                   int kernelY, int kernelX, int strideY, int strideX,
                   int padY, int padX, int padType, int countType, int poolType);

// Same op over a flat (b, cb, oy) unit range, oy fastest; used to spread rows across worker pool jobs.
void hvx_pool2d_fp16_unit_range(__fp16 *restrict dst, const __fp16 *restrict src,
                                int batch, int ih, int iw, int oh, int ow, int c4,
                                int kernelY, int kernelX, int strideY, int strideX,
                                int padY, int padX, int padType, int countType, int poolType,
                                int unit_start, int unit_end);

int hvx_conv_depthwise2d_fp16(__fp16 *restrict dst, const __fp16 *restrict src,
                              const __fp16 *restrict weight, const __fp16 *restrict bias,
                              int batch, int ih, int iw, int oh, int ow, int c4,
                              int kernelY, int kernelX, int strideY, int strideX,
                              int padY, int padX, int dilateY, int dilateX, int relu, int relu6);

// Same op over a flat (b, cb, oy) unit range, oy fastest; used to spread rows across worker pool jobs.
void hvx_conv_depthwise2d_fp16_unit_range(__fp16 *restrict dst, const __fp16 *restrict src,
                                          const __fp16 *restrict weight, const __fp16 *restrict bias,
                                          int batch, int ih, int iw, int oh, int ow, int c4,
                                          int kernelY, int kernelX, int strideY, int strideX,
                                          int padY, int padX, int dilateY, int dilateX, int relu, int relu6,
                                          int unit_start, int unit_end);

// 3x3 stride-1 dilate-1 specialization with a column-blocked sliding register window.
// Unit space is (b, cb, ox-block) with block width bx; bit-identical to the generic kernel.
// Preconditions (void return, no validation): bx >= 1, batch/ih/iw/oh/ow/c4 > 0, and unit range
// within [0, batch*c4*ceil(ow/bx)) -- the kernel divides by bx and by the ox-block count.
void hvx_conv_depthwise2d_fp16_k3s1_unit_range(__fp16 *restrict dst, const __fp16 *restrict src,
                                               const __fp16 *restrict weight, const __fp16 *restrict bias,
                                               int batch, int ih, int iw, int oh, int ow, int c4,
                                               int padY, int padX, int relu, int relu6, int bx,
                                               int unit_start, int unit_end);

// 7x7 stride-1 dilate-1 specialization staging a 7 x (bx+6) column window in L1 per output row.
// Same unit space, preconditions and bit-exactness contract as the k3s1 kernel above; bx is
// internally sub-blocked to at most 8 columns, so any bx >= 1 is accepted.
void hvx_conv_depthwise2d_fp16_k7s1_unit_range(__fp16 *restrict dst, const __fp16 *restrict src,
                                               const __fp16 *restrict weight, const __fp16 *restrict bias,
                                               int batch, int ih, int iw, int oh, int ow, int c4,
                                               int padY, int padX, int relu, int relu6, int bx,
                                               int unit_start, int unit_end);
#endif

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus

namespace op_utils {

int compare_result(const float *x, const float *y, int n_elems);

}

#endif
