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
typedef void (*htp_q4_store_ox_fn)(void *ctx, void *vtcm_output, const uint8_t *bias, int m, int ox, int oy_start,
                                   int oy_begin, int oy_end);

typedef struct HtpQ4MoeOps {
  htp_q4_store_ox_fn store_ox;
  void              *store_ctx;
  int                align_oy_4;
  const int32_t     *in_row_map;
  int                in_row_major;
  int                in_c_stride;
  int                reuse_prev_act;
  // Optional: `a` already holds contiguous HMX-tiled fp16 activation [mp, kp, 32, 32] (e.g. written
  // by a fused MoE gate_up epilogue into L2 scratch), so the kernel DMAs it straight into VTCM.
  int                pre_tiled_act;
  // Optional fused second projection (up) for dense prefill gate/up + SwiGLU in VTCM.
  const uint8_t     *b_up;
  const uint8_t     *b_up_scale;
} HtpQ4MoeOps;

void hmx_matmulq4fp16_invalidate_act_stage(void);
void hmx_matmulq4fp16_invalidate_act_if_overlap(const void *ptr, size_t bytes);
void hmx_matmulq4fp16_set_act_stage(const void *base, size_t bytes, int m, int k, int ms, unsigned long vtcm_gen);

int hmx_matmulq4fp16(uint8_t *c, const uint8_t *a, const uint8_t *b, const uint8_t *b_scale, const uint8_t *bias, int m,
                     int k, int n, int mp, int np, int kp, int scale_block_num, int scale_asymmetric,
                     int weight_is_vrmpy, int ms);
int hmx_matmulq4fp16_moe(uint8_t *c, const uint8_t *a, const uint8_t *b, const uint8_t *b_scale, const uint8_t *bias,
                         int m, int k, int n, int mp, int np, int kp, int scale_block_num, int scale_asymmetric,
                         int weight_is_vrmpy, int ms, const HtpQ4MoeOps *moe);

#define HTP_Q4_COALESCED_MAX_SEGS 5

typedef struct HtpQ4CoalescedSeg {
  uint8_t       *c;
  const uint8_t *b;
  const uint8_t *b_scale;
  const uint8_t *bias;
  int            n;
} HtpQ4CoalescedSeg;

int hmx_matmulq4fp16_coalesced(const HtpQ4CoalescedSeg *segs, int nseg, const uint8_t *a, int m, int k, int ms,
                               int scale_block_num, int scale_asymmetric, int weight_is_vrmpy);

typedef struct HtpQ4MoeSwigluHmxCtx {
  void *dstTiles;
  int   kpDown;
} HtpQ4MoeSwigluHmxCtx;

typedef struct HtpQ4MoeRouteCtx {
  const void    *shape;
  const int32_t *sorted;
  int            overwrite;
  void          *dst_override;
  int            dst_in_vtcm;
} HtpQ4MoeRouteCtx;

typedef struct HtpQ4MoePersistentChunk {
  const uint8_t *bank0;
  const uint8_t *bias0;
  const uint8_t *bank1;
  const uint8_t *bias1;
  const int32_t *sorted;
  int            m;
  int            row_map_off;
  int            overwrite_dst;
} HtpQ4MoePersistentChunk;

typedef struct HtpQ4MoePersistentDesc {
  const HtpQ4MoePersistentChunk *chunks;
  int                            nchunks;
  const uint8_t                 *src;
  const int32_t                 *in_row_map;
  int                            src_packed;
  int                            tokens;
  int                            inC;
  int                            midC;
  int                            outC;
  int                            groups0;
  int                            asym0;
  int                            groups1;
  int                            asym1;
  htp_q4_store_ox_fn             swiglu_store_ox;
  htp_q4_store_ox_fn             route_store_ox;
  const void                    *down_shape;
  uint8_t                       *dst;
  int                            dst_is_uninitialized;
} HtpQ4MoePersistentDesc;

// Cross-expert persistent in-VTCM MoE HMX pipeline: holds HMX across all chunks, double-buffers
// full gate_up/down_proj weights + activations in VTCM, keeps SwiGLU tiles in VTCM, and overlaps
// down_proj route scatter-add with the next expert's gate_up. Returns -99 before touching dst
// when VTCM cannot fit the persistent layout so the caller can fall back cleanly.
int hmx_matmulq4fp16_moe_fused_persistent(const HtpQ4MoePersistentDesc *desc);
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
#define GEMV_I8_MAX_SEGMENTS 5
int hmx_matmulq4block_gemv_i8_fused(uint8_t *const *outs, const uint8_t *const *weights, const uint8_t *const *biases,
                                    const int32_t *n, int nmem, int gate_up, const uint8_t *a, int K,
                                    int scale_block_num, int scale_asymmetric);
void hmx_matmulq4block_gemv_i8_invalidate_act_cache(void);
// Multi-expert MoE decode (M=1 per expert) over vrmpy int4 banks in a single launch:
// - moe_swiglu: one shared activation a[K], nexp experts with interleaved gate/up N channels -> nexp outputs[N/2].
// - moe_route:  nexp per-expert activations xs[e][K] and fp16 route weights -> single accumulated output dst[N].
#define GEMV_I8_MOE_MAX_EXPERTS    16
#define GEMV_I8_MOE_MAX_BATCH_ROWS 256
int hmx_matmulq4block_gemv_i8_moe_swiglu(uint8_t *const *outs, const uint8_t *const *weights,
                                         const uint8_t *const *biases, int nexp, const uint8_t *a, int K, int N,
                                         int scale_block_num, int scale_asymmetric);
int hmx_matmulq4block_gemv_i8_moe_route(uint8_t *dst, const uint8_t *const *xs, const uint8_t *const *weights,
                                        const uint8_t *const *biases, const uint16_t *route_w_bits, int nexp, int K,
                                        int N, int scale_block_num, int scale_asymmetric);
int hmx_matmulq4block_gemv_i8_moe_swiglu_batch(uint8_t *const *outs, const uint8_t *const *weights,
                                               const uint8_t *const *biases, const uint8_t *src_base,
                                               const int32_t *src_rows, int src_packed, int src_stride, int nexp, int K,
                                               int N, int scale_block_num, int scale_asymmetric);
int hmx_matmulq4block_gemv_i8_moe_route_batch(uint8_t *dst, int dst_tokens, const int32_t *dst_toks,
                                              const uint8_t *const *xs, const uint8_t *const *weights,
                                              const uint8_t *const *biases, const uint16_t *route_w_bits, int nexp,
                                              int K, int N, int scale_block_num, int scale_asymmetric);
int hmx_matmulq4block_gemv_i8_moe_swiglu_m_batch(uint8_t *mid_base, const uint8_t *const *weights,
                                                 const uint8_t *const *biases, const int32_t *row_off,
                                                 const int32_t *row_cnt, const uint8_t *src_base,
                                                 const int32_t *src_rows, int src_packed, int src_stride, int nexp,
                                                 int total_rows, int K, int N, int scale_block_num,
                                                 int scale_asymmetric);
int hmx_matmulq4block_gemv_i8_moe_route_m_batch(uint8_t *dst, int dst_tokens, const int32_t *dst_toks,
                                                const uint8_t *mid_base, const uint8_t *const *weights,
                                                const uint8_t *const *biases, const int32_t *row_off,
                                                const int32_t *row_cnt, const uint16_t *route_w_bits, int nexp,
                                                int total_rows, int K, int N, int scale_block_num,
                                                int scale_asymmetric);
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
