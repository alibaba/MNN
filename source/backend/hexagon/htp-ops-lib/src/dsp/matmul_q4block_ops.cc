#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "dsp/hvx_utils.h"
#include "dsp/ops.h"
#include "dsp/pwl.h"
#include "HAP_farf.h"

namespace {

struct Q4DenseGateUpCtx {
  uint8_t       *c;
  const uint8_t *bias_gate;
  const uint8_t *bias_up;
  int            ms;
};

static void q4_dense_store_ox_swiglu(void *vctx, void *vtcm_out_ptr, const uint8_t *bias_unused, int m, int ox,
                                     int oy_start, int oy_begin, int oy_end) {
  (void) bias_unused;
  const Q4DenseGateUpCtx *ctx      = (const Q4DenseGateUpCtx *) vctx;
  const int               panel_np = oy_end - oy_start;
  const __fp16           *vt_gate  = (const __fp16 *) vtcm_out_ptr;
  const __fp16           *vt_up    = vt_gate + (size_t) panel_np * 1024;
  int                     valid_xi = m - ox * 32;
  if (valid_xi > 32) {
    valid_xi = 32;
  }
  if (valid_xi <= 0) {
    return;
  }

#if HTP_OPS_PWL_LEARNED8
  const HVX_Vector lut_idx   = *((const HVX_Vector *) htp_ops_silu_learned_index_lut);
  const HVX_Vector lut_slope = *((const HVX_Vector *) htp_ops_silu_learned_slope);
  const HVX_Vector lut_bias  = *((const HVX_Vector *) htp_ops_silu_learned_bias);
#else
  const HVX_Vector lut_idx   = Q6_V_vzero();
  const HVX_Vector lut_slope = Q6_V_vzero();
  const HVX_Vector lut_bias  = Q6_V_vzero();
#endif

  const int has_bg = (ctx->bias_gate != NULL);
  const int has_bu = (ctx->bias_up != NULL);

  for (int oy = oy_begin; oy + 1 < oy_end; oy += 2) {
    const HVX_Vector *g0_ptr  = (const HVX_Vector *) (vt_gate + (size_t) (oy - oy_start) * 1024);
    const HVX_Vector *g1_ptr  = (const HVX_Vector *) (vt_gate + (size_t) (oy + 1 - oy_start) * 1024);
    const HVX_Vector *u0_ptr  = (const HVX_Vector *) (vt_up + (size_t) (oy - oy_start) * 1024);
    const HVX_Vector *u1_ptr  = (const HVX_Vector *) (vt_up + (size_t) (oy + 1 - oy_start) * 1024);
    uint8_t          *dst_ptr = ctx->c + ((size_t) (oy >> 1) * ctx->ms + (size_t) ox * 32) * 128;

    const HVX_Vector vbg = has_bg ? vmemu((const __fp16 *) ctx->bias_gate + (size_t) oy * 32) : Q6_V_vzero();
    const HVX_Vector vbu = has_bu ? vmemu((const __fp16 *) ctx->bias_up + (size_t) oy * 32) : Q6_V_vzero();

    int xi = 0;
    for (; xi + 1 < valid_xi; xi += 2) {
      const HVX_VectorPair gp = Q6_W_vdeal_VVR(*g1_ptr++, *g0_ptr++, -2);
      const HVX_VectorPair up = Q6_W_vdeal_VVR(*u1_ptr++, *u0_ptr++, -2);
      HVX_Vector           g0 = Q6_V_lo_W(gp);
      HVX_Vector           g1 = Q6_V_hi_W(gp);
      HVX_Vector           u0 = Q6_V_lo_W(up);
      HVX_Vector           u1 = Q6_V_hi_W(up);
      if (has_bg) {
        g0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(g0, vbg));
        g1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(g1, vbg));
      }
      if (has_bu) {
        u0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(u0, vbu));
        u1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(u1, vbu));
      }
      const HVX_Vector s0  = htp_ops_silu_pwl_fp16_vec_preloaded(g0, lut_idx, lut_slope, lut_bias);
      const HVX_Vector s1  = htp_ops_silu_pwl_fp16_vec_preloaded(g1, lut_idx, lut_slope, lut_bias);
      vmemu(dst_ptr)       = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u0, s0));
      vmemu(dst_ptr + 128) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u1, s1));
      dst_ptr += 256;
    }
    if (xi < valid_xi) {
      const HVX_VectorPair gp = Q6_W_vdeal_VVR(*g1_ptr++, *g0_ptr++, -2);
      const HVX_VectorPair up = Q6_W_vdeal_VVR(*u1_ptr++, *u0_ptr++, -2);
      HVX_Vector           g0 = Q6_V_lo_W(gp);
      HVX_Vector           u0 = Q6_V_lo_W(up);
      if (has_bg) {
        g0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(g0, vbg));
      }
      if (has_bu) {
        u0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(u0, vbu));
      }
      const HVX_Vector s0 = htp_ops_silu_pwl_fp16_vec_preloaded(g0, lut_idx, lut_slope, lut_bias);
      vmemu(dst_ptr)      = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u0, s0));
    }
  }
}

}  // namespace

extern "C" {

AEEResult htp_ops_matmul_q4block_gateup_a16_fp16(uint8_t *output, uint8_t *activation, uint8_t *weight_gate,
                                                 uint8_t *bias_gate, uint8_t *weight_up, uint8_t *bias_up, int32 m,
                                                 int32 k, int32 n, int32 weight_type, int32 layout_type, int32 mp,
                                                 int32 np, int32 kp, int32 scale_block_num, int32 scale_asymmetric,
                                                 int32 weight_is_vrmpy, int32 row_stride) {
  (void) layout_type;
  (void) weight_type;
  if (output == nullptr || activation == nullptr || weight_gate == nullptr || weight_up == nullptr || m <= 0 ||
      k <= 0 || n <= 0 || (n % 64) != 0 || scale_block_num <= 1) {
    return AEE_EBADPARM;
  }
  const int      icP          = (k + 31) / 32;
  const int      ocP          = (n + 31) / 32;
  const size_t   w_bytes      = (size_t) icP * ocP * 32 * 16;
  const uint8_t *b_gate_scale = weight_gate + w_bytes;
  const uint8_t *b_up_scale   = weight_up + w_bytes;
  const int      eff_ms       = row_stride >= m ? row_stride : m;

  Q4DenseGateUpCtx store_ctx;
  store_ctx.c         = output;
  store_ctx.bias_gate = bias_gate;
  store_ctx.bias_up   = bias_up;
  store_ctx.ms        = eff_ms;

  HtpQ4MoeOps moe = {};
  moe.store_ox    = q4_dense_store_ox_swiglu;
  moe.store_ctx   = &store_ctx;
  moe.b_up        = weight_up;
  moe.b_up_scale  = b_up_scale;

  const int mm_ret = hmx_matmulq4fp16_moe(output, activation, weight_gate, b_gate_scale, bias_gate, m, k, n, mp, np, kp,
                                          scale_block_num, scale_asymmetric, weight_is_vrmpy, eff_ms, &moe);
  if (mm_ret != 0) {
    FARF(ALWAYS, "block q4 gateup matmul failed: %d", mm_ret);
    return mm_ret;
  }
  return 0;
}

AEEResult htp_ops_matmul_q4block_a16_fp16(uint8_t *output, uint8_t *activation, uint8_t *weight, uint8_t *bias, int32 m,
                                          int32 k, int32 n, int32 weight_type, int32 layout_type, int32 mp, int32 np,
                                          int32 kp, int32 scale_block_num, int32 scale_asymmetric,
                                          int32 weight_is_vrmpy, int32 row_stride) {
  (void) layout_type;  // currently only layout_type == 1 (permuted) is supported
  (void) weight_type;

  int icP = (k + 31) / 32;
  int ocP = (n + 31) / 32;
  const uint8_t *b_scale = weight + icP * ocP * 32 * 16;

  int mm_ret = 0;
  if (m == 1) {
    mm_ret = hmx_matmulq4blockfp16_mle32(output, activation, weight, b_scale, bias, m, k, n, mp, np, kp,
                                         scale_block_num, scale_asymmetric, weight_is_vrmpy);
  } else if (m <= 32 && row_stride <= m) {
    mm_ret = hmx_matmulq4fp16_mle32(output, activation, weight, b_scale, bias, m, k, n, mp, np, kp, scale_block_num,
                                    scale_asymmetric, weight_is_vrmpy);
  } else {
    // row_stride > m: a row window of a larger activation (see HexagonConvolution's windowed prefill).
    mm_ret = hmx_matmulq4fp16(output, activation, weight, b_scale, bias, m, k, n, mp, np, kp, scale_block_num,
                              scale_asymmetric, weight_is_vrmpy, row_stride);
  }
  if (mm_ret != 0) {
    FARF(ALWAYS, "block q4 matmul failed: %d", mm_ret);
    return mm_ret;
  }
  return 0;
}

// Decode GEMV (M=1) integer vrmpy path. weight buffer layout:
//   [int4 vrmpy weight: icP*ocP*512 bytes][sw fp32: ocP*nblk*32*(asym ? 2 : 1)*4 bytes]
// Each asymmetric scale entry is 32 fp32 scale followed by 32 fp32 qbias.
AEEResult htp_ops_matmul_q4a16_gemv_i8(uint8_t *output, uint8_t *activation, uint8_t *weight, uint8_t *bias, int32 k,
                                       int32 n, int32 scale_block_num, int32 scale_asymmetric) {
  int            icP     = (k + 31) / 32;
  int            ocP     = (n + 31) / 32;
  const uint8_t *b_scale = weight + (size_t) icP * ocP * 512;
  int            mm_ret =
    hmx_matmulq4block_gemv_i8(output, activation, weight, b_scale, bias, k, n, scale_block_num, scale_asymmetric);
  if (mm_ret != 0) {
    FARF(ALWAYS, "q4 gemv i8 matmul failed: %d", mm_ret);
    return mm_ret;
  }
  return 0;
}

}  // extern "C"
