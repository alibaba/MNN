#include "attention_private.hpp"

// Sub-phases of the sync-attention inner loop (qo_len > 1 path), dumped into profile[186..190]
// (diagnostic, off by default; mirrors HTP_ATTN_PHASE_PROFILE in attention_entry.cc):
// [0]=Q pack, [1]=QK HMX matmul, [2]=softmax, [3]=PV HMX matmul, [4]=output scatter.
#ifndef HTP_ATTN_PHASE_PROFILE
#  define HTP_ATTN_PHASE_PROFILE 0
#endif
unsigned long long g_attn_sync_us[8];
#if HTP_ATTN_PHASE_PROFILE
#  define AS_T0()              HAP_perf_get_time_us()
#  define AS_ADD(index, start) __atomic_fetch_add(&g_attn_sync_us[(index)], HAP_perf_get_time_us() - (start), __ATOMIC_RELAXED)
#else
#  define AS_T0()              0ULL
#  define AS_ADD(index, start) ((void)(start))
#endif

static inline void sync_attention_add_mask_fp16(float* row_scores, const __fp16* mask_ptr, int len) {
  for (int i = 0; i < len; ++i) {
    row_scores[i] += (float)mask_ptr[i];
  }
}

static inline int sync_attention_clamp_valid_end(const SyncAttentionTaskState* state, int valid_end) {
  if (valid_end > state->N) {
    valid_end = state->N;
  }
  if (valid_end < 0) {
    valid_end = 0;
  }
  return valid_end;
}

static inline int sync_attention_causal_valid_end(const SyncAttentionTaskState* state, int q_end) {
  return sync_attention_clamp_valid_end(state, state->seq_current + q_end);
}

static inline int sync_attention_mask_start_pos(const SyncAttentionTaskState* state) {
  int maskStartPos = state->N - state->mask_stride;
  return maskStartPos < 0 ? 0 : maskStartPos;
}

static inline void sync_attention_softmax_row(__fp16* row_s, float* row_scores, int validN) {
  float max_value = sync_attention_max_f32(row_scores, validN);
  if (max_value <= -1e30f) {
    sync_attention_zero_fp16(row_s, validN);
    return;
  }
  float sum_exp = sync_attention_exp_and_sum(row_scores, validN, max_value);
  if (!(sum_exp > 0.0f)) {
    sync_attention_zero_fp16(row_s, validN);
    return;
  }
  float inv_sum = 1.0f / sum_exp;
  sync_attention_normalize_to_fp16(row_s, row_scores, validN, inv_sum);
}

// ATTN_SCORES_FP16: softmax over an fp16 scores row, done entirely in fp16 vectors.
//
// The arithmetic is fp16 rather than fp32 because that is what makes the pass fast: an HVX vector then
// holds 64 lanes instead of 32, which halves the number of exp2 evaluations, and exp2 dominates. The
// fp16 path measured the worker-side softmax phase at pp2048 going 2728 -> 1372 ms (accumulated over
// workers) -- and that is the phase which sets attention's wall clock, since the single queue thread
// only has ~200 ms of work against the workers' ~2700.
//
// The row is staged into an L1-resident scratch on the max pass, so the memory traffic is one read of
// the score row plus one write of linear_S. Keeping the scratch matters: a variant that dropped it and
// re-read the scores instead measured 20% slower on this phase, because L1 beats both VTCM and DDR for
// passes 2 and 3.
//
// Precision: the scores arrive as fp16 and P is consumed as fp16 by the SV matmul, so the only new error
// is in exp2 itself (~1e-3 relative, versus ~1e-7 for the fp32 polynomial) -- the same order as the fp16
// storage already in the path. The denominator is still accumulated in fp32, where a 2048-term sum would
// otherwise lose more than the exp2 approximation does. llama.cpp's HTP flash attention makes the same
// fp16 choice for the same reason.

static inline HVX_Vector sync_attention_fp16_splat(float value) {
  uint16_t bits = hmx_fp16_bits(value);
  return Q6_V_vsplat_R(((unsigned) bits) | (((unsigned) bits) << 16));
}

// fp16's most negative finite value; lanes past validN are forced to it so they lose every max.
#define ATTN_FP16_NINF_SPLAT Q6_Vh_vsplat_R(0xfbff)

// Reduce a per-lane fp16 max down to the row max, leaving it in EVERY lane. Unlike the fp32 version
// this needs no scalar extract and splat before the subtract.
static inline HVX_Vector sync_attention_fp16_rowmax(HVX_Vector v_max) {
  v_max = Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vror_VR(v_max, 64));
  v_max = Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vror_VR(v_max, 32));
  v_max = Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vror_VR(v_max, 16));
  v_max = Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vror_VR(v_max, 8));
  v_max = Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vror_VR(v_max, 4));
  return Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vror_VR(v_max, 2));
}

#if __HVX_ARCH__ >= 73
// Interleaved 2-vector minimax degree-4 FP16 exp2(x) for softmax (x <= 0).
// On xq in [-0.5, 0.5], the minimax degree-4 polynomial with c0=1.0 exact matches the fp32-derived
// degree-6 polynomial bit-for-bit on 99.94% of all 28,674 FP16 inputs (max diff 1 ULP on 18 inputs,
// max rel err 1.49e-4 vs fp64), cutting 2 Horner stages (8 HVX ops/pair) and 2 constant registers.
// Underflow is gated on k < -14 (2^x <= 4.3e-5, < 0.05 ULP relative to softmax sum >= 1.0),
// removing the dependent y-exponent shift/extract/add chain.
static inline void sync_attention_exp2_vhf_x2(HVX_Vector x0, HVX_Vector x1, HVX_Vector *out0, HVX_Vector *out1) {
  const HVX_Vector zero_v    = Q6_V_vzero();
  const HVX_Vector half_hf_v = Q6_Vh_vsplat_R(0x3800);  // fp16 0.5
  const HVX_Vector neg14_h_v = Q6_Vh_vsplat_R(0xfff2);  // int16 -14
  const HVX_Vector c4_hf_v   = Q6_Vh_vsplat_R(0x20f2);  // fp16 0.009659
  const HVX_Vector c3_hf_v   = Q6_Vh_vsplat_R(0x2b26);  // fp16 0.055847
  const HVX_Vector c2_hf_v   = Q6_Vh_vsplat_R(0x33b0);  // fp16 0.240234
  const HVX_Vector c1_hf_v   = Q6_Vh_vsplat_R(0x398c);  // fp16 0.693359
  const HVX_Vector one_hf_v  = Q6_Vh_vsplat_R(0x3c00);  // fp16 1.0

  HVX_Vector xm0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x0, half_hf_v));
  HVX_Vector xm1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x1, half_hf_v));
  HVX_Vector k0  = Q6_Vh_equals_Vhf(xm0);
  HVX_Vector k1  = Q6_Vh_equals_Vhf(xm1);
  HVX_Vector f0  = Q6_Vhf_equals_Vh(k0);
  HVX_Vector f1  = Q6_Vhf_equals_Vh(k1);
  HVX_Vector xq0 = Q6_Vqf16_vsub_VhfVhf(x0, f0);
  HVX_Vector xq1 = Q6_Vqf16_vsub_VhfVhf(x1, f1);

  HVX_VectorPred qn0 = Q6_Q_vcmp_gt_VhVh(neg14_h_v, k0);
  HVX_VectorPred qn1 = Q6_Q_vcmp_gt_VhVh(neg14_h_v, k1);

  HVX_Vector y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xq0, c4_hf_v), c3_hf_v);
  HVX_Vector y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xq1, c4_hf_v), c3_hf_v);
  y0            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xq0), c2_hf_v);
  y1            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xq1), c2_hf_v);
  y0            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xq0), c1_hf_v);
  y1            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xq1), c1_hf_v);
  y0            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xq0), one_hf_v));
  y1            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xq1), one_hf_v));

  y0    = Q6_Vh_vaslacc_VhVhR(y0, k0, 10);
  y1    = Q6_Vh_vaslacc_VhVhR(y1, k1, 10);
  *out0 = Q6_V_vmux_QVV(qn0, zero_v, y0);
  *out1 = Q6_V_vmux_QVV(qn1, zero_v, y1);
}

// Interleaved 4-vector minimax degree-4 FP16 exp2(x) across two paired softmax rows.
static inline void sync_attention_exp2_vhf_x4(HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
                                              HVX_Vector *out0, HVX_Vector *out1, HVX_Vector *out2, HVX_Vector *out3) {
  const HVX_Vector zero_v    = Q6_V_vzero();
  const HVX_Vector half_hf_v = Q6_Vh_vsplat_R(0x3800);
  const HVX_Vector neg14_h_v = Q6_Vh_vsplat_R(0xfff2);
  const HVX_Vector c4_hf_v   = Q6_Vh_vsplat_R(0x20f2);
  const HVX_Vector c3_hf_v   = Q6_Vh_vsplat_R(0x2b26);
  const HVX_Vector c2_hf_v   = Q6_Vh_vsplat_R(0x33b0);
  const HVX_Vector c1_hf_v   = Q6_Vh_vsplat_R(0x398c);
  const HVX_Vector one_hf_v  = Q6_Vh_vsplat_R(0x3c00);

  HVX_Vector xm0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x0, half_hf_v));
  HVX_Vector xm1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x1, half_hf_v));
  HVX_Vector xm2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x2, half_hf_v));
  HVX_Vector xm3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x3, half_hf_v));
  HVX_Vector k0  = Q6_Vh_equals_Vhf(xm0);
  HVX_Vector k1  = Q6_Vh_equals_Vhf(xm1);
  HVX_Vector k2  = Q6_Vh_equals_Vhf(xm2);
  HVX_Vector k3  = Q6_Vh_equals_Vhf(xm3);
  HVX_Vector f0  = Q6_Vhf_equals_Vh(k0);
  HVX_Vector f1  = Q6_Vhf_equals_Vh(k1);
  HVX_Vector f2  = Q6_Vhf_equals_Vh(k2);
  HVX_Vector f3  = Q6_Vhf_equals_Vh(k3);
  HVX_Vector xq0 = Q6_Vqf16_vsub_VhfVhf(x0, f0);
  HVX_Vector xq1 = Q6_Vqf16_vsub_VhfVhf(x1, f1);
  HVX_Vector xq2 = Q6_Vqf16_vsub_VhfVhf(x2, f2);
  HVX_Vector xq3 = Q6_Vqf16_vsub_VhfVhf(x3, f3);

  HVX_VectorPred qn0 = Q6_Q_vcmp_gt_VhVh(neg14_h_v, k0);
  HVX_VectorPred qn1 = Q6_Q_vcmp_gt_VhVh(neg14_h_v, k1);
  HVX_VectorPred qn2 = Q6_Q_vcmp_gt_VhVh(neg14_h_v, k2);
  HVX_VectorPred qn3 = Q6_Q_vcmp_gt_VhVh(neg14_h_v, k3);

  HVX_Vector y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xq0, c4_hf_v), c3_hf_v);
  HVX_Vector y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xq1, c4_hf_v), c3_hf_v);
  HVX_Vector y2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xq2, c4_hf_v), c3_hf_v);
  HVX_Vector y3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xq3, c4_hf_v), c3_hf_v);
  y0            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xq0), c2_hf_v);
  y1            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xq1), c2_hf_v);
  y2            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y2, xq2), c2_hf_v);
  y3            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y3, xq3), c2_hf_v);
  y0            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xq0), c1_hf_v);
  y1            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xq1), c1_hf_v);
  y2            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y2, xq2), c1_hf_v);
  y3            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y3, xq3), c1_hf_v);
  y0            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xq0), one_hf_v));
  y1            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xq1), one_hf_v));
  y2            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y2, xq2), one_hf_v));
  y3            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y3, xq3), one_hf_v));

  y0    = Q6_Vh_vaslacc_VhVhR(y0, k0, 10);
  y1    = Q6_Vh_vaslacc_VhVhR(y1, k1, 10);
  y2    = Q6_Vh_vaslacc_VhVhR(y2, k2, 10);
  y3    = Q6_Vh_vaslacc_VhVhR(y3, k3, 10);
  *out0 = Q6_V_vmux_QVV(qn0, zero_v, y0);
  *out1 = Q6_V_vmux_QVV(qn1, zero_v, y1);
  *out2 = Q6_V_vmux_QVV(qn2, zero_v, y2);
  *out3 = Q6_V_vmux_QVV(qn3, zero_v, y3);
}
#endif

static inline float sync_attention_reduce_qf32_sum(HVX_Vector v_sum_qf) {
  HVX_Vector v_sum = Q6_Vsf_equals_Vqf32(v_sum_qf);
  v_sum            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sum, Q6_V_vror_VR(v_sum, 64)));
  v_sum            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sum, Q6_V_vror_VR(v_sum, 32)));
  v_sum            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sum, Q6_V_vror_VR(v_sum, 16)));
  v_sum            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sum, Q6_V_vror_VR(v_sum, 8)));
  v_sum            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sum, Q6_V_vror_VR(v_sum, 4)));

  union {
    int32_t i;
    float   f;
  } u;

  u.i = Q6_R_vextract_VR(v_sum, 0);
  return u.f;
}

// Passes 2 and 3 of the fp16 softmax over a row already staged in L1/VTCM, with its row max already reduced
// into every lane of `v_max`. Split out so each caller can fuse its own load with pass 1 rather than
// walking the row an extra time: the row-major reader loads contiguously, the tile reader un-interleaves
// a row pair. `stage` is overwritten with the exp values.
// Pass 2: replace the staged scores with exp2((s - max) * log2e) and return sum. Shared by the
// row-major and tile writers, which differ only in how they get the result out of the scratch.
static inline float sync_attention_softmax_fp16_exp_sum(__fp16 *__restrict__ stage, int validN, HVX_Vector v_max) {
  const HVX_Vector v_log2e     = Q6_Vh_vsplat_R(0x3dc5);  // fp16 1.4427
  const HVX_Vector v_one_hf    = Q6_Vh_vsplat_R(0x3c00);  // fp16 1.0
  const HVX_Vector v_zero_qf   = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
  HVX_Vector       v_sum_lo_qf = v_zero_qf;
  HVX_Vector       v_sum_hi_qf = v_zero_qf;
  int              i           = 0;
#if __HVX_ARCH__ >= 73
  for (; i + 128 <= validN; i += 128) {
    HVX_Vector d0 = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage + i), v_max);
    HVX_Vector d1 = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage + i + 64), v_max);
    HVX_Vector x0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d0, v_log2e));
    HVX_Vector x1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d1, v_log2e));
    HVX_Vector e0, e1;
    sync_attention_exp2_vhf_x2(x0, x1, &e0, &e1);
    *(HVX_Vector *) (stage + i)      = e0;
    *(HVX_Vector *) (stage + i + 64) = e1;
    HVX_VectorPair ef0               = Q6_Wqf32_vmpy_VhfVhf(e0, v_one_hf);
    HVX_VectorPair ef1               = Q6_Wqf32_vmpy_VhfVhf(e1, v_one_hf);
    v_sum_lo_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_lo_qf, Q6_V_lo_W(ef0));
    v_sum_hi_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_hi_qf, Q6_V_hi_W(ef0));
    v_sum_lo_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_lo_qf, Q6_V_lo_W(ef1));
    v_sum_hi_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_hi_qf, Q6_V_hi_W(ef1));
  }
#endif
  HVX_Vector v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_lo_qf, v_sum_hi_qf);
  for (; i < validN; i += 64) {
    HVX_Vector d   = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage + i), v_max);
    HVX_Vector e   = hvx_my_exp2_vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d, v_log2e)));
    int        rem = validN - i;
    if (rem < 64) {
      e = Q6_V_vmux_QVV(Q6_Q_vsetq_R(rem * (int) sizeof(__fp16)), e, Q6_V_vzero());
    }
    *(HVX_Vector *) (stage + i) = e;
    // fp32 denominator accumulated directly in qf32 (avoids 2x v.sf = v.qf32 conversions per vector).
    HVX_VectorPair ef           = Q6_Wqf32_vmpy_VhfVhf(e, v_one_hf);
    v_sum_qf                    = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_V_lo_W(ef));
    v_sum_qf                    = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_V_hi_W(ef));
  }
  return sync_attention_reduce_qf32_sum(v_sum_qf);
}

static inline float sync_attention_softmax_fp16_exp(__fp16 *__restrict__ stage, int validN, HVX_Vector v_max) {
  const float sum = sync_attention_softmax_fp16_exp_sum(stage, validN, v_max);
  return sum > 0.0f ? 1.0f / sum : 0.0f;
}

static inline void sync_attention_softmax_fp16_exp_sum_pair(__fp16 *__restrict__ stage0, __fp16 *__restrict__ stage1,
                                                            int validN0, int validN1, HVX_Vector v_max0,
                                                            HVX_Vector v_max1, float *out_sum0, float *out_sum1) {
#if __HVX_ARCH__ >= 73
  const int min_valid = validN0 < validN1 ? validN0 : validN1;
  const int common128 = min_valid & ~127;
  if (common128 > 0) {
    const HVX_Vector v_log2e      = Q6_Vh_vsplat_R(0x3dc5);
    const HVX_Vector v_one_hf     = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_zero_qf    = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    HVX_Vector       v_sum0_lo_qf = v_zero_qf;
    HVX_Vector       v_sum0_hi_qf = v_zero_qf;
    HVX_Vector       v_sum1_lo_qf = v_zero_qf;
    HVX_Vector       v_sum1_hi_qf = v_zero_qf;
    int              i            = 0;
    for (; i < common128; i += 128) {
      HVX_Vector d0 = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage0 + i), v_max0);
      HVX_Vector d1 = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage0 + i + 64), v_max0);
      HVX_Vector d2 = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage1 + i), v_max1);
      HVX_Vector d3 = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage1 + i + 64), v_max1);
      HVX_Vector x0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d0, v_log2e));
      HVX_Vector x1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d1, v_log2e));
      HVX_Vector x2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d2, v_log2e));
      HVX_Vector x3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d3, v_log2e));
      HVX_Vector e0, e1, e2, e3;
      sync_attention_exp2_vhf_x4(x0, x1, x2, x3, &e0, &e1, &e2, &e3);
      *(HVX_Vector *) (stage0 + i)      = e0;
      *(HVX_Vector *) (stage0 + i + 64) = e1;
      *(HVX_Vector *) (stage1 + i)      = e2;
      *(HVX_Vector *) (stage1 + i + 64) = e3;
      HVX_VectorPair ef0                = Q6_Wqf32_vmpy_VhfVhf(e0, v_one_hf);
      HVX_VectorPair ef1                = Q6_Wqf32_vmpy_VhfVhf(e1, v_one_hf);
      HVX_VectorPair ef2                = Q6_Wqf32_vmpy_VhfVhf(e2, v_one_hf);
      HVX_VectorPair ef3                = Q6_Wqf32_vmpy_VhfVhf(e3, v_one_hf);
      v_sum0_lo_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0_lo_qf, Q6_V_lo_W(ef0));
      v_sum0_hi_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0_hi_qf, Q6_V_hi_W(ef0));
      v_sum0_lo_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0_lo_qf, Q6_V_lo_W(ef1));
      v_sum0_hi_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0_hi_qf, Q6_V_hi_W(ef1));
      v_sum1_lo_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1_lo_qf, Q6_V_lo_W(ef2));
      v_sum1_hi_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1_hi_qf, Q6_V_hi_W(ef2));
      v_sum1_lo_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1_lo_qf, Q6_V_lo_W(ef3));
      v_sum1_hi_qf                      = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1_hi_qf, Q6_V_hi_W(ef3));
    }
    HVX_Vector v_sum0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0_lo_qf, v_sum0_hi_qf);
    HVX_Vector v_sum1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1_lo_qf, v_sum1_hi_qf);
    for (int j = i; j < validN0; j += 64) {
      HVX_Vector d   = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage0 + j), v_max0);
      HVX_Vector e   = hvx_my_exp2_vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d, v_log2e)));
      int        rem = validN0 - j;
      if (rem < 64) {
        e = Q6_V_vmux_QVV(Q6_Q_vsetq_R(rem * (int) sizeof(__fp16)), e, Q6_V_vzero());
      }
      *(HVX_Vector *) (stage0 + j) = e;
      HVX_VectorPair ef            = Q6_Wqf32_vmpy_VhfVhf(e, v_one_hf);
      v_sum0_qf                    = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0_qf, Q6_V_lo_W(ef));
      v_sum0_qf                    = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0_qf, Q6_V_hi_W(ef));
    }
    for (int j = i; j < validN1; j += 64) {
      HVX_Vector d   = Q6_Vqf16_vsub_VhfVhf(*(const HVX_Vector *) (stage1 + j), v_max1);
      HVX_Vector e   = hvx_my_exp2_vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d, v_log2e)));
      int        rem = validN1 - j;
      if (rem < 64) {
        e = Q6_V_vmux_QVV(Q6_Q_vsetq_R(rem * (int) sizeof(__fp16)), e, Q6_V_vzero());
      }
      *(HVX_Vector *) (stage1 + j) = e;
      HVX_VectorPair ef            = Q6_Wqf32_vmpy_VhfVhf(e, v_one_hf);
      v_sum1_qf                    = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1_qf, Q6_V_lo_W(ef));
      v_sum1_qf                    = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1_qf, Q6_V_hi_W(ef));
    }
    *out_sum0 = sync_attention_reduce_qf32_sum(v_sum0_qf);
    *out_sum1 = sync_attention_reduce_qf32_sum(v_sum1_qf);
    return;
  }
#endif
  *out_sum0 = validN0 > 0 ? sync_attention_softmax_fp16_exp_sum(stage0, validN0, v_max0) : 0.0f;
  *out_sum1 = validN1 > 0 ? sync_attention_softmax_fp16_exp_sum(stage1, validN1, v_max1) : 0.0f;
}

// Pass 3, row-major: scale the staged exp by 1/sum into linear_S.
static inline void sync_attention_softmax_fp16_store_row(__fp16 *row_s, const __fp16 *stage, int validN,
                                                         float inv_sum) {
  HVX_Vector v_inv = sync_attention_fp16_splat(inv_sum);
  int        j     = 0;
  for (; j + 64 <= validN; j += 64) {
    vmemu(row_s + j) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *) (stage + j), v_inv));
  }
  if (j < validN) {
    HVX_Vector r = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *) (stage + j), v_inv));
    sync_attention_store_fp16_tail(row_s + j, r, validN - j);
  }
}

// Pass 3, tile layout: scale both staged rows and interleave them back into the HMX tile layout the SV
// matmul wants, so that matmul needs no activation transform at all. One vshuff(-2) per 64 columns
// produces the two tiles covering those columns -- the exact inverse of attn_tile_read_row_pair.
//
// Writes the full `out_cols` rather than just validN, zeroing the causal tail: in tile layout a row's
// tail is not contiguous, so the caller cannot clear it with a memset afterwards.
static inline void sync_attention_softmax_fp16_store_tile_pair(__fp16 *__restrict__ p_tiles,
                                                               const __fp16 *__restrict__ stage0,
                                                               const __fp16 *__restrict__ stage1, int vi, int out_cols,
                                                               int validN0, int validN1, float inv0, float inv1) {
  HVX_Vector v_inv0    = sync_attention_fp16_splat(inv0);
  HVX_Vector v_inv1    = sync_attention_fp16_splat(inv1);
  HVX_Vector v_zero    = Q6_V_vzero();
  const int  min_valid = validN0 < validN1 ? validN0 : validN1;
  const int  max_valid = validN0 > validN1 ? validN0 : validN1;
  const int  full_both = (min_valid > 0 ? (min_valid < out_cols ? min_valid : out_cols) : 0) & ~63;
  const int  tail_end  = max_valid < out_cols ? max_valid : out_cols;
  int        c         = 0;
  for (; c < full_both; c += 64) {
    HVX_Vector     r0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *) (stage0 + c), v_inv0));
    HVX_Vector     r1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *) (stage1 + c), v_inv1));
    HVX_VectorPair vp = Q6_W_vshuff_VVR(r1, r0, -2);
    HVX_Vector    *lo = (HVX_Vector *) (p_tiles + (size_t) (c >> 5) * 1024) + vi;
    *lo               = Q6_V_lo_W(vp);
    *(lo + 16)        = Q6_V_hi_W(vp);
  }
  for (; c < tail_end; c += 64) {
    HVX_Vector r0 =
      c < validN0 ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *) (stage0 + c), v_inv0)) : v_zero;
    HVX_Vector r1 =
      c < validN1 ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *) (stage1 + c), v_inv1)) : v_zero;
    HVX_VectorPair vp = Q6_W_vshuff_VVR(r1, r0, -2);
    HVX_Vector    *lo = (HVX_Vector *) (p_tiles + (size_t) (c >> 5) * 1024) + vi;
    *lo               = Q6_V_lo_W(vp);
    if (c + 64 <= out_cols) {
      *(lo + 16) = Q6_V_hi_W(vp);
    }
  }
  for (; c < out_cols; c += 64) {
    HVX_Vector *lo = (HVX_Vector *) (p_tiles + (size_t) (c >> 5) * 1024) + vi;
    *lo            = v_zero;
    if (c + 64 <= out_cols) {
      *(lo + 16) = v_zero;
    }
  }
}

// Row-major entry: stage the score row in L1 while reducing its max, then share the tail.
static inline void sync_attention_softmax_row_fp16(__fp16 *row_s, const __fp16 *row_scores16, int validN) {
  __fp16 stage[ATTN_FIXED_WORKSPACE_KV] __attribute__((aligned(128)));
  if (validN > ATTN_FIXED_WORKSPACE_KV) {  // guaranteed by sync_attention_can_group_causal; be defensive
    FARF(ERROR, "softmax_row_fp16 validN overflow: %d", validN);
    return;
  }
  const HVX_Vector v_ninf = ATTN_FP16_NINF_SPLAT;
  HVX_Vector       v_max  = v_ninf;
  int              i      = 0;
  for (; i + 64 <= validN; i += 64) {
    HVX_Vector raw              = vmemu(row_scores16 + i);
    *(HVX_Vector *) (stage + i) = raw;
    v_max                       = Q6_Vhf_vmax_VhfVhf(v_max, raw);
  }
  if (i < validN) {
    HVX_Vector raw              = vmemu(row_scores16 + i);
    *(HVX_Vector *) (stage + i) = raw;
    raw                         = Q6_V_vmux_QVV(Q6_Q_vsetq_R((validN - i) * (int) sizeof(__fp16)), raw, v_ninf);
    v_max                       = Q6_Vhf_vmax_VhfVhf(v_max, raw);
  }
  const float inv = sync_attention_softmax_fp16_exp(stage, validN, sync_attention_fp16_rowmax(v_max));
  sync_attention_softmax_fp16_store_row(row_s, stage, validN, inv);
}

// Read 64 columns of rows (r, r+1) out of the HMX tile layout.
//
// Tile (ox, oy) sits at `tiles[oy * 1024]` and holds 32 rows x 32 columns with rows r and r+1
// interleaved halfword-wise in vector r/2. One vdeal(-2) across the matching vectors of two adjacent
// tiles therefore un-interleaves 64 columns of row r into the low half and of row r+1 into the high
// half -- the same 64-column chunk the row-major softmax loads, except nobody had to write it out in
// row order first. A trailing odd tile has only 32 columns, which a single-vector vdeal gives.
static inline void attn_tile_read_row_pair(const __fp16 *tiles, int vi, int c, int cols, HVX_Vector *r0,
                                           HVX_Vector *r1) {
  const HVX_Vector *p = (const HVX_Vector *) (tiles + (size_t) (c / 32) * 1024) + vi;
  if (c + 64 <= cols) {
    HVX_VectorPair vp = Q6_W_vdeal_VVR(p[16], p[0], -2);
    *r0               = Q6_V_lo_W(vp);
    *r1               = Q6_V_hi_W(vp);
    return;
  }
  HVX_Vector d = Q6_Vh_vdeal_Vh(p[0]);
  *r0          = d;
  *r1          = Q6_V_vror_VR(d, 64);
}

// Softmax over one row pair of an M-tile, reading the QK scores straight out of their HMX tile layout
// (ATTN_SCORES_TILE). Un-interleaving the pair and staging both rows in L1 costs one vdeal per 64
// columns and buys the whole row-major score store on the queue thread.
//
// Both rows go through sync_attention_softmax_fp16_tail, so the arithmetic is identical to the
// row-major path; only the load differs. validN may differ between the two rows (causal), so the
// gather spans the wider one and each row's own extent bounds its max and its exp.
// Core tile-pair softmax operating on non-aliasing __restrict__ staging buffers (VTCM on the hot path,
// stack fallback only when VTCM cannot fit). Keeping stack allocation out of the core eliminates a 16 KB
// frame on the VTCM path and restores software pipelining on Passes 1 and 3.
static __attribute__((noinline)) void sync_attention_softmax_tile_pair_core(
  const __fp16 *__restrict__ s_tiles, __fp16 *__restrict__ p_tiles, __fp16 *__restrict__ stage0,
  __fp16 *__restrict__ stage1, int vi, int cols, int out_cols, int validN0, int validN1) {
  const int        validN    = validN0 > validN1 ? validN0 : validN1;
  const HVX_Vector v_ninf    = ATTN_FP16_NINF_SPLAT;
  HVX_Vector       v_max0    = v_ninf;
  HVX_Vector       v_max1    = v_ninf;
  const int        min_valid = validN0 < validN1 ? validN0 : validN1;
  const int        full_both = (min_valid > 0 ? (min_valid < cols ? min_valid : cols) : 0) & ~63;
  int              c         = 0;
  for (; c < full_both; c += 64) {
    const HVX_Vector *p          = (const HVX_Vector *) (s_tiles + (size_t) (c >> 5) * 1024) + vi;
    HVX_VectorPair    vp         = Q6_W_vdeal_VVR(p[16], p[0], -2);
    HVX_Vector        r0         = Q6_V_lo_W(vp);
    HVX_Vector        r1         = Q6_V_hi_W(vp);
    *(HVX_Vector *) (stage0 + c) = r0;
    *(HVX_Vector *) (stage1 + c) = r1;
    v_max0                       = Q6_Vhf_vmax_VhfVhf(v_max0, r0);
    v_max1                       = Q6_Vhf_vmax_VhfVhf(v_max1, r1);
  }
  for (; c < validN; c += 64) {
    HVX_Vector r0, r1;
    attn_tile_read_row_pair(s_tiles, vi, c, cols, &r0, &r1);
    *(HVX_Vector *) (stage0 + c) = r0;
    *(HVX_Vector *) (stage1 + c) = r1;
    const int n0                 = validN0 - c;
    const int n1                 = validN1 - c;
    if (n0 > 0) {
      v_max0 =
        Q6_Vhf_vmax_VhfVhf(v_max0, n0 < 64 ? Q6_V_vmux_QVV(Q6_Q_vsetq_R(n0 * (int) sizeof(__fp16)), r0, v_ninf) : r0);
    }
    if (n1 > 0) {
      v_max1 =
        Q6_Vhf_vmax_VhfVhf(v_max1, n1 < 64 ? Q6_V_vmux_QVV(Q6_Q_vsetq_R(n1 * (int) sizeof(__fp16)), r1, v_ninf) : r1);
    }
  }
  float sum0 = 0.0f, sum1 = 0.0f;
  sync_attention_softmax_fp16_exp_sum_pair(stage0, stage1, validN0, validN1, sync_attention_fp16_rowmax(v_max0),
                                           validN1 > 0 ? sync_attention_fp16_rowmax(v_max1) : v_ninf, &sum0, &sum1);
  const float inv0 = sum0 > 0.0f ? 1.0f / sum0 : 0.0f;
  const float inv1 = (validN1 > 0 && sum1 > 0.0f) ? 1.0f / sum1 : 0.0f;
  sync_attention_softmax_fp16_store_tile_pair(p_tiles, stage0, stage1, vi, out_cols, validN0, validN1, inv0, inv1);
}

static __attribute__((noinline)) void sync_attention_softmax_tile_pair_stack(const __fp16 *s_tiles, __fp16 *p_tiles,
                                                                             int vi, int cols, int out_cols,
                                                                             int validN0, int validN1) {
  __fp16 stage0[ATTN_FIXED_WORKSPACE_KV] __attribute__((aligned(128)));
  __fp16 stage1[ATTN_FIXED_WORKSPACE_KV] __attribute__((aligned(128)));
  sync_attention_softmax_tile_pair_core(s_tiles, p_tiles, stage0, stage1, vi, cols, out_cols, validN0, validN1);
}

static inline void sync_attention_softmax_tile_pair(const __fp16 *s_tiles, __fp16 *p_tiles, int vi, int cols,
                                                    int out_cols, int validN0, int validN1, __fp16 *stage_vtcm) {
  const int validN = validN0 > validN1 ? validN0 : validN1;
  if (validN > ATTN_FIXED_WORKSPACE_KV) {  // guaranteed by sync_attention_can_group_causal; be defensive
    FARF(ERROR, "softmax_tile_pair validN overflow: %d", validN);
    return;
  }
  if (stage_vtcm != NULL) {
    const size_t stage_row_elems = ((size_t) cols + 63u) & ~(size_t) 63u;
    sync_attention_softmax_tile_pair_core(s_tiles, p_tiles, stage_vtcm, stage_vtcm + stage_row_elems, vi, cols,
                                          out_cols, validN0, validN1);
  } else {
    sync_attention_softmax_tile_pair_stack(s_tiles, p_tiles, vi, cols, out_cols, validN0, validN1);
  }
}

static inline float sync_attention_fp16_bits_to_f32(uint16_t bits) {
  union {
    uint16_t u;
    __fp16 h;
  } x;

  x.u = bits;
  return (float) x.h;
}

static inline HVX_Vector sync_attention_f32_splat(float value) {
  union {
    float   f;
    int32_t i;
  } u;

  u.f = value;
  return Q6_V_vsplat_R(u.i);
}

// Online-softmax variant over a 1024-col KV super-block: writes normalized P = exp(S - m_blk) / l_blk
// in tile layout (keeping SV inputs in [0, 1] with zero HMX fp16 overflow) and returns (m_blk, l_blk)
// for each row of the pair. Staging uses VTCM when available (4 KB/worker).
static __attribute__((noinline)) void sync_attention_softmax_tile_pair_online_core(
  const __fp16 *__restrict__ s_tiles, __fp16 *__restrict__ p_tiles, __fp16 *__restrict__ stage0,
  __fp16 *__restrict__ stage1, int vi, int cols, int out_cols, int validN0, int validN1, float *out_m0, float *out_l0,
  float *out_m1, float *out_l1) {
  const int validN = validN0 > validN1 ? validN0 : validN1;
  if (validN <= 0) {
    *out_m0 = -65504.0f;
    *out_l0 = 0.0f;
    *out_m1 = -65504.0f;
    *out_l1 = 0.0f;
    sync_attention_softmax_fp16_store_tile_pair(p_tiles, stage0, stage1, vi, out_cols, 0, 0, 0.0f, 0.0f);
    return;
  }
  const HVX_Vector v_ninf    = ATTN_FP16_NINF_SPLAT;
  HVX_Vector       v_max0    = v_ninf;
  HVX_Vector       v_max1    = v_ninf;
  const int        min_valid = validN0 < validN1 ? validN0 : validN1;
  const int        full_both = (min_valid > 0 ? (min_valid < cols ? min_valid : cols) : 0) & ~63;
  int              c         = 0;
  for (; c < full_both; c += 64) {
    const HVX_Vector *p          = (const HVX_Vector *) (s_tiles + (size_t) (c >> 5) * 1024) + vi;
    HVX_VectorPair    vp         = Q6_W_vdeal_VVR(p[16], p[0], -2);
    HVX_Vector        r0         = Q6_V_lo_W(vp);
    HVX_Vector        r1         = Q6_V_hi_W(vp);
    *(HVX_Vector *) (stage0 + c) = r0;
    *(HVX_Vector *) (stage1 + c) = r1;
    v_max0                       = Q6_Vhf_vmax_VhfVhf(v_max0, r0);
    v_max1                       = Q6_Vhf_vmax_VhfVhf(v_max1, r1);
  }
  for (; c < validN; c += 64) {
    HVX_Vector r0, r1;
    attn_tile_read_row_pair(s_tiles, vi, c, cols, &r0, &r1);
    *(HVX_Vector *) (stage0 + c) = r0;
    *(HVX_Vector *) (stage1 + c) = r1;
    const int n0                 = validN0 - c;
    const int n1                 = validN1 - c;
    if (n0 > 0) {
      v_max0 =
        Q6_Vhf_vmax_VhfVhf(v_max0, n0 < 64 ? Q6_V_vmux_QVV(Q6_Q_vsetq_R(n0 * (int) sizeof(__fp16)), r0, v_ninf) : r0);
    }
    if (n1 > 0) {
      v_max1 =
        Q6_Vhf_vmax_VhfVhf(v_max1, n1 < 64 ? Q6_V_vmux_QVV(Q6_Q_vsetq_R(n1 * (int) sizeof(__fp16)), r1, v_ninf) : r1);
    }
  }
  float      m0 = -65504.0f, l0 = 0.0f, inv0 = 0.0f;
  float      m1 = -65504.0f, l1 = 0.0f, inv1 = 0.0f;
  HVX_Vector v_rm0 = v_ninf;
  HVX_Vector v_rm1 = v_ninf;
  if (validN0 > 0) {
    v_rm0 = sync_attention_fp16_rowmax(v_max0);
    m0    = sync_attention_fp16_bits_to_f32((uint16_t) (Q6_R_vextract_VR(v_rm0, 0) & 0xffffu));
  }
  if (validN1 > 0) {
    v_rm1 = sync_attention_fp16_rowmax(v_max1);
    m1    = sync_attention_fp16_bits_to_f32((uint16_t) (Q6_R_vextract_VR(v_rm1, 0) & 0xffffu));
  }
  sync_attention_softmax_fp16_exp_sum_pair(stage0, stage1, validN0, validN1, v_rm0, v_rm1, &l0, &l1);
  inv0    = (validN0 > 0 && l0 > 0.0f) ? 1.0f / l0 : 0.0f;
  inv1    = (validN1 > 0 && l1 > 0.0f) ? 1.0f / l1 : 0.0f;
  *out_m0 = m0;
  *out_l0 = l0;
  *out_m1 = m1;
  *out_l1 = l1;
  sync_attention_softmax_fp16_store_tile_pair(p_tiles, stage0, stage1, vi, out_cols, validN0, validN1, inv0, inv1);
}

static __attribute__((noinline)) void sync_attention_softmax_tile_pair_online_stack(
  const __fp16 *s_tiles, __fp16 *p_tiles, int vi, int cols, int out_cols, int validN0, int validN1, float *out_m0,
  float *out_l0, float *out_m1, float *out_l1) {
  if (validN0 > 1024) {
    validN0 = 1024;
  }
  if (validN1 > 1024) {
    validN1 = 1024;
  }
  __fp16 stage0[1024] __attribute__((aligned(128)));
  __fp16 stage1[1024] __attribute__((aligned(128)));
  sync_attention_softmax_tile_pair_online_core(s_tiles, p_tiles, stage0, stage1, vi, cols, out_cols, validN0, validN1,
                                               out_m0, out_l0, out_m1, out_l1);
}

static inline void sync_attention_softmax_tile_pair_online(const __fp16 *s_tiles, __fp16 *p_tiles, int vi, int cols,
                                                           int out_cols, int validN0, int validN1, float *out_m0,
                                                           float *out_l0, float *out_m1, float *out_l1,
                                                           __fp16 *stage_vtcm) {
  if (stage_vtcm != NULL) {
    const size_t stage_row_elems = ((size_t) cols + 63u) & ~(size_t) 63u;
    sync_attention_softmax_tile_pair_online_core(s_tiles, p_tiles, stage_vtcm, stage_vtcm + stage_row_elems, vi, cols,
                                                 out_cols, validN0, validN1, out_m0, out_l0, out_m1, out_l1);
  } else {
    sync_attention_softmax_tile_pair_online_stack(s_tiles, p_tiles, vi, cols, out_cols, validN0, validN1, out_m0,
                                                  out_l0, out_m1, out_l1);
  }
}

static inline int sync_attention_prepare_online_row(const SyncAttentionTaskState* state, float* row_scores,
                                                    __fp16* row_s, int row, int page_start, int page_valid,
                                                    int global_q, float* row_max, float* row_sum,
                                                    float* row_scale) {
  int valid = page_valid;
  if (state->mask_stride < 0) {
    int validN = sync_attention_causal_valid_end(state, global_q + 1);
    valid = validN - page_start;
    if (valid > page_valid) valid = page_valid;
  } else if (state->mask != NULL && state->mask_stride > 0) {
    int maskStartPos = sync_attention_mask_start_pos(state);
    int overlap_start = maskStartPos - page_start;
    if (overlap_start < 0) overlap_start = 0;
    if (overlap_start < valid) {
      int mask_offset = page_start + overlap_start - maskStartPos;
      int overlap_len = valid - overlap_start;
      const __fp16* mask_h = (const __fp16*)state->mask + (size_t)global_q * state->mask_stride + mask_offset;
      sync_attention_add_mask_fp16(row_scores + overlap_start, mask_h, overlap_len);
    }
  }
  if (valid <= 0) {
    row_scale[row] = 1.0f;
    sync_attention_zero_fp16(row_s, page_valid);
    return 0;
  }

  float block_max = sync_attention_max_f32(row_scores, valid);
  if (block_max <= -1e30f) {
    row_scale[row] = 1.0f;
    sync_attention_zero_fp16(row_s, page_valid);
    return 0;
  }
  float old_max = row_max[row];
  float old_sum = row_sum[row];
  float new_max = old_sum > 0.0f ? (old_max > block_max ? old_max : block_max) : block_max;
  float old_scale = old_sum > 0.0f ? expf(old_max - new_max) : 0.0f;
  row_scale[row] = old_scale;
  // exp_and_sum already subtracts the max it is handed, so pass new_max instead of pre-subtracting it in
  // a separate pass over the row.
  float block_sum = sync_attention_exp_and_sum(row_scores, valid, new_max);
  sync_attention_normalize_to_fp16(row_s, row_scores, valid, 1.0f);
  if (valid < page_valid) {
    sync_attention_zero_fp16(row_s + valid, page_valid - valid);
  }
  row_max[row] = new_max;
  row_sum[row] = old_sum * old_scale + block_sum;
  return 1;
}

// accum = accum * row_scale[r] + src, one packed row (64 fp16 = exactly one HVX vector) at a time. This
// is the online-softmax rescale fused with the block accumulation: done as two passes it reads and writes
// accum twice.
static inline void sync_attention_rescale_add_packed_rows(__fp16 *accum, const __fp16 *src, int rows, int head_dim,
                                                          const float *row_scale) {
  int packs = head_dim / 64;
  for (int p = 0; p < packs; ++p) {
    __fp16       *a_base = accum + (size_t) p * rows * 64;
    const __fp16 *s_base = src + (size_t) p * rows * 64;
    for (int r = 0; r < rows; ++r) {
      HVX_Vector v_scale = sync_attention_fp16_splat(row_scale[r]);
      __fp16    *a       = a_base + (size_t) r * 64;
      HVX_Vector scaled  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vmemu(a), v_scale));
      vmemu(a)           = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(scaled, vmemu(s_base + (size_t) r * 64)));
    }
  }
}

static inline void sync_attention_copy_scaled_packed_output(__fp16* dst, const __fp16* src, int rows,
                                                            int output_stride, int row_offset, int head_dim,
                                                            const float* row_sum) {
  int packs = head_dim / 64;
  for (int p = 0; p < packs; ++p) {
    const __fp16* s_base = src + (size_t)p * rows * 64;
    __fp16* d_base = dst + (size_t)p * output_stride * 64 + row_offset * 64;
    for (int r = 0; r < rows; ++r) {
      float         inv   = row_sum[r] > 0.0f ? 1.0f / row_sum[r] : 0.0f;
      HVX_Vector    v_inv = sync_attention_fp16_splat(inv);
      const __fp16 *s     = s_base + (size_t) r * 64;
      __fp16       *d     = d_base + (size_t) r * 64;
      vmemu(d)            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vmemu(s), v_inv));
    }
  }
}

static inline void sync_attention_copy_decode_group_output(__fp16* O, const __fp16* packed_O, int head_base,
                                                           int group_heads, int head_dim, const float* row_sum) {
  for (int h = 0; h < group_heads; ++h) {
    __fp16* dst = O + (size_t)(head_base + h) * head_dim;
    for (int pack = 0; pack < head_dim / 64; ++pack) {
      const __fp16* src = packed_O + (size_t)(pack * group_heads + h) * 64;
      if (row_sum == NULL) {
        memcpy(dst + pack * 64, src, 64 * sizeof(__fp16));
      } else {
        float      scale       = row_sum[h] > 0.0f ? 1.0f / row_sum[h] : 0.0f;
        HVX_Vector v_scale     = sync_attention_fp16_splat(scale);
        vmemu(dst + pack * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vmemu(src), v_scale));
      }
    }
  }
}

static void sync_attention_process_online_pages(const SyncAttentionTaskState* state, int task_id, int worker_index,
                                                int decode_grouped) {
  const int rows = decode_grouped ? state->gqa_factor : state->qo_len;
  const int kv_head = decode_grouped ? task_id : task_id / state->gqa_factor;
  const int head_base = decode_grouped ? task_id * state->gqa_factor : task_id;
  const int q_stride = decode_grouped ? state->head_dim : state->qo_stride;
  const __fp16* q_ptr = state->Q + (size_t)head_base * state->head_dim;
  uint8_t* worker_workspace = sync_attention_worker_workspace(state, worker_index);
  float* scores = NULL;
  __fp16* linear_S = NULL;
  __fp16* accum_O = NULL;
  __fp16* temp_O = NULL;
  __fp16* page_temp_O = NULL;
  float* row_max = NULL;
  float* row_sum = NULL;
  float* row_scale = NULL;
  sync_attention_page_block_offsets(state, worker_workspace, &scores, &linear_S, &accum_O, &temp_O, &row_max,
                                    &row_sum, &row_scale, rows);
  page_temp_O = temp_O;

  sync_attention_reset_online_rows(row_max, row_sum, row_scale, rows);
  sync_attention_zero_packed_output(accum_O, rows, rows, 0, state->K_dim_padded);

  for (int page = 0; page < state->page_count; page += state->online_block_pages) {
    int block_start = page * state->page_size;
    if (block_start >= state->N) break;
    int block_valid = state->N - block_start;
    if (block_valid > state->online_block_size) block_valid = state->online_block_size;
    if (block_valid <= 0) continue;
    int page_end = page + state->online_block_pages;
    if (page_end > state->page_count) page_end = state->page_count;

    sync_attention_run_page_qk_block(state, scores, q_ptr, rows, q_stride, kv_head, page, page_end,
                                     block_start, block_valid);

    int any_valid = 0;
    for (int r = 0; r < rows; ++r) {
      any_valid |= sync_attention_prepare_online_row(state,
                                                     scores + (size_t)r * state->online_block_size,
                                                     linear_S + (size_t)r * state->online_block_size,
                                                     r, block_start, block_valid, decode_grouped ? 0 : r,
                                                     row_max, row_sum, row_scale);
    }
    if (!any_valid) {
      continue;
    }

    sync_attention_run_page_sv_block(state, temp_O, page_temp_O, linear_S, rows, kv_head, page, page_end,
                                     block_start, block_valid);
    sync_attention_rescale_add_packed_rows(accum_O, temp_O, rows, state->K_dim_padded, row_scale);
  }

  if (!decode_grouped) {
    __fp16* head_O = state->O + (size_t)task_id * (state->head_dim / 64) * state->qo_total_len * 64;
    sync_attention_copy_scaled_packed_output(head_O, accum_O, rows, state->qo_total_len, state->q_offset,
                                             state->K_dim_padded, row_sum);
    return;
  }
  sync_attention_copy_decode_group_output(state->O, accum_O, head_base, rows, state->head_dim, row_sum);
}

static inline int sync_attention_use_prefill64_blocks(const SyncAttentionTaskState* state) {
  return state->seq_current == 0 && state->qo_len == state->N && state->N <= 128;
}

static inline void sync_attention_clear_linear_block(__fp16* linear_S, const SyncAttentionTaskState* state,
                                                     int q_begin, int q_rows, int block_valid_end) {
  __fp16* block_s = linear_S + (size_t)q_begin * state->N_padded;
  if (block_valid_end == 64 && state->N_padded > 64) {
    HVX_Vector v_zero = Q6_V_vzero();
    for (int r = 0; r < q_rows; ++r) {
      vmemu(block_s + (size_t)r * state->N_padded) = v_zero;
    }
    return;
  }
  memset(block_s, 0, (size_t)q_rows * state->N_padded * sizeof(__fp16));
}

static inline void sync_attention_run_causal_qk_block(const SyncAttentionTaskState* state, float* scores,
                                                      int head_id, int h_kv, int q_begin, int q_rows,
                                                      int block_valid_end, int block_valid_end_padded) {
  const __fp16* q_ptr = state->Q + (size_t)q_begin * state->qo_stride + head_id * state->head_dim;
  if (state->page_count > 0) {
    sync_attention_run_page_qk(state, scores, q_ptr, q_rows, state->qo_stride, q_begin, h_kv, block_valid_end);
  } else {
    run_locked_attn_hmx_matmul_ex((uint8_t*)scores, (uint8_t*)q_ptr, (uint8_t*)state->pastK,
                                  q_rows, state->head_dim, block_valid_end_padded, state->K_dim_padded,
                                  state->qo_stride, ATTN_HMX_OUT_LINEAR_FP32_SCALED, state->scale,
                                  ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, h_kv, state->n_kv_heads,
                                  state->N_padded, q_begin, state->kernel_vtcm_base);
  }
}

static inline void sync_attention_normalize_causal_block(const SyncAttentionTaskState* state, float* scores,
                                                         __fp16* linear_S, int q_begin, int q_rows,
                                                         int block_valid_end, int linear_precleared) {
  for (int q_i = q_begin; q_i < q_begin + q_rows; ++q_i) {
    float* row_scores = &scores[(size_t)q_i * state->N_padded];
    __fp16* row_s = linear_S + (size_t)q_i * state->N_padded;
    int validN = sync_attention_causal_valid_end(state, q_i + 1);
    sync_attention_softmax_row(row_s, row_scores, validN);
    if (!linear_precleared && validN < block_valid_end) {
      sync_attention_zero_fp16(row_s + validN, block_valid_end - validN);
    }
  }
}

static inline void sync_attention_run_causal_sv_block(const SyncAttentionTaskState* state, __fp16* head_O,
                                                      __fp16* temp_O, __fp16* linear_S, int h_kv, int q_begin,
                                                      int q_rows, int block_valid_end) {
  const __fp16* block_s = linear_S + (size_t)q_begin * state->N_padded;
  const int output_stride = state->qo_total_len;
  const int output_row_offset = state->q_offset + q_begin;
  if (state->page_count > 0) {
    sync_attention_run_page_sv(state, head_O, temp_O, block_s, q_rows, output_stride, output_row_offset, h_kv,
                               block_valid_end);
  } else {
    run_locked_attn_hmx_matmul_ex((uint8_t*)head_O, (uint8_t*)block_s, (uint8_t*)state->pastV,
                                  q_rows, block_valid_end, state->K_dim_padded, state->N_padded,
                                  state->N_padded, ATTN_HMX_OUT_PACKED_FP16, 1.0f,
                                  ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, h_kv, state->n_kv_heads,
                                  output_stride, output_row_offset, state->kernel_vtcm_base);
  }
}

static void sync_attention_process_head(const SyncAttentionTaskState* state, int head_id, int worker_index) {
  const int h_kv = head_id / state->gqa_factor;
  if (sync_attention_try_page_causal_len2(state, head_id, worker_index)) {
    return;
  }
  if (state->online_pages) {
    sync_attention_process_online_pages(state, head_id, worker_index, 0);
    return;
  }

  uint8_t* worker_workspace = sync_attention_worker_workspace(state, worker_index);
  float* scores = NULL;
  __fp16* linear_S = NULL;
  __fp16* temp_O = NULL;
  sync_attention_workspace_offsets(state, worker_workspace, state->qo_len, &scores, &linear_S, &temp_O);
  // Scores go to VTCM when sync_attention_try_vtcm_workspace could place them there, so neither the QK
  // store nor the softmax reads reach DDR. linear_S stays in DDR on purpose: this path's SV matmul DMAs
  // its activation, and only the grouped-causal pages branches can transform straight out of VTCM.
  if (state->scores_vtcm != NULL) {
    scores = (float*)(state->scores_vtcm + (size_t)worker_index * state->scores_vtcm_stride);
  }
  __fp16* head_O = state->O + (size_t)head_id * (state->head_dim / 64) * state->qo_total_len * 64;

  if (state->mask_stride < 0) {
    int q_block_rows = sync_attention_use_prefill64_blocks(state) ? 64 : 32;
    int prezero_linear_s = (q_block_rows == 64);
    for (int q_begin = 0; q_begin < state->qo_len; q_begin += q_block_rows) {
      int q_rows = state->qo_len - q_begin;
      if (q_rows > q_block_rows) {
        q_rows = q_block_rows;
      }
      int block_valid_end = sync_attention_causal_valid_end(state, q_begin + q_rows);
      int block_valid_end_padded = (block_valid_end + 31) & ~31;
      if (block_valid_end_padded <= 0) {
        continue;
      }
      if (prezero_linear_s) {
        sync_attention_clear_linear_block(linear_S, state, q_begin, q_rows, block_valid_end);
      }

      sync_attention_run_causal_qk_block(state, scores, head_id, h_kv, q_begin, q_rows,
                                         block_valid_end, block_valid_end_padded);
      sync_attention_normalize_causal_block(state, scores, linear_S, q_begin, q_rows,
                                            block_valid_end, prezero_linear_s);
      sync_attention_run_causal_sv_block(state, head_O, temp_O, linear_S, h_kv, q_begin,
                                         q_rows, block_valid_end);
    }
    return;
  }

  unsigned long long _as = AS_T0();
  if (state->page_count > 0) {
    sync_attention_run_page_qk(state, scores, state->Q + head_id * state->head_dim, state->qo_len, state->qo_stride,
                               0, h_kv, state->N);
  } else {
    run_locked_attn_hmx_matmul((uint8_t*)scores, (uint8_t*)(state->Q + head_id * state->head_dim), (uint8_t*)state->pastK,
                               state->qo_len, state->head_dim, state->N_padded, state->K_dim_padded, state->qo_stride,
                               state->scores_fp16 ? ATTN_HMX_OUT_LINEAR_FP16_SCALED : ATTN_HMX_OUT_LINEAR_FP32_SCALED,
                               state->scale, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, h_kv,
                               state->n_kv_heads, state->kernel_vtcm_base);
  }
  AS_ADD(1, _as);

  int maskStartPos = sync_attention_mask_start_pos(state);

  _as = AS_T0();
  const __fp16* scores16 = (const __fp16*)scores;
  for (int q_i = 0; q_i < state->qo_len; ++q_i) {
    float* row_scores = &scores[q_i * state->N_padded];
    __fp16* row_s = linear_S + (size_t)q_i * state->N_padded;
    int validN = state->N;
    if (state->mask != NULL && state->mask_stride > 0 && !state->mask_zero) {
      const float* m_ptr = state->mask + (size_t)q_i * state->mask_stride;
      sync_attention_add_mask(row_scores, m_ptr, state->N, maskStartPos);
    }
    if (state->scores_fp16) {
      sync_attention_softmax_row_fp16(row_s, scores16 + (size_t)q_i * state->N_padded, validN);
    } else {
      sync_attention_softmax_row(row_s, row_scores, validN);
    }
    if (validN < state->N) {
      sync_attention_zero_fp16(row_s + validN, state->N - validN);
    }
  }
  AS_ADD(2, _as);

  _as = AS_T0();
  if (state->page_count > 0) {
    sync_attention_run_page_sv(state, head_O, temp_O, linear_S, state->qo_len, state->qo_total_len, state->q_offset,
                               h_kv, state->N);
  } else {
    run_locked_attn_hmx_matmul_ex((uint8_t*)head_O, (uint8_t*)linear_S, (uint8_t*)state->pastV, state->qo_len,
                                  state->N, state->K_dim_padded, state->N_padded, state->N_padded,
                                  ATTN_HMX_OUT_PACKED_FP16, 1.0f, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, h_kv,
                                  state->n_kv_heads, state->qo_total_len, state->q_offset,
                                  state->kernel_vtcm_base);
  }
  AS_ADD(3, _as);
}

static inline int sync_attention_decode_group_q_rows(const SyncAttentionTaskState* state) {
  if (state->causal_group_q_rows > 0) {
    return state->causal_group_q_rows;
  }
  if (sync_attention_can_group_causal(state->qo_len, state->seq_current, state->N - state->seq_current,
                                      state->total_heads * state->gqa_factor, state->total_heads, state->head_dim,
                                      state->N, state->mask_stride, state->workspace_kv, state->kv_chunk)) {
    int q_rows =
      sync_attention_causal_group_q_rows(state->qo_len, state->N, state->head_dim, state->gqa_factor, state->kv_chunk);
    if (MNN_ATTENTION_HMX_COMBINE_DECODE && state->page_count > 0 && state->seq_current >= state->page_size) {
      int page_fast_q_rows = 32 / state->gqa_factor;
      if (page_fast_q_rows < 1) {
        page_fast_q_rows = 1;
      }
      if (q_rows > page_fast_q_rows) {
        q_rows = page_fast_q_rows;
      }
    }
    return q_rows;
  }
  int group_q_rows = 32 / state->gqa_factor;
  if (group_q_rows < 1) group_q_rows = 1;
  if (group_q_rows > state->qo_len) group_q_rows = state->qo_len;
  return group_q_rows;
}

// q_block < 0 processes every q block of this kv_head (decode, and the un-split prefill path);
// q_block >= 0 processes only that one block, which is how the grouped-causal prefill path gets
// n_kv_heads * causal_q_blocks tasks instead of n_kv_heads. Blocks are independent: each derives its
// own causal extent from q_base and writes its own rows of O.
// Move 8 KB of super-block online-softmax state out of sync_attention_process_decode_group's
// frame so the common <=2048 path keeps a small stack frame.
static __attribute__((noinline)) void sync_attention_decode_group_superblock(
  const SyncAttentionTaskState *state, float *o_acc, float *scores, __fp16 *linear_S, __fp16 *packed_Q, __fp16 *sv_O,
  __fp16 *stage_vtcm, int rows, int tile_pages, int tile_cols, int block_valid_end, int kv_head, int q_base,
  int group_heads, int n_packs, int np, int head_base, size_t o_hstep, size_t o_pstep, int o_aligned) {
  float row_m[512];
  float row_l[512];
  float blk_m[512];
  float blk_l[512];
  for (int r = 0; r < rows; ++r) {
    row_m[r] = -65504.0f;
    row_l[r] = 0.0f;
  }
  int has_acc = 0;

  for (int p0 = 0; p0 * state->page_size < block_valid_end; p0 += tile_pages) {
    const int sb_start = p0 * state->page_size;
    int       sb_valid = block_valid_end - sb_start;
    if (sb_valid > tile_cols) {
      sb_valid = tile_cols;
    }
    int p1 = p0 + tile_pages;
    if (p1 > state->page_count) {
      p1 = state->page_count;
    }

    if (state->async_push != NULL && sb_start + sb_valid > state->async_push_seq_begin) {
      sync_attention_wait_async_push(state);
    }

    SyncAttentionTaskState sub = *state;
    sub.pastKPages             = state->pastKPages + p0;
    sub.pastVPages             = state->pastVPages + p0;
    sub.page_count             = p1 - p0;
    sub.N                      = sb_valid;
    sub.N_padded               = tile_cols;
    sub.async_push             = NULL;
    sub.kv_quant_start_page    = (state->kv_quant_start_page > p0) ? (state->kv_quant_start_page - p0) : 0;

    sync_attention_run_page_qk(&sub, scores, packed_Q, rows, state->head_dim, 0, kv_head, sb_valid);

    __fp16   *scores16 = (__fp16 *) scores;
    const int out_cols = (sb_valid + 31) & ~31;
    for (int row = 0; row < rows; row += 2) {
      const int ox = row >> 5;
      const int vi = (row & 31) >> 1;
      int       v0 = sync_attention_causal_valid_end(state, q_base + row / group_heads + 1) - sb_start;
      int       v1 = (row + 1 < rows) ?
                       (sync_attention_causal_valid_end(state, q_base + (row + 1) / group_heads + 1) - sb_start) :
                       0;
      if (v0 < 0) {
        v0 = 0;
      }
      if (v0 > sb_valid) {
        v0 = sb_valid;
      }
      if (v1 < 0) {
        v1 = 0;
      }
      if (v1 > sb_valid) {
        v1 = sb_valid;
      }
      float dummy_m = 0.0f, dummy_l = 0.0f;
      sync_attention_softmax_tile_pair_online(scores16 + (size_t) ox * tile_cols * 32,
                                              linear_S + (size_t) ox * tile_cols * 32, vi, tile_cols, out_cols, v0, v1,
                                              &blk_m[row], &blk_l[row], (row + 1 < rows) ? &blk_m[row + 1] : &dummy_m,
                                              (row + 1 < rows) ? &blk_l[row + 1] : &dummy_l, stage_vtcm);
    }

    sync_attention_run_page_sv(&sub, sv_O, sv_O, linear_S, rows, rows, 0, kv_head, sb_valid);

    for (int row = 0; row < rows; row += 2) {
      const int ox     = row >> 5;
      const int vi     = (row & 31) >> 1;
      const int has_r1 = (row + 1 < rows);
      float     c_old0 = 0.0f, c_blk0 = 0.0f;
      float     c_old1 = 0.0f, c_blk1 = 0.0f;
      int       upd0 = 0;
      int       upd1 = 0;

      if (!has_acc) {
        row_m[row] = blk_m[row];
        row_l[row] = blk_l[row];
        upd0       = 1;
        if (has_r1) {
          row_m[row + 1] = blk_m[row + 1];
          row_l[row + 1] = blk_l[row + 1];
          upd1           = 1;
        }
      } else {
        if (blk_l[row] > 0.0f) {
          if (row_l[row] <= 0.0f) {
            row_m[row] = blk_m[row];
            row_l[row] = blk_l[row];
            c_old0     = 0.0f;
            c_blk0     = 1.0f;
          } else {
            const float mn  = row_m[row] > blk_m[row] ? row_m[row] : blk_m[row];
            const float wo  = row_l[row] * expf(row_m[row] - mn);
            const float wb  = blk_l[row] * expf(blk_m[row] - mn);
            const float ln  = wo + wb;
            const float inv = ln > 0.0f ? 1.0f / ln : 0.0f;
            row_m[row]      = mn;
            row_l[row]      = ln;
            c_old0          = wo * inv;
            c_blk0          = wb * inv;
          }
          upd0 = 2;
        }
        if (has_r1 && blk_l[row + 1] > 0.0f) {
          if (row_l[row + 1] <= 0.0f) {
            row_m[row + 1] = blk_m[row + 1];
            row_l[row + 1] = blk_l[row + 1];
            c_old1         = 0.0f;
            c_blk1         = 1.0f;
          } else {
            const float mn  = row_m[row + 1] > blk_m[row + 1] ? row_m[row + 1] : blk_m[row + 1];
            const float wo  = row_l[row + 1] * expf(row_m[row + 1] - mn);
            const float wb  = blk_l[row + 1] * expf(blk_m[row + 1] - mn);
            const float ln  = wo + wb;
            const float inv = ln > 0.0f ? 1.0f / ln : 0.0f;
            row_m[row + 1]  = mn;
            row_l[row + 1]  = ln;
            c_old1          = wo * inv;
            c_blk1          = wb * inv;
          }
          upd1 = 2;
        }
      }
      if (!upd0 && !upd1) {
        continue;
      }
      const HVX_Vector v_co0 = sync_attention_f32_splat(c_old0);
      const HVX_Vector v_cb0 = sync_attention_f32_splat(c_blk0);
      const HVX_Vector v_co1 = sync_attention_f32_splat(c_old1);
      const HVX_Vector v_cb1 = sync_attention_f32_splat(c_blk1);

      for (int pack_idx = 0; pack_idx < n_packs; ++pack_idx) {
        const HVX_Vector *t0 = (const HVX_Vector *) (sv_O + ((size_t) ox * np + pack_idx * 2) * 1024);
        const HVX_Vector *t1 = (const HVX_Vector *) (sv_O + ((size_t) ox * np + pack_idx * 2 + 1) * 1024);
        HVX_VectorPair    vp = Q6_W_vdeal_VVR(t1[vi], t0[vi], -2);
        if (upd0) {
          HVX_VectorPair sf0  = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp)));
          HVX_Vector    *acc0 = (HVX_Vector *) (o_acc + ((size_t) row * n_packs + pack_idx) * 64);
          if (upd0 == 1) {
            acc0[0] = Q6_V_lo_W(sf0);
            acc0[1] = Q6_V_hi_W(sf0);
          } else {
            acc0[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc0[0], v_co0),
                                                                   Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf0), v_cb0)));
            acc0[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc0[1], v_co0),
                                                                   Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf0), v_cb0)));
          }
        }
        if (upd1) {
          HVX_VectorPair sf1  = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp)));
          HVX_Vector    *acc1 = (HVX_Vector *) (o_acc + ((size_t) (row + 1) * n_packs + pack_idx) * 64);
          if (upd1 == 1) {
            acc1[0] = Q6_V_lo_W(sf1);
            acc1[1] = Q6_V_hi_W(sf1);
          } else {
            acc1[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc1[0], v_co1),
                                                                   Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf1), v_cb1)));
            acc1[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc1[1], v_co1),
                                                                   Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf1), v_cb1)));
          }
        }
      }
    }
    has_acc = 1;
  }

  int q0 = 0, h0 = 0;
  for (int row = 0; row < rows; ++row) {
    __fp16 *dst = state->O + (size_t) (head_base + h0) * o_hstep + (size_t) (state->q_offset + q_base + q0) * 64;
    for (int pack_idx = 0; pack_idx < n_packs; ++pack_idx) {
      const HVX_Vector *acc = (const HVX_Vector *) (o_acc + ((size_t) row * n_packs + pack_idx) * 64);
      HVX_Vector        out = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(acc[0], acc[1]));
      if (o_aligned) {
        vmem((HVX_Vector *) (dst + (size_t) pack_idx * o_pstep)) = out;
      } else {
        vmemu(dst + (size_t) pack_idx * o_pstep) = out;
      }
    }
    if (++h0 >= group_heads) {
      h0 = 0;
      ++q0;
    }
  }
}

static void sync_attention_process_decode_group(const SyncAttentionTaskState *state, int kv_head, int worker_index,
                                                int q_block) {
  if (state->online_pages) {
    sync_attention_process_online_pages(state, kv_head, worker_index, 1);
    return;
  }
  const int group_heads = state->gqa_factor;
  const int head_base = kv_head * group_heads;
  int group_q_rows = sync_attention_decode_group_q_rows(state);
  const int group_rows = group_heads * group_q_rows;

  uint8_t* worker_workspace = sync_attention_worker_workspace(state, worker_index);
  float* scores = NULL;
  __fp16* linear_S = NULL;
  __fp16* temp_O = NULL;
  sync_attention_workspace_offsets(state, worker_workspace, group_rows, &scores, &linear_S, &temp_O);
  // Redirect to whichever VTCM regions sync_attention_try_vtcm_workspace managed to place. The two are
  // independent: a long sequence gets scores resident while linear_S / temp_O stay in DDR.
  if (state->scores_vtcm != NULL) {
    scores = (float *) (state->scores_vtcm + (size_t) worker_index * state->scores_vtcm_stride);
  }
  if (state->act_vtcm != NULL) {
    uint8_t *act = state->act_vtcm + (size_t) worker_index * state->act_vtcm_stride;
    if (state->scores_tile) {
      // Tile layout writes P over S in place, so the activation region only holds temp_O.
      temp_O = (__fp16 *) act;
    } else {
      linear_S = (__fp16 *) act;
      temp_O   = (__fp16 *) (act + attn_align_128((size_t) group_rows * state->N_padded * sizeof(__fp16)));
    }
  }
  if (state->scores_tile) {
    // The softmax stages both rows of a pair in L1 before writing, so the tile it writes back is one it
    // has finished reading -- P can land on top of S. That halves the resident footprint, which is what
    // lets it stay in VTCM at seq 2048 and removes the SV activation DMA entirely (2.0 GB/run).
    linear_S = (__fp16 *) scores;
  }

  __fp16 *stage_vtcm =
    state->softmax_stage_vtcm != NULL ?
      (__fp16 *) (state->softmax_stage_vtcm + (size_t) worker_index * state->softmax_stage_vtcm_stride) :
      NULL;
  if (state->qo_len > 1) {
    // packed_Q cannot live in linear_S on the tile path -- that aliases the score buffer, which QK is
    // about to write. temp_O is free here: it only receives the SV output, which happens after QK has
    // consumed packed_Q.
    __fp16 *packed_Q = state->scores_tile ? temp_O : linear_S;
    int     q_first  = 0;
    int     q_limit  = state->qo_len;
    if (q_block >= 0) {
      q_first = q_block * group_q_rows;
      if (q_first >= state->qo_len) {
        return;
      }
      q_limit = q_first + group_q_rows;
      if (q_limit > state->qo_len) {
        q_limit = state->qo_len;
      }
    }
    for (int q_base = q_first; q_base < q_limit; q_base += group_q_rows) {
      int q_count = state->qo_len - q_base;
      if (q_count > group_q_rows) {
        q_count = group_q_rows;
      }
      int rows = q_count * group_heads;
      int block_valid_end = sync_attention_causal_valid_end(state, q_base + q_count);

      unsigned long long _as = AS_T0();
      if (state->qo_tiles_direct) {
        // Pack Q straight into HMX activation tiles in VTCM (temp_O) on this worker thread so the
        // single-threaded hmx_queue skips activation transform completely.
        const int kp      = state->head_dim / 32;
        const int n_packs = state->head_dim / 64;
        int       q0 = 0, h0 = 0;
        for (int row = 0; row < rows; row += 2) {
          const int     ox     = row >> 5;
          const int     vi     = (row & 31) >> 1;
          const int     has_r1 = (row + 1 < rows);
          const int     q1     = (h0 + 1 < group_heads) ? q0 : (q0 + 1);
          const int     h1     = (h0 + 1 < group_heads) ? (h0 + 1) : 0;
          const __fp16 *src0 =
            state->Q + (size_t) (q_base + q0) * state->qo_stride + (head_base + h0) * state->head_dim;
          const __fp16 *src1 =
            has_r1 ? (state->Q + (size_t) (q_base + q1) * state->qo_stride + (head_base + h1) * state->head_dim) : NULL;
          for (int pair_idx = 0; pair_idx < n_packs; ++pair_idx) {
            HVX_Vector     v0                                 = vmemu(src0 + pair_idx * 64);
            HVX_Vector     v1                                 = has_r1 ? vmemu(src1 + pair_idx * 64) : Q6_V_vzero();
            HVX_VectorPair vp                                 = Q6_W_vdeal_VVR(v1, v0, 64);
            __fp16        *tile_base                          = packed_Q + ((size_t) ox * kp + pair_idx * 2) * 1024;
            vmem((HVX_Vector *) (tile_base + vi * 64))        = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
            vmem((HVX_Vector *) (tile_base + 1024 + vi * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
          }
          h0 += 2;
          while (h0 >= group_heads) {
            h0 -= group_heads;
            ++q0;
          }
        }
      } else {
        for (int q = 0; q < q_count; ++q) {
          for (int h = 0; h < group_heads; ++h) {
            const __fp16 *src = state->Q + (size_t) (q_base + q) * state->qo_stride + (head_base + h) * state->head_dim;
            __fp16       *dst = packed_Q + (size_t) (q * group_heads + h) * state->head_dim;
            for (int d = 0; d < state->head_dim; d += 64) {
              vmemu(dst + d) = vmemu(src + d);
            }
          }
        }
      }
      AS_ADD(0, _as);

      if (state->causal_kv_tile_pages > 0 && state->scores_tile && state->qo_tiles_direct) {
        // FlashAttention-2 KV super-block tiling: walk KV in causal_kv_tile_pages-page (1024-token)
        // super-blocks using the exact same VTCM scores_tile + all-page fused SV kernels, keeping
        // packed_Q alive in the first half of act_vtcm and writing SV tiles into the second half.
        const int    tile_pages = state->causal_kv_tile_pages;
        const int    tile_cols  = state->causal_kv_tile_cols;
        const size_t qo_tile_el =
          attn_align_2048((size_t) group_rows * state->K_dim_padded * sizeof(__fp16)) / sizeof(__fp16);
        __fp16      *sv_O      = temp_O + qo_tile_el;
        const int    np        = state->K_dim_padded / 32;
        const int    n_packs   = state->head_dim / 64;
        const size_t o_pstep   = (size_t) state->qo_total_len * 64;
        const size_t o_hstep   = (size_t) n_packs * o_pstep;
        const int    o_aligned = (((uintptr_t) state->O) & 127u) == 0u;

        if (block_valid_end <= tile_cols) {
          // Single super-block fast path for early causal blocks (zero fp32 online overhead).
          if (state->async_push != NULL && block_valid_end > state->async_push_seq_begin) {
            sync_attention_wait_async_push(state);
          }
          SyncAttentionTaskState sub = *state;
          sub.page_count             = tile_pages < state->page_count ? tile_pages : state->page_count;
          sub.N                      = block_valid_end;
          sub.N_padded               = tile_cols;
          sub.async_push             = NULL;
          sync_attention_run_page_qk(&sub, scores, packed_Q, rows, state->head_dim, 0, kv_head, block_valid_end);
          __fp16 *scores16 = (__fp16 *) scores;
          for (int row = 0; row < rows; row += 2) {
            const int ox      = row >> 5;
            const int vi      = (row & 31) >> 1;
            const int validN0 = sync_attention_causal_valid_end(state, q_base + row / group_heads + 1);
            const int validN1 =
              (row + 1 < rows) ? sync_attention_causal_valid_end(state, q_base + (row + 1) / group_heads + 1) : 0;
            float dm0 = 0.0f, dl0 = 0.0f, dm1 = 0.0f, dl1 = 0.0f;
            sync_attention_softmax_tile_pair_online(
              scores16 + (size_t) ox * tile_cols * 32, linear_S + (size_t) ox * tile_cols * 32, vi, tile_cols,
              (block_valid_end + 31) & ~31, validN0, validN1, &dm0, &dl0, &dm1, &dl1, stage_vtcm);
          }
          sync_attention_run_page_sv(&sub, sv_O, sv_O, linear_S, rows, rows, 0, kv_head, block_valid_end);
          int q0 = 0, h0 = 0;
          for (int row = 0; row < rows; row += 2) {
            const int ox     = row >> 5;
            const int vi     = (row & 31) >> 1;
            const int has_r1 = (row + 1 < rows);
            const int q1     = (h0 + 1 < group_heads) ? q0 : (q0 + 1);
            const int h1     = (h0 + 1 < group_heads) ? (h0 + 1) : 0;
            __fp16   *dst0 =
              state->O + (size_t) (head_base + h0) * o_hstep + (size_t) (state->q_offset + q_base + q0) * 64;
            __fp16 *dst1 =
              has_r1 ?
                (state->O + (size_t) (head_base + h1) * o_hstep + (size_t) (state->q_offset + q_base + q1) * 64) :
                NULL;
            for (int pack_idx = 0; pack_idx < n_packs; ++pack_idx) {
              const HVX_Vector *t0 = (const HVX_Vector *) (sv_O + ((size_t) ox * np + pack_idx * 2) * 1024);
              const HVX_Vector *t1 = (const HVX_Vector *) (sv_O + ((size_t) ox * np + pack_idx * 2 + 1) * 1024);
              HVX_VectorPair    vp = Q6_W_vdeal_VVR(t1[vi], t0[vi], -2);
              if (o_aligned) {
                vmem((HVX_Vector *) (dst0 + (size_t) pack_idx * o_pstep)) = Q6_V_lo_W(vp);
                if (has_r1) {
                  vmem((HVX_Vector *) (dst1 + (size_t) pack_idx * o_pstep)) = Q6_V_hi_W(vp);
                }
              } else {
                vmemu(dst0 + (size_t) pack_idx * o_pstep) = Q6_V_lo_W(vp);
                if (has_r1) {
                  vmemu(dst1 + (size_t) pack_idx * o_pstep) = Q6_V_hi_W(vp);
                }
              }
            }
            h0 += 2;
            while (h0 >= group_heads) {
              h0 -= group_heads;
              ++q0;
            }
          }
          continue;
        }

        float *o_acc = (state->o_acc_vtcm != NULL) ?
                         (float *) (state->o_acc_vtcm + (size_t) worker_index * state->o_acc_vtcm_stride) :
                         (float *) worker_workspace;
        sync_attention_decode_group_superblock(state, o_acc, scores, linear_S, packed_Q, sv_O, stage_vtcm, rows,
                                               tile_pages, tile_cols, block_valid_end, kv_head, q_base, group_heads,
                                               n_packs, np, head_base, o_hstep, o_pstep, o_aligned);
        continue;
      }

      _as = AS_T0();
      if (state->page_count > 0) {
        sync_attention_run_page_qk(state, scores, packed_Q, rows, state->head_dim, 0, kv_head, block_valid_end);
      } else {
        int block_valid_end_padded = (block_valid_end + 31) & ~31;
        run_locked_attn_hmx_matmul((uint8_t*)scores, (uint8_t*)packed_Q, (uint8_t*)state->pastK,
                                   rows, state->head_dim, block_valid_end_padded, state->K_dim_padded, state->head_dim,
                                   ATTN_HMX_OUT_LINEAR_FP32_SCALED, state->scale, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256,
                                   kv_head, state->n_kv_heads, state->kernel_vtcm_base);
      }
      AS_ADD(1, _as);
      _as = AS_T0();

      __fp16 *scores16 = (__fp16 *) scores;  // ATTN_SCORES_FP16: scores buffer reused as fp16 (lower half)
      if (state->scores_tile) {
        // ATTN_SCORES_TILE: the scores are still in the HMX tile layout, so walk row pairs -- a tile
        // vector holds two rows -- instead of single rows.
        const int cols = state->N_padded;
        for (int row = 0; row < rows; row += 2) {
          const int ox      = row / 32;
          const int vi      = (row % 32) >> 1;
          const int validN0 = sync_attention_causal_valid_end(state, q_base + row / group_heads + 1);
          const int validN1 =
            (row + 1 < rows) ? sync_attention_causal_valid_end(state, q_base + (row + 1) / group_heads + 1) : 0;
          sync_attention_softmax_tile_pair(scores16 + (size_t) ox * cols * 32, linear_S + (size_t) ox * cols * 32, vi,
                                           cols, (block_valid_end + 31) & ~31, validN0, validN1, stage_vtcm);
        }
      } else {
        for (int q = 0; q < q_count; ++q) {
          int validN = sync_attention_causal_valid_end(state, q_base + q + 1);
          for (int h = 0; h < group_heads; ++h) {
            int     row   = q * group_heads + h;
            __fp16 *row_s = linear_S + (size_t) row * state->N_padded;
            if (state->scores_fp16) {
              sync_attention_softmax_row_fp16(row_s, scores16 + (size_t) row * state->N_padded, validN);
            } else {
              sync_attention_softmax_row(row_s, scores + (size_t) row * state->N_padded, validN);
            }
            if (validN < block_valid_end) {
              sync_attention_zero_fp16(row_s + validN, block_valid_end - validN);
            }
          }
        }
      }

      AS_ADD(2, _as);
      // Cannot alias `scores` on the tile path: that is P now, and the SV matmul reads it throughout.
      // temp_O is exactly rows * head_dim_padded, and the all-page fusion the tile layout forces does
      // not use it for anything else.
      _as = AS_T0();
      __fp16 *packed_O = state->scores_tile ? temp_O : (__fp16 *) scores;
      if (state->page_count > 0) {
        sync_attention_run_page_sv(state, packed_O, temp_O, linear_S, rows, rows, 0, kv_head, block_valid_end);
      } else {
        run_locked_attn_hmx_matmul((uint8_t*)packed_O, (uint8_t*)linear_S, (uint8_t*)state->pastV,
                                   rows, block_valid_end, state->K_dim_padded, state->N_padded, state->N_padded,
                                   ATTN_HMX_OUT_PACKED_FP16, 1.0f, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256,
                                   kv_head, state->n_kv_heads, state->kernel_vtcm_base);
      }
      AS_ADD(3, _as);
      _as = AS_T0();
      if (state->qo_tiles_direct) {
        // SV wrote raw HMX output tiles directly into packed_O (VTCM temp_O). Unpack on this worker
        // thread in parallel with a single vdeal(-2) per row pair and store straight to state->O.
        const int    np        = state->K_dim_padded / 32;
        const int    n_packs   = state->head_dim / 64;
        const size_t o_pstep   = (size_t) state->qo_total_len * 64;
        const size_t o_hstep   = (size_t) n_packs * o_pstep;
        const int    o_aligned = (((uintptr_t) state->O) & 127u) == 0u;
        int          q0 = 0, h0 = 0;
        for (int row = 0; row < rows; row += 2) {
          const int ox     = row >> 5;
          const int vi     = (row & 31) >> 1;
          const int has_r1 = (row + 1 < rows);
          const int q1     = (h0 + 1 < group_heads) ? q0 : (q0 + 1);
          const int h1     = (h0 + 1 < group_heads) ? (h0 + 1) : 0;
          __fp16 *dst0 = state->O + (size_t) (head_base + h0) * o_hstep + (size_t) (state->q_offset + q_base + q0) * 64;
          __fp16 *dst1 =
            has_r1 ? (state->O + (size_t) (head_base + h1) * o_hstep + (size_t) (state->q_offset + q_base + q1) * 64) :
                     NULL;
          for (int pack_idx = 0; pack_idx < n_packs; ++pack_idx) {
            const HVX_Vector *t0 = (const HVX_Vector *) (packed_O + ((size_t) ox * np + pack_idx * 2) * 1024);
            const HVX_Vector *t1 = (const HVX_Vector *) (packed_O + ((size_t) ox * np + pack_idx * 2 + 1) * 1024);
            HVX_VectorPair    vp = Q6_W_vdeal_VVR(t1[vi], t0[vi], -2);
            if (o_aligned) {
              vmem((HVX_Vector *) (dst0 + (size_t) pack_idx * o_pstep)) = Q6_V_lo_W(vp);
              if (has_r1) {
                vmem((HVX_Vector *) (dst1 + (size_t) pack_idx * o_pstep)) = Q6_V_hi_W(vp);
              }
            } else {
              vmemu(dst0 + (size_t) pack_idx * o_pstep) = Q6_V_lo_W(vp);
              if (has_r1) {
                vmemu(dst1 + (size_t) pack_idx * o_pstep) = Q6_V_hi_W(vp);
              }
            }
          }
          h0 += 2;
          while (h0 >= group_heads) {
            h0 -= group_heads;
            ++q0;
          }
        }
      } else {
        for (int q = 0; q < q_count; ++q) {
          for (int h = 0; h < group_heads; ++h) {
            int     row = q * group_heads + h;
            __fp16 *dst = state->O + (size_t) (head_base + h) * (state->head_dim / 64) * state->qo_total_len * 64;
            for (int pack_idx = 0; pack_idx < state->head_dim / 64; ++pack_idx) {
              const __fp16 *src = packed_O + (size_t) (pack_idx * rows + row) * 64;
              vmemu(dst + (size_t) pack_idx * state->qo_total_len * 64 + (state->q_offset + q_base + q) * 64) =
                vmemu(src);
            }
          }
        }
      }
      AS_ADD(4, _as);
    }
    return;
  }

  int attention_valid_end = state->N;
  if (state->mask_stride < 0) {
    attention_valid_end = sync_attention_causal_valid_end(state, 1);
  }

  if (state->page_count > 0) {
    sync_attention_run_page_qk(state, scores, state->Q + (size_t)head_base * state->head_dim,
                               group_heads, state->head_dim, 0, kv_head, attention_valid_end);
  } else {
    run_locked_attn_hmx_matmul((uint8_t*)scores, (uint8_t*)(state->Q + (size_t)head_base * state->head_dim),
                               (uint8_t*)state->pastK, group_heads, state->head_dim,
                               (attention_valid_end + 31) & ~31, state->K_dim_padded, state->head_dim,
                               ATTN_HMX_OUT_LINEAR_FP32_SCALED, state->scale, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256,
                               kv_head, state->n_kv_heads, state->kernel_vtcm_base);
  }

  int maskStartPos = sync_attention_mask_start_pos(state);

  for (int h = 0; h < group_heads; ++h) {
    float* row_scores = &scores[(size_t)h * state->N_padded];
    __fp16* row_s = linear_S + (size_t)h * state->N_padded;
    int validN = state->N;
    if (state->mask_stride < 0) {
      validN = attention_valid_end;
    } else if (state->mask != NULL && state->mask_stride > 0) {
      sync_attention_add_mask(row_scores, state->mask, state->N, maskStartPos);
    }
    sync_attention_softmax_row(row_s, row_scores, validN);
    if (validN < attention_valid_end) {
      sync_attention_zero_fp16(row_s + validN, attention_valid_end - validN);
    }
  }

  __fp16* packed_O = (__fp16*)scores;
  if (state->page_count > 0) {
    sync_attention_run_page_sv(state, packed_O, temp_O, linear_S, group_heads, group_heads, 0, kv_head,
                               attention_valid_end);
  } else {
    run_locked_attn_hmx_matmul((uint8_t*)packed_O, (uint8_t*)linear_S, (uint8_t*)state->pastV, group_heads,
                               attention_valid_end, state->K_dim_padded, state->N_padded, state->N_padded,
                               ATTN_HMX_OUT_PACKED_FP16, 1.0f, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, kv_head,
                               state->n_kv_heads, state->kernel_vtcm_base);
  }
  sync_attention_copy_decode_group_output(state->O, packed_O, head_base, group_heads, state->head_dim, NULL);
}

static inline void sync_attention_process_task(const SyncAttentionTaskState* state, int task_id, int worker_index) {
  if (state->prefill_segment_q > 0) {
    const int segment_index = task_id / state->prefill_n_heads;
    const int head_id = task_id - segment_index * state->prefill_n_heads;
    const int q_offset = segment_index * state->prefill_segment_q;
    int segment_q = state->qo_len - q_offset;
    if (segment_q > state->prefill_segment_q) {
      segment_q = state->prefill_segment_q;
    }

    SyncAttentionTaskState segment = *state;
    segment.qo_len = segment_q;
    segment.q_offset = q_offset;
    segment.qo_total_len = state->qo_len;
    segment.seq_current = state->seq_current + q_offset;
    segment.N = segment.seq_current + segment_q;
    segment.N_padded = (segment.N + 31) / 32 * 32;
    segment.Q = state->Q + (size_t)q_offset * state->qo_stride;
    segment.prefill_segment_q = 0;
    segment.prefill_n_heads = 0;
    sync_attention_process_head(&segment, head_id, worker_index);
    return;
  }
  if (state->decode_grouped) {
    if (state->causal_q_blocks > 1) {
      // task_id -> (kv_head, q_block). kv_head is the fast axis so that the n_kv_heads tasks of one
      // q block are handed out together. Blocks run in DESCENDING q order because a causal block's
      // cost grows with q_base (block 0 attends to ~group_q_rows keys, the last one to all of them);
      // starting with the most expensive leaves only cheap tasks for the tail of the schedule.
      const int kv_head = task_id % state->n_kv_heads;
      const int q_block = state->causal_q_blocks - 1 - task_id / state->n_kv_heads;
      sync_attention_process_decode_group(state, kv_head, worker_index, q_block);
    } else {
      sync_attention_process_decode_group(state, task_id, worker_index, -1);
    }
  } else {
    sync_attention_process_head(state, task_id, worker_index);
  }
}

// See the declaration in attention_private.hpp. Splits the grouped-causal prefill into one task per
// (kv_head, q block) so the task count stops being tied to n_kv_heads.
int sync_attention_finalize_causal_tasks(SyncAttentionTaskState *state) {
  state->causal_q_blocks     = 1;
  // Only split when the coarse decomposition (one task per kv_head) leaves a partial scheduling wave,
  // because then its tail runs with most threads idle. If n_kv_heads is a multiple of the worker count
  // the coarse tasks already fill whole waves and the finer split only adds per-task overhead and costs
  // K/V locality: measured on v81 (8 workers, 8 kv heads) splitting anyway made FLASH_ATTN 145.9 ->
  // 151.1 ms. On 6 workers, where 8 tasks means two waves, it is 214.9 -> 183.2 ms.
  const unsigned int workers = state->vtcm_slot_cap > 0 ? (unsigned int) state->vtcm_slot_cap : g_max_num_workers;
  if (state->decode_grouped && state->qo_len > 1 && !state->online_pages && workers > 1 && state->n_kv_heads > 0 &&
      ((unsigned int) state->n_kv_heads % workers) != 0) {
    const int group_q_rows = sync_attention_decode_group_q_rows(state);
    if (group_q_rows > 0) {
      const int blocks = (state->qo_len + group_q_rows - 1) / group_q_rows;
      if (blocks > 1) {
        state->causal_q_blocks = blocks;
        state->total_heads     = state->n_kv_heads * blocks;
      }
    }
  }
  int n_tasks = sync_attention_pick_task_count(state->total_heads);
  if (state->vtcm_slot_cap > 0 && n_tasks > state->vtcm_slot_cap) {
    n_tasks = state->vtcm_slot_cap;
  }
  return n_tasks;
}

static void sync_attention_worker(void* data, int worker_index) {
  SyncAttentionTaskState* state = (SyncAttentionTaskState*)data;
  const int               slot =
    state->vtcm_slot_cap > 0 ? (int) (worker_pool_atomic_inc_return(&(state->vtcm_slot_id)) - 1) : worker_index;
  while (1) {
    unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    if ((int)task_id >= state->total_heads) {
      break;
    }
    sync_attention_process_task(state, (int) task_id, slot);
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

// ---- Pure-HVX decode attention (qo_len == 1) -------------------------------
//
// For single-token decode (M = gqa_factor, e.g. 6), HMX spends ~23 us/layer on
// hmx_queue wakeup, HMX lock/acquire/release, and 32-row tile padding while the
// actual K/V footprint for seq_len <= 1024 fits in L2 cache.
//
// Past K tiles already lay out 32 consecutive KV tokens per vector (even/odd
// halfwords = dim 2p, 2p+1), and past V tiles already lay out 32 consecutive
// head_dim channels per vector (even/odd halfwords = token 2sp, 2sp+1).
// Q6_Wqf32_vmpy_VhfVhf therefore computes 32 fp32 QK scores or 32 fp32 SV
// channels directly from the existing HMX KV cache without any transpose,
// VTCM staging, or HMX queue synchronization. Two Q heads per task share every
// K/V load and run across the HVX worker pool in a single batch.

#define ATTN_HVX_DECODE_ONEPASS_MAX_KV 1024
#define ATTN_HVX_DECODE_CHUNK_KV       512
#define ATTN_HVX_DECODE_MAX_HEAD_DIM   256
#define ATTN_HVX_DECODE_MAX_TASKS      32

typedef struct {
  __fp16       *O;
  const __fp16 *Q;
  const __fp16 *pastK;
  const __fp16 *pastV;
  uint8_t     **pastKPages;
  uint8_t     **pastVPages;
  const __fp16 *newK;
  const __fp16 *newV;
  int           seq_current;
  int           n_kv_heads;
  int           head_dim;
  int           k_icP;
  int           v_ocP;
  int           page_count;
  int           page_size;
  const void   *mask;
  int           mask_stride;
  int           mask_is_fp16;
  float         scale;
  size_t        scores_stride;  // bytes per head (128B aligned)
  size_t        probs_stride;   // bytes per head (128B aligned)
  int           kv_quant_k;
  int           kv_quant_v;
  int           kv_quant_start_page;
  size_t        k_scale_offset;
  size_t        v_scale_offset;
} AttnHvxDecodeCtx;

typedef struct {
  const AttnHvxDecodeCtx *ctx;
  uint8_t                *vtcm_scratch;
  int                     tok_begin;
  int                     tok_end;
  int                     valid_end;
  int                     kv_head;
  int                     h_start;
  int                     h_count;      // 1..3 Q heads sharing the same kv_head
  int                     do_push_kv;   // 1 if this task owns pushing seq_current
  int                     write_out;    // 1 if this task writes final O, 0 if split-KV partial
  int                     batch_count;  // consecutive tasks executed by one worker job
  float                   out_max[3];
  float                   out_sum[3];
  worker_synctoken_t     *sync;
} AttnHvxDecodeTask;

static inline HVX_Vector sync_attention_hvx_splat_f32(float val) {
  uint32_t bits = 0;
  memcpy(&bits, &val, sizeof(bits));
  return Q6_V_vsplat_R((int32_t) bits);
}

static inline void sync_attention_hvx_decode_online_acc(HVX_Vector *out_sf_buf, int v_ocP, int hi, int dt,
                                                        HVX_Vector o_chunk, HVX_Vector v_a, HVX_Vector v_b) {
  const HVX_Vector prev       = out_sf_buf[hi * v_ocP + dt];
  const HVX_Vector sp         = Q6_Vqf32_vmpy_VsfVsf(prev, v_a);
  const HVX_Vector sc         = Q6_Vqf32_vmpy_VsfVsf(o_chunk, v_b);
  out_sf_buf[hi * v_ocP + dt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sp, sc));
}

static __attribute__((noinline)) void sync_attention_hvx_decode_sv_d64_g3(
  const AttnHvxDecodeCtx *s, __fp16 *const probs[3], HVX_Vector *out_sf_buf, int gt_start, int chunk_valid, int n_tiles,
  int kv_head, int h_start, int online_acc, const float alpha[3], const float beta[3]) {
  const int  n_kv_heads = s->n_kv_heads;
  const int  paged      = s->page_count > 0;
  const int  page_tiles = paged ? (s->page_size >> 5) : 1;
  HVX_Vector o00 = Q6_V_vzero(), o01 = Q6_V_vzero();
  HVX_Vector o10 = Q6_V_vzero(), o11 = Q6_V_vzero();
  HVX_Vector o20 = Q6_V_vzero(), o21 = Q6_V_vzero();
  int        pg = paged ? (gt_start / page_tiles) : 0;
  int        lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const __fp16 *pageV = paged ? (const __fp16 *) s->pastVPages[pg] : s->pastV;
    int           rem   = chunk_valid - gt * 32;
    if (rem > 32) {
      rem = 32;
    }
    const int        full_sp = rem >> 1;
    const int        has_odd = rem & 1;
    const HVX_Vector pv0     = vmemu(probs[0] + gt * 32);
    const HVX_Vector pv1     = vmemu(probs[1] + gt * 32);
    const HVX_Vector pv2     = vmemu(probs[2] + gt * 32);
    const __fp16    *vt0     = pageV + attn_hmx_v_tile_index(0, lt, kv_head, n_kv_heads, 2) * 1024;
    const __fp16    *vt1     = pageV + attn_hmx_v_tile_index(1, lt, kv_head, n_kv_heads, 2) * 1024;
    for (int sp = 0; sp < full_sp; ++sp) {
      const HVX_Vector     vp0 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, sp * 4));
      const HVX_Vector     vp1 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, sp * 4));
      const HVX_Vector     vp2 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv2, sp * 4));
      const HVX_Vector     vv0 = vmemu(vt0 + sp * 64);
      const HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp0);
      const HVX_VectorPair p10 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp1);
      const HVX_VectorPair p20 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp2);
      o00 = Q6_Vqf32_vadd_Vqf32Vqf32(o00, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p00), Q6_V_hi_W(p00)));
      o10 = Q6_Vqf32_vadd_Vqf32Vqf32(o10, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p10), Q6_V_hi_W(p10)));
      o20 = Q6_Vqf32_vadd_Vqf32Vqf32(o20, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p20), Q6_V_hi_W(p20)));
      const HVX_Vector     vv1 = vmemu(vt1 + sp * 64);
      const HVX_VectorPair p01 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp0);
      const HVX_VectorPair p11 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp1);
      const HVX_VectorPair p21 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp2);
      o01 = Q6_Vqf32_vadd_Vqf32Vqf32(o01, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p01), Q6_V_hi_W(p01)));
      o11 = Q6_Vqf32_vadd_Vqf32Vqf32(o11, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p11), Q6_V_hi_W(p11)));
      o21 = Q6_Vqf32_vadd_Vqf32Vqf32(o21, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p21), Q6_V_hi_W(p21)));
    }
    if (has_odd) {
      const HVX_Vector     vp0 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, full_sp * 4));
      const HVX_Vector     vp1 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, full_sp * 4));
      const HVX_Vector     vp2 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv2, full_sp * 4));
      const HVX_Vector     vv0 = vmemu(vt0 + full_sp * 64);
      const HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp0);
      const HVX_VectorPair p10 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp1);
      const HVX_VectorPair p20 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp2);
      o00                      = Q6_Vqf32_vadd_Vqf32Vqf32(o00, Q6_V_lo_W(p00));
      o10                      = Q6_Vqf32_vadd_Vqf32Vqf32(o10, Q6_V_lo_W(p10));
      o20                      = Q6_Vqf32_vadd_Vqf32Vqf32(o20, Q6_V_lo_W(p20));
      const HVX_Vector     vv1 = vmemu(vt1 + full_sp * 64);
      const HVX_VectorPair p01 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp0);
      const HVX_VectorPair p11 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp1);
      const HVX_VectorPair p21 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp2);
      o01                      = Q6_Vqf32_vadd_Vqf32Vqf32(o01, Q6_V_lo_W(p01));
      o11                      = Q6_Vqf32_vadd_Vqf32Vqf32(o11, Q6_V_lo_W(p11));
      o21                      = Q6_Vqf32_vadd_Vqf32Vqf32(o21, Q6_V_lo_W(p21));
    }
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  o00 = Q6_Vsf_equals_Vqf32(o00);
  o01 = Q6_Vsf_equals_Vqf32(o01);
  o10 = Q6_Vsf_equals_Vqf32(o10);
  o11 = Q6_Vsf_equals_Vqf32(o11);
  o20 = Q6_Vsf_equals_Vqf32(o20);
  o21 = Q6_Vsf_equals_Vqf32(o21);
  if (!online_acc) {
    vmemu(s->O + (size_t) (h_start + 0) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o01, o00));
    vmemu(s->O + (size_t) (h_start + 1) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o11, o10));
    vmemu(s->O + (size_t) (h_start + 2) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o21, o20));
  } else {
    const HVX_Vector va0 = sync_attention_hvx_splat_f32(alpha[0]), vb0 = sync_attention_hvx_splat_f32(beta[0]);
    const HVX_Vector va1 = sync_attention_hvx_splat_f32(alpha[1]), vb1 = sync_attention_hvx_splat_f32(beta[1]);
    const HVX_Vector va2 = sync_attention_hvx_splat_f32(alpha[2]), vb2 = sync_attention_hvx_splat_f32(beta[2]);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 0, 0, o00, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 0, 1, o01, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 1, 0, o10, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 1, 1, o11, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 2, 0, o20, va2, vb2);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 2, 1, o21, va2, vb2);
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_sv_d64_g2(
  const AttnHvxDecodeCtx *s, __fp16 *const probs[3], HVX_Vector *out_sf_buf, int gt_start, int chunk_valid, int n_tiles,
  int kv_head, int h_start, int online_acc, const float alpha[3], const float beta[3]) {
  const int  n_kv_heads = s->n_kv_heads;
  const int  paged      = s->page_count > 0;
  const int  page_tiles = paged ? (s->page_size >> 5) : 1;
  HVX_Vector o00 = Q6_V_vzero(), o01 = Q6_V_vzero();
  HVX_Vector o10 = Q6_V_vzero(), o11 = Q6_V_vzero();
  int        pg = paged ? (gt_start / page_tiles) : 0;
  int        lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const __fp16 *pageV = paged ? (const __fp16 *) s->pastVPages[pg] : s->pastV;
    int           rem   = chunk_valid - gt * 32;
    if (rem > 32) {
      rem = 32;
    }
    const int        full_sp = rem >> 1;
    const int        has_odd = rem & 1;
    const HVX_Vector pv0     = vmemu(probs[0] + gt * 32);
    const HVX_Vector pv1     = vmemu(probs[1] + gt * 32);
    const __fp16    *vt0     = pageV + attn_hmx_v_tile_index(0, lt, kv_head, n_kv_heads, 2) * 1024;
    const __fp16    *vt1     = pageV + attn_hmx_v_tile_index(1, lt, kv_head, n_kv_heads, 2) * 1024;
    for (int sp = 0; sp < full_sp; ++sp) {
      const HVX_Vector     vp0 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, sp * 4));
      const HVX_Vector     vp1 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, sp * 4));
      const HVX_Vector     vv0 = vmemu(vt0 + sp * 64);
      const HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp0);
      const HVX_VectorPair p10 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp1);
      o00 = Q6_Vqf32_vadd_Vqf32Vqf32(o00, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p00), Q6_V_hi_W(p00)));
      o10 = Q6_Vqf32_vadd_Vqf32Vqf32(o10, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p10), Q6_V_hi_W(p10)));
      const HVX_Vector     vv1 = vmemu(vt1 + sp * 64);
      const HVX_VectorPair p01 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp0);
      const HVX_VectorPair p11 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp1);
      o01 = Q6_Vqf32_vadd_Vqf32Vqf32(o01, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p01), Q6_V_hi_W(p01)));
      o11 = Q6_Vqf32_vadd_Vqf32Vqf32(o11, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p11), Q6_V_hi_W(p11)));
    }
    if (has_odd) {
      const HVX_Vector     vp0 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, full_sp * 4));
      const HVX_Vector     vp1 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, full_sp * 4));
      const HVX_Vector     vv0 = vmemu(vt0 + full_sp * 64);
      const HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp0);
      const HVX_VectorPair p10 = Q6_Wqf32_vmpy_VhfVhf(vv0, vp1);
      o00                      = Q6_Vqf32_vadd_Vqf32Vqf32(o00, Q6_V_lo_W(p00));
      o10                      = Q6_Vqf32_vadd_Vqf32Vqf32(o10, Q6_V_lo_W(p10));
      const HVX_Vector     vv1 = vmemu(vt1 + full_sp * 64);
      const HVX_VectorPair p01 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp0);
      const HVX_VectorPair p11 = Q6_Wqf32_vmpy_VhfVhf(vv1, vp1);
      o01                      = Q6_Vqf32_vadd_Vqf32Vqf32(o01, Q6_V_lo_W(p01));
      o11                      = Q6_Vqf32_vadd_Vqf32Vqf32(o11, Q6_V_lo_W(p11));
    }
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  o00 = Q6_Vsf_equals_Vqf32(o00);
  o01 = Q6_Vsf_equals_Vqf32(o01);
  o10 = Q6_Vsf_equals_Vqf32(o10);
  o11 = Q6_Vsf_equals_Vqf32(o11);
  if (!online_acc) {
    vmemu(s->O + (size_t) (h_start + 0) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o01, o00));
    vmemu(s->O + (size_t) (h_start + 1) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o11, o10));
  } else {
    const HVX_Vector va0 = sync_attention_hvx_splat_f32(alpha[0]), vb0 = sync_attention_hvx_splat_f32(beta[0]);
    const HVX_Vector va1 = sync_attention_hvx_splat_f32(alpha[1]), vb1 = sync_attention_hvx_splat_f32(beta[1]);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 0, 0, o00, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 0, 1, o01, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 1, 0, o10, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 1, 1, o11, va1, vb1);
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_sv_d128_g2(
  const AttnHvxDecodeCtx *s, __fp16 *const probs[3], HVX_Vector *out_sf_buf, int gt_start, int chunk_valid, int n_tiles,
  int kv_head, int h_start, int online_acc, const float alpha[3], const float beta[3]) {
  const int  n_kv_heads = s->n_kv_heads;
  const int  paged      = s->page_count > 0;
  const int  page_tiles = paged ? (s->page_size >> 5) : 1;
  HVX_Vector o00 = Q6_V_vzero(), o01 = Q6_V_vzero(), o02 = Q6_V_vzero(), o03 = Q6_V_vzero();
  HVX_Vector o10 = Q6_V_vzero(), o11 = Q6_V_vzero(), o12 = Q6_V_vzero(), o13 = Q6_V_vzero();
  int        pg = paged ? (gt_start / page_tiles) : 0;
  int        lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const __fp16 *pageV = paged ? (const __fp16 *) s->pastVPages[pg] : s->pastV;
    int           rem   = chunk_valid - gt * 32;
    if (rem > 32) {
      rem = 32;
    }
    const int        full_sp = rem >> 1;
    const int        has_odd = rem & 1;
    const HVX_Vector pv0     = vmemu(probs[0] + gt * 32);
    const HVX_Vector pv1     = vmemu(probs[1] + gt * 32);
    const __fp16    *vt0     = pageV + attn_hmx_v_tile_index(0, lt, kv_head, n_kv_heads, 4) * 1024;
    const __fp16    *vt1     = pageV + attn_hmx_v_tile_index(1, lt, kv_head, n_kv_heads, 4) * 1024;
    const __fp16    *vt2     = pageV + attn_hmx_v_tile_index(2, lt, kv_head, n_kv_heads, 4) * 1024;
    const __fp16    *vt3     = pageV + attn_hmx_v_tile_index(3, lt, kv_head, n_kv_heads, 4) * 1024;
    for (int sp = 0; sp < full_sp; ++sp) {
      const HVX_Vector vp0 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, sp * 4));
      const HVX_Vector vp1 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, sp * 4));
      {
        const HVX_Vector     vv  = vmemu(vt0 + sp * 64);
        const HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(vv, vp0);
        const HVX_VectorPair p10 = Q6_Wqf32_vmpy_VhfVhf(vv, vp1);
        o00 = Q6_Vqf32_vadd_Vqf32Vqf32(o00, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p00), Q6_V_hi_W(p00)));
        o10 = Q6_Vqf32_vadd_Vqf32Vqf32(o10, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p10), Q6_V_hi_W(p10)));
      }
      {
        const HVX_Vector     vv  = vmemu(vt1 + sp * 64);
        const HVX_VectorPair p01 = Q6_Wqf32_vmpy_VhfVhf(vv, vp0);
        const HVX_VectorPair p11 = Q6_Wqf32_vmpy_VhfVhf(vv, vp1);
        o01 = Q6_Vqf32_vadd_Vqf32Vqf32(o01, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p01), Q6_V_hi_W(p01)));
        o11 = Q6_Vqf32_vadd_Vqf32Vqf32(o11, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p11), Q6_V_hi_W(p11)));
      }
      {
        const HVX_Vector     vv  = vmemu(vt2 + sp * 64);
        const HVX_VectorPair p02 = Q6_Wqf32_vmpy_VhfVhf(vv, vp0);
        const HVX_VectorPair p12 = Q6_Wqf32_vmpy_VhfVhf(vv, vp1);
        o02 = Q6_Vqf32_vadd_Vqf32Vqf32(o02, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p02), Q6_V_hi_W(p02)));
        o12 = Q6_Vqf32_vadd_Vqf32Vqf32(o12, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p12), Q6_V_hi_W(p12)));
      }
      {
        const HVX_Vector     vv  = vmemu(vt3 + sp * 64);
        const HVX_VectorPair p03 = Q6_Wqf32_vmpy_VhfVhf(vv, vp0);
        const HVX_VectorPair p13 = Q6_Wqf32_vmpy_VhfVhf(vv, vp1);
        o03 = Q6_Vqf32_vadd_Vqf32Vqf32(o03, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p03), Q6_V_hi_W(p03)));
        o13 = Q6_Vqf32_vadd_Vqf32Vqf32(o13, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p13), Q6_V_hi_W(p13)));
      }
    }
    if (has_odd) {
      const HVX_Vector vp0 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, full_sp * 4));
      const HVX_Vector vp1 = Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, full_sp * 4));
      {
        const HVX_Vector     vv  = vmemu(vt0 + full_sp * 64);
        const HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(vv, vp0);
        const HVX_VectorPair p10 = Q6_Wqf32_vmpy_VhfVhf(vv, vp1);
        o00                      = Q6_Vqf32_vadd_Vqf32Vqf32(o00, Q6_V_lo_W(p00));
        o10                      = Q6_Vqf32_vadd_Vqf32Vqf32(o10, Q6_V_lo_W(p10));
      }
      {
        const HVX_Vector     vv  = vmemu(vt1 + full_sp * 64);
        const HVX_VectorPair p01 = Q6_Wqf32_vmpy_VhfVhf(vv, vp0);
        const HVX_VectorPair p11 = Q6_Wqf32_vmpy_VhfVhf(vv, vp1);
        o01                      = Q6_Vqf32_vadd_Vqf32Vqf32(o01, Q6_V_lo_W(p01));
        o11                      = Q6_Vqf32_vadd_Vqf32Vqf32(o11, Q6_V_lo_W(p11));
      }
      {
        const HVX_Vector     vv  = vmemu(vt2 + full_sp * 64);
        const HVX_VectorPair p02 = Q6_Wqf32_vmpy_VhfVhf(vv, vp0);
        const HVX_VectorPair p12 = Q6_Wqf32_vmpy_VhfVhf(vv, vp1);
        o02                      = Q6_Vqf32_vadd_Vqf32Vqf32(o02, Q6_V_lo_W(p02));
        o12                      = Q6_Vqf32_vadd_Vqf32Vqf32(o12, Q6_V_lo_W(p12));
      }
      {
        const HVX_Vector     vv  = vmemu(vt3 + full_sp * 64);
        const HVX_VectorPair p03 = Q6_Wqf32_vmpy_VhfVhf(vv, vp0);
        const HVX_VectorPair p13 = Q6_Wqf32_vmpy_VhfVhf(vv, vp1);
        o03                      = Q6_Vqf32_vadd_Vqf32Vqf32(o03, Q6_V_lo_W(p03));
        o13                      = Q6_Vqf32_vadd_Vqf32Vqf32(o13, Q6_V_lo_W(p13));
      }
    }
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  o00 = Q6_Vsf_equals_Vqf32(o00);
  o01 = Q6_Vsf_equals_Vqf32(o01);
  o02 = Q6_Vsf_equals_Vqf32(o02);
  o03 = Q6_Vsf_equals_Vqf32(o03);
  o10 = Q6_Vsf_equals_Vqf32(o10);
  o11 = Q6_Vsf_equals_Vqf32(o11);
  o12 = Q6_Vsf_equals_Vqf32(o12);
  o13 = Q6_Vsf_equals_Vqf32(o13);
  if (!online_acc) {
    __fp16 *o0_dst     = s->O + (size_t) (h_start + 0) * 128;
    __fp16 *o1_dst     = s->O + (size_t) (h_start + 1) * 128;
    vmemu(o0_dst + 0)  = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o01, o00));
    vmemu(o0_dst + 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o03, o02));
    vmemu(o1_dst + 0)  = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o11, o10));
    vmemu(o1_dst + 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o13, o12));
  } else {
    const HVX_Vector va0 = sync_attention_hvx_splat_f32(alpha[0]), vb0 = sync_attention_hvx_splat_f32(beta[0]);
    const HVX_Vector va1 = sync_attention_hvx_splat_f32(alpha[1]), vb1 = sync_attention_hvx_splat_f32(beta[1]);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 0, 0, o00, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 0, 1, o01, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 0, 2, o02, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 0, 3, o03, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 1, 0, o10, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 1, 1, o11, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 1, 2, o12, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 1, 3, o13, va1, vb1);
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_sv_generic(
  const AttnHvxDecodeCtx *s, __fp16 *const probs[3], HVX_Vector *out_sf_buf, HVX_Vector *chunk_sf_buf, int gt_start,
  int chunk_valid, int n_tiles, int kv_head, int h_start, int h_count, int online_acc, const float alpha[3],
  const float beta[3]) {
  const int   head_dim   = s->head_dim;
  const int   v_ocP      = s->v_ocP;
  const int   n_kv_heads = s->n_kv_heads;
  const int   paged      = s->page_count > 0;
  const int   page_tiles = paged ? (s->page_size >> 5) : 1;
  HVX_Vector *acc_buf    = online_acc ? chunk_sf_buf : out_sf_buf;
  for (int hi = 0; hi < h_count; ++hi) {
    for (int dt = 0; dt < v_ocP; ++dt) {
      acc_buf[hi * v_ocP + dt] = Q6_V_vzero();
    }
  }
  int pg = paged ? (gt_start / page_tiles) : 0;
  int lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const __fp16 *pageV = paged ? (const __fp16 *) s->pastVPages[pg] : s->pastV;
    int           rem   = chunk_valid - gt * 32;
    if (rem > 32) {
      rem = 32;
    }
    const int        full_sp = rem >> 1;
    const int        has_odd = rem & 1;
    const HVX_Vector pv0     = vmemu(probs[0] + gt * 32);
    const HVX_Vector pv1     = h_count >= 2 ? vmemu(probs[1] + gt * 32) : Q6_V_vzero();
    const HVX_Vector pv2     = h_count == 3 ? vmemu(probs[2] + gt * 32) : Q6_V_vzero();
    for (int dt = 0; dt < v_ocP; ++dt) {
      const __fp16 *vtile = pageV + attn_hmx_v_tile_index(dt, lt, kv_head, n_kv_heads, v_ocP) * 1024;
      // Keep multi-accumulator loop phis and acc_buf entries in IEEE sf32: storing qf32 into an
      // untyped memory buffer loses SSA format tracking when hexagon-clang's -enable-xqf-gen pass
      // promotes o1/o2 to sf32 while leaving o0 in qf32 on v79+/v81.
      HVX_Vector    o0    = acc_buf[0 * v_ocP + dt];
      HVX_Vector    o1    = h_count >= 2 ? acc_buf[1 * v_ocP + dt] : Q6_V_vzero();
      HVX_Vector    o2    = h_count == 3 ? acc_buf[2 * v_ocP + dt] : Q6_V_vzero();
      for (int sp = 0; sp < full_sp; ++sp) {
        const HVX_Vector     vv  = vmemu(vtile + sp * 64);
        const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vv, Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, sp * 4)));
        const HVX_Vector     s0  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pr0), Q6_V_hi_W(pr0));
        o0                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o0));
        if (h_count >= 2) {
          const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vv, Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, sp * 4)));
          const HVX_Vector     s1  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pr1), Q6_V_hi_W(pr1));
          o1                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o1));
        }
        if (h_count == 3) {
          const HVX_VectorPair pr2 = Q6_Wqf32_vmpy_VhfVhf(vv, Q6_V_vsplat_R(Q6_R_vextract_VR(pv2, sp * 4)));
          const HVX_Vector     s2  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pr2), Q6_V_hi_W(pr2));
          o2                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s2, o2));
        }
      }
      if (has_odd) {
        const HVX_Vector     vv  = vmemu(vtile + full_sp * 64);
        const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vv, Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, full_sp * 4)));
        o0                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(pr0), o0));
        if (h_count >= 2) {
          const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vv, Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, full_sp * 4)));
          o1                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(pr1), o1));
        }
        if (h_count == 3) {
          const HVX_VectorPair pr2 = Q6_Wqf32_vmpy_VhfVhf(vv, Q6_V_vsplat_R(Q6_R_vextract_VR(pv2, full_sp * 4)));
          o2                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(pr2), o2));
        }
      }
      acc_buf[0 * v_ocP + dt] = o0;
      if (h_count >= 2) {
        acc_buf[1 * v_ocP + dt] = o1;
      }
      if (h_count == 3) {
        acc_buf[2 * v_ocP + dt] = o2;
      }
    }
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  if (!online_acc) {
    for (int hi = 0; hi < h_count; ++hi) {
      __fp16 *dst = s->O + (size_t) (h_start + hi) * head_dim;
      for (int dt = 0; dt < v_ocP; dt += 2) {
        const HVX_Vector o0  = out_sf_buf[hi * v_ocP + dt + 0];
        const HVX_Vector o1  = out_sf_buf[hi * v_ocP + dt + 1];
        vmemu(dst + dt * 32) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o1, o0));
      }
    }
  } else {
    for (int hi = 0; hi < h_count; ++hi) {
      const HVX_Vector va = sync_attention_hvx_splat_f32(alpha[hi]);
      const HVX_Vector vb = sync_attention_hvx_splat_f32(beta[hi]);
      for (int dt = 0; dt < v_ocP; ++dt) {
        sync_attention_hvx_decode_online_acc(out_sf_buf, v_ocP, hi, dt, chunk_sf_buf[hi * v_ocP + dt], va, vb);
      }
    }
  }
}

static inline float sync_attention_hvx_decode_norm_to_fp16_v_i8(const AttnHvxDecodeCtx *s, __fp16 *probs_row,
                                                                float *scores_row, int gt_start, int n_tiles,
                                                                int valid_len, int kv_head) {
  const int n_kv_heads = s->n_kv_heads;
  const int paged      = s->page_count > 0;
  const int page_tiles = paged ? (s->page_size >> 5) : 1;
  const int padded_n   = n_tiles * 32;
  for (int i = valid_len; i < padded_n; ++i) {
    scores_row[i] = 0.0f;
  }
  // Pass 1: multiply exp weights by per-token INT8 V scales in FP32 and find the peak magnitude.
  // Scaling the peak to 128.0 before FP16 conversion prevents underflow when long-context softmax
  // weights (~1/N) combine with small V scales (e.g. 1024 tokens * 1e-5 scale < FP16 min normal).
  int pg = paged ? (gt_start / page_tiles) : 0;
  int lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const uint8_t   *pageV     = paged ? s->pastVPages[pg] : (const uint8_t *) s->pastV;
    const float     *vs        = (const float *) (pageV + s->v_scale_offset);
    const HVX_Vector v_sv      = vmemu(vs + ((size_t) lt * n_kv_heads + kv_head) * 32u);
    vmem(scores_row + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vmem(scores_row + gt * 32), v_sv));
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  const float pmax = sync_attention_max_f32(scores_row, valid_len);
  if (pmax <= 1e-35f) {
    sync_attention_zero_fp16(probs_row, padded_n);
    return 0.0f;
  }
  const float      prescale = 128.0f / pmax;
  const HVX_Vector v_pre    = sync_attention_hvx_splat_f32(prescale);
  int              gt       = 0;
  for (; gt + 1 < n_tiles; gt += 2) {
    const HVX_Vector p0        = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vmem(scores_row + (gt + 0) * 32), v_pre));
    const HVX_Vector p1        = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vmem(scores_row + (gt + 1) * 32), v_pre));
    vmemu(probs_row + gt * 32) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(p1, p0));
  }
  if (gt < n_tiles) {
    const HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vmem(scores_row + gt * 32), v_pre));
    __fp16 tmp[64];
    vmemu(tmp) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(Q6_V_vzero(), p0));
    memcpy(probs_row + gt * 32, tmp, 32 * sizeof(__fp16));
  }
  return pmax * (1.0f / 128.0f);
}

static __attribute__((noinline)) void sync_attention_hvx_decode_sv_d64_g3_i8(
  const AttnHvxDecodeCtx *s, __fp16 *const probs[3], HVX_Vector *out_sf_buf, int gt_start, int chunk_valid, int n_tiles,
  int kv_head, int h_start, int online_acc, const float alpha[3], const float beta[3]) {
  const int  n_kv_heads = s->n_kv_heads;
  const int  paged      = s->page_count > 0;
  const int  page_tiles = paged ? (s->page_size >> 5) : 1;
  // Keep multi-accumulator loop phis in IEEE sf32 (see -enable-xqf-gen multi-qf32 phi hazard).
  HVX_Vector o00 = Q6_V_vzero(), o01 = Q6_V_vzero();
  HVX_Vector o10 = Q6_V_vzero(), o11 = Q6_V_vzero();
  HVX_Vector o20 = Q6_V_vzero(), o21 = Q6_V_vzero();
  int        pg = paged ? (gt_start / page_tiles) : 0;
  int        lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const uint8_t *pageV_u8 = paged ? s->pastVPages[pg] : (const uint8_t *) s->pastV;
    int            rem      = chunk_valid - gt * 32;
    if (rem > 32) {
      rem = 32;
    }
    const int        n_grp = (rem + 3) >> 2;
    const HVX_Vector pv0   = vmemu(probs[0] + gt * 32);
    const HVX_Vector pv1   = vmemu(probs[1] + gt * 32);
    const HVX_Vector pv2   = vmemu(probs[2] + gt * 32);
    const uint8_t   *vt0   = pageV_u8 + attn_hmx_v_tile_index(0, lt, kv_head, n_kv_heads, 2) * 1024u;
    const uint8_t   *vt1   = pageV_u8 + attn_hmx_v_tile_index(1, lt, kv_head, n_kv_heads, 2) * 1024u;
#pragma clang loop unroll(disable)
    for (int g = 0; g < n_grp; ++g) {
      const int32_t r0a = Q6_R_vextract_VR(pv0, (2 * g + 0) * 4);
      const int32_t r1a = Q6_R_vextract_VR(pv1, (2 * g + 0) * 4);
      const int32_t r2a = Q6_R_vextract_VR(pv2, (2 * g + 0) * 4);
      const int32_t r0b = Q6_R_vextract_VR(pv0, (2 * g + 1) * 4);
      const int32_t r1b = Q6_R_vextract_VR(pv1, (2 * g + 1) * 4);
      const int32_t r2b = Q6_R_vextract_VR(pv2, (2 * g + 1) * 4);
      {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vt0 + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r0a));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r1a));
        const HVX_VectorPair p2a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r2a));
        const HVX_Vector     s0a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a));
        const HVX_Vector     s1a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a));
        const HVX_Vector     s2a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2a), Q6_V_hi_W(p2a));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r0b));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r1b));
        const HVX_VectorPair p2b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r2b));
        const HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        const HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
        const HVX_Vector s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2b), Q6_V_hi_W(p2b)));
        o00                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o00));
        o10                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o10));
        o20                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s2, o20));
      }
      {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vt1 + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r0a));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r1a));
        const HVX_VectorPair p2a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r2a));
        const HVX_Vector     s0a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a));
        const HVX_Vector     s1a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a));
        const HVX_Vector     s2a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2a), Q6_V_hi_W(p2a));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r0b));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r1b));
        const HVX_VectorPair p2b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r2b));
        const HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        const HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
        const HVX_Vector s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2b), Q6_V_hi_W(p2b)));
        o01                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o01));
        o11                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o11));
        o21                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s2, o21));
      }
    }
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  if (!online_acc) {
    vmemu(s->O + (size_t) (h_start + 0) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o01, o00));
    vmemu(s->O + (size_t) (h_start + 1) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o11, o10));
    vmemu(s->O + (size_t) (h_start + 2) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o21, o20));
  } else {
    const HVX_Vector va0 = sync_attention_hvx_splat_f32(alpha[0]), vb0 = sync_attention_hvx_splat_f32(beta[0]);
    const HVX_Vector va1 = sync_attention_hvx_splat_f32(alpha[1]), vb1 = sync_attention_hvx_splat_f32(beta[1]);
    const HVX_Vector va2 = sync_attention_hvx_splat_f32(alpha[2]), vb2 = sync_attention_hvx_splat_f32(beta[2]);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 0, 0, o00, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 0, 1, o01, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 1, 0, o10, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 1, 1, o11, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 2, 0, o20, va2, vb2);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 2, 1, o21, va2, vb2);
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_sv_d64_g2_i8(
  const AttnHvxDecodeCtx *s, __fp16 *const probs[3], HVX_Vector *out_sf_buf, int gt_start, int chunk_valid, int n_tiles,
  int kv_head, int h_start, int online_acc, const float alpha[3], const float beta[3]) {
  const int  n_kv_heads = s->n_kv_heads;
  const int  paged      = s->page_count > 0;
  const int  page_tiles = paged ? (s->page_size >> 5) : 1;
  HVX_Vector o00 = Q6_V_vzero(), o01 = Q6_V_vzero();
  HVX_Vector o10 = Q6_V_vzero(), o11 = Q6_V_vzero();
  int        pg = paged ? (gt_start / page_tiles) : 0;
  int        lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const uint8_t *pageV_u8 = paged ? s->pastVPages[pg] : (const uint8_t *) s->pastV;
    int            rem      = chunk_valid - gt * 32;
    if (rem > 32) {
      rem = 32;
    }
    const int        n_grp = (rem + 3) >> 2;
    const HVX_Vector pv0   = vmemu(probs[0] + gt * 32);
    const HVX_Vector pv1   = vmemu(probs[1] + gt * 32);
    const uint8_t   *vt0   = pageV_u8 + attn_hmx_v_tile_index(0, lt, kv_head, n_kv_heads, 2) * 1024u;
    const uint8_t   *vt1   = pageV_u8 + attn_hmx_v_tile_index(1, lt, kv_head, n_kv_heads, 2) * 1024u;
#pragma clang loop unroll(disable)
    for (int g = 0; g < n_grp; ++g) {
      const int32_t r0a = Q6_R_vextract_VR(pv0, (2 * g + 0) * 4);
      const int32_t r1a = Q6_R_vextract_VR(pv1, (2 * g + 0) * 4);
      const int32_t r0b = Q6_R_vextract_VR(pv0, (2 * g + 1) * 4);
      const int32_t r1b = Q6_R_vextract_VR(pv1, (2 * g + 1) * 4);
      {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vt0 + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r0a));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r1a));
        const HVX_Vector     s0a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a));
        const HVX_Vector     s1a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r0b));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r1b));
        const HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        const HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
        o00                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o00));
        o10                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o10));
      }
      {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vt1 + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r0a));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r1a));
        const HVX_Vector     s0a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a));
        const HVX_Vector     s1a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r0b));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r1b));
        const HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        const HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
        o01                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o01));
        o11                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o11));
      }
    }
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  if (!online_acc) {
    vmemu(s->O + (size_t) (h_start + 0) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o01, o00));
    vmemu(s->O + (size_t) (h_start + 1) * 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o11, o10));
  } else {
    const HVX_Vector va0 = sync_attention_hvx_splat_f32(alpha[0]), vb0 = sync_attention_hvx_splat_f32(beta[0]);
    const HVX_Vector va1 = sync_attention_hvx_splat_f32(alpha[1]), vb1 = sync_attention_hvx_splat_f32(beta[1]);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 0, 0, o00, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 0, 1, o01, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 1, 0, o10, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 2, 1, 1, o11, va1, vb1);
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_sv_d128_g2_i8(
  const AttnHvxDecodeCtx *s, __fp16 *const probs[3], HVX_Vector *out_sf_buf, int gt_start, int chunk_valid, int n_tiles,
  int kv_head, int h_start, int online_acc, const float alpha[3], const float beta[3]) {
  const int  n_kv_heads = s->n_kv_heads;
  const int  paged      = s->page_count > 0;
  const int  page_tiles = paged ? (s->page_size >> 5) : 1;
  // Keep multi-accumulator loop phis in IEEE sf32 (see -enable-xqf-gen multi-qf32 phi hazard).
  HVX_Vector o00 = Q6_V_vzero(), o01 = Q6_V_vzero(), o02 = Q6_V_vzero(), o03 = Q6_V_vzero();
  HVX_Vector o10 = Q6_V_vzero(), o11 = Q6_V_vzero(), o12 = Q6_V_vzero(), o13 = Q6_V_vzero();
  int        pg = paged ? (gt_start / page_tiles) : 0;
  int        lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const uint8_t *pageV_u8 = paged ? s->pastVPages[pg] : (const uint8_t *) s->pastV;
    int            rem      = chunk_valid - gt * 32;
    if (rem > 32) {
      rem = 32;
    }
    const int        n_grp = (rem + 3) >> 2;
    const HVX_Vector pv0   = vmemu(probs[0] + gt * 32);
    const HVX_Vector pv1   = vmemu(probs[1] + gt * 32);
    const uint8_t   *vt0   = pageV_u8 + attn_hmx_v_tile_index(0, lt, kv_head, n_kv_heads, 4) * 1024u;
    const uint8_t   *vt1   = pageV_u8 + attn_hmx_v_tile_index(1, lt, kv_head, n_kv_heads, 4) * 1024u;
    const uint8_t   *vt2   = pageV_u8 + attn_hmx_v_tile_index(2, lt, kv_head, n_kv_heads, 4) * 1024u;
    const uint8_t   *vt3   = pageV_u8 + attn_hmx_v_tile_index(3, lt, kv_head, n_kv_heads, 4) * 1024u;
#pragma clang loop unroll(disable)
    for (int g = 0; g < n_grp; ++g) {
      const int32_t r0a = Q6_R_vextract_VR(pv0, (2 * g + 0) * 4);
      const int32_t r1a = Q6_R_vextract_VR(pv1, (2 * g + 0) * 4);
      const int32_t r0b = Q6_R_vextract_VR(pv0, (2 * g + 1) * 4);
      const int32_t r1b = Q6_R_vextract_VR(pv1, (2 * g + 1) * 4);
      {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vt0 + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r0a));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r1a));
        const HVX_Vector     s0a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a));
        const HVX_Vector     s1a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r0b));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r1b));
        const HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        const HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
        o00                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o00));
        o10                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o10));
      }
      {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vt1 + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r0a));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r1a));
        const HVX_Vector     s0a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a));
        const HVX_Vector     s1a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r0b));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r1b));
        const HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        const HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
        o01                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o01));
        o11                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o11));
      }
      {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vt2 + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r0a));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r1a));
        const HVX_Vector     s0a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a));
        const HVX_Vector     s1a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r0b));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r1b));
        const HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        const HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
        o02                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o02));
        o12                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o12));
      }
      {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vt3 + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r0a));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(r1a));
        const HVX_Vector     s0a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a));
        const HVX_Vector     s1a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r0b));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(r1b));
        const HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        const HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1a, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
        o03                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o03));
        o13                 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o13));
      }
    }
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  if (!online_acc) {
    __fp16 *o0_dst     = s->O + (size_t) (h_start + 0) * 128;
    __fp16 *o1_dst     = s->O + (size_t) (h_start + 1) * 128;
    vmemu(o0_dst + 0)  = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o01, o00));
    vmemu(o0_dst + 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o03, o02));
    vmemu(o1_dst + 0)  = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o11, o10));
    vmemu(o1_dst + 64) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o13, o12));
  } else {
    const HVX_Vector va0 = sync_attention_hvx_splat_f32(alpha[0]), vb0 = sync_attention_hvx_splat_f32(beta[0]);
    const HVX_Vector va1 = sync_attention_hvx_splat_f32(alpha[1]), vb1 = sync_attention_hvx_splat_f32(beta[1]);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 0, 0, o00, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 0, 1, o01, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 0, 2, o02, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 0, 3, o03, va0, vb0);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 1, 0, o10, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 1, 1, o11, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 1, 2, o12, va1, vb1);
    sync_attention_hvx_decode_online_acc(out_sf_buf, 4, 1, 3, o13, va1, vb1);
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_sv_generic_i8(
  const AttnHvxDecodeCtx *s, __fp16 *const probs[3], HVX_Vector *out_sf_buf, HVX_Vector *chunk_sf_buf, int gt_start,
  int chunk_valid, int n_tiles, int kv_head, int h_start, int h_count, int online_acc, const float alpha[3],
  const float beta[3]) {
  const int   head_dim   = s->head_dim;
  const int   v_ocP      = s->v_ocP;
  const int   n_kv_heads = s->n_kv_heads;
  const int   paged      = s->page_count > 0;
  const int   page_tiles = paged ? (s->page_size >> 5) : 1;
  HVX_Vector *acc_buf    = online_acc ? chunk_sf_buf : out_sf_buf;
  for (int hi = 0; hi < h_count; ++hi) {
    for (int dt = 0; dt < v_ocP; ++dt) {
      acc_buf[hi * v_ocP + dt] = Q6_V_vzero();
    }
  }
  int pg = paged ? (gt_start / page_tiles) : 0;
  int lt = paged ? (gt_start - pg * page_tiles) : gt_start;
  for (int gt = 0; gt < n_tiles; ++gt) {
    const uint8_t *pageV_u8 = paged ? s->pastVPages[pg] : (const uint8_t *) s->pastV;
    int            rem      = chunk_valid - gt * 32;
    if (rem > 32) {
      rem = 32;
    }
    const int        n_grp = (rem + 3) >> 2;
    const HVX_Vector pv0   = vmemu(probs[0] + gt * 32);
    const HVX_Vector pv1   = h_count >= 2 ? vmemu(probs[1] + gt * 32) : Q6_V_vzero();
    const HVX_Vector pv2   = h_count == 3 ? vmemu(probs[2] + gt * 32) : Q6_V_vzero();
    for (int dt = 0; dt < v_ocP; ++dt) {
      const uint8_t *vtile = pageV_u8 + attn_hmx_v_tile_index(dt, lt, kv_head, n_kv_heads, v_ocP) * 1024u;
      HVX_Vector     o0    = acc_buf[0 * v_ocP + dt];
      HVX_Vector     o1    = h_count >= 2 ? acc_buf[1 * v_ocP + dt] : Q6_V_vzero();
      HVX_Vector     o2    = h_count == 3 ? acc_buf[2 * v_ocP + dt] : Q6_V_vzero();
      for (int g = 0; g < n_grp; ++g) {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(vtile + g * 128));
        const HVX_Vector     va  = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_Vector     vb  = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, (2 * g + 0) * 4)));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(Q6_R_vextract_VR(pv0, (2 * g + 1) * 4)));
        const HVX_Vector     s0  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a)),
                                                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b)));
        o0                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, o0));
        if (h_count >= 2) {
          const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, (2 * g + 0) * 4)));
          const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(Q6_R_vextract_VR(pv1, (2 * g + 1) * 4)));
          const HVX_Vector     s1  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a)),
                                                              Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b)));
          o1                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, o1));
        }
        if (h_count == 3) {
          const HVX_VectorPair p2a = Q6_Wqf32_vmpy_VhfVhf(va, Q6_V_vsplat_R(Q6_R_vextract_VR(pv2, (2 * g + 0) * 4)));
          const HVX_VectorPair p2b = Q6_Wqf32_vmpy_VhfVhf(vb, Q6_V_vsplat_R(Q6_R_vextract_VR(pv2, (2 * g + 1) * 4)));
          const HVX_Vector     s2  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2a), Q6_V_hi_W(p2a)),
                                                              Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2b), Q6_V_hi_W(p2b)));
          o2                       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s2, o2));
        }
      }
      acc_buf[0 * v_ocP + dt] = o0;
      if (h_count >= 2) {
        acc_buf[1 * v_ocP + dt] = o1;
      }
      if (h_count == 3) {
        acc_buf[2 * v_ocP + dt] = o2;
      }
    }
    if (paged) {
      ++lt;
      if (lt == page_tiles) {
        lt = 0;
        ++pg;
      }
    } else {
      ++lt;
    }
  }
  if (!online_acc) {
    for (int hi = 0; hi < h_count; ++hi) {
      __fp16 *dst = s->O + (size_t) (h_start + hi) * head_dim;
      for (int dt = 0; dt < v_ocP; dt += 2) {
        const HVX_Vector o0  = out_sf_buf[hi * v_ocP + dt + 0];
        const HVX_Vector o1  = out_sf_buf[hi * v_ocP + dt + 1];
        vmemu(dst + dt * 32) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o1, o0));
      }
    }
  } else {
    for (int hi = 0; hi < h_count; ++hi) {
      const HVX_Vector va = sync_attention_hvx_splat_f32(alpha[hi]);
      const HVX_Vector vb = sync_attention_hvx_splat_f32(beta[hi]);
      for (int dt = 0; dt < v_ocP; ++dt) {
        sync_attention_hvx_decode_online_acc(out_sf_buf, v_ocP, hi, dt, chunk_sf_buf[hi * v_ocP + dt], va, vb);
      }
    }
  }
}

static inline void sync_attention_hvx_decode_sv_dispatch(const AttnHvxDecodeCtx *s, __fp16 *const probs[3],
                                                         HVX_Vector *out_sf_buf, HVX_Vector *chunk_sf_buf, int gt_start,
                                                         int chunk_valid, int n_tiles, int kv_head, int h_start,
                                                         int h_count, int online_acc, const float alpha[3],
                                                         const float beta[3]) {
  const int v_ocP = s->v_ocP;
  if (s->kv_quant_v) {
    if (v_ocP == 2 && h_count == 3) {
      sync_attention_hvx_decode_sv_d64_g3_i8(s, probs, out_sf_buf, gt_start, chunk_valid, n_tiles, kv_head, h_start,
                                             online_acc, alpha, beta);
    } else if (v_ocP == 2 && h_count == 2) {
      sync_attention_hvx_decode_sv_d64_g2_i8(s, probs, out_sf_buf, gt_start, chunk_valid, n_tiles, kv_head, h_start,
                                             online_acc, alpha, beta);
    } else if (v_ocP == 4 && h_count == 2) {
      sync_attention_hvx_decode_sv_d128_g2_i8(s, probs, out_sf_buf, gt_start, chunk_valid, n_tiles, kv_head, h_start,
                                              online_acc, alpha, beta);
    } else {
      sync_attention_hvx_decode_sv_generic_i8(s, probs, out_sf_buf, chunk_sf_buf, gt_start, chunk_valid, n_tiles,
                                              kv_head, h_start, h_count, online_acc, alpha, beta);
    }
    return;
  }
  if (v_ocP == 2 && h_count == 3) {
    sync_attention_hvx_decode_sv_d64_g3(s, probs, out_sf_buf, gt_start, chunk_valid, n_tiles, kv_head, h_start,
                                        online_acc, alpha, beta);
  } else if (v_ocP == 2 && h_count == 2) {
    sync_attention_hvx_decode_sv_d64_g2(s, probs, out_sf_buf, gt_start, chunk_valid, n_tiles, kv_head, h_start,
                                        online_acc, alpha, beta);
  } else if (v_ocP == 4 && h_count == 2) {
    sync_attention_hvx_decode_sv_d128_g2(s, probs, out_sf_buf, gt_start, chunk_valid, n_tiles, kv_head, h_start,
                                         online_acc, alpha, beta);
  } else {
    sync_attention_hvx_decode_sv_generic(s, probs, out_sf_buf, chunk_sf_buf, gt_start, chunk_valid, n_tiles, kv_head,
                                         h_start, h_count, online_acc, alpha, beta);
  }
}

static inline void sync_attention_hvx_decode_push_kv(const AttnHvxDecodeCtx *s, int kv_head) {
  if (s->newK == NULL || s->newV == NULL) {
    return;
  }
  const int head_dim   = s->head_dim;
  const int k_icP      = s->k_icP;
  const int v_ocP      = s->v_ocP;
  const int n_kv_heads = s->n_kv_heads;
  const int paged      = s->page_count > 0;
  const int pos        = s->seq_current;
  const int pg_cur     = paged ? (pos / s->page_size) : 0;
  const int local_pos  = paged ? (pos - pg_cur * s->page_size) : pos;
  const int seq_tile   = local_pos >> 5;
  const int seq_inner  = local_pos & 31;
  uint8_t  *pageK_u8   = paged ? s->pastKPages[pg_cur] : (uint8_t *) s->pastK;
  uint8_t  *pageV_u8   = paged ? s->pastVPages[pg_cur] : (uint8_t *) s->pastV;

  // Push K (head_dim % 64 == 0)
  const int     push_qk = s->kv_quant_k && (!paged || pg_cur >= s->kv_quant_start_page);
  const int     push_qv = s->kv_quant_v && (!paged || pg_cur >= s->kv_quant_start_page);
  const __fp16 *k_src   = s->newK + (size_t) kv_head * head_dim;
  if (push_qk) {
    int8_t *pastK_i8 = (int8_t *) pageK_u8;
    float  *k_scales = (float *) (pageK_u8 + s->k_scale_offset);
    for (int dt = 0; dt < k_icP; ++dt) {
      const size_t  tile_idx = attn_hmx_k_tile_index(seq_tile, kv_head, dt, n_kv_heads, k_icP);
      const __fp16 *ks       = k_src + dt * 32;
      float         am       = 0.0f;
      for (int d = 0; d < 32; ++d) {
        float v = fabsf((float) ks[d]);
        if (v > am) {
          am = v;
        }
      }
      if (am > 0.0f && am < 0.0025f) {
        am = 0.0025f;
      }
      k_scales[tile_idx * 32u + seq_inner] = am > 0.0f ? (am * (1.0f / 127.0f)) : 0.0f;
      const float inv                      = am > 0.0f ? (127.0f / am) : 0.0f;
      int8_t     *tile_dst                 = pastK_i8 + tile_idx * 1024u + seq_inner * 4;
      for (int g = 0; g < 8; ++g) {
        int8_t *dst4 = tile_dst + g * 128;
        dst4[0]      = attn_quant_fp16_to_i8((float) ks[g * 4 + 0], inv);
        dst4[1]      = attn_quant_fp16_to_i8((float) ks[g * 4 + 2], inv);
        dst4[2]      = attn_quant_fp16_to_i8((float) ks[g * 4 + 1], inv);
        dst4[3]      = attn_quant_fp16_to_i8((float) ks[g * 4 + 3], inv);
      }
    }
  } else {
    __fp16 *pageK_cur = (__fp16 *) pageK_u8;
    __fp16 *k_dst_row = pageK_cur + attn_hmx_k_tile_index(seq_tile, kv_head, 0, n_kv_heads, k_icP) * 1024;
    for (int dt = 0; dt < k_icP; ++dt) {
      __fp16       *k_dst = k_dst_row + dt * 1024 + seq_inner * 2;
      const __fp16 *ks    = k_src + dt * 32;
      for (int p = 0; p < 16; ++p) {
        memcpy(k_dst + p * 64, ks + p * 2, sizeof(uint32_t));
      }
    }
  }

  // Push V
  const __fp16 *v_src = s->newV + (size_t) kv_head * head_dim;
  if (push_qv) {
    static const int kPerm[4] = { 0, 2, 1, 3 };
    int8_t          *pastV_i8 = (int8_t *) pageV_u8;
    float           *v_scales = (float *) (pageV_u8 + s->v_scale_offset);
    const int        g        = seq_inner >> 2;
    const int        sub      = seq_inner & 3;
    const int        slot     = kPerm[sub];
    float            am       = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      float v = fabsf((float) v_src[d]);
      if (v > am) {
        am = v;
      }
    }
    if (am > 0.0f && am < 0.0025f) {
      am = 0.0025f;
    }
    v_scales[((size_t) seq_tile * n_kv_heads + kv_head) * 32u + seq_inner] = am > 0.0f ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv                                                        = am > 0.0f ? (127.0f / am) : 0.0f;
    for (int dt = 0; dt < v_ocP; ++dt) {
      int8_t *v_dst = pastV_i8 + attn_hmx_v_tile_index(dt, seq_tile, kv_head, n_kv_heads, v_ocP) * 1024u + g * 128;
      if (sub == 0) {
        vmemu(v_dst) = Q6_V_vzero();
      }
      const __fp16 *vs = v_src + dt * 32;
      for (int d = 0; d < 32; ++d) {
        v_dst[d * 4 + slot] = attn_quant_fp16_to_i8((float) vs[d], inv);
      }
    }
  } else {
    __fp16          *pageV_cur = (__fp16 *) pageV_u8;
    const int        seq_pair  = seq_inner >> 1;
    const int        seq_lane  = seq_inner & 1;
    const HVX_Vector mask_hi   = Q6_V_vsplat_R((int32_t) 0xFFFF0000);
    const HVX_Vector mask_lo   = Q6_V_vsplat_R(0x0000FFFF);
    for (int dt = 0; dt < v_ocP; dt += 2) {
      __fp16 *vd0 = pageV_cur + attn_hmx_v_tile_index(dt, seq_tile, kv_head, n_kv_heads, v_ocP) * 1024 + seq_pair * 64;
      __fp16 *vd1 =
        pageV_cur + attn_hmx_v_tile_index(dt + 1, seq_tile, kv_head, n_kv_heads, v_ocP) * 1024 + seq_pair * 64;
      const HVX_Vector vs = vmemu(v_src + dt * 32);
      if (seq_lane == 0) {
        const HVX_VectorPair vp = Q6_W_vshuff_VVR(Q6_V_vzero(), vs, -2);
        vmemu(vd0)              = Q6_V_lo_W(vp);
        vmemu(vd1)              = Q6_V_hi_W(vp);
      } else {
        const HVX_VectorPair vp = Q6_W_vshuff_VVR(vs, vs, -2);
        vmemu(vd0)              = Q6_V_vor_VV(Q6_V_vand_VV(vmemu(vd0), mask_lo), Q6_V_vand_VV(Q6_V_lo_W(vp), mask_hi));
        vmemu(vd1)              = Q6_V_vor_VV(Q6_V_vand_VV(vmemu(vd1), mask_lo), Q6_V_vand_VV(Q6_V_hi_W(vp), mask_hi));
      }
    }
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_qk_i8(const AttnHvxDecodeCtx *s, float *const scores[3],
                                                                      int gt_start, int n_tiles, int kv_head,
                                                                      int h_start, int h_count, HVX_Vector v_scale,
                                                                      int prefetch) {
  const int head_dim   = s->head_dim;
  const int k_icP      = s->k_icP;
  const int n_kv_heads = s->n_kv_heads;
  const int paged      = s->page_count > 0;
  const int page_tiles = paged ? (s->page_size >> 5) : 1;
  int       pg         = paged ? (gt_start / page_tiles) : 0;
  int       lt         = paged ? (gt_start - pg * page_tiles) : gt_start;

  if (k_icP == 2 && h_count == 3) {
    const HVX_Vector qv0 = vmemu(s->Q + (size_t) (h_start + 0) * 64);
    const HVX_Vector qv1 = vmemu(s->Q + (size_t) (h_start + 1) * 64);
    const HVX_Vector qv2 = vmemu(s->Q + (size_t) (h_start + 2) * 64);
    for (int gt = 0; gt < n_tiles; ++gt) {
      const uint8_t *pageK_u8 = paged ? s->pastKPages[pg] : (const uint8_t *) s->pastK;
      const float   *k_scales = (const float *) (pageK_u8 + s->k_scale_offset);
      if (prefetch && gt + 1 < n_tiles) {
        int npg = pg;
        int nlt = lt + 1;
        if (paged && nlt == page_tiles) {
          nlt = 0;
          ++npg;
        }
        const uint8_t *npageK = paged ? s->pastKPages[npg] : (const uint8_t *) s->pastK;
        l2fetch(npageK + attn_hmx_k_tile_index(nlt, kv_head, 0, n_kv_heads, 2) * 1024u, 2048, 2048, 1, 0);
      }
      const size_t   tid0 = attn_hmx_k_tile_index(lt, kv_head, 0, n_kv_heads, 2);
      const size_t   tid1 = tid0 + 1u;
      const uint8_t *kt0  = pageK_u8 + tid0 * 1024u;
      const uint8_t *kt1  = pageK_u8 + tid1 * 1024u;
      HVX_Vector     a0l = Q6_V_vzero(), a0h = Q6_V_vzero();
      HVX_Vector     a1l = Q6_V_vzero(), a1h = Q6_V_vzero();
      HVX_Vector     a2l = Q6_V_vzero(), a2h = Q6_V_vzero();
      for (int g = 0; g < 8; ++g) {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(kt0 + g * 128));
        const HVX_Vector     vk0 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_Vector     vk1 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, (2 * g + 0) * 4)));
        const HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, (2 * g + 0) * 4)));
        const HVX_VectorPair p2a = Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, (2 * g + 0) * 4)));
        const HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, (2 * g + 1) * 4)));
        const HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, (2 * g + 1) * 4)));
        const HVX_VectorPair p2b = Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, (2 * g + 1) * 4)));
        a0l =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_lo_W(p0b)), a0l));
        a0h =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0a), Q6_V_hi_W(p0b)), a0h));
        a1l =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_lo_W(p1b)), a1l));
        a1h =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p1a), Q6_V_hi_W(p1b)), a1h));
        a2l =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2a), Q6_V_lo_W(p2b)), a2l));
        a2h =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2a), Q6_V_hi_W(p2b)), a2h));
      }
      const HVX_Vector sk0 = vmemu(k_scales + tid0 * 32u);
      HVX_Vector       t0 =
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a0l, a0h)), sk0));
      HVX_Vector t1 =
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a1l, a1h)), sk0));
      HVX_Vector t2 =
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a2l, a2h)), sk0));

      a0l = Q6_V_vzero();
      a0h = Q6_V_vzero();
      a1l = Q6_V_vzero();
      a1h = Q6_V_vzero();
      a2l = Q6_V_vzero();
      a2h = Q6_V_vzero();
      for (int g = 0; g < 8; ++g) {
        const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(kt1 + g * 128));
        const HVX_Vector     vk0 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
        const HVX_Vector     vk1 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
        const HVX_VectorPair p0a =
          Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, 64 + (2 * g + 0) * 4)));
        const HVX_VectorPair p1a =
          Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, 64 + (2 * g + 0) * 4)));
        const HVX_VectorPair p2a =
          Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, 64 + (2 * g + 0) * 4)));
        const HVX_VectorPair p0b =
          Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, 64 + (2 * g + 1) * 4)));
        const HVX_VectorPair p1b =
          Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, 64 + (2 * g + 1) * 4)));
        const HVX_VectorPair p2b =
          Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, 64 + (2 * g + 1) * 4)));
        a0l =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_lo_W(p0b)), a0l));
        a0h =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0a), Q6_V_hi_W(p0b)), a0h));
        a1l =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_lo_W(p1b)), a1l));
        a1h =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p1a), Q6_V_hi_W(p1b)), a1h));
        a2l =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2a), Q6_V_lo_W(p2b)), a2l));
        a2h =
          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2a), Q6_V_hi_W(p2b)), a2h));
      }
      const HVX_Vector sk1 = vmemu(k_scales + tid1 * 32u);
      t0                   = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a0l, a0h)), sk1), t0));
      t1 = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a1l, a1h)), sk1), t1));
      t2 = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a2l, a2h)), sk1), t2));
      vmem(scores[0] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t0, v_scale));
      vmem(scores[1] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t1, v_scale));
      vmem(scores[2] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t2, v_scale));
      if (paged) {
        ++lt;
        if (lt == page_tiles) {
          lt = 0;
          ++pg;
        }
      } else {
        ++lt;
      }
    }
  } else if (k_icP == 4 && h_count == 2) {
    const HVX_Vector qv0_0 = vmemu(s->Q + (size_t) (h_start + 0) * 128 + 0);
    const HVX_Vector qv0_1 = vmemu(s->Q + (size_t) (h_start + 0) * 128 + 64);
    const HVX_Vector qv1_0 = vmemu(s->Q + (size_t) (h_start + 1) * 128 + 0);
    const HVX_Vector qv1_1 = vmemu(s->Q + (size_t) (h_start + 1) * 128 + 64);
    for (int gt = 0; gt < n_tiles; ++gt) {
      const uint8_t *pageK_u8 = paged ? s->pastKPages[pg] : (const uint8_t *) s->pastK;
      const float   *k_scales = (const float *) (pageK_u8 + s->k_scale_offset);
      if (prefetch && gt + 1 < n_tiles) {
        int npg = pg;
        int nlt = lt + 1;
        if (paged && nlt == page_tiles) {
          nlt = 0;
          ++npg;
        }
        const uint8_t *npageK = paged ? s->pastKPages[npg] : (const uint8_t *) s->pastK;
        l2fetch(npageK + attn_hmx_k_tile_index(nlt, kv_head, 0, n_kv_heads, 4) * 1024u, 4096, 4096, 1, 0);
      }
      const size_t tid_base = attn_hmx_k_tile_index(lt, kv_head, 0, n_kv_heads, 4);
      HVX_Vector   t0       = Q6_V_vzero();
      HVX_Vector   t1       = Q6_V_vzero();
      for (int dt = 0; dt < 4; ++dt) {
        const size_t     tid  = tid_base + (size_t) dt;
        const uint8_t   *kt   = pageK_u8 + tid * 1024u;
        const HVX_Vector qv0  = (dt < 2) ? qv0_0 : qv0_1;
        const HVX_Vector qv1  = (dt < 2) ? qv1_0 : qv1_1;
        const int        qoff = (dt & 1) * 64;
        HVX_Vector       a0l = Q6_V_vzero(), a0h = Q6_V_vzero();
        HVX_Vector       a1l = Q6_V_vzero(), a1h = Q6_V_vzero();
        for (int g = 0; g < 8; ++g) {
          const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(kt + g * 128));
          const HVX_Vector     vk0 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
          const HVX_Vector     vk1 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
          const HVX_VectorPair p0a =
            Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, qoff + (2 * g + 0) * 4)));
          const HVX_VectorPair p1a =
            Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, qoff + (2 * g + 0) * 4)));
          const HVX_VectorPair p0b =
            Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, qoff + (2 * g + 1) * 4)));
          const HVX_VectorPair p1b =
            Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, qoff + (2 * g + 1) * 4)));
          a0l =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_lo_W(p0b)), a0l));
          a0h =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0a), Q6_V_hi_W(p0b)), a0h));
          a1l =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_lo_W(p1b)), a1l));
          a1h =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p1a), Q6_V_hi_W(p1b)), a1h));
        }
        const HVX_Vector sk = vmemu(k_scales + tid * 32u);
        t0                  = Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a0l, a0h)), sk), t0));
        t1 = Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a1l, a1h)), sk), t1));
      }
      vmem(scores[0] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t0, v_scale));
      vmem(scores[1] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t1, v_scale));
      if (paged) {
        ++lt;
        if (lt == page_tiles) {
          lt = 0;
          ++pg;
        }
      } else {
        ++lt;
      }
    }
  } else {
    for (int gt = 0; gt < n_tiles; ++gt) {
      const uint8_t *pageK_u8 = paged ? s->pastKPages[pg] : (const uint8_t *) s->pastK;
      const float   *k_scales = (const float *) (pageK_u8 + s->k_scale_offset);
      if (prefetch && gt + 1 < n_tiles) {
        int npg = pg;
        int nlt = lt + 1;
        if (paged && nlt == page_tiles) {
          nlt = 0;
          ++npg;
        }
        const uint8_t *npageK = paged ? s->pastKPages[npg] : (const uint8_t *) s->pastK;
        l2fetch(npageK + attn_hmx_k_tile_index(nlt, kv_head, 0, n_kv_heads, k_icP) * 1024u, (uint32_t) (k_icP * 1024),
                (uint32_t) (k_icP * 1024), 1, 0);
      }
      HVX_Vector t0 = Q6_V_vzero();
      HVX_Vector t1 = Q6_V_vzero();
      HVX_Vector t2 = Q6_V_vzero();
      for (int dt = 0; dt < k_icP; ++dt) {
        const size_t     tid   = attn_hmx_k_tile_index(lt, kv_head, dt, n_kv_heads, k_icP);
        const uint8_t   *ktile = pageK_u8 + tid * 1024u;
        const int        qoff  = (dt & 1) * 64;
        const int        qbase = (dt >> 1) * 64;
        const HVX_Vector qv0   = vmemu(s->Q + (size_t) (h_start + 0) * head_dim + qbase);
        const HVX_Vector qv1   = h_count >= 2 ? vmemu(s->Q + (size_t) (h_start + 1) * head_dim + qbase) : Q6_V_vzero();
        const HVX_Vector qv2   = h_count == 3 ? vmemu(s->Q + (size_t) (h_start + 2) * head_dim + qbase) : Q6_V_vzero();
        HVX_Vector       a0l = Q6_V_vzero(), a0h = Q6_V_vzero();
        HVX_Vector       a1l = Q6_V_vzero(), a1h = Q6_V_vzero();
        HVX_Vector       a2l = Q6_V_vzero(), a2h = Q6_V_vzero();
        for (int g = 0; g < 8; ++g) {
          const HVX_VectorPair ext = Q6_Wh_vsxt_Vb(vmemu(ktile + g * 128));
          const HVX_Vector     vk0 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(ext));
          const HVX_Vector     vk1 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(ext));
          const HVX_VectorPair p0a =
            Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, qoff + (2 * g + 0) * 4)));
          const HVX_VectorPair p0b =
            Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, qoff + (2 * g + 1) * 4)));
          a0l =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_lo_W(p0b)), a0l));
          a0h =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0a), Q6_V_hi_W(p0b)), a0h));
          if (h_count >= 2) {
            const HVX_VectorPair p1a =
              Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, qoff + (2 * g + 0) * 4)));
            const HVX_VectorPair p1b =
              Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, qoff + (2 * g + 1) * 4)));
            a1l = Q6_Vsf_equals_Vqf32(
              Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_lo_W(p1b)), a1l));
            a1h = Q6_Vsf_equals_Vqf32(
              Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p1a), Q6_V_hi_W(p1b)), a1h));
          }
          if (h_count == 3) {
            const HVX_VectorPair p2a =
              Q6_Wqf32_vmpy_VhfVhf(vk0, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, qoff + (2 * g + 0) * 4)));
            const HVX_VectorPair p2b =
              Q6_Wqf32_vmpy_VhfVhf(vk1, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, qoff + (2 * g + 1) * 4)));
            a2l = Q6_Vsf_equals_Vqf32(
              Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2a), Q6_V_lo_W(p2b)), a2l));
            a2h = Q6_Vsf_equals_Vqf32(
              Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2a), Q6_V_hi_W(p2b)), a2h));
          }
        }
        const HVX_Vector sk = vmemu(k_scales + tid * 32u);
        t0                  = Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a0l, a0h)), sk), t0));
        if (h_count >= 2) {
          t1 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a1l, a1h)), sk), t1));
        }
        if (h_count == 3) {
          t2 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a2l, a2h)), sk), t2));
        }
      }
      vmem(scores[0] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t0, v_scale));
      if (h_count >= 2) {
        vmem(scores[1] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t1, v_scale));
      }
      if (h_count == 3) {
        vmem(scores[2] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t2, v_scale));
      }
      if (paged) {
        ++lt;
        if (lt == page_tiles) {
          lt = 0;
          ++pg;
        }
      } else {
        ++lt;
      }
    }
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_qk(const AttnHvxDecodeCtx *s, float *const scores[3],
                                                                   int gt_start, int n_tiles, int kv_head, int h_start,
                                                                   int h_count, HVX_Vector v_scale, int prefetch) {
  const int head_dim   = s->head_dim;
  const int k_icP      = s->k_icP;
  const int n_kv_heads = s->n_kv_heads;
  const int paged      = s->page_count > 0;
  const int page_tiles = paged ? (s->page_size >> 5) : 1;
  int       pg         = paged ? (gt_start / page_tiles) : 0;
  int       lt         = paged ? (gt_start - pg * page_tiles) : gt_start;

  if (k_icP == 2 && h_count == 3) {
    const HVX_Vector qv0 = vmemu(s->Q + (size_t) (h_start + 0) * 64);
    const HVX_Vector qv1 = vmemu(s->Q + (size_t) (h_start + 1) * 64);
    const HVX_Vector qv2 = vmemu(s->Q + (size_t) (h_start + 2) * 64);
    for (int gt = 0; gt < n_tiles; ++gt) {
      const __fp16 *pageK = paged ? (const __fp16 *) s->pastKPages[pg] : s->pastK;
      if (prefetch && gt + 1 < n_tiles) {
        int npg = pg;
        int nlt = lt + 1;
        if (paged && nlt == page_tiles) {
          nlt = 0;
          ++npg;
        }
        const __fp16 *npageK = paged ? (const __fp16 *) s->pastKPages[npg] : s->pastK;
        l2fetch(npageK + attn_hmx_k_tile_index(nlt, kv_head, 0, n_kv_heads, 2) * 1024, 4096, 4096, 1, 0);
      }
      const __fp16 *kt0   = pageK + attn_hmx_k_tile_index(lt, kv_head, 0, n_kv_heads, 2) * 1024;
      const __fp16 *kt1   = pageK + attn_hmx_k_tile_index(lt, kv_head, 1, n_kv_heads, 2) * 1024;
      HVX_Vector    acc0l = Q6_V_vzero(), acc0h = Q6_V_vzero();
      HVX_Vector    acc1l = Q6_V_vzero(), acc1h = Q6_V_vzero();
      HVX_Vector    acc2l = Q6_V_vzero(), acc2h = Q6_V_vzero();
      for (int p = 0; p < 16; ++p) {
        const HVX_Vector     vk  = vmemu(kt0 + p * 64);
        const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, p * 4)));
        const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, p * 4)));
        const HVX_VectorPair pr2 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, p * 4)));
        acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
        acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
        acc1l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, Q6_V_lo_W(pr1));
        acc1h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1h, Q6_V_hi_W(pr1));
        acc2l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc2l, Q6_V_lo_W(pr2));
        acc2h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc2h, Q6_V_hi_W(pr2));
      }
      for (int p = 0; p < 16; ++p) {
        const HVX_Vector     vk  = vmemu(kt1 + p * 64);
        const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, 64 + p * 4)));
        const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, 64 + p * 4)));
        const HVX_VectorPair pr2 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, 64 + p * 4)));
        acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
        acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
        acc1l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, Q6_V_lo_W(pr1));
        acc1h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1h, Q6_V_hi_W(pr1));
        acc2l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc2l, Q6_V_lo_W(pr2));
        acc2h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc2h, Q6_V_hi_W(pr2));
      }
      const HVX_Vector acc0     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, acc0h));
      const HVX_Vector acc1     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, acc1h));
      const HVX_Vector acc2     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc2l, acc2h));
      vmem(scores[0] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc0, v_scale));
      vmem(scores[1] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc1, v_scale));
      vmem(scores[2] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc2, v_scale));
      if (paged) {
        ++lt;
        if (lt == page_tiles) {
          lt = 0;
          ++pg;
        }
      } else {
        ++lt;
      }
    }
  } else if (k_icP == 4 && h_count == 2) {
    const HVX_Vector qv0_0 = vmemu(s->Q + (size_t) (h_start + 0) * 128 + 0);
    const HVX_Vector qv0_1 = vmemu(s->Q + (size_t) (h_start + 0) * 128 + 64);
    const HVX_Vector qv1_0 = vmemu(s->Q + (size_t) (h_start + 1) * 128 + 0);
    const HVX_Vector qv1_1 = vmemu(s->Q + (size_t) (h_start + 1) * 128 + 64);
    for (int gt = 0; gt < n_tiles; ++gt) {
      const __fp16 *pageK = paged ? (const __fp16 *) s->pastKPages[pg] : s->pastK;
      if (prefetch && gt + 1 < n_tiles) {
        int npg = pg;
        int nlt = lt + 1;
        if (paged && nlt == page_tiles) {
          nlt = 0;
          ++npg;
        }
        const __fp16 *npageK = paged ? (const __fp16 *) s->pastKPages[npg] : s->pastK;
        l2fetch(npageK + attn_hmx_k_tile_index(nlt, kv_head, 0, n_kv_heads, 4) * 1024, 8192, 8192, 1, 0);
      }
      const __fp16 *kt0   = pageK + attn_hmx_k_tile_index(lt, kv_head, 0, n_kv_heads, 4) * 1024;
      const __fp16 *kt1   = pageK + attn_hmx_k_tile_index(lt, kv_head, 1, n_kv_heads, 4) * 1024;
      const __fp16 *kt2   = pageK + attn_hmx_k_tile_index(lt, kv_head, 2, n_kv_heads, 4) * 1024;
      const __fp16 *kt3   = pageK + attn_hmx_k_tile_index(lt, kv_head, 3, n_kv_heads, 4) * 1024;
      HVX_Vector    acc0l = Q6_V_vzero(), acc0h = Q6_V_vzero();
      HVX_Vector    acc1l = Q6_V_vzero(), acc1h = Q6_V_vzero();
      for (int p = 0; p < 16; ++p) {
        const HVX_Vector     vk  = vmemu(kt0 + p * 64);
        const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0_0, p * 4)));
        const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1_0, p * 4)));
        acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
        acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
        acc1l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, Q6_V_lo_W(pr1));
        acc1h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1h, Q6_V_hi_W(pr1));
      }
      for (int p = 0; p < 16; ++p) {
        const HVX_Vector     vk  = vmemu(kt1 + p * 64);
        const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0_0, 64 + p * 4)));
        const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1_0, 64 + p * 4)));
        acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
        acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
        acc1l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, Q6_V_lo_W(pr1));
        acc1h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1h, Q6_V_hi_W(pr1));
      }
      for (int p = 0; p < 16; ++p) {
        const HVX_Vector     vk  = vmemu(kt2 + p * 64);
        const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0_1, p * 4)));
        const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1_1, p * 4)));
        acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
        acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
        acc1l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, Q6_V_lo_W(pr1));
        acc1h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1h, Q6_V_hi_W(pr1));
      }
      for (int p = 0; p < 16; ++p) {
        const HVX_Vector     vk  = vmemu(kt3 + p * 64);
        const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0_1, 64 + p * 4)));
        const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1_1, 64 + p * 4)));
        acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
        acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
        acc1l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, Q6_V_lo_W(pr1));
        acc1h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1h, Q6_V_hi_W(pr1));
      }
      const HVX_Vector acc0     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, acc0h));
      const HVX_Vector acc1     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, acc1h));
      vmem(scores[0] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc0, v_scale));
      vmem(scores[1] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc1, v_scale));
      if (paged) {
        ++lt;
        if (lt == page_tiles) {
          lt = 0;
          ++pg;
        }
      } else {
        ++lt;
      }
    }
  } else {
    for (int gt = 0; gt < n_tiles; ++gt) {
      const __fp16 *pageK = paged ? (const __fp16 *) s->pastKPages[pg] : s->pastK;
      if (prefetch && gt + 1 < n_tiles) {
        int npg = pg;
        int nlt = lt + 1;
        if (paged && nlt == page_tiles) {
          nlt = 0;
          ++npg;
        }
        const __fp16 *npageK = paged ? (const __fp16 *) s->pastKPages[npg] : s->pastK;
        l2fetch(npageK + attn_hmx_k_tile_index(nlt, kv_head, 0, n_kv_heads, k_icP) * 1024, (uint32_t) (k_icP * 2048),
                (uint32_t) (k_icP * 2048), 1, 0);
      }
      HVX_Vector acc0l = Q6_V_vzero(), acc0h = Q6_V_vzero();
      HVX_Vector acc1l = Q6_V_vzero(), acc1h = Q6_V_vzero();
      HVX_Vector acc2l = Q6_V_vzero(), acc2h = Q6_V_vzero();
      for (int dt = 0; dt < k_icP; ++dt) {
        const __fp16    *ktile = pageK + attn_hmx_k_tile_index(lt, kv_head, dt, n_kv_heads, k_icP) * 1024;
        const int        qoff  = (dt & 1) * 64;
        const int        qbase = (dt >> 1) * 64;
        const HVX_Vector qv0   = vmemu(s->Q + (size_t) (h_start + 0) * head_dim + qbase);
        const HVX_Vector qv1   = h_count >= 2 ? vmemu(s->Q + (size_t) (h_start + 1) * head_dim + qbase) : Q6_V_vzero();
        const HVX_Vector qv2   = h_count == 3 ? vmemu(s->Q + (size_t) (h_start + 2) * head_dim + qbase) : Q6_V_vzero();
        if (h_count == 3) {
          for (int p = 0; p < 16; ++p) {
            const HVX_Vector     vk  = vmemu(ktile + p * 64);
            const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, qoff + p * 4)));
            const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, qoff + p * 4)));
            const HVX_VectorPair pr2 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv2, qoff + p * 4)));
            acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
            acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
            acc1l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, Q6_V_lo_W(pr1));
            acc1h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1h, Q6_V_hi_W(pr1));
            acc2l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc2l, Q6_V_lo_W(pr2));
            acc2h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc2h, Q6_V_hi_W(pr2));
          }
        } else if (h_count == 2) {
          for (int p = 0; p < 16; ++p) {
            const HVX_Vector     vk  = vmemu(ktile + p * 64);
            const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, qoff + p * 4)));
            const HVX_VectorPair pr1 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv1, qoff + p * 4)));
            acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
            acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
            acc1l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, Q6_V_lo_W(pr1));
            acc1h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc1h, Q6_V_hi_W(pr1));
          }
        } else {
          for (int p = 0; p < 16; ++p) {
            const HVX_Vector     vk  = vmemu(ktile + p * 64);
            const HVX_VectorPair pr0 = Q6_Wqf32_vmpy_VhfVhf(vk, Q6_V_vsplat_R(Q6_R_vextract_VR(qv0, qoff + p * 4)));
            acc0l                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, Q6_V_lo_W(pr0));
            acc0h                    = Q6_Vqf32_vadd_Vqf32Vqf32(acc0h, Q6_V_hi_W(pr0));
          }
        }
      }
      const HVX_Vector acc0     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc0l, acc0h));
      vmem(scores[0] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc0, v_scale));
      if (h_count >= 2) {
        const HVX_Vector acc1     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc1l, acc1h));
        vmem(scores[1] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc1, v_scale));
      }
      if (h_count == 3) {
        const HVX_Vector acc2     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc2l, acc2h));
        vmem(scores[2] + gt * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc2, v_scale));
      }
      if (paged) {
        ++lt;
        if (lt == page_tiles) {
          lt = 0;
          ++pg;
        }
      } else {
        ++lt;
      }
    }
  }
}

static __attribute__((noinline)) void sync_attention_hvx_decode_task_run(AttnHvxDecodeTask *t) {
  const AttnHvxDecodeCtx *s         = t->ctx;
  const int               v_ocP     = s->v_ocP;
  const int               head_dim  = s->head_dim;
  const int               tok_begin = t->tok_begin;
  const int               tok_end   = t->tok_end;
  const int               valid_end = t->valid_end;
  const int               kv_head   = t->kv_head;
  const int               h_start   = t->h_start;
  const int               h_count   = t->h_count;

  uint8_t *vt        = t->vtcm_scratch;
  float   *scores[3] = { (float *) vt, (float *) (vt + s->scores_stride), (float *) (vt + 2 * s->scores_stride) };
  vt += 3 * s->scores_stride;
  __fp16 *probs[3] = { (__fp16 *) vt, (__fp16 *) (vt + s->probs_stride), (__fp16 *) (vt + 2 * s->probs_stride) };
  vt += 3 * s->probs_stride;
  HVX_Vector *out_sf_buf   = (HVX_Vector *) vt;
  HVX_Vector *chunk_sf_buf = out_sf_buf + 3 * v_ocP;

  const HVX_Vector v_scale = sync_attention_hvx_splat_f32(s->scale);

  if (t->do_push_kv) {
    sync_attention_hvx_decode_push_kv(s, kv_head);
  }

  const int mask_start =
    (s->mask != NULL && s->mask_stride > 0) ? (valid_end > s->mask_stride ? (valid_end - s->mask_stride) : 0) : -1;

  const int has_mixed_pages = (s->kv_quant_k || s->kv_quant_v) && s->kv_quant_start_page > 0 && s->page_count > 0 &&
                              ((valid_end - 1) / s->page_size) >= s->kv_quant_start_page;
  if (t->write_out && tok_begin == 0 && tok_end <= ATTN_HVX_DECODE_ONEPASS_MAX_KV && !has_mixed_pages) {
    const int n_tiles  = (tok_end + 31) >> 5;
    const int padded_n = n_tiles * 32;
    const int do_prefetch = (n_tiles >= 2) ? 1 : 0;
    if (s->kv_quant_k) {
      sync_attention_hvx_decode_qk_i8(s, scores, 0, n_tiles, kv_head, h_start, h_count, v_scale, do_prefetch);
    } else {
      sync_attention_hvx_decode_qk(s, scores, 0, n_tiles, kv_head, h_start, h_count, v_scale, do_prefetch);
    }

    float     out_scale[3] = { 0.0f, 0.0f, 0.0f };
    const int mask_len     = mask_start >= 0 ? (tok_end - mask_start) : 0;
    for (int hi = 0; hi < h_count; ++hi) {
      if (mask_len > 0) {
        if (s->mask_is_fp16) {
          sync_attention_add_mask_fp16(scores[hi] + mask_start, (const __fp16 *) s->mask, mask_len);
        } else {
          sync_attention_add_mask(scores[hi], (const float *) s->mask, tok_end, mask_start);
        }
      }
      if (s->kv_quant_v) {
        const float row_max = sync_attention_max_f32(scores[hi], tok_end);
        if (row_max <= -1e30f) {
          sync_attention_zero_fp16(probs[hi], tok_end);
          out_scale[hi] = 0.0f;
        } else {
          const float row_sum = sync_attention_exp_and_sum(scores[hi], tok_end, row_max);
          const float inv_sum = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
          const float unscale =
            sync_attention_hvx_decode_norm_to_fp16_v_i8(s, probs[hi], scores[hi], 0, n_tiles, tok_end, kv_head);
          out_scale[hi] = inv_sum * unscale;
        }
      } else {
        sync_attention_softmax_row(probs[hi], scores[hi], tok_end);
      }
      if (tok_end < padded_n) {
        sync_attention_zero_fp16(probs[hi] + tok_end, padded_n - tok_end);
      }
    }

    const float dummy[3] = { 0.0f, 0.0f, 0.0f };
    if (s->kv_quant_v) {
      for (int hi = 0; hi < h_count; ++hi) {
        for (int dt = 0; dt < v_ocP; ++dt) {
          out_sf_buf[hi * v_ocP + dt] = Q6_V_vzero();
        }
      }
      sync_attention_hvx_decode_sv_dispatch(s, probs, out_sf_buf, chunk_sf_buf, 0, tok_end, n_tiles, kv_head, h_start,
                                            h_count, 1, dummy, out_scale);
      for (int hi = 0; hi < h_count; ++hi) {
        __fp16 *dst = s->O + (size_t) (h_start + hi) * head_dim;
        for (int dt = 0; dt < v_ocP; dt += 2) {
          const HVX_Vector o0  = out_sf_buf[hi * v_ocP + dt + 0];
          const HVX_Vector o1  = out_sf_buf[hi * v_ocP + dt + 1];
          vmemu(dst + dt * 32) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o1, o0));
        }
      }
    } else {
      sync_attention_hvx_decode_sv_dispatch(s, probs, out_sf_buf, chunk_sf_buf, 0, tok_end, n_tiles, kv_head, h_start,
                                            h_count, 0, dummy, dummy);
    }
    return;
  }

  // Online-softmax chunked HVX decode over [tok_begin, tok_end).
  float running_max[3] = { -INFINITY, -INFINITY, -INFINITY };
  float running_sum[3] = { 0.0f, 0.0f, 0.0f };
  for (int hi = 0; hi < h_count; ++hi) {
    for (int dt = 0; dt < v_ocP; ++dt) {
      out_sf_buf[hi * v_ocP + dt] = Q6_V_vzero();
    }
  }

  const int q_boundary = (s->page_count > 0 && (s->kv_quant_k || s->kv_quant_v) && s->kv_quant_start_page > 0) ?
                           (s->kv_quant_start_page * s->page_size) :
                           -1;
  for (int tok_start = tok_begin; tok_start < tok_end;) {
    int chunk_valid = tok_end - tok_start;
    if (chunk_valid > ATTN_HVX_DECODE_CHUNK_KV) {
      chunk_valid = ATTN_HVX_DECODE_CHUNK_KV;
    }
    // Never let a single chunk straddle the FP16->INT8 hybrid page boundary.
    if (q_boundary > tok_start && tok_start + chunk_valid > q_boundary) {
      chunk_valid = q_boundary - tok_start;
    }
    const int chunk_tiles  = (chunk_valid + 31) >> 5;
    const int chunk_padded = chunk_tiles * 32;
    const int gt_start     = tok_start >> 5;
    const int chunk_pg     = s->page_count > 0 ? (tok_start / s->page_size) : 0;
    const int chunk_qk     = s->kv_quant_k && (s->page_count <= 0 || chunk_pg >= s->kv_quant_start_page);
    const int chunk_qv     = s->kv_quant_v && (s->page_count <= 0 || chunk_pg >= s->kv_quant_start_page);

    if (chunk_qk) {
      sync_attention_hvx_decode_qk_i8(s, scores, gt_start, chunk_tiles, kv_head, h_start, h_count, v_scale, 1);
    } else {
      sync_attention_hvx_decode_qk(s, scores, gt_start, chunk_tiles, kv_head, h_start, h_count, v_scale, 1);
    }

    float alpha[3]   = { 1.0f, 1.0f, 1.0f };
    float beta[3]    = { 0.0f, 0.0f, 0.0f };
    int   any_active = 0;
    for (int hi = 0; hi < h_count; ++hi) {
      if (mask_start >= 0) {
        int ov_start = mask_start - tok_start;
        if (ov_start < 0) {
          ov_start = 0;
        }
        if (ov_start < chunk_valid) {
          const int mask_off = tok_start + ov_start - mask_start;
          const int ov_len   = chunk_valid - ov_start;
          if (s->mask_is_fp16) {
            sync_attention_add_mask_fp16(scores[hi] + ov_start, (const __fp16 *) s->mask + mask_off, ov_len);
          } else {
            sync_attention_add_mask(scores[hi] + ov_start, (const float *) s->mask + mask_off, ov_len, 0);
          }
        }
      }
      const float chunk_max = sync_attention_max_f32(scores[hi], chunk_valid);
      if (chunk_max <= -1e30f) {
        sync_attention_zero_fp16(probs[hi], chunk_padded);
        continue;
      }
      const float chunk_sum = sync_attention_exp_and_sum(scores[hi], chunk_valid, chunk_max);
      if (chunk_sum <= 0.0f) {
        sync_attention_zero_fp16(probs[hi], chunk_padded);
        continue;
      }
      const float old_max = running_max[hi];
      const float old_sum = running_sum[hi];
      const float new_max = (old_sum > 0.0f && old_max > chunk_max) ? old_max : chunk_max;
      const float a       = (old_sum > 0.0f) ? expf(old_max - new_max) : 0.0f;
      const float b       = expf(chunk_max - new_max);
      running_max[hi]     = new_max;
      running_sum[hi]     = old_sum * a + chunk_sum * b;
      alpha[hi]           = a;
      beta[hi]            = b;
      if (b > 0.0f) {
        if (chunk_qv) {
          const float unscale = sync_attention_hvx_decode_norm_to_fp16_v_i8(s, probs[hi], scores[hi], gt_start,
                                                                            chunk_tiles, chunk_valid, kv_head);
          beta[hi] *= unscale;
        } else {
          sync_attention_normalize_to_fp16(probs[hi], scores[hi], chunk_valid, 1.0f);
        }
        if (chunk_valid < chunk_padded) {
          sync_attention_zero_fp16(probs[hi] + chunk_valid, chunk_padded - chunk_valid);
        }
        any_active = 1;
      } else {
        sync_attention_zero_fp16(probs[hi], chunk_padded);
      }
    }

    if (any_active) {
      AttnHvxDecodeCtx chunk_ctx = *s;
      chunk_ctx.kv_quant_k       = chunk_qk;
      chunk_ctx.kv_quant_v       = chunk_qv;
      sync_attention_hvx_decode_sv_dispatch(&chunk_ctx, probs, out_sf_buf, chunk_sf_buf, gt_start, chunk_valid,
                                            chunk_tiles, kv_head, h_start, h_count, 1, alpha, beta);
    }
    tok_start += chunk_valid;
  }

  if (!t->write_out) {
    for (int hi = 0; hi < h_count; ++hi) {
      t->out_max[hi] = running_max[hi];
      t->out_sum[hi] = running_sum[hi];
    }
    return;
  }

  for (int hi = 0; hi < h_count; ++hi) {
    const float      inv_sum = (running_sum[hi] > 0.0f) ? (1.0f / running_sum[hi]) : 0.0f;
    const HVX_Vector v_inv   = sync_attention_hvx_splat_f32(inv_sum);
    __fp16          *dst     = s->O + (size_t) (h_start + hi) * head_dim;
    for (int dt = 0; dt < v_ocP; dt += 2) {
      const HVX_Vector o0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_sf_buf[hi * v_ocP + dt + 0], v_inv));
      const HVX_Vector o1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_sf_buf[hi * v_ocP + dt + 1], v_inv));
      vmemu(dst + dt * 32) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o1, o0));
    }
  }
}

#define ATTN_HVX_DMA_BLOCK_KV  256
#define ATTN_HVX_DMA_MAX_SLOTS 3

static _Alignas(64) dma_desc_1d_t g_attn_hvx_dma_desc[ATTN_HVX_DMA_MAX_SLOTS][2];
#if __HVX_ARCH__ < 81
static _Alignas(64) dma_desc_1d_t g_attn_hvx_dma_desc_e1[ATTN_HVX_DMA_MAX_SLOTS][2];
#endif

static inline void attn_hvx_prep_1d(dma_desc_1d_t *d, const void *src, void *dst, size_t len, dma_desc_1d_t *next) {
  memset(d, 0, sizeof(*d));
  d->length     = (uint32_t) len;
  d->src        = (uint32_t) (uintptr_t) src;
  d->dst        = (uint32_t) (uintptr_t) dst;
  d->next       = (uint32_t) (uintptr_t) next;
  d->type       = DMA_DESC_TYPE_1D;
  d->src_bypass = 0;  // Coherent with L2 so freshly pushed KV tokens are always visible
  d->dst_bypass = 1;  // Destination is VTCM
  d->ordered    = 1;
  d->dstate     = DMA_DESC_DSTATE_PENDING;
}

static inline void attn_hvx_dmstart_pair(dma_desc_1d_t *pair) {
  const uintptr_t start = (uintptr_t) pair & ~(uintptr_t) 63;
  const uintptr_t end   = ((uintptr_t) (pair + 2) + 63) & ~(uintptr_t) 63;
  for (uintptr_t p = start; p < end; p += 64) {
    asm volatile("release(%0):at" ::"r"(p) : "memory");
  }
  Q6_dmstart_A(pair);
}

typedef struct {
  uint8_t *vtcm_scratch;
  int      kv_head;
  int      h_start;
  int      h_count;
  float    running_max[3];
  float    running_sum[3];
} AttnHvxDmaRingTask;

typedef struct {
  const AttnHvxDecodeCtx *ctx;
  AttnHvxDmaRingTask     *tasks;
  int                     ntasks;
  int                     n_exec;
  int                     n_blocks;
  int                     n_slots;
  int                     blocks_per_page;
  int                     valid_end;
  int                     mask_start;
  size_t                  k_fp16_bytes;
  size_t                  v_fp16_bytes;
  size_t                  k_i8_bytes;
  size_t                  v_i8_bytes;
  __fp16                 *vtcm_k[ATTN_HVX_DMA_MAX_SLOTS];
  __fp16                 *vtcm_v[ATTN_HVX_DMA_MAX_SLOTS];
  volatile int            block_ready[ATTN_HVX_DMA_MAX_SLOTS];
  volatile int            block_done[ATTN_HVX_DMA_MAX_SLOTS];
#if __HVX_ARCH__ < 81
  volatile int e1_cmd;
  volatile int e1_done;
#endif
} AttnHvxDmaRing;

typedef struct {
  AttnHvxDmaRing     *ring;
  int                 exec_id;
  worker_synctoken_t *sync;
} AttnHvxDmaWorkerArg;

static __attribute__((noinline)) void sync_attention_hvx_decode_dma_block(const AttnHvxDecodeCtx *base_ctx,
                                                                          AttnHvxDmaRingTask *rt, const __fp16 *vtcm_k,
                                                                          const __fp16 *vtcm_v, int tok_start,
                                                                          int chunk_valid, int mask_start,
                                                                          HVX_Vector v_scale) {
  const int v_ocP        = base_ctx->v_ocP;
  const int h_count      = rt->h_count;
  const int chunk_tiles  = (chunk_valid + 31) >> 5;
  const int chunk_padded = chunk_tiles * 32;

  uint8_t *vt        = rt->vtcm_scratch;
  float   *scores[3] = { (float *) vt, (float *) (vt + base_ctx->scores_stride),
                         (float *) (vt + 2 * base_ctx->scores_stride) };
  vt += 3 * base_ctx->scores_stride;
  __fp16 *probs[3] = { (__fp16 *) vt, (__fp16 *) (vt + base_ctx->probs_stride),
                       (__fp16 *) (vt + 2 * base_ctx->probs_stride) };
  vt += 3 * base_ctx->probs_stride;
  HVX_Vector *out_sf_buf   = (HVX_Vector *) vt;
  HVX_Vector *chunk_sf_buf = out_sf_buf + 3 * v_ocP;

  const int        blk_pg  = base_ctx->page_size > 0 ? (tok_start / base_ctx->page_size) : 0;
  AttnHvxDecodeCtx blk_ctx = *base_ctx;
  blk_ctx.page_count       = 0;
  blk_ctx.page_size        = 0;
  blk_ctx.pastK            = vtcm_k;
  blk_ctx.pastV            = vtcm_v;
  blk_ctx.kv_quant_k       = base_ctx->kv_quant_k && (blk_pg >= base_ctx->kv_quant_start_page);
  blk_ctx.kv_quant_v       = base_ctx->kv_quant_v && (blk_pg >= base_ctx->kv_quant_start_page);

  if (blk_ctx.kv_quant_k) {
    sync_attention_hvx_decode_qk_i8(&blk_ctx, scores, 0, chunk_tiles, rt->kv_head, rt->h_start, h_count, v_scale, 0);
  } else {
    sync_attention_hvx_decode_qk(&blk_ctx, scores, 0, chunk_tiles, rt->kv_head, rt->h_start, h_count, v_scale, 0);
  }

  float alpha[3]   = { 1.0f, 1.0f, 1.0f };
  float beta[3]    = { 0.0f, 0.0f, 0.0f };
  int   any_active = 0;
  for (int hi = 0; hi < h_count; ++hi) {
    if (mask_start >= 0) {
      int ov_start = mask_start - tok_start;
      if (ov_start < 0) {
        ov_start = 0;
      }
      if (ov_start < chunk_valid) {
        const int mask_off = tok_start + ov_start - mask_start;
        const int ov_len   = chunk_valid - ov_start;
        if (base_ctx->mask_is_fp16) {
          sync_attention_add_mask_fp16(scores[hi] + ov_start, (const __fp16 *) base_ctx->mask + mask_off, ov_len);
        } else {
          sync_attention_add_mask(scores[hi] + ov_start, (const float *) base_ctx->mask + mask_off, ov_len, 0);
        }
      }
    }
    const float chunk_max = sync_attention_max_f32(scores[hi], chunk_valid);
    if (chunk_max <= -1e30f) {
      sync_attention_zero_fp16(probs[hi], chunk_padded);
      continue;
    }
    const float chunk_sum = sync_attention_exp_and_sum(scores[hi], chunk_valid, chunk_max);
    if (chunk_sum <= 0.0f) {
      sync_attention_zero_fp16(probs[hi], chunk_padded);
      continue;
    }
    const float old_max = rt->running_max[hi];
    const float old_sum = rt->running_sum[hi];
    const float new_max = (old_sum > 0.0f && old_max > chunk_max) ? old_max : chunk_max;
    const float a       = (old_sum > 0.0f) ? expf(old_max - new_max) : 0.0f;
    const float b       = expf(chunk_max - new_max);
    rt->running_max[hi] = new_max;
    rt->running_sum[hi] = old_sum * a + chunk_sum * b;
    alpha[hi]           = a;
    beta[hi]            = b;
    if (b > 0.0f) {
      if (blk_ctx.kv_quant_v) {
        const float unscale = sync_attention_hvx_decode_norm_to_fp16_v_i8(&blk_ctx, probs[hi], scores[hi], 0,
                                                                          chunk_tiles, chunk_valid, rt->kv_head);
        beta[hi] *= unscale;
      } else {
        sync_attention_normalize_to_fp16(probs[hi], scores[hi], chunk_valid, 1.0f);
      }
      if (chunk_valid < chunk_padded) {
        sync_attention_zero_fp16(probs[hi] + chunk_valid, chunk_padded - chunk_valid);
      }
      any_active = 1;
    } else {
      sync_attention_zero_fp16(probs[hi], chunk_padded);
    }
  }

  if (!any_active) {
    return;
  }

  sync_attention_hvx_decode_sv_dispatch(&blk_ctx, probs, out_sf_buf, chunk_sf_buf, 0, chunk_valid, chunk_tiles,
                                        rt->kv_head, rt->h_start, h_count, 1, alpha, beta);
}

static inline void sync_attention_hvx_decode_dma_finalize(const AttnHvxDecodeCtx *ctx, const AttnHvxDmaRingTask *rt) {
  const int         v_ocP    = ctx->v_ocP;
  const int         head_dim = ctx->head_dim;
  const HVX_Vector *out_sf_buf =
    (const HVX_Vector *) (rt->vtcm_scratch + 3 * ctx->scores_stride + 3 * ctx->probs_stride);
  for (int hi = 0; hi < rt->h_count; ++hi) {
    const float      inv_sum = (rt->running_sum[hi] > 0.0f) ? (1.0f / rt->running_sum[hi]) : 0.0f;
    const HVX_Vector v_inv   = sync_attention_hvx_splat_f32(inv_sum);
    __fp16          *dst     = ctx->O + (size_t) (rt->h_start + hi) * head_dim;
    for (int dt = 0; dt < v_ocP; dt += 2) {
      const HVX_Vector o0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_sf_buf[hi * v_ocP + dt + 0], v_inv));
      const HVX_Vector o1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_sf_buf[hi * v_ocP + dt + 1], v_inv));
      vmemu(dst + dt * 32) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(o1, o0));
    }
  }
}

#if __HVX_ARCH__ < 81
// Dedicated Engine-1 DMA helper worker on v79: copies the upper half of each block's K and V
// in parallel with Thread-0's Engine-0 (lower half), doubling aggregate DDR->VTCM bandwidth.
static void sync_attention_hvx_decode_dma_e1_worker(void *data, int _worker_index) {
  (void) _worker_index;
  AttnHvxDmaWorkerArg    *arg  = (AttnHvxDmaWorkerArg *) data;
  AttnHvxDmaRing         *ring = arg->ring;
  const AttnHvxDecodeCtx *ctx  = ring->ctx;
  const int               bpp  = ring->blocks_per_page;
  const int               ns   = ring->n_slots;
  int                     last = -1;
  while (1) {
    int b = __atomic_load_n(&ring->e1_cmd, __ATOMIC_ACQUIRE);
    while (b == last) {
      asm volatile("pause(#8)" ::: "memory");
      b = __atomic_load_n(&ring->e1_cmd, __ATOMIC_ACQUIRE);
    }
    if (b < 0) {
      break;
    }
    last            = b;
    const int    s  = b % ns;
    const int    pg = b / bpp;
    const size_t k_bytes =
      (ctx->kv_quant_k && (pg >= ctx->kv_quant_start_page)) ? ring->k_i8_bytes : ring->k_fp16_bytes;
    const size_t v_bytes =
      (ctx->kv_quant_v && (pg >= ctx->kv_quant_start_page)) ? ring->v_i8_bytes : ring->v_fp16_bytes;
    const size_t koff   = (size_t) (b - pg * bpp) * k_bytes;
    const size_t voff   = (size_t) (b - pg * bpp) * v_bytes;
    const size_t k_half = (k_bytes >> 1) & ~(size_t) 127u;
    const size_t v_half = (v_bytes >> 1) & ~(size_t) 127u;
    attn_hvx_prep_1d(&g_attn_hvx_dma_desc_e1[s][0], ctx->pastKPages[pg] + koff + k_half,
                     (uint8_t *) ring->vtcm_k[s] + k_half, k_bytes - k_half, &g_attn_hvx_dma_desc_e1[s][1]);
    attn_hvx_prep_1d(&g_attn_hvx_dma_desc_e1[s][1], ctx->pastVPages[pg] + voff + v_half,
                     (uint8_t *) ring->vtcm_v[s] + v_half, v_bytes - v_half, NULL);
    attn_hvx_dmstart_pair(g_attn_hvx_dma_desc_e1[s]);
    dma_wait_for_idle();
    __atomic_store_n(&ring->e1_done, b, __ATOMIC_RELEASE);
  }
  worker_pool_synctoken_jobdone(arg->sync);
}
#endif

static void sync_attention_hvx_decode_dma_worker(void *data, int _worker_index) {
  (void) _worker_index;
  AttnHvxDmaWorkerArg    *arg      = (AttnHvxDmaWorkerArg *) data;
  AttnHvxDmaRing         *ring     = arg->ring;
  const AttnHvxDecodeCtx *ctx      = ring->ctx;
  const int               exec_id  = arg->exec_id;
  const int               n_exec   = ring->n_exec;
  const int               ntasks   = ring->ntasks;
  const int               n_blocks = ring->n_blocks;
  const int               n_slots  = ring->n_slots;
  const HVX_Vector        v_scale  = sync_attention_hvx_splat_f32(ctx->scale);

  int s = 0;
  for (int b = 0; b < n_blocks; ++b) {
    while (__atomic_load_n(&ring->block_ready[s], __ATOMIC_ACQUIRE) != b) {
      asm volatile("pause(#8)" ::: "memory");
    }
    const int tok_start   = b * ATTN_HVX_DMA_BLOCK_KV;
    int       chunk_valid = ring->valid_end - tok_start;
    if (chunk_valid > ATTN_HVX_DMA_BLOCK_KV) {
      chunk_valid = ATTN_HVX_DMA_BLOCK_KV;
    }
    for (int ti = exec_id; ti < ntasks; ti += n_exec) {
      sync_attention_hvx_decode_dma_block(ctx, &ring->tasks[ti], ring->vtcm_k[s], ring->vtcm_v[s], tok_start,
                                          chunk_valid, ring->mask_start, v_scale);
    }
    __atomic_fetch_add(&ring->block_done[s], 1, __ATOMIC_RELEASE);
    if (++s == n_slots) {
      s = 0;
    }
  }
  for (int ti = exec_id; ti < ntasks; ti += n_exec) {
    sync_attention_hvx_decode_dma_finalize(ctx, &ring->tasks[ti]);
  }
  worker_pool_synctoken_jobdone(arg->sync);
}

static __attribute__((noinline)) int sync_attention_try_hvx_decode_dma_online(const AttnHvxDecodeCtx *base_ctx,
                                                                              uint8_t *vtcm_base, size_t vtcm_total,
                                                                              int valid_end, int gqa_factor,
                                                                              int group_step, int base_ntasks,
                                                                              int max_w) {
  if (base_ctx->page_count <= 0 || (base_ctx->page_size % ATTN_HVX_DMA_BLOCK_KV) != 0) {
    return 0;
  }
  if ((base_ctx->kv_quant_k || base_ctx->kv_quant_v) && base_ctx->page_size != ATTN_HVX_DMA_BLOCK_KV) {
    return 0;
  }
  const int    n_kv_heads     = base_ctx->n_kv_heads;
  const int    head_dim       = base_ctx->head_dim;
  const int    v_ocP          = base_ctx->v_ocP;
  const size_t k_fp16_bytes   = htp_attn_k_page_bytes(n_kv_heads, head_dim, ATTN_HVX_DMA_BLOCK_KV, 0);
  const size_t v_fp16_bytes   = htp_attn_v_page_bytes(n_kv_heads, head_dim, ATTN_HVX_DMA_BLOCK_KV, 0);
  const size_t k_i8_bytes     = htp_attn_k_page_bytes(n_kv_heads, head_dim, ATTN_HVX_DMA_BLOCK_KV, 1);
  const size_t v_i8_bytes     = htp_attn_v_page_bytes(n_kv_heads, head_dim, ATTN_HVX_DMA_BLOCK_KV, 1);
  const int    k_all_i8       = base_ctx->kv_quant_k && (base_ctx->kv_quant_start_page <= 0);
  const int    v_all_i8       = base_ctx->kv_quant_v && (base_ctx->kv_quant_start_page <= 0);
  const size_t k_slot_bytes   = k_all_i8 ? k_i8_bytes : k_fp16_bytes;
  const size_t v_slot_bytes   = v_all_i8 ? v_i8_bytes : v_fp16_bytes;
  const size_t k_block_stride = (k_slot_bytes + 127u) & ~(size_t) 127u;
  const size_t v_block_stride = (v_slot_bytes + 127u) & ~(size_t) 127u;
  if (k_slot_bytes == 0 || k_slot_bytes > 0xFFFFFFu || v_slot_bytes == 0 || v_slot_bytes > 0xFFFFFFu) {
    return 0;
  }
  const size_t scores_stride = (size_t) ATTN_HVX_DMA_BLOCK_KV * sizeof(float);
  const size_t probs_stride  = ((size_t) ATTN_HVX_DMA_BLOCK_KV * sizeof(__fp16) + 255u) & ~(size_t) 127u;
  const size_t out_bytes     = (size_t) 6 * (size_t) v_ocP * sizeof(HVX_Vector);
  const size_t per_task_vtcm = 3 * scores_stride + 3 * probs_stride + out_bytes;
  const int    n_blocks      = (valid_end + ATTN_HVX_DMA_BLOCK_KV - 1) / ATTN_HVX_DMA_BLOCK_KV;
  if (n_blocks < 2) {
    return 0;
  }
  const size_t slot_bytes = k_block_stride + v_block_stride;
  int          n_slots    = 2;
  int          use_dual   = 0;
#if __HVX_ARCH__ < 81
  // On v75/v79 (< v81), a single User DMA engine cannot saturate DDR->VTCM read bandwidth on
  // multi-page decode. Splitting each block's K and V in half across two DMA engines (Thread-0 +
  // 1 dedicated helper) feeding a 2- or 3-slot VTCM ring with compute workers speeds up decode
  // starting at 2 pages (> 256 tokens). Gated strictly to < v81: on v81 a single DMA engine
  // already saturates the coherent L2 port.
  const int dual_slots = n_blocks >= 3 ? 3 : 2;
  if (n_blocks >= 2 && max_w >= 4 && base_ntasks >= 2 && k_i8_bytes >= 256u && v_i8_bytes >= 256u &&
      (size_t) dual_slots * slot_bytes + (size_t) base_ntasks * per_task_vtcm <= vtcm_total) {
    n_slots  = dual_slots;
    use_dual = 1;
  }
#endif
  const size_t ring_bytes = (size_t) n_slots * slot_bytes;
  const size_t need_vtcm  = ring_bytes + (size_t) base_ntasks * per_task_vtcm;
  if (need_vtcm > vtcm_total) {
    return 0;
  }

  AttnHvxDecodeCtx ctx = *base_ctx;
  ctx.scores_stride    = scores_stride;
  ctx.probs_stride     = probs_stride;

  const int blocks_per_page = ctx.page_size / ATTN_HVX_DMA_BLOCK_KV;

  AttnHvxDmaRingTask tasks[ATTN_HVX_DECODE_MAX_TASKS];
  uint8_t           *task_vtcm_base = vtcm_base + ring_bytes;
  int                tidx           = 0;
  for (int kv = 0; kv < n_kv_heads; ++kv) {
    const int base = kv * gqa_factor;
    for (int g = 0; g < gqa_factor; g += group_step) {
      int cnt = gqa_factor - g;
      if (cnt > group_step) {
        cnt = group_step;
      }
      tasks[tidx].vtcm_scratch   = task_vtcm_base + (size_t) tidx * per_task_vtcm;
      tasks[tidx].kv_head        = kv;
      tasks[tidx].h_start        = base + g;
      tasks[tidx].h_count        = cnt;
      tasks[tidx].running_max[0] = -INFINITY;
      tasks[tidx].running_max[1] = -INFINITY;
      tasks[tidx].running_max[2] = -INFINITY;
      tasks[tidx].running_sum[0] = 0.0f;
      tasks[tidx].running_sum[1] = 0.0f;
      tasks[tidx].running_sum[2] = 0.0f;
      HVX_Vector *out_sf_buf     = (HVX_Vector *) (tasks[tidx].vtcm_scratch + 3 * scores_stride + 3 * probs_stride);
      for (int hi = 0; hi < cnt; ++hi) {
        for (int dt = 0; dt < v_ocP; ++dt) {
          out_sf_buf[hi * v_ocP + dt] = Q6_V_vzero();
        }
      }
      ++tidx;
    }
  }

  int n_exec = base_ntasks < max_w ? base_ntasks : max_w;
  if (n_exec < 1) {
    n_exec = 1;
  }
  int n_remote = n_exec - 1;

  AttnHvxDmaRing ring;
  ring.ctx             = &ctx;
  ring.tasks           = tasks;
  ring.ntasks          = base_ntasks;
  ring.n_exec          = n_exec;
  ring.n_blocks        = n_blocks;
  ring.n_slots         = n_slots;
  ring.blocks_per_page = blocks_per_page;
  ring.valid_end       = valid_end;
  ring.mask_start =
    (ctx.mask != NULL && ctx.mask_stride > 0) ? (valid_end > ctx.mask_stride ? (valid_end - ctx.mask_stride) : 0) : -1;
  ring.k_fp16_bytes = k_fp16_bytes;
  ring.v_fp16_bytes = v_fp16_bytes;
  ring.k_i8_bytes   = k_i8_bytes;
  ring.v_i8_bytes   = v_i8_bytes;
  for (int si = 0; si < n_slots; ++si) {
    ring.vtcm_k[si]      = (__fp16 *) (vtcm_base + (size_t) si * slot_bytes);
    ring.vtcm_v[si]      = (__fp16 *) (vtcm_base + (size_t) si * slot_bytes + k_block_stride);
    ring.block_ready[si] = -1;
    ring.block_done[si]  = 0;
  }

#if __HVX_ARCH__ < 81
  if (use_dual) {
    // Keep Thread-0 computing alongside (dual_exec - 1) remote HVX workers while 1 dedicated
    // Engine-1 helper runs the upper half of each block's K/V DMA in parallel with Thread-0's
    // Engine-0 (lower half). On v79 (6 HW threads): MoE gets 4 compute + 2 DMA engines (5 threads),
    // Q3 gets 5 compute + 2 DMA engines (6 threads) with 100% compute/DMA overlap on the 3-slot ring.
    int dual_exec = max_w - 1;
    if (dual_exec < 1) {
      dual_exec = 1;
    }
    if (dual_exec > base_ntasks) {
      dual_exec = base_ntasks;
    }
    const int n_remote_comp = dual_exec - 1;
    ring.n_exec             = dual_exec;
    ring.e1_cmd             = -1;
    ring.e1_done            = -1;

    worker_synctoken_t  sync;
    AttnHvxDmaWorkerArg wargs[ATTN_HVX_DECODE_MAX_TASKS + 1];
    worker_pool_job_t   jobs[ATTN_HVX_DECODE_MAX_TASKS + 1];
    const int           n_jobs = 1 + n_remote_comp;  // 1 Engine-1 helper + n_remote_comp compute workers
    worker_pool_synctoken_init(&sync, (unsigned) n_jobs);
    wargs[0].ring    = &ring;
    wargs[0].exec_id = 0;
    wargs[0].sync    = &sync;
    jobs[0].fptr     = sync_attention_hvx_decode_dma_e1_worker;
    jobs[0].dptr     = &wargs[0];
    for (int i = 0; i < n_remote_comp; ++i) {
      wargs[i + 1].ring    = &ring;
      wargs[i + 1].exec_id = i + 1;
      wargs[i + 1].sync    = &sync;
      jobs[i + 1].fptr     = sync_attention_hvx_decode_dma_worker;
      jobs[i + 1].dptr     = &wargs[i + 1];
    }
    const int enq_ok = (n_jobs == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                       (worker_pool_enqueue_batch(NULL, jobs, (unsigned) n_jobs) == 0);
    if (enq_ok) {
      // If the new KV token somehow landed in block 0, push it before starting block 0 DMA.
      const int push_in_block0 = (ctx.newK != NULL && ctx.newV != NULL && ctx.seq_current < ATTN_HVX_DMA_BLOCK_KV);
      if (push_in_block0) {
        for (int kv = 0; kv < n_kv_heads; ++kv) {
          sync_attention_hvx_decode_push_kv(&ctx, kv);
        }
        asm volatile("syncht" ::: "memory");
      }

      // Kick off block 0 Dual-DMA immediately (Engine 1 upper half + Engine 0 lower half).
      __atomic_store_n(&ring.e1_cmd, 0, __ATOMIC_RELEASE);
      const size_t k0_b    = (ctx.kv_quant_k && (0 >= ctx.kv_quant_start_page)) ? k_i8_bytes : k_fp16_bytes;
      const size_t v0_b    = (ctx.kv_quant_v && (0 >= ctx.kv_quant_start_page)) ? v_i8_bytes : v_fp16_bytes;
      const size_t k0_half = (k0_b >> 1) & ~(size_t) 127u;
      const size_t v0_half = (v0_b >> 1) & ~(size_t) 127u;
      attn_hvx_prep_1d(&g_attn_hvx_dma_desc[0][0], ctx.pastKPages[0], ring.vtcm_k[0], k0_half,
                       &g_attn_hvx_dma_desc[0][1]);
      attn_hvx_prep_1d(&g_attn_hvx_dma_desc[0][1], ctx.pastVPages[0], ring.vtcm_v[0], v0_half, NULL);
      attn_hvx_dmstart_pair(g_attn_hvx_dma_desc[0]);

      // Push the new single KV token (located in block >= 1 since seq_current >= 256) while block 0 DMA is in flight.
      if (ctx.newK != NULL && ctx.newV != NULL && !push_in_block0) {
        for (int kv = 0; kv < n_kv_heads; ++kv) {
          sync_attention_hvx_decode_push_kv(&ctx, kv);
        }
        asm volatile("syncht" ::: "memory");
      }

      dma_wait_for_idle();
      while (__atomic_load_n(&ring.e1_done, __ATOMIC_ACQUIRE) != 0) {
        asm volatile("pause(#8)" ::: "memory");
      }
      __atomic_store_n(&ring.block_done[0], 0, __ATOMIC_RELAXED);
      __atomic_store_n(&ring.block_ready[0], 0, __ATOMIC_RELEASE);

      const HVX_Vector v_scale = sync_attention_hvx_splat_f32(ctx.scale);
      int              cur_s   = 0;
      for (int b = 0; b < n_blocks; ++b) {
        int nxt_s = cur_s + 1;
        if (nxt_s == n_slots) {
          nxt_s = 0;
        }
        if (b + 1 < n_blocks) {
          const int nxt_b = b + 1;
          if (nxt_b >= n_slots && n_remote_comp > 0) {
            while (__atomic_load_n(&ring.block_done[nxt_s], __ATOMIC_ACQUIRE) < n_remote_comp) {
              asm volatile("pause(#8)" ::: "memory");
            }
          }
          __atomic_store_n(&ring.e1_cmd, nxt_b, __ATOMIC_RELEASE);
          const int    npg  = nxt_b / blocks_per_page;
          const size_t nk_b = (ctx.kv_quant_k && (npg >= ctx.kv_quant_start_page)) ? k_i8_bytes : k_fp16_bytes;
          const size_t nv_b = (ctx.kv_quant_v && (npg >= ctx.kv_quant_start_page)) ? v_i8_bytes : v_fp16_bytes;
          const size_t koff = (size_t) (nxt_b - npg * blocks_per_page) * nk_b;
          const size_t voff = (size_t) (nxt_b - npg * blocks_per_page) * nv_b;
          const size_t nk_h = (nk_b >> 1) & ~(size_t) 127u;
          const size_t nv_h = (nv_b >> 1) & ~(size_t) 127u;
          attn_hvx_prep_1d(&g_attn_hvx_dma_desc[nxt_s][0], ctx.pastKPages[npg] + koff, ring.vtcm_k[nxt_s], nk_h,
                           &g_attn_hvx_dma_desc[nxt_s][1]);
          attn_hvx_prep_1d(&g_attn_hvx_dma_desc[nxt_s][1], ctx.pastVPages[npg] + voff, ring.vtcm_v[nxt_s], nv_h, NULL);
          attn_hvx_dmstart_pair(g_attn_hvx_dma_desc[nxt_s]);
        }

        const int tok_start   = b * ATTN_HVX_DMA_BLOCK_KV;
        int       chunk_valid = valid_end - tok_start;
        if (chunk_valid > ATTN_HVX_DMA_BLOCK_KV) {
          chunk_valid = ATTN_HVX_DMA_BLOCK_KV;
        }
        for (int ti = 0; ti < base_ntasks; ti += dual_exec) {
          sync_attention_hvx_decode_dma_block(&ctx, &tasks[ti], ring.vtcm_k[cur_s], ring.vtcm_v[cur_s], tok_start,
                                              chunk_valid, ring.mask_start, v_scale);
        }

        if (b + 1 < n_blocks) {
          const int nxt_b = b + 1;
          dma_wait_for_idle();
          while (__atomic_load_n(&ring.e1_done, __ATOMIC_ACQUIRE) != nxt_b) {
            asm volatile("pause(#8)" ::: "memory");
          }
          __atomic_store_n(&ring.block_done[nxt_s], 0, __ATOMIC_RELAXED);
          __atomic_store_n(&ring.block_ready[nxt_s], nxt_b, __ATOMIC_RELEASE);
        }
        cur_s = nxt_s;
      }

      __atomic_store_n(&ring.e1_cmd, -2, __ATOMIC_RELEASE);
      for (int ti = 0; ti < base_ntasks; ti += dual_exec) {
        sync_attention_hvx_decode_dma_finalize(&ctx, &tasks[ti]);
      }
      worker_pool_synctoken_wait(&sync);
      return 1;
    }
    // Enqueue failed (pool busy): destroy unused synctoken and fall through to single-DMA path.
    worker_pool_synctoken_destroy(&sync);
    ring.n_exec  = n_exec;
    ring.n_slots = 2;
    n_slots      = 2;
  }
#else
  (void) use_dual;
#endif

  // If the new KV token somehow landed in block 0, push it before starting block 0 DMA.
  const int push_in_block0 = (ctx.newK != NULL && ctx.newV != NULL && ctx.seq_current < ATTN_HVX_DMA_BLOCK_KV);
  if (push_in_block0) {
    for (int kv = 0; kv < n_kv_heads; ++kv) {
      sync_attention_hvx_decode_push_kv(&ctx, kv);
    }
    asm volatile("syncht" ::: "memory");
  }

  // Kick off block 0 DMA immediately (K0 + V0 -> VTCM slot 0).
  const size_t k0_bytes = (ctx.kv_quant_k && (0 >= ctx.kv_quant_start_page)) ? k_i8_bytes : k_fp16_bytes;
  const size_t v0_bytes = (ctx.kv_quant_v && (0 >= ctx.kv_quant_start_page)) ? v_i8_bytes : v_fp16_bytes;
  attn_hvx_prep_1d(&g_attn_hvx_dma_desc[0][0], ctx.pastKPages[0], ring.vtcm_k[0], k0_bytes, &g_attn_hvx_dma_desc[0][1]);
  attn_hvx_prep_1d(&g_attn_hvx_dma_desc[0][1], ctx.pastVPages[0], ring.vtcm_v[0], v0_bytes, NULL);
  attn_hvx_dmstart_pair(g_attn_hvx_dma_desc[0]);

  // While block 0 DMA is in flight, push the new single KV token (located in block >= 1) and wake workers.
  if (ctx.newK != NULL && ctx.newV != NULL && !push_in_block0) {
    for (int kv = 0; kv < n_kv_heads; ++kv) {
      sync_attention_hvx_decode_push_kv(&ctx, kv);
    }
    asm volatile("syncht" ::: "memory");
  }

  worker_synctoken_t  sync;
  AttnHvxDmaWorkerArg wargs[ATTN_HVX_DECODE_MAX_TASKS];
  worker_pool_job_t   jobs[ATTN_HVX_DECODE_MAX_TASKS];
  int                 submitted = 0;
  if (n_remote > 0) {
    worker_pool_synctoken_init(&sync, (unsigned) n_remote);
    for (int i = 0; i < n_remote; ++i) {
      wargs[i].ring    = &ring;
      wargs[i].exec_id = i + 1;
      wargs[i].sync    = &sync;
      jobs[i].fptr     = sync_attention_hvx_decode_dma_worker;
      jobs[i].dptr     = &wargs[i];
    }
    if (n_remote == 1) {
      submitted = (worker_pool_submit(NULL, jobs[0]) == 0);
    } else {
      submitted = (worker_pool_enqueue_batch(NULL, jobs, (unsigned) n_remote) == 0);
    }
    if (!submitted) {
      worker_pool_synctoken_destroy(&sync);
      ring.n_exec = 1;
      n_exec      = 1;
      n_remote    = 0;
    }
  }

  // Wait for block 0 DMA to complete and publish slot 0.
  dma_wait_for_idle();
  __atomic_store_n(&ring.block_done[0], 0, __ATOMIC_RELAXED);
  __atomic_store_n(&ring.block_ready[0], 0, __ATOMIC_RELEASE);

  const HVX_Vector v_scale = sync_attention_hvx_splat_f32(ctx.scale);
  for (int b = 0; b < n_blocks; ++b) {
    const int cur_s = b & 1;
    if (b + 1 < n_blocks) {
      const int nxt_b = b + 1;
      const int nxt_s = nxt_b & 1;
      if (b >= 1 && n_remote > 0) {
        while (__atomic_load_n(&ring.block_done[nxt_s], __ATOMIC_ACQUIRE) < n_remote) {
          asm volatile("pause(#8)" ::: "memory");
        }
      }
      const int    npg      = nxt_b / blocks_per_page;
      const size_t nk_bytes = (ctx.kv_quant_k && (npg >= ctx.kv_quant_start_page)) ? k_i8_bytes : k_fp16_bytes;
      const size_t nv_bytes = (ctx.kv_quant_v && (npg >= ctx.kv_quant_start_page)) ? v_i8_bytes : v_fp16_bytes;
      const size_t koff     = (size_t) (nxt_b - npg * blocks_per_page) * nk_bytes;
      const size_t voff     = (size_t) (nxt_b - npg * blocks_per_page) * nv_bytes;
      attn_hvx_prep_1d(&g_attn_hvx_dma_desc[nxt_s][0], ctx.pastKPages[npg] + koff, ring.vtcm_k[nxt_s], nk_bytes,
                       &g_attn_hvx_dma_desc[nxt_s][1]);
      attn_hvx_prep_1d(&g_attn_hvx_dma_desc[nxt_s][1], ctx.pastVPages[npg] + voff, ring.vtcm_v[nxt_s], nv_bytes, NULL);
      attn_hvx_dmstart_pair(g_attn_hvx_dma_desc[nxt_s]);
    }

    const int tok_start   = b * ATTN_HVX_DMA_BLOCK_KV;
    int       chunk_valid = valid_end - tok_start;
    if (chunk_valid > ATTN_HVX_DMA_BLOCK_KV) {
      chunk_valid = ATTN_HVX_DMA_BLOCK_KV;
    }
    for (int ti = 0; ti < base_ntasks; ti += n_exec) {
      sync_attention_hvx_decode_dma_block(&ctx, &tasks[ti], ring.vtcm_k[cur_s], ring.vtcm_v[cur_s], tok_start,
                                          chunk_valid, ring.mask_start, v_scale);
    }

    if (b + 1 < n_blocks) {
      const int nxt_b = b + 1;
      const int nxt_s = nxt_b & 1;
      dma_wait_for_idle();
      __atomic_store_n(&ring.block_done[nxt_s], 0, __ATOMIC_RELAXED);
      __atomic_store_n(&ring.block_ready[nxt_s], nxt_b, __ATOMIC_RELEASE);
    }
  }

  for (int ti = 0; ti < base_ntasks; ti += n_exec) {
    sync_attention_hvx_decode_dma_finalize(&ctx, &tasks[ti]);
  }
  if (submitted) {
    worker_pool_synctoken_wait(&sync);
  }
  return 1;
}

static void sync_attention_hvx_decode_worker(void *data, int _worker_index) {
  (void) _worker_index;
  AttnHvxDecodeTask *t = (AttnHvxDecodeTask *) data;
  const int          n = t->batch_count > 1 ? t->batch_count : 1;
  for (int k = 0; k < n; ++k) {
    sync_attention_hvx_decode_task_run(t + k);
  }
  if (t->sync != NULL) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

int sync_attention_try_hvx_decode_direct(__fp16 *O, const __fp16 *Q, const __fp16 *pastK, const __fp16 *pastV,
                                         uint8_t **pastKPages, uint8_t **pastVPages, const __fp16 *newK,
                                         const __fp16 *newV, int qo_len, int seq_current, int seq_add, int n_heads,
                                         int n_kv_heads, int head_dim, float scale, int mask_stride, const void *mask,
                                         int mask_is_fp16, int page_count, int page_size, int kv_quant_mode) {
  if (O == NULL || Q == NULL || qo_len != 1) {
    return 0;
  }
  const void *eff_mask        = (mask != NULL && mask_stride > 0) ? mask : NULL;
  int         eff_mask_stride = eff_mask != NULL ? mask_stride : 0;
  if (eff_mask != NULL && eff_mask_stride == 1 && mask_is_fp16) {
    uint16_t m_bits = 0;
    memcpy(&m_bits, eff_mask, sizeof(m_bits));
    if ((m_bits & 0x7FFF) == 0) {
      eff_mask        = NULL;
      eff_mask_stride = 0;
    }
  }
  if (head_dim <= 0 || (head_dim % 64) != 0 || head_dim > ATTN_HVX_DECODE_MAX_HEAD_DIM) {
    return 0;
  }
  if (n_kv_heads <= 0 || n_heads <= 0 || (n_heads % n_kv_heads) != 0) {
    return 0;
  }
  if (page_count > 0) {
    if (pastKPages == NULL || pastVPages == NULL || page_size <= 0 || (page_size % 32) != 0) {
      return 0;
    }
  } else if (pastK == NULL || pastV == NULL) {
    return 0;
  }
  const int N         = seq_current + seq_add;
  int       valid_end = N;
  if (mask_stride < 0) {
    const int causal_end = seq_current + 1;
    valid_end            = causal_end < N ? causal_end : N;
  }
  if (valid_end <= 0) {
    return 0;
  }
  if (page_count > 0 && valid_end > page_count * page_size) {
    return 0;
  }

  const int gqa_factor = n_heads / n_kv_heads;
  const int max_w      = g_max_num_workers > 0 ? (int) g_max_num_workers : 1;
  int       group_step = 1;
  if (gqa_factor >= 3 && (gqa_factor % 3) == 0 && (n_kv_heads >= 4 || valid_end > 256 || (n_heads / 2) > max_w)) {
    group_step = 3;
  } else if (gqa_factor >= 2 && n_heads > max_w) {
    group_step = 2;
  }
  // Fused single-token KV push requires exactly 1 task per kv_head (no cross-task write race).
  if (newK != NULL && newV != NULL) {
    if (seq_add != 1 || group_step != gqa_factor || seq_current < 0) {
      return 0;
    }
    if (page_count > 0 && (seq_current / page_size) >= page_count) {
      return 0;
    }
  }

  const int groups_per_kv = (gqa_factor + group_step - 1) / group_step;
  const int base_ntasks   = n_kv_heads * groups_per_kv;
  if (base_ntasks > ATTN_HVX_DECODE_MAX_TASKS) {
    return 0;
  }

  uint8_t     *vtcm_base  = (uint8_t *) vtcm_manager_get_vtcm_base();
  const size_t vtcm_total = (size_t) vtcm_manager_get_vtcm_size();
  if (vtcm_base == NULL || vtcm_total == 0) {
    return 0;
  }

  AttnHvxDecodeCtx ctx;
  ctx.O                   = O;
  ctx.Q                   = Q;
  ctx.pastK               = pastK;
  ctx.pastV               = pastV;
  ctx.pastKPages          = pastKPages;
  ctx.pastVPages          = pastVPages;
  ctx.newK                = newK;
  ctx.newV                = newV;
  ctx.seq_current         = seq_current;
  ctx.n_kv_heads          = n_kv_heads;
  ctx.head_dim            = head_dim;
  ctx.k_icP               = head_dim >> 5;
  ctx.v_ocP               = head_dim >> 5;
  ctx.page_count          = page_count;
  ctx.page_size           = page_size;
  ctx.mask                = eff_mask;
  ctx.mask_stride         = eff_mask_stride;
  ctx.mask_is_fp16        = mask_is_fp16;
  ctx.scale               = scale;
  ctx.scores_stride       = 0;
  ctx.probs_stride        = 0;
  const int kv_qflags     = htp_attn_kv_quant_flags(kv_quant_mode);
  const int kv_start_page = htp_attn_kv_quant_start_page(kv_quant_mode);
  const int last_page     = (page_count > 0 && page_size > 0) ? ((valid_end - 1) / page_size) : 0;
  const int any_quant_pg  = (kv_qflags != 0) && (page_count <= 0 || last_page >= kv_start_page);
  ctx.kv_quant_k          = (any_quant_pg && (kv_qflags & HTP_ATTN_KV_QUANT_K)) ? 1 : 0;
  ctx.kv_quant_v          = (any_quant_pg && (kv_qflags & HTP_ATTN_KV_QUANT_V)) ? 1 : 0;
  ctx.kv_quant_start_page = kv_start_page;
  ctx.k_scale_offset =
    (ctx.kv_quant_k && page_count > 0) ? htp_attn_k_page_scale_offset(n_kv_heads, head_dim, page_size) : 0;
  ctx.v_scale_offset =
    (ctx.kv_quant_v && page_count > 0) ? htp_attn_v_page_scale_offset(n_kv_heads, head_dim, page_size) : 0;

  // For multi-page contexts (> 256 tokens) or mixed FP16/INT8 pages, stream 256-token KV pages
  // into double-/triple-buffered VTCM via User DMA while persistent HVX workers run online-softmax
  // QK+SV from 1-cycle VTCM in parallel. Direct DDR HVX loads suffer cold L2 misses once KV spans
  // multiple pages (> 256 tokens), causing a throughput valley between 256 and 1024 tokens.
  const int has_mixed_pages = (ctx.kv_quant_k || ctx.kv_quant_v) && (ctx.kv_quant_start_page > 0) && (page_count > 0);
  if ((valid_end > ATTN_HVX_DMA_BLOCK_KV || has_mixed_pages) &&
      sync_attention_try_hvx_decode_dma_online(&ctx, vtcm_base, vtcm_total, valid_end, gqa_factor, group_step,
                                               base_ntasks, max_w)) {
    return 1;
  }

  // Split-KV fallback across idle HVX workers for non-DMA long contexts when base_ntasks < max_w.
  int split_k = 1;
  if (valid_end > ATTN_HVX_DECODE_ONEPASS_MAX_KV && max_w > 1) {
    while (split_k < 8 && (base_ntasks * (split_k * 2)) <= max_w &&
           (base_ntasks * (split_k * 2)) <= ATTN_HVX_DECODE_MAX_TASKS &&
           valid_end >= (split_k * 2) * ATTN_HVX_DECODE_CHUNK_KV) {
      split_k *= 2;
    }
  }

  const int scratch_n =
    (valid_end <= ATTN_HVX_DECODE_ONEPASS_MAX_KV && split_k == 1) ? ((valid_end + 31) & ~31) : ATTN_HVX_DECODE_CHUNK_KV;
  const size_t scores_stride = (size_t) scratch_n * sizeof(float);
  const size_t probs_stride  = ((size_t) scratch_n * sizeof(__fp16) + 255u) & ~(size_t) 127u;
  const size_t out_bytes     = (size_t) 6 * (size_t) (head_dim >> 5) * sizeof(HVX_Vector);
  const size_t per_task_vtcm = 3 * scores_stride + 3 * probs_stride + out_bytes;
  const int    ntasks        = base_ntasks * split_k;
  if (vtcm_total < (size_t) ntasks * per_task_vtcm) {
    return 0;
  }
  ctx.scores_stride = scores_stride;
  ctx.probs_stride  = probs_stride;

  const int total_tiles     = (valid_end + 31) >> 5;
  const int tiles_per_split = (total_tiles + split_k - 1) / split_k;
  const int has_push        = (newK != NULL && newV != NULL) ? 1 : 0;

  AttnHvxDecodeTask tasks[ATTN_HVX_DECODE_MAX_TASKS];
  int               tidx = 0;
  for (int kv = 0; kv < n_kv_heads; ++kv) {
    const int base = kv * gqa_factor;
    for (int g = 0; g < gqa_factor; g += group_step) {
      int cnt = gqa_factor - g;
      if (cnt > group_step) {
        cnt = group_step;
      }
      for (int sp = 0; sp < split_k; ++sp) {
        int tb = sp * tiles_per_split * 32;
        int te = (sp + 1) * tiles_per_split * 32;
        if (tb > valid_end) {
          tb = valid_end;
        }
        if (te > valid_end) {
          te = valid_end;
        }
        tasks[tidx].ctx          = &ctx;
        tasks[tidx].vtcm_scratch = vtcm_base + (size_t) tidx * per_task_vtcm;
        tasks[tidx].tok_begin    = tb;
        tasks[tidx].tok_end      = te;
        tasks[tidx].valid_end    = valid_end;
        tasks[tidx].kv_head      = kv;
        tasks[tidx].h_start      = base + g;
        tasks[tidx].h_count      = cnt;
        tasks[tidx].do_push_kv   = (has_push && tb <= seq_current && seq_current < te) ? 1 : 0;
        tasks[tidx].write_out    = (split_k == 1) ? 1 : 0;
        tasks[tidx].batch_count  = 1;
        tasks[tidx].out_max[0]   = -INFINITY;
        tasks[tidx].out_max[1]   = -INFINITY;
        tasks[tidx].out_max[2]   = -INFINITY;
        tasks[tidx].out_sum[0]   = 0.0f;
        tasks[tidx].out_sum[1]   = 0.0f;
        tasks[tidx].out_sum[2]   = 0.0f;
        tasks[tidx].sync         = NULL;
        ++tidx;
      }
    }
  }

  // For very short contexts (<= 32 tokens, 1 KV tile), reduce worker wakeup count so thread
  // launch/barrier latency does not outweigh the tiny 1-tile compute.
  const int short_inline = (valid_end <= 16 && ntasks <= 4 && head_dim <= 64);
  if (ntasks <= 1 || max_w <= 1 || short_inline) {
    for (int i = 0; i < ntasks; ++i) {
      sync_attention_hvx_decode_task_run(&tasks[i]);
    }
  } else {
    const int          group_per_job = (valid_end <= 32 && ntasks >= 4) ? 2 : 1;
    const int          n_jobs        = (ntasks + group_per_job - 1) / group_per_job;
    const int          n_remote      = n_jobs - 1;
    worker_synctoken_t sync;
    worker_pool_synctoken_init(&sync, (unsigned) n_remote);
    worker_pool_job_t jobs[ATTN_HVX_DECODE_MAX_TASKS];
    for (int j = 0; j < n_remote; ++j) {
      const int idx = (j + 1) * group_per_job;
      int       cnt = ntasks - idx;
      if (cnt > group_per_job) {
        cnt = group_per_job;
      }
      tasks[idx].batch_count = cnt;
      tasks[idx].sync        = &sync;
      jobs[j].fptr           = sync_attention_hvx_decode_worker;
      jobs[j].dptr           = &tasks[idx];
    }
    int submitted = 0;
    if (n_remote == 1) {
      submitted = (worker_pool_submit(NULL, jobs[0]) == 0);
    } else {
      submitted = (worker_pool_enqueue_batch(NULL, jobs, (unsigned) n_remote) == 0);
    }
    const int local_end = group_per_job < ntasks ? group_per_job : ntasks;
    for (int i = 0; i < local_end; ++i) {
      sync_attention_hvx_decode_task_run(&tasks[i]);
    }
    if (submitted) {
      worker_pool_synctoken_wait(&sync);
    } else {
      worker_pool_synctoken_destroy(&sync);
      for (int i = local_end; i < ntasks; ++i) {
        sync_attention_hvx_decode_task_run(&tasks[i]);
      }
    }
  }

  if (split_k > 1) {
    const int    v_ocP      = ctx.v_ocP;
    const size_t out_sf_off = 3 * scores_stride + 3 * probs_stride;
    for (int bt = 0; bt < base_ntasks; ++bt) {
      const int t0      = bt * split_k;
      const int h_start = tasks[t0].h_start;
      const int h_count = tasks[t0].h_count;
      for (int hi = 0; hi < h_count; ++hi) {
        float g_max = -INFINITY;
        for (int sp = 0; sp < split_k; ++sp) {
          if (tasks[t0 + sp].out_sum[hi] > 0.0f && tasks[t0 + sp].out_max[hi] > g_max) {
            g_max = tasks[t0 + sp].out_max[hi];
          }
        }
        float g_sum = 0.0f;
        float w[8];
        for (int sp = 0; sp < split_k; ++sp) {
          if (tasks[t0 + sp].out_sum[hi] > 0.0f) {
            w[sp] = expf(tasks[t0 + sp].out_max[hi] - g_max);
            g_sum += tasks[t0 + sp].out_sum[hi] * w[sp];
          } else {
            w[sp] = 0.0f;
          }
        }
        const float inv_g_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        __fp16     *dst       = O + (size_t) (h_start + hi) * head_dim;
        for (int dt = 0; dt < v_ocP; dt += 2) {
          HVX_Vector acc0 = Q6_V_vzero();
          HVX_Vector acc1 = Q6_V_vzero();
          for (int sp = 0; sp < split_k; ++sp) {
            const float scale_sp = w[sp] * inv_g_sum;
            if (scale_sp == 0.0f) {
              continue;
            }
            const HVX_Vector  vs     = sync_attention_hvx_splat_f32(scale_sp);
            const HVX_Vector *src_sf = (const HVX_Vector *) (tasks[t0 + sp].vtcm_scratch + out_sf_off);
            acc0 =
              Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(src_sf[hi * v_ocP + dt + 0], vs), acc0));
            acc1 =
              Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(src_sf[hi * v_ocP + dt + 1], vs), acc1));
          }
          vmemu(dst + dt * 32) = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(acc1, acc0));
        }
      }
    }
  }
  return 1;
}

int sync_attention_try_hvx_decode(const SyncAttentionTaskState *state) {
  if (state == NULL || state->async_push != NULL) {
    return 0;
  }
  const int kv_qflags = (state->kv_quant_k ? HTP_ATTN_KV_QUANT_K : 0) | (state->kv_quant_v ? HTP_ATTN_KV_QUANT_V : 0);
  const int kv_quant_mode = htp_attn_pack_kv_quant(kv_qflags, state->kv_quant_start_page);
  return sync_attention_try_hvx_decode_direct(
    state->O, state->Q, state->pastK, state->pastV, state->pastKPages, state->pastVPages, NULL, NULL, state->qo_len,
    state->seq_current, state->N - state->seq_current, state->n_kv_heads * state->gqa_factor, state->n_kv_heads,
    state->head_dim, state->scale, state->mask_stride, state->mask, state->online_pages ? 1 : 0, state->page_count,
    state->page_size, kv_quant_mode);
}

void sync_attention_run_tasks(SyncAttentionTaskState *state, int n_tasks) {
  hmx_queue_begin();
  if (n_tasks <= 0) {
    hmx_queue_end();
    return;
  }
  // Dispatch even a single task onto a worker thread (64 KB stack) when the pool is available:
  // grouped prefill + softmax_tile_pair exceed FastRPC Thread-0's ~16 KB stack.
  if (n_tasks == 1 && worker_pool_available(NULL) != 0) {
    for (int task = 0; task < state->total_heads; ++task) {
      sync_attention_process_task(state, task, 0);
    }
    hmx_queue_end();
    return;
  }

  worker_pool_job_t job;
  job.fptr = sync_attention_worker;
  job.dptr = state;

  worker_pool_synctoken_init(&(state->sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    if (worker_pool_submit(NULL, job) != 0) {
      sync_attention_worker(state, 0);
    }
  }
  worker_pool_synctoken_wait(&(state->sync_ctx));
  hmx_queue_end();
}
