#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "dsp/hvx_utils.h"
#include "dsp/pwl.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"
#include "htp_command.h"

// Unbiased sigmoid of one router row. A scalar expf per expert dominated the
// MoE prefill, so the row goes through the same PWL vector path the LSTM gates
// use. A short tail is staged through a zero-padded vector: only the live lanes
// are stored, and the load never runs past the row.
static void topkRouteProbs(const __fp16 *row, __fp16 *out, int rowSize) {
  const HVX_Vector zero_v = Q6_V_vzero();
  const HVX_Vector one_v  = Q6_Vh_vsplat_R(0x3c00);
  int              i      = 0;
  for (; i + 64 <= rowSize; i += 64) {
    vmemu((HVX_Vector *) (out + i)) =
      htp_ops_sigmoid_fp16_pwl_vec(vmemu((const HVX_Vector *) (row + i)), zero_v, one_v);
  }
  if (i < rowSize) {
    __attribute__((aligned(128))) __fp16 stage[64];
    const int live = rowSize - i;
    __builtin_memcpy(stage, row + i, (size_t) live * sizeof(__fp16));
    for (int j = live; j < 64; ++j) {
      stage[j] = (__fp16) 0;
    }
    vmem(stage) = htp_ops_sigmoid_fp16_pwl_vec(vmem(stage), zero_v, one_v);
    __builtin_memcpy(out + i, stage, (size_t) live * sizeof(__fp16));
  }
}

// The selection bias is the same for every row, so widening it once per worker removes a fp16->float
// convert from the per-expert scan. Bounded stack buffer; wider rows keep the inline convert.
#define TOPK_BIAS_CACHE_MAX 128

// Lane indices matching Q6_Wsf_vcvt_Vhf(v): lo holds even halfwords, hi holds odd halfwords.
alignas(128) static const int32_t kTopkEvenIdx[32] = {
  0,  2,  4,  6,  8,  10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
  32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62,
};
alignas(128) static const int32_t kTopkOddIdx[32] = {
  1,  3,  5,  7,  9,  11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
  33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63,
};

// HVX top-k for rows fitting in one 64-lane fp16 vector (1 <= rowSize <= 64).
// When Pack64 is true, each input row occupies 64 fp16 lanes (NC4HW4 area=1 layout),
// while output values remain packed to rowSize (RouteSigmoid) or k (!RouteSigmoid).
template <bool RouteSigmoid, bool Pack64 = false>
static void topkSmallVec64(const __fp16 *input, const __fp16 *bias, __fp16 *values, int32_t *indices, int rowSize,
                           int rows, int k) {
  const HVX_Vector     zero_v    = Q6_V_vzero();
  const HVX_Vector     one_v     = Q6_Vh_vsplat_R(0x3c00);
  const HVX_Vector     vIdxLo    = vmem(kTopkEvenIdx);
  const HVX_Vector     vIdxHi    = vmem(kTopkOddIdx);
  const HVX_Vector     vRowSize  = Q6_V_vsplat_R(rowSize);
  const HVX_Vector     vBigIdx   = Q6_V_vsplat_R(64);
  const HVX_Vector     vNegInf   = Q6_V_vsplat_R((int32_t) 0xFF800000);
  const HVX_Vector     vAbsMask  = Q6_V_vsplat_R(0x7FFFFFFF);
  const HVX_Vector     vInfBits  = Q6_V_vsplat_R(0x7F800000);
  const HVX_VectorPred baseLiveL = Q6_Q_vcmp_gt_VwVw(vRowSize, vIdxLo);
  const HVX_VectorPred baseLiveH = Q6_Q_vcmp_gt_VwVw(vRowSize, vIdxHi);
  const HVX_Vector     initIdxL  = Q6_V_vmux_QVV(baseLiveL, vIdxLo, vBigIdx);
  const HVX_Vector     initIdxH  = Q6_V_vmux_QVV(baseLiveH, vIdxHi, vBigIdx);
  const int            inStride  = Pack64 ? 64 : rowSize;
  const uint32_t       rowBytes  = (uint32_t) ((size_t) rowSize * sizeof(__fp16));

  __attribute__((aligned(128))) __fp16 stage[64];
  HVX_Vector vBiasLo = zero_v;
  HVX_Vector vBiasHi = zero_v;
  if (RouteSigmoid) {
    __builtin_memcpy(stage, bias, (size_t) rowSize * sizeof(__fp16));
    for (int j = rowSize; j < 64; ++j) {
      stage[j] = (__fp16) 0;
    }
    const HVX_VectorPair bf = Q6_Wsf_vcvt_Vhf(vmem(stage));
    vBiasLo                 = Q6_V_lo_W(bf);
    vBiasHi                 = Q6_V_hi_W(bf);
  }

  int r = 0;
  // Interleave two independent rows to hide the 4-cycle HVX vror/vmax/vmin dependency chains.
  for (; r + 2 <= rows && (Pack64 || (rows - (r + 1)) * rowSize >= 64); r += 2) {
    const __fp16 *row0      = input + (size_t) r * inStride;
    const __fp16 *row1      = row0 + inStride;
    __fp16       *out0      = values + (size_t) r * (RouteSigmoid ? rowSize : k);
    __fp16       *out1      = out0 + (RouteSigmoid ? rowSize : k);
    int32_t      *selected0 = indices + (size_t) r * k;
    int32_t      *selected1 = selected0 + k;

    HVX_Vector vVal0 = vmemu((const HVX_Vector *) row0);
    HVX_Vector vVal1 = vmemu((const HVX_Vector *) row1);
    if (RouteSigmoid) {
      vVal0 = htp_ops_sigmoid_fp16_pwl_vec(vVal0, zero_v, one_v);
      vVal1 = htp_ops_sigmoid_fp16_pwl_vec(vVal1, zero_v, one_v);
      if (rowSize == 64) {
        vmemu((HVX_Vector *) out0) = vVal0;
        vmemu((HVX_Vector *) out1) = vVal1;
      } else {
        vstu_variable(out0, rowBytes, vVal0);
        vstu_variable(out1, rowBytes, vVal1);
      }
    }

    const HVX_VectorPair sf0 = Q6_Wsf_vcvt_Vhf(vVal0);
    const HVX_VectorPair sf1 = Q6_Wsf_vcvt_Vhf(vVal1);
    HVX_Vector           s0L = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf0), vBiasLo) : Q6_V_lo_W(sf0);
    HVX_Vector           s0H = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf0), vBiasHi) : Q6_V_hi_W(sf0);
    HVX_Vector           s1L = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf1), vBiasLo) : Q6_V_lo_W(sf1);
    HVX_Vector           s1H = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf1), vBiasHi) : Q6_V_hi_W(sf1);

    const HVX_VectorPred nan0L = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0L, vAbsMask), vInfBits);
    const HVX_VectorPred nan0H = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0H, vAbsMask), vInfBits);
    const HVX_VectorPred nan1L = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s1L, vAbsMask), vInfBits);
    const HVX_VectorPred nan1H = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s1H, vAbsMask), vInfBits);
    s0L                        = Q6_V_vmux_QVV(Q6_Q_and_QQn(baseLiveL, nan0L), s0L, vNegInf);
    s0H                        = Q6_V_vmux_QVV(Q6_Q_and_QQn(baseLiveH, nan0H), s0H, vNegInf);
    s1L                        = Q6_V_vmux_QVV(Q6_Q_and_QQn(baseLiveL, nan1L), s1L, vNegInf);
    s1H                        = Q6_V_vmux_QVV(Q6_Q_and_QQn(baseLiveH, nan1H), s1H, vNegInf);
    HVX_Vector idx0L           = initIdxL;
    HVX_Vector idx0H           = initIdxH;
    HVX_Vector idx1L           = initIdxL;
    HVX_Vector idx1H           = initIdxH;

    for (int j = 0; j < k; ++j) {
      HVX_Vector m0 = Q6_Vsf_vmax_VsfVsf(s0L, s0H);
      HVX_Vector m1 = Q6_Vsf_vmax_VsfVsf(s1L, s1H);
      m0            = Q6_Vsf_vmax_VsfVsf(m0, Q6_V_vror_VR(m0, 64));
      m1            = Q6_Vsf_vmax_VsfVsf(m1, Q6_V_vror_VR(m1, 64));
      m0            = Q6_Vsf_vmax_VsfVsf(m0, Q6_V_vror_VR(m0, 32));
      m1            = Q6_Vsf_vmax_VsfVsf(m1, Q6_V_vror_VR(m1, 32));
      m0            = Q6_Vsf_vmax_VsfVsf(m0, Q6_V_vror_VR(m0, 16));
      m1            = Q6_Vsf_vmax_VsfVsf(m1, Q6_V_vror_VR(m1, 16));
      m0            = Q6_Vsf_vmax_VsfVsf(m0, Q6_V_vror_VR(m0, 8));
      m1            = Q6_Vsf_vmax_VsfVsf(m1, Q6_V_vror_VR(m1, 8));
      m0            = Q6_Vsf_vmax_VsfVsf(m0, Q6_V_vror_VR(m0, 4));
      m1            = Q6_Vsf_vmax_VsfVsf(m1, Q6_V_vror_VR(m1, 4));

      HVX_Vector b0 = Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m0, s0L), vBigIdx, idx0L),
                                      Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m0, s0H), vBigIdx, idx0H));
      HVX_Vector b1 = Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m1, s1L), vBigIdx, idx1L),
                                      Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m1, s1H), vBigIdx, idx1H));
      b0            = Q6_Vw_vmin_VwVw(b0, Q6_V_vror_VR(b0, 64));
      b1            = Q6_Vw_vmin_VwVw(b1, Q6_V_vror_VR(b1, 64));
      b0            = Q6_Vw_vmin_VwVw(b0, Q6_V_vror_VR(b0, 32));
      b1            = Q6_Vw_vmin_VwVw(b1, Q6_V_vror_VR(b1, 32));
      b0            = Q6_Vw_vmin_VwVw(b0, Q6_V_vror_VR(b0, 16));
      b1            = Q6_Vw_vmin_VwVw(b1, Q6_V_vror_VR(b1, 16));
      b0            = Q6_Vw_vmin_VwVw(b0, Q6_V_vror_VR(b0, 8));
      b1            = Q6_Vw_vmin_VwVw(b1, Q6_V_vror_VR(b1, 8));
      b0            = Q6_Vw_vmin_VwVw(b0, Q6_V_vror_VR(b0, 4));
      b1            = Q6_Vw_vmin_VwVw(b1, Q6_V_vror_VR(b1, 4));

      const int32_t win0 = Q6_R_vextract_VR(b0, 0);
      const int32_t win1 = Q6_R_vextract_VR(b1, 0);
      selected0[j]       = win0;
      selected1[j]       = win1;
      if (!RouteSigmoid) {
        out0[j] = row0[win0];
        out1[j] = row1[win1];
      }
      if (j + 1 < k) {
        const HVX_VectorPred h0L = Q6_Q_vcmp_eq_VwVw(idx0L, b0);
        const HVX_VectorPred h0H = Q6_Q_vcmp_eq_VwVw(idx0H, b0);
        const HVX_VectorPred h1L = Q6_Q_vcmp_eq_VwVw(idx1L, b1);
        const HVX_VectorPred h1H = Q6_Q_vcmp_eq_VwVw(idx1H, b1);
        s0L                      = Q6_V_vmux_QVV(h0L, vNegInf, s0L);
        s0H                      = Q6_V_vmux_QVV(h0H, vNegInf, s0H);
        s1L                      = Q6_V_vmux_QVV(h1L, vNegInf, s1L);
        s1H                      = Q6_V_vmux_QVV(h1H, vNegInf, s1H);
        idx0L                    = Q6_V_vmux_QVV(h0L, vBigIdx, idx0L);
        idx0H                    = Q6_V_vmux_QVV(h0H, vBigIdx, idx0H);
        idx1L                    = Q6_V_vmux_QVV(h1L, vBigIdx, idx1L);
        idx1H                    = Q6_V_vmux_QVV(h1H, vBigIdx, idx1H);
      }
    }
  }

  for (; r < rows; ++r) {
    const __fp16 *row      = input + (size_t) r * inStride;
    __fp16       *out      = values + (size_t) r * (RouteSigmoid ? rowSize : k);
    int32_t      *selected = indices + (size_t) r * k;
    const bool    fullVec  = Pack64 || (rows - r) * rowSize >= 64;

    HVX_Vector vIn;
    if (fullVec) {
      vIn = vmemu((const HVX_Vector *) row);
    } else {
      __builtin_memcpy(stage, row, (size_t) rowSize * sizeof(__fp16));
      for (int j = rowSize; j < 64; ++j) {
        stage[j] = (__fp16) 0;
      }
      vIn = vmem(stage);
    }

    HVX_Vector vVal = vIn;
    if (RouteSigmoid) {
      vVal = htp_ops_sigmoid_fp16_pwl_vec(vIn, zero_v, one_v);
      if (rowSize == 64) {
        vmemu((HVX_Vector *) out) = vVal;
      } else {
        vstu_variable(out, rowBytes, vVal);
      }
    }

    const HVX_VectorPair sf  = Q6_Wsf_vcvt_Vhf(vVal);
    HVX_Vector           sLo = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf), vBiasLo) : Q6_V_lo_W(sf);
    HVX_Vector           sHi = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf), vBiasHi) : Q6_V_hi_W(sf);

    const HVX_VectorPred nanLo = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(sLo, vAbsMask), vInfBits);
    const HVX_VectorPred nanHi = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(sHi, vAbsMask), vInfBits);
    sLo                        = Q6_V_vmux_QVV(Q6_Q_and_QQn(baseLiveL, nanLo), sLo, vNegInf);
    sHi                        = Q6_V_vmux_QVV(Q6_Q_and_QQn(baseLiveH, nanHi), sHi, vNegInf);
    HVX_Vector idxL            = initIdxL;
    HVX_Vector idxH            = initIdxH;

    for (int j = 0; j < k; ++j) {
      HVX_Vector m = Q6_Vsf_vmax_VsfVsf(sLo, sHi);
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 64));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 32));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 16));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 8));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 4));

      HVX_Vector bestIdx = Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m, sLo), vBigIdx, idxL),
                                           Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m, sHi), vBigIdx, idxH));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 64));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 32));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 16));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 8));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 4));

      const int32_t win = Q6_R_vextract_VR(bestIdx, 0);
      selected[j]       = win;
      if (!RouteSigmoid) {
        out[j] = row[win];
      }
      if (j + 1 < k) {
        const HVX_VectorPred hitLo = Q6_Q_vcmp_eq_VwVw(idxL, bestIdx);
        const HVX_VectorPred hitHi = Q6_Q_vcmp_eq_VwVw(idxH, bestIdx);
        sLo                        = Q6_V_vmux_QVV(hitLo, vNegInf, sLo);
        sHi                        = Q6_V_vmux_QVV(hitHi, vNegInf, sHi);
        idxL                       = Q6_V_vmux_QVV(hitLo, vBigIdx, idxL);
        idxH                       = Q6_V_vmux_QVV(hitHi, vBigIdx, idxH);
      }
    }
  }
}

// HVX top-k for rows fitting in two 64-lane fp16 vectors (64 < rowSize <= 128, e.g. 86-expert routers).
// When Pack64 is true, inP0 holds plane 0 (channels 0..63, stride 64) and inP1 holds plane 1 (channels 64..rowSize-1,
// stride 64) from NC4HW4 area=1 layout, eliminating the preceding TENSOR_CONVERT completely.
template <bool RouteSigmoid, bool Pack64 = false>
static void topkSmallVec128(const __fp16 *inP0, const __fp16 *inP1, const __fp16 *bias, __fp16 *values,
                            int32_t *indices, int rowSize, int rows, int k) {
  const HVX_Vector     zero_v     = Q6_V_vzero();
  const HVX_Vector     one_v      = Q6_Vh_vsplat_R(0x3c00);
  const HVX_Vector     sigSL      = RouteSigmoid ? *((const HVX_Vector *) htp_ops_sigmoid_slope_lo) : zero_v;
  const HVX_Vector     sigBL      = RouteSigmoid ? *((const HVX_Vector *) htp_ops_sigmoid_bias_lo) : zero_v;
  const HVX_Vector     sigSH      = RouteSigmoid ? *((const HVX_Vector *) htp_ops_sigmoid_slope_hi) : zero_v;
  const HVX_Vector     sigBH      = RouteSigmoid ? *((const HVX_Vector *) htp_ops_sigmoid_bias_hi) : zero_v;
  const HVX_Vector     vIdx0Lo    = vmem(kTopkEvenIdx);
  const HVX_Vector     vIdx0Hi    = vmem(kTopkOddIdx);
  const HVX_Vector     v64        = Q6_V_vsplat_R(64);
  const HVX_Vector     vIdx1Lo    = Q6_Vw_vadd_VwVw(vIdx0Lo, v64);
  const HVX_Vector     vIdx1Hi    = Q6_Vw_vadd_VwVw(vIdx0Hi, v64);
  const HVX_Vector     vRowSize   = Q6_V_vsplat_R(rowSize);
  const HVX_Vector     vBigIdx    = Q6_V_vsplat_R(128);
  const HVX_Vector     vNegInf    = Q6_V_vsplat_R((int32_t) 0xFF800000);
  const HVX_Vector     vInfRepl   = Q6_V_vsplat_R((int32_t) 0xFF780000);
  const HVX_Vector     vNanRepl   = Q6_V_vsplat_R((int32_t) 0xFF7FC000);
  const HVX_Vector     vAbsMask   = Q6_V_vsplat_R(0x7FFFFFFF);
  const HVX_Vector     vInfBits   = Q6_V_vsplat_R(0x7F800000);
  const HVX_VectorPred baseLive1L = Q6_Q_vcmp_gt_VwVw(vRowSize, vIdx1Lo);
  const HVX_VectorPred baseLive1H = Q6_Q_vcmp_gt_VwVw(vRowSize, vIdx1Hi);
  const HVX_Vector     initIdx1L  = Q6_V_vmux_QVV(baseLive1L, vIdx1Lo, vBigIdx);
  const HVX_Vector     initIdx1H  = Q6_V_vmux_QVV(baseLive1H, vIdx1Hi, vBigIdx);
  const int            tailLen    = rowSize - 64;
  const uint32_t       tailBytes  = (uint32_t) ((size_t) tailLen * sizeof(__fp16));

  __attribute__((aligned(128))) __fp16 stage[64];
  HVX_Vector vBias0Lo = zero_v, vBias0Hi = zero_v;
  HVX_Vector vBias1Lo = zero_v, vBias1Hi = zero_v;
  if (RouteSigmoid) {
    const HVX_VectorPair bf0 = Q6_Wsf_vcvt_Vhf(vmemu((const HVX_Vector *) bias));
    vBias0Lo                 = Q6_V_lo_W(bf0);
    vBias0Hi                 = Q6_V_hi_W(bf0);
    __builtin_memcpy(stage, bias + 64, (size_t) tailLen * sizeof(__fp16));
    for (int j = tailLen; j < 64; ++j) {
      stage[j] = (__fp16) 0;
    }
    const HVX_VectorPair bf1 = Q6_Wsf_vcvt_Vhf(vmem(stage));
    vBias1Lo                 = Q6_V_lo_W(bf1);
    vBias1Hi                 = Q6_V_hi_W(bf1);
  }

  if (Pack64 && rows > 0) {
    l2fetch(inP0, 128, 128, (uint32_t) rows, 0);
    l2fetch(inP1, 128, 128, (uint32_t) rows, 0);
  }
  auto sanitizeFull = [&](HVX_Vector v) -> HVX_Vector {
    v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v, vNegInf), vInfRepl, v);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(v, vAbsMask), vInfBits), vNanRepl, v);
  };
  auto sanitizeTail = [&](HVX_Vector v, HVX_VectorPred live) -> HVX_Vector {
    v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v, vNegInf), vInfRepl, v);
    v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(v, vAbsMask), vInfBits), vNanRepl, v);
    return Q6_V_vmux_QVV(live, v, vNegInf);
  };

  int r = 0;
  // Interleave two independent rows without per-row index register copies: already-selected lanes
  // are masked to -INFINITY while valid -inf / NaN map to -3.3e38 / -3.4e38, freeing 8 live HVX
  // registers and eliminating stack spills inside the k-iteration loop.
  for (; r + 2 <= rows && (Pack64 || (rows - (r + 1)) * rowSize >= 128); r += 2) {
    const __fp16 *aP0       = Pack64 ? (inP0 + (size_t) r * 64) : (inP0 + (size_t) r * rowSize);
    const __fp16 *aP1       = Pack64 ? (inP1 + (size_t) r * 64) : (aP0 + 64);
    const __fp16 *bP0       = Pack64 ? (aP0 + 64) : (aP0 + rowSize);
    const __fp16 *bP1       = Pack64 ? (aP1 + 64) : (bP0 + 64);
    __fp16       *outA      = values + (size_t) r * (RouteSigmoid ? rowSize : k);
    __fp16       *outB      = outA + (RouteSigmoid ? rowSize : k);
    int32_t      *selectedA = indices + (size_t) r * k;
    int32_t      *selectedB = selectedA + k;

    HVX_Vector va0 = vmemu((const HVX_Vector *) aP0);
    HVX_Vector va1 = vmemu((const HVX_Vector *) aP1);
    HVX_Vector vb0 = vmemu((const HVX_Vector *) bP0);
    HVX_Vector vb1 = vmemu((const HVX_Vector *) bP1);
    if (RouteSigmoid) {
      va0 = htp_ops_sigmoid_fp16_pwl_vec_preloaded(va0, zero_v, one_v, sigSL, sigBL, sigSH, sigBH);
      va1 = htp_ops_sigmoid_fp16_pwl_vec_preloaded(va1, zero_v, one_v, sigSL, sigBL, sigSH, sigBH);
      vb0 = htp_ops_sigmoid_fp16_pwl_vec_preloaded(vb0, zero_v, one_v, sigSL, sigBL, sigSH, sigBH);
      vb1 = htp_ops_sigmoid_fp16_pwl_vec_preloaded(vb1, zero_v, one_v, sigSL, sigBL, sigSH, sigBH);
      vmemu((HVX_Vector *) outA) = va0;
      vstu_variable(outA + 64, tailBytes, va1);
      vmemu((HVX_Vector *) outB) = vb0;
      vstu_variable(outB + 64, tailBytes, vb1);
    }

    const HVX_VectorPair sfa0 = Q6_Wsf_vcvt_Vhf(va0);
    const HVX_VectorPair sfa1 = Q6_Wsf_vcvt_Vhf(va1);
    const HVX_VectorPair sfb0 = Q6_Wsf_vcvt_Vhf(vb0);
    const HVX_VectorPair sfb1 = Q6_Wsf_vcvt_Vhf(vb1);
    HVX_Vector a0L = sanitizeFull(RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sfa0), vBias0Lo) : Q6_V_lo_W(sfa0));
    HVX_Vector a0H = sanitizeFull(RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sfa0), vBias0Hi) : Q6_V_hi_W(sfa0));
    HVX_Vector a1L =
      sanitizeTail(RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sfa1), vBias1Lo) : Q6_V_lo_W(sfa1), baseLive1L);
    HVX_Vector a1H =
      sanitizeTail(RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sfa1), vBias1Hi) : Q6_V_hi_W(sfa1), baseLive1H);
    HVX_Vector b0L = sanitizeFull(RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sfb0), vBias0Lo) : Q6_V_lo_W(sfb0));
    HVX_Vector b0H = sanitizeFull(RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sfb0), vBias0Hi) : Q6_V_hi_W(sfb0));
    HVX_Vector b1L =
      sanitizeTail(RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sfb1), vBias1Lo) : Q6_V_lo_W(sfb1), baseLive1L);
    HVX_Vector b1H =
      sanitizeTail(RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sfb1), vBias1Hi) : Q6_V_hi_W(sfb1), baseLive1H);

    for (int j = 0; j < k; ++j) {
      HVX_Vector ma = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(a0L, a0H), Q6_Vsf_vmax_VsfVsf(a1L, a1H));
      HVX_Vector mb = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(b0L, b0H), Q6_Vsf_vmax_VsfVsf(b1L, b1H));
      ma            = Q6_Vsf_vmax_VsfVsf(ma, Q6_V_vror_VR(ma, 64));
      mb            = Q6_Vsf_vmax_VsfVsf(mb, Q6_V_vror_VR(mb, 64));
      ma            = Q6_Vsf_vmax_VsfVsf(ma, Q6_V_vror_VR(ma, 32));
      mb            = Q6_Vsf_vmax_VsfVsf(mb, Q6_V_vror_VR(mb, 32));
      ma            = Q6_Vsf_vmax_VsfVsf(ma, Q6_V_vror_VR(ma, 16));
      mb            = Q6_Vsf_vmax_VsfVsf(mb, Q6_V_vror_VR(mb, 16));
      ma            = Q6_Vsf_vmax_VsfVsf(ma, Q6_V_vror_VR(ma, 8));
      mb            = Q6_Vsf_vmax_VsfVsf(mb, Q6_V_vror_VR(mb, 8));
      ma            = Q6_Vsf_vmax_VsfVsf(ma, Q6_V_vror_VR(ma, 4));
      mb            = Q6_Vsf_vmax_VsfVsf(mb, Q6_V_vror_VR(mb, 4));

      HVX_Vector bestA =
        Q6_Vw_vmin_VwVw(Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(ma, a0L), vBigIdx, vIdx0Lo),
                                        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(ma, a0H), vBigIdx, vIdx0Hi)),
                        Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(ma, a1L), vBigIdx, initIdx1L),
                                        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(ma, a1H), vBigIdx, initIdx1H)));
      HVX_Vector bestB =
        Q6_Vw_vmin_VwVw(Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(mb, b0L), vBigIdx, vIdx0Lo),
                                        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(mb, b0H), vBigIdx, vIdx0Hi)),
                        Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(mb, b1L), vBigIdx, initIdx1L),
                                        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(mb, b1H), vBigIdx, initIdx1H)));
      bestA = Q6_Vw_vmin_VwVw(bestA, Q6_V_vror_VR(bestA, 64));
      bestB = Q6_Vw_vmin_VwVw(bestB, Q6_V_vror_VR(bestB, 64));
      bestA = Q6_Vw_vmin_VwVw(bestA, Q6_V_vror_VR(bestA, 32));
      bestB = Q6_Vw_vmin_VwVw(bestB, Q6_V_vror_VR(bestB, 32));
      bestA = Q6_Vw_vmin_VwVw(bestA, Q6_V_vror_VR(bestA, 16));
      bestB = Q6_Vw_vmin_VwVw(bestB, Q6_V_vror_VR(bestB, 16));
      bestA = Q6_Vw_vmin_VwVw(bestA, Q6_V_vror_VR(bestA, 8));
      bestB = Q6_Vw_vmin_VwVw(bestB, Q6_V_vror_VR(bestB, 8));
      bestA = Q6_Vw_vmin_VwVw(bestA, Q6_V_vror_VR(bestA, 4));
      bestB = Q6_Vw_vmin_VwVw(bestB, Q6_V_vror_VR(bestB, 4));

      const int32_t winA = Q6_R_vextract_VR(bestA, 0);
      const int32_t winB = Q6_R_vextract_VR(bestB, 0);
      selectedA[j]       = winA;
      selectedB[j]       = winB;
      if (!RouteSigmoid) {
        outA[j] = Pack64 ? (winA < 64 ? aP0[winA] : aP1[winA - 64]) : aP0[winA];
        outB[j] = Pack64 ? (winB < 64 ? bP0[winB] : bP1[winB - 64]) : bP0[winB];
      }
      if (j + 1 < k) {
        a0L = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vIdx0Lo, bestA), vNegInf, a0L);
        a0H = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vIdx0Hi, bestA), vNegInf, a0H);
        a1L = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(initIdx1L, bestA), vNegInf, a1L);
        a1H = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(initIdx1H, bestA), vNegInf, a1H);
        b0L = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vIdx0Lo, bestB), vNegInf, b0L);
        b0H = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vIdx0Hi, bestB), vNegInf, b0H);
        b1L = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(initIdx1L, bestB), vNegInf, b1L);
        b1H = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(initIdx1H, bestB), vNegInf, b1H);
      }
    }
  }

  for (; r < rows; ++r) {
    const __fp16 *rP0      = Pack64 ? (inP0 + (size_t) r * 64) : (inP0 + (size_t) r * rowSize);
    const __fp16 *rP1      = Pack64 ? (inP1 + (size_t) r * 64) : (rP0 + 64);
    __fp16       *out      = values + (size_t) r * (RouteSigmoid ? rowSize : k);
    int32_t      *selected = indices + (size_t) r * k;
    const bool    fullVec1 = Pack64 || (rows - r) * rowSize >= 128;

    const HVX_Vector vIn0 = vmemu((const HVX_Vector *) rP0);
    HVX_Vector       vIn1;
    if (fullVec1) {
      vIn1 = vmemu((const HVX_Vector *) rP1);
    } else {
      __builtin_memcpy(stage, rP1, (size_t) tailLen * sizeof(__fp16));
      for (int j = tailLen; j < 64; ++j) {
        stage[j] = (__fp16) 0;
      }
      vIn1 = vmem(stage);
    }

    HVX_Vector vVal0 = vIn0;
    HVX_Vector vVal1 = vIn1;
    if (RouteSigmoid) {
      vVal0                     = htp_ops_sigmoid_fp16_pwl_vec(vIn0, zero_v, one_v);
      vVal1                     = htp_ops_sigmoid_fp16_pwl_vec(vIn1, zero_v, one_v);
      vmemu((HVX_Vector *) out) = vVal0;
      vstu_variable(out + 64, tailBytes, vVal1);
    }

    const HVX_VectorPair sf0 = Q6_Wsf_vcvt_Vhf(vVal0);
    const HVX_VectorPair sf1 = Q6_Wsf_vcvt_Vhf(vVal1);
    HVX_Vector           s0L = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf0), vBias0Lo) : Q6_V_lo_W(sf0);
    HVX_Vector           s0H = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf0), vBias0Hi) : Q6_V_hi_W(sf0);
    HVX_Vector           s1L = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf1), vBias1Lo) : Q6_V_lo_W(sf1);
    HVX_Vector           s1H = RouteSigmoid ? Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf1), vBias1Hi) : Q6_V_hi_W(sf1);

    s0L = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0L, vAbsMask), vInfBits), vNegInf, s0L);
    s0H = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s0H, vAbsMask), vInfBits), vNegInf, s0H);
    s1L =
      Q6_V_vmux_QVV(Q6_Q_and_QQn(baseLive1L, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s1L, vAbsMask), vInfBits)), s1L, vNegInf);
    s1H =
      Q6_V_vmux_QVV(Q6_Q_and_QQn(baseLive1H, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(s1H, vAbsMask), vInfBits)), s1H, vNegInf);
    HVX_Vector i0L = vIdx0Lo, i0H = vIdx0Hi, i1L = initIdx1L, i1H = initIdx1H;

    for (int j = 0; j < k; ++j) {
      HVX_Vector m = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(s0L, s0H), Q6_Vsf_vmax_VsfVsf(s1L, s1H));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 64));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 32));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 16));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 8));
      m            = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 4));

      HVX_Vector bestIdx = Q6_Vw_vmin_VwVw(Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m, s0L), vBigIdx, i0L),
                                                           Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m, s0H), vBigIdx, i0H)),
                                           Q6_Vw_vmin_VwVw(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m, s1L), vBigIdx, i1L),
                                                           Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(m, s1H), vBigIdx, i1H)));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 64));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 32));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 16));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 8));
      bestIdx            = Q6_Vw_vmin_VwVw(bestIdx, Q6_V_vror_VR(bestIdx, 4));

      const int32_t win = Q6_R_vextract_VR(bestIdx, 0);
      selected[j]       = win;
      if (!RouteSigmoid) {
        out[j] = Pack64 ? (win < 64 ? rP0[win] : rP1[win - 64]) : rP0[win];
      }
      if (j + 1 < k) {
        const HVX_VectorPred hit0L = Q6_Q_vcmp_eq_VwVw(i0L, bestIdx);
        const HVX_VectorPred hit0H = Q6_Q_vcmp_eq_VwVw(i0H, bestIdx);
        const HVX_VectorPred hit1L = Q6_Q_vcmp_eq_VwVw(i1L, bestIdx);
        const HVX_VectorPred hit1H = Q6_Q_vcmp_eq_VwVw(i1H, bestIdx);
        s0L                        = Q6_V_vmux_QVV(hit0L, vNegInf, s0L);
        s0H                        = Q6_V_vmux_QVV(hit0H, vNegInf, s0H);
        s1L                        = Q6_V_vmux_QVV(hit1L, vNegInf, s1L);
        s1H                        = Q6_V_vmux_QVV(hit1H, vNegInf, s1H);
        i0L                        = Q6_V_vmux_QVV(hit0L, vBigIdx, i0L);
        i0H                        = Q6_V_vmux_QVV(hit0H, vBigIdx, i0H);
        i1L                        = Q6_V_vmux_QVV(hit1L, vBigIdx, i1L);
        i1H                        = Q6_V_vmux_QVV(hit1H, vBigIdx, i1H);
      }
    }
  }
}

template <bool RouteSigmoid>
static void topkSmall(const __fp16 *input, const __fp16 *bias, __fp16 *values, int32_t *indices, int rowSize, int rows,
                      int k) {
  if (rowSize <= 64) {
    topkSmallVec64<RouteSigmoid, false>(input, bias, values, indices, rowSize, rows, k);
    return;
  }
  if (rowSize <= 128) {
    topkSmallVec128<RouteSigmoid, false>(input, nullptr, bias, values, indices, rowSize, rows, k);
    return;
  }
  float      biasF[TOPK_BIAS_CACHE_MAX] = { 0.0f };
  const bool useBiasF                   = RouteSigmoid && rowSize <= TOPK_BIAS_CACHE_MAX;
  if (useBiasF) {
    for (int i = 0; i < rowSize; ++i) {
      biasF[i] = (float) bias[i];
    }
  }
  for (int r = 0; r < rows; ++r) {
    const __fp16 *row      = input + (size_t) r * rowSize;
    __fp16       *out      = values + (size_t) r * (RouteSigmoid ? rowSize : k);
    int32_t      *selected = indices + (size_t) r * k;
    if (RouteSigmoid) {
      topkRouteProbs(row, out, rowSize);
    }
    float   scores[DSP_TOPKV2_SMALL_MAX_K];
    int32_t experts[DSP_TOPKV2_SMALL_MAX_K];
    int     size = 0;
    for (int i = 0; i < rowSize; ++i) {
      float score = RouteSigmoid ? ((float) out[i] + (useBiasF ? biasF[i] : (float) bias[i])) : (float) row[i];
      if (__builtin_isnan(score)) {
        score = -INFINITY;
      }
      // Scan in expert order and use strict comparisons to retain the first index on ties.
      if (size == k && score <= scores[k - 1]) {
        continue;
      }
      int pos = size < k ? size++ : k - 1;
      while (pos > 0 && score > scores[pos - 1]) {
        scores[pos]  = scores[pos - 1];
        experts[pos] = experts[pos - 1];
        --pos;
      }
      scores[pos]  = score;
      experts[pos] = i;
    }
    for (int j = 0; j < k; ++j) {
      selected[j] = experts[j];
      if (!RouteSigmoid) {
        out[j] = row[experts[j]];
      }
    }
  }
}

extern "C" {

// Rows are independent and write disjoint output slices, so a prefill's hundreds
// of router rows go to the worker pool; decode's single row stays inline.
typedef struct {
  worker_synctoken_t *sync;
  const __fp16       *input;
  const __fp16       *bias;
  __fp16             *values;
  int32_t            *indices;
  int                 rowSize;
  int                 totalRows;
  int                 k;
  int                 r0;
  int                 r1;
  bool                route;
  bool                pack64;
} TopkSmallTask;

static void topkSmallWorker(void *data, int workerIndex) {
  (void) workerIndex;
  const TopkSmallTask *t    = (const TopkSmallTask *) data;
  const int            rows = t->r1 - t->r0;
  if (t->pack64) {
    const __fp16 *p0  = t->input + (size_t) t->r0 * 64;
    const __fp16 *p1  = t->input + (size_t) (t->totalRows + t->r0) * 64;
    __fp16       *val = t->values + (size_t) t->r0 * (t->route ? t->rowSize : t->k);
    int32_t      *idx = t->indices + (size_t) t->r0 * t->k;
    if (t->rowSize <= 64) {
      if (t->route) {
        topkSmallVec64<true, true>(p0, t->bias, val, idx, t->rowSize, rows, t->k);
      } else {
        topkSmallVec64<false, true>(p0, nullptr, val, idx, t->rowSize, rows, t->k);
      }
    } else {
      if (t->route) {
        topkSmallVec128<true, true>(p0, p1, t->bias, val, idx, t->rowSize, rows, t->k);
      } else {
        topkSmallVec128<false, true>(p0, p1, nullptr, val, idx, t->rowSize, rows, t->k);
      }
    }
  } else if (t->route) {
    topkSmall<true>(t->input + (size_t) t->r0 * t->rowSize, t->bias, t->values + (size_t) t->r0 * t->rowSize,
                    t->indices + (size_t) t->r0 * t->k, t->rowSize, rows, t->k);
  } else {
    topkSmall<false>(t->input + (size_t) t->r0 * t->rowSize, nullptr, t->values + (size_t) t->r0 * t->k,
                     t->indices + (size_t) t->r0 * t->k, t->rowSize, rows, t->k);
  }
  if (t->sync != nullptr) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

static void topkSmallDispatch(const __fp16 *input, const __fp16 *bias, __fp16 *values, int32_t *indices, int rowSize,
                              int rows, int k, bool route, bool pack64) {
  int nw = (int) g_max_num_workers;
  if (nw > 16) {
    nw = 16;
  }
  if (nw < 2 || rows < 16) {
    TopkSmallTask t = { nullptr, input, bias, values, indices, rowSize, rows, k, 0, rows, route, pack64 };
    topkSmallWorker(&t, 0);
    return;
  }
  const int          slices   = nw < rows ? nw : rows;
  const int          n_remote = slices - 1;
  TopkSmallTask      tasks[16];
  worker_pool_job_t  jobs[16];
  worker_synctoken_t sync;
  for (int w = 0; w < slices; ++w) {
    tasks[w] = { (w < n_remote) ? &sync : nullptr, input, bias,  values, indices, rowSize, rows, k, rows * w / slices,
                 rows * (w + 1) / slices,          route, pack64 };
  }
  for (int w = 0; w < n_remote; ++w) {
    jobs[w].fptr = topkSmallWorker;
    jobs[w].dptr = &tasks[w];
  }
  worker_pool_synctoken_init(&sync, (unsigned) n_remote);
  const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                          (worker_pool_enqueue_batch(NULL, jobs, (unsigned) n_remote) == 0);
  topkSmallWorker(&tasks[n_remote], n_remote);
  if (submitted) {
    worker_pool_synctoken_wait(&sync);
  } else {
    for (int w = 0; w < n_remote; ++w) {
      topkSmallWorker(&tasks[w], 0);
    }
    worker_pool_synctoken_wait(&sync);
  }
}

AEEResult htp_ops_topkv2_small_fp16(uint8_t *values, uint8_t *indices, const uint8_t *input, const uint8_t *bias,
                                    int32_t rowSize, int32_t rows, int32_t k) {
  if (values == nullptr || indices == nullptr || input == nullptr || rows <= 0 || k < 1 || k > DSP_TOPKV2_SMALL_MAX_K ||
      k > rowSize) {
    return AEE_EBADPARM;
  }
  topkSmallDispatch((const __fp16 *) input, (const __fp16 *) bias, (__fp16 *) values, (int32_t *) indices, rowSize,
                    rows, k, bias != nullptr, false);
  return AEE_SUCCESS;
}

typedef struct {
  uint8_t            *stageDst;
  const uint8_t      *stageSrc;
  size_t              copyOff;
  size_t              copyLen;
  volatile int       *copyDone;
  int                 nw;
  TopkSmallTask       tk;
  worker_synctoken_t *sync;
} TopkFusedStageTask;

static void topkFusedStageWorker(void *data, int workerIndex) {
  (void) workerIndex;
  const TopkFusedStageTask *t = (const TopkFusedStageTask *) data;
  for (size_t i = 0; i < t->copyLen; i += 128) {
    vmem((HVX_Vector *) (t->stageDst + t->copyOff + i)) = vmemu((const HVX_Vector *) (t->stageSrc + t->copyOff + i));
  }
  __atomic_fetch_add(t->copyDone, 1, __ATOMIC_RELEASE);
  while (__atomic_load_n(t->copyDone, __ATOMIC_ACQUIRE) < t->nw) {
    asm volatile("pause(#8)" ::: "memory");
  }
  topkSmallWorker((void *) &t->tk, 0);
  if (t->sync != nullptr) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

static constexpr size_t kTopkStageBufBytes = 256u * 1024u;
static uint8_t         *gTopkStageBuf      = nullptr;

extern "C" void htp_ops_topk_release_scratch(void) {
  free(gTopkStageBuf);
  gTopkStageBuf = nullptr;
}

AEEResult htp_ops_topkv2_small_pack64_fp16(uint8_t *values, uint8_t *indices, const uint8_t *input, const uint8_t *bias,
                                           int32_t rowSize, int32_t rows, int32_t k, int32_t stageInput) {
  if (values == nullptr || indices == nullptr || input == nullptr || rows <= 0 || rowSize <= 0 || rowSize > 128 ||
      k < 1 || k > DSP_TOPKV2_SMALL_MAX_K || k > rowSize) {
    return AEE_EBADPARM;
  }
  if (stageInput != 0) {
    const size_t c4      = (size_t) ((rowSize + 63) / 64);
    const size_t inBytes = (size_t) rows * c4 * 128u;
    uint8_t     *stageTo = nullptr;
    if (inBytes <= kTopkStageBufBytes) {
      if (gTopkStageBuf == nullptr) {
        gTopkStageBuf = (uint8_t *) memalign(4096, kTopkStageBufBytes);
      }
      if (gTopkStageBuf != nullptr) {
        // Stage in L2-resident scratch without touching VTCM so g_act_stage survives across routers
        // into the immediately following shared_expert/gate_up matmul.
        stageTo = gTopkStageBuf;
      }
    }
    if (stageTo == nullptr) {
      uint8_t     *vtcm_base = (uint8_t *) vtcm_manager_get_vtcm_base();
      const size_t vtcm_size = (size_t) vtcm_manager_get_vtcm_size();
      if (vtcm_base == nullptr || inBytes + 128u > vtcm_size) {
        return -99;
      }
      stageTo = vtcm_seq_alloc(&vtcm_base, inBytes);
      if (stageTo == nullptr) {
        return -99;
      }
    }
    int nw = (int) g_max_num_workers;
    if (nw > 8) {
      nw = 8;
    }
    if (nw > rows) {
      nw = rows;
    }
    if (nw < 2 || rows < 16 || inBytes < 8192u) {
      for (size_t i = 0; i < inBytes; i += 128u) {
        vmem((HVX_Vector *) (stageTo + i)) = vmemu((const HVX_Vector *) (input + i));
      }
      topkSmallDispatch((const __fp16 *) stageTo, (const __fp16 *) bias, (__fp16 *) values, (int32_t *) indices,
                        rowSize, rows, k, bias != nullptr, true);
      return AEE_SUCCESS;
    }
    // Single worker-pool dispatch fusing stage copy + spin barrier + top-k (eliminates 2nd dispatch).
    volatile int       copyDone = 0;
    TopkFusedStageTask tasks[8];
    worker_pool_job_t  jobs[8];
    worker_synctoken_t sync;
    const size_t       vecs = inBytes / 128u;
    const int          rem  = nw - 1;
    const bool         rt   = (bias != nullptr);
    for (int w = 0; w < nw; ++w) {
      const size_t v0   = vecs * (size_t) w / (size_t) nw;
      const size_t v1   = vecs * (size_t) (w + 1) / (size_t) nw;
      tasks[w].stageDst = stageTo;
      tasks[w].stageSrc = input;
      tasks[w].copyOff  = v0 * 128u;
      tasks[w].copyLen  = (v1 - v0) * 128u;
      tasks[w].copyDone = &copyDone;
      tasks[w].nw       = nw;
      tasks[w].tk       = { nullptr,
                            (const __fp16 *) stageTo,
                            (const __fp16 *) bias,
                            (__fp16 *) values,
                            (int32_t *) indices,
                            rowSize,
                            rows,
                            k,
                            rows * w / nw,
                            rows * (w + 1) / nw,
                            rt,
                            true };
      tasks[w].sync     = (w < rem) ? &sync : nullptr;
    }
    for (int w = 0; w < rem; ++w) {
      jobs[w].fptr = topkFusedStageWorker;
      jobs[w].dptr = &tasks[w];
    }
    worker_pool_synctoken_init(&sync, (unsigned) rem);
    const int submitted = (rem == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                       (worker_pool_enqueue_batch(NULL, jobs, (unsigned) rem) == 0);
    if (submitted) {
      topkFusedStageWorker(&tasks[rem], rem);
      worker_pool_synctoken_wait(&sync);
    } else {
      for (size_t i = 0; i < inBytes; i += 128u) {
        vmem((HVX_Vector *) (stageTo + i)) = vmemu((const HVX_Vector *) (input + i));
      }
      TopkSmallTask t0 = { nullptr,
                           (const __fp16 *) stageTo,
                           (const __fp16 *) bias,
                           (__fp16 *) values,
                           (int32_t *) indices,
                           rowSize,
                           rows,
                           k,
                           0,
                           rows,
                           rt,
                           true };
      topkSmallWorker(&t0, 0);
    }
    return AEE_SUCCESS;
  }
  topkSmallDispatch((const __fp16 *) input, (const __fp16 *) bias, (__fp16 *) values, (int32_t *) indices, rowSize,
                    rows, k, bias != nullptr, true);
  return AEE_SUCCESS;
}

// Order-preserving fp16 bit key: monotonic uint16 so integer compares rank values correctly,
// treating -0.0 equal to +0.0 (preserving smallest-index tie-breaking) and ranking NaN below -inf.
static inline uint16_t htp_topk_ord(uint16_t b) {
  if ((b & 0x7fffu) > 0x7c00u) {
    return 0u;
  }
  if (b == 0x8000u) {
    return 0x8000u;
  }
  return (b & 0x8000u) ? (uint16_t)~b : (uint16_t)(b | 0x8000u);
}

typedef struct {
  uint16_t bits;  // original fp16 bits
  uint16_t ord;   // sortable key
  int32_t index;
} TopKEntry;

static inline void htp_topk_sift_down_from(TopKEntry* heap, int32_t size, int32_t start) {
  int32_t i = start;
  for (;;) {
    int32_t l = 2 * i + 1;
    if (l >= size) {
      return;
    }
    int32_t smallest = l;
    if (l + 1 < size) {
      const TopKEntry* a = &heap[l];
      const TopKEntry* b = &heap[l + 1];
      if (b->ord < a->ord || (b->ord == a->ord && b->index > a->index)) {
        smallest = l + 1;
      }
    }
    // Stop when child >= parent in (ord asc, index desc) order: on equal values the LARGER index
    // is the eviction candidate and must stay below the root.
    if (heap[smallest].ord > heap[i].ord ||
        (heap[smallest].ord == heap[i].ord && heap[smallest].index <= heap[i].index)) {
      return;
    }
    TopKEntry t = heap[smallest];
    heap[smallest] = heap[i];
    heap[i] = t;
    i = smallest;
  }
}

// General largest-k TopK over the last axis, fp16 values / int32 indices. Output sorted by
// (value desc, index asc), matching the CPU reference up to equal-value tie order.
// Rows are staged into VTCM with 128B vector loads first: scalar reads of rpcmem are pathologically
// slow, VTCM-resident scalars are not.
AEEResult htp_ops_topkv2_fp16(uint8_t* values, uint8_t* indices, uint8_t* input, int32_t rowSize, int32_t rows,
                              int32_t k) {
  if (values == nullptr || indices == nullptr || input == nullptr || rowSize <= 0 || rows <= 0 || k <= 0 ||
      k > rowSize) {
    return AEE_EBADPARM;
  }
  TopKEntry* heap = (TopKEntry*)malloc((size_t)k * sizeof(TopKEntry));
  if (heap == nullptr) {
    return AEE_ENOMEMORY;
  }
  uint8_t* vtcm = (uint8_t*)vtcm_manager_get_vtcm_base();
  // Stage each row through VTCM (scalar reads of rpcmem are pathologically slow). Cap the chunk at
  // the real VTCM capacity and 1MB; chunkEl is 0 when no usable VTCM, in which case `step` falls
  // back to the whole row so the chunk loop still terminates and reads straight from the source.
  size_t vtcmCap = (vtcm != nullptr) ? (size_t)vtcm_manager_get_vtcm_size() : 0;
  if (vtcmCap > (size_t)(1024 * 1024)) {
    vtcmCap = (size_t)(1024 * 1024);
  }
  const size_t chunkEl = vtcmCap / sizeof(__fp16);
  const int32_t step = (chunkEl > 0) ? (int32_t)chunkEl : rowSize;
  const __fp16* src = (const __fp16*)input;
  uint16_t* valueOut = (uint16_t*)values;
  int32_t* indexOut = (int32_t*)indices;
  for (int32_t r = 0; r < rows; ++r) {
    const __fp16* row = src + (size_t)r * rowSize;
    int32_t heapSize = 0;
    for (int32_t base = 0; base < rowSize; base += step) {
      const int32_t n = (rowSize - base < step) ? (rowSize - base) : step;
      const uint16_t* data;
      if (chunkEl > 0) {
        const uint8_t* sp = (const uint8_t*)(row + base);
        uint8_t* dp = vtcm;
        const int32_t nbytes = n * 2;
        int32_t off = 0;
        for (; off + 128 <= nbytes; off += 128) {
          vmemu((HVX_Vector*)(dp + off)) = vmemu((const HVX_Vector*)(sp + off));
        }
        for (; off < nbytes; ++off) {
          dp[off] = sp[off];
        }
        data = (const uint16_t*)vtcm;
      } else {
        data = (const uint16_t*)(row + base);
      }
      for (int32_t i = 0; i < n; ++i) {
        const uint16_t bits = data[i];
        const uint16_t ord = htp_topk_ord(bits);
        const int32_t idx = base + i;
        if (heapSize < k) {
          heap[heapSize].bits = bits;
          heap[heapSize].ord = ord;
          heap[heapSize].index = idx;
          ++heapSize;
          if (heapSize == k) {
            // build the min-heap bottom-up once the first k entries are in
            for (int32_t j = k / 2 - 1; j >= 0; --j) {
              htp_topk_sift_down_from(heap, heapSize, j);
            }
          }
        } else if (ord > heap[0].ord || (ord == heap[0].ord && idx < heap[0].index)) {
          heap[0].bits = bits;
          heap[0].ord = ord;
          heap[0].index = idx;
          htp_topk_sift_down_from(heap, k, 0);
        }
      }
    }
    // Sort the k entries by (value desc, index asc): insertion sort, k is small.
    for (int32_t i = 1; i < heapSize; ++i) {
      TopKEntry cur = heap[i];
      int32_t j = i - 1;
      while (j >= 0 && (heap[j].ord < cur.ord || (heap[j].ord == cur.ord && heap[j].index > cur.index))) {
        heap[j + 1] = heap[j];
        --j;
      }
      heap[j + 1] = cur;
    }
    for (int32_t i = 0; i < heapSize; ++i) {
      valueOut[(size_t)r * k + i] = heap[i].bits;
      indexOut[(size_t)r * k + i] = heap[i].index;
    }
  }
  free(heap);
  return AEE_SUCCESS;
}

static inline bool fp16_bits_is_nan(uint16_t bits) {
  return (bits & 0x7fffu) > 0x7c00u;
}

static inline bool fp16_bits_gt(uint16_t a_bits, uint16_t b_bits) {
  const bool a_nan = fp16_bits_is_nan(a_bits);
  const bool b_nan = fp16_bits_is_nan(b_bits);
  if (a_nan) {
    return false;
  }
  if (b_nan) {
    return true;
  }
  __fp16 a_val, b_val;
  __builtin_memcpy(&a_val, &a_bits, 2);
  __builtin_memcpy(&b_val, &b_bits, 2);
  return a_val > b_val;
}

static inline void htp_ops_topk_k1_slice_fp16(const __fp16 *row, int32_t begin, int32_t end, uint16_t *outBits,
                                              int32_t *outIdx) {
  const int32_t   count   = end - begin;
  const __fp16   *src     = row + begin;
  const uint16_t *srcBits = (const uint16_t *) src;
  const int32_t   vec_end = count & -64;
  int32_t         i       = 0;

  const HVX_Vector abs_mask = Q6_Vh_vsplat_R(0x7fff);
  const HVX_Vector inf_bits = Q6_Vh_vsplat_R(0x7c00);
  const HVX_Vector neg_inf  = Q6_Vh_vsplat_R((int16_t) 0xfc00);
  HVX_Vector       best_v   = neg_inf;
  if (vec_end >= 256) {
    l2fetch(src, 128, 128, (uint32_t) (vec_end / 64), 0);
  }
  for (; i < vec_end; i += 64) {
    const HVX_Vector     v      = vmemu((const HVX_Vector *) (src + i));
    const HVX_VectorPred is_nan = Q6_Q_vcmp_gt_VhVh(Q6_V_vand_VV(v, abs_mask), inf_bits);
    const HVX_Vector     clean  = Q6_V_vmux_QVV(is_nan, neg_inf, v);
    best_v                      = Q6_Vhf_vmax_VhfVhf(best_v, clean);
  }
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 64));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 32));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 16));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 8));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 4));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 2));

  // If the vectorized prefix existed and wasn't all-NaN, seed from best_v; otherwise seed with NaN
  // so the first non-NaN element in the scalar tail wins (or index 0 if the whole slice is NaN).
  uint16_t best_bits = (vec_end > 0) ? (uint16_t) Q6_R_vextract_VR(best_v, 0) : (uint16_t) 0x7e00u;
  int32_t  best_idx  = -1;
  if (vec_end > 0 && best_bits == 0xfc00u) {
    // Distinguish genuine -inf in [0, vec_end) from all-NaN replaced by -inf.
    bool found_neg_inf = false;
    for (int32_t j = 0; j < vec_end; ++j) {
      if (srcBits[j] == 0xfc00u) {
        found_neg_inf = true;
        best_idx      = begin + j;
        break;
      }
    }
    if (!found_neg_inf) {
      best_bits = 0x7e00u;
    }
  }
  for (; i < count; ++i) {
    const uint16_t vb = srcBits[i];
    if (fp16_bits_gt(vb, best_bits)) {
      best_bits = vb;
      best_idx  = begin + i;
    }
  }
  // Find the first lane in [0, vec_end) matching best_bits using HVX compare so we never do
  // a scalar scan over 16K elements when the winner is inside the vectorized prefix.
  if (best_idx < 0 && !fp16_bits_is_nan(best_bits)) {
    const bool       match_zero = (best_bits & 0x7fffu) == 0u;
    const HVX_Vector target_v   = Q6_Vh_vsplat_R(match_zero ? 0 : best_bits);
    const HVX_Vector zero_v     = Q6_V_vzero();
    const HVX_Vector one_v      = Q6_Vh_vsplat_R(1);
    for (int32_t j = 0; j < vec_end; j += 64) {
      const HVX_Vector     raw = vmemu((const HVX_Vector *) (src + j));
      const HVX_Vector     v   = match_zero ? Q6_V_vand_VV(raw, abs_mask) : raw;
      const HVX_VectorPred eq  = Q6_Q_vcmp_eq_VhVh(v, target_v);
      HVX_Vector           hit = Q6_V_vmux_QVV(eq, one_v, zero_v);
      hit                      = Q6_V_vor_VV(hit, Q6_V_vror_VR(hit, 64));
      hit                      = Q6_V_vor_VV(hit, Q6_V_vror_VR(hit, 32));
      hit                      = Q6_V_vor_VV(hit, Q6_V_vror_VR(hit, 16));
      hit                      = Q6_V_vor_VV(hit, Q6_V_vror_VR(hit, 8));
      hit                      = Q6_V_vor_VV(hit, Q6_V_vror_VR(hit, 4));
      hit                      = Q6_V_vor_VV(hit, Q6_V_vror_VR(hit, 2));
      if (Q6_R_vextract_VR(hit, 0) != 0) {
        for (int32_t k = 0; k < 64; ++k) {
          const uint16_t sb = srcBits[j + k];
          if (match_zero ? ((sb & 0x7fffu) == 0u) : (sb == best_bits)) {
            best_bits = sb;
            best_idx  = begin + j + k;
            break;
          }
        }
        break;
      }
    }
  }
  if (best_idx < 0) {
    if (fp16_bits_is_nan(best_bits)) {
      best_bits = srcBits[0];
      best_idx  = begin;
    } else {
      const bool match_zero = (best_bits & 0x7fffu) == 0u;
      for (int32_t j = 0; j < count; ++j) {
        const uint16_t sb = srcBits[j];
        if (match_zero ? ((sb & 0x7fffu) == 0u) : (sb == best_bits)) {
          best_bits = sb;
          best_idx  = begin + j;
          break;
        }
      }
    }
  }
  *outBits = best_bits;
  *outIdx  = best_idx >= 0 ? best_idx : begin;
}

typedef struct {
  worker_synctoken_t *sync;
  const __fp16       *row;
  int32_t             begin;
  int32_t             end;
  uint16_t            bestBits;
  int32_t             bestIdx;
} TopkK1SliceTask;

static void topkK1SliceWorker(void *data, int workerIndex) {
  (void) workerIndex;
  TopkK1SliceTask *t = (TopkK1SliceTask *) data;
  htp_ops_topk_k1_slice_fp16(t->row, t->begin, t->end, &t->bestBits, &t->bestIdx);
  if (t->sync != nullptr) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

AEEResult htp_ops_topkv2_k1_fp16(uint8_t* values, uint8_t* indices, uint8_t* input, int32_t rowSize, int32_t rows) {
  if (indices == nullptr || input == nullptr || rowSize <= 0 || rows <= 0) {
    return -1;
  }
  const __fp16* src = (const __fp16*)input;
  uint16_t     *valueOut = (uint16_t *) values;
  int32_t* indexOut = (int32_t*)indices;

  int nw = (int) g_max_num_workers;
  if (nw > 8) {
    nw = 8;
  }
  if (rows == 1 && rowSize >= 2048 && nw >= 2) {
    TopkK1SliceTask    tasks[8];
    worker_pool_job_t  jobs[8];
    worker_synctoken_t sync;
    const int32_t      step   = ((rowSize + nw - 1) / nw + 63) & ~63;
    int                actual = 0;
    for (int w = 0; w < nw; ++w) {
      const int32_t b = w * step;
      if (b >= rowSize) {
        break;
      }
      int32_t e = b + step;
      if (e > rowSize) {
        e = rowSize;
      }
      tasks[actual]     = { &sync, src, b, e, 0, b };
      jobs[actual].fptr = topkK1SliceWorker;
      jobs[actual].dptr = &tasks[actual];
      ++actual;
    }
    worker_pool_synctoken_init(&sync, (unsigned) actual);
    if (worker_pool_enqueue_batch(NULL, jobs, (unsigned) actual) != 0) {
      for (int w = 0; w < actual; ++w) {
        topkK1SliceWorker(&tasks[w], 0);
      }
    }
    worker_pool_synctoken_wait(&sync);
    uint16_t bestBits = tasks[0].bestBits;
    int32_t  bestIdx  = tasks[0].bestIdx;
    for (int w = 1; w < actual; ++w) {
      if (fp16_bits_gt(tasks[w].bestBits, bestBits)) {
        bestBits = tasks[w].bestBits;
        bestIdx  = tasks[w].bestIdx;
      }
    }
    if (valueOut != nullptr) {
      valueOut[0] = bestBits;
    }
    indexOut[0] = bestIdx;
    return 0;
  }

  for (int r = 0; r < rows; ++r) {
    const __fp16* row = src + (size_t)r * rowSize;
    uint16_t      bestBits  = 0;
    int32_t bestIndex = 0;
    htp_ops_topk_k1_slice_fp16(row, 0, rowSize, &bestBits, &bestIndex);
    if (valueOut != nullptr) {
      valueOut[r] = bestBits;
    }
    indexOut[r] = bestIndex;
  }
  return 0;
}

} // extern "C"
