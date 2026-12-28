#ifndef MNN_DSP_HVX_IEEE_COMPAT_H
#define MNN_DSP_HVX_IEEE_COMPAT_H

// Compatibility shim for HVX architectures below v79 (e.g. v75 / Snapdragon 8 Gen 3),
// which implement HVX QFloat (qf16/qf32) in hardware but lack native HVX IEEE-754 FP
// arithmetic/conversion instructions (-mhvx-ieee-fp). Lowering those 11 intrinsics to
// native QFloat sequences keeps all DSP kernels functional on v75 while leaving v79+
// completely untouched.

#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)

#  include <hexagon_protos.h>
#  include <hexagon_types.h>

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_vsf_vmpy(HVX_Vector a, HVX_Vector b) {
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_vsf_vadd(HVX_Vector a, HVX_Vector b) {
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_vsf_vsub(HVX_Vector a, HVX_Vector b) {
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_vhf_vmpy(HVX_Vector a, HVX_Vector b) {
  return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b));
}

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_vhf_vadd(HVX_Vector a, HVX_Vector b) {
  return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, b));
}

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_vhf_vsub(HVX_Vector a, HVX_Vector b) {
  return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a, b));
}

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_vhf_vmpyacc(HVX_Vector acc, HVX_Vector a,
                                                                                    HVX_Vector b) {
  return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(a, b), acc));
}

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_patch_fp16_special_to_sf(HVX_Vector w_sext,
                                                                                                 HVX_Vector finite_sf) {
  const HVX_Vector     abs_h      = Q6_V_vand_VV(w_sext, Q6_V_vsplat_R(0x7fff));
  const HVX_VectorPred is_special = Q6_Q_vcmp_gt_VwVw(abs_h, Q6_V_vsplat_R(0x7bff));
  const HVX_Vector     sign32     = Q6_V_vand_VV(w_sext, Q6_V_vsplat_R((int) 0x80000000u));
  const HVX_Vector     mant32     = Q6_Vw_vasl_VwR(Q6_V_vand_VV(w_sext, Q6_V_vsplat_R(0x03ff)), 13);
  const HVX_Vector     special_sf = Q6_V_vor_VV(Q6_V_vor_VV(sign32, Q6_V_vsplat_R(0x7f800000)), mant32);
  return Q6_V_vmux_QVV(is_special, special_sf, finite_sf);
}

static inline __attribute__((unused, always_inline)) HVX_VectorPair mnn_hvx_wsf_vcvt_vhf(HVX_Vector a) {
  // Q6_Wqf32_vmpy_VhfVhf(a, 1.0_hf) widens even halfword lanes to lo and odd lanes to hi
  // for all finite FP16 values (including 0 and subnormals). Since HVX QFloat has no Inf/NaN
  // representation, patch exponent-31 lanes directly to IEEE-754 FP32 Inf/NaN bit patterns.
  const HVX_VectorPair vp     = Q6_Wqf32_vmpy_VhfVhf(a, Q6_Vh_vsplat_R(0x3c00));
  const HVX_VectorPair w_sext = Q6_Ww_vmpy_VhVh(a, Q6_Vh_vsplat_R(1));
  const HVX_Vector     lo     = mnn_hvx_patch_fp16_special_to_sf(Q6_V_lo_W(w_sext), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp)));
  const HVX_Vector     hi     = mnn_hvx_patch_fp16_special_to_sf(Q6_V_hi_W(w_sext), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp)));
  return Q6_W_vcombine_VV(hi, lo);
}

static inline __attribute__((unused, always_inline)) HVX_Vector mnn_hvx_vhf_vcvt_vsfvsf(HVX_Vector vu, HVX_Vector vv) {
  // Q6_Vhf_vcvt_VsfVsf(vu, vv) places vu in even halfword lanes and vv in odd lanes.
  // Q6_Vhf_equals_Wqf32(Vuu) places Vuu.lo in even lanes and Vuu.hi in odd lanes.
  const HVX_Vector zero = Q6_V_vzero();
  return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(vv, zero), Q6_Vqf32_vadd_VsfVsf(vu, zero)));
}

#  undef Q6_Vsf_vmpy_VsfVsf
#  define Q6_Vsf_vmpy_VsfVsf(Vu, Vv) mnn_hvx_vsf_vmpy((Vu), (Vv))

#  undef Q6_Vsf_vadd_VsfVsf
#  define Q6_Vsf_vadd_VsfVsf(Vu, Vv) mnn_hvx_vsf_vadd((Vu), (Vv))

#  undef Q6_Vsf_vsub_VsfVsf
#  define Q6_Vsf_vsub_VsfVsf(Vu, Vv) mnn_hvx_vsf_vsub((Vu), (Vv))

#  undef Q6_Vhf_vmpy_VhfVhf
#  define Q6_Vhf_vmpy_VhfVhf(Vu, Vv) mnn_hvx_vhf_vmpy((Vu), (Vv))

#  undef Q6_Vhf_vadd_VhfVhf
#  define Q6_Vhf_vadd_VhfVhf(Vu, Vv) mnn_hvx_vhf_vadd((Vu), (Vv))

#  undef Q6_Vhf_vsub_VhfVhf
#  define Q6_Vhf_vsub_VhfVhf(Vu, Vv) mnn_hvx_vhf_vsub((Vu), (Vv))

#  undef Q6_Vhf_vmpyacc_VhfVhfVhf
#  define Q6_Vhf_vmpyacc_VhfVhfVhf(Vx, Vu, Vv) mnn_hvx_vhf_vmpyacc((Vx), (Vu), (Vv))

#  undef Q6_Vhf_vfmax_VhfVhf
#  define Q6_Vhf_vfmax_VhfVhf(Vu, Vv) Q6_Vhf_vmax_VhfVhf((Vu), (Vv))

#  undef Q6_Vhf_vfmin_VhfVhf
#  define Q6_Vhf_vfmin_VhfVhf(Vu, Vv) Q6_Vhf_vmin_VhfVhf((Vu), (Vv))

#  undef Q6_Vhf_vcvt_Vh
#  define Q6_Vhf_vcvt_Vh(Vu) Q6_Vhf_equals_Vh((Vu))

#  undef Q6_Wsf_vcvt_Vhf
#  define Q6_Wsf_vcvt_Vhf(Vu) mnn_hvx_wsf_vcvt_vhf((Vu))

#  undef Q6_Vhf_vcvt_VsfVsf
#  define Q6_Vhf_vcvt_VsfVsf(Vu, Vv) mnn_hvx_vhf_vcvt_vsfvsf((Vu), (Vv))

#endif  // defined(__HVX_ARCH__) && (__HVX_ARCH__ < 79)

#endif  // MNN_DSP_HVX_IEEE_COMPAT_H
