// Decode GEMV (M=1) for block-quant int4 weights using HVX integer vrmpy.
//
// Rationale (see hexagon_gemm_opt_strategy.md): for M=1 decode the HMX 64-row
// tile is 98% wasted and the fp16 dequant is pure overhead. This kernel keeps
// the whole matmul in the integer domain: activation is dynamically quantized
// to symmetric int8 (per-token), weights are symmetric int4 ([-8,7]), and the
// dot product is done with Q6_Vw_vrmpyacc_VwVbVb (int8xint8 -> int32). The
// combined activation*weight scale is applied once per block in fp32. No HMX,
// no fp16 dequant.
//
// ---------------------------------------------------------------------------
// WEIGHT LAYOUT CONTRACT (produced host-side by reorderInt4WeightForVrmpyGemv)
// ---------------------------------------------------------------------------
// Dimensions: K (=ic), N (=oc). kp=K/32, np=N/32, icP=kp, ocP=np.
// Weight blob `b_wt` = icP*ocP int4 tiles of 512 bytes, tile (ocTile y, kTile x)
// at byte offset (y*icP + x)*512.
// Inside a 512B tile: 8 groups g in [0,8), each 64 bytes, group g covers the 4
// k-values k = x*32 + 4g + {0,1,2,3} for all 32 output channels of the tile.
// Byte at (g*64 + ocIn*2 + p), p in {0,1}, holds (value+8, i.e. [0,15]):
//   low  nibble = quant(oc, k = x*32 + 4g + 2p)
//   high nibble = quant(oc, k = x*32 + 4g + 2p + 1)
// On the DSP a 128B load (= 2 groups) is nibble-expanded + byte-interleaved so
// that Q6_W_vshuff gives, per group, an int8 vector [oc:[w4g,w4g+1,w4g+2,w4g+3]]
// which is exactly what vrmpy consumes (4 k-values contiguous per 32-bit lane).
//
// SCALE LAYOUT CONTRACT:
// `b_scale` = fp32, per oc-tile contiguous, entry stride E = 32 symmetric / 64 asymmetric:
//   sw(y, blk, ocIn)    at b_scale[(y*nblk + blk)*E + ocIn]
//   qbias(y, blk, ocIn) at b_scale[(y*nblk + blk)*E + 32 + ocIn]   (asymmetric only)
// nblk = scale_block_num = K/blocksize. Keeping qbias in the same entry means the one scale DMA per
// chunk still covers it. Asymmetric dequant is w = q*scale + qbias, so the dot product gains the
// term sum_b qbias[oc][b] * (sum of block b's activations) -- see build_block_act_splats.
//
// OUTPUT: fp16, linear by output channel (for M=1 the NC4HW4 pack-64 layout
// degenerates to linear), c[oc].
//
// Execution: one ordered DMA chain (scales, then weight chunks) streams into VTCM while the issuing
// thread quantizes the activation; workers take oc-tiles round-robin and start on a chunk as soon as
// its descriptor is done. The same kernel serves FusedLinear decode (several members per launch).

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "dsp/dma_utils.h"
#include "dsp/hvx_convert.h"
#include "dsp/hvx_utils.h"
#include "dsp/ops.h"
#include "dsp/pwl.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"

// -------- helpers ----------------------------------------------------------

// fp16 -> signed int16, round-to-nearest. On v81+ the native Q6_Vh_vcvt_Vhf maps
// to a single instruction; on v79 and earlier the compiler lowers it to a runtime
// helper (__qf_convert_hf_to_h_rne) that is not present in the DSP skel, so use
// Q6_Vh_equals_Vhf there (available on all HVX arches; same fp16->int16 convert).
static inline HVX_Vector vhf_to_h_round(HVX_Vector s) {
#if defined(HTP_OPS_SKEL_ARCH) && (HTP_OPS_SKEL_ARCH >= 0x81)
  return Q6_Vh_vcvt_Vhf(s);
#else
  return Q6_Vh_equals_Vhf(s);
#endif
}

// Nibble-expand 128 packed int4 bytes into two signed-int8 vrmpy weight vectors
// (one per 4-k group). Byte i (=oc*2+p): low nibble -> out[2i], high -> out[2i+1],
// each minus the symmetric 8 offset. Verified on-device against a scalar ref.
static inline HVX_VectorPair unpack_vrmpy_weight_128(HVX_Vector v_int4) {
  const HVX_Vector v_mask_lo = Q6_Vb_vsplat_R(0x0f);
  const HVX_Vector v_eight   = Q6_Vb_vsplat_R(0x08);
  HVX_Vector       v_lo      = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_int4, v_mask_lo), v_eight);
  HVX_Vector       v_hi      = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(v_int4, 4), v_eight);
  return Q6_W_vshuff_VVR(v_hi, v_lo, -1);  // wv.lo = group 2l, wv.hi = group 2l+1
}

// int32 -> fp32 via the magic-number trick (no direct HVX cvt intrinsic).
// Valid for |x| < 2^22. The accumulator covers one scale block: weights are [-8, 7] after the symmetric
// offset and the activation is symmetric int8, so the bound is blocksize * 127 * 8, which needs
// blocksize <= 4128. hqq's 64 / 128 are far below that, but the margin is thinner than it looks --
// blocksize 4096 would already reach 4161536 of the 4194304 budget.
static inline HVX_Vector sf_from_w(HVX_Vector v_w) {
  const HVX_Vector v_magic_bits = Q6_V_vsplat_R(0x4B400000);           // 1.5 * 2^23 = 12582912.0
  const HVX_Vector v_neg_magic  = Q6_V_vsplat_R(0xCB400000);           // -12582912.0 (as fp32)
  HVX_Vector       vbits        = Q6_Vw_vadd_VwVw(v_w, v_magic_bits);  // reinterpret as fp32 = 12582912 + x
  return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vbits, v_neg_magic));
}

// Convert 32 fp32 lanes (oc order) -> 32 fp16 in the low 32 lanes (oc order).
// hvx_my_wsf_to_vhf(v,v) interleaves to [v0,v0,v1,v1,...]; vdeal deinterleaves
// so the low 32 lanes become [v0,v1,...,v31] in oc order (verified on-device).
static inline HVX_Vector sf32_to_hf_low(HVX_Vector v_sf) {
  return Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(v_sf, v_sf));
}

// Convert two 32-lane fp32 vectors -> one packed 64-lane fp16 vector [v0[0..31] | v1[0..31]].
// Bit-exact with combining sf32_to_hf_low(v0) and sf32_to_hf_low(v1), at half the convert cost.
static inline HVX_Vector sf32_to_hf_pair(HVX_Vector v0_sf, HVX_Vector v1_sf) {
  return Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(v1_sf, v0_sf));
}

typedef struct {
  int8_t *qa;  // K int8 (per-token symmetric quantized activation)
  float   sa;  // per-token scale = absmax/127
} act_quant_t;

// Broadcast every 4-byte group of qa across a whole vector: a_splat[g] = splat(qa[4g..4g+3]).
// Done with the vdelta permute network instead of a scalar load + vsplat per group: qa was just
// written by HVX into VTCM, and reading it back with 224+ scalar loads stalled ~36 ns per group,
// which was 8 of the 15 us a small (N=128) decode GEMV cost.
// vdelta applies, per stage, out[k] = (ctrl[k] & off) ? in[k ^ off] : in[k]; because the source of
// every lane differs from k only in the bits set in ctrl[k], ctrl[k] = (k & 0x7c) ^ 4j routes byte
// 4j + (k & 3) to lane k for every stage order, i.e. replicates word j. qa is padded to 128 bytes
// by vtcm_seq_alloc, so the last (possibly half-used) chunk is safe to load whole.
// kLaneGroupBase[k] = k & 0x7c: vdelta control base for replicating one 32-bit lane.
_Alignas(128) static const uint8_t kLaneGroupBase[128] = {
#define MNN_LG4(x) (x), (x), (x), (x)
#define MNN_LG32(x)                                                                                          \
  MNN_LG4((x)), MNN_LG4((x) + 4), MNN_LG4((x) + 8), MNN_LG4((x) + 12), MNN_LG4((x) + 16), MNN_LG4((x) + 20), \
    MNN_LG4((x) + 24), MNN_LG4((x) + 28)
  MNN_LG32(0), MNN_LG32(32), MNN_LG32(64), MNN_LG32(96)
#undef MNN_LG32
#undef MNN_LG4
};

static void build_act_splats(const int8_t *qa, int n_groups, HVX_Vector *a_splat) {
  const HVX_Vector v_base = vmem(kLaneGroupBase);
  for (int g0 = 0; g0 < n_groups; g0 += 32) {
    const HVX_Vector v_qa = vmem(qa + g0 * 4);
    const int        n    = n_groups - g0 < 32 ? n_groups - g0 : 32;
    for (int j = 0; j < n; ++j) {
      const HVX_Vector v_ctrl = Q6_V_vxor_VV(v_base, Q6_Vb_vsplat_R(4 * j));
      a_splat[g0 + j]         = Q6_V_vdelta_VV(v_qa, v_ctrl);
    }
  }
}

static inline int gemv_i8_ptr_ranges_overlap(const void *p0, size_t n0, const void *p1, size_t n1) {
  if (p0 == NULL || p1 == NULL || n0 == 0 || n1 == 0) {
    return 0;
  }
  const uintptr_t a0 = (uintptr_t) p0;
  const uintptr_t b0 = (uintptr_t) p1;
  const uintptr_t a1 = (a0 <= UINTPTR_MAX - n0) ? (a0 + n0) : UINTPTR_MAX;
  const uintptr_t b1 = (b0 <= UINTPTR_MAX - n1) ? (b0 + n1) : UINTPTR_MAX;
  return a0 < b1 && b0 < a1;
}

// Per-token symmetric int8 quantization of the single activation row (K fp16).
static void quantize_activation_row(const __fp16 *a, int K, int8_t *qa_out, float *sa_out) {
  const int        nv        = K / 64;  // K is a multiple of 64 (blocksize) for supported cases
  const HVX_Vector v_absmask = Q6_Vh_vsplat_R(0x7fff);
  HVX_Vector       v_max     = Q6_V_vzero();
  for (int i = 0; i < nv; ++i) {
    HVX_Vector v = vmemu(a + i * 64);
    v_max        = Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vand_VV(v, v_absmask));
  }
  // Horizontal max: a vror tree leaves the max in every lane; vextract avoids HVX-to-scalar stack stall.
  for (int r = 64; r >= 2; r >>= 1) {
    v_max = Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vror_VR(v_max, r));
  }
  const uint16_t max_bits = (uint16_t) Q6_R_vextract_VR(v_max, 0);
  __fp16 max_hf;
  memcpy(&max_hf, &max_bits, sizeof(max_hf));
  float absmax = (float) max_hf;
  if (absmax <= 0.0f) {
    absmax = 1.0f;
  } else if (absmax < 0.0025f) {
    // Keep 127.0f / absmax safely within finite FP16 range (<= 50800 < 65504).
    absmax = 0.0025f;
  }
  const float sa  = absmax / 127.0f;
  const float inv = 127.0f / absmax;
  *sa_out         = sa;

  const __fp16 inv_hf        = (__fp16) inv;
  const HVX_Vector v_inv     = Q6_Vh_vsplat_R(fp16_to_bits(&inv_hf));
  const HVX_Vector v_clamp_n = Q6_Vb_vsplat_R((int8_t) -127);
  int              k         = 0;
  for (; k + 128 <= K; k += 128) {
    HVX_Vector v0    = vmemu(a + k);
    HVX_Vector v1    = vmemu(a + k + 64);
    HVX_Vector s0    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, v_inv));
    HVX_Vector s1    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v1, v_inv));
    HVX_Vector i0    = vhf_to_h_round(s0);              // round-to-nearest fp16 -> int16
    HVX_Vector i1    = vhf_to_h_round(s1);
    HVX_Vector i8    = Q6_Vb_vpack_VhVh_sat(i1, i0);    // int16x2 -> int8 saturate (i0 low, i1 high)
    i8               = Q6_Vb_vmax_VbVb(i8, v_clamp_n);  // clamp -128 -> -127
    vmem(qa_out + k) = i8;
  }
  // tail: one 64-fp16 chunk (K multiple of 64)
  if (k < K) {
    HVX_Vector v0 = vmemu(a + k);
    HVX_Vector s0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, v_inv));
    HVX_Vector i0 = vhf_to_h_round(s0);
    HVX_Vector i8 = Q6_Vb_vpack_VhVh_sat(Q6_V_vzero(), i0);
    i8            = Q6_Vb_vmax_VbVb(i8, v_clamp_n);
    vstu_variable(qa_out + k, K - k, i8);
  }
}

// Per-scale-block activation sums, pre-splatted across 32 fp32 lanes so every oc-tile can just
// vmem them (mirrors how a_splat is prepared once and reused).
//
// The asymmetric correction is out[oc] += sum_b qbias[oc][b] * (sum of a[k] for k in block b).
// With a[k] == sa * qa[k] the per-token scale factors out of that term exactly as it does out of
// the main term, so both share the single final multiply by sa and only the integer sums matter
// here. M == 1, so this is one value per block, computed once and reused across every oc-tile.
//
// Three deliberate choices, all measured. The naive version -- HVX store to a stack array followed
// immediately by gpb scalar loads of it, once per 128 activations -- cost 1020 ms of the 1537 ms
// asymmetric decode regression (66% of it), because an HVX store feeding a scalar load of the same
// address stalls hard, and worse when that address is in DDR rather than VTCM:
//   1) `scratch` is VTCM, not stack.
//   2) A vror tree reduction folds each block's gpb lanes onto lane j*gpb, so exactly ONE scalar is
//      read back per block instead of gpb of them.
//   3) The splat happens here, once, so compute_oc_tile_i8() does no scalar work at all -- it used
//      to do a scalar load + splat per (oc-tile, block), and lm_head has 4748 oc-tiles.
//
// scratch needs 32 + nblk int32: one vector of staging, plus the generic path's accumulators.
static void build_block_act_splats(const int8_t *qa, int K, int nblk, int32_t *scratch, HVX_Vector *qasum_splat) {
  const int        bs     = K / nblk;  // activations per block, a multiple of 32
  const HVX_Vector v_ones = Q6_Vb_vsplat_R(0x01);
  // Fast path: a 128-activation chunk holds a whole number of blocks, so block boundaries line up
  // with the vrmpy groups and the tree reduction lands each block's sum on a known lane.
  if (bs <= 128 && (128 % bs) == 0) {
    const HVX_Vector v_base = vmem(kLaneGroupBase);
    const int gpb = bs / 4;    // 4-wide vrmpy groups per block (8..32)
    const int bpc = 128 / bs;  // blocks per chunk
    int       b   = 0;
    for (int k = 0; k < K && b < nblk; k += 128) {
      HVX_Vector g = Q6_Vw_vrmpyacc_VwVbVb(Q6_V_vzero(), vmem(qa + k), v_ones);
      // After this lane i holds sum(lane i .. i+gpb-1) (rotating), so lane j*gpb is block j's sum.
      for (int r = 4; r < 4 * gpb; r <<= 1) {
        g = Q6_Vw_vadd_VwVw(g, Q6_V_vror_VR(g, r));
      }
      // Broadcast lane j*gpb with vdelta (see build_act_splats) instead of a scalar read-back.
      for (int j = 0; j < bpc && b < nblk; ++j, ++b) {
        const HVX_Vector v_ctrl = Q6_V_vxor_VV(v_base, Q6_Vb_vsplat_R(4 * j * gpb));
        qasum_splat[b]          = sf_from_w(Q6_V_vdelta_VV(g, v_ctrl));  // exact: |sum| <= 128*127
      }
    }
    return;
  }
  // Generic path (block size does not divide a chunk): fold group sums into per-block accumulators.
  int32_t *sums = scratch + 32;
  for (int b = 0; b < nblk; ++b) {
    sums[b] = 0;
  }
  for (int k = 0; k < K; k += 128) {
    const int remain = K - k;
    const int n      = remain < 128 ? remain : 128;  // K % 64 == 0, so n is 64 or 128
    // qa lives in VTCM with a_splat allocated straight after, so the 128B read is in bounds even
    // when only 64 activations remain; the extra group sums are simply not folded in.
    vmem(scratch)    = Q6_Vw_vrmpyacc_VwVbVb(Q6_V_vzero(), vmem(qa + k), v_ones);
    for (int j = 0; j < n / 4; ++j) {
      sums[(k + 4 * j) / bs] += scratch[j];
    }
  }
  for (int b = 0; b < nblk; ++b) {
    const float f  = (float) sums[b];
    qasum_splat[b] = Q6_V_vsplat_R(*(const int32_t *) &f);
  }
}

// Compute one output-channel tile (32 oc): out_f[oc] = sum_blk sw*acc, *sa.
// Weights are int4 (vrmpy-friendly layout): k-tile kt = 512 bytes = 4 loads of
// 128 int4; each load nibble-expands into two 4-k groups. Activation is
// pre-splatted per 4-k group into `a_splat` (reused across oc-tiles). Keeping the
// weight int4 halves the DDR stream (the dominant cost); the on-DSP unpack is a
// few HVX ops that overlap the DMA.
static inline HVX_Vector compute_oc_tile_i8(const uint8_t    *wtile,        // 512*kp int4 for this oc-tile
                                            const HVX_Vector *a_splat,      // K/4 pre-splatted qa words
                                            const float      *sw,           // nblk*32*(asym?2:1) fp32
                                            const HVX_Vector *qasum_splat,  // nblk splats, NULL if symmetric
                                            int kp, int nblk, float sa, int asym) {
  const int  ktpb   = kp / nblk;                                        // k-tiles per scale block (block=64 -> 2)
  // Asymmetric entries are 32 fp32 scale followed by 32 fp32 qbias.
  const int  entry  = 32;  // 128 B per block: 32 fp32 scale, or 32 fp16 (scale, qbias) pairs when asymmetric
  HVX_Vector out_qf = Q6_V_vzero();                                     // accumulate sum_blk (sw*acc) in qf32
  for (int b = 0; b < nblk; ++b) {
    HVX_Vector acc = Q6_V_vzero();                                      // 32 int32 lanes (one per oc)
    const int  kt0 = b * ktpb;
    for (int ktl = 0; ktl < ktpb; ++ktl) {
      const int         kt  = kt0 + ktl;
      const uint8_t    *wt  = wtile + (size_t) kt * 512;  // 4 loads * 128 int4
      const HVX_Vector *asp = a_splat + kt * 8;
      for (int l = 0; l < 4; ++l) {                       // 4 loads -> 8 groups of 4 k = 32 k
        HVX_VectorPair wv = unpack_vrmpy_weight_128(vmem(wt + l * 128));
        acc               = Q6_Vw_vrmpyacc_VwVbVb(acc, Q6_V_lo_W(wv), asp[2 * l]);
        acc               = Q6_Vw_vrmpyacc_VwVbVb(acc, Q6_V_hi_W(wv), asp[2 * l + 1]);
      }
    }
    HVX_Vector acc_sf = sf_from_w(acc);                 // int32 -> fp32
    HVX_Vector sw_sf  = vmem(sw + (size_t) b * entry);  // 32 fp32 (symmetric)
    HVX_Vector qb_sf  = Q6_V_vzero();
    if (asym) {  // even halves -> fp32 scale, odd halves -> fp32 qbias, both in oc order
      const HVX_VectorPair w = Q6_Wqf32_vmpy_VhfVhf(sw_sf, Q6_Vh_vsplat_R(0x3C00));
      sw_sf                  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w));
      qb_sf                  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w));
    }
    HVX_Vector prod   = Q6_Vqf32_vmpy_VsfVsf(acc_sf, sw_sf);
    if (asym) {
      // + qbias[oc][b] * qasum[b]; the shared sa is applied once, below. Both operands are plain
      // vector loads -- no scalar work here, which matters because this runs per (oc-tile, block).
      prod             = Q6_Vqf32_vadd_Vqf32Vqf32(prod, Q6_Vqf32_vmpy_VsfVsf(qb_sf, qasum_splat[b]));
    }
    out_qf = Q6_Vqf32_vadd_Vqf32Vqf32(out_qf, prod);
  }
  HVX_Vector out_sf = Q6_Vsf_equals_Vqf32(out_qf);
  HVX_Vector v_sa   = Q6_V_vsplat_R(*(const uint32_t *) &sa);
  out_sf            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_sf, v_sa));
  return out_sf;  // 32 fp32 lanes, oc order
}

// Compute two output-channel tiles (64 oc) together, sharing the VTCM a_splat and qasum_splat loads
// across both tiles (33% fewer HVX loads in the inner vrmpy loop) and packing into one 64-fp16 vector.
static inline HVX_Vector compute_2_oc_tiles_i8_hf(const uint8_t *wtile0, const uint8_t *wtile1,
                                                  const HVX_Vector *a_splat, const float *sw0, const float *sw1,
                                                  const HVX_Vector *qasum_splat, int kp, int nblk, float sa, int asym) {
  const int        ktpb     = kp / nblk;
  const int        entry    = 32;
  const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3C00);
  // Keep block accumulators in IEEE sf32 across loop iterations via Q6_Vqf32_vadd_Vqf32Vsf:
  // with two qf32 loop phis, hexagon-clang's -enable-xqf-gen pass promoted only one phi to sf32
  // and then emitted v3.qf32 = v3.sf on the still-qf32 phi after the loop.
  HVX_Vector       out_sf0  = Q6_V_vzero();
  HVX_Vector       out_sf1  = Q6_V_vzero();
  for (int b = 0; b < nblk; ++b) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    const int  kt0  = b * ktpb;
    for (int ktl = 0; ktl < ktpb; ++ktl) {
      const int         kt  = kt0 + ktl;
      const uint8_t    *wt0 = wtile0 + (size_t) kt * 512;
      const uint8_t    *wt1 = wtile1 + (size_t) kt * 512;
      const HVX_Vector *asp = a_splat + kt * 8;
      for (int l = 0; l < 4; ++l) {
        const HVX_Vector     a0  = asp[2 * l];
        const HVX_Vector     a1  = asp[2 * l + 1];
        const HVX_VectorPair wv0 = unpack_vrmpy_weight_128(vmem(wt0 + l * 128));
        const HVX_VectorPair wv1 = unpack_vrmpy_weight_128(vmem(wt1 + l * 128));
        acc0                     = Q6_Vw_vrmpyacc_VwVbVb(acc0, Q6_V_lo_W(wv0), a0);
        acc1                     = Q6_Vw_vrmpyacc_VwVbVb(acc1, Q6_V_lo_W(wv1), a0);
        acc0                     = Q6_Vw_vrmpyacc_VwVbVb(acc0, Q6_V_hi_W(wv0), a1);
        acc1                     = Q6_Vw_vrmpyacc_VwVbVb(acc1, Q6_V_hi_W(wv1), a1);
      }
    }
    const HVX_Vector acc_sf0 = sf_from_w(acc0);
    const HVX_Vector acc_sf1 = sf_from_w(acc1);
    HVX_Vector       sw_sf0  = vmem(sw0 + (size_t) b * entry);
    HVX_Vector       sw_sf1  = vmem(sw1 + (size_t) b * entry);
    HVX_Vector       qb_sf0  = Q6_V_vzero();
    HVX_Vector       qb_sf1  = Q6_V_vzero();
    if (asym) {
      const HVX_VectorPair w0 = Q6_Wqf32_vmpy_VhfVhf(sw_sf0, v_one_hf);
      const HVX_VectorPair w1 = Q6_Wqf32_vmpy_VhfVhf(sw_sf1, v_one_hf);
      sw_sf0                  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w0));
      qb_sf0                  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w0));
      sw_sf1                  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w1));
      qb_sf1                  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w1));
    }
    HVX_Vector prod0 = Q6_Vqf32_vmpy_VsfVsf(acc_sf0, sw_sf0);
    HVX_Vector prod1 = Q6_Vqf32_vmpy_VsfVsf(acc_sf1, sw_sf1);
    if (asym) {
      const HVX_Vector qas = qasum_splat[b];
      prod0                = Q6_Vqf32_vadd_Vqf32Vqf32(prod0, Q6_Vqf32_vmpy_VsfVsf(qb_sf0, qas));
      prod1                = Q6_Vqf32_vadd_Vqf32Vqf32(prod1, Q6_Vqf32_vmpy_VsfVsf(qb_sf1, qas));
    }
    out_sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(prod0, out_sf0));
    out_sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(prod1, out_sf1));
  }
  const HVX_Vector v_sa    = Q6_V_vsplat_R(*(const uint32_t *) &sa);
  const HVX_Vector res_sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_sf0, v_sa));
  const HVX_Vector res_sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out_sf1, v_sa));
  return sf32_to_hf_pair(res_sf0, res_sf1);  // 64 fp16: [tile0[0..31] | tile1[0..31]]
}

// Output routing over "members" laid out back to back in VTCM by global oc-tile.
//  plain GEMV: one member, one output, unit = tile.
//  split   (FusedLinear QKV):    member p's tiles go to outputs[p]; unit = tile. One launch
//                                instead of one per projection.
//  gate_up (FusedLinear gate/up): members gate, up; unit u = tiles u and tile_begin[1] + u, stored as
//                                up * silu(gate) -- the same fp16 values and the same
//                                htp_ops_binary_mul_silu arithmetic as the separate MUL_SILU op.
// A unit is usable once its DMA descriptor (desc_first[p] + desc_stride[p] * (local tile / chunk))
// is done; for gate_up that is the up chunk, which the ordered chain places after its gate chunk.
typedef struct {
  int                  nmem;
  int                  gate_up;
  int                  pair_tiles;  // non-gate_up: per-member 2-tile pairs (+ optional odd tail tile)
  int                  tile_begin[GEMV_I8_MAX_SEGMENTS + 1];  // tile_begin[nmem] == total tiles
  int                  unit_begin[GEMV_I8_MAX_SEGMENTS + 1];  // unit_begin[nmem] == total pair/tail units
  uint8_t             *out[GEMV_I8_MAX_SEGMENTS];
  const uint8_t       *bias[GEMV_I8_MAX_SEGMENTS];            // fp16 per member, NULL = none
  // DMA gating (wdesc NULL: the caller waited for the data already).
  const dma_desc_1d_t *wdesc;
  const dma_desc_1d_t *wdesc2;
  int                  dual_dma;
  int                  dual_mid;
  int                  dual_split_m;
  int                  desc_first[GEMV_I8_MAX_SEGMENTS];
  int                  desc_stride[GEMV_I8_MAX_SEGMENTS];
  int                  chunk_tiles;
  volatile int         act_ready;
  float                sa;
} gemv_i8_layout_t;

typedef struct {
  const gemv_i8_layout_t *lay;
  const uint8_t          *vtcm_weight;  // int4 vrmpy layout; global tile `tile_base` at offset 0
  const HVX_Vector       *a_splat;      // K/4 pre-splatted qa words
  const float            *vtcm_sw;      // scales of tile `tile_base` at offset 0, nblk*(asym?64:32) per tile
  const HVX_Vector       *qasum_splat;  // nblk pre-splatted block activation sums, NULL when symmetric
  int                     kp, nblk;
  float                   sa;
  int                     asym;
  int                     tile_base;
  int                     u_start, u_end, u_step;  // output units handled by this worker
  worker_synctoken_t     *sync;
} gemv_i8_task_t;

static inline void wait_dma_desc_done(const dma_desc_1d_t *desc) {
  const volatile uint32_t *ctrl_word = (volatile const uint32_t *) &desc->dstate_order_bypass_type_length;
  while (((*ctrl_word >> 31) & 0x1) == 0) {
    asm volatile("pause(#8)" ::: "memory");
  }
}

// Global tile -> fp16 (+bias of member p, local tile l) in the low 32 lanes.
static inline HVX_Vector gemv_i8_tile_hf(const gemv_i8_task_t *s, float sa, int tile, int p, int l) {
  const int      local = tile - s->tile_base;
  const uint8_t *wtile = s->vtcm_weight + (size_t) local * 512 * s->kp;
  const float   *sw    = s->vtcm_sw + (size_t) local * s->nblk * 32;
  HVX_Vector     out_hf =
    sf32_to_hf_low(compute_oc_tile_i8(wtile, s->a_splat, sw, s->qasum_splat, s->kp, s->nblk, sa, s->asym));
  const uint8_t *bias = s->lay->bias[p];
  if (bias) {
    HVX_Vector v_bias = vmemu((const __fp16 *) bias + (size_t) l * 32);
    out_hf            = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(out_hf, v_bias));
  }
  return out_hf;
}

static inline void gemv_i8_wait_tile(const gemv_i8_layout_t *lay, int p, int l) {
  if (lay->wdesc != NULL) {
    wait_dma_desc_done(&lay->wdesc[lay->desc_first[p] + lay->desc_stride[p] * (l / lay->chunk_tiles)]);
  }
}

// Each worker stores disjoint 64B or 128B output regions (cache-coherent CPU stores).
static void gemv_i8_worker_loop(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_task_t   *s         = (const gemv_i8_task_t *) data;
  const gemv_i8_layout_t *lay       = s->lay;
  const size_t            wt_stride = (size_t) 512 * s->kp;
  const size_t            sw_stride = (size_t) s->nblk * 32;
#if HTP_OPS_PWL_LEARNED8
  const HVX_Vector lut_idx   = lay->gate_up ? *(const HVX_Vector *) htp_ops_silu_learned_index_lut : Q6_V_vzero();
  const HVX_Vector lut_slope = lay->gate_up ? *(const HVX_Vector *) htp_ops_silu_learned_slope : Q6_V_vzero();
  const HVX_Vector lut_bias  = lay->gate_up ? *(const HVX_Vector *) htp_ops_silu_learned_bias : Q6_V_vzero();
#else
  const HVX_Vector lut_idx = Q6_V_vzero(), lut_slope = Q6_V_vzero(), lut_bias = Q6_V_vzero();
#endif
  while (__atomic_load_n(&lay->act_ready, __ATOMIC_ACQUIRE) == 0) {
    asm volatile("pause(#8)" ::: "memory");
  }
  const float sa = lay->sa;
  if (lay->gate_up && lay->pair_tiles) {
    const int up_base = lay->tile_begin[1];
    for (int p = s->u_start; p < s->u_end; p += s->u_step) {
      const int u0 = p * 2;
      if (lay->dual_dma) {
        const int ch = u0 / lay->chunk_tiles;
        wait_dma_desc_done(&lay->wdesc[1 + ch]);
        wait_dma_desc_done(&lay->wdesc2[1 + ch]);
      } else {
        gemv_i8_wait_tile(lay, 1, u0);  // the up chunk; the ordered chain finished the gate chunk first
      }
      const int  loc_g = u0 - s->tile_base;
      const int  loc_u = up_base + u0 - s->tile_base;
      HVX_Vector gate  = compute_2_oc_tiles_i8_hf(
        s->vtcm_weight + (size_t) loc_g * wt_stride, s->vtcm_weight + (size_t) (loc_g + 1) * wt_stride, s->a_splat,
        s->vtcm_sw + (size_t) loc_g * sw_stride, s->vtcm_sw + (size_t) (loc_g + 1) * sw_stride, s->qasum_splat, s->kp,
        s->nblk, sa, s->asym);
      HVX_Vector up = compute_2_oc_tiles_i8_hf(
        s->vtcm_weight + (size_t) loc_u * wt_stride, s->vtcm_weight + (size_t) (loc_u + 1) * wt_stride, s->a_splat,
        s->vtcm_sw + (size_t) loc_u * sw_stride, s->vtcm_sw + (size_t) (loc_u + 1) * sw_stride, s->qasum_splat, s->kp,
        s->nblk, sa, s->asym);
      if (lay->bias[0]) {
        const HVX_Vector bg = vmemu((const __fp16 *) lay->bias[0] + (size_t) u0 * 32);
        gate                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(gate, bg));
      }
      if (lay->bias[1]) {
        const HVX_Vector bu = vmemu((const __fp16 *) lay->bias[1] + (size_t) u0 * 32);
        up                  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(up, bu));
      }
      // MUL_SILU convention: out = in0 * silu(in1), in0 = up, in1 = gate.
      const HVX_Vector v = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(up, htp_ops_silu_pwl_fp16_vec_preloaded(gate, lut_idx, lut_slope, lut_bias)));
      vmemu(lay->out[0] + (size_t) u0 * 32 * sizeof(__fp16)) = v;
    }
  } else if (lay->gate_up) {
    const int up_base = lay->tile_begin[1];
    for (int u = s->u_start; u < s->u_end; u += s->u_step) {
      if (lay->dual_dma) {
        const int ch = u / lay->chunk_tiles;
        wait_dma_desc_done(&lay->wdesc[1 + ch]);
        wait_dma_desc_done(&lay->wdesc2[1 + ch]);
      } else {
        gemv_i8_wait_tile(lay, 1, u);  // the up chunk; the ordered chain finished the gate chunk first
      }
      const int        loc_g = u - s->tile_base;
      const int        loc_u = up_base + u - s->tile_base;
      const HVX_Vector gu    = compute_2_oc_tiles_i8_hf(
        s->vtcm_weight + (size_t) loc_g * wt_stride, s->vtcm_weight + (size_t) loc_u * wt_stride, s->a_splat,
        s->vtcm_sw + (size_t) loc_g * sw_stride, s->vtcm_sw + (size_t) loc_u * sw_stride, s->qasum_splat, s->kp,
        s->nblk, sa, s->asym);
      HVX_Vector gate = gu;
      HVX_Vector up   = Q6_V_vror_VR(gu, 64);
      if (lay->bias[0]) {
        const HVX_Vector bg = vmemu((const __fp16 *) lay->bias[0] + (size_t) u * 32);
        gate                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(gate, bg));
      }
      if (lay->bias[1]) {
        const HVX_Vector bu = vmemu((const __fp16 *) lay->bias[1] + (size_t) u * 32);
        up                  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(up, bu));
      }
      // MUL_SILU convention: out = in0 * silu(in1), in0 = up, in1 = gate.
      const HVX_Vector v = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(up, htp_ops_silu_pwl_fp16_vec_preloaded(gate, lut_idx, lut_slope, lut_bias)));
      vstu_variable(lay->out[0] + (size_t) u * 32 * sizeof(__fp16), 32 * sizeof(__fp16), v);
    }
  } else if (lay->wdesc == NULL && lay->nmem == 1 && s->u_step == 1) {
    // Chunked path (e.g. lm_head): contiguous tile range [u_start, u_end); pair adjacent oc-tiles
    // to share a_splat/qasum loads and write full 128B vectors directly with vmemu.
    const uint8_t *bias = lay->bias[0];
    int            u    = s->u_start;
    for (; u + 1 < s->u_end; u += 2) {
      const int  loc = u - s->tile_base;
      HVX_Vector v   = compute_2_oc_tiles_i8_hf(
        s->vtcm_weight + (size_t) loc * wt_stride, s->vtcm_weight + (size_t) (loc + 1) * wt_stride, s->a_splat,
        s->vtcm_sw + (size_t) loc * sw_stride, s->vtcm_sw + (size_t) (loc + 1) * sw_stride, s->qasum_splat, s->kp,
        s->nblk, sa, s->asym);
      if (bias) {
        const HVX_Vector vb = vmemu((const __fp16 *) bias + (size_t) u * 32);
        v                   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, vb));
      }
      vmemu(lay->out[0] + (size_t) u * 32 * sizeof(__fp16)) = v;
    }
    if (u < s->u_end) {
      const HVX_Vector v = gemv_i8_tile_hf(s, sa, u, 0, u);
      vstu_variable(lay->out[0] + (size_t) u * 32 * sizeof(__fp16), 32 * sizeof(__fp16), v);
    }
  } else if (lay->pair_tiles) {
    const int n0Units  = (lay->dual_split_m > 0) ? lay->unit_begin[lay->dual_split_m] : (lay->dual_mid / 2);
    const int totalU   = lay->unit_begin[lay->nmem];
    const int n1Units  = totalU - n0Units;
    const int minUnits = n0Units < n1Units ? n0Units : n1Units;
    for (int u = s->u_start; u < s->u_end; u += s->u_step) {
      int unit;
      if (lay->dual_dma) {
        if (u < 2 * minUnits) {
          unit = (u & 1) ? (n0Units + (u >> 1)) : (u >> 1);
        } else if (n0Units > n1Units) {
          unit = u - n1Units;
        } else {
          unit = u;
        }
      } else {
        unit = u;
      }
      int p = 0;
      while (unit >= lay->unit_begin[p + 1]) {
        ++p;
      }
      const int l0      = (unit - lay->unit_begin[p]) * 2;
      const int gtile   = lay->tile_begin[p] + l0;
      const int is_pair = (gtile + 1 < lay->tile_begin[p + 1]);
      if (lay->dual_dma) {
        if (lay->dual_split_m > 0) {
          if (p < lay->dual_split_m) {
            wait_dma_desc_done(&lay->wdesc[lay->desc_first[p] + l0 / lay->chunk_tiles]);
          } else {
            wait_dma_desc_done(&lay->wdesc2[lay->desc_first[p] + l0 / lay->chunk_tiles]);
          }
        } else if (l0 < lay->dual_mid) {
          wait_dma_desc_done(&lay->wdesc[1 + l0 / lay->chunk_tiles]);
        } else {
          wait_dma_desc_done(&lay->wdesc2[1 + (l0 - lay->dual_mid) / lay->chunk_tiles]);
        }
      } else {
        gemv_i8_wait_tile(lay, p, l0);
      }
      if (is_pair) {
        const int  loc = gtile - s->tile_base;
        HVX_Vector v   = compute_2_oc_tiles_i8_hf(
          s->vtcm_weight + (size_t) loc * wt_stride, s->vtcm_weight + (size_t) (loc + 1) * wt_stride, s->a_splat,
          s->vtcm_sw + (size_t) loc * sw_stride, s->vtcm_sw + (size_t) (loc + 1) * sw_stride, s->qasum_splat, s->kp,
          s->nblk, sa, s->asym);
        if (lay->bias[p]) {
          const HVX_Vector vb = vmemu((const __fp16 *) lay->bias[p] + (size_t) l0 * 32);
          v                   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, vb));
        }
        vmemu(lay->out[p] + (size_t) l0 * 32 * sizeof(__fp16)) = v;
      } else {
        const HVX_Vector v = gemv_i8_tile_hf(s, sa, gtile, p, l0);
        vstu_variable(lay->out[p] + (size_t) l0 * 32 * sizeof(__fp16), 32 * sizeof(__fp16), v);
      }
    }
  } else {
    for (int u = s->u_start; u < s->u_end; u += s->u_step) {
      int p = 0;
      while (u >= lay->tile_begin[p + 1]) {
        ++p;
      }
      const int l = u - lay->tile_begin[p];
      gemv_i8_wait_tile(lay, p, l);
      const HVX_Vector v = gemv_i8_tile_hf(s, sa, u, p, l);
      vstu_variable(lay->out[p] + (size_t) l * 32 * sizeof(__fp16), 32 * sizeof(__fp16), v);
    }
  }
  worker_pool_synctoken_jobdone(s->sync);
}

static inline void gemv_i8_dmstart_chain(dma_desc_1d_t *desc, int nd) {
  const uintptr_t start = (uintptr_t) desc & ~(uintptr_t) 63;
  const uintptr_t end   = ((uintptr_t) (desc + nd) + 63) & ~(uintptr_t) 63;
  for (uintptr_t p = start; p < end; p += 64) {
    asm volatile("release(%0):at" ::"r"(p) : "memory");
  }
  dma_wait_for_idle();
  Q6_dmstart_A(desc);
}

static inline void gemv_i8_prep_1d(dma_desc_1d_t *d, const void *src, void *dst, size_t len, dma_desc_1d_t *next) {
  memset(d, 0, sizeof(*d));
  d->length     = (uint32_t) len;
  d->src        = (uint32_t) (uintptr_t) src;
  d->dst        = (uint32_t) (uintptr_t) dst;
  d->next       = (uint32_t) (uintptr_t) next;
  d->type       = DMA_DESC_TYPE_1D;
  d->src_bypass = 1;
  d->dst_bypass = 1;
  d->ordered    = 1;
  d->dstate     = DMA_DESC_DSTATE_PENDING;
}

typedef struct {
  dma_desc_1d_t      *desc;
  int                 ndesc;
  worker_synctoken_t *sync;
} gemv_i8_dma_helper_t;

static void gemv_i8_dma_helper_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_dma_helper_t *h = (const gemv_i8_dma_helper_t *) data;
  gemv_i8_dmstart_chain(h->desc, h->ndesc);
  dma_wait_for_idle();
  worker_pool_synctoken_jobdone(h->sync);
}

// ---- 2-Engine Dual-Ring for large single-member GEMV (e.g. lm_head) --------
//
// Two independent User DMA producers (Thread 0 -> Ring 0 [0, mid), Worker 0 -> Ring 1 [mid, np))
// stream contiguous chunks into two 4-slot VTCM rings while persistent HVX consumer workers
// (3 per ring on v81, 2 per ring on v79) compute tile pairs in parallel. Combines 2-channel
// Dual-DMA bandwidth (no 8-way DDR bank thrashing) with full 6-way HVX compute throughput.

#define GEMV_I8_MAX_WORKERS 16
#define GEMV_I8_RING_SLOTS  2
#define GEMV_I8_RING_SUBS   4

typedef struct {
  _Alignas(64) dma_desc_1d_t desc[GEMV_I8_RING_SLOTS][GEMV_I8_RING_SUBS + 1];
  const uint8_t      *b_wt;
  const uint8_t      *b_scale;
  uint8_t            *out;
  const uint8_t      *bias;
  const HVX_Vector   *a_splat;
  const HVX_Vector   *qasum_splat;
  volatile int       *act_ready_ptr;
  const float        *sa_ptr;
  uint8_t            *slot_w[GEMV_I8_RING_SLOTS];
  float              *slot_s[GEMV_I8_RING_SLOTS];
  int                 slot_t0[GEMV_I8_RING_SLOTS];
  int                 slot_t1[GEMV_I8_RING_SLOTS];
  int                 slot_nsubs[GEMV_I8_RING_SLOTS];
  int                 slot_sub_t0[GEMV_I8_RING_SLOTS][GEMV_I8_RING_SUBS];
  int                 slot_sub_t1[GEMV_I8_RING_SLOTS][GEMV_I8_RING_SUBS];
  volatile int        slot_ready[GEMV_I8_RING_SLOTS];
  volatile int        slot_done[GEMV_I8_RING_SLOTS];
  int                 t_begin;
  int                 t_end;
  int                 chunk_np;
  int                 nchunks;
  int                 kp;
  int                 nblk;
  int                 asym;
  int                 nw;
  size_t              wt_stride;
  size_t              sw_bytes;
  size_t              sw_stride;
  worker_synctoken_t *sync;
} gemv_i8_ring_t;

typedef struct {
  gemv_i8_ring_t *ring;
  int             wid;
} gemv_i8_ring_arg_t;

static inline void gemv_i8_ring_issue_slot(gemv_i8_ring_t *r, int ci, int s, int t0, int t1) {
  const int    cnt       = t1 - t0;
  const size_t wt_stride = r->wt_stride;
  const size_t sw_bytes  = r->sw_bytes;
  int          nsubs     = (cnt >= 16) ? GEMV_I8_RING_SUBS : 1;
  int          sub_np    = ((cnt + nsubs - 1) / nsubs + 1) & ~1;
  if (sub_np < 2) {
    sub_np = 2;
  }
  dma_desc_1d_t *d = r->desc[s];
  // Descriptor 0: scales for the entire chunk; Descriptors 1..actual_subs: weight sub-chunks.
  gemv_i8_prep_1d(&d[0], r->b_scale + (size_t) t0 * sw_bytes, r->slot_s[s], (size_t) cnt * sw_bytes, NULL);
  int actual_subs = 0;
  for (int off = 0; off < cnt; off += sub_np) {
    const int e                    = (off + sub_np < cnt) ? (off + sub_np) : cnt;
    r->slot_sub_t0[s][actual_subs] = off;
    r->slot_sub_t1[s][actual_subs] = e;
    gemv_i8_prep_1d(&d[1 + actual_subs], r->b_wt + (size_t) (t0 + off) * wt_stride,
                    r->slot_w[s] + (size_t) off * wt_stride, (size_t) (e - off) * wt_stride, NULL);
    ++actual_subs;
  }
  for (int i = 0; i < actual_subs; ++i) {
    d[i].next = (uint32_t) (uintptr_t) &d[i + 1];
  }
  r->slot_t0[s]    = t0;
  r->slot_t1[s]    = t1;
  r->slot_nsubs[s] = actual_subs;
  gemv_i8_dmstart_chain(d, 1 + actual_subs);
  // Publish immediately after dmstart: consumers poll each sub-chunk's dstate bit so compute
  // starts as soon as sub-chunk 0 arrives (zero startup bubble).
  __atomic_store_n(&r->slot_ready[s], ci + 1, __ATOMIC_RELEASE);
}

static __attribute__((noinline)) void gemv_i8_ring_produce(gemv_i8_ring_t *r, int prestarted_c0) {
  const int t_begin  = r->t_begin;
  const int t_end    = r->t_end;
  const int chunk_np = r->chunk_np;
  const int nchunks  = r->nchunks;
  const int nw       = r->nw;

  if (nchunks <= 0) {
    return;
  }

  if (!prestarted_c0) {
    const int c0_end = (t_begin + chunk_np < t_end) ? (t_begin + chunk_np) : t_end;
    gemv_i8_ring_issue_slot(r, 0, 0, t_begin, c0_end);
  }
  dma_wait_for_idle();

  for (int ci = 1; ci < nchunks; ++ci) {
    const int s    = ci & (GEMV_I8_RING_SLOTS - 1);
    const int pass = ci / GEMV_I8_RING_SLOTS;
    if (pass > 0) {
      const int need_done = pass * nw;
      while (__atomic_load_n(&r->slot_done[s], __ATOMIC_ACQUIRE) < need_done) {
        asm volatile("pause(#8)" ::: "memory");
      }
    }
    const int t0 = t_begin + ci * chunk_np;
    const int t1 = (t0 + chunk_np < t_end) ? (t0 + chunk_np) : t_end;
    gemv_i8_ring_issue_slot(r, ci, s, t0, t1);
    dma_wait_for_idle();
  }
}

static void gemv_i8_ring_producer_worker(void *data, int _worker_index) {
  (void) _worker_index;
  gemv_i8_ring_t *r = (gemv_i8_ring_t *) data;
  gemv_i8_ring_produce(r, 0);
  worker_pool_synctoken_jobdone(r->sync);
}

static void gemv_i8_ring_consumer_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_ring_arg_t *arg       = (const gemv_i8_ring_arg_t *) data;
  gemv_i8_ring_t           *r         = arg->ring;
  const int                 wid       = arg->wid;
  const int                 nw        = r->nw;
  const size_t              wt_stride = r->wt_stride;
  const size_t              sw_stride = r->sw_stride;
  const uint8_t            *bias      = r->bias;

  while (__atomic_load_n(r->act_ready_ptr, __ATOMIC_ACQUIRE) == 0) {
    asm volatile("pause(#8)" ::: "memory");
  }
  const float sa = *r->sa_ptr;

  for (int ci = 0; ci < r->nchunks; ++ci) {
    const int s   = ci & (GEMV_I8_RING_SLOTS - 1);
    const int gen = ci + 1;
    while (__atomic_load_n(&r->slot_ready[s], __ATOMIC_ACQUIRE) < gen) {
      asm volatile("pause(#8)" ::: "memory");
    }
    const int      t0    = r->slot_t0[s];
    const int      nsubs = r->slot_nsubs[s];
    const uint8_t *wb    = r->slot_w[s];
    const float   *sb    = r->slot_s[s];
    for (int sub = 0; sub < nsubs; ++sub) {
      wait_dma_desc_done(&r->desc[s][1 + sub]);
      const int sub0   = r->slot_sub_t0[s][sub];
      const int sub1   = r->slot_sub_t1[s][sub];
      const int ntiles = sub1 - sub0;
      const int npairs = ntiles / 2;
      const int p0     = wid * npairs / nw;
      const int p1     = (wid + 1) * npairs / nw;
      for (int p = p0; p < p1; ++p) {
        const int  loc = sub0 + p * 2;
        const int  u   = t0 + loc;
        HVX_Vector v   = compute_2_oc_tiles_i8_hf(
          wb + (size_t) loc * wt_stride, wb + (size_t) (loc + 1) * wt_stride, r->a_splat, sb + (size_t) loc * sw_stride,
          sb + (size_t) (loc + 1) * sw_stride, r->qasum_splat, r->kp, r->nblk, sa, r->asym);
        if (bias) {
          v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, vmemu((const __fp16 *) bias + (size_t) u * 32)));
        }
        vmemu(r->out + (size_t) u * 32 * sizeof(__fp16)) = v;
      }
      if ((ntiles & 1) && wid == nw - 1) {
        const int  loc = sub1 - 1;
        const int  u   = t0 + loc;
        HVX_Vector v =
          sf32_to_hf_low(compute_oc_tile_i8(wb + (size_t) loc * wt_stride, r->a_splat, sb + (size_t) loc * sw_stride,
                                            r->qasum_splat, r->kp, r->nblk, sa, r->asym));
        if (bias) {
          v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, vmemu((const __fp16 *) bias + (size_t) u * 32)));
        }
        vstu_variable(r->out + (size_t) u * 32 * sizeof(__fp16), 32 * sizeof(__fp16), v);
      }
    }
    __atomic_fetch_add(&r->slot_done[s], 1, __ATOMIC_RELEASE);
  }
  worker_pool_synctoken_jobdone(r->sync);
}

typedef struct {
  const uint8_t *base;
  int            k;
  int            nblk;
  int            asym;
  float          sa;
  unsigned long  cmd_seq;
} gemv_i8_act_cache_t;

static gemv_i8_act_cache_t g_gemv_act_cache;

void hmx_matmulq4block_gemv_i8_invalidate_act_cache(void) {
  g_gemv_act_cache.base = NULL;
}

typedef struct {
  const uint8_t *weight;  // vrmpy int4 tiles followed by fp32 scales (the GEMV_I8 blob)
  int            np;      // oc-tiles of this member
} gemv_i8_member_t;

static __attribute__((noinline)) int gemv_i8_run_ring(gemv_i8_layout_t *lay, const gemv_i8_member_t *mem,
                                                      const uint8_t *a, int K, int kp, int np, int nblk, int asym,
                                                      int nworkers, size_t vtcm_total, size_t fixed_bytes,
                                                      size_t weight_tile_bytes, size_t sw_bytes_per_oc, int n_groups,
                                                      size_t qasum_bytes, size_t qscratch_bytes) {
  if (lay->nmem != 1 || lay->gate_up) {
    return -1;
  }
  const size_t per_np  = weight_tile_bytes + sw_bytes_per_oc;
  int          nrings  = 1;
  int          max_cnp = (vtcm_total > fixed_bytes && per_np > 0) ?
                           (int) ((vtcm_total - fixed_bytes) / ((size_t) nrings * GEMV_I8_RING_SLOTS * per_np)) :
                           0;
  if (max_cnp < 2) {
    return -1;
  }
  int chunk_np = max_cnp > 256 ? 256 : (max_cnp & ~1);
  if (chunk_np < 2) {
    chunk_np = 2;
  }

  uint8_t    *vtcm        = (uint8_t *) vtcm_manager_get_vtcm_base();
  int8_t     *vtcm_qa     = (int8_t *) vtcm_seq_alloc(&vtcm, (size_t) K * sizeof(int8_t));
  HVX_Vector *vtcm_asplat = (HVX_Vector *) vtcm_seq_alloc(&vtcm, (size_t) n_groups * sizeof(HVX_Vector));
  HVX_Vector *vtcm_qasum  = asym ? (HVX_Vector *) vtcm_seq_alloc(&vtcm, qasum_bytes) : NULL;
  int32_t    *vtcm_qscr   = asym ? (int32_t *) vtcm_seq_alloc(&vtcm, qscratch_bytes) : NULL;

  const unsigned long cur_seq = htp_ops_command_seq();
  const int    act_cached = (g_gemv_act_cache.base == a && g_gemv_act_cache.k == K && g_gemv_act_cache.nblk == nblk &&
                             g_gemv_act_cache.asym == asym && g_gemv_act_cache.cmd_seq + 1 == cur_seq);
  volatile int act_ready  = act_cached ? 1 : 0;
  float        shared_sa  = act_cached ? g_gemv_act_cache.sa : 1.0f;

  const uint8_t *b_wt    = mem[0].weight;
  const uint8_t *b_scale = b_wt + (size_t) np * weight_tile_bytes;

  const int total_consumers = (nrings == 2) ? (nworkers - 2) : (nworkers > 1 ? nworkers - 1 : 1);
  const int nw_r0           = (nrings == 2) ? (total_consumers / 2) : total_consumers;
  const int nw_r1           = (nrings == 2) ? (total_consumers - nw_r0) : 0;
  const int mid             = (nrings == 2) ? ((np / 2) & ~1) : np;

  worker_synctoken_t sync;
  const int          total_jobs = total_consumers + (nrings == 2 ? 1 : 0);
  worker_pool_synctoken_init(&sync, (unsigned) total_jobs);

  gemv_i8_ring_t rings[2];
  memset(rings, 0, sizeof(rings));
  for (int ri = 0; ri < nrings; ++ri) {
    gemv_i8_ring_t *r = &rings[ri];
    r->b_wt           = b_wt;
    r->b_scale        = b_scale;
    r->out            = lay->out[0];
    r->bias           = lay->bias[0];
    r->a_splat        = vtcm_asplat;
    r->qasum_splat    = vtcm_qasum;
    r->act_ready_ptr  = &act_ready;
    r->sa_ptr         = &shared_sa;
    r->t_begin        = (ri == 0) ? 0 : mid;
    r->t_end          = (ri == 0) ? mid : np;
    r->chunk_np       = chunk_np;
    r->nchunks        = (r->t_end - r->t_begin + chunk_np - 1) / chunk_np;
    r->kp             = kp;
    r->nblk           = nblk;
    r->asym           = asym;
    r->nw             = (ri == 0) ? nw_r0 : nw_r1;
    r->wt_stride      = weight_tile_bytes;
    r->sw_bytes       = sw_bytes_per_oc;
    r->sw_stride      = (size_t) nblk * 32;
    r->sync           = &sync;
    for (int s = 0; s < GEMV_I8_RING_SLOTS; ++s) {
      r->slot_w[s] = (uint8_t *) vtcm_seq_alloc(&vtcm, (size_t) chunk_np * weight_tile_bytes);
      r->slot_s[s] = (float *) vtcm_seq_alloc(&vtcm, (size_t) chunk_np * sw_bytes_per_oc);
    }
  }

  // Start Ring 0 chunk 0 DMA immediately on Thread 0, then enqueue all consumers.
  const int c0_end = (chunk_np < rings[0].t_end) ? chunk_np : rings[0].t_end;
  gemv_i8_ring_issue_slot(&rings[0], 0, 0, 0, c0_end);

  gemv_i8_ring_arg_t args[GEMV_I8_MAX_WORKERS];
  worker_pool_job_t  jobs[GEMV_I8_MAX_WORKERS + 1];
  int                jidx = 0;
  int                aidx = 0;
  if (nrings == 2) {
    jobs[jidx].fptr = gemv_i8_ring_producer_worker;
    jobs[jidx].dptr = &rings[1];
    ++jidx;
  }
  for (int w = 0; w < nw_r0; ++w) {
    args[aidx].ring = &rings[0];
    args[aidx].wid  = w;
    jobs[jidx].fptr = gemv_i8_ring_consumer_worker;
    jobs[jidx].dptr = &args[aidx];
    ++aidx;
    ++jidx;
  }
  for (int w = 0; w < nw_r1; ++w) {
    args[aidx].ring = &rings[1];
    args[aidx].wid  = w;
    jobs[jidx].fptr = gemv_i8_ring_consumer_worker;
    jobs[jidx].dptr = &args[aidx];
    ++aidx;
    ++jidx;
  }
  int submitted = (total_jobs == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                      (worker_pool_enqueue_batch(NULL, jobs, (unsigned) total_jobs) == 0);

  float sa = shared_sa;
  if (!act_cached) {
    quantize_activation_row((const __fp16 *) a, K, vtcm_qa, &sa);
    build_act_splats(vtcm_qa, n_groups, vtcm_asplat);
    if (asym) {
      build_block_act_splats(vtcm_qa, K, nblk, vtcm_qscr, vtcm_qasum);
    }
    shared_sa = sa;
    __atomic_store_n(&act_ready, 1, __ATOMIC_RELEASE);
  }
  const size_t act_bytes   = (size_t) K * sizeof(__fp16);
  const size_t out_bytes   = (size_t) np * 32 * sizeof(__fp16);
  g_gemv_act_cache.base    = gemv_i8_ptr_ranges_overlap(lay->out[0], out_bytes, a, act_bytes) ? NULL : a;
  g_gemv_act_cache.k       = K;
  g_gemv_act_cache.nblk    = nblk;
  g_gemv_act_cache.asym    = asym;
  g_gemv_act_cache.sa      = sa;
  g_gemv_act_cache.cmd_seq = cur_seq;

  if (!submitted) {
    dma_wait_for_idle();
    for (int t0 = 0; t0 < np; t0 += chunk_np) {
      const int t1 = (t0 + chunk_np < np) ? (t0 + chunk_np) : np;
      if (t0 > 0) {
        gemv_i8_ring_issue_slot(&rings[0], 0, 0, t0, t1);
        dma_wait_for_idle();
      }
      const uint8_t *wb = rings[0].slot_w[0];
      const float   *sb = rings[0].slot_s[0];
      int            u  = t0;
      for (; u + 1 < t1; u += 2) {
        const int  loc = u - t0;
        HVX_Vector v =
          compute_2_oc_tiles_i8_hf(wb + (size_t) loc * weight_tile_bytes, wb + (size_t) (loc + 1) * weight_tile_bytes,
                                   vtcm_asplat, sb + (size_t) loc * rings[0].sw_stride,
                                   sb + (size_t) (loc + 1) * rings[0].sw_stride, vtcm_qasum, kp, nblk, sa, asym);
        if (lay->bias[0]) {
          v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, vmemu((const __fp16 *) lay->bias[0] + (size_t) u * 32)));
        }
        vmemu(lay->out[0] + (size_t) u * 32 * sizeof(__fp16)) = v;
      }
      if (u < t1) {
        const int  loc = u - t0;
        HVX_Vector v =
          sf32_to_hf_low(compute_oc_tile_i8(wb + (size_t) loc * weight_tile_bytes, vtcm_asplat,
                                            sb + (size_t) loc * rings[0].sw_stride, vtcm_qasum, kp, nblk, sa, asym));
        if (lay->bias[0]) {
          v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, vmemu((const __fp16 *) lay->bias[0] + (size_t) u * 32)));
        }
        vstu_variable(lay->out[0] + (size_t) u * 32 * sizeof(__fp16), 32 * sizeof(__fp16), v);
      }
    }
    for (int j = 0; j < total_jobs; ++j) {
      worker_pool_synctoken_jobdone(&sync);
    }
    worker_pool_synctoken_wait(&sync);
    return 0;
  }

  gemv_i8_ring_produce(&rings[0], 1);
  worker_pool_synctoken_wait(&sync);
  return 0;
}

// 2-buffer double-buffered chunked fallback for extreme shapes where even 4-slot ring with
// chunk_np=2 cannot fit in VTCM (e.g. 4 MiB VTCM with very large K where only 2x1 tile fits).
static __attribute__((noinline)) int gemv_i8_run_chunked_db(gemv_i8_layout_t *lay, const gemv_i8_member_t *mem,
                                                            const uint8_t *a, int K, int kp, int np, int nblk, int asym,
                                                            int nworkers, size_t vtcm_total, size_t fixed_bytes,
                                                            size_t weight_tile_bytes, size_t sw_bytes_per_oc,
                                                            int n_groups, size_t qasum_bytes, size_t qscratch_bytes) {
  const size_t per_np = weight_tile_bytes + sw_bytes_per_oc;
  if (lay->nmem != 1 || lay->gate_up || vtcm_total <= fixed_bytes || per_np == 0) {
    return -1;
  }
  int np_chunk = (int) ((vtcm_total - fixed_bytes) / (2 * per_np));
  if (np_chunk <= 0) {
    return -1;
  }
  if (np_chunk > np) {
    np_chunk = np;
  }

  g_gemv_act_cache.base = NULL;

  uint8_t    *vtcm        = (uint8_t *) vtcm_manager_get_vtcm_base();
  int8_t     *vtcm_qa     = (int8_t *) vtcm_seq_alloc(&vtcm, (size_t) K * sizeof(int8_t));
  HVX_Vector *vtcm_asplat = (HVX_Vector *) vtcm_seq_alloc(&vtcm, (size_t) n_groups * sizeof(HVX_Vector));
  HVX_Vector *vtcm_qasum  = asym ? (HVX_Vector *) vtcm_seq_alloc(&vtcm, qasum_bytes) : NULL;
  int32_t    *vtcm_qscr   = asym ? (int32_t *) vtcm_seq_alloc(&vtcm, qscratch_bytes) : NULL;
  float      *vtcm_sw[2];
  uint8_t    *vtcm_weight[2];
  for (int b = 0; b < 2; ++b) {
    vtcm_sw[b]     = (float *) vtcm_seq_alloc(&vtcm, (size_t) np_chunk * sw_bytes_per_oc);
    vtcm_weight[b] = (uint8_t *) vtcm_seq_alloc(&vtcm, (size_t) np_chunk * weight_tile_bytes);
  }

  const uint8_t             *b_wt    = mem[0].weight;
  const uint8_t             *b_scale = b_wt + (size_t) np * weight_tile_bytes;
  _Alignas(64) dma_desc_1d_t desc[2][2];

#define GEMV_I8_ISSUE_DB_CHUNK(b, oy_base, count)                                               \
  do {                                                                                          \
    gemv_i8_prep_1d(&desc[b][0], b_wt + (size_t) (oy_base) * weight_tile_bytes, vtcm_weight[b], \
                    (size_t) (count) * weight_tile_bytes, &desc[b][1]);                         \
    gemv_i8_prep_1d(&desc[b][1], b_scale + (size_t) (oy_base) * sw_bytes_per_oc, vtcm_sw[b],    \
                    (size_t) (count) * sw_bytes_per_oc, NULL);                                  \
    gemv_i8_dmstart_chain(desc[b], 2);                                                          \
  } while (0)

  GEMV_I8_ISSUE_DB_CHUNK(0, 0, np_chunk);
  float sa = 1.0f;
  quantize_activation_row((const __fp16 *) a, K, vtcm_qa, &sa);
  build_act_splats(vtcm_qa, n_groups, vtcm_asplat);
  if (asym) {
    build_block_act_splats(vtcm_qa, K, nblk, vtcm_qscr, vtcm_qasum);
  }
  dma_wait_for_idle();

  lay->wdesc      = NULL;
  lay->wdesc2     = NULL;
  lay->pair_tiles = 0;
  lay->dual_dma   = 0;
  lay->sa         = sa;
  lay->act_ready  = 1;

  const int nwmax = nworkers > 1 ? nworkers - 1 : 1;
  int       buf   = 0;
  for (int oy_base = 0; oy_base < np; oy_base += np_chunk, buf ^= 1) {
    const int oy_end   = oy_base + np_chunk < np ? oy_base + np_chunk : np;
    const int chunk_np = oy_end - oy_base;
    if (oy_end < np) {
      const int next_np = oy_end + np_chunk < np ? np_chunk : np - oy_end;
      GEMV_I8_ISSUE_DB_CHUNK(buf ^ 1, oy_end, next_np);
    }
    const int          nw  = nwmax > chunk_np ? chunk_np : nwmax;
    const int          per = (chunk_np + nw - 1) / nw;
    worker_synctoken_t sync;
    worker_pool_synctoken_init(&sync, (unsigned) nw);
    gemv_i8_task_t tasks[GEMV_I8_MAX_WORKERS];
    for (int w = 0; w < nw; ++w) {
      int s0 = oy_base + w * per;
      int s1 = s0 + per;
      if (s1 > oy_end) {
        s1 = oy_end;
      }
      tasks[w] = (gemv_i8_task_t) { lay,  vtcm_weight[buf], vtcm_asplat, vtcm_sw[buf], vtcm_qasum, kp,   nblk, sa,
                                    asym, oy_base,          s0,          s1,           1,          &sync };
      worker_pool_job_t job;
      job.fptr = gemv_i8_worker_loop;
      job.dptr = &tasks[w];
      if (worker_pool_submit(NULL, job) != 0) {
        gemv_i8_worker_loop(&tasks[w], 0);
      }
    }
    dma_wait_for_idle();
    worker_pool_synctoken_wait(&sync);
  }
#undef GEMV_I8_ISSUE_DB_CHUNK
  return 0;
}

static int gemv_i8_run(gemv_i8_layout_t *lay, const gemv_i8_member_t *mem, const uint8_t *a, int K, int scale_block_num,
                       int scale_asymmetric) {
  if (scale_block_num <= 0 || (K % 64) != 0 || lay->nmem < 1 || lay->nmem > GEMV_I8_MAX_SEGMENTS) {
    return -1;
  }
  const int kp   = K / 32;
  const int nblk = scale_block_num;
  const int asym = scale_asymmetric ? 1 : 0;
  if ((kp % nblk) != 0) {
    return -1;  // supports block sizes multiple of 32 that divide K, K%64==0
  }
  int np               = 0;
  int total_pair_units = 0;
  int has_pair_member  = 0;
  for (int p = 0; p < lay->nmem; ++p) {
    if (mem[p].weight == NULL || mem[p].np <= 0 || lay->out[p] == NULL) {
      return -1;
    }
    lay->tile_begin[p] = np;
    lay->unit_begin[p] = total_pair_units;
    np += mem[p].np;
    total_pair_units += (mem[p].np + 1) / 2;
    if (mem[p].np >= 2) {
      has_pair_member = 1;
    }
  }
  lay->tile_begin[lay->nmem] = np;
  lay->unit_begin[lay->nmem] = total_pair_units;
  if (lay->gate_up && (lay->nmem != 2 || mem[0].np != mem[1].np)) {
    return -1;
  }

  const size_t weight_tile_bytes = (size_t) 512 * kp;  // per oc-tile (int4 vrmpy layout)
  // Asymmetric carries a qbias next to every scale, so this plane doubles.
  const size_t sw_bytes_per_oc   = (size_t) nblk * 128;  // see compute_oc_tile_i8
  const int    n_groups          = K / 4;              // 4-k vrmpy groups
  // Per-block activation sums (asymmetric only), shared by every worker: nblk pre-splatted vectors
  // plus one vector of reduction staging (see build_block_act_splats).
  const size_t qasum_bytes       = asym ? (size_t) nblk * sizeof(HVX_Vector) : 0;
  const size_t qscratch_bytes    = asym ? (((size_t) (32 + nblk) * sizeof(int32_t) + 127) & ~(size_t) 127) : 0;
  int          nworkers          = (int) g_max_num_workers;
  if (nworkers < 1) {
    nworkers = 1;
  }
  if (nworkers > GEMV_I8_MAX_WORKERS) {
    nworkers = GEMV_I8_MAX_WORKERS;
  }

  const size_t vtcm_total  = vtcm_manager_get_vtcm_size();
  const size_t fixed_bytes = (size_t) K + (size_t) n_groups * sizeof(HVX_Vector) + qasum_bytes + qscratch_bytes + 4096;
  const size_t per_np      = weight_tile_bytes + sw_bytes_per_oc;
  const size_t need        = fixed_bytes + (size_t) np * per_np;

  // Streaming 4-slot ring buffer when a single-member GEMV (e.g. lm_head) exceeds VTCM,
  // with 2-buffer chunked fallback when VTCM can only hold 1 tile per buffer.
  if (need > vtcm_total) {
    int r = gemv_i8_run_ring(lay, mem, a, K, kp, np, nblk, asym, nworkers, vtcm_total, fixed_bytes, weight_tile_bytes,
                             sw_bytes_per_oc, n_groups, qasum_bytes, qscratch_bytes);
    if (r == 0) {
      return 0;
    }
    return gemv_i8_run_chunked_db(lay, mem, a, K, kp, np, nblk, asym, nworkers, vtcm_total, fixed_bytes,
                                  weight_tile_bytes, sw_bytes_per_oc, n_groups, qasum_bytes, qscratch_bytes);
  }

  uint8_t    *vtcm        = (uint8_t *) vtcm_manager_get_vtcm_base();
  int8_t     *vtcm_qa     = (int8_t *) vtcm_seq_alloc(&vtcm, (size_t) K * sizeof(int8_t));
  HVX_Vector *vtcm_asplat = (HVX_Vector *) vtcm_seq_alloc(&vtcm, (size_t) n_groups * sizeof(HVX_Vector));
  HVX_Vector *vtcm_qasum  = asym ? (HVX_Vector *) vtcm_seq_alloc(&vtcm, qasum_bytes) : NULL;
  int32_t    *vtcm_qscr   = asym ? (int32_t *) vtcm_seq_alloc(&vtcm, qscratch_bytes) : NULL;
  float      *vtcm_sw     = (float *) vtcm_seq_alloc(&vtcm, (size_t) np * sw_bytes_per_oc);
  uint8_t    *vtcm_weight = (uint8_t *) vtcm_seq_alloc(&vtcm, (size_t) np * weight_tile_bytes);

  int can_pair_tiles = 0;
  if (lay->gate_up) {
    const int min_gu_w = nworkers >= 4 ? (nworkers - 2) : (nworkers > 1 ? nworkers - 1 : 1);
    can_pair_tiles     = ((mem[0].np & 1) == 0) && (mem[0].np >= 2 * min_gu_w);
  } else if (has_pair_member && total_pair_units >= (nworkers > 1 ? nworkers - 1 : 1)) {
    can_pair_tiles = 1;
  }
  lay->pair_tiles = can_pair_tiles ? 1 : 0;
  const int nunits =
    lay->gate_up ? (lay->pair_tiles ? (mem[0].np / 2) : mem[0].np) : (lay->pair_tiles ? total_pair_units : np);
  const int use_dual_dma =
    (nworkers >= 4) &&
    (lay->gate_up || (lay->nmem == 1 && lay->pair_tiles && np >= 16 && (size_t) np * weight_tile_bytes >= 256 * 1024) ||
     (lay->nmem >= 2 && !lay->gate_up && lay->pair_tiles && (size_t) np * weight_tile_bytes >= 384 * 1024));
  // Leave 1 HW thread for Thread 0's DMA (+ 1 dedicated DMA helper worker when use_dual_dma).
  const int nwmax = use_dual_dma ? (nworkers - 2) : (nworkers > 1 ? nworkers - 1 : 1);
  const int nw    = nwmax > nunits ? nunits : nwmax;

  enum { kMaxChunksPerMember = 8, kMaxDescs = GEMV_I8_MAX_SEGMENTS * (kMaxChunksPerMember + 1) };

  int maxMemberTiles = 0;
  for (int p = 0; p < lay->nmem; ++p) {
    maxMemberTiles = mem[p].np > maxMemberTiles ? mem[p].np : maxMemberTiles;
  }
  int chunk_tiles = lay->pair_tiles ? ((nw + 1) & ~1) : nw;
  if (use_dual_dma && !lay->gate_up && lay->nmem == 1) {
    const int half_np = (np / 2) & ~1;
    if (chunk_tiles * kMaxChunksPerMember < half_np) {
      chunk_tiles = (half_np + kMaxChunksPerMember - 1) / kMaxChunksPerMember;
    }
    chunk_tiles = (chunk_tiles + 1) & ~1;
  } else {
    if (chunk_tiles * kMaxChunksPerMember < maxMemberTiles) {
      chunk_tiles = (maxMemberTiles + kMaxChunksPerMember - 1) / kMaxChunksPerMember;
    }
    if (lay->pair_tiles) {
      chunk_tiles = (chunk_tiles + 1) & ~1;
    }
  }
  _Alignas(64) dma_desc_1d_t desc[kMaxDescs];
  _Alignas(64) dma_desc_1d_t desc2[kMaxDescs];
  int                        ndesc  = 0;
  int                        ndesc2 = 0;
  lay->dual_dma                     = 0;
  lay->dual_mid                     = 0;
  lay->dual_split_m                 = 0;
  lay->wdesc2                       = NULL;

  if (use_dual_dma && lay->gate_up) {
    // Stream 0 (Thread 0): gate scales + gate weight chunks.
    // Stream 1 (Worker 0): up scales + up weight chunks.
    gemv_i8_prep_1d(&desc[ndesc++], mem[0].weight + (size_t) mem[0].np * weight_tile_bytes, (uint8_t *) vtcm_sw,
                    (size_t) mem[0].np * sw_bytes_per_oc, NULL);
    gemv_i8_prep_1d(&desc2[ndesc2++], mem[1].weight + (size_t) mem[1].np * weight_tile_bytes,
                    (uint8_t *) vtcm_sw + (size_t) lay->tile_begin[1] * sw_bytes_per_oc,
                    (size_t) mem[1].np * sw_bytes_per_oc, NULL);
    for (int t0 = 0; t0 < mem[0].np; t0 += chunk_tiles) {
      const int t1 = t0 + chunk_tiles < mem[0].np ? t0 + chunk_tiles : mem[0].np;
      gemv_i8_prep_1d(&desc[ndesc++], mem[0].weight + (size_t) t0 * weight_tile_bytes,
                      vtcm_weight + (size_t) t0 * weight_tile_bytes, (size_t) (t1 - t0) * weight_tile_bytes, NULL);
      gemv_i8_prep_1d(&desc2[ndesc2++], mem[1].weight + (size_t) t0 * weight_tile_bytes,
                      vtcm_weight + (size_t) (lay->tile_begin[1] + t0) * weight_tile_bytes,
                      (size_t) (t1 - t0) * weight_tile_bytes, NULL);
    }
    for (int i = 0; i + 1 < ndesc; ++i) {
      desc[i].next = (uint32_t) (uintptr_t) &desc[i + 1];
    }
    for (int i = 0; i + 1 < ndesc2; ++i) {
      desc2[i].next = (uint32_t) (uintptr_t) &desc2[i + 1];
    }
    lay->dual_dma = 1;
    lay->wdesc2   = desc2;
  } else if (use_dual_dma && lay->nmem >= 2) {
    // Multi-member split (e.g. QKV): partition members across Engine 0 [0, split_m) and
    // Engine 1 [split_m, nmem) to balance tile count with zero DDR bank conflict between tensors.
    int split_m   = 1;
    int best_diff = np + 1;
    for (int s = 1; s < lay->nmem; ++s) {
      const int d = 2 * lay->tile_begin[s] - np;
      const int a = d < 0 ? -d : d;
      if (a < best_diff) {
        best_diff = a;
        split_m   = s;
      }
    }
    for (int p = 0; p < split_m; ++p) {
      gemv_i8_prep_1d(&desc[ndesc++], mem[p].weight + (size_t) mem[p].np * weight_tile_bytes,
                      (uint8_t *) vtcm_sw + (size_t) lay->tile_begin[p] * sw_bytes_per_oc,
                      (size_t) mem[p].np * sw_bytes_per_oc, NULL);
    }
    for (int p = 0; p < split_m; ++p) {
      lay->desc_first[p] = ndesc;
      for (int t0 = 0; t0 < mem[p].np; t0 += chunk_tiles) {
        const int t1 = t0 + chunk_tiles < mem[p].np ? t0 + chunk_tiles : mem[p].np;
        gemv_i8_prep_1d(&desc[ndesc++], mem[p].weight + (size_t) t0 * weight_tile_bytes,
                        vtcm_weight + (size_t) (lay->tile_begin[p] + t0) * weight_tile_bytes,
                        (size_t) (t1 - t0) * weight_tile_bytes, NULL);
      }
    }
    for (int p = split_m; p < lay->nmem; ++p) {
      gemv_i8_prep_1d(&desc2[ndesc2++], mem[p].weight + (size_t) mem[p].np * weight_tile_bytes,
                      (uint8_t *) vtcm_sw + (size_t) lay->tile_begin[p] * sw_bytes_per_oc,
                      (size_t) mem[p].np * sw_bytes_per_oc, NULL);
    }
    for (int p = split_m; p < lay->nmem; ++p) {
      lay->desc_first[p] = ndesc2;
      for (int t0 = 0; t0 < mem[p].np; t0 += chunk_tiles) {
        const int t1 = t0 + chunk_tiles < mem[p].np ? t0 + chunk_tiles : mem[p].np;
        gemv_i8_prep_1d(&desc2[ndesc2++], mem[p].weight + (size_t) t0 * weight_tile_bytes,
                        vtcm_weight + (size_t) (lay->tile_begin[p] + t0) * weight_tile_bytes,
                        (size_t) (t1 - t0) * weight_tile_bytes, NULL);
      }
    }
    for (int i = 0; i + 1 < ndesc; ++i) {
      desc[i].next = (uint32_t) (uintptr_t) &desc[i + 1];
    }
    for (int i = 0; i + 1 < ndesc2; ++i) {
      desc2[i].next = (uint32_t) (uintptr_t) &desc2[i + 1];
    }
    lay->dual_dma     = 1;
    lay->dual_mid     = lay->tile_begin[split_m];
    lay->dual_split_m = split_m;
    lay->wdesc2       = desc2;
  } else if (use_dual_dma) {
    // Single-member pair_tiles (np >= 24): split [0, mid) on Thread 0, [mid, np) on Worker 0.
    const int mid = (np / 2) & ~1;
    gemv_i8_prep_1d(&desc[ndesc++], mem[0].weight + (size_t) np * weight_tile_bytes, (uint8_t *) vtcm_sw,
                    (size_t) mid * sw_bytes_per_oc, NULL);
    gemv_i8_prep_1d(&desc2[ndesc2++], mem[0].weight + (size_t) np * weight_tile_bytes + (size_t) mid * sw_bytes_per_oc,
                    (uint8_t *) vtcm_sw + (size_t) mid * sw_bytes_per_oc, (size_t) (np - mid) * sw_bytes_per_oc, NULL);
    for (int t0 = 0; t0 < mid; t0 += chunk_tiles) {
      const int t1 = t0 + chunk_tiles < mid ? t0 + chunk_tiles : mid;
      gemv_i8_prep_1d(&desc[ndesc++], mem[0].weight + (size_t) t0 * weight_tile_bytes,
                      vtcm_weight + (size_t) t0 * weight_tile_bytes, (size_t) (t1 - t0) * weight_tile_bytes, NULL);
    }
    for (int t0 = mid; t0 < np; t0 += chunk_tiles) {
      const int t1 = t0 + chunk_tiles < np ? t0 + chunk_tiles : np;
      gemv_i8_prep_1d(&desc2[ndesc2++], mem[0].weight + (size_t) t0 * weight_tile_bytes,
                      vtcm_weight + (size_t) t0 * weight_tile_bytes, (size_t) (t1 - t0) * weight_tile_bytes, NULL);
    }
    for (int i = 0; i + 1 < ndesc; ++i) {
      desc[i].next = (uint32_t) (uintptr_t) &desc[i + 1];
    }
    for (int i = 0; i + 1 < ndesc2; ++i) {
      desc2[i].next = (uint32_t) (uintptr_t) &desc2[i + 1];
    }
    lay->dual_dma = 1;
    lay->dual_mid = mid;
    lay->wdesc2   = desc2;
  } else {
    for (int p = 0; p < lay->nmem; ++p) {  // scales
      dma_desc_1d_t *d = &desc[ndesc++];
      memset(d, 0, sizeof(*d));
      d->length = (uint32_t) ((size_t) mem[p].np * sw_bytes_per_oc);
      d->src    = (uint32_t) (mem[p].weight + (size_t) mem[p].np * weight_tile_bytes);
      d->dst    = (uint32_t) ((uint8_t *) vtcm_sw + (size_t) lay->tile_begin[p] * sw_bytes_per_oc);
    }
    const int interleave = lay->gate_up ? 2 : 1;
    for (int p = 0; p < lay->nmem; ++p) {
      lay->desc_first[p]  = lay->gate_up ? lay->nmem + p : ndesc;
      lay->desc_stride[p] = interleave;
      if (!lay->gate_up) {
        for (int t0 = 0; t0 < mem[p].np; t0 += chunk_tiles) {
          const int      t1 = t0 + chunk_tiles < mem[p].np ? t0 + chunk_tiles : mem[p].np;
          dma_desc_1d_t *d  = &desc[ndesc++];
          memset(d, 0, sizeof(*d));
          d->length = (uint32_t) ((size_t) (t1 - t0) * weight_tile_bytes);
          d->src    = (uint32_t) (mem[p].weight + (size_t) t0 * weight_tile_bytes);
          d->dst    = (uint32_t) (vtcm_weight + (size_t) (lay->tile_begin[p] + t0) * weight_tile_bytes);
        }
      }
    }
    if (lay->gate_up) {
      for (int t0 = 0; t0 < mem[0].np; t0 += chunk_tiles) {
        const int t1 = t0 + chunk_tiles < mem[0].np ? t0 + chunk_tiles : mem[0].np;
        for (int p = 0; p < 2; ++p) {
          dma_desc_1d_t *d = &desc[ndesc++];
          memset(d, 0, sizeof(*d));
          d->length = (uint32_t) ((size_t) (t1 - t0) * weight_tile_bytes);
          d->src    = (uint32_t) (mem[p].weight + (size_t) t0 * weight_tile_bytes);
          d->dst    = (uint32_t) (vtcm_weight + (size_t) (lay->tile_begin[p] + t0) * weight_tile_bytes);
        }
      }
    }
    for (int i = 0; i < ndesc; ++i) {
      desc[i].next       = i + 1 < ndesc ? (uint32_t) &desc[i + 1] : 0;
      desc[i].type       = DMA_DESC_TYPE_1D;
      desc[i].src_bypass = 1;
      desc[i].dst_bypass = 1;
      desc[i].ordered    = 1;
      desc[i].dstate     = DMA_DESC_DSTATE_PENDING;
    }
  }
  lay->wdesc       = desc;
  lay->chunk_tiles = chunk_tiles;
  gemv_i8_dmstart_chain(desc, ndesc);

  // 2. Enqueue workers immediately after dmstart so worker wakeup overlaps activation
  // quantization AND the first weight DMA chunk. Reuse VTCM qa/a_splat/qasum when the
  // immediately preceding command in the same group staged the exact same input buffer.
  const unsigned long cur_seq = htp_ops_command_seq();
  const int act_cached = (g_gemv_act_cache.base == a && g_gemv_act_cache.k == K && g_gemv_act_cache.nblk == nblk &&
                          g_gemv_act_cache.asym == asym && g_gemv_act_cache.cmd_seq + 1 == cur_seq);
  lay->sa              = act_cached ? g_gemv_act_cache.sa : 1.0f;
  lay->act_ready       = act_cached ? 1 : 0;

  // Tiny single-member GEMVs (e.g. MoE shared_expert_gate 1024->1 [np=1] or 86-expert router
  // 1024->86 [np=3]): run inline on Thread 0 right after DMA drains to avoid worker-pool
  // submission, wakeup, and semaphore round-trip overhead.
  if (!lay->dual_dma && !lay->gate_up && lay->nmem == 1 && np <= 4 && (size_t) np * weight_tile_bytes <= 64 * 1024) {
    float sa = lay->sa;
    if (!act_cached) {
      quantize_activation_row((const __fp16 *) a, K, vtcm_qa, &sa);
      build_act_splats(vtcm_qa, n_groups, vtcm_asplat);
      if (asym) {
        build_block_act_splats(vtcm_qa, K, nblk, vtcm_qscr, vtcm_qasum);
      }
      lay->sa = sa;
    }
    const size_t act_bytes   = (size_t) K * sizeof(__fp16);
    const size_t out_bytes   = (size_t) np * 32 * sizeof(__fp16);
    g_gemv_act_cache.base    = gemv_i8_ptr_ranges_overlap(lay->out[0], out_bytes, a, act_bytes) ? NULL : a;
    g_gemv_act_cache.k       = K;
    g_gemv_act_cache.nblk    = nblk;
    g_gemv_act_cache.asym    = asym;
    g_gemv_act_cache.sa      = sa;
    g_gemv_act_cache.cmd_seq = cur_seq;

    dma_wait_for_idle();
    const size_t sw_stride = (size_t) nblk * 32;
    int          t         = 0;
    for (; t + 1 < np; t += 2) {
      HVX_Vector v = compute_2_oc_tiles_i8_hf(
        vtcm_weight + (size_t) t * weight_tile_bytes, vtcm_weight + (size_t) (t + 1) * weight_tile_bytes, vtcm_asplat,
        vtcm_sw + (size_t) t * sw_stride, vtcm_sw + (size_t) (t + 1) * sw_stride, vtcm_qasum, kp, nblk, sa, asym);
      if (lay->bias[0]) {
        v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, vmemu((const __fp16 *) lay->bias[0] + (size_t) t * 32)));
      }
      vmemu(lay->out[0] + (size_t) t * 32 * sizeof(__fp16)) = v;
    }
    if (t < np) {
      HVX_Vector v =
        sf32_to_hf_low(compute_oc_tile_i8(vtcm_weight + (size_t) t * weight_tile_bytes, vtcm_asplat,
                                          vtcm_sw + (size_t) t * sw_stride, vtcm_qasum, kp, nblk, sa, asym));
      if (lay->bias[0]) {
        v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v, vmemu((const __fp16 *) lay->bias[0] + (size_t) t * 32)));
      }
      vstu_variable(lay->out[0] + (size_t) t * 32 * sizeof(__fp16), 32 * sizeof(__fp16), v);
    }
    return 0;
  }

  const int          total_jobs = nw + (lay->dual_dma ? 1 : 0);
  worker_synctoken_t sync;
  worker_pool_synctoken_init(&sync, (unsigned) total_jobs);
  gemv_i8_dma_helper_t dma_helper = { desc2, ndesc2, &sync };
  gemv_i8_task_t       tasks[GEMV_I8_MAX_WORKERS];
  worker_pool_job_t    jobs[GEMV_I8_MAX_WORKERS + 1];
  int                  jidx = 0;
  if (lay->dual_dma) {
    jobs[jidx].fptr = gemv_i8_dma_helper_worker;
    jobs[jidx].dptr = &dma_helper;
    ++jidx;
  }
  for (int w = 0; w < nw; ++w) {
    tasks[w]        = (gemv_i8_task_t) { lay,  vtcm_weight, vtcm_asplat, vtcm_sw, vtcm_qasum, kp, nblk,
                                         1.0f, asym,        0,           w,       nunits,     nw, &sync };
    jobs[jidx].fptr = gemv_i8_worker_loop;
    jobs[jidx].dptr = &tasks[w];
    ++jidx;
  }
  int submitted = 0;
  if (total_jobs == 1) {
    submitted = (worker_pool_submit(NULL, jobs[0]) == 0);
  } else {
    submitted = (worker_pool_enqueue_batch(NULL, jobs, (unsigned) total_jobs) == 0);
  }

  float sa = lay->sa;
  if (!act_cached) {
    quantize_activation_row((const __fp16 *) a, K, vtcm_qa, &sa);
    build_act_splats(vtcm_qa, n_groups, vtcm_asplat);
    if (asym) {
      build_block_act_splats(vtcm_qa, K, nblk, vtcm_qscr, vtcm_qasum);
    }
    lay->sa = sa;
    __atomic_store_n(&lay->act_ready, 1, __ATOMIC_RELEASE);
  }
  const size_t act_bytes     = (size_t) K * sizeof(__fp16);
  int          out_aliases_a = 0;
  for (int p = 0; p < lay->nmem; ++p) {
    if (gemv_i8_ptr_ranges_overlap(lay->out[p], (size_t) mem[p].np * 32 * sizeof(__fp16), a, act_bytes)) {
      out_aliases_a = 1;
      break;
    }
  }
  g_gemv_act_cache.base    = out_aliases_a ? NULL : a;
  g_gemv_act_cache.k       = K;
  g_gemv_act_cache.nblk    = nblk;
  g_gemv_act_cache.asym    = asym;
  g_gemv_act_cache.sa      = sa;
  g_gemv_act_cache.cmd_seq = cur_seq;

  if (!submitted) {
    dma_wait_for_idle();
    if (lay->dual_dma) {
      gemv_i8_dmstart_chain(desc2, ndesc2);
      dma_wait_for_idle();
      worker_pool_synctoken_jobdone(&sync);
    }
    for (int w = 0; w < nw; ++w) {
      gemv_i8_worker_loop(&tasks[w], 0);  // pool full: run inline
    }
    worker_pool_synctoken_wait(&sync);
    return 0;
  }
  // The issuing thread must stay on dmwait until the chain drains -- the same order as
  // conv1x1_w8a16_sym_per_channel.cc. Blocking on the semaphore first while the workers spin on
  // dstate hung the cDSP (the user DMA belongs to this thread) and took the device down.
  dma_wait_for_idle();
  worker_pool_synctoken_wait(&sync);
  return 0;
}

int hmx_matmulq4block_gemv_i8(uint8_t *c, const uint8_t *a, const uint8_t *b_wt, const uint8_t *b_scale,
                              const uint8_t *bias, int K, int N, int scale_block_num, int scale_asymmetric) {
  if ((N % 32) != 0 || (K % 32) != 0 || b_scale != b_wt + (size_t) (K / 32) * (N / 32) * 512) {
    return -1;
  }
  gemv_i8_layout_t lay;
  memset(&lay, 0, sizeof(lay));
  lay.nmem                   = 1;
  lay.out[0]                 = c;
  lay.bias[0]                = bias;
  const gemv_i8_member_t mem = { b_wt, N / 32 };
  return gemv_i8_run(&lay, &mem, a, K, scale_block_num, scale_asymmetric);
}

int hmx_matmulq4block_gemv_i8_fused(uint8_t *const *outs, const uint8_t *const *weights, const uint8_t *const *biases,
                                    const int32_t *n, int nmem, int gate_up, const uint8_t *a, int K,
                                    int scale_block_num, int scale_asymmetric) {
  if (nmem < 1 || nmem > GEMV_I8_MAX_SEGMENTS || (gate_up && nmem != 2)) {
    return -1;
  }
  gemv_i8_layout_t lay;
  memset(&lay, 0, sizeof(lay));
  lay.nmem    = nmem;
  lay.gate_up = gate_up ? 1 : 0;
  gemv_i8_member_t mem[GEMV_I8_MAX_SEGMENTS];
  for (int p = 0; p < nmem; ++p) {
    if ((n[p] % 32) != 0) {
      return -1;
    }
    mem[p].weight = weights[p];
    mem[p].np     = n[p] / 32;
    lay.bias[p]   = biases[p];
    lay.out[p]    = gate_up ? outs[0] : outs[p];
  }
  return gemv_i8_run(&lay, mem, a, K, scale_block_num, scale_asymmetric);
}

// ---- Multi-expert MoE decode (M=1 per expert, 2-engine Dual-DMA) ------------

typedef struct {
  int                  nexp;
  int                  np;  // oc-tiles per expert (multiple of 4)
  int                  units_per_exp;
  int                  kp;
  int                  nblk;
  int                  asym;
  int                  chunk_units;
  size_t               wt_stride;
  size_t               sw_stride;
  const uint8_t       *vtcm_weight;
  const float         *vtcm_sw;
  const HVX_Vector    *a_splat;
  const HVX_Vector    *qasum_splat;
  const dma_desc_1d_t *wdesc_exp[GEMV_I8_MOE_MAX_EXPERTS];
  uint8_t             *outs[GEMV_I8_MOE_MAX_EXPERTS];
  const uint8_t       *biases[GEMV_I8_MOE_MAX_EXPERTS];
  volatile int         act_ready;
  float                sa;
} gemv_i8_moe_swiglu_ctx_t;

typedef struct {
  const gemv_i8_moe_swiglu_ctx_t *ctx;
  int                             u_start;
  int                             u_end;
  int                             u_step;
  worker_synctoken_t             *sync;
} gemv_i8_moe_swiglu_task_t;

static void gemv_i8_moe_swiglu_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_moe_swiglu_task_t *t = (const gemv_i8_moe_swiglu_task_t *) data;
  const gemv_i8_moe_swiglu_ctx_t  *c = t->ctx;
#if HTP_OPS_PWL_LEARNED8
  const HVX_Vector lut_idx   = *(const HVX_Vector *) htp_ops_silu_learned_index_lut;
  const HVX_Vector lut_slope = *(const HVX_Vector *) htp_ops_silu_learned_slope;
  const HVX_Vector lut_bias  = *(const HVX_Vector *) htp_ops_silu_learned_bias;
#else
  const HVX_Vector lut_idx = Q6_V_vzero(), lut_slope = Q6_V_vzero(), lut_bias = Q6_V_vzero();
#endif
  while (__atomic_load_n(&c->act_ready, __ATOMIC_ACQUIRE) == 0) {
    asm volatile("pause(#8)" ::: "memory");
  }
  const float  sa        = c->sa;
  const int    upe       = c->units_per_exp;
  const int    cu        = c->chunk_units;
  const int    mid       = c->nexp / 2;
  const size_t wt_stride = c->wt_stride;
  const size_t sw_stride = c->sw_stride;
  for (int u_seq = t->u_start; u_seq < t->u_end; u_seq += t->u_step) {
    const int e_raw = u_seq / upe;
    const int lu    = u_seq - e_raw * upe;
    // Interleave experts across stream 0 [0, mid) and stream 1 [mid, nexp) so compute starts
    // immediately on both DMA engines as soon as their first chunks land.
    const int e     = (mid > 0 && e_raw < 2 * mid) ? ((e_raw & 1) ? (mid + (e_raw >> 1)) : (e_raw >> 1)) : e_raw;
    const int u     = e * upe + lu;
    wait_dma_desc_done(&c->wdesc_exp[e][lu / cu]);
    const int      gtile = u * 4;
    const int      l0    = lu * 4;
    const uint8_t *wb    = c->vtcm_weight + (size_t) gtile * wt_stride;
    const float   *sb    = c->vtcm_sw + (size_t) gtile * sw_stride;
    const uint8_t *bias  = c->biases[e];
    HVX_Vector     pack0 = compute_2_oc_tiles_i8_hf(wb, wb + wt_stride, c->a_splat, sb, sb + sw_stride, c->qasum_splat,
                                                    c->kp, c->nblk, sa, c->asym);
    HVX_Vector pack1 = compute_2_oc_tiles_i8_hf(wb + 2 * wt_stride, wb + 3 * wt_stride, c->a_splat, sb + 2 * sw_stride,
                                                sb + 3 * sw_stride, c->qasum_splat, c->kp, c->nblk, sa, c->asym);
    if (bias) {
      pack0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack0, vmemu((const __fp16 *) bias + (size_t) l0 * 32)));
      pack1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack1, vmemu((const __fp16 *) bias + (size_t) (l0 + 2) * 32)));
    }
    const HVX_VectorPair gu    = Q6_W_vdeal_VVR(pack1, pack0, -2);
    const HVX_Vector     gates = Q6_V_lo_W(gu);
    const HVX_Vector     ups   = Q6_V_hi_W(gu);
    const HVX_Vector     out_v = Q6_Vhf_equals_Vqf16(
      Q6_Vqf16_vmpy_VhfVhf(ups, htp_ops_silu_pwl_fp16_vec_preloaded(gates, lut_idx, lut_slope, lut_bias)));
    vmemu(c->outs[e] + (size_t) lu * 128) = out_v;
  }
  worker_pool_synctoken_jobdone(t->sync);
}

int hmx_matmulq4block_gemv_i8_moe_swiglu(uint8_t *const *outs, const uint8_t *const *weights,
                                         const uint8_t *const *biases, int nexp, const uint8_t *a, int K, int N,
                                         int scale_block_num, int scale_asymmetric) {
  if (nexp < 1 || nexp > GEMV_I8_MOE_MAX_EXPERTS || (K % 64) != 0 || (N % 128) != 0 || scale_block_num <= 0) {
    return -1;
  }
  const int kp   = K / 32;
  const int np   = N / 32;
  const int nblk = scale_block_num;
  const int asym = scale_asymmetric ? 1 : 0;
  if ((kp % nblk) != 0) {
    return -1;
  }
  const int    units_per_exp     = np / 4;
  const int    total_units       = nexp * units_per_exp;
  const int    total_np          = nexp * np;
  const size_t weight_tile_bytes = (size_t) 512 * kp;
  const size_t sw_bytes_per_oc   = (size_t) nblk * 128;
  const int    n_groups          = K / 4;
  const size_t qasum_bytes       = asym ? (size_t) nblk * sizeof(HVX_Vector) : 0;
  const size_t qscratch_bytes    = asym ? (((size_t) (32 + nblk) * sizeof(int32_t) + 127) & ~(size_t) 127) : 0;
  const size_t need              = (size_t) K + (size_t) n_groups * sizeof(HVX_Vector) + qasum_bytes + qscratch_bytes +
                                   (size_t) total_np * (weight_tile_bytes + sw_bytes_per_oc) + 4096;
  if (need > vtcm_manager_get_vtcm_size()) {
    return -1;
  }

  uint8_t    *vtcm        = (uint8_t *) vtcm_manager_get_vtcm_base();
  int8_t     *vtcm_qa     = (int8_t *) vtcm_seq_alloc(&vtcm, (size_t) K * sizeof(int8_t));
  HVX_Vector *vtcm_asplat = (HVX_Vector *) vtcm_seq_alloc(&vtcm, (size_t) n_groups * sizeof(HVX_Vector));
  HVX_Vector *vtcm_qasum  = asym ? (HVX_Vector *) vtcm_seq_alloc(&vtcm, qasum_bytes) : NULL;
  int32_t    *vtcm_qscr   = asym ? (int32_t *) vtcm_seq_alloc(&vtcm, qscratch_bytes) : NULL;
  float      *vtcm_sw     = (float *) vtcm_seq_alloc(&vtcm, (size_t) total_np * sw_bytes_per_oc);
  uint8_t    *vtcm_weight = (uint8_t *) vtcm_seq_alloc(&vtcm, (size_t) total_np * weight_tile_bytes);

  int nworkers = (int) g_max_num_workers;
  if (nworkers < 1) {
    nworkers = 1;
  }
  if (nworkers > GEMV_I8_MAX_WORKERS) {
    nworkers = GEMV_I8_MAX_WORKERS;
  }
  const int use_dual = (nexp >= 2 && nworkers >= 4);
  const int nwmax    = use_dual ? (nworkers - 2) : (nworkers > 1 ? nworkers - 1 : 1);
  const int nw       = nwmax > total_units ? total_units : nwmax;

  enum { kMaxChunksPerExp = 4, kMaxDescs = GEMV_I8_MOE_MAX_EXPERTS * (kMaxChunksPerExp + 1) };

  int chunk_units = (units_per_exp + kMaxChunksPerExp - 1) / kMaxChunksPerExp;
  if (chunk_units < 2 && units_per_exp >= 4) {
    chunk_units = 2;
  }
  if (chunk_units < 1) {
    chunk_units = 1;
  }

  const int                  mid = use_dual ? (nexp / 2) : nexp;
  _Alignas(64) dma_desc_1d_t desc0[kMaxDescs];
  _Alignas(64) dma_desc_1d_t desc1[kMaxDescs / 2 + 8];
  int                        ndesc0 = 0;
  int                        ndesc1 = 0;
  gemv_i8_moe_swiglu_ctx_t   ctx;
  ctx.nexp          = nexp;
  ctx.np            = np;
  ctx.units_per_exp = units_per_exp;
  ctx.kp            = kp;
  ctx.nblk          = nblk;
  ctx.asym          = asym;
  ctx.chunk_units   = chunk_units;
  ctx.wt_stride     = weight_tile_bytes;
  ctx.sw_stride     = (size_t) nblk * 32;
  ctx.vtcm_weight   = vtcm_weight;
  ctx.vtcm_sw       = vtcm_sw;
  ctx.a_splat       = vtcm_asplat;
  ctx.qasum_splat   = vtcm_qasum;
  for (int e = 0; e < nexp; ++e) {
    dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
    int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
    gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) np * weight_tile_bytes,
                    (uint8_t *) vtcm_sw + (size_t) (e * np) * sw_bytes_per_oc, (size_t) np * sw_bytes_per_oc, NULL);
    ctx.wdesc_exp[e] = &arr[*nd];
    ctx.outs[e]      = outs[e];
    ctx.biases[e]    = biases ? biases[e] : NULL;
    for (int u0 = 0; u0 < units_per_exp; u0 += chunk_units) {
      const int cnt = u0 + chunk_units < units_per_exp ? chunk_units : units_per_exp - u0;
      gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) (u0 * 4) * weight_tile_bytes,
                      vtcm_weight + (size_t) (e * np + u0 * 4) * weight_tile_bytes,
                      (size_t) (cnt * 4) * weight_tile_bytes, NULL);
    }
  }
  for (int i = 0; i + 1 < ndesc0; ++i) {
    desc0[i].next = (uint32_t) (uintptr_t) &desc0[i + 1];
  }
  for (int i = 0; i + 1 < ndesc1; ++i) {
    desc1[i].next = (uint32_t) (uintptr_t) &desc1[i + 1];
  }
  gemv_i8_dmstart_chain(desc0, ndesc0);

  const unsigned long cur_seq = htp_ops_command_seq();
  const int act_cached = (g_gemv_act_cache.base == a && g_gemv_act_cache.k == K && g_gemv_act_cache.nblk == nblk &&
                          g_gemv_act_cache.asym == asym && g_gemv_act_cache.cmd_seq + 1 == cur_seq);
  ctx.act_ready        = act_cached ? 1 : 0;
  ctx.sa               = act_cached ? g_gemv_act_cache.sa : 1.0f;

  const int          total_jobs = nw + (use_dual ? 1 : 0);
  worker_synctoken_t sync;
  worker_pool_synctoken_init(&sync, (unsigned) total_jobs);
  gemv_i8_dma_helper_t      dma_helper = { desc1, ndesc1, &sync };
  gemv_i8_moe_swiglu_task_t tasks[GEMV_I8_MAX_WORKERS];
  worker_pool_job_t         jobs[GEMV_I8_MAX_WORKERS + 1];
  int                       jidx = 0;
  if (use_dual) {
    jobs[jidx].fptr = gemv_i8_dma_helper_worker;
    jobs[jidx].dptr = &dma_helper;
    ++jidx;
  }
  for (int w = 0; w < nw; ++w) {
    tasks[w]        = (gemv_i8_moe_swiglu_task_t) { &ctx, w, total_units, nw, &sync };
    jobs[jidx].fptr = gemv_i8_moe_swiglu_worker;
    jobs[jidx].dptr = &tasks[w];
    ++jidx;
  }
  int submitted = (total_jobs == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                      (worker_pool_enqueue_batch(NULL, jobs, (unsigned) total_jobs) == 0);

  float sa = ctx.sa;
  if (!act_cached) {
    quantize_activation_row((const __fp16 *) a, K, vtcm_qa, &sa);
    build_act_splats(vtcm_qa, n_groups, vtcm_asplat);
    if (asym) {
      build_block_act_splats(vtcm_qa, K, nblk, vtcm_qscr, vtcm_qasum);
    }
    ctx.sa = sa;
    __atomic_store_n(&ctx.act_ready, 1, __ATOMIC_RELEASE);
  }
  const size_t act_bytes     = (size_t) K * sizeof(__fp16);
  const size_t out_bytes     = (size_t) np * 32 * sizeof(__fp16);
  int          out_aliases_a = 0;
  for (int e = 0; e < nexp; ++e) {
    if (gemv_i8_ptr_ranges_overlap(outs[e], out_bytes, a, act_bytes)) {
      out_aliases_a = 1;
      break;
    }
  }
  g_gemv_act_cache.base    = out_aliases_a ? NULL : a;
  g_gemv_act_cache.k       = K;
  g_gemv_act_cache.nblk    = nblk;
  g_gemv_act_cache.asym    = asym;
  g_gemv_act_cache.sa      = sa;
  g_gemv_act_cache.cmd_seq = cur_seq;

  if (!submitted) {
    dma_wait_for_idle();
    if (use_dual) {
      gemv_i8_dmstart_chain(desc1, ndesc1);
      dma_wait_for_idle();
      worker_pool_synctoken_jobdone(&sync);
    }
    for (int w = 0; w < nw; ++w) {
      gemv_i8_moe_swiglu_worker(&tasks[w], 0);
    }
    worker_pool_synctoken_wait(&sync);
    return 0;
  }
  dma_wait_for_idle();
  worker_pool_synctoken_wait(&sync);
  return 0;
}

typedef struct {
  int            nexp;
  int            np;  // oc-tiles per expert (even; 2 tiles = 64 fp16 = 128 B per unit)
  int            half_u;
  int            K;
  int            kp;
  int            nblk;
  int            n_groups;
  int            asym;
  size_t         wt_stride;
  size_t         sw_stride;
  size_t         qa_stride;
  size_t         qscratch_stride;
  uint8_t       *dst;
  int            dst_tokens;
  const int32_t *dst_toks;  // NULL: decode single-token accumulate; non-NULL: prefill per-expert token scatter-add
  const uint8_t *vtcm_weight;
  const float   *vtcm_sw;
  int8_t        *vtcm_qa;
  HVX_Vector    *a_splat;
  HVX_Vector    *qasum_splat;
  uint8_t       *vtcm_qscr;
  const dma_desc_1d_t *wdesc_h0[GEMV_I8_MOE_MAX_EXPERTS];
  const dma_desc_1d_t *wdesc_h1[GEMV_I8_MOE_MAX_EXPERTS];
  const uint8_t       *xs[GEMV_I8_MOE_MAX_EXPERTS];
  float                sa[GEMV_I8_MOE_MAX_EXPERTS];
  uint16_t             route_w_bits[GEMV_I8_MOE_MAX_EXPERTS];
  const uint8_t       *biases[GEMV_I8_MOE_MAX_EXPERTS];
  volatile int         q_next;
  volatile int         act_ready[GEMV_I8_MOE_MAX_EXPERTS];
} gemv_i8_moe_route_ctx_t;

typedef struct {
  gemv_i8_moe_route_ctx_t *ctx;
  int                      u_start;
  int                      u_end;
  int                      u_step;
  worker_synctoken_t      *sync;
} gemv_i8_moe_route_task_t;

static void gemv_i8_moe_route_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_moe_route_task_t *t = (const gemv_i8_moe_route_task_t *) data;
  gemv_i8_moe_route_ctx_t        *c = t->ctx;

  for (;;) {
    const int e = __atomic_fetch_add(&c->q_next, 1, __ATOMIC_RELAXED);
    if (e >= c->nexp) {
      break;
    }
    int8_t     *qa_e = c->vtcm_qa + (size_t) e * c->qa_stride;
    HVX_Vector *as_e = c->a_splat + (size_t) e * c->n_groups;
    quantize_activation_row((const __fp16 *) c->xs[e], c->K, qa_e, &c->sa[e]);
    build_act_splats(qa_e, c->n_groups, as_e);
    if (c->asym) {
      int32_t *qscr_e = (int32_t *) (c->vtcm_qscr + (size_t) e * c->qscratch_stride);
      build_block_act_splats(qa_e, c->K, c->nblk, qscr_e, c->qasum_splat + (size_t) e * c->nblk);
    }
    __atomic_store_n(&c->act_ready[e], 1, __ATOMIC_RELEASE);
  }

  const size_t wt_stride = c->wt_stride;
  const size_t sw_stride = c->sw_stride;
  const int    np        = c->np;
  const int    half_u    = c->half_u;
  const int    nexp      = c->nexp;
  const int    mid       = (nexp >= 2) ? (nexp / 2) : nexp;
  for (int u = t->u_start; u < t->u_end; u += t->u_step) {
    // Interleave expert compute across the 2 DMA streams (0, mid, 1, mid+1, ...) so workers
    // never stall waiting for stream 0's second expert while stream 1's first expert is ready,
    // then accumulate in exact ascending expert order 0..nexp-1 for bit-exact parity.
    HVX_Vector prods[GEMV_I8_MOE_MAX_EXPERTS];
    for (int step = 0; step < nexp; ++step) {
      int e;
      if (nexp >= 2) {
        const int half = step & 1;
        const int k    = step >> 1;
        e              = half == 0 ? k : (mid + k);
        if (e >= nexp || (half == 0 && k >= mid)) {
          e = (half == 0) ? (mid + k) : k;
        }
      } else {
        e = step;
      }
      wait_dma_desc_done(u < half_u ? c->wdesc_h0[e] : c->wdesc_h1[e]);
      while (__atomic_load_n(&c->act_ready[e], __ATOMIC_ACQUIRE) == 0) {
        asm volatile("pause(#8)" ::: "memory");
      }
      const int         gtile = e * np + u * 2;
      const uint8_t    *wb    = c->vtcm_weight + (size_t) gtile * wt_stride;
      const float      *sb    = c->vtcm_sw + (size_t) gtile * sw_stride;
      const HVX_Vector *a_e   = c->a_splat + (size_t) e * c->n_groups;
      const HVX_Vector *qa_e  = c->qasum_splat ? (c->qasum_splat + (size_t) e * c->nblk) : NULL;
      HVX_Vector        pack =
        compute_2_oc_tiles_i8_hf(wb, wb + wt_stride, a_e, sb, sb + sw_stride, qa_e, c->kp, c->nblk, c->sa[e], c->asym);
      if (c->biases[e]) {
        pack =
          Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack, vmemu((const __fp16 *) c->biases[e] + (size_t) (u * 2) * 32)));
      }
      const HVX_Vector v_rw = Q6_Vh_vsplat_R(c->route_w_bits[e]);
      prods[e]              = Q6_Vqf16_vmpy_VhfVhf(pack, v_rw);
    }
    if (c->dst_toks == NULL) {
      HVX_Vector acc = Q6_V_vzero();
      for (int e = 0; e < nexp; ++e) {
        acc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(prods[e], acc));
      }
      vmemu(c->dst + (size_t) u * 128) = acc;
    } else {
      uint8_t *pack_base = c->dst + (size_t) u * (size_t) c->dst_tokens * 128;
      for (int e = 0; e < nexp; ++e) {
        uint8_t         *d = pack_base + (size_t) c->dst_toks[e] * 128;
        const HVX_Vector b = vmemu((const HVX_Vector *) d);
        vmemu(d)           = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b, Q6_Vhf_equals_Vqf16(prods[e])));
      }
    }
  }
  worker_pool_synctoken_jobdone(t->sync);
}

static int gemv_i8_moe_route_impl(uint8_t *dst, int dst_tokens, const int32_t *dst_toks, const uint8_t *const *xs,
                                  const uint8_t *const *weights, const uint8_t *const *biases,
                                  const uint16_t *route_w_bits, int nexp, int K, int N, int scale_block_num,
                                  int scale_asymmetric) {
  if (nexp < 1 || nexp > GEMV_I8_MOE_MAX_EXPERTS || (K % 64) != 0 || (N % 64) != 0 || scale_block_num <= 0) {
    return -1;
  }
  const int kp     = K / 32;
  const int np     = N / 32;
  const int nunits = np / 2;
  const int nblk   = scale_block_num;
  const int asym   = scale_asymmetric ? 1 : 0;
  if ((kp % nblk) != 0) {
    return -1;
  }
  const int    total_np          = nexp * np;
  const size_t weight_tile_bytes = (size_t) 512 * kp;
  const size_t sw_bytes_per_oc   = (size_t) nblk * 128;
  const int    n_groups          = K / 4;
  const size_t qa_stride         = ((size_t) K + 127) & ~(size_t) 127;
  const size_t qasum_bytes       = asym ? (size_t) nexp * nblk * sizeof(HVX_Vector) : 0;
  const size_t qscratch_stride   = asym ? (((size_t) (32 + nblk) * sizeof(int32_t) + 127) & ~(size_t) 127) : 0;
  const size_t qscratch_bytes    = (size_t) nexp * qscratch_stride;
  const size_t need = (size_t) nexp * qa_stride + (size_t) nexp * n_groups * sizeof(HVX_Vector) + qasum_bytes +
                      qscratch_bytes + (size_t) total_np * (weight_tile_bytes + sw_bytes_per_oc) + 4096;
  if (need > vtcm_manager_get_vtcm_size()) {
    return -1;
  }

  uint8_t    *vtcm        = (uint8_t *) vtcm_manager_get_vtcm_base();
  int8_t     *vtcm_qa     = (int8_t *) vtcm_seq_alloc(&vtcm, (size_t) nexp * qa_stride);
  HVX_Vector *vtcm_asplat = (HVX_Vector *) vtcm_seq_alloc(&vtcm, (size_t) nexp * n_groups * sizeof(HVX_Vector));
  HVX_Vector *vtcm_qasum  = asym ? (HVX_Vector *) vtcm_seq_alloc(&vtcm, qasum_bytes) : NULL;
  uint8_t    *vtcm_qscr   = asym ? (uint8_t *) vtcm_seq_alloc(&vtcm, qscratch_bytes) : NULL;
  float      *vtcm_sw     = (float *) vtcm_seq_alloc(&vtcm, (size_t) total_np * sw_bytes_per_oc);
  uint8_t    *vtcm_weight = (uint8_t *) vtcm_seq_alloc(&vtcm, (size_t) total_np * weight_tile_bytes);

  int nworkers = (int) g_max_num_workers;
  if (nworkers < 1) {
    nworkers = 1;
  }
  if (nworkers > GEMV_I8_MAX_WORKERS) {
    nworkers = GEMV_I8_MAX_WORKERS;
  }
  const int use_dual = (nexp >= 2 && nworkers >= 4);
  const int nwmax    = use_dual ? (nworkers - 2) : (nworkers > 1 ? nworkers - 1 : 1);
  const int nw       = nwmax > nunits ? nunits : nwmax;

  const int half_u  = (nunits >= 2) ? (nunits / 2) : nunits;
  const int half_np = half_u * 2;
  const int mid     = use_dual ? (nexp / 2) : nexp;

  // 2-engine Dual-DMA: Thread 0 streams experts [0, mid), Worker 0 streams experts [mid, nexp).
  // Each stream orders [scales, half-0 weights, half-1 weights] so compute starts after half-0.
  _Alignas(64) dma_desc_1d_t desc0[3 * GEMV_I8_MOE_MAX_EXPERTS];
  _Alignas(64) dma_desc_1d_t desc1[3 * (GEMV_I8_MOE_MAX_EXPERTS / 2) + 4];
  int                        ndesc0 = 0;
  int                        ndesc1 = 0;
  gemv_i8_moe_route_ctx_t    ctx;
  ctx.nexp            = nexp;
  ctx.np              = np;
  ctx.half_u          = half_u;
  ctx.K               = K;
  ctx.kp              = kp;
  ctx.nblk            = nblk;
  ctx.n_groups        = n_groups;
  ctx.asym            = asym;
  ctx.wt_stride       = weight_tile_bytes;
  ctx.sw_stride       = (size_t) nblk * 32;
  ctx.qa_stride       = qa_stride;
  ctx.qscratch_stride = qscratch_stride;
  ctx.dst             = dst;
  ctx.dst_tokens      = dst_tokens;
  ctx.dst_toks        = dst_toks;
  ctx.vtcm_weight     = vtcm_weight;
  ctx.vtcm_sw         = vtcm_sw;
  ctx.vtcm_qa         = vtcm_qa;
  ctx.a_splat         = vtcm_asplat;
  ctx.qasum_splat     = vtcm_qasum;
  ctx.vtcm_qscr       = vtcm_qscr;
  ctx.q_next          = 0;
  for (int e = 0; e < nexp; ++e) {
    dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
    int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
    gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) np * weight_tile_bytes,
                    (uint8_t *) vtcm_sw + (size_t) (e * np) * sw_bytes_per_oc, (size_t) np * sw_bytes_per_oc, NULL);
    ctx.xs[e]           = xs[e];
    ctx.sa[e]           = 1.0f;
    ctx.route_w_bits[e] = route_w_bits[e];
    ctx.biases[e]       = biases ? biases[e] : NULL;
    ctx.act_ready[e]    = 0;
  }
  for (int e = 0; e < nexp; ++e) {
    dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
    int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
    ctx.wdesc_h0[e]    = &arr[*nd];
    gemv_i8_prep_1d(&arr[(*nd)++], weights[e], vtcm_weight + (size_t) (e * np) * weight_tile_bytes,
                    (size_t) half_np * weight_tile_bytes, NULL);
  }
  if (half_np < np) {
    const int rem_np = np - half_np;
    for (int e = 0; e < nexp; ++e) {
      dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
      int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
      ctx.wdesc_h1[e]    = &arr[*nd];
      gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) half_np * weight_tile_bytes,
                      vtcm_weight + (size_t) (e * np + half_np) * weight_tile_bytes,
                      (size_t) rem_np * weight_tile_bytes, NULL);
    }
  } else {
    for (int e = 0; e < nexp; ++e) {
      ctx.wdesc_h1[e] = ctx.wdesc_h0[e];
    }
  }
  for (int i = 0; i + 1 < ndesc0; ++i) {
    desc0[i].next = (uint32_t) (uintptr_t) &desc0[i + 1];
  }
  for (int i = 0; i + 1 < ndesc1; ++i) {
    desc1[i].next = (uint32_t) (uintptr_t) &desc1[i + 1];
  }
  gemv_i8_dmstart_chain(desc0, ndesc0);
  g_gemv_act_cache.base = NULL;

  const int          total_jobs = nw + (use_dual ? 1 : 0);
  worker_synctoken_t sync;
  worker_pool_synctoken_init(&sync, (unsigned) total_jobs);
  gemv_i8_dma_helper_t     dma_helper = { desc1, ndesc1, &sync };
  gemv_i8_moe_route_task_t tasks[GEMV_I8_MAX_WORKERS];
  worker_pool_job_t        jobs[GEMV_I8_MAX_WORKERS + 1];
  int                      jidx = 0;
  if (use_dual) {
    jobs[jidx].fptr = gemv_i8_dma_helper_worker;
    jobs[jidx].dptr = &dma_helper;
    ++jidx;
  }
  for (int w = 0; w < nw; ++w) {
    tasks[w]        = (gemv_i8_moe_route_task_t) { &ctx, w, nunits, nw, &sync };
    jobs[jidx].fptr = gemv_i8_moe_route_worker;
    jobs[jidx].dptr = &tasks[w];
    ++jidx;
  }
  int submitted = (total_jobs == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                      (worker_pool_enqueue_batch(NULL, jobs, (unsigned) total_jobs) == 0);
  if (!submitted) {
    dma_wait_for_idle();
    if (use_dual) {
      gemv_i8_dmstart_chain(desc1, ndesc1);
      dma_wait_for_idle();
      worker_pool_synctoken_jobdone(&sync);
    }
    for (int w = 0; w < nw; ++w) {
      gemv_i8_moe_route_worker(&tasks[w], 0);
    }
    worker_pool_synctoken_wait(&sync);
    return 0;
  }
  dma_wait_for_idle();
  worker_pool_synctoken_wait(&sync);
  return 0;
}

int hmx_matmulq4block_gemv_i8_moe_route(uint8_t *dst, const uint8_t *const *xs, const uint8_t *const *weights,
                                        const uint8_t *const *biases, const uint16_t *route_w_bits, int nexp, int K,
                                        int N, int scale_block_num, int scale_asymmetric) {
  return gemv_i8_moe_route_impl(dst, 1, NULL, xs, weights, biases, route_w_bits, nexp, K, N, scale_block_num,
                                scale_asymmetric);
}

int hmx_matmulq4block_gemv_i8_moe_route_batch(uint8_t *dst, int dst_tokens, const int32_t *dst_toks,
                                              const uint8_t *const *xs, const uint8_t *const *weights,
                                              const uint8_t *const *biases, const uint16_t *route_w_bits, int nexp,
                                              int K, int N, int scale_block_num, int scale_asymmetric) {
  if (dst_tokens <= 0 || dst_toks == NULL) {
    return -1;
  }
  return gemv_i8_moe_route_impl(dst, dst_tokens, dst_toks, xs, weights, biases, route_w_bits, nexp, K, N,
                                scale_block_num, scale_asymmetric);
}

// ---- Multi-expert MoE prefill M=1 batch SwiGLU (per-expert input row, 2-engine Dual-DMA) ----

typedef struct {
  int                  nexp;
  int                  np;
  int                  units_per_exp;
  int                  K;
  int                  kp;
  int                  nblk;
  int                  n_groups;
  int                  asym;
  int                  chunk_units;
  int                  src_packed;
  int                  src_stride;
  size_t               wt_stride;
  size_t               sw_stride;
  size_t               qa_stride;
  size_t               qscratch_stride;
  const uint8_t       *src_base;
  const int32_t       *src_rows;
  __fp16              *vtcm_row_tmp;
  int8_t              *vtcm_qa;
  HVX_Vector          *a_splat;
  HVX_Vector          *qasum_splat;
  uint8_t             *vtcm_qscr;
  const uint8_t       *vtcm_weight;
  const float         *vtcm_sw;
  const dma_desc_1d_t *wdesc_exp[GEMV_I8_MOE_MAX_EXPERTS];
  uint8_t             *outs[GEMV_I8_MOE_MAX_EXPERTS];
  const uint8_t       *biases[GEMV_I8_MOE_MAX_EXPERTS];
  float                sa[GEMV_I8_MOE_MAX_EXPERTS];
  volatile int         q_next;
  volatile int         act_ready[GEMV_I8_MOE_MAX_EXPERTS];
} gemv_i8_moe_swiglu_batch_ctx_t;

typedef struct {
  gemv_i8_moe_swiglu_batch_ctx_t *ctx;
  int                             u_start;
  int                             u_end;
  int                             u_step;
  worker_synctoken_t             *sync;
} gemv_i8_moe_swiglu_batch_task_t;

static void gemv_i8_moe_swiglu_batch_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_moe_swiglu_batch_task_t *t = (const gemv_i8_moe_swiglu_batch_task_t *) data;
  gemv_i8_moe_swiglu_batch_ctx_t        *c = t->ctx;

  for (;;) {
    const int e = __atomic_fetch_add(&c->q_next, 1, __ATOMIC_RELAXED);
    if (e >= c->nexp) {
      break;
    }
    const __fp16 *row_ptr;
    if (c->src_packed) {
      __fp16   *tmp     = c->vtcm_row_tmp + (size_t) e * c->K;
      const int n_packs = c->K >> 6;
      const int row     = c->src_rows[e];
      const int ms      = c->src_stride;
      for (int p = 0; p < n_packs; ++p) {
        const uint8_t *sp                            = c->src_base + ((size_t) p * ms + (size_t) row) * 128;
        vmem((HVX_Vector *) (tmp + (size_t) p * 64)) = vmemu((const HVX_Vector *) sp);
      }
      row_ptr = tmp;
    } else {
      row_ptr = (const __fp16 *) c->src_base + (size_t) c->src_rows[e] * c->src_stride;
    }
    int8_t     *qa_e = c->vtcm_qa + (size_t) e * c->qa_stride;
    HVX_Vector *as_e = c->a_splat + (size_t) e * c->n_groups;
    quantize_activation_row(row_ptr, c->K, qa_e, &c->sa[e]);
    build_act_splats(qa_e, c->n_groups, as_e);
    if (c->asym) {
      int32_t *qscr_e = (int32_t *) (c->vtcm_qscr + (size_t) e * c->qscratch_stride);
      build_block_act_splats(qa_e, c->K, c->nblk, qscr_e, c->qasum_splat + (size_t) e * c->nblk);
    }
    __atomic_store_n(&c->act_ready[e], 1, __ATOMIC_RELEASE);
  }

#if HTP_OPS_PWL_LEARNED8
  const HVX_Vector lut_idx   = *(const HVX_Vector *) htp_ops_silu_learned_index_lut;
  const HVX_Vector lut_slope = *(const HVX_Vector *) htp_ops_silu_learned_slope;
  const HVX_Vector lut_bias  = *(const HVX_Vector *) htp_ops_silu_learned_bias;
#else
  const HVX_Vector lut_idx = Q6_V_vzero(), lut_slope = Q6_V_vzero(), lut_bias = Q6_V_vzero();
#endif
  const int    upe       = c->units_per_exp;
  const int    cu        = c->chunk_units;
  const int    mid       = c->nexp / 2;
  const size_t wt_stride = c->wt_stride;
  const size_t sw_stride = c->sw_stride;
  for (int u_seq = t->u_start; u_seq < t->u_end; u_seq += t->u_step) {
    const int e_raw = u_seq / upe;
    const int lu    = u_seq - e_raw * upe;
    const int e     = (mid > 0 && e_raw < 2 * mid) ? ((e_raw & 1) ? (mid + (e_raw >> 1)) : (e_raw >> 1)) : e_raw;
    while (__atomic_load_n(&c->act_ready[e], __ATOMIC_ACQUIRE) == 0) {
      asm volatile("pause(#8)" ::: "memory");
    }
    wait_dma_desc_done(&c->wdesc_exp[e][lu / cu]);
    const int         u     = e * upe + lu;
    const int         gtile = u * 4;
    const int         l0    = lu * 4;
    const uint8_t    *wb    = c->vtcm_weight + (size_t) gtile * wt_stride;
    const float      *sb    = c->vtcm_sw + (size_t) gtile * sw_stride;
    const HVX_Vector *a_e   = c->a_splat + (size_t) e * c->n_groups;
    const HVX_Vector *qa_e  = c->qasum_splat ? (c->qasum_splat + (size_t) e * c->nblk) : NULL;
    const float       sa    = c->sa[e];
    const uint8_t    *bias  = c->biases[e];
    HVX_Vector        pack0 =
      compute_2_oc_tiles_i8_hf(wb, wb + wt_stride, a_e, sb, sb + sw_stride, qa_e, c->kp, c->nblk, sa, c->asym);
    HVX_Vector pack1 = compute_2_oc_tiles_i8_hf(wb + 2 * wt_stride, wb + 3 * wt_stride, a_e, sb + 2 * sw_stride,
                                                sb + 3 * sw_stride, qa_e, c->kp, c->nblk, sa, c->asym);
    if (bias) {
      pack0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack0, vmemu((const __fp16 *) bias + (size_t) l0 * 32)));
      pack1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack1, vmemu((const __fp16 *) bias + (size_t) (l0 + 2) * 32)));
    }
    const HVX_VectorPair gu    = Q6_W_vdeal_VVR(pack1, pack0, -2);
    const HVX_Vector     gates = Q6_V_lo_W(gu);
    const HVX_Vector     ups   = Q6_V_hi_W(gu);
    const HVX_Vector     out_v = Q6_Vhf_equals_Vqf16(
      Q6_Vqf16_vmpy_VhfVhf(ups, htp_ops_silu_pwl_fp16_vec_preloaded(gates, lut_idx, lut_slope, lut_bias)));
    vmemu(c->outs[e] + (size_t) lu * 128) = out_v;
  }
  worker_pool_synctoken_jobdone(t->sync);
}

int hmx_matmulq4block_gemv_i8_moe_swiglu_batch(uint8_t *const *outs, const uint8_t *const *weights,
                                               const uint8_t *const *biases, const uint8_t *src_base,
                                               const int32_t *src_rows, int src_packed, int src_stride, int nexp, int K,
                                               int N, int scale_block_num, int scale_asymmetric) {
  if (nexp < 1 || nexp > GEMV_I8_MOE_MAX_EXPERTS || src_base == NULL || src_rows == NULL || (K % 64) != 0 ||
      (N % 128) != 0 || scale_block_num <= 0) {
    return -1;
  }
  const int kp   = K / 32;
  const int np   = N / 32;
  const int nblk = scale_block_num;
  const int asym = scale_asymmetric ? 1 : 0;
  if ((kp % nblk) != 0) {
    return -1;
  }
  const int    units_per_exp     = np / 4;
  const int    total_units       = nexp * units_per_exp;
  const int    total_np          = nexp * np;
  const size_t weight_tile_bytes = (size_t) 512 * kp;
  const size_t sw_bytes_per_oc   = (size_t) nblk * 128;
  const int    n_groups          = K / 4;
  const size_t row_tmp_bytes     = src_packed ? (size_t) nexp * (size_t) K * sizeof(__fp16) : 0;
  const size_t qa_stride         = ((size_t) K + 127) & ~(size_t) 127;
  const size_t qasum_bytes       = asym ? (size_t) nexp * nblk * sizeof(HVX_Vector) : 0;
  const size_t qscratch_stride   = asym ? (((size_t) (32 + nblk) * sizeof(int32_t) + 127) & ~(size_t) 127) : 0;
  const size_t qscratch_bytes    = (size_t) nexp * qscratch_stride;
  const size_t need = row_tmp_bytes + (size_t) nexp * qa_stride + (size_t) nexp * n_groups * sizeof(HVX_Vector) +
                      qasum_bytes + qscratch_bytes + (size_t) total_np * (weight_tile_bytes + sw_bytes_per_oc) + 4096;
  if (need > vtcm_manager_get_vtcm_size()) {
    return -1;
  }

  uint8_t    *vtcm         = (uint8_t *) vtcm_manager_get_vtcm_base();
  __fp16     *vtcm_row_tmp = src_packed ? (__fp16 *) vtcm_seq_alloc(&vtcm, row_tmp_bytes) : NULL;
  int8_t     *vtcm_qa      = (int8_t *) vtcm_seq_alloc(&vtcm, (size_t) nexp * qa_stride);
  HVX_Vector *vtcm_asplat  = (HVX_Vector *) vtcm_seq_alloc(&vtcm, (size_t) nexp * n_groups * sizeof(HVX_Vector));
  HVX_Vector *vtcm_qasum   = asym ? (HVX_Vector *) vtcm_seq_alloc(&vtcm, qasum_bytes) : NULL;
  uint8_t    *vtcm_qscr    = asym ? (uint8_t *) vtcm_seq_alloc(&vtcm, qscratch_bytes) : NULL;
  float      *vtcm_sw      = (float *) vtcm_seq_alloc(&vtcm, (size_t) total_np * sw_bytes_per_oc);
  uint8_t    *vtcm_weight  = (uint8_t *) vtcm_seq_alloc(&vtcm, (size_t) total_np * weight_tile_bytes);

  int nworkers = (int) g_max_num_workers;
  if (nworkers < 1) {
    nworkers = 1;
  }
  if (nworkers > GEMV_I8_MAX_WORKERS) {
    nworkers = GEMV_I8_MAX_WORKERS;
  }
  const int use_dual = (nexp >= 2 && nworkers >= 4);
  const int nwmax    = use_dual ? (nworkers - 2) : (nworkers > 1 ? nworkers - 1 : 1);
  const int nw       = nwmax > total_units ? total_units : nwmax;

  enum { kMaxChunksPerExp = 4, kMaxDescs = GEMV_I8_MOE_MAX_EXPERTS * (kMaxChunksPerExp + 1) };

  int chunk_units = (units_per_exp + kMaxChunksPerExp - 1) / kMaxChunksPerExp;
  if (chunk_units < 2 && units_per_exp >= 4) {
    chunk_units = 2;
  }
  if (chunk_units < 1) {
    chunk_units = 1;
  }

  const int                      mid = use_dual ? (nexp / 2) : nexp;
  _Alignas(64) dma_desc_1d_t     desc0[kMaxDescs];
  _Alignas(64) dma_desc_1d_t     desc1[kMaxDescs / 2 + 8];
  int                            ndesc0 = 0;
  int                            ndesc1 = 0;
  gemv_i8_moe_swiglu_batch_ctx_t ctx;
  ctx.nexp            = nexp;
  ctx.np              = np;
  ctx.units_per_exp   = units_per_exp;
  ctx.K               = K;
  ctx.kp              = kp;
  ctx.nblk            = nblk;
  ctx.n_groups        = n_groups;
  ctx.asym            = asym;
  ctx.chunk_units     = chunk_units;
  ctx.src_packed      = src_packed;
  ctx.src_stride      = src_stride;
  ctx.wt_stride       = weight_tile_bytes;
  ctx.sw_stride       = (size_t) nblk * 32;
  ctx.qa_stride       = qa_stride;
  ctx.qscratch_stride = qscratch_stride;
  ctx.src_base        = src_base;
  ctx.src_rows        = src_rows;
  ctx.vtcm_row_tmp    = vtcm_row_tmp;
  ctx.vtcm_qa         = vtcm_qa;
  ctx.a_splat         = vtcm_asplat;
  ctx.qasum_splat     = vtcm_qasum;
  ctx.vtcm_qscr       = vtcm_qscr;
  ctx.vtcm_weight     = vtcm_weight;
  ctx.vtcm_sw         = vtcm_sw;
  ctx.q_next          = 0;
  for (int e = 0; e < nexp; ++e) {
    dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
    int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
    gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) np * weight_tile_bytes,
                    (uint8_t *) vtcm_sw + (size_t) (e * np) * sw_bytes_per_oc, (size_t) np * sw_bytes_per_oc, NULL);
    ctx.wdesc_exp[e] = &arr[*nd];
    ctx.outs[e]      = outs[e];
    ctx.biases[e]    = biases ? biases[e] : NULL;
    ctx.sa[e]        = 1.0f;
    ctx.act_ready[e] = 0;
    for (int u0 = 0; u0 < units_per_exp; u0 += chunk_units) {
      const int cnt = u0 + chunk_units < units_per_exp ? chunk_units : units_per_exp - u0;
      gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) (u0 * 4) * weight_tile_bytes,
                      vtcm_weight + (size_t) (e * np + u0 * 4) * weight_tile_bytes,
                      (size_t) (cnt * 4) * weight_tile_bytes, NULL);
    }
  }
  for (int i = 0; i + 1 < ndesc0; ++i) {
    desc0[i].next = (uint32_t) (uintptr_t) &desc0[i + 1];
  }
  for (int i = 0; i + 1 < ndesc1; ++i) {
    desc1[i].next = (uint32_t) (uintptr_t) &desc1[i + 1];
  }
  gemv_i8_dmstart_chain(desc0, ndesc0);
  g_gemv_act_cache.base = NULL;

  const int          total_jobs = nw + (use_dual ? 1 : 0);
  worker_synctoken_t sync;
  worker_pool_synctoken_init(&sync, (unsigned) total_jobs);
  gemv_i8_dma_helper_t            dma_helper = { desc1, ndesc1, &sync };
  gemv_i8_moe_swiglu_batch_task_t tasks[GEMV_I8_MAX_WORKERS];
  worker_pool_job_t               jobs[GEMV_I8_MAX_WORKERS + 1];
  int                             jidx = 0;
  if (use_dual) {
    jobs[jidx].fptr = gemv_i8_dma_helper_worker;
    jobs[jidx].dptr = &dma_helper;
    ++jidx;
  }
  for (int w = 0; w < nw; ++w) {
    tasks[w]        = (gemv_i8_moe_swiglu_batch_task_t) { &ctx, w, total_units, nw, &sync };
    jobs[jidx].fptr = gemv_i8_moe_swiglu_batch_worker;
    jobs[jidx].dptr = &tasks[w];
    ++jidx;
  }
  int submitted = (total_jobs == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                      (worker_pool_enqueue_batch(NULL, jobs, (unsigned) total_jobs) == 0);
  if (!submitted) {
    dma_wait_for_idle();
    if (use_dual) {
      gemv_i8_dmstart_chain(desc1, ndesc1);
      dma_wait_for_idle();
      worker_pool_synctoken_jobdone(&sync);
    }
    for (int w = 0; w < nw; ++w) {
      gemv_i8_moe_swiglu_batch_worker(&tasks[w], 0);
    }
    worker_pool_synctoken_wait(&sync);
    return 0;
  }
  dma_wait_for_idle();
  worker_pool_synctoken_wait(&sync);
  return 0;
}

// ---- Multi-row batched MoE VRMPY INT8 (1 <= m <= M_MAX per expert, 2-engine Dual-DMA) ----
//
// 2x4 and 2x2 micro-kernels: read each 512B INT4 weight tile ONCE for 4 (or 2) rows AND read
// each activation splat vector ONCE across 2 output-channel tiles (10 VTCM loads per 16 vrmpyacc,
// 1.8x lower VTCM load pressure than 1x4). Zero INT4 -> FP16 dequantization, zero HMX launch
// overhead, and up to 16 experts batched in a single Dual-DMA VTCM launch.

static inline void compute_2_oc_tiles_4rows_i8_hf(const uint8_t *wtile0, const uint8_t *wtile1, const HVX_Vector *a0,
                                                  const HVX_Vector *a1, const HVX_Vector *a2, const HVX_Vector *a3,
                                                  const float *sw0, const float *sw1, const HVX_Vector *q0,
                                                  const HVX_Vector *q1, const HVX_Vector *q2, const HVX_Vector *q3,
                                                  int kp, int nblk, float sa0, float sa1, float sa2, float sa3,
                                                  int asym, HVX_Vector out_hf[4]) {
  const int        ktpb     = kp / nblk;
  const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3C00);
  HVX_Vector       out0_0 = Q6_V_vzero(), out0_1 = Q6_V_vzero(), out0_2 = Q6_V_vzero(), out0_3 = Q6_V_vzero();
  HVX_Vector       out1_0 = Q6_V_vzero(), out1_1 = Q6_V_vzero(), out1_2 = Q6_V_vzero(), out1_3 = Q6_V_vzero();
  for (int b = 0; b < nblk; ++b) {
    HVX_Vector acc0_0 = Q6_V_vzero(), acc0_1 = Q6_V_vzero(), acc0_2 = Q6_V_vzero(), acc0_3 = Q6_V_vzero();
    HVX_Vector acc1_0 = Q6_V_vzero(), acc1_1 = Q6_V_vzero(), acc1_2 = Q6_V_vzero(), acc1_3 = Q6_V_vzero();
    const int  kt0 = b * ktpb;
    for (int ktl = 0; ktl < ktpb; ++ktl) {
      const int         kt   = kt0 + ktl;
      const uint8_t    *wt0  = wtile0 + (size_t) kt * 512;
      const uint8_t    *wt1  = wtile1 + (size_t) kt * 512;
      const HVX_Vector *asp0 = a0 + kt * 8;
      const HVX_Vector *asp1 = a1 + kt * 8;
      const HVX_Vector *asp2 = a2 + kt * 8;
      const HVX_Vector *asp3 = a3 + kt * 8;
      for (int l = 0; l < 4; ++l) {
        const HVX_Vector     al0 = asp0[2 * l];
        const HVX_Vector     al1 = asp1[2 * l];
        const HVX_Vector     al2 = asp2[2 * l];
        const HVX_Vector     al3 = asp3[2 * l];
        const HVX_VectorPair wv0 = unpack_vrmpy_weight_128(vmem(wt0 + l * 128));
        const HVX_Vector     w0l = Q6_V_lo_W(wv0);
        const HVX_Vector     w0h = Q6_V_hi_W(wv0);
        acc0_0                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_0, w0l, al0);
        acc0_1                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_1, w0l, al1);
        acc0_2                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_2, w0l, al2);
        acc0_3                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_3, w0l, al3);
        const HVX_VectorPair wv1 = unpack_vrmpy_weight_128(vmem(wt1 + l * 128));
        const HVX_Vector     w1l = Q6_V_lo_W(wv1);
        const HVX_Vector     w1h = Q6_V_hi_W(wv1);
        acc1_0                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_0, w1l, al0);
        acc1_1                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_1, w1l, al1);
        acc1_2                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_2, w1l, al2);
        acc1_3                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_3, w1l, al3);
        const HVX_Vector ah0     = asp0[2 * l + 1];
        const HVX_Vector ah1     = asp1[2 * l + 1];
        const HVX_Vector ah2     = asp2[2 * l + 1];
        const HVX_Vector ah3     = asp3[2 * l + 1];
        acc0_0                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_0, w0h, ah0);
        acc0_1                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_1, w0h, ah1);
        acc0_2                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_2, w0h, ah2);
        acc0_3                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_3, w0h, ah3);
        acc1_0                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_0, w1h, ah0);
        acc1_1                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_1, w1h, ah1);
        acc1_2                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_2, w1h, ah2);
        acc1_3                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_3, w1h, ah3);
      }
    }
    HVX_Vector sw_sf0 = vmem(sw0 + (size_t) b * 32);
    HVX_Vector sw_sf1 = vmem(sw1 + (size_t) b * 32);
    HVX_Vector qb_sf0 = Q6_V_vzero();
    HVX_Vector qb_sf1 = Q6_V_vzero();
    if (asym) {
      const HVX_VectorPair w0 = Q6_Wqf32_vmpy_VhfVhf(sw_sf0, v_one_hf);
      const HVX_VectorPair w1 = Q6_Wqf32_vmpy_VhfVhf(sw_sf1, v_one_hf);
      sw_sf0                  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w0));
      qb_sf0                  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w0));
      sw_sf1                  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w1));
      qb_sf1                  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w1));
    }
    HVX_Vector p0_0 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc0_0), sw_sf0);
    HVX_Vector p0_1 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc0_1), sw_sf0);
    HVX_Vector p0_2 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc0_2), sw_sf0);
    HVX_Vector p0_3 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc0_3), sw_sf0);
    HVX_Vector p1_0 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc1_0), sw_sf1);
    HVX_Vector p1_1 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc1_1), sw_sf1);
    HVX_Vector p1_2 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc1_2), sw_sf1);
    HVX_Vector p1_3 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc1_3), sw_sf1);
    if (asym) {
      const HVX_Vector qa0 = q0[b], qa1 = q1[b], qa2 = q2[b], qa3 = q3[b];
      p0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(p0_0, Q6_Vqf32_vmpy_VsfVsf(qb_sf0, qa0));
      p0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(p0_1, Q6_Vqf32_vmpy_VsfVsf(qb_sf0, qa1));
      p0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(p0_2, Q6_Vqf32_vmpy_VsfVsf(qb_sf0, qa2));
      p0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(p0_3, Q6_Vqf32_vmpy_VsfVsf(qb_sf0, qa3));
      p1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(p1_0, Q6_Vqf32_vmpy_VsfVsf(qb_sf1, qa0));
      p1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(p1_1, Q6_Vqf32_vmpy_VsfVsf(qb_sf1, qa1));
      p1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(p1_2, Q6_Vqf32_vmpy_VsfVsf(qb_sf1, qa2));
      p1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(p1_3, Q6_Vqf32_vmpy_VsfVsf(qb_sf1, qa3));
    }
    out0_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0_0, out0_0));
    out0_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0_1, out0_1));
    out0_2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0_2, out0_2));
    out0_3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0_3, out0_3));
    out1_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1_0, out1_0));
    out1_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1_1, out1_1));
    out1_2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1_2, out1_2));
    out1_3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1_3, out1_3));
  }
  const HVX_Vector vsa0 = Q6_V_vsplat_R(*(const uint32_t *) &sa0);
  const HVX_Vector vsa1 = Q6_V_vsplat_R(*(const uint32_t *) &sa1);
  const HVX_Vector vsa2 = Q6_V_vsplat_R(*(const uint32_t *) &sa2);
  const HVX_Vector vsa3 = Q6_V_vsplat_R(*(const uint32_t *) &sa3);
  out_hf[0]             = sf32_to_hf_pair(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out0_0, vsa0)),
                                          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out1_0, vsa0)));
  out_hf[1]             = sf32_to_hf_pair(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out0_1, vsa1)),
                                          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out1_1, vsa1)));
  out_hf[2]             = sf32_to_hf_pair(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out0_2, vsa2)),
                                          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out1_2, vsa2)));
  out_hf[3]             = sf32_to_hf_pair(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out0_3, vsa3)),
                                          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out1_3, vsa3)));
}

static inline void compute_2_oc_tiles_2rows_i8_hf(const uint8_t *wtile0, const uint8_t *wtile1, const HVX_Vector *a0,
                                                  const HVX_Vector *a1, const float *sw0, const float *sw1,
                                                  const HVX_Vector *q0, const HVX_Vector *q1, int kp, int nblk,
                                                  float sa0, float sa1, int asym, HVX_Vector out_hf[2]) {
  const int        ktpb     = kp / nblk;
  const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3C00);
  HVX_Vector       out0_0 = Q6_V_vzero(), out0_1 = Q6_V_vzero();
  HVX_Vector       out1_0 = Q6_V_vzero(), out1_1 = Q6_V_vzero();
  for (int b = 0; b < nblk; ++b) {
    HVX_Vector acc0_0 = Q6_V_vzero(), acc0_1 = Q6_V_vzero();
    HVX_Vector acc1_0 = Q6_V_vzero(), acc1_1 = Q6_V_vzero();
    const int  kt0 = b * ktpb;
    for (int ktl = 0; ktl < ktpb; ++ktl) {
      const int         kt   = kt0 + ktl;
      const uint8_t    *wt0  = wtile0 + (size_t) kt * 512;
      const uint8_t    *wt1  = wtile1 + (size_t) kt * 512;
      const HVX_Vector *asp0 = a0 + kt * 8;
      const HVX_Vector *asp1 = a1 + kt * 8;
      for (int l = 0; l < 4; ++l) {
        const HVX_Vector     al0 = asp0[2 * l];
        const HVX_Vector     al1 = asp1[2 * l];
        const HVX_Vector     ah0 = asp0[2 * l + 1];
        const HVX_Vector     ah1 = asp1[2 * l + 1];
        const HVX_VectorPair wv0 = unpack_vrmpy_weight_128(vmem(wt0 + l * 128));
        const HVX_Vector     w0l = Q6_V_lo_W(wv0);
        const HVX_Vector     w0h = Q6_V_hi_W(wv0);
        acc0_0                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_0, w0l, al0);
        acc0_1                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_1, w0l, al1);
        acc0_0                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_0, w0h, ah0);
        acc0_1                   = Q6_Vw_vrmpyacc_VwVbVb(acc0_1, w0h, ah1);
        const HVX_VectorPair wv1 = unpack_vrmpy_weight_128(vmem(wt1 + l * 128));
        const HVX_Vector     w1l = Q6_V_lo_W(wv1);
        const HVX_Vector     w1h = Q6_V_hi_W(wv1);
        acc1_0                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_0, w1l, al0);
        acc1_1                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_1, w1l, al1);
        acc1_0                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_0, w1h, ah0);
        acc1_1                   = Q6_Vw_vrmpyacc_VwVbVb(acc1_1, w1h, ah1);
      }
    }
    HVX_Vector sw_sf0 = vmem(sw0 + (size_t) b * 32);
    HVX_Vector sw_sf1 = vmem(sw1 + (size_t) b * 32);
    HVX_Vector qb_sf0 = Q6_V_vzero();
    HVX_Vector qb_sf1 = Q6_V_vzero();
    if (asym) {
      const HVX_VectorPair w0 = Q6_Wqf32_vmpy_VhfVhf(sw_sf0, v_one_hf);
      const HVX_VectorPair w1 = Q6_Wqf32_vmpy_VhfVhf(sw_sf1, v_one_hf);
      sw_sf0                  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w0));
      qb_sf0                  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w0));
      sw_sf1                  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(w1));
      qb_sf1                  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(w1));
    }
    HVX_Vector p0_0 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc0_0), sw_sf0);
    HVX_Vector p0_1 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc0_1), sw_sf0);
    HVX_Vector p1_0 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc1_0), sw_sf1);
    HVX_Vector p1_1 = Q6_Vqf32_vmpy_VsfVsf(sf_from_w(acc1_1), sw_sf1);
    if (asym) {
      const HVX_Vector qa0 = q0[b], qa1 = q1[b];
      p0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(p0_0, Q6_Vqf32_vmpy_VsfVsf(qb_sf0, qa0));
      p0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(p0_1, Q6_Vqf32_vmpy_VsfVsf(qb_sf0, qa1));
      p1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(p1_0, Q6_Vqf32_vmpy_VsfVsf(qb_sf1, qa0));
      p1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(p1_1, Q6_Vqf32_vmpy_VsfVsf(qb_sf1, qa1));
    }
    out0_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0_0, out0_0));
    out0_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0_1, out0_1));
    out1_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1_0, out1_0));
    out1_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1_1, out1_1));
  }
  const HVX_Vector vsa0 = Q6_V_vsplat_R(*(const uint32_t *) &sa0);
  const HVX_Vector vsa1 = Q6_V_vsplat_R(*(const uint32_t *) &sa1);
  out_hf[0]             = sf32_to_hf_pair(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out0_0, vsa0)),
                                          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out1_0, vsa0)));
  out_hf[1]             = sf32_to_hf_pair(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out0_1, vsa1)),
                                          Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(out1_1, vsa1)));
}

typedef struct {
  int                  nexp;
  int                  mid;
  int                  total_rows;
  int                  np;
  int                  units_per_exp;
  int                  K;
  int                  kp;
  int                  nblk;
  int                  n_groups;
  int                  asym;
  int                  chunk_units;
  int                  src_packed;
  int                  src_stride;
  size_t               wt_stride;
  size_t               sw_stride;
  size_t               qa_stride;
  size_t               qscratch_stride;
  size_t               mid_row_bytes;
  uint8_t             *mid_base;
  const uint8_t       *src_base;
  const int32_t       *src_rows;
  __fp16              *vtcm_row_tmp;
  int8_t              *vtcm_qa;
  HVX_Vector          *a_splat;
  HVX_Vector          *qasum_splat;
  uint8_t             *vtcm_qscr;
  const uint8_t       *vtcm_weight;
  const float         *vtcm_sw;
  const dma_desc_1d_t *wdesc_exp[GEMV_I8_MOE_MAX_EXPERTS];
  const uint8_t       *biases[GEMV_I8_MOE_MAX_EXPERTS];
  int32_t              row_off[GEMV_I8_MOE_MAX_EXPERTS];
  int32_t              row_cnt[GEMV_I8_MOE_MAX_EXPERTS];
  uint8_t              row_exp[GEMV_I8_MOE_MAX_BATCH_ROWS];
  float                sa[GEMV_I8_MOE_MAX_BATCH_ROWS];
  volatile int         q_next;
  volatile int         u_next;
  volatile int         exp_rows_done[GEMV_I8_MOE_MAX_EXPERTS];
  volatile int         act_ready[GEMV_I8_MOE_MAX_EXPERTS];
} gemv_i8_moe_swiglu_m_batch_ctx_t;

typedef struct {
  gemv_i8_moe_swiglu_m_batch_ctx_t *ctx;
  int                               wid;
  worker_synctoken_t               *sync;
} gemv_i8_moe_swiglu_m_batch_task_t;

typedef struct {
  gemv_i8_moe_swiglu_m_batch_ctx_t *ctx;
  dma_desc_1d_t                    *desc;
  int                               ndesc;
  worker_synctoken_t               *sync;
} gemv_i8_moe_swiglu_m_dma_task_t;

static struct {
  _Alignas(64) dma_desc_1d_t desc0[GEMV_I8_MOE_MAX_EXPERTS * 5];
  _Alignas(64) dma_desc_1d_t desc1[GEMV_I8_MOE_MAX_EXPERTS * 3 + 8];
  gemv_i8_moe_swiglu_m_batch_ctx_t swiglu_ctx;
} g_moe_swiglu_mbatch_scratch;

static void gemv_i8_moe_swiglu_m_compute_loop(gemv_i8_moe_swiglu_m_batch_ctx_t *c) {
#if HTP_OPS_PWL_LEARNED8
  const HVX_Vector lut_idx   = *(const HVX_Vector *) htp_ops_silu_learned_index_lut;
  const HVX_Vector lut_slope = *(const HVX_Vector *) htp_ops_silu_learned_slope;
  const HVX_Vector lut_bias  = *(const HVX_Vector *) htp_ops_silu_learned_bias;
#else
  const HVX_Vector lut_idx = Q6_V_vzero(), lut_slope = Q6_V_vzero(), lut_bias = Q6_V_vzero();
#endif
  const int    upe         = c->units_per_exp;
  const int    total_units = c->nexp * upe;
  const int    cu          = c->chunk_units;
  const int    mid         = c->mid;
  const size_t wt_stride   = c->wt_stride;
  const size_t sw_stride   = c->sw_stride;
  const int    kp          = c->kp;
  const int    nblk        = c->nblk;
  const int    ng          = c->n_groups;
  const int    asym        = c->asym;
  for (;;) {
    const int u_seq = __atomic_fetch_add(&c->u_next, 1, __ATOMIC_RELAXED);
    if (u_seq >= total_units) {
      break;
    }
    const int e_raw = u_seq / upe;
    const int lu    = u_seq - e_raw * upe;
    const int e     = (mid > 0 && e_raw < 2 * mid) ? ((e_raw & 1) ? (mid + (e_raw >> 1)) : (e_raw >> 1)) : e_raw;
    while (__atomic_load_n(&c->act_ready[e], __ATOMIC_ACQUIRE) == 0) {
      asm volatile("pause(#8)" ::: "memory");
    }
    wait_dma_desc_done(&c->wdesc_exp[e][lu / cu]);
    const int        u     = e * upe + lu;
    const int        gtile = u * 4;
    const int        l0    = lu * 4;
    const uint8_t   *wb0   = c->vtcm_weight + (size_t) gtile * wt_stride;
    const uint8_t   *wb1   = wb0 + wt_stride;
    const uint8_t   *wb2   = wb1 + wt_stride;
    const uint8_t   *wb3   = wb2 + wt_stride;
    const float     *sb0   = c->vtcm_sw + (size_t) gtile * sw_stride;
    const float     *sb1   = sb0 + sw_stride;
    const float     *sb2   = sb1 + sw_stride;
    const float     *sb3   = sb2 + sw_stride;
    const uint8_t   *bias  = c->biases[e];
    const HVX_Vector vb0   = bias ? vmemu((const __fp16 *) bias + (size_t) l0 * 32) : Q6_V_vzero();
    const HVX_Vector vb1   = bias ? vmemu((const __fp16 *) bias + (size_t) (l0 + 2) * 32) : Q6_V_vzero();
    const int        r0    = c->row_off[e];
    const int        m_e   = c->row_cnt[e];
    int              ri    = 0;
    for (; ri + 4 <= m_e; ri += 4) {
      const int         rr  = r0 + ri;
      const HVX_Vector *a0  = c->a_splat + (size_t) rr * ng;
      const HVX_Vector *a1  = a0 + ng;
      const HVX_Vector *a2  = a1 + ng;
      const HVX_Vector *a3  = a2 + ng;
      const HVX_Vector *q0  = c->qasum_splat ? (c->qasum_splat + (size_t) rr * nblk) : NULL;
      const HVX_Vector *q1  = q0 ? (q0 + nblk) : NULL;
      const HVX_Vector *q2  = q1 ? (q1 + nblk) : NULL;
      const HVX_Vector *q3  = q2 ? (q2 + nblk) : NULL;
      const float       sa0 = c->sa[rr], sa1 = c->sa[rr + 1], sa2 = c->sa[rr + 2], sa3 = c->sa[rr + 3];
      HVX_Vector        p0[4], p1[4];
      compute_2_oc_tiles_4rows_i8_hf(wb0, wb1, a0, a1, a2, a3, sb0, sb1, q0, q1, q2, q3, kp, nblk, sa0, sa1, sa2, sa3,
                                     asym, p0);
      compute_2_oc_tiles_4rows_i8_hf(wb2, wb3, a0, a1, a2, a3, sb2, sb3, q0, q1, q2, q3, kp, nblk, sa0, sa1, sa2, sa3,
                                     asym, p1);
      for (int j = 0; j < 4; ++j) {
        HVX_Vector pack0 = p0[j];
        HVX_Vector pack1 = p1[j];
        if (bias) {
          pack0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack0, vb0));
          pack1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack1, vb1));
        }
        const HVX_VectorPair gu = Q6_W_vdeal_VVR(pack1, pack0, -2);
        const HVX_Vector     ov = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
          Q6_V_hi_W(gu), htp_ops_silu_pwl_fp16_vec_preloaded(Q6_V_lo_W(gu), lut_idx, lut_slope, lut_bias)));
        vmemu(c->mid_base + (size_t) (rr + j) * c->mid_row_bytes + (size_t) lu * 128) = ov;
      }
    }
    if (ri + 2 <= m_e) {
      const int         rr  = r0 + ri;
      const HVX_Vector *a0  = c->a_splat + (size_t) rr * ng;
      const HVX_Vector *a1  = a0 + ng;
      const HVX_Vector *q0  = c->qasum_splat ? (c->qasum_splat + (size_t) rr * nblk) : NULL;
      const HVX_Vector *q1  = q0 ? (q0 + nblk) : NULL;
      const float       sa0 = c->sa[rr], sa1 = c->sa[rr + 1];
      HVX_Vector        p0[2], p1[2];
      compute_2_oc_tiles_2rows_i8_hf(wb0, wb1, a0, a1, sb0, sb1, q0, q1, kp, nblk, sa0, sa1, asym, p0);
      compute_2_oc_tiles_2rows_i8_hf(wb2, wb3, a0, a1, sb2, sb3, q0, q1, kp, nblk, sa0, sa1, asym, p1);
      for (int j = 0; j < 2; ++j) {
        HVX_Vector pack0 = p0[j];
        HVX_Vector pack1 = p1[j];
        if (bias) {
          pack0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack0, vb0));
          pack1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack1, vb1));
        }
        const HVX_VectorPair gu = Q6_W_vdeal_VVR(pack1, pack0, -2);
        const HVX_Vector     ov = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
          Q6_V_hi_W(gu), htp_ops_silu_pwl_fp16_vec_preloaded(Q6_V_lo_W(gu), lut_idx, lut_slope, lut_bias)));
        vmemu(c->mid_base + (size_t) (rr + j) * c->mid_row_bytes + (size_t) lu * 128) = ov;
      }
      ri += 2;
    }
    if (ri < m_e) {
      const int         rr    = r0 + ri;
      const HVX_Vector *a_r   = c->a_splat + (size_t) rr * ng;
      const HVX_Vector *qa_r  = c->qasum_splat ? (c->qasum_splat + (size_t) rr * nblk) : NULL;
      const float       sa    = c->sa[rr];
      HVX_Vector        pack0 = compute_2_oc_tiles_i8_hf(wb0, wb1, a_r, sb0, sb1, qa_r, kp, nblk, sa, asym);
      HVX_Vector        pack1 = compute_2_oc_tiles_i8_hf(wb2, wb3, a_r, sb2, sb3, qa_r, kp, nblk, sa, asym);
      if (bias) {
        pack0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack0, vb0));
        pack1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack1, vb1));
      }
      const HVX_VectorPair gu = Q6_W_vdeal_VVR(pack1, pack0, -2);
      const HVX_Vector     ov = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
        Q6_V_hi_W(gu), htp_ops_silu_pwl_fp16_vec_preloaded(Q6_V_lo_W(gu), lut_idx, lut_slope, lut_bias)));
      vmemu(c->mid_base + (size_t) rr * c->mid_row_bytes + (size_t) lu * 128) = ov;
    }
  }
}

static void gemv_i8_moe_swiglu_m_dma_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_moe_swiglu_m_dma_task_t *t = (const gemv_i8_moe_swiglu_m_dma_task_t *) data;
  gemv_i8_dmstart_chain(t->desc, t->ndesc);
  dma_wait_for_idle();
  gemv_i8_moe_swiglu_m_compute_loop(t->ctx);
  worker_pool_synctoken_jobdone(t->sync);
}

static void gemv_i8_moe_swiglu_m_batch_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_moe_swiglu_m_batch_task_t *t = (const gemv_i8_moe_swiglu_m_batch_task_t *) data;
  gemv_i8_moe_swiglu_m_batch_ctx_t        *c = t->ctx;

  for (;;) {
    const int r = __atomic_fetch_add(&c->q_next, 1, __ATOMIC_RELAXED);
    if (r >= c->total_rows) {
      break;
    }
    const __fp16 *row_ptr;
    if (c->src_packed) {
      __fp16   *tmp     = c->vtcm_row_tmp + (size_t) t->wid * c->K;
      const int n_packs = c->K >> 6;
      const int srow    = c->src_rows[r];
      const int ms      = c->src_stride;
      for (int p = 0; p < n_packs; ++p) {
        const uint8_t *sp                            = c->src_base + ((size_t) p * ms + (size_t) srow) * 128;
        vmem((HVX_Vector *) (tmp + (size_t) p * 64)) = vmemu((const HVX_Vector *) sp);
      }
      row_ptr = tmp;
    } else {
      row_ptr = (const __fp16 *) c->src_base + (size_t) c->src_rows[r] * c->src_stride;
    }
    int8_t     *qa_r = c->vtcm_qa + (size_t) r * c->qa_stride;
    HVX_Vector *as_r = c->a_splat + (size_t) r * c->n_groups;
    quantize_activation_row(row_ptr, c->K, qa_r, &c->sa[r]);
    build_act_splats(qa_r, c->n_groups, as_r);
    if (c->asym) {
      int32_t *qscr = (int32_t *) (c->vtcm_qscr + (size_t) t->wid * c->qscratch_stride);
      build_block_act_splats(qa_r, c->K, c->nblk, qscr, c->qasum_splat + (size_t) r * c->nblk);
    }
    const int e = c->row_exp[r];
    if (__atomic_add_fetch(&c->exp_rows_done[e], 1, __ATOMIC_ACQ_REL) == c->row_cnt[e]) {
      __atomic_store_n(&c->act_ready[e], 1, __ATOMIC_RELEASE);
    }
  }

  gemv_i8_moe_swiglu_m_compute_loop(c);
  worker_pool_synctoken_jobdone(t->sync);
}

int hmx_matmulq4block_gemv_i8_moe_swiglu_m_batch(uint8_t *mid_base, const uint8_t *const *weights,
                                                 const uint8_t *const *biases, const int32_t *row_off,
                                                 const int32_t *row_cnt, const uint8_t *src_base,
                                                 const int32_t *src_rows, int src_packed, int src_stride, int nexp,
                                                 int total_rows, int K, int N, int scale_block_num,
                                                 int scale_asymmetric) {
  if (nexp < 1 || nexp > GEMV_I8_MOE_MAX_EXPERTS || total_rows < 1 || total_rows > GEMV_I8_MOE_MAX_BATCH_ROWS ||
      mid_base == NULL || src_base == NULL || src_rows == NULL || row_off == NULL || row_cnt == NULL || (K % 64) != 0 ||
      (N % 128) != 0 || scale_block_num <= 0) {
    return -1;
  }
  for (int e = 0; e < nexp; ++e) {
    if (row_cnt[e] <= 0 || row_off[e] < 0 || row_off[e] > total_rows - row_cnt[e]) {
      return -1;
    }
  }
  const int kp   = K / 32;
  const int np   = N / 32;
  const int nblk = scale_block_num;
  const int asym = scale_asymmetric ? 1 : 0;
  if ((kp % nblk) != 0) {
    return -1;
  }
  int nworkers = (int) g_max_num_workers;
  if (nworkers < 1) {
    nworkers = 1;
  }
  if (nworkers > GEMV_I8_MAX_WORKERS) {
    nworkers = GEMV_I8_MAX_WORKERS;
  }
  const int    use_dual          = (nexp >= 2 && nworkers >= 4);
  const int    nwmax             = use_dual ? (nworkers - 2) : (nworkers > 1 ? nworkers - 1 : 1);
  const int    units_per_exp     = np / 4;
  const int    total_units       = nexp * units_per_exp;
  const int    nw                = nwmax > total_units ? total_units : nwmax;
  const int    total_np          = nexp * np;
  const size_t weight_tile_bytes = (size_t) 512 * kp;
  const size_t sw_bytes_per_oc   = (size_t) nblk * 128;
  const int    n_groups          = K / 4;
  const size_t row_tmp_bytes     = src_packed ? (size_t) nw * (size_t) K * sizeof(__fp16) : 0;
  const size_t qa_stride         = ((size_t) K + 127) & ~(size_t) 127;
  const size_t qasum_bytes       = asym ? (size_t) total_rows * nblk * sizeof(HVX_Vector) : 0;
  const size_t qscratch_stride   = asym ? (((size_t) (32 + nblk) * sizeof(int32_t) + 127) & ~(size_t) 127) : 0;
  const size_t qscratch_bytes    = (size_t) nw * qscratch_stride;
  const size_t need              = row_tmp_bytes + (size_t) total_rows * qa_stride +
                                   (size_t) total_rows * n_groups * sizeof(HVX_Vector) + qasum_bytes + qscratch_bytes +
                                   (size_t) total_np * (weight_tile_bytes + sw_bytes_per_oc) + 4096;
  const size_t vtcm_total        = (size_t) vtcm_manager_get_vtcm_size();
  const size_t vtcm_safe         = vtcm_total > (128u << 10) ? (vtcm_total - (128u << 10)) : 0;
  if (need > vtcm_safe) {
    return -1;
  }

  uint8_t    *vtcm         = (uint8_t *) vtcm_manager_get_vtcm_base();
  __fp16     *vtcm_row_tmp = src_packed ? (__fp16 *) vtcm_seq_alloc(&vtcm, row_tmp_bytes) : NULL;
  int8_t     *vtcm_qa      = (int8_t *) vtcm_seq_alloc(&vtcm, (size_t) total_rows * qa_stride);
  HVX_Vector *vtcm_asplat  = (HVX_Vector *) vtcm_seq_alloc(&vtcm, (size_t) total_rows * n_groups * sizeof(HVX_Vector));
  HVX_Vector *vtcm_qasum   = asym ? (HVX_Vector *) vtcm_seq_alloc(&vtcm, qasum_bytes) : NULL;
  uint8_t    *vtcm_qscr    = asym ? (uint8_t *) vtcm_seq_alloc(&vtcm, qscratch_bytes) : NULL;
  float      *vtcm_sw      = (float *) vtcm_seq_alloc(&vtcm, (size_t) total_np * sw_bytes_per_oc);
  uint8_t    *vtcm_weight  = (uint8_t *) vtcm_seq_alloc(&vtcm, (size_t) total_np * weight_tile_bytes);

  enum { kMaxChunksPerExp = 4 };

  int chunk_units = (units_per_exp + kMaxChunksPerExp - 1) / kMaxChunksPerExp;
  if (chunk_units < 2 && units_per_exp >= 4) {
    chunk_units = 2;
  }
  if (chunk_units < 1) {
    chunk_units = 1;
  }

  const int                         mid    = use_dual ? (nexp / 2) : nexp;
  dma_desc_1d_t                    *desc0  = g_moe_swiglu_mbatch_scratch.desc0;
  dma_desc_1d_t                    *desc1  = g_moe_swiglu_mbatch_scratch.desc1;
  int                               ndesc0 = 0;
  int                               ndesc1 = 0;
  gemv_i8_moe_swiglu_m_batch_ctx_t *ctx    = &g_moe_swiglu_mbatch_scratch.swiglu_ctx;
  ctx->nexp                                = nexp;
  ctx->mid                                 = use_dual ? (nexp / 2) : 0;
  ctx->total_rows                          = total_rows;
  ctx->np                                  = np;
  ctx->units_per_exp                       = units_per_exp;
  ctx->K                                   = K;
  ctx->kp                                  = kp;
  ctx->nblk                                = nblk;
  ctx->n_groups                            = n_groups;
  ctx->asym                                = asym;
  ctx->chunk_units                         = chunk_units;
  ctx->src_packed                          = src_packed;
  ctx->src_stride                          = src_stride;
  ctx->wt_stride                           = weight_tile_bytes;
  ctx->sw_stride                           = (size_t) nblk * 32;
  ctx->qa_stride                           = qa_stride;
  ctx->qscratch_stride                     = qscratch_stride;
  ctx->mid_row_bytes                       = (size_t) (N / 2) * sizeof(__fp16);
  ctx->mid_base                            = mid_base;
  ctx->src_base                            = src_base;
  ctx->src_rows                            = src_rows;
  ctx->vtcm_row_tmp                        = vtcm_row_tmp;
  ctx->vtcm_qa                             = vtcm_qa;
  ctx->a_splat                             = vtcm_asplat;
  ctx->qasum_splat                         = vtcm_qasum;
  ctx->vtcm_qscr                           = vtcm_qscr;
  ctx->vtcm_weight                         = vtcm_weight;
  ctx->vtcm_sw                             = vtcm_sw;
  ctx->q_next                              = 0;
  ctx->u_next                              = 0;
  for (int e = 0; e < nexp; ++e) {
    dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
    int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
    gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) np * weight_tile_bytes,
                    (uint8_t *) vtcm_sw + (size_t) (e * np) * sw_bytes_per_oc, (size_t) np * sw_bytes_per_oc, NULL);
    ctx->wdesc_exp[e]     = &arr[*nd];
    ctx->biases[e]        = biases ? biases[e] : NULL;
    ctx->row_off[e]       = row_off[e];
    ctx->row_cnt[e]       = row_cnt[e];
    ctx->exp_rows_done[e] = 0;
    ctx->act_ready[e]     = 0;
    for (int j = 0; j < row_cnt[e]; ++j) {
      const int rr     = row_off[e] + j;
      ctx->row_exp[rr] = (uint8_t) e;
      ctx->sa[rr]      = 1.0f;
    }
    for (int u0 = 0; u0 < units_per_exp; u0 += chunk_units) {
      const int cnt = u0 + chunk_units < units_per_exp ? chunk_units : units_per_exp - u0;
      gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) (u0 * 4) * weight_tile_bytes,
                      vtcm_weight + (size_t) (e * np + u0 * 4) * weight_tile_bytes,
                      (size_t) (cnt * 4) * weight_tile_bytes, NULL);
    }
  }
  for (int i = 0; i + 1 < ndesc0; ++i) {
    desc0[i].next = (uint32_t) (uintptr_t) &desc0[i + 1];
  }
  for (int i = 0; i + 1 < ndesc1; ++i) {
    desc1[i].next = (uint32_t) (uintptr_t) &desc1[i + 1];
  }
  gemv_i8_dmstart_chain(desc0, ndesc0);
  g_gemv_act_cache.base = NULL;

  const int          total_jobs = nw + (use_dual ? 1 : 0);
  worker_synctoken_t sync;
  worker_pool_synctoken_init(&sync, (unsigned) total_jobs);
  gemv_i8_moe_swiglu_m_dma_task_t   dma_helper = { ctx, desc1, ndesc1, &sync };
  gemv_i8_moe_swiglu_m_batch_task_t tasks[GEMV_I8_MAX_WORKERS];
  worker_pool_job_t                 jobs[GEMV_I8_MAX_WORKERS + 1];
  int                               jidx = 0;
  if (use_dual) {
    jobs[jidx].fptr = gemv_i8_moe_swiglu_m_dma_worker;
    jobs[jidx].dptr = &dma_helper;
    ++jidx;
  }
  for (int w = 0; w < nw; ++w) {
    tasks[w]        = (gemv_i8_moe_swiglu_m_batch_task_t) { ctx, w, &sync };
    jobs[jidx].fptr = gemv_i8_moe_swiglu_m_batch_worker;
    jobs[jidx].dptr = &tasks[w];
    ++jidx;
  }
  int submitted = (total_jobs == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                      (worker_pool_enqueue_batch(NULL, jobs, (unsigned) total_jobs) == 0);
  if (!submitted) {
    dma_wait_for_idle();
    if (use_dual) {
      gemv_i8_dmstart_chain(desc1, ndesc1);
      dma_wait_for_idle();
      worker_pool_synctoken_jobdone(&sync);
    }
    for (int w = 0; w < nw; ++w) {
      gemv_i8_moe_swiglu_m_batch_worker(&tasks[w], 0);
    }
    worker_pool_synctoken_wait(&sync);
    return 0;
  }
  dma_wait_for_idle();
  worker_pool_synctoken_wait(&sync);
  return 0;
}

typedef struct {
  int                  nexp;
  int                  mid;
  int                  total_rows;
  int                  np;
  int                  half_u;
  int                  K;
  int                  kp;
  int                  nblk;
  int                  n_groups;
  int                  asym;
  size_t               wt_stride;
  size_t               sw_stride;
  size_t               qa_stride;
  size_t               qscratch_stride;
  size_t               mid_row_bytes;
  uint8_t             *dst;
  int                  dst_tokens;
  const int32_t       *dst_toks;
  const uint16_t      *route_w_bits;
  const uint8_t       *mid_base;
  const uint8_t       *vtcm_weight;
  const float         *vtcm_sw;
  int8_t              *vtcm_qa;
  HVX_Vector          *a_splat;
  HVX_Vector          *qasum_splat;
  uint8_t             *vtcm_qscr;
  const dma_desc_1d_t *wdesc_h0[GEMV_I8_MOE_MAX_EXPERTS];
  const dma_desc_1d_t *wdesc_h1[GEMV_I8_MOE_MAX_EXPERTS];
  const uint8_t       *biases[GEMV_I8_MOE_MAX_EXPERTS];
  int32_t              row_off[GEMV_I8_MOE_MAX_EXPERTS];
  int32_t              row_cnt[GEMV_I8_MOE_MAX_EXPERTS];
  uint8_t              row_exp[GEMV_I8_MOE_MAX_BATCH_ROWS];
  float                sa[GEMV_I8_MOE_MAX_BATCH_ROWS];
  volatile int         q_next;
  volatile int         u_next;
  volatile int         exp_rows_done[GEMV_I8_MOE_MAX_EXPERTS];
  volatile int         act_ready[GEMV_I8_MOE_MAX_EXPERTS];
} gemv_i8_moe_route_m_batch_ctx_t;

typedef struct {
  gemv_i8_moe_route_m_batch_ctx_t *ctx;
  int                              wid;
  worker_synctoken_t              *sync;
} gemv_i8_moe_route_m_batch_task_t;

typedef struct {
  gemv_i8_moe_route_m_batch_ctx_t *ctx;
  dma_desc_1d_t                   *desc;
  int                              ndesc;
  worker_synctoken_t              *sync;
} gemv_i8_moe_route_m_dma_task_t;

static struct {
  _Alignas(64) dma_desc_1d_t desc0[3 * GEMV_I8_MOE_MAX_EXPERTS];
  _Alignas(64) dma_desc_1d_t desc1[3 * (GEMV_I8_MOE_MAX_EXPERTS / 2) + 8];
  gemv_i8_moe_route_m_batch_ctx_t route_ctx;
} g_moe_route_mbatch_scratch;

static void gemv_i8_moe_route_m_compute_loop(gemv_i8_moe_route_m_batch_ctx_t *c) {
  const int    nexp      = c->nexp;
  const int    mid       = c->mid;
  const int    np        = c->np;
  const int    nunits    = np / 2;
  const int    half_u    = c->half_u;
  const int    kp        = c->kp;
  const int    nblk      = c->nblk;
  const int    ng        = c->n_groups;
  const int    asym      = c->asym;
  const size_t wt_stride = c->wt_stride;
  const size_t sw_stride = c->sw_stride;
  for (;;) {
    const int u = __atomic_fetch_add(&c->u_next, 1, __ATOMIC_RELAXED);
    if (u >= nunits) {
      break;
    }
    uint8_t *pack_base = c->dst + (size_t) u * (size_t) c->dst_tokens * 128;
    for (int e_seq = 0; e_seq < nexp; ++e_seq) {
      const int e = (mid > 0 && e_seq < 2 * mid) ? ((e_seq & 1) ? (mid + (e_seq >> 1)) : (e_seq >> 1)) : e_seq;
      wait_dma_desc_done(u < half_u ? c->wdesc_h0[e] : c->wdesc_h1[e]);
      while (__atomic_load_n(&c->act_ready[e], __ATOMIC_ACQUIRE) == 0) {
        asm volatile("pause(#8)" ::: "memory");
      }
      const int        gtile = e * np + u * 2;
      const uint8_t   *wb0   = c->vtcm_weight + (size_t) gtile * wt_stride;
      const uint8_t   *wb1   = wb0 + wt_stride;
      const float     *sb0   = c->vtcm_sw + (size_t) gtile * sw_stride;
      const float     *sb1   = sb0 + sw_stride;
      const uint8_t   *bias  = c->biases[e];
      const HVX_Vector vb    = bias ? vmemu((const __fp16 *) bias + (size_t) (u * 2) * 32) : Q6_V_vzero();
      const int        r0    = c->row_off[e];
      const int        m_e   = c->row_cnt[e];
      int              ri    = 0;
      for (; ri + 4 <= m_e; ri += 4) {
        const int         rr  = r0 + ri;
        const HVX_Vector *a0  = c->a_splat + (size_t) rr * ng;
        const HVX_Vector *a1  = a0 + ng;
        const HVX_Vector *a2  = a1 + ng;
        const HVX_Vector *a3  = a2 + ng;
        const HVX_Vector *q0  = c->qasum_splat ? (c->qasum_splat + (size_t) rr * nblk) : NULL;
        const HVX_Vector *q1  = q0 ? (q0 + nblk) : NULL;
        const HVX_Vector *q2  = q1 ? (q1 + nblk) : NULL;
        const HVX_Vector *q3  = q2 ? (q2 + nblk) : NULL;
        const float       sa0 = c->sa[rr], sa1 = c->sa[rr + 1], sa2 = c->sa[rr + 2], sa3 = c->sa[rr + 3];
        HVX_Vector        packs[4];
        compute_2_oc_tiles_4rows_i8_hf(wb0, wb1, a0, a1, a2, a3, sb0, sb1, q0, q1, q2, q3, kp, nblk, sa0, sa1, sa2, sa3,
                                       asym, packs);
        for (int j = 0; j < 4; ++j) {
          uint8_t *d = pack_base + (size_t) c->dst_toks[rr + j] * 128;
          if (j + 2 < 4) {
            uint8_t *pf = pack_base + (size_t) c->dst_toks[rr + j + 2] * 128;
            Q6_dcfetch_A(pf);
            Q6_dcfetch_A(pf + 64);
          }
          HVX_Vector pack = packs[j];
          if (bias) {
            pack = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack, vb));
          }
          const HVX_Vector v_rw = Q6_Vh_vsplat_R(c->route_w_bits[rr + j]);
          const HVX_Vector prod = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pack, v_rw));
          vmemu(d)              = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vmemu((const HVX_Vector *) d), prod));
        }
      }
      if (ri + 2 <= m_e) {
        const int         rr  = r0 + ri;
        const HVX_Vector *a0  = c->a_splat + (size_t) rr * ng;
        const HVX_Vector *a1  = a0 + ng;
        const HVX_Vector *q0  = c->qasum_splat ? (c->qasum_splat + (size_t) rr * nblk) : NULL;
        const HVX_Vector *q1  = q0 ? (q0 + nblk) : NULL;
        const float       sa0 = c->sa[rr], sa1 = c->sa[rr + 1];
        HVX_Vector        packs[2];
        compute_2_oc_tiles_2rows_i8_hf(wb0, wb1, a0, a1, sb0, sb1, q0, q1, kp, nblk, sa0, sa1, asym, packs);
        for (int j = 0; j < 2; ++j) {
          uint8_t   *d    = pack_base + (size_t) c->dst_toks[rr + j] * 128;
          HVX_Vector pack = packs[j];
          if (bias) {
            pack = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack, vb));
          }
          const HVX_Vector v_rw = Q6_Vh_vsplat_R(c->route_w_bits[rr + j]);
          const HVX_Vector prod = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pack, v_rw));
          vmemu(d)              = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vmemu((const HVX_Vector *) d), prod));
        }
        ri += 2;
      }
      if (ri < m_e) {
        const int         rr   = r0 + ri;
        const HVX_Vector *a_r  = c->a_splat + (size_t) rr * ng;
        const HVX_Vector *qa_r = c->qasum_splat ? (c->qasum_splat + (size_t) rr * nblk) : NULL;
        HVX_Vector        pack = compute_2_oc_tiles_i8_hf(wb0, wb1, a_r, sb0, sb1, qa_r, kp, nblk, c->sa[rr], asym);
        if (bias) {
          pack = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(pack, vb));
        }
        uint8_t         *d    = pack_base + (size_t) c->dst_toks[rr] * 128;
        const HVX_Vector v_rw = Q6_Vh_vsplat_R(c->route_w_bits[rr]);
        const HVX_Vector prod = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pack, v_rw));
        vmemu(d)              = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vmemu((const HVX_Vector *) d), prod));
      }
    }
  }
}

static void gemv_i8_moe_route_m_dma_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_moe_route_m_dma_task_t *t = (const gemv_i8_moe_route_m_dma_task_t *) data;
  gemv_i8_dmstart_chain(t->desc, t->ndesc);
  dma_wait_for_idle();
  gemv_i8_moe_route_m_compute_loop(t->ctx);
  worker_pool_synctoken_jobdone(t->sync);
}

static void gemv_i8_moe_route_m_batch_worker(void *data, int _worker_index) {
  (void) _worker_index;
  const gemv_i8_moe_route_m_batch_task_t *t = (const gemv_i8_moe_route_m_batch_task_t *) data;
  gemv_i8_moe_route_m_batch_ctx_t        *c = t->ctx;

  for (;;) {
    const int r = __atomic_fetch_add(&c->q_next, 1, __ATOMIC_RELAXED);
    if (r >= c->total_rows) {
      break;
    }
    const __fp16 *x_r  = (const __fp16 *) (c->mid_base + (size_t) r * c->mid_row_bytes);
    int8_t       *qa_r = c->vtcm_qa + (size_t) r * c->qa_stride;
    HVX_Vector   *as_r = c->a_splat + (size_t) r * c->n_groups;
    quantize_activation_row(x_r, c->K, qa_r, &c->sa[r]);
    build_act_splats(qa_r, c->n_groups, as_r);
    if (c->asym) {
      int32_t *qscr = (int32_t *) (c->vtcm_qscr + (size_t) t->wid * c->qscratch_stride);
      build_block_act_splats(qa_r, c->K, c->nblk, qscr, c->qasum_splat + (size_t) r * c->nblk);
    }
    const int e = c->row_exp[r];
    if (__atomic_add_fetch(&c->exp_rows_done[e], 1, __ATOMIC_ACQ_REL) == c->row_cnt[e]) {
      __atomic_store_n(&c->act_ready[e], 1, __ATOMIC_RELEASE);
    }
  }

  gemv_i8_moe_route_m_compute_loop(c);
  worker_pool_synctoken_jobdone(t->sync);
}

int hmx_matmulq4block_gemv_i8_moe_route_m_batch(uint8_t *dst, int dst_tokens, const int32_t *dst_toks,
                                                const uint8_t *mid_base, const uint8_t *const *weights,
                                                const uint8_t *const *biases, const int32_t *row_off,
                                                const int32_t *row_cnt, const uint16_t *route_w_bits, int nexp,
                                                int total_rows, int K, int N, int scale_block_num,
                                                int scale_asymmetric) {
  if (nexp < 1 || nexp > GEMV_I8_MOE_MAX_EXPERTS || total_rows < 1 || total_rows > GEMV_I8_MOE_MAX_BATCH_ROWS ||
      dst == NULL || dst_tokens <= 0 || dst_toks == NULL || mid_base == NULL || row_off == NULL || row_cnt == NULL ||
      route_w_bits == NULL || (K % 64) != 0 || (N % 64) != 0 || scale_block_num <= 0) {
    return -1;
  }
  for (int e = 0; e < nexp; ++e) {
    if (row_cnt[e] <= 0 || row_off[e] < 0 || row_off[e] > total_rows - row_cnt[e]) {
      return -1;
    }
  }
  const int kp     = K / 32;
  const int np     = N / 32;
  const int nunits = np / 2;
  const int nblk   = scale_block_num;
  const int asym   = scale_asymmetric ? 1 : 0;
  if ((kp % nblk) != 0) {
    return -1;
  }
  int nworkers = (int) g_max_num_workers;
  if (nworkers < 1) {
    nworkers = 1;
  }
  if (nworkers > GEMV_I8_MAX_WORKERS) {
    nworkers = GEMV_I8_MAX_WORKERS;
  }
  const int    use_dual          = (nexp >= 2 && nworkers >= 4);
  const int    nwmax             = use_dual ? (nworkers - 2) : (nworkers > 1 ? nworkers - 1 : 1);
  const int    nw                = nwmax > nunits ? nunits : nwmax;
  const int    total_np          = nexp * np;
  const size_t weight_tile_bytes = (size_t) 512 * kp;
  const size_t sw_bytes_per_oc   = (size_t) nblk * 128;
  const int    n_groups          = K / 4;
  const size_t qa_stride         = ((size_t) K + 127) & ~(size_t) 127;
  const size_t qasum_bytes       = asym ? (size_t) total_rows * nblk * sizeof(HVX_Vector) : 0;
  const size_t qscratch_stride   = asym ? (((size_t) (32 + nblk) * sizeof(int32_t) + 127) & ~(size_t) 127) : 0;
  const size_t qscratch_bytes    = (size_t) nw * qscratch_stride;
  const size_t need = (size_t) total_rows * qa_stride + (size_t) total_rows * n_groups * sizeof(HVX_Vector) +
                      qasum_bytes + qscratch_bytes + (size_t) total_np * (weight_tile_bytes + sw_bytes_per_oc) + 4096;
  const size_t vtcm_total = (size_t) vtcm_manager_get_vtcm_size();
  const size_t vtcm_safe  = vtcm_total > (128u << 10) ? (vtcm_total - (128u << 10)) : 0;
  if (need > vtcm_safe) {
    return -1;
  }

  uint8_t    *vtcm        = (uint8_t *) vtcm_manager_get_vtcm_base();
  int8_t     *vtcm_qa     = (int8_t *) vtcm_seq_alloc(&vtcm, (size_t) total_rows * qa_stride);
  HVX_Vector *vtcm_asplat = (HVX_Vector *) vtcm_seq_alloc(&vtcm, (size_t) total_rows * n_groups * sizeof(HVX_Vector));
  HVX_Vector *vtcm_qasum  = asym ? (HVX_Vector *) vtcm_seq_alloc(&vtcm, qasum_bytes) : NULL;
  uint8_t    *vtcm_qscr   = asym ? (uint8_t *) vtcm_seq_alloc(&vtcm, qscratch_bytes) : NULL;
  float      *vtcm_sw     = (float *) vtcm_seq_alloc(&vtcm, (size_t) total_np * sw_bytes_per_oc);
  uint8_t    *vtcm_weight = (uint8_t *) vtcm_seq_alloc(&vtcm, (size_t) total_np * weight_tile_bytes);

  const int half_u  = (nunits >= 2) ? (nunits / 2) : nunits;
  const int half_np = half_u * 2;
  const int mid     = use_dual ? (nexp / 2) : nexp;

  dma_desc_1d_t                   *desc0  = g_moe_route_mbatch_scratch.desc0;
  dma_desc_1d_t                   *desc1  = g_moe_route_mbatch_scratch.desc1;
  int                              ndesc0 = 0;
  int                              ndesc1 = 0;
  gemv_i8_moe_route_m_batch_ctx_t *ctx    = &g_moe_route_mbatch_scratch.route_ctx;
  ctx->nexp                               = nexp;
  ctx->mid                                = use_dual ? (nexp / 2) : 0;
  ctx->total_rows                         = total_rows;
  ctx->np                                 = np;
  ctx->half_u                             = half_u;
  ctx->K                                  = K;
  ctx->kp                                 = kp;
  ctx->nblk                               = nblk;
  ctx->n_groups                           = n_groups;
  ctx->asym                               = asym;
  ctx->wt_stride                          = weight_tile_bytes;
  ctx->sw_stride                          = (size_t) nblk * 32;
  ctx->qa_stride                          = qa_stride;
  ctx->qscratch_stride                    = qscratch_stride;
  ctx->mid_row_bytes                      = (size_t) K * sizeof(__fp16);
  ctx->dst                                = dst;
  ctx->dst_tokens                         = dst_tokens;
  ctx->dst_toks                           = dst_toks;
  ctx->route_w_bits                       = route_w_bits;
  ctx->mid_base                           = mid_base;
  ctx->vtcm_weight                        = vtcm_weight;
  ctx->vtcm_sw                            = vtcm_sw;
  ctx->vtcm_qa                            = vtcm_qa;
  ctx->a_splat                            = vtcm_asplat;
  ctx->qasum_splat                        = vtcm_qasum;
  ctx->vtcm_qscr                          = vtcm_qscr;
  ctx->q_next                             = 0;
  ctx->u_next                             = 0;
  for (int e = 0; e < nexp; ++e) {
    dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
    int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
    gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) np * weight_tile_bytes,
                    (uint8_t *) vtcm_sw + (size_t) (e * np) * sw_bytes_per_oc, (size_t) np * sw_bytes_per_oc, NULL);
    ctx->biases[e]        = biases ? biases[e] : NULL;
    ctx->row_off[e]       = row_off[e];
    ctx->row_cnt[e]       = row_cnt[e];
    ctx->exp_rows_done[e] = 0;
    ctx->act_ready[e]     = 0;
    for (int j = 0; j < row_cnt[e]; ++j) {
      const int rr     = row_off[e] + j;
      ctx->row_exp[rr] = (uint8_t) e;
      ctx->sa[rr]      = 1.0f;
    }
  }
  for (int e = 0; e < nexp; ++e) {
    dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
    int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
    ctx->wdesc_h0[e]   = &arr[*nd];
    gemv_i8_prep_1d(&arr[(*nd)++], weights[e], vtcm_weight + (size_t) (e * np) * weight_tile_bytes,
                    (size_t) half_np * weight_tile_bytes, NULL);
  }
  if (half_np < np) {
    const int rem_np = np - half_np;
    for (int e = 0; e < nexp; ++e) {
      dma_desc_1d_t *arr = (e < mid) ? desc0 : desc1;
      int           *nd  = (e < mid) ? &ndesc0 : &ndesc1;
      ctx->wdesc_h1[e]   = &arr[*nd];
      gemv_i8_prep_1d(&arr[(*nd)++], weights[e] + (size_t) half_np * weight_tile_bytes,
                      vtcm_weight + (size_t) (e * np + half_np) * weight_tile_bytes,
                      (size_t) rem_np * weight_tile_bytes, NULL);
    }
  } else {
    for (int e = 0; e < nexp; ++e) {
      ctx->wdesc_h1[e] = ctx->wdesc_h0[e];
    }
  }
  for (int i = 0; i + 1 < ndesc0; ++i) {
    desc0[i].next = (uint32_t) (uintptr_t) &desc0[i + 1];
  }
  for (int i = 0; i + 1 < ndesc1; ++i) {
    desc1[i].next = (uint32_t) (uintptr_t) &desc1[i + 1];
  }
  gemv_i8_dmstart_chain(desc0, ndesc0);
  g_gemv_act_cache.base = NULL;

  const int          total_jobs = nw + (use_dual ? 1 : 0);
  worker_synctoken_t sync;
  worker_pool_synctoken_init(&sync, (unsigned) total_jobs);
  gemv_i8_moe_route_m_dma_task_t   dma_helper = { ctx, desc1, ndesc1, &sync };
  gemv_i8_moe_route_m_batch_task_t tasks[GEMV_I8_MAX_WORKERS];
  worker_pool_job_t                jobs[GEMV_I8_MAX_WORKERS + 1];
  int                              jidx = 0;
  if (use_dual) {
    jobs[jidx].fptr = gemv_i8_moe_route_m_dma_worker;
    jobs[jidx].dptr = &dma_helper;
    ++jidx;
  }
  for (int w = 0; w < nw; ++w) {
    tasks[w]        = (gemv_i8_moe_route_m_batch_task_t) { ctx, w, &sync };
    jobs[jidx].fptr = gemv_i8_moe_route_m_batch_worker;
    jobs[jidx].dptr = &tasks[w];
    ++jidx;
  }
  int submitted = (total_jobs == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                      (worker_pool_enqueue_batch(NULL, jobs, (unsigned) total_jobs) == 0);
  if (!submitted) {
    dma_wait_for_idle();
    if (use_dual) {
      gemv_i8_dmstart_chain(desc1, ndesc1);
      dma_wait_for_idle();
      worker_pool_synctoken_jobdone(&sync);
    }
    for (int w = 0; w < nw; ++w) {
      gemv_i8_moe_route_m_batch_worker(&tasks[w], 0);
    }
    worker_pool_synctoken_wait(&sync);
    return 0;
  }
  dma_wait_for_idle();
  worker_pool_synctoken_wait(&sync);
  return 0;
}
