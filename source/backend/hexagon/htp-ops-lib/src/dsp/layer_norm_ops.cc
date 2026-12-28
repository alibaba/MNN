#include <AEEStdErr.h>
#include <HAP_farf.h>
#include <HAP_mem.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <qurt_memory.h>
#include <remote.h>
#include <stdint.h>
#include <string.h>

#include "dsp/dma_utils.h"
#include "dsp/hvx_utils.h"
#include "dsp/mmap_mgr.h"
#include "dsp/ops.h"
#include "dsp/pwl.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"

extern "C" {


#define PREFETCH_SIZE   (8 * 1024)
#define PREFETCH_N_VECS (PREFETCH_SIZE / VLEN)

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int       task_id;
  int                n_tasks;
  int                batch;
  int                channels;
  int                pack;
  int                fullUnit;
  int                tail;
  int                loopUnit;
  float              epsilon;
  int32_t            RMSNorm;
  size_t             worker_vtcm_bytes;
  uint8_t*           workspace_base;
  __fp16*            dstBase;
  __fp16*            addOutBase;
  const __fp16*      src0Base;
  const __fp16*      src1Base;
  const float*       gammaBase;
  const float*       betaBase;
} HtpOpsAddFuseLayernormTaskState;

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int       task_id;
  int                batch;
  int                channels;
  int                pack;
  int                fullUnit;
  int                tail;
  int                loopUnit;
  float              epsilon;
  int32_t            RMSNorm;
  uint8_t*           dstBase;
  const uint8_t*     srcBase;
  const uint8_t*     gammaBase;
  const uint8_t*     betaBase;
} HtpOpsLayerNormPackedTaskState;

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int       task_id;
  int                n_tasks;
  int                grain;
  int                outterSize;
  int                innerSize;
  float              epsilon;
  int32_t            RMSNorm;
  uint8_t*           dstBase;
  const uint8_t*     srcBase;
  const uint8_t*     gammaBase;
  const uint8_t*     betaBase;
} HtpOpsLayerNormTaskState;

static inline float htp_ops_layernorm_reduce_sum2_f32(HVX_Vector acc0, HVX_Vector acc1) {
  HVX_Vector v = Q6_Vsf_vadd_VsfVsf(acc0, acc1);
  v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
  v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
  v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
  v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
  v            = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));

  union {
    int32_t i;
    float   f;
  } u = { .i = Q6_R_vextract_VR(v, 0) };

  return u.f;
}

static inline float htp_ops_layernorm_fast_rsqrtf(float x) {
  union { float f; int32_t i; } u = { .f = x };
  float half_x = 0.5f * x;
  u.i = 0x5f3759df - (u.i >> 1);
  float y = u.f;
  y = y * (1.5f - half_x * y * y);
  y = y * (1.5f - half_x * y * y);
  return y;
}

// Decode rows are tiny (one vector per 64 channels) and their inputs were just written by the previous op or
// evicted by the weight stream, so the loads below would miss one after another. Touch every line up front:
// dcfetch is non-blocking, so the misses overlap.
static inline void htp_ops_ln_prefetch_rows(const void *base, size_t stride_bytes, int rows) {
  for (int c = 0; c < rows; ++c) {
    Q6_dcfetch_A((void *) ((const uint8_t *) base + (size_t) c * stride_bytes));
  }
}

static inline void htp_ops_ln_prefetch_gamma(const void *gamma, int loopUnit, int pack) {
  if (gamma == NULL) {
    return;
  }
  const size_t bytes = (size_t) loopUnit * pack * sizeof(float);
  for (size_t off = 0; off < bytes; off += 128) {
    Q6_dcfetch_A((void *) ((const uint8_t *) gamma + off));
  }
}

static inline int htp_ops_add_fuse_layernorm_pick_task_count(int batch) {
  unsigned int worker_cap = g_max_num_workers;
  const int total_blocks = (batch + 1) / 2;
  if (worker_cap <= 1 || total_blocks <= 1) {
    return 1;
  }
  return total_blocks < (int)worker_cap ? total_blocks : (int)worker_cap;
}

static inline int htp_ops_layer_norm_packed_pick_task_count(int batch, int loopUnit, int pack) {
  unsigned int worker_cap = g_max_num_workers;
  if (worker_cap <= 1 || batch <= 1) {
    return 1;
  }
  // Decode rows (e.g. 16 heads x 128) are a few KB: the worker dispatch would cost more than the work.
  const size_t bytes   = (size_t) batch * loopUnit * pack * sizeof(__fp16);
  const int    by_size = (int) ((bytes + 16383) / 16384);
  int          n       = batch < (int) worker_cap ? batch : (int) worker_cap;
  return n < by_size ? n : by_size;
}

static inline int htp_ops_layer_norm_pick_task_count(int outterSize, int innerSize) {
  unsigned int worker_cap = g_max_num_workers;
  if (worker_cap <= 1 || outterSize <= 1) {
    return 1;
  }
  const size_t bytes = (size_t)outterSize * innerSize * sizeof(__fp16);
  const size_t min_bytes_per_worker = 4096;
  int by_size = (int)((bytes + min_bytes_per_worker - 1) / min_bytes_per_worker);
  if (by_size < 1) {
    by_size = 1;
  }
  int n_tasks = outterSize < (int)worker_cap ? outterSize : (int)worker_cap;
  return n_tasks < by_size ? n_tasks : by_size;
}

static inline void htp_ops_add_fuse_rmsnorm_one_batch_no_beta(__fp16* dstBase, __fp16* addOutBase,
                                                              const __fp16* src0Base, const __fp16* src1Base,
                                                              const float* gammaBase, int32_t batch, int32_t n,
                                                              int32_t channels, int32_t pack, int32_t fullUnit,
                                                              int32_t tail, int32_t loopUnit, float epsilon,
                                                              __fp16* srcAdd) {
  if (batch == 1 && tail == 0 && srcAdd == NULL && pack == 64) {
    htp_ops_ln_prefetch_rows(src0Base, 128, fullUnit);
    htp_ops_ln_prefetch_rows(src1Base, 128, fullUnit);
    htp_ops_ln_prefetch_gamma(gammaBase, fullUnit, 64);
    HVX_Vector vsqsum0 = Q6_V_vzero();
    HVX_Vector vsqsum1 = Q6_V_vzero();
    int        c       = 0;
    for (; c + 1 < fullUnit; c += 2) {
      const size_t     off0                  = (size_t) c * 64;
      const size_t     off1                  = off0 + 64;
      const HVX_Vector s00                   = *((const HVX_UVector *) (src0Base + off0));
      const HVX_Vector s10                   = *((const HVX_UVector *) (src1Base + off0));
      const HVX_Vector s01                   = *((const HVX_UVector *) (src0Base + off1));
      const HVX_Vector s11                   = *((const HVX_UVector *) (src1Base + off1));
      const HVX_Vector add0                  = Q6_Vhf_vadd_VhfVhf(s00, s10);
      const HVX_Vector add1                  = Q6_Vhf_vadd_VhfVhf(s01, s11);
      *((HVX_UVector *) (addOutBase + off0)) = add0;
      *((HVX_UVector *) (addOutBase + off1)) = add1;
      const HVX_VectorPair sq0               = Q6_Wqf32_vmpy_VhfVhf(add0, add0);
      const HVX_VectorPair sq1               = Q6_Wqf32_vmpy_VhfVhf(add1, add1);
      vsqsum0 = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sq0), Q6_V_lo_W(sq1)));
      vsqsum1 = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(sq0), Q6_V_hi_W(sq1)));
    }
    for (; c < fullUnit; ++c) {
      const size_t     off0 = (size_t) c * 64;
      const HVX_Vector add0 =
        Q6_Vhf_vadd_VhfVhf(*((const HVX_UVector *) (src0Base + off0)), *((const HVX_UVector *) (src1Base + off0)));
      *((HVX_UVector *) (addOutBase + off0)) = add0;
      const HVX_VectorPair sq0               = Q6_Wqf32_vmpy_VhfVhf(add0, add0);
      vsqsum0                                = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0, Q6_V_lo_W(sq0));
      vsqsum1                                = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1, Q6_V_hi_W(sq0));
    }
    const float sqsum   = htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum0), Q6_Vsf_equals_Vqf32(vsqsum1));
    const float inv_std = htp_ops_layernorm_fast_rsqrtf(sqsum / channels + epsilon);

    union {
      float   f;
      int32_t i;
    } u_inv_std = { .f = inv_std };

    const HVX_Vector vinv_std = Q6_V_vsplat_R(u_inv_std.i);

    c = 0;
    for (; c + 1 < fullUnit; c += 2) {
      const size_t         off0 = (size_t) c * 64;
      const size_t         off1 = off0 + 64;
      const HVX_Vector     add0 = *((const HVX_UVector *) (addOutBase + off0));
      const HVX_Vector     add1 = *((const HVX_UVector *) (addOutBase + off1));
      const float         *gp0  = gammaBase + off0;
      const float         *gp1  = gammaBase + off1;
      const HVX_VectorPair gd0  = Q6_W_vdeal_VVR(*((const HVX_UVector *) (gp0 + 32)), *((const HVX_UVector *) gp0), -4);
      const HVX_VectorPair gd1  = Q6_W_vdeal_VVR(*((const HVX_UVector *) (gp1 + 32)), *((const HVX_UVector *) gp1), -4);
      const HVX_Vector     scale0 =
        Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(gd0), vinv_std), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(gd0), vinv_std));
      const HVX_Vector scale1 =
        Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(gd1), vinv_std), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(gd1), vinv_std));
      *((HVX_UVector *) (dstBase + off0)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(add0, scale0));
      *((HVX_UVector *) (dstBase + off1)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(add1, scale1));
    }
    for (; c < fullUnit; ++c) {
      const size_t         off0 = (size_t) c * 64;
      const HVX_Vector     add0 = *((const HVX_UVector *) (addOutBase + off0));
      const float         *gp0  = gammaBase + off0;
      const HVX_VectorPair gd0  = Q6_W_vdeal_VVR(*((const HVX_UVector *) (gp0 + 32)), *((const HVX_UVector *) gp0), -4);
      const HVX_Vector     scale0 =
        Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(gd0), vinv_std), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(gd0), vinv_std));
      *((HVX_UVector *) (dstBase + off0)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(add0, scale0));
    }
    return;
  }

  htp_ops_ln_prefetch_rows(src0Base + (size_t) n * pack, (size_t) batch * pack * sizeof(__fp16), loopUnit);
  htp_ops_ln_prefetch_rows(src1Base + (size_t) n * pack, (size_t) batch * pack * sizeof(__fp16), loopUnit);
  htp_ops_ln_prefetch_gamma(gammaBase, loopUnit, pack);
  HVX_VectorPred q_tail = Q6_Q_vsetq_R(tail * 2);
  HVX_Vector vzero = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum0 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum1 = Q6_V_vsplat_R(0);

  for (int c = 0; c < loopUnit; ++c) {
    size_t offset = (size_t)(c * batch + n) * pack;
    HVX_Vector s0_hf = *((const HVX_UVector*)(src0Base + offset));
    HVX_Vector s1_hf = *((const HVX_UVector*)(src1Base + offset));
    HVX_Vector add_hf = Q6_Vhf_vadd_VhfVhf(s0_hf, s1_hf);
    if (c == fullUnit && tail != 0) {
      add_hf = Q6_V_vmux_QVV(q_tail, add_hf, vzero);
    }

    *((HVX_UVector*)(addOutBase + offset)) = add_hf;

    HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(add_hf, add_hf);
    vsqsum0           = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0, Q6_V_lo_W(sq));
    vsqsum1           = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1, Q6_V_hi_W(sq));
  }

  float sqsum   = htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum0), Q6_Vsf_equals_Vqf32(vsqsum1));
  float inv_std = htp_ops_layernorm_fast_rsqrtf(sqsum / channels + epsilon);
  union { float f; int32_t i; } u_inv_std = { .f = inv_std };
  HVX_Vector vinv_std = Q6_V_vsplat_R(u_inv_std.i);

  for (int c = 0; c < loopUnit; ++c) {
    size_t offset = (size_t)(c * batch + n) * pack;
    HVX_Vector add_hf = *((const HVX_UVector*)(addOutBase + offset));

    const float* g_ptr = gammaBase + (size_t)c * pack;
    HVX_Vector   g0, g1;
    if (srcAdd != NULL) {
      // batch > 1 RMSNorm stages pre-dealt [g0 (even), g1 (odd)] in VTCM.
      g0 = *((const HVX_UVector *) g_ptr);
      g1 = *((const HVX_UVector *) (g_ptr + 32));
    } else {
      HVX_Vector     vg0    = *((const HVX_UVector *) g_ptr);
      HVX_Vector     vg1    = *((const HVX_UVector *) (g_ptr + 32));
      HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
      g0                    = Q6_V_lo_W(g_deal);
      g1                    = Q6_V_hi_W(g_deal);
    }
    HVX_Vector scale = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, vinv_std), Q6_Vsf_vmpy_VsfVsf(g1, vinv_std));

    HVX_Vector out_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(add_hf, scale));
    if (c == fullUnit && tail != 0) {
      out_hf = Q6_V_vmux_QVV(q_tail, out_hf, vzero);
    }
    *((HVX_UVector*)(dstBase + offset)) = out_hf;
  }
}

static inline void htp_ops_add_fuse_layernorm_one_batch(__fp16* dstBase, __fp16* addOutBase,
                                                        const __fp16* src0Base, const __fp16* src1Base,
                                                        const float* gammaBase, const float* betaBase,
                                                        int32_t batch, int32_t n, int32_t channels, int32_t pack,
                                                        int32_t fullUnit, int32_t tail, int32_t loopUnit,
                                                        float epsilon, int32_t RMSNorm, __fp16* srcAdd) {
  if (RMSNorm && betaBase == NULL && gammaBase != NULL) {
    htp_ops_add_fuse_rmsnorm_one_batch_no_beta(dstBase, addOutBase, src0Base, src1Base, gammaBase,
                                               batch, n, channels, pack, fullUnit, tail, loopUnit, epsilon, srcAdd);
    return;
  }

  htp_ops_ln_prefetch_rows(src0Base + (size_t) n * pack, (size_t) batch * pack * sizeof(__fp16), loopUnit);
  htp_ops_ln_prefetch_rows(src1Base + (size_t) n * pack, (size_t) batch * pack * sizeof(__fp16), loopUnit);
  htp_ops_ln_prefetch_gamma(gammaBase, loopUnit, pack);
  HVX_VectorPred q_tail = Q6_Q_vsetq_R(tail * 2);
  HVX_Vector vzero = Q6_V_vsplat_R(0);
  HVX_Vector vsum0 = Q6_V_vsplat_R(0);
  HVX_Vector vsum1 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum0 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum1 = Q6_V_vsplat_R(0);

  for (int c = 0; c < loopUnit; ++c) {
    size_t offset = (size_t)(c * batch + n) * pack;
    HVX_Vector s0_hf = *((const HVX_UVector*)(src0Base + offset));
    HVX_Vector s1_hf = *((const HVX_UVector*)(src1Base + offset));
    HVX_Vector add_hf = Q6_Vhf_vadd_VhfVhf(s0_hf, s1_hf);
    if (c == fullUnit && tail != 0) {
      add_hf = Q6_V_vmux_QVV(q_tail, add_hf, vzero);
    }

    *((HVX_UVector*)(srcAdd + (size_t)c * pack)) = add_hf;
    *((HVX_UVector*)(addOutBase + offset)) = add_hf;

    HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(add_hf);
    HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
    HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);
    if (!RMSNorm) {
      vsum0 = Q6_Vsf_vadd_VsfVsf(vsum0, s_sf0);
      vsum1 = Q6_Vsf_vadd_VsfVsf(vsum1, s_sf1);
    }
    vsqsum0 = Q6_Vsf_vadd_VsfVsf(vsqsum0, Q6_Vsf_vmpy_VsfVsf(s_sf0, s_sf0));
    vsqsum1 = Q6_Vsf_vadd_VsfVsf(vsqsum1, Q6_Vsf_vmpy_VsfVsf(s_sf1, s_sf1));
  }

  float sum = 0.0f;
  if (!RMSNorm) {
    sum = htp_ops_layernorm_reduce_sum2_f32(vsum0, vsum1);
  }
  float sqsum = htp_ops_layernorm_reduce_sum2_f32(vsqsum0, vsqsum1);

  float mean = 0.0f;
  if (!RMSNorm) {
    mean = sum / channels;
  }
  float var = sqsum / channels;
  if (!RMSNorm) {
    var -= mean * mean;
  }
  float inv_std = 1.0f / __builtin_sqrtf(var + epsilon);

  union { float f; int32_t i; } u_mean = { .f = mean };
  union { float f; int32_t i; } u_inv_std = { .f = inv_std };
  HVX_Vector vmean = Q6_V_vsplat_R(u_mean.i);
  HVX_Vector vinv_std = Q6_V_vsplat_R(u_inv_std.i);

  for (int c = 0; c < loopUnit; ++c) {
    const __fp16* add_ptr = srcAdd + (size_t)c * pack;
    HVX_Vector add_hf = *((const HVX_UVector*)add_ptr);
    HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(add_hf);
    HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
    HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);

    HVX_Vector out0;
    HVX_Vector out1;
    if (RMSNorm) {
      out0 = Q6_Vsf_vmpy_VsfVsf(s_sf0, vinv_std);
      out1 = Q6_Vsf_vmpy_VsfVsf(s_sf1, vinv_std);
    } else {
      out0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s_sf0, vmean), vinv_std);
      out1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s_sf1, vmean), vinv_std);
    }

    if (gammaBase) {
      const float* g_ptr = gammaBase + (size_t)c * pack;
      HVX_Vector vg0 = *((const HVX_UVector*)g_ptr);
      HVX_Vector vg1 = *((const HVX_UVector*)(g_ptr + 32));
      HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
      out0 = Q6_Vsf_vmpy_VsfVsf(out0, Q6_V_lo_W(g_deal));
      out1 = Q6_Vsf_vmpy_VsfVsf(out1, Q6_V_hi_W(g_deal));
    }
    if (betaBase) {
      const float* b_ptr = betaBase + (size_t)c * pack;
      HVX_Vector vb0 = *((const HVX_UVector*)b_ptr);
      HVX_Vector vb1 = *((const HVX_UVector*)(b_ptr + 32));
      HVX_VectorPair b_deal = Q6_W_vdeal_VVR(vb1, vb0, -4);
      out0 = Q6_Vsf_vadd_VsfVsf(out0, Q6_V_lo_W(b_deal));
      out1 = Q6_Vsf_vadd_VsfVsf(out1, Q6_V_hi_W(b_deal));
    }

    size_t offset = (size_t)(c * batch + n) * pack;
    HVX_Vector out_hf = Q6_Vhf_vcvt_VsfVsf(out0, out1);
    if (c == fullUnit && tail != 0) {
      out_hf = Q6_V_vmux_QVV(q_tail, out_hf, vzero);
    }
    *((HVX_UVector*)(dstBase + offset)) = out_hf;
  }
}

static inline void htp_ops_add_fuse_rmsnorm_two_batch_no_beta(__fp16* dstBase, __fp16* addOutBase,
                                                              const __fp16* src0Base, const __fp16* src1Base,
                                                              const float* gammaBase, int32_t batch, int32_t n0, int32_t n1,
                                                              int32_t channels, int32_t pack, int32_t fullUnit,
                                                              int32_t tail, int32_t loopUnit, float epsilon,
                                                              __fp16* srcAdd0, __fp16* srcAdd1) {
  HVX_VectorPred q_tail = Q6_Q_vsetq_R(tail * 2);
  HVX_Vector vzero = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum0_0 = Q6_V_vsplat_R(0), vsqsum0_1 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum1_0 = Q6_V_vsplat_R(0), vsqsum1_1 = Q6_V_vsplat_R(0);
  const size_t   src_stride_bytes = (size_t) batch * pack * sizeof(__fp16);
  if (src_stride_bytes < 65536) {
    l2fetch(src0Base + (size_t) n0 * pack, (uint32_t) src_stride_bytes, 2 * VLEN, loopUnit, 0);
    l2fetch(src1Base + (size_t) n0 * pack, (uint32_t) src_stride_bytes, 2 * VLEN, loopUnit, 0);
  }

  for (int c = 0; c < loopUnit; ++c) {
    size_t offset0 = (size_t)(c * batch + n0) * pack;
    size_t offset1 = (size_t)(c * batch + n1) * pack;
    HVX_Vector s00_hf = *((const HVX_UVector*)(src0Base + offset0));
    HVX_Vector s01_hf = *((const HVX_UVector*)(src1Base + offset0));
    HVX_Vector s10_hf = *((const HVX_UVector*)(src0Base + offset1));
    HVX_Vector s11_hf = *((const HVX_UVector*)(src1Base + offset1));
    HVX_Vector add0_hf = Q6_Vhf_vadd_VhfVhf(s00_hf, s01_hf);
    HVX_Vector add1_hf = Q6_Vhf_vadd_VhfVhf(s10_hf, s11_hf);
    if (c == fullUnit && tail != 0) {
      add0_hf = Q6_V_vmux_QVV(q_tail, add0_hf, vzero);
      add1_hf = Q6_V_vmux_QVV(q_tail, add1_hf, vzero);
    }

    *((HVX_UVector*)(srcAdd0 + (size_t)c * pack)) = add0_hf;
    *((HVX_UVector*)(srcAdd1 + (size_t)c * pack)) = add1_hf;
    *((HVX_UVector*)(addOutBase + offset0)) = add0_hf;
    *((HVX_UVector*)(addOutBase + offset1)) = add1_hf;

    HVX_VectorPair sq0 = Q6_Wqf32_vmpy_VhfVhf(add0_hf, add0_hf);
    HVX_VectorPair sq1 = Q6_Wqf32_vmpy_VhfVhf(add1_hf, add1_hf);
    vsqsum0_0          = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0_0, Q6_V_lo_W(sq0));
    vsqsum0_1          = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0_1, Q6_V_hi_W(sq0));
    vsqsum1_0          = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1_0, Q6_V_lo_W(sq1));
    vsqsum1_1          = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1_1, Q6_V_hi_W(sq1));
  }

  float sqsum0      = htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum0_0), Q6_Vsf_equals_Vqf32(vsqsum0_1));
  float sqsum1      = htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum1_0), Q6_Vsf_equals_Vqf32(vsqsum1_1));
  const float denom = (float)channels;
  float inv_std0 = htp_ops_layernorm_fast_rsqrtf(sqsum0 / denom + epsilon);
  float inv_std1 = htp_ops_layernorm_fast_rsqrtf(sqsum1 / denom + epsilon);

  union { float f; int32_t i; } u_inv_std0 = { .f = inv_std0 };
  union { float f; int32_t i; } u_inv_std1 = { .f = inv_std1 };
  HVX_Vector vinv_std0 = Q6_V_vsplat_R(u_inv_std0.i);
  HVX_Vector vinv_std1 = Q6_V_vsplat_R(u_inv_std1.i);

  for (int c = 0; c < loopUnit; ++c) {
    HVX_Vector add0_hf = *((const HVX_UVector*)(srcAdd0 + (size_t)c * pack));
    HVX_Vector add1_hf = *((const HVX_UVector*)(srcAdd1 + (size_t)c * pack));

    // gammaBase is pre-dealt into [g0 (even lanes), g1 (odd lanes)] during VTCM staging.
    const float* g_ptr = gammaBase + (size_t)c * pack;
    HVX_Vector   g0     = *((const HVX_UVector *) g_ptr);
    HVX_Vector   g1     = *((const HVX_UVector *) (g_ptr + 32));
    HVX_Vector scale0 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, vinv_std0),
                                            Q6_Vsf_vmpy_VsfVsf(g1, vinv_std0));
    HVX_Vector scale1 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, vinv_std1),
                                            Q6_Vsf_vmpy_VsfVsf(g1, vinv_std1));

    size_t offset0 = (size_t)(c * batch + n0) * pack;
    size_t offset1 = (size_t)(c * batch + n1) * pack;
    HVX_Vector out0_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(add0_hf, scale0));
    HVX_Vector out1_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(add1_hf, scale1));
    if (c == fullUnit && tail != 0) {
      out0_hf = Q6_V_vmux_QVV(q_tail, out0_hf, vzero);
      out1_hf = Q6_V_vmux_QVV(q_tail, out1_hf, vzero);
    }
    *((HVX_UVector*)(dstBase + offset0)) = out0_hf;
    *((HVX_UVector*)(dstBase + offset1)) = out1_hf;
  }
}

static inline void htp_ops_add_fuse_layernorm_two_batch(__fp16* dstBase, __fp16* addOutBase,
                                                        const __fp16* src0Base, const __fp16* src1Base,
                                                        const float* gammaBase, const float* betaBase,
                                                        int32_t batch, int32_t n0, int32_t n1,
                                                        int32_t channels, int32_t pack,
                                                        int32_t fullUnit, int32_t tail, int32_t loopUnit,
                                                        float epsilon, int32_t RMSNorm,
                                                        __fp16* srcAdd0, __fp16* srcAdd1) {
  if (RMSNorm && betaBase == NULL && gammaBase != NULL) {
    htp_ops_add_fuse_rmsnorm_two_batch_no_beta(dstBase, addOutBase, src0Base, src1Base, gammaBase,
                                               batch, n0, n1, channels, pack, fullUnit, tail, loopUnit,
                                               epsilon, srcAdd0, srcAdd1);
    return;
  }

  HVX_VectorPred q_tail = Q6_Q_vsetq_R(tail * 2);
  HVX_Vector vzero = Q6_V_vsplat_R(0);
  HVX_Vector vsum0_0 = Q6_V_vsplat_R(0), vsum0_1 = Q6_V_vsplat_R(0);
  HVX_Vector vsum1_0 = Q6_V_vsplat_R(0), vsum1_1 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum0_0 = Q6_V_vsplat_R(0), vsqsum0_1 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum1_0 = Q6_V_vsplat_R(0), vsqsum1_1 = Q6_V_vsplat_R(0);

  for (int c = 0; c < loopUnit; ++c) {
    size_t offset0 = (size_t)(c * batch + n0) * pack;
    size_t offset1 = (size_t)(c * batch + n1) * pack;
    HVX_Vector s00_hf = *((const HVX_UVector*)(src0Base + offset0));
    HVX_Vector s01_hf = *((const HVX_UVector*)(src1Base + offset0));
    HVX_Vector s10_hf = *((const HVX_UVector*)(src0Base + offset1));
    HVX_Vector s11_hf = *((const HVX_UVector*)(src1Base + offset1));
    HVX_Vector add0_hf = Q6_Vhf_vadd_VhfVhf(s00_hf, s01_hf);
    HVX_Vector add1_hf = Q6_Vhf_vadd_VhfVhf(s10_hf, s11_hf);
    if (c == fullUnit && tail != 0) {
      add0_hf = Q6_V_vmux_QVV(q_tail, add0_hf, vzero);
      add1_hf = Q6_V_vmux_QVV(q_tail, add1_hf, vzero);
    }

    *((HVX_UVector*)(srcAdd0 + (size_t)c * pack)) = add0_hf;
    *((HVX_UVector*)(srcAdd1 + (size_t)c * pack)) = add1_hf;
    *((HVX_UVector*)(addOutBase + offset0)) = add0_hf;
    *((HVX_UVector*)(addOutBase + offset1)) = add1_hf;

    HVX_VectorPair s0_sf = Q6_Wsf_vcvt_Vhf(add0_hf);
    HVX_VectorPair s1_sf = Q6_Wsf_vcvt_Vhf(add1_hf);
    HVX_Vector s00 = Q6_V_lo_W(s0_sf);
    HVX_Vector s01 = Q6_V_hi_W(s0_sf);
    HVX_Vector s10 = Q6_V_lo_W(s1_sf);
    HVX_Vector s11 = Q6_V_hi_W(s1_sf);

    if (!RMSNorm) {
      vsum0_0 = Q6_Vsf_vadd_VsfVsf(vsum0_0, s00);
      vsum0_1 = Q6_Vsf_vadd_VsfVsf(vsum0_1, s01);
      vsum1_0 = Q6_Vsf_vadd_VsfVsf(vsum1_0, s10);
      vsum1_1 = Q6_Vsf_vadd_VsfVsf(vsum1_1, s11);
    }
    vsqsum0_0 = Q6_Vsf_vadd_VsfVsf(vsqsum0_0, Q6_Vsf_vmpy_VsfVsf(s00, s00));
    vsqsum0_1 = Q6_Vsf_vadd_VsfVsf(vsqsum0_1, Q6_Vsf_vmpy_VsfVsf(s01, s01));
    vsqsum1_0 = Q6_Vsf_vadd_VsfVsf(vsqsum1_0, Q6_Vsf_vmpy_VsfVsf(s10, s10));
    vsqsum1_1 = Q6_Vsf_vadd_VsfVsf(vsqsum1_1, Q6_Vsf_vmpy_VsfVsf(s11, s11));
  }

  float sum0 = 0.0f, sum1 = 0.0f;
  if (!RMSNorm) {
    sum0 = htp_ops_layernorm_reduce_sum2_f32(vsum0_0, vsum0_1);
    sum1 = htp_ops_layernorm_reduce_sum2_f32(vsum1_0, vsum1_1);
  }
  float sqsum0 = htp_ops_layernorm_reduce_sum2_f32(vsqsum0_0, vsqsum0_1);
  float sqsum1 = htp_ops_layernorm_reduce_sum2_f32(vsqsum1_0, vsqsum1_1);

  float mean0 = 0.0f, mean1 = 0.0f;
  if (!RMSNorm) {
    mean0 = sum0 / channels;
    mean1 = sum1 / channels;
  }
  float var0 = sqsum0 / channels;
  float var1 = sqsum1 / channels;
  if (!RMSNorm) {
    var0 -= mean0 * mean0;
    var1 -= mean1 * mean1;
  }
  float inv_std0 = 1.0f / __builtin_sqrtf(var0 + epsilon);
  float inv_std1 = 1.0f / __builtin_sqrtf(var1 + epsilon);

  union { float f; int32_t i; } u_mean0 = { .f = mean0 };
  union { float f; int32_t i; } u_mean1 = { .f = mean1 };
  union { float f; int32_t i; } u_inv_std0 = { .f = inv_std0 };
  union { float f; int32_t i; } u_inv_std1 = { .f = inv_std1 };
  HVX_Vector vmean0 = Q6_V_vsplat_R(u_mean0.i);
  HVX_Vector vmean1 = Q6_V_vsplat_R(u_mean1.i);
  HVX_Vector vinv_std0 = Q6_V_vsplat_R(u_inv_std0.i);
  HVX_Vector vinv_std1 = Q6_V_vsplat_R(u_inv_std1.i);

  for (int c = 0; c < loopUnit; ++c) {
    HVX_Vector add0_hf = *((const HVX_UVector*)(srcAdd0 + (size_t)c * pack));
    HVX_Vector add1_hf = *((const HVX_UVector*)(srcAdd1 + (size_t)c * pack));
    HVX_VectorPair s0_sf = Q6_Wsf_vcvt_Vhf(add0_hf);
    HVX_VectorPair s1_sf = Q6_Wsf_vcvt_Vhf(add1_hf);
    HVX_Vector s00 = Q6_V_lo_W(s0_sf);
    HVX_Vector s01 = Q6_V_hi_W(s0_sf);
    HVX_Vector s10 = Q6_V_lo_W(s1_sf);
    HVX_Vector s11 = Q6_V_hi_W(s1_sf);

    HVX_Vector out00;
    HVX_Vector out01;
    HVX_Vector out10;
    HVX_Vector out11;
    if (RMSNorm) {
      out00 = Q6_Vsf_vmpy_VsfVsf(s00, vinv_std0);
      out01 = Q6_Vsf_vmpy_VsfVsf(s01, vinv_std0);
      out10 = Q6_Vsf_vmpy_VsfVsf(s10, vinv_std1);
      out11 = Q6_Vsf_vmpy_VsfVsf(s11, vinv_std1);
    } else {
      out00 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s00, vmean0), vinv_std0);
      out01 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s01, vmean0), vinv_std0);
      out10 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s10, vmean1), vinv_std1);
      out11 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s11, vmean1), vinv_std1);
    }

    if (gammaBase) {
      const float* g_ptr = gammaBase + (size_t)c * pack;
      HVX_Vector vg0 = *((const HVX_UVector*)g_ptr);
      HVX_Vector vg1 = *((const HVX_UVector*)(g_ptr + 32));
      HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
      HVX_Vector g0 = Q6_V_lo_W(g_deal);
      HVX_Vector g1 = Q6_V_hi_W(g_deal);
      out00 = Q6_Vsf_vmpy_VsfVsf(out00, g0);
      out01 = Q6_Vsf_vmpy_VsfVsf(out01, g1);
      out10 = Q6_Vsf_vmpy_VsfVsf(out10, g0);
      out11 = Q6_Vsf_vmpy_VsfVsf(out11, g1);
    }
    if (betaBase) {
      const float* b_ptr = betaBase + (size_t)c * pack;
      HVX_Vector vb0 = *((const HVX_UVector*)b_ptr);
      HVX_Vector vb1 = *((const HVX_UVector*)(b_ptr + 32));
      HVX_VectorPair b_deal = Q6_W_vdeal_VVR(vb1, vb0, -4);
      HVX_Vector b0 = Q6_V_lo_W(b_deal);
      HVX_Vector b1 = Q6_V_hi_W(b_deal);
      out00 = Q6_Vsf_vadd_VsfVsf(out00, b0);
      out01 = Q6_Vsf_vadd_VsfVsf(out01, b1);
      out10 = Q6_Vsf_vadd_VsfVsf(out10, b0);
      out11 = Q6_Vsf_vadd_VsfVsf(out11, b1);
    }

    size_t offset0 = (size_t)(c * batch + n0) * pack;
    size_t offset1 = (size_t)(c * batch + n1) * pack;
    HVX_Vector out0_hf = Q6_Vhf_vcvt_VsfVsf(out00, out01);
    HVX_Vector out1_hf = Q6_Vhf_vcvt_VsfVsf(out10, out11);
    if (c == fullUnit && tail != 0) {
      out0_hf = Q6_V_vmux_QVV(q_tail, out0_hf, vzero);
      out1_hf = Q6_V_vmux_QVV(q_tail, out1_hf, vzero);
    }
    *((HVX_UVector*)(dstBase + offset0)) = out0_hf;
    *((HVX_UVector*)(dstBase + offset1)) = out1_hf;
  }
}

static inline void htp_ops_add_fuse_layernorm_process_batch_block(HtpOpsAddFuseLayernormTaskState* state,
                                                                  int block_idx, __fp16* srcAdd0,
                                                                  __fp16* srcAdd1) {
  const int n = block_idx * 2;
  if (n + 1 < state->batch) {
    htp_ops_add_fuse_layernorm_two_batch(state->dstBase, state->addOutBase, state->src0Base, state->src1Base,
                                         state->gammaBase, state->betaBase, state->batch, n, n + 1,
                                         state->channels, state->pack, state->fullUnit, state->tail,
                                         state->loopUnit, state->epsilon, state->RMSNorm,
                                         srcAdd0, srcAdd1);
  } else if (n < state->batch) {
    htp_ops_add_fuse_layernorm_one_batch(state->dstBase, state->addOutBase, state->src0Base, state->src1Base,
                                         state->gammaBase, state->betaBase, state->batch, n,
                                         state->channels, state->pack, state->fullUnit, state->tail,
                                         state->loopUnit, state->epsilon, state->RMSNorm,
                                         srcAdd0);
  }
}

static void htp_ops_add_fuse_layernorm_worker(void* data, int worker_index) {
  HtpOpsAddFuseLayernormTaskState* state = (HtpOpsAddFuseLayernormTaskState*)data;
  uint8_t* worker_vtcm = state->workspace_base + (size_t)worker_index * state->worker_vtcm_bytes;
  uint8_t* worker_vtcm_ptr = worker_vtcm;
  __fp16* srcAdd0 = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)state->loopUnit * state->pack * sizeof(__fp16));
  __fp16* srcAdd1 = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)state->loopUnit * state->pack * sizeof(__fp16));

  const int total_blocks = (state->batch + 1) / 2;
  while (1) {
    unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    if ((int)task_id >= total_blocks) {
      break;
    }
    htp_ops_add_fuse_layernorm_process_batch_block(state, (int)task_id, srcAdd0, srcAdd1);
  }

  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

static inline void htp_ops_layer_norm_one_batch(const HtpOpsLayerNormTaskState* state, int o) {
  const int innerSize = state->innerSize;
  const int RMSNorm = state->RMSNorm;
  const uint8_t *srcInner = state->srcBase + (size_t)o * innerSize * sizeof(__fp16);
  uint8_t *dstInner = state->dstBase + (size_t)o * innerSize * sizeof(__fp16);

  float mean = 0.0f;
  float variance = 0.0f;
  float sum = 0.0f;
  float sqsum = 0.0f;

  const _Float16 *s = (const _Float16 *) srcInner;

  int fullUnit = innerSize / 64;

  HVX_Vector vsum0 = Q6_V_vsplat_R(0);
  HVX_Vector vsum1 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum0 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum1 = Q6_V_vsplat_R(0);

  const HVX_Vector *pv_in = (const HVX_Vector *) s;
  int n_vecs = fullUnit;

  for (int i = 0; i < fullUnit; ++i) {
      if (i % PREFETCH_N_VECS == 0) {
          int prefetch_idx = i + PREFETCH_N_VECS;
          if (prefetch_idx < n_vecs) {
              int prefetch_n_vecs = Q6_R_min_RR(n_vecs - prefetch_idx, PREFETCH_N_VECS);
              l2fetch(pv_in + prefetch_idx, VLEN, VLEN, prefetch_n_vecs, 0);
          }
      }

      HVX_Vector s_hf = *((HVX_UVector *)(s + i * 64));
      HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(s_hf);
      HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
      HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);

      if (!RMSNorm) {
          vsum0 = Q6_Vsf_vadd_VsfVsf(vsum0, s_sf0);
          vsum1 = Q6_Vsf_vadd_VsfVsf(vsum1, s_sf1);
      }
      vsqsum0 = Q6_Vsf_vadd_VsfVsf(vsqsum0, Q6_Vsf_vmpy_VsfVsf(s_sf0, s_sf0));
      vsqsum1 = Q6_Vsf_vadd_VsfVsf(vsqsum1, Q6_Vsf_vmpy_VsfVsf(s_sf1, s_sf1));
  }

  if (fullUnit > 0) {
      HVX_Vector vsum = Q6_Vsf_vadd_VsfVsf(vsum0, vsum1);
      HVX_Vector vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum0, vsqsum1);

      vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 64));
      vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 32));
      vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 16));
      vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 8));
      vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 4));

      vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 64));
      vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 32));
      vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 16));
      vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 8));
      vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 4));

      union { HVX_Vector v; float f[32]; } usum = { .v = vsum };
      union { HVX_Vector v; float f[32]; } usqsum = { .v = vsqsum };

      if (!RMSNorm) sum += usum.f[0];
      sqsum += usqsum.f[0];
  }

  #pragma clang loop vectorize(disable)
  for (int i = fullUnit * 64; i < innerSize; ++i) {
    float val = (float) s[i];
    if (!RMSNorm) sum += val;
    sqsum += val * val;
  }
  if (!RMSNorm) mean = sum / innerSize;
  variance = sqsum / innerSize;
  if (!RMSNorm) variance = variance - mean * mean;
  float inv_std = 1.0f / __builtin_sqrtf(variance + state->epsilon);

  _Float16 *d = (_Float16 *) dstInner;
  const float *g = (const float *) state->gammaBase;
  const float *b = (const float *) state->betaBase;

  union { float f; int32_t i; } u_mean = { .f = mean };
  union { float f; int32_t i; } u_inv_std = { .f = inv_std };
  HVX_Vector vmean = Q6_V_vsplat_R(u_mean.i);
  HVX_Vector vinv_std = Q6_V_vsplat_R(u_inv_std.i);

  const HVX_Vector *pv_in2 = (const HVX_Vector *) s;
  const HVX_Vector *pv_g = (const HVX_Vector *) g;
  const HVX_Vector *pv_b = (const HVX_Vector *) b;

  for (int i = 0; i < fullUnit; ++i) {
      if (i % PREFETCH_N_VECS == 0) {
          int prefetch_idx = i + PREFETCH_N_VECS;
          if (prefetch_idx < n_vecs) {
              int prefetch_n_vecs = Q6_R_min_RR(n_vecs - prefetch_idx, PREFETCH_N_VECS);
              l2fetch(pv_in2 + prefetch_idx, VLEN, VLEN, prefetch_n_vecs, 0);
              if (pv_g) {
                  l2fetch(pv_g + prefetch_idx, VLEN, VLEN, prefetch_n_vecs, 0);
              }
              if (pv_b) {
                  l2fetch(pv_b + prefetch_idx, VLEN, VLEN, prefetch_n_vecs, 0);
              }
          }
      }

      HVX_Vector s_hf = *((HVX_UVector *)(s + i * 64));
      HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(s_hf);
      HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
      HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);

      HVX_Vector out0 = Q6_Vsf_vsub_VsfVsf(s_sf0, vmean);
      HVX_Vector out1 = Q6_Vsf_vsub_VsfVsf(s_sf1, vmean);
      out0 = Q6_Vsf_vmpy_VsfVsf(out0, vinv_std);
      out1 = Q6_Vsf_vmpy_VsfVsf(out1, vinv_std);

      if (g) {
          HVX_Vector vg0 = *((HVX_UVector *)(g + i * 64));
          HVX_Vector vg1 = *((HVX_UVector *)(g + i * 64 + 32));
          HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
          out0 = Q6_Vsf_vmpy_VsfVsf(out0, Q6_V_lo_W(g_deal));
          out1 = Q6_Vsf_vmpy_VsfVsf(out1, Q6_V_hi_W(g_deal));
      }
      if (b) {
          HVX_Vector vb0 = *((HVX_UVector *)(b + i * 64));
          HVX_Vector vb1 = *((HVX_UVector *)(b + i * 64 + 32));
          HVX_VectorPair b_deal = Q6_W_vdeal_VVR(vb1, vb0, -4);
          out0 = Q6_Vsf_vadd_VsfVsf(out0, Q6_V_lo_W(b_deal));
          out1 = Q6_Vsf_vadd_VsfVsf(out1, Q6_V_hi_W(b_deal));
      }

      HVX_Vector out_hf = Q6_Vhf_vcvt_VsfVsf(out0, out1);
      *((HVX_UVector *)(d + i * 64)) = out_hf;
  }

  #pragma clang loop vectorize(disable)
  for (int i = fullUnit * 64; i < innerSize; ++i) {
    float val = (float) s[i];
    float norm_val = (val - mean) * inv_std;
    if (g) norm_val *= g[i];
    if (b) norm_val += b[i];
    d[i] = (_Float16) norm_val;
  }
}

static inline void htp_ops_layer_norm_inner16_one_batch(const HtpOpsLayerNormTaskState* state, int o) {
  const _Float16* s = (const _Float16*)(state->srcBase + (size_t)o * 16 * sizeof(__fp16));
  _Float16* d = (_Float16*)(state->dstBase + (size_t)o * 16 * sizeof(__fp16));
  const float* g = (const float*)state->gammaBase;
  const float* b = (const float*)state->betaBase;

  float v0 = (float)s[0], v1 = (float)s[1], v2 = (float)s[2], v3 = (float)s[3];
  float v4 = (float)s[4], v5 = (float)s[5], v6 = (float)s[6], v7 = (float)s[7];
  float v8 = (float)s[8], v9 = (float)s[9], v10 = (float)s[10], v11 = (float)s[11];
  float v12 = (float)s[12], v13 = (float)s[13], v14 = (float)s[14], v15 = (float)s[15];

  float sum = 0.0f;
  if (!state->RMSNorm) {
    sum = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7) +
          (v8 + v9) + (v10 + v11) + (v12 + v13) + (v14 + v15);
  }
  const float sqsum = (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3) +
                      (v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7) +
                      (v8 * v8 + v9 * v9) + (v10 * v10 + v11 * v11) +
                      (v12 * v12 + v13 * v13) + (v14 * v14 + v15 * v15);
  const float mean = state->RMSNorm ? 0.0f : sum * 0.0625f;
  float variance = sqsum * 0.0625f;
  if (!state->RMSNorm) {
    variance -= mean * mean;
  }
  const float inv_std = htp_ops_layernorm_fast_rsqrtf(variance + state->epsilon);

#define HTP_LN16_STORE_BASE(i, value)              \
  do {                                             \
    float norm_val = ((value) - mean) * inv_std;   \
    d[(i)] = (_Float16)norm_val;                   \
  } while (0)
#define HTP_LN16_STORE_G(i, value)                 \
  do {                                             \
    float norm_val = ((value) - mean) * inv_std;   \
    norm_val *= g[(i)];                            \
    d[(i)] = (_Float16)norm_val;                   \
  } while (0)
#define HTP_LN16_STORE_B(i, value)                 \
  do {                                             \
    float norm_val = ((value) - mean) * inv_std;   \
    norm_val += b[(i)];                            \
    d[(i)] = (_Float16)norm_val;                   \
  } while (0)
#define HTP_LN16_STORE_GB(i, value)                \
  do {                                             \
    float norm_val = ((value) - mean) * inv_std;   \
    norm_val *= g[(i)];                            \
    norm_val += b[(i)];                            \
    d[(i)] = (_Float16)norm_val;                   \
  } while (0)
#define HTP_LN16_STORE_ALL(MACRO)     \
  do {                                \
    MACRO(0, v0);                     \
    MACRO(1, v1);                     \
    MACRO(2, v2);                     \
    MACRO(3, v3);                     \
    MACRO(4, v4);                     \
    MACRO(5, v5);                     \
    MACRO(6, v6);                     \
    MACRO(7, v7);                     \
    MACRO(8, v8);                     \
    MACRO(9, v9);                     \
    MACRO(10, v10);                   \
    MACRO(11, v11);                   \
    MACRO(12, v12);                   \
    MACRO(13, v13);                   \
    MACRO(14, v14);                   \
    MACRO(15, v15);                   \
  } while (0)
  if (g != NULL) {
    if (b != NULL) {
      HTP_LN16_STORE_ALL(HTP_LN16_STORE_GB);
    } else {
      HTP_LN16_STORE_ALL(HTP_LN16_STORE_G);
    }
  } else {
    if (b != NULL) {
      HTP_LN16_STORE_ALL(HTP_LN16_STORE_B);
    } else {
      HTP_LN16_STORE_ALL(HTP_LN16_STORE_BASE);
    }
  }
#undef HTP_LN16_STORE_ALL
#undef HTP_LN16_STORE_GB
#undef HTP_LN16_STORE_B
#undef HTP_LN16_STORE_G
#undef HTP_LN16_STORE_BASE
}

static inline void htp_ops_layer_norm_inner16_gb_range(const HtpOpsLayerNormTaskState* state,
                                                       int start, int end) {
  const _Float16* srcBase = (const _Float16*)state->srcBase;
  _Float16* dstBase = (_Float16*)state->dstBase;
  const float* g = (const float*)state->gammaBase;
  const float* b = (const float*)state->betaBase;

  const float g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3];
  const float g4 = g[4], g5 = g[5], g6 = g[6], g7 = g[7];
  const float g8 = g[8], g9 = g[9], g10 = g[10], g11 = g[11];
  const float g12 = g[12], g13 = g[13], g14 = g[14], g15 = g[15];
  const float b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
  const float b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7];
  const float b8 = b[8], b9 = b[9], b10 = b[10], b11 = b[11];
  const float b12 = b[12], b13 = b[13], b14 = b[14], b15 = b[15];

#define HTP_LN16_LOAD_VALUES()                                      \
  float v0 = (float)s[0], v1 = (float)s[1], v2 = (float)s[2], v3 = (float)s[3]; \
  float v4 = (float)s[4], v5 = (float)s[5], v6 = (float)s[6], v7 = (float)s[7]; \
  float v8 = (float)s[8], v9 = (float)s[9], v10 = (float)s[10], v11 = (float)s[11]; \
  float v12 = (float)s[12], v13 = (float)s[13], v14 = (float)s[14], v15 = (float)s[15]

#define HTP_LN16_STORE_GB_CONST(i, value) \
  d[(i)] = (_Float16)(((value) - mean) * inv_std * g##i + b##i)

  int o = start;
  for (; o + 3 < end; o += 4) {
    _Float16* d = dstBase + (size_t)o * 16;
    const _Float16* s = srcBase + (size_t)o * 16;
    HVX_Vector in_hf = vmemu((const HVX_Vector*)s);
    HVX_VectorPair in_sf = Q6_Wsf_vcvt_Vhf(in_hf);
    union { HVX_Vector v; float f[32]; } inEven = { .v = Q6_V_lo_W(in_sf) };
    union { HVX_Vector v; float f[32]; } inOdd = { .v = Q6_V_hi_W(in_sf) };
    union { HVX_Vector v; float f[32]; } outEven;
    union { HVX_Vector v; float f[32]; } outOdd;
    for (int r = 0; r < 4; ++r) {
      const int base = r * 16;
      const int pairBase = base / 2;
      float row[16];
      row[0] = inEven.f[pairBase + 0];
      row[1] = inOdd.f[pairBase + 0];
      row[2] = inEven.f[pairBase + 1];
      row[3] = inOdd.f[pairBase + 1];
      row[4] = inEven.f[pairBase + 2];
      row[5] = inOdd.f[pairBase + 2];
      row[6] = inEven.f[pairBase + 3];
      row[7] = inOdd.f[pairBase + 3];
      row[8] = inEven.f[pairBase + 4];
      row[9] = inOdd.f[pairBase + 4];
      row[10] = inEven.f[pairBase + 5];
      row[11] = inOdd.f[pairBase + 5];
      row[12] = inEven.f[pairBase + 6];
      row[13] = inOdd.f[pairBase + 6];
      row[14] = inEven.f[pairBase + 7];
      row[15] = inOdd.f[pairBase + 7];
      const float sum = (row[0] + row[1]) + (row[2] + row[3]) + (row[4] + row[5]) + (row[6] + row[7]) +
                        (row[8] + row[9]) + (row[10] + row[11]) + (row[12] + row[13]) + (row[14] + row[15]);
      const float sqsum = (row[0] * row[0] + row[1] * row[1]) + (row[2] * row[2] + row[3] * row[3]) +
                          (row[4] * row[4] + row[5] * row[5]) + (row[6] * row[6] + row[7] * row[7]) +
                          (row[8] * row[8] + row[9] * row[9]) + (row[10] * row[10] + row[11] * row[11]) +
                          (row[12] * row[12] + row[13] * row[13]) + (row[14] * row[14] + row[15] * row[15]);
      const float mean = sum * 0.0625f;
      const float variance = sqsum * 0.0625f - mean * mean;
      const float inv_std = htp_ops_layernorm_fast_rsqrtf(variance + state->epsilon);
      outEven.f[pairBase + 0] = (row[0] - mean) * inv_std * g0 + b0;
      outOdd.f[pairBase + 0] = (row[1] - mean) * inv_std * g1 + b1;
      outEven.f[pairBase + 1] = (row[2] - mean) * inv_std * g2 + b2;
      outOdd.f[pairBase + 1] = (row[3] - mean) * inv_std * g3 + b3;
      outEven.f[pairBase + 2] = (row[4] - mean) * inv_std * g4 + b4;
      outOdd.f[pairBase + 2] = (row[5] - mean) * inv_std * g5 + b5;
      outEven.f[pairBase + 3] = (row[6] - mean) * inv_std * g6 + b6;
      outOdd.f[pairBase + 3] = (row[7] - mean) * inv_std * g7 + b7;
      outEven.f[pairBase + 4] = (row[8] - mean) * inv_std * g8 + b8;
      outOdd.f[pairBase + 4] = (row[9] - mean) * inv_std * g9 + b9;
      outEven.f[pairBase + 5] = (row[10] - mean) * inv_std * g10 + b10;
      outOdd.f[pairBase + 5] = (row[11] - mean) * inv_std * g11 + b11;
      outEven.f[pairBase + 6] = (row[12] - mean) * inv_std * g12 + b12;
      outOdd.f[pairBase + 6] = (row[13] - mean) * inv_std * g13 + b13;
      outEven.f[pairBase + 7] = (row[14] - mean) * inv_std * g14 + b14;
      outOdd.f[pairBase + 7] = (row[15] - mean) * inv_std * g15 + b15;
    }
    HVX_Vector out_hf = Q6_Vhf_vcvt_VsfVsf(outEven.v, outOdd.v);
    vmemu((HVX_Vector*)d) = out_hf;
  }

  for (; o < end; ++o) {
    const _Float16* s = srcBase + (size_t)o * 16;
    _Float16* d = dstBase + (size_t)o * 16;
    HTP_LN16_LOAD_VALUES();
    const float sum = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7) +
                      (v8 + v9) + (v10 + v11) + (v12 + v13) + (v14 + v15);
    const float sqsum = (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3) +
                        (v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7) +
                        (v8 * v8 + v9 * v9) + (v10 * v10 + v11 * v11) +
                        (v12 * v12 + v13 * v13) + (v14 * v14 + v15 * v15);
    const float mean = sum * 0.0625f;
    const float variance = sqsum * 0.0625f - mean * mean;
    const float inv_std = htp_ops_layernorm_fast_rsqrtf(variance + state->epsilon);
    HTP_LN16_STORE_GB_CONST(0, v0);
    HTP_LN16_STORE_GB_CONST(1, v1);
    HTP_LN16_STORE_GB_CONST(2, v2);
    HTP_LN16_STORE_GB_CONST(3, v3);
    HTP_LN16_STORE_GB_CONST(4, v4);
    HTP_LN16_STORE_GB_CONST(5, v5);
    HTP_LN16_STORE_GB_CONST(6, v6);
    HTP_LN16_STORE_GB_CONST(7, v7);
    HTP_LN16_STORE_GB_CONST(8, v8);
    HTP_LN16_STORE_GB_CONST(9, v9);
    HTP_LN16_STORE_GB_CONST(10, v10);
    HTP_LN16_STORE_GB_CONST(11, v11);
    HTP_LN16_STORE_GB_CONST(12, v12);
    HTP_LN16_STORE_GB_CONST(13, v13);
    HTP_LN16_STORE_GB_CONST(14, v14);
    HTP_LN16_STORE_GB_CONST(15, v15);
  }

#undef HTP_LN16_STORE_GB_CONST
#undef HTP_LN16_LOAD_VALUES
}

static inline void htp_ops_layer_norm_inner16_range(const HtpOpsLayerNormTaskState* state,
                                                    int start, int end) {
  if (!state->RMSNorm && state->gammaBase != NULL && state->betaBase != NULL) {
    htp_ops_layer_norm_inner16_gb_range(state, start, end);
    return;
  }
  for (int o = start; o < end; ++o) {
    htp_ops_layer_norm_inner16_one_batch(state, o);
  }
}

static void htp_ops_layer_norm_worker(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsLayerNormTaskState* state = (HtpOpsLayerNormTaskState*)data;
  while (1) {
    const int task_id = (int)worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    const int start = task_id * state->grain;
    if (start >= state->outterSize) {
      break;
    }
    int end = start + state->grain;
    if (end > state->outterSize) {
      end = state->outterSize;
    }
    if (state->innerSize == 16) {
      htp_ops_layer_norm_inner16_range(state, start, end);
    } else {
      for (int o = start; o < end; ++o) {
        htp_ops_layer_norm_one_batch(state, o);
      }
    }
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

AEEResult htp_ops_layer_norm(uint8_t* dst, uint8_t* src,
                             uint8_t* gamma, uint8_t* beta,
                             int32_t outterSize, int32_t innerSize, float epsilon, int32_t RMSNorm) {
  if (outterSize <= 0 || innerSize <= 0) return 0;

  HtpOpsLayerNormTaskState state = {};
  state.outterSize = outterSize;
  state.innerSize = innerSize;
  state.epsilon = epsilon;
  state.RMSNorm = RMSNorm;
  state.dstBase = dst;
  state.srcBase = src;
  state.gammaBase = gamma;
  state.betaBase = beta;

  const int n_tasks = htp_ops_layer_norm_pick_task_count(outterSize, innerSize);
  if (n_tasks <= 1) {
    if (innerSize == 16) {
      htp_ops_layer_norm_inner16_range(&state, 0, outterSize);
    } else {
      for (int o = 0; o < outterSize; ++o) {
        htp_ops_layer_norm_one_batch(&state, o);
      }
    }
    return 0;
  }

  state.n_tasks = n_tasks;
  const int taskDivisor = innerSize == 16 ? n_tasks : n_tasks * 4;
  state.grain = (outterSize + taskDivisor - 1) / taskDivisor;
  if (state.grain < 1) {
    state.grain = 1;
  }

  worker_pool_job_t job;
  job.fptr = htp_ops_layer_norm_worker;
  job.dptr = &state;
  worker_pool_synctoken_init(&(state.sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state.sync_ctx));

  return 0;
}

static inline void htp_ops_layer_norm_packed_one_batch(const HtpOpsLayerNormPackedTaskState* state, int n) {
  const int batch = state->batch;
  const int channels = state->channels;
  const int pack = state->pack;
  const int fullUnit = state->fullUnit;
  const int tail = state->tail;
  const int loopUnit = state->loopUnit;
  const int RMSNorm = state->RMSNorm;
  uint8_t* dstBase = state->dstBase;
  const uint8_t* srcBase = state->srcBase;
  const uint8_t* gammaBase = state->gammaBase;
  const uint8_t* betaBase = state->betaBase;
  htp_ops_ln_prefetch_rows(srcBase + (size_t) n * pack * 2, (size_t) batch * pack * 2, loopUnit);
  htp_ops_ln_prefetch_gamma(gammaBase, loopUnit, pack);
  HVX_VectorPred q_tail = Q6_Q_vsetq_R(tail * 2);
  HVX_Vector vzero = Q6_V_vsplat_R(0);

  HVX_Vector vsum0 = Q6_V_vsplat_R(0);
  HVX_Vector vsum1 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum0 = Q6_V_vsplat_R(0);
  HVX_Vector vsqsum1 = Q6_V_vsplat_R(0);

  for (int c = 0; c < loopUnit; ++c) {
    HVX_Vector s_hf = *(HVX_Vector *)(srcBase + (size_t)(c * batch + n) * pack * 2);

    if (c == fullUnit && tail != 0) {
      s_hf = Q6_V_vmux_QVV(q_tail, s_hf, vzero);
    }

    HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(s_hf);
    HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
    HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);

    if (!RMSNorm) {
      vsum0 = Q6_Vsf_vadd_VsfVsf(vsum0, s_sf0);
      vsum1 = Q6_Vsf_vadd_VsfVsf(vsum1, s_sf1);
    }
    vsqsum0 = Q6_Vsf_vadd_VsfVsf(vsqsum0, Q6_Vsf_vmpy_VsfVsf(s_sf0, s_sf0));
    vsqsum1 = Q6_Vsf_vadd_VsfVsf(vsqsum1, Q6_Vsf_vmpy_VsfVsf(s_sf1, s_sf1));
  }

  float sum = 0.0f;
  if (!RMSNorm) {
    sum = htp_ops_layernorm_reduce_sum2_f32(vsum0, vsum1);
  }
  float sqsum = htp_ops_layernorm_reduce_sum2_f32(vsqsum0, vsqsum1);

  float mean = 0.0f;
  if (!RMSNorm) mean = sum / channels;
  float var = sqsum / channels;
  if (!RMSNorm) var = var - mean * mean;
  float inv_std = 1.0f / __builtin_sqrtf(var + state->epsilon);

  union { float f; int32_t i; } u_mean = { .f = mean };
  union { float f; int32_t i; } u_inv_std = { .f = inv_std };
  HVX_Vector vmean = Q6_V_vsplat_R(u_mean.i);
  HVX_Vector vinv_std = Q6_V_vsplat_R(u_inv_std.i);

  const HVX_Vector *pv_g = (const HVX_Vector *) gammaBase;
  const HVX_Vector *pv_b = (const HVX_Vector *) betaBase;

  for (int c = 0; c < loopUnit; ++c) {
    if (c % PREFETCH_N_VECS == 0) {
      int prefetch_idx = c + PREFETCH_N_VECS;
      if (prefetch_idx < loopUnit) {
        int prefetch_n_vecs = Q6_R_min_RR(loopUnit - prefetch_idx, PREFETCH_N_VECS);
        if (pv_g) {
          l2fetch(pv_g + prefetch_idx, VLEN, VLEN, prefetch_n_vecs, 0);
        }
        if (pv_b) {
          l2fetch(pv_b + prefetch_idx, VLEN, VLEN, prefetch_n_vecs, 0);
        }
      }
    }

    HVX_Vector s_hf = *(HVX_Vector *)(srcBase + (size_t)(c * batch + n) * pack * 2);
    HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(s_hf);
    HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
    HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);

    HVX_Vector out0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s_sf0, vmean), vinv_std);
    HVX_Vector out1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s_sf1, vmean), vinv_std);

    if (gammaBase) {
      HVX_Vector vg0 = *(HVX_Vector *)(gammaBase + c * pack * 4);
      HVX_Vector vg1 = *(HVX_Vector *)(gammaBase + c * pack * 4 + 128);
      HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
      out0 = Q6_Vsf_vmpy_VsfVsf(out0, Q6_V_lo_W(g_deal));
      out1 = Q6_Vsf_vmpy_VsfVsf(out1, Q6_V_hi_W(g_deal));
    }
    if (betaBase) {
      HVX_Vector vb0 = *(HVX_Vector *)(betaBase + c * pack * 4);
      HVX_Vector vb1 = *(HVX_Vector *)(betaBase + c * pack * 4 + 128);
      HVX_VectorPair b_deal = Q6_W_vdeal_VVR(vb1, vb0, -4);
      out0 = Q6_Vsf_vadd_VsfVsf(out0, Q6_V_lo_W(b_deal));
      out1 = Q6_Vsf_vadd_VsfVsf(out1, Q6_V_hi_W(b_deal));
    }

    HVX_Vector out_hf = Q6_Vhf_vcvt_VsfVsf(out0, out1);
    *(HVX_Vector *)(dstBase + (size_t)(c * batch + n) * pack * 2) = out_hf;
  }
}

typedef struct {
  const HtpOpsLayerNormPackedTaskState *state;
  const uint8_t                        *zBase;
  int32_t                               t_begin;
  int32_t                               t_end;
  worker_synctoken_t                   *sync;
} HtpOpsLnPackedSliceTask;

static inline void htp_ops_ln_packed_rmsnorm64_range(uint8_t *dstBase, const uint8_t *srcBase, const uint8_t *zBase,
                                                     const uint8_t *gammaBase, int32_t t_begin, int32_t t_end,
                                                     float epsilon) {
  const HVX_Vector     vg0    = *((const HVX_UVector *) gammaBase);
  const HVX_Vector     vg1    = *((const HVX_UVector *) (gammaBase + 128));
  const HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
  const HVX_Vector     g0     = Q6_V_lo_W(g_deal);
  const HVX_Vector     g1     = Q6_V_hi_W(g_deal);
  const HVX_Vector     vzero  = Q6_V_vzero();
  const HVX_Vector     vone   = Q6_Vh_vsplat_R(0x3c00);
  const float          inv64  = 1.0f / 64.0f;

  for (int32_t n = t_begin; n < t_end; ++n) {
    if (n + 8 < t_end) {
      const uint8_t *pfs = srcBase + (size_t) (n + 8) * 128;
      Q6_dcfetch_A((void *) pfs);
      Q6_dcfetch_A((void *) (pfs + 64));
      if (zBase != NULL) {
        const uint8_t *pfz = zBase + (size_t) (n + 8) * 128;
        Q6_dcfetch_A((void *) pfz);
        Q6_dcfetch_A((void *) (pfz + 64));
      }
    }
    const HVX_Vector     s_hf  = *((const HVX_UVector *) (srcBase + (size_t) n * 128));
    const HVX_VectorPair s_sf  = Q6_Wsf_vcvt_Vhf(s_hf);
    const HVX_Vector     s_sf0 = Q6_V_lo_W(s_sf);
    const HVX_Vector     s_sf1 = Q6_V_hi_W(s_sf);
    const HVX_Vector     sq0   = Q6_Vsf_vmpy_VsfVsf(s_sf0, s_sf0);
    const HVX_Vector     sq1   = Q6_Vsf_vmpy_VsfVsf(s_sf1, s_sf1);
    const float          sqsum = htp_ops_layernorm_reduce_sum2_f32(sq0, sq1);
    const float          inv_s = htp_ops_layernorm_fast_rsqrtf(sqsum * inv64 + epsilon);

    union {
      float   f;
      int32_t i;
    } u_inv = { .f = inv_s };

    const HVX_Vector vinv   = Q6_V_vsplat_R(u_inv.i);
    const HVX_Vector out0   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s_sf0, g0), vinv);
    const HVX_Vector out1   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s_sf1, g1), vinv);
    HVX_Vector       out_hf = Q6_Vhf_vcvt_VsfVsf(out0, out1);
    if (zBase != NULL) {
      const HVX_Vector z_hf   = *((const HVX_UVector *) (zBase + (size_t) n * 128));
      const HVX_Vector sig_hf = htp_ops_sigmoid_fp16_pwl_vec(z_hf, vzero, vone);
      out_hf                  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(out_hf, sig_hf));
    }
    *((HVX_UVector *) (dstBase + (size_t) n * 128)) = out_hf;
  }
}

static void htp_ops_layer_norm_packed_slice_worker(void *data, int worker_index) {
  (void) worker_index;
  const HtpOpsLnPackedSliceTask        *t = (const HtpOpsLnPackedSliceTask *) data;
  const HtpOpsLayerNormPackedTaskState *s = t->state;
  if (s->loopUnit == 1 && s->tail == 0 && s->pack == 64 && s->RMSNorm && s->betaBase == NULL && s->gammaBase != NULL) {
    htp_ops_ln_packed_rmsnorm64_range(s->dstBase, s->srcBase, t->zBase, s->gammaBase, t->t_begin, t->t_end, s->epsilon);
  } else {
    for (int32_t n = t->t_begin; n < t->t_end; ++n) {
      htp_ops_layer_norm_packed_one_batch(s, n);
    }
  }
  if (t->sync != NULL) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

AEEResult htp_ops_layer_norm_packed(uint8_t* dst, uint8_t* src,
                                    uint8_t* gamma, uint8_t* beta,
                                    int32_t batch, int32_t channels, float epsilon, int32_t RMSNorm) {
  if (batch <= 0 || channels <= 0) return 0;
  int pack = 4;
#ifdef __HVX_LENGTH__
  pack = __HVX_LENGTH__ / (int32_t)sizeof(int16_t);
#endif

  uint8_t *dstBase = dst;
  const uint8_t *srcBase = src;
  const uint8_t *gammaBase = gamma;
  const uint8_t *betaBase = beta;

  int fullUnit = channels / pack;
  int tail = channels % pack;
  int loopUnit = (channels + pack - 1) / pack;

  HtpOpsLayerNormPackedTaskState state = {};
  state.batch = batch;
  state.channels = channels;
  state.pack = pack;
  state.fullUnit = fullUnit;
  state.tail = tail;
  state.loopUnit = loopUnit;
  state.epsilon = epsilon;
  state.RMSNorm = RMSNorm;
  state.dstBase = dstBase;
  state.srcBase = srcBase;
  state.gammaBase = gammaBase;
  state.betaBase = betaBase;

  int n_tasks = htp_ops_layer_norm_packed_pick_task_count(batch, loopUnit, pack);
  if (n_tasks > 16) {
    n_tasks = 16;
  }
  if (n_tasks <= 1) {
    HtpOpsLnPackedSliceTask t0 = { &state, NULL, 0, batch, NULL };
    htp_ops_layer_norm_packed_slice_worker(&t0, 0);
  } else {
    HtpOpsLnPackedSliceTask tasks[16];
    worker_pool_job_t       jobs[16];
    worker_synctoken_t      sync;
    const int               n_remote = n_tasks - 1;
    for (int w = 0; w < n_tasks; ++w) {
      tasks[w].state   = &state;
      tasks[w].zBase   = NULL;
      tasks[w].t_begin = (int32_t) ((int64_t) batch * w / n_tasks);
      tasks[w].t_end   = (int32_t) ((int64_t) batch * (w + 1) / n_tasks);
      tasks[w].sync    = (w < n_remote) ? &sync : NULL;
    }
    for (int w = 0; w < n_remote; ++w) {
      jobs[w].fptr = htp_ops_layer_norm_packed_slice_worker;
      jobs[w].dptr = &tasks[w];
    }
    worker_pool_synctoken_init(&sync, (unsigned int) n_remote);
    const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                            (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
    htp_ops_layer_norm_packed_slice_worker(&tasks[n_remote], n_remote);
    if (submitted) {
      worker_pool_synctoken_wait(&sync);
    } else {
      for (int w = 0; w < n_remote; ++w) {
        htp_ops_layer_norm_packed_slice_worker(&tasks[w], w);
      }
      worker_pool_synctoken_wait(&sync);
    }
  }
  return 0;
}

AEEResult htp_ops_layer_norm_packed_fuse_sigmoid_mul(uint8_t *dst, const uint8_t *src, const uint8_t *z,
                                                     const uint8_t *gamma, int32_t batch, int32_t channels,
                                                     float epsilon) {
  if (batch <= 0 || channels <= 0) {
    return 0;
  }
  const int pack = __HVX_LENGTH__ / (int32_t) sizeof(int16_t);
  if (pack != 64 || channels != 64 || gamma == NULL || dst == NULL || src == NULL || z == NULL) {
    return -99;
  }
  HtpOpsLayerNormPackedTaskState state = {};
  state.batch                          = batch;
  state.channels                       = channels;
  state.pack                           = pack;
  state.fullUnit                       = 1;
  state.tail                           = 0;
  state.loopUnit                       = 1;
  state.epsilon                        = epsilon;
  state.RMSNorm                        = 1;
  state.dstBase                        = dst;
  state.srcBase                        = src;
  state.gammaBase                      = gamma;
  state.betaBase                       = NULL;

  int n_tasks = 1;
  if (batch >= 128 && g_max_num_workers > 1) {
    n_tasks = (int) g_max_num_workers;
    if (n_tasks > 16) {
      n_tasks = 16;
    }
    if (n_tasks > batch / 32) {
      n_tasks = batch / 32;
    }
    if (n_tasks < 1) {
      n_tasks = 1;
    }
  }
  if (n_tasks <= 1) {
    htp_ops_ln_packed_rmsnorm64_range(dst, src, z, gamma, 0, batch, epsilon);
    return 0;
  }
  HtpOpsLnPackedSliceTask tasks[16];
  worker_pool_job_t       jobs[16];
  worker_synctoken_t      sync;
  const int               n_remote = n_tasks - 1;
  for (int w = 0; w < n_tasks; ++w) {
    tasks[w].state   = &state;
    tasks[w].zBase   = z;
    tasks[w].t_begin = (int32_t) ((int64_t) batch * w / n_tasks);
    tasks[w].t_end   = (int32_t) ((int64_t) batch * (w + 1) / n_tasks);
    tasks[w].sync    = (w < n_remote) ? &sync : NULL;
  }
  for (int w = 0; w < n_remote; ++w) {
    jobs[w].fptr = htp_ops_layer_norm_packed_slice_worker;
    jobs[w].dptr = &tasks[w];
  }
  worker_pool_synctoken_init(&sync, (unsigned int) n_remote);
  const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                          (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
  htp_ops_layer_norm_packed_slice_worker(&tasks[n_remote], n_remote);
  if (submitted) {
    worker_pool_synctoken_wait(&sync);
  } else {
    for (int w = 0; w < n_remote; ++w) {
      htp_ops_layer_norm_packed_slice_worker(&tasks[w], w);
    }
    worker_pool_synctoken_wait(&sync);
  }
  return 0;
}

typedef struct {
  uint8_t            *dstBase;
  const uint8_t      *xBase;
  const uint8_t      *zBase;
  const uint8_t      *gammaBase;
  int32_t             T;
  int32_t             Hv;
  float               epsilon;
  int32_t             h_begin;
  int32_t             h_end;
  worker_synctoken_t *sync;
} HtpOpsLn64SigMulT2PTask;

static void htp_ops_ln64_sigmul_t2p_worker(void *data, int worker_index) {
  (void) worker_index;
  const HtpOpsLn64SigMulT2PTask *task   = (const HtpOpsLn64SigMulT2PTask *) data;
  const HVX_Vector               vg0    = *((const HVX_UVector *) task->gammaBase);
  const HVX_Vector               vg1    = *((const HVX_UVector *) (task->gammaBase + 128));
  const HVX_VectorPair           g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
  const HVX_Vector               g0     = Q6_V_lo_W(g_deal);
  const HVX_Vector               g1     = Q6_V_hi_W(g_deal);
  const HVX_Vector               vzero  = Q6_V_vzero();
  const HVX_Vector               vone   = Q6_Vh_vsplat_R(0x3c00);
  const float                    inv64  = 1.0f / 64.0f;
  const int32_t                  T      = task->T;
  const int32_t                  Hv     = task->Hv;
  const size_t                   xStep  = (size_t) Hv * 128;

  for (int32_t h = task->h_begin; h < task->h_end; ++h) {
    const uint8_t *xp = task->xBase + (size_t) h * 128;
    const uint8_t *zp = task->zBase + (size_t) h * (size_t) T * 128;
    uint8_t       *dp = task->dstBase + (size_t) h * (size_t) T * 128;
    for (int32_t t = 0; t < T; ++t) {
      if (t + 8 < T) {
        const uint8_t *pfx = xp + (size_t) (t + 8) * xStep;
        const uint8_t *pfz = zp + (size_t) (t + 8) * 128;
        Q6_dcfetch_A((void *) pfx);
        Q6_dcfetch_A((void *) (pfx + 64));
        Q6_dcfetch_A((void *) pfz);
        Q6_dcfetch_A((void *) (pfz + 64));
      }
      const HVX_Vector     s_hf  = *((const HVX_UVector *) (xp + (size_t) t * xStep));
      const HVX_Vector     z_hf  = *((const HVX_UVector *) (zp + (size_t) t * 128));
      const HVX_VectorPair s_sf  = Q6_Wsf_vcvt_Vhf(s_hf);
      const HVX_Vector     s_sf0 = Q6_V_lo_W(s_sf);
      const HVX_Vector     s_sf1 = Q6_V_hi_W(s_sf);
      const HVX_Vector     sq0   = Q6_Vsf_vmpy_VsfVsf(s_sf0, s_sf0);
      const HVX_Vector     sq1   = Q6_Vsf_vmpy_VsfVsf(s_sf1, s_sf1);
      const float          sqsum = htp_ops_layernorm_reduce_sum2_f32(sq0, sq1);
      const float          inv_s = htp_ops_layernorm_fast_rsqrtf(sqsum * inv64 + task->epsilon);

      union {
        float   f;
        int32_t i;
      } u_inv = { .f = inv_s };

      const HVX_Vector vinv                      = Q6_V_vsplat_R(u_inv.i);
      const HVX_Vector out0                      = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s_sf0, g0), vinv);
      const HVX_Vector out1                      = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s_sf1, g1), vinv);
      const HVX_Vector ln_hf                     = Q6_Vhf_vcvt_VsfVsf(out0, out1);
      const HVX_Vector sig_hf                    = htp_ops_sigmoid_fp16_pwl_vec(z_hf, vzero, vone);
      *((HVX_UVector *) (dp + (size_t) t * 128)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ln_hf, sig_hf));
    }
  }
  if (task->sync != NULL) {
    worker_pool_synctoken_jobdone(task->sync);
  }
}

#define LN_DMA_MAX_WORKERS 16
#define LN_DMA_MAX_DESCS   128
static _Alignas(64) dma_desc_1d_t g_ln_dma_descs[LN_DMA_MAX_WORKERS][LN_DMA_MAX_DESCS];

static inline void ln_prep_1d(dma_desc_1d_t *d, const void *src, void *dst, size_t len, int src_bypass, int dst_bypass,
                              dma_desc_1d_t *next) {
  memset(d, 0, sizeof(*d));
  d->length     = (uint32_t) len;
  d->src        = (uint32_t) (uintptr_t) src;
  d->dst        = (uint32_t) (uintptr_t) dst;
  d->next       = (uint32_t) (uintptr_t) next;
  d->type       = DMA_DESC_TYPE_1D;
  d->src_bypass = (unsigned) src_bypass;
  d->dst_bypass = (unsigned) dst_bypass;
  d->ordered    = 1;
  d->dstate     = DMA_DESC_DSTATE_PENDING;
}

static inline void ln_dmstart_chain(dma_desc_1d_t *descs, int nd) {
  const uintptr_t start = (uintptr_t) descs & ~(uintptr_t) 63;
  const uintptr_t end   = ((uintptr_t) (descs + nd) + 63) & ~(uintptr_t) 63;
  for (uintptr_t p = start; p < end; p += 64) {
    asm volatile("release(%0):at" ::"r"(p) : "memory");
  }
  Q6_dmstart_A(descs);
}

// Fuses the 10-op LinearAttn post-processing chain:
//   x[T, Hv, 64] (from LINEAR_ATTN) + z[Hv, T, 64] (pack-64 from in_proj_z)
//   -> dst[Hv, T, 64] (pack-64 for out_proj) = RMSNorm64(x, gamma) * Sigmoid(z)
// When dst aliases x or z (partial or transpose overlap), stages dst into VTCM first, then copies
// back to DDR after all workers finish so there is zero read-write hazard.
AEEResult htp_ops_ln64_sigmoid_mul_t2p(uint8_t *dst, const uint8_t *x, const uint8_t *z, const uint8_t *gamma,
                                       int32_t T, int32_t Hv, float epsilon, int32_t dstAliasesInput) {
  if (T <= 0 || Hv <= 0) {
    return 0;
  }
  const int pack = __HVX_LENGTH__ / (int32_t) sizeof(int16_t);
  if (pack != 64 || dst == NULL || x == NULL || z == NULL || gamma == NULL) {
    return -99;
  }
  const size_t totalBytes = (size_t) T * (size_t) Hv * 128;
  uint8_t     *writeDst   = dst;
  if (dstAliasesInput) {
    const size_t vtcmSize = (size_t) vtcm_manager_get_vtcm_size();
    if (!vtcm_manager_is_acquired() || totalBytes + 4096 > vtcmSize) {
      return -99;
    }
    uint8_t *vptr = (uint8_t *) vtcm_manager_get_vtcm_base();
    writeDst      = (uint8_t *) vtcm_seq_alloc(&vptr, totalBytes);
    if (writeDst == NULL) {
      return -99;
    }
  }
  int n_tasks = 1;
  if (T >= 16 && Hv >= 2 && g_max_num_workers > 1) {
    n_tasks = (int) g_max_num_workers;
    if (n_tasks > 16) {
      n_tasks = 16;
    }
    if (n_tasks > Hv) {
      n_tasks = Hv;
    }
  }
  if (n_tasks <= 1) {
    HtpOpsLn64SigMulT2PTask t0 = { writeDst, x, z, gamma, T, Hv, epsilon, 0, Hv, NULL };
    htp_ops_ln64_sigmul_t2p_worker(&t0, 0);
  } else {
    HtpOpsLn64SigMulT2PTask tasks[16];
    worker_pool_job_t       jobs[16];
    worker_synctoken_t      sync;
    const int               n_remote = n_tasks - 1;
    for (int w = 0; w < n_tasks; ++w) {
      tasks[w].dstBase   = writeDst;
      tasks[w].xBase     = x;
      tasks[w].zBase     = z;
      tasks[w].gammaBase = gamma;
      tasks[w].T         = T;
      tasks[w].Hv        = Hv;
      tasks[w].epsilon   = epsilon;
      tasks[w].h_begin   = (int32_t) ((int64_t) Hv * w / n_tasks);
      tasks[w].h_end     = (int32_t) ((int64_t) Hv * (w + 1) / n_tasks);
      tasks[w].sync      = (w < n_remote) ? &sync : NULL;
    }
    for (int w = 0; w < n_remote; ++w) {
      jobs[w].fptr = htp_ops_ln64_sigmul_t2p_worker;
      jobs[w].dptr = &tasks[w];
    }
    worker_pool_synctoken_init(&sync, (unsigned int) n_remote);
    const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                            (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
    htp_ops_ln64_sigmul_t2p_worker(&tasks[n_remote], n_remote);
    if (submitted) {
      worker_pool_synctoken_wait(&sync);
    } else {
      for (int w = 0; w < n_remote; ++w) {
        htp_ops_ln64_sigmul_t2p_worker(&tasks[w], w);
      }
      worker_pool_synctoken_wait(&sync);
    }
  }
  if (dstAliasesInput) {
    // DMA writeDst (VTCM) -> dst (DDR/L2) in one 1D transfer (~8 us for 512 KB).
    dma_desc_1d_t *desc = &g_ln_dma_descs[0][0];
    ln_prep_1d(desc, writeDst, dst, totalBytes, 1, 0, NULL);
    dma_wait_for_idle();
    ln_dmstart_chain(desc, 1);
    dma_wait_for_idle();
  }
  return 0;
}

static inline void htp_ops_add_fuse_rmsnorm_vtcm_block(__fp16 *vtcm_s0, const __fp16 *vtcm_s1, const __fp16 *vtcm_s2,
                                                       const uint16_t *scale1Base, int32_t tok0, __fp16 *vtcm_dst,
                                                       __fp16 *hmxActVtcm, const float *gammaBase, int32_t blk_T,
                                                       int32_t stride_T, int32_t channels, int32_t loopUnit,
                                                       float epsilon) {
  const float  denom      = (float) channels;
  const size_t pack_elems = (size_t) stride_T * 64;
  const int    kp         = loopUnit * 2;
  int32_t      n          = 0;
  for (; n + 2 <= blk_T; n += 2) {
    const HVX_Vector vs0       = scale1Base ? Q6_Vh_vsplat_R(scale1Base[(size_t) (tok0 + n) * 64]) : Q6_V_vzero();
    const HVX_Vector vs1       = scale1Base ? Q6_Vh_vsplat_R(scale1Base[(size_t) (tok0 + n + 1) * 64]) : Q6_V_vzero();
    HVX_Vector       vsqsum0_0 = Q6_V_vzero(), vsqsum0_1 = Q6_V_vzero();
    HVX_Vector       vsqsum1_0 = Q6_V_vzero(), vsqsum1_1 = Q6_V_vzero();
    for (int32_t c = 0; c < loopUnit; ++c) {
      const size_t off = (size_t) c * pack_elems + (size_t) n * 64;
      HVX_Vector   s00 = vmem((const HVX_Vector *) (vtcm_s0 + off));
      HVX_Vector   s01 = vmem((const HVX_Vector *) (vtcm_s1 + off));
      HVX_Vector   s10 = vmem((const HVX_Vector *) (vtcm_s0 + off + 64));
      HVX_Vector   s11 = vmem((const HVX_Vector *) (vtcm_s1 + off + 64));
      if (scale1Base != NULL) {
        s01 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s01, vs0));
        s11 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s11, vs1));
      }
      if (vtcm_s2 != NULL) {
        s01 = Q6_Vhf_vadd_VhfVhf(s01, vmem((const HVX_Vector *) (vtcm_s2 + off)));
        s11 = Q6_Vhf_vadd_VhfVhf(s11, vmem((const HVX_Vector *) (vtcm_s2 + off + 64)));
      }
      HVX_Vector a0                             = Q6_Vhf_vadd_VhfVhf(s00, s01);
      HVX_Vector a1                             = Q6_Vhf_vadd_VhfVhf(s10, s11);
      vmem((HVX_Vector *) (vtcm_s0 + off))      = a0;
      vmem((HVX_Vector *) (vtcm_s0 + off + 64)) = a1;
      HVX_VectorPair sq0                        = Q6_Wqf32_vmpy_VhfVhf(a0, a0);
      HVX_VectorPair sq1                        = Q6_Wqf32_vmpy_VhfVhf(a1, a1);
      vsqsum0_0                                 = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0_0, Q6_V_lo_W(sq0));
      vsqsum0_1                                 = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0_1, Q6_V_hi_W(sq0));
      vsqsum1_0                                 = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1_0, Q6_V_lo_W(sq1));
      vsqsum1_1                                 = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1_1, Q6_V_hi_W(sq1));
    }
    const float sqsum0 =
      htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum0_0), Q6_Vsf_equals_Vqf32(vsqsum0_1));
    const float sqsum1 =
      htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum1_0), Q6_Vsf_equals_Vqf32(vsqsum1_1));
    const float inv_std0 = htp_ops_layernorm_fast_rsqrtf(sqsum0 / denom + epsilon);
    const float inv_std1 = htp_ops_layernorm_fast_rsqrtf(sqsum1 / denom + epsilon);

    union {
      float   f;
      int32_t i;
    } u0 = { .f = inv_std0 }, u1 = { .f = inv_std1 };

    const HVX_Vector vinv0 = Q6_V_vsplat_R(u0.i);
    const HVX_Vector vinv1 = Q6_V_vsplat_R(u1.i);
    const int32_t    tok   = tok0 + n;
    const int32_t    ox    = tok >> 5;
    const int32_t    r     = tok & 31;
    __fp16          *oxAct = hmxActVtcm != NULL ? (hmxActVtcm + (size_t) ox * (size_t) kp * 1024u) : NULL;
    for (int32_t c = 0; c < loopUnit; ++c) {
      const size_t off    = (size_t) c * pack_elems + (size_t) n * 64;
      HVX_Vector   a0     = vmem((const HVX_Vector *) (vtcm_s0 + off));
      HVX_Vector   a1     = vmem((const HVX_Vector *) (vtcm_s0 + off + 64));
      const float *gp     = gammaBase + (size_t) c * 64;
      HVX_Vector   g0     = vmem((const HVX_Vector *) gp);
      HVX_Vector   g1     = vmem((const HVX_Vector *) (gp + 32));
      HVX_Vector   scale0 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, vinv0), Q6_Vsf_vmpy_VsfVsf(g1, vinv0));
      HVX_Vector   scale1 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, vinv1), Q6_Vsf_vmpy_VsfVsf(g1, vinv1));
      HVX_Vector   d0     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, scale0));
      HVX_Vector   d1     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a1, scale1));
      if (vtcm_dst != NULL) {
        vmem((HVX_Vector *) (vtcm_dst + off))      = d0;
        vmem((HVX_Vector *) (vtcm_dst + off + 64)) = d1;
      }
      if (oxAct != NULL) {
        __fp16        *tile0                                                  = oxAct + (size_t) (c * 2) * 1024u;
        HVX_VectorPair vp                                                     = Q6_W_vdeal_VVR(d1, d0, 64);
        vmem((HVX_Vector *) ((uint8_t *) tile0 + (size_t) r * 64u))           = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        vmem((HVX_Vector *) ((uint8_t *) (tile0 + 1024u) + (size_t) r * 64u)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
      }
    }
  }
  if (n < blk_T) {
    const HVX_Vector vs0     = scale1Base ? Q6_Vh_vsplat_R(scale1Base[(size_t) (tok0 + n) * 64]) : Q6_V_vzero();
    HVX_Vector       vsqsum0 = Q6_V_vzero(), vsqsum1 = Q6_V_vzero();
    for (int32_t c = 0; c < loopUnit; ++c) {
      const size_t off = (size_t) c * pack_elems + (size_t) n * 64;
      HVX_Vector   s01 = vmem((const HVX_Vector *) (vtcm_s1 + off));
      if (scale1Base != NULL) {
        s01 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s01, vs0));
      }
      if (vtcm_s2 != NULL) {
        s01 = Q6_Vhf_vadd_VhfVhf(s01, vmem((const HVX_Vector *) (vtcm_s2 + off)));
      }
      HVX_Vector a0                        = Q6_Vhf_vadd_VhfVhf(vmem((const HVX_Vector *) (vtcm_s0 + off)), s01);
      vmem((HVX_Vector *) (vtcm_s0 + off)) = a0;
      HVX_VectorPair sq0                   = Q6_Wqf32_vmpy_VhfVhf(a0, a0);
      vsqsum0                              = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0, Q6_V_lo_W(sq0));
      vsqsum1                              = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1, Q6_V_hi_W(sq0));
    }
    const float sqsum0 = htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum0), Q6_Vsf_equals_Vqf32(vsqsum1));
    const float inv_std0 = htp_ops_layernorm_fast_rsqrtf(sqsum0 / denom + epsilon);

    union {
      float   f;
      int32_t i;
    } u0 = { .f = inv_std0 };

    const HVX_Vector vinv0 = Q6_V_vsplat_R(u0.i);
    if (vtcm_dst != NULL) {
      for (int32_t c = 0; c < loopUnit; ++c) {
        const size_t off    = (size_t) c * pack_elems + (size_t) n * 64;
        HVX_Vector   a0     = vmem((const HVX_Vector *) (vtcm_s0 + off));
        const float *gp     = gammaBase + (size_t) c * 64;
        HVX_Vector   g0     = vmem((const HVX_Vector *) gp);
        HVX_Vector   g1     = vmem((const HVX_Vector *) (gp + 32));
        HVX_Vector   scale0 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, vinv0), Q6_Vsf_vmpy_VsfVsf(g1, vinv0));
        vmem((HVX_Vector *) (vtcm_dst + off)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, scale0));
      }
    }
  }
}

typedef struct {
  __fp16             *dstBase;
  __fp16             *addOutBase;
  const __fp16       *src0Base;
  const __fp16       *src1Base;
  const __fp16       *src2Base;
  const uint16_t     *scale1Base;
  const float        *gammaBase;
  int32_t             batch;
  int32_t             channels;
  int32_t             loopUnit;
  int32_t             blockT;
  float               epsilon;
  uint8_t            *vtcm_base;
  size_t              slot_bytes;
  size_t              worker_bytes;
  worker_synctoken_t *sync;
  int32_t             t_begin;
  int32_t             t_end;
  int32_t             slot_id;
  int32_t             add_out_in_vtcm;
  int32_t             dst_in_vtcm;
  __fp16             *hmxActVtcm;
} HtpOpsAddFuseRmsNormDmaTask;

static inline int ln_append_in_descs(dma_desc_1d_t *descs, int nd, const HtpOpsAddFuseRmsNormDmaTask *t,
                                     __fp16 *vtcm_s0, __fp16 *vtcm_s1, __fp16 *vtcm_s2, int32_t tok0, int32_t blk_T) {
  const size_t bytes        = (size_t) blk_T * 128;
  const size_t ddr_pack_el  = (size_t) t->batch * 64;
  const size_t vtcm_pack_el = (size_t) t->blockT * 64;
  for (int32_t c = 0; c < t->loopUnit; ++c) {
    const size_t ddr_off  = (size_t) c * ddr_pack_el + (size_t) tok0 * 64;
    const size_t vtcm_off = (size_t) c * vtcm_pack_el;
    ln_prep_1d(&descs[nd], t->src0Base + ddr_off, vtcm_s0 + vtcm_off, bytes, 0, 1, NULL);
    if (nd > 0) {
      descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
    }
    ++nd;
  }
  for (int32_t c = 0; c < t->loopUnit; ++c) {
    const size_t ddr_off  = (size_t) c * ddr_pack_el + (size_t) tok0 * 64;
    const size_t vtcm_off = (size_t) c * vtcm_pack_el;
    ln_prep_1d(&descs[nd], t->src1Base + ddr_off, vtcm_s1 + vtcm_off, bytes, 0, 1, NULL);
    if (nd > 0) {
      descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
    }
    ++nd;
  }
  if (t->src2Base != NULL) {
    for (int32_t c = 0; c < t->loopUnit; ++c) {
      const size_t ddr_off  = (size_t) c * ddr_pack_el + (size_t) tok0 * 64;
      const size_t vtcm_off = (size_t) c * vtcm_pack_el;
      ln_prep_1d(&descs[nd], t->src2Base + ddr_off, vtcm_s2 + vtcm_off, bytes, 0, 1, NULL);
      if (nd > 0) {
        descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
      }
      ++nd;
    }
  }
  return nd;
}

static inline int ln_append_out_descs(dma_desc_1d_t *descs, int nd, const HtpOpsAddFuseRmsNormDmaTask *t,
                                      const __fp16 *vtcm_add, const __fp16 *vtcm_dst, int32_t tok0, int32_t blk_T) {
  const size_t bytes        = (size_t) blk_T * 128;
  const size_t ddr_pack_el  = (size_t) t->batch * 64;
  const size_t vtcm_pack_el = (size_t) t->blockT * 64;
  if (!t->add_out_in_vtcm) {
    for (int32_t c = 0; c < t->loopUnit; ++c) {
      const size_t ddr_off  = (size_t) c * ddr_pack_el + (size_t) tok0 * 64;
      const size_t vtcm_off = (size_t) c * vtcm_pack_el;
      ln_prep_1d(&descs[nd], vtcm_add + vtcm_off, t->addOutBase + ddr_off, bytes, 0, 0, NULL);
      if (nd > 0) {
        descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
      }
      ++nd;
    }
  }
  if (!t->dst_in_vtcm) {
    for (int32_t c = 0; c < t->loopUnit; ++c) {
      const size_t ddr_off  = (size_t) c * ddr_pack_el + (size_t) tok0 * 64;
      const size_t vtcm_off = (size_t) c * vtcm_pack_el;
      ln_prep_1d(&descs[nd], vtcm_dst + vtcm_off, t->dstBase + ddr_off, bytes, 0, 0, NULL);
      if (nd > 0) {
        descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
      }
      ++nd;
    }
  }
  return nd;
}

static inline void ln_copy_block_to_vtcm(__fp16 *vtcmOut, const __fp16 *vtcmBlk, int32_t batch, int32_t tok0,
                                         int32_t blk_T, int32_t blockT, int32_t loopUnit) {
  const size_t out_pack_el = (size_t) batch * 64;
  const size_t blk_pack_el = (size_t) blockT * 64;
  for (int32_t c = 0; c < loopUnit; ++c) {
    __fp16       *dp = vtcmOut + (size_t) c * out_pack_el + (size_t) tok0 * 64;
    const __fp16 *sp = vtcmBlk + (size_t) c * blk_pack_el;
    for (int32_t i = 0; i < blk_T; ++i) {
      *((HVX_Vector *) (dp + (size_t) i * 64)) = *((const HVX_Vector *) (sp + (size_t) i * 64));
    }
  }
}

static void htp_ops_add_fuse_rmsnorm_dma_worker(void *data, int worker_index) {
  (void) worker_index;
  const HtpOpsAddFuseRmsNormDmaTask *t = (const HtpOpsAddFuseRmsNormDmaTask *) data;
  if (t->t_begin < t->t_end) {
    const int32_t T         = t->blockT;
    const int32_t total     = t->t_end - t->t_begin;
    const int32_t n_blocks  = (total + T - 1) / T;
    const size_t  buf_bytes = (size_t) t->loopUnit * (size_t) T * 128;
    const int     has_s2    = (t->src2Base != NULL);
    uint8_t      *wbase     = t->vtcm_base + (size_t) t->slot_id * t->worker_bytes;
    __fp16       *s0[3];
    __fp16       *s1[3];
    __fp16       *s2[3];
    __fp16       *dst[3];
    for (int s = 0; s < 3; ++s) {
      uint8_t *sb = wbase + (size_t) s * t->slot_bytes;
      s0[s]       = (__fp16 *) sb;
      s1[s]       = (__fp16 *) (sb + buf_bytes);
      s2[s]       = has_s2 ? (__fp16 *) (sb + 2 * buf_bytes) : NULL;
      dst[s]      = (__fp16 *) (sb + (has_s2 ? 3 : 2) * buf_bytes);
    }
    dma_desc_1d_t *descs = g_ln_dma_descs[t->slot_id];

    // Prime block 0 IN into slot 0.
    const int32_t b0_T = total < T ? total : T;
    const int     nd0  = ln_append_in_descs(descs, 0, t, s0[0], s1[0], s2[0], t->t_begin, b0_T);
    ln_dmstart_chain(descs, nd0);
    dma_wait_for_idle();

    for (int32_t blk = 0; blk < n_blocks; ++blk) {
      const int     cur   = blk % 3;
      const int     nxt   = (blk + 1) % 3;
      const int     prv   = (blk + 2) % 3;
      const int32_t tok0  = t->t_begin + blk * T;
      const int32_t rem   = t->t_end - tok0;
      const int32_t blk_T = rem < T ? rem : T;

      int nd = 0;
      if (blk > 0) {
        const int32_t p_tok0 = t->t_begin + (blk - 1) * T;
        nd                   = ln_append_out_descs(descs, nd, t, s0[prv], dst[prv], p_tok0, T);
      }
      if (blk + 1 < n_blocks) {
        const int32_t n_tok0 = t->t_begin + (blk + 1) * T;
        const int32_t n_rem  = t->t_end - n_tok0;
        const int32_t n_T    = n_rem < T ? n_rem : T;
        nd                   = ln_append_in_descs(descs, nd, t, s0[nxt], s1[nxt], s2[nxt], n_tok0, n_T);
      }
      if (nd > 0) {
        ln_dmstart_chain(descs, nd);
      }
      htp_ops_add_fuse_rmsnorm_vtcm_block(s0[cur], s1[cur], s2[cur], t->scale1Base, tok0, dst[cur], t->hmxActVtcm,
                                          t->gammaBase, blk_T, T, t->channels, t->loopUnit, t->epsilon);
      if (t->add_out_in_vtcm) {
        ln_copy_block_to_vtcm(t->addOutBase, s0[cur], t->batch, tok0, blk_T, T, t->loopUnit);
      }
      if (t->dst_in_vtcm && dst[cur] != NULL) {
        ln_copy_block_to_vtcm(t->dstBase, dst[cur], t->batch, tok0, blk_T, T, t->loopUnit);
      }
      if (nd > 0) {
        dma_wait_for_idle();
      }
      if (blk + 1 >= n_blocks) {
        const int nd_last = ln_append_out_descs(descs, 0, t, s0[cur], dst[cur], tok0, blk_T);
        if (nd_last > 0) {
          ln_dmstart_chain(descs, nd_last);
          dma_wait_for_idle();
        }
      }
    }
  }
  if (t->sync != NULL) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

AEEResult htp_ops_add_fuse_layernorm_stage(uint8_t *dst, uint8_t *add_out, uint8_t *src0, uint8_t *src1, uint8_t *gamma,
                                           uint8_t *beta, int32_t batch, int32_t channels, float epsilon,
                                           int32_t RMSNorm, int32_t hmx_act_mode) {
  if (batch <= 0 || channels <= 0) return 0;
  int pack = __HVX_LENGTH__ / (int32_t)sizeof(int16_t);
  int fullUnit = channels / pack;
  int tail = channels % pack;
  int loopUnit = (channels + pack - 1) / pack;

  __fp16* dstBase = (__fp16*)dst;
  __fp16* addOutBase = (__fp16*)add_out;
  const __fp16* src0Base = (const __fp16*)src0;
  const __fp16* src1Base = (const __fp16*)src1;
  const float* gammaBase = (const float*)gamma;
  const float* betaBase = (const float*)beta;

  size_t dataBytes  = (size_t) batch * loopUnit * pack * 2;
  size_t paramBytes = (size_t) loopUnit * pack * 4;

  // One row reads gamma once: straight from DDR (prefetched), not through a scalar copy into VTCM.
  if (batch == 1 && RMSNorm && betaBase == NULL && gammaBase != NULL) {
    htp_ops_add_fuse_rmsnorm_one_batch_no_beta(dstBase, addOutBase, src0Base, src1Base, gammaBase, batch, 0, channels,
                                               pack, fullUnit, tail, loopUnit, epsilon, NULL);
    return 0;
  }

  const int want_hmx_act = hmx_act_mode > 0 && RMSNorm && betaBase == NULL && gammaBase != NULL && tail == 0 &&
                           batch >= 64 && (batch & 31) == 0 && dstBase != addOutBase &&
                           4 * loopUnit <= LN_DMA_MAX_DESCS;

  uint8_t     *vtcm_base     = (uint8_t *) vtcm_manager_get_vtcm_base();
  const size_t vtcm_total    = (size_t) vtcm_manager_get_vtcm_size();
  uint8_t     *vtcm_ptr      = vtcm_base;
  const int    n_tasks       = htp_ops_add_fuse_layernorm_pick_task_count(batch);
  const int    dma_eligible  = (RMSNorm && betaBase == NULL && gammaBase != NULL && tail == 0 && batch >= 64 &&
                                dstBase != addOutBase && 4 * loopUnit <= LN_DMA_MAX_DESCS);
  const int    dma_tasks     = n_tasks > LN_DMA_MAX_WORKERS ? LN_DMA_MAX_WORKERS : n_tasks;
  const size_t min_dma_bytes = dma_eligible ? (size_t) dma_tasks * 3u * 3u * (size_t) loopUnit * 8u * 128u : 0u;
  __fp16      *vtcmHmxAct    = NULL;
  if (want_hmx_act && dma_eligible && dataBytes + paramBytes + min_dma_bytes + 4096u <= vtcm_total) {
    vtcmHmxAct = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, dataBytes);
  }
  float *gammaVtcm = NULL;
  float *betaVtcm = NULL;
  if (gammaBase) {
    gammaVtcm = (float*)vtcm_seq_alloc(&vtcm_ptr, paramBytes);
  }
  if (betaBase) {
    betaVtcm = (float*)vtcm_seq_alloc(&vtcm_ptr, paramBytes);
  }
  if ((gammaBase && gammaVtcm == NULL) || (betaBase && betaVtcm == NULL)) {
    return AEE_ENOMEMORY;
  }
  if (gammaVtcm) {
    const size_t validBytes = (size_t) channels * sizeof(float);
    const size_t copyBytes  = validBytes < paramBytes ? validBytes : paramBytes;
    memcpy(gammaVtcm, gammaBase, copyBytes);
    if (copyBytes < paramBytes) {
      memset((uint8_t *) gammaVtcm + copyBytes, 0, paramBytes - copyBytes);
    }
    if (RMSNorm && betaBase == NULL) {
      // Pre-deal gamma into [g0 (even), g1 (odd)] once in VTCM so two_batch skips Q6_W_vdeal_VVR
      // on every token pair.
      for (int c = 0; c < loopUnit; ++c) {
        float         *dp     = gammaVtcm + (size_t) c * pack;
        HVX_VectorPair gd     = Q6_W_vdeal_VVR(*((const HVX_UVector *) (dp + 32)), *((const HVX_UVector *) dp), -4);
        *((HVX_UVector *) dp) = Q6_V_lo_W(gd);
        *((HVX_UVector *) (dp + 32)) = Q6_V_hi_W(gd);
      }
    }
    gammaBase = gammaVtcm;
  }
  if (betaVtcm) {
    const size_t validBytes = (size_t) channels * sizeof(float);
    const size_t copyBytes  = validBytes < paramBytes ? validBytes : paramBytes;
    memcpy(betaVtcm, betaBase, copyBytes);
    if (copyBytes < paramBytes) {
      memset((uint8_t *) betaVtcm + copyBytes, 0, paramBytes - copyBytes);
    }
    betaBase = betaVtcm;
  }

  // Prefill fast path: 3-slot per-worker VTCM 1D-DMA pipeline eliminates 64 KB / 256 KB
  // NC4HW4 pack-stride L2 aliasing and drives all hardware DMA engines in parallel.
  if (dma_eligible) {
    const size_t vtcm_used     = (size_t) (vtcm_ptr - vtcm_base);
    const size_t vtcm_avail    = vtcm_total > vtcm_used + 4096 ? vtcm_total - vtcm_used - 4096 : 0;
    const int    worker_tokens = batch / dma_tasks;
    int32_t      blockT        = 0;
    size_t       slot_bytes    = 0;
    size_t       worker_bytes  = 0;
    const int    cands[3]      = { worker_tokens >= 64 ? 32 : 16, 16, 8 };
    const size_t bufs_per_slot = 3u;
    for (int ci = 0; ci < 3; ++ci) {
      const int    candT = cands[ci];
      const size_t sb    = bufs_per_slot * (size_t) loopUnit * (size_t) candT * 128;
      const size_t wb    = (size_t) 3 * sb;
      if ((size_t) dma_tasks * wb <= vtcm_avail) {
        blockT       = candT;
        slot_bytes   = sb;
        worker_bytes = wb;
        break;
      }
    }
    if (blockT > 0) {
      uint8_t *dma_vtcm = vtcm_seq_alloc(&vtcm_ptr, (size_t) dma_tasks * worker_bytes);
      if (dma_vtcm != NULL) {
        HtpOpsAddFuseRmsNormDmaTask tasks[16];
        worker_pool_job_t           jobs[16];
        worker_synctoken_t          sync;
        const int                   n_remote = dma_tasks - 1;
        const int                   mp       = batch / 32;
        for (int w = 0; w < dma_tasks; ++w) {
          tasks[w].dstBase      = dstBase;
          tasks[w].addOutBase   = addOutBase;
          tasks[w].src0Base     = src0Base;
          tasks[w].src1Base     = src1Base;
          tasks[w].src2Base     = NULL;
          tasks[w].scale1Base   = NULL;
          tasks[w].gammaBase    = gammaBase;
          tasks[w].batch        = batch;
          tasks[w].channels     = channels;
          tasks[w].loopUnit     = loopUnit;
          tasks[w].blockT       = blockT;
          tasks[w].epsilon      = epsilon;
          tasks[w].vtcm_base    = dma_vtcm;
          tasks[w].slot_bytes   = slot_bytes;
          tasks[w].worker_bytes = worker_bytes;
          tasks[w].sync         = (w < n_remote) ? &sync : NULL;
          if (vtcmHmxAct != NULL) {
            tasks[w].t_begin = (mp * w / dma_tasks) * 32;
            tasks[w].t_end   = (mp * (w + 1) / dma_tasks) * 32;
          } else {
            tasks[w].t_begin = (int32_t) ((int64_t) batch * w / dma_tasks);
            tasks[w].t_end   = (int32_t) ((int64_t) batch * (w + 1) / dma_tasks);
          }
          tasks[w].slot_id         = w;
          tasks[w].add_out_in_vtcm = 0;
          tasks[w].dst_in_vtcm     = 0;
          tasks[w].hmxActVtcm      = vtcmHmxAct;
        }
        if (n_remote > 0) {
          for (int w = 0; w < n_remote; ++w) {
            jobs[w].fptr = htp_ops_add_fuse_rmsnorm_dma_worker;
            jobs[w].dptr = &tasks[w];
          }
          worker_pool_synctoken_init(&sync, (unsigned int) n_remote);
          const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                                  (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
          htp_ops_add_fuse_rmsnorm_dma_worker(&tasks[n_remote], n_remote);
          if (submitted) {
            worker_pool_synctoken_wait(&sync);
          } else {
            for (int w = 0; w < n_remote; ++w) {
              htp_ops_add_fuse_rmsnorm_dma_worker(&tasks[w], w);
            }
            worker_pool_synctoken_wait(&sync);
          }
        } else {
          htp_ops_add_fuse_rmsnorm_dma_worker(&tasks[0], 0);
        }
        if (vtcmHmxAct != NULL) {
          hmx_matmulq4fp16_set_act_stage(dst, dataBytes, batch, channels, batch, vtcm_manager_get_gen());
        }
        return 0;
      }
    }
  }

  const int    max_w             = g_max_num_workers > 0 ? (int) g_max_num_workers : n_tasks;
  const int    worker_slots      = n_tasks <= 1 ? 1 : (max_w + 1);
  const size_t worker_vtcm_bytes = (size_t)2 * loopUnit * pack * sizeof(__fp16);
  uint8_t* workspace_base = vtcm_seq_alloc(&vtcm_ptr, (size_t)worker_slots * worker_vtcm_bytes);
  if (workspace_base == NULL) {
    return AEE_ENOMEMORY;
  }

  if (n_tasks <= 1) {
    uint8_t* worker_vtcm_ptr = workspace_base;
    __fp16* srcAdd0 = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)loopUnit * pack * sizeof(__fp16));
    __fp16* srcAdd1 = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)loopUnit * pack * sizeof(__fp16));
    const int total_blocks = (batch + 1) / 2;
    HtpOpsAddFuseLayernormTaskState state = {};
    state.batch = batch;
    state.channels = channels;
    state.pack = pack;
    state.fullUnit = fullUnit;
    state.tail = tail;
    state.loopUnit = loopUnit;
    state.epsilon = epsilon;
    state.RMSNorm = RMSNorm;
    state.dstBase = dstBase;
    state.addOutBase = addOutBase;
    state.src0Base = src0Base;
    state.src1Base = src1Base;
    state.gammaBase = gammaBase;
    state.betaBase = betaBase;
    for (int block_idx = 0; block_idx < total_blocks; ++block_idx) {
      htp_ops_add_fuse_layernorm_process_batch_block(&state, block_idx, srcAdd0, srcAdd1);
    }
  } else {
    HtpOpsAddFuseLayernormTaskState state = {};
    state.task_id = 0;
    state.n_tasks = n_tasks;
    state.batch = batch;
    state.channels = channels;
    state.pack = pack;
    state.fullUnit = fullUnit;
    state.tail = tail;
    state.loopUnit = loopUnit;
    state.epsilon = epsilon;
    state.RMSNorm = RMSNorm;
    state.worker_vtcm_bytes = worker_vtcm_bytes;
    state.workspace_base = workspace_base;
    state.dstBase = dstBase;
    state.addOutBase = addOutBase;
    state.src0Base = src0Base;
    state.src1Base = src1Base;
    state.gammaBase = gammaBase;
    state.betaBase = betaBase;

    const int         n_remote = (n_tasks - 1) > 16 ? 16 : (n_tasks - 1);
    worker_pool_job_t jobs[16];
    for (int i = 0; i < n_remote; ++i) {
      jobs[i].fptr = htp_ops_add_fuse_layernorm_worker;
      jobs[i].dptr = &state;
    }
    worker_pool_synctoken_init(&(state.sync_ctx), n_remote);
    const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                            (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
    {
      uint8_t  *w_ptr        = workspace_base + (size_t) max_w * worker_vtcm_bytes;
      __fp16   *srcAdd0      = (__fp16 *) vtcm_seq_alloc(&w_ptr, (size_t) loopUnit * pack * sizeof(__fp16));
      __fp16   *srcAdd1      = (__fp16 *) vtcm_seq_alloc(&w_ptr, (size_t) loopUnit * pack * sizeof(__fp16));
      const int total_blocks = (batch + 1) / 2;
      while (1) {
        unsigned int task_id = worker_pool_atomic_inc_return(&(state.task_id)) - 1;
        if ((int) task_id >= total_blocks) {
          break;
        }
        htp_ops_add_fuse_layernorm_process_batch_block(&state, (int) task_id, srcAdd0, srcAdd1);
      }
    }
    if (submitted) {
      worker_pool_synctoken_wait(&(state.sync_ctx));
    } else {
      for (int i = 0; i < n_remote; ++i) {
        worker_pool_synctoken_jobdone(&(state.sync_ctx));
      }
      worker_pool_synctoken_wait(&(state.sync_ctx));
    }
  }

  return 0;
}

AEEResult htp_ops_add_fuse_layernorm(uint8_t *dst, uint8_t *add_out, uint8_t *src0, uint8_t *src1, uint8_t *gamma,
                                     uint8_t *beta, int32_t batch, int32_t channels, float epsilon, int32_t RMSNorm) {
  return htp_ops_add_fuse_layernorm_stage(dst, add_out, src0, src1, gamma, beta, batch, channels, epsilon, RMSNorm, 0);
}

static inline void htp_ops_add3_rmsnorm_direct_rows(__fp16 *dstBase, __fp16 *addOutBase, const __fp16 *src0Base,
                                                    const __fp16 *src1Base, const __fp16 *src2Base,
                                                    const uint16_t *scale1Base, const float *gammaDealt, int32_t batch,
                                                    int32_t t_begin, int32_t t_end, int32_t channels, int32_t loopUnit,
                                                    float epsilon) {
  const float  denom      = (float) channels;
  const size_t pack_elems = (size_t) batch * 64;
  for (int32_t n = t_begin; n < t_end; ++n) {
    const HVX_Vector vs      = scale1Base ? Q6_Vh_vsplat_R(scale1Base[(size_t) n * 64]) : Q6_V_vzero();
    HVX_Vector       vsqsum0 = Q6_V_vzero();
    HVX_Vector       vsqsum1 = Q6_V_vzero();
    for (int32_t c = 0; c < loopUnit; ++c) {
      const size_t off = (size_t) c * pack_elems + (size_t) n * 64;
      HVX_Vector   s0  = *((const HVX_UVector *) (src0Base + off));
      HVX_Vector   s1  = *((const HVX_UVector *) (src1Base + off));
      HVX_Vector   s2  = *((const HVX_UVector *) (src2Base + off));
      if (scale1Base != NULL) {
        s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s1, vs));
      }
      HVX_Vector sum12                      = Q6_Vhf_vadd_VhfVhf(s1, s2);
      HVX_Vector add0                       = Q6_Vhf_vadd_VhfVhf(s0, sum12);
      *((HVX_UVector *) (addOutBase + off)) = add0;
      const HVX_VectorPair sq0              = Q6_Wqf32_vmpy_VhfVhf(add0, add0);
      vsqsum0                               = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0, Q6_V_lo_W(sq0));
      vsqsum1                               = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1, Q6_V_hi_W(sq0));
    }
    const float sqsum   = htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum0), Q6_Vsf_equals_Vqf32(vsqsum1));
    const float inv_std = htp_ops_layernorm_fast_rsqrtf(sqsum / denom + epsilon);

    union {
      float   f;
      int32_t i;
    } u_inv = { .f = inv_std };

    const HVX_Vector vinv = Q6_V_vsplat_R(u_inv.i);
    for (int32_t c = 0; c < loopUnit; ++c) {
      const size_t off   = (size_t) c * pack_elems + (size_t) n * 64;
      HVX_Vector   a0    = *((const HVX_UVector *) (addOutBase + off));
      const float *gp    = gammaDealt + (size_t) c * 64;
      HVX_Vector   g0    = *((const HVX_UVector *) gp);
      HVX_Vector   g1    = *((const HVX_UVector *) (gp + 32));
      HVX_Vector   scale = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, vinv), Q6_Vsf_vmpy_VsfVsf(g1, vinv));
      *((HVX_UVector *) (dstBase + off)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, scale));
    }
  }
}

static void htp_ops_add3_rmsnorm_direct_worker(void *data, int worker_index) {
  (void) worker_index;
  const HtpOpsAddFuseRmsNormDmaTask *t = (const HtpOpsAddFuseRmsNormDmaTask *) data;
  if (t->t_begin < t->t_end) {
    htp_ops_add3_rmsnorm_direct_rows(t->dstBase, t->addOutBase, t->src0Base, t->src1Base, t->src2Base, t->scale1Base,
                                     t->gammaBase, t->batch, t->t_begin, t->t_end, t->channels, t->loopUnit,
                                     t->epsilon);
  }
  if (t->sync != NULL) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

typedef struct {
  uint8_t            *dst_ddr;
  const uint8_t      *dst_vtcm;
  uint8_t            *add_ddr;
  const uint8_t      *add_vtcm;
  size_t              off;
  size_t              len;
  int                 slot_id;
  worker_synctoken_t *sync;
} HtpOpsLnVtcmFlushTask;

static void htp_ops_ln_vtcm_flush_worker(void *data, int worker_index) {
  (void) worker_index;
  const HtpOpsLnVtcmFlushTask *t = (const HtpOpsLnVtcmFlushTask *) data;
  if (t->len > 0) {
    dma_desc_1d_t *descs = g_ln_dma_descs[t->slot_id];
    int            nd    = 0;
    if (t->add_vtcm != NULL) {
      ln_prep_1d(&descs[nd], t->add_vtcm + t->off, t->add_ddr + t->off, t->len, 0, 0, NULL);
      ++nd;
    }
    if (t->dst_vtcm != NULL) {
      ln_prep_1d(&descs[nd], t->dst_vtcm + t->off, t->dst_ddr + t->off, t->len, 0, 0, NULL);
      if (nd > 0) {
        descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
      }
      ++nd;
    }
    if (nd > 0) {
      ln_dmstart_chain(descs, nd);
      dma_wait_for_idle();
    }
  }
  if (t->sync != NULL) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

static void htp_ops_ln_vtcm_flush_parallel(uint8_t *dst_ddr, const uint8_t *dst_vtcm, uint8_t *add_ddr,
                                           const uint8_t *add_vtcm, size_t dataBytes, int n_tasks) {
  if (dataBytes == 0 || (dst_vtcm == NULL && add_vtcm == NULL)) {
    return;
  }
  int nw = n_tasks > LN_DMA_MAX_WORKERS ? LN_DMA_MAX_WORKERS : n_tasks;
  if (nw < 1) {
    nw = 1;
  }
  if (dataBytes < 16384u) {
    nw = 1;
  }
  HtpOpsLnVtcmFlushTask tasks[LN_DMA_MAX_WORKERS];
  worker_pool_job_t     jobs[LN_DMA_MAX_WORKERS];
  worker_synctoken_t    sync;
  const size_t          vecs = dataBytes / 128u;
  const int             rem  = nw - 1;
  for (int w = 0; w < nw; ++w) {
    const size_t v0 = vecs * (size_t) w / (size_t) nw;
    const size_t v1 = vecs * (size_t) (w + 1) / (size_t) nw;
    tasks[w] = { dst_ddr, dst_vtcm, add_ddr, add_vtcm, v0 * 128u, (v1 - v0) * 128u, w, (w < rem) ? &sync : NULL };
  }
  if (rem > 0) {
    for (int w = 0; w < rem; ++w) {
      jobs[w].fptr = htp_ops_ln_vtcm_flush_worker;
      jobs[w].dptr = &tasks[w];
    }
    worker_pool_synctoken_init(&sync, (unsigned int) rem);
    const int submitted = (rem == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                       (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) rem) == 0);
    htp_ops_ln_vtcm_flush_worker(&tasks[rem], rem);
    if (submitted) {
      worker_pool_synctoken_wait(&sync);
    } else {
      for (int w = 0; w < rem; ++w) {
        htp_ops_ln_vtcm_flush_worker(&tasks[w], w);
      }
      worker_pool_synctoken_wait(&sync);
    }
  } else {
    htp_ops_ln_vtcm_flush_worker(&tasks[0], 0);
  }
}

// Fuses [optional per-row broadcast MUL(src1, scale1)] + BINARY_ADD(src1, src2 -> tmp)
// + ADD_FUSE_LAYERNORM(src0, tmp -> add_out, dst) into one pass:
//   add_out = src0 + (src1 * scale1 + src2), dst = RMSNorm(add_out, gamma).
// When stage_dst / stage_add_out is set (output partially overlaps an input in the dynamic arena),
// that output is accumulated in VTCM until all workers finish reading inputs, then DMA-flushed.
AEEResult htp_ops_add3_fuse_layernorm(uint8_t *dst, uint8_t *add_out, const uint8_t *src0, const uint8_t *src1,
                                      const uint8_t *src2, const uint8_t *scale1, const uint8_t *gamma, int32_t batch,
                                      int32_t channels, float epsilon, int32_t stage_dst, int32_t stage_add_out,
                                      int32_t hmx_act_mode) {
  if (batch <= 0 || channels <= 0) {
    return 0;
  }
  const int pack = __HVX_LENGTH__ / (int32_t) sizeof(int16_t);
  if (pack != 64 || (channels % 64) != 0 || gamma == NULL || dst == NULL || add_out == NULL || src0 == NULL ||
      src1 == NULL || src2 == NULL || dst == add_out) {
    return -99;
  }
  const int       loopUnit   = channels / 64;
  const size_t    dataBytes  = (size_t) batch * (size_t) loopUnit * 128u;
  __fp16         *dstBase    = (__fp16 *) dst;
  __fp16         *addOutBase = (__fp16 *) add_out;
  const __fp16   *src0Base   = (const __fp16 *) src0;
  const __fp16   *src1Base   = (const __fp16 *) src1;
  const __fp16   *src2Base   = (const __fp16 *) src2;
  const uint16_t *scale1Base = (const uint16_t *) scale1;
  const float    *gammaRaw   = (const float *) gamma;

  if (batch == 1) {
    __fp16 *workAdd = addOutBase;
    __fp16 *workDst = dstBase;
    if (stage_dst || stage_add_out) {
      uint8_t     *vbase  = (uint8_t *) vtcm_manager_get_vtcm_base();
      const size_t vtotal = (size_t) vtcm_manager_get_vtcm_size();
      const size_t need   = (stage_dst ? dataBytes : 0) + (stage_add_out ? dataBytes : 0);
      if (vbase == NULL || need + 256u > vtotal) {
        return -99;
      }
      uint8_t *vp = vbase;
      if (stage_add_out) {
        workAdd = (__fp16 *) vtcm_seq_alloc(&vp, dataBytes);
      }
      if (stage_dst) {
        workDst = (__fp16 *) vtcm_seq_alloc(&vp, dataBytes);
      }
      if (workAdd == NULL || workDst == NULL) {
        return -99;
      }
    }
    htp_ops_ln_prefetch_rows(src0Base, 128, loopUnit);
    htp_ops_ln_prefetch_rows(src1Base, 128, loopUnit);
    htp_ops_ln_prefetch_rows(src2Base, 128, loopUnit);
    htp_ops_ln_prefetch_gamma(gammaRaw, loopUnit, 64);
    const HVX_Vector vs      = scale1Base ? Q6_Vh_vsplat_R(scale1Base[0]) : Q6_V_vzero();
    HVX_Vector       vsqsum0 = Q6_V_vzero();
    HVX_Vector       vsqsum1 = Q6_V_vzero();
    for (int c = 0; c < loopUnit; ++c) {
      const size_t off = (size_t) c * 64;
      HVX_Vector   s0  = *((const HVX_UVector *) (src0Base + off));
      HVX_Vector   s1  = *((const HVX_UVector *) (src1Base + off));
      HVX_Vector   s2  = *((const HVX_UVector *) (src2Base + off));
      if (scale1Base != NULL) {
        s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s1, vs));
      }
      HVX_Vector add0                    = Q6_Vhf_vadd_VhfVhf(s0, Q6_Vhf_vadd_VhfVhf(s1, s2));
      *((HVX_UVector *) (workAdd + off)) = add0;
      const HVX_VectorPair sq0           = Q6_Wqf32_vmpy_VhfVhf(add0, add0);
      vsqsum0                            = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum0, Q6_V_lo_W(sq0));
      vsqsum1                            = Q6_Vqf32_vadd_Vqf32Vqf32(vsqsum1, Q6_V_hi_W(sq0));
    }
    const float sqsum   = htp_ops_layernorm_reduce_sum2_f32(Q6_Vsf_equals_Vqf32(vsqsum0), Q6_Vsf_equals_Vqf32(vsqsum1));
    const float inv_std = htp_ops_layernorm_fast_rsqrtf(sqsum / (float) channels + epsilon);

    union {
      float   f;
      int32_t i;
    } u_inv = { .f = inv_std };

    const HVX_Vector vinv = Q6_V_vsplat_R(u_inv.i);
    for (int c = 0; c < loopUnit; ++c) {
      const size_t   off = (size_t) c * 64;
      HVX_Vector     a0  = *((const HVX_UVector *) (workAdd + off));
      const float   *gp  = gammaRaw + off;
      HVX_VectorPair gd  = Q6_W_vdeal_VVR(*((const HVX_UVector *) (gp + 32)), *((const HVX_UVector *) gp), -4);
      HVX_Vector     scale =
        Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(gd), vinv), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(gd), vinv));
      *((HVX_UVector *) (workDst + off)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, scale));
    }
    if (stage_add_out) {
      memcpy(addOutBase, workAdd, dataBytes);
    }
    if (stage_dst) {
      memcpy(dstBase, workDst, dataBytes);
    }
    return 0;
  }

  const int want_hmx_act = hmx_act_mode > 0 && batch >= 64 && (batch & 31) == 0 && 5 * loopUnit <= LN_DMA_MAX_DESCS;

  const size_t paramBytes = (size_t) loopUnit * 64 * sizeof(float);
  uint8_t     *vtcm_base  = (uint8_t *) vtcm_manager_get_vtcm_base();
  const size_t vtcm_total = (size_t) vtcm_manager_get_vtcm_size();
  if (vtcm_base == NULL || vtcm_total <= paramBytes + 4096u) {
    return -99;
  }
  uint8_t     *vtcm_ptr      = vtcm_base;
  const size_t stageNeed     = (stage_dst ? dataBytes : 0u) + (stage_add_out ? dataBytes : 0u);
  const int    n_tasks       = htp_ops_add_fuse_layernorm_pick_task_count(batch);
  const bool   dma_eligible  = (batch >= 64 && 5 * loopUnit <= LN_DMA_MAX_DESCS);
  const int    dma_tasks_est = n_tasks > LN_DMA_MAX_WORKERS ? LN_DMA_MAX_WORKERS : n_tasks;
  const size_t min_dma_bytes = dma_eligible ? (size_t) dma_tasks_est * 3u * 4u * (size_t) loopUnit * 8u * 128u : 0u;
  __fp16      *vtcmHmxAct    = NULL;
  if (want_hmx_act && dataBytes + paramBytes + stageNeed + min_dma_bytes + 4096u <= vtcm_total) {
    vtcmHmxAct = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, dataBytes);
  }
  float *gammaVtcm = (float *) vtcm_seq_alloc(&vtcm_ptr, paramBytes);
  if (gammaVtcm == NULL) {
    return -99;
  }
  __fp16 *vtcmAddBuf = NULL;
  __fp16 *vtcmDstBuf = NULL;
  if (stage_dst || stage_add_out) {
    const size_t used = (size_t) (vtcm_ptr - vtcm_base);
    if (used + stageNeed + 4096u > vtcm_total) {
      return -99;
    }
    if (stage_add_out) {
      vtcmAddBuf = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, dataBytes);
    }
    if (stage_dst) {
      vtcmDstBuf = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, dataBytes);
    }
    if ((stage_add_out && vtcmAddBuf == NULL) || (stage_dst && vtcmDstBuf == NULL)) {
      return -99;
    }
  }
  __fp16 *workAddBase = vtcmAddBuf != NULL ? vtcmAddBuf : addOutBase;
  __fp16 *workDstBase = vtcmDstBuf != NULL ? vtcmDstBuf : dstBase;

  {
    const size_t validBytes = (size_t) channels * sizeof(float);
    const size_t copyBytes  = validBytes < paramBytes ? validBytes : paramBytes;
    memcpy(gammaVtcm, gammaRaw, copyBytes);
    if (copyBytes < paramBytes) {
      memset((uint8_t *) gammaVtcm + copyBytes, 0, paramBytes - copyBytes);
    }
  }
  for (int c = 0; c < loopUnit; ++c) {
    float         *dp            = gammaVtcm + (size_t) c * 64;
    HVX_VectorPair gd            = Q6_W_vdeal_VVR(*((const HVX_UVector *) (dp + 32)), *((const HVX_UVector *) dp), -4);
    *((HVX_UVector *) dp)        = Q6_V_lo_W(gd);
    *((HVX_UVector *) (dp + 32)) = Q6_V_hi_W(gd);
  }

  if (dma_eligible) {
    const int    dma_tasks     = n_tasks > LN_DMA_MAX_WORKERS ? LN_DMA_MAX_WORKERS : n_tasks;
    const size_t vtcm_used     = (size_t) (vtcm_ptr - vtcm_base);
    const size_t vtcm_avail    = vtcm_total > vtcm_used + 4096 ? vtcm_total - vtcm_used - 4096 : 0;
    const int    worker_tokens = batch / dma_tasks;
    int32_t      blockT        = 0;
    size_t       slot_bytes    = 0;
    size_t       worker_bytes  = 0;
    const int    cands[3]      = { worker_tokens >= 64 ? 32 : 16, 16, 8 };
    const size_t bufs_per_slot = 4u;
    for (int ci = 0; ci < 3; ++ci) {
      const int    candT = cands[ci];
      const size_t sb    = bufs_per_slot * (size_t) loopUnit * (size_t) candT * 128;
      const size_t wb    = (size_t) 3 * sb;
      if ((size_t) dma_tasks * wb <= vtcm_avail) {
        blockT       = candT;
        slot_bytes   = sb;
        worker_bytes = wb;
        break;
      }
    }
    if (blockT > 0) {
      uint8_t *dma_vtcm = vtcm_seq_alloc(&vtcm_ptr, (size_t) dma_tasks * worker_bytes);
      if (dma_vtcm != NULL) {
        HtpOpsAddFuseRmsNormDmaTask tasks[16];
        worker_pool_job_t           jobs[16];
        worker_synctoken_t          sync;
        const int                   n_remote = dma_tasks - 1;
        const int                   mp       = batch / 32;
        for (int w = 0; w < dma_tasks; ++w) {
          tasks[w].dstBase      = workDstBase;
          tasks[w].addOutBase   = workAddBase;
          tasks[w].src0Base     = src0Base;
          tasks[w].src1Base     = src1Base;
          tasks[w].src2Base     = src2Base;
          tasks[w].scale1Base   = scale1Base;
          tasks[w].gammaBase    = gammaVtcm;
          tasks[w].batch        = batch;
          tasks[w].channels     = channels;
          tasks[w].loopUnit     = loopUnit;
          tasks[w].blockT       = blockT;
          tasks[w].epsilon      = epsilon;
          tasks[w].vtcm_base    = dma_vtcm;
          tasks[w].slot_bytes   = slot_bytes;
          tasks[w].worker_bytes = worker_bytes;
          tasks[w].sync         = (w < n_remote) ? &sync : NULL;
          if (vtcmHmxAct != NULL) {
            tasks[w].t_begin = (mp * w / dma_tasks) * 32;
            tasks[w].t_end   = (mp * (w + 1) / dma_tasks) * 32;
          } else {
            tasks[w].t_begin = (int32_t) ((int64_t) batch * w / dma_tasks);
            tasks[w].t_end   = (int32_t) ((int64_t) batch * (w + 1) / dma_tasks);
          }
          tasks[w].slot_id         = w;
          tasks[w].add_out_in_vtcm = vtcmAddBuf != NULL ? 1 : 0;
          tasks[w].dst_in_vtcm     = vtcmDstBuf != NULL ? 1 : 0;
          tasks[w].hmxActVtcm      = vtcmHmxAct;
        }
        if (n_remote > 0) {
          for (int w = 0; w < n_remote; ++w) {
            jobs[w].fptr = htp_ops_add_fuse_rmsnorm_dma_worker;
            jobs[w].dptr = &tasks[w];
          }
          worker_pool_synctoken_init(&sync, (unsigned int) n_remote);
          const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                                  (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
          htp_ops_add_fuse_rmsnorm_dma_worker(&tasks[n_remote], n_remote);
          if (submitted) {
            worker_pool_synctoken_wait(&sync);
          } else {
            for (int w = 0; w < n_remote; ++w) {
              htp_ops_add_fuse_rmsnorm_dma_worker(&tasks[w], w);
            }
            worker_pool_synctoken_wait(&sync);
          }
        } else {
          htp_ops_add_fuse_rmsnorm_dma_worker(&tasks[0], 0);
        }
        if (vtcmDstBuf != NULL || vtcmAddBuf != NULL) {
          htp_ops_ln_vtcm_flush_parallel(dst, (const uint8_t *) vtcmDstBuf, add_out, (const uint8_t *) vtcmAddBuf,
                                         dataBytes, dma_tasks);
        }
        if (vtcmHmxAct != NULL) {
          hmx_matmulq4fp16_set_act_stage(dst, dataBytes, batch, channels, batch, vtcm_manager_get_gen());
        }
        return 0;
      }
    }
  }

  int direct_tasks = n_tasks > 16 ? 16 : n_tasks;
  if (direct_tasks > batch) {
    direct_tasks = batch;
  }
  if (direct_tasks <= 1) {
    htp_ops_add3_rmsnorm_direct_rows(workDstBase, workAddBase, src0Base, src1Base, src2Base, scale1Base, gammaVtcm,
                                     batch, 0, batch, channels, loopUnit, epsilon);
    if (vtcmDstBuf != NULL || vtcmAddBuf != NULL) {
      htp_ops_ln_vtcm_flush_parallel(dst, (const uint8_t *) vtcmDstBuf, add_out, (const uint8_t *) vtcmAddBuf,
                                     dataBytes, 1);
    }
    return 0;
  }
  HtpOpsAddFuseRmsNormDmaTask tasks[16];
  worker_pool_job_t           jobs[16];
  worker_synctoken_t          sync;
  const int                   n_remote = direct_tasks - 1;
  for (int w = 0; w < direct_tasks; ++w) {
    tasks[w].dstBase    = workDstBase;
    tasks[w].addOutBase = workAddBase;
    tasks[w].src0Base   = src0Base;
    tasks[w].src1Base   = src1Base;
    tasks[w].src2Base   = src2Base;
    tasks[w].scale1Base = scale1Base;
    tasks[w].gammaBase  = gammaVtcm;
    tasks[w].batch      = batch;
    tasks[w].channels   = channels;
    tasks[w].loopUnit   = loopUnit;
    tasks[w].epsilon    = epsilon;
    tasks[w].sync       = (w < n_remote) ? &sync : NULL;
    tasks[w].t_begin    = (int32_t) ((int64_t) batch * w / direct_tasks);
    tasks[w].t_end      = (int32_t) ((int64_t) batch * (w + 1) / direct_tasks);
  }
  for (int w = 0; w < n_remote; ++w) {
    jobs[w].fptr = htp_ops_add3_rmsnorm_direct_worker;
    jobs[w].dptr = &tasks[w];
  }
  worker_pool_synctoken_init(&sync, (unsigned int) n_remote);
  const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                          (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
  htp_ops_add3_rmsnorm_direct_worker(&tasks[n_remote], n_remote);
  if (submitted) {
    worker_pool_synctoken_wait(&sync);
  } else {
    for (int w = 0; w < n_remote; ++w) {
      htp_ops_add3_rmsnorm_direct_worker(&tasks[w], w);
    }
    worker_pool_synctoken_wait(&sync);
  }
  if (vtcmDstBuf != NULL || vtcmAddBuf != NULL) {
    htp_ops_ln_vtcm_flush_parallel(dst, (const uint8_t *) vtcmDstBuf, add_out, (const uint8_t *) vtcmAddBuf, dataBytes,
                                   direct_tasks);
  }
  return 0;
}
}  // extern "C"
