#include <AEEStdErr.h>
#include <HAP_farf.h>
#include <HAP_mem.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <qurt_memory.h>
#include <remote.h>
#include <stdint.h>

#include "dsp/dma_utils.h"
#include "dsp/hvx_utils.h"
#include "dsp/mmap_mgr.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"
#include "htp_ops.h"

#define ROPE_DMA_MAX_WORKERS 16
#define ROPE_DMA_MAX_DESCS   128
static _Alignas(64) dma_desc_1d_t g_rope_dma_descs[ROPE_DMA_MAX_WORKERS][ROPE_DMA_MAX_DESCS];

static inline void rope_prep_1d(dma_desc_1d_t *d, const void *src, void *dst, size_t len, int src_bypass,
                                int dst_bypass, dma_desc_1d_t *next) {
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

static inline void rope_dmstart_chain(dma_desc_1d_t *descs, int nd) {
  const uintptr_t start = (uintptr_t) descs & ~(uintptr_t) 63;
  const uintptr_t end   = ((uintptr_t) (descs + nd) + 63) & ~(uintptr_t) 63;
  for (uintptr_t p = start; p < end; p += 64) {
    asm volatile("release(%0):at" ::"r"(p) : "memory");
  }
  Q6_dmstart_A(descs);
}

extern "C" {


#define PREFETCH_SIZE   (8 * 1024)
#define PREFETCH_N_VECS (PREFETCH_SIZE / VLEN)

typedef struct {
    worker_synctoken_t sync_ctx;
    unsigned int       task_id;
    int                n_tasks;
    int                batch_seq;
    int                num_head;
    int                kv_num_head;
    int                head_dim;
    int                half_head_dim;
    int                rope_half_head_dim;
    int                rope_dim;
    float              q_epsilon;
    float              k_epsilon;
    int                q_rms_norm;
    int                k_rms_norm;
    size_t             worker_vtcm_bytes;
    uint8_t*           workspace_base;
    const __fp16*      q_in;
    __fp16*            q_out;
    const __fp16*      k_in;
    __fp16*            k_out;
    const __fp16*      cos_even;
    const __fp16*      cos_odd;
    const __fp16*      sin_even;
    const __fp16*      sin_odd;
    const float*       q_gamma;
    const float*       k_gamma;
    int                input_c4;
} HtpOpsRopeFuseLayernormBatchTaskState;

typedef struct {
    worker_synctoken_t sync_ctx;
    unsigned int       task_id;
    int                batch_seq;
    int                num_head;
    int                kv_num_head;
    int                head_dim;
    int                half_head_dim;
    int                rope_half_head_dim;
    int                rope_dim;
    const __fp16*      q_in;
    __fp16*            q_out;
    const __fp16*      k_in;
    __fp16*            k_out;
    const __fp16*      cos_even;
    const __fp16*      cos_odd;
    const __fp16*      sin_even;
    const __fp16*      sin_odd;
    int                input_c4;
} HtpOpsRopeBatchTaskState;

static inline void compute_rope_head_fp16(__fp16* out_base, const __fp16* in_base, int num_head, int head_dim,
                                          const __fp16* c_e, const __fp16* c_o,
                                          const __fp16* s_e, const __fp16* s_o,
                                          int rope_half_head_dim, int half_head_dim);
static inline void compute_layernorm_head_fp16(__fp16* out_base, const __fp16* in_base, const float* gamma,
                                               int headNumber, int head_dim, float epsilon, int rms_norm);

static inline void htp_ops_rope_unpack_c4_token(const __fp16* src, __fp16* dst, int token, int seq_len, int channel) {
    const int pack = 64;
    int c = 0;
    for (; c + pack <= channel; c += pack) {
        const __fp16* src_pack = src + (size_t)(c / pack) * seq_len * pack + (size_t)token * pack;
        vmemu((HVX_Vector*)(dst + c)) = vmemu((const HVX_Vector*)src_pack);
    }
    if (c < channel) {
        const __fp16* src_pack = src + (size_t)(c / pack) * seq_len * pack + (size_t)token * pack;
        memcpy(dst + c, src_pack, (size_t)(channel - c) * sizeof(__fp16));
    }
}

static inline const __fp16* htp_ops_rope_c4_pack_ptr(const __fp16* src, int token, int seq_len, int channel) {
    const int pack = 64;
    return src + (size_t)(channel / pack) * seq_len * pack + (size_t)token * pack + (channel % pack);
}

static inline void htp_ops_rope_load_trig64(const __fp16* c_e, const __fp16* c_o,
                                            const __fp16* s_e, const __fp16* s_o,
                                            int lane_count,
                                            HVX_Vector* vc0, HVX_Vector* vc1,
                                            HVX_Vector* vse, HVX_Vector* vso) {
    if (lane_count >= 64) {
        *vc0 = vmemu((HVX_Vector*)c_e);
        *vc1 = vmemu((HVX_Vector*)c_o);
        *vse = vmemu((HVX_Vector*)s_e);
        *vso = vmemu((HVX_Vector*)s_o);
        return;
    }
    __fp16 tmp_c0[64] __attribute__((aligned(128)));
    __fp16 tmp_c1[64] __attribute__((aligned(128)));
    __fp16 tmp_s0[64] __attribute__((aligned(128)));
    __fp16 tmp_s1[64] __attribute__((aligned(128)));
    int i = 0;
    for (; i < lane_count; ++i) {
        tmp_c0[i] = c_e[i];
        tmp_c1[i] = c_o[i];
        tmp_s0[i] = s_e[i];
        tmp_s1[i] = s_o[i];
    }
    for (; i < 64; ++i) {
        tmp_c0[i] = (__fp16)1.0f;
        tmp_c1[i] = (__fp16)1.0f;
        tmp_s0[i] = (__fp16)0.0f;
        tmp_s1[i] = (__fp16)0.0f;
    }
    *vc0 = vmem((HVX_Vector*)tmp_c0);
    *vc1 = vmem((HVX_Vector*)tmp_c1);
    *vse = vmem((HVX_Vector*)tmp_s0);
    *vso = vmem((HVX_Vector*)tmp_s1);
}

static inline void htp_ops_rope_apply64(HVX_Vector v_q0, HVX_Vector v_q1,
                                        HVX_Vector v_c0, HVX_Vector v_c1,
                                        HVX_Vector v_se, HVX_Vector v_so,
                                        HVX_Vector* v_res0, HVX_Vector* v_res1) {
    *v_res0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(v_q0, v_c0), Q6_Vqf16_vmpy_VhfVhf(v_q1, v_se)));
    *v_res1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(v_q1, v_c1), Q6_Vqf16_vmpy_VhfVhf(v_q0, v_so)));
}

static inline void compute_rope_head64blocks_fp16(__fp16* out_base, const __fp16* in_base,
                                                  int num_head, int head_dim, int half_head_dim,
                                                  const __fp16* c_e, const __fp16* c_o,
                                                  const __fp16* s_e, const __fp16* s_o,
                                                  int rope_half_head_dim) {
    for (int d = 0; d < half_head_dim; d += 64) {
        int lane_count = rope_half_head_dim - d;
        if (lane_count > 64) {
            lane_count = 64;
        } else if (lane_count < 0) {
            lane_count = 0;
        }

        if (lane_count == 0) {
            int h = 0;
            for (; h + 2 <= num_head; h += 2) {
                const __fp16* in_h0 = in_base + (size_t)h * head_dim;
                const __fp16* in_h1 = in_h0 + head_dim;
                __fp16* out_h0 = out_base + (size_t)h * head_dim;
                __fp16* out_h1 = out_h0 + head_dim;
                vmemu((HVX_Vector*)(out_h0 + d)) = vmemu((HVX_Vector*)(in_h0 + d));
                vmemu((HVX_Vector*)(out_h0 + half_head_dim + d)) = vmemu((HVX_Vector*)(in_h0 + half_head_dim + d));
                vmemu((HVX_Vector*)(out_h1 + d)) = vmemu((HVX_Vector*)(in_h1 + d));
                vmemu((HVX_Vector*)(out_h1 + half_head_dim + d)) = vmemu((HVX_Vector*)(in_h1 + half_head_dim + d));
            }
            for (; h < num_head; ++h) {
                const __fp16* in_h = in_base + (size_t)h * head_dim;
                __fp16* out_h = out_base + (size_t)h * head_dim;
                vmemu((HVX_Vector*)(out_h + d)) = vmemu((HVX_Vector*)(in_h + d));
                vmemu((HVX_Vector*)(out_h + half_head_dim + d)) = vmemu((HVX_Vector*)(in_h + half_head_dim + d));
            }
            continue;
        }

        HVX_Vector v_c0, v_c1, v_se, v_so;
        htp_ops_rope_load_trig64(c_e + d, c_o + d, s_e + d, s_o + d,
                                 lane_count, &v_c0, &v_c1, &v_se, &v_so);
        int h = 0;
        for (; h + 2 <= num_head; h += 2) {
            const __fp16* in_h0 = in_base + (size_t)h * head_dim;
            const __fp16* in_h1 = in_h0 + head_dim;
            __fp16* out_h0 = out_base + (size_t)h * head_dim;
            __fp16* out_h1 = out_h0 + head_dim;

            HVX_Vector v_q00 = vmemu((HVX_Vector*)(in_h0 + d));
            HVX_Vector v_q01 = vmemu((HVX_Vector*)(in_h0 + half_head_dim + d));
            HVX_Vector v_q10 = vmemu((HVX_Vector*)(in_h1 + d));
            HVX_Vector v_q11 = vmemu((HVX_Vector*)(in_h1 + half_head_dim + d));
            HVX_Vector v_res00, v_res01, v_res10, v_res11;
            htp_ops_rope_apply64(v_q00, v_q01, v_c0, v_c1, v_se, v_so, &v_res00, &v_res01);
            htp_ops_rope_apply64(v_q10, v_q11, v_c0, v_c1, v_se, v_so, &v_res10, &v_res11);

            vmemu((HVX_Vector*)(out_h0 + d)) = v_res00;
            vmemu((HVX_Vector*)(out_h0 + half_head_dim + d)) = v_res01;
            vmemu((HVX_Vector*)(out_h1 + d)) = v_res10;
            vmemu((HVX_Vector*)(out_h1 + half_head_dim + d)) = v_res11;
        }
        for (; h < num_head; ++h) {
            const __fp16* in_h = in_base + (size_t)h * head_dim;
            __fp16* out_h = out_base + (size_t)h * head_dim;
            HVX_Vector v_q0 = vmemu((HVX_Vector*)(in_h + d));
            HVX_Vector v_q1 = vmemu((HVX_Vector*)(in_h + half_head_dim + d));
            HVX_Vector v_res0, v_res1;
            htp_ops_rope_apply64(v_q0, v_q1, v_c0, v_c1, v_se, v_so, &v_res0, &v_res1);
            vmemu((HVX_Vector*)(out_h + d)) = v_res0;
            vmemu((HVX_Vector*)(out_h + half_head_dim + d)) = v_res1;
        }
    }
}

static inline void compute_rope_head64blocks_c4_fp16(__fp16* out_base, const __fp16* in_c4,
                                                     int token, int seq_len, int num_head,
                                                     int head_dim, int half_head_dim,
                                                     const __fp16* c_e, const __fp16* c_o,
                                                     const __fp16* s_e, const __fp16* s_o,
                                                     int rope_half_head_dim) {
    int d = 0;
    for (; d + 64 <= half_head_dim; d += 64) {
        int lane_count = rope_half_head_dim - d;
        if (lane_count > 64) {
            lane_count = 64;
        } else if (lane_count < 0) {
            lane_count = 0;
        }

        if (lane_count == 0) {
            int h = 0;
            for (; h + 2 <= num_head; h += 2) {
                const int c0 = h * head_dim;
                const int c1 = c0 + head_dim;
                __fp16* out_h0 = out_base + (size_t)h * head_dim;
                __fp16* out_h1 = out_h0 + head_dim;
                vmemu((HVX_Vector*)(out_h0 + d)) =
                    vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c0 + d));
                vmemu((HVX_Vector*)(out_h0 + half_head_dim + d)) =
                    vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c0 + half_head_dim + d));
                vmemu((HVX_Vector*)(out_h1 + d)) =
                    vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c1 + d));
                vmemu((HVX_Vector*)(out_h1 + half_head_dim + d)) =
                    vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c1 + half_head_dim + d));
            }
            for (; h < num_head; ++h) {
                const int c = h * head_dim;
                __fp16* out_h = out_base + (size_t)h * head_dim;
                vmemu((HVX_Vector*)(out_h + d)) =
                    vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c + d));
                vmemu((HVX_Vector*)(out_h + half_head_dim + d)) =
                    vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c + half_head_dim + d));
            }
            continue;
        }

        HVX_Vector v_c0, v_c1, v_se, v_so;
        htp_ops_rope_load_trig64(c_e + d, c_o + d, s_e + d, s_o + d,
                                 lane_count, &v_c0, &v_c1, &v_se, &v_so);
        int h = 0;
        for (; h + 2 <= num_head; h += 2) {
            const int c0 = h * head_dim;
            const int c1 = c0 + head_dim;
            __fp16* out_h0 = out_base + (size_t)h * head_dim;
            __fp16* out_h1 = out_h0 + head_dim;

            HVX_Vector v_q00 = vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c0 + d));
            HVX_Vector v_q01 = vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len,
                                                                           c0 + half_head_dim + d));
            HVX_Vector v_q10 = vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c1 + d));
            HVX_Vector v_q11 = vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len,
                                                                           c1 + half_head_dim + d));
            HVX_Vector v_res00, v_res01, v_res10, v_res11;
            htp_ops_rope_apply64(v_q00, v_q01, v_c0, v_c1, v_se, v_so, &v_res00, &v_res01);
            htp_ops_rope_apply64(v_q10, v_q11, v_c0, v_c1, v_se, v_so, &v_res10, &v_res11);

            vmemu((HVX_Vector*)(out_h0 + d)) = v_res00;
            vmemu((HVX_Vector*)(out_h0 + half_head_dim + d)) = v_res01;
            vmemu((HVX_Vector*)(out_h1 + d)) = v_res10;
            vmemu((HVX_Vector*)(out_h1 + half_head_dim + d)) = v_res11;
        }
        for (; h < num_head; ++h) {
            const int c = h * head_dim;
            __fp16* out_h = out_base + (size_t)h * head_dim;
            HVX_Vector v_q0 = vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c + d));
            HVX_Vector v_q1 = vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len,
                                                                          c + half_head_dim + d));
            HVX_Vector v_res0, v_res1;
            htp_ops_rope_apply64(v_q0, v_q1, v_c0, v_c1, v_se, v_so, &v_res0, &v_res1);
            vmemu((HVX_Vector*)(out_h + d)) = v_res0;
            vmemu((HVX_Vector*)(out_h + half_head_dim + d)) = v_res1;
        }
    }

    if (d < half_head_dim) {
        int lane_count = rope_half_head_dim - d;
        if (lane_count > 32) {
            lane_count = 32;
        } else if (lane_count < 0) {
            lane_count = 0;
        }
        HVX_Vector v_c0, v_c1, v_se, v_so;
        htp_ops_rope_load_trig64(c_e + d, c_o + d, s_e + d, s_o + d,
                                 lane_count, &v_c0, &v_c1, &v_se, &v_so);
        for (int h = 0; h < num_head; ++h) {
            const int c = h * head_dim;
            __fp16* out_h = out_base + (size_t)h * head_dim;
            HVX_Vector v_q0 = vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len, c + d));
            HVX_Vector v_q1 = vmemu((HVX_Vector*)htp_ops_rope_c4_pack_ptr(in_c4, token, seq_len,
                                                                          c + half_head_dim + d));
            HVX_Vector v_res0, v_res1;
            htp_ops_rope_apply64(v_q0, v_q1, v_c0, v_c1, v_se, v_so, &v_res0, &v_res1);
            vstu_variable(out_h + d, 32 * sizeof(__fp16), v_res0);
            vstu_variable(out_h + half_head_dim + d, 32 * sizeof(__fp16), v_res1);
        }
    }
}

static inline size_t htp_ops_rope_align_vtcm_bytes(size_t size) {
    return (size + 127) & ~((size_t)127);
}

static inline float htp_ops_rope_reduce_sum2_f32(HVX_Vector acc0, HVX_Vector acc1) {
    HVX_Vector v = Q6_Vsf_vadd_VsfVsf(acc0, acc1);
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v            = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));

    union {
      int32_t i;
      float   f;
    } u;

    u.i = Q6_R_vextract_VR(v, 0);
    return u.f;
}

static inline float htp_ops_rope_fast_rsqrtf(float x) {
  if (!(x > 1e-30f)) {
    x = 1e-30f;
  }
    union { float f; int32_t i; } u = { .f = x };
    float half_x = 0.5f * x;
    u.i = 0x5f3759df - (u.i >> 1);
    float y = u.f;
    y = y * (1.5f - half_x * y * y);
    return y;
}

static inline HVX_Vector htp_ops_norm128_half_fp16(HVX_Vector x_hf, HVX_Vector vmean, HVX_Vector vinv_std,
                                                   HVX_Vector gamma0, HVX_Vector gamma1, int rms_norm) {
    HVX_VectorPair x_sf = Q6_Wsf_vcvt_Vhf(x_hf);
    HVX_Vector out0 = Q6_V_lo_W(x_sf);
    HVX_Vector out1 = Q6_V_hi_W(x_sf);
    if (!rms_norm) {
        out0 = Q6_Vsf_vsub_VsfVsf(out0, vmean);
        out1 = Q6_Vsf_vsub_VsfVsf(out1, vmean);
    }
    out0 = Q6_Vsf_vmpy_VsfVsf(out0, vinv_std);
    out1 = Q6_Vsf_vmpy_VsfVsf(out1, vinv_std);
    out0 = Q6_Vsf_vmpy_VsfVsf(out0, gamma0);
    out1 = Q6_Vsf_vmpy_VsfVsf(out1, gamma1);
    return Q6_Vhf_vcvt_VsfVsf(out0, out1);
}

static inline void htp_ops_store_norm_rope128(__fp16* out_h, HVX_Vector x0_hf, HVX_Vector x1_hf,
                                              HVX_Vector vmean, HVX_Vector vinv_std,
                                              HVX_Vector g00, HVX_Vector g01,
                                              HVX_Vector g10, HVX_Vector g11,
                                              HVX_Vector vc0, HVX_Vector vc1,
                                              HVX_Vector vse, HVX_Vector vso, int rms_norm) {
    HVX_Vector n0_hf = htp_ops_norm128_half_fp16(x0_hf, vmean, vinv_std, g00, g01, rms_norm);
    HVX_Vector n1_hf = htp_ops_norm128_half_fp16(x1_hf, vmean, vinv_std, g10, g11, rms_norm);
    HVX_Vector out0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(n0_hf, vc0),
                                                                    Q6_Vqf16_vmpy_VhfVhf(n1_hf, vse)));
    HVX_Vector out1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(n1_hf, vc1),
                                                                    Q6_Vqf16_vmpy_VhfVhf(n0_hf, vso)));
    vmemu((HVX_Vector*)out_h) = out0;
    vmemu((HVX_Vector*)(out_h + 64)) = out1;
}

static inline void htp_ops_store_rmsnorm_rope128_hscale(__fp16* out_h, HVX_Vector x0_hf, HVX_Vector x1_hf,
                                                        HVX_Vector vinv_std,
                                                        HVX_Vector g00, HVX_Vector g01,
                                                        HVX_Vector g10, HVX_Vector g11,
                                                        HVX_Vector vc0, HVX_Vector vc1,
                                                        HVX_Vector vse, HVX_Vector vso) {
    HVX_Vector scale0 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g00, vinv_std),
                                            Q6_Vsf_vmpy_VsfVsf(g01, vinv_std));
    HVX_Vector scale1 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g10, vinv_std),
                                            Q6_Vsf_vmpy_VsfVsf(g11, vinv_std));
    HVX_Vector n0_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x0_hf, scale0));
    HVX_Vector n1_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x1_hf, scale1));
    HVX_Vector out0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(n0_hf, vc0),
                                                                    Q6_Vqf16_vmpy_VhfVhf(n1_hf, vse)));
    HVX_Vector out1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(n1_hf, vc1),
                                                                    Q6_Vqf16_vmpy_VhfVhf(n0_hf, vso)));
    vmemu((HVX_Vector*)out_h) = out0;
    vmemu((HVX_Vector*)(out_h + 64)) = out1;
}

static inline void compute_rmsnorm_rope_one_head128_vecs(__fp16 *out_h, HVX_Vector x0_hf, HVX_Vector x1_hf,
                                                         HVX_Vector g00, HVX_Vector g01, HVX_Vector g10, HVX_Vector g11,
                                                         HVX_Vector vc0, HVX_Vector vc1, HVX_Vector vse, HVX_Vector vso,
                                                         float epsilon) {
  HVX_VectorPair sq0     = Q6_Wqf32_vmpy_VhfVhf(x0_hf, x0_hf);
  HVX_VectorPair sq1     = Q6_Wqf32_vmpy_VhfVhf(x1_hf, x1_hf);
  HVX_Vector     vsqsum0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sq0), Q6_V_lo_W(sq1)));
  HVX_Vector     vsqsum1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(sq0), Q6_V_hi_W(sq1)));

  float var     = htp_ops_rope_reduce_sum2_f32(vsqsum0, vsqsum1) * (1.0f / 128.0f);
  float inv_std = htp_ops_rope_fast_rsqrtf(var + epsilon);

  union {
    float   f;
    int32_t i;
  } u_inv_std = { .f = inv_std };

  HVX_Vector vinv_std = Q6_V_vsplat_R(u_inv_std.i);

  htp_ops_store_rmsnorm_rope128_hscale(out_h, x0_hf, x1_hf, vinv_std, g00, g01, g10, g11, vc0, vc1, vse, vso);
}

static inline void compute_rmsnorm_rope_one_head128_fp16(__fp16 *out_h, const __fp16 *in_h, HVX_Vector g00,
                                                         HVX_Vector g01, HVX_Vector g10, HVX_Vector g11, HVX_Vector vc0,
                                                         HVX_Vector vc1, HVX_Vector vse, HVX_Vector vso,
                                                         float epsilon) {
  compute_rmsnorm_rope_one_head128_vecs(out_h, *((const HVX_UVector *) in_h), *((const HVX_UVector *) (in_h + 64)), g00,
                                        g01, g10, g11, vc0, vc1, vse, vso, epsilon);
}

static inline void compute_rmsnorm_rope_two_heads128_vecs(__fp16 *out0_h, __fp16 *out1_h, HVX_Vector x00_hf,
                                                          HVX_Vector x01_hf, HVX_Vector x10_hf, HVX_Vector x11_hf,
                                                          HVX_Vector g00, HVX_Vector g01, HVX_Vector g10,
                                                          HVX_Vector g11, HVX_Vector vc0, HVX_Vector vc1,
                                                          HVX_Vector vse, HVX_Vector vso, float epsilon) {
  HVX_VectorPair sq00 = Q6_Wqf32_vmpy_VhfVhf(x00_hf, x00_hf);
  HVX_VectorPair sq01 = Q6_Wqf32_vmpy_VhfVhf(x01_hf, x01_hf);
  HVX_VectorPair sq10 = Q6_Wqf32_vmpy_VhfVhf(x10_hf, x10_hf);
  HVX_VectorPair sq11 = Q6_Wqf32_vmpy_VhfVhf(x11_hf, x11_hf);

  HVX_Vector h0_sq0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sq00), Q6_V_lo_W(sq01)));
  HVX_Vector h0_sq1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(sq00), Q6_V_hi_W(sq01)));
  HVX_Vector h1_sq0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sq10), Q6_V_lo_W(sq11)));
  HVX_Vector h1_sq1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(sq10), Q6_V_hi_W(sq11)));

  float var0     = htp_ops_rope_reduce_sum2_f32(h0_sq0, h0_sq1) * (1.0f / 128.0f);
  float var1     = htp_ops_rope_reduce_sum2_f32(h1_sq0, h1_sq1) * (1.0f / 128.0f);
  float inv_std0 = htp_ops_rope_fast_rsqrtf(var0 + epsilon);
  float inv_std1 = htp_ops_rope_fast_rsqrtf(var1 + epsilon);

  union {
    float   f;
    int32_t i;
  } u_inv_std0 = { .f = inv_std0 };

  union {
    float   f;
    int32_t i;
  } u_inv_std1 = { .f = inv_std1 };

  HVX_Vector vinv_std0 = Q6_V_vsplat_R(u_inv_std0.i);
  HVX_Vector vinv_std1 = Q6_V_vsplat_R(u_inv_std1.i);

  htp_ops_store_rmsnorm_rope128_hscale(out0_h, x00_hf, x01_hf, vinv_std0, g00, g01, g10, g11, vc0, vc1, vse, vso);
  htp_ops_store_rmsnorm_rope128_hscale(out1_h, x10_hf, x11_hf, vinv_std1, g00, g01, g10, g11, vc0, vc1, vse, vso);
}

static inline void compute_rmsnorm_rope_two_heads128_fp16(__fp16 *out0_h, __fp16 *out1_h, const __fp16 *in0_h,
                                                          const __fp16 *in1_h, HVX_Vector g00, HVX_Vector g01,
                                                          HVX_Vector g10, HVX_Vector g11, HVX_Vector vc0,
                                                          HVX_Vector vc1, HVX_Vector vse, HVX_Vector vso,
                                                          float epsilon) {
  compute_rmsnorm_rope_two_heads128_vecs(out0_h, out1_h, *((const HVX_UVector *) in0_h),
                                         *((const HVX_UVector *) (in0_h + 64)), *((const HVX_UVector *) in1_h),
                                         *((const HVX_UVector *) (in1_h + 64)), g00, g01, g10, g11, vc0, vc1, vse, vso,
                                         epsilon);
}

static inline void compute_rmsnorm_rope_head128_fp16(__fp16* out_base, const __fp16* in_base,
                                                     const float* gamma, int headNumber,
                                                     const __fp16* c_e, const __fp16* c_o,
                                                     const __fp16* s_e, const __fp16* s_o,
                                                     float epsilon) {
    HVX_Vector vg00 = *((const HVX_UVector*)gamma);
    HVX_Vector vg01 = *((const HVX_UVector*)(gamma + 32));
    HVX_VectorPair g0_deal = Q6_W_vdeal_VVR(vg01, vg00, -4);
    HVX_Vector vg10 = *((const HVX_UVector*)(gamma + 64));
    HVX_Vector vg11 = *((const HVX_UVector*)(gamma + 96));
    HVX_VectorPair g1_deal = Q6_W_vdeal_VVR(vg11, vg10, -4);
    HVX_Vector g00 = Q6_V_lo_W(g0_deal);
    HVX_Vector g01 = Q6_V_hi_W(g0_deal);
    HVX_Vector g10 = Q6_V_lo_W(g1_deal);
    HVX_Vector g11 = Q6_V_hi_W(g1_deal);
    HVX_Vector     vc0     = vmemu((const HVX_Vector *) c_e);
    HVX_Vector     vc1     = vmemu((const HVX_Vector *) c_o);
    HVX_Vector     vse     = vmemu((const HVX_Vector *) s_e);
    HVX_Vector     vso     = vmemu((const HVX_Vector *) s_o);
    int h = 0;
    for (; h + 2 <= headNumber; h += 2) {
      compute_rmsnorm_rope_two_heads128_fp16(out_base + (size_t) h * 128, out_base + (size_t) (h + 1) * 128,
                                             in_base + (size_t) h * 128, in_base + (size_t) (h + 1) * 128, g00, g01,
                                             g10, g11, vc0, vc1, vse, vso, epsilon);
    }
    for (; h < headNumber; ++h) {
      compute_rmsnorm_rope_one_head128_fp16(out_base + (size_t) h * 128, in_base + (size_t) h * 128, g00, g01, g10, g11,
                                            vc0, vc1, vse, vso, epsilon);
    }
}

// ---- interleaved rotation followed by the Q/K norm ----
//
// Pairs are (2i, 2i+1) and the norm runs on the rotated head, so neither the
// half-split trig layout nor the norm-first order of the fused paths above
// applies. A head is one or two pack-64 vectors; pairs never cross a pack.

typedef struct {
  int           batch_seq;
  int           num_head;
  int           kv_num_head;
  int           head_dim;
  float         q_eps;
  float         k_eps;
  int           q_rms;
  int           k_rms;
  const __fp16 *q_in;
  const __fp16 *k_in;
  const __fp16 *cos;
  const __fp16 *sin;
  __fp16       *q_out;
  __fp16       *k_out;
  const float  *q_gamma;
  const float  *k_gamma;
} RopeIlvShape;

typedef struct {
  worker_synctoken_t *sync;
  const RopeIlvShape *s;
  int                 t0;
  int                 t1;
} RopeIlvTask;

// One pack-64 vector holds 32 interleaved pairs. vdeal splits them into
// [evens | odds]; only the low 64 bytes of each product are live, and vshuff
// puts the rotated pairs back in memory order.
static inline HVX_Vector rope_ilv_rotate64(HVX_Vector x, HVX_Vector vc, HVX_Vector vs) {
  HVX_Vector d  = Q6_Vh_vdeal_Vh(x);
  HVX_Vector od = Q6_V_vror_VR(d, 64);
  HVX_Vector re =
    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(d, vc), Q6_Vqf16_vmpy_VhfVhf(od, vs)));
  HVX_Vector ro =
    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(od, vc), Q6_Vqf16_vmpy_VhfVhf(d, vs)));
  return Q6_Vh_vshuff_Vh(Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), re, Q6_V_vror_VR(ro, 64)));
}

static inline HVX_Vector rope_ilv_head64_vec(HVX_Vector x, HVX_Vector vc, HVX_Vector vs, HVX_Vector g0, HVX_Vector g1,
                                             float epsilon, int rms_norm) {
  const HVX_Vector     r   = rope_ilv_rotate64(x, vc, vs);
  const HVX_VectorPair p   = Q6_Wsf_vcvt_Vhf(r);
  HVX_Vector           lo  = Q6_V_lo_W(p);
  HVX_Vector           hi  = Q6_V_hi_W(p);
  const HVX_Vector     sq0 = Q6_Vsf_vmpy_VsfVsf(lo, lo);
  const HVX_Vector     sq1 = Q6_Vsf_vmpy_VsfVsf(hi, hi);
  float                var = htp_ops_rope_reduce_sum2_f32(sq0, sq1) * (1.0f / 64.0f);
  if (!rms_norm) {
    const float mean = htp_ops_rope_reduce_sum2_f32(lo, hi) * (1.0f / 64.0f);

    union {
      float   f;
      int32_t i;
    } um = { .f = mean };

    const HVX_Vector vmean = Q6_V_vsplat_R(um.i);
    var -= mean * mean;
    lo = Q6_Vsf_vsub_VsfVsf(lo, vmean);
    hi = Q6_Vsf_vsub_VsfVsf(hi, vmean);
  }

  union {
    float   f;
    int32_t i;
  } u = { .f = htp_ops_rope_fast_rsqrtf(var + epsilon) };

  const HVX_Vector vis = Q6_V_vsplat_R(u.i);
  lo                   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lo, vis), g0);
  hi                   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hi, vis), g1);
  return Q6_Vhf_vcvt_VsfVsf(lo, hi);
}

static inline void rope_ilv_two_heads64_vec(HVX_Vector x0, HVX_Vector x1, HVX_Vector vc, HVX_Vector vs, HVX_Vector g0,
                                            HVX_Vector g1, float epsilon, int rms_norm, HVX_Vector *out0,
                                            HVX_Vector *out1) {
  const HVX_Vector     r0   = rope_ilv_rotate64(x0, vc, vs);
  const HVX_Vector     r1   = rope_ilv_rotate64(x1, vc, vs);
  const HVX_VectorPair p0   = Q6_Wsf_vcvt_Vhf(r0);
  const HVX_VectorPair p1   = Q6_Wsf_vcvt_Vhf(r1);
  HVX_Vector           lo0  = Q6_V_lo_W(p0);
  HVX_Vector           hi0  = Q6_V_hi_W(p0);
  HVX_Vector           lo1  = Q6_V_lo_W(p1);
  HVX_Vector           hi1  = Q6_V_hi_W(p1);
  const HVX_Vector     sq00 = Q6_Vsf_vmpy_VsfVsf(lo0, lo0);
  const HVX_Vector     sq01 = Q6_Vsf_vmpy_VsfVsf(hi0, hi0);
  const HVX_Vector     sq10 = Q6_Vsf_vmpy_VsfVsf(lo1, lo1);
  const HVX_Vector     sq11 = Q6_Vsf_vmpy_VsfVsf(hi1, hi1);
  float                var0 = htp_ops_rope_reduce_sum2_f32(sq00, sq01) * (1.0f / 64.0f);
  float                var1 = htp_ops_rope_reduce_sum2_f32(sq10, sq11) * (1.0f / 64.0f);
  if (!rms_norm) {
    const float mean0 = htp_ops_rope_reduce_sum2_f32(lo0, hi0) * (1.0f / 64.0f);
    const float mean1 = htp_ops_rope_reduce_sum2_f32(lo1, hi1) * (1.0f / 64.0f);

    union {
      float   f;
      int32_t i;
    } um0 = { .f = mean0 }, um1 = { .f = mean1 };

    const HVX_Vector vm0 = Q6_V_vsplat_R(um0.i);
    const HVX_Vector vm1 = Q6_V_vsplat_R(um1.i);
    var0 -= mean0 * mean0;
    var1 -= mean1 * mean1;
    lo0 = Q6_Vsf_vsub_VsfVsf(lo0, vm0);
    hi0 = Q6_Vsf_vsub_VsfVsf(hi0, vm0);
    lo1 = Q6_Vsf_vsub_VsfVsf(lo1, vm1);
    hi1 = Q6_Vsf_vsub_VsfVsf(hi1, vm1);
  }

  union {
    float   f;
    int32_t i;
  } u0 = { .f = htp_ops_rope_fast_rsqrtf(var0 + epsilon) }, u1 = { .f = htp_ops_rope_fast_rsqrtf(var1 + epsilon) };

  const HVX_Vector vis0 = Q6_V_vsplat_R(u0.i);
  const HVX_Vector vis1 = Q6_V_vsplat_R(u1.i);
  lo0                   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lo0, vis0), g0);
  hi0                   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hi0, vis0), g1);
  lo1                   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lo1, vis1), g0);
  hi1                   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hi1, vis1), g1);
  *out0                 = Q6_Vhf_vcvt_VsfVsf(lo0, hi0);
  *out1                 = Q6_Vhf_vcvt_VsfVsf(lo1, hi1);
}

static inline void rope_ilv_load_gamma64(const float *gamma, HVX_Vector *g0, HVX_Vector *g1) {
  const HVX_Vector one = Q6_V_vsplat_R(0x3f800000);
  if (gamma == nullptr) {
    *g0 = one;
    *g1 = one;
    return;
  }
  const HVX_Vector     vg0 = vmemu((const HVX_UVector *) gamma);
  const HVX_Vector     vg1 = vmemu((const HVX_UVector *) (gamma + 32));
  const HVX_VectorPair gd  = Q6_W_vdeal_VVR(vg1, vg0, -4);
  *g0                      = Q6_V_lo_W(gd);
  *g1                      = Q6_V_hi_W(gd);
}

static inline void rope_ilv_head(__fp16 *out_h, const __fp16 *in_c4, int token, int seq, int c0, const __fp16 *crow,
                                 const __fp16 *srow, const float *gamma, int head_dim, float epsilon, int rms_norm) {
  const int  blocks = head_dim / 64;
  HVX_Vector r[2];
  HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
  HVX_Vector sum0 = Q6_V_vzero(), sum1 = Q6_V_vzero();
  for (int b = 0; b < blocks; ++b) {
    HVX_Vector x      = vmemu((const HVX_UVector *) htp_ops_rope_c4_pack_ptr(in_c4, token, seq, c0 + b * 64));
    // The trig row repeats each pair coefficient, so the even lanes are the 32
    // coefficients this pack needs.
    HVX_Vector vc     = Q6_Vh_vdeal_Vh(vmemu((const HVX_UVector *) (crow + b * 64)));
    HVX_Vector vs     = Q6_Vh_vdeal_Vh(vmemu((const HVX_UVector *) (srow + b * 64)));
    r[b]              = rope_ilv_rotate64(x, vc, vs);
    HVX_VectorPair p  = Q6_Wsf_vcvt_Vhf(r[b]);
    HVX_Vector     lo = Q6_V_lo_W(p), hi = Q6_V_hi_W(p);
    sq0 = Q6_Vsf_vadd_VsfVsf(sq0, Q6_Vsf_vmpy_VsfVsf(lo, lo));
    sq1 = Q6_Vsf_vadd_VsfVsf(sq1, Q6_Vsf_vmpy_VsfVsf(hi, hi));
    if (!rms_norm) {
      sum0 = Q6_Vsf_vadd_VsfVsf(sum0, lo);
      sum1 = Q6_Vsf_vadd_VsfVsf(sum1, hi);
    }
  }
  float      var   = htp_ops_rope_reduce_sum2_f32(sq0, sq1) / (float) head_dim;
  HVX_Vector vmean = Q6_V_vzero();
  if (!rms_norm) {
    float mean = htp_ops_rope_reduce_sum2_f32(sum0, sum1) / (float) head_dim;

    union {
      float   f;
      int32_t i;
    } um = { .f = mean };

    vmean = Q6_V_vsplat_R(um.i);
    var -= mean * mean;
  }

  union {
    float   f;
    int32_t i;
  } u = { .f = htp_ops_rope_fast_rsqrtf(var + epsilon) };

  HVX_Vector       vis = Q6_V_vsplat_R(u.i);
  const HVX_Vector one = Q6_V_vsplat_R(0x3f800000);
  for (int b = 0; b < blocks; ++b) {
    HVX_Vector g0 = one, g1 = one;
    if (gamma != nullptr) {
      HVX_Vector     vg0 = vmemu((const HVX_UVector *) (gamma + b * 64));
      HVX_Vector     vg1 = vmemu((const HVX_UVector *) (gamma + b * 64 + 32));
      HVX_VectorPair gd  = Q6_W_vdeal_VVR(vg1, vg0, -4);
      g0                 = Q6_V_lo_W(gd);
      g1                 = Q6_V_hi_W(gd);
    }
    vmemu((HVX_UVector *) (out_h + b * 64)) = htp_ops_norm128_half_fp16(r[b], vmean, vis, g0, g1, rms_norm);
  }
}

static void rope_ilv_worker(void *data, int workerIndex) {
  (void) workerIndex;
  const RopeIlvTask  *t  = (const RopeIlvTask *) data;
  const RopeIlvShape *s  = t->s;
  const int           hd = s->head_dim;
  if (hd == 64) {
    HVX_Vector qg0, qg1, kg0, kg1;
    rope_ilv_load_gamma64(s->q_gamma, &qg0, &qg1);
    rope_ilv_load_gamma64(s->k_gamma, &kg0, &kg1);
    const size_t packStride = (size_t) s->batch_seq * 64;
    const int allAligned = ((((uintptr_t) s->q_in | (uintptr_t) s->k_in | (uintptr_t) s->q_out | (uintptr_t) s->k_out |
                              (uintptr_t) s->cos | (uintptr_t) s->sin) &
                             127) == 0);
    if (allAligned) {
      int h = 0;
      for (; h + 4 <= s->num_head; h += 4) {
        const __fp16 *qBase0 = s->q_in + (size_t) h * packStride;
        const __fp16 *qBase1 = s->q_in + (size_t) (h + 1) * packStride;
        const __fp16 *qBase2 = s->q_in + (size_t) (h + 2) * packStride;
        const __fp16 *qBase3 = s->q_in + (size_t) (h + 3) * packStride;
        for (int token = t->t0; token < t->t1; ++token) {
          const HVX_Vector vc = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector *) (s->cos + (size_t) token * 64)));
          const HVX_Vector vs = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector *) (s->sin + (size_t) token * 64)));
          const HVX_Vector x0 = vmem((const HVX_Vector *) (qBase0 + (size_t) token * 64));
          const HVX_Vector x1 = vmem((const HVX_Vector *) (qBase1 + (size_t) token * 64));
          const HVX_Vector x2 = vmem((const HVX_Vector *) (qBase2 + (size_t) token * 64));
          const HVX_Vector x3 = vmem((const HVX_Vector *) (qBase3 + (size_t) token * 64));
          HVX_Vector       y0, y1, y2, y3;
          rope_ilv_two_heads64_vec(x0, x1, vc, vs, qg0, qg1, s->q_eps, s->q_rms, &y0, &y1);
          rope_ilv_two_heads64_vec(x2, x3, vc, vs, qg0, qg1, s->q_eps, s->q_rms, &y2, &y3);
          __fp16 *qDst                      = s->q_out + ((size_t) token * s->num_head + h) * 64;
          vmem((HVX_Vector *) qDst)         = y0;
          vmem((HVX_Vector *) (qDst + 64))  = y1;
          vmem((HVX_Vector *) (qDst + 128)) = y2;
          vmem((HVX_Vector *) (qDst + 192)) = y3;
        }
      }
      for (; h < s->num_head; ++h) {
        const __fp16 *qBase = s->q_in + (size_t) h * packStride;
        for (int token = t->t0; token < t->t1; ++token) {
          const HVX_Vector vc       = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector *) (s->cos + (size_t) token * 64)));
          const HVX_Vector vs       = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector *) (s->sin + (size_t) token * 64)));
          __fp16          *qDst     = s->q_out + ((size_t) token * s->num_head + h) * 64;
          vmem((HVX_Vector *) qDst) = rope_ilv_head64_vec(vmem((const HVX_Vector *) (qBase + (size_t) token * 64)), vc,
                                                          vs, qg0, qg1, s->q_eps, s->q_rms);
        }
      }
      int kh = 0;
      for (; kh + 4 <= s->kv_num_head; kh += 4) {
        const __fp16 *kBase0 = s->k_in + (size_t) kh * packStride;
        const __fp16 *kBase1 = s->k_in + (size_t) (kh + 1) * packStride;
        const __fp16 *kBase2 = s->k_in + (size_t) (kh + 2) * packStride;
        const __fp16 *kBase3 = s->k_in + (size_t) (kh + 3) * packStride;
        for (int token = t->t0; token < t->t1; ++token) {
          const HVX_Vector vc = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector *) (s->cos + (size_t) token * 64)));
          const HVX_Vector vs = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector *) (s->sin + (size_t) token * 64)));
          const HVX_Vector x0 = vmem((const HVX_Vector *) (kBase0 + (size_t) token * 64));
          const HVX_Vector x1 = vmem((const HVX_Vector *) (kBase1 + (size_t) token * 64));
          const HVX_Vector x2 = vmem((const HVX_Vector *) (kBase2 + (size_t) token * 64));
          const HVX_Vector x3 = vmem((const HVX_Vector *) (kBase3 + (size_t) token * 64));
          HVX_Vector       y0, y1, y2, y3;
          rope_ilv_two_heads64_vec(x0, x1, vc, vs, kg0, kg1, s->k_eps, s->k_rms, &y0, &y1);
          rope_ilv_two_heads64_vec(x2, x3, vc, vs, kg0, kg1, s->k_eps, s->k_rms, &y2, &y3);
          __fp16 *kDst                      = s->k_out + ((size_t) token * s->kv_num_head + kh) * 64;
          vmem((HVX_Vector *) kDst)         = y0;
          vmem((HVX_Vector *) (kDst + 64))  = y1;
          vmem((HVX_Vector *) (kDst + 128)) = y2;
          vmem((HVX_Vector *) (kDst + 192)) = y3;
        }
      }
      for (; kh < s->kv_num_head; ++kh) {
        const __fp16 *kBase = s->k_in + (size_t) kh * packStride;
        for (int token = t->t0; token < t->t1; ++token) {
          const HVX_Vector vc       = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector *) (s->cos + (size_t) token * 64)));
          const HVX_Vector vs       = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector *) (s->sin + (size_t) token * 64)));
          __fp16          *kDst     = s->k_out + ((size_t) token * s->kv_num_head + kh) * 64;
          vmem((HVX_Vector *) kDst) = rope_ilv_head64_vec(vmem((const HVX_Vector *) (kBase + (size_t) token * 64)), vc,
                                                          vs, kg0, kg1, s->k_eps, s->k_rms);
        }
      }
    } else {
      for (int token = t->t0; token < t->t1; ++token) {
        const __fp16    *crow = s->cos + (size_t) token * 64;
        const __fp16    *srow = s->sin + (size_t) token * 64;
        const HVX_Vector vc   = Q6_Vh_vdeal_Vh(vmemu((const HVX_UVector *) crow));
        const HVX_Vector vs   = Q6_Vh_vdeal_Vh(vmemu((const HVX_UVector *) srow));
        const __fp16    *qSrc = s->q_in + (size_t) token * 64;
        __fp16          *qDst = s->q_out + (size_t) token * s->num_head * 64;
        for (int h = 0; h < s->num_head; ++h) {
          vmemu((HVX_UVector *) (qDst + (size_t) h * 64)) = rope_ilv_head64_vec(
            vmemu((const HVX_UVector *) (qSrc + (size_t) h * packStride)), vc, vs, qg0, qg1, s->q_eps, s->q_rms);
        }
        const __fp16 *kSrc = s->k_in + (size_t) token * 64;
        __fp16       *kDst = s->k_out + (size_t) token * s->kv_num_head * 64;
        for (int h = 0; h < s->kv_num_head; ++h) {
          vmemu((HVX_UVector *) (kDst + (size_t) h * 64)) = rope_ilv_head64_vec(
            vmemu((const HVX_UVector *) (kSrc + (size_t) h * packStride)), vc, vs, kg0, kg1, s->k_eps, s->k_rms);
        }
      }
    }
  } else {
    for (int token = t->t0; token < t->t1; ++token) {
      const __fp16 *crow = s->cos + (size_t) token * hd;
      const __fp16 *srow = s->sin + (size_t) token * hd;
      for (int h = 0; h < s->num_head; ++h) {
        rope_ilv_head(s->q_out + ((size_t) token * s->num_head + h) * hd, s->q_in, token, s->batch_seq, h * hd, crow,
                      srow, s->q_gamma, hd, s->q_eps, s->q_rms);
      }
      for (int h = 0; h < s->kv_num_head; ++h) {
        rope_ilv_head(s->k_out + ((size_t) token * s->kv_num_head + h) * hd, s->k_in, token, s->batch_seq, h * hd, crow,
                      srow, s->k_gamma, hd, s->k_eps, s->k_rms);
      }
    }
  }
  if (t->sync != nullptr) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

typedef struct {
  const RopeIlvShape *s;
  uint8_t            *vtcm_base;
  size_t              slot_bytes;
  size_t              worker_bytes;
  int32_t             blockT;
  int32_t             t_begin;
  int32_t             t_end;
  int32_t             slot_id;
  worker_synctoken_t *sync;
} RopeIlvDmaTask;

static inline int rope_ilv_append_in(dma_desc_1d_t *descs, int nd, const RopeIlvDmaTask *t, __fp16 *vq, __fp16 *vk,
                                     int32_t tok0, int32_t blk_T) {
  const RopeIlvShape *s         = t->s;
  const size_t        bytes     = (size_t) blk_T * 128;
  const size_t        ddr_pack  = (size_t) s->batch_seq * 64;
  const size_t        vtcm_pack = (size_t) t->blockT * 64;
  for (int h = 0; h < s->num_head; ++h) {
    rope_prep_1d(&descs[nd], s->q_in + (size_t) h * ddr_pack + (size_t) tok0 * 64, vq + (size_t) h * vtcm_pack, bytes,
                 0, 1, NULL);
    if (nd > 0) {
      descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
    }
    ++nd;
  }
  for (int h = 0; h < s->kv_num_head; ++h) {
    rope_prep_1d(&descs[nd], s->k_in + (size_t) h * ddr_pack + (size_t) tok0 * 64, vk + (size_t) h * vtcm_pack, bytes,
                 0, 1, NULL);
    if (nd > 0) {
      descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
    }
    ++nd;
  }
  return nd;
}

static inline int rope_ilv_append_out(dma_desc_1d_t *descs, int nd, const RopeIlvDmaTask *t, const __fp16 *vq,
                                      const __fp16 *vk, int32_t tok0, int32_t blk_T) {
  const RopeIlvShape *s = t->s;
  rope_prep_1d(&descs[nd], vq, s->q_out + (size_t) tok0 * s->num_head * 64, (size_t) blk_T * s->num_head * 128, 0, 0,
               NULL);
  if (nd > 0) {
    descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
  }
  ++nd;
  rope_prep_1d(&descs[nd], vk, s->k_out + (size_t) tok0 * s->kv_num_head * 64, (size_t) blk_T * s->kv_num_head * 128, 0,
               0, NULL);
  descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
  ++nd;
  return nd;
}

static void rope_ilv_dma_worker(void *data, int workerIndex) {
  (void) workerIndex;
  const RopeIlvDmaTask *t = (const RopeIlvDmaTask *) data;
  if (t->t_begin < t->t_end) {
    const RopeIlvShape *s = t->s;
    HVX_Vector          qg0, qg1, kg0, kg1;
    rope_ilv_load_gamma64(s->q_gamma, &qg0, &qg1);
    rope_ilv_load_gamma64(s->k_gamma, &kg0, &kg1);
    const int32_t T        = t->blockT;
    const int32_t total    = t->t_end - t->t_begin;
    const int32_t n_blocks = (total + T - 1) / T;
    const size_t  q_bytes  = (size_t) s->num_head * (size_t) T * 128;
    const size_t  k_bytes  = (size_t) s->kv_num_head * (size_t) T * 128;
    uint8_t      *wbase    = t->vtcm_base + (size_t) t->slot_id * t->worker_bytes;
    __fp16       *qi[3], *ki[3], *qo[3], *ko[3];
    for (int sl = 0; sl < 3; ++sl) {
      uint8_t *sb = wbase + (size_t) sl * t->slot_bytes;
      qi[sl]      = (__fp16 *) sb;
      ki[sl]      = (__fp16 *) (sb + q_bytes);
      qo[sl]      = (__fp16 *) (sb + q_bytes + k_bytes);
      ko[sl]      = (__fp16 *) (sb + 2 * q_bytes + k_bytes);
    }
    dma_desc_1d_t *descs = g_rope_dma_descs[t->slot_id];

    const int32_t b0_T = total < T ? total : T;
    const int     nd0  = rope_ilv_append_in(descs, 0, t, qi[0], ki[0], t->t_begin, b0_T);
    rope_dmstart_chain(descs, nd0);
    dma_wait_for_idle();

    const size_t vtcm_pack = (size_t) T * 64;
    for (int32_t blk = 0; blk < n_blocks; ++blk) {
      const int     cur   = blk % 3;
      const int     nxt   = (blk + 1) % 3;
      const int     prv   = (blk + 2) % 3;
      const int32_t tok0  = t->t_begin + blk * T;
      const int32_t rem   = t->t_end - tok0;
      const int32_t blk_T = rem < T ? rem : T;

      int nd = 0;
      if (blk > 0) {
        nd = rope_ilv_append_out(descs, nd, t, qo[prv], ko[prv], t->t_begin + (blk - 1) * T, T);
      }
      if (blk + 1 < n_blocks) {
        const int32_t n_tok0 = t->t_begin + (blk + 1) * T;
        const int32_t n_rem  = t->t_end - n_tok0;
        const int32_t n_T    = n_rem < T ? n_rem : T;
        nd                   = rope_ilv_append_in(descs, nd, t, qi[nxt], ki[nxt], n_tok0, n_T);
      }
      if (nd > 0) {
        rope_dmstart_chain(descs, nd);
      }

      for (int32_t ti = 0; ti < blk_T; ++ti) {
        const int        tok = tok0 + ti;
        const HVX_Vector vc  = Q6_Vh_vdeal_Vh(vmemu((const HVX_UVector *) (s->cos + (size_t) tok * 64)));
        const HVX_Vector vs  = Q6_Vh_vdeal_Vh(vmemu((const HVX_UVector *) (s->sin + (size_t) tok * 64)));
        __fp16          *qd  = qo[cur] + (size_t) ti * s->num_head * 64;
        int              h   = 0;
        for (; h + 2 <= s->num_head; h += 2) {
          HVX_Vector x0 = vmem((const HVX_Vector *) (qi[cur] + (size_t) h * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x1 = vmem((const HVX_Vector *) (qi[cur] + (size_t) (h + 1) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector y0, y1;
          rope_ilv_two_heads64_vec(x0, x1, vc, vs, qg0, qg1, s->q_eps, s->q_rms, &y0, &y1);
          vmem((HVX_Vector *) (qd + (size_t) h * 64))       = y0;
          vmem((HVX_Vector *) (qd + (size_t) (h + 1) * 64)) = y1;
        }
        if (h < s->num_head) {
          HVX_Vector x0 = vmem((const HVX_Vector *) (qi[cur] + (size_t) h * vtcm_pack + (size_t) ti * 64));
          vmem((HVX_Vector *) (qd + (size_t) h * 64)) = rope_ilv_head64_vec(x0, vc, vs, qg0, qg1, s->q_eps, s->q_rms);
        }
        __fp16 *kd = ko[cur] + (size_t) ti * s->kv_num_head * 64;
        int     kh = 0;
        for (; kh + 2 <= s->kv_num_head; kh += 2) {
          HVX_Vector x0 = vmem((const HVX_Vector *) (ki[cur] + (size_t) kh * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x1 = vmem((const HVX_Vector *) (ki[cur] + (size_t) (kh + 1) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector y0, y1;
          rope_ilv_two_heads64_vec(x0, x1, vc, vs, kg0, kg1, s->k_eps, s->k_rms, &y0, &y1);
          vmem((HVX_Vector *) (kd + (size_t) kh * 64))       = y0;
          vmem((HVX_Vector *) (kd + (size_t) (kh + 1) * 64)) = y1;
        }
        if (kh < s->kv_num_head) {
          HVX_Vector x0 = vmem((const HVX_Vector *) (ki[cur] + (size_t) kh * vtcm_pack + (size_t) ti * 64));
          vmem((HVX_Vector *) (kd + (size_t) kh * 64)) = rope_ilv_head64_vec(x0, vc, vs, kg0, kg1, s->k_eps, s->k_rms);
        }
      }

      if (nd > 0) {
        dma_wait_for_idle();
      }
      if (blk + 1 >= n_blocks) {
        const int nd_last = rope_ilv_append_out(descs, 0, t, qo[cur], ko[cur], tok0, blk_T);
        rope_dmstart_chain(descs, nd_last);
        dma_wait_for_idle();
      }
    }
  }
  if (t->sync != nullptr) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

AEEResult htp_ops_rope_ilv_postnorm_fp16(uint8_t *qOut, uint8_t *kOut, const uint8_t *qIn, const uint8_t *kIn,
                                         const uint8_t *cos, const uint8_t *sin, const uint8_t *qGamma,
                                         const uint8_t *kGamma, int32_t batch_seq, int32_t num_head,
                                         int32_t kv_num_head, int32_t head_dim, float q_eps, float k_eps, int32_t q_rms,
                                         int32_t k_rms) {
  if (qOut == nullptr || kOut == nullptr || qIn == nullptr || kIn == nullptr || cos == nullptr || sin == nullptr) {
    return AEE_EBADPARM;
  }
  if ((head_dim != 64 && head_dim != 128) || batch_seq <= 0 || num_head <= 0 || kv_num_head <= 0) {
    return AEE_EBADPARM;
  }
  RopeIlvShape s;
  s.batch_seq   = batch_seq;
  s.num_head    = num_head;
  s.kv_num_head = kv_num_head;
  s.head_dim    = head_dim;
  s.q_eps       = q_eps;
  s.k_eps       = k_eps;
  s.q_rms       = q_rms;
  s.k_rms       = k_rms;
  s.q_in        = (const __fp16 *) qIn;
  s.k_in        = (const __fp16 *) kIn;
  s.cos         = (const __fp16 *) cos;
  s.sin         = (const __fp16 *) sin;
  s.q_out       = (__fp16 *) qOut;
  s.k_out       = (__fp16 *) kOut;
  s.q_gamma     = (const float *) qGamma;
  s.k_gamma     = (const float *) kGamma;

  int nw = (int) g_max_num_workers;
  if (nw > 16) {
    nw = 16;
  }
  if (nw < 2 || batch_seq < 16) {
    RopeIlvTask t = { nullptr, &s, 0, batch_seq };
    rope_ilv_worker(&t, 0);
    return AEE_SUCCESS;
  }
  const int slices = nw < batch_seq ? nw : batch_seq;

  // Prefill VTCM 3-slot DMA fast path for head_dim==64 (eliminates 64 KB / 256 KB pack stride
  // aliasing, reloads cos/sin once per token across all Q+K heads, and runs Thread 0 inline).
  if (head_dim == 64 && batch_seq >= 32 && qOut != qIn && kOut != kIn &&
      num_head + kv_num_head + 2 <= ROPE_DMA_MAX_DESCS) {
    uint8_t *vtcm_base = (uint8_t *) vtcm_manager_get_vtcm_base();
    if (vtcm_base != nullptr) {
      const size_t vtcm_avail =
        (size_t) vtcm_manager_get_vtcm_size() > 8192 ? (size_t) vtcm_manager_get_vtcm_size() - 8192 : 0;
      const int worker_tokens = batch_seq / slices;
      const int cands[3]      = { worker_tokens >= 128 ? 32 : 16, 16, 8 };
      int32_t   blockT        = 0;
      size_t    slot_bytes    = 0;
      size_t    worker_bytes  = 0;
      for (int ci = 0; ci < 3; ++ci) {
        const int    candT = cands[ci];
        const size_t sb    = (size_t) 2 * (size_t) (num_head + kv_num_head) * (size_t) candT * 128;
        const size_t wb    = (size_t) 3 * sb;
        if ((size_t) slices * wb <= vtcm_avail) {
          blockT       = candT;
          slot_bytes   = sb;
          worker_bytes = wb;
          break;
        }
      }
      if (blockT > 0) {
        uint8_t *vtcm_ptr = vtcm_base;
        uint8_t *dma_vtcm = vtcm_seq_alloc(&vtcm_ptr, (size_t) slices * worker_bytes);
        if (dma_vtcm != nullptr) {
          RopeIlvDmaTask     tasks[16];
          worker_pool_job_t  jobs[16];
          worker_synctoken_t sync;
          const int          n_remote = slices - 1;
          for (int w = 0; w < slices; ++w) {
            tasks[w].s            = &s;
            tasks[w].vtcm_base    = dma_vtcm;
            tasks[w].slot_bytes   = slot_bytes;
            tasks[w].worker_bytes = worker_bytes;
            tasks[w].blockT       = blockT;
            tasks[w].t_begin      = (int32_t) ((int64_t) batch_seq * w / slices);
            tasks[w].t_end        = (int32_t) ((int64_t) batch_seq * (w + 1) / slices);
            tasks[w].slot_id      = w;
            tasks[w].sync         = (w < n_remote) ? &sync : nullptr;
          }
          if (n_remote > 0) {
            for (int w = 0; w < n_remote; ++w) {
              jobs[w].fptr = rope_ilv_dma_worker;
              jobs[w].dptr = &tasks[w];
            }
            worker_pool_synctoken_init(&sync, (unsigned) n_remote);
            const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                                    (worker_pool_enqueue_batch(NULL, jobs, (unsigned) n_remote) == 0);
            rope_ilv_dma_worker(&tasks[n_remote], n_remote);
            if (submitted) {
              worker_pool_synctoken_wait(&sync);
            } else {
              for (int w = 0; w < n_remote; ++w) {
                rope_ilv_dma_worker(&tasks[w], w);
              }
              worker_pool_synctoken_wait(&sync);
            }
          } else {
            rope_ilv_dma_worker(&tasks[0], 0);
          }
          return AEE_SUCCESS;
        }
      }
    }
  }

  RopeIlvTask        tasks[16];
  worker_pool_job_t  jobs[16];
  worker_synctoken_t sync;
  worker_pool_synctoken_init(&sync, (unsigned) slices);
  for (int w = 0; w < slices; ++w) {
    tasks[w].sync = &sync;
    tasks[w].s    = &s;
    tasks[w].t0   = batch_seq * w / slices;
    tasks[w].t1   = batch_seq * (w + 1) / slices;
    jobs[w].fptr  = rope_ilv_worker;
    jobs[w].dptr  = &tasks[w];
  }
  if (worker_pool_enqueue_batch(NULL, jobs, (unsigned) slices) != 0) {
    for (int w = 0; w < slices; ++w) {
      rope_ilv_worker(&tasks[w], 0);
    }
  }
  worker_pool_synctoken_wait(&sync);
  return AEE_SUCCESS;
}

static inline void compute_layernorm_rope_one_head128_fp16(__fp16* out_h, const __fp16* in_h,
                                                           const float* gamma, const __fp16* c_e,
                                                           const __fp16* c_o, const __fp16* s_e,
                                                           const __fp16* s_o, float epsilon, int rms_norm) {
    HVX_Vector x0_hf = *((const HVX_UVector*)in_h);
    HVX_Vector x1_hf = *((const HVX_UVector*)(in_h + 64));
    HVX_VectorPair x0_sf = Q6_Wsf_vcvt_Vhf(x0_hf);
    HVX_VectorPair x1_sf = Q6_Wsf_vcvt_Vhf(x1_hf);
    HVX_Vector x00 = Q6_V_lo_W(x0_sf);
    HVX_Vector x01 = Q6_V_hi_W(x0_sf);
    HVX_Vector x10 = Q6_V_lo_W(x1_sf);
    HVX_Vector x11 = Q6_V_hi_W(x1_sf);

    HVX_Vector vsum0 = Q6_Vsf_vadd_VsfVsf(x00, x10);
    HVX_Vector vsum1 = Q6_Vsf_vadd_VsfVsf(x01, x11);
    HVX_Vector vsqsum0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x00, x00),
                                             Q6_Vsf_vmpy_VsfVsf(x10, x10));
    HVX_Vector vsqsum1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x01, x01),
                                             Q6_Vsf_vmpy_VsfVsf(x11, x11));

    float mean = 0.0f;
    if (!rms_norm) {
        mean = htp_ops_rope_reduce_sum2_f32(vsum0, vsum1) / 128.0f;
    }
    float var = htp_ops_rope_reduce_sum2_f32(vsqsum0, vsqsum1) / 128.0f;
    if (!rms_norm) {
        var -= mean * mean;
    }
    float inv_std = htp_ops_rope_fast_rsqrtf(var + epsilon);

    union { float f; int32_t i; } u_mean = { .f = mean };
    union { float f; int32_t i; } u_inv_std = { .f = inv_std };
    HVX_Vector vmean = Q6_V_vsplat_R(u_mean.i);
    HVX_Vector vinv_std = Q6_V_vsplat_R(u_inv_std.i);

    HVX_Vector vg00 = *((const HVX_UVector*)gamma);
    HVX_Vector vg01 = *((const HVX_UVector*)(gamma + 32));
    HVX_VectorPair g0_deal = Q6_W_vdeal_VVR(vg01, vg00, -4);
    HVX_Vector vg10 = *((const HVX_UVector*)(gamma + 64));
    HVX_Vector vg11 = *((const HVX_UVector*)(gamma + 96));
    HVX_VectorPair g1_deal = Q6_W_vdeal_VVR(vg11, vg10, -4);

    HVX_Vector vc0 = vmemu((HVX_Vector*)c_e);
    HVX_Vector vc1 = vmemu((HVX_Vector*)c_o);
    HVX_Vector vse = vmemu((HVX_Vector*)s_e);
    HVX_Vector vso = vmemu((HVX_Vector*)s_o);
    htp_ops_store_norm_rope128(out_h, x0_hf, x1_hf, vmean, vinv_std,
                               Q6_V_lo_W(g0_deal), Q6_V_hi_W(g0_deal),
                               Q6_V_lo_W(g1_deal), Q6_V_hi_W(g1_deal),
                               vc0, vc1, vse, vso, rms_norm);
}

static inline void compute_layernorm_rope_two_heads128_fp16(__fp16* out0_h, __fp16* out1_h,
                                                            const __fp16* in0_h, const __fp16* in1_h,
                                                            const float* gamma, const __fp16* c_e,
                                                            const __fp16* c_o, const __fp16* s_e,
                                                            const __fp16* s_o, float epsilon, int rms_norm) {
    HVX_Vector x00_hf = *((const HVX_UVector*)in0_h);
    HVX_Vector x01_hf = *((const HVX_UVector*)(in0_h + 64));
    HVX_Vector x10_hf = *((const HVX_UVector*)in1_h);
    HVX_Vector x11_hf = *((const HVX_UVector*)(in1_h + 64));

    HVX_VectorPair x00_sf = Q6_Wsf_vcvt_Vhf(x00_hf);
    HVX_VectorPair x01_sf = Q6_Wsf_vcvt_Vhf(x01_hf);
    HVX_VectorPair x10_sf = Q6_Wsf_vcvt_Vhf(x10_hf);
    HVX_VectorPair x11_sf = Q6_Wsf_vcvt_Vhf(x11_hf);

    HVX_Vector h0_sum0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(x00_sf), Q6_V_lo_W(x01_sf));
    HVX_Vector h0_sum1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(x00_sf), Q6_V_hi_W(x01_sf));
    HVX_Vector h1_sum0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(x10_sf), Q6_V_lo_W(x11_sf));
    HVX_Vector h1_sum1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(x10_sf), Q6_V_hi_W(x11_sf));

    HVX_Vector h0_sq0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(x00_sf), Q6_V_lo_W(x00_sf)),
                                           Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(x01_sf), Q6_V_lo_W(x01_sf)));
    HVX_Vector h0_sq1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(x00_sf), Q6_V_hi_W(x00_sf)),
                                           Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(x01_sf), Q6_V_hi_W(x01_sf)));
    HVX_Vector h1_sq0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(x10_sf), Q6_V_lo_W(x10_sf)),
                                           Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(x11_sf), Q6_V_lo_W(x11_sf)));
    HVX_Vector h1_sq1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(x10_sf), Q6_V_hi_W(x10_sf)),
                                           Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(x11_sf), Q6_V_hi_W(x11_sf)));

    float mean0 = 0.0f, mean1 = 0.0f;
    if (!rms_norm) {
        mean0 = htp_ops_rope_reduce_sum2_f32(h0_sum0, h0_sum1) / 128.0f;
        mean1 = htp_ops_rope_reduce_sum2_f32(h1_sum0, h1_sum1) / 128.0f;
    }
    float var0 = htp_ops_rope_reduce_sum2_f32(h0_sq0, h0_sq1) / 128.0f;
    float var1 = htp_ops_rope_reduce_sum2_f32(h1_sq0, h1_sq1) / 128.0f;
    if (!rms_norm) {
        var0 -= mean0 * mean0;
        var1 -= mean1 * mean1;
    }
    float inv_std0 = htp_ops_rope_fast_rsqrtf(var0 + epsilon);
    float inv_std1 = htp_ops_rope_fast_rsqrtf(var1 + epsilon);

    union { float f; int32_t i; } u_mean0 = { .f = mean0 };
    union { float f; int32_t i; } u_mean1 = { .f = mean1 };
    union { float f; int32_t i; } u_inv_std0 = { .f = inv_std0 };
    union { float f; int32_t i; } u_inv_std1 = { .f = inv_std1 };
    HVX_Vector vmean0 = Q6_V_vsplat_R(u_mean0.i);
    HVX_Vector vmean1 = Q6_V_vsplat_R(u_mean1.i);
    HVX_Vector vinv_std0 = Q6_V_vsplat_R(u_inv_std0.i);
    HVX_Vector vinv_std1 = Q6_V_vsplat_R(u_inv_std1.i);

    HVX_Vector vg00 = *((const HVX_UVector*)gamma);
    HVX_Vector vg01 = *((const HVX_UVector*)(gamma + 32));
    HVX_VectorPair g0_deal = Q6_W_vdeal_VVR(vg01, vg00, -4);
    HVX_Vector vg10 = *((const HVX_UVector*)(gamma + 64));
    HVX_Vector vg11 = *((const HVX_UVector*)(gamma + 96));
    HVX_VectorPair g1_deal = Q6_W_vdeal_VVR(vg11, vg10, -4);
    HVX_Vector vc0 = vmemu((HVX_Vector*)c_e);
    HVX_Vector vc1 = vmemu((HVX_Vector*)c_o);
    HVX_Vector vse = vmemu((HVX_Vector*)s_e);
    HVX_Vector vso = vmemu((HVX_Vector*)s_o);

    htp_ops_store_norm_rope128(out0_h, x00_hf, x01_hf, vmean0, vinv_std0,
                               Q6_V_lo_W(g0_deal), Q6_V_hi_W(g0_deal),
                               Q6_V_lo_W(g1_deal), Q6_V_hi_W(g1_deal),
                               vc0, vc1, vse, vso, rms_norm);
    htp_ops_store_norm_rope128(out1_h, x10_hf, x11_hf, vmean1, vinv_std1,
                               Q6_V_lo_W(g0_deal), Q6_V_hi_W(g0_deal),
                               Q6_V_lo_W(g1_deal), Q6_V_hi_W(g1_deal),
                               vc0, vc1, vse, vso, rms_norm);
}

static inline void compute_layernorm_rope_head128_fp16(__fp16* out_base, const __fp16* in_base,
                                                       const float* gamma, int headNumber,
                                                       const __fp16* c_e, const __fp16* c_o,
                                                       const __fp16* s_e, const __fp16* s_o,
                                                       float epsilon, int rms_norm) {
    int h = 0;
    for (; h + 2 <= headNumber; h += 2) {
        compute_layernorm_rope_two_heads128_fp16(out_base + (size_t)h * 128,
                                                 out_base + (size_t)(h + 1) * 128,
                                                 in_base + (size_t)h * 128,
                                                 in_base + (size_t)(h + 1) * 128,
                                                 gamma, c_e, c_o, s_e, s_o, epsilon, rms_norm);
    }
    for (; h < headNumber; ++h) {
        compute_layernorm_rope_one_head128_fp16(out_base + (size_t)h * 128,
                                                in_base + (size_t)h * 128,
                                                gamma, c_e, c_o, s_e, s_o, epsilon, rms_norm);
    }
}

// ---------------------------------------------------------------------------------------------
// Fused RMSNorm/LayerNorm + RoPE for head_dim == 64 (one HVX vector per head).
//
// A 64-dim head packs as lanes [0:32) = first rope half, [32:64) = second half, so the rope
// rotation is expressible on the packed vector: with C = (c_e | c_o), Sn = (-s_e | s_o) and
// rot(n) = vror(n, 64B) = (n_hi | n_lo):
//   out = n*C + rot(n)*Sn  =>  out_lo = n_lo*c_e - n_hi*s_e, out_hi = n_hi*c_o + n_lo*s_o
// which is exactly htp_ops_rope_apply64's math on the two 32-lane halves. C/Sn are built once
// per token from the trig_mid layout ([c_e | c_o | s_e | s_o], 32 fp16 each) and shared by all
// heads of q and k. fp16<->fp32 converts de-interleave (lo = even lanes, hi = odd lanes), so
// gamma is v-dealt into even/odd like the head128 path, and the sumsq covers all 64 dims.
// ---------------------------------------------------------------------------------------------
static inline HVX_Vector htp_ops_rope_signmask_low64B(void) {
  static const uint16_t pattern[64] __attribute__((aligned(
    128))) = { 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000,
               0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000,
               0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0x8000, 0,      0,      0,      0,      0,      0,      0,
               0,      0,      0,      0,      0,      0,      0,      0,      0,      0,      0,      0,      0,
               0,      0,      0,      0,      0,      0,      0,      0,      0,      0,      0,      0 };
  return vmem((const HVX_Vector *) pattern);
}

static inline void htp_ops_rope_store64(__fp16 *out_h, HVX_Vector n_hf, HVX_Vector vC, HVX_Vector vSn) {
  HVX_Vector r_hf = Q6_V_vror_VR(n_hf, 64);
  HVX_Vector out =
    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(n_hf, vC), Q6_Vqf16_vmpy_VhfVhf(r_hf, vSn)));
  vmemu((HVX_Vector *) out_h) = out;
}

static inline void compute_rmsnorm_rope_two_heads64_fp16(__fp16 *out0_h, __fp16 *out1_h, const __fp16 *in0_h,
                                                         const __fp16 *in1_h, HVX_Vector g_e, HVX_Vector g_o,
                                                         HVX_Vector vC, HVX_Vector vSn, float epsilon) {
  HVX_Vector     x0_hf = *((const HVX_UVector *) in0_h);
  HVX_Vector     x1_hf = *((const HVX_UVector *) in1_h);
  HVX_VectorPair x0_sf = Q6_Wsf_vcvt_Vhf(x0_hf);
  HVX_VectorPair x1_sf = Q6_Wsf_vcvt_Vhf(x1_hf);
  HVX_Vector     x0_lo = Q6_V_lo_W(x0_sf);
  HVX_Vector     x0_hi = Q6_V_hi_W(x0_sf);
  HVX_Vector     x1_lo = Q6_V_lo_W(x1_sf);
  HVX_Vector     x1_hi = Q6_V_hi_W(x1_sf);

  float var0 = htp_ops_rope_reduce_sum2_f32(Q6_Vsf_vmpy_VsfVsf(x0_lo, x0_lo), Q6_Vsf_vmpy_VsfVsf(x0_hi, x0_hi)) / 64.0f;
  float var1 = htp_ops_rope_reduce_sum2_f32(Q6_Vsf_vmpy_VsfVsf(x1_lo, x1_lo), Q6_Vsf_vmpy_VsfVsf(x1_hi, x1_hi)) / 64.0f;
  float inv0 = htp_ops_rope_fast_rsqrtf(var0 + epsilon);
  float inv1 = htp_ops_rope_fast_rsqrtf(var1 + epsilon);

  union {
    float   f;
    int32_t i;
  } u0 = { .f = inv0 };

  union {
    float   f;
    int32_t i;
  } u1 = { .f = inv1 };

  HVX_Vector vinv0 = Q6_V_vsplat_R(u0.i);
  HVX_Vector vinv1 = Q6_V_vsplat_R(u1.i);

  HVX_Vector scale0 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g_e, vinv0), Q6_Vsf_vmpy_VsfVsf(g_o, vinv0));
  HVX_Vector scale1 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g_e, vinv1), Q6_Vsf_vmpy_VsfVsf(g_o, vinv1));
  HVX_Vector n0_hf  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x0_hf, scale0));
  HVX_Vector n1_hf  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x1_hf, scale1));
  htp_ops_rope_store64(out0_h, n0_hf, vC, vSn);
  htp_ops_rope_store64(out1_h, n1_hf, vC, vSn);
}

static inline void compute_rmsnorm_rope_one_head64_fp16(__fp16 *out_h, const __fp16 *in_h, HVX_Vector g_e,
                                                        HVX_Vector g_o, HVX_Vector vC, HVX_Vector vSn, float epsilon) {
  HVX_Vector     x_hf = *((const HVX_UVector *) in_h);
  HVX_VectorPair x_sf = Q6_Wsf_vcvt_Vhf(x_hf);
  HVX_Vector     x_lo = Q6_V_lo_W(x_sf);
  HVX_Vector     x_hi = Q6_V_hi_W(x_sf);
  float var = htp_ops_rope_reduce_sum2_f32(Q6_Vsf_vmpy_VsfVsf(x_lo, x_lo), Q6_Vsf_vmpy_VsfVsf(x_hi, x_hi)) / 64.0f;
  float inv = htp_ops_rope_fast_rsqrtf(var + epsilon);

  union {
    float   f;
    int32_t i;
  } u = { .f = inv };

  HVX_Vector vinv  = Q6_V_vsplat_R(u.i);
  HVX_Vector scale = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g_e, vinv), Q6_Vsf_vmpy_VsfVsf(g_o, vinv));
  HVX_Vector n_hf  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x_hf, scale));
  htp_ops_rope_store64(out_h, n_hf, vC, vSn);
}

static inline void compute_rmsnorm_rope_head64_fp16(__fp16 *out_base, const __fp16 *in_base, const float *gamma,
                                                    int headNumber, HVX_Vector vC, HVX_Vector vSn, float epsilon) {
  HVX_Vector     vg0    = *((const HVX_UVector *) gamma);
  HVX_Vector     vg1    = *((const HVX_UVector *) (gamma + 32));
  HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
  HVX_Vector     g_e    = Q6_V_lo_W(g_deal);
  HVX_Vector     g_o    = Q6_V_hi_W(g_deal);
  int            h      = 0;
  for (; h + 2 <= headNumber; h += 2) {
    compute_rmsnorm_rope_two_heads64_fp16(out_base + (size_t) h * 64, out_base + (size_t) (h + 1) * 64,
                                          in_base + (size_t) h * 64, in_base + (size_t) (h + 1) * 64, g_e, g_o, vC, vSn,
                                          epsilon);
  }
  for (; h < headNumber; ++h) {
    compute_rmsnorm_rope_one_head64_fp16(out_base + (size_t) h * 64, in_base + (size_t) h * 64, g_e, g_o, vC, vSn,
                                         epsilon);
  }
}

// LayerNorm + RoPE for a single 64-dim head. The odd-head tail used to call the two-head variant with both
// pointers aliased; that was only correct because the two computations are independent, and it would break
// silently as soon as the pair shares work (restrict, a merged store, pipelining).
static inline void compute_layernorm_rope_one_head64_fp16(__fp16 *out_h, const __fp16 *in_h, HVX_Vector g_e,
                                                          HVX_Vector g_o, HVX_Vector vC, HVX_Vector vSn,
                                                          float epsilon) {
  HVX_Vector     x_hf = *((const HVX_UVector *) in_h);
  HVX_VectorPair x_sf = Q6_Wsf_vcvt_Vhf(x_hf);
  HVX_Vector     x_lo = Q6_V_lo_W(x_sf);
  HVX_Vector     x_hi = Q6_V_hi_W(x_sf);
  float          mean = htp_ops_rope_reduce_sum2_f32(x_lo, x_hi) / 64.0f;
  float var = htp_ops_rope_reduce_sum2_f32(Q6_Vsf_vmpy_VsfVsf(x_lo, x_lo), Q6_Vsf_vmpy_VsfVsf(x_hi, x_hi)) / 64.0f;
  var -= mean * mean;
  float inv = htp_ops_rope_fast_rsqrtf(var + epsilon);

  union {
    float   f;
    int32_t i;
  } um = { .f = mean };

  union {
    float   f;
    int32_t i;
  } ui = { .f = inv };

  HVX_Vector vmean = Q6_V_vsplat_R(um.i);
  HVX_Vector vinv  = Q6_V_vsplat_R(ui.i);
  HVX_Vector lo    = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(x_lo, vmean), vinv);
  HVX_Vector hi    = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(x_hi, vmean), vinv);
  HVX_Vector n_hf  = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lo, g_e), Q6_Vsf_vmpy_VsfVsf(hi, g_o));
  htp_ops_rope_store64(out_h, n_hf, vC, vSn);
}

static inline void compute_layernorm_rope_two_heads64_fp16(__fp16 *out0_h, __fp16 *out1_h, const __fp16 *in0_h,
                                                           const __fp16 *in1_h, HVX_Vector g_e, HVX_Vector g_o,
                                                           HVX_Vector vC, HVX_Vector vSn, float epsilon) {
  HVX_Vector     x0_hf = *((const HVX_UVector *) in0_h);
  HVX_Vector     x1_hf = *((const HVX_UVector *) in1_h);
  HVX_VectorPair x0_sf = Q6_Wsf_vcvt_Vhf(x0_hf);
  HVX_VectorPair x1_sf = Q6_Wsf_vcvt_Vhf(x1_hf);
  HVX_Vector     x0_lo = Q6_V_lo_W(x0_sf);
  HVX_Vector     x0_hi = Q6_V_hi_W(x0_sf);
  HVX_Vector     x1_lo = Q6_V_lo_W(x1_sf);
  HVX_Vector     x1_hi = Q6_V_hi_W(x1_sf);

  // LayerNorm only: the RMS variant is compute_rmsnorm_rope_{two,one}_head64_fp16, and the dispatch never
  // sends an RMSNorm config here, so the old rms_norm parameter was always 0 and its branch dead.
  float mean0 = htp_ops_rope_reduce_sum2_f32(x0_lo, x0_hi) / 64.0f;
  float mean1 = htp_ops_rope_reduce_sum2_f32(x1_lo, x1_hi) / 64.0f;
  float var0 = htp_ops_rope_reduce_sum2_f32(Q6_Vsf_vmpy_VsfVsf(x0_lo, x0_lo), Q6_Vsf_vmpy_VsfVsf(x0_hi, x0_hi)) / 64.0f;
  float var1 = htp_ops_rope_reduce_sum2_f32(Q6_Vsf_vmpy_VsfVsf(x1_lo, x1_lo), Q6_Vsf_vmpy_VsfVsf(x1_hi, x1_hi)) / 64.0f;
  var0 -= mean0 * mean0;
  var1 -= mean1 * mean1;
  float inv0 = htp_ops_rope_fast_rsqrtf(var0 + epsilon);
  float inv1 = htp_ops_rope_fast_rsqrtf(var1 + epsilon);

  union {
    float   f;
    int32_t i;
  } u_m0 = { .f = mean0 };

  union {
    float   f;
    int32_t i;
  } u_m1 = { .f = mean1 };

  union {
    float   f;
    int32_t i;
  } u0 = { .f = inv0 };

  union {
    float   f;
    int32_t i;
  } u1 = { .f = inv1 };

  HVX_Vector vmean0 = Q6_V_vsplat_R(u_m0.i);
  HVX_Vector vmean1 = Q6_V_vsplat_R(u_m1.i);
  HVX_Vector vinv0  = Q6_V_vsplat_R(u0.i);
  HVX_Vector vinv1  = Q6_V_vsplat_R(u1.i);

  HVX_Vector n0_lo = Q6_Vsf_vsub_VsfVsf(x0_lo, vmean0);
  HVX_Vector n0_hi = Q6_Vsf_vsub_VsfVsf(x0_hi, vmean0);
  HVX_Vector n1_lo = Q6_Vsf_vsub_VsfVsf(x1_lo, vmean1);
  HVX_Vector n1_hi = Q6_Vsf_vsub_VsfVsf(x1_hi, vmean1);
  n0_lo            = Q6_Vsf_vmpy_VsfVsf(n0_lo, vinv0);
  n0_hi            = Q6_Vsf_vmpy_VsfVsf(n0_hi, vinv0);
  n1_lo            = Q6_Vsf_vmpy_VsfVsf(n1_lo, vinv1);
  n1_hi            = Q6_Vsf_vmpy_VsfVsf(n1_hi, vinv1);
  HVX_Vector n0_hf = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n0_lo, g_e), Q6_Vsf_vmpy_VsfVsf(n0_hi, g_o));
  HVX_Vector n1_hf = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n1_lo, g_e), Q6_Vsf_vmpy_VsfVsf(n1_hi, g_o));
  htp_ops_rope_store64(out0_h, n0_hf, vC, vSn);
  htp_ops_rope_store64(out1_h, n1_hf, vC, vSn);
}

static inline void compute_layernorm_rope_head64_fp16(__fp16 *out_base, const __fp16 *in_base, const float *gamma,
                                                      int headNumber, HVX_Vector vC, HVX_Vector vSn, float epsilon) {
  HVX_Vector     vg0    = *((const HVX_UVector *) gamma);
  HVX_Vector     vg1    = *((const HVX_UVector *) (gamma + 32));
  HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
  HVX_Vector     g_e    = Q6_V_lo_W(g_deal);
  HVX_Vector     g_o    = Q6_V_hi_W(g_deal);
  int            h      = 0;
  for (; h + 2 <= headNumber; h += 2) {
    compute_layernorm_rope_two_heads64_fp16(out_base + (size_t) h * 64, out_base + (size_t) (h + 1) * 64,
                                            in_base + (size_t) h * 64, in_base + (size_t) (h + 1) * 64, g_e, g_o, vC,
                                            vSn, epsilon);
  }
  for (; h < headNumber; ++h) {
    compute_layernorm_rope_one_head64_fp16(out_base + (size_t) h * 64, in_base + (size_t) h * 64, g_e, g_o, vC, vSn,
                                           epsilon);
  }
}

// Fused norm+rope for head_dim = 64 * chunks with an even chunk count (head_dim % 128 == 0),
// covering 256..512 (e.g. Gemma-family 256). Same math as the head128 path generalized over
// 64-lane chunks: rope pairs chunk j with chunk j + chunks/2 (dims d and d + head_dim/2).
// The HVX locals stay under 2 KiB of the 32 KiB worker stack. Larger or odd-chunk head dims
// keep using the generic (unfused) path below, which remains correct for every shape.
// Array bound for the per-chunk vector scratch below; the dispatch condition ties head_dim to it.
#define HTP_ROPE_MAX_CHUNKS 8

static inline void compute_norm_rope_one_headMulti_fp16(__fp16 *out_h, const __fp16 *in_h, const float *gamma,
                                                        int chunks, const __fp16 *c_e, const __fp16 *c_o,
                                                        const __fp16 *s_e, const __fp16 *s_o, float epsilon,
                                                        int rms_norm) {
  if (chunks > HTP_ROPE_MAX_CHUNKS) {  // dispatch guards this; fail loudly instead of running off the stack
    FARF(ERROR, "norm_rope_headMulti: chunks=%d > %d", chunks, HTP_ROPE_MAX_CHUNKS);
    return;
  }
  const int        half_chunks = chunks / 2;
  HVX_Vector       x[HTP_ROPE_MAX_CHUNKS];
  HVX_Vector       n[HTP_ROPE_MAX_CHUNKS];
  const HVX_Vector zero = Q6_V_vsplat_R(0);
  HVX_Vector       sq0 = zero, sq1 = zero, sum0 = zero, sum1 = zero;
  for (int j = 0; j < chunks; ++j) {
    x[j]              = *((const HVX_UVector *) (in_h + 64 * j));
    HVX_VectorPair sf = Q6_Wsf_vcvt_Vhf(x[j]);
    HVX_Vector     lo = Q6_V_lo_W(sf);
    HVX_Vector     hi = Q6_V_hi_W(sf);
    sq0               = Q6_Vsf_vadd_VsfVsf(sq0, Q6_Vsf_vmpy_VsfVsf(lo, lo));
    sq1               = Q6_Vsf_vadd_VsfVsf(sq1, Q6_Vsf_vmpy_VsfVsf(hi, hi));
    if (!rms_norm) {
      sum0 = Q6_Vsf_vadd_VsfVsf(sum0, lo);
      sum1 = Q6_Vsf_vadd_VsfVsf(sum1, hi);
    }
  }
  float mean = 0.0f;
  if (!rms_norm) {
    mean = htp_ops_rope_reduce_sum2_f32(sum0, sum1) / (float) (chunks * 64);
  }
  float var = htp_ops_rope_reduce_sum2_f32(sq0, sq1) / (float) (chunks * 64);
  if (!rms_norm) {
    var -= mean * mean;
  }
  float inv = htp_ops_rope_fast_rsqrtf(var + epsilon);

  union {
    float   f;
    int32_t i;
  } ui = { .f = inv };

  union {
    float   f;
    int32_t i;
  } um = { .f = mean };

  const HVX_Vector vinv  = Q6_V_vsplat_R(ui.i);
  const HVX_Vector vmean = Q6_V_vsplat_R(um.i);
  for (int j = 0; j < chunks; ++j) {
    HVX_Vector     vg0 = *((const HVX_UVector *) (gamma + 64 * j));
    HVX_Vector     vg1 = *((const HVX_UVector *) (gamma + 64 * j + 32));
    HVX_VectorPair gd  = Q6_W_vdeal_VVR(vg1, vg0, -4);
    HVX_VectorPair sf  = Q6_Wsf_vcvt_Vhf(x[j]);
    HVX_Vector     lo  = Q6_V_lo_W(sf);
    HVX_Vector     hi  = Q6_V_hi_W(sf);
    if (!rms_norm) {
      lo = Q6_Vsf_vsub_VsfVsf(lo, vmean);
      hi = Q6_Vsf_vsub_VsfVsf(hi, vmean);
    }
    lo   = Q6_Vsf_vmpy_VsfVsf(lo, vinv);
    hi   = Q6_Vsf_vmpy_VsfVsf(hi, vinv);
    n[j] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lo, Q6_V_lo_W(gd)), Q6_Vsf_vmpy_VsfVsf(hi, Q6_V_hi_W(gd)));
  }
  for (int j = 0; j < half_chunks; ++j) {
    const HVX_Vector vcE = *((const HVX_UVector *) (c_e + 64 * j));
    const HVX_Vector vcO = *((const HVX_UVector *) (c_o + 64 * j));
    const HVX_Vector vsE = *((const HVX_UVector *) (s_e + 64 * j));
    const HVX_Vector vsO = *((const HVX_UVector *) (s_o + 64 * j));
    HVX_Vector       o0  = Q6_Vhf_equals_Vqf16(
      Q6_Vqf16_vsub_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(n[j], vcE), Q6_Vqf16_vmpy_VhfVhf(n[j + half_chunks], vsE)));
    HVX_Vector o1 = Q6_Vhf_equals_Vqf16(
      Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(n[j + half_chunks], vcO), Q6_Vqf16_vmpy_VhfVhf(n[j], vsO)));
    vmemu((HVX_Vector *) (out_h + 64 * j))                 = o0;
    vmemu((HVX_Vector *) (out_h + 64 * (j + half_chunks))) = o1;
  }
}

static inline void compute_norm_rope_headMulti_fp16(__fp16 *out_base, const __fp16 *in_base, const float *gamma,
                                                    int headNumber, int head_dim, const __fp16 *c_e, const __fp16 *c_o,
                                                    const __fp16 *s_e, const __fp16 *s_o, float epsilon, int rms_norm) {
  const int chunks = head_dim / 64;
  for (int h = 0; h < headNumber; ++h) {
    compute_norm_rope_one_headMulti_fp16(out_base + (size_t) h * head_dim, in_base + (size_t) h * head_dim, gamma,
                                         chunks, c_e, c_o, s_e, s_o, epsilon, rms_norm);
  }
}

static inline int htp_ops_rope_pick_batch_task_count(int batch_seq) {
    unsigned int worker_cap = g_max_num_workers;
    if (worker_cap <= 1 || batch_seq <= 1) {
        return 1;
    }
    return batch_seq < (int)worker_cap ? batch_seq : (int)worker_cap;
}

static inline void htp_ops_rope_fuse_layernorm_process_one_seq(
        int seq_idx,
        const __fp16* q_in, __fp16* q_out,
        const __fp16* k_in, __fp16* k_out,
        const __fp16* cos_even, const __fp16* cos_odd,
        const __fp16* sin_even, const __fp16* sin_odd,
        const float* q_gamma, const float* k_gamma,
        int num_head, int kv_num_head, int head_dim,
        int half_head_dim, int rope_half_head_dim, int rope_dim,
        float q_epsilon, float k_epsilon,
        int q_rms_norm, int k_rms_norm,
        __fp16* q_mid, __fp16* k_mid, __fp16* trig_mid, int input_c4, int seq_len) {
    const size_t q_seq_elems = (size_t)num_head * head_dim;
    const size_t k_seq_elems = (size_t)kv_num_head * head_dim;
    const __fp16* q_seq_in = q_in + (size_t)seq_idx * q_seq_elems;
    const __fp16* k_seq_in = k_in + (size_t)seq_idx * k_seq_elems;
    __fp16* q_seq_out = q_out + (size_t)seq_idx * q_seq_elems;
    __fp16* k_seq_out = k_out + (size_t)seq_idx * k_seq_elems;
    if (input_c4 && seq_len > 1) {
      htp_ops_rope_unpack_c4_token(q_in, q_mid, seq_idx, seq_len, (int) q_seq_elems);
      htp_ops_rope_unpack_c4_token(k_in, k_mid, seq_idx, seq_len, (int) k_seq_elems);
      q_seq_in = q_mid;
      k_seq_in = k_mid;
    }

    const __fp16* c_e = cos_even + (size_t)seq_idx * rope_dim;
    const __fp16* c_o = cos_odd + (size_t)seq_idx * rope_dim;
    const __fp16* s_e = sin_even + (size_t)seq_idx * rope_dim;
    const __fp16* s_o = sin_odd + (size_t)seq_idx * rope_dim;
    if (q_gamma != NULL && k_gamma != NULL && head_dim == 128 &&
        half_head_dim == 64 && rope_half_head_dim == 64) {
        l2fetch(q_seq_in, VLEN, VLEN, (num_head * 128 * (int)sizeof(__fp16)) / VLEN, 0);
        l2fetch(k_seq_in, VLEN, VLEN, (kv_num_head * 128 * (int)sizeof(__fp16)) / VLEN, 0);
        if (q_rms_norm) {
            compute_rmsnorm_rope_head128_fp16(q_seq_out, q_seq_in, q_gamma, num_head,
                                              c_e, c_o, s_e, s_o, q_epsilon);
        } else {
            compute_layernorm_rope_head128_fp16(q_seq_out, q_seq_in, q_gamma, num_head,
                                                c_e, c_o, s_e, s_o, q_epsilon, q_rms_norm);
        }
        if (k_rms_norm) {
            compute_rmsnorm_rope_head128_fp16(k_seq_out, k_seq_in, k_gamma, kv_num_head,
                                              c_e, c_o, s_e, s_o, k_epsilon);
        } else {
            compute_layernorm_rope_head128_fp16(k_seq_out, k_seq_in, k_gamma, kv_num_head,
                                                c_e, c_o, s_e, s_o, k_epsilon, k_rms_norm);
        }
        return;
    }
    if (q_gamma != NULL && k_gamma != NULL && head_dim == 64 && half_head_dim == 32 && rope_half_head_dim == 32) {
      // Pack (c_e|c_o) and (s_e|s_o) into two vectors; negating the s_e half once per token
      // turns the per-head rope into n*C + vror(n,64B)*Sn with no per-head masking.
      memcpy(trig_mid, c_e, (size_t) half_head_dim * sizeof(__fp16));
      memcpy(trig_mid + 32, c_o, (size_t) half_head_dim * sizeof(__fp16));
      memcpy(trig_mid + 64, s_e, (size_t) half_head_dim * sizeof(__fp16));
      memcpy(trig_mid + 96, s_o, (size_t) half_head_dim * sizeof(__fp16));
      const HVX_Vector vC  = vmem((const HVX_Vector *) trig_mid);
      const HVX_Vector vS  = vmem((const HVX_Vector *) (trig_mid + 64));
      const HVX_Vector vSn = Q6_V_vxor_VV(vS, htp_ops_rope_signmask_low64B());
      l2fetch(q_seq_in, VLEN, VLEN, (num_head * 64 * (int) sizeof(__fp16)) / VLEN, 0);
      l2fetch(k_seq_in, VLEN, VLEN, (kv_num_head * 64 * (int) sizeof(__fp16)) / VLEN, 0);
      if (q_rms_norm) {
        compute_rmsnorm_rope_head64_fp16(q_seq_out, q_seq_in, q_gamma, num_head, vC, vSn, q_epsilon);
      } else {
        compute_layernorm_rope_head64_fp16(q_seq_out, q_seq_in, q_gamma, num_head, vC, vSn, q_epsilon);
      }
      if (k_rms_norm) {
        compute_rmsnorm_rope_head64_fp16(k_seq_out, k_seq_in, k_gamma, kv_num_head, vC, vSn, k_epsilon);
      } else {
        compute_layernorm_rope_head64_fp16(k_seq_out, k_seq_in, k_gamma, kv_num_head, vC, vSn, k_epsilon);
      }
      return;
    }
    if (q_gamma != NULL && k_gamma != NULL && rope_half_head_dim == half_head_dim && head_dim > 128 &&
        head_dim <= HTP_ROPE_MAX_CHUNKS * 64 && (head_dim % 128) == 0 && half_head_dim % 64 == 0) {
      l2fetch(q_seq_in, VLEN, VLEN, (num_head * head_dim * (int) sizeof(__fp16)) / VLEN, 0);
      l2fetch(k_seq_in, VLEN, VLEN, (kv_num_head * head_dim * (int) sizeof(__fp16)) / VLEN, 0);
      compute_norm_rope_headMulti_fp16(q_seq_out, q_seq_in, q_gamma, num_head, head_dim, c_e, c_o, s_e, s_o, q_epsilon,
                                       q_rms_norm);
      compute_norm_rope_headMulti_fp16(k_seq_out, k_seq_in, k_gamma, kv_num_head, head_dim, c_e, c_o, s_e, s_o,
                                       k_epsilon, k_rms_norm);
      return;
    }
    memcpy(trig_mid, c_e, (size_t)half_head_dim * sizeof(__fp16));
    memcpy(trig_mid + half_head_dim, c_o, (size_t)half_head_dim * sizeof(__fp16));
    memcpy(trig_mid + head_dim, s_e, (size_t)half_head_dim * sizeof(__fp16));
    memcpy(trig_mid + head_dim + half_head_dim, s_o, (size_t)half_head_dim * sizeof(__fp16));
    c_e = trig_mid;
    c_o = trig_mid + half_head_dim;
    s_e = trig_mid + head_dim;
    s_o = trig_mid + head_dim + half_head_dim;

    const __fp16* q_rope_in = q_seq_in;
    if (q_gamma != NULL) {
        compute_layernorm_head_fp16(q_mid, q_seq_in, q_gamma, num_head, head_dim, q_epsilon, q_rms_norm);
        q_rope_in = q_mid;
    }
    compute_rope_head_fp16(q_seq_out, q_rope_in, num_head, head_dim, c_e, c_o, s_e, s_o,
                           rope_half_head_dim, half_head_dim);

    const __fp16* k_rope_in = k_seq_in;
    if (k_gamma != NULL) {
        compute_layernorm_head_fp16(k_mid, k_seq_in, k_gamma, kv_num_head, head_dim, k_epsilon, k_rms_norm);
        k_rope_in = k_mid;
    }
    compute_rope_head_fp16(k_seq_out, k_rope_in, kv_num_head, head_dim, c_e, c_o, s_e, s_o,
                           rope_half_head_dim, half_head_dim);
}

static void htp_ops_rope_fuse_layernorm_batch_worker(void* data, int worker_index) {
    HtpOpsRopeFuseLayernormBatchTaskState* state = (HtpOpsRopeFuseLayernormBatchTaskState*)data;
    uint8_t* worker_vtcm = state->workspace_base + (size_t)worker_index * state->worker_vtcm_bytes;
    uint8_t* worker_vtcm_ptr = worker_vtcm;
    __fp16* q_mid = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)state->num_head * state->head_dim * sizeof(__fp16));
    __fp16* k_mid = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)state->kv_num_head * state->head_dim * sizeof(__fp16));
    __fp16* trig_mid = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)2 * state->head_dim * sizeof(__fp16));

    while (1) {
        unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
        if ((int)task_id >= state->batch_seq) {
            break;
        }
        htp_ops_rope_fuse_layernorm_process_one_seq((int)task_id,
                                                    state->q_in, state->q_out,
                                                    state->k_in, state->k_out,
                                                    state->cos_even, state->cos_odd,
                                                    state->sin_even, state->sin_odd,
                                                    state->q_gamma, state->k_gamma,
                                                    state->num_head, state->kv_num_head, state->head_dim,
                                                    state->half_head_dim, state->rope_half_head_dim, state->rope_dim,
                                                    state->q_epsilon, state->k_epsilon,
                                                    state->q_rms_norm, state->k_rms_norm,
                                                    q_mid, k_mid, trig_mid,
                                                    state->input_c4, state->batch_seq);
    }

    worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

static void htp_ops_rope_batch_worker(void* data, int worker_index) {
    (void)worker_index;
    HtpOpsRopeBatchTaskState* state = (HtpOpsRopeBatchTaskState*)data;
    const size_t q_seq_elems = (size_t)state->num_head * state->head_dim;
    const size_t k_seq_elems = (size_t)state->kv_num_head * state->head_dim;

    while (1) {
        unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
        if ((int)task_id >= state->batch_seq) {
            break;
        }
        const int i = (int)task_id;
        const __fp16* c_e = state->cos_even + (size_t)i * state->rope_dim;
        const __fp16* c_o = state->cos_odd + (size_t)i * state->rope_dim;
        const __fp16* s_e = state->sin_even + (size_t)i * state->rope_dim;
        const __fp16* s_o = state->sin_odd + (size_t)i * state->rope_dim;
        if (state->input_c4) {
            compute_rope_head64blocks_c4_fp16(state->q_out + (size_t)i * q_seq_elems,
                                              state->q_in, i, state->batch_seq, state->num_head,
                                              state->head_dim, state->half_head_dim,
                                              c_e, c_o, s_e, s_o, state->rope_half_head_dim);
            compute_rope_head64blocks_c4_fp16(state->k_out + (size_t)i * k_seq_elems,
                                              state->k_in, i, state->batch_seq, state->kv_num_head,
                                              state->head_dim, state->half_head_dim,
                                              c_e, c_o, s_e, s_o, state->rope_half_head_dim);
            continue;
        }
        const __fp16* q_seq_in = state->q_in + (size_t)i * q_seq_elems;
        const __fp16* k_seq_in = state->k_in + (size_t)i * k_seq_elems;
        compute_rope_head_fp16(state->q_out + (size_t)i * q_seq_elems,
                               q_seq_in,
                               state->num_head, state->head_dim, c_e, c_o, s_e, s_o,
                               state->rope_half_head_dim, state->half_head_dim);
        compute_rope_head_fp16(state->k_out + (size_t)i * k_seq_elems,
                               k_seq_in,
                               state->kv_num_head, state->head_dim, c_e, c_o, s_e, s_o,
                               state->rope_half_head_dim, state->half_head_dim);
    }

    worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

// Helper function to apply RoPE vector logic for multiple heads in a batch.
static inline void compute_rope_head_fp16(__fp16* out_base, const __fp16* in_base, int num_head, int head_dim,
                                          const __fp16* c_e, const __fp16* c_o,
                                          const __fp16* s_e, const __fp16* s_o,
                                          int rope_half_head_dim, int half_head_dim) {
    if (head_dim >= 128 && (half_head_dim % 64) == 0 &&
        rope_half_head_dim > 0 && rope_half_head_dim <= half_head_dim) {
        compute_rope_head64blocks_fp16(out_base, in_base, num_head, head_dim, half_head_dim,
                                       c_e, c_o, s_e, s_o, rope_half_head_dim);
        return;
    }
    int d = 0;
    int pack = 64;
#ifdef __HVX_LENGTH__
    pack = __HVX_LENGTH__ / sizeof(__fp16);
#endif

    if (head_dim < pack) {
        for (int h = 0; h < num_head; ++h) {
            const __fp16* in_h = in_base + (size_t)h * head_dim;
            __fp16* out_h = out_base + (size_t)h * head_dim;
            int x = 0;
            for (; x < rope_half_head_dim; ++x) {
                const float q0 = (float)in_h[x];
                const float q1 = (float)in_h[x + half_head_dim];
                out_h[x] = (__fp16)(q0 * (float)c_e[x] - q1 * (float)s_e[x]);
                out_h[x + half_head_dim] = (__fp16)(q1 * (float)c_o[x] + q0 * (float)s_o[x]);
            }
            for (; x < half_head_dim; ++x) {
                out_h[x] = in_h[x];
                out_h[x + half_head_dim] = in_h[x + half_head_dim];
            }
        }
        return;
    }

    for (; d + pack <= rope_half_head_dim; d += pack) {
        HVX_Vector v_c0 = vmemu((HVX_Vector*)&c_e[d]);
        HVX_Vector v_c1 = vmemu((HVX_Vector*)&c_o[d]);
        HVX_Vector v_se = vmemu((HVX_Vector*)&s_e[d]);
        HVX_Vector v_so = vmemu((HVX_Vector*)&s_o[d]);

        int h = 0;
        for (; h + 2 <= num_head; h += 2) {
            const __fp16* in_h0 = in_base + (size_t)h * head_dim;
            const __fp16* in_h1 = in_h0 + head_dim;
            __fp16* out_h0 = out_base + (size_t)h * head_dim;
            __fp16* out_h1 = out_h0 + head_dim;

            HVX_Vector v_q00 = vmemu((HVX_Vector*)&in_h0[d]);
            HVX_Vector v_q01 = vmemu((HVX_Vector*)&in_h0[d + half_head_dim]);
            HVX_Vector v_q10 = vmemu((HVX_Vector*)&in_h1[d]);
            HVX_Vector v_q11 = vmemu((HVX_Vector*)&in_h1[d + half_head_dim]);

            HVX_Vector v_q00c0 = Q6_Vqf16_vmpy_VhfVhf(v_q00, v_c0);
            HVX_Vector v_q01se = Q6_Vqf16_vmpy_VhfVhf(v_q01, v_se);
            HVX_Vector v_res00 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(v_q00c0, v_q01se));
            vmemu((HVX_Vector*)&out_h0[d]) = v_res00;

            HVX_Vector v_q01c1 = Q6_Vqf16_vmpy_VhfVhf(v_q01, v_c1);
            HVX_Vector v_q00so = Q6_Vqf16_vmpy_VhfVhf(v_q00, v_so);
            HVX_Vector v_res01 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(v_q01c1, v_q00so));
            vmemu((HVX_Vector*)&out_h0[d + half_head_dim]) = v_res01;

            HVX_Vector v_q10c0 = Q6_Vqf16_vmpy_VhfVhf(v_q10, v_c0);
            HVX_Vector v_q11se = Q6_Vqf16_vmpy_VhfVhf(v_q11, v_se);
            HVX_Vector v_res10 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(v_q10c0, v_q11se));
            vmemu((HVX_Vector*)&out_h1[d]) = v_res10;

            HVX_Vector v_q11c1 = Q6_Vqf16_vmpy_VhfVhf(v_q11, v_c1);
            HVX_Vector v_q10so = Q6_Vqf16_vmpy_VhfVhf(v_q10, v_so);
            HVX_Vector v_res11 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(v_q11c1, v_q10so));
            vmemu((HVX_Vector*)&out_h1[d + half_head_dim]) = v_res11;
        }

        for (; h < num_head; ++h) {
            const __fp16* in_h = in_base + (size_t)h * head_dim;
            __fp16* out_h = out_base + (size_t)h * head_dim;
            HVX_Vector v_q0 = vmemu((HVX_Vector*)&in_h[d]);
            HVX_Vector v_q1 = vmemu((HVX_Vector*)&in_h[d + half_head_dim]);

            HVX_Vector v_q0c0 = Q6_Vqf16_vmpy_VhfVhf(v_q0, v_c0);
            HVX_Vector v_q1se = Q6_Vqf16_vmpy_VhfVhf(v_q1, v_se);
            HVX_Vector v_res0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(v_q0c0, v_q1se));
            vmemu((HVX_Vector*)&out_h[d]) = v_res0;

            HVX_Vector v_q1c1 = Q6_Vqf16_vmpy_VhfVhf(v_q1, v_c1);
            HVX_Vector v_q0so = Q6_Vqf16_vmpy_VhfVhf(v_q0, v_so);
            HVX_Vector v_res1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(v_q1c1, v_q0so));
            vmemu((HVX_Vector*)&out_h[d + half_head_dim]) = v_res1;
        }
    }

    int remain_rope = rope_half_head_dim - d;
    if (remain_rope > 0) {
        __fp16 tmp_c[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
        __fp16 tmp_co[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
        __fp16 tmp_s[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
        __fp16 tmp_so[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
        memcpy(tmp_c, &c_e[d], remain_rope * sizeof(__fp16));
        memcpy(tmp_co, &c_o[d], remain_rope * sizeof(__fp16));
        memcpy(tmp_s, &s_e[d], remain_rope * sizeof(__fp16));
        memcpy(tmp_so, &s_o[d], remain_rope * sizeof(__fp16));
        HVX_Vector v_c0 = vmem((HVX_Vector*)tmp_c);
        HVX_Vector v_c1 = vmem((HVX_Vector*)tmp_co);
        HVX_Vector v_se = vmem((HVX_Vector*)tmp_s);
        HVX_Vector v_so = vmem((HVX_Vector*)tmp_so);

        int h = 0;
        for (; h + 2 <= num_head; h += 2) {
            const __fp16* in_h0 = in_base + (size_t)h * head_dim;
            const __fp16* in_h1 = in_h0 + head_dim;
            __fp16* out_h0 = out_base + (size_t)h * head_dim;
            __fp16* out_h1 = out_h0 + head_dim;

            __fp16 tmp_in00[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
            __fp16 tmp_in01[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
            __fp16 tmp_in10[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
            __fp16 tmp_in11[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
            memcpy(tmp_in00, &in_h0[d], remain_rope * sizeof(__fp16));
            memcpy(tmp_in01, &in_h0[d + half_head_dim], remain_rope * sizeof(__fp16));
            memcpy(tmp_in10, &in_h1[d], remain_rope * sizeof(__fp16));
            memcpy(tmp_in11, &in_h1[d + half_head_dim], remain_rope * sizeof(__fp16));

            HVX_Vector v_q00 = vmem((HVX_Vector*)tmp_in00);
            HVX_Vector v_q01 = vmem((HVX_Vector*)tmp_in01);
            HVX_Vector v_q10 = vmem((HVX_Vector*)tmp_in10);
            HVX_Vector v_q11 = vmem((HVX_Vector*)tmp_in11);

            HVX_Vector v_q00c0 = Q6_Vqf16_vmpy_VhfVhf(v_q00, v_c0);
            HVX_Vector v_q01se = Q6_Vqf16_vmpy_VhfVhf(v_q01, v_se);
            HVX_Vector v_res00 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(v_q00c0, v_q01se));

            HVX_Vector v_q01c1 = Q6_Vqf16_vmpy_VhfVhf(v_q01, v_c1);
            HVX_Vector v_q00so = Q6_Vqf16_vmpy_VhfVhf(v_q00, v_so);
            HVX_Vector v_res01 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(v_q01c1, v_q00so));

            HVX_Vector v_q10c0 = Q6_Vqf16_vmpy_VhfVhf(v_q10, v_c0);
            HVX_Vector v_q11se = Q6_Vqf16_vmpy_VhfVhf(v_q11, v_se);
            HVX_Vector v_res10 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(v_q10c0, v_q11se));

            HVX_Vector v_q11c1 = Q6_Vqf16_vmpy_VhfVhf(v_q11, v_c1);
            HVX_Vector v_q10so = Q6_Vqf16_vmpy_VhfVhf(v_q10, v_so);
            HVX_Vector v_res11 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(v_q11c1, v_q10so));

            __fp16 tmp_out00[128 / sizeof(__fp16)] __attribute__((aligned(128)));
            __fp16 tmp_out01[128 / sizeof(__fp16)] __attribute__((aligned(128)));
            __fp16 tmp_out10[128 / sizeof(__fp16)] __attribute__((aligned(128)));
            __fp16 tmp_out11[128 / sizeof(__fp16)] __attribute__((aligned(128)));

            vmem((HVX_Vector*)tmp_out00) = v_res00;
            vmem((HVX_Vector*)tmp_out01) = v_res01;
            vmem((HVX_Vector*)tmp_out10) = v_res10;
            vmem((HVX_Vector*)tmp_out11) = v_res11;

            memcpy(&out_h0[d], tmp_out00, remain_rope * sizeof(__fp16));
            memcpy(&out_h0[d + half_head_dim], tmp_out01, remain_rope * sizeof(__fp16));
            memcpy(&out_h1[d], tmp_out10, remain_rope * sizeof(__fp16));
            memcpy(&out_h1[d + half_head_dim], tmp_out11, remain_rope * sizeof(__fp16));
        }

        for (; h < num_head; ++h) {
            const __fp16* in_h = in_base + (size_t)h * head_dim;
            __fp16* out_h = out_base + (size_t)h * head_dim;

            __fp16 tmp_in0[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
            __fp16 tmp_in1[128 / sizeof(__fp16)] __attribute__((aligned(128))) = {0};
            memcpy(tmp_in0, &in_h[d], remain_rope * sizeof(__fp16));
            memcpy(tmp_in1, &in_h[d + half_head_dim], remain_rope * sizeof(__fp16));

            HVX_Vector v_q0 = vmem((HVX_Vector*)tmp_in0);
            HVX_Vector v_q1 = vmem((HVX_Vector*)tmp_in1);

            HVX_Vector v_q0c0 = Q6_Vqf16_vmpy_VhfVhf(v_q0, v_c0);
            HVX_Vector v_q1se = Q6_Vqf16_vmpy_VhfVhf(v_q1, v_se);
            HVX_Vector v_res0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(v_q0c0, v_q1se));

            HVX_Vector v_q1c1 = Q6_Vqf16_vmpy_VhfVhf(v_q1, v_c1);
            HVX_Vector v_q0so = Q6_Vqf16_vmpy_VhfVhf(v_q0, v_so);
            HVX_Vector v_res1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(v_q1c1, v_q0so));

            __fp16 tmp_out0[128 / sizeof(__fp16)] __attribute__((aligned(128)));
            __fp16 tmp_out1[128 / sizeof(__fp16)] __attribute__((aligned(128)));
            vmem((HVX_Vector*)tmp_out0) = v_res0;
            vmem((HVX_Vector*)tmp_out1) = v_res1;

            memcpy(&out_h[d], tmp_out0, remain_rope * sizeof(__fp16));
            memcpy(&out_h[d + half_head_dim], tmp_out1, remain_rope * sizeof(__fp16));
        }
        d += remain_rope;
    }

    for (; d + pack <= half_head_dim; d += pack) {
        int h = 0;
        for (; h + 2 <= num_head; h += 2) {
            const __fp16* in_h0 = in_base + (size_t)h * head_dim;
            const __fp16* in_h1 = in_h0 + head_dim;
            __fp16* out_h0 = out_base + (size_t)h * head_dim;
            __fp16* out_h1 = out_h0 + head_dim;
            vmemu((HVX_Vector*)&out_h0[d]) = vmemu((HVX_Vector*)&in_h0[d]);
            vmemu((HVX_Vector*)&out_h0[d + half_head_dim]) = vmemu((HVX_Vector*)&in_h0[d + half_head_dim]);
            vmemu((HVX_Vector*)&out_h1[d]) = vmemu((HVX_Vector*)&in_h1[d]);
            vmemu((HVX_Vector*)&out_h1[d + half_head_dim]) = vmemu((HVX_Vector*)&in_h1[d + half_head_dim]);
        }
        for (; h < num_head; ++h) {
            const __fp16* in_h = in_base + (size_t)h * head_dim;
            __fp16* out_h = out_base + (size_t)h * head_dim;
            vmemu((HVX_Vector*)&out_h[d]) = vmemu((HVX_Vector*)&in_h[d]);
            vmemu((HVX_Vector*)&out_h[d + half_head_dim]) = vmemu((HVX_Vector*)&in_h[d + half_head_dim]);
        }
    }

    int remain_half = half_head_dim - d;
    if (remain_half > 0) {
        int h = 0;
        for (; h + 2 <= num_head; h += 2) {
            const __fp16* in_h0 = in_base + (size_t)h * head_dim;
            const __fp16* in_h1 = in_h0 + head_dim;
            __fp16* out_h0 = out_base + (size_t)h * head_dim;
            __fp16* out_h1 = out_h0 + head_dim;

            memcpy(&out_h0[d], &in_h0[d], remain_half * sizeof(__fp16));
            memcpy(&out_h0[d + half_head_dim], &in_h0[d + half_head_dim], remain_half * sizeof(__fp16));
            memcpy(&out_h1[d], &in_h1[d], remain_half * sizeof(__fp16));
            memcpy(&out_h1[d + half_head_dim], &in_h1[d + half_head_dim], remain_half * sizeof(__fp16));
        }
        for (; h < num_head; ++h) {
            const __fp16* in_h = in_base + (size_t)h * head_dim;
            __fp16* out_h = out_base + (size_t)h * head_dim;

            memcpy(&out_h[d], &in_h[d], remain_half * sizeof(__fp16));
            memcpy(&out_h[d + half_head_dim], &in_h[d + half_head_dim], remain_half * sizeof(__fp16));
        }
        d += remain_half;
    }
}

// NCHW layout RoPE computation
AEEResult htp_ops_rope(uint8_t* q_out_ptr, uint8_t* q_in_ptr,
                           uint8_t* k_out_ptr, uint8_t* k_in_ptr,
                           uint8_t* cos_even_ptr, uint8_t* cos_odd_ptr,
                           uint8_t* sin_even_ptr, uint8_t* sin_odd_ptr,
                           int32_t batch_seq, int32_t num_head, int32_t kv_num_head,
                           int32_t head_dim, int32_t rope_dim, int32_t input_c4) {

    if (head_dim % 2 != 0) return -1;

    int half_head_dim = head_dim / 2;
    int rope_half_head_dim = rope_dim / 2;
    if (rope_half_head_dim > half_head_dim) rope_half_head_dim = half_head_dim;

    __fp16* q_out = (__fp16*)q_out_ptr;
    const __fp16* q_in = (const __fp16*)q_in_ptr;
    __fp16* k_out = (__fp16*)k_out_ptr;
    const __fp16* k_in = (const __fp16*)k_in_ptr;
    const __fp16* cos_even = (const __fp16*)cos_even_ptr;
    const __fp16* cos_odd = (const __fp16*)cos_odd_ptr;
    const __fp16* sin_even = (const __fp16*)sin_even_ptr;
    const __fp16* sin_odd = (const __fp16*)sin_odd_ptr;

    size_t q_size = (size_t)batch_seq * num_head * head_dim * sizeof(__fp16); (void)q_size;
    size_t k_size = (size_t)batch_seq * kv_num_head * head_dim * sizeof(__fp16); (void)k_size;
    size_t trig_size = (size_t)batch_seq * rope_dim * sizeof(__fp16); (void)trig_size;


    const int n_tasks = htp_ops_rope_pick_batch_task_count(batch_seq);
    const size_t q_seq_elems = (size_t)num_head * head_dim;
    const size_t k_seq_elems = (size_t)kv_num_head * head_dim;
    if (n_tasks <= 1) {
        for (int i = 0; i < batch_seq; ++i) {
            const __fp16* c_e = cos_even + (size_t)i * rope_dim;
            const __fp16* c_o = cos_odd + (size_t)i * rope_dim;
            const __fp16* s_e = sin_even + (size_t)i * rope_dim;
            const __fp16* s_o = sin_odd + (size_t)i * rope_dim;
            if (input_c4) {
                compute_rope_head64blocks_c4_fp16(q_out + (size_t)i * q_seq_elems,
                                                  q_in, i, batch_seq, num_head,
                                                  head_dim, half_head_dim,
                                                  c_e, c_o, s_e, s_o, rope_half_head_dim);
                compute_rope_head64blocks_c4_fp16(k_out + (size_t)i * k_seq_elems,
                                                  k_in, i, batch_seq, kv_num_head,
                                                  head_dim, half_head_dim,
                                                  c_e, c_o, s_e, s_o, rope_half_head_dim);
                continue;
            }
            const __fp16* q_seq_in = q_in + (size_t)i * q_seq_elems;
            const __fp16* k_seq_in = k_in + (size_t)i * k_seq_elems;
            compute_rope_head_fp16(q_out + (size_t)i * q_seq_elems,
                                   q_seq_in,
                                   num_head, head_dim, c_e, c_o, s_e, s_o,
                                   rope_half_head_dim, half_head_dim);

            compute_rope_head_fp16(k_out + (size_t)i * k_seq_elems,
                                   k_seq_in,
                                   kv_num_head, head_dim, c_e, c_o, s_e, s_o,
                                   rope_half_head_dim, half_head_dim);
        }
    } else {
        HtpOpsRopeBatchTaskState state = {};
        state.batch_seq = batch_seq;
        state.num_head = num_head;
        state.kv_num_head = kv_num_head;
        state.head_dim = head_dim;
        state.half_head_dim = half_head_dim;
        state.rope_half_head_dim = rope_half_head_dim;
        state.rope_dim = rope_dim;
        state.q_in = q_in;
        state.q_out = q_out;
        state.k_in = k_in;
        state.k_out = k_out;
        state.cos_even = cos_even;
        state.cos_odd = cos_odd;
        state.sin_even = sin_even;
        state.sin_odd = sin_odd;
        state.input_c4 = input_c4;

        worker_pool_job_t job;
        job.fptr = htp_ops_rope_batch_worker;
        job.dptr = &state;
        worker_pool_synctoken_init(&(state.sync_ctx), n_tasks);
        for (int i = 0; i < n_tasks; ++i) {
            worker_pool_submit(NULL, job);
        }
        worker_pool_synctoken_wait(&(state.sync_ctx));
    }

    return AEE_SUCCESS;
}

static inline void compute_layernorm_one_head_fp16(__fp16* out_h, const __fp16* in_h, const float* gamma,
                                                   int head_dim, float epsilon, int rms_norm) {
    __fp16* __restrict out_ptr = out_h;
    const __fp16* __restrict in_ptr = in_h;
    const float* __restrict gamma_ptr = gamma;

    float sum = 0.0f;
    float sqsum = 0.0f;
    const int fullUnit = head_dim >> 6;
    const int vec_end = fullUnit << 6;

    HVX_Vector vsqsum0 = Q6_V_vsplat_R(0);
    HVX_Vector vsqsum1 = Q6_V_vsplat_R(0);
    HVX_Vector vsum0 = Q6_V_vsplat_R(0);
    HVX_Vector vsum1 = Q6_V_vsplat_R(0);

    if (rms_norm) {
        const __fp16* vec_in_ptr = in_ptr;
        for (int i = 0; i < fullUnit; ++i, vec_in_ptr += 64) {
            HVX_Vector s_hf = *((const HVX_UVector*)vec_in_ptr);
            HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(s_hf);
            HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
            HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);

            vsqsum0 = Q6_Vsf_vadd_VsfVsf(vsqsum0, Q6_Vsf_vmpy_VsfVsf(s_sf0, s_sf0));
            vsqsum1 = Q6_Vsf_vadd_VsfVsf(vsqsum1, Q6_Vsf_vmpy_VsfVsf(s_sf1, s_sf1));
        }
    } else {
        const __fp16* vec_in_ptr = in_ptr;
        for (int i = 0; i < fullUnit; ++i, vec_in_ptr += 64) {
            HVX_Vector s_hf = *((const HVX_UVector*)vec_in_ptr);
            HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(s_hf);
            HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
            HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);

            vsum0 = Q6_Vsf_vadd_VsfVsf(vsum0, s_sf0);
            vsum1 = Q6_Vsf_vadd_VsfVsf(vsum1, s_sf1);
            vsqsum0 = Q6_Vsf_vadd_VsfVsf(vsqsum0, Q6_Vsf_vmpy_VsfVsf(s_sf0, s_sf0));
            vsqsum1 = Q6_Vsf_vadd_VsfVsf(vsqsum1, Q6_Vsf_vmpy_VsfVsf(s_sf1, s_sf1));
        }
    }

    if (fullUnit > 0) {
        HVX_Vector vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum0, vsqsum1);
        vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 64));
        vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 32));
        vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 16));
        vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 8));
        vsqsum = Q6_Vsf_vadd_VsfVsf(vsqsum, Q6_V_vror_VR(vsqsum, 4));
        union { HVX_Vector v; float f[32]; } usqsum = { .v = vsqsum };
        sqsum = usqsum.f[0];

        if (!rms_norm) {
            HVX_Vector vsum = Q6_Vsf_vadd_VsfVsf(vsum0, vsum1);
            vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 64));
            vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 32));
            vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 16));
            vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 8));
            vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_V_vror_VR(vsum, 4));
            union { HVX_Vector v; float f[32]; } usum = { .v = vsum };
            sum = usum.f[0];
        }
    }

    for (int i = vec_end; i < head_dim; ++i) {
        float val = (float)in_ptr[i];
        if (!rms_norm) {
            sum += val;
        }
        sqsum += val * val;
    }

    float mean = 0.0f;
    if (!rms_norm) {
        mean = sum / head_dim;
    }
    float variance = sqsum / head_dim;
    if (!rms_norm) {
        variance -= mean * mean;
    }
    float inv_std = 1.0f / __builtin_sqrtf(variance + epsilon);

    union { float f; int32_t i; } u_mean = { .f = mean };
    union { float f; int32_t i; } u_inv_std = { .f = inv_std };
    HVX_Vector vmean = Q6_V_vsplat_R(u_mean.i);
    HVX_Vector vinv_std = Q6_V_vsplat_R(u_inv_std.i);

    const __fp16* vec_in_ptr = in_ptr;
    __fp16* vec_out_ptr = out_ptr;
    const float* vec_gamma_ptr = gamma_ptr;
    for (int i = 0; i < fullUnit; ++i, vec_in_ptr += 64, vec_out_ptr += 64, vec_gamma_ptr += 64) {
        HVX_Vector s_hf = *((const HVX_UVector*)vec_in_ptr);
        HVX_VectorPair s_sf = Q6_Wsf_vcvt_Vhf(s_hf);
        HVX_Vector s_sf0 = Q6_V_lo_W(s_sf);
        HVX_Vector s_sf1 = Q6_V_hi_W(s_sf);

        HVX_Vector out0 = rms_norm ? s_sf0 : Q6_Vsf_vsub_VsfVsf(s_sf0, vmean);
        HVX_Vector out1 = rms_norm ? s_sf1 : Q6_Vsf_vsub_VsfVsf(s_sf1, vmean);
        out0 = Q6_Vsf_vmpy_VsfVsf(out0, vinv_std);
        out1 = Q6_Vsf_vmpy_VsfVsf(out1, vinv_std);

        HVX_Vector vg0 = *((const HVX_UVector*)vec_gamma_ptr);
        HVX_Vector vg1 = *((const HVX_UVector*)(vec_gamma_ptr + 32));
        HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
        out0 = Q6_Vsf_vmpy_VsfVsf(out0, Q6_V_lo_W(g_deal));
        out1 = Q6_Vsf_vmpy_VsfVsf(out1, Q6_V_hi_W(g_deal));

        HVX_Vector out_hf = Q6_Vhf_vcvt_VsfVsf(out0, out1);
        *((HVX_UVector*)vec_out_ptr) = out_hf;
    }

    for (int i = vec_end; i < head_dim; ++i) {
        float val = (float)in_ptr[i];
        float norm_val = (val - mean) * inv_std;
        norm_val *= gamma_ptr[i];
        out_ptr[i] = (__fp16)norm_val;
    }
}

static inline void compute_layernorm_two_heads_fp16(__fp16* out0_h, __fp16* out1_h,
                                                    const __fp16* in0_h, const __fp16* in1_h,
                                                    const float* gamma, int head_dim,
                                                    float epsilon, int rms_norm) {
    __fp16* __restrict out0_ptr = out0_h;
    __fp16* __restrict out1_ptr = out1_h;
    const __fp16* __restrict in0_ptr = in0_h;
    const __fp16* __restrict in1_ptr = in1_h;
    const float* __restrict gamma_ptr = gamma;

    float sum0 = 0.0f, sum1 = 0.0f;
    float sqsum0 = 0.0f, sqsum1 = 0.0f;
    const int fullUnit = head_dim >> 6;
    const int vec_end = fullUnit << 6;

    HVX_Vector v0_sqsum0 = Q6_V_vsplat_R(0);
    HVX_Vector v0_sqsum1 = Q6_V_vsplat_R(0);
    HVX_Vector v1_sqsum0 = Q6_V_vsplat_R(0);
    HVX_Vector v1_sqsum1 = Q6_V_vsplat_R(0);
    HVX_Vector v0_sum0 = Q6_V_vsplat_R(0);
    HVX_Vector v0_sum1 = Q6_V_vsplat_R(0);
    HVX_Vector v1_sum0 = Q6_V_vsplat_R(0);
    HVX_Vector v1_sum1 = Q6_V_vsplat_R(0);

    const __fp16* vec_in0_ptr = in0_ptr;
    const __fp16* vec_in1_ptr = in1_ptr;
    if (rms_norm) {
        for (int i = 0; i < fullUnit; ++i, vec_in0_ptr += 64, vec_in1_ptr += 64) {
            HVX_Vector s0_hf = *((const HVX_UVector*)vec_in0_ptr);
            HVX_Vector s1_hf = *((const HVX_UVector*)vec_in1_ptr);

            HVX_VectorPair s0_sf = Q6_Wsf_vcvt_Vhf(s0_hf);
            HVX_VectorPair s1_sf = Q6_Wsf_vcvt_Vhf(s1_hf);

            HVX_Vector s00 = Q6_V_lo_W(s0_sf);
            HVX_Vector s01 = Q6_V_hi_W(s0_sf);
            HVX_Vector s10 = Q6_V_lo_W(s1_sf);
            HVX_Vector s11 = Q6_V_hi_W(s1_sf);

            v0_sqsum0 = Q6_Vsf_vadd_VsfVsf(v0_sqsum0, Q6_Vsf_vmpy_VsfVsf(s00, s00));
            v0_sqsum1 = Q6_Vsf_vadd_VsfVsf(v0_sqsum1, Q6_Vsf_vmpy_VsfVsf(s01, s01));
            v1_sqsum0 = Q6_Vsf_vadd_VsfVsf(v1_sqsum0, Q6_Vsf_vmpy_VsfVsf(s10, s10));
            v1_sqsum1 = Q6_Vsf_vadd_VsfVsf(v1_sqsum1, Q6_Vsf_vmpy_VsfVsf(s11, s11));
        }
    } else {
        for (int i = 0; i < fullUnit; ++i, vec_in0_ptr += 64, vec_in1_ptr += 64) {
            HVX_Vector s0_hf = *((const HVX_UVector*)vec_in0_ptr);
            HVX_Vector s1_hf = *((const HVX_UVector*)vec_in1_ptr);

            HVX_VectorPair s0_sf = Q6_Wsf_vcvt_Vhf(s0_hf);
            HVX_VectorPair s1_sf = Q6_Wsf_vcvt_Vhf(s1_hf);

            HVX_Vector s00 = Q6_V_lo_W(s0_sf);
            HVX_Vector s01 = Q6_V_hi_W(s0_sf);
            HVX_Vector s10 = Q6_V_lo_W(s1_sf);
            HVX_Vector s11 = Q6_V_hi_W(s1_sf);

            v0_sum0 = Q6_Vsf_vadd_VsfVsf(v0_sum0, s00);
            v0_sum1 = Q6_Vsf_vadd_VsfVsf(v0_sum1, s01);
            v1_sum0 = Q6_Vsf_vadd_VsfVsf(v1_sum0, s10);
            v1_sum1 = Q6_Vsf_vadd_VsfVsf(v1_sum1, s11);
            v0_sqsum0 = Q6_Vsf_vadd_VsfVsf(v0_sqsum0, Q6_Vsf_vmpy_VsfVsf(s00, s00));
            v0_sqsum1 = Q6_Vsf_vadd_VsfVsf(v0_sqsum1, Q6_Vsf_vmpy_VsfVsf(s01, s01));
            v1_sqsum0 = Q6_Vsf_vadd_VsfVsf(v1_sqsum0, Q6_Vsf_vmpy_VsfVsf(s10, s10));
            v1_sqsum1 = Q6_Vsf_vadd_VsfVsf(v1_sqsum1, Q6_Vsf_vmpy_VsfVsf(s11, s11));
        }
    }

    if (fullUnit > 0) {
        HVX_Vector vsqsum0_v = Q6_Vsf_vadd_VsfVsf(v0_sqsum0, v0_sqsum1);
        HVX_Vector vsqsum1_v = Q6_Vsf_vadd_VsfVsf(v1_sqsum0, v1_sqsum1);
        vsqsum0_v = Q6_Vsf_vadd_VsfVsf(vsqsum0_v, Q6_V_vror_VR(vsqsum0_v, 64));
        vsqsum1_v = Q6_Vsf_vadd_VsfVsf(vsqsum1_v, Q6_V_vror_VR(vsqsum1_v, 64));
        vsqsum0_v = Q6_Vsf_vadd_VsfVsf(vsqsum0_v, Q6_V_vror_VR(vsqsum0_v, 32));
        vsqsum1_v = Q6_Vsf_vadd_VsfVsf(vsqsum1_v, Q6_V_vror_VR(vsqsum1_v, 32));
        vsqsum0_v = Q6_Vsf_vadd_VsfVsf(vsqsum0_v, Q6_V_vror_VR(vsqsum0_v, 16));
        vsqsum1_v = Q6_Vsf_vadd_VsfVsf(vsqsum1_v, Q6_V_vror_VR(vsqsum1_v, 16));
        vsqsum0_v = Q6_Vsf_vadd_VsfVsf(vsqsum0_v, Q6_V_vror_VR(vsqsum0_v, 8));
        vsqsum1_v = Q6_Vsf_vadd_VsfVsf(vsqsum1_v, Q6_V_vror_VR(vsqsum1_v, 8));
        vsqsum0_v = Q6_Vsf_vadd_VsfVsf(vsqsum0_v, Q6_V_vror_VR(vsqsum0_v, 4));
        vsqsum1_v = Q6_Vsf_vadd_VsfVsf(vsqsum1_v, Q6_V_vror_VR(vsqsum1_v, 4));

        union { HVX_Vector v; float f[32]; } usqsum0 = { .v = vsqsum0_v };
        union { HVX_Vector v; float f[32]; } usqsum1 = { .v = vsqsum1_v };
        sqsum0 = usqsum0.f[0];
        sqsum1 = usqsum1.f[0];

        if (!rms_norm) {
            HVX_Vector vsum0_v = Q6_Vsf_vadd_VsfVsf(v0_sum0, v0_sum1);
            HVX_Vector vsum1_v = Q6_Vsf_vadd_VsfVsf(v1_sum0, v1_sum1);
            vsum0_v = Q6_Vsf_vadd_VsfVsf(vsum0_v, Q6_V_vror_VR(vsum0_v, 64));
            vsum1_v = Q6_Vsf_vadd_VsfVsf(vsum1_v, Q6_V_vror_VR(vsum1_v, 64));
            vsum0_v = Q6_Vsf_vadd_VsfVsf(vsum0_v, Q6_V_vror_VR(vsum0_v, 32));
            vsum1_v = Q6_Vsf_vadd_VsfVsf(vsum1_v, Q6_V_vror_VR(vsum1_v, 32));
            vsum0_v = Q6_Vsf_vadd_VsfVsf(vsum0_v, Q6_V_vror_VR(vsum0_v, 16));
            vsum1_v = Q6_Vsf_vadd_VsfVsf(vsum1_v, Q6_V_vror_VR(vsum1_v, 16));
            vsum0_v = Q6_Vsf_vadd_VsfVsf(vsum0_v, Q6_V_vror_VR(vsum0_v, 8));
            vsum1_v = Q6_Vsf_vadd_VsfVsf(vsum1_v, Q6_V_vror_VR(vsum1_v, 8));
            vsum0_v = Q6_Vsf_vadd_VsfVsf(vsum0_v, Q6_V_vror_VR(vsum0_v, 4));
            vsum1_v = Q6_Vsf_vadd_VsfVsf(vsum1_v, Q6_V_vror_VR(vsum1_v, 4));

            union { HVX_Vector v; float f[32]; } usum0 = { .v = vsum0_v };
            union { HVX_Vector v; float f[32]; } usum1 = { .v = vsum1_v };
            sum0 = usum0.f[0];
            sum1 = usum1.f[0];
        }
    }

    for (int i = vec_end; i < head_dim; ++i) {
        float val0 = (float)in0_ptr[i];
        float val1 = (float)in1_ptr[i];
        if (!rms_norm) {
            sum0 += val0;
            sum1 += val1;
        }
        sqsum0 += val0 * val0;
        sqsum1 += val1 * val1;
    }

    float mean0 = 0.0f, mean1 = 0.0f;
    if (!rms_norm) {
        mean0 = sum0 / head_dim;
        mean1 = sum1 / head_dim;
    }
    float variance0 = sqsum0 / head_dim;
    float variance1 = sqsum1 / head_dim;
    if (!rms_norm) {
        variance0 -= mean0 * mean0;
        variance1 -= mean1 * mean1;
    }
    float inv_std0 = 1.0f / __builtin_sqrtf(variance0 + epsilon);
    float inv_std1 = 1.0f / __builtin_sqrtf(variance1 + epsilon);

    union { float f; int32_t i; } u_mean0 = { .f = mean0 };
    union { float f; int32_t i; } u_mean1 = { .f = mean1 };
    union { float f; int32_t i; } u_inv_std0 = { .f = inv_std0 };
    union { float f; int32_t i; } u_inv_std1 = { .f = inv_std1 };
    HVX_Vector vmean0 = Q6_V_vsplat_R(u_mean0.i);
    HVX_Vector vmean1 = Q6_V_vsplat_R(u_mean1.i);
    HVX_Vector vinv_std0 = Q6_V_vsplat_R(u_inv_std0.i);
    HVX_Vector vinv_std1 = Q6_V_vsplat_R(u_inv_std1.i);

    vec_in0_ptr = in0_ptr;
    vec_in1_ptr = in1_ptr;
    __fp16* vec_out0_ptr = out0_ptr;
    __fp16* vec_out1_ptr = out1_ptr;
    const float* vec_gamma_ptr = gamma_ptr;
    for (int i = 0; i < fullUnit; ++i, vec_in0_ptr += 64, vec_in1_ptr += 64,
                                      vec_out0_ptr += 64, vec_out1_ptr += 64, vec_gamma_ptr += 64) {
        HVX_Vector s0_hf = *((const HVX_UVector*)vec_in0_ptr);
        HVX_Vector s1_hf = *((const HVX_UVector*)vec_in1_ptr);
        HVX_VectorPair s0_sf = Q6_Wsf_vcvt_Vhf(s0_hf);
        HVX_VectorPair s1_sf = Q6_Wsf_vcvt_Vhf(s1_hf);

        HVX_Vector s00 = Q6_V_lo_W(s0_sf);
        HVX_Vector s01 = Q6_V_hi_W(s0_sf);
        HVX_Vector s10 = Q6_V_lo_W(s1_sf);
        HVX_Vector s11 = Q6_V_hi_W(s1_sf);

        HVX_Vector out00;
        HVX_Vector out01;
        HVX_Vector out10;
        HVX_Vector out11;
        if (rms_norm) {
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

        HVX_Vector vg0 = *((const HVX_UVector*)vec_gamma_ptr);
        HVX_Vector vg1 = *((const HVX_UVector*)(vec_gamma_ptr + 32));
        HVX_VectorPair g_deal = Q6_W_vdeal_VVR(vg1, vg0, -4);
        HVX_Vector g0 = Q6_V_lo_W(g_deal);
        HVX_Vector g1 = Q6_V_hi_W(g_deal);

        out00 = Q6_Vsf_vmpy_VsfVsf(out00, g0);
        out01 = Q6_Vsf_vmpy_VsfVsf(out01, g1);
        out10 = Q6_Vsf_vmpy_VsfVsf(out10, g0);
        out11 = Q6_Vsf_vmpy_VsfVsf(out11, g1);

        *((HVX_UVector*)vec_out0_ptr) = Q6_Vhf_vcvt_VsfVsf(out00, out01);
        *((HVX_UVector*)vec_out1_ptr) = Q6_Vhf_vcvt_VsfVsf(out10, out11);
    }

    for (int i = vec_end; i < head_dim; ++i) {
        float norm_val0 = ((float)in0_ptr[i] - mean0) * inv_std0;
        float norm_val1 = ((float)in1_ptr[i] - mean1) * inv_std1;
        float g = gamma_ptr[i];
        out0_ptr[i] = (__fp16)(norm_val0 * g);
        out1_ptr[i] = (__fp16)(norm_val1 * g);
    }
}

static inline void compute_layernorm_head_fp16(__fp16* out_base, const __fp16* in_base, const float* gamma,
                                               int headNumber, int head_dim, float epsilon, int rms_norm) {
    int h = 0;
    for (; h + 2 <= headNumber; h += 2) {
        compute_layernorm_two_heads_fp16(out_base + (size_t)h * head_dim,
                                         out_base + (size_t)(h + 1) * head_dim,
                                         in_base + (size_t)h * head_dim,
                                         in_base + (size_t)(h + 1) * head_dim,
                                         gamma, head_dim, epsilon, rms_norm);
    }
    for (; h < headNumber; ++h) {
        compute_layernorm_one_head_fp16(out_base + (size_t)h * head_dim,
                                        in_base + (size_t)h * head_dim,
                                        gamma, head_dim, epsilon, rms_norm);
    }
}

typedef struct {
  const __fp16       *q_in;
  __fp16             *q_out;
  const __fp16       *k_in;
  __fp16             *k_out;
  const __fp16       *cos_even;
  const __fp16       *cos_odd;
  const __fp16       *sin_even;
  const __fp16       *sin_odd;
  const float        *q_gamma;
  const float        *k_gamma;
  int32_t             batch_seq;
  int32_t             num_head;
  int32_t             kv_num_head;
  int32_t             rope_dim;
  float               q_epsilon;
  float               k_epsilon;
  uint8_t            *vtcm_base;
  size_t              slot_bytes;
  size_t              worker_bytes;
  int32_t             blockT;
  int32_t             t_begin;
  int32_t             t_end;
  int32_t             slot_id;
  worker_synctoken_t *sync;
} RopeFuseLn128DmaTask;

static inline int rope_fln128_append_in(dma_desc_1d_t *descs, int nd, const RopeFuseLn128DmaTask *t, __fp16 *vq,
                                        __fp16 *vk, int32_t tok0, int32_t blk_T) {
  const size_t bytes     = (size_t) blk_T * 128;
  const size_t ddr_pack  = (size_t) t->batch_seq * 64;
  const size_t vtcm_pack = (size_t) t->blockT * 64;
  const int    q_packs   = t->num_head * 2;
  const int    k_packs   = t->kv_num_head * 2;
  for (int p = 0; p < q_packs; ++p) {
    rope_prep_1d(&descs[nd], t->q_in + (size_t) p * ddr_pack + (size_t) tok0 * 64, vq + (size_t) p * vtcm_pack, bytes,
                 0, 1, NULL);
    if (nd > 0) {
      descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
    }
    ++nd;
  }
  for (int p = 0; p < k_packs; ++p) {
    rope_prep_1d(&descs[nd], t->k_in + (size_t) p * ddr_pack + (size_t) tok0 * 64, vk + (size_t) p * vtcm_pack, bytes,
                 0, 1, NULL);
    if (nd > 0) {
      descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
    }
    ++nd;
  }
  return nd;
}

static inline int rope_fln128_append_out(dma_desc_1d_t *descs, int nd, const RopeFuseLn128DmaTask *t, const __fp16 *vq,
                                         const __fp16 *vk, int32_t tok0, int32_t blk_T) {
  rope_prep_1d(&descs[nd], vq, t->q_out + (size_t) tok0 * t->num_head * 128, (size_t) blk_T * t->num_head * 256, 0, 0,
               NULL);
  if (nd > 0) {
    descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
  }
  ++nd;
  rope_prep_1d(&descs[nd], vk, t->k_out + (size_t) tok0 * t->kv_num_head * 128, (size_t) blk_T * t->kv_num_head * 256,
               0, 0, NULL);
  descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
  ++nd;
  return nd;
}

static void rope_fln128_dma_worker(void *data, int worker_index) {
  (void) worker_index;
  const RopeFuseLn128DmaTask *t = (const RopeFuseLn128DmaTask *) data;
  if (t->t_begin < t->t_end) {
    // Load and pre-deal Q and K gammas once per worker (instead of per token).
    const HVX_VectorPair qg0_d =
      Q6_W_vdeal_VVR(*((const HVX_UVector *) (t->q_gamma + 32)), *((const HVX_UVector *) t->q_gamma), -4);
    const HVX_VectorPair qg1_d =
      Q6_W_vdeal_VVR(*((const HVX_UVector *) (t->q_gamma + 96)), *((const HVX_UVector *) (t->q_gamma + 64)), -4);
    const HVX_Vector qg00 = Q6_V_lo_W(qg0_d), qg01 = Q6_V_hi_W(qg0_d);
    const HVX_Vector qg10 = Q6_V_lo_W(qg1_d), qg11 = Q6_V_hi_W(qg1_d);

    const HVX_VectorPair kg0_d =
      Q6_W_vdeal_VVR(*((const HVX_UVector *) (t->k_gamma + 32)), *((const HVX_UVector *) t->k_gamma), -4);
    const HVX_VectorPair kg1_d =
      Q6_W_vdeal_VVR(*((const HVX_UVector *) (t->k_gamma + 96)), *((const HVX_UVector *) (t->k_gamma + 64)), -4);
    const HVX_Vector kg00 = Q6_V_lo_W(kg0_d), kg01 = Q6_V_hi_W(kg0_d);
    const HVX_Vector kg10 = Q6_V_lo_W(kg1_d), kg11 = Q6_V_hi_W(kg1_d);

    const int32_t T        = t->blockT;
    const int32_t total    = t->t_end - t->t_begin;
    const int32_t n_blocks = (total + T - 1) / T;
    const size_t  q_bytes  = (size_t) t->num_head * 2 * (size_t) T * 128;
    const size_t  k_bytes  = (size_t) t->kv_num_head * 2 * (size_t) T * 128;
    uint8_t      *wbase    = t->vtcm_base + (size_t) t->slot_id * t->worker_bytes;
    __fp16       *qi[3], *ki[3], *qo[3], *ko[3];
    for (int sl = 0; sl < 3; ++sl) {
      uint8_t *sb = wbase + (size_t) sl * t->slot_bytes;
      qi[sl]      = (__fp16 *) sb;
      ki[sl]      = (__fp16 *) (sb + q_bytes);
      qo[sl]      = (__fp16 *) (sb + q_bytes + k_bytes);
      ko[sl]      = (__fp16 *) (sb + 2 * q_bytes + k_bytes);
    }
    dma_desc_1d_t *descs = g_rope_dma_descs[t->slot_id];

    const int32_t b0_T = total < T ? total : T;
    const int     nd0  = rope_fln128_append_in(descs, 0, t, qi[0], ki[0], t->t_begin, b0_T);
    rope_dmstart_chain(descs, nd0);
    dma_wait_for_idle();

    const size_t vtcm_pack = (size_t) T * 64;
    for (int32_t blk = 0; blk < n_blocks; ++blk) {
      const int     cur   = blk % 3;
      const int     nxt   = (blk + 1) % 3;
      const int     prv   = (blk + 2) % 3;
      const int32_t tok0  = t->t_begin + blk * T;
      const int32_t rem   = t->t_end - tok0;
      const int32_t blk_T = rem < T ? rem : T;

      int nd = 0;
      if (blk > 0) {
        nd = rope_fln128_append_out(descs, nd, t, qo[prv], ko[prv], t->t_begin + (blk - 1) * T, T);
      }
      if (blk + 1 < n_blocks) {
        const int32_t n_tok0 = t->t_begin + (blk + 1) * T;
        const int32_t n_rem  = t->t_end - n_tok0;
        const int32_t n_T    = n_rem < T ? n_rem : T;
        nd                   = rope_fln128_append_in(descs, nd, t, qi[nxt], ki[nxt], n_tok0, n_T);
      }
      if (nd > 0) {
        rope_dmstart_chain(descs, nd);
      }

      for (int32_t ti = 0; ti < blk_T; ++ti) {
        const size_t     toff = (size_t) (tok0 + ti) * (size_t) t->rope_dim;
        const HVX_Vector vc0  = vmemu((const HVX_Vector *) (t->cos_even + toff));
        const HVX_Vector vc1  = vmemu((const HVX_Vector *) (t->cos_odd + toff));
        const HVX_Vector vse  = vmemu((const HVX_Vector *) (t->sin_even + toff));
        const HVX_Vector vso  = vmemu((const HVX_Vector *) (t->sin_odd + toff));

        __fp16 *qd = qo[cur] + (size_t) ti * t->num_head * 128;
        int     h  = 0;
        for (; h + 2 <= t->num_head; h += 2) {
          HVX_Vector x00 = vmem((const HVX_Vector *) (qi[cur] + (size_t) (2 * h) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x01 = vmem((const HVX_Vector *) (qi[cur] + (size_t) (2 * h + 1) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x10 = vmem((const HVX_Vector *) (qi[cur] + (size_t) (2 * h + 2) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x11 = vmem((const HVX_Vector *) (qi[cur] + (size_t) (2 * h + 3) * vtcm_pack + (size_t) ti * 64));
          compute_rmsnorm_rope_two_heads128_vecs(qd + (size_t) h * 128, qd + (size_t) (h + 1) * 128, x00, x01, x10, x11,
                                                 qg00, qg01, qg10, qg11, vc0, vc1, vse, vso, t->q_epsilon);
        }
        if (h < t->num_head) {
          HVX_Vector x0 = vmem((const HVX_Vector *) (qi[cur] + (size_t) (2 * h) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x1 = vmem((const HVX_Vector *) (qi[cur] + (size_t) (2 * h + 1) * vtcm_pack + (size_t) ti * 64));
          compute_rmsnorm_rope_one_head128_vecs(qd + (size_t) h * 128, x0, x1, qg00, qg01, qg10, qg11, vc0, vc1, vse,
                                                vso, t->q_epsilon);
        }

        __fp16 *kd = ko[cur] + (size_t) ti * t->kv_num_head * 128;
        int     kh = 0;
        for (; kh + 2 <= t->kv_num_head; kh += 2) {
          HVX_Vector x00 = vmem((const HVX_Vector *) (ki[cur] + (size_t) (2 * kh) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x01 = vmem((const HVX_Vector *) (ki[cur] + (size_t) (2 * kh + 1) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x10 = vmem((const HVX_Vector *) (ki[cur] + (size_t) (2 * kh + 2) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x11 = vmem((const HVX_Vector *) (ki[cur] + (size_t) (2 * kh + 3) * vtcm_pack + (size_t) ti * 64));
          compute_rmsnorm_rope_two_heads128_vecs(kd + (size_t) kh * 128, kd + (size_t) (kh + 1) * 128, x00, x01, x10,
                                                 x11, kg00, kg01, kg10, kg11, vc0, vc1, vse, vso, t->k_epsilon);
        }
        if (kh < t->kv_num_head) {
          HVX_Vector x0 = vmem((const HVX_Vector *) (ki[cur] + (size_t) (2 * kh) * vtcm_pack + (size_t) ti * 64));
          HVX_Vector x1 = vmem((const HVX_Vector *) (ki[cur] + (size_t) (2 * kh + 1) * vtcm_pack + (size_t) ti * 64));
          compute_rmsnorm_rope_one_head128_vecs(kd + (size_t) kh * 128, x0, x1, kg00, kg01, kg10, kg11, vc0, vc1, vse,
                                                vso, t->k_epsilon);
        }
      }

      if (nd > 0) {
        dma_wait_for_idle();
      }
      if (blk + 1 >= n_blocks) {
        const int nd_last = rope_fln128_append_out(descs, 0, t, qo[cur], ko[cur], tok0, blk_T);
        rope_dmstart_chain(descs, nd_last);
        dma_wait_for_idle();
      }
    }
  }
  if (t->sync != NULL) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

AEEResult htp_ops_rope_fuse_layernorm(uint8_t* q_out_ptr, uint8_t* q_in_ptr,
                                      uint8_t* k_out_ptr, uint8_t* k_in_ptr,
                                      uint8_t* cos_even_ptr, uint8_t* cos_odd_ptr,
                                      uint8_t* sin_even_ptr, uint8_t* sin_odd_ptr,
                                      uint8_t* q_gamma_ptr,
                                      uint8_t* k_gamma_ptr,
                                      int32_t batch_seq, int32_t num_head, int32_t kv_num_head,
                                      int32_t head_dim, int32_t rope_dim,
                                      float q_epsilon, float k_epsilon,
                                      int32_t q_rms_norm, int32_t k_rms_norm,
                                      int32_t input_c4) {

    if (head_dim % 2 != 0) return AEE_EBADPARM;
    if (head_dim <= 0 || batch_seq <= 0 || num_head <= 0 || kv_num_head <= 0) {
        return AEE_EBADPARM;
    }
    if (q_out_ptr == NULL || q_in_ptr == NULL || k_out_ptr == NULL || k_in_ptr == NULL) {
        return AEE_EBADPARM;
    }
    if (cos_even_ptr == NULL || sin_even_ptr == NULL) {
        return AEE_EBADPARM;
    }

    int half_head_dim = head_dim / 2;
    int rope_half_head_dim = rope_dim / 2;
    if (rope_half_head_dim > half_head_dim) rope_half_head_dim = half_head_dim;

    const __fp16* q_in = (const __fp16*)q_in_ptr;
    __fp16* q_norm_buf = (__fp16*)q_out_ptr;
    const __fp16* k_in = (const __fp16*)k_in_ptr;
    __fp16* k_norm_buf = (__fp16*)k_out_ptr;
    const __fp16* cos_even = (const __fp16*)cos_even_ptr;
    const __fp16* cos_odd = (const __fp16*)cos_odd_ptr;
    const __fp16* sin_even = (const __fp16*)sin_even_ptr;
    const __fp16* sin_odd = (const __fp16*)sin_odd_ptr;
    const float* q_gamma = (const float*)q_gamma_ptr;
    const float* k_gamma = (const float*)k_gamma_ptr;

    // Decode fast path (batch_seq == 1, head_dim == 128, RMSNorm): zero VTCM staging (for seq==1
    // NC4HW4 pack-64 is already contiguous) and zero worker_pool wakeup overhead.
    if (batch_seq == 1 && q_gamma != NULL && k_gamma != NULL && head_dim == 128 && half_head_dim == 64 &&
        rope_half_head_dim == 64 && q_rms_norm && k_rms_norm) {
      l2fetch(q_in, VLEN, VLEN, (num_head * 128 * (int) sizeof(__fp16)) / VLEN, 0);
      l2fetch(k_in, VLEN, VLEN, (kv_num_head * 128 * (int) sizeof(__fp16)) / VLEN, 0);
      compute_rmsnorm_rope_head128_fp16(q_norm_buf, q_in, q_gamma, num_head, cos_even, cos_odd, sin_even, sin_odd,
                                        q_epsilon);
      compute_rmsnorm_rope_head128_fp16(k_norm_buf, k_in, k_gamma, kv_num_head, cos_even, cos_odd, sin_even, sin_odd,
                                        k_epsilon);
      return AEE_SUCCESS;
    }

    uint8_t* vtcm_ptr = (uint8_t*)vtcm_manager_get_vtcm_base();
    if (vtcm_ptr == NULL) {
        return AEE_ENOMEMORY;
    }

    float* q_gamma_vtcm = NULL;
    float* k_gamma_vtcm = NULL;

    if (q_gamma) {
        q_gamma_vtcm = (float*)vtcm_seq_alloc(&vtcm_ptr, head_dim * sizeof(float));
        memcpy(q_gamma_vtcm, q_gamma, head_dim * sizeof(float));
    }

    if (k_gamma) {
        k_gamma_vtcm = (float*)vtcm_seq_alloc(&vtcm_ptr, head_dim * sizeof(float));
        memcpy(k_gamma_vtcm, k_gamma, head_dim * sizeof(float));
    }

    const int n_tasks = htp_ops_rope_pick_batch_task_count(batch_seq);

    // Prefill VTCM 3-slot DMA fast path for head_dim==128 RMSNorm + NC4HW4 input:
    // eliminates per-token 64 KB / 256 KB pack-stride loads, unpack_c4 copy, and redundant trig/gamma loads.
    if (input_c4 && batch_seq >= 32 && q_gamma_vtcm != NULL && k_gamma_vtcm != NULL && head_dim == 128 &&
        half_head_dim == 64 && rope_half_head_dim == 64 && q_rms_norm && k_rms_norm && q_norm_buf != q_in &&
        k_norm_buf != k_in && (num_head * 2 + kv_num_head * 2 + 2) <= ROPE_DMA_MAX_DESCS) {
      const int    dma_tasks     = n_tasks > ROPE_DMA_MAX_WORKERS ? ROPE_DMA_MAX_WORKERS : n_tasks;
      const size_t vtcm_total    = (size_t) vtcm_manager_get_vtcm_size();
      const size_t vtcm_used     = (size_t) (vtcm_ptr - (uint8_t *) vtcm_manager_get_vtcm_base());
      const size_t vtcm_avail    = vtcm_total > vtcm_used + 4096 ? vtcm_total - vtcm_used - 4096 : 0;
      const int    worker_tokens = batch_seq / dma_tasks;
      const int    cands[3]      = { worker_tokens >= 128 ? 32 : 16, 16, 8 };
      int32_t      blockT        = 0;
      size_t       slot_bytes    = 0;
      size_t       worker_bytes  = 0;
      for (int ci = 0; ci < 3; ++ci) {
        const int    candT = cands[ci];
        const size_t sb    = (size_t) 2 * (size_t) (num_head * 2 + kv_num_head * 2) * (size_t) candT * 128;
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
          RopeFuseLn128DmaTask tasks[16];
          worker_pool_job_t    jobs[16];
          worker_synctoken_t   sync;
          const int            n_remote = dma_tasks - 1;
          for (int w = 0; w < dma_tasks; ++w) {
            tasks[w].q_in         = q_in;
            tasks[w].q_out        = q_norm_buf;
            tasks[w].k_in         = k_in;
            tasks[w].k_out        = k_norm_buf;
            tasks[w].cos_even     = cos_even;
            tasks[w].cos_odd      = cos_odd;
            tasks[w].sin_even     = sin_even;
            tasks[w].sin_odd      = sin_odd;
            tasks[w].q_gamma      = q_gamma_vtcm;
            tasks[w].k_gamma      = k_gamma_vtcm;
            tasks[w].batch_seq    = batch_seq;
            tasks[w].num_head     = num_head;
            tasks[w].kv_num_head  = kv_num_head;
            tasks[w].rope_dim     = rope_dim;
            tasks[w].q_epsilon    = q_epsilon;
            tasks[w].k_epsilon    = k_epsilon;
            tasks[w].vtcm_base    = dma_vtcm;
            tasks[w].slot_bytes   = slot_bytes;
            tasks[w].worker_bytes = worker_bytes;
            tasks[w].blockT       = blockT;
            tasks[w].t_begin      = (int32_t) ((int64_t) batch_seq * w / dma_tasks);
            tasks[w].t_end        = (int32_t) ((int64_t) batch_seq * (w + 1) / dma_tasks);
            tasks[w].slot_id      = w;
            tasks[w].sync         = (w < n_remote) ? &sync : NULL;
          }
          if (n_remote > 0) {
            for (int w = 0; w < n_remote; ++w) {
              jobs[w].fptr = rope_fln128_dma_worker;
              jobs[w].dptr = &tasks[w];
            }
            worker_pool_synctoken_init(&sync, (unsigned int) n_remote);
            const int submitted = (n_remote == 1) ?
                                    (worker_pool_submit(NULL, jobs[0]) == 0) :
                                    (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
            rope_fln128_dma_worker(&tasks[n_remote], n_remote);
            if (submitted) {
              worker_pool_synctoken_wait(&sync);
            } else {
              for (int w = 0; w < n_remote; ++w) {
                rope_fln128_dma_worker(&tasks[w], w);
              }
              worker_pool_synctoken_wait(&sync);
            }
          } else {
            rope_fln128_dma_worker(&tasks[0], 0);
          }
          return AEE_SUCCESS;
        }
      }
    }

    const int    max_w        = g_max_num_workers > 0 ? (int) g_max_num_workers : n_tasks;
    const int    worker_slots = n_tasks <= 1 ? 1 : (max_w + 1);
    const size_t worker_vtcm_bytes =
        htp_ops_rope_align_vtcm_bytes((size_t)num_head * head_dim * sizeof(__fp16)) +
        htp_ops_rope_align_vtcm_bytes((size_t)kv_num_head * head_dim * sizeof(__fp16)) +
        htp_ops_rope_align_vtcm_bytes((size_t)2 * head_dim * sizeof(__fp16));
    uint8_t* workspace_base = vtcm_seq_alloc(&vtcm_ptr, (size_t)worker_slots * worker_vtcm_bytes);

    if (n_tasks <= 1) {
        uint8_t* worker_vtcm_ptr = workspace_base;
        __fp16* q_mid = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)num_head * head_dim * sizeof(__fp16));
        __fp16* k_mid = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)kv_num_head * head_dim * sizeof(__fp16));
        __fp16* trig_mid = (__fp16*)vtcm_seq_alloc(&worker_vtcm_ptr, (size_t)2 * head_dim * sizeof(__fp16));
        for (int i = 0; i < batch_seq; ++i) {
            htp_ops_rope_fuse_layernorm_process_one_seq(i,
                                                        q_in, q_norm_buf,
                                                        k_in, k_norm_buf,
                                                        cos_even, cos_odd,
                                                        sin_even, sin_odd,
                                                        q_gamma_vtcm, k_gamma_vtcm,
                                                        num_head, kv_num_head, head_dim,
                                                        half_head_dim, rope_half_head_dim, rope_dim,
                                                        q_epsilon, k_epsilon,
                                                        q_rms_norm, k_rms_norm,
                                                        q_mid, k_mid, trig_mid,
                                                        input_c4, batch_seq);
        }
    } else {
        HtpOpsRopeFuseLayernormBatchTaskState state = {};
        state.task_id = 0;
        state.n_tasks = n_tasks;
        state.batch_seq = batch_seq;
        state.num_head = num_head;
        state.kv_num_head = kv_num_head;
        state.head_dim = head_dim;
        state.half_head_dim = half_head_dim;
        state.rope_half_head_dim = rope_half_head_dim;
        state.rope_dim = rope_dim;
        state.q_epsilon = q_epsilon;
        state.k_epsilon = k_epsilon;
        state.q_rms_norm = q_rms_norm;
        state.k_rms_norm = k_rms_norm;
        state.worker_vtcm_bytes = worker_vtcm_bytes;
        state.workspace_base = workspace_base;
        state.q_in = q_in;
        state.q_out = q_norm_buf;
        state.k_in = k_in;
        state.k_out = k_norm_buf;
        state.cos_even = cos_even;
        state.cos_odd = cos_odd;
        state.sin_even = sin_even;
        state.sin_odd = sin_odd;
        state.q_gamma = q_gamma_vtcm;
        state.k_gamma = k_gamma_vtcm;
        state.input_c4 = input_c4;

        const int         n_remote = (n_tasks - 1) > 16 ? 16 : (n_tasks - 1);
        worker_pool_job_t jobs[16];
        for (int i = 0; i < n_remote; ++i) {
          jobs[i].fptr = htp_ops_rope_fuse_layernorm_batch_worker;
          jobs[i].dptr = &state;
        }
        worker_pool_synctoken_init(&(state.sync_ctx), n_remote);
        const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                                (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
        // Execute inline on Thread 0 using its dedicated VTCM slot (max_w) so it never collides
        // with worker_index in [0, max_w - 1].
        {
          uint8_t *w_ptr    = workspace_base + (size_t) max_w * worker_vtcm_bytes;
          __fp16  *q_mid    = (__fp16 *) vtcm_seq_alloc(&w_ptr, (size_t) num_head * head_dim * sizeof(__fp16));
          __fp16  *k_mid    = (__fp16 *) vtcm_seq_alloc(&w_ptr, (size_t) kv_num_head * head_dim * sizeof(__fp16));
          __fp16  *trig_mid = (__fp16 *) vtcm_seq_alloc(&w_ptr, (size_t) 2 * head_dim * sizeof(__fp16));
          while (1) {
            unsigned int task_id = worker_pool_atomic_inc_return(&(state.task_id)) - 1;
            if ((int) task_id >= batch_seq) {
              break;
            }
            htp_ops_rope_fuse_layernorm_process_one_seq(
              (int) task_id, q_in, q_norm_buf, k_in, k_norm_buf, cos_even, cos_odd, sin_even, sin_odd, q_gamma_vtcm,
              k_gamma_vtcm, num_head, kv_num_head, head_dim, half_head_dim, rope_half_head_dim, rope_dim, q_epsilon,
              k_epsilon, q_rms_norm, k_rms_norm, q_mid, k_mid, trig_mid, input_c4, batch_seq);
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

    return AEE_SUCCESS;
}

}  // extern "C"
