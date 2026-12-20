#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <stdint.h>
#include <string.h>

#include "dsp/hmx_mgr.h"
#include "dsp/hmx_queue.h"
#include "dsp/hmx_utils.h"
#include "dsp/hvx_utils.h"
#include "dsp/dma_utils.h"
#include "dsp/ops.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"
#include "im2col_convolution_fp16_internal.h"
#include "transpose_hvx.h"

// Phase profiler, off by default: accumulates into profile[140..145] (fill/weight-DMA/HMX/store/
// wall/setup) and per-worker fill busy time into [150..179].
#ifndef HTP_IM2COL_PHASE_PROFILE
#  define HTP_IM2COL_PHASE_PROFILE 0
#endif
#if HTP_IM2COL_PHASE_PROFILE
#  include "HAP_perf.h"
unsigned long long g_im2col_phase_us[8];
unsigned long long g_im2col_fill_worker_us[30];
#  define IC_T0()              HAP_perf_get_time_us()
#  define IC_ADD(index, start) (g_im2col_phase_us[(index)] += HAP_perf_get_time_us() - (start))
#  define IC_WORKER_T0()       unsigned long long _wt = HAP_perf_get_time_us()
#  define IC_WORKER_END(idx)   __atomic_fetch_add(&g_im2col_fill_worker_us[(idx) % 30], HAP_perf_get_time_us() - _wt, __ATOMIC_RELAXED)
#else
unsigned long long g_im2col_phase_us[8];
unsigned long long g_im2col_fill_worker_us[30];
#  define IC_T0()              0ULL
// (void)-reference the start value so the timing locals do not trip -Wunused-variable.
#  define IC_ADD(index, start) ((void)(start))
#  define IC_WORKER_T0()
#  define IC_WORKER_END(idx)   do {} while (0)
#endif


// Resolve where pixel 0 of an M-tile lands in dst and how far apart consecutive pixels are.
// Normal convs store contiguously; stride-2 deconv parity phases (outPixStep == 2) scatter class
// pixel (yc, xc) to real (2yc + dy, 2xc + dx), so the pixel step doubles inside a 128B row.
// Tiles never straddle a class row: the host gates outClassOw % 32 == 0.
static inline void im2col_store_tile_addr(const HmxIm2ColConvParam* params, int M, int ox, int pack_idx,
                                          size_t* c_offset, int* pixStep) {
    if (params->outPixStep == 2) {
        const int m0 = ox * 32;
        const int ob = m0 / params->outClassPlane;
        const int inPlane = m0 - ob * params->outClassPlane;
        const int yc = inPlane / params->outClassOw;
        const int xc0 = inPlane - yc * params->outClassOw;
        const int batch = params->batch > 0 ? params->batch : 1;
        const int realPlane = params->outMReal / batch;
        const size_t pix0 = (size_t)pack_idx * params->outMReal + (size_t)ob * realPlane +
                            (size_t)(2 * yc + params->outPhaseDy) * params->outRealOw +
                            2 * xc0 + params->outPhaseDx;
        *c_offset = pix0 * 128;
        *pixStep = 256;
    } else {
        *c_offset = (size_t)(pack_idx * M + ox * 32) * 128;
        *pixStep = 128;
    }
}

template <int PIXSTEP>
static inline int store_output_tile_fp16_step(uint8_t* dst_ptr, const __fp16* vtcm_output, const __fp16* bias,
                                              int valid_xi, int pack_inner, int relu, int relu6) {
    int xi_limit = valid_xi & ~1;
    HVX_Vector* src_ptr = (HVX_Vector*)vtcm_output;
    HVX_Vector vBias = Q6_V_vzero();
    if (bias) {
        vBias = *((HVX_Vector*)bias);
    }
    const __fp16 relu6Value = (__fp16)6.0f;
    HVX_Vector vZero = Q6_V_vzero();
    HVX_Vector vRelu6 = Q6_Vh_vsplat_R(*(uint16_t*)&relu6Value);

    HVX_VectorPred q = pack_inner == 0 ? Q6_Q_vsetq_R(64) : Q6_Q_not_Q(Q6_Q_vsetq_R(64));
    int xi = 0;
    if (pack_inner == 0) {
        for (; xi < xi_limit; xi += 2) {
            HVX_Vector vLoad = Q6_Vh_vdeal_Vh(*src_ptr++);
            HVX_Vector vLoadRot = Q6_V_valign_VVR(vLoad, vLoad, 64);
            if (bias) {
                vLoad = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vLoad, vBias));
                vLoadRot = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vLoadRot, vBias));
            }
            if (relu || relu6) {
                vLoad = Q6_Vhf_vmax_VhfVhf(vLoad, vZero);
                vLoadRot = Q6_Vhf_vmax_VhfVhf(vLoadRot, vZero);
                if (relu6) {
                    HVX_VectorPred qLoadGtRelu6 = Q6_Q_vcmp_gt_VhfVhf(vLoad, vRelu6);
                    HVX_VectorPred qLoadRotGtRelu6 = Q6_Q_vcmp_gt_VhfVhf(vLoadRot, vRelu6);
                    vLoad = Q6_V_vmux_QVV(qLoadGtRelu6, vRelu6, vLoad);
                    vLoadRot = Q6_V_vmux_QVV(qLoadRotGtRelu6, vRelu6, vLoadRot);
                }
            }
            Q6_vmem_QRIV(q, (HVX_Vector*)dst_ptr, vLoad);
            Q6_vmem_QRIV(q, (HVX_Vector*)(dst_ptr + PIXSTEP), vLoadRot);
            dst_ptr += 2 * PIXSTEP;
        }
        if (xi < valid_xi) {
            HVX_Vector vLoad = Q6_Vh_vdeal_Vh(*src_ptr++);
            if (bias) {
                vLoad = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vLoad, vBias));
            }
            if (relu || relu6) {
                vLoad = Q6_Vhf_vmax_VhfVhf(vLoad, vZero);
                if (relu6) {
                    HVX_VectorPred qLoadGtRelu6 = Q6_Q_vcmp_gt_VhfVhf(vLoad, vRelu6);
                    vLoad = Q6_V_vmux_QVV(qLoadGtRelu6, vRelu6, vLoad);
                }
            }
            Q6_vmem_QRIV(q, (HVX_Vector*)dst_ptr, vLoad);
        }
        return AEE_SUCCESS;
    }
    for (; xi < xi_limit; xi += 2) {
        HVX_Vector vLoad = Q6_Vh_vdeal_Vh(*src_ptr++);
        HVX_Vector vLoadRot = Q6_V_valign_VVR(vLoad, vLoad, 64);
        if (bias) {
            vLoad = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vLoad, vBias));
            vLoadRot = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vLoadRot, vBias));
        }
        if (relu || relu6) {
            vLoad = Q6_Vhf_vmax_VhfVhf(vLoad, vZero);
            vLoadRot = Q6_Vhf_vmax_VhfVhf(vLoadRot, vZero);
            if (relu6) {
                HVX_VectorPred qLoadGtRelu6 = Q6_Q_vcmp_gt_VhfVhf(vLoad, vRelu6);
                HVX_VectorPred qLoadRotGtRelu6 = Q6_Q_vcmp_gt_VhfVhf(vLoadRot, vRelu6);
                vLoad = Q6_V_vmux_QVV(qLoadGtRelu6, vRelu6, vLoad);
                vLoadRot = Q6_V_vmux_QVV(qLoadRotGtRelu6, vRelu6, vLoadRot);
            }
        }

        HVX_Vector vFirst = pack_inner == 0 ? vLoad : vLoadRot;
        HVX_Vector vSecond = pack_inner == 0 ? vLoadRot : vLoad;
        HVX_Vector vOld0 = pack_inner == 0 ? vZero : vmem(dst_ptr);
        HVX_Vector vOld1 = pack_inner == 0 ? vZero : vmem(dst_ptr + PIXSTEP);
        vmem(dst_ptr) = Q6_V_vmux_QVV(q, vFirst, vOld0);
        vmem(dst_ptr + PIXSTEP) = Q6_V_vmux_QVV(q, vSecond, vOld1);
        dst_ptr += 2 * PIXSTEP;
    }
    if (xi < valid_xi) {
        HVX_Vector vLoad = Q6_Vh_vdeal_Vh(*src_ptr++);
        if (bias) {
            vLoad = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vLoad, vBias));
        }
        if (relu || relu6) {
            vLoad = Q6_Vhf_vmax_VhfVhf(vLoad, vZero);
            if (relu6) {
                HVX_VectorPred qLoadGtRelu6 = Q6_Q_vcmp_gt_VhfVhf(vLoad, vRelu6);
                vLoad = Q6_V_vmux_QVV(qLoadGtRelu6, vRelu6, vLoad);
            }
        }
        if (pack_inner != 0) {
            HVX_Vector vLoadRot = Q6_V_valign_VVR(vLoad, vLoad, 64);
            vLoad = vLoadRot;
        }
        HVX_Vector vOld = pack_inner == 0 ? vZero : vmem(dst_ptr);
        vmem(dst_ptr) = Q6_V_vmux_QVV(q, vLoad, vOld);
    }
    return AEE_SUCCESS;
}

static inline int store_output_tile_fp16(uint8_t* dst, const __fp16* vtcm_output, const __fp16* bias,
                                         int M, int ox, int oy, int pack, int relu, int relu6,
                                         int outputBytes, const HmxIm2ColConvParam* params) {
    const int pack_idx = (oy * 32) / pack;
    const int pack_inner = (oy * 32) % pack;
    int valid_xi = M - ox * 32;
    if (valid_xi > 32) valid_xi = 32;
    if (valid_xi < 0) valid_xi = 0;
    size_t c_offset;
    int pixStep;
    im2col_store_tile_addr(params, M, ox, pack_idx, &c_offset, &pixStep);
    if (outputBytes > 0 && valid_xi > 0 &&
        c_offset + (size_t)(valid_xi - 1) * pixStep + 128 > (size_t)outputBytes) {
        return AEE_EBADPARM;
    }
    if (pixStep == 256) {
        return store_output_tile_fp16_step<256>(dst + c_offset, vtcm_output, bias, valid_xi, pack_inner, relu, relu6);
    }
    return store_output_tile_fp16_step<128>(dst + c_offset, vtcm_output, bias, valid_xi, pack_inner, relu, relu6);
}

static inline void apply_output_post_fp16(HVX_Vector* v, HVX_Vector* v_rot, HVX_Vector vBias,
                                          int hasBias, int relu, int relu6,
                                          HVX_Vector vZero, HVX_Vector vRelu6) {
    if (hasBias) {
        *v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(*v, vBias));
        *v_rot = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(*v_rot, vBias));
    }
    if (relu || relu6) {
        *v = Q6_Vhf_vmax_VhfVhf(*v, vZero);
        *v_rot = Q6_Vhf_vmax_VhfVhf(*v_rot, vZero);
        if (relu6) {
            HVX_VectorPred qGtRelu6 = Q6_Q_vcmp_gt_VhfVhf(*v, vRelu6);
            HVX_VectorPred qRotGtRelu6 = Q6_Q_vcmp_gt_VhfVhf(*v_rot, vRelu6);
            *v = Q6_V_vmux_QVV(qGtRelu6, vRelu6, *v);
            *v_rot = Q6_V_vmux_QVV(qRotGtRelu6, vRelu6, *v_rot);
        }
    }
}

template <int PIXSTEP>
static inline int store_output_tile_pair_fp16_step(uint8_t* dst_ptr, const __fp16* vtcm_output0,
                                                   const __fp16* vtcm_output1, const __fp16* bias0,
                                                   const __fp16* bias1, int valid_xi, int relu, int relu6) {
    int xi_limit = valid_xi & ~1;
    HVX_Vector* src0_ptr = (HVX_Vector*)vtcm_output0;
    HVX_Vector* src1_ptr = (HVX_Vector*)vtcm_output1;
    HVX_Vector vBias0 = bias0 ? *((HVX_Vector*)bias0) : Q6_V_vzero();
    HVX_Vector vBias1 = bias1 ? *((HVX_Vector*)bias1) : Q6_V_vzero();
    const int hasBias0 = bias0 != nullptr;
    const int hasBias1 = bias1 != nullptr;
    const __fp16 relu6Value = (__fp16)6.0f;
    HVX_Vector vZero = Q6_V_vzero();
    HVX_Vector vRelu6 = Q6_Vh_vsplat_R(*(uint16_t*)&relu6Value);
    HVX_VectorPred q_low = Q6_Q_vsetq_R(64);

    int xi = 0;
    for (; xi < xi_limit; xi += 2) {
        HVX_Vector v0 = Q6_Vh_vdeal_Vh(*src0_ptr++);
        HVX_Vector v0_rot = Q6_V_valign_VVR(v0, v0, 64);
        HVX_Vector v1 = Q6_Vh_vdeal_Vh(*src1_ptr++);
        HVX_Vector v1_rot = Q6_V_valign_VVR(v1, v1, 64);
        apply_output_post_fp16(&v0, &v0_rot, vBias0, hasBias0, relu, relu6, vZero, vRelu6);
        apply_output_post_fp16(&v1, &v1_rot, vBias1, hasBias1, relu, relu6, vZero, vRelu6);
        vmem(dst_ptr) = Q6_V_vmux_QVV(q_low, v0, v1_rot);
        vmem(dst_ptr + PIXSTEP) = Q6_V_vmux_QVV(q_low, v0_rot, v1);
        dst_ptr += 2 * PIXSTEP;
    }
    if (xi < valid_xi) {
        HVX_Vector v0 = Q6_Vh_vdeal_Vh(*src0_ptr++);
        HVX_Vector v0_rot = Q6_V_valign_VVR(v0, v0, 64);
        HVX_Vector v1 = Q6_Vh_vdeal_Vh(*src1_ptr++);
        HVX_Vector v1_rot = Q6_V_valign_VVR(v1, v1, 64);
        apply_output_post_fp16(&v0, &v0_rot, vBias0, hasBias0, relu, relu6, vZero, vRelu6);
        apply_output_post_fp16(&v1, &v1_rot, vBias1, hasBias1, relu, relu6, vZero, vRelu6);
        vmem(dst_ptr) = Q6_V_vmux_QVV(q_low, v0, v1_rot);
    }
    return AEE_SUCCESS;
}

static inline int store_output_tile_pair_fp16(uint8_t* dst, const __fp16* vtcm_output0,
                                              const __fp16* vtcm_output1, const __fp16* bias0,
                                              const __fp16* bias1, int M, int ox, int oy,
                                              int relu, int relu6, int outputBytes,
                                              const HmxIm2ColConvParam* params) {
    int valid_xi = M - ox * 32;
    if (valid_xi > 32) valid_xi = 32;
    if (valid_xi < 0) valid_xi = 0;
    size_t c_offset;
    int pixStep;
    im2col_store_tile_addr(params, M, ox, (oy * 32) / 64, &c_offset, &pixStep);
    if (outputBytes > 0 && valid_xi > 0 &&
        c_offset + (size_t)(valid_xi - 1) * pixStep + 128 > (size_t)outputBytes) {
        return AEE_EBADPARM;
    }
    if (pixStep == 256) {
        return store_output_tile_pair_fp16_step<256>(dst + c_offset, vtcm_output0, vtcm_output1, bias0, bias1,
                                                     valid_xi, relu, relu6);
    }
    return store_output_tile_pair_fp16_step<128>(dst + c_offset, vtcm_output0, vtcm_output1, bias0, bias1,
                                                 valid_xi, relu, relu6);
}

static inline void compute_hmx_tile_fp16(const __fp16* act_tile, const __fp16* weight_tile,
                                         int kp, __fp16* vtcm_output) {
    // v81 HMX idles out after ~256 cycles and can drop the waking MX instruction (PRM 2.6.4):
    // a sacrificial clracc absorbs the drop, the second guarantees a clean accumulator.
    asm volatile("mxclracc.hf" ::: "memory");
    asm volatile("mxclracc.hf" ::: "memory");
    for (int kk = 0; kk < kp; kk += 32) {
        int kend = kk + 32;
        if (kend > kp) {
            kend = kp;
        }
        hmx_load_tiles_fp16(act_tile + (size_t)kk * 1024, weight_tile + (size_t)kk * 1024, kend - kk);
    }
    hmx_consume_accumulator_fp16(vtcm_output);
}

void hmx_im2col_compute_tile_fp16(const __fp16* act_tile, const __fp16* weight_tile,
                                  int kp, __fp16* vtcm_output) {
    compute_hmx_tile_fp16(act_tile, weight_tile, kp, vtcm_output);
}

static inline size_t input_plane_offset_fp16(const Im2ColParameter* p, int ob, int sy, int sx) {
    return (size_t)ob * p->destICStride +
           (size_t)sy * p->srcYStep +
           (size_t)sx * p->packCUnit;
}

static inline size_t input_block_offset_fp16(const Im2ColParameter* p, int ob, int sy, int sx, int icBlock) {
    const int block_channel = icBlock * 32;
    const int pack_idx = block_channel / p->packCUnit;
    const int pack_inner = block_channel % p->packCUnit;
    const size_t elem_offset = (size_t)pack_idx * p->srcZStep +
                               input_plane_offset_fp16(p, ob, sy, sx) +
                               (size_t)pack_inner;
    return elem_offset * sizeof(__fp16);
}

// Resolve a fill tap against the (possibly virtual 2x zero-inserted) source. Returns nullptr for
// taps that read zero: outside the virtual bounds, or on an odd coordinate of a zero-inserted view.
static inline const uint8_t* im2col_src_tap_fp16(const Im2ColParameter* p, const uint8_t* src,
                                                 int ob, int sy, int sx, int ic_block) {
    if (sy < 0 || sy >= p->ih || sx < 0 || sx >= p->iw) {
        return nullptr;
    }
    if (p->srcZeroInsert2) {
        if ((sy | sx) & 1) {
            return nullptr;
        }
        sy >>= 1;
        sx >>= 1;
    }
    return src + input_block_offset_fp16(p, ob, sy, sx, ic_block);
}

static inline void fill_im2col_activation_kk_range(__fp16* tile_base, const uint8_t* src,
                                                   const Im2ColParameter* p, int tileStart, int validCount,
                                                   int kp, int kk_start, int kk_end,
                                                   int ic_blocks, int plane) {
    (void)kp;
    int ob_list[32];
    int base_y_list[32];
    int base_x_list[32];
    for (int m = 0; m < validCount; ++m) {
        const int global_m = tileStart + m;
        const int ob = global_m / plane;
        const int plane_offset = global_m - ob * plane;
        const int oy = plane_offset / p->ow;
        const int ox = plane_offset - oy * p->ow;
        ob_list[m] = ob;
        base_y_list[m] = oy * p->strideY - p->padY;
        base_x_list[m] = ox * p->strideX - p->padX;
    }
    for (int kk = kk_start; kk < kk_end; ++kk) {
        const int kernel_index = kk / ic_blocks;
        const int ic_block = kk % ic_blocks;
        const int ky = kernel_index / p->kernelX;
        const int kx = kernel_index % p->kernelX;
        const int ky_offset = ky * p->dilateY;
        const int kx_offset = kx * p->dilateX;
        const int src_stride_bytes = p->strideX * p->packCUnit * (int)sizeof(__fp16);
        int m = 0;
        while (m < validCount) {
            const int ob = ob_list[m];
            const int sy = base_y_list[m] + ky_offset;
            const int sx = base_x_list[m] + kx_offset;
            if (sy < 0 || sy >= p->ih || sx < 0 || sx >= p->iw) {
                memset(tile_base + (size_t)kk * 1024 + (size_t)m * 32, 0, 32 * sizeof(__fp16));
                ++m;
                continue;
            }
            if (p->srcZeroInsert2) {
                __fp16* dst_ptr = tile_base + (size_t)kk * 1024 + (size_t)m * 32;
                if ((sy | sx) & 1) {
                    memset(dst_ptr, 0, 32 * sizeof(__fp16));
                } else {
                    memcpy(dst_ptr, src + input_block_offset_fp16(p, ob, sy >> 1, sx >> 1, ic_block),
                           32 * sizeof(__fp16));
                }
                ++m;
                continue;
            }

            int run = 1;
            while (m + run < validCount) {
                const int next_idx = m + run;
                const int next_sy = base_y_list[next_idx] + ky_offset;
                const int next_sx = base_x_list[next_idx] + kx_offset;
                if (ob_list[next_idx] != ob || next_sy != sy || next_sx != sx + run * p->strideX ||
                    next_sx < 0 || next_sx >= p->iw) {
                    break;
                }
                ++run;
            }

            const uint8_t* src_ptr = src + input_block_offset_fp16(p, ob, sy, sx, ic_block);
            __fp16* dst_ptr = tile_base + (size_t)kk * 1024 + (size_t)m * 32;
            if (run > 1 && src_stride_bytes > 0) {
                l2fetch(src_ptr, src_stride_bytes, 32 * sizeof(__fp16), run, 0);
            }
            for (int r = 0; r < run; ++r) {
                memcpy(dst_ptr + (size_t)r * 32, src_ptr + (size_t)r * src_stride_bytes, 32 * sizeof(__fp16));
            }
            m += run;
        }
        if (validCount < 32) {
            memset(tile_base + (size_t)kk * 1024 + (size_t)validCount * 32, 0,
                   (size_t)(32 - validCount) * 32 * sizeof(__fp16));
        }
        for (int i = 0; i < 16; ++i) {
            HVX_Vector* va = (HVX_Vector*)(tile_base + (size_t)kk * 1024 + i * 64);
            va[0] = Q6_Vh_vshuff_Vh(va[0]);
        }
    }
}

typedef struct {
    __fp16* vtcm_activation;
    const uint8_t* src;
    const Im2ColParameter* p;
    size_t tile_elems;
    int tile_start;
    int tile_count;
    int totalM;
    int kp;
    int ic_blocks;
    int plane;
    worker_synctoken_t sync_ctx;
} HmxIm2ColFillTaskState;

typedef struct {
    HmxIm2ColFillTaskState* state;
    int kk_start;
    int kk_end;
} HmxIm2ColFillTask;

static void fill_im2col_activation_worker(void* data, int worker_index) {
    (void)worker_index;
    HmxIm2ColFillTask* task = (HmxIm2ColFillTask*)data;
    HmxIm2ColFillTaskState* state = task->state;
    for (int local_tile = 0; local_tile < state->tile_count; ++local_tile) {
        __fp16* tile_base = state->vtcm_activation + (size_t)local_tile * state->tile_elems;
        const int tileStart = (state->tile_start + local_tile) * 32;
        int validCount = state->totalM - tileStart;
        if (validCount > 32) {
            validCount = 32;
        }
        if (validCount <= 0) {
            continue;
        }
        fill_im2col_activation_kk_range(tile_base, state->src, state->p, tileStart,
                                        validCount, state->kp, task->kk_start, task->kk_end,
                                        state->ic_blocks, state->plane);
    }
    worker_pool_synctoken_jobdone(&state->sync_ctx);
}

typedef struct {
    __fp16* vtcm_activation;
    const uint8_t* src;
    const Im2ColParameter* p;
    size_t tile_elems;
    int tile_start;
    int tile_count;
    int kp;
    int batch;
    int totalM;
    int pair_count;
    worker_synctoken_t sync_ctx;
} HmxIm2Col1x1DirectTaskState;

typedef struct {
    HmxIm2Col1x1DirectTaskState* state;
    int unit_start;
    int unit_end;
} HmxIm2Col1x1DirectTask;

static inline void fill_im2col_activation_1x1_pack64_direct_unit(__fp16* vtcm_activation, const uint8_t* src,
                                                                 const Im2ColParameter* p, size_t tile_elems,
                                                                 int tile_start, int totalM,
                                                                 int local_tile, int pair_idx) {
    const int kk = pair_idx * 2;
    __fp16* tile_base = vtcm_activation + (size_t)local_tile * tile_elems;
    __fp16* tile0 = tile_base + (size_t)kk * 1024;
    __fp16* tile1 = tile0 + 1024;
    const int tileStart = (tile_start + local_tile) * 32;
    int validRows = totalM - tileStart;
    if (validRows > 32) {
        validRows = 32;
    }
    if (validRows <= 0) {
        return;
    }
    if (validRows < 32) {
        memset(tile0, 0, 1024 * sizeof(__fp16));
        memset(tile1, 0, 1024 * sizeof(__fp16));
    }
    const uint8_t* src_base = src + ((size_t)pair_idx * p->srcZStep +
                                     (size_t)tileStart * p->packCUnit) * sizeof(__fp16);
    int r = 0;
    for (; r <= validRows - 2; r += 2) {
        HVX_Vector v0 = vmem((const HVX_Vector*)(src_base + (size_t)r * p->packCUnit * sizeof(__fp16)));
        HVX_Vector v1 = vmem((const HVX_Vector*)(src_base + (size_t)(r + 1) * p->packCUnit * sizeof(__fp16)));
        HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
        vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
    }
    if (r < validRows) {
        HVX_Vector v0 = vmem((const HVX_Vector*)(src_base + (size_t)r * p->packCUnit * sizeof(__fp16)));
        HVX_VectorPair vp = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, 64);
        vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
    }
}

static void fill_im2col_activation_1x1_pack64_direct_worker(void* data, int worker_index) {
    (void)worker_index;
    HmxIm2Col1x1DirectTask* task = (HmxIm2Col1x1DirectTask*)data;
    HmxIm2Col1x1DirectTaskState* state = task->state;
    for (int unit = task->unit_start; unit < task->unit_end; ++unit) {
        const int local_tile = unit / state->pair_count;
        const int pair_idx = unit - local_tile * state->pair_count;
        fill_im2col_activation_1x1_pack64_direct_unit(state->vtcm_activation, state->src, state->p,
                                                      state->tile_elems, state->tile_start, state->totalM,
                                                      local_tile, pair_idx);
    }
    worker_pool_synctoken_jobdone(&state->sync_ctx);
}

static void fill_im2col_activation_1x1_pack64_direct_parallel(__fp16* vtcm_activation, const uint8_t* src,
                                                              const Im2ColParameter* p,
                                                              int tile_start, int tile_count, int kp, int batch) {
    const int pair_count = kp / 2;
    const int unit_count = tile_count * pair_count;
    int task_count = (int)g_max_num_workers;
    if (task_count > unit_count) {
        task_count = unit_count;
    }
    if (task_count <= 1) {
        return;
    }

    HmxIm2Col1x1DirectTaskState state = {};
    state.vtcm_activation = vtcm_activation;
    state.src = src;
    state.p = p;
    state.tile_elems = (size_t)kp * 1024;
    state.tile_start = tile_start;
    state.tile_count = tile_count;
    state.kp = kp;
    state.batch = batch;
    state.totalM = batch * p->oh * p->ow;
    state.pair_count = pair_count;

    HmxIm2Col1x1DirectTask* tasks = WORKER_POOL_STACK_ALLOC(HmxIm2Col1x1DirectTask, task_count);
    worker_pool_job_t job;
    job.fptr = fill_im2col_activation_1x1_pack64_direct_worker;
    worker_pool_synctoken_init(&state.sync_ctx, task_count);
    for (int i = 0; i < task_count; ++i) {
        const int unit_start = (int)((int64_t)i * unit_count / task_count);
        const int unit_end = (int)((int64_t)(i + 1) * unit_count / task_count);
        tasks[i].state = &state;
        tasks[i].unit_start = unit_start;
        tasks[i].unit_end = unit_end;
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&state.sync_ctx);
}

typedef struct {
    __fp16* vtcm_activation;
    const uint8_t* src;
    const Im2ColParameter* p;
    int tile_start;
    int totalM;
    worker_synctoken_t sync_ctx;
} HmxIm2Col1x1Kp1TaskState;

typedef struct {
    HmxIm2Col1x1Kp1TaskState* state;
    int tile_begin;
    int tile_end;
} HmxIm2Col1x1Kp1Task;

static inline void fill_im2col_activation_1x1_pack64_kp1_direct_unit(__fp16* vtcm_activation, const uint8_t* src,
                                                                     const Im2ColParameter* p,
                                                                     int tile_start, int totalM,
                                                                     int local_tile) {
    __fp16* tile0 = vtcm_activation + (size_t)local_tile * 1024;
    const int tileStart = (tile_start + local_tile) * 32;
    int validRows = totalM - tileStart;
    if (validRows > 32) {
        validRows = 32;
    }
    if (validRows <= 0) {
        return;
    }
    if (validRows < 32) {
        memset(tile0, 0, 1024 * sizeof(__fp16));
    }
    const uint8_t* src_base = src + (size_t)tileStart * p->packCUnit * sizeof(__fp16);
    int r = 0;
    for (; r <= validRows - 2; r += 2) {
        HVX_Vector v0 = vmem((const HVX_Vector*)(src_base + (size_t)r * p->packCUnit * sizeof(__fp16)));
        HVX_Vector v1 = vmem((const HVX_Vector*)(src_base + (size_t)(r + 1) * p->packCUnit * sizeof(__fp16)));
        HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
        vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
    }
    if (r < validRows) {
        HVX_Vector v0 = vmem((const HVX_Vector*)(src_base + (size_t)r * p->packCUnit * sizeof(__fp16)));
        HVX_VectorPair vp = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, 64);
        vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
    }
}

static void fill_im2col_activation_1x1_pack64_kp1_direct_worker(void* data, int worker_index) {
    (void)worker_index;
    HmxIm2Col1x1Kp1Task* task = (HmxIm2Col1x1Kp1Task*)data;
    HmxIm2Col1x1Kp1TaskState* state = task->state;
    for (int local_tile = task->tile_begin; local_tile < task->tile_end; ++local_tile) {
        fill_im2col_activation_1x1_pack64_kp1_direct_unit(state->vtcm_activation, state->src, state->p,
                                                          state->tile_start, state->totalM,
                                                          local_tile);
    }
    worker_pool_synctoken_jobdone(&state->sync_ctx);
}

static void fill_im2col_activation_1x1_pack64_kp1_direct_parallel(__fp16* vtcm_activation, const uint8_t* src,
                                                                  const Im2ColParameter* p,
                                                                  int tile_start, int tile_count, int batch) {
    int task_count = (int)g_max_num_workers;
    if (task_count > tile_count) {
        task_count = tile_count;
    }
    if (task_count <= 1) {
        return;
    }

    HmxIm2Col1x1Kp1TaskState state = {};
    state.vtcm_activation = vtcm_activation;
    state.src = src;
    state.p = p;
    state.tile_start = tile_start;
    state.totalM = batch * p->oh * p->ow;

    HmxIm2Col1x1Kp1Task* tasks = WORKER_POOL_STACK_ALLOC(HmxIm2Col1x1Kp1Task, task_count);
    worker_pool_job_t job;
    job.fptr = fill_im2col_activation_1x1_pack64_kp1_direct_worker;
    worker_pool_synctoken_init(&state.sync_ctx, task_count);
    for (int i = 0; i < task_count; ++i) {
        const int tile_begin = (int)((int64_t)i * tile_count / task_count);
        const int tile_end = (int)((int64_t)(i + 1) * tile_count / task_count);
        tasks[i].state = &state;
        tasks[i].tile_begin = tile_begin;
        tasks[i].tile_end = tile_end;
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&state.sync_ctx);
}

static inline void store_pack64_im2col_row_pair(__fp16* tile0, __fp16* tile1, int r,
                                                const uint8_t* src0, const uint8_t* src1);

static inline bool use_pack64_1x1_strided_fast(const Im2ColParameter* p, int kp, int batch, int ic_blocks) {
    return batch == 1 && p->packCUnit == 64 && p->kernelX == 1 && p->kernelY == 1 &&
           p->dilateX == 1 && p->dilateY == 1 && p->padX == 0 && p->padY == 0 &&
           kp == ic_blocks && (p->strideX != 1 || p->strideY != 1);
}

static inline void fill_im2col_activation_1x1_pack64_strided_one_tile(__fp16* vtcm_activation,
                                                                      const uint8_t* src,
                                                                      const Im2ColParameter* p,
                                                                      int tile_start, int totalM,
                                                                      int local_tile, int kp) {
    const size_t tile_elems = (size_t)kp * 1024;
    __fp16* tile_base = vtcm_activation + (size_t)local_tile * tile_elems;
    const int tileStart = (tile_start + local_tile) * 32;
    int validRows = totalM - tileStart;
    if (validRows > 32) {
        validRows = 32;
    }
    if (validRows <= 0) {
        return;
    }
    const int oy = tileStart / p->ow;
    const int ox = tileStart - oy * p->ow;
    const bool fullRowTile = ox + validRows - 1 < p->ow;
    const int paired_kp = kp & ~1;
    for (int kk = 0; kk < paired_kp; kk += 2) {
        __fp16* tile0 = tile_base + (size_t)kk * 1024;
        __fp16* tile1 = tile0 + 1024;
        if (validRows < 32) {
            memset(tile0, 0, 1024 * sizeof(__fp16));
            memset(tile1, 0, 1024 * sizeof(__fp16));
        }
        if (fullRowTile) {
            const int sy = oy * p->strideY;
            const int sxBase = ox * p->strideX;
            for (int r = 0; r <= validRows - 2; r += 2) {
                const uint8_t* src0 = src + input_block_offset_fp16(p, 0, sy, sxBase + r * p->strideX, kk);
                const uint8_t* src1 = src0 + (size_t)p->strideX * p->packCUnit * sizeof(__fp16);
                store_pack64_im2col_row_pair(tile0, tile1, r, src0, src1);
            }
            if (validRows & 1) {
                const int r = validRows - 1;
                const uint8_t* src0 = src + input_block_offset_fp16(p, 0, sy, sxBase + r * p->strideX, kk);
                store_pack64_im2col_row_pair(tile0, tile1, r, src0, nullptr);
            }
            continue;
        }
        for (int r = 0; r <= validRows - 2; r += 2) {
            const int out0 = tileStart + r;
            const int out1 = out0 + 1;
            const int oy0 = out0 / p->ow;
            const int ox0 = out0 - oy0 * p->ow;
            const int oy1 = out1 / p->ow;
            const int ox1 = out1 - oy1 * p->ow;
            const uint8_t* src0 = src + input_block_offset_fp16(p, 0, oy0 * p->strideY, ox0 * p->strideX, kk);
            const uint8_t* src1 = src + input_block_offset_fp16(p, 0, oy1 * p->strideY, ox1 * p->strideX, kk);
            store_pack64_im2col_row_pair(tile0, tile1, r, src0, src1);
        }
        if (validRows & 1) {
            const int r = validRows - 1;
            const int out0 = tileStart + r;
            const int oy0 = out0 / p->ow;
            const int ox0 = out0 - oy0 * p->ow;
            const uint8_t* src0 = src + input_block_offset_fp16(p, 0, oy0 * p->strideY, ox0 * p->strideX, kk);
            store_pack64_im2col_row_pair(tile0, tile1, r, src0, nullptr);
        }
    }
    if (paired_kp < kp) {
        __fp16* tile0 = tile_base + (size_t)paired_kp * 1024;
        if (validRows < 32) {
            memset(tile0, 0, 1024 * sizeof(__fp16));
        }
        if (fullRowTile) {
            const int sy = oy * p->strideY;
            const int sxBase = ox * p->strideX;
            for (int r = 0; r <= validRows - 2; r += 2) {
                const uint8_t* src0 = src + input_block_offset_fp16(p, 0, sy, sxBase + r * p->strideX, paired_kp);
                const uint8_t* src1 = src0 + (size_t)p->strideX * p->packCUnit * sizeof(__fp16);
                store_pack64_im2col_row_pair(tile0, nullptr, r, src0, src1);
            }
            if (validRows & 1) {
                const int r = validRows - 1;
                const uint8_t* src0 = src + input_block_offset_fp16(p, 0, sy, sxBase + r * p->strideX, paired_kp);
                store_pack64_im2col_row_pair(tile0, nullptr, r, src0, nullptr);
            }
        } else {
            for (int r = 0; r <= validRows - 2; r += 2) {
                const int out0 = tileStart + r;
                const int out1 = out0 + 1;
                const int oy0 = out0 / p->ow;
                const int ox0 = out0 - oy0 * p->ow;
                const int oy1 = out1 / p->ow;
                const int ox1 = out1 - oy1 * p->ow;
                const uint8_t* src0 = src + input_block_offset_fp16(p, 0, oy0 * p->strideY, ox0 * p->strideX, paired_kp);
                const uint8_t* src1 = src + input_block_offset_fp16(p, 0, oy1 * p->strideY, ox1 * p->strideX, paired_kp);
                store_pack64_im2col_row_pair(tile0, nullptr, r, src0, src1);
            }
            if (validRows & 1) {
                const int r = validRows - 1;
                const int out0 = tileStart + r;
                const int oy0 = out0 / p->ow;
                const int ox0 = out0 - oy0 * p->ow;
                const uint8_t* src0 = src + input_block_offset_fp16(p, 0, oy0 * p->strideY, ox0 * p->strideX, paired_kp);
                store_pack64_im2col_row_pair(tile0, nullptr, r, src0, nullptr);
            }
        }
    }
}

typedef struct {
    __fp16* vtcm_activation;
    const uint8_t* src;
    const Im2ColParameter* p;
    int tile_start;
    int totalM;
    int kp;
    worker_synctoken_t sync_ctx;
} HmxIm2Col1x1StridedTaskState;

typedef struct {
    HmxIm2Col1x1StridedTaskState* state;
    int tile_begin;
    int tile_end;
} HmxIm2Col1x1StridedTask;

static void fill_im2col_activation_1x1_pack64_strided_worker(void* data, int worker_index) {
    (void)worker_index;
    HmxIm2Col1x1StridedTask* task = (HmxIm2Col1x1StridedTask*)data;
    HmxIm2Col1x1StridedTaskState* state = task->state;
    for (int local_tile = task->tile_begin; local_tile < task->tile_end; ++local_tile) {
        fill_im2col_activation_1x1_pack64_strided_one_tile(state->vtcm_activation, state->src, state->p,
                                                           state->tile_start, state->totalM,
                                                           local_tile, state->kp);
    }
    worker_pool_synctoken_jobdone(&state->sync_ctx);
}

static void fill_im2col_activation_1x1_pack64_strided_tiles(__fp16* vtcm_activation, const uint8_t* src,
                                                            const Im2ColParameter* p,
                                                            int tile_start, int tile_count, int kp, int batch) {
    int task_count = (int)g_max_num_workers;
    if (task_count > tile_count) {
        task_count = tile_count;
    }
    if (task_count <= 1) {
        const int totalM = batch * p->oh * p->ow;
        for (int local_tile = 0; local_tile < tile_count; ++local_tile) {
            fill_im2col_activation_1x1_pack64_strided_one_tile(vtcm_activation, src, p, tile_start,
                                                               totalM, local_tile, kp);
        }
        return;
    }
    HmxIm2Col1x1StridedTaskState state = {};
    state.vtcm_activation = vtcm_activation;
    state.src = src;
    state.p = p;
    state.tile_start = tile_start;
    state.totalM = batch * p->oh * p->ow;
    state.kp = kp;
    HmxIm2Col1x1StridedTask* tasks = WORKER_POOL_STACK_ALLOC(HmxIm2Col1x1StridedTask, task_count);
    worker_pool_job_t job;
    job.fptr = fill_im2col_activation_1x1_pack64_strided_worker;
    worker_pool_synctoken_init(&state.sync_ctx, task_count);
    for (int i = 0; i < task_count; ++i) {
        const int tile_begin = (int)((int64_t)i * tile_count / task_count);
        const int tile_end = (int)((int64_t)(i + 1) * tile_count / task_count);
        tasks[i].state = &state;
        tasks[i].tile_begin = tile_begin;
        tasks[i].tile_end = tile_end;
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&state.sync_ctx);
}

static void fill_im2col_activation_1x1_pack64_tiles(__fp16* vtcm_activation, const uint8_t* src,
                                                    const Im2ColParameter* p,
                                                    int tile_start, int tile_count, int kp, int batch) {
    const size_t tile_elems = (size_t)kp * 1024;
    const int totalM = batch * p->oh * p->ow;
    const int plane = p->oh * p->ow;
    const int paired_kp = kp & ~1;
    const bool direct_plane = batch == 1 && p->oh == p->ih && p->ow == p->iw &&
                              p->srcYStep == p->iw * p->packCUnit;
    const int ic_blocks = (p->ic + 31) / 32;
    if (use_pack64_1x1_strided_fast(p, kp, batch, ic_blocks)) {
        fill_im2col_activation_1x1_pack64_strided_tiles(vtcm_activation, src, p, tile_start,
                                                        tile_count, kp, batch);
        return;
    }
    if (direct_plane && kp == 1 && g_max_num_workers > 1 && tile_count >= 2) {
        fill_im2col_activation_1x1_pack64_kp1_direct_parallel(vtcm_activation, src, p, tile_start,
                                                              tile_count, batch);
        return;
    }
    if (direct_plane && paired_kp == kp && paired_kp >= 2 && g_max_num_workers > 1 &&
        tile_count * (paired_kp / 2) >= 2) {
        fill_im2col_activation_1x1_pack64_direct_parallel(vtcm_activation, src, p, tile_start,
                                                          tile_count, kp, batch);
        return;
    }
    for (int local_tile = 0; local_tile < tile_count; ++local_tile) {
        __fp16* tile_base = vtcm_activation + (size_t)local_tile * tile_elems;
        const int tileStart = (tile_start + local_tile) * 32;
        int validRows = totalM - tileStart;
        if (validRows > 32) {
            validRows = 32;
        }
        if (validRows <= 0) {
            continue;
        }

        for (int kk = 0; kk < paired_kp; kk += 2) {
            __fp16* tile0 = tile_base + (size_t)kk * 1024;
            __fp16* tile1 = tile0 + 1024;
            if (validRows < 32) {
                memset(tile0, 0, 1024 * sizeof(__fp16));
                memset(tile1, 0, 1024 * sizeof(__fp16));
            }
            if (direct_plane) {
                const uint8_t* src_base = src + ((size_t)(kk / 2) * p->srcZStep +
                                                 (size_t)tileStart * p->packCUnit) * sizeof(__fp16);
                int r = 0;
                for (; r <= validRows - 2; r += 2) {
                    HVX_Vector v0 = vmem((const HVX_Vector*)(src_base + (size_t)r * p->packCUnit * sizeof(__fp16)));
                    HVX_Vector v1 = vmem((const HVX_Vector*)(src_base + (size_t)(r + 1) * p->packCUnit * sizeof(__fp16)));
                    HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
                    vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
                    vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
                }
                if (r < validRows) {
                    HVX_Vector v0 = vmem((const HVX_Vector*)(src_base + (size_t)r * p->packCUnit * sizeof(__fp16)));
                    HVX_VectorPair vp = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, 64);
                    vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
                    vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
                }
                continue;
            }
            int r = 0;
            for (; r <= validRows - 2; r += 2) {
                const int global0 = tileStart + r;
                const int global1 = global0 + 1;
                const int ob0 = global0 / plane;
                const int ob1 = global1 / plane;
                const int plane0 = global0 - ob0 * plane;
                const int plane1 = global1 - ob1 * plane;
                const int oy0 = plane0 / p->ow;
                const int oy1 = plane1 / p->ow;
                const int ox0 = plane0 - oy0 * p->ow;
                const int ox1 = plane1 - oy1 * p->ow;
                const int sy0 = oy0 * p->strideY - p->padY;
                const int sx0 = ox0 * p->strideX - p->padX;
                const int sy1 = oy1 * p->strideY - p->padY;
                const int sx1 = ox1 * p->strideX - p->padX;
                const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih && sx0 >= 0 && sx0 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob0, sy0, sx0, kk)
                                          : nullptr;
                const uint8_t* src1 = (sy1 >= 0 && sy1 < p->ih && sx1 >= 0 && sx1 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob1, sy1, sx1, kk)
                                          : nullptr;
                HVX_Vector v0 = src0 ? vmem((const HVX_Vector*)src0) : Q6_V_vzero();
                HVX_Vector v1 = src1 ? vmem((const HVX_Vector*)src1) : Q6_V_vzero();
                HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
                vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
                vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
            }
            if (r < validRows) {
                const int global0 = tileStart + r;
                const int ob0 = global0 / plane;
                const int plane0 = global0 - ob0 * plane;
                const int oy0 = plane0 / p->ow;
                const int ox0 = plane0 - oy0 * p->ow;
                const int sy0 = oy0 * p->strideY - p->padY;
                const int sx0 = ox0 * p->strideX - p->padX;
                const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih && sx0 >= 0 && sx0 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob0, sy0, sx0, kk)
                                          : nullptr;
                HVX_Vector v0 = src0 ? vmem((const HVX_Vector*)src0) : Q6_V_vzero();
                HVX_VectorPair vp = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, 64);
                vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
                vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
            }
        }
        if (paired_kp < kp) {
            if (direct_plane) {
                const int kk = paired_kp;
                __fp16* tile0 = tile_base + (size_t)kk * 1024;
                if (validRows < 32) {
                    memset(tile0, 0, 1024 * sizeof(__fp16));
                }
                const uint8_t* src_base = src + ((size_t)(kk / 2) * p->srcZStep +
                                                 (size_t)tileStart * p->packCUnit) * sizeof(__fp16);
                int r = 0;
                for (; r <= validRows - 2; r += 2) {
                    HVX_Vector v0 = vmem((const HVX_Vector*)(src_base + (size_t)r * p->packCUnit * sizeof(__fp16)));
                    HVX_Vector v1 = vmem((const HVX_Vector*)(src_base + (size_t)(r + 1) * p->packCUnit * sizeof(__fp16)));
                    HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
                    vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
                }
                if (r < validRows) {
                    HVX_Vector v0 = vmem((const HVX_Vector*)(src_base + (size_t)r * p->packCUnit * sizeof(__fp16)));
                    HVX_VectorPair vp = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, 64);
                    vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
                }
            } else {
                fill_im2col_activation_kk_range(tile_base, src, p, tileStart, validRows, kp,
                                                paired_kp, kp, kp, plane);
            }
        }
    }
}

static inline const uint8_t* input_pack64_block0_ptr(const uint8_t* src, const Im2ColParameter* p,
                                                     int ob, int sy, int sx) {
    return src + input_plane_offset_fp16(p, ob, sy, sx) * sizeof(__fp16);
}

static void fill_im2col_activation_pack64_ic1_tiles(__fp16* vtcm_activation, const uint8_t* src,
                                                    const Im2ColParameter* p, int tile_start,
                                                    int tile_count, int kp, int batch) {
    const size_t tile_elems = (size_t)kp * 1024;
    const int totalM = batch * p->oh * p->ow;
    const int plane = p->oh * p->ow;
    const int kernel_count = p->kernelX * p->kernelY;
    for (int local_tile = 0; local_tile < tile_count; ++local_tile) {
        __fp16* tile_base = vtcm_activation + (size_t)local_tile * tile_elems;
        const int tileStart = (tile_start + local_tile) * 32;
        int validRows = totalM - tileStart;
        if (validRows > 32) {
            validRows = 32;
        }
        if (validRows <= 0) {
            continue;
        }

        int ob_list[32];
        int base_y_list[32];
        int base_x_list[32];
        for (int m = 0; m < validRows; ++m) {
            const int global_m = tileStart + m;
            const int ob = global_m / plane;
            const int plane_offset = global_m - ob * plane;
            const int oy = plane_offset / p->ow;
            const int ox = plane_offset - oy * p->ow;
            ob_list[m] = ob;
            base_y_list[m] = oy * p->strideY - p->padY;
            base_x_list[m] = ox * p->strideX - p->padX;
        }

        for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
            const int ky = kernel_index / p->kernelX;
            const int kx = kernel_index - ky * p->kernelX;
            const int ky_offset = ky * p->dilateY;
            const int kx_offset = kx * p->dilateX;
            __fp16* tile0 = tile_base + (size_t)kernel_index * 1024;
            if (validRows < 32) {
                memset(tile0, 0, 1024 * sizeof(__fp16));
            }
            int r = 0;
            for (; r <= validRows - 2; r += 2) {
                const int sy0 = base_y_list[r] + ky_offset;
                const int sx0 = base_x_list[r] + kx_offset;
                const int sy1 = base_y_list[r + 1] + ky_offset;
                const int sx1 = base_x_list[r + 1] + kx_offset;
                const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih && sx0 >= 0 && sx0 < p->iw)
                                          ? input_pack64_block0_ptr(src, p, ob_list[r], sy0, sx0)
                                          : nullptr;
                const uint8_t* src1 = (sy1 >= 0 && sy1 < p->ih && sx1 >= 0 && sx1 < p->iw)
                                          ? input_pack64_block0_ptr(src, p, ob_list[r + 1], sy1, sx1)
                                          : nullptr;
                HVX_Vector v0 = src0 ? vmem((const HVX_Vector*)src0) : Q6_V_vzero();
                HVX_Vector v1 = src1 ? vmem((const HVX_Vector*)src1) : Q6_V_vzero();
                HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
                vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
            }
            if (r < validRows) {
                const int sy0 = base_y_list[r] + ky_offset;
                const int sx0 = base_x_list[r] + kx_offset;
                const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih && sx0 >= 0 && sx0 < p->iw)
                                          ? input_pack64_block0_ptr(src, p, ob_list[r], sy0, sx0)
                                          : nullptr;
                HVX_Vector v0 = src0 ? vmem((const HVX_Vector*)src0) : Q6_V_vzero();
                HVX_VectorPair vp = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, 64);
                vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
            }
        }
    }
}

static inline void store_pack64_im2col_row_pair(__fp16* tile0, __fp16* tile1, int r,
                                                const uint8_t* src0, const uint8_t* src1) {
    HVX_Vector v0 = src0 ? vmem((const HVX_Vector*)src0) : Q6_V_vzero();
    HVX_Vector v1 = src1 ? vmem((const HVX_Vector*)src1) : Q6_V_vzero();
    HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
    vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
    if (tile1) {
        vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
    }
}

static void fill_im2col_activation_pack64_1d_unit_range(__fp16* vtcm_activation, const uint8_t* src,
                                                        const Im2ColParameter* p,
                                                        int tile_start, int tile_count, int kp, int batch,
                                                        int ic_blocks, int plane,
                                                        int unit_start, int unit_end) {
    const size_t tile_elems = (size_t)kp * 1024;
    const int totalM = batch * plane;
    const int kernel_count = p->kernelY;
    const int pairs_per_kernel = (ic_blocks + 1) / 2;
    const int pair_count = kernel_count * pairs_per_kernel;
    const int unit_count = tile_count * pair_count;
    if (unit_start < 0) {
        unit_start = 0;
    }
    if (unit_end > unit_count) {
        unit_end = unit_count;
    }

    int local_tile = unit_start / pair_count;
    int pair_start = unit_start - local_tile * pair_count;
    while (local_tile < tile_count && unit_start < unit_end) {
        __fp16* tile_base = vtcm_activation + (size_t)local_tile * tile_elems;
        const int tileStart = (tile_start + local_tile) * 32;
        int validRows = totalM - tileStart;
        if (validRows > 32) {
            validRows = 32;
        }
        if (validRows <= 0) {
            unit_start = (local_tile + 1) * pair_count;
            ++local_tile;
            pair_start = 0;
            continue;
        }

        int pair_end = unit_end - local_tile * pair_count;
        if (pair_end > pair_count) {
            pair_end = pair_count;
        }
        for (int pair_idx = pair_start; pair_idx < pair_end; ++pair_idx) {
            const int ky = pair_idx / pairs_per_kernel;
            const int ic_block = (pair_idx - ky * pairs_per_kernel) * 2;
            const int kk = ky * ic_blocks + ic_block;
            __fp16* tile0 = tile_base + (size_t)kk * 1024;
            __fp16* tile1 = (ic_block + 1 < ic_blocks) ? tile0 + 1024 : nullptr;
            if (validRows < 32) {
                memset(tile0, 0, 1024 * sizeof(__fp16));
                if (tile1) {
                    memset(tile1, 0, 1024 * sizeof(__fp16));
                }
            }

            if ((plane & 1) == 0) {
                int ob = tileStart / plane;
                int oy = tileStart - ob * plane;
                const int src_y_stride_bytes = p->srcYStep * (int)sizeof(__fp16);
                for (int r = 0; r <= validRows - 2; r += 2) {
                    const int sy0 = oy - p->padY + ky;
                    const uint8_t* src0 = nullptr;
                    const uint8_t* src1 = nullptr;
                    if (sy0 >= 0 && sy0 + 1 < p->ih) {
                        src0 = src + input_block_offset_fp16(p, ob, sy0, 0, ic_block);
                        src1 = src0 + src_y_stride_bytes;
                    } else {
                        if (sy0 >= 0 && sy0 < p->ih) {
                            src0 = src + input_block_offset_fp16(p, ob, sy0, 0, ic_block);
                        }
                        const int sy1 = sy0 + 1;
                        if (sy1 >= 0 && sy1 < p->ih) {
                            src1 = src + input_block_offset_fp16(p, ob, sy1, 0, ic_block);
                        }
                    }
                    store_pack64_im2col_row_pair(tile0, tile1, r, src0, src1);
                    oy += 2;
                    if (oy >= plane) {
                        oy -= plane;
                        ++ob;
                    }
                }
            } else {
                int ob = tileStart / plane;
                int oy = tileStart - ob * plane;
                for (int r = 0; r <= validRows - 2; r += 2) {
                    const int sy0 = oy - p->padY + ky;
                    int ob1 = ob;
                    int oy1 = oy + 1;
                    if (oy1 >= plane) {
                        oy1 = 0;
                        ++ob1;
                    }
                    const int sy1 = oy1 - p->padY + ky;
                    const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih)
                                              ? src + input_block_offset_fp16(p, ob, sy0, 0, ic_block)
                                              : nullptr;
                    const uint8_t* src1 = (sy1 >= 0 && sy1 < p->ih)
                                              ? src + input_block_offset_fp16(p, ob1, sy1, 0, ic_block)
                                              : nullptr;
                    store_pack64_im2col_row_pair(tile0, tile1, r, src0, src1);
                    oy += 2;
                    if (oy >= plane) {
                        oy -= plane;
                        ++ob;
                    }
                }
                if (validRows & 1) {
                    const int r = validRows - 1;
                    const int sy0 = oy - p->padY + ky;
                    const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih)
                                              ? src + input_block_offset_fp16(p, ob, sy0, 0, ic_block)
                                              : nullptr;
                    store_pack64_im2col_row_pair(tile0, tile1, r, src0, nullptr);
                }
            }
        }
        unit_start = (local_tile + 1) * pair_count;
        ++local_tile;
        pair_start = 0;
    }
}

static inline bool use_pack64_horizontal_1d_fast(const Im2ColParameter* p, int kp,
                                                  int ic_blocks, int plane) {
    return p->packCUnit == 64 && p->kernelY == 1 && p->ih == 1 && p->oh == 1 &&
           p->strideX == 1 && p->strideY == 1 && p->dilateX == 1 && p->dilateY == 1 &&
           p->padX == 0 && p->padY == 0 && kp == p->kernelX * ic_blocks &&
           plane == p->ow && (p->ow & 31) == 0 && p->iw == p->ow + p->kernelX - 1;
}

static void fill_im2col_activation_pack64_horizontal_1d_unit_range(
    __fp16* vtcm_activation, const uint8_t* src, const Im2ColParameter* p,
    int tile_start, int kp, int ic_blocks, int plane, int unit_start, int unit_end) {
    // The fast-path predicate guarantees padding-free, full 32-row tiles.
    const size_t tile_elems = (size_t)kp * 1024;
    const int pairs_per_kernel = (ic_blocks + 1) / 2;
    const int pair_count = p->kernelX * pairs_per_kernel;
    int local_tile = unit_start / pair_count;
    int pair_start = unit_start - local_tile * pair_count;
    while (unit_start < unit_end) {
        __fp16* tile_base = vtcm_activation + (size_t)local_tile * tile_elems;
        const int tileStart = (tile_start + local_tile) * 32;
        int pair_end = unit_end - local_tile * pair_count;
        if (pair_end > pair_count) {
            pair_end = pair_count;
        }
        const int ob = tileStart / plane;
        const int ox = tileStart - ob * plane;
        for (int pair_idx = pair_start; pair_idx < pair_end; ++pair_idx) {
            const int kx = pair_idx / pairs_per_kernel;
            const int ic_block = (pair_idx - kx * pairs_per_kernel) * 2;
            const int kk = kx * ic_blocks + ic_block;
            __fp16* tile0 = tile_base + (size_t)kk * 1024;
            __fp16* tile1 = (ic_block + 1 < ic_blocks) ? tile0 + 1024 : nullptr;
            const uint8_t* src_base = src + input_block_offset_fp16(p, ob, 0, ox + kx, ic_block);
            const int src_stride_bytes = p->packCUnit * (int)sizeof(__fp16);
            for (int r = 0; r < 32; r += 2) {
                const uint8_t* src0 = src_base + (size_t)r * src_stride_bytes;
                const uint8_t* src1 = src0 + src_stride_bytes;
                store_pack64_im2col_row_pair(tile0, tile1, r, src0, src1);
            }
        }
        unit_start = (local_tile + 1) * pair_count;
        ++local_tile;
        pair_start = 0;
    }
}

static void fill_im2col_activation_pack64_unit_range(__fp16* vtcm_activation, const uint8_t* src,
                                                     const Im2ColParameter* p,
                                                     int tile_start, int tile_count, int kp, int batch,
                                                     int ic_blocks, int plane,
                                                     int unit_start, int unit_end) {
    if (use_pack64_horizontal_1d_fast(p, kp, ic_blocks, plane)) {
        fill_im2col_activation_pack64_horizontal_1d_unit_range(
            vtcm_activation, src, p, tile_start, kp, ic_blocks, plane, unit_start, unit_end);
        return;
    }
    const size_t tile_elems = (size_t)kp * 1024;
    const int totalM = batch * p->oh * p->ow;
    const int kernel_count = p->kernelX * p->kernelY;
    const int pairs_per_kernel = (ic_blocks + 1) / 2;
    const int pair_count = kernel_count * pairs_per_kernel;
    const int unit_count = tile_count * pair_count;
    if (unit_start < 0) {
        unit_start = 0;
    }
    if (unit_end > unit_count) {
        unit_end = unit_count;
    }
    int local_tile = unit_start / pair_count;
    int pair_start = unit_start - local_tile * pair_count;
    while (local_tile < tile_count && unit_start < unit_end) {
        __fp16* tile_base = vtcm_activation + (size_t)local_tile * tile_elems;
        const int tileStart = (tile_start + local_tile) * 32;
        int validRows = totalM - tileStart;
        if (validRows > 32) {
            validRows = 32;
        }
        if (validRows <= 0) {
            unit_start = (local_tile + 1) * pair_count;
            ++local_tile;
            pair_start = 0;
            continue;
        }

        int ob_list[32];
        int base_y_list[32];
        int base_x_list[32];
        for (int m = 0; m < validRows; ++m) {
            const int global_m = tileStart + m;
            const int ob = global_m / plane;
            const int plane_offset = global_m - ob * plane;
            const int oy = plane_offset / p->ow;
            const int ox = plane_offset - oy * p->ow;
            ob_list[m] = ob;
            base_y_list[m] = oy * p->strideY - p->padY;
            base_x_list[m] = ox * p->strideX - p->padX;
        }

        int pair_end = unit_end - local_tile * pair_count;
        if (pair_end > pair_count) {
            pair_end = pair_count;
        }
        for (int pair_idx = pair_start; pair_idx < pair_end; ++pair_idx) {
            const int kernel_index = pair_idx / pairs_per_kernel;
            const int ic_block = (pair_idx - kernel_index * pairs_per_kernel) * 2;
            const int ky = kernel_index / p->kernelX;
            const int kx = kernel_index - ky * p->kernelX;
            const int ky_offset = ky * p->dilateY;
            const int kx_offset = kx * p->dilateX;
            const int kk = kernel_index * ic_blocks + ic_block;
            __fp16* tile0 = tile_base + (size_t)kk * 1024;
            __fp16* tile1 = (ic_block + 1 < ic_blocks) ? tile0 + 1024 : nullptr;
            if (validRows < 32) {
                memset(tile0, 0, 1024 * sizeof(__fp16));
                if (tile1) {
                    memset(tile1, 0, 1024 * sizeof(__fp16));
                }
            }
            if (p->srcZeroInsert2) {
                // Stride-2 deconv as conv over a zero-inserted view: whole-tile zero when every tap
                // row lands on an odd virtual y; otherwise per-row parity decides read vs zero.
                bool allOddY = true;
                for (int m = 0; m < validRows; ++m) {
                    if (((base_y_list[m] + ky_offset) & 1) == 0) {
                        allOddY = false;
                        break;
                    }
                }
                if (allOddY) {
                    memset(tile0, 0, 1024 * sizeof(__fp16));
                    if (tile1) {
                        memset(tile1, 0, 1024 * sizeof(__fp16));
                    }
                    continue;
                }
                int rz = 0;
                for (; rz <= validRows - 2; rz += 2) {
                    const uint8_t* s0 = im2col_src_tap_fp16(p, src, ob_list[rz], base_y_list[rz] + ky_offset,
                                                            base_x_list[rz] + kx_offset, ic_block);
                    const uint8_t* s1 = im2col_src_tap_fp16(p, src, ob_list[rz + 1], base_y_list[rz + 1] + ky_offset,
                                                            base_x_list[rz + 1] + kx_offset, ic_block);
                    store_pack64_im2col_row_pair(tile0, tile1, rz, s0, s1);
                }
                if (rz < validRows) {
                    const uint8_t* s0 = im2col_src_tap_fp16(p, src, ob_list[rz], base_y_list[rz] + ky_offset,
                                                            base_x_list[rz] + kx_offset, ic_block);
                    store_pack64_im2col_row_pair(tile0, tile1, rz, s0, nullptr);
                }
                continue;
            }
            // Fast path: the whole tile lies in one output row (constant ob and oy across the 32
            // outputs), so sy is fixed and sx advances by strideX per row. For an interior tile whose
            // taps are all in bounds this replaces the per-row bounds check + offset recompute with a
            // pointer bump. Edge/padding tiles fall through to the general loop below.
            if (ob_list[0] == ob_list[validRows - 1] && base_y_list[0] == base_y_list[validRows - 1]) {
                const int sy = base_y_list[0] + ky_offset;
                const int sx0 = base_x_list[0] + kx_offset;
                const int sxLast = sx0 + (validRows - 1) * p->strideX;
                if (sy >= 0 && sy < p->ih && sx0 >= 0 && sxLast < p->iw) {
                    const uint8_t* srcRow = src + input_block_offset_fp16(p, ob_list[0], sy, sx0, ic_block);
                    const size_t rowStride = (size_t)p->strideX * p->packCUnit * sizeof(__fp16);
                    int rf = 0;
                    for (; rf <= validRows - 2; rf += 2) {
                        store_pack64_im2col_row_pair(tile0, tile1, rf, srcRow, srcRow + rowStride);
                        srcRow += 2 * rowStride;
                    }
                    if (rf < validRows) {
                        store_pack64_im2col_row_pair(tile0, tile1, rf, srcRow, nullptr);
                    }
                    continue;
                }
            }
            int r = 0;
            for (; r <= validRows - 2; r += 2) {
                const int sy0 = base_y_list[r] + ky_offset;
                const int sx0 = base_x_list[r] + kx_offset;
                const int sy1 = base_y_list[r + 1] + ky_offset;
                const int sx1 = base_x_list[r + 1] + kx_offset;
                const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih && sx0 >= 0 && sx0 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob_list[r], sy0, sx0, ic_block)
                                          : nullptr;
                const uint8_t* src1 = (sy1 >= 0 && sy1 < p->ih && sx1 >= 0 && sx1 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob_list[r + 1], sy1, sx1, ic_block)
                                          : nullptr;
                store_pack64_im2col_row_pair(tile0, tile1, r, src0, src1);
            }
            if (r < validRows) {
                const int sy0 = base_y_list[r] + ky_offset;
                const int sx0 = base_x_list[r] + kx_offset;
                const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih && sx0 >= 0 && sx0 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob_list[r], sy0, sx0, ic_block)
                                          : nullptr;
                store_pack64_im2col_row_pair(tile0, tile1, r, src0, nullptr);
            }
        }
        unit_start = (local_tile + 1) * pair_count;
        ++local_tile;
        pair_start = 0;
    }
}

static inline bool use_pack64_3x3s1p1_ic1_fast(const Im2ColParameter* p, int kp, int batch,
                                                int ic_blocks, int plane) {
    return p->srcZeroInsert2 == 0 &&
           batch == 1 && p->packCUnit == 64 && ic_blocks == 1 && kp == 9 && p->kernelX == 3 &&
           p->kernelY == 3 && p->strideX == 1 && p->strideY == 1 && p->dilateX == 1 &&
           p->dilateY == 1 && p->padX == 1 && p->padY == 1 && p->ow == p->iw &&
           p->oh == p->ih && plane == p->oh * p->ow && (p->ow & 31) == 0;
}

static inline bool use_pack64_3x3s1p1_fast(const Im2ColParameter* p, int kp, int batch,
                                           int ic_blocks, int plane) {
    return p->srcZeroInsert2 == 0 &&
           batch == 1 && p->packCUnit == 64 && kp == 9 * ic_blocks && p->kernelX == 3 &&
           p->kernelY == 3 && p->strideX == 1 && p->strideY == 1 && p->dilateX == 1 &&
           p->dilateY == 1 && p->padX == 1 && p->padY == 1 && p->ow == p->iw &&
           p->oh == p->ih && plane == p->oh * p->ow;
}

static inline void fill_im2col_activation_pack64_3x3s1p1_one_tile(__fp16* vtcm_activation,
                                                                   const uint8_t* src,
                                                                   const Im2ColParameter* p,
                                                                   int tile_start, int local_tile,
                                                                   int ic_blocks) {
    const int kp = 9 * ic_blocks;
    __fp16* tile_base = vtcm_activation + (size_t)local_tile * kp * 1024;
    const int tileStart = (tile_start + local_tile) * 32;
    int validRows = p->oh * p->ow - tileStart;
    if (validRows > 32) {
        validRows = 32;
    }
    if (validRows <= 0) {
        return;
    }
    const int oy = tileStart / p->ow;
    const int ox = tileStart - oy * p->ow;
    const bool fullRowTile = ox + validRows - 1 < p->ow;
    const int pairs_per_kernel = (ic_blocks + 1) / 2;
    for (int kernel_index = 0; kernel_index < 9; ++kernel_index) {
        const int ky = kernel_index / 3;
        const int kx = kernel_index - ky * 3;
        const int sy = oy + ky - 1;
        const int sxBase = ox + kx - 1;
        for (int pair_idx = 0; pair_idx < pairs_per_kernel; ++pair_idx) {
            const int ic_block = pair_idx * 2;
            const int kk = kernel_index * ic_blocks + ic_block;
            __fp16* tile0 = tile_base + (size_t)kk * 1024;
            __fp16* tile1 = (ic_block + 1 < ic_blocks) ? tile0 + 1024 : nullptr;
            if (validRows < 32) {
                memset(tile0, 0, 1024 * sizeof(__fp16));
                if (tile1 != nullptr) {
                    memset(tile1, 0, 1024 * sizeof(__fp16));
                }
            }
            if (fullRowTile && sy >= 0 && sy < p->ih && sxBase >= 0 && sxBase + validRows - 1 < p->iw) {
                const uint8_t* src_base = src + input_block_offset_fp16(p, 0, sy, sxBase, ic_block);
                for (int r = 0; r <= validRows - 2; r += 2) {
                    const uint8_t* src0 = src_base + (size_t)r * p->packCUnit * sizeof(__fp16);
                    const uint8_t* src1 = src0 + (size_t)p->packCUnit * sizeof(__fp16);
                    store_pack64_im2col_row_pair(tile0, tile1, r, src0, src1);
                }
                if (validRows & 1) {
                    const int r = validRows - 1;
                    const uint8_t* src0 = src_base + (size_t)r * p->packCUnit * sizeof(__fp16);
                    store_pack64_im2col_row_pair(tile0, tile1, r, src0, nullptr);
                }
                continue;
            }
            int ob = 0;
            int y = oy;
            int x = ox;
            for (int r = 0; r <= validRows - 2; r += 2) {
                const int sy0 = y + ky - 1;
                const int sx0 = x + kx - 1;
                int y1 = y;
                int x1 = x + 1;
                if (x1 >= p->ow) {
                    x1 = 0;
                    ++y1;
                }
                const int sy1 = y1 + ky - 1;
                const int sx1 = x1 + kx - 1;
                const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih && sx0 >= 0 && sx0 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob, sy0, sx0, ic_block)
                                          : nullptr;
                const uint8_t* src1 = (sy1 >= 0 && sy1 < p->ih && sx1 >= 0 && sx1 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob, sy1, sx1, ic_block)
                                          : nullptr;
                store_pack64_im2col_row_pair(tile0, tile1, r, src0, src1);
                x += 2;
                if (x >= p->ow) {
                    if (p->ow == 1) {
                        x = 0;
                        y += 2;
                    } else {
                        x -= p->ow;
                        ++y;
                    }
                }
            }
            if (validRows & 1) {
                const int r = validRows - 1;
                const int sy0 = y + ky - 1;
                const int sx0 = x + kx - 1;
                const uint8_t* src0 = (sy0 >= 0 && sy0 < p->ih && sx0 >= 0 && sx0 < p->iw)
                                          ? src + input_block_offset_fp16(p, ob, sy0, sx0, ic_block)
                                          : nullptr;
                store_pack64_im2col_row_pair(tile0, tile1, r, src0, nullptr);
            }
        }
    }
}

typedef struct {
    __fp16* vtcm_activation;
    const uint8_t* src;
    const Im2ColParameter* p;
    int tile_start;
    int ic_blocks;
    worker_synctoken_t sync_ctx;
} HmxIm2Col3x3GeneralFastTaskState;

typedef struct {
    HmxIm2Col3x3GeneralFastTaskState* state;
    int tile_begin;
    int tile_end;
} HmxIm2Col3x3GeneralFastTask;

static void fill_im2col_activation_pack64_3x3s1p1_worker(void* data, int worker_index) {
    IC_WORKER_T0();
    HmxIm2Col3x3GeneralFastTask* task = (HmxIm2Col3x3GeneralFastTask*)data;
    HmxIm2Col3x3GeneralFastTaskState* state = task->state;
    for (int local_tile = task->tile_begin; local_tile < task->tile_end; ++local_tile) {
        fill_im2col_activation_pack64_3x3s1p1_one_tile(state->vtcm_activation, state->src,
                                                       state->p, state->tile_start, local_tile,
                                                       state->ic_blocks);
    }
    IC_WORKER_END(worker_index);
    worker_pool_synctoken_jobdone(&state->sync_ctx);
}

static void fill_im2col_activation_pack64_3x3s1p1_tiles(__fp16* vtcm_activation,
                                                        const uint8_t* src,
                                                        const Im2ColParameter* p,
                                                        int tile_start, int tile_count,
                                                        int ic_blocks) {
    int task_count = (int)g_max_num_workers;
    if (task_count > tile_count) {
        task_count = tile_count;
    }
    if (task_count <= 1) {
        for (int local_tile = 0; local_tile < tile_count; ++local_tile) {
            fill_im2col_activation_pack64_3x3s1p1_one_tile(vtcm_activation, src, p,
                                                           tile_start, local_tile, ic_blocks);
        }
        return;
    }
    HmxIm2Col3x3GeneralFastTaskState state = {};
    state.vtcm_activation = vtcm_activation;
    state.src = src;
    state.p = p;
    state.tile_start = tile_start;
    state.ic_blocks = ic_blocks;
    HmxIm2Col3x3GeneralFastTask* tasks = WORKER_POOL_STACK_ALLOC(HmxIm2Col3x3GeneralFastTask, task_count);
    worker_pool_job_t job;
    job.fptr = fill_im2col_activation_pack64_3x3s1p1_worker;
    worker_pool_synctoken_init(&state.sync_ctx, task_count);
    for (int i = 0; i < task_count; ++i) {
        const int tile_begin = (int)((int64_t)i * tile_count / task_count);
        const int tile_end = (int)((int64_t)(i + 1) * tile_count / task_count);
        tasks[i].state = &state;
        tasks[i].tile_begin = tile_begin;
        tasks[i].tile_end = tile_end;
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&state.sync_ctx);
}

static inline void fill_im2col_activation_pack64_3x3s1p1_ic1_one_tile(__fp16* vtcm_activation,
                                                                       const uint8_t* src,
                                                                       const Im2ColParameter* p,
                                                                       int tile_start, int local_tile) {
    __fp16* tile_base = vtcm_activation + (size_t)local_tile * 9 * 1024;
    const int tileStart = (tile_start + local_tile) * 32;
    const int oy = tileStart / p->ow;
    const int ox = tileStart - oy * p->ow;
    for (int kernel_index = 0; kernel_index < 9; ++kernel_index) {
        const int ky = kernel_index / 3;
        const int kx = kernel_index - ky * 3;
        const int sy = oy + ky - 1;
        __fp16* tile0 = tile_base + (size_t)kernel_index * 1024;
        if (sy < 0 || sy >= p->ih) {
            memset(tile0, 0, 1024 * sizeof(__fp16));
            continue;
        }
        const int sxBase = ox + kx - 1;
        if (sxBase >= 0 && sxBase + 31 < p->iw) {
            const uint8_t* src_base = input_pack64_block0_ptr(src, p, 0, sy, sxBase);
            for (int r = 0; r < 32; r += 2) {
                const uint8_t* src0 = src_base + (size_t)r * p->packCUnit * sizeof(__fp16);
                const uint8_t* src1 = src0 + (size_t)p->packCUnit * sizeof(__fp16);
                store_pack64_im2col_row_pair(tile0, nullptr, r, src0, src1);
            }
        } else {
            for (int r = 0; r < 32; r += 2) {
                const int sx0 = sxBase + r;
                const int sx1 = sx0 + 1;
                const uint8_t* src0 = (sx0 >= 0 && sx0 < p->iw) ? input_pack64_block0_ptr(src, p, 0, sy, sx0) : nullptr;
                const uint8_t* src1 = (sx1 >= 0 && sx1 < p->iw) ? input_pack64_block0_ptr(src, p, 0, sy, sx1) : nullptr;
                store_pack64_im2col_row_pair(tile0, nullptr, r, src0, src1);
            }
        }
    }
}

typedef struct {
    __fp16* vtcm_activation;
    const uint8_t* src;
    const Im2ColParameter* p;
    int tile_start;
    worker_synctoken_t sync_ctx;
} HmxIm2Col3x3FastTaskState;

typedef struct {
    HmxIm2Col3x3FastTaskState* state;
    int tile_begin;
    int tile_end;
} HmxIm2Col3x3FastTask;

static void fill_im2col_activation_pack64_3x3s1p1_ic1_worker(void* data, int worker_index) {
    IC_WORKER_T0();
    HmxIm2Col3x3FastTask* task = (HmxIm2Col3x3FastTask*)data;
    HmxIm2Col3x3FastTaskState* state = task->state;
    for (int local_tile = task->tile_begin; local_tile < task->tile_end; ++local_tile) {
        fill_im2col_activation_pack64_3x3s1p1_ic1_one_tile(state->vtcm_activation, state->src,
                                                           state->p, state->tile_start, local_tile);
    }
    IC_WORKER_END(worker_index);
    worker_pool_synctoken_jobdone(&state->sync_ctx);
}

static void fill_im2col_activation_pack64_3x3s1p1_ic1_tiles(__fp16* vtcm_activation,
                                                            const uint8_t* src,
                                                            const Im2ColParameter* p,
                                                            int tile_start, int tile_count) {
    int task_count = (int)g_max_num_workers;
    if (task_count > tile_count) {
        task_count = tile_count;
    }
    if (task_count <= 1) {
        for (int local_tile = 0; local_tile < tile_count; ++local_tile) {
            fill_im2col_activation_pack64_3x3s1p1_ic1_one_tile(vtcm_activation, src, p, tile_start, local_tile);
        }
        return;
    }
    HmxIm2Col3x3FastTaskState state = {};
    state.vtcm_activation = vtcm_activation;
    state.src = src;
    state.p = p;
    state.tile_start = tile_start;
    HmxIm2Col3x3FastTask* tasks = WORKER_POOL_STACK_ALLOC(HmxIm2Col3x3FastTask, task_count);
    worker_pool_job_t job;
    job.fptr = fill_im2col_activation_pack64_3x3s1p1_ic1_worker;
    worker_pool_synctoken_init(&state.sync_ctx, task_count);
    for (int i = 0; i < task_count; ++i) {
        const int tile_begin = (int)((int64_t)i * tile_count / task_count);
        const int tile_end = (int)((int64_t)(i + 1) * tile_count / task_count);
        tasks[i].state = &state;
        tasks[i].tile_begin = tile_begin;
        tasks[i].tile_end = tile_end;
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&state.sync_ctx);
}

typedef struct {
    __fp16* vtcm_activation;
    const uint8_t* src;
    const Im2ColParameter* p;
    int tile_start;
    int tile_count;
    int kp;
    int batch;
    int ic_blocks;
    int plane;
    worker_synctoken_t sync_ctx;
} HmxIm2ColPack64TaskState;

typedef struct {
    HmxIm2ColPack64TaskState* state;
    int unit_start;
    int unit_end;
} HmxIm2ColPack64Task;

static void fill_im2col_activation_pack64_worker(void* data, int worker_index) {
    IC_WORKER_T0();
    HmxIm2ColPack64Task* task = (HmxIm2ColPack64Task*)data;
    HmxIm2ColPack64TaskState* state = task->state;
    if (state->p->packCUnit == 64 && state->p->kernelX == 1 && state->p->iw == 1 &&
        state->p->ow == 1 && state->p->strideY == 1 && state->p->dilateX == 1 && state->p->dilateY == 1 &&
        state->p->srcZeroInsert2 == 0) {
        fill_im2col_activation_pack64_1d_unit_range(state->vtcm_activation, state->src, state->p,
                                                    state->tile_start, state->tile_count, state->kp,
                                                    state->batch, state->ic_blocks, state->plane,
                                                    task->unit_start, task->unit_end);
    } else {
        fill_im2col_activation_pack64_unit_range(state->vtcm_activation, state->src, state->p,
                                                 state->tile_start, state->tile_count, state->kp,
                                                 state->batch, state->ic_blocks, state->plane,
                                                 task->unit_start, task->unit_end);
    }
    IC_WORKER_END(worker_index);
    worker_pool_synctoken_jobdone(&state->sync_ctx);
}

static void fill_im2col_activation_pack64_tiles(__fp16* vtcm_activation, const uint8_t* src,
                                                const Im2ColParameter* p,
                                                int tile_start, int tile_count, int kp, int batch,
                                                int ic_blocks, int plane) {
    if (use_pack64_3x3s1p1_ic1_fast(p, kp, batch, ic_blocks, plane)) {
        fill_im2col_activation_pack64_3x3s1p1_ic1_tiles(vtcm_activation, src, p, tile_start, tile_count);
        return;
    }
    if (use_pack64_3x3s1p1_fast(p, kp, batch, ic_blocks, plane)) {
        fill_im2col_activation_pack64_3x3s1p1_tiles(vtcm_activation, src, p, tile_start, tile_count, ic_blocks);
        return;
    }
    const int kernel_count = p->kernelX * p->kernelY;
    const int pairs_per_kernel = (ic_blocks + 1) / 2;
    const int pair_count = kernel_count * pairs_per_kernel;
    const int unit_count = tile_count * pair_count;
    int task_count = 1;
    if (unit_count >= 9 && g_max_num_workers > 1) {
        task_count = (int)g_max_num_workers;
        if (task_count > unit_count) {
            task_count = unit_count;
        }
    }
    if (task_count <= 1) {
        if (p->packCUnit == 64 && p->kernelX == 1 && p->iw == 1 &&
            p->ow == 1 && p->strideY == 1 && p->dilateX == 1 && p->dilateY == 1 &&
            p->srcZeroInsert2 == 0) {
            fill_im2col_activation_pack64_1d_unit_range(vtcm_activation, src, p, tile_start, tile_count,
                                                        kp, batch, ic_blocks, plane, 0, unit_count);
        } else {
            fill_im2col_activation_pack64_unit_range(vtcm_activation, src, p, tile_start, tile_count,
                                                     kp, batch, ic_blocks, plane, 0, unit_count);
        }
        return;
    }

    HmxIm2ColPack64TaskState state = {};
    state.vtcm_activation = vtcm_activation;
    state.src = src;
    state.p = p;
    state.tile_start = tile_start;
    state.tile_count = tile_count;
    state.kp = kp;
    state.batch = batch;
    state.ic_blocks = ic_blocks;
    state.plane = plane;

    HmxIm2ColPack64Task* tasks = WORKER_POOL_STACK_ALLOC(HmxIm2ColPack64Task, task_count);
    worker_pool_job_t job;
    job.fptr = fill_im2col_activation_pack64_worker;
    worker_pool_synctoken_init(&state.sync_ctx, task_count);
    for (int i = 0; i < task_count; ++i) {
        const int unit_start = (int)((int64_t)i * unit_count / task_count);
        const int unit_end = (int)((int64_t)(i + 1) * unit_count / task_count);
        tasks[i].state = &state;
        tasks[i].unit_start = unit_start;
        tasks[i].unit_end = unit_end;
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&state.sync_ctx);
}

// ---- Dense-K small-ic fill (Im2ColParameter.denseKSmallIc) ----
// NCHW fp16 staging, lane k = (ky*kernelX+kx)*ic + c (zero-padded to kp*32); 512B staging slack absorbs overreads.

// Valid lane range [iLo, iHi) of a stride-sX gather of len pixels starting at sx0.
static inline void dense_k_range(int sx0, int len, int sX, int iw, int* iLo, int* iHi) {
    int lo = 0;
    int hi = len;
    if (sx0 < 0) {
        lo = (sX == 2) ? ((-sx0 + 1) >> 1) : (-sx0);
    }
    const int d = iw - sx0; // first i with sx0 + i*sX >= iw is ceil(d/sX)
    if (d < len * sX) {
        hi = (sX == 2) ? ((d + 1) >> 1) : d;
        if (hi < 0) {
            hi = 0;
        }
        if (hi > len) {
            hi = len;
        }
    }
    *iLo = lo;
    *iHi = hi;
}

// Extract 64 stride-sX pixels from (w0:w1:w2) at byte offset offBytes, masked by q.
static inline HVX_Vector dense_k_extract64(HVX_Vector w0, HVX_Vector w1, HVX_Vector w2, int offBytes,
                                           int sX, HVX_VectorPred q, bool full) {
    HVX_Vector col;
    if (sX == 2) {
        const HVX_Vector x0 = Q6_V_valign_VVR(w1, w0, offBytes);
        const HVX_Vector x1 = Q6_V_valign_VVR(w2, w1, offBytes);
        const HVX_Vector d0 = Q6_Vh_vdeal_Vh(x0);           // lo = pixels 0..31
        const HVX_Vector d1 = Q6_Vh_vdeal_Vh(x1);           // lo = pixels 32..63
        const HVX_Vector d1r = Q6_V_valign_VVR(d1, d1, 64); // move lo into the upper half
        col = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), d0, d1r);
    } else {
        col = Q6_V_valign_VVR(w1, w0, offBytes);            // 64 contiguous pixels
    }
    return full ? col : Q6_V_vmux_QVV(q, col, Q6_V_vzero());
}

// Transpose 64x64 block and write two M-tiles (baseA: rows 0..31, baseB: rows 32..63).
static inline void dense_k_flush_block(__fp16* baseA, __fp16* baseB, HVX_Vector* v, int chunk, int kp) {
    hvx_transpose_64x64(v);
    const int kt0 = chunk * 2;
    const int kt1 = kt0 + 1;
    for (int j = 0; j < 32; ++j) {
        __fp16* tbase;
        int jj;
        if (j < 16) {
            tbase = baseA;
            jj = j;
        } else {
            tbase = baseB;
            jj = j - 16;
        }
        if (tbase == nullptr) {
            continue;
        }
        const HVX_VectorPair vp = Q6_W_vdeal_VVR(v[2 * j + 1], v[2 * j], 64);
        if (kt0 < kp) {
            vmem(tbase + (size_t)kt0 * 1024 + jj * 64) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        }
        if (kt1 < kp) {
            vmem(tbase + (size_t)kt1 * 1024 + jj * 64) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
        }
    }
}

// One 64-pixel block = two M-tiles (the second may be absent or partially valid).
static void fill_dense_k_one_block(__fp16* act, const __fp16* srcNchw, const Im2ColParameter* p,
                                   int tile_start, int tile_count, int local_block, int kp) {
    // v81: keep transpose scratch thread-local (L1); shared VTCM scratch causes intermittent stale lanes.
    _Alignas(128) HVX_Vector v[64];
    const int kx = p->kernelX;
    const int kyN = p->kernelY;
    const int ic = p->ic;
    const int ow = p->ow;
    const int iw = p->iw;
    const int ih = p->ih;
    const int sX = p->strideX;
    const int sY = p->strideY;
    const int totalM = p->oh * ow;
    const int tileA = local_block * 2;
    const bool hasB = (tileA + 1 < tile_count);
    const int m0 = (tile_start + tileA) * 32;
    int valid = totalM - m0;
    if (valid > 64) {
        valid = 64;
    }
    if (!hasB && valid > 32) {
        valid = 32;
    }
    __fp16* baseA = act + (size_t)tileA * kp * 1024;
    __fp16* baseB = hasB ? baseA + (size_t)kp * 1024 : nullptr;
    const HVX_Vector zero = Q6_V_vzero();
    if (valid <= 0) {
        memset(baseA, 0, (size_t)kp * 2048);
        if (baseB != nullptr) {
            memset(baseB, 0, (size_t)kp * 2048);
        }
        return;
    }
    const int oyA = m0 / ow;
    const int oxA = m0 - oyA * ow;
    int lenA = ow - oxA;
    if (lenA > valid) {
        lenA = valid;
    }
    const int lenB = valid - lenA; // second output row segment (host gates ow >= 64, so lenB <= ow)
    const int planeElems = p->destICStride;
    const int sxBaseA = oxA * sX - p->padX;
    const int syBaseA = oyA * sY - p->padY;
    const int syBaseB = (oyA + 1) * sY - p->padY;
    const int rotB = 128 - lenA * 2;

    HVX_VectorPred qA[8], qB[8];
    bool fullA[8], deadA[8], fullB[8], deadB[8];
    const HVX_VectorPred qAllOnes = Q6_Q_not_Q(Q6_Q_vsetq_R(0));
    for (int kxt = 0; kxt < kx; ++kxt) {
        int lo, hi;
        dense_k_range(sxBaseA + kxt * p->dilateX, lenA, sX, iw, &lo, &hi);
        fullA[kxt] = (lo == 0 && hi == 64 && lenA == 64);
        deadA[kxt] = (lo >= hi);
        // Q6_Q_vsetq_R wraps modulo 128, so hi == 64 (128 bytes) would produce an all-zero mask.
        const HVX_VectorPred qHiA = (hi >= 64) ? qAllOnes : Q6_Q_vsetq_R(hi * 2);
        qA[kxt] = Q6_Q_and_QQn(qHiA, Q6_Q_vsetq_R(lo * 2));
        dense_k_range(kxt * p->dilateX - p->padX, lenB, sX, iw, &lo, &hi);
        fullB[kxt] = (lo == 0 && hi == 64 && lenB == 64);
        deadB[kxt] = (lo >= hi);
        const HVX_VectorPred qHiB = (hi >= 64) ? qAllOnes : Q6_Q_vsetq_R(hi * 2);
        qB[kxt] = Q6_Q_and_QQn(qHiB, Q6_Q_vsetq_R(lo * 2));
    }
    // 32-element-aligned window base: off stays within [0, 126] bytes so every tap window
    // [off, off + 256) fits in the 384B (w0:w1:w2) span.
    const int alignA = sxBaseA & ~31;
    const int offA0 = (sxBaseA - alignA) * 2;
    const int alignB = (-p->padX) & ~31;
    const int offB0 = (0 - p->padX - alignB) * 2;

    // Lane order k = (ky*kx + kxt)*ic + c (MUST match reorderDenseKFp16WeightForHmx on the host):
    // loop ky -> kxt -> c. Per-(ky, c) window trios are cached in registers so the kxt-major lane
    // order still reuses loads. ic <= 4 is host-gated.
    int l = 0;
    int chunk = 0;
    for (int kyy = 0; kyy < kyN; ++kyy) {
        const int syA = syBaseA + kyy * p->dilateY;
        const bool okA = (syA >= 0 && syA < ih);
        const int syB = syBaseB + kyy * p->dilateY;
        const bool okB = lenB > 0 && syB >= 0 && syB < ih;
        const __fp16* rowA = okA ? srcNchw + (size_t)syA * iw + alignA : nullptr;
        const __fp16* rowB = okB ? srcNchw + (size_t)syB * iw + alignB : nullptr;
        HVX_Vector wA[4][3];
        HVX_Vector wB[4][3];
        for (int c = 0; c < ic; ++c) {
            if (okA) {
                const __fp16* base = rowA + (size_t)c * planeElems;
                wA[c][0] = vmemu((const HVX_Vector*)base);
                wA[c][1] = vmemu((const HVX_Vector*)(base + 64));
                wA[c][2] = vmemu((const HVX_Vector*)(base + 128));
            }
            if (okB) {
                const __fp16* base = rowB + (size_t)c * planeElems;
                wB[c][0] = vmemu((const HVX_Vector*)base);
                wB[c][1] = vmemu((const HVX_Vector*)(base + 64));
                wB[c][2] = vmemu((const HVX_Vector*)(base + 128));
            }
        }
        for (int kxt = 0; kxt < kx; ++kxt) {
            for (int c = 0; c < ic; ++c) {
                HVX_Vector col = zero;
                if (okA && !deadA[kxt]) {
                    col = dense_k_extract64(wA[c][0], wA[c][1], wA[c][2], offA0 + kxt * p->dilateX * 2,
                                            sX, qA[kxt], fullA[kxt]);
                }
                if (okB && !deadB[kxt]) {
                    // Rotate colB up by lenA lanes; its zero tail wraps into the low lanes.
                    const HVX_Vector colB =
                        dense_k_extract64(wB[c][0], wB[c][1], wB[c][2], offB0 + kxt * p->dilateX * 2,
                                          sX, qB[kxt], fullB[kxt]);
                    col = Q6_V_vor_VV(col, Q6_V_valign_VVR(colB, colB, rotB));
                }
                // Write lane l, THEN advance: flushing at l==64 would write v[64] out of bounds.
                v[l] = col;
                if (++l == 64) {
                    dense_k_flush_block(baseA, baseB, v, chunk++, kp);
                    l = 0;
                }
            }
        }
    }
    if (l > 0) {
        for (; l < 64; ++l) {
            v[l] = zero;
        }
        dense_k_flush_block(baseA, baseB, v, chunk, kp);
    }
}

typedef struct {
    __fp16* act;
    const __fp16* src;
    const Im2ColParameter* p;
    int tile_start;
    int tile_count;
    int kp;
    worker_synctoken_t sync_ctx;
} DenseKFillState;

typedef struct {
    DenseKFillState* state;
    int block_begin;
    int block_end;
} DenseKFillTask;

static void fill_dense_k_worker(void* data, int worker_index) {
    IC_WORKER_T0();
    (void)worker_index;
    DenseKFillTask* task = (DenseKFillTask*)data;
    DenseKFillState* s = task->state;
    for (int b = task->block_begin; b < task->block_end; ++b) {
        fill_dense_k_one_block(s->act, s->src, s->p, s->tile_start, s->tile_count, b, s->kp);
    }
    IC_WORKER_END(worker_index);
    worker_pool_synctoken_jobdone(&s->sync_ctx);
}

static void fill_dense_k_activation_tiles(__fp16* act, const uint8_t* src, const Im2ColParameter* p,
                                          int tile_start, int tile_count, int kp) {
    DenseKFillState state = {};
    state.act = act;
    state.src = (const __fp16*)src;
    state.p = p;
    state.tile_start = tile_start;
    state.tile_count = tile_count;
    state.kp = kp;
    const int block_count = (tile_count + 1) / 2;
    int task_count = (int)g_max_num_workers;
    if (task_count > block_count) {
        task_count = block_count;
    }
    if (task_count <= 1) {
        for (int b = 0; b < block_count; ++b) {
            fill_dense_k_one_block(act, state.src, p, tile_start, tile_count, b, kp);
        }
        return;
    }
    DenseKFillTask* tasks = WORKER_POOL_STACK_ALLOC(DenseKFillTask, task_count);
    worker_pool_job_t job;
    job.fptr = fill_dense_k_worker;
    worker_pool_synctoken_init(&state.sync_ctx, task_count);
    for (int i = 0; i < task_count; ++i) {
        tasks[i].state = &state;
        tasks[i].block_begin = (int)((int64_t)i * block_count / task_count);
        tasks[i].block_end = (int)((int64_t)(i + 1) * block_count / task_count);
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&state.sync_ctx);
}

static void fill_im2col_activation_tiles(__fp16* vtcm_activation, const uint8_t* src,
                                         const Im2ColParameter* p,
                                         int tile_start, int tile_count, int kp, int batch) {
    if (p->denseKSmallIc) {
        fill_dense_k_activation_tiles(vtcm_activation, src, p, tile_start, tile_count, kp);
        return;
    }
    const size_t tile_elems = (size_t)kp * 1024;
    const int ic_blocks = (p->ic + 31) / 32;
    const int totalM = batch * p->oh * p->ow;
    const int plane = p->oh * p->ow;
    if (p->packCUnit == 64 && p->kernelX == 1 && p->kernelY == 1 &&
        p->dilateX == 1 && p->dilateY == 1 && kp == ic_blocks) {
        fill_im2col_activation_1x1_pack64_tiles(vtcm_activation, src, p, tile_start, tile_count, kp, batch);
        return;
    }
    if (p->packCUnit == 64 && p->srcZeroInsert2 == 0 && ic_blocks == 1 && kp == p->kernelX * p->kernelY) {
        if (kp >= 9 && g_max_num_workers > 1) {
            fill_im2col_activation_pack64_tiles(vtcm_activation, src, p, tile_start, tile_count, kp, batch,
                                                ic_blocks, plane);
        } else {
            fill_im2col_activation_pack64_ic1_tiles(vtcm_activation, src, p, tile_start, tile_count, kp, batch);
        }
        return;
    }
    if (p->packCUnit == 64 && kp == p->kernelX * p->kernelY * ic_blocks) {
        fill_im2col_activation_pack64_tiles(vtcm_activation, src, p, tile_start, tile_count, kp, batch,
                                            ic_blocks, plane);
        return;
    }
    int task_count = 1;
    if (kp >= 9 && g_max_num_workers > 1) {
        task_count = (int)g_max_num_workers;
        if (task_count > kp) {
            task_count = kp;
        }
    }
    if (task_count > 1) {
        HmxIm2ColFillTaskState state = {};
        state.vtcm_activation = vtcm_activation;
        state.src = src;
        state.p = p;
        state.tile_elems = tile_elems;
        state.tile_start = tile_start;
        state.tile_count = tile_count;
        state.totalM = totalM;
        state.kp = kp;
        state.ic_blocks = ic_blocks;
        state.plane = plane;

        HmxIm2ColFillTask* tasks = WORKER_POOL_STACK_ALLOC(HmxIm2ColFillTask, task_count);
        worker_pool_job_t job;
        job.fptr = fill_im2col_activation_worker;
        worker_pool_synctoken_init(&state.sync_ctx, task_count);
        const int kk_per_task = (kp + task_count - 1) / task_count;
        for (int i = 0; i < task_count; ++i) {
            const int kk_start = i * kk_per_task;
            int kk_end = kk_start + kk_per_task;
            if (kk_end > kp) {
                kk_end = kp;
            }
            tasks[i].state = &state;
            tasks[i].kk_start = kk_start;
            tasks[i].kk_end = kk_end;
            job.dptr = tasks + i;
            worker_pool_submit(NULL, job);
        }
        worker_pool_synctoken_wait(&state.sync_ctx);
        return;
    }
    for (int local_tile = 0; local_tile < tile_count; ++local_tile) {
        __fp16* tile_base = vtcm_activation + (size_t)local_tile * tile_elems;
        const int tileStart = (tile_start + local_tile) * 32;
        int validCount = totalM - tileStart;
        if (validCount > 32) {
            validCount = 32;
        }
        if (validCount <= 0) {
            continue;
        }

        fill_im2col_activation_kk_range(tile_base, src, p, tileStart, validCount, kp, 0, kp, ic_blocks, plane);
    }
}

void hmx_im2col_fill_activation_tiles(__fp16* vtcm_activation, const uint8_t* src,
                                      const Im2ColParameter* p,
                                      int tile_start, int tile_count, int kp, int batch) {
    fill_im2col_activation_tiles(vtcm_activation, src, p, tile_start, tile_count, kp, batch);
}

static void fill_weight_tiles_fp16(__fp16* vtcm_weight, const __fp16* src_weight, const HmxIm2ColConvParam* params,
                                   int oy_start, int oy_end, int kp) {
    (void)params;
    const int kernel_block_size = 32 * 32;
    const size_t tileSize = (size_t)kp * kernel_block_size;
    const int tileCount = oy_end - oy_start;
    const size_t bytesPerTile = tileSize * sizeof(__fp16);
    if (tileCount <= 0 || bytesPerTile == 0) {
        return;
    }

    if (bytesPerTile < 1024 || bytesPerTile >= (1u << 24)) {
        for (int oy = oy_start; oy < oy_end; ++oy) {
            const int local_oy = oy - oy_start;
            memcpy(vtcm_weight + (size_t)local_oy * tileSize, src_weight + (size_t)oy * tileSize, bytesPerTile);
        }
        return;
    }

    static const int kMaxWeightDmaDescs = 64;
    _Alignas(64) dma_desc_1d_t descs[kMaxWeightDmaDescs];
    for (int base = 0; base < tileCount; base += kMaxWeightDmaDescs) {
        int count = tileCount - base;
        if (count > kMaxWeightDmaDescs) {
            count = kMaxWeightDmaDescs;
        }
        for (int i = 0; i < count; ++i) {
            const int tile = base + i;
            memset(&descs[i], 0, sizeof(descs[i]));
            descs[i].next = (i + 1 < count) ? (uint32_t)&descs[i + 1] : 0;
            descs[i].length = (uint32_t)bytesPerTile;
            descs[i].type = DMA_DESC_TYPE_1D;
            descs[i].src_bypass = 1;
            descs[i].dst_bypass = 1;
            descs[i].ordered = 1;
            descs[i].dstate = DMA_DESC_DSTATE_PENDING;
            descs[i].src = (uint32_t)(src_weight + (size_t)(oy_start + tile) * tileSize);
            descs[i].dst = (uint32_t)(vtcm_weight + (size_t)tile * tileSize);
        }
        dma_wait_for_idle();
        dmstart(&descs[0]);
        dma_wait_for_idle();
    }
}

// HMX is a separate memory agent: HVX stores into VTCM need this fence before any mxmem read,
// or HMX intermittently sees stale bytes. Worker tiles are covered by their synctoken instead.
static inline void hmx_store_fence(void) {
    __sync_synchronize();
}

static inline int compute_store_tiles_fp16(uint8_t* dst, const uint8_t* bias,
                                           const HmxIm2ColConvParam* params, int M, int pack, int kp,
                                           int ox_start, int ox_end, int oy_start, int oy_end,
                                           __fp16* vtcm_activation, __fp16* vtcm_weight,
                                           __fp16* vtcm_output) {
    hmx_store_fence();
    for (int ox = ox_start; ox < ox_end; ++ox) {
        const int local_ox = ox - ox_start;
        __fp16* act_tile = vtcm_activation + (size_t)local_ox * kp * 1024;
        for (int oy = oy_start; oy < oy_end; ++oy) {
            const int local_oy = oy - oy_start;
            __fp16* weight_tile = vtcm_weight + (size_t)local_oy * kp * 1024;
            if (pack == 64 && oy + 1 < oy_end && ((oy * 32) & 63) == 0) {
                __fp16* weight_tile_next = vtcm_weight + (size_t)(local_oy + 1) * kp * 1024;
                __fp16* vtcm_output_next = vtcm_output + 1024;
                unsigned long long _tc = IC_T0();
                compute_hmx_tile_fp16(act_tile, weight_tile, kp, vtcm_output);
                compute_hmx_tile_fp16(act_tile, weight_tile_next, kp, vtcm_output_next);
                IC_ADD(2, _tc);
                const __fp16* biasPtr0 = bias ? ((const __fp16*)bias) + oy * 32 : nullptr;
                const __fp16* biasPtr1 = bias ? ((const __fp16*)bias) + (oy + 1) * 32 : nullptr;
                unsigned long long _ts = IC_T0();
                int storeRet = store_output_tile_pair_fp16(dst, vtcm_output, vtcm_output_next,
                                                           biasPtr0, biasPtr1, M, ox, oy,
                                                           params->relu, params->relu6,
                                                           params->outputBytes, params);
                IC_ADD(3, _ts);
                if (storeRet != AEE_SUCCESS) {
                    return storeRet;
                }
                ++oy;
                continue;
            }
            unsigned long long _tc = IC_T0();
            compute_hmx_tile_fp16(act_tile, weight_tile, kp, vtcm_output);
            IC_ADD(2, _tc);
            const __fp16* biasPtr = bias ? ((const __fp16*)bias) + oy * 32 : nullptr;
            unsigned long long _ts = IC_T0();
            int storeRet = store_output_tile_fp16(dst, vtcm_output, biasPtr, M, ox, oy, pack,
                                                  params->relu, params->relu6,
                                                  params->outputBytes, params);
            IC_ADD(3, _ts);
            if (storeRet != AEE_SUCCESS) {
                return storeRet;
            }
        }
    }
    return AEE_SUCCESS;
}

// ---- Crouton tap-window conv (DSP_CAP_CONV_CROUTON) ----
// Activations are staged once per (32-ch, 32-pos) crouton; HMX expands taps via windowed
// single-tile reads (address low bits = in-tile pixel offset). Virtual rows: pos = vr*SR + col,
// SR = roundUp(ow + 2*padX, 32); zero croutons past the end absorb window overrun.
#define CROUTON_ACT_CTRL (HMX_FP16_TILE_SIZE | 0x7FE)  // full tile: spatial mask 11111, channel stop 31
#define CROUTON_W_CTRL   (HMX_FP16_TILE_SIZE - 1)

static inline uint32_t crouton_act_off(uint32_t u) {
    return ((u >> 5) << 11) | ((u & 30) << 6) | ((u & 1) << 1);
}

// Build one crouton pair over virtual positions [b*32, b*32+32). SR % 32 == 0, so a crouton
// never straddles virtual rows.
static inline void crouton_build_one(__fp16* act, const uint8_t* srcStage, const Im2ColParameter* p, int SR,
                                     size_t planeEl, int ccp, int b) {
    __fp16* tile0 = act + (size_t)ccp * planeEl + (size_t)b * 1024;
    __fp16* tile1 = act + (size_t)(ccp + 1) * planeEl + (size_t)b * 1024;
    const int pos0 = b * 32;
    const int vr = pos0 / SR;
    const int iy = vr - p->padY;
    const int ixBase = pos0 - vr * SR - p->padX;
    const bool rowOk = iy >= 0 && iy < p->ih;
    // Group offset of the channel pair within the staged pack64 image (sy=sx=0 part).
    const int packIdx = (ccp * 32) / p->packCUnit;
    const int packInner = (ccp * 32) % p->packCUnit;
    const uint8_t* rowPix =
        rowOk ? srcStage + ((size_t)packIdx * p->srcZStep + (size_t)iy * p->srcYStep + packInner) * sizeof(__fp16)
              : nullptr;
    // Both-pixels-valid row pairs form one contiguous run: split into slow edges (per-pixel null
    // checks) and a branchless fast run.
    int rF0 = -ixBase;
    int rF1 = p->iw - 1 - ixBase;
    if (!rowOk) {
        rF0 = 32;
        rF1 = 32;
    }
    if (rF0 < 0) rF0 = 0;
    if (rF1 > 32) rF1 = 32;
    rF0 = (rF0 + 1) & ~1;  // even start, keep r pairs
    rF1 &= ~1;             // even end
    for (int r = 0; r < rF0; r += 2) {
        const int ix = ixBase + r;
        const uint8_t* s0 = (rowOk && ix >= 0 && ix < p->iw) ? rowPix + (size_t)ix * 128 : nullptr;
        const uint8_t* s1 = (rowOk && ix + 1 >= 0 && ix + 1 < p->iw) ? rowPix + (size_t)(ix + 1) * 128 : nullptr;
        store_pack64_im2col_row_pair(tile0, tile1, r, s0, s1);
    }
    if (rF1 > rF0) {  // non-empty run implies rowOk, so rowPix is non-null here
        const uint8_t* sp = rowPix + (size_t)(ixBase + rF0) * 128;
        for (int r = rF0; r < rF1; r += 2) {
            HVX_Vector v0 = vmem((const HVX_Vector*)sp);
            HVX_Vector v1 = vmem((const HVX_Vector*)(sp + 128));
            sp += 256;
            HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
            vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
            vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
        }
    }
    for (int r = (rF1 > rF0 ? rF1 : rF0); r < 32; r += 2) {
        const int ix = ixBase + r;
        const uint8_t* s0 = (rowOk && ix >= 0 && ix < p->iw) ? rowPix + (size_t)ix * 128 : nullptr;
        const uint8_t* s1 = (rowOk && ix + 1 >= 0 && ix + 1 < p->iw) ? rowPix + (size_t)(ix + 1) * 128 : nullptr;
        store_pack64_im2col_row_pair(tile0, tile1, r, s0, s1);
    }
}

struct CroutonBuildState {
    __fp16* act;
    const uint8_t* srcStage;
    const Im2ColParameter* p;
    int SR;
    int nBcCore;
    size_t planeEl;
    worker_synctoken_t sync_ctx;
};

struct CroutonBuildTask {
    CroutonBuildState* state;
    int unit_start;
    int unit_end;
};

static void crouton_build_worker(void* dptr, int worker_index) {
    IC_WORKER_T0();
    CroutonBuildTask* task = (CroutonBuildTask*)dptr;
    CroutonBuildState* st = task->state;
    for (int u = task->unit_start; u < task->unit_end; ++u) {
        crouton_build_one(st->act, st->srcStage, st->p, st->SR, st->planeEl, (u / st->nBcCore) * 2,
                          u % st->nBcCore);
    }
    IC_WORKER_END(worker_index);
    worker_pool_synctoken_jobdone(&st->sync_ctx);
}

// One output pos tile: 32 positions x 32 oc, covering virtual cols [col0, col0+32) of row vr.
// Each pixel writes a 64B half of its pack64 line: even rt the low half, odd rt the high half.
static inline void crouton_store_tile(uint8_t* dst, const __fp16* outTile, const __fp16* biasRt, int rt, int M,
                                      int vr, int ow, int col0, int rStart, int rEnd, int relu, int relu6) {
    // vmem truncates to the 128B line: for odd rt (biasRt 64B-misaligned) load the aligned line
    // and rotate the wanted 64B half down.
    HVX_Vector vBias = Q6_V_vzero();
    if (biasRt) {
        vBias = vmem((const HVX_Vector*)((uintptr_t)biasRt & ~(uintptr_t)127));
        if (rt & 1) {
            vBias = Q6_V_valign_VVR(vBias, vBias, 64);
        }
    }
    const int hasBias = biasRt != nullptr;
    HVX_Vector vZero = Q6_V_vzero();
    const __fp16 relu6Value = (__fp16)6.0f;
    HVX_Vector vRelu6 = Q6_Vh_vsplat_R(*(const uint16_t*)&relu6Value);
    const int highHalf = rt & 1;
    const HVX_VectorPred qHalf = highHalf ? Q6_Q_not_Q(Q6_Q_vsetq_R(64)) : Q6_Q_vsetq_R(64);
    uint8_t* base = dst + (size_t)(rt >> 1) * M * 128;
    for (int r = rStart & ~1; r < rEnd; r += 2) {
        // Row pair r/2 lives at byte offset r*64; outTile is fp16*, so offset in bytes.
        HVX_Vector vd = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector*)((const uint8_t*)outTile + (size_t)r * 64)));
        HVX_Vector p0 = vd;
        HVX_Vector p1 = Q6_V_valign_VVR(vd, vd, 64);
        if (hasBias) {
            p0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(p0, vBias));
            p1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(p1, vBias));
        }
        if (relu || relu6) {
            p0 = Q6_Vhf_vmax_VhfVhf(p0, vZero);
            p1 = Q6_Vhf_vmax_VhfVhf(p1, vZero);
            if (relu6) {
                p0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(p0, vRelu6), vRelu6, p0);
                p1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(p1, vRelu6), vRelu6, p1);
            }
        }
        // highHalf writes the line's high 64B: rotate the pixel data up before the mux.
        HVX_Vector w0 = highHalf ? Q6_V_valign_VVR(p0, p0, 64) : p0;
        HVX_Vector w1 = highHalf ? Q6_V_valign_VVR(p1, p1, 64) : p1;
        if (r >= rStart) {
            uint8_t* line = base + (size_t)(vr * ow + col0 + r) * 128;
            HVX_Vector old = highHalf ? vmem((const HVX_Vector*)line) : vZero;
            vmem((HVX_Vector*)line) = Q6_V_vmux_QVV(qHalf, w0, old);
        }
        if (r + 1 >= rStart && r + 1 < rEnd) {
            uint8_t* line = base + (size_t)(vr * ow + col0 + r + 1) * 128;
            HVX_Vector old = highHalf ? vmem((const HVX_Vector*)line) : vZero;
            vmem((HVX_Vector*)line) = Q6_V_vmux_QVV(qHalf, w1, old);
        }
    }
}

static inline void crouton_hmx_tile(uint32_t base, const uint32_t* taps, int nTaps, int nCc,
                                    const __fp16* wRt, uint32_t planeBytes, __fp16* outBuf) {
    // "memory" clobbers keep the compiler from reordering these HMX side effects; the doubled
    // clracc absorbs the v81 idle-power-down wake drop (see compute_hmx_tile_fp16).
    asm volatile("mxclracc.hf" ::: "memory");
    asm volatile("mxclracc.hf" ::: "memory");
    for (int t = 0; t < nTaps; ++t) {
        const uint32_t rs = base + taps[t];
        const __fp16* w = wRt + (size_t)t * nCc * 1024;
        for (int cc = 0; cc < nCc; ++cc) {
            asm volatile("{ activation.hf = mxmem(%0, %1):single\n"
                         "  weight.hf = mxmem(%2, %3):single }"
                         ::"r"(rs + (uint32_t)cc * planeBytes), "r"(CROUTON_ACT_CTRL),
                           "r"((uint32_t)(uintptr_t)(w + (size_t)cc * 1024)), "r"(CROUTON_W_CTRL)
                         : "memory");
        }
    }
    // cvt+M8 consume, same form as the deep im2col path.
    hmx_consume_accumulator_fp16(outBuf);
}

// Two adjacent oc tiles stored as full 128B lines: vshuff interleaves into [pixel r | pixel r+1]
// full-channel lines, removing the RMW of the single-tile store.
static void crouton_store_tile_pair(uint8_t* dst, const __fp16* out0, const __fp16* out1,
                                           const __fp16* bias0, int grp, int M,
                                           int vr, int ow, int col0, int rStart, int rEnd, int relu,
                                           int relu6) {
    const int hasBias = bias0 != nullptr;
    HVX_Vector vBias = Q6_V_vzero();
    if (hasBias) {
        // One aligned 128B load covers both bias halves; requires a 128B-aligned bias base (a mere
        // 64B alignment would pull the previous tile's bias into the low half).
        vBias = vmem((const HVX_Vector*)((uintptr_t)bias0 & ~(uintptr_t)127));
    }
    HVX_Vector vZero = Q6_V_vzero();
    const __fp16 relu6Value = (__fp16)6.0f;
    HVX_Vector vRelu6 = Q6_Vh_vsplat_R(*(const uint16_t*)&relu6Value);
    uint8_t* base = dst + (size_t)grp * M * 128;
    for (int r = rStart & ~1; r < rEnd; r += 2) {
        HVX_Vector vA = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector*)((const uint8_t*)out0 + (size_t)r * 64)));
        HVX_Vector vB = Q6_Vh_vdeal_Vh(vmem((const HVX_Vector*)((const uint8_t*)out1 + (size_t)r * 64)));
        HVX_VectorPair lines = Q6_W_vshuff_VVR(vB, vA, 64);
        HVX_Vector l0 = Q6_V_lo_W(lines);
        HVX_Vector l1 = Q6_V_hi_W(lines);
        if (hasBias) {
            l0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(l0, vBias));
            l1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(l1, vBias));
        }
        if (relu || relu6) {
            l0 = Q6_Vhf_vmax_VhfVhf(l0, vZero);
            l1 = Q6_Vhf_vmax_VhfVhf(l1, vZero);
            if (relu6) {
                l0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(l0, vRelu6), vRelu6, l0);
                l1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(l1, vRelu6), vRelu6, l1);
            }
        }
        if (r >= rStart) {
            vmem((HVX_Vector*)(base + (size_t)(vr * ow + col0 + r) * 128)) = l0;
        }
        if (r + 1 >= rStart && r + 1 < rEnd) {
            vmem((HVX_Vector*)(base + (size_t)(vr * ow + col0 + r + 1) * 128)) = l1;
        }
    }
}

// Pipelined execution: the HMX queue thread runs an rt-pair chunk's mac chain into a ping-pong
// out buffer while the main thread stores the previous chunk, overlapping mxmem issue with store.
struct CroutonPipeState {
    uint32_t actBase;
    uint32_t planeBytes;
    const uint32_t* taps;
    int nTaps;
    int nCc;
    int nTiles;
    int nRt;
    const __fp16* wBase;
    size_t kpEl;
    __fp16* out[2];  // each nTiles * 2 tiles: [tile][rt-in-pair]
    __fp16* scales;
};

struct CroutonPipeJob {
    CroutonPipeState* state;
    int chunk;
};

// v81: a scale-table load back-to-back with the first macs was intermittently lost -- issue a
// sacrificial clracc and load the mxmem2 table twice (cheap, idempotent).
static inline void hmx_load_output_scales_safe(const void* scales) {
    asm volatile("mxclracc.hf" ::: "memory");
    hmx_set_output_scales(scales);
    hmx_set_output_scales(scales);
}

struct CroutonScalesJob {
    __fp16* scales;
};

static void crouton_scales_pre_cb(void* opaque) {
    hmx_load_output_scales_safe(((CroutonScalesJob*)opaque)->scales);
}

static void crouton_hmx_chunk_cb(void* opaque) {
    CroutonPipeJob* job = (CroutonPipeJob*)opaque;
    CroutonPipeState* st = job->state;
    const int k = job->chunk;
    if (k == 0) {
        // mxmem2 must be issued from the thread holding the HMX resource (the queue thread).
        hmx_load_output_scales_safe(st->scales);
    }
    const int rt = k * 2;
    const bool hasPair = rt + 1 < st->nRt;
    const __fp16* w0 = st->wBase + (size_t)rt * st->kpEl;
    __fp16* out = st->out[k & 1];
    unsigned long long _c_h = IC_T0();
    const int nTilesHmx = (st->nTiles + 1) & ~1;  // even tile count (defensive, see serial loop)
    for (int i = 0; i < nTilesHmx; ++i) {
        const uint32_t base = st->actBase + (uint32_t)i * HMX_FP16_TILE_SIZE;
        crouton_hmx_tile(base, st->taps, st->nTaps, st->nCc, w0, st->planeBytes, out + (size_t)i * 2048);
        if (hasPair) {
            crouton_hmx_tile(base, st->taps, st->nTaps, st->nCc, w0 + st->kpEl, st->planeBytes,
                             out + (size_t)i * 2048 + 1024);
        }
    }
    IC_ADD(2, _c_h);
}

// Store one finished chunk: out layout [tile][2 rt tiles], pixels m = vr*ow + col0 + r.
static inline void crouton_store_chunk(uint8_t* dst, const __fp16* out, const uint8_t* bias, int rt, bool hasPair,
                                       int nTiles, int SR, int ow, int M, int relu, int relu6) {
    const __fp16* bias0 = bias ? (const __fp16*)bias + (size_t)rt * 32 : nullptr;
    for (int i = 0; i < nTiles; ++i) {
        const int pos0 = i * 32;
        const int vr = pos0 / SR;
        const int col0 = pos0 - vr * SR;
        int rEnd = ow - col0;
        if (rEnd > 32) rEnd = 32;
        if (rEnd <= 0) {
            continue;
        }
        const __fp16* out0 = out + (size_t)i * 2048;
        if (hasPair) {
            crouton_store_tile_pair(dst, out0, out0 + 1024, bias0, rt >> 1, M, vr, ow, col0, 0, rEnd,
                                    relu, relu6);
        } else {
            crouton_store_tile(dst, out0, bias0, rt, M, vr, ow, col0, 0, rEnd, relu, relu6);
        }
    }
}

static int hmx_conv_crouton_fp16(uint8_t* dst, const uint8_t* src, const uint8_t* weight, const uint8_t* bias,
                                 const HmxIm2ColConvParam* params) {
    unsigned long long _c_total = IC_T0();
    const Im2ColParameter* p = &params->im2col;
    if (p->packCUnit != 64 || params->batch != 1 || p->icup4 % 32 != 0) {
        return AEE_EBADPARM;
    }
    const int oc = params->oc;
    const int oh = p->oh, ow = p->ow;
    const int padX = p->padX;
    const int KX = p->kernelX, KY = p->kernelY;  // odd, same-pad; host-gated (1xN / Nx1 allowed)
    const int nTaps = KX * KY;
    if (nTaps > 49) {
        return AEE_EBADPARM;  // taps[] below is sized 49; host gates KX,KY <= 7, this guards skew
    }
    const int nCc = p->icup4 / 32;
    const int nCcPad = (nCc + 1) & ~1;  // build works on channel-plane pairs; the pad plane is never read
    const int nRt = (oc + 31) / 32;
    const int SR = (ow + 2 * padX + 31) & ~31;
    const int nTiles = oh * SR / 32;                       // output pos tiles
    // Defensive: round the built-crouton count up to even (the extra one is an out-of-range
    // virtual row, built all-zero).
    const int nBcAct = ((oh + KY - 1) * SR / 32 + 1) & ~1;  // croutons holding real input rows
    int nBc = nBcAct + (KY + 31) / 32 + 1;                  // + zero slack for overrun window reads
    nBc = (nBc + 1) & ~1;                                   // keep the crouton count even
    const size_t planeEl = (size_t)nBc * 1024;
    const int kp = nTaps * nCc;
    const int M = oh * ow;

    int npChunk = params->np > 0 ? params->np : nRt;
    if (npChunk > nRt) npChunk = nRt;
    if (npChunk < 1) npChunk = 1;

    // Whole pack64 source image staged to VTCM: per-pixel DDR loads dominated the build.
    const size_t srcBytes = (size_t)((p->icup4 + 63) / 64) * p->srcZStep * sizeof(int16_t);

    // The pipeline needs all weights resident and ping-pong out buffers for a full rt-pair chunk.
    const bool pipeOk = npChunk >= nRt && nRt >= 2 && hmx_queue_available();
    const int nTilesPad = (nTiles + 1) & ~1;  // + dummy tail tile for the even-count HMX quirk
    const size_t outBytes = pipeOk ? (size_t)2 * nTilesPad * 2 * HMX_FP16_TILE_SIZE : 2 * HMX_FP16_TILE_SIZE;

    uint8_t* vtcm_ptr = (uint8_t*)vtcm_manager_get_vtcm_base();
    __fp16* vtcm_weight = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, (size_t)npChunk * kp * 1024 * sizeof(int16_t));
    __fp16* vtcm_act = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, (size_t)nCcPad * planeEl * sizeof(int16_t));
    uint8_t* vtcm_src = (uint8_t*)vtcm_seq_alloc(&vtcm_ptr, srcBytes);
    // v81: the HMX acc store garbles rows >= 16 of long mac chains unless the out tile address
    // is 2KB-aligned; srcBytes is only 128B-aligned, so re-align explicitly.
    uint8_t* outRaw = vtcm_seq_alloc(&vtcm_ptr, outBytes + 2048);
    __fp16* vtcm_output = (__fp16*)(((uintptr_t)outRaw + 2047) & ~(uintptr_t)2047);
    // The mxmem2 scale/bias table requires 256B alignment; misaligned tables make the HMX apply
    // garbage scales/biases.
    uint8_t* scalesRaw = vtcm_seq_alloc(&vtcm_ptr, 256 + 256);
    __fp16* vtcm_scales = (__fp16*)(((uintptr_t)scalesRaw + 255) & ~(uintptr_t)255);

    // The desc must stay alive in this frame until dma_wait_for_idle: the engine re-reads it.
    _Alignas(64) dma_desc_1d_t src_desc;
    memset(&src_desc, 0, sizeof(src_desc));
    src_desc.next = 0;
    src_desc.length = (uint32_t)srcBytes;
    src_desc.type = DMA_DESC_TYPE_1D;
    src_desc.src_bypass = 0;  // src may hold dirty L2 lines from the producing op / upload
    src_desc.dst_bypass = 1;
    src_desc.ordered = 1;
    src_desc.dstate = DMA_DESC_DSTATE_PENDING;
    src_desc.src = (uint32_t)(uintptr_t)src;
    src_desc.dst = (uint32_t)(uintptr_t)vtcm_src;
    unsigned long long _c_w = IC_T0();
    dma_wait_for_idle();
    dmstart(&src_desc);
    IC_ADD(1, _c_w);

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
    hmx_store_fence();  // table stores must be performed before the mxmem2 load
    if (pipeOk) {
        // HMX instructions (including the mxmem2 scale-table load) may only be issued by the
        // thread that enabled HMX execution; the queue thread does both inside the chunk jobs.
        hmx_queue_begin();  // queue thread takes the HMX resource + unit lock
        CroutonScalesJob scalesJob = {vtcm_scales};
        hmx_queue_task_t scalesTask;
        hmx_queue_execute_async(crouton_scales_pre_cb, &scalesJob, &scalesTask);
        hmx_queue_task_wait(&scalesTask);
    } else {
        hmx_manager_enable_execution();
        hmx_unit_acquire();
        hmx_load_output_scales_safe(vtcm_scales);
    }

    unsigned long long _c_b = IC_T0();
    // The build covers every row pair of the core croutons (null sources write zeros), so only
    // the trailing slack croutons that absorb overrunning window reads need zeroing. A full-region
    // memset costs ~50us on large activations and dominated the build phase.
    {
        const int nSlack = nBc - nBcAct;
        const HVX_Vector vZero = Q6_V_vzero();
        for (int cc = 0; cc < nCc; ++cc) {
            HVX_Vector* sp = (HVX_Vector*)(vtcm_act + (size_t)cc * planeEl + (size_t)nBcAct * 1024);
            for (int j = 0; j < nSlack * 16; ++j) {
                sp[j] = vZero;
            }
        }
    }
    dma_wait_for_idle();  // src staging lands before the build reads it
    // Overlap the weight DMA with the build (pipe path): descs must live in this frame until the
    // second dma_wait_for_idle. Falls back to the blocking fill when not DMA-able.
    _Alignas(64) dma_desc_1d_t w_descs[64];
    bool weightDmaInFlight = false;
    const size_t wTileBytes = (size_t)kp * 2048;
    if (pipeOk && nRt <= 64 && wTileBytes >= 1024 && wTileBytes < (1u << 24)) {
        for (int i = 0; i < nRt; ++i) {
            memset(&w_descs[i], 0, sizeof(w_descs[i]));
            w_descs[i].next = (i + 1 < nRt) ? (uint32_t)(uintptr_t)&w_descs[i + 1] : 0;
            w_descs[i].length = (uint32_t)wTileBytes;
            w_descs[i].type = DMA_DESC_TYPE_1D;
            w_descs[i].src_bypass = 1;
            w_descs[i].dst_bypass = 1;
            w_descs[i].ordered = 1;
            w_descs[i].dstate = DMA_DESC_DSTATE_PENDING;
            w_descs[i].src = (uint32_t)(uintptr_t)((const __fp16*)weight + (size_t)i * kp * 1024);
            w_descs[i].dst = (uint32_t)(uintptr_t)(vtcm_weight + (size_t)i * kp * 1024);
        }
        unsigned long long _c_wd = IC_T0();
        dmstart(&w_descs[0]);
        IC_ADD(1, _c_wd);
        weightDmaInFlight = true;
    }
    const int buildUnits = (nCcPad / 2) * nBcAct;
    int buildTasks = (buildUnits * 16 >= 512) ? (int)g_max_num_workers : 1;  // dispatch costs ~25us
    if (buildTasks > buildUnits) buildTasks = buildUnits;
    if (buildTasks <= 1) {
        for (int u = 0; u < buildUnits; ++u) {
            crouton_build_one(vtcm_act, vtcm_src, p, SR, planeEl, (u / nBcAct) * 2, u % nBcAct);
        }
    } else {
        CroutonBuildState bstate = {};
        bstate.act = vtcm_act;
        bstate.srcStage = vtcm_src;
        bstate.p = p;
        bstate.SR = SR;
        bstate.nBcCore = nBcAct;
        bstate.planeEl = planeEl;
        CroutonBuildTask* btasks = WORKER_POOL_STACK_ALLOC(CroutonBuildTask, buildTasks);
        worker_pool_job_t bjob;
        bjob.fptr = crouton_build_worker;
        worker_pool_synctoken_init(&bstate.sync_ctx, buildTasks);
        for (int t = 0; t < buildTasks; ++t) {
            btasks[t].state = &bstate;
            btasks[t].unit_start = (int)((int64_t)t * buildUnits / buildTasks);
            btasks[t].unit_end = (int)((int64_t)(t + 1) * buildUnits / buildTasks);
            bjob.dptr = btasks + t;
            worker_pool_submit(NULL, bjob);
        }
        worker_pool_synctoken_wait(&bstate.sync_ctx);
    }
    hmx_store_fence();  // act tiles (worker + slack stores) performed before HMX window reads

    IC_ADD(0, _c_b);
    uint32_t taps[49];
    for (int ky = 0; ky < KY; ++ky) {
        for (int kx = 0; kx < KX; ++kx) {
            taps[ky * KX + kx] = crouton_act_off((uint32_t)(ky * SR + kx));
        }
    }
    const uint32_t actBase = (uint32_t)(uintptr_t)vtcm_act;
    const uint32_t planeBytes = (uint32_t)(planeEl * sizeof(int16_t));

    if (pipeOk) {
        if (weightDmaInFlight) {
            dma_wait_for_idle();  // weight landed during the build
        } else {
            unsigned long long _c_w2 = IC_T0();
            fill_weight_tiles_fp16(vtcm_weight, (const __fp16*)weight, params, 0, nRt, kp);
            IC_ADD(1, _c_w2);
        }
        hmx_store_fence();  // weight stores performed before the queue thread issues HMX reads

        CroutonPipeState pst = {};
        pst.actBase = actBase;
        pst.planeBytes = planeBytes;
        pst.taps = taps;
        pst.nTaps = nTaps;
        pst.nCc = nCc;
        pst.nTiles = nTiles;
        pst.nRt = nRt;
        pst.wBase = vtcm_weight;
        pst.kpEl = (size_t)kp * 1024;
        pst.out[0] = vtcm_output;
        pst.out[1] = vtcm_output + (size_t)nTilesPad * 2048;
        pst.scales = vtcm_scales;
        const int nChunks = (nRt + 1) / 2;
        CroutonPipeJob jobs[2];
        hmx_queue_task_t tasks[2];
        for (int k = 0; k < nChunks; ++k) {
            jobs[k & 1].state = &pst;
            jobs[k & 1].chunk = k;
            hmx_queue_execute_async(crouton_hmx_chunk_cb, &jobs[k & 1], &tasks[k & 1]);
            if (k > 0) {
                unsigned long long _c_s = IC_T0();
                hmx_queue_task_wait(&tasks[(k - 1) & 1]);
                crouton_store_chunk(dst, pst.out[(k - 1) & 1], bias, (k - 1) * 2, (k - 1) * 2 + 1 < nRt,
                                    nTiles, SR, ow, M, params->relu, params->relu6);
                IC_ADD(3, _c_s);
            }
        }
        unsigned long long _c_s = IC_T0();
        hmx_queue_task_wait(&tasks[(nChunks - 1) & 1]);
        crouton_store_chunk(dst, pst.out[(nChunks - 1) & 1], bias, (nChunks - 1) * 2,
                            (nChunks - 1) * 2 + 1 < nRt, nTiles, SR, ow, M, params->relu, params->relu6);
        IC_ADD(3, _c_s);

        hmx_queue_end();
        IC_ADD(4, _c_total);
        return 0;
    }

    for (int rt0 = 0; rt0 < nRt; rt0 += npChunk) {
        const int rtEnd = (rt0 + npChunk < nRt) ? rt0 + npChunk : nRt;
        unsigned long long _c_w2 = IC_T0();
        fill_weight_tiles_fp16(vtcm_weight, (const __fp16*)weight, params, rt0, rtEnd, kp);
        hmx_store_fence();  // weight tile stores performed before HMX reads
        IC_ADD(1, _c_w2);
        for (int rt = rt0; rt < rtEnd;) {
            const bool hasPair = (rt & 1) == 0 && rt + 1 < rtEnd;
            // v81: per-rt "bias = mxmem2" re-arm produced garbage scaling; set scales once.
            const __fp16* wRt = vtcm_weight + (size_t)(rt - rt0) * kp * 1024;
            const __fp16* wRt1 = wRt + (size_t)kp * 1024;
            const __fp16* biasRt = bias ? (const __fp16*)bias + (size_t)rt * 32 : nullptr;
            const int nTilesHmx = (nTiles + 1) & ~1;  // even tile count (v81 quirk)
            for (int i = 0; i < nTilesHmx; ++i) {
                const uint32_t base = actBase + (uint32_t)i * HMX_FP16_TILE_SIZE;
                // Mac every tile including the dummy tail: keep the chain length even.
                unsigned long long _c_h = IC_T0();
                crouton_hmx_tile(base, taps, nTaps, nCc, wRt, planeBytes, vtcm_output);
                if (hasPair) {
                    crouton_hmx_tile(base, taps, nTaps, nCc, wRt1, planeBytes, vtcm_output + 1024);
                }
                IC_ADD(2, _c_h);
                const int pos0 = i * 32;
                const int vr = pos0 / SR;
                const int col0 = pos0 - vr * SR;
                // act pos already carries the pad offset (col = ix + padX), so acc row r is
                // exactly output pixel ox = col0 + r.
                int rStart = 0;
                int rEnd = ow - col0;
                if (rEnd > 32) rEnd = 32;
                if (rEnd <= rStart || vr >= oh) {
                    continue;  // pure slack / dummy tail tile: no real output pixel
                }
                unsigned long long _c_s = IC_T0();
                if (hasPair) {
                    crouton_store_tile_pair(dst, vtcm_output, vtcm_output + 1024, biasRt, rt >> 1, M,
                                            vr, ow, col0, rStart, rEnd, params->relu, params->relu6);
                } else {
                    crouton_store_tile(dst, vtcm_output, biasRt, rt, M, vr, ow, col0, rStart, rEnd,
                                       params->relu, params->relu6);
                }
                IC_ADD(3, _c_s);
            }
            rt += hasPair ? 2 : 1;
        }
    }

    hmx_unit_release();
    hmx_manager_disable_execution();

    IC_ADD(4, _c_total);
    return 0;
}

extern "C" {

int hmx_im2col_convolution_fp16(uint8_t *dst, const uint8_t *src, const uint8_t *weight, const uint8_t *bias,
                                const HmxIm2ColConvParam* params) {
    if (params->croutonMode) {
        return hmx_conv_crouton_fp16(dst, src, weight, bias, params);
    }
    unsigned long long _t_total = IC_T0();
    const Im2ColParameter* p = &params->im2col;
    if (p->denseKSmallIc && (p->ic <= 0 || p->ic > 4 || p->kernelX <= 0 || p->kernelX > 8)) {
        return AEE_EBADPARM;
    }
    const int batch = params->batch > 0 ? params->batch : 1;
    const int pack = p->packCUnit;
    const int M = batch * p->oh * p->ow;
    const int N = params->oc;
    const int kp = p->kernelCountUnit > 0 ? p->kernelCountUnit : (p->kernelX * p->kernelY * ((p->ic + 31) / 32));
    const int np = (N + 31) / 32;
    const int mp = (M + 31) / 32;

    int np_chunk = params->np > 0 ? params->np : 1;
    int mp_chunk = params->mp > 0 ? params->mp : 1;
    if (np_chunk > np) np_chunk = np;
    if (mp_chunk > mp) mp_chunk = mp;
    const size_t vtcm_needed = (size_t)(np_chunk + mp_chunk) * (size_t)kp * 1024 * sizeof(int16_t) +
                               (4096 + 2048) + (256 + 256);
    if (vtcm_needed > (size_t)vtcm_manager_get_vtcm_size()) {
        return AEE_ENOMEMORY;
    }
    const int ox_chunk_count = (mp + mp_chunk - 1) / mp_chunk;
    const int oy_chunk_count = (np + np_chunk - 1) / np_chunk;
    const int64_t activation_outer_cost = (int64_t)mp + (int64_t)ox_chunk_count * np;
    const int64_t weight_outer_cost = (int64_t)oy_chunk_count * mp + (int64_t)np;
    const bool reuse_activation = activation_outer_cost <= weight_outer_cost;

    uint8_t *vtcm_ptr = (uint8_t *)vtcm_manager_get_vtcm_base();
    __fp16* vtcm_weight = (__fp16 *)vtcm_seq_alloc(&vtcm_ptr, (size_t)np_chunk * kp * 1024 * sizeof(int16_t));
    __fp16* vtcm_activation = (__fp16 *)vtcm_seq_alloc(&vtcm_ptr, (size_t)mp_chunk * kp * 1024 * sizeof(int16_t));
    // v81: the HMX acc store needs a 2KB-aligned out tile (same quirk as the crouton path).
    uint8_t* outRawDeep = (uint8_t*)vtcm_seq_alloc(&vtcm_ptr, 4096 + 2048);
    __fp16* vtcm_output = (__fp16*)(((uintptr_t)outRawDeep + 2047) & ~(uintptr_t)2047);
    uint8_t* scalesRawDeep = (uint8_t*)vtcm_seq_alloc(&vtcm_ptr, 256 + 256);
    __fp16* vtcm_scales = (__fp16*)(((uintptr_t)scalesRawDeep + 255) & ~(uintptr_t)255);

    unsigned long long _t_setup = IC_T0();
    hmx_manager_enable_execution();
    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
    hmx_store_fence();  // table stores must be performed before the mxmem2 load
    hmx_unit_acquire();
    hmx_load_output_scales_safe(vtcm_scales);
    IC_ADD(5, _t_setup);

    if (reuse_activation && oy_chunk_count == 1) {
        // Weights never change across ox chunks: DMA them once.
        unsigned long long _tw = IC_T0();
        fill_weight_tiles_fp16(vtcm_weight, (const __fp16*)weight, params, 0, np, kp);
        IC_ADD(1, _tw);
        for (int ox_start = 0; ox_start < mp; ox_start += mp_chunk) {
            const int ox_end = (ox_start + mp_chunk > mp) ? mp : (ox_start + mp_chunk);
            unsigned long long _tf = IC_T0();
            fill_im2col_activation_tiles(vtcm_activation, src, p, ox_start, ox_end - ox_start, kp, batch);
            IC_ADD(0, _tf);
            int ret = compute_store_tiles_fp16(dst, bias, params, M, pack, kp, ox_start, ox_end,
                                               0, np, vtcm_activation, vtcm_weight, vtcm_output);
            if (ret != AEE_SUCCESS) {
                hmx_unit_release();
                hmx_manager_disable_execution();
                return ret;
            }
        }
    } else if (reuse_activation) {
        for (int ox_start = 0; ox_start < mp; ox_start += mp_chunk) {
            const int ox_end = (ox_start + mp_chunk > mp) ? mp : (ox_start + mp_chunk);
            unsigned long long _tf = IC_T0();
            fill_im2col_activation_tiles(vtcm_activation, src, p, ox_start, ox_end - ox_start, kp, batch);
            IC_ADD(0, _tf);
            for (int oy_start = 0; oy_start < np; oy_start += np_chunk) {
                const int oy_end = (oy_start + np_chunk > np) ? np : (oy_start + np_chunk);
                unsigned long long _tw = IC_T0();
                fill_weight_tiles_fp16(vtcm_weight, (const __fp16*)weight, params, oy_start, oy_end, kp);
                IC_ADD(1, _tw);
                int ret = compute_store_tiles_fp16(dst, bias, params, M, pack, kp, ox_start, ox_end,
                                                   oy_start, oy_end, vtcm_activation, vtcm_weight,
                                                   vtcm_output);
                if (ret != AEE_SUCCESS) {
                    hmx_unit_release();
                    hmx_manager_disable_execution();
                    return ret;
                }
            }
        }
    } else {
        for (int oy_start = 0; oy_start < np; oy_start += np_chunk) {
            const int oy_end = (oy_start + np_chunk > np) ? np : (oy_start + np_chunk);
            unsigned long long _tw = IC_T0();
            fill_weight_tiles_fp16(vtcm_weight, (const __fp16*)weight, params, oy_start, oy_end, kp);
            IC_ADD(1, _tw);

            for (int ox_start = 0; ox_start < mp; ox_start += mp_chunk) {
                const int ox_end = (ox_start + mp_chunk > mp) ? mp : (ox_start + mp_chunk);
                unsigned long long _tf = IC_T0();
                fill_im2col_activation_tiles(vtcm_activation, src, p, ox_start, ox_end - ox_start, kp, batch);
                IC_ADD(0, _tf);
                int ret = compute_store_tiles_fp16(dst, bias, params, M, pack, kp, ox_start, ox_end,
                                                   oy_start, oy_end, vtcm_activation, vtcm_weight,
                                                   vtcm_output);
                if (ret != AEE_SUCCESS) {
                    hmx_unit_release();
                    hmx_manager_disable_execution();
                    return ret;
                }
            }
        }
    }

    hmx_unit_release();
    hmx_manager_disable_execution();
    IC_ADD(4, _t_total);
    return 0;
}

AEEResult htp_ops_im2col_convolution_fp16(uint8_t* output, uint8_t* input, uint8_t* weight, uint8_t* bias,
                                          const HmxIm2ColConvParam* params) {
    return hmx_im2col_convolution_fp16(output, input, weight, bias, params);
}

int htp_ops_conv1x1_direct_fp16(uint8_t* output, uint8_t* input, uint8_t* weight, uint8_t* bias,
                                const HmxIm2ColConvParam* params) {
    return hmx_im2col_convolution_fp16(output, input, weight, bias, params);
}

} // extern "C"
