#include <AEEStdErr.h>
#include <HAP_farf.h>
#include <HAP_mem.h>
#include <math.h>
#include <qurt_memory.h>
#include <remote.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "dsp/hmx_mgr.h"
#include "dsp/hmx_utils.h"
#include "dsp/hvx_convert.h"
#include "dsp/hvx_math.h"
#include "dsp/hvx_utils.h"
#include "dsp/mmap_mgr.h"
#include "dsp/pwl.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"
#include "transpose_hvx.h"
#include "region_ops.h"

extern "C" {

AEEResult htp_ops_binary_blit(uint8_t* dst, const uint8_t* src0, const uint8_t* src1,
                              uint8_t* region, int32_t regionCount, int32_t bytes, int32_t opType);

static inline int32_t loop_read_int32(const uint8_t* ptr) {
  int32_t val;
  memcpy(&val, ptr, sizeof(int32_t));
  return val;
}

static inline _Float16 htp_ops_loop_binary_apply_fp16(_Float16 a, _Float16 b, int32_t opType) {
    switch (opType) {
        case 1: return a + b;
        case 2: return a - b;
        case 3: return a * b;
        case 11: {
            float v = (float)a - (float)b;
            return (_Float16)(v * v);
        }
        case 4: return a / b;
        case 5: return a > b ? a : b;
        case 6: return a < b ? a : b;
        case 7: {
            float a_f = (float)a;
            float b_f = (float)b;
            float sig_b = 1.0f / (1.0f + expf(-b_f));
            return (_Float16)(a_f * b_f * sig_b);
        }
        default: return a;
    }
}

static inline int32_t htp_ops_loop_binary_apply_int32(int32_t a, int32_t b, int32_t opType) {
    switch (opType) {
        case 1: return a + b;
        case 2: return a - b;
        case 3: return a * b;
        case 11: {
            int32_t v = a - b;
            return v * v;
        }
        default: return a;
    }
}

static inline HVX_Vector htp_ops_loop_binary_mul_silu_fp16_vec(HVX_Vector v0, HVX_Vector v1) {
  HVX_Vector silu_v1 = htp_ops_silu_pwl_fp16_vec(v1);
  return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, silu_v1));
}

static inline HVX_Vector htp_ops_loop_binary_apply_vec(HVX_Vector a, HVX_Vector b, int32_t opType) {
    switch (opType) {
        case 1:
            return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, b));
        case 2:
            return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a, b));
        case 3:
            return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b));
        case 11: {
            HVX_Vector sub = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a, b));
            return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sub, sub));
        }
        case 4: {
            HVX_Vector inv_b = hvx_my_inv_vhf(b);
            return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, inv_b));
        }
        case 5:
            return Q6_Vhf_vmax_VhfVhf(a, b);
        case 6:
            return Q6_Vhf_vmin_VhfVhf(a, b);
        case 7:
            return htp_ops_loop_binary_mul_silu_fp16_vec(a, b);
        default:
            return a;
    }
}

static inline bool htp_ops_loop_binary_row_fast_fp16(uint8_t* dstY, const uint8_t* src0Y,
                                                    const uint8_t* src1Y, const HtpOpsLoopParam* lp,
                                                    int32_t opType, int32_t bytes) {
    if (bytes != 2 || lp->dstStrideXYZ[2] != 2 || lp->sizeXYZ[2] <= 0) {
        return false;
    }
    const bool src0Contig = lp->src0StrideXYZ[2] == 2;
    const bool src1Contig = lp->src1StrideXYZ[2] == 2;
    const bool src0Scalar = lp->src0StrideXYZ[2] == 0;
    const bool src1Scalar = lp->src1StrideXYZ[2] == 0;
    if (!((src0Contig || src0Scalar) && (src1Contig || src1Scalar)) || (src0Scalar && src1Scalar)) {
        return false;
    }

    const int size = lp->sizeXYZ[2];
    const int vecElems = __HVX_LENGTH__ / (int)sizeof(__fp16);
    const int vecEnd = size & -vecElems;
    __fp16* dst = (__fp16*)dstY;
    const __fp16* src0 = (const __fp16*)src0Y;
    const __fp16* src1 = (const __fp16*)src1Y;
    int x = 0;

    if (src0Contig && src1Scalar) {
        const uint16_t scalarBits = *(const uint16_t*)src1;
        HVX_Vector v1 = Q6_Vh_vsplat_R(scalarBits);
        if (opType == 4) {
            v1 = hvx_my_inv_vhf(v1);
            for (; x < vecEnd; x += vecElems) {
                HVX_Vector v0 = vmemu((const HVX_Vector*)(src0 + x));
                HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, v1));
                vmemu((HVX_Vector*)(dst + x)) = vr;
            }
        } else {
            for (; x < vecEnd; x += vecElems) {
                HVX_Vector v0 = vmemu((const HVX_Vector*)(src0 + x));
                HVX_Vector vr = htp_ops_loop_binary_apply_vec(v0, v1, opType);
                vmemu((HVX_Vector*)(dst + x)) = vr;
            }
        }
        for (; x < size; ++x) {
            dst[x] = htp_ops_loop_binary_apply_fp16(src0[x], src1[0], opType);
        }
        return true;
    }

    if (src0Scalar && src1Contig) {
        const uint16_t scalarBits = *(const uint16_t*)src0;
        HVX_Vector v0 = Q6_Vh_vsplat_R(scalarBits);
        for (; x < vecEnd; x += vecElems) {
            HVX_Vector v1 = vmemu((const HVX_Vector*)(src1 + x));
            HVX_Vector vr = htp_ops_loop_binary_apply_vec(v0, v1, opType);
            vmemu((HVX_Vector*)(dst + x)) = vr;
        }
        for (; x < size; ++x) {
            dst[x] = htp_ops_loop_binary_apply_fp16(src0[0], src1[x], opType);
        }
        return true;
    }

    if (src0Contig && src1Contig) {
        for (; x < vecEnd; x += vecElems) {
            HVX_Vector v0 = vmemu((const HVX_Vector*)(src0 + x));
            HVX_Vector v1 = vmemu((const HVX_Vector*)(src1 + x));
            HVX_Vector vr = htp_ops_loop_binary_apply_vec(v0, v1, opType);
            vmemu((HVX_Vector*)(dst + x)) = vr;
        }
        for (; x < size; ++x) {
            dst[x] = htp_ops_loop_binary_apply_fp16(src0[x], src1[x], opType);
        }
        return true;
    }

    return false;
}

static inline void htp_ops_loop_binary_region(uint8_t* dstBase, const uint8_t* src0Base,
                                              const uint8_t* src1Base, const HtpOpsLoopParam* lp,
                                              int32_t opType, int32_t bytes, bool continuous,
                                              int optX, int optY, int optZ) {
    const int optXBytes = optX * bytes;
    if (continuous) {
        for (int z = 0; z < optZ; ++z) {
            const uint8_t* src0Z = src0Base + z * lp->src0StrideXYZ[0];
            const uint8_t* src1Z = src1Base + z * lp->src1StrideXYZ[0];
            uint8_t* dstZ = dstBase + z * lp->dstStrideXYZ[0];
            for (int y = 0; y < optY; ++y) {
                const uint8_t* src0Y = src0Z + y * lp->src0StrideXYZ[1];
                const uint8_t* src1Y = src1Z + y * lp->src1StrideXYZ[1];
                uint8_t* dstY = dstZ + y * lp->dstStrideXYZ[1];
                int x = 0;
                if (bytes == 2) {
                    const int vecBytes = __HVX_LENGTH__;
                    const int vecEndBytes = optXBytes & -vecBytes;
                    for (; x < vecEndBytes; x += vecBytes) {
                        HVX_Vector v0 = vmemu((const HVX_Vector*)(src0Y + x));
                        HVX_Vector v1 = vmemu((const HVX_Vector*)(src1Y + x));
                        vmemu((HVX_Vector*)(dstY + x)) = htp_ops_loop_binary_apply_vec(v0, v1, opType);
                    }
                }
                if (bytes == 2) {
                    __fp16* dstFp16 = (__fp16*)(dstY + x);
                    const __fp16* src0Fp16 = (const __fp16*)(src0Y + x);
                    const __fp16* src1Fp16 = (const __fp16*)(src1Y + x);
                    for (int i = 0; x + i * bytes < optXBytes; ++i) {
                        dstFp16[i] = htp_ops_loop_binary_apply_fp16(src0Fp16[i], src1Fp16[i], opType);
                    }
                } else if (bytes == 4) {
                    int32_t* dstI32 = (int32_t*)dstY;
                    const int32_t* src0I32 = (const int32_t*)src0Y;
                    const int32_t* src1I32 = (const int32_t*)src1Y;
                    for (int i = 0; i < optX; ++i) {
                        dstI32[i] = htp_ops_loop_binary_apply_int32(src0I32[i], src1I32[i], opType);
                    }
                } else {
                    for (; x < optXBytes; x += bytes) {
                        memcpy(dstY + x, src0Y + x, bytes);
                    }
                }
            }
        }
        return;
    }

    for (int z = 0; z < lp->sizeXYZ[0]; ++z) {
        const uint8_t* src0Z = src0Base + z * lp->src0StrideXYZ[0];
        const uint8_t* src1Z = src1Base + z * lp->src1StrideXYZ[0];
        uint8_t* dstZ = dstBase + z * lp->dstStrideXYZ[0];
        for (int y = 0; y < lp->sizeXYZ[1]; ++y) {
            const uint8_t* src0Y = src0Z + y * lp->src0StrideXYZ[1];
            const uint8_t* src1Y = src1Z + y * lp->src1StrideXYZ[1];
            uint8_t* dstY = dstZ + y * lp->dstStrideXYZ[1];
            if (htp_ops_loop_binary_row_fast_fp16(dstY, src0Y, src1Y, lp, opType, bytes)) {
                continue;
            }
            for (int x = 0; x < lp->sizeXYZ[2]; ++x) {
                const uint8_t* s0 = src0Y + x * lp->src0StrideXYZ[2];
                const uint8_t* s1 = src1Y + x * lp->src1StrideXYZ[2];
                uint8_t* d = dstY + x * lp->dstStrideXYZ[2];
                if (bytes == 2) {
                    *(__fp16*)d = htp_ops_loop_binary_apply_fp16(*(const __fp16*)s0, *(const __fp16*)s1, opType);
                } else if (bytes == 4) {
                    *(int32_t*)d = htp_ops_loop_binary_apply_int32(*(const int32_t*)s0, *(const int32_t*)s1, opType);
                } else {
                    memcpy(d, s0, bytes);
                }
            }
        }
    }
}

typedef struct {
    uint8_t* dst;
    uint8_t* src0;
    uint8_t* src1;
    uint8_t* iter0;
    uint8_t* iter1;
    uint8_t* iter2;
    const HtpOpsLoopParam* lp;
    int32_t opType;
    int32_t bytes;
    bool continuous;
    int optX;
    int optY;
    int optZ;
    worker_synctoken_t sync_ctx;
} HtpOpsLoopBinaryTaskState;

typedef struct {
    HtpOpsLoopBinaryTaskState* state;
    int begin;
    int end;
} HtpOpsLoopBinaryFixedTask;

static inline void htp_ops_loop_binary_run_iter(HtpOpsLoopBinaryTaskState* state, int iter) {
    const HtpOpsLoopParam* lp = state->lp;
    const uint8_t* srcIter0 = state->iter0;
    const uint8_t* srcIter1 = state->iter1;
    const uint8_t* srcIter2 = state->iter2;

    int32_t it0 = srcIter0 ? loop_read_int32(srcIter0 + iter * sizeof(int32_t)) : iter;
    int32_t it1 = srcIter1 ? loop_read_int32(srcIter1 + iter * sizeof(int32_t)) : iter;
    int32_t it2 = srcIter2 ? loop_read_int32(srcIter2 + iter * sizeof(int32_t)) : iter;

    int32_t outOff = (int32_t)it0 * lp->cmdSteps[0] + lp->cmdViewOffset[0];
    if (outOff < 0 || outOff >= lp->outputElementSize) {
        return;
    }
    int32_t in0Off = (int32_t)it1 * lp->cmdSteps[1] + lp->cmdViewOffset[1];
    if (in0Off < 0 || in0Off >= lp->input0Size) {
        return;
    }
    int32_t in1Off = (int32_t)it2 * lp->cmdSteps[2] + lp->cmdViewOffset[2];
    if (in1Off < 0 || in1Off >= lp->input1Size) {
        return;
    }

    uint8_t* dstBase = state->dst + (int64_t)outOff * state->bytes;
    const uint8_t* src0Base = state->src0 + (int64_t)in0Off * state->bytes;
    const uint8_t* src1Base = state->src1 + (int64_t)in1Off * state->bytes;
    htp_ops_loop_binary_region(dstBase, src0Base, src1Base, lp, state->opType, state->bytes,
                               state->continuous, state->optX, state->optY, state->optZ);
}

static void htp_ops_loop_binary_worker(void* data, int worker_index) {
    (void)worker_index;
    HtpOpsLoopBinaryFixedTask* task = (HtpOpsLoopBinaryFixedTask*)data;
    for (int iter = task->begin; iter < task->end; ++iter) {
        htp_ops_loop_binary_run_iter(task->state, iter);
    }
    worker_pool_synctoken_jobdone(&(task->state->sync_ctx));
}

static inline bool htp_ops_loop_binary_try_parallel(uint8_t* dst, uint8_t* src0, uint8_t* src1,
                                                    uint8_t* iter0, uint8_t* iter1, uint8_t* iter2,
                                                    const HtpOpsLoopParam* lp, int32_t opType,
                                                    int32_t bytes, bool continuous,
                                                    int optX, int optY, int optZ) {
    if (g_max_num_workers <= 1 || lp->loopNumber < 2 || optX <= 0 || optY <= 0 || optZ <= 0) {
        return false;
    }
    const int workPerIter = optX * optY * optZ;
    if (workPerIter <= 0 || (int64_t)workPerIter * lp->loopNumber < 4096) {
        return false;
    }
    int nTasks = (int)g_max_num_workers;
    if (nTasks > lp->loopNumber) {
        nTasks = lp->loopNumber;
    }
    if (nTasks <= 1) {
        return false;
    }

    HtpOpsLoopBinaryTaskState state = {};
    state.dst = dst;
    state.src0 = src0;
    state.src1 = src1;
    state.iter0 = iter0;
    state.iter1 = iter1;
    state.iter2 = iter2;
    state.lp = lp;
    state.opType = opType;
    state.bytes = bytes;
    state.continuous = continuous;
    state.optX = optX;
    state.optY = optY;
    state.optZ = optZ;

    worker_pool_job_t job;
    job.fptr = htp_ops_loop_binary_worker;
    HtpOpsLoopBinaryFixedTask* tasks = WORKER_POOL_STACK_ALLOC(HtpOpsLoopBinaryFixedTask, nTasks);
    worker_pool_synctoken_init(&(state.sync_ctx), nTasks);
    const int loopsPerTask = (lp->loopNumber + nTasks - 1) / nTasks;
    for (int i = 0; i < nTasks; ++i) {
        const int begin = i * loopsPerTask;
        int end = begin + loopsPerTask;
        if (end > lp->loopNumber) {
            end = lp->loopNumber;
        }
        tasks[i].state = &state;
        tasks[i].begin = begin;
        tasks[i].end = end;
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&(state.sync_ctx));
    return true;
}

static inline bool htp_ops_loop_check_element(int64_t baseOffset, int64_t extraBytes,
                                              int32_t bytes, int64_t elementSize) {
    if (bytes <= 0 || elementSize <= 0 || extraBytes % bytes != 0) {
        return false;
    }
    int64_t elementOffset = baseOffset + extraBytes / bytes;
    return elementOffset >= 0 && elementOffset < elementSize;
}

static inline float htp_ops_loop_reduce_sum2_f32(HVX_Vector acc0, HVX_Vector acc1) {
    HVX_Vector v = Q6_Vsf_vadd_VsfVsf(acc0, acc1);
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64)));
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32)));
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16)));
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8)));
    v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4)));
    union { HVX_Vector v; float f[32]; } u = { .v = v };
    return u.f[0];
}

static inline int htp_ops_loop_up_div(int v, int d) {
    return (v + d - 1) / d;
}

static inline HVX_Vector htp_ops_loop_hmx_load_row32(const uint8_t* src, int elems, bool canRead64) {
    if (canRead64) {
        return vmemu((const HVX_Vector*)src);
    }
    __fp16 tmp[64] __attribute__((aligned(128)));
    memset(tmp, 0, sizeof(tmp));
    memcpy(tmp, src, (size_t)elems * sizeof(__fp16));
    return vmem((const HVX_Vector*)tmp);
}

static inline void htp_ops_loop_hmx_pack_activation_k64(__fp16* dst, const uint8_t* src0Base,
                                                       const HtpOpsLoopParam* lp, int eBase,
                                                       int validRows) {
    __fp16* tile0 = dst;
    __fp16* tile1 = dst + 1024;
    if (validRows < 32) {
        memset(tile0, 0, 1024 * sizeof(__fp16));
        memset(tile1, 0, 1024 * sizeof(__fp16));
    }
    int r = 0;
    for (; r <= validRows - 2; r += 2) {
        const uint8_t* src0 = src0Base + (int64_t)(eBase + r) * lp->src0StrideXYZ[0];
        const uint8_t* src1 = src0Base + (int64_t)(eBase + r + 1) * lp->src0StrideXYZ[0];
        HVX_Vector v0 = vmemu((const HVX_Vector*)src0);
        HVX_Vector v1 = vmemu((const HVX_Vector*)src1);
        HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
        vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
    }
    if (r < validRows) {
        const uint8_t* src0 = src0Base + (int64_t)(eBase + r) * lp->src0StrideXYZ[0];
        HVX_Vector v0 = vmemu((const HVX_Vector*)src0);
        HVX_Vector v1 = Q6_V_vzero();
        HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
        vmem((HVX_Vector*)((uint8_t*)tile0 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        vmem((HVX_Vector*)((uint8_t*)tile1 + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
    }
}

static inline void htp_ops_loop_hmx_pack_activation_tile(__fp16* dst, const uint8_t* src0Base,
                                                        const HtpOpsLoopParam* lp, int K, int kt,
                                                        int eBase, int validRows) {
    __fp16* tile = dst + (size_t)kt * 1024;
    const int kBegin = kt * 32;
    int kRemain = K - kBegin;
    if (kRemain > 32) {
        kRemain = 32;
    }
    if (lp->src0StrideXYZ[1] == 2 && kRemain > 0) {
        if (validRows < 32 || kRemain < 32) {
            memset(tile, 0, 1024 * sizeof(__fp16));
        }
        const bool canRead64 = kBegin + 64 <= K;
        int r = 0;
        for (; r <= validRows - 2; r += 2) {
            const uint8_t* src0 = src0Base + (int64_t)(eBase + r) * lp->src0StrideXYZ[0] + kBegin * 2;
            const uint8_t* src1 = src0Base + (int64_t)(eBase + r + 1) * lp->src0StrideXYZ[0] + kBegin * 2;
            HVX_VectorPair vp = Q6_W_vdeal_VVR(htp_ops_loop_hmx_load_row32(src1, kRemain, canRead64),
                                                htp_ops_loop_hmx_load_row32(src0, kRemain, canRead64), 64);
            vmem((HVX_Vector*)((uint8_t*)tile + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        }
        if (r < validRows) {
            const uint8_t* src0 = src0Base + (int64_t)(eBase + r) * lp->src0StrideXYZ[0] + kBegin * 2;
            HVX_VectorPair vp = Q6_W_vdeal_VVR(Q6_V_vzero(), htp_ops_loop_hmx_load_row32(src0, kRemain, canRead64), 64);
            vmem((HVX_Vector*)((uint8_t*)tile + r * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        }
        return;
    }
    // Transposed activation (src0 = [K, E], E contiguous): load E-contiguous rows, transpose to
    // A-rows, pair-interleave into the HMX tile. Far cheaper than the scalar gather fallback.
    if (lp->src0StrideXYZ[0] == 2 && kRemain > 0 && validRows > 0) {
        if (validRows < 32 || kRemain < 32) {
            memset(tile, 0, 1024 * sizeof(__fp16));
        }
        const int E = lp->sizeXYZ[0];
        const bool canRead64 = (eBase + 64 <= E);
        HVX_Vector v[32];
        for (int k = 0; k < 32; ++k) {
            if (k < kRemain) {
                const uint8_t* srcK = src0Base + (int64_t)(kBegin + k) * lp->src0StrideXYZ[1] +
                                      (int64_t)eBase * lp->src0StrideXYZ[0];
                v[k] = htp_ops_loop_hmx_load_row32(srcK, validRows, canRead64);
            } else {
                v[k] = Q6_V_vzero();
            }
        }
        hvx_transpose_32x32(v);
        for (int m = 0; 2 * m < validRows; ++m) {
            HVX_Vector row1 = (2 * m + 1 < validRows) ? v[2 * m + 1] : Q6_V_vzero();
            HVX_VectorPair vp = Q6_W_vdeal_VVR(row1, v[2 * m], 64);
            vmem((HVX_Vector*)((uint8_t*)tile + m * 128)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        }
        return;
    }
    memset(tile, 0, 1024 * sizeof(__fp16));
    for (int r = 0; r < validRows; ++r) {
        const uint8_t* srcRow = src0Base + (int64_t)(eBase + r) * lp->src0StrideXYZ[0];
        for (int k = 0; k < kRemain; ++k) {
            const int dstIndex = (r / 2) * 64 + k * 2 + (r & 1);
            tile[dstIndex] = *(const __fp16*)(srcRow + (int64_t)(kBegin + k) * lp->src0StrideXYZ[1]);
        }
    }
}

// Fill byte offset r*64 of every K tile from one pair of activation rows (K-contiguous source):
// one sequential 128B load feeds the two adjacent K tiles of a row pair. Bit-identical output.
static inline void htp_ops_loop_hmx_pack_activation_row_pair(__fp16* dst, const uint8_t* src0Base,
                                                             const HtpOpsLoopParam* lp, int K, int kp, int eBase, int r,
                                                             int validRows) {
    const uint8_t* rowA = src0Base + (int64_t)(eBase + r) * lp->src0StrideXYZ[0];
    const uint8_t* rowB = (r + 1 < validRows) ? rowA + lp->src0StrideXYZ[0] : nullptr;
    const int nChunk = (K + 63) / 64;
    for (int c = 0; c < nChunk; ++c) {
        const int kBegin = c * 64;
        const int kAvail = K - kBegin;
        const int kt1 = 2 * c + 1;
        HVX_Vector vA0, vB0, vA1 = Q6_V_vzero(), vB1 = Q6_V_vzero();
        if (kAvail >= 64) {
            vA0 = htp_ops_loop_hmx_load_row32(rowA + kBegin * 2, 32, true);
            vB0 = rowB ? htp_ops_loop_hmx_load_row32(rowB + kBegin * 2, 32, true) : Q6_V_vzero();
            vA1 = Q6_V_vror_VR(vA0, 64);
            if (rowB) {
                vB1 = Q6_V_vror_VR(vB0, 64);
            }
        } else {
            // Tail chunk: never read past the row, let load_row32 zero-pad instead.
            const int e0 = kAvail < 32 ? kAvail : 32;
            vA0 = htp_ops_loop_hmx_load_row32(rowA + kBegin * 2, e0, false);
            vB0 = rowB ? htp_ops_loop_hmx_load_row32(rowB + kBegin * 2, e0, false) : Q6_V_vzero();
            if (kt1 < kp) {
                vA1 = htp_ops_loop_hmx_load_row32(rowA + (kBegin + 32) * 2, kAvail - 32, false);
                vB1 = rowB ? htp_ops_loop_hmx_load_row32(rowB + (kBegin + 32) * 2, kAvail - 32, false) : Q6_V_vzero();
            }
        }
        vmem((HVX_Vector*)((uint8_t*)(dst + (size_t)(2 * c) * 1024) + r * 64)) =
            Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_W_vdeal_VVR(vB0, vA0, 64)));
        if (kt1 < kp) {
            vmem((HVX_Vector*)((uint8_t*)(dst + (size_t)kt1 * 1024) + r * 64)) =
                Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_W_vdeal_VVR(vB1, vA1, 64)));
        }
    }
}

static inline void htp_ops_loop_hmx_pack_weight_tile(__fp16* dst, const uint8_t* src1Base,
                                                    const HtpOpsLoopParam* lp, int K, int N, int nt, int kt) {
    __fp16* tile = dst + ((size_t)nt * htp_ops_loop_up_div(K, 32) + kt) * 1024;
    memset(tile, 0, 1024 * sizeof(__fp16));
    int kBegin = kt * 32;
    int kRemain = K - kBegin;
    if (kRemain > 32) {
        kRemain = 32;
    }
    int nBegin = nt * 32;
    int nRemain = N - nBegin;
    if (nRemain > 32) {
        nRemain = 32;
    }
    if (lp->src1StrideXYZ[2] == 2 && kRemain > 0 && nRemain > 0) {
        if (kRemain < 32 || nRemain < 32) {
            memset(tile, 0, 1024 * sizeof(__fp16));
        }
        const bool canRead64 = nBegin + 64 <= N;
        for (int k = 0; k < kRemain; k += 2) {
            const uint8_t* src0 = src1Base + (int64_t)(kBegin + k) * lp->src1StrideXYZ[1] + nBegin * 2;
            HVX_Vector v0 = htp_ops_loop_hmx_load_row32(src0, nRemain, canRead64);
            HVX_Vector v1 = Q6_V_vzero();
            if (k + 1 < kRemain) {
                const uint8_t* src1 = src1Base + (int64_t)(kBegin + k + 1) * lp->src1StrideXYZ[1] + nBegin * 2;
                v1 = htp_ops_loop_hmx_load_row32(src1, nRemain, canRead64);
            }
            HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
            vmem((HVX_Vector*)((uint8_t*)tile + k * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
        }
        return;
    }
    for (int k = 0; k < kRemain; ++k) {
        const uint8_t* srcRow = src1Base + (int64_t)(kBegin + k) * lp->src1StrideXYZ[1];
        for (int c = 0; c < nRemain; ++c) {
            int dstIndex = (k / 2) * 64 + c * 2 + (k & 1);
            tile[dstIndex] = *(const __fp16*)(srcRow + (int64_t)(nBegin + c) * lp->src1StrideXYZ[2]);
        }
    }
}

// Fill byte offset k*64 of every N tile from one pair of weight rows (N-contiguous source):
// one sequential 128B load feeds the two adjacent N tiles of a row pair. Bit-identical output.
static inline void htp_ops_loop_hmx_pack_weight_row_pair(__fp16* dst, const uint8_t* src1Base,
                                                         const HtpOpsLoopParam* lp, int N, int kp, int np, int kt,
                                                         int k, int kRemain) {
    const uint8_t* rowA = src1Base + (int64_t)(kt * 32 + k) * lp->src1StrideXYZ[1];
    const uint8_t* rowB = (k + 1 < kRemain) ? rowA + lp->src1StrideXYZ[1] : nullptr;
    const int nChunk = (N + 63) / 64;
    for (int c = 0; c < nChunk; ++c) {
        const int nBegin = c * 64;
        const int nAvail = N - nBegin;
        const int nt1 = 2 * c + 1;
        HVX_Vector vA0, vB0, vA1 = Q6_V_vzero(), vB1 = Q6_V_vzero();
        if (nAvail >= 64) {
            vA0 = htp_ops_loop_hmx_load_row32(rowA + nBegin * 2, 32, true);
            vB0 = rowB ? htp_ops_loop_hmx_load_row32(rowB + nBegin * 2, 32, true) : Q6_V_vzero();
            vA1 = Q6_V_vror_VR(vA0, 64);
            if (rowB) {
                vB1 = Q6_V_vror_VR(vB0, 64);
            }
        } else {
            // Tail chunk: never read past the row, let load_row32 zero-pad instead.
            const int e0 = nAvail < 32 ? nAvail : 32;
            vA0 = htp_ops_loop_hmx_load_row32(rowA + nBegin * 2, e0, false);
            vB0 = rowB ? htp_ops_loop_hmx_load_row32(rowB + nBegin * 2, e0, false) : Q6_V_vzero();
            if (nt1 < np) {
                vA1 = htp_ops_loop_hmx_load_row32(rowA + (nBegin + 32) * 2, nAvail - 32, false);
                vB1 = rowB ? htp_ops_loop_hmx_load_row32(rowB + (nBegin + 32) * 2, nAvail - 32, false) : Q6_V_vzero();
            }
        }
        vmem((HVX_Vector*)((uint8_t*)(dst + (size_t)(2 * c) * kp * 1024 + (size_t)kt * 1024) + k * 64)) =
            Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_W_vdeal_VVR(vB0, vA0, 64)));
        if (nt1 < np) {
            vmem((HVX_Vector*)((uint8_t*)(dst + (size_t)nt1 * kp * 1024 + (size_t)kt * 1024) + k * 64)) =
                Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_W_vdeal_VVR(vB1, vA1, 64)));
        }
    }
}

// Pack the two 32-row tile sets covered by one 64-column load of an E-contiguous source: the same
// vectors rotated by 64B feed the second block (butterfly stages keep the halves independent).
static inline void htp_ops_loop_hmx_pack_activation_transposed_pair(__fp16* dst0, __fp16* dst1,
                                                                   const uint8_t* src0Base, const HtpOpsLoopParam* lp,
                                                                   int K, int kt, int eBase) {
    const int kBegin = kt * 32;
    int kRemain = K - kBegin;
    if (kRemain > 32) {
        kRemain = 32;
    }
    HVX_Vector lo32[32], hi32[32];
    for (int k = 0; k < 32; ++k) {
        if (k < kRemain) {
            const uint8_t* srcK =
                src0Base + (int64_t)(kBegin + k) * lp->src0StrideXYZ[1] + (int64_t)eBase * lp->src0StrideXYZ[0];
            const HVX_Vector raw = htp_ops_loop_hmx_load_row32(srcK, 32, true);
            lo32[k] = raw;
            hi32[k] = Q6_V_vror_VR(raw, 64);
        } else {
            lo32[k] = Q6_V_vzero();
            hi32[k] = Q6_V_vzero();
        }
    }
    hvx_transpose_32x32(lo32);
    hvx_transpose_32x32(hi32);
    for (int m = 0; m < 16; ++m) {
        vmem((HVX_Vector*)((uint8_t*)(dst0 + (size_t)kt * 1024) + m * 128)) =
            Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_W_vdeal_VVR(lo32[2 * m + 1], lo32[2 * m], 64)));
        vmem((HVX_Vector*)((uint8_t*)(dst1 + (size_t)kt * 1024) + m * 128)) =
            Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_W_vdeal_VVR(hi32[2 * m + 1], hi32[2 * m], 64)));
    }
}

// One 32x32 output tile. K accumulation is chunked at 32 tiles: v81 HMX deep chains longer than
// that can drop accumulator rows; splitting is mathematically identical.
static inline void htp_ops_loop_hmx_run_output_tile(const __fp16* vtcmActivation, const __fp16* vtcmWeight, int kp,
                                                    int nt, __fp16* vtcmOutput) {
    for (int kt0 = 0; kt0 < kp; kt0 += 32) {
        int tiles = kp - kt0;
        if (tiles > 32) {
            tiles = 32;
        }
        hmx_load_tiles_fp16(vtcmActivation + (size_t)kt0 * 1024,
                            vtcmWeight + (size_t)nt * kp * 1024 + (size_t)kt0 * 1024, tiles);
    }
    hmx_consume_accumulator_fp16(vtcmOutput);
}

// Store two adjacent 32-column output tiles as one 128B vector per row (vstu_variable's 64B path
// bounces through a stack memcpy). Requires a row-major dst and N - nt*32 >= 64.
static inline void htp_ops_loop_hmx_store_output_tile_pair(uint8_t* dstBase, const __fp16* out0, const __fp16* out1,
                                                           const HtpOpsLoopParam* lp, int eBase, int validRows,
                                                           int nt) {
    const int64_t colBytes = (int64_t)nt * 32 * lp->dstStrideXYZ[2];
    const HVX_Vector* s0 = (const HVX_Vector*)out0;
    const HVX_Vector* s1 = (const HVX_Vector*)out1;
    for (int r = 0; r < validRows; r += 2) {
        const HVX_Vector v0 = Q6_Vh_vdeal_Vh(*s0++);  // low 64B = row r, high = row r+1, columns [nt*32, +32)
        const HVX_Vector v1 = Q6_Vh_vdeal_Vh(*s1++);  // same two rows, columns [nt*32 + 32, +32)
        const HVX_VectorPair p = Q6_W_vdeal_VVR(v1, v0, 64);
        uint8_t* dst0 = dstBase + (int64_t)(eBase + r) * lp->dstStrideXYZ[0] + colBytes;
        vmemu((HVX_Vector*)dst0) = Q6_V_lo_W(p);
        if (r + 1 < validRows) {
            vmemu((HVX_Vector*)(dst0 + lp->dstStrideXYZ[0])) = Q6_V_hi_W(p);
        }
    }
}

static inline void htp_ops_loop_hmx_store_output_tile(uint8_t* dstBase, const __fp16* vtcmOutput,
                                                     const HtpOpsLoopParam* lp, int eBase,
                                                     int validRows, int N, int nt) {
    int nBegin = nt * 32;
    int nRemain = N - nBegin;
    if (nRemain > 32) {
        nRemain = 32;
    }
    if (lp->dstStrideXYZ[0] == N * 2 && lp->dstStrideXYZ[2] == 2) {
        const uint32_t rowBytes = (uint32_t)(nRemain * (int)sizeof(__fp16));
        const HVX_Vector* src = (const HVX_Vector*)vtcmOutput;
        int r = 0;
        for (; r <= validRows - 2; r += 2) {
            HVX_Vector v = Q6_Vh_vdeal_Vh(*src++);
            uint8_t* dst0 = dstBase + (int64_t)(eBase + r) * lp->dstStrideXYZ[0] + (int64_t)nBegin * lp->dstStrideXYZ[2];
            uint8_t* dst1 = dstBase + (int64_t)(eBase + r + 1) * lp->dstStrideXYZ[0] + (int64_t)nBegin * lp->dstStrideXYZ[2];
            vstu_variable(dst0, rowBytes, v);
            vstu_variable(dst1, rowBytes, Q6_V_valign_VVR(v, v, 64));
        }
        if (r < validRows) {
            HVX_Vector v = Q6_Vh_vdeal_Vh(*src++);
            uint8_t* dst0 = dstBase + (int64_t)(eBase + r) * lp->dstStrideXYZ[0] + (int64_t)nBegin * lp->dstStrideXYZ[2];
            vstu_variable(dst0, rowBytes, v);
        }
        return;
    }
    for (int r = 0; r < validRows; ++r) {
        uint8_t* dstRow = dstBase + (int64_t)(eBase + r) * lp->dstStrideXYZ[0];
        for (int c = 0; c < nRemain; ++c) {
            int srcIndex = (r / 2) * 64 + c * 2 + (r & 1);
            *(__fp16*)(dstRow + (int64_t)(nBegin + c) * lp->dstStrideXYZ[2]) = vtcmOutput[srcIndex];
        }
    }
}

// All output tiles of one 32-row activation block against the packed weight.
static inline void htp_ops_loop_hmx_run_eblock(uint8_t* dstBase, const __fp16* act, const __fp16* wt, int kp, int np,
                                              int N, const HtpOpsLoopParam* lp, int eBase, int validRows,
                                              __fp16* out0, __fp16* out1, bool pairStore) {
    for (int nt = 0; nt < np; ++nt) {
        if (pairStore && nt * 32 + 64 <= N) {
            htp_ops_loop_hmx_run_output_tile(act, wt, kp, nt, out0);
            htp_ops_loop_hmx_run_output_tile(act, wt, kp, nt + 1, out1);
            htp_ops_loop_hmx_store_output_tile_pair(dstBase, out0, out1, lp, eBase, validRows, nt);
            ++nt;
        } else {
            htp_ops_loop_hmx_run_output_tile(act, wt, kp, nt, out0);
            htp_ops_loop_hmx_store_output_tile(dstBase, out0, lp, eBase, validRows, N, nt);
        }
    }
}

static inline bool htp_ops_loop_matmul_hmx_general_eligible(const HtpOpsLoopParam* lp) {
    const int E = lp->sizeXYZ[0];
    const int K = lp->sizeXYZ[1];
    const int N = lp->sizeXYZ[2];
    if (E <= 0 || K <= 0 || N <= 0) {
        return false;
    }
    // Activation is either K-contiguous (src0 = [E,K]) or E-contiguous/transposed (src0 = [K,E]);
    // htp_ops_loop_hmx_pack_activation_tile handles both. Weight (src1) and dst stay N-contiguous.
    const bool src0Contig = (lp->src0StrideXYZ[1] == 2) || (lp->src0StrideXYZ[0] == 2);
    if (lp->dstStrideXYZ[2] != 2 || !src0Contig || lp->src1StrideXYZ[2] != 2) {
        return false;
    }
    // Both src0 strides must be non-negative: src0Last assumes (E-1, K-1) is the highest offset.
    if (lp->dstStrideXYZ[0] < 0 || lp->src0StrideXYZ[0] < 0 || lp->src0StrideXYZ[1] < 0 ||
        lp->src1StrideXYZ[1] < 0) {
        return false;
    }
    return (int64_t)E * K * N >= 32768;
}

static inline bool htp_ops_loop_matmul_hmx_small_eligible(const HtpOpsLoopParam* lp) {
    const int E = lp->sizeXYZ[0];
    const int K = lp->sizeXYZ[1];
    const int N = lp->sizeXYZ[2];
    if (E <= 0 || K != 64 || N <= 0 || N > 16) {
        return false;
    }
    if (lp->dstStrideXYZ[2] != 2 || lp->src0StrideXYZ[1] != 2 || lp->src0StrideXYZ[0] != K * 2 ||
        lp->src1StrideXYZ[2] != 2) {
        return false;
    }
    return lp->dstStrideXYZ[0] >= 0 && lp->src0StrideXYZ[0] >= 0 && lp->src1StrideXYZ[1] >= 0;
}

static inline bool htp_ops_loop_matmul_batch_hmx_prepare(const HtpOpsLoopParam* lp) {
    const int K = lp->sizeXYZ[1];
    const int N = lp->sizeXYZ[2];
    const bool preferHmxGeneral = ((K | N) & 31) != 0 || K == 32 || N == 32;
    // E-contiguous (transposed) activation: always prefer HMX -- the HVX fallback would do E*L
    // strided scalar reads.
    const bool transposedAct = (lp->src0StrideXYZ[0] == 2 && lp->src0StrideXYZ[1] != 2);
    return htp_ops_loop_matmul_hmx_small_eligible(lp) ||
           ((preferHmxGeneral || transposedAct) && htp_ops_loop_matmul_hmx_general_eligible(lp));
}

static inline bool htp_ops_loop_matmul_hmx_general(uint8_t* dstBase, const uint8_t* src0Base,
                                                   const uint8_t* src1Base, const HtpOpsLoopParam* lp,
                                                   int64_t outOff, int64_t in0Off, int64_t in1Off,
                                                   bool hmxPrepared) {
    const int E = lp->sizeXYZ[0];
    const int K = lp->sizeXYZ[1];
    const int N = lp->sizeXYZ[2];
    if (!htp_ops_loop_matmul_hmx_general_eligible(lp)) {
       return false;
    }
    const int64_t dstLast = (int64_t)(E - 1) * lp->dstStrideXYZ[0] + (int64_t)(N - 1) * lp->dstStrideXYZ[2];
    const int64_t src0Last = (int64_t)(E - 1) * lp->src0StrideXYZ[0] + (int64_t)(K - 1) * lp->src0StrideXYZ[1];
    const int64_t src1Last = (int64_t)(K - 1) * lp->src1StrideXYZ[1] + (int64_t)(N - 1) * lp->src1StrideXYZ[2];
    if (!htp_ops_loop_check_element(outOff, dstLast, 2, lp->outputElementSize) ||
        !htp_ops_loop_check_element(in0Off, src0Last, 2, lp->input0Size) ||
        !htp_ops_loop_check_element(in1Off, src1Last, 2, lp->input1Size)) {
        return false;
    }

    const int kp = htp_ops_loop_up_div(K, 32);
    const int np = htp_ops_loop_up_div(N, 32);
    // The second tile set is only used when a full 64-row block fits. vtcm_seq_alloc clamps to the
    // base on overflow (never null), so budget explicitly and degrade pairAct -> single -> HVX.
    const size_t vtcmTotal = (size_t)vtcm_manager_get_vtcm_size();
    const size_t actBytes = (size_t)kp * 1024 * sizeof(__fp16);
    const size_t weightBytes = (size_t)np * kp * 1024 * sizeof(__fp16);
    const size_t fixedBytes = 1024 * sizeof(__fp16) * 2 + 256;  // output + output2 + scales
    bool pairAct = (lp->src0StrideXYZ[0] == 2 && lp->src0StrideXYZ[1] != 2) && (E >= 64);
    if (actBytes + weightBytes + fixedBytes + (pairAct ? actBytes : 0) > vtcmTotal) {
        pairAct = false;  // second activation buffer doesn't fit; the single-buffer path stays correct
    }
    if (actBytes + weightBytes + fixedBytes > vtcmTotal) {
        return false;  // even single-buffer HMX doesn't fit -> HVX fallback
    }
    uint8_t* vtcmPtr = (uint8_t*)vtcm_manager_get_vtcm_base();
    // vtcmActivation2 must stay adjacent to vtcmActivation: HMX activation loads need 2 KB
    // alignment and vtcm_seq_alloc only rounds to 128 B.
    __fp16* vtcmActivation = (__fp16*)vtcm_seq_alloc(&vtcmPtr, actBytes);
    __fp16* vtcmActivation2 = pairAct ? (__fp16*)vtcm_seq_alloc(&vtcmPtr, actBytes) : nullptr;
    __fp16* vtcmWeight = (__fp16*)vtcm_seq_alloc(&vtcmPtr, weightBytes);
    __fp16* vtcmOutput = (__fp16*)vtcm_seq_alloc(&vtcmPtr, 1024 * sizeof(__fp16));
    __fp16* vtcmOutput2 = (__fp16*)vtcm_seq_alloc(&vtcmPtr, 1024 * sizeof(__fp16));
    __fp16* vtcmScales = (__fp16*)vtcm_seq_alloc(&vtcmPtr, 256);
    if (vtcmActivation == nullptr || vtcmWeight == nullptr || vtcmOutput == nullptr || vtcmOutput2 == nullptr ||
        vtcmScales == nullptr) {
        return false;
    }

    if (!hmxPrepared) {
        hmx_manager_enable_execution();
        hmx_unit_acquire();
    }
    hmx_init_column_scales(vtcmScales, Q6_V_vsplat_R(0x3c00));
    hmx_set_output_scales(vtcmScales);

    if (lp->src1StrideXYZ[2] == 2) {
        // A K that is not a multiple of 32 leaves the tail tile's upper rows unwritten.
        if ((K & 31) != 0 || (N & 31) != 0) {
            memset(vtcmWeight, 0, (size_t)np * kp * 1024 * sizeof(__fp16));
        }
        for (int kt = 0; kt < kp; ++kt) {
            int kRemain = K - kt * 32;
            if (kRemain > 32) {
                kRemain = 32;
            }
            for (int k = 0; k < kRemain; k += 2) {
                htp_ops_loop_hmx_pack_weight_row_pair(vtcmWeight, src1Base, lp, N, kp, np, kt, k, kRemain);
            }
        }
    } else {
        for (int nt = 0; nt < np; ++nt) {
            for (int kt = 0; kt < kp; ++kt) {
                htp_ops_loop_hmx_pack_weight_tile(vtcmWeight, src1Base, lp, K, N, nt, kt);
            }
        }
    }

    const bool pairStore = (lp->dstStrideXYZ[0] == N * 2 && lp->dstStrideXYZ[2] == 2);
    for (int eBase = 0; eBase < E;) {
        const int validRows = (E - eBase < 32) ? E - eBase : 32;
        if (vtcmActivation2 != nullptr && eBase + 64 <= E) {
            for (int kt = 0; kt < kp; ++kt) {
                htp_ops_loop_hmx_pack_activation_transposed_pair(vtcmActivation, vtcmActivation2, src0Base, lp, K, kt,
                                                                eBase);
            }
            htp_ops_loop_hmx_run_eblock(dstBase, vtcmActivation, vtcmWeight, kp, np, N, lp, eBase, 32, vtcmOutput,
                                       vtcmOutput2, pairStore);
            htp_ops_loop_hmx_run_eblock(dstBase, vtcmActivation2, vtcmWeight, kp, np, N, lp, eBase + 32, 32, vtcmOutput,
                                       vtcmOutput2, pairStore);
            eBase += 64;
            continue;
        }
        if (lp->src0StrideXYZ[1] == 2) {
            if (validRows < 32) {
                memset(vtcmActivation, 0, (size_t)kp * 1024 * sizeof(__fp16));
            }
            for (int r = 0; r < validRows; r += 2) {
                htp_ops_loop_hmx_pack_activation_row_pair(vtcmActivation, src0Base, lp, K, kp, eBase, r, validRows);
            }
        } else {
            for (int kt = 0; kt < kp; ++kt) {
                htp_ops_loop_hmx_pack_activation_tile(vtcmActivation, src0Base, lp, K, kt, eBase, validRows);
            }
        }
        htp_ops_loop_hmx_run_eblock(dstBase, vtcmActivation, vtcmWeight, kp, np, N, lp, eBase, validRows, vtcmOutput,
                                   vtcmOutput2, pairStore);
        eBase += 32;
    }

    if (!hmxPrepared) {
        hmx_unit_release();
        hmx_manager_disable_execution();
    }
    return true;
}

static inline bool htp_ops_loop_matmul_hmx_small(uint8_t* dstBase, const uint8_t* src0Base,
                                                 const uint8_t* src1Base, const HtpOpsLoopParam* lp,
                                                 int64_t outOff, int64_t in0Off, int64_t in1Off,
                                                 bool hmxPrepared) {
    const int E = lp->sizeXYZ[0];
    const int K = lp->sizeXYZ[1];
    const int N = lp->sizeXYZ[2];
    if (!htp_ops_loop_matmul_hmx_small_eligible(lp)) {
        return false;
    }
    const int64_t dstLast = (int64_t)(E - 1) * lp->dstStrideXYZ[0] + (int64_t)(N - 1) * lp->dstStrideXYZ[2];
    const int64_t src0Last = (int64_t)(E - 1) * lp->src0StrideXYZ[0] + (int64_t)(K - 1) * lp->src0StrideXYZ[1];
    const int64_t src1Last = (int64_t)(K - 1) * lp->src1StrideXYZ[1] + (int64_t)(N - 1) * lp->src1StrideXYZ[2];
    if (!htp_ops_loop_check_element(outOff, dstLast, 2, lp->outputElementSize) ||
        !htp_ops_loop_check_element(in0Off, src0Last, 2, lp->input0Size) ||
        !htp_ops_loop_check_element(in1Off, src1Last, 2, lp->input1Size)) {
        return false;
    }

    const int kp = htp_ops_loop_up_div(K, 32);
    const int np = htp_ops_loop_up_div(N, 32);
    uint8_t* vtcmPtr = (uint8_t*)vtcm_manager_get_vtcm_base();
    __fp16* vtcmActivation = (__fp16*)vtcm_seq_alloc(&vtcmPtr, (size_t)kp * 1024 * sizeof(__fp16));
    __fp16* vtcmWeight = (__fp16*)vtcm_seq_alloc(&vtcmPtr, (size_t)np * kp * 1024 * sizeof(__fp16));
    __fp16* vtcmOutput = (__fp16*)vtcm_seq_alloc(&vtcmPtr, 1024 * sizeof(__fp16));
    __fp16* vtcmScales = (__fp16*)vtcm_seq_alloc(&vtcmPtr, 256);
    if (vtcmActivation == nullptr || vtcmWeight == nullptr || vtcmOutput == nullptr || vtcmScales == nullptr) {
        return false;
    }

    if (!hmxPrepared) {
        hmx_manager_enable_execution();
        hmx_unit_acquire();
    }
    hmx_init_column_scales(vtcmScales, Q6_V_vsplat_R(0x3c00));
    hmx_set_output_scales(vtcmScales);

    for (int nt = 0; nt < np; ++nt) {
        for (int kt = 0; kt < kp; ++kt) {
            htp_ops_loop_hmx_pack_weight_tile(vtcmWeight, src1Base, lp, K, N, nt, kt);
        }
    }

    for (int eBase = 0; eBase < E; eBase += 32) {
        int validRows = E - eBase;
        if (validRows > 32) {
            validRows = 32;
        }
        htp_ops_loop_hmx_pack_activation_k64(vtcmActivation, src0Base, lp, eBase, validRows);
        for (int nt = 0; nt < np; ++nt) {
            for (int kt = 0; kt < kp; ++kt) {
                hmx_load_tiles_fp16(vtcmActivation + (size_t)kt * 1024,
                                    vtcmWeight + ((size_t)nt * kp + kt) * 1024, 1);
            }
            hmx_consume_accumulator_fp16(vtcmOutput);
            htp_ops_loop_hmx_store_output_tile(dstBase, vtcmOutput, lp, eBase, validRows, N, nt);
        }
    }

    if (!hmxPrepared) {
        hmx_unit_release();
        hmx_manager_disable_execution();
    }
    return true;
}

typedef struct {
    uint8_t* dstBase;
    const uint8_t* src0Base;
    const uint8_t* src1Base;
    const HtpOpsLoopParam* lp;
    int L;
    int H;
    int eStart;
    int eEnd;
    worker_synctoken_t* sync_ctx;
} HtpOpsLoopMatmulHContigTask;

static inline void htp_ops_loop_matmul_fast_h_contiguous_range(uint8_t* dstBase, const uint8_t* src0Base,
                                                               const uint8_t* src1Base, const HtpOpsLoopParam* lp,
                                                               int L, int H, int eStart, int eEnd) {
    const int vecElems = __HVX_LENGTH__ / (int)sizeof(__fp16);
    for (int e = eStart; e < eEnd; ++e) {
        uint8_t* dstRow = dstBase + (int64_t)e * lp->dstStrideXYZ[0];
        const uint8_t* src0Row = src0Base + (int64_t)e * lp->src0StrideXYZ[0];
        int h = 0;
        for (; h + vecElems <= H; h += vecElems) {
            HVX_Vector acc = Q6_V_vzero();
            for (int l = 0; l < L; ++l) {
                const __fp16* aPtr = (const __fp16*)(src0Row + (int64_t)l * lp->src0StrideXYZ[1]);
                uint16_t aBits = *(const uint16_t*)aPtr;
                HVX_Vector aVec = Q6_Vh_vsplat_R(aBits);
                const uint8_t* bPtr = src1Base + (int64_t)l * lp->src1StrideXYZ[1] + (int64_t)h * lp->src1StrideXYZ[2];
                HVX_Vector bVec = vmemu((const HVX_Vector*)bPtr);
                HVX_Vector prod = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(aVec, bVec));
                acc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(acc, prod));
            }
            vmemu((HVX_Vector*)(dstRow + (int64_t)h * lp->dstStrideXYZ[2])) = acc;
        }
        for (; h < H; ++h) {
            float sum = 0.0f;
            for (int l = 0; l < L; ++l) {
                const int64_t src0Extra = (int64_t)e * lp->src0StrideXYZ[0] + (int64_t)l * lp->src0StrideXYZ[1];
                const int64_t src1Extra = (int64_t)l * lp->src1StrideXYZ[1] + (int64_t)h * lp->src1StrideXYZ[2];
                sum += (float)(*(const __fp16*)(src0Base + src0Extra)) *
                       (float)(*(const __fp16*)(src1Base + src1Extra));
            }
            *(__fp16*)(dstRow + (int64_t)h * lp->dstStrideXYZ[2]) = (__fp16)sum;
        }
    }
}

static void htp_ops_loop_matmul_fast_h_contiguous_worker(void* data, int worker_index) {
    (void)worker_index;
    HtpOpsLoopMatmulHContigTask* task = (HtpOpsLoopMatmulHContigTask*)data;
    htp_ops_loop_matmul_fast_h_contiguous_range(task->dstBase, task->src0Base, task->src1Base,
                                                task->lp, task->L, task->H, task->eStart, task->eEnd);
    worker_pool_synctoken_jobdone(task->sync_ctx);
}

static inline bool htp_ops_loop_matmul_fast_h_contiguous(uint8_t* dstBase, const uint8_t* src0Base,
                                                         const uint8_t* src1Base, const HtpOpsLoopParam* lp,
                                                         int64_t outOff, int64_t in0Off, int64_t in1Off) {
    const int E = lp->sizeXYZ[0];
    const int L = lp->sizeXYZ[1];
    const int H = lp->sizeXYZ[2];
    if (E <= 0 || L <= 0 || H <= 0 || lp->dstStrideXYZ[2] != 2 || lp->src1StrideXYZ[2] != 2) {
        return false;
    }
    if (lp->dstStrideXYZ[0] < 0 || lp->src0StrideXYZ[0] < 0 || lp->src0StrideXYZ[1] < 0 ||
        lp->src1StrideXYZ[1] < 0) {
        return false;
    }
    const int64_t dstLast = (int64_t)(E - 1) * lp->dstStrideXYZ[0] + (int64_t)(H - 1) * lp->dstStrideXYZ[2];
    const int64_t src0Last = (int64_t)(E - 1) * lp->src0StrideXYZ[0] + (int64_t)(L - 1) * lp->src0StrideXYZ[1];
    const int64_t src1Last = (int64_t)(L - 1) * lp->src1StrideXYZ[1] + (int64_t)(H - 1) * lp->src1StrideXYZ[2];
    if (!htp_ops_loop_check_element(outOff, dstLast, 2, lp->outputElementSize) ||
        !htp_ops_loop_check_element(in0Off, src0Last, 2, lp->input0Size) ||
        !htp_ops_loop_check_element(in1Off, src1Last, 2, lp->input1Size)) {
        return false;
    }

    const int64_t work = (int64_t)E * L * H;
    if (g_max_num_workers > 1 && E >= 8 && work >= 32768) {
        int nTasks = (int)g_max_num_workers;
        if (nTasks > E) {
            nTasks = E;
        }
        HtpOpsLoopMatmulHContigTask* tasks = WORKER_POOL_STACK_ALLOC(HtpOpsLoopMatmulHContigTask, nTasks);
        worker_synctoken_t sync_ctx;
        worker_pool_synctoken_init(&sync_ctx, nTasks);
        worker_pool_job_t job;
        job.fptr = htp_ops_loop_matmul_fast_h_contiguous_worker;
        const int rowsPerTask = (E + nTasks - 1) / nTasks;
        for (int i = 0; i < nTasks; ++i) {
            const int eStart = i * rowsPerTask;
            int eEnd = eStart + rowsPerTask;
            if (eEnd > E) {
                eEnd = E;
            }
            tasks[i].dstBase = dstBase;
            tasks[i].src0Base = src0Base;
            tasks[i].src1Base = src1Base;
            tasks[i].lp = lp;
            tasks[i].L = L;
            tasks[i].H = H;
            tasks[i].eStart = eStart;
            tasks[i].eEnd = eEnd;
            tasks[i].sync_ctx = &sync_ctx;
            job.dptr = tasks + i;
            worker_pool_submit(NULL, job);
        }
        worker_pool_synctoken_wait(&sync_ctx);
        return true;
    }
    htp_ops_loop_matmul_fast_h_contiguous_range(dstBase, src0Base, src1Base, lp, L, H, 0, E);
    return true;
}

static inline bool htp_ops_loop_matmul_fast_small_h(uint8_t* dstBase, const uint8_t* src0Base,
                                                    const uint8_t* src1Base, const HtpOpsLoopParam* lp,
                                                    int64_t outOff, int64_t in0Off, int64_t in1Off) {
    const int E = lp->sizeXYZ[0];
    const int L = lp->sizeXYZ[1];
    const int H = lp->sizeXYZ[2];
    const int vecElems = __HVX_LENGTH__ / (int)sizeof(__fp16);
    if (E <= 0 || L <= 0 || H <= 0 || H > 16 || lp->dstStrideXYZ[2] != 2 ||
        lp->src0StrideXYZ[1] != 2 || lp->src1StrideXYZ[2] != 2) {
        return false;
    }
    if (lp->dstStrideXYZ[0] < 0 || lp->src0StrideXYZ[0] < 0 || lp->src1StrideXYZ[1] < 0) {
        return false;
    }
    const int64_t dstLast = (int64_t)(E - 1) * lp->dstStrideXYZ[0] + (int64_t)(H - 1) * lp->dstStrideXYZ[2];
    const int64_t src0Last = (int64_t)(E - 1) * lp->src0StrideXYZ[0] + (int64_t)(L - 1) * lp->src0StrideXYZ[1];
    const int64_t src1Last = (int64_t)(L - 1) * lp->src1StrideXYZ[1] + (int64_t)(H - 1) * lp->src1StrideXYZ[2];
    if (!htp_ops_loop_check_element(outOff, dstLast, 2, lp->outputElementSize) ||
        !htp_ops_loop_check_element(in0Off, src0Last, 2, lp->input0Size) ||
        !htp_ops_loop_check_element(in1Off, src1Last, 2, lp->input1Size)) {
        return false;
    }

    const HVX_Vector zero = Q6_V_vzero();
    const HVX_VectorPred qH = Q6_Q_vsetq_R(H * (int)sizeof(__fp16));
    const int safeRows = (vecElems + H - 1) / H;
    const bool src1RowsTightlyPacked = lp->src1StrideXYZ[1] == H * (int)sizeof(__fp16);
    const int vectorLimit = src1RowsTightlyPacked && L >= safeRows ? L - safeRows + 1 : 0;
    for (int e = 0; e < E; ++e) {
        const uint8_t* src0Row = src0Base + (int64_t)e * lp->src0StrideXYZ[0];
        uint8_t* dstRow = dstBase + (int64_t)e * lp->dstStrideXYZ[0];
        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        int l = 0;
        for (; l < vectorLimit; ++l) {
            const __fp16* aPtr = (const __fp16*)(src0Row + (int64_t)l * lp->src0StrideXYZ[1]);
            uint16_t aBits = *(const uint16_t*)aPtr;
            HVX_Vector aVec = Q6_Vh_vsplat_R(aBits);
            const uint8_t* bPtr = src1Base + (int64_t)l * lp->src1StrideXYZ[1];
            HVX_Vector bVec = Q6_V_vmux_QVV(qH, vmemu((const HVX_Vector*)bPtr), zero);
            HVX_Vector prod = Q6_Vqf16_vmpy_VhfVhf(aVec, bVec);
            HVX_VectorPair prodF = hvx_my_vqf16_to_wsf(prod);
            acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc0, Q6_V_lo_W(prodF)));
            acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc1, Q6_V_hi_W(prodF)));
        }
        float tail[16] = {0.0f};
        for (; l < L; ++l) {
            const float a = (float)(*(const __fp16*)(src0Row + (int64_t)l * lp->src0StrideXYZ[1]));
            const __fp16* b = (const __fp16*)(src1Base + (int64_t)l * lp->src1StrideXYZ[1]);
            for (int h = 0; h < H; ++h) {
                tail[h] += a * (float)b[h];
            }
        }
        HVX_Vector out = Q6_Vhf_vcvt_VsfVsf(acc0, acc1);
        __fp16 tmp[64] __attribute__((aligned(128)));
        vmem(tmp) = out;
        for (int h = 0; h < H; ++h) {
            tmp[h] = (__fp16)((float)tmp[h] + tail[h]);
        }
        memcpy(dstRow, tmp, (size_t)H * sizeof(__fp16));
    }
    return true;
}

static inline bool htp_ops_loop_matmul_fast_l_contiguous(uint8_t* dstBase, const uint8_t* src0Base,
                                                         const uint8_t* src1Base, const HtpOpsLoopParam* lp,
                                                         int64_t outOff, int64_t in0Off, int64_t in1Off) {
    const int E = lp->sizeXYZ[0];
    const int L = lp->sizeXYZ[1];
    const int H = lp->sizeXYZ[2];
    const int vecElems = __HVX_LENGTH__ / (int)sizeof(__fp16);
    if (E <= 0 || L < vecElems || H <= 0 || lp->dstStrideXYZ[2] != 2 ||
        lp->src0StrideXYZ[1] != 2 || lp->src1StrideXYZ[1] != 2) {
        return false;
    }
    if (lp->dstStrideXYZ[0] < 0 || lp->src0StrideXYZ[0] < 0 || lp->src1StrideXYZ[2] < 0) {
        return false;
    }
    const int64_t dstLast = (int64_t)(E - 1) * lp->dstStrideXYZ[0] + (int64_t)(H - 1) * lp->dstStrideXYZ[2];
    const int64_t src0Last = (int64_t)(E - 1) * lp->src0StrideXYZ[0] + (int64_t)(L - 1) * lp->src0StrideXYZ[1];
    const int64_t src1Last = (int64_t)(H - 1) * lp->src1StrideXYZ[2] + (int64_t)(L - 1) * lp->src1StrideXYZ[1];
    if (!htp_ops_loop_check_element(outOff, dstLast, 2, lp->outputElementSize) ||
        !htp_ops_loop_check_element(in0Off, src0Last, 2, lp->input0Size) ||
        !htp_ops_loop_check_element(in1Off, src1Last, 2, lp->input1Size)) {
        return false;
    }

    for (int e = 0; e < E; ++e) {
        const uint8_t* src0Row = src0Base + (int64_t)e * lp->src0StrideXYZ[0];
        uint8_t* dstRow = dstBase + (int64_t)e * lp->dstStrideXYZ[0];
        for (int h = 0; h < H; ++h) {
            const uint8_t* src1Row = src1Base + (int64_t)h * lp->src1StrideXYZ[2];
            HVX_Vector acc0 = Q6_V_vzero();
            HVX_Vector acc1 = Q6_V_vzero();
            int l = 0;
            for (; l + vecElems <= L; l += vecElems) {
                HVX_Vector aVec = vmemu((const HVX_Vector*)(src0Row + (int64_t)l * lp->src0StrideXYZ[1]));
                HVX_Vector bVec = vmemu((const HVX_Vector*)(src1Row + (int64_t)l * lp->src1StrideXYZ[1]));
                HVX_Vector prod = Q6_Vqf16_vmpy_VhfVhf(aVec, bVec);
                HVX_VectorPair prodF = hvx_my_vqf16_to_wsf(prod);
                acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc0, Q6_V_lo_W(prodF)));
                acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc1, Q6_V_hi_W(prodF)));
            }
            float sum = htp_ops_loop_reduce_sum2_f32(acc0, acc1);
            for (; l < L; ++l) {
                sum += (float)(*(const __fp16*)(src0Row + (int64_t)l * lp->src0StrideXYZ[1])) *
                       (float)(*(const __fp16*)(src1Row + (int64_t)l * lp->src1StrideXYZ[1]));
            }
            *(__fp16*)(dstRow + (int64_t)h * lp->dstStrideXYZ[2]) = (__fp16)sum;
        }
    }
    return true;
}

static inline void htp_ops_loop_matmul_region(uint8_t* dstBase, const uint8_t* src0Base,
                                              const uint8_t* src1Base, const HtpOpsLoopParam* lp,
                                              int64_t outOff, int64_t in0Off, int64_t in1Off,
                                              bool hmxPrepared) {
    if (htp_ops_loop_matmul_hmx_small(dstBase, src0Base, src1Base, lp, outOff, in0Off, in1Off, hmxPrepared)) {
        return;
    }
    const bool preferHmxGeneral = ((lp->sizeXYZ[1] | lp->sizeXYZ[2]) & 31) != 0 ||
                                  lp->sizeXYZ[1] == 32 || lp->sizeXYZ[2] == 32;
    const bool transposedAct = (lp->src0StrideXYZ[0] == 2 && lp->src0StrideXYZ[1] != 2);
    if ((preferHmxGeneral || transposedAct) &&
        htp_ops_loop_matmul_hmx_general(dstBase, src0Base, src1Base, lp, outOff, in0Off, in1Off, hmxPrepared)) {
        return;
    }
    if (htp_ops_loop_matmul_fast_small_h(dstBase, src0Base, src1Base, lp, outOff, in0Off, in1Off)) {
        return;
    }
    if (htp_ops_loop_matmul_fast_h_contiguous(dstBase, src0Base, src1Base, lp, outOff, in0Off, in1Off)) {
        return;
    }
    if (htp_ops_loop_matmul_fast_l_contiguous(dstBase, src0Base, src1Base, lp, outOff, in0Off, in1Off)) {
        return;
    }
    if (!preferHmxGeneral &&
        htp_ops_loop_matmul_hmx_general(dstBase, src0Base, src1Base, lp, outOff, in0Off, in1Off, hmxPrepared)) {
        return;
    }
    const int E = lp->sizeXYZ[0];
    const int L = lp->sizeXYZ[1];
    const int H = lp->sizeXYZ[2];
    for (int e = 0; e < E; ++e) {
        const int64_t dstEOff = (int64_t)e * lp->dstStrideXYZ[0];
        const int64_t src0EOff = (int64_t)e * lp->src0StrideXYZ[0];
        for (int h = 0; h < H; ++h) {
            const int64_t dstExtra = dstEOff + (int64_t)h * lp->dstStrideXYZ[2];
            if (!htp_ops_loop_check_element(outOff, dstExtra, 2, lp->outputElementSize)) {
                continue;
            }
            float sum = 0.0f;
            for (int l = 0; l < L; ++l) {
                const int64_t src0Extra = src0EOff + (int64_t)l * lp->src0StrideXYZ[1];
                const int64_t src1Extra = (int64_t)l * lp->src1StrideXYZ[1] + (int64_t)h * lp->src1StrideXYZ[2];
                if (!htp_ops_loop_check_element(in0Off, src0Extra, 2, lp->input0Size) ||
                    !htp_ops_loop_check_element(in1Off, src1Extra, 2, lp->input1Size)) {
                    continue;
                }
                sum += (float)(*(const __fp16*)(src0Base + src0Extra)) *
                       (float)(*(const __fp16*)(src1Base + src1Extra));
            }
            *(__fp16*)(dstBase + dstExtra) = (__fp16)sum;
        }
    }
}

AEEResult htp_ops_loop_blit(uint8_t* dst, uint8_t* src0, uint8_t* src1,
                            uint8_t* iter0, uint8_t* iter1, uint8_t* iter2,
                            int32_t cmdKind, int32_t opType,
                            int32_t bytes,
                            uint8_t* param) {
    uint8_t* pParam = param;

    const HtpOpsLoopParam* lp = (HtpOpsLoopParam*)pParam;

    int32_t loopNumber = lp->loopNumber;
    if (loopNumber <= 0) {
        return 0;
    }

    uint8_t* pDst = dst;
    uint8_t* pSrc0 = src0;
    uint8_t* pIter0 = iter0;
    uint8_t* pIter1 = iter1;

    const uint8_t* srcIter0 = pIter0;
    const uint8_t* srcIter1 = pIter1;
    if (cmdKind != 0 && cmdKind != 1 && cmdKind != 2) {
        return AEE_EUNSUPPORTED;
    }
    if (cmdKind == 2 && bytes != 2) {
        return AEE_EUNSUPPORTED;
    }

    int optZ = lp->sizeXYZ[0];
    int optY = lp->sizeXYZ[1];
    int optX = lp->sizeXYZ[2];
    bool continuous = (lp->src0StrideXYZ[2] == bytes && lp->dstStrideXYZ[2] == bytes &&
                       (cmdKind == 0 || lp->src1StrideXYZ[2] == bytes));
    if (continuous) {
        if (lp->src0StrideXYZ[1] == optX * bytes && lp->dstStrideXYZ[1] == optX * bytes &&
            (cmdKind == 0 || lp->src1StrideXYZ[1] == optX * bytes)) {
            optX *= optY;
            optY = 1;
            if (lp->src0StrideXYZ[0] == optX * bytes && lp->dstStrideXYZ[0] == optX * bytes &&
                (cmdKind == 0 || lp->src1StrideXYZ[0] == optX * bytes)) {
                optX *= optZ;
                optZ = 1;
            }
        }
    }
    int optXBytes = optX * bytes;

    if (cmdKind == 1 &&
        htp_ops_loop_binary_try_parallel(pDst, pSrc0, src1, iter0, iter1, iter2, lp, opType, bytes,
                                         continuous, optX, optY, optZ)) {
        return 0;
    }

    for (int iter = 0; iter < loopNumber; ++iter) {
        int32_t it0 = srcIter0 ? loop_read_int32(srcIter0 + iter * sizeof(int32_t)) : iter;
        int32_t it1 = srcIter1 ? loop_read_int32(srcIter1 + iter * sizeof(int32_t)) : iter;

        int32_t outOff = (int32_t)it0 * lp->cmdSteps[0] + lp->cmdViewOffset[0];
        if (outOff < 0 || outOff >= lp->outputElementSize) continue;
        int32_t outByteOffset = (int32_t)outOff * bytes;
        uint8_t* dstBase = pDst + outByteOffset;

        int32_t in0Off = (int32_t)it1 * lp->cmdSteps[1] + lp->cmdViewOffset[1];
        if (in0Off < 0 || in0Off >= lp->input0Size) continue;
        const uint8_t* src0Base = pSrc0 + in0Off * bytes;

        if (cmdKind == 1 || cmdKind == 2) {
            uint8_t* pSrc1 = src1;
            uint8_t* pIter2 = iter2;
            const uint8_t* srcIter2 = pIter2;
            int32_t it2 = srcIter2 ? loop_read_int32(srcIter2 + iter * sizeof(int32_t)) : iter;
            int32_t in1Off = (int32_t)it2 * lp->cmdSteps[2] + lp->cmdViewOffset[2];
            if (in1Off < 0 || in1Off >= lp->input1Size) continue;
            const uint8_t* src1Base = pSrc1 + in1Off * bytes;
            if (cmdKind == 2) {
                htp_ops_loop_matmul_region(dstBase, src0Base, src1Base, lp, outOff, in0Off, in1Off, false);
            } else {
                if (loopNumber == 1) {
                    HtpOpsBinaryRegion region;
                    region.src0Offset = 0;
                    region.src1Offset = 0;
                    region.dstOffset = 0;
                    for (int d = 0; d < 3; ++d) {
                        region.size[d] = lp->sizeXYZ[d];
                        region.src0Stride[d] = lp->src0StrideXYZ[d];
                        region.src1Stride[d] = lp->src1StrideXYZ[d];
                        region.dstStride[d] = lp->dstStrideXYZ[d];
                    }
                    htp_ops_binary_blit(dstBase, src0Base, src1Base, (uint8_t*)&region, 1, bytes, opType);
                    continue;
                }
                htp_ops_loop_binary_region(dstBase, src0Base, src1Base, lp, opType, bytes,
                                           continuous, optX, optY, optZ);
            }
        } else if (continuous) {
            for (int z = 0; z < optZ; ++z) {
                const uint8_t* src0Z = src0Base + z * lp->src0StrideXYZ[0];
                uint8_t* dstZ = dstBase + z * lp->dstStrideXYZ[0];
                for (int y = 0; y < optY; ++y) {
                    const uint8_t* src0Y = src0Z + y * lp->src0StrideXYZ[1];
                    uint8_t* dstY = dstZ + y * lp->dstStrideXYZ[1];

                    size_t rowBytes = (size_t)optXBytes;
                    if (rowBytes >= (size_t)__HVX_LENGTH__) {
                        const int vecBytes = __HVX_LENGTH__;
                        const size_t vecCount = rowBytes / (size_t)vecBytes;
                        const size_t tailBytes = rowBytes - vecCount * (size_t)vecBytes;
                        for (size_t iVec = 0; iVec < vecCount; ++iVec) {
                            const uint8_t *sVec = src0Y + iVec * (size_t)vecBytes;
                            uint8_t *dVec = dstY + iVec * (size_t)vecBytes;
                            HVX_Vector v = vmemu((const HVX_Vector *)sVec);
                            vmemu((HVX_Vector *)dVec) = v;
                        }
                        if (tailBytes > 0) {
                            memcpy(dstY + vecCount * (size_t)vecBytes, src0Y + vecCount * (size_t)vecBytes, tailBytes);
                        }
                    } else {
                        memcpy(dstY, src0Y, rowBytes);
                    }
                }
            }
        } else {
            for (int z = 0; z < lp->sizeXYZ[0]; ++z) {
                const uint8_t* src0Z = src0Base + z * lp->src0StrideXYZ[0];
                uint8_t* dstZ = dstBase + z * lp->dstStrideXYZ[0];
                for (int y = 0; y < lp->sizeXYZ[1]; ++y) {
                    const uint8_t* src0Y = src0Z + y * lp->src0StrideXYZ[1];
                    uint8_t* dstY = dstZ + y * lp->dstStrideXYZ[1];
                    for (int x = 0; x < lp->sizeXYZ[2]; ++x) {
                        const uint8_t* s0 = src0Y + x * lp->src0StrideXYZ[2];
                        uint8_t* d = dstY + x * lp->dstStrideXYZ[2];
                        memcpy(d, s0, bytes);
                    }
                }
            }
        }
    }

    return 0;
}

AEEResult htp_ops_batch_matmul(uint8_t* dst, uint8_t* src0, uint8_t* src1,
                               uint8_t* iter0, uint8_t* iter1, uint8_t* iter2,
                               int32_t bytes, uint8_t* param) {
    const HtpOpsLoopParam* lp = (HtpOpsLoopParam*)param;
    if (lp == nullptr || lp->loopNumber <= 0) {
        return 0;
    }
    if (bytes != 2) {
        return AEE_EUNSUPPORTED;
    }
    const uint8_t* srcIter0 = iter0;
    const uint8_t* srcIter1 = iter1;
    const uint8_t* srcIter2 = iter2;
    const bool hmxPrepared = htp_ops_loop_matmul_batch_hmx_prepare(lp);
    if (hmxPrepared) {
        hmx_manager_enable_execution();
        hmx_unit_acquire();
    }
    for (int iter = 0; iter < lp->loopNumber; ++iter) {
        int32_t it0 = srcIter0 ? loop_read_int32(srcIter0 + iter * sizeof(int32_t)) : iter;
        int32_t it1 = srcIter1 ? loop_read_int32(srcIter1 + iter * sizeof(int32_t)) : iter;
        int32_t it2 = srcIter2 ? loop_read_int32(srcIter2 + iter * sizeof(int32_t)) : iter;

        int32_t outOff = (int32_t)it0 * lp->cmdSteps[0] + lp->cmdViewOffset[0];
        if (outOff < 0 || outOff >= lp->outputElementSize) {
            continue;
        }
        int32_t in0Off = (int32_t)it1 * lp->cmdSteps[1] + lp->cmdViewOffset[1];
        if (in0Off < 0 || in0Off >= lp->input0Size) {
            continue;
        }
        int32_t in1Off = (int32_t)it2 * lp->cmdSteps[2] + lp->cmdViewOffset[2];
        if (in1Off < 0 || in1Off >= lp->input1Size) {
            continue;
        }
        uint8_t* dstBase = dst + (int64_t)outOff * bytes;
        const uint8_t* src0Base = src0 + (int64_t)in0Off * bytes;
        const uint8_t* src1Base = src1 + (int64_t)in1Off * bytes;
        htp_ops_loop_matmul_region(dstBase, src0Base, src1Base, lp, outOff, in0Off, in1Off, hmxPrepared);
    }
    if (hmxPrepared) {
        hmx_unit_release();
        hmx_manager_disable_execution();
    }
    return 0;
}

}  // extern "C"
