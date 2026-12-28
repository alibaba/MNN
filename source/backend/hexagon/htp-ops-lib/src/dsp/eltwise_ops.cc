#include <AEEStdErr.h>
#include <HAP_farf.h>
#include <HAP_mem.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <remote.h>
#include <stdint.h>
#include <string.h>

#include "dsp/dma_utils.h"
#include "dsp/hvx_convert.h"
#include "dsp/hvx_math.h"
#include "dsp/hvx_utils.h"
#include "dsp/mmap_mgr.h"
#include "dsp/ops.h"
#include "dsp/pwl.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"
#include "region_ops.h"

extern "C" {


// ===== binary elementwise ops =====

typedef enum {
  HTP_OPS_BINARY_ADD                = 1,
  HTP_OPS_BINARY_SUB                = 2,
  HTP_OPS_BINARY_MUL                = 3,
  HTP_OPS_BINARY_DIV                = 4,
  HTP_OPS_BINARY_MAX                = 5,
  HTP_OPS_BINARY_MIN                = 6,
  HTP_OPS_BINARY_MUL_SILU           = 7,
  HTP_OPS_BINARY_ADD_RELU           = 8,
  HTP_OPS_BINARY_GREATER            = 9,
  HTP_OPS_BINARY_LESS               = 10,
  HTP_OPS_BINARY_SQUARED_DIFFERENCE = 11,
  HTP_OPS_BINARY_MOD                = 12,
  HTP_OPS_BINARY_MUL_SIGMOID        = 13,
} HtpOpsBinaryOpType;

#define HTP_OPS_BINARY_DMA_CHUNK_BYTES (16 * 1024)
#define HTP_OPS_BINARY_DMA_NUM_BUFS         2
#define HTP_OPS_BINARY_MT_MIN_FP16_ELEMS 2048
#define HTP_OPS_BINARY_MT_MIN_INT32_ELEMS 1024
#define HTP_OPS_BINARY_MT_FP16_GRAIN_ELEMS (128 / (int)sizeof(__fp16))
#define HTP_OPS_BINARY_MT_INT32_GRAIN_ELEMS 128
#define HTP_OPS_BINARY_DMA_MAX_WORKERS      16
#define HTP_OPS_BINARY_DMA_MIN_FP16_ELEMS   (128 * 1024)

static _Alignas(64) dma_desc_1d_t g_bin_dma_descs[HTP_OPS_BINARY_DMA_MAX_WORKERS][4];

static inline void bin_prep_1d(dma_desc_1d_t *d, const void *src, void *dst, size_t len, int src_bypass, int dst_bypass,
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

static inline void bin_dmstart_chain(dma_desc_1d_t *descs, int nd) {
  const uintptr_t start = (uintptr_t) descs & ~(uintptr_t) 63;
  const uintptr_t end   = ((uintptr_t) (descs + nd) + 63) & ~(uintptr_t) 63;
  for (uintptr_t p = start; p < end; p += 64) {
    asm volatile("release(%0):at" ::"r"(p) : "memory");
  }
  Q6_dmstart_A(descs);
}

typedef enum {
  HTP_OPS_BINARY_TASK_FP16 = 0,
  HTP_OPS_BINARY_TASK_FP16_RHS_SCALAR = 1,
  HTP_OPS_BINARY_TASK_FP16_LHS_SCALAR = 2,
  HTP_OPS_BINARY_TASK_INT32 = 3,
  HTP_OPS_BINARY_TASK_INT32_RHS_SCALAR = 4,
  HTP_OPS_BINARY_TASK_INT32_LHS_SCALAR = 5,
  HTP_OPS_BINARY_TASK_CMP_FP16_TO_INT32 = 6,
  HTP_OPS_BINARY_TASK_CMP_FP16_RHS_SCALAR_TO_INT32 = 7,
  HTP_OPS_BINARY_TASK_CMP_FP16_LHS_SCALAR_TO_INT32 = 8,
} HtpOpsBinaryTaskKind;

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int       task_id;
  int                n_tasks;
  int                size;
  int                grain;
  int                opType;
  HtpOpsBinaryTaskKind kind;
  __fp16*            fp16_dst;
  const __fp16*      fp16_src0;
  const __fp16*      fp16_src1;
  __fp16             fp16_scalar;
  int32_t*           int32_dst;
  const int32_t*     int32_src0;
  const int32_t*     int32_src1;
  int32_t            int32_scalar;
} HtpOpsBinaryTaskState;

static inline void htp_ops_binary_compute_fp16_chunk(__fp16* __restrict dst,
                                                     const __fp16* __restrict src0,
                                                     const __fp16* __restrict src1,
                                                     int size, int opType);
static inline void htp_ops_binary_compute_fp16_rhs_scalar_chunk(__fp16* dst, const __fp16* src0,
                                                                _Float16 val1, int size, int opType,
                                                                HVX_Vector (*memLoadFunc)(const HVX_Vector*));
static inline void htp_ops_binary_compute_fp16_lhs_scalar_chunk(__fp16* dst, _Float16 val0,
                                                                const __fp16* src1, int size, int opType,
                                                                HVX_Vector (*memLoadFunc)(const HVX_Vector*));
static inline void htp_ops_binary_compute_int32_chunk(int32_t* dst, const int32_t* src0,
                                                      const int32_t* src1, int size, int opType);
static inline void htp_ops_binary_compute_int32_rhs_scalar_chunk(int32_t* dst, const int32_t* src0,
                                                                 int32_t val1, int size, int opType);
static inline void htp_ops_binary_compute_int32_lhs_scalar_chunk(int32_t* dst, int32_t val0,
                                                                 const int32_t* src1, int size, int opType);

static inline bool htp_ops_binary_is_aligned_128(const void* ptr) {
  return (((uintptr_t)ptr) & 127) == 0;
}

typedef HVX_Vector (*HtpOpsBinaryLoadFunc)(const HVX_Vector*);

static inline HVX_Vector htp_ops_binary_load_aligned(const HVX_Vector* ptr) {
  return vmem(ptr);
}

static inline HVX_Vector htp_ops_binary_load_unaligned(const HVX_Vector* ptr) {
  return vmemu(ptr);
}

static inline HtpOpsBinaryLoadFunc htp_ops_binary_pick_load_func(const void* ptr) {
  return htp_ops_binary_is_aligned_128(ptr) ? htp_ops_binary_load_aligned : htp_ops_binary_load_unaligned;
}

static inline _Float16 htp_ops_binary_relu_fp16_scalar(_Float16 value) {
  uint16_t bits;
  memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x8000) != 0 && (bits & 0x7fff) != 0) {
    return (_Float16)0.0f;
  }
  return value;
}

static inline _Float16 htp_ops_binary_apply_fp16(_Float16 a, _Float16 b, int opType) {
  switch (opType) {
    case HTP_OPS_BINARY_ADD:
      return a + b;
    case HTP_OPS_BINARY_ADD_RELU:
      return htp_ops_binary_relu_fp16_scalar(a + b);
    case HTP_OPS_BINARY_SUB:
      return a - b;
    case HTP_OPS_BINARY_MUL:
      return a * b;
    case HTP_OPS_BINARY_SQUARED_DIFFERENCE: {
      const float v = (float)a - (float)b;
      return (_Float16)(v * v);
    }
    case HTP_OPS_BINARY_DIV:
      return (_Float16)((float)a / (float)b);
    case HTP_OPS_BINARY_MAX:
      return a > b ? a : b;
    case HTP_OPS_BINARY_MIN:
      return a < b ? a : b;
    case HTP_OPS_BINARY_MUL_SILU: {
      float a_f = (float)a;
      float b_f = (float)b;
      float sig_b = 1.0f / (1.0f + expf(-b_f));
      return (_Float16)(a_f * b_f * sig_b);
    }
    case HTP_OPS_BINARY_MUL_SIGMOID:
      {
        float a_f = (float) a;
        float b_f = (float) b;
        return (_Float16) (a_f / (1.0f + expf(-b_f)));
      }
    case HTP_OPS_BINARY_MOD:
      {
        // Truncated remainder, i.e. fmodf semantics, matching the CPU backend's BinaryMod. Spelled
        // out as a - trunc(a/b)*b because fmodf is not in the DSP skel (it fails the undefined-symbol
        // check and dlopen would return AEE_EFAILED). Deliberately absent from
        // htp_ops_binary_supports_fp16_vector_tail(), so this scalar path is the only one.
        const float a_f = (float) a;
        const float b_f = (float) b;
        const float q   = a_f / b_f;
        // b == 0 gives fmodf NaN; return 0 instead, matching the int32 path's guard. The cast below
        // also needs |q| in int32 range, which only fails for a denormal-scale divisor.
        if (b_f == 0.0f || !(q > -2147483648.0f && q < 2147483648.0f)) {
          return (_Float16) 0.0f;
        }
        return (_Float16) (a_f - (float) (int32_t) q * b_f);
      }
    default:
      return a;
  }
}

static inline int32_t htp_ops_binary_apply_int32(int32_t a, int32_t b, int opType) {
  switch (opType) {
    case HTP_OPS_BINARY_ADD:
      return a + b;
    case HTP_OPS_BINARY_ADD_RELU: {
      int32_t result = a + b;
      return result < 0 ? 0 : result;
    }
    case HTP_OPS_BINARY_SUB:
      return a - b;
    case HTP_OPS_BINARY_MUL:
      return a * b;
    case HTP_OPS_BINARY_DIV:
      // Integer truncation, matching the CPU backend's BinaryRealDiv<int32_t> (C division) and the
      // rounding_mode='trunc' the exporter emits. Guard b == 0: on the DSP that faults, and the CPU
      // reference leaves it unspecified, so pick 0 rather than take the core down.
      return b != 0 ? a / b : 0;
    case HTP_OPS_BINARY_SQUARED_DIFFERENCE: {
      int32_t v = a - b;
      return v * v;
    }
    case HTP_OPS_BINARY_MAX:
      return a > b ? a : b;
    case HTP_OPS_BINARY_MIN:
      return a < b ? a : b;
    case HTP_OPS_BINARY_MOD:
      {
        // Floor-mod, matching the CPU backend's BinaryModInt: the result carries the sign of the
        // divisor, unlike C's truncating %. Same b == 0 reasoning as DIV.
        if (b == 0) {
          return 0;
        }
        int32_t r = a % b;
        if ((r < 0 && b > 0) || (r > 0 && b < 0)) {
          r += b;
        }
        return r;
      }
    case HTP_OPS_BINARY_GREATER:
      return a > b ? 1 : 0;
    case HTP_OPS_BINARY_LESS:
      return a < b ? 1 : 0;
    default:
      // MUL_SILU has no integer form. Anything reaching here is a gap, not a no-op: returning `a`
      // silently produced garbage RoPE position math, so make it loud instead.
      FARF(ALWAYS, "binary int32: unhandled opType %d", opType);
      return a;
  }
}

static inline int32_t htp_ops_binary_compare_fp16(float a, float b, int opType) {
  switch (opType) {
    case HTP_OPS_BINARY_GREATER:
      return a > b ? 1 : 0;
    case HTP_OPS_BINARY_LESS:
      return a < b ? 1 : 0;
    default:
      return 0;
  }
}

static inline bool htp_ops_binary_is_compare(int opType) {
  return opType == HTP_OPS_BINARY_GREATER || opType == HTP_OPS_BINARY_LESS;
}

static inline HVX_Vector htp_ops_binary_compare_fp16_vector(HVX_Vector v0, HVX_Vector v1, int opType) {
  HVX_VectorPred pred = opType == HTP_OPS_BINARY_GREATER ?
      Q6_Q_vcmp_gt_VhfVhf(v0, v1) : Q6_Q_vcmp_gt_VhfVhf(v1, v0);
  return Q6_V_vmux_QVV(pred, Q6_Vh_vsplat_R(0x3c00), Q6_V_vzero());
}

static inline HVX_Vector htp_ops_binary_compare_fp16_i32_vector(HVX_Vector v0, HVX_Vector v1, int opType) {
  HVX_VectorPred pred = opType == HTP_OPS_BINARY_GREATER ?
      Q6_Q_vcmp_gt_VhfVhf(v0, v1) : Q6_Q_vcmp_gt_VhfVhf(v1, v0);
  return Q6_V_vmux_QVV(pred, Q6_Vh_vsplat_R(1), Q6_V_vzero());
}

static inline void htp_ops_binary_compare_fp16_to_fp16_chunk(__fp16* out, const __fp16* src0,
                                                             const __fp16* src1, int size, int opType) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  for (; i < vec_end; i += vec_len) {
    HVX_Vector v0 = vmemu((const HVX_Vector*)(src0 + i));
    HVX_Vector v1 = vmemu((const HVX_Vector*)(src1 + i));
    vmemu((HVX_Vector*)(out + i)) = htp_ops_binary_compare_fp16_vector(v0, v1, opType);
  }
  if (i < size) {
    __fp16 tmp0[vec_len] __attribute__((aligned(128))) = {};
    __fp16 tmp1[vec_len] __attribute__((aligned(128))) = {};
    __fp16 tmpOut[vec_len] __attribute__((aligned(128)));
    const int remain = size - i;
    memcpy(tmp0, src0 + i, remain * sizeof(__fp16));
    memcpy(tmp1, src1 + i, remain * sizeof(__fp16));
    vmem(tmpOut) = htp_ops_binary_compare_fp16_vector(vmem(tmp0), vmem(tmp1), opType);
    memcpy(out + i, tmpOut, remain * sizeof(__fp16));
  }
}

static inline void htp_ops_binary_store_u16_to_i32(int32_t* out, HVX_Vector v) {
  HVX_VectorPair vp = Q6_Wuw_vunpack_Vuh(v);
  vmemu((HVX_Vector*)out) = Q6_V_lo_W(vp);
  vmemu((HVX_Vector*)(out + 32)) = Q6_V_hi_W(vp);
}

static inline void htp_ops_binary_compare_fp16_to_int32_chunk(int32_t* out, const __fp16* src0,
                                                              const __fp16* src1, int size, int opType) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  for (; i < vec_end; i += vec_len) {
    HVX_Vector v0 = vmemu((const HVX_Vector*)(src0 + i));
    HVX_Vector v1 = vmemu((const HVX_Vector*)(src1 + i));
    htp_ops_binary_store_u16_to_i32(out + i, htp_ops_binary_compare_fp16_i32_vector(v0, v1, opType));
  }
  if (i < size) {
    __fp16 tmp0[vec_len] __attribute__((aligned(128))) = {};
    __fp16 tmp1[vec_len] __attribute__((aligned(128))) = {};
    int32_t tmpOut[vec_len] __attribute__((aligned(128)));
    const int remain = size - i;
    memcpy(tmp0, src0 + i, remain * sizeof(__fp16));
    memcpy(tmp1, src1 + i, remain * sizeof(__fp16));
    htp_ops_binary_store_u16_to_i32(tmpOut, htp_ops_binary_compare_fp16_i32_vector(vmem(tmp0), vmem(tmp1), opType));
    memcpy(out + i, tmpOut, remain * sizeof(int32_t));
  }
}

static inline void htp_ops_binary_compare_fp16_rhs_scalar_to_int32_chunk(int32_t* out, const __fp16* src0,
                                                                         uint16_t val1_u16, int size, int opType) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  HVX_Vector v1 = Q6_Vh_vsplat_R(val1_u16);
  for (; i < vec_end; i += vec_len) {
    HVX_Vector v0 = vmemu((const HVX_Vector*)(src0 + i));
    htp_ops_binary_store_u16_to_i32(out + i, htp_ops_binary_compare_fp16_i32_vector(v0, v1, opType));
  }
  if (i < size) {
    __fp16 tmp0[vec_len] __attribute__((aligned(128))) = {};
    int32_t tmpOut[vec_len] __attribute__((aligned(128)));
    const int remain = size - i;
    memcpy(tmp0, src0 + i, remain * sizeof(__fp16));
    htp_ops_binary_store_u16_to_i32(tmpOut, htp_ops_binary_compare_fp16_i32_vector(vmem(tmp0), v1, opType));
    memcpy(out + i, tmpOut, remain * sizeof(int32_t));
  }
}

static inline void htp_ops_binary_compare_fp16_lhs_scalar_to_int32_chunk(int32_t* out, uint16_t val0_u16,
                                                                         const __fp16* src1, int size, int opType) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  HVX_Vector v0 = Q6_Vh_vsplat_R(val0_u16);
  for (; i < vec_end; i += vec_len) {
    HVX_Vector v1 = vmemu((const HVX_Vector*)(src1 + i));
    htp_ops_binary_store_u16_to_i32(out + i, htp_ops_binary_compare_fp16_i32_vector(v0, v1, opType));
  }
  if (i < size) {
    __fp16 tmp1[vec_len] __attribute__((aligned(128))) = {};
    int32_t tmpOut[vec_len] __attribute__((aligned(128)));
    const int remain = size - i;
    memcpy(tmp1, src1 + i, remain * sizeof(__fp16));
    htp_ops_binary_store_u16_to_i32(tmpOut, htp_ops_binary_compare_fp16_i32_vector(v0, vmem(tmp1), opType));
    memcpy(out + i, tmpOut, remain * sizeof(int32_t));
  }
}

static inline void htp_ops_binary_compare_fp16_rhs_scalar_to_fp16_chunk(__fp16* out, const __fp16* src0,
                                                                        uint16_t val1_u16, int size, int opType) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  HVX_Vector v1 = Q6_Vh_vsplat_R(val1_u16);
  for (; i < vec_end; i += vec_len) {
    HVX_Vector v0 = vmemu((const HVX_Vector*)(src0 + i));
    vmemu((HVX_Vector*)(out + i)) = htp_ops_binary_compare_fp16_vector(v0, v1, opType);
  }
  if (i < size) {
    __fp16 tmp0[vec_len] __attribute__((aligned(128))) = {};
    __fp16 tmpOut[vec_len] __attribute__((aligned(128)));
    const int remain = size - i;
    memcpy(tmp0, src0 + i, remain * sizeof(__fp16));
    vmem(tmpOut) = htp_ops_binary_compare_fp16_vector(vmem(tmp0), v1, opType);
    memcpy(out + i, tmpOut, remain * sizeof(__fp16));
  }
}

static inline void htp_ops_binary_compare_fp16_lhs_scalar_to_fp16_chunk(__fp16* out, uint16_t val0_u16,
                                                                        const __fp16* src1, int size, int opType) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  HVX_Vector v0 = Q6_Vh_vsplat_R(val0_u16);
  for (; i < vec_end; i += vec_len) {
    HVX_Vector v1 = vmemu((const HVX_Vector*)(src1 + i));
    vmemu((HVX_Vector*)(out + i)) = htp_ops_binary_compare_fp16_vector(v0, v1, opType);
  }
  if (i < size) {
    __fp16 tmp1[vec_len] __attribute__((aligned(128))) = {};
    __fp16 tmpOut[vec_len] __attribute__((aligned(128)));
    const int remain = size - i;
    memcpy(tmp1, src1 + i, remain * sizeof(__fp16));
    vmem(tmpOut) = htp_ops_binary_compare_fp16_vector(v0, vmem(tmp1), opType);
    memcpy(out + i, tmpOut, remain * sizeof(__fp16));
  }
}

static inline void htp_ops_binary_dispatch_task_range(HtpOpsBinaryTaskState* state, int offset, int count) {
  if (count <= 0) {
    return;
  }
  switch (state->kind) {
    case HTP_OPS_BINARY_TASK_FP16:
      htp_ops_binary_compute_fp16_chunk(state->fp16_dst + offset, state->fp16_src0 + offset,
                                        state->fp16_src1 + offset, count, state->opType);
      break;
    case HTP_OPS_BINARY_TASK_FP16_RHS_SCALAR:
      htp_ops_binary_compute_fp16_rhs_scalar_chunk(state->fp16_dst + offset, state->fp16_src0 + offset,
                                                   state->fp16_scalar, count, state->opType,
                                                   htp_ops_binary_pick_load_func(state->fp16_src0 + offset));
      break;
    case HTP_OPS_BINARY_TASK_FP16_LHS_SCALAR:
      htp_ops_binary_compute_fp16_lhs_scalar_chunk(state->fp16_dst + offset, state->fp16_scalar,
                                                   state->fp16_src1 + offset, count, state->opType,
                                                   htp_ops_binary_pick_load_func(state->fp16_src1 + offset));
      break;
    case HTP_OPS_BINARY_TASK_INT32:
      htp_ops_binary_compute_int32_chunk(state->int32_dst + offset, state->int32_src0 + offset,
                                         state->int32_src1 + offset, count, state->opType);
      break;
    case HTP_OPS_BINARY_TASK_INT32_RHS_SCALAR:
      htp_ops_binary_compute_int32_rhs_scalar_chunk(state->int32_dst + offset, state->int32_src0 + offset,
                                                    state->int32_scalar, count, state->opType);
      break;
    case HTP_OPS_BINARY_TASK_INT32_LHS_SCALAR:
      htp_ops_binary_compute_int32_lhs_scalar_chunk(state->int32_dst + offset, state->int32_scalar,
                                                    state->int32_src1 + offset, count, state->opType);
      break;
    case HTP_OPS_BINARY_TASK_CMP_FP16_TO_INT32:
      htp_ops_binary_compare_fp16_to_int32_chunk(state->int32_dst + offset, state->fp16_src0 + offset,
                                                 state->fp16_src1 + offset, count, state->opType);
      break;
    case HTP_OPS_BINARY_TASK_CMP_FP16_RHS_SCALAR_TO_INT32: {
      uint16_t value;
      memcpy(&value, &state->fp16_scalar, sizeof(value));
      htp_ops_binary_compare_fp16_rhs_scalar_to_int32_chunk(state->int32_dst + offset,
                                                            state->fp16_src0 + offset,
                                                            value, count, state->opType);
      break;
    }
    case HTP_OPS_BINARY_TASK_CMP_FP16_LHS_SCALAR_TO_INT32: {
      uint16_t value;
      memcpy(&value, &state->fp16_scalar, sizeof(value));
      htp_ops_binary_compare_fp16_lhs_scalar_to_int32_chunk(state->int32_dst + offset,
                                                            value,
                                                            state->fp16_src1 + offset,
                                                            count, state->opType);
      break;
    }
    default:
      break;
  }
}

typedef struct {
  HtpOpsBinaryTaskState* state;
  int start;
  int count;
} HtpOpsBinaryFixedTask;

static void htp_ops_binary_fixed_worker(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsBinaryFixedTask* task = (HtpOpsBinaryFixedTask*)data;
  htp_ops_binary_dispatch_task_range(task->state, task->start, task->count);
  worker_pool_synctoken_jobdone(&(task->state->sync_ctx));
}

static inline int htp_ops_binary_pick_task_count(int size, int bytes) {
  unsigned int worker_cap = g_max_num_workers;
  if (worker_cap <= 1) {
    return 1;
  }

  const int min_elems_per_task = (bytes == 2) ? HTP_OPS_BINARY_MT_MIN_FP16_ELEMS : HTP_OPS_BINARY_MT_MIN_INT32_ELEMS;
  int task_count = (size + min_elems_per_task - 1) / min_elems_per_task;
  if (task_count < 2) {
    return 1;
  }
  if (task_count > (int)worker_cap) {
    task_count = (int)worker_cap;
  }
  return task_count;
}

typedef struct {
  const HtpOpsBinaryTaskState *state;
  uint8_t                     *vtcm_base;
  size_t                       worker_bytes;
  size_t                       slot_bytes;
  size_t                       buf_bytes;
  int                          blk_elems;
  int                          start;
  int                          count;
  int                          slot_id;
  worker_synctoken_t          *sync;
} HtpOpsBinaryFp16DmaTask;

static inline bool htp_ops_binary_dma_op_supported(int opType) {
  return opType == HTP_OPS_BINARY_ADD || opType == HTP_OPS_BINARY_ADD_RELU || opType == HTP_OPS_BINARY_SUB ||
         opType == HTP_OPS_BINARY_MUL || opType == HTP_OPS_BINARY_MAX || opType == HTP_OPS_BINARY_MIN ||
         opType == HTP_OPS_BINARY_MUL_SILU || opType == HTP_OPS_BINARY_MUL_SIGMOID ||
         opType == HTP_OPS_BINARY_SQUARED_DIFFERENCE;
}

static void htp_ops_binary_fp16_dma_worker(void *data, int worker_index) {
  (void) worker_index;
  const HtpOpsBinaryFp16DmaTask *t = (const HtpOpsBinaryFp16DmaTask *) data;
  if (t->count > 0) {
    const HtpOpsBinaryTaskState *st        = t->state;
    const int                    blk_elems = t->blk_elems;
    const int                    n_blocks  = (t->count + blk_elems - 1) / blk_elems;
    uint8_t                     *wbase     = t->vtcm_base + (size_t) t->slot_id * t->worker_bytes;
    __fp16                      *s0[3];
    __fp16                      *s1[3];
    __fp16                      *dst[3];
    for (int s = 0; s < 3; ++s) {
      uint8_t *sb = wbase + (size_t) s * t->slot_bytes;
      s0[s]       = (__fp16 *) sb;
      s1[s]       = (__fp16 *) (sb + t->buf_bytes);
      dst[s]      = (__fp16 *) (sb + 2 * t->buf_bytes);
    }
    dma_desc_1d_t *descs = g_bin_dma_descs[t->slot_id];

    // Prime block 0 IN into slot 0.
    const int    b0_elems = t->count < blk_elems ? t->count : blk_elems;
    const size_t b0_bytes = (size_t) b0_elems * sizeof(__fp16);
    bin_prep_1d(&descs[0], st->fp16_src0 + t->start, s0[0], b0_bytes, 0, 1, &descs[1]);
    bin_prep_1d(&descs[1], st->fp16_src1 + t->start, s1[0], b0_bytes, 0, 1, NULL);
    bin_dmstart_chain(descs, 2);
    dma_wait_for_idle();

    for (int blk = 0; blk < n_blocks; ++blk) {
      const int cur   = blk % 3;
      const int nxt   = (blk + 1) % 3;
      const int prv   = (blk + 2) % 3;
      const int off   = t->start + blk * blk_elems;
      const int rem   = t->count - blk * blk_elems;
      const int elems = rem < blk_elems ? rem : blk_elems;

      int nd = 0;
      if (blk > 0) {
        const int    p_off   = t->start + (blk - 1) * blk_elems;
        const size_t p_bytes = (size_t) blk_elems * sizeof(__fp16);
        bin_prep_1d(&descs[nd], dst[prv], st->fp16_dst + p_off, p_bytes, 0, 0, NULL);
        ++nd;
      }
      if (blk + 1 < n_blocks) {
        const int    n_off   = t->start + (blk + 1) * blk_elems;
        const int    n_rem   = t->count - (blk + 1) * blk_elems;
        const int    n_elems = n_rem < blk_elems ? n_rem : blk_elems;
        const size_t n_bytes = (size_t) n_elems * sizeof(__fp16);
        bin_prep_1d(&descs[nd], st->fp16_src0 + n_off, s0[nxt], n_bytes, 0, 1, NULL);
        if (nd > 0) {
          descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
        }
        ++nd;
        bin_prep_1d(&descs[nd], st->fp16_src1 + n_off, s1[nxt], n_bytes, 0, 1, NULL);
        descs[nd - 1].next = (uint32_t) (uintptr_t) &descs[nd];
        ++nd;
      }
      if (nd > 0) {
        bin_dmstart_chain(descs, nd);
      }
      htp_ops_binary_compute_fp16_chunk(dst[cur], s0[cur], s1[cur], elems, st->opType);
      if (nd > 0) {
        dma_wait_for_idle();
      }
      if (blk + 1 >= n_blocks) {
        bin_prep_1d(&descs[0], dst[cur], st->fp16_dst + off, (size_t) elems * sizeof(__fp16), 0, 0, NULL);
        bin_dmstart_chain(descs, 1);
        dma_wait_for_idle();
      }
    }
  }
  if (t->sync != NULL) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

static inline bool htp_ops_binary_try_fp16_vtcm_dma(HtpOpsBinaryTaskState *state, int size) {
  if (state->kind != HTP_OPS_BINARY_TASK_FP16 || size < HTP_OPS_BINARY_DMA_MIN_FP16_ELEMS ||
      !htp_ops_binary_dma_op_supported(state->opType)) {
    return false;
  }
  const size_t    total_bytes = (size_t) size * sizeof(__fp16);
  const uintptr_t d_addr      = (uintptr_t) state->fp16_dst;
  const uintptr_t s0_addr     = (uintptr_t) state->fp16_src0;
  const uintptr_t s1_addr     = (uintptr_t) state->fp16_src1;
  // Disjoint or exact in-place aliasing is safe across 3-slot blocks; reject partial overlap.
  const bool      s0_ok = (d_addr == s0_addr) || (d_addr + total_bytes <= s0_addr) || (s0_addr + total_bytes <= d_addr);
  const bool      s1_ok = (d_addr == s1_addr) || (d_addr + total_bytes <= s1_addr) || (s1_addr + total_bytes <= d_addr);
  if (!s0_ok || !s1_ok) {
    return false;
  }
  const size_t vtcm_size = (size_t) vtcm_manager_get_vtcm_size();
  uint8_t     *vtcm_base = (uint8_t *) vtcm_manager_get_vtcm_base();
  if (vtcm_base == NULL || vtcm_size < 256u * 1024u) {
    return false;
  }
  int n_tasks = htp_ops_binary_pick_task_count(size, 2);
  if (n_tasks > HTP_OPS_BINARY_DMA_MAX_WORKERS) {
    n_tasks = HTP_OPS_BINARY_DMA_MAX_WORKERS;
  }
  if (n_tasks < 1) {
    n_tasks = 1;
  }
  size_t buf_bytes = HTP_OPS_BINARY_DMA_CHUNK_BYTES;
  while (buf_bytes >= 4096u && (size_t) n_tasks * 3u * 3u * buf_bytes + 4096u > vtcm_size) {
    buf_bytes >>= 1;
  }
  if (buf_bytes < 4096u) {
    return false;
  }
  const size_t slot_bytes   = 3u * buf_bytes;
  const size_t worker_bytes = 3u * slot_bytes;
  const int    blk_elems    = (int) (buf_bytes / sizeof(__fp16));

  const int total_blocks    = (size + HTP_OPS_BINARY_MT_FP16_GRAIN_ELEMS - 1) / HTP_OPS_BINARY_MT_FP16_GRAIN_ELEMS;
  const int blocks_per_task = (total_blocks + n_tasks - 1) / n_tasks;

  HtpOpsBinaryFp16DmaTask tasks[HTP_OPS_BINARY_DMA_MAX_WORKERS];
  worker_pool_job_t       jobs[HTP_OPS_BINARY_DMA_MAX_WORKERS];
  worker_synctoken_t      sync_ctx;
  const int               n_remote = n_tasks - 1;
  if (n_remote > 0) {
    worker_pool_synctoken_init(&sync_ctx, (unsigned int) n_remote);
  }
  for (int i = 0; i < n_tasks; ++i) {
    const int start_block = i * blocks_per_task;
    int       end_block   = start_block + blocks_per_task;
    if (end_block > total_blocks) {
      end_block = total_blocks;
    }
    const int start = start_block * HTP_OPS_BINARY_MT_FP16_GRAIN_ELEMS;
    int       end   = end_block * HTP_OPS_BINARY_MT_FP16_GRAIN_ELEMS;
    if (end > size) {
      end = size;
    }
    tasks[i].state        = state;
    tasks[i].vtcm_base    = vtcm_base;
    tasks[i].worker_bytes = worker_bytes;
    tasks[i].slot_bytes   = slot_bytes;
    tasks[i].buf_bytes    = buf_bytes;
    tasks[i].blk_elems    = blk_elems;
    tasks[i].start        = start;
    tasks[i].count        = end > start ? (end - start) : 0;
    tasks[i].slot_id      = i;
    tasks[i].sync         = (i > 0) ? &sync_ctx : NULL;
    if (i > 0) {
      jobs[i - 1].fptr = htp_ops_binary_fp16_dma_worker;
      jobs[i - 1].dptr = &tasks[i];
    }
  }
  int submitted = 1;
  if (n_remote > 0) {
    submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                  (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
  }
  htp_ops_binary_fp16_dma_worker(&tasks[0], 0);
  if (n_remote > 0) {
    if (submitted) {
      worker_pool_synctoken_wait(&sync_ctx);
    } else {
      for (int i = 1; i < n_tasks; ++i) {
        htp_ops_binary_fp16_dma_worker(&tasks[i], 0);
      }
      worker_pool_synctoken_wait(&sync_ctx);
    }
  }
  return true;
}

static inline void htp_ops_binary_run_task(HtpOpsBinaryTaskState* state, int size, int bytes) {
  if (bytes == 2 && htp_ops_binary_try_fp16_vtcm_dma(state, size)) {
    return;
  }
  state->task_id = 0;
  state->size = size;
  state->grain = (bytes == 2) ? HTP_OPS_BINARY_MT_FP16_GRAIN_ELEMS : HTP_OPS_BINARY_MT_INT32_GRAIN_ELEMS;

  const int n_tasks = htp_ops_binary_pick_task_count(size, bytes);
  if (n_tasks <= 1) {
    htp_ops_binary_dispatch_task_range(state, 0, size);
    return;
  }

  state->n_tasks = n_tasks;
  worker_pool_job_t job;
  job.fptr = htp_ops_binary_fixed_worker;

  const int n_remote = n_tasks - 1;
  worker_pool_synctoken_init(&(state->sync_ctx), n_remote);
  HtpOpsBinaryFixedTask* tasks = WORKER_POOL_STACK_ALLOC(HtpOpsBinaryFixedTask, n_tasks);
  worker_pool_job_t     *jobs            = WORKER_POOL_STACK_ALLOC(worker_pool_job_t, n_remote);
  const int total_blocks = (size + state->grain - 1) / state->grain;
  const int blocks_per_task = (total_blocks + n_tasks - 1) / n_tasks;
  for (int i = 0; i < n_tasks; ++i) {
    const int start_block = i * blocks_per_task;
    int end_block = start_block + blocks_per_task;
    if (end_block > total_blocks) {
      end_block = total_blocks;
    }
    const int start = start_block * state->grain;
    int end = end_block * state->grain;
    if (end > size) {
      end = size;
    }
    tasks[i].state = state;
    tasks[i].start = start;
    tasks[i].count = end - start;
    if (i > 0) {
      jobs[i - 1].fptr = htp_ops_binary_fixed_worker;
      jobs[i - 1].dptr = tasks + i;
    }
  }
  const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                          (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
  // Run slice 0 inline on Thread 0 while remote workers wake up and process slices 1..n_tasks-1.
  if (tasks[0].count > 0) {
    htp_ops_binary_dispatch_task_range(state, tasks[0].start, tasks[0].count);
  }
  if (submitted) {
    worker_pool_synctoken_wait(&(state->sync_ctx));
  } else {
    for (int i = 1; i < n_tasks; ++i) {
      if (tasks[i].count > 0) {
        htp_ops_binary_dispatch_task_range(state, tasks[i].start, tasks[i].count);
      }
      worker_pool_synctoken_jobdone(&(state->sync_ctx));
    }
    worker_pool_synctoken_wait(&(state->sync_ctx));
  }
}

static inline HVX_Vector htp_ops_binary_mul_silu_fp16_vec(HVX_Vector v0, HVX_Vector v1) {
  HVX_Vector silu_v1 = htp_ops_silu_pwl_fp16_vec(v1);
  return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, silu_v1));
}

static inline HVX_Vector htp_ops_binary_squared_difference_fp16_vec(HVX_Vector v0, HVX_Vector v1) {
  HVX_VectorPair v0_sf = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(v0));
  HVX_VectorPair v1_sf = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(v1));
  HVX_Vector d0 = Q6_Vqf32_vsub_VsfVsf(Q6_V_lo_W(v0_sf), Q6_V_lo_W(v1_sf));
  HVX_Vector d1 = Q6_Vqf32_vsub_VsfVsf(Q6_V_hi_W(v0_sf), Q6_V_hi_W(v1_sf));
  HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(d0, d0));
  HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(d1, d1));
  return Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(r0, r1));
}

static inline bool htp_ops_binary_supports_fp16_vector_tail(int opType) {
  return opType == HTP_OPS_BINARY_ADD || opType == HTP_OPS_BINARY_ADD_RELU || opType == HTP_OPS_BINARY_SUB ||
         opType == HTP_OPS_BINARY_MUL || opType == HTP_OPS_BINARY_SQUARED_DIFFERENCE || opType == HTP_OPS_BINARY_MAX ||
         opType == HTP_OPS_BINARY_MIN || opType == HTP_OPS_BINARY_MUL_SILU || opType == HTP_OPS_BINARY_MUL_SIGMOID;
}

static inline HVX_Vector htp_ops_binary_compute_fp16_vector(HVX_Vector v0, HVX_Vector v1, int opType) {
  switch (opType) {
    case HTP_OPS_BINARY_ADD:
      return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1));
    case HTP_OPS_BINARY_ADD_RELU: {
      HVX_Vector add = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1));
      return Q6_Vhf_vmax_VhfVhf(add, Q6_V_vzero());
    }
    case HTP_OPS_BINARY_SUB:
      return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v0, v1));
    case HTP_OPS_BINARY_MUL:
      return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, v1));
    case HTP_OPS_BINARY_SQUARED_DIFFERENCE: {
      return htp_ops_binary_squared_difference_fp16_vec(v0, v1);
    }
    case HTP_OPS_BINARY_DIV: {
      HVX_Vector inv_v1 = hvx_my_inv_vhf(v1);
      return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, inv_v1));
    }
    case HTP_OPS_BINARY_MAX:
      return Q6_Vhf_vmax_VhfVhf(v0, v1);
    case HTP_OPS_BINARY_MIN:
      return Q6_Vhf_vmin_VhfVhf(v0, v1);
    case HTP_OPS_BINARY_MUL_SILU: {
      return htp_ops_binary_mul_silu_fp16_vec(v0, v1);
    }
    case HTP_OPS_BINARY_MUL_SIGMOID:
      {
        HVX_Vector sig_v1 = htp_ops_sigmoid_fp16_pwl_vec(v1, Q6_V_vzero(), Q6_Vh_vsplat_R(0x3c00));
        return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, sig_v1));
      }
    default:
      return v0;
  }
}

static inline bool htp_ops_binary_store_fp16_tail(__fp16* dst, HVX_Vector vr, int remain) {
  if (remain <= 0) {
    return true;
  }
  if (htp_ops_binary_is_aligned_128(dst)) {
    HVX_VectorPred q = Q6_Q_vsetq_R(remain * (int)sizeof(__fp16));
    Q6_vmem_QRIV(q, (HVX_Vector*)dst, vr);
    return true;
  }

  // Predicate VMEM stores require aligned addresses. For short unaligned rows, keep the math in
  // HVX and copy only the valid bytes from an aligned stack vector.
  __fp16 tmp[128 / (int)sizeof(__fp16)] __attribute__((aligned(128)));
  vmem(tmp) = vr;
  memcpy(dst, tmp, remain * sizeof(__fp16));
  return true;
}

static inline bool htp_ops_binary_compute_fp16_tail(__fp16* dst, const __fp16* src0,
                                                   const __fp16* src1, int remain, int opType) {
  const int vec_len = 128 / (int) sizeof(__fp16);
  if (remain <= 0 || remain >= vec_len || !htp_ops_binary_supports_fp16_vector_tail(opType)) {
    return false;
  }
  __fp16 tmp0[vec_len] __attribute__((aligned(128))) = {};
  __fp16 tmp1[vec_len] __attribute__((aligned(128))) = {};
  for (int j = 0; j < remain; ++j) {
    tmp0[j] = src0[j];
    tmp1[j] = src1[j];
  }
  HVX_Vector v0 = vmem(tmp0);
  HVX_Vector v1 = vmem(tmp1);
  HVX_Vector vr = htp_ops_binary_compute_fp16_vector(v0, v1, opType);
  return htp_ops_binary_store_fp16_tail(dst, vr, remain);
}

static inline bool htp_ops_binary_compute_fp16_rhs_scalar_tail(__fp16* dst, const __fp16* src0,
                                                               _Float16 val1, int remain, int opType) {
  const int vec_len = 128 / (int) sizeof(__fp16);
  if (remain <= 0 || remain >= vec_len || !htp_ops_binary_supports_fp16_vector_tail(opType)) {
    return false;
  }
  __fp16 tmp0[vec_len] __attribute__((aligned(128))) = {};
  for (int j = 0; j < remain; ++j) {
    tmp0[j] = src0[j];
  }
  uint16_t v1_u16 = *(uint16_t*)&val1;
  HVX_Vector v0 = vmem(tmp0);
  HVX_Vector v1 = Q6_Vh_vsplat_R(v1_u16);
  HVX_Vector vr = htp_ops_binary_compute_fp16_vector(v0, v1, opType);
  return htp_ops_binary_store_fp16_tail(dst, vr, remain);
}

static inline bool htp_ops_binary_compute_fp16_rhs_scalar_short(__fp16* dst, const __fp16* src0,
                                                                _Float16 val1, int size, int opType,
                                                                bool canOverread) {
  const int vec_len = 128 / (int)sizeof(__fp16);
  if (size <= 0 || size >= vec_len || !htp_ops_binary_supports_fp16_vector_tail(opType)) {
    return false;
  }
  if (!canOverread) {
    return htp_ops_binary_compute_fp16_rhs_scalar_tail(dst, src0, val1, size, opType);
  }
  uint16_t v1_u16 = *(uint16_t*)&val1;
  HVX_Vector v0 = vmemu((const HVX_Vector*)src0);
  HVX_Vector v1 = Q6_Vh_vsplat_R(v1_u16);
  HVX_Vector vr = htp_ops_binary_compute_fp16_vector(v0, v1, opType);
  vstu_variable(dst, (uint32_t)(size * (int)sizeof(__fp16)), vr);
  return true;
}

static inline bool htp_ops_binary_compute_fp16_rhs_scalar_short_pair(__fp16* dst0, const __fp16* src0,
                                                                     _Float16 val0, _Float16 val1,
                                                                     int size, int opType,
                                                                     bool canOverreadTail) {
  const int vec_len = 128 / (int)sizeof(__fp16);
  if (size <= vec_len / 2 || size >= vec_len || !htp_ops_binary_supports_fp16_vector_tail(opType)) {
    return false;
  }

  uint16_t v0_u16 = *(uint16_t*)&val0;
  uint16_t v1_u16 = *(uint16_t*)&val1;
  HVX_Vector s0 = Q6_Vh_vsplat_R(v0_u16);
  HVX_Vector s1 = Q6_Vh_vsplat_R(v1_u16);
  HVX_VectorPred q0 = Q6_Q_vsetq_R(size * (int)sizeof(__fp16));
  HVX_Vector smix = Q6_V_vmux_QVV(q0, s0, s1);
  HVX_Vector a0 = vmemu((const HVX_Vector*)src0);
  HVX_Vector r0 = htp_ops_binary_compute_fp16_vector(a0, smix, opType);
  vmemu((HVX_Vector*)dst0) = r0;

  const int overlap = vec_len - size;
  const int tail = size - overlap;
  if (tail <= 0) {
    return true;
  }
  __fp16* dstTail = dst0 + vec_len;
  const __fp16* srcTail = src0 + vec_len;
  if (canOverreadTail) {
    HVX_Vector a1 = vmemu((const HVX_Vector*)srcTail);
    HVX_Vector r1 = htp_ops_binary_compute_fp16_vector(a1, s1, opType);
    vstu_variable(dstTail, (uint32_t)(tail * (int)sizeof(__fp16)), r1);
    return true;
  }
  return htp_ops_binary_compute_fp16_rhs_scalar_tail(dstTail, srcTail, val1, tail, opType);
}

static inline bool htp_ops_binary_compute_fp16_lhs_scalar_tail(__fp16* dst, _Float16 val0,
                                                               const __fp16* src1, int remain, int opType) {
  const int vec_len = 128 / (int) sizeof(__fp16);
  if (remain <= 0 || remain >= vec_len || !htp_ops_binary_supports_fp16_vector_tail(opType)) {
    return false;
  }
  __fp16 tmp1[vec_len] __attribute__((aligned(128))) = {};
  for (int j = 0; j < remain; ++j) {
    tmp1[j] = src1[j];
  }
  uint16_t v0_u16 = *(uint16_t*)&val0;
  HVX_Vector v0 = Q6_Vh_vsplat_R(v0_u16);
  HVX_Vector v1 = vmem(tmp1);
  HVX_Vector vr = htp_ops_binary_compute_fp16_vector(v0, v1, opType);
  return htp_ops_binary_store_fp16_tail(dst, vr, remain);
}

static inline void htp_ops_binary_compute_fp16_chunk(__fp16* __restrict dst,
                                                     const __fp16* __restrict src0,
                                                     const __fp16* __restrict src1,
                                                     int size, int opType) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  if (opType == HTP_OPS_BINARY_ADD) {
    const __fp16* src0_ptr = src0;
    const __fp16* src1_ptr = src1;
    __fp16* dst_ptr = dst;
    const int     vec4_len = vec_len * 4;
    const int     vec4_end = vec_end & -vec4_len;
    for (; i < vec4_end; i += vec4_len) {
      HVX_Vector a0               = vmem(src0_ptr);
      HVX_Vector b0               = vmem(src1_ptr);
      HVX_Vector a1               = vmem(src0_ptr + vec_len);
      HVX_Vector b1               = vmem(src1_ptr + vec_len);
      HVX_Vector a2               = vmem(src0_ptr + vec_len * 2);
      HVX_Vector b2               = vmem(src1_ptr + vec_len * 2);
      HVX_Vector a3               = vmem(src0_ptr + vec_len * 3);
      HVX_Vector b3               = vmem(src1_ptr + vec_len * 3);
      vmem(dst_ptr)               = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a0, b0));
      vmem(dst_ptr + vec_len)     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a1, b1));
      vmem(dst_ptr + vec_len * 2) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a2, b2));
      vmem(dst_ptr + vec_len * 3) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a3, b3));
      src0_ptr += vec4_len;
      src1_ptr += vec4_len;
      dst_ptr += vec4_len;
    }
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0 = vmem(src0_ptr);
      HVX_Vector v1 = vmem(src1_ptr);
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1));
      vmem(dst_ptr) = vr;
      src0_ptr += vec_len;
      src1_ptr += vec_len;
      dst_ptr += vec_len;
    }
  } else if (opType == HTP_OPS_BINARY_ADD_RELU) {
    HVX_Vector zero_v = Q6_V_vzero();
    const __fp16* src0_ptr = src0;
    const __fp16* src1_ptr = src1;
    __fp16* dst_ptr = dst;
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0 = vmem(src0_ptr);
      HVX_Vector v1 = vmem(src1_ptr);
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1));
      vmem(dst_ptr) = Q6_Vhf_vmax_VhfVhf(vr, zero_v);
      src0_ptr += vec_len;
      src1_ptr += vec_len;
      dst_ptr += vec_len;
    }
  } else if (opType == HTP_OPS_BINARY_SUB) {
    const __fp16* src0_ptr = src0;
    const __fp16* src1_ptr = src1;
    __fp16* dst_ptr = dst;
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0 = vmem(src0_ptr);
      HVX_Vector v1 = vmem(src1_ptr);
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v0, v1));
      vmem(dst_ptr) = vr;
      src0_ptr += vec_len;
      src1_ptr += vec_len;
      dst_ptr += vec_len;
    }
  } else if (opType == HTP_OPS_BINARY_MUL) {
    const __fp16* src0_ptr = src0;
    const __fp16* src1_ptr = src1;
    __fp16* dst_ptr = dst;
    const int     vec4_len = vec_len * 4;
    const int     vec4_end = vec_end & -vec4_len;
    for (; i < vec4_end; i += vec4_len) {
      HVX_Vector a0               = vmem(src0_ptr);
      HVX_Vector b0               = vmem(src1_ptr);
      HVX_Vector a1               = vmem(src0_ptr + vec_len);
      HVX_Vector b1               = vmem(src1_ptr + vec_len);
      HVX_Vector a2               = vmem(src0_ptr + vec_len * 2);
      HVX_Vector b2               = vmem(src1_ptr + vec_len * 2);
      HVX_Vector a3               = vmem(src0_ptr + vec_len * 3);
      HVX_Vector b3               = vmem(src1_ptr + vec_len * 3);
      vmem(dst_ptr)               = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, b0));
      vmem(dst_ptr + vec_len)     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a1, b1));
      vmem(dst_ptr + vec_len * 2) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a2, b2));
      vmem(dst_ptr + vec_len * 3) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a3, b3));
      src0_ptr += vec4_len;
      src1_ptr += vec4_len;
      dst_ptr += vec4_len;
    }
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0 = vmem(src0_ptr);
      HVX_Vector v1 = vmem(src1_ptr);
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, v1));
      vmem(dst_ptr) = vr;
      src0_ptr += vec_len;
      src1_ptr += vec_len;
      dst_ptr += vec_len;
    }
  } else if (opType == HTP_OPS_BINARY_SQUARED_DIFFERENCE) {
    const __fp16* src0_ptr = src0;
    const __fp16* src1_ptr = src1;
    __fp16* dst_ptr = dst;
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0 = vmem(src0_ptr);
      HVX_Vector v1 = vmem(src1_ptr);
      vmem(dst_ptr) = htp_ops_binary_squared_difference_fp16_vec(v0, v1);
      src0_ptr += vec_len;
      src1_ptr += vec_len;
      dst_ptr += vec_len;
    }
  } else if (opType == HTP_OPS_BINARY_MAX) {
    const __fp16* src0_ptr = src0;
    const __fp16* src1_ptr = src1;
    __fp16* dst_ptr = dst;
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0 = vmem(src0_ptr);
      HVX_Vector v1 = vmem(src1_ptr);
      vmem(dst_ptr) = Q6_Vhf_vmax_VhfVhf(v0, v1);
      src0_ptr += vec_len;
      src1_ptr += vec_len;
      dst_ptr += vec_len;
    }
  } else if (opType == HTP_OPS_BINARY_MIN) {
    const __fp16* src0_ptr = src0;
    const __fp16* src1_ptr = src1;
    __fp16* dst_ptr = dst;
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0 = vmem(src0_ptr);
      HVX_Vector v1 = vmem(src1_ptr);
      vmem(dst_ptr) = Q6_Vhf_vmin_VhfVhf(v0, v1);
      src0_ptr += vec_len;
      src1_ptr += vec_len;
      dst_ptr += vec_len;
    }
  } else if (opType == HTP_OPS_BINARY_MUL_SILU) {
    const __fp16* src0_ptr = src0;
    const __fp16* src1_ptr = src1;
    __fp16* dst_ptr = dst;
#if HTP_OPS_PWL_LEARNED8
    const HVX_Vector lut_idx   = *((const HVX_Vector *) htp_ops_silu_learned_index_lut);
    const HVX_Vector lut_slope = *((const HVX_Vector *) htp_ops_silu_learned_slope);
    const HVX_Vector lut_bias  = *((const HVX_Vector *) htp_ops_silu_learned_bias);
#else
    const HVX_Vector lut_idx   = Q6_V_vzero();
    const HVX_Vector lut_slope = Q6_V_vzero();
    const HVX_Vector lut_bias  = Q6_V_vzero();
#endif
    const int vec2_len = vec_len * 2;
    const int vec2_end = vec_end & -vec2_len;
    for (; i < vec2_end; i += vec2_len) {
      HVX_Vector v0           = vmem(src0_ptr);
      HVX_Vector v1           = vmem(src1_ptr);
      HVX_Vector v0_next = vmem(src0_ptr + vec_len);
      HVX_Vector v1_next = vmem(src1_ptr + vec_len);
      HVX_Vector s0           = htp_ops_silu_pwl_fp16_vec_preloaded(v1, lut_idx, lut_slope, lut_bias);
      HVX_Vector s1           = htp_ops_silu_pwl_fp16_vec_preloaded(v1_next, lut_idx, lut_slope, lut_bias);
      vmem(dst_ptr)           = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, s0));
      vmem(dst_ptr + vec_len) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0_next, s1));
      src0_ptr += vec2_len;
      src1_ptr += vec2_len;
      dst_ptr += vec2_len;
    }
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0 = vmem(src0_ptr);
      HVX_Vector v1 = vmem(src1_ptr);
      HVX_Vector s0 = htp_ops_silu_pwl_fp16_vec_preloaded(v1, lut_idx, lut_slope, lut_bias);
      vmem(dst_ptr) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, s0));
      src0_ptr += vec_len;
      src1_ptr += vec_len;
      dst_ptr += vec_len;
    }
  } else if (opType == HTP_OPS_BINARY_MUL_SIGMOID) {
    const __fp16    *src0_ptr = src0;
    const __fp16    *src1_ptr = src1;
    __fp16          *dst_ptr  = dst;
    const HVX_Vector zero_v   = Q6_V_vzero();
    const HVX_Vector one_v    = Q6_Vh_vsplat_R(0x3c00);
    const int        vec2_len = vec_len * 2;
    const int        vec2_end = vec_end & -vec2_len;
    const bool       aligned =
      htp_ops_binary_is_aligned_128(dst) && htp_ops_binary_is_aligned_128(src0) && htp_ops_binary_is_aligned_128(src1);
    if (aligned) {
      for (; i < vec2_end; i += vec2_len) {
        HVX_Vector a0           = vmem(src0_ptr);
        HVX_Vector b0           = vmem(src1_ptr);
        HVX_Vector a1           = vmem(src0_ptr + vec_len);
        HVX_Vector b1           = vmem(src1_ptr + vec_len);
        HVX_Vector s0           = htp_ops_sigmoid_fp16_pwl_vec(b0, zero_v, one_v);
        HVX_Vector s1           = htp_ops_sigmoid_fp16_pwl_vec(b1, zero_v, one_v);
        vmem(dst_ptr)           = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, s0));
        vmem(dst_ptr + vec_len) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a1, s1));
        src0_ptr += vec2_len;
        src1_ptr += vec2_len;
        dst_ptr += vec2_len;
      }
      for (; i < vec_end; i += vec_len) {
        HVX_Vector a0 = vmem(src0_ptr);
        HVX_Vector b0 = vmem(src1_ptr);
        HVX_Vector s0 = htp_ops_sigmoid_fp16_pwl_vec(b0, zero_v, one_v);
        vmem(dst_ptr) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, s0));
        src0_ptr += vec_len;
        src1_ptr += vec_len;
        dst_ptr += vec_len;
      }
    } else {
      for (; i < vec_end; i += vec_len) {
        HVX_Vector a0                 = vmemu((const HVX_Vector *) src0_ptr);
        HVX_Vector b0                 = vmemu((const HVX_Vector *) src1_ptr);
        HVX_Vector s0                 = htp_ops_sigmoid_fp16_pwl_vec(b0, zero_v, one_v);
        vmemu((HVX_Vector *) dst_ptr) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, s0));
        src0_ptr += vec_len;
        src1_ptr += vec_len;
        dst_ptr += vec_len;
      }
    }
  }
  if (i < size && htp_ops_binary_compute_fp16_tail(dst + i, src0 + i, src1 + i, size - i, opType)) {
    return;
  }
  for (; i < size; ++i) {
    dst[i] = htp_ops_binary_apply_fp16(src0[i], src1[i], opType);
  }
}

static inline void htp_ops_binary_compute_fp16_rhs_scalar_chunk(__fp16* dst, const __fp16* src0,
                                                                _Float16 val1, int size, int opType,
                                                                HtpOpsBinaryLoadFunc memLoadFunc) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  uint16_t v1_u16 = *(uint16_t*)&val1;
  HVX_Vector v1_vec = Q6_Vh_vsplat_R(v1_u16);
  if (opType == HTP_OPS_BINARY_ADD) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0 = memLoadFunc((const HVX_Vector*)(src0 + i));
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1_vec));
      vmemu(dst + i) = vr;
    }
  } else if (opType == HTP_OPS_BINARY_ADD_RELU) {
    HVX_Vector zero_v = Q6_V_vzero();
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0 = memLoadFunc((const HVX_Vector*)(src0 + i));
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1_vec));
      vmemu(dst + i) = Q6_Vhf_vmax_VhfVhf(vr, zero_v);
    }
  } else if (opType == HTP_OPS_BINARY_SUB) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0 = memLoadFunc((const HVX_Vector*)(src0 + i));
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v0, v1_vec));
      vmemu(dst + i) = vr;
    }
  } else if (opType == HTP_OPS_BINARY_MUL) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0 = memLoadFunc((const HVX_Vector*)(src0 + i));
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, v1_vec));
      vmemu(dst + i) = vr;
    }
  } else if (opType == HTP_OPS_BINARY_SQUARED_DIFFERENCE) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0 = memLoadFunc((const HVX_Vector*)(src0 + i));
      vmemu(dst + i) = htp_ops_binary_squared_difference_fp16_vec(v0, v1_vec);
    }
  } else if (opType == HTP_OPS_BINARY_MAX) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0 = memLoadFunc((const HVX_Vector*)(src0 + i));
      vmemu(dst + i) = Q6_Vhf_vmax_VhfVhf(v0, v1_vec);
    }
  } else if (opType == HTP_OPS_BINARY_MIN) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0 = memLoadFunc((const HVX_Vector*)(src0 + i));
      vmemu(dst + i) = Q6_Vhf_vmin_VhfVhf(v0, v1_vec);
    }
  } else if (opType == HTP_OPS_BINARY_MUL_SILU) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0 = memLoadFunc((const HVX_Vector*)(src0 + i));
      HVX_Vector vr = htp_ops_binary_mul_silu_fp16_vec(v0, v1_vec);
      vmemu(dst + i) = vr;
    }
  } else if (opType == HTP_OPS_BINARY_MUL_SIGMOID) {
    HVX_Vector sig_v1 = htp_ops_sigmoid_fp16_pwl_vec(v1_vec, Q6_V_vzero(), Q6_Vh_vsplat_R(0x3c00));
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v0  = memLoadFunc((const HVX_Vector *) (src0 + i));
      vmemu(dst + i) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, sig_v1));
    }
  }
  if (i < size && htp_ops_binary_compute_fp16_rhs_scalar_tail(dst + i, src0 + i, val1, size - i, opType)) {
    return;
  }
  for (; i < size; ++i) {
    dst[i] = htp_ops_binary_apply_fp16(src0[i], val1, opType);
  }
}

static inline void htp_ops_binary_compute_fp16_lhs_scalar_chunk(__fp16* dst, _Float16 val0,
                                                                const __fp16* src1, int size, int opType,
                                                                HtpOpsBinaryLoadFunc memLoadFunc) {
  int i = 0;
  const int vec_len = 128 / (int)sizeof(__fp16);
  uint16_t v0_u16 = *(uint16_t*)&val0;
  HVX_Vector v0_vec = Q6_Vh_vsplat_R(v0_u16);
  if (opType == HTP_OPS_BINARY_ADD) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1 = memLoadFunc((const HVX_Vector*)(src1 + i));
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v0_vec, v1));
      vmemu(dst + i) = vr;
    }
  } else if (opType == HTP_OPS_BINARY_ADD_RELU) {
    HVX_Vector zero_v = Q6_V_vzero();
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1 = memLoadFunc((const HVX_Vector*)(src1 + i));
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v0_vec, v1));
      vmemu(dst + i) = Q6_Vhf_vmax_VhfVhf(vr, zero_v);
    }
  } else if (opType == HTP_OPS_BINARY_SUB) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1 = memLoadFunc((const HVX_Vector*)(src1 + i));
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v0_vec, v1));
      vmemu(dst + i) = vr;
    }
  } else if (opType == HTP_OPS_BINARY_MUL) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1 = memLoadFunc((const HVX_Vector*)(src1 + i));
      HVX_Vector vr = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0_vec, v1));
      vmemu(dst + i) = vr;
    }
  } else if (opType == HTP_OPS_BINARY_SQUARED_DIFFERENCE) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1 = memLoadFunc((const HVX_Vector*)(src1 + i));
      vmemu(dst + i) = htp_ops_binary_squared_difference_fp16_vec(v0_vec, v1);
    }
  } else if (opType == HTP_OPS_BINARY_MAX) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1 = memLoadFunc((const HVX_Vector*)(src1 + i));
      vmemu(dst + i) = Q6_Vhf_vmax_VhfVhf(v0_vec, v1);
    }
  } else if (opType == HTP_OPS_BINARY_MIN) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1 = memLoadFunc((const HVX_Vector*)(src1 + i));
      vmemu(dst + i) = Q6_Vhf_vmin_VhfVhf(v0_vec, v1);
    }
  } else if (opType == HTP_OPS_BINARY_MUL_SILU) {
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1 = memLoadFunc((const HVX_Vector*)(src1 + i));
      HVX_Vector vr = htp_ops_binary_mul_silu_fp16_vec(v0_vec, v1);
      vmemu(dst + i) = vr;
    }
  } else if (opType == HTP_OPS_BINARY_MUL_SIGMOID) {
    HVX_Vector zero_v = Q6_V_vzero();
    HVX_Vector one_v  = Q6_Vh_vsplat_R(0x3c00);
    for (; i <= size - vec_len; i += vec_len) {
      HVX_Vector v1     = memLoadFunc((const HVX_Vector *) (src1 + i));
      HVX_Vector sig_v1 = htp_ops_sigmoid_fp16_pwl_vec(v1, zero_v, one_v);
      vmemu(dst + i)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0_vec, sig_v1));
    }
  }
  if (i < size && htp_ops_binary_compute_fp16_lhs_scalar_tail(dst + i, val0, src1 + i, size - i, opType)) {
    return;
  }
  for (; i < size; ++i) {
    dst[i] = htp_ops_binary_apply_fp16(val0, src1[i], opType);
  }
}

static inline void htp_ops_binary_compute_int32_chunk(int32_t* dst, const int32_t* src0,
                                                      const int32_t* src1, int size, int opType) {
  for (int i = 0; i < size; ++i) {
    dst[i] = htp_ops_binary_apply_int32(src0[i], src1[i], opType);
  }
}

static inline void htp_ops_binary_compute_int32_rhs_scalar_chunk(int32_t* dst, const int32_t* src0,
                                                                 int32_t val1, int size, int opType) {
  for (int i = 0; i < size; ++i) {
    dst[i] = htp_ops_binary_apply_int32(src0[i], val1, opType);
  }
}

static inline void htp_ops_binary_compute_int32_lhs_scalar_chunk(int32_t* dst, int32_t val0,
                                                                 const int32_t* src1, int size, int opType) {
  for (int i = 0; i < size; ++i) {
    dst[i] = htp_ops_binary_apply_int32(val0, src1[i], opType);
  }
}

static inline int htp_ops_binary_broadcast_offset(int index, int dims, const int32_t* outDims,
                                                  const int32_t* strides) {
  int offset = 0;
  for (int d = dims - 1; d >= 0; --d) {
    const int coord = index % outDims[d];
    index /= outDims[d];
    offset += coord * strides[d];
  }
  return offset;
}

typedef struct {
  __fp16            *dst;
  const __fp16      *src0;
  const __fp16      *src1;
  int32_t            outer_dims[8];
  int32_t            outer_s0[8];
  int32_t            outer_s1[8];
  int                outer_nd;
  int                inner;
  int                mode;  // 0: rhs_scalar (1,0), 1: lhs_scalar (0,1), 2: vec_vec (1,1)
  int                opType;
  worker_synctoken_t sync_ctx;
} HtpOpsBinaryBcastFp16State;

typedef struct {
  const HtpOpsBinaryBcastFp16State *state;
  int                               row_begin;
  int                               row_end;
  worker_synctoken_t               *sync;
} HtpOpsBinaryBcastFp16Task;

static inline void htp_ops_binary_compute_fp16_unaligned_vec_row(__fp16 *dst, const __fp16 *src0, const __fp16 *src1,
                                                                 int size, int opType) {
  int i = 0;
  if (htp_ops_binary_supports_fp16_vector_tail(opType)) {
    const int vec_len = 128 / (int) sizeof(__fp16);
    const int vec_end = size & -vec_len;
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v0                   = vmemu((const HVX_Vector *) (src0 + i));
      HVX_Vector v1                   = vmemu((const HVX_Vector *) (src1 + i));
      vmemu((HVX_Vector *) (dst + i)) = htp_ops_binary_compute_fp16_vector(v0, v1, opType);
    }
    if (i < size && htp_ops_binary_compute_fp16_tail(dst + i, src0 + i, src1 + i, size - i, opType)) {
      return;
    }
  }
  for (; i < size; ++i) {
    dst[i] = htp_ops_binary_apply_fp16(src0[i], src1[i], opType);
  }
}

static void htp_ops_binary_bcast_fp16_worker(void *data, int worker_index) {
  (void) worker_index;
  const HtpOpsBinaryBcastFp16Task  *task = (const HtpOpsBinaryBcastFp16Task *) data;
  const HtpOpsBinaryBcastFp16State *st   = task->state;

  const int row_begin = task->row_begin;
  const int row_end   = task->row_end;
  const int inner     = st->inner;
  const int opType    = st->opType;
  const int outer_nd  = st->outer_nd;

  if (row_begin < row_end) {
    int32_t coord[8] = { 0 };
    int64_t off0     = 0;
    int64_t off1     = 0;
    int     idx      = row_begin;
    for (int d = outer_nd - 1; d >= 0; --d) {
      const int c = idx % st->outer_dims[d];
      idx /= st->outer_dims[d];
      coord[d] = c;
      off0 += (int64_t) c * st->outer_s0[d];
      off1 += (int64_t) c * st->outer_s1[d];
    }

    const bool fast_vec64 = (inner == 64 && htp_ops_binary_supports_fp16_vector_tail(opType));
    for (int r = row_begin; r < row_end; ++r) {
      __fp16       *dst_row = st->dst + (int64_t) r * inner;
      const __fp16 *s0_row  = st->src0 + off0;
      const __fp16 *s1_row  = st->src1 + off1;

      if (st->mode == 0) {
        if (fast_vec64) {
          uint16_t u16;
          memcpy(&u16, s1_row, sizeof(u16));
          HVX_Vector v0                 = vmemu((const HVX_Vector *) s0_row);
          HVX_Vector v1                 = Q6_Vh_vsplat_R(u16);
          vmemu((HVX_Vector *) dst_row) = htp_ops_binary_compute_fp16_vector(v0, v1, opType);
        } else {
          htp_ops_binary_compute_fp16_rhs_scalar_chunk(dst_row, s0_row, *s1_row, inner, opType,
                                                       htp_ops_binary_pick_load_func(s0_row));
        }
      } else if (st->mode == 1) {
        if (fast_vec64) {
          uint16_t u16;
          memcpy(&u16, s0_row, sizeof(u16));
          HVX_Vector v0                 = Q6_Vh_vsplat_R(u16);
          HVX_Vector v1                 = vmemu((const HVX_Vector *) s1_row);
          vmemu((HVX_Vector *) dst_row) = htp_ops_binary_compute_fp16_vector(v0, v1, opType);
        } else {
          htp_ops_binary_compute_fp16_lhs_scalar_chunk(dst_row, *s0_row, s1_row, inner, opType,
                                                       htp_ops_binary_pick_load_func(s1_row));
        }
      } else {
        htp_ops_binary_compute_fp16_unaligned_vec_row(dst_row, s0_row, s1_row, inner, opType);
      }

      if (r + 1 < row_end) {
        for (int d = outer_nd - 1; d >= 0; --d) {
          coord[d]++;
          off0 += st->outer_s0[d];
          off1 += st->outer_s1[d];
          if (coord[d] < st->outer_dims[d]) {
            break;
          }
          off0 -= (int64_t) coord[d] * st->outer_s0[d];
          off1 -= (int64_t) coord[d] * st->outer_s1[d];
          coord[d] = 0;
        }
      }
    }
  }

  if (task->sync != NULL) {
    worker_pool_synctoken_jobdone(task->sync);
  }
}

static inline bool htp_ops_binary_try_broadcast_fp16_fast(__fp16 *dst, const __fp16 *src0, const __fp16 *src1,
                                                          int32_t outSize, int32_t opType, int dims,
                                                          const int32_t *outDims, const int32_t *in0Strides,
                                                          const int32_t *in1Strides) {
  if (!htp_ops_binary_supports_fp16_vector_tail(opType)) {
    return false;
  }

  // Collapse unit dimensions (size == 1) and merge adjacent contiguous dimensions.
  int32_t cDims[8];
  int32_t cS0[8];
  int32_t cS1[8];
  int     nd = 0;
  for (int d = 0; d < dims; ++d) {
    if (in0Strides[d] < 0 || in1Strides[d] < 0) {
      return false;
    }
    if (outDims[d] == 1) {
      continue;
    }
    if (nd > 0 && (int64_t) cS0[nd - 1] == (int64_t) in0Strides[d] * outDims[d] &&
        (int64_t) cS1[nd - 1] == (int64_t) in1Strides[d] * outDims[d]) {
      cDims[nd - 1] *= outDims[d];
      cS0[nd - 1] = in0Strides[d];
      cS1[nd - 1] = in1Strides[d];
    } else {
      cDims[nd] = outDims[d];
      cS0[nd]   = in0Strides[d];
      cS1[nd]   = in1Strides[d];
      ++nd;
    }
  }
  if (nd == 0) {
    dst[0] = htp_ops_binary_apply_fp16(src0[0], src1[0], opType);
    return true;
  }

  const int last = nd - 1;
  int       mode = -1;
  if (cS0[last] == 1 && cS1[last] == 0) {
    mode = 0;
  } else if (cS0[last] == 0 && cS1[last] == 1) {
    mode = 1;
  } else if (cS0[last] == 1 && cS1[last] == 1) {
    mode = 2;
  } else {
    return false;
  }

  // Verify aliasing safety for in-place / parallel execution.
  bool    s0_identity = true;
  bool    s1_identity = true;
  int64_t expect_s    = 1;
  int64_t max_off0    = 0;
  int64_t max_off1    = 0;
  for (int d = nd - 1; d >= 0; --d) {
    if (cS0[d] != expect_s) {
      s0_identity = false;
    }
    if (cS1[d] != expect_s) {
      s1_identity = false;
    }
    expect_s *= cDims[d];
    max_off0 += (int64_t) (cDims[d] - 1) * cS0[d];
    max_off1 += (int64_t) (cDims[d] - 1) * cS1[d];
  }
  const uintptr_t dst_lo = (uintptr_t) dst;
  const uintptr_t dst_hi = dst_lo + (size_t) outSize * sizeof(__fp16);
  const uintptr_t s0_lo  = (uintptr_t) src0;
  const uintptr_t s0_hi  = s0_lo + (size_t) (max_off0 + 1) * sizeof(__fp16);
  const uintptr_t s1_lo  = (uintptr_t) src1;
  const uintptr_t s1_hi  = s1_lo + (size_t) (max_off1 + 1) * sizeof(__fp16);
  const bool      s0_ov  = !(s0_hi <= dst_lo || dst_hi <= s0_lo);
  const bool      s1_ov  = !(s1_hi <= dst_lo || dst_hi <= s1_lo);
  if ((s0_ov && !(dst == src0 && s0_identity)) || (s1_ov && !(dst == src1 && s1_identity))) {
    return false;
  }

  // Single collapsed contiguous dimension (e.g. decode row_mul [16, 1, 64] -> [1024] with scalar rhs).
  if (nd == 1) {
    if (mode == 2 && (!htp_ops_binary_is_aligned_128(dst) || !htp_ops_binary_is_aligned_128(src0) ||
                      !htp_ops_binary_is_aligned_128(src1))) {
      htp_ops_binary_compute_fp16_unaligned_vec_row(dst, src0, src1, outSize, opType);
      return true;
    }
    HtpOpsBinaryTaskState task_state = {};
    task_state.opType                = opType;
    task_state.fp16_dst              = dst;
    if (mode == 0) {
      task_state.kind        = HTP_OPS_BINARY_TASK_FP16_RHS_SCALAR;
      task_state.fp16_src0   = src0;
      task_state.fp16_scalar = src1[0];
    } else if (mode == 1) {
      task_state.kind        = HTP_OPS_BINARY_TASK_FP16_LHS_SCALAR;
      task_state.fp16_src1   = src1;
      task_state.fp16_scalar = src0[0];
    } else {
      task_state.kind      = HTP_OPS_BINARY_TASK_FP16;
      task_state.fp16_src0 = src0;
      task_state.fp16_src1 = src1;
    }
    htp_ops_binary_run_task(&task_state, outSize, 2);
    return true;
  }

  const int inner = cDims[last];
  const int outer = outSize / inner;

  HtpOpsBinaryBcastFp16State st = {};
  st.dst                        = dst;
  st.src0                       = src0;
  st.src1                       = src1;
  st.outer_nd                   = nd - 1;
  for (int d = 0; d < st.outer_nd; ++d) {
    st.outer_dims[d] = cDims[d];
    st.outer_s0[d]   = cS0[d];
    st.outer_s1[d]   = cS1[d];
  }
  st.inner  = inner;
  st.mode   = mode;
  st.opType = opType;

  int n_tasks = htp_ops_binary_pick_task_count(outSize, 2);
  if (n_tasks > outer) {
    n_tasks = outer;
  }
  if (n_tasks <= 1) {
    HtpOpsBinaryBcastFp16Task task = { &st, 0, outer, NULL };
    htp_ops_binary_bcast_fp16_worker(&task, 0);
    return true;
  }

  const int n_remote = n_tasks - 1;
  worker_pool_synctoken_init(&st.sync_ctx, n_remote);
  HtpOpsBinaryBcastFp16Task *tasks         = WORKER_POOL_STACK_ALLOC(HtpOpsBinaryBcastFp16Task, n_tasks);
  worker_pool_job_t         *jobs          = WORKER_POOL_STACK_ALLOC(worker_pool_job_t, n_remote);
  const int                  rows_per_task = (outer + n_tasks - 1) / n_tasks;
  for (int i = 0; i < n_tasks; ++i) {
    const int r0 = i * rows_per_task;
    int       r1 = r0 + rows_per_task;
    if (r1 > outer) {
      r1 = outer;
    }
    tasks[i].state     = &st;
    tasks[i].row_begin = r0;
    tasks[i].row_end   = r1;
    tasks[i].sync      = (i > 0) ? &st.sync_ctx : NULL;
    if (i > 0) {
      jobs[i - 1].fptr = htp_ops_binary_bcast_fp16_worker;
      jobs[i - 1].dptr = &tasks[i];
    }
  }
  const int submitted = (n_remote == 1) ? (worker_pool_submit(NULL, jobs[0]) == 0) :
                                          (worker_pool_enqueue_batch(NULL, jobs, (unsigned int) n_remote) == 0);
  htp_ops_binary_bcast_fp16_worker(&tasks[0], 0);
  if (submitted) {
    worker_pool_synctoken_wait(&st.sync_ctx);
  } else {
    for (int i = 1; i < n_tasks; ++i) {
      htp_ops_binary_bcast_fp16_worker(&tasks[i], 0);
    }
    worker_pool_synctoken_wait(&st.sync_ctx);
  }
  return true;
}

static inline bool htp_ops_binary_try_broadcast(uint8_t* dst, const uint8_t* src0, const uint8_t* src1,
                                                int32_t outSize, int32_t opType, int32_t bytes,
                                                int32_t inputBytes, int32_t inputIsFloat,
                                                int32_t outputIsFloat,
                                                const int32_t* broadcastParams,
                                                int32_t broadcastParamCount) {
  if (broadcastParams == nullptr || broadcastParamCount < 25) {
    return false;
  }
  const int dims = broadcastParams[0];
  if (dims <= 0 || dims > 8) {
    return false;
  }
  const int32_t* outDims = broadcastParams + 1;
  const int32_t* in0Strides = broadcastParams + 9;
  const int32_t* in1Strides = broadcastParams + 17;

  int size = 1;
  for (int i = 0; i < dims; ++i) {
    if (outDims[i] <= 0) {
      return false;
    }
    size *= outDims[i];
  }
  if (size != outSize) {
    return false;
  }

  if (inputBytes == 2) {
    const __fp16* src0_fp16 = (const __fp16*)src0;
    const __fp16* src1_fp16 = (const __fp16*)src1;
    if (htp_ops_binary_is_compare(opType)) {
      if (bytes == 2) {
        __fp16* out = (__fp16*)dst;
        for (int i = 0; i < outSize; ++i) {
          const int off0 = htp_ops_binary_broadcast_offset(i, dims, outDims, in0Strides);
          const int off1 = htp_ops_binary_broadcast_offset(i, dims, outDims, in1Strides);
          out[i] = htp_ops_binary_compare_fp16(src0_fp16[off0], src1_fp16[off1], opType) ? (__fp16)1.0f : (__fp16)0.0f;
        }
        return true;
      }
      if (bytes == 4 && outputIsFloat) {
        float* out = (float*)dst;
        for (int i = 0; i < outSize; ++i) {
          const int off0 = htp_ops_binary_broadcast_offset(i, dims, outDims, in0Strides);
          const int off1 = htp_ops_binary_broadcast_offset(i, dims, outDims, in1Strides);
          out[i] = htp_ops_binary_compare_fp16(src0_fp16[off0], src1_fp16[off1], opType) ? 1.0f : 0.0f;
        }
        return true;
      }
      if (bytes == 4) {
        int32_t* out = (int32_t*)dst;
        for (int i = 0; i < outSize; ++i) {
          const int off0 = htp_ops_binary_broadcast_offset(i, dims, outDims, in0Strides);
          const int off1 = htp_ops_binary_broadcast_offset(i, dims, outDims, in1Strides);
          out[i] = htp_ops_binary_compare_fp16(src0_fp16[off0], src1_fp16[off1], opType);
        }
        return true;
      }
      return false;
    }
    if (bytes != 2) {
      return false;
    }
    __fp16* out = (__fp16*)dst;
    if (htp_ops_binary_try_broadcast_fp16_fast(out, src0_fp16, src1_fp16, outSize, opType, dims, outDims, in0Strides,
                                               in1Strides)) {
      return true;
    }
    for (int i = 0; i < outSize; ++i) {
      const int off0 = htp_ops_binary_broadcast_offset(i, dims, outDims, in0Strides);
      const int off1 = htp_ops_binary_broadcast_offset(i, dims, outDims, in1Strides);
      out[i] = htp_ops_binary_apply_fp16(src0_fp16[off0], src1_fp16[off1], opType);
    }
    return true;
  }

  // int32 arithmetic under broadcast: without this the function returns false, the caller's
  // same-size/scalar fast paths all miss, and the output is left unwritten.
  if (inputBytes == 4 && !inputIsFloat && bytes == 4 && !outputIsFloat) {
    const int32_t *src0_i32 = (const int32_t *) src0;
    const int32_t *src1_i32 = (const int32_t *) src1;
    int32_t       *out      = (int32_t *) dst;
    for (int i = 0; i < outSize; ++i) {
      const int off0 = htp_ops_binary_broadcast_offset(i, dims, outDims, in0Strides);
      const int off1 = htp_ops_binary_broadcast_offset(i, dims, outDims, in1Strides);
      out[i]         = htp_ops_binary_apply_int32(src0_i32[off0], src1_i32[off1], opType);
    }
    return true;
  }

  if (inputBytes == 4 && inputIsFloat && htp_ops_binary_is_compare(opType)) {
    const float* src0_float = (const float*)src0;
    const float* src1_float = (const float*)src1;
    if (bytes == 2) {
      __fp16* out = (__fp16*)dst;
      for (int i = 0; i < outSize; ++i) {
        const int off0 = htp_ops_binary_broadcast_offset(i, dims, outDims, in0Strides);
        const int off1 = htp_ops_binary_broadcast_offset(i, dims, outDims, in1Strides);
        out[i] = htp_ops_binary_compare_fp16(src0_float[off0], src1_float[off1], opType) ? (__fp16)1.0f : (__fp16)0.0f;
      }
      return true;
    }
    if (bytes == 4 && outputIsFloat) {
      float* out = (float*)dst;
      for (int i = 0; i < outSize; ++i) {
        const int off0 = htp_ops_binary_broadcast_offset(i, dims, outDims, in0Strides);
        const int off1 = htp_ops_binary_broadcast_offset(i, dims, outDims, in1Strides);
        out[i] = htp_ops_binary_compare_fp16(src0_float[off0], src1_float[off1], opType) ? 1.0f : 0.0f;
      }
      return true;
    }
    if (bytes == 4) {
      int32_t* out = (int32_t*)dst;
      for (int i = 0; i < outSize; ++i) {
        const int off0 = htp_ops_binary_broadcast_offset(i, dims, outDims, in0Strides);
        const int off1 = htp_ops_binary_broadcast_offset(i, dims, outDims, in1Strides);
        out[i] = htp_ops_binary_compare_fp16(src0_float[off0], src1_float[off1], opType);
      }
      return true;
    }
  }

  return false;
}

static inline bool htp_ops_binary_blit_can_use_fast_path(const HtpOpsBinaryRegion* r, int32_t bytes) {
  if (r->dstStride[2] != bytes) {
    return false;
  }
  if (r->size[2] == 1) {
    return true;
  }
  const bool src0_scalar = (r->src0Stride[2] == 0);
  const bool src1_scalar = (r->src1Stride[2] == 0);
  const bool src0_contig = (r->src0Stride[2] == bytes);
  const bool src1_contig = (r->src1Stride[2] == bytes);
  return (src0_scalar || src0_contig) && (src1_scalar || src1_contig) && !(src0_scalar && src1_scalar);
}

static inline void htp_ops_binary_blit_run_row(uint8_t* dstY, const uint8_t* src0Y, const uint8_t* src1Y,
                                               int size, int32_t src0StrideX, int32_t src1StrideX,
                                               int32_t bytes, int32_t opType) {
  if (bytes == 2) {
    __fp16* dst_fp16 = (__fp16*)dstY;
    const __fp16* src0_fp16 = (const __fp16*)src0Y;
    const __fp16* src1_fp16 = (const __fp16*)src1Y;
    if (src0StrideX == 0 && src1StrideX != 0) {
      htp_ops_binary_compute_fp16_lhs_scalar_chunk(dst_fp16, src0_fp16[0], src1_fp16, size, opType,
                                                   htp_ops_binary_pick_load_func(src1_fp16));
    } else if (src1StrideX == 0 && src0StrideX != 0) {
      htp_ops_binary_compute_fp16_rhs_scalar_chunk(dst_fp16, src0_fp16, src1_fp16[0], size, opType,
                                                   htp_ops_binary_pick_load_func(src0_fp16));
    } else if (src0StrideX == 0 && src1StrideX == 0) {
      const __fp16 value = htp_ops_binary_apply_fp16(src0_fp16[0], src1_fp16[0], opType);
      for (int i = 0; i < size; ++i) {
        dst_fp16[i] = value;
      }
    } else if (src0StrideX == bytes && src1StrideX == bytes &&
               (!htp_ops_binary_is_aligned_128(dst_fp16) ||
                !htp_ops_binary_is_aligned_128(src0_fp16) ||
                !htp_ops_binary_is_aligned_128(src1_fp16)) &&
               htp_ops_binary_supports_fp16_vector_tail(opType)) {
      int i = 0;
      const int vec_len = 128 / (int)sizeof(__fp16);
      for (; i <= size - vec_len; i += vec_len) {
        HVX_Vector v0 = vmemu((const HVX_Vector*)(src0_fp16 + i));
        HVX_Vector v1 = vmemu((const HVX_Vector*)(src1_fp16 + i));
        HVX_Vector vr = htp_ops_binary_compute_fp16_vector(v0, v1, opType);
        vmemu((HVX_Vector*)(dst_fp16 + i)) = vr;
      }
      for (; i < size; ++i) {
        dst_fp16[i] = htp_ops_binary_apply_fp16(src0_fp16[i], src1_fp16[i], opType);
      }
    } else {
      htp_ops_binary_compute_fp16_chunk(dst_fp16, src0_fp16, src1_fp16, size, opType);
    }
    return;
  }

  int32_t* dst_int32 = (int32_t*)dstY;
  const int32_t* src0_int32 = (const int32_t*)src0Y;
  const int32_t* src1_int32 = (const int32_t*)src1Y;
  if (src0StrideX == 0 && src1StrideX != 0) {
    htp_ops_binary_compute_int32_lhs_scalar_chunk(dst_int32, src0_int32[0], src1_int32, size, opType);
  } else if (src1StrideX == 0 && src0StrideX != 0) {
    htp_ops_binary_compute_int32_rhs_scalar_chunk(dst_int32, src0_int32, src1_int32[0], size, opType);
  } else if (src0StrideX == 0 && src1StrideX == 0) {
    const int32_t value = htp_ops_binary_apply_int32(src0_int32[0], src1_int32[0], opType);
    for (int i = 0; i < size; ++i) {
      dst_int32[i] = value;
    }
  } else {
    htp_ops_binary_compute_int32_chunk(dst_int32, src0_int32, src1_int32, size, opType);
  }
}

typedef struct {
  uint8_t* dstBase;
  const uint8_t* src0Base;
  const uint8_t* src1Base;
  const HtpOpsBinaryRegion* region;
  int32_t bytes;
  int32_t opType;
  int rowCount;
  worker_synctoken_t sync_ctx;
} HtpOpsBinaryBlitTaskState;

typedef struct {
  HtpOpsBinaryBlitTaskState* state;
  int begin;
  int end;
} HtpOpsBinaryBlitFixedTask;

static inline bool htp_ops_binary_blit_src_row_broadcast(const HtpOpsBinaryRegion* r, int srcIndex) {
  const int32_t* stride = srcIndex == 0 ? r->src0Stride : r->src1Stride;
  return r->size[2] > 0 && stride[2] == 2 &&
         (r->size[0] <= 1 || stride[0] == 0) &&
         (r->size[1] <= 1 || stride[1] == 0);
}

static inline HVX_Vector htp_ops_binary_blit_apply_row_broadcast(HVX_Vector varying, HVX_Vector broadcast,
                                                                  int opType, bool src1Broadcast) {
  return src1Broadcast ? htp_ops_binary_compute_fp16_vector(varying, broadcast, opType)
                       : htp_ops_binary_compute_fp16_vector(broadcast, varying, opType);
}

static inline void htp_ops_binary_blit_fp16_row_broadcast(HtpOpsBinaryBlitTaskState* state,
                                                          int begin, int end,
                                                          bool src1Broadcast) {
  const HtpOpsBinaryRegion* r = state->region;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = r->size[2] & -vec_len;
  const uint8_t* broadcastBase = src1Broadcast ? state->src1Base : state->src0Base;
  const uint8_t* varyingBase = src1Broadcast ? state->src0Base : state->src1Base;
  const int32_t* varyingStride = src1Broadcast ? r->src0Stride : r->src1Stride;

  for (int x = 0; x < vec_end; x += vec_len) {
    HVX_Vector vb = vmemu((const HVX_Vector*)((const __fp16*)broadcastBase + x));
    for (int index = begin; index < end; ++index) {
      const int z = index / r->size[1];
      const int y = index - z * r->size[1];
      const __fp16* src = (const __fp16*)(varyingBase + z * varyingStride[0] + y * varyingStride[1]) + x;
      __fp16* dst = (__fp16*)(state->dstBase + z * r->dstStride[0] + y * r->dstStride[1]) + x;
      HVX_Vector v = vmemu((const HVX_Vector*)src);
      vmemu((HVX_Vector*)dst) = htp_ops_binary_blit_apply_row_broadcast(v, vb, state->opType, src1Broadcast);
    }
  }

  if (vec_end < r->size[2]) {
    const int remain = r->size[2] - vec_end;
    __fp16 broadcastTail[vec_len] __attribute__((aligned(128))) = {};
    __fp16 srcTail[vec_len] __attribute__((aligned(128))) = {};
    memcpy(broadcastTail, (const __fp16*)broadcastBase + vec_end, (size_t)remain * sizeof(__fp16));
    HVX_Vector vb = vmem(broadcastTail);
    for (int index = begin; index < end; ++index) {
      const int z = index / r->size[1];
      const int y = index - z * r->size[1];
      const __fp16* src = (const __fp16*)(varyingBase + z * varyingStride[0] + y * varyingStride[1]) + vec_end;
      __fp16* dst = (__fp16*)(state->dstBase + z * r->dstStride[0] + y * r->dstStride[1]) + vec_end;
      HVX_Vector v;
      bool canOverread = false;
      if (index + 1 < state->rowCount) {
        const int nextIndex = index + 1;
        const int nextZ = nextIndex / r->size[1];
        const int nextY = nextIndex - nextZ * r->size[1];
        const __fp16* nextSrc = (const __fp16*)(varyingBase + nextZ * varyingStride[0] + nextY * varyingStride[1]);
        canOverread = nextSrc == src + remain;
      }
      if (canOverread) {
        v = vmemu((const HVX_Vector*)src);
      } else {
        memset(srcTail, 0, sizeof(srcTail));
        memcpy(srcTail, src, (size_t)remain * sizeof(__fp16));
        v = vmem(srcTail);
      }
      HVX_Vector out = htp_ops_binary_blit_apply_row_broadcast(v, vb, state->opType, src1Broadcast);
      vstu_variable(dst, (uint32_t)(remain * (int)sizeof(__fp16)), out);
    }
  }
}

static inline bool htp_ops_binary_blit_try_fp16_small_y_broadcast(HtpOpsBinaryBlitTaskState* state,
                                                                  int begin, int end,
                                                                  bool src1Broadcast) {
  const HtpOpsBinaryRegion* r = state->region;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int rowBytes = r->size[2] * (int)sizeof(__fp16);
  if (r->size[0] > 1 || r->size[2] <= 0 || r->size[2] > vec_len * 2 ||
      r->dstStride[1] != rowBytes) {
    return false;
  }
  const int32_t* varyingStride = src1Broadcast ? r->src0Stride : r->src1Stride;
  const int32_t* broadcastStride = src1Broadcast ? r->src1Stride : r->src0Stride;
  if (varyingStride[1] != rowBytes || broadcastStride[1] != 0) {
    return false;
  }

  const uint8_t* broadcastBase = src1Broadcast ? state->src1Base : state->src0Base;
  const uint8_t* varyingBase = src1Broadcast ? state->src0Base : state->src1Base;
  if (r->size[2] < vec_len) {
    __fp16 broadcastPattern[vec_len] __attribute__((aligned(128)));
    const __fp16* broadcast = (const __fp16*)broadcastBase;
    for (int i = 0; i < vec_len; ++i) {
      broadcastPattern[i] = broadcast[i % r->size[2]];
    }
    const HVX_Vector vb = vmem(broadcastPattern);

    const int totalElems = (end - begin) * r->size[2];
    const __fp16* src = (const __fp16*)(varyingBase + (ptrdiff_t)begin * rowBytes);
    __fp16* dst = (__fp16*)(state->dstBase + (ptrdiff_t)begin * rowBytes);
    int offset = 0;
    for (; offset + vec_len <= totalElems; offset += vec_len) {
      HVX_Vector v = vmemu((const HVX_Vector*)(src + offset));
      vmemu((HVX_Vector*)(dst + offset)) =
          htp_ops_binary_blit_apply_row_broadcast(v, vb, state->opType, src1Broadcast);
    }
    if (offset < totalElems) {
      const int remain = totalElems - offset;
      __fp16 srcTail[vec_len] __attribute__((aligned(128))) = {};
      memcpy(srcTail, src + offset, (size_t)remain * sizeof(__fp16));
      HVX_Vector v = vmem(srcTail);
      HVX_Vector out = htp_ops_binary_blit_apply_row_broadcast(v, vb, state->opType, src1Broadcast);
      vstu_variable(dst + offset, (uint32_t)(remain * (int)sizeof(__fp16)), out);
    }
    return true;
  }

  HVX_Vector broadcast0 = vmemu((const HVX_Vector*)broadcastBase);
  HVX_Vector broadcast1 = Q6_V_vzero();
  if (r->size[2] > vec_len) {
    __fp16 tail[vec_len] __attribute__((aligned(128))) = {};
    memcpy(tail, (const __fp16*)broadcastBase + vec_len, (size_t)(r->size[2] - vec_len) * sizeof(__fp16));
    broadcast1 = vmem(tail);
  }

  for (int index = begin; index < end; ++index) {
    const __fp16* src = (const __fp16*)(varyingBase + (ptrdiff_t)index * varyingStride[1]);
    __fp16* dst = (__fp16*)(state->dstBase + (ptrdiff_t)index * r->dstStride[1]);
    HVX_Vector v0 = vmemu((const HVX_Vector*)src);
    vmemu((HVX_Vector*)dst) = htp_ops_binary_blit_apply_row_broadcast(v0, broadcast0, state->opType, src1Broadcast);
    if (r->size[2] > vec_len) {
      const int remain = r->size[2] - vec_len;
      HVX_Vector v1;
      if (index + 1 < state->rowCount) {
        v1 = vmemu((const HVX_Vector*)(src + vec_len));
      } else {
        __fp16 srcTail[vec_len] __attribute__((aligned(128))) = {};
        memcpy(srcTail, src + vec_len, (size_t)remain * sizeof(__fp16));
        v1 = vmem(srcTail);
      }
      HVX_Vector out = htp_ops_binary_blit_apply_row_broadcast(v1, broadcast1, state->opType, src1Broadcast);
      vstu_variable(dst + vec_len, (uint32_t)(remain * (int)sizeof(__fp16)), out);
    }
  }
  return true;
}

static inline void htp_ops_binary_blit_run_rows(HtpOpsBinaryBlitTaskState* state, int begin, int end) {
  const HtpOpsBinaryRegion* r = state->region;
  const int vec_len_fp16 = 128 / (int)sizeof(__fp16);
  const bool rowBroadcastOp = state->opType == HTP_OPS_BINARY_ADD ||
                              state->opType == HTP_OPS_BINARY_ADD_RELU ||
                              state->opType == HTP_OPS_BINARY_MUL;
  if (state->bytes == 2 && rowBroadcastOp &&
      r->dstStride[2] == 2 && r->src0Stride[2] == 2 && r->src1Stride[2] == 2 &&
      htp_ops_binary_supports_fp16_vector_tail(state->opType)) {
    const bool src0Broadcast = htp_ops_binary_blit_src_row_broadcast(r, 0);
    const bool src1Broadcast = htp_ops_binary_blit_src_row_broadcast(r, 1);
    if (src1Broadcast && !src0Broadcast) {
      if (htp_ops_binary_blit_try_fp16_small_y_broadcast(state, begin, end, true)) {
        return;
      }
      htp_ops_binary_blit_fp16_row_broadcast(state, begin, end, true);
      return;
    }
    if (src0Broadcast && !src1Broadcast) {
      if (htp_ops_binary_blit_try_fp16_small_y_broadcast(state, begin, end, false)) {
        return;
      }
      htp_ops_binary_blit_fp16_row_broadcast(state, begin, end, false);
      return;
    }
  }
  const bool short_rhs_scalar_fp16 =
      state->bytes == 2 && r->size[2] > 0 && r->size[2] < vec_len_fp16 &&
      r->dstStride[2] == 2 && r->src0Stride[2] == 2 && r->src1Stride[2] == 0 &&
      htp_ops_binary_supports_fp16_vector_tail(state->opType);
  // Hexagon has no integer divide, so a runtime divisor is a library call per row. Carry (z, y)
  // incrementally; the short-row path below needs lookahead indices and keeps the divides.
  if (!short_rhs_scalar_fp16) {
    const int ySize = r->size[1];
    int       z     = begin / ySize;
    int       y     = begin - z * ySize;
    for (int index = begin; index < end; ++index) {
      const uint8_t *src0Y = state->src0Base + z * r->src0Stride[0] + y * r->src0Stride[1];
      const uint8_t *src1Y = state->src1Base + z * r->src1Stride[0] + y * r->src1Stride[1];
      uint8_t       *dstY  = state->dstBase + z * r->dstStride[0] + y * r->dstStride[1];
      htp_ops_binary_blit_run_row(dstY, src0Y, src1Y, r->size[2], r->src0Stride[2], r->src1Stride[2], state->bytes,
                                  state->opType);
      if (++y == ySize) {
        y = 0;
        ++z;
      }
    }
    return;
  }
  for (int index = begin; index < end; ++index) {
    const int z = index / r->size[1];
    const int y = index - z * r->size[1];
    const uint8_t* src0Y = state->src0Base + z * r->src0Stride[0] + y * r->src0Stride[1];
    const uint8_t* src1Y = state->src1Base + z * r->src1Stride[0] + y * r->src1Stride[1];
    uint8_t* dstY = state->dstBase + z * r->dstStride[0] + y * r->dstStride[1];
    if (short_rhs_scalar_fp16) {
      if (index + 1 < end) {
        const int nextIndex = index + 1;
        const int nextZ = nextIndex / r->size[1];
        const int nextY = nextIndex - nextZ * r->size[1];
        const uint8_t* nextSrc0Y = state->src0Base + nextZ * r->src0Stride[0] + nextY * r->src0Stride[1];
        const uint8_t* nextSrc1Y = state->src1Base + nextZ * r->src1Stride[0] + nextY * r->src1Stride[1];
        uint8_t* nextDstY = state->dstBase + nextZ * r->dstStride[0] + nextY * r->dstStride[1];
        const bool pairContig = (nextSrc0Y == src0Y + r->size[2] * state->bytes) &&
                                (nextDstY == dstY + r->size[2] * state->bytes);
        bool canOverreadTail = false;
        if (index + 2 < state->rowCount) {
          const int tailIndex = index + 2;
          const int tailZ = tailIndex / r->size[1];
          const int tailY = tailIndex - tailZ * r->size[1];
          const uint8_t* tailSrc0Y = state->src0Base + tailZ * r->src0Stride[0] + tailY * r->src0Stride[1];
          canOverreadTail = (tailSrc0Y == nextSrc0Y + r->size[2] * state->bytes);
        }
        if (pairContig &&
            htp_ops_binary_compute_fp16_rhs_scalar_short_pair((__fp16*)dstY, (const __fp16*)src0Y,
                                                              *(__fp16*)src1Y, *(__fp16*)nextSrc1Y,
                                                              r->size[2], state->opType,
                                                              canOverreadTail)) {
          ++index;
          continue;
        }
      }
      bool canOverread = false;
      if (index + 1 < state->rowCount) {
        const int nextIndex = index + 1;
        const int nextZ = nextIndex / r->size[1];
        const int nextY = nextIndex - nextZ * r->size[1];
        const uint8_t* nextSrc0Y = state->src0Base + nextZ * r->src0Stride[0] + nextY * r->src0Stride[1];
        canOverread = (nextSrc0Y == src0Y + r->size[2] * state->bytes);
      }
      if (htp_ops_binary_compute_fp16_rhs_scalar_short((__fp16*)dstY, (const __fp16*)src0Y,
                                                       *(__fp16*)src1Y, r->size[2], state->opType,
                                                       canOverread)) {
        continue;
      }
    }
    htp_ops_binary_blit_run_row(dstY, src0Y, src1Y, r->size[2], r->src0Stride[2], r->src1Stride[2],
                                state->bytes, state->opType);
  }
}

static void htp_ops_binary_blit_fixed_worker(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsBinaryBlitFixedTask* task = (HtpOpsBinaryBlitFixedTask*)data;
  htp_ops_binary_blit_run_rows(task->state, task->begin, task->end);
  worker_pool_synctoken_jobdone(&(task->state->sync_ctx));
}

static inline bool htp_ops_binary_blit_try_parallel(uint8_t* dstBase, const uint8_t* src0Base,
                                                    const uint8_t* src1Base, const HtpOpsBinaryRegion* r,
                                                    int32_t bytes, int32_t opType) {
  if (g_max_num_workers <= 1 || r->size[0] <= 0 || r->size[1] <= 0 || r->size[2] <= 0 ||
      r->dstStride[0] < 0 || r->dstStride[1] < 0 ||
      r->src0Stride[0] < 0 || r->src0Stride[1] < 0 ||
      r->src1Stride[0] < 0 || r->src1Stride[1] < 0) {
    return false;
  }
  const int rowBytes = r->size[2] * bytes;
  if ((r->size[1] > 1 && r->dstStride[1] < rowBytes) ||
      (r->size[0] > 1 && r->dstStride[0] < r->dstStride[1] * r->size[1])) {
    return false;
  }
  const int rowCount = r->size[0] * r->size[1];
  const int elems = rowCount * r->size[2];
  const int nTasks = htp_ops_binary_pick_task_count(elems, bytes);
  if (nTasks <= 1 || rowCount < nTasks) {
    return false;
  }

  HtpOpsBinaryBlitTaskState state = {};
  state.dstBase = dstBase;
  state.src0Base = src0Base;
  state.src1Base = src1Base;
  state.region = r;
  state.bytes = bytes;
  state.opType = opType;
  state.rowCount = rowCount;

  worker_pool_job_t job;
  job.fptr = htp_ops_binary_blit_fixed_worker;
  HtpOpsBinaryBlitFixedTask* tasks = WORKER_POOL_STACK_ALLOC(HtpOpsBinaryBlitFixedTask, nTasks);
  worker_pool_synctoken_init(&(state.sync_ctx), nTasks);
  const int rowsPerTask = (rowCount + nTasks - 1) / nTasks;
  for (int i = 0; i < nTasks; ++i) {
    const int begin = i * rowsPerTask;
    int end = begin + rowsPerTask;
    if (end > rowCount) {
      end = rowCount;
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

AEEResult htp_ops_binary_blit(uint8_t* dst, const uint8_t* src0, const uint8_t* src1,
                              uint8_t* region, int32_t regionCount, int32_t bytes, int32_t opType) {
  if (regionCount <= 0) {
    return 0;
  }
  if (bytes != 2 && bytes != 4) {
    return -1;
  }

  uint8_t* pDst = dst;
  const uint8_t* pSrc0 = src0;
  const uint8_t* pSrc1 = src1;
  const HtpOpsBinaryRegion* regions = (const HtpOpsBinaryRegion*)region;

  for (int i = 0; i < regionCount; ++i) {
    const HtpOpsBinaryRegion* r = regions + i;
    const uint8_t* src0Base = pSrc0 + r->src0Offset;
    const uint8_t* src1Base = pSrc1 + r->src1Offset;
    uint8_t* dstBase = pDst + r->dstOffset;

    if (htp_ops_binary_blit_can_use_fast_path(r, bytes)) {
      if (htp_ops_binary_blit_try_parallel(dstBase, src0Base, src1Base, r, bytes, opType)) {
        continue;
      }
      for (int z = 0; z < r->size[0]; ++z) {
        const uint8_t* src0Z = src0Base + z * r->src0Stride[0];
        const uint8_t* src1Z = src1Base + z * r->src1Stride[0];
        uint8_t* dstZ = dstBase + z * r->dstStride[0];
        for (int y = 0; y < r->size[1]; ++y) {
          const uint8_t* src0Y = src0Z + y * r->src0Stride[1];
          const uint8_t* src1Y = src1Z + y * r->src1Stride[1];
          uint8_t* dstY = dstZ + y * r->dstStride[1];
          htp_ops_binary_blit_run_row(dstY, src0Y, src1Y, r->size[2], r->src0Stride[2], r->src1Stride[2], bytes, opType);
        }
      }
      continue;
    }

    for (int z = 0; z < r->size[0]; ++z) {
      const uint8_t* src0Z = src0Base + z * r->src0Stride[0];
      const uint8_t* src1Z = src1Base + z * r->src1Stride[0];
      uint8_t* dstZ = dstBase + z * r->dstStride[0];
      for (int y = 0; y < r->size[1]; ++y) {
        const uint8_t* src0Y = src0Z + y * r->src0Stride[1];
        const uint8_t* src1Y = src1Z + y * r->src1Stride[1];
        uint8_t* dstY = dstZ + y * r->dstStride[1];
        for (int x = 0; x < r->size[2]; ++x) {
          if (bytes == 2) {
            const __fp16* a = (const __fp16*)(src0Y + x * r->src0Stride[2]);
            const __fp16* b = (const __fp16*)(src1Y + x * r->src1Stride[2]);
            __fp16* d = (__fp16*)(dstY + x * r->dstStride[2]);
            *d = htp_ops_binary_apply_fp16(*a, *b, opType);
          } else {
            const int32_t* a = (const int32_t*)(src0Y + x * r->src0Stride[2]);
            const int32_t* b = (const int32_t*)(src1Y + x * r->src1Stride[2]);
            int32_t* d = (int32_t*)(dstY + x * r->dstStride[2]);
            *d = htp_ops_binary_apply_int32(*a, *b, opType);
          }
        }
      }
    }
  }

  return 0;
}

AEEResult htp_ops_binary_elementwise(uint8_t* dst, uint8_t* src0_ptr, uint8_t* src1_ptr,
                                     int32_t outSize, int32_t in0Size, int32_t in1Size,
                                     int32_t opType, int32_t bytes, int32_t inputBytes,
                                     int32_t inputIsFloat, int32_t outputIsFloat,
                                     const int32_t* broadcastParams, int32_t broadcastParamCount) {
  if (bytes != 2 && bytes != 4) {
    return -1;
  }
  if (inputBytes != 2 && inputBytes != 4) {
    inputBytes = bytes;
  }
  if (outSize <= 0) {
    return 0;
  }

  uint8_t* dstBase = dst;
  const uint8_t* src0Base = src0_ptr;
  const uint8_t* src1Base = src1_ptr;

  if (broadcastParams != nullptr && broadcastParamCount > 0 &&
      htp_ops_binary_try_broadcast(dstBase, src0Base, src1Base, outSize, opType, bytes, inputBytes,
                                   inputIsFloat, outputIsFloat, broadcastParams, broadcastParamCount)) {
    return 0;
  }

  if (htp_ops_binary_is_compare(opType)) {
    if (bytes != 2 && bytes != 4) {
      return -1;
    }
    if (inputBytes == 2) {
      const __fp16* src0 = (const __fp16*)src0Base;
      const __fp16* src1 = (const __fp16*)src1Base;
      if (bytes == 2) {
        __fp16* out = (__fp16*)dstBase;
        if (outSize == in0Size && outSize == in1Size) {
          htp_ops_binary_compare_fp16_to_fp16_chunk(out, src0, src1, outSize, opType);
        } else if (outSize == in0Size && in1Size == 1) {
          const __fp16 val1 = src1[0];
          uint16_t val1_u16;
          memcpy(&val1_u16, &val1, sizeof(val1_u16));
          htp_ops_binary_compare_fp16_rhs_scalar_to_fp16_chunk(out, src0, val1_u16, outSize, opType);
        } else if (outSize == in1Size && in0Size == 1) {
          const __fp16 val0 = src0[0];
          uint16_t val0_u16;
          memcpy(&val0_u16, &val0, sizeof(val0_u16));
          htp_ops_binary_compare_fp16_lhs_scalar_to_fp16_chunk(out, val0_u16, src1, outSize, opType);
        }
      } else if (outputIsFloat) {
        float* out = (float*)dstBase;
        if (outSize == in0Size && outSize == in1Size) {
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(src0[i], src1[i], opType) ? 1.0f : 0.0f;
          }
        } else if (outSize == in0Size && in1Size == 1) {
          const __fp16 val1 = src1[0];
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(src0[i], val1, opType) ? 1.0f : 0.0f;
          }
        } else if (outSize == in1Size && in0Size == 1) {
          const __fp16 val0 = src0[0];
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(val0, src1[i], opType) ? 1.0f : 0.0f;
          }
        }
      } else {
        int32_t* out = (int32_t*)dstBase;
        if (outSize == in0Size && outSize == in1Size) {
          HtpOpsBinaryTaskState task_state = {};
          task_state.kind = HTP_OPS_BINARY_TASK_CMP_FP16_TO_INT32;
          task_state.opType = opType;
          task_state.int32_dst = out;
          task_state.fp16_src0 = src0;
          task_state.fp16_src1 = src1;
          htp_ops_binary_run_task(&task_state, outSize, 4);
        } else if (outSize == in0Size && in1Size == 1) {
          const __fp16 val1 = src1[0];
          HtpOpsBinaryTaskState task_state = {};
          task_state.kind = HTP_OPS_BINARY_TASK_CMP_FP16_RHS_SCALAR_TO_INT32;
          task_state.opType = opType;
          task_state.int32_dst = out;
          task_state.fp16_src0 = src0;
          task_state.fp16_scalar = val1;
          htp_ops_binary_run_task(&task_state, outSize, 4);
        } else if (outSize == in1Size && in0Size == 1) {
          const __fp16 val0 = src0[0];
          HtpOpsBinaryTaskState task_state = {};
          task_state.kind = HTP_OPS_BINARY_TASK_CMP_FP16_LHS_SCALAR_TO_INT32;
          task_state.opType = opType;
          task_state.int32_dst = out;
          task_state.fp16_src1 = src1;
          task_state.fp16_scalar = val0;
          htp_ops_binary_run_task(&task_state, outSize, 4);
        }
      }
      return 0;
    }
    if (inputIsFloat) {
      const float* src0 = (const float*)src0Base;
      const float* src1 = (const float*)src1Base;
      if (bytes == 2) {
        __fp16* out = (__fp16*)dstBase;
        if (outSize == in0Size && outSize == in1Size) {
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(src0[i], src1[i], opType) ? (__fp16)1.0f : (__fp16)0.0f;
          }
        } else if (outSize == in0Size && in1Size == 1) {
          const float val1 = src1[0];
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(src0[i], val1, opType) ? (__fp16)1.0f : (__fp16)0.0f;
          }
        } else if (outSize == in1Size && in0Size == 1) {
          const float val0 = src0[0];
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(val0, src1[i], opType) ? (__fp16)1.0f : (__fp16)0.0f;
          }
        }
      } else if (outputIsFloat) {
        float* out = (float*)dstBase;
        if (outSize == in0Size && outSize == in1Size) {
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(src0[i], src1[i], opType) ? 1.0f : 0.0f;
          }
        } else if (outSize == in0Size && in1Size == 1) {
          const float val1 = src1[0];
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(src0[i], val1, opType) ? 1.0f : 0.0f;
          }
        } else if (outSize == in1Size && in0Size == 1) {
          const float val0 = src0[0];
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(val0, src1[i], opType) ? 1.0f : 0.0f;
          }
        }
      } else {
        int32_t* out = (int32_t*)dstBase;
        if (outSize == in0Size && outSize == in1Size) {
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(src0[i], src1[i], opType);
          }
        } else if (outSize == in0Size && in1Size == 1) {
          const float val1 = src1[0];
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(src0[i], val1, opType);
          }
        } else if (outSize == in1Size && in0Size == 1) {
          const float val0 = src0[0];
          for (int i = 0; i < outSize; ++i) {
            out[i] = htp_ops_binary_compare_fp16(val0, src1[i], opType);
          }
        }
      }
      return 0;
    }
    const int32_t* src0 = (const int32_t*)src0Base;
    const int32_t* src1 = (const int32_t*)src1Base;
    if (bytes == 2) {
      __fp16* out = (__fp16*)dstBase;
      if (outSize == in0Size && outSize == in1Size) {
        for (int i = 0; i < outSize; ++i) {
          out[i] = htp_ops_binary_apply_int32(src0[i], src1[i], opType) ? (__fp16)1.0f : (__fp16)0.0f;
        }
      } else if (outSize == in0Size && in1Size == 1) {
        const int32_t val1 = src1[0];
        for (int i = 0; i < outSize; ++i) {
          out[i] = htp_ops_binary_apply_int32(src0[i], val1, opType) ? (__fp16)1.0f : (__fp16)0.0f;
        }
      } else if (outSize == in1Size && in0Size == 1) {
        const int32_t val0 = src0[0];
        for (int i = 0; i < outSize; ++i) {
          out[i] = htp_ops_binary_apply_int32(val0, src1[i], opType) ? (__fp16)1.0f : (__fp16)0.0f;
        }
      }
    } else {
      int32_t* out = (int32_t*)dstBase;
      if (outSize == in0Size && outSize == in1Size) {
        for (int i = 0; i < outSize; ++i) {
          out[i] = htp_ops_binary_apply_int32(src0[i], src1[i], opType);
        }
      } else if (outSize == in0Size && in1Size == 1) {
        const int32_t val1 = src1[0];
        for (int i = 0; i < outSize; ++i) {
          out[i] = htp_ops_binary_apply_int32(src0[i], val1, opType);
        }
      } else if (outSize == in1Size && in0Size == 1) {
        const int32_t val0 = src0[0];
        for (int i = 0; i < outSize; ++i) {
          out[i] = htp_ops_binary_apply_int32(val0, src1[i], opType);
        }
      }
    }
    return 0;
  }

  if (bytes == 2) {
    __fp16* dst_fp16 = (__fp16*)dstBase;
    const __fp16* src0 = (const __fp16*)src0Base;
    const __fp16* src1 = (const __fp16*)src1Base;

    if (outSize == in0Size && outSize == in1Size) {
      HtpOpsBinaryTaskState task_state = {};
      task_state.kind = HTP_OPS_BINARY_TASK_FP16;
      task_state.opType = opType;
      task_state.fp16_dst = dst_fp16;
      task_state.fp16_src0 = src0;
      task_state.fp16_src1 = src1;
      htp_ops_binary_run_task(&task_state, outSize, 2);
    } else if (outSize == in0Size && in1Size == 1) {
      __fp16 val1 = src1[0];
      HtpOpsBinaryTaskState task_state = {};
      task_state.kind = HTP_OPS_BINARY_TASK_FP16_RHS_SCALAR;
      task_state.opType = opType;
      task_state.fp16_dst = dst_fp16;
      task_state.fp16_src0 = src0;
      task_state.fp16_scalar = val1;
      htp_ops_binary_run_task(&task_state, outSize, 2);
    } else if (outSize == in1Size && in0Size == 1) {
      __fp16 val0 = src0[0];
      HtpOpsBinaryTaskState task_state = {};
      task_state.kind = HTP_OPS_BINARY_TASK_FP16_LHS_SCALAR;
      task_state.opType = opType;
      task_state.fp16_dst = dst_fp16;
      task_state.fp16_src1 = src1;
      task_state.fp16_scalar = val0;
      htp_ops_binary_run_task(&task_state, outSize, 2);
    }
  } else if (bytes == 4) {
    int32_t* dst_int32 = (int32_t*)dstBase;
    const int32_t* src0 = (const int32_t*)src0Base;
    const int32_t* src1 = (const int32_t*)src1Base;

    if (outSize == in0Size && outSize == in1Size) {
      HtpOpsBinaryTaskState task_state = {};
      task_state.kind = HTP_OPS_BINARY_TASK_INT32;
      task_state.opType = opType;
      task_state.int32_dst = dst_int32;
      task_state.int32_src0 = src0;
      task_state.int32_src1 = src1;
      htp_ops_binary_run_task(&task_state, outSize, 4);
    } else if (outSize == in0Size && in1Size == 1) {
      int32_t val1 = src1[0];
      HtpOpsBinaryTaskState task_state = {};
      task_state.kind = HTP_OPS_BINARY_TASK_INT32_RHS_SCALAR;
      task_state.opType = opType;
      task_state.int32_dst = dst_int32;
      task_state.int32_src0 = src0;
      task_state.int32_scalar = val1;
      htp_ops_binary_run_task(&task_state, outSize, 4);
    } else if (outSize == in1Size && in0Size == 1) {
      int32_t val0 = src0[0];
      HtpOpsBinaryTaskState task_state = {};
      task_state.kind = HTP_OPS_BINARY_TASK_INT32_LHS_SCALAR;
      task_state.opType = opType;
      task_state.int32_dst = dst_int32;
      task_state.int32_src1 = src1;
      task_state.int32_scalar = val0;
      htp_ops_binary_run_task(&task_state, outSize, 4);
    }
  }
  return 0;
}

static inline int htp_ops_select_cond_at(const uint8_t* cond, int index, int condBytes) {
  if (condBytes == 1) {
    return ((const uint8_t*)cond)[index] != 0;
  }
  if (condBytes == 2) {
    return ((const uint16_t*)cond)[index] != 0;
  }
  return ((const uint32_t*)cond)[index] != 0;
}

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int task_id;
  int n_tasks;
  int outSize;
  int condStep;
  int in1Step;
  int in2Step;
  int in1Mode;
  int in2Mode;
  int channelSize;
  int innerSize;
  int bytes;
  int condBytes;
  uint8_t* dst;
  const uint8_t* cond;
  const uint8_t* src1;
  const uint8_t* src2;
} HtpOpsSelectTaskState;

static inline int htp_ops_select_input_index(int index, int step, int mode, int channelSize, int innerSize) {
  if (mode == 0) {
    return 0;
  }
  if (mode == 2) {
    return (index / innerSize) % channelSize;
  }
  return index * step;
}

static inline void htp_ops_select_compute_range(HtpOpsSelectTaskState* state, int start, int end) {
  if (state->bytes == 1) {
    uint8_t* out = state->dst;
    const uint8_t* in1 = state->src1;
    const uint8_t* in2 = state->src2;
    for (int32_t i = start; i < end; ++i) {
      int in1Index = htp_ops_select_input_index(i, state->in1Step, state->in1Mode, state->channelSize, state->innerSize);
      int in2Index = htp_ops_select_input_index(i, state->in2Step, state->in2Mode, state->channelSize, state->innerSize);
      out[i] = htp_ops_select_cond_at(state->cond, i * state->condStep, state->condBytes)
                   ? in1[in1Index]
                   : in2[in2Index];
    }
    return;
  }
  if (state->bytes == 2) {
    uint16_t* out = (uint16_t*)state->dst;
    const uint16_t* in1 = (const uint16_t*)state->src1;
    const uint16_t* in2 = (const uint16_t*)state->src2;
    for (int32_t i = start; i < end; ++i) {
      int in1Index = htp_ops_select_input_index(i, state->in1Step, state->in1Mode, state->channelSize, state->innerSize);
      int in2Index = htp_ops_select_input_index(i, state->in2Step, state->in2Mode, state->channelSize, state->innerSize);
      out[i] = htp_ops_select_cond_at(state->cond, i * state->condStep, state->condBytes)
                   ? in1[in1Index]
                   : in2[in2Index];
    }
    return;
  }
  uint32_t* out = (uint32_t*)state->dst;
  const uint32_t* in1 = (const uint32_t*)state->src1;
  const uint32_t* in2 = (const uint32_t*)state->src2;
  for (int32_t i = start; i < end; ++i) {
    int in1Index = htp_ops_select_input_index(i, state->in1Step, state->in1Mode, state->channelSize, state->innerSize);
    int in2Index = htp_ops_select_input_index(i, state->in2Step, state->in2Mode, state->channelSize, state->innerSize);
    out[i] = htp_ops_select_cond_at(state->cond, i * state->condStep, state->condBytes)
                 ? in1[in1Index]
                 : in2[in2Index];
  }
}

static void htp_ops_select_worker_loop(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsSelectTaskState* state = (HtpOpsSelectTaskState*)data;
  const int grain = 2048;
  const int total_blocks = (state->outSize + grain - 1) / grain;
  const int blocks_per_task = (total_blocks + state->n_tasks - 1) / state->n_tasks;
  while (1) {
    unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    if ((int)task_id >= state->n_tasks) {
      break;
    }
    int start = (int)task_id * blocks_per_task * grain;
    if (start >= state->outSize) {
      break;
    }
    int end = start + blocks_per_task * grain;
    if (end > state->outSize) {
      end = state->outSize;
    }
    htp_ops_select_compute_range(state, start, end);
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

static inline int htp_ops_select_pick_task_count(int outSize) {
  unsigned int worker_cap = g_max_num_workers;
  if (worker_cap <= 1) {
    return 1;
  }
  int task_count = (outSize + 2047) / 2048;
  if (task_count < 2) {
    return 1;
  }
  if (task_count > (int)worker_cap) {
    task_count = (int)worker_cap;
  }
  return task_count;
}

static inline HVX_Vector htp_ops_select_i32_cond_to_fp16(HVX_Vector cond0, HVX_Vector cond1,
                                                         uint16_t trueBits, uint16_t falseBits) {
  HVX_Vector zero = Q6_V_vzero();
  HVX_Vector trueValue = Q6_V_vsplat_R((int32_t)trueBits);
  HVX_Vector falseValue = Q6_V_vsplat_R((int32_t)falseBits);
  HVX_VectorPred pred0 = Q6_Q_vcmp_gt_VwVw(cond0, zero);
  HVX_VectorPred pred1 = Q6_Q_vcmp_gt_VwVw(cond1, zero);
  HVX_Vector out0 = Q6_V_vmux_QVV(pred0, trueValue, falseValue);
  HVX_Vector out1 = Q6_V_vmux_QVV(pred1, trueValue, falseValue);
  return Q6_Vh_vpacke_VwVw(out1, out0);
}

static inline void htp_ops_select_prelu_channel_fp16_range(HtpOpsSelectTaskState* state, int start, int end) {
  uint16_t falseBits = ((const uint16_t*)state->src2)[0];
  const uint16_t* slope = (const uint16_t*)state->src1;
  uint16_t* out = (uint16_t*)state->dst;
  const uint32_t* cond = (const uint32_t*)state->cond;
  const int vec_len = 128 / (int)sizeof(uint16_t);

  int i = start;
  while (i < end) {
    const int innerOffset = i % state->innerSize;
    int run = state->innerSize - innerOffset;
    if (run > end - i) {
      run = end - i;
    }
    const int channel = (i / state->innerSize) % state->channelSize;
    const uint16_t trueBits = slope[channel];
    const int vec_end = i + (run & -vec_len);
    for (; i < vec_end; i += vec_len) {
      HVX_Vector cond0 = vmemu((const HVX_Vector*)(cond + i));
      HVX_Vector cond1 = vmemu((const HVX_Vector*)(cond + i + 32));
      vmemu((HVX_Vector*)(out + i)) = htp_ops_select_i32_cond_to_fp16(cond0, cond1, trueBits, falseBits);
    }
    const int tailEnd = i + (run - (run & -vec_len));
    for (; i < tailEnd; ++i) {
      out[i] = cond[i] != 0 ? trueBits : falseBits;
    }
  }
}

static void htp_ops_select_prelu_channel_fp16_worker(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsSelectTaskState* state = (HtpOpsSelectTaskState*)data;
  const int grain = 4096;
  while (1) {
    const int task_id = (int)worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    const int start = task_id * grain;
    if (start >= state->outSize) {
      break;
    }
    int end = start + grain;
    if (end > state->outSize) {
      end = state->outSize;
    }
    htp_ops_select_prelu_channel_fp16_range(state, start, end);
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

static inline bool htp_ops_select_try_prelu_channel_fp16(HtpOpsSelectTaskState* state) {
  if (state->bytes != 2 || state->condBytes != 4 || state->condStep != 1 ||
      state->in1Mode != 2 || state->in2Mode != 0 || state->channelSize <= 0 ||
      state->innerSize <= 0) {
    return false;
  }

  const int n_tasks = htp_ops_select_pick_task_count(state->outSize);
  if (n_tasks <= 1) {
    htp_ops_select_prelu_channel_fp16_range(state, 0, state->outSize);
    return true;
  }

  state->n_tasks = n_tasks;
  state->task_id = 0;
  worker_pool_job_t job;
  job.fptr = htp_ops_select_prelu_channel_fp16_worker;
  job.dptr = state;
  worker_pool_synctoken_init(&(state->sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state->sync_ctx));
  return true;
}

static inline void htp_ops_select_same_fp16_i32_cond_range(HtpOpsSelectTaskState* state, int start, int end) {
  uint16_t* out = (uint16_t*)state->dst;
  const uint16_t* in1 = (const uint16_t*)state->src1;
  const uint16_t* in2 = (const uint16_t*)state->src2;
  const uint32_t* cond = (const uint32_t*)state->cond;
  const int vec_len = 128 / (int)sizeof(uint16_t);
  const int vec_start = (start + vec_len - 1) & -vec_len;
  const int vec_end = end & -vec_len;
  int i = start;
  for (; i < vec_start && i < end; ++i) {
    out[i] = cond[i] != 0 ? in1[i] : in2[i];
  }
  HVX_Vector zero = Q6_V_vzero();
  for (; i < vec_end; i += vec_len) {
    HVX_Vector cond0 = vmemu((const HVX_Vector*)(cond + i));
    HVX_Vector cond1 = vmemu((const HVX_Vector*)(cond + i + 32));
    HVX_Vector mask = htp_ops_select_i32_cond_to_fp16(cond0, cond1, 1, 0);
    HVX_VectorPred pred = Q6_Q_vcmp_gt_VhVh(mask, zero);
    HVX_Vector v1 = vmemu((const HVX_Vector*)(in1 + i));
    HVX_Vector v2 = vmemu((const HVX_Vector*)(in2 + i));
    vmemu((HVX_Vector*)(out + i)) = Q6_V_vmux_QVV(pred, v1, v2);
  }
  for (; i < end; ++i) {
    out[i] = cond[i] != 0 ? in1[i] : in2[i];
  }
}

static void htp_ops_select_same_fp16_i32_cond_worker(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsSelectTaskState* state = (HtpOpsSelectTaskState*)data;
  const int grain = 4096;
  while (1) {
    const int task_id = (int)worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    const int start = task_id * grain;
    if (start >= state->outSize) {
      break;
    }
    int end = start + grain;
    if (end > state->outSize) {
      end = state->outSize;
    }
    htp_ops_select_same_fp16_i32_cond_range(state, start, end);
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

static inline bool htp_ops_select_try_same_fp16_i32_cond_parallel(HtpOpsSelectTaskState* state) {
  if (state->bytes != 2 || state->condBytes != 4 || state->condStep != 1 ||
      state->in1Mode != 1 || state->in2Mode != 1) {
    return false;
  }
  const int n_tasks = htp_ops_select_pick_task_count(state->outSize);
  if (n_tasks <= 1) {
    htp_ops_select_same_fp16_i32_cond_range(state, 0, state->outSize);
    return true;
  }
  state->n_tasks = n_tasks;
  state->task_id = 0;
  worker_pool_job_t job;
  job.fptr = htp_ops_select_same_fp16_i32_cond_worker;
  job.dptr = state;
  worker_pool_synctoken_init(&(state->sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state->sync_ctx));
  return true;
}

AEEResult htp_ops_select(uint8_t* dst, uint8_t* cond_ptr, uint8_t* src1_ptr, uint8_t* src2_ptr,
                         int32_t outSize, int32_t condSize, int32_t in1Size, int32_t in2Size,
                         int32_t bytes, int32_t condBytes, int32_t channelSize, int32_t innerSize) {
  if (bytes != 1 && bytes != 2 && bytes != 4) {
    return -1;
  }
  if (condBytes != 1 && condBytes != 2 && condBytes != 4) {
    return -1;
  }
  if (outSize <= 0) {
    return 0;
  }
  const int in1Mode = (in1Size == 1) ? 0 : ((in1Size == outSize) ? 1 : 2);
  const int in2Mode = (in2Size == 1) ? 0 : ((in2Size == outSize) ? 1 : 2);
  if (!((condSize == outSize || condSize == 1) &&
        (in1Mode != 2 || (channelSize > 0 && innerSize > 0 && in1Size == channelSize)) &&
        (in2Mode != 2 || (channelSize > 0 && innerSize > 0 && in2Size == channelSize)))) {
    return -2;
  }

  const int condStep = (condSize == 1) ? 0 : 1;
  const int in1Step = (in1Size == 1) ? 0 : 1;
  const int in2Step = (in2Size == 1) ? 0 : 1;

  HtpOpsSelectTaskState state = {};
  state.outSize = outSize;
  state.condStep = condStep;
  state.in1Step = in1Step;
  state.in2Step = in2Step;
  state.in1Mode = in1Mode;
  state.in2Mode = in2Mode;
  state.channelSize = channelSize;
  state.innerSize = innerSize;
  state.bytes = bytes;
  state.condBytes = condBytes;
  state.dst = dst;
  state.cond = cond_ptr;
  state.src1 = src1_ptr;
  state.src2 = src2_ptr;

  if (htp_ops_select_try_same_fp16_i32_cond_parallel(&state)) {
    return 0;
  }
  if (htp_ops_select_try_prelu_channel_fp16(&state)) {
    return 0;
  }

  const int n_tasks = htp_ops_select_pick_task_count(outSize);
  if (n_tasks <= 1) {
    htp_ops_select_compute_range(&state, 0, outSize);
    return 0;
  }

  state.n_tasks = n_tasks;
  worker_pool_job_t job;
  job.fptr = htp_ops_select_worker_loop;
  job.dptr = &state;

  worker_pool_synctoken_init(&(state.sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state.sync_ctx));
  return 0;
}

typedef enum {
  HTP_OPS_REDUCTION_SUM = 1,
  HTP_OPS_REDUCTION_MAXIMUM = 2,
  HTP_OPS_REDUCTION_MEAN = 3,
} HtpOpsReductionOpType;

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int task_id;
  int n_tasks;
  int outside;
  int reduce;
  int inside;
  int opType;
  __fp16* dst;
  const __fp16* src;
} HtpOpsReductionTaskState;

static inline void htp_ops_reduction_copy(uint8_t* dst, const uint8_t* src, size_t bytes) {
  const size_t vecBytes = __HVX_LENGTH__;
  size_t offset = 0;
  for (; offset + vecBytes <= bytes; offset += vecBytes) {
    HVX_Vector v = vmemu((const HVX_Vector*)(src + offset));
    vmemu((HVX_Vector*)(dst + offset)) = v;
  }
  if (offset < bytes) {
    memcpy(dst + offset, src + offset, bytes - offset);
  }
}

static inline void htp_ops_reduce_int32(int32_t* dst, const int32_t* src, int outside,
                                        int reduce, int inside, int opType) {
  const int outputSize = outside * inside;
  for (int index = 0; index < outputSize; ++index) {
    const int o = index / inside;
    const int i = index - o * inside;
    const int32_t* srcBase = src + ((int64_t)o * reduce * inside + i);
    int32_t value = srcBase[0];
    if (opType == HTP_OPS_REDUCTION_MAXIMUM) {
      for (int r = 1; r < reduce; ++r) {
        const int32_t current = srcBase[(int64_t)r * inside];
        value = current > value ? current : value;
      }
    } else {
      value = 0;
      for (int r = 0; r < reduce; ++r) {
        value += srcBase[(int64_t)r * inside];
      }
      if (opType == HTP_OPS_REDUCTION_MEAN) {
        value /= reduce;
      }
    }
    dst[index] = value;
  }
}

static inline void htp_ops_reduce_fp16_scalar_range(HtpOpsReductionTaskState* state, int start, int end) {
  const int reduce = state->reduce;
  const int inside = state->inside;
  const __fp16* src = state->src;
  __fp16* dst = state->dst;
  for (int index = start; index < end; ++index) {
    const int o = index / inside;
    const int i = index - o * inside;
    const __fp16* src_base = src + (o * reduce * inside + i);
    if (state->opType == HTP_OPS_REDUCTION_MAXIMUM) {
      __fp16 best = src_base[0];
      for (int r = 1; r < reduce; ++r) {
        const __fp16 value = src_base[r * inside];
        best = value > best ? value : best;
      }
      dst[index] = best;
    } else {
      float sum = 0.0f;
      for (int r = 0; r < reduce; ++r) {
        sum += (float)src_base[r * inside];
      }
      if (state->opType == HTP_OPS_REDUCTION_MEAN) {
        sum /= (float)reduce;
      }
      dst[index] = (__fp16)sum;
    }
  }
}

static inline float htp_ops_reduction_reduce_sum2_f32(HVX_Vector acc0, HVX_Vector acc1) {
  HVX_Vector v = Q6_Vsf_vadd_VsfVsf(acc0, acc1);
  v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64)));
  v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32)));
  v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16)));
  v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8)));
  v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4)));
  float tmp[32] __attribute__((aligned(128)));
  *(HVX_Vector*)tmp = v;
  return tmp[0];
}

static inline uint16_t htp_ops_reduce_sum_fp16_inside1_hvx(const __fp16* src, int reduce) {
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = reduce & -vec_len;
  HVX_Vector acc0 = Q6_V_vzero();
  HVX_Vector acc1 = Q6_V_vzero();
  int r = 0;
  for (; r < vec_end; r += vec_len) {
    HVX_Vector v = vmemu((const HVX_Vector*)(src + r));
    HVX_VectorPair sf = hvx_my_vhf_to_wsf(v);
    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_V_lo_W(sf));
    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_V_hi_W(sf));
  }
  if (r < reduce && reduce - r <= vec_len) {
    __fp16 tail[vec_len] __attribute__((aligned(128))) = {};
    memcpy(tail, src + r, (size_t)(reduce - r) * sizeof(__fp16));
    HVX_VectorPair sf = hvx_my_vhf_to_wsf(vmem(tail));
    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_V_lo_W(sf));
    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_V_hi_W(sf));
    r = reduce;
  }
  float sum = htp_ops_reduction_reduce_sum2_f32(acc0, acc1);
  for (; r < reduce; ++r) {
    sum += (float)src[r];
  }
  __fp16 result = (__fp16)sum;
  return *(uint16_t*)&result;
}

static inline uint16_t htp_ops_reduce_max_fp16_inside1_hvx(const __fp16* src, int reduce) {
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = reduce & -vec_len;
  __fp16 bestScalar = src[0];
  HVX_Vector best = Q6_Vh_vsplat_R(((const uint16_t*)src)[0]);
  int r = 0;
  for (; r < vec_end; r += vec_len) {
    HVX_Vector v = vmemu((const HVX_Vector*)(src + r));
    best = Q6_Vhf_vmax_VhfVhf(best, v);
  }
  best = Q6_Vhf_vmax_VhfVhf(best, Q6_V_vror_VR(best, 64));
  best = Q6_Vhf_vmax_VhfVhf(best, Q6_V_vror_VR(best, 32));
  best = Q6_Vhf_vmax_VhfVhf(best, Q6_V_vror_VR(best, 16));
  best = Q6_Vhf_vmax_VhfVhf(best, Q6_V_vror_VR(best, 8));
  best = Q6_Vhf_vmax_VhfVhf(best, Q6_V_vror_VR(best, 4));
  best = Q6_Vhf_vmax_VhfVhf(best, Q6_V_vror_VR(best, 2));
  uint16_t tmp[vec_len] __attribute__((aligned(128)));
  vmemu((HVX_Vector*)tmp) = best;
  bestScalar = *(__fp16*)&tmp[0];
  for (; r < reduce; ++r) {
    const __fp16 value = src[r];
    bestScalar = value > bestScalar ? value : bestScalar;
  }
  return *(uint16_t*)&bestScalar;
}

static inline void htp_ops_reduce_fp16_inside1_range(HtpOpsReductionTaskState* state,
                                                     int outsideStart, int outsideEnd) {
  const int reduce = state->reduce;
  const __fp16* src = state->src;
  __fp16* dst = state->dst;
  for (int o = outsideStart; o < outsideEnd; ++o) {
    const __fp16* src_outer = src + (size_t)o * reduce;
    if (state->opType == HTP_OPS_REDUCTION_MAXIMUM) {
      const uint16_t bits = htp_ops_reduce_max_fp16_inside1_hvx(src_outer, reduce);
      dst[o] = *(__fp16*)&bits;
    } else {
      const uint16_t bits = htp_ops_reduce_sum_fp16_inside1_hvx(src_outer, reduce);
      float value = (float)(*(__fp16*)&bits);
      if (state->opType == HTP_OPS_REDUCTION_MEAN) {
        value /= (float)reduce;
      }
      dst[o] = (__fp16)value;
    }
  }
}

static inline void htp_ops_reduce_fp16_inside_vector_range(HtpOpsReductionTaskState* state,
                                                           int outsideStart, int outsideEnd) {
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = state->inside & -vec_len;
  const int reduce = state->reduce;
  const int inside = state->inside;
  const __fp16* src = state->src;
  __fp16* dst = state->dst;
  for (int o = outsideStart; o < outsideEnd; ++o) {
    const __fp16* src_outer = src + o * reduce * inside;
    __fp16* dst_outer = dst + o * inside;
    int i = 0;
    for (; i < vec_end; i += vec_len) {
      HVX_Vector acc = vmemu((const HVX_Vector*)(src_outer + i));
      for (int r = 1; r < reduce; ++r) {
        HVX_Vector v = vmemu((const HVX_Vector*)(src_outer + r * inside + i));
        if (state->opType == HTP_OPS_REDUCTION_MAXIMUM) {
          acc = Q6_Vhf_vmax_VhfVhf(acc, v);
        } else {
          acc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(acc, v));
        }
      }
      if (state->opType == HTP_OPS_REDUCTION_MEAN) {
        const __fp16 scaleValue = (__fp16)(1.0f / (float)reduce);
        uint16_t scaleBits = *(uint16_t*)&scaleValue;
        HVX_Vector scale = Q6_Vh_vsplat_R(scaleBits);
        acc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(acc, scale));
      }
      vmemu((HVX_Vector*)(dst_outer + i)) = acc;
    }
    if (i < inside) {
      HtpOpsReductionTaskState tail = *state;
      tail.outside = 1;
      tail.src = src_outer;
      tail.dst = dst_outer;
      htp_ops_reduce_fp16_scalar_range(&tail, i, inside);
    }
  }
}

static inline void htp_ops_reduce_fp16_inside_small_vector_range(HtpOpsReductionTaskState* state,
                                                                 int outsideStart, int outsideEnd) {
  const int reduce = state->reduce;
  const int inside = state->inside;
  const int rowBytes = inside * (int)sizeof(__fp16);
  const HVX_VectorPred qTail = Q6_Q_vsetq_R(rowBytes);
  const HVX_Vector zero = Q6_V_vzero();
  const __fp16* src = state->src;
  __fp16* dst = state->dst;
  for (int o = outsideStart; o < outsideEnd; ++o) {
    __fp16 tmp[64] __attribute__((aligned(128)));
    const __fp16* src_outer = src + o * reduce * inside;
    __fp16* dst_outer = dst + o * inside;
    if (state->opType == HTP_OPS_REDUCTION_MAXIMUM) {
      HVX_Vector acc = zero;
      for (int r = 0; r < reduce; ++r) {
        memcpy(tmp, src_outer + r * inside, rowBytes);
        HVX_Vector v = Q6_V_vmux_QVV(qTail, vmem((const HVX_Vector*)tmp), zero);
        acc = r == 0 ? v : Q6_Vhf_vmax_VhfVhf(acc, v);
      }
      vstu_variable(dst_outer, (uint32_t)rowBytes, acc);
    } else {
      HVX_Vector acc0 = zero;
      HVX_Vector acc1 = zero;
      for (int r = 0; r < reduce; ++r) {
        memcpy(tmp, src_outer + r * inside, rowBytes);
        HVX_Vector v = Q6_V_vmux_QVV(qTail, vmem((const HVX_Vector*)tmp), zero);
        HVX_VectorPair sf = hvx_my_vhf_to_wsf(v);
        acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc0, Q6_V_lo_W(sf)));
        acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc1, Q6_V_hi_W(sf)));
      }
      if (state->opType == HTP_OPS_REDUCTION_MEAN) {
        const float scaleValue = 1.0f / (float)reduce;
        int32_t scaleBits = 0;
        memcpy(&scaleBits, &scaleValue, sizeof(scaleBits));
        HVX_Vector scale = Q6_V_vsplat_R(scaleBits);
        acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc0, scale));
        acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc1, scale));
      }
      HVX_Vector out = Q6_Vhf_vcvt_VsfVsf(acc0, acc1);
      vstu_variable(dst_outer, (uint32_t)rowBytes, out);
    }
  }
}

static void htp_ops_reduction_worker_loop(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsReductionTaskState* state = (HtpOpsReductionTaskState*)data;
  if (state->inside == 1) {
    const int blocks_per_task = (state->outside + state->n_tasks - 1) / state->n_tasks;
    while (1) {
      unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
      if ((int)task_id >= state->n_tasks) {
        break;
      }
      int start = (int)task_id * blocks_per_task;
      int end = start + blocks_per_task;
      if (end > state->outside) {
        end = state->outside;
      }
      if (start < end) {
        htp_ops_reduce_fp16_inside1_range(state, start, end);
      }
    }
  } else if (state->inside >= 32) {
    const int blocks_per_task = (state->outside + state->n_tasks - 1) / state->n_tasks;
    while (1) {
      unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
      if ((int)task_id >= state->n_tasks) {
        break;
      }
      int start = (int)task_id * blocks_per_task;
      int end = start + blocks_per_task;
      if (end > state->outside) {
        end = state->outside;
      }
      if (start < end) {
        if (state->inside >= 64) {
          htp_ops_reduce_fp16_inside_vector_range(state, start, end);
        } else {
          htp_ops_reduce_fp16_inside_small_vector_range(state, start, end);
        }
      }
    }
  } else {
    const int output_size = state->outside * state->inside;
    const int grain = 2048;
    const int total_blocks = (output_size + grain - 1) / grain;
    const int blocks_per_task = (total_blocks + state->n_tasks - 1) / state->n_tasks;
    while (1) {
      unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
      if ((int)task_id >= state->n_tasks) {
        break;
      }
      int start = (int)task_id * blocks_per_task * grain;
      int end = start + blocks_per_task * grain;
      if (start >= output_size) {
        break;
      }
      if (end > output_size) {
        end = output_size;
      }
      htp_ops_reduce_fp16_scalar_range(state, start, end);
    }
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

static inline int htp_ops_reduction_pick_task_count(int outside, int inside) {
  unsigned int worker_cap = g_max_num_workers;
  if (worker_cap <= 1) {
    return 1;
  }
  int work_units = inside >= 32 ? outside : outside * inside;
  int task_count = (work_units + 2047) / 2048;
  if (inside >= 32) {
    task_count = outside;
  }
  if (task_count < 2) {
    return 1;
  }
  if (task_count > (int)worker_cap) {
    task_count = (int)worker_cap;
  }
  return task_count;
}

AEEResult htp_ops_reduction(uint8_t* dst, const uint8_t* src, int32_t outside, int32_t reduce,
                            int32_t inside, int32_t opType, int32_t bytes) {
  if (dst == nullptr || src == nullptr || outside <= 0 || reduce <= 0 || inside <= 0) {
    return AEE_EBADPARM;
  }
  if ((bytes != 2 && bytes != 4) ||
      (opType != HTP_OPS_REDUCTION_SUM && opType != HTP_OPS_REDUCTION_MAXIMUM &&
       opType != HTP_OPS_REDUCTION_MEAN)) {
    return AEE_EBADPARM;
  }
  if (reduce == 1) {
    htp_ops_reduction_copy(dst, src, (size_t)outside * inside * bytes);
    return AEE_SUCCESS;
  }
  if (bytes == 4) {
    htp_ops_reduce_int32((int32_t*)dst, (const int32_t*)src, outside, reduce, inside, opType);
    return AEE_SUCCESS;
  }
  HtpOpsReductionTaskState state = {};
  state.outside = outside;
  state.reduce = reduce;
  state.inside = inside;
  state.opType = opType;
  state.dst = (__fp16*)dst;
  state.src = (const __fp16*)src;

  const int n_tasks = htp_ops_reduction_pick_task_count(outside, inside);
  if (n_tasks <= 1) {
    if (inside == 1) {
      htp_ops_reduce_fp16_inside1_range(&state, 0, outside);
    } else if (inside >= 64) {
      htp_ops_reduce_fp16_inside_vector_range(&state, 0, outside);
    } else if (inside >= 32) {
      htp_ops_reduce_fp16_inside_small_vector_range(&state, 0, outside);
    } else {
      htp_ops_reduce_fp16_scalar_range(&state, 0, outside * inside);
    }
    return AEE_SUCCESS;
  }

  state.n_tasks = n_tasks;
  worker_pool_job_t job;
  job.fptr = htp_ops_reduction_worker_loop;
  job.dptr = &state;
  worker_pool_synctoken_init(&(state.sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state.sync_ctx));
  return AEE_SUCCESS;
}

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int task_id;
  int n_tasks;
  int outside;
  int reduce;
  int inside;
  __fp16* dst;
  const __fp16* src;
  const __fp16* mask;
} HtpOpsMaskedReductionTaskState;

static inline void htp_ops_masked_reduce_sum_inside_vector_range(HtpOpsMaskedReductionTaskState* state,
                                                                 int outsideStart, int outsideEnd) {
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = state->inside & -vec_len;
  const int reduce = state->reduce;
  const int inside = state->inside;
  const __fp16* src = state->src;
  const __fp16* mask = state->mask;
  __fp16* dst = state->dst;
  for (int o = outsideStart; o < outsideEnd; ++o) {
    const __fp16* src_outer = src + (int64_t)o * reduce * inside;
    const __fp16* mask_outer = mask + (int64_t)o * reduce;
    __fp16* dst_outer = dst + (int64_t)o * inside;
    int i = 0;
    for (; i < vec_end; i += vec_len) {
      HVX_Vector acc = Q6_V_vzero();
      for (int r = 0; r < reduce; ++r) {
        if (mask_outer[r] == (__fp16)0.0f) {
          continue;
        }
        HVX_Vector v = vmemu((const HVX_Vector*)(src_outer + (int64_t)r * inside + i));
        acc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(acc, v));
      }
      vmemu((HVX_Vector*)(dst_outer + i)) = acc;
    }
    for (; i < inside; ++i) {
      float sum = 0.0f;
      for (int r = 0; r < reduce; ++r) {
        if (mask_outer[r] != (__fp16)0.0f) {
          sum += (float)src_outer[(int64_t)r * inside + i];
        }
      }
      dst_outer[i] = (__fp16)sum;
    }
  }
}

static void htp_ops_masked_reduction_worker_loop(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsMaskedReductionTaskState* state = (HtpOpsMaskedReductionTaskState*)data;
  const int blocks_per_task = (state->outside + state->n_tasks - 1) / state->n_tasks;
  while (1) {
    unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    if ((int)task_id >= state->n_tasks) {
      break;
    }
    int start = (int)task_id * blocks_per_task;
    int end = start + blocks_per_task;
    if (end > state->outside) {
      end = state->outside;
    }
    if (start < end) {
      htp_ops_masked_reduce_sum_inside_vector_range(state, start, end);
    }
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

AEEResult htp_ops_masked_reduction(uint8_t* dst, const uint8_t* src, const uint8_t* mask,
                                   int32_t outside, int32_t reduce, int32_t inside,
                                   int32_t opType, int32_t bytes) {
  if (dst == nullptr || src == nullptr || mask == nullptr || outside <= 0 || reduce <= 0 || inside <= 0) {
    return AEE_EBADPARM;
  }
  if (bytes != 2 || opType != HTP_OPS_REDUCTION_SUM) {
    return AEE_EBADPARM;
  }
  HtpOpsMaskedReductionTaskState state = {};
  state.outside = outside;
  state.reduce = reduce;
  state.inside = inside;
  state.dst = (__fp16*)dst;
  state.src = (const __fp16*)src;
  state.mask = (const __fp16*)mask;

  int n_tasks = g_max_num_workers;
  if (n_tasks > outside) {
    n_tasks = outside;
  }
  if (n_tasks <= 1) {
    htp_ops_masked_reduce_sum_inside_vector_range(&state, 0, outside);
    return AEE_SUCCESS;
  }

  state.n_tasks = n_tasks;
  worker_pool_job_t job;
  job.fptr = htp_ops_masked_reduction_worker_loop;
  job.dptr = &state;
  worker_pool_synctoken_init(&(state.sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state.sync_ctx));
  return AEE_SUCCESS;
}

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int task_id;
  int n_tasks;
  int size;
  int grain;
  __fp16* dst;
  const __fp16* src;
  __fp16 minValue;
  __fp16 maxValue;
} HtpOpsRelu6TaskState;

static inline uint16_t htp_ops_relu6_fp16_bits(const void* value) {
  uint16_t bits;
  memcpy(&bits, value, sizeof(bits));
  return bits;
}

static inline bool htp_ops_relu6_is_aligned_128(const void* ptr) {
  return (((uintptr_t)ptr) & 127) == 0;
}

static inline HVX_Vector htp_ops_relu6_load_vec_aligned(const __fp16* src) {
  return vmem(src);
}

static inline HVX_Vector htp_ops_relu6_load_vec_unaligned(const __fp16* src) {
  return vmemu((const HVX_Vector*)src);
}

static inline void htp_ops_relu6_store_vec_aligned(__fp16* dst, HVX_Vector v) {
  vmem(dst) = v;
}

static inline void htp_ops_relu6_store_vec_unaligned(__fp16* dst, HVX_Vector v) {
  vmemu((HVX_Vector*)dst) = v;
}

static inline void htp_ops_relu6_store_tail(__fp16* dst, const __fp16* src, int remain,
                                            _Float16 minValue, _Float16 maxValue) {
  for (int i = 0; i < remain; ++i) {
    __fp16 v = src[i];
    v = v < minValue ? minValue : v;
    v = v > maxValue ? maxValue : v;
    dst[i] = v;
  }
}

static inline void htp_ops_relu6_fp16_range(HtpOpsRelu6TaskState* state, int start, int end) {
  const int vec_len = 128 / (int)sizeof(__fp16);
  int i = start;
  const int vec_end = start + ((end - start) / vec_len) * vec_len;
  const __fp16 minValue = state->minValue;
  const __fp16 maxValue = state->maxValue;
  const uint16_t minBits = htp_ops_relu6_fp16_bits(&minValue);
  const uint16_t maxBits = htp_ops_relu6_fp16_bits(&maxValue);
  const HVX_Vector zero_v = Q6_V_vzero();
  const HVX_Vector max_v = Q6_Vh_vsplat_R(maxBits);
  const bool aligned = htp_ops_relu6_is_aligned_128(state->src + i) &&
                       htp_ops_relu6_is_aligned_128(state->dst + i);

#define HTP_OPS_RELU6_RUN_VECTOR_LOOP(load_vec, store_vec)                                      \
  do {                                                                                          \
    if (minBits == 0 && maxBits >= 0x7c00) {                                                    \
      for (; i + 4 * vec_len <= vec_end; i += 4 * vec_len) {                                    \
        HVX_Vector v0 = load_vec(state->src + i);                                               \
        HVX_Vector v1 = load_vec(state->src + i + vec_len);                                     \
        HVX_Vector v2 = load_vec(state->src + i + 2 * vec_len);                                 \
        HVX_Vector v3 = load_vec(state->src + i + 3 * vec_len);                                 \
        store_vec(state->dst + i, Q6_Vhf_vmax_VhfVhf(v0, zero_v));                              \
        store_vec(state->dst + i + vec_len, Q6_Vhf_vmax_VhfVhf(v1, zero_v));                    \
        store_vec(state->dst + i + 2 * vec_len, Q6_Vhf_vmax_VhfVhf(v2, zero_v));                \
        store_vec(state->dst + i + 3 * vec_len, Q6_Vhf_vmax_VhfVhf(v3, zero_v));                \
      }                                                                                         \
      for (; i < vec_end; i += vec_len) {                                                       \
        HVX_Vector v = load_vec(state->src + i);                                                \
        store_vec(state->dst + i, Q6_Vhf_vmax_VhfVhf(v, zero_v));                               \
      }                                                                                         \
    } else if (minBits == 0) {                                                                  \
      for (; i + 4 * vec_len <= vec_end; i += 4 * vec_len) {                                    \
        HVX_Vector v0 = load_vec(state->src + i);                                               \
        HVX_Vector v1 = load_vec(state->src + i + vec_len);                                     \
        HVX_Vector v2 = load_vec(state->src + i + 2 * vec_len);                                 \
        HVX_Vector v3 = load_vec(state->src + i + 3 * vec_len);                                 \
        v0 = Q6_Vhf_vmax_VhfVhf(v0, zero_v);                                                    \
        v1 = Q6_Vhf_vmax_VhfVhf(v1, zero_v);                                                    \
        v2 = Q6_Vhf_vmax_VhfVhf(v2, zero_v);                                                    \
        v3 = Q6_Vhf_vmax_VhfVhf(v3, zero_v);                                                    \
        store_vec(state->dst + i, Q6_Vhf_vmin_VhfVhf(v0, max_v));                               \
        store_vec(state->dst + i + vec_len, Q6_Vhf_vmin_VhfVhf(v1, max_v));                     \
        store_vec(state->dst + i + 2 * vec_len, Q6_Vhf_vmin_VhfVhf(v2, max_v));                 \
        store_vec(state->dst + i + 3 * vec_len, Q6_Vhf_vmin_VhfVhf(v3, max_v));                 \
      }                                                                                         \
      for (; i < vec_end; i += vec_len) {                                                       \
        HVX_Vector v = load_vec(state->src + i);                                                \
        v = Q6_Vhf_vmax_VhfVhf(v, zero_v);                                                      \
        store_vec(state->dst + i, Q6_Vhf_vmin_VhfVhf(v, max_v));                                \
      }                                                                                         \
    } else {                                                                                    \
      const HVX_Vector min_v = Q6_Vh_vsplat_R(minBits);                                        \
      for (; i + 4 * vec_len <= vec_end; i += 4 * vec_len) {                                    \
        HVX_Vector v0 = load_vec(state->src + i);                                               \
        HVX_Vector v1 = load_vec(state->src + i + vec_len);                                     \
        HVX_Vector v2 = load_vec(state->src + i + 2 * vec_len);                                 \
        HVX_Vector v3 = load_vec(state->src + i + 3 * vec_len);                                 \
        v0 = Q6_Vhf_vmax_VhfVhf(v0, min_v);                                                     \
        v1 = Q6_Vhf_vmax_VhfVhf(v1, min_v);                                                     \
        v2 = Q6_Vhf_vmax_VhfVhf(v2, min_v);                                                     \
        v3 = Q6_Vhf_vmax_VhfVhf(v3, min_v);                                                     \
        store_vec(state->dst + i, Q6_Vhf_vmin_VhfVhf(v0, max_v));                               \
        store_vec(state->dst + i + vec_len, Q6_Vhf_vmin_VhfVhf(v1, max_v));                     \
        store_vec(state->dst + i + 2 * vec_len, Q6_Vhf_vmin_VhfVhf(v2, max_v));                 \
        store_vec(state->dst + i + 3 * vec_len, Q6_Vhf_vmin_VhfVhf(v3, max_v));                 \
      }                                                                                         \
      for (; i < vec_end; i += vec_len) {                                                       \
        HVX_Vector v = load_vec(state->src + i);                                                \
        v = Q6_Vhf_vmax_VhfVhf(v, min_v);                                                       \
        store_vec(state->dst + i, Q6_Vhf_vmin_VhfVhf(v, max_v));                                \
      }                                                                                         \
    }                                                                                           \
  } while (0)

  if (aligned) {
    HTP_OPS_RELU6_RUN_VECTOR_LOOP(htp_ops_relu6_load_vec_aligned, htp_ops_relu6_store_vec_aligned);
  } else {
    HTP_OPS_RELU6_RUN_VECTOR_LOOP(htp_ops_relu6_load_vec_unaligned, htp_ops_relu6_store_vec_unaligned);
  }

#undef HTP_OPS_RELU6_RUN_VECTOR_LOOP

  if (i < end) {
    htp_ops_relu6_store_tail(state->dst + i, state->src + i, end - i, minValue, maxValue);
  }
}

static void htp_ops_relu6_worker_loop(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsRelu6TaskState* state = (HtpOpsRelu6TaskState*)data;
  const int grain = state->grain;
  const int total_blocks = (state->size + grain - 1) / grain;
  const int blocks_per_task = (total_blocks + state->n_tasks - 1) / state->n_tasks;
  while (1) {
    unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    if ((int)task_id >= state->n_tasks) {
      break;
    }
    int start = (int)task_id * blocks_per_task * grain;
    int end = start + blocks_per_task * grain;
    if (start >= state->size) {
      break;
    }
    if (end > state->size) {
      end = state->size;
    }
    htp_ops_relu6_fp16_range(state, start, end);
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

AEEResult htp_ops_relu6(uint8_t* dst, const uint8_t* src, int32_t size, int32_t bytes,
                        float minValue, float maxValue) {
  if (dst == nullptr || src == nullptr || size < 0 || bytes != 2) {
    return AEE_EBADPARM;
  }
  HtpOpsRelu6TaskState state = {};
  state.size = size;
  state.dst = (__fp16*)dst;
  state.src = (const __fp16*)src;
  state.minValue = (__fp16)minValue;
  state.maxValue = (__fp16)maxValue;
  state.grain = 32768;
  int n_tasks = (size + state.grain - 1) / state.grain;
  if (n_tasks > (int)g_max_num_workers) {
    n_tasks = (int)g_max_num_workers;
  }
  if (n_tasks <= 1) {
    htp_ops_relu6_fp16_range(&state, 0, size);
    return AEE_SUCCESS;
  }
  state.n_tasks = n_tasks;
  worker_pool_job_t job;
  job.fptr = htp_ops_relu6_worker_loop;
  job.dptr = &state;
  worker_pool_synctoken_init(&(state.sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state.sync_ctx));
  return AEE_SUCCESS;
}

AEEResult htp_ops_relu(uint8_t* dst, const uint8_t* src, int32_t size, int32_t bytes, float slope) {
  if (dst == nullptr || src == nullptr || size < 0 || bytes != 2) {
    return AEE_EBADPARM;
  }
  HtpOpsRelu6TaskState state = {};
  state.size = size;
  state.dst = (__fp16*)dst;
  state.src = (const __fp16*)src;
  state.minValue = (__fp16)0.0f;
  state.maxValue = (__fp16)INFINITY;
  state.grain = 32768;
  if (slope == 0.0f) {
    int n_tasks = (size + state.grain - 1) / state.grain;
    if (n_tasks > (int)g_max_num_workers) {
      n_tasks = (int)g_max_num_workers;
    }
    if (n_tasks <= 1) {
      htp_ops_relu6_fp16_range(&state, 0, size);
      return AEE_SUCCESS;
    }
    state.n_tasks = n_tasks;
    worker_pool_job_t job;
    job.fptr = htp_ops_relu6_worker_loop;
    job.dptr = &state;
    worker_pool_synctoken_init(&(state.sync_ctx), n_tasks);
    for (int i = 0; i < n_tasks; ++i) {
      worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&(state.sync_ctx));
    return AEE_SUCCESS;
  }

  __fp16* dstFp16 = (__fp16*)dst;
  const __fp16* srcFp16 = (const __fp16*)src;
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  const __fp16 slopeFp16 = (__fp16)slope;
  uint16_t slopeBits;
  memcpy(&slopeBits, &slopeFp16, sizeof(slopeBits));
  const HVX_Vector slopeVec = Q6_Vh_vsplat_R(slopeBits);
  const HVX_Vector zeroVec = Q6_V_vzero();
  const bool aligned = htp_ops_relu6_is_aligned_128(srcFp16) && htp_ops_relu6_is_aligned_128(dstFp16);
  int i = 0;
  if (aligned) {
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v = vmem((const HVX_Vector*)(srcFp16 + i));
      HVX_Vector scaled = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v, slopeVec));
      HVX_VectorPred negative = Q6_Q_vcmp_gt_VhfVhf(zeroVec, v);
      vmem((HVX_Vector*)(dstFp16 + i)) = Q6_V_vmux_QVV(negative, scaled, v);
    }
  } else {
    for (; i < vec_end; i += vec_len) {
      HVX_Vector v = vmemu((const HVX_Vector*)(srcFp16 + i));
      HVX_Vector scaled = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v, slopeVec));
      HVX_VectorPred negative = Q6_Q_vcmp_gt_VhfVhf(zeroVec, v);
      vmemu((HVX_Vector*)(dstFp16 + i)) = Q6_V_vmux_QVV(negative, scaled, v);
    }
  }
  for (; i < size; ++i) {
    const __fp16 v = srcFp16[i];
    dstFp16[i] = v < (__fp16)0.0f ? v * slopeFp16 : v;
  }
  return AEE_SUCCESS;
}

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int       task_id;
  int                n_tasks;
  int                plane;
  int                cPack;
  int                pack;
  __fp16*            dst;
  const __fp16*      src;
  const __fp16*      slope;
} HtpOpsPReluTaskState;

static inline uint16_t htp_ops_prelu_fp16_bits(float x) {
  union {
    __fp16 f;
    uint16_t u;
  } v;
  v.f = (__fp16)x;
  return v.u;
}

static inline void htp_ops_prelu_channel_fp16_blocks(HtpOpsPReluTaskState* state, int start, int end) {
  const HVX_Vector zeroVec = Q6_V_vzero();
  for (int block = start; block < end; ++block) {
    const int cp = block / state->plane;
    const int offset = block * state->pack;
    HVX_Vector v = vmemu((const HVX_Vector*)(state->src + offset));
    HVX_Vector slopeVec = vmemu((const HVX_Vector*)(state->slope + cp * state->pack));
    HVX_Vector scaled = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v, slopeVec));
    HVX_VectorPred negative = Q6_Q_vcmp_gt_VhfVhf(zeroVec, v);
    vmemu((HVX_Vector*)(state->dst + offset)) = Q6_V_vmux_QVV(negative, scaled, v);
  }
}

static void htp_ops_prelu_channel_worker_loop(void* data, int worker_index) {
  (void)worker_index;
  HtpOpsPReluTaskState* state = (HtpOpsPReluTaskState*)data;
  const int grain = 256;
  const int totalBlocks = state->plane * state->cPack;
  const int totalGrains = (totalBlocks + grain - 1) / grain;
  const int grainsPerTask = (totalGrains + state->n_tasks - 1) / state->n_tasks;
  while (1) {
    unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    if ((int)task_id >= state->n_tasks) {
      break;
    }
    int start = (int)task_id * grainsPerTask * grain;
    if (start >= totalBlocks) {
      break;
    }
    int end = start + grainsPerTask * grain;
    if (end > totalBlocks) {
      end = totalBlocks;
    }
    htp_ops_prelu_channel_fp16_blocks(state, start, end);
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

static inline void htp_ops_prelu_contiguous_fp16(__fp16* dst, const __fp16* src, const __fp16* slope,
                                                 int batch, int plane, int channel) {
  const HVX_Vector zeroVec = Q6_V_vzero();
  const int vec_len = 128 / (int)sizeof(__fp16);
  for (int n = 0; n < batch; ++n) {
    const int batchBase = n * channel * plane;
    for (int c = 0; c < channel; ++c) {
      const HVX_Vector slopeVec = Q6_Vh_vsplat_R(htp_ops_prelu_fp16_bits(slope[c]));
      const int base = batchBase + c * plane;
      int i = 0;
      for (; i + vec_len <= plane; i += vec_len) {
        const int offset = base + i;
        HVX_Vector v = vmemu((const HVX_Vector*)(src + offset));
        HVX_Vector scaled = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v, slopeVec));
        HVX_VectorPred negative = Q6_Q_vcmp_gt_VhfVhf(zeroVec, v);
        vmemu((HVX_Vector*)(dst + offset)) = Q6_V_vmux_QVV(negative, scaled, v);
      }
      for (; i < plane; ++i) {
        const int offset = base + i;
        const __fp16 v = src[offset];
        dst[offset] = v < (__fp16)0.0f ? v * slope[c] : v;
      }
    }
  }
}

AEEResult htp_ops_prelu(uint8_t* dst, const uint8_t* src, const uint8_t* slope, int32_t size, int32_t bytes,
                        int32_t plane, int32_t channel, int32_t slopeCount, int32_t pack, int32_t batch) {
  if (dst == nullptr || src == nullptr || slope == nullptr || size < 0 || bytes != 2 ||
      plane <= 0 || channel <= 0 || slopeCount <= 0 || pack <= 0 || batch <= 0) {
    return AEE_EBADPARM;
  }
  const __fp16* slopeFp16 = (const __fp16*)slope;
  if (slopeCount == 1) {
    return htp_ops_relu(dst, src, size, bytes, (float)slopeFp16[0]);
  }

  const int vec_len = 128 / (int)sizeof(__fp16);
  if (pack == 1) {
    if (slopeCount != channel || size < batch * channel * plane) {
      return AEE_EBADPARM;
    }
    htp_ops_prelu_contiguous_fp16((__fp16*)dst, (const __fp16*)src, slopeFp16, batch, plane, channel);
    return AEE_SUCCESS;
  }
  if (pack != vec_len || slopeCount != channel) {
    return AEE_EUNSUPPORTED;
  }
  const int cPack = (channel + pack - 1) / pack;
  if (size < cPack * plane * pack) {
    return AEE_EBADPARM;
  }

  HtpOpsPReluTaskState state = {};
  state.plane = plane;
  state.cPack = cPack;
  state.pack = pack;
  state.dst = (__fp16*)dst;
  state.src = (const __fp16*)src;
  state.slope = slopeFp16;

  const int totalBlocks = plane * cPack;
  int n_tasks = (totalBlocks + 255) / 256;
  if (n_tasks > (int)g_max_num_workers) {
    n_tasks = (int)g_max_num_workers;
  }
  if (n_tasks <= 1) {
    htp_ops_prelu_channel_fp16_blocks(&state, 0, totalBlocks);
    return AEE_SUCCESS;
  }
  state.n_tasks = n_tasks;
  worker_pool_job_t job;
  job.fptr = htp_ops_prelu_channel_worker_loop;
  job.dptr = &state;
  worker_pool_synctoken_init(&(state.sync_ctx), n_tasks);
  for (int i = 0; i < n_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state.sync_ctx));
  return AEE_SUCCESS;
}

// ---- Fused dst[i] = a[i] * sigmoid(b[i]) for flat FP16 (FullAttn output gating) ----
// Routes through htp_ops_binary_elementwise so large tensors automatically use the 8-worker
// 3-slot VTCM 1D-DMA pipeline.
AEEResult htp_ops_binary_mul_sigmoid_fp16(uint8_t *dst, const uint8_t *a, const uint8_t *b, int32_t size) {
  if (size <= 0) {
    return 0;
  }
  if (dst == NULL || a == NULL || b == NULL) {
    return -1;
  }
  return htp_ops_binary_elementwise(dst, (uint8_t *) a, (uint8_t *) b, size, size, size, HTP_OPS_BINARY_MUL_SIGMOID, 2,
                                    2, 1, 1, NULL, 0);
}

// ---- Fused NC4HW4(C=1)->NCHW + Sigmoid + NCHW->NC4HW4(C=1) for MoE shared_expert_gate ----
// Computes dst[t*64 + 0] = sigmoid(src[t*64 + 0]) and zeroes lanes 1..63 for all t in [0, batch).
// Safe when dst == src (reads 64-token chunk into local aligned buffer before writing).
AEEResult htp_ops_c64_c1_sigmoid_fp16(uint8_t *dst, const uint8_t *src, int32_t batch) {
  if (batch <= 0) {
    return 0;
  }
  if (dst == NULL || src == NULL) {
    return -1;
  }
  const __fp16    *sp    = (const __fp16 *) src;
  __fp16          *dp    = (__fp16 *) dst;
  const HVX_Vector vZero = Q6_V_vzero();
  const HVX_Vector vOne  = Q6_Vh_vsplat_R(0x3c00);
  const HVX_Vector sLo   = *((const HVX_Vector *) htp_ops_sigmoid_slope_lo);
  const HVX_Vector bLo   = *((const HVX_Vector *) htp_ops_sigmoid_bias_lo);
  const HVX_Vector sHi   = *((const HVX_Vector *) htp_ops_sigmoid_slope_hi);
  const HVX_Vector bHi   = *((const HVX_Vector *) htp_ops_sigmoid_bias_hi);
  __fp16 inBuf[64] __attribute__((aligned(128)));
  __fp16 outBuf[64] __attribute__((aligned(128)));
  for (int32_t t0 = 0; t0 < batch; t0 += 64) {
    const int32_t n = (batch - t0 < 64) ? (batch - t0) : 64;
    for (int32_t k = 0; k < n; ++k) {
      inBuf[k] = sp[(size_t) (t0 + k) * 64u];
    }
    for (int32_t k = n; k < 64; ++k) {
      inBuf[k] = (__fp16) 0.0f;
    }
    vmem((HVX_Vector *) outBuf) =
      htp_ops_sigmoid_fp16_pwl_vec_preloaded(vmem((const HVX_Vector *) inBuf), vZero, vOne, sLo, bLo, sHi, bHi);
    for (int32_t k = 0; k < n; ++k) {
      __fp16 *row               = dp + (size_t) (t0 + k) * 64u;
      vmemu((HVX_Vector *) row) = vZero;
      row[0]                    = outBuf[k];
    }
  }
  return 0;
}

}  // extern "C"
