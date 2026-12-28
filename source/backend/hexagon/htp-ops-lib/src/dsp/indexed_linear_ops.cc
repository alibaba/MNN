#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "dsp/ops.h"

// MoE expert projection.
//
// Each expert owns one W4 bank in the vrmpy int4 layout produced host-side by
// reorderInt4WeightForVrmpyGemv: icP*ocP 512-byte tiles followed by one 128-byte
// scale/qbias entry per (oc tile, block). A routed row selects its bank by
// ids[row].
//
//   x        [rows][I]    fp16, one row per routed (token, expert) pair
//   ids      [rows]       int32
//   weights  [E][stride]  vrmpy int4 banks
//   bias     [E][pad]     fp16, ocP*32 entries then 64 B pad (optional, NULL when all-zero)
//   probs    [tokens][E]  fp16, only when routeWeight != 0
//   out      [rows][D]    fp16; fused SwiGLU emits D = O/2, interleaved gate/up.
//                         With routeWeight the K routes of a token are scaled by
//                         their normalized routing weight and accumulated into
//                         out[tokens][O] in the backend's pack-64 layout instead.
//
// Rows are grouped by expert so each bank is streamed once and the GEMM runs
// with M = group size; at T=512 an M=1-per-row loop would re-read a bank ~34
// times. M=1 goes to the integer vrmpy decode GEMV, M>1 to the block-quantized
// HMX GEMM with weight_is_vrmpy -- exactly the split HexagonConvolution makes
// for decode and prefill.
//
// Both GEMMs speak the backend's pack-64 layout: channel pack p of row m lives
// at half offset p*rows*64 + m*64 + (c % 64). For rows == 1 that degenerates to
// plain row-major, which is what the decode GEMV documents.
//
// The two data-movement stages around the GEMM -- gathering the routed rows into
// pack-64, and scattering the result back through the fused SwiGLU -- measured
// 36% and 46% of this op at pp512 against the GEMM's 17% before they were split
// over the worker pool. They are row-wise independent and touch disjoint
// buffers, so the schedule is pipelined:
//
//   gather(0) -> [ GEMM(c) -> epi(c) || gather(c+1) ]* -> epi(last)
//
// That is one synctoken round trip per chunk instead of two, with a chunk's
// epilogue overlapping the next chunk's gather. Both scratch buffers stay
// single-buffered: the fused phase joins before the next GEMM is issued, so
// gGroupY is free to be overwritten and gGroupX has been fully consumed. Every
// worker region is joined before a GEMM -- the GEMM wants the whole pool.
#include "dsp/hmx_mgr.h"
#include "dsp/hvx_utils.h"
#include "dsp/pwl.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"

// Rides the matmul phase-profiler switch: the MoE projection spends most of its
// time in that GEMM, and the two slot ranges (104..115 here, 200..231 there) do
// not overlap. Not to be combined with HTP_MM_MICROBENCH, which owns 104..119.
#ifndef HTP_MM_PHASE_PROFILE
#  define HTP_MM_PHASE_PROFILE 0
#endif
#if HTP_MM_PHASE_PROFILE
#  include "HAP_perf.h"
// Index i lands in profile slot 104+i: 0 total, 1 routing, 2 first gather, 3 GEMM,
// 4 pipelined epilogue+next gather, 5 final epilogue, 6 chunks, 7 rows, 8 GEMV
// calls, 9 rows wasted on 32-row M-tile padding.
extern "C" unsigned long long g_il_phase_us[10] = { 0 };
#  define IL_T0()              HAP_perf_get_time_us()
#  define IL_ADD(index, start) (g_il_phase_us[(index)] += HAP_perf_get_time_us() - (start))
#  define IL_BUMP(index, v)    (g_il_phase_us[(index)] += (unsigned long long) (v))
#else
#  define IL_T0()              0ULL
#  define IL_ADD(index, start) ((void) (start))
#  define IL_BUMP(index, v)    ((void) 0)
#endif

extern "C" {

#define IL_MAX_EXPERTS     256
#define IL_MAX_ROWS        16384
#define IL_MAX_GROUP       512
#define IL_MAX_FUSED_GROUP 2048
#define IL_MAX_CHANNELS    2048
// Pack-64 rounds the channel count up to whole 64-wide packs; the HMX GEMM then
// pads to whole 32-channel tiles, which can add one pack of its own.
#define IL_MAX_PACKS       ((IL_MAX_CHANNELS + 63) / 64 + 1)
#define IL_PACK_HALVES     (IL_MAX_PACKS * IL_MAX_GROUP * 64)
// Ceiling for the on-stack task arrays. g_max_num_workers is 8 on current parts;
// clamping keeps the arrays fixed size (this is C++, so no VLA).
#define IL_MAX_WORKERS     16
// A worker round trip is not free, so below this many rows in a phase the stage
// stays on the issuing thread.
#define IL_PAR_MIN_ROWS    16
// One entry per (expert, <= IL_MAX_GROUP rows) chunk: at most one per expert
// plus one per full group.
#define IL_MAX_CHUNKS      (IL_MAX_EXPERTS + IL_MAX_ROWS / IL_MAX_GROUP + 2)

extern AEEResult htp_ops_matmul_q4block_a16_fp16(uint8_t *output, uint8_t *activation, uint8_t *weight, uint8_t *bias,
                                                 int32 m, int32 k, int32 n, int32 weightType, int32 layoutType,
                                                 int32 mp, int32 np, int32 kp, int32 scaleBlockNum,
                                                 int32 scaleAsymmetric, int32 weightIsVrmpy, int32 rowStride);
extern AEEResult htp_ops_matmul_q4a16_gemv_i8(uint8_t *output, uint8_t *activation, uint8_t *weight, uint8_t *bias,
                                              int32 k, int32 n, int32 scaleBlockNum, int32 scaleAsymmetric);

// v0 * silu(v1), same as eltwise_ops.cc's local helper (that one is static).
static inline HVX_Vector htp_ops_binary_mul_silu_fp16_vec(HVX_Vector v0, HVX_Vector v1) {
  HVX_Vector silu_v1 = htp_ops_silu_pwl_fp16_vec(v1);
  return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, silu_v1));
}

static int32_t gCounts[IL_MAX_EXPERTS];
static int32_t gOffsets[IL_MAX_EXPERTS + 1];
static int32_t gLastTok[IL_MAX_EXPERTS];
static uint8_t gExpertDup[IL_MAX_EXPERTS];
static int32_t gWritePos[IL_MAX_EXPERTS];

// Large MoE routing / staging buffers are lazily heap-allocated (4 KB aligned, satisfying
// HVX/HMX 128-byte vmem alignment) instead of static arrays so -fno-zero-initialized-in-bss
// does not bloat the skel .so with ~4.4 MB of zero bytes, and dense models allocate 0 bytes.
// Freed on session teardown via htp_ops_indexed_linear_release_scratch().
typedef struct {
  int32_t  sorted[IL_MAX_ROWS];
  int32_t  sortedTok[IL_MAX_ROWS];
  int32_t  rowU[IL_MAX_ROWS];
  int32_t  inRowMap[IL_MAX_ROWS];
  uint16_t routeW[IL_MAX_ROWS];
} IlRouteScratch;

static IlRouteScratch *gIlRouteScratch = nullptr;
static int32_t        *gSorted         = nullptr;
static int32_t        *gSortedTok      = nullptr;
// Normalized routing weight of each routed row as fp16 bits, and its token index. Both are known in
// the routing pass; recovering them per (pack, row) in the epilogue would re-convert a float and do a
// runtime-divisor divide (a library call on Hexagon) for every channel pack of every row.
static uint16_t       *gRouteW         = nullptr;
static int32_t        *gRowU           = nullptr;
static int32_t        *gInRowMap       = nullptr;
// The HMX GEMMs store their output with aligned 128-byte vmem writes, so a
// staging buffer that is not vector aligned silently shifts every row: the
// hardware drops the low address bits and the rows land (base % 128) bytes
// early. Both scratch buffers are therefore allocated with 4096-byte alignment.
static __fp16         *gGroupX         = nullptr;
static __fp16         *gGroupY         = nullptr;

static bool il_ensure_route_scratch() {
  if (gIlRouteScratch != nullptr) {
    return true;
  }
  IlRouteScratch *buf = (IlRouteScratch *) memalign(4096, sizeof(IlRouteScratch));
  if (buf == nullptr) {
    return false;
  }
  gIlRouteScratch = buf;
  gSorted         = buf->sorted;
  gSortedTok      = buf->sortedTok;
  gRowU           = buf->rowU;
  gInRowMap       = buf->inRowMap;
  gRouteW         = buf->routeW;
  return true;
}

static bool il_ensure_group_x() {
  if (gGroupX != nullptr) {
    return true;
  }
  gGroupX = (__fp16 *) memalign(4096, (size_t) IL_PACK_HALVES * sizeof(__fp16));
  return gGroupX != nullptr;
}

static bool il_ensure_group_y() {
  if (gGroupY != nullptr) {
    return true;
  }
  gGroupY = (__fp16 *) memalign(4096, (size_t) IL_PACK_HALVES * sizeof(__fp16));
  return gGroupY != nullptr;
}

extern "C" void htp_ops_indexed_linear_release_scratch(void) {
  free(gGroupY);
  gGroupY = nullptr;
  free(gGroupX);
  gGroupX = nullptr;
  free(gIlRouteScratch);
  gIlRouteScratch = nullptr;
  gSorted         = nullptr;
  gSortedTok      = nullptr;
  gRowU           = nullptr;
  gInRowMap       = nullptr;
  gRouteW         = nullptr;
}

// One (expert, <= IL_MAX_GROUP rows) unit of work.
typedef struct {
  const uint8_t *bank;
  const uint8_t *bankBias;
  const int32_t *sorted;  // into gSorted, indexed by group row
  int            m;
  int            hasDupTok;
} IlChunk;

static IlChunk gChunks[IL_MAX_CHUNKS];

// Everything a worker needs that is the same for every chunk of one op call.
typedef struct {
  const __fp16 *src;     // op input activation, row-major
  __fp16       *dst;     // op output, row-major (plain) or pack-64 over tokens (route)
  __fp16       *stageX;  // gGroupX, pack-64
  const __fp16 *stageY;  // gGroupY, pack-64
  int           inC;
  int           inPacks;
  int           outC;
  int           resultC;
  int           outPacks;
  int           topk;
  int           inputMode;
  int           fuseSilu;
  int           routeWeight;
  int           tokens;
  int           srcPacked;  // activation arrives as NC4HW4 pack-64 instead of row-major
  int           srcRows;    // row count of the packed activation (tokens, or rows for inputMode 1)
} IlShape;

// Shared by both worker kinds: a half-open slice of one chunk's group rows.
typedef struct {
  worker_synctoken_t *sync;  // null when run inline on the issuing thread
  const IlShape      *shape;
  const int32_t      *sorted;
  int                 m;   // chunk rows == the pack-64 row stride
  int                 j0;  // inclusive
  int                 j1;  // exclusive
  int                 hasDupTok;
} IlTask;

// ---- gather: row-major routed rows -> pack-64 staging -----------------------

// One 64-channel pack of a group row. dst is a whole number of vectors into an
// aligned buffer, so a full pack is one aligned store; only a trailing partial
// pack (inC not a multiple of 64) takes the byte path.
static inline void il_gather_pack(__fp16 *dst, const __fp16 *src, int count) {
  if (count == 64) {
    vmem(dst) = vmemu((const HVX_Vector *) src);
    return;
  }
  __builtin_memcpy(dst, src, (size_t) count * sizeof(__fp16));
  for (int i = count; i < 64; ++i) {
    dst[i] = (__fp16) 0;
  }
}

static void il_gather_worker(void *data, int workerIndex) {
  (void) workerIndex;
  const IlTask  *t = (const IlTask *) data;
  const IlShape *s = t->shape;
  const int      m = t->m;
  if (s->srcPacked) {
    // NC4HW4 source: channel pack p of a row is already one contiguous 64-half
    // vector, and inC is a whole number of packs, so every pack is a full copy.
    // Loop pack-outer over 64-row tiles so reads and stageX writes stream
    // sequentially instead of striding across 12 packs 64 KB apart per row.
    const int srcAligned = (((uintptr_t) s->src) & 127) == 0;
    const int pow2Shift  = (!s->inputMode && (s->topk & (s->topk - 1)) == 0) ? __builtin_ctz(s->topk) : -1;
    int32_t   inRow[64];
    for (int jb = t->j0; jb < t->j1; jb += 64) {
      const int cnt = (t->j1 - jb) < 64 ? (t->j1 - jb) : 64;
      for (int k = 0; k < cnt; ++k) {
        const int r = t->sorted[jb + k];
        inRow[k]    = s->inputMode ? r : (pow2Shift >= 0 ? (r >> pow2Shift) : (r / s->topk));
      }
      for (int p = 0; p < s->inPacks; ++p) {
        const __fp16 *srcPack = s->src + (size_t) p * s->srcRows * 64;
        __fp16       *dstPack = s->stageX + ((size_t) p * m + jb) * 64;
        if (srcAligned) {
          for (int k = 0; k < cnt; ++k) {
            vmem(dstPack + (size_t) k * 64) = vmem((const HVX_Vector *) (srcPack + (size_t) inRow[k] * 64));
          }
        } else {
          for (int k = 0; k < cnt; ++k) {
            vmem(dstPack + (size_t) k * 64) = vmemu((const HVX_Vector *) (srcPack + (size_t) inRow[k] * 64));
          }
        }
      }
    }
  } else {
    const int pow2Shift = (!s->inputMode && (s->topk & (s->topk - 1)) == 0) ? __builtin_ctz(s->topk) : -1;
    for (int j = t->j0; j < t->j1; ++j) {
      const int     r        = t->sorted[j];
      const int     inputRow = s->inputMode ? r : (pow2Shift >= 0 ? (r >> pow2Shift) : (r / s->topk));
      const __fp16 *from     = s->src + (size_t) inputRow * s->inC;
      for (int p = 0; p < s->inPacks; ++p) {
        const int c0    = p * 64;
        const int count = (s->inC - c0) < 64 ? (s->inC - c0) : 64;
        il_gather_pack(s->stageX + ((size_t) p * m + j) * 64, from + c0, count);
      }
    }
  }
  if (t->sync != nullptr) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

// ---- epilogue: pack-64 result -> scattered output rows (+ fused SwiGLU) -----

// gate/up arrive interleaved, so one 128 B pack holds 32 pairs and vdeal splits
// it into [gates | ups]. The PWL SiLU is the same vector path UNARY_SIGMOID
// already uses; scalar expf here cost ~15.7 M calls per prefill and dominated
// the op.
//
// Both helpers produce 32 or 64 results, i.e. 64 or 128 BYTES -- never a full
// vector from a single pack. Storing the whole 128 B register after one pack
// writes 32 lanes of up*silu(gate) junk over the next result channels; every
// later pack papers over it except the last one, which spills into the next
// tensor row. Sequentially that is invisible (the next row overwrites it, and
// the final row spills past the tensor), but split across workers it lands on a
// row another worker may have already finished -- which is how a group of 68
// ended up with exactly its worker-boundary rows wrong.

// Two packs -> 64 results -> one 128 B store. Re-muxing two dealt packs into a
// full gate vector and a full up vector lets the PWL SiLU run once with no
// wasted lanes; a single pack would silu() the ups too and throw half away.
static inline void il_swiglu_pack2(__fp16 *dst, const __fp16 *src0, const __fp16 *src1) {
  const HVX_Vector     d0    = Q6_Vh_vdeal_Vh(vmem(src0));  // [gates 0..31 | ups 0..31]
  const HVX_Vector     d1    = Q6_Vh_vdeal_Vh(vmem(src1));  // [gates 32..63 | ups 32..63]
  const HVX_VectorPred low   = Q6_Q_vsetq_R(64);
  const HVX_Vector     gates = Q6_V_vmux_QVV(low, d0, Q6_V_vror_VR(d1, 64));
  const HVX_Vector     ups   = Q6_V_vmux_QVV(low, Q6_V_vror_VR(d0, 64), d1);
  vmemu((HVX_Vector *) dst)  = htp_ops_binary_mul_silu_fp16_vec(ups, gates);
}

// One pack -> 32 results, i.e. only the low 64 bytes of the product are live.
static inline void il_swiglu_pack1(__fp16 *dst, const __fp16 *src) {
  const HVX_Vector d    = Q6_Vh_vdeal_Vh(vmem(src));
  const HVX_Vector u    = Q6_V_vror_VR(d, 64);
  const HVX_Vector prod = htp_ops_binary_mul_silu_fp16_vec(u, d);
  __builtin_memcpy(dst, &prod, 64);
}

static inline void il_swiglu_tail(__fp16 *dst, const __fp16 *src, int pairs) {
  for (int i = 0; i < pairs; ++i) {
    const float gate = (float) src[i * 2];
    const float up   = (float) src[i * 2 + 1];
    dst[i]           = (__fp16)(gate / (1.0f + __builtin_expf(-gate)) * up);
  }
}

static void il_epi_worker(void *data, int workerIndex) {
  (void) workerIndex;
  const IlTask  *t = (const IlTask *) data;
  const IlShape *s = t->shape;
  const int      m = t->m;
  for (int j = t->j0; j < t->j1; ++j) {
    const int r  = t->sorted[j];
    __fp16   *to = s->dst + (size_t) r * s->resultC;
    if (s->fuseSilu) {
      const int resultC = s->resultC;
      int       p = 0, o = 0;
      // Result channel o lives in GEMM output pack o/32, at half (o%32)*2.
      for (; o + 64 <= resultC; o += 64, p += 2) {
        il_swiglu_pack2(to + o, s->stageY + ((size_t) p * m + j) * 64, s->stageY + ((size_t) (p + 1) * m + j) * 64);
      }
      for (; o + 32 <= resultC; o += 32, p += 1) {
        il_swiglu_pack1(to + o, s->stageY + ((size_t) p * m + j) * 64);
      }
      if (o < resultC) {
        il_swiglu_tail(to + o, s->stageY + ((size_t) p * m + j) * 64, resultC - o);
      }
    } else {
      for (int p = 0; p < s->outPacks; ++p) {
        const int c0 = p * 64;
        if (c0 >= s->outC) {
          break;
        }
        const int     count = (s->outC - c0) < 64 ? (s->outC - c0) : 64;
        const __fp16 *from  = s->stageY + ((size_t) p * m + j) * 64;
        __builtin_memcpy(to + c0, from, (size_t) count * sizeof(__fp16));
      }
    }
  }
  if (t->sync != nullptr) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

// ---- route epilogue: scale by the routing weight and accumulate into out ----

// The K routes of a token land in different expert chunks, so the reduction
// cannot be row-parallel. Splitting by channel pack instead gives every worker a
// disjoint slice of the packed output, and the accumulator is the output tensor
// itself -- no per-route scratch and no extra DDR round trip.
static void il_route_epi_worker(void *data, int workerIndex) {
  (void) workerIndex;
  const IlTask  *t          = (const IlTask *) data;
  const IlShape *s          = t->shape;
  const int      m          = t->m;
  const int      dstAligned = (((uintptr_t) s->dst) & 127) == 0;
  for (int p = t->j0; p < t->j1; ++p) {
    const int c0 = p * 64;
    if (c0 >= s->outC) {
      break;
    }
    const int     count    = (s->outC - c0) < 64 ? (s->outC - c0) : 64;
    const __fp16 *fromBase = s->stageY + (size_t) p * m * 64;
    __fp16       *toBase   = s->dst + (size_t) p * s->tokens * 64;
    if (count == 64) {
      // Four independent chains, loads issued together: a single load/scale/accumulate chain leaves the
      // dst read-modify-write latency exposed, and the aggregate bandwidth sits well under the DDR ceiling.
      int j = 0;
      if (dstAligned) {
        if (!t->hasDupTok) {
          for (; j + 4 <= m; j += 4) {
            const int        r0 = t->sorted[j], r1 = t->sorted[j + 1], r2 = t->sorted[j + 2], r3 = t->sorted[j + 3];
            __fp16          *d0     = toBase + (size_t) gRowU[r0] * 64;
            __fp16          *d1     = toBase + (size_t) gRowU[r1] * 64;
            __fp16          *d2     = toBase + (size_t) gRowU[r2] * 64;
            __fp16          *d3     = toBase + (size_t) gRowU[r3] * 64;
            const HVX_Vector a0     = vmem((const HVX_Vector *) (fromBase + (size_t) j * 64));
            const HVX_Vector a1     = vmem((const HVX_Vector *) (fromBase + (size_t) (j + 1) * 64));
            const HVX_Vector a2     = vmem((const HVX_Vector *) (fromBase + (size_t) (j + 2) * 64));
            const HVX_Vector a3     = vmem((const HVX_Vector *) (fromBase + (size_t) (j + 3) * 64));
            const HVX_Vector b0     = vmem((const HVX_Vector *) d0);
            const HVX_Vector b1     = vmem((const HVX_Vector *) d1);
            const HVX_Vector b2     = vmem((const HVX_Vector *) d2);
            const HVX_Vector b3     = vmem((const HVX_Vector *) d3);
            const HVX_Vector v0     = Q6_Vqf16_vmpy_VhfVhf(a0, Q6_Vh_vsplat_R(gRouteW[r0]));
            const HVX_Vector v1     = Q6_Vqf16_vmpy_VhfVhf(a1, Q6_Vh_vsplat_R(gRouteW[r1]));
            const HVX_Vector v2     = Q6_Vqf16_vmpy_VhfVhf(a2, Q6_Vh_vsplat_R(gRouteW[r2]));
            const HVX_Vector v3     = Q6_Vqf16_vmpy_VhfVhf(a3, Q6_Vh_vsplat_R(gRouteW[r3]));
            vmem((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b0, Q6_Vhf_equals_Vqf16(v0)));
            vmem((HVX_Vector *) d1) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b1, Q6_Vhf_equals_Vqf16(v1)));
            vmem((HVX_Vector *) d2) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b2, Q6_Vhf_equals_Vqf16(v2)));
            vmem((HVX_Vector *) d3) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b3, Q6_Vhf_equals_Vqf16(v3)));
          }
        }
        for (; j < m; ++j) {
          const int        r = t->sorted[j];
          __fp16          *d = toBase + (size_t) gRowU[r] * 64;
          const HVX_Vector v = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_VhfVhf(vmem((const HVX_Vector *) (fromBase + (size_t) j * 64)), Q6_Vh_vsplat_R(gRouteW[r])));
          vmem((HVX_Vector *) d) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vmem((const HVX_Vector *) d), v));
        }
      } else {
        if (!t->hasDupTok) {
          for (; j + 4 <= m; j += 4) {
            const int        r0 = t->sorted[j], r1 = t->sorted[j + 1], r2 = t->sorted[j + 2], r3 = t->sorted[j + 3];
            __fp16          *d0      = toBase + (size_t) gRowU[r0] * 64;
            __fp16          *d1      = toBase + (size_t) gRowU[r1] * 64;
            __fp16          *d2      = toBase + (size_t) gRowU[r2] * 64;
            __fp16          *d3      = toBase + (size_t) gRowU[r3] * 64;
            const HVX_Vector a0      = vmem((const HVX_Vector *) (fromBase + (size_t) j * 64));
            const HVX_Vector a1      = vmem((const HVX_Vector *) (fromBase + (size_t) (j + 1) * 64));
            const HVX_Vector a2      = vmem((const HVX_Vector *) (fromBase + (size_t) (j + 2) * 64));
            const HVX_Vector a3      = vmem((const HVX_Vector *) (fromBase + (size_t) (j + 3) * 64));
            const HVX_Vector b0      = vmemu((const HVX_Vector *) d0);
            const HVX_Vector b1      = vmemu((const HVX_Vector *) d1);
            const HVX_Vector b2      = vmemu((const HVX_Vector *) d2);
            const HVX_Vector b3      = vmemu((const HVX_Vector *) d3);
            const HVX_Vector v0      = Q6_Vqf16_vmpy_VhfVhf(a0, Q6_Vh_vsplat_R(gRouteW[r0]));
            const HVX_Vector v1      = Q6_Vqf16_vmpy_VhfVhf(a1, Q6_Vh_vsplat_R(gRouteW[r1]));
            const HVX_Vector v2      = Q6_Vqf16_vmpy_VhfVhf(a2, Q6_Vh_vsplat_R(gRouteW[r2]));
            const HVX_Vector v3      = Q6_Vqf16_vmpy_VhfVhf(a3, Q6_Vh_vsplat_R(gRouteW[r3]));
            vmemu((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b0, Q6_Vhf_equals_Vqf16(v0)));
            vmemu((HVX_Vector *) d1) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b1, Q6_Vhf_equals_Vqf16(v1)));
            vmemu((HVX_Vector *) d2) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b2, Q6_Vhf_equals_Vqf16(v2)));
            vmemu((HVX_Vector *) d3) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b3, Q6_Vhf_equals_Vqf16(v3)));
          }
        }
        for (; j < m; ++j) {
          const int        r = t->sorted[j];
          __fp16          *d = toBase + (size_t) gRowU[r] * 64;
          const HVX_Vector v = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_VhfVhf(vmem((const HVX_Vector *) (fromBase + (size_t) j * 64)), Q6_Vh_vsplat_R(gRouteW[r])));
          vmemu((HVX_Vector *) d) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(vmemu((const HVX_Vector *) d), v));
        }
      }
    } else {
      for (int j = 0; j < m; ++j) {
        const int     r    = t->sorted[j];
        __fp16       *to   = toBase + (size_t) gRowU[r] * 64;
        const __fp16 *from = fromBase + (size_t) j * 64;
        __fp16 hw;
        const uint16_t wb = gRouteW[r];
        __builtin_memcpy(&hw, &wb, 2);
        const float w = (float) hw;
        for (int i = 0; i < count; ++i) {
          to[i] = (__fp16)((float) to[i] + (float) from[i] * w);
        }
      }
    }
  }
  if (t->sync != nullptr) {
    worker_pool_synctoken_jobdone(t->sync);
  }
}

// ---- fused direct VTCM-to-dst callbacks for hmx_matmulq4fp16_moe -----------

typedef struct {
  const IlShape *shape;
  const int32_t *sorted;
  int            overwrite;
  __fp16        *dstOverride;
  int            dstInVtcm;
} IlMoeStoreCtx;

static_assert(sizeof(IlMoeStoreCtx) == sizeof(HtpQ4MoeRouteCtx), "IlMoeStoreCtx must match HtpQ4MoeRouteCtx");

// Direct HMX VTCM output -> fused SwiGLU -> dst, bypassing gGroupY completely.
// Requires fuseSilu != 0, resultC % 64 == 0, and panel oy_begin/oy_end aligned to 4.
// Each HMX tile vector t_idx holds 32 columns for two adjacent rows (2*t_idx, 2*t_idx+1),
// interleaved as [(r0,c0),(r1,c0), (r0,c1),(r1,c1), ...]. Since gate/up columns are
// interleaved in pairs (g, u), each 32-bit word is either a gate pair or an up pair, so
// two word deals (-4) + two halfword deals (-2) produce full 64-lane gate/up vectors for
// both rows directly from 4 adjacent oy tiles.
static void il_moe_store_ox_swiglu(void *ctx, void *vtcm_out_ptr, const uint8_t *bias, int m, int ox, int oy_start,
                                   int oy_begin, int oy_end) {
  const IlMoeStoreCtx *mc          = (const IlMoeStoreCtx *) ctx;
  const IlShape       *s           = mc->shape;
  const int32_t       *sorted      = mc->sorted;
  const __fp16        *vtcm_output = (const __fp16 *) vtcm_out_ptr;
  const int            baseRow     = ox * 32;
  int                  valid_xi    = m - baseRow;
  if (valid_xi > 32) {
    valid_xi = 32;
  }
  if (valid_xi <= 0) {
    return;
  }
  const int resultC    = s->resultC;
  __fp16   *dst        = s->dst;
  const int dstAligned = (((uintptr_t) dst) & 127) == 0;
#if HTP_OPS_PWL_LEARNED8
  const HVX_Vector lut_idx   = *((const HVX_Vector *) htp_ops_silu_learned_index_lut);
  const HVX_Vector lut_slope = *((const HVX_Vector *) htp_ops_silu_learned_slope);
  const HVX_Vector lut_bias  = *((const HVX_Vector *) htp_ops_silu_learned_bias);
#else
  const HVX_Vector lut_idx   = Q6_V_vzero();
  const HVX_Vector lut_slope = Q6_V_vzero();
  const HVX_Vector lut_bias  = Q6_V_vzero();
#endif
  if (bias == nullptr) {
    int xi = 0;
    if (dstAligned) {
      for (; xi + 2 <= valid_xi; xi += 2) {
        const int t_idx = xi >> 1;
        __fp16   *to0   = dst + (size_t) sorted[baseRow + xi] * resultC;
        __fp16   *to1   = dst + (size_t) sorted[baseRow + xi + 1] * resultC;
        for (int oy = oy_begin; oy < oy_end; oy += 4) {
          const int            off = oy - oy_start;
          const HVX_Vector     t0  = vmem(vtcm_output + (size_t) off * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t1  = vmem(vtcm_output + (size_t) (off + 1) * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t2  = vmem(vtcm_output + (size_t) (off + 2) * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t3  = vmem(vtcm_output + (size_t) (off + 3) * 1024 + (size_t) t_idx * 64);
          const HVX_VectorPair w01 = Q6_W_vdeal_VVR(t1, t0, -4);
          const HVX_VectorPair w23 = Q6_W_vdeal_VVR(t3, t2, -4);
          const HVX_VectorPair gg  = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
          const HVX_VectorPair uu  = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
          const HVX_Vector     s0  = htp_ops_silu_pwl_fp16_vec_preloaded(Q6_V_lo_W(gg), lut_idx, lut_slope, lut_bias);
          const HVX_Vector     s1  = htp_ops_silu_pwl_fp16_vec_preloaded(Q6_V_hi_W(gg), lut_idx, lut_slope, lut_bias);
          const int            o   = oy * 16;
          vmem((HVX_Vector *) (to0 + o)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(uu), s0));
          vmem((HVX_Vector *) (to1 + o)) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(uu), s1));
        }
      }
      if (xi < valid_xi) {
        const int t_idx = xi >> 1;
        __fp16   *to0   = dst + (size_t) sorted[baseRow + xi] * resultC;
        for (int oy = oy_begin; oy < oy_end; oy += 4) {
          const int            off             = oy - oy_start;
          const HVX_Vector     t0              = vmem(vtcm_output + (size_t) off * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t1              = vmem(vtcm_output + (size_t) (off + 1) * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t2              = vmem(vtcm_output + (size_t) (off + 2) * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t3              = vmem(vtcm_output + (size_t) (off + 3) * 1024 + (size_t) t_idx * 64);
          const HVX_VectorPair w01             = Q6_W_vdeal_VVR(t1, t0, -4);
          const HVX_VectorPair w23             = Q6_W_vdeal_VVR(t3, t2, -4);
          const HVX_VectorPair gg              = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
          const HVX_VectorPair uu              = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
          vmem((HVX_Vector *) (to0 + oy * 16)) = htp_ops_binary_mul_silu_fp16_vec(Q6_V_lo_W(uu), Q6_V_lo_W(gg));
        }
      }
    } else {
      for (; xi + 2 <= valid_xi; xi += 2) {
        const int t_idx = xi >> 1;
        __fp16   *to0   = dst + (size_t) sorted[baseRow + xi] * resultC;
        __fp16   *to1   = dst + (size_t) sorted[baseRow + xi + 1] * resultC;
        for (int oy = oy_begin; oy < oy_end; oy += 4) {
          const int            off        = oy - oy_start;
          const HVX_Vector     t0         = vmem(vtcm_output + (size_t) off * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t1         = vmem(vtcm_output + (size_t) (off + 1) * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t2         = vmem(vtcm_output + (size_t) (off + 2) * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t3         = vmem(vtcm_output + (size_t) (off + 3) * 1024 + (size_t) t_idx * 64);
          const HVX_VectorPair w01        = Q6_W_vdeal_VVR(t1, t0, -4);
          const HVX_VectorPair w23        = Q6_W_vdeal_VVR(t3, t2, -4);
          const HVX_VectorPair gg         = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
          const HVX_VectorPair uu         = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
          const int            o          = oy * 16;
          vmemu((HVX_Vector *) (to0 + o)) = htp_ops_binary_mul_silu_fp16_vec(Q6_V_lo_W(uu), Q6_V_lo_W(gg));
          vmemu((HVX_Vector *) (to1 + o)) = htp_ops_binary_mul_silu_fp16_vec(Q6_V_hi_W(uu), Q6_V_hi_W(gg));
        }
      }
      if (xi < valid_xi) {
        const int t_idx = xi >> 1;
        __fp16   *to0   = dst + (size_t) sorted[baseRow + xi] * resultC;
        for (int oy = oy_begin; oy < oy_end; oy += 4) {
          const int            off              = oy - oy_start;
          const HVX_Vector     t0               = vmem(vtcm_output + (size_t) off * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t1               = vmem(vtcm_output + (size_t) (off + 1) * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t2               = vmem(vtcm_output + (size_t) (off + 2) * 1024 + (size_t) t_idx * 64);
          const HVX_Vector     t3               = vmem(vtcm_output + (size_t) (off + 3) * 1024 + (size_t) t_idx * 64);
          const HVX_VectorPair w01              = Q6_W_vdeal_VVR(t1, t0, -4);
          const HVX_VectorPair w23              = Q6_W_vdeal_VVR(t3, t2, -4);
          const HVX_VectorPair gg               = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
          const HVX_VectorPair uu               = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
          vmemu((HVX_Vector *) (to0 + oy * 16)) = htp_ops_binary_mul_silu_fp16_vec(Q6_V_lo_W(uu), Q6_V_lo_W(gg));
        }
      }
    }
    return;
  }
  for (int oy = oy_begin; oy < oy_end; oy += 4) {
    const int            off  = oy - oy_start;
    const HVX_Vector     vb0  = vmemu((const HVX_Vector *) ((const __fp16 *) bias + oy * 32));
    const HVX_Vector     vb1  = vmemu((const HVX_Vector *) ((const __fp16 *) bias + (oy + 2) * 32));
    const HVX_VectorPair bd   = Q6_W_vdeal_VVR(vb1, vb0, -2);
    const HVX_Vector     vBg  = Q6_V_lo_W(bd);
    const HVX_Vector     vBu  = Q6_V_hi_W(bd);
    const HVX_Vector    *src0 = (const HVX_Vector *) (vtcm_output + (size_t) off * 1024);
    const HVX_Vector    *src1 = (const HVX_Vector *) (vtcm_output + (size_t) (off + 1) * 1024);
    const HVX_Vector    *src2 = (const HVX_Vector *) (vtcm_output + (size_t) (off + 2) * 1024);
    const HVX_Vector    *src3 = (const HVX_Vector *) (vtcm_output + (size_t) (off + 3) * 1024);
    const int            o    = oy * 16;
    int                  xi   = 0;
    for (; xi + 2 <= valid_xi; xi += 2) {
      const int            t_idx = xi >> 1;
      const HVX_VectorPair w01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -4);
      const HVX_VectorPair w23   = Q6_W_vdeal_VVR(src3[t_idx], src2[t_idx], -4);
      const HVX_VectorPair gg    = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
      const HVX_VectorPair uu    = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
      const HVX_Vector     g0    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(gg), vBg));
      const HVX_Vector     g1    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_hi_W(gg), vBg));
      const HVX_Vector     u0    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(uu), vBu));
      const HVX_Vector     u1    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_hi_W(uu), vBu));
      __fp16              *to0   = dst + (size_t) sorted[baseRow + xi] * resultC + o;
      __fp16              *to1   = dst + (size_t) sorted[baseRow + xi + 1] * resultC + o;
      vmemu((HVX_Vector *) to0)  = htp_ops_binary_mul_silu_fp16_vec(u0, g0);
      vmemu((HVX_Vector *) to1)  = htp_ops_binary_mul_silu_fp16_vec(u1, g1);
    }
    if (xi < valid_xi) {
      const int            t_idx = xi >> 1;
      const HVX_VectorPair w01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -4);
      const HVX_VectorPair w23   = Q6_W_vdeal_VVR(src3[t_idx], src2[t_idx], -4);
      const HVX_VectorPair gg    = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
      const HVX_VectorPair uu    = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
      const HVX_Vector     g0    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(gg), vBg));
      const HVX_Vector     u0    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(uu), vBu));
      __fp16              *to0   = dst + (size_t) sorted[baseRow + xi] * resultC + o;
      vmemu((HVX_Vector *) to0)  = htp_ops_binary_mul_silu_fp16_vec(u0, g0);
    }
  }
}

// Direct HMX VTCM output -> weighted accumulate into packed dst, bypassing gGroupY completely.
// Safe across concurrent ox workers because the caller verifies !hasDupTok for the chunk, so
// every row in the chunk maps to a distinct token gRowU[r], and different panels own disjoint packs.
static void il_moe_store_ox_route(void *ctx, void *vtcm_out_ptr, const uint8_t *bias, int m, int ox, int oy_start,
                                  int oy_begin, int oy_end) {
  const IlMoeStoreCtx *mc          = (const IlMoeStoreCtx *) ctx;
  const IlShape       *s           = mc->shape;
  const int32_t       *sorted      = mc->sorted;
  const __fp16        *vtcm_output = (const __fp16 *) vtcm_out_ptr;
  const int            baseRow     = ox * 32;
  int                  valid_xi    = m - baseRow;
  if (valid_xi > 32) {
    valid_xi = 32;
  }
  if (valid_xi <= 0) {
    return;
  }
  __fp16   *dstBase    = mc->dstOverride != nullptr ? mc->dstOverride : s->dst;
  const int dstInVtcm  = mc->dstInVtcm;
  const int dstAligned = dstInVtcm ? 1 : ((((uintptr_t) dstBase) & 127) == 0);
  const int hasBias    = bias != nullptr;
  const int overwrite  = mc->overwrite;
  // Hoist token offsets and route weights once across all oy packs (eliminates 15/16 pointer chases).
  int32_t   tokOff[32];
  uint16_t  rwBits[32];
  for (int xi = 0; xi < valid_xi; ++xi) {
    const int r = sorted[baseRow + xi];
    tokOff[xi]  = gRowU[r] * 64;
    rwBits[xi]  = gRouteW[r];
  }
  for (int oy = oy_begin; oy < oy_end; oy += 2) {
    const int         p      = oy >> 1;
    const HVX_Vector *src0   = (const HVX_Vector *) (vtcm_output + (size_t) (oy - oy_start) * 1024);
    const HVX_Vector *src1   = (const HVX_Vector *) (vtcm_output + (size_t) (oy + 1 - oy_start) * 1024);
    __fp16           *toBase = dstBase + (size_t) p * s->tokens * 64;
    const HVX_Vector  vBias  = hasBias ? vmemu((const HVX_Vector *) ((const __fp16 *) bias + oy * 32)) : Q6_V_vzero();
    int               xi     = 0;
    if (overwrite && dstAligned && !hasBias) {
      for (; xi + 4 <= valid_xi; xi += 4) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        __fp16              *d1    = toBase + tokOff[xi + 1];
        __fp16              *d2    = toBase + tokOff[xi + 2];
        __fp16              *d3    = toBase + tokOff[xi + 3];
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        const HVX_VectorPair p23   = Q6_W_vdeal_VVR(src1[t_idx + 1], src0[t_idx + 1], -2);
        vmem((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p01), Q6_Vh_vsplat_R(rwBits[xi])));
        vmem((HVX_Vector *) d1) =
          Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p01), Q6_Vh_vsplat_R(rwBits[xi + 1])));
        vmem((HVX_Vector *) d2) =
          Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p23), Q6_Vh_vsplat_R(rwBits[xi + 2])));
        vmem((HVX_Vector *) d3) =
          Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p23), Q6_Vh_vsplat_R(rwBits[xi + 3])));
      }
      for (; xi + 2 <= valid_xi; xi += 2) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        __fp16              *d1    = toBase + tokOff[xi + 1];
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        vmem((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p01), Q6_Vh_vsplat_R(rwBits[xi])));
        vmem((HVX_Vector *) d1) =
          Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p01), Q6_Vh_vsplat_R(rwBits[xi + 1])));
      }
      if (xi < valid_xi) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        vmem((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p01), Q6_Vh_vsplat_R(rwBits[xi])));
      }
    } else if (overwrite) {
      for (; xi + 2 <= valid_xi; xi += 2) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        __fp16              *d1    = toBase + tokOff[xi + 1];
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        HVX_Vector           a0    = Q6_V_lo_W(p01);
        HVX_Vector           a1    = Q6_V_hi_W(p01);
        if (hasBias) {
          a0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a0, vBias));
          a1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a1, vBias));
        }
        vmemu((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, Q6_Vh_vsplat_R(rwBits[xi])));
        vmemu((HVX_Vector *) d1) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a1, Q6_Vh_vsplat_R(rwBits[xi + 1])));
      }
      if (xi < valid_xi) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        HVX_Vector           a0    = Q6_V_lo_W(p01);
        if (hasBias) {
          a0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a0, vBias));
        }
        vmemu((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, Q6_Vh_vsplat_R(rwBits[xi])));
      }
    } else if (dstAligned && !hasBias) {
      if (dstInVtcm) {
        for (; xi + 4 <= valid_xi; xi += 4) {
          const int            t_idx = xi >> 1;
          __fp16              *d0    = toBase + tokOff[xi];
          __fp16              *d1    = toBase + tokOff[xi + 1];
          __fp16              *d2    = toBase + tokOff[xi + 2];
          __fp16              *d3    = toBase + tokOff[xi + 3];
          const HVX_Vector     b0    = vmem((const HVX_Vector *) d0);
          const HVX_Vector     b1    = vmem((const HVX_Vector *) d1);
          const HVX_Vector     b2    = vmem((const HVX_Vector *) d2);
          const HVX_Vector     b3    = vmem((const HVX_Vector *) d3);
          const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
          const HVX_VectorPair p23   = Q6_W_vdeal_VVR(src1[t_idx + 1], src0[t_idx + 1], -2);
          const HVX_Vector     v0    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p01), Q6_Vh_vsplat_R(rwBits[xi]));
          const HVX_Vector     v1    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p01), Q6_Vh_vsplat_R(rwBits[xi + 1]));
          const HVX_Vector     v2    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p23), Q6_Vh_vsplat_R(rwBits[xi + 2]));
          const HVX_Vector     v3    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p23), Q6_Vh_vsplat_R(rwBits[xi + 3]));
          vmem((HVX_Vector *) d0)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v0, b0));
          vmem((HVX_Vector *) d1)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v1, b1));
          vmem((HVX_Vector *) d2)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v2, b2));
          vmem((HVX_Vector *) d3)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v3, b3));
        }
      } else {
        for (; xi + 4 <= valid_xi; xi += 4) {
          if (xi + 8 <= valid_xi) {
            for (int k = 4; k < 8; ++k) {
              uint8_t *pf = (uint8_t *) (toBase + tokOff[xi + k]);
              Q6_dcfetch_A(pf);
              Q6_dcfetch_A(pf + 64);
            }
          }
          const int            t_idx = xi >> 1;
          __fp16              *d0    = toBase + tokOff[xi];
          __fp16              *d1    = toBase + tokOff[xi + 1];
          __fp16              *d2    = toBase + tokOff[xi + 2];
          __fp16              *d3    = toBase + tokOff[xi + 3];
          const HVX_Vector     b0    = vmem((const HVX_Vector *) d0);
          const HVX_Vector     b1    = vmem((const HVX_Vector *) d1);
          const HVX_Vector     b2    = vmem((const HVX_Vector *) d2);
          const HVX_Vector     b3    = vmem((const HVX_Vector *) d3);
          const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
          const HVX_VectorPair p23   = Q6_W_vdeal_VVR(src1[t_idx + 1], src0[t_idx + 1], -2);
          const HVX_Vector     v0    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p01), Q6_Vh_vsplat_R(rwBits[xi]));
          const HVX_Vector     v1    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p01), Q6_Vh_vsplat_R(rwBits[xi + 1]));
          const HVX_Vector     v2    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p23), Q6_Vh_vsplat_R(rwBits[xi + 2]));
          const HVX_Vector     v3    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p23), Q6_Vh_vsplat_R(rwBits[xi + 3]));
          vmem((HVX_Vector *) d0)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v0, b0));
          vmem((HVX_Vector *) d1)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v1, b1));
          vmem((HVX_Vector *) d2)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v2, b2));
          vmem((HVX_Vector *) d3)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v3, b3));
        }
      }
      for (; xi + 2 <= valid_xi; xi += 2) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        __fp16              *d1    = toBase + tokOff[xi + 1];
        const HVX_Vector     b0    = vmem((const HVX_Vector *) d0);
        const HVX_Vector     b1    = vmem((const HVX_Vector *) d1);
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        const HVX_Vector     v0    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p01), Q6_Vh_vsplat_R(rwBits[xi]));
        const HVX_Vector     v1    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p01), Q6_Vh_vsplat_R(rwBits[xi + 1]));
        vmem((HVX_Vector *) d0)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v0, b0));
        vmem((HVX_Vector *) d1)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v1, b1));
      }
      if (xi < valid_xi) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        const HVX_Vector     b0    = vmem((const HVX_Vector *) d0);
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        const HVX_Vector     v0    = Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p01), Q6_Vh_vsplat_R(rwBits[xi]));
        vmem((HVX_Vector *) d0)    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(v0, b0));
      }
    } else {
      for (; xi + 4 <= valid_xi; xi += 4) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        __fp16              *d1    = toBase + tokOff[xi + 1];
        __fp16              *d2    = toBase + tokOff[xi + 2];
        __fp16              *d3    = toBase + tokOff[xi + 3];
        const HVX_Vector     b0    = vmemu((const HVX_Vector *) d0);
        const HVX_Vector     b1    = vmemu((const HVX_Vector *) d1);
        const HVX_Vector     b2    = vmemu((const HVX_Vector *) d2);
        const HVX_Vector     b3    = vmemu((const HVX_Vector *) d3);
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        const HVX_VectorPair p23   = Q6_W_vdeal_VVR(src1[t_idx + 1], src0[t_idx + 1], -2);
        HVX_Vector           a0    = Q6_V_lo_W(p01);
        HVX_Vector           a1    = Q6_V_hi_W(p01);
        HVX_Vector           a2    = Q6_V_lo_W(p23);
        HVX_Vector           a3    = Q6_V_hi_W(p23);
        if (hasBias) {
          a0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a0, vBias));
          a1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a1, vBias));
          a2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a2, vBias));
          a3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a3, vBias));
        }
        const HVX_Vector v0      = Q6_Vqf16_vmpy_VhfVhf(a0, Q6_Vh_vsplat_R(rwBits[xi]));
        const HVX_Vector v1      = Q6_Vqf16_vmpy_VhfVhf(a1, Q6_Vh_vsplat_R(rwBits[xi + 1]));
        const HVX_Vector v2      = Q6_Vqf16_vmpy_VhfVhf(a2, Q6_Vh_vsplat_R(rwBits[xi + 2]));
        const HVX_Vector v3      = Q6_Vqf16_vmpy_VhfVhf(a3, Q6_Vh_vsplat_R(rwBits[xi + 3]));
        vmemu((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b0, Q6_Vhf_equals_Vqf16(v0)));
        vmemu((HVX_Vector *) d1) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b1, Q6_Vhf_equals_Vqf16(v1)));
        vmemu((HVX_Vector *) d2) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b2, Q6_Vhf_equals_Vqf16(v2)));
        vmemu((HVX_Vector *) d3) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b3, Q6_Vhf_equals_Vqf16(v3)));
      }
      for (; xi + 2 <= valid_xi; xi += 2) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        __fp16              *d1    = toBase + tokOff[xi + 1];
        const HVX_Vector     b0    = vmemu((const HVX_Vector *) d0);
        const HVX_Vector     b1    = vmemu((const HVX_Vector *) d1);
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        HVX_Vector           a0    = Q6_V_lo_W(p01);
        HVX_Vector           a1    = Q6_V_hi_W(p01);
        if (hasBias) {
          a0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a0, vBias));
          a1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a1, vBias));
        }
        const HVX_Vector v0      = Q6_Vqf16_vmpy_VhfVhf(a0, Q6_Vh_vsplat_R(rwBits[xi]));
        const HVX_Vector v1      = Q6_Vqf16_vmpy_VhfVhf(a1, Q6_Vh_vsplat_R(rwBits[xi + 1]));
        vmemu((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b0, Q6_Vhf_equals_Vqf16(v0)));
        vmemu((HVX_Vector *) d1) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b1, Q6_Vhf_equals_Vqf16(v1)));
      }
      if (xi < valid_xi) {
        const int            t_idx = xi >> 1;
        __fp16              *d0    = toBase + tokOff[xi];
        const HVX_Vector     b0    = vmemu((const HVX_Vector *) d0);
        const HVX_VectorPair p01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -2);
        HVX_Vector           a0    = Q6_V_lo_W(p01);
        if (hasBias) {
          a0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a0, vBias));
        }
        const HVX_Vector v0      = Q6_Vqf16_vmpy_VhfVhf(a0, Q6_Vh_vsplat_R(rwBits[xi]));
        vmemu((HVX_Vector *) d0) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(b0, Q6_Vhf_equals_Vqf16(v0)));
      }
    }
  }
}

// ---- route setup: zero the packed accumulator and normalize the routing weights ----

// Both are per-token independent: the packed output slice of a token range is disjoint, and
// gRouteW is written only for that range. Doing them serially left a 786 KB memset plus a
// scalar divide per route on the issuing thread.
typedef struct {
  worker_synctoken_t *sync;
  __fp16             *dst;
  const __fp16       *pw;
  const int32_t      *route;
  int                 tokens;
  int                 topk;
  int                 experts;
  int                 outPacks;
  int                 t0;
  int                 t1;
  int                 skipZeroDst;
  float               routeEps;
  float               routeScale;
} IlRouteTask;

static inline HVX_Vector il_rsqrt_v(HVX_Vector x) {
  union {
    float    f;
    uint32_t u;
  } ch = { 0.5f }, c15 = { 1.5f };

  const HVX_Vector vHalf = Q6_V_vsplat_R(ch.u);
  const HVX_Vector v15   = Q6_V_vsplat_R(c15.u);
  HVX_Vector       y     = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5f3759df), Q6_Vuw_vlsr_VuwR(x, 1));
  const HVX_Vector hx    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, vHalf));
  for (int it = 0; it < 2; ++it) {
    const HVX_Vector yy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, y));
    const HVX_Vector t =
      Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v15, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hx, yy))));
    y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
  }
  return y;
}

static void il_route_worker(void *data, int workerIndex) {
  (void) workerIndex;
  const IlRouteTask *s = (const IlRouteTask *) data;
  if (!s->skipZeroDst) {
    const size_t sliceHalves = (size_t) (s->t1 - s->t0) * 64;
    for (int p = 0; p < s->outPacks; ++p) {
      __builtin_memset(s->dst + ((size_t) p * s->tokens + s->t0) * 64, 0, sliceHalves * sizeof(__fp16));
    }
  }
  const uint16_t *pwU16 = (const uint16_t *) s->pw;
  int             t     = s->t0;
  if (s->topk <= 16 && s->t1 - t >= 32) {
    union {
      float    f;
      uint32_t u;
    } ce = { s->routeEps }, cs = { s->routeScale }, ct = { 1e-30f };

    const HVX_Vector                       vEps   = Q6_V_vsplat_R(ce.u);
    const HVX_Vector                       vScale = Q6_V_vsplat_R(cs.u);
    const HVX_Vector                       vTiny  = Q6_V_vsplat_R(ct.u);
    const HVX_Vector                       vOneHf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector                       vZero  = Q6_V_vzero();
    __attribute__((aligned(128))) uint16_t rawPair[8][64];
    __attribute__((aligned(128))) uint16_t outPair[8][64];
    const int                              nPairs = (s->topk + 1) >> 1;
    for (; t + 32 <= s->t1; t += 32) {
      for (int p = 0; p < nPairs; ++p) {
        const int k0 = 2 * p;
        const int k1 = k0 + 1;
        if (k1 < s->topk) {
          for (int j = 0; j < 32; ++j) {
            const int       tj    = t + j;
            const int32_t  *tr    = s->route + tj * s->topk;
            const uint16_t *tp    = pwU16 + (size_t) tj * s->experts;
            const int       e0    = tr[k0];
            const int       e1    = tr[k1];
            rawPair[p][2 * j]     = ((unsigned) e0 < (unsigned) s->experts) ? tp[e0] : 0u;
            rawPair[p][2 * j + 1] = ((unsigned) e1 < (unsigned) s->experts) ? tp[e1] : 0u;
          }
        } else {
          for (int j = 0; j < 32; ++j) {
            const int       tj    = t + j;
            const int32_t  *tr    = s->route + tj * s->topk;
            const uint16_t *tp    = pwU16 + (size_t) tj * s->experts;
            const int       e0    = tr[k0];
            rawPair[p][2 * j]     = ((unsigned) e0 < (unsigned) s->experts) ? tp[e0] : 0u;
            rawPair[p][2 * j + 1] = 0u;
          }
        }
      }
      __asm__ __volatile__("" ::: "memory");
      HVX_Vector vLo[8], vHi[8];
      HVX_Vector vSum = Q6_Vqf32_vadd_VsfVsf(vEps, vZero);
      for (int p = 0; p < nPairs; ++p) {
        const HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(*((const HVX_Vector *) rawPair[p]), vOneHf);
        vLo[p]                  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp));
        vHi[p]                  = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wp));
        vSum                    = Q6_Vqf32_vadd_Vqf32Vqf32(vSum, Q6_V_lo_W(wp));
        if (2 * p + 1 < s->topk) {
          vSum = Q6_Vqf32_vadd_Vqf32Vqf32(vSum, Q6_V_hi_W(wp));
        }
      }
      const HVX_Vector sumSf  = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_equals_Vqf32(vSum), vTiny);
      const HVX_Vector r      = il_rsqrt_v(sumSf);
      const HVX_Vector invSum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, r));
      const HVX_Vector invSc  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vScale, invSum));
      for (int p = 0; p < nPairs; ++p) {
        const HVX_Vector oLo         = Q6_Vqf32_vmpy_VsfVsf(vLo[p], invSc);
        const HVX_Vector oHi         = Q6_Vqf32_vmpy_VsfVsf(vHi[p], invSc);
        *((HVX_Vector *) outPair[p]) = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(oHi, oLo));
      }
      __asm__ __volatile__("" ::: "memory");
      for (int j = 0; j < 32; ++j) {
        const int tj   = t + j;
        const int base = tj * s->topk;
        uint16_t *rw   = gRouteW + base;
        int32_t  *ru   = gRowU + base;
        for (int p = 0; p < nPairs; ++p) {
          const int k0 = 2 * p;
          rw[k0]       = outPair[p][2 * j];
          ru[k0]       = tj;
          if (k0 + 1 < s->topk) {
            rw[k0 + 1] = outPair[p][2 * j + 1];
            ru[k0 + 1] = tj;
          }
        }
      }
    }
  }
  for (; t < s->t1; ++t) {
    const int32_t *tRoute = s->route + t * s->topk;
    const __fp16  *tPw    = s->pw + (size_t) t * s->experts;
    float          sum    = s->routeEps;
    if (s->topk <= 16) {
      float vals[16];
      for (int k = 0; k < s->topk; ++k) {
        const int e = tRoute[k];
        float     g = 0.0f;
        if (e >= 0 && e < s->experts) {
          g = (float) tPw[e];
          sum += g;
        }
        vals[k] = g;
      }
      if (sum < 1e-30f) {
        sum = 1e-30f;
      }
      const float invScale = s->routeScale / sum;
      for (int k = 0; k < s->topk; ++k) {
        const __fp16 hw = (__fp16)(vals[k] * invScale);
        uint16_t wb;
        __builtin_memcpy(&wb, &hw, 2);
        gRouteW[t * s->topk + k] = wb;
        gRowU[t * s->topk + k]   = t;
      }
    } else {
      for (int k = 0; k < s->topk; ++k) {
        const int e = tRoute[k];
        if (e >= 0 && e < s->experts) {
          sum += (float) tPw[e];
        }
      }
      if (sum < 1e-30f) {
        sum = 1e-30f;
      }
      const float invScale = s->routeScale / sum;
      for (int k = 0; k < s->topk; ++k) {
        const int e = tRoute[k];
        float     g = 0.0f;
        if (e >= 0 && e < s->experts) {
          g = (float) tPw[e];
        }
        const __fp16 hw = (__fp16)(g * invScale);
        uint16_t wb;
        __builtin_memcpy(&wb, &hw, 2);
        gRouteW[t * s->topk + k] = wb;
        gRowU[t * s->topk + k]   = t;
      }
    }
  }
  if (s->sync != nullptr) {
    worker_pool_synctoken_jobdone(s->sync);
  }
}

// ---- worker dispatch --------------------------------------------------------

static inline int il_pool_width(void) {
  int nw = (int) g_max_num_workers;
  return nw > IL_MAX_WORKERS ? IL_MAX_WORKERS : nw;
}

// Splits [0, extent) into exactly nw non-empty slices (callers clamp nw <= extent,
// so no slice comes out empty and the synctoken count stays exact). `m` remains the
// chunk row count: the row-parallel stages split rows, the route epilogue splits
// channel packs. With sync == NULL every slice runs inline and no token is signalled.
static int il_submit(IlTask *tasks, int nw, worker_synctoken_t *sync, const IlShape *shape, const int32_t *sorted,
                     int m, int extent, worker_callback_t fn, int hasDupTok = 0) {
  int submitted = 0;
  for (int w = 0; w < nw; ++w) {
    tasks[w].sync      = sync;
    tasks[w].shape     = shape;
    tasks[w].sorted    = sorted;
    tasks[w].m         = m;
    tasks[w].j0        = extent * w / nw;
    tasks[w].j1        = extent * (w + 1) / nw;
    tasks[w].hasDupTok = hasDupTok;
    ++submitted;
    worker_pool_job_t job;
    job.fptr = fn;
    job.dptr = &tasks[w];
    if (sync == nullptr || worker_pool_submit(NULL, job) != 0) {
      fn(&tasks[w], 0);
    }
  }
  return submitted;
}

static inline int il_epi_extent(const IlShape *s, int m) {
  return s->routeWeight ? s->outPacks : m;
}

static inline worker_callback_t il_epi_fn(const IlShape *s) {
  return s->routeWeight ? il_route_epi_worker : il_epi_worker;
}

static inline void il_gather_range(const IlShape *s, const int32_t *sorted, int m) {
  IlTask t;
  il_submit(&t, 1, nullptr, s, sorted, m, m, il_gather_worker, 0);
}

static inline void il_epilogue_range(const IlShape *s, const int32_t *sorted, int m, int hasDupTok) {
  IlTask t;
  il_submit(&t, 1, nullptr, s, sorted, m, il_epi_extent(s, m), il_epi_fn(s), hasDupTok);
}

static void il_gather_stage(const IlShape *s, const IlChunk *c) {
  const int nw = il_pool_width();
  if (nw < 2 || c->m < IL_PAR_MIN_ROWS) {
    il_gather_range(s, c->sorted, c->m);
    return;
  }
  IlTask             tasks[IL_MAX_WORKERS];
  worker_synctoken_t sync;
  const int          slices = nw < c->m ? nw : c->m;
  worker_pool_synctoken_init(&sync, (unsigned) slices);
  il_submit(tasks, slices, &sync, s, c->sorted, c->m, c->m, il_gather_worker, 0);
  worker_pool_synctoken_wait(&sync);
}

// The pipelined step: chunk `done`'s epilogue and chunk `next`'s gather share
// one synctoken round trip. They write disjoint buffers (dst vs gGroupX) and
// read disjoint ones (gGroupY vs src), so the two job sets interleave freely and
// the pool balances them.
static void il_epilogue_then_gather(const IlShape *s, const IlChunk *done, const IlChunk *next) {
  const int nw        = il_pool_width();
  const int epiExtent = il_epi_extent(s, done->m);
  if (nw < 2 || done->m + next->m < IL_PAR_MIN_ROWS) {
    il_epilogue_range(s, done->sorted, done->m, done->hasDupTok);
    il_gather_range(s, next->sorted, next->m);
    return;
  }
  IlTask    epiTasks[IL_MAX_WORKERS];
  IlTask    gatherTasks[IL_MAX_WORKERS];
  // For route epilogue, split 1 pack per task when outPacks fits IL_MAX_WORKERS so the
  // pool balances the second wave alongside gather jobs instead of straggling on 2-pack tasks.
  const int nEpi    = (s->routeWeight && epiExtent <= IL_MAX_WORKERS) ? epiExtent : (nw < epiExtent ? nw : epiExtent);
  const int nGather = nw < next->m ? nw : next->m;
  worker_synctoken_t sync;
  worker_pool_synctoken_init(&sync, (unsigned) (nEpi + nGather));
  il_submit(epiTasks, nEpi, &sync, s, done->sorted, done->m, epiExtent, il_epi_fn(s), done->hasDupTok);
  il_submit(gatherTasks, nGather, &sync, s, next->sorted, next->m, next->m, il_gather_worker, 0);
  worker_pool_synctoken_wait(&sync);
}

static void il_epilogue_finish(const IlShape *s, const IlChunk *c) {
  const int nw     = il_pool_width();
  const int extent = il_epi_extent(s, c->m);
  // Check row count (c->m), not extent: route epilogue splits over outPacks (e.g. 12 < 16).
  if (nw < 2 || c->m < IL_PAR_MIN_ROWS || extent < 2) {
    il_epilogue_range(s, c->sorted, c->m, c->hasDupTok);
    return;
  }
  IlTask             tasks[IL_MAX_WORKERS];
  worker_synctoken_t sync;
  const int          slices = nw < extent ? nw : extent;
  worker_pool_synctoken_init(&sync, (unsigned) slices);
  il_submit(tasks, slices, &sync, s, c->sorted, c->m, extent, il_epi_fn(s), c->hasDupTok);
  worker_pool_synctoken_wait(&sync);
}

static __attribute__((noinline)) int il_try_decode_batched_fast(
  __fp16 *dst, const __fp16 *src, const int32_t *route, const uint8_t *weights, const uint8_t *bias,
  const uint8_t *probs, int inC, int resultC, int experts, int topk, int groups, int weightStride, int biasStride,
  int asymmetric, int kPad, int nPad, float routeEps, float routeScale, int canFuseSwiglu,
  unsigned long long il_route_start, unsigned long long il_total_start) {
  int expIds[GEMV_I8_MOE_MAX_EXPERTS];
  int rowIds[GEMV_I8_MOE_MAX_EXPERTS];
  for (int k = 0; k < topk; ++k) {
    const int e = route[k];
    if ((unsigned) e >= (unsigned) experts) {
      return -1;
    }
    int pos = k;
    while (pos > 0 && expIds[pos - 1] > e) {
      expIds[pos] = expIds[pos - 1];
      rowIds[pos] = rowIds[pos - 1];
      --pos;
    }
    if (pos > 0 && expIds[pos - 1] == e) {
      return -1;
    }
    expIds[pos] = e;
    rowIds[pos] = k;
  }
  const uint8_t *banks[GEMV_I8_MOE_MAX_EXPERTS];
  const uint8_t *biases[GEMV_I8_MOE_MAX_EXPERTS];
  for (int c = 0; c < topk; ++c) {
    const int e = expIds[c];
    banks[c]    = weights + (size_t) e * weightStride;
    biases[c]   = bias != nullptr ? (bias + (size_t) e * biasStride) : nullptr;
  }
  if (canFuseSwiglu) {
    uint8_t *outs[GEMV_I8_MOE_MAX_EXPERTS];
    for (int c = 0; c < topk; ++c) {
      outs[c] = (uint8_t *) (dst + (size_t) rowIds[c] * resultC);
    }
    IL_ADD(1, il_route_start);
    IL_BUMP(6, topk);
    IL_BUMP(7, topk);
    const unsigned long long gt = IL_T0();
    const int ret = hmx_matmulq4block_gemv_i8_moe_swiglu(outs, banks, bias != nullptr ? biases : nullptr, topk,
                                                         (const uint8_t *) src, kPad, nPad, groups, asymmetric);
    IL_ADD(3, gt);
    if (ret == 0) {
      IL_BUMP(8, topk);
      IL_ADD(0, il_total_start);
      return 0;
    }
    return -1;
  }
  const __fp16 *tPw = (const __fp16 *) probs;
  float         vals[GEMV_I8_MOE_MAX_EXPERTS];
  float         sum = routeEps;
  for (int c = 0; c < topk; ++c) {
    const float g = (float) tPw[expIds[c]];
    vals[c]       = g;
    sum += g;
  }
  if (sum < 1e-30f) {
    sum = 1e-30f;
  }
  const float    invScale = routeScale / sum;
  const uint8_t *xs[GEMV_I8_MOE_MAX_EXPERTS];
  uint16_t       rweights[GEMV_I8_MOE_MAX_EXPERTS];
  for (int c = 0; c < topk; ++c) {
    xs[c]           = (const uint8_t *) (src + (size_t) rowIds[c] * inC);
    const __fp16 hw = (__fp16)(vals[c] * invScale);
    uint16_t wb;
    __builtin_memcpy(&wb, &hw, 2);
    rweights[c] = wb;
  }
  IL_ADD(1, il_route_start);
  IL_BUMP(6, topk);
  IL_BUMP(7, topk);
  const unsigned long long gt = IL_T0();
  const int ret = hmx_matmulq4block_gemv_i8_moe_route((uint8_t *) dst, xs, banks, bias != nullptr ? biases : nullptr,
                                                      rweights, topk, kPad, nPad, groups, asymmetric);
  IL_ADD(3, gt);
  if (ret == 0) {
    IL_BUMP(8, topk);
    IL_ADD(0, il_total_start);
    return 0;
  }
  return -1;
}

AEEResult htp_ops_indexed_linear_fp16(uint8_t *out, uint8_t *x, uint8_t *ids, uint8_t *weights, uint8_t *alpha,
                                      uint8_t *bias, uint8_t *probs, int32_t rows, int32_t inC, int32_t outC,
                                      int32_t experts, int32_t topk, int32_t inputMode, int32_t groups,
                                      int32_t groupSize, int32_t weightStride, int32_t fuseSilu, int32_t asymmetric,
                                      int32_t routeWeight, float routeEps, float routeScale, int32_t srcPacked) {
  (void) alpha;
  (void) groupSize;
  if (out == nullptr || x == nullptr || ids == nullptr || weights == nullptr) {
    return -1;
  }
  if (rows <= 0 || inC <= 0 || outC <= 0 || experts <= 0 || topk <= 0 || groups <= 1) {
    return -2;
  }
  if (fuseSilu != 0 && (outC & 1) != 0) {
    return -3;
  }
  if (outC > IL_MAX_CHANNELS || inC > IL_MAX_CHANNELS || experts > IL_MAX_EXPERTS || rows > IL_MAX_ROWS) {
    return -4;
  }
  if (routeWeight != 0 && (probs == nullptr || fuseSilu != 0 || rows % topk != 0)) {
    return -8;
  }
  if (inputMode == 0 && (rows % topk) != 0) {
    return -8;
  }
  const unsigned long long il_total_start = IL_T0();
  const int                icP            = (inC + 31) >> 5;
  const int                ocP            = (outC + 31) >> 5;
  // The GEMMs are handed the tile-padded extents: neither one masks a partial
  // output tile, and the vrmpy bank already carries zeroed pad channels.
  const int                kPad           = icP * 32;
  const int                nPad           = ocP * 32;
  const int                inPacks        = (kPad + 63) >> 6;
  const int                outPacks       = (nPad + 63) >> 6;
  if (inPacks > IL_MAX_PACKS || outPacks > IL_MAX_PACKS) {
    return -5;
  }
  // The vrmpy bank needs whole 32-channel k tiles, every scale block has to
  // cover a whole number of them, and pack-64 staging wants whole 64-wide packs.
  if ((inC % 64) != 0 || icP % groups != 0) {
    return -6;
  }
  const uint64_t expectedBankBytes = (uint64_t) ocP * ((uint64_t) 512u * (uint64_t) icP + (uint64_t) groups * 128u);
  if (weightStride <= 0 || (uint64_t) weightStride < expectedBankBytes ||
      (uint64_t) experts * (uint64_t) weightStride > (uint64_t) SIZE_MAX) {
    return -6;
  }
  const int      biasStride = ocP * 32 * (int) sizeof(int16_t) + 64;
  const int      resultC    = fuseSilu ? (outC >> 1) : outC;
  const int32_t *route      = (const int32_t *) ids;
  const __fp16  *src        = (const __fp16 *) x;
  __fp16        *dst        = (__fp16 *) out;

  const unsigned long long il_route_start = IL_T0();
  const int                tokens         = rows / topk;
  const int                canFuseSwiglu  = (fuseSilu != 0 && (resultC % 64) == 0 && nPad == outC);
  const int                canFuseRoute   = (routeWeight != 0 && (outC % 64) == 0 && nPad == outC);

  // Fast decode path (tokens == 1): skip the O(experts) histogram/prefix-sum/chunk-scan loops
  // when all topk routed experts are valid and distinct, sorting the small (expert, row) list
  // by ascending expert id to preserve the exact accumulation order of the general path.
  if (tokens == 1 && rows == topk && topk >= 2 && topk <= GEMV_I8_MOE_MAX_EXPERTS &&
      ((canFuseSwiglu && inputMode == 0 && (outC % 128) == 0) || (canFuseRoute && inputMode == 1 && !srcPacked))) {
    if (il_try_decode_batched_fast(dst, src, route, weights, bias, probs, inC, resultC, experts, topk, groups,
                                   weightStride, biasStride, asymmetric, kPad, nPad, routeEps, routeScale,
                                   canFuseSwiglu, il_route_start, il_total_start) == 0) {
      return 0;
    }
  }

  if (!il_ensure_route_scratch() || !il_ensure_group_x() || !il_ensure_group_y()) {
    return AEE_ENOMEMORY;
  }

  // Routing: count, prefix-sum, then scatter row ids into per-expert runs.
  for (int e = 0; e < experts; ++e) {
    gCounts[e] = 0;
  }
  for (int r = 0; r < rows; ++r) {
    const int e = route[r];
    if (e >= 0 && e < experts) {
      ++gCounts[e];
    }
  }
  int total = 0;
  for (int e = 0; e < experts; ++e) {
    gOffsets[e]  = total;
    gWritePos[e] = total;
    total += gCounts[e];
  }
  if (routeWeight) {
    for (int e = 0; e < experts; ++e) {
      gLastTok[e]   = -1;
      gExpertDup[e] = 0;
    }
    for (int t = 0, r = 0; t < tokens; ++t) {
      for (int k = 0; k < topk; ++k, ++r) {
        const int e = route[r];
        if ((unsigned) e < (unsigned) experts) {
          if (gLastTok[e] == t) {
            gExpertDup[e] = 1;
          }
          gLastTok[e]             = t;
          gSorted[gWritePos[e]++] = r;
        }
      }
    }
  } else {
    for (int r = 0; r < rows; ++r) {
      const int e = route[r];
      if ((unsigned) e < (unsigned) experts) {
        gSorted[gWritePos[e]++] = r;
      } else {
        for (int o = 0; o < resultC; ++o) {
          dst[(size_t) r * resultC + o] = (__fp16) 0;
        }
      }
    }
  }

  // Flatten the (expert, group) pairs so the pipeline can run one chunk behind
  // another across expert boundaries.
  int chunks = 0;
  for (int e = 0; e < experts; ++e) {
    const int n = gCounts[e];
    if (n <= 0) {
      continue;
    }
    const uint8_t *bank     = weights + (size_t) e * weightStride;
    const uint8_t *bankBias = bias != nullptr ? (bias + (size_t) e * biasStride) : nullptr;
    const int      maxGroup = (canFuseSwiglu || (canFuseRoute && !gExpertDup[e])) ? IL_MAX_FUSED_GROUP : IL_MAX_GROUP;
    for (int c = 0; c < n; c += maxGroup) {
      if (chunks >= IL_MAX_CHUNKS) {
        return -7;
      }
      gChunks[chunks].bank      = bank;
      gChunks[chunks].bankBias  = bankBias;
      gChunks[chunks].sorted    = gSorted + gOffsets[e] + c;
      gChunks[chunks].m         = (n - c) < maxGroup ? (n - c) : maxGroup;
      gChunks[chunks].hasDupTok = routeWeight ? gExpertDup[e] : 0;
      ++chunks;
    }
  }

  int allDecodeM1 = (tokens == 1 && chunks >= 2 && chunks <= GEMV_I8_MOE_MAX_EXPERTS);
  if (allDecodeM1) {
    for (int c = 0; c < chunks; ++c) {
      if (gChunks[c].m != 1) {
        allDecodeM1 = 0;
        break;
      }
    }
  }
  const int canBatchedDecodeSwiglu = (allDecodeM1 && canFuseSwiglu && inputMode == 0 && (outC % 128) == 0);
  const int canBatchedDecodeRoute  = (allDecodeM1 && canFuseRoute && inputMode == 1 && !srcPacked);
  // If chunk 0 visits every token once via the fused route callback, or batched decode
  // overwrites the single output token directly, zeroing dst up front is redundant.
  const int skipZeroDst            = canBatchedDecodeRoute || (canFuseRoute && chunks > 0 && gChunks[0].m == tokens &&
                                                               !gChunks[0].hasDupTok && gChunks[0].m > 1);

  if (routeWeight) {
    // The route epilogue accumulates, so the packed output starts at zero unless chunk 0
    // overwrites every token directly. An out-of-range expert id contributes nothing and
    // needs no row of its own. Same normalization the CPU fold does: the unbiased sigmoid
    // of the selected experts, summed with eps, then scaled.
    IlRouteTask rt   = {};
    rt.dst           = dst;
    rt.pw            = (const __fp16 *) probs;
    rt.route         = route;
    rt.tokens        = tokens;
    rt.topk          = topk;
    rt.experts       = experts;
    rt.outPacks      = outPacks;
    rt.skipZeroDst   = skipZeroDst;
    rt.routeEps      = routeEps;
    rt.routeScale    = routeScale;
    const int nw     = il_pool_width();
    const int slices = (nw < 2 || tokens < IL_PAR_MIN_ROWS) ? 1 : (nw < tokens ? nw : tokens);
    if (slices == 1) {
      rt.sync = nullptr;
      rt.t0   = 0;
      rt.t1   = tokens;
      il_route_worker(&rt, 0);
    } else {
      IlRouteTask        tasks[IL_MAX_WORKERS];
      worker_pool_job_t  jobs[IL_MAX_WORKERS];
      worker_synctoken_t sync;
      worker_pool_synctoken_init(&sync, (unsigned) slices);
      for (int w = 0; w < slices; ++w) {
        tasks[w]      = rt;
        tasks[w].sync = &sync;
        tasks[w].t0   = tokens * w / slices;
        tasks[w].t1   = tokens * (w + 1) / slices;
        jobs[w].fptr  = il_route_worker;
        jobs[w].dptr  = &tasks[w];
      }
      if (worker_pool_enqueue_batch(NULL, jobs, (unsigned) slices) != 0) {
        for (int w = 0; w < slices; ++w) {
          il_route_worker(&tasks[w], 0);
        }
      }
      worker_pool_synctoken_wait(&sync);
    }
  }
  IL_ADD(1, il_route_start);
  IL_BUMP(6, chunks);
  IL_BUMP(7, rows);
  const IlShape shape = { src,
                          dst,
                          gGroupX,
                          gGroupY,
                          inC,
                          inPacks,
                          outC,
                          resultC,
                          outPacks,
                          topk,
                          inputMode,
                          (int) fuseSilu,
                          (int) routeWeight,
                          tokens,
                          (int) srcPacked,
                          inputMode ? rows : tokens };
  if (chunks == 0) {
    IL_ADD(0, il_total_start);
    return 0;
  }

  if (canBatchedDecodeSwiglu) {
    uint8_t       *outs[GEMV_I8_MOE_MAX_EXPERTS];
    const uint8_t *banks[GEMV_I8_MOE_MAX_EXPERTS];
    const uint8_t *biases[GEMV_I8_MOE_MAX_EXPERTS];
    for (int c = 0; c < chunks; ++c) {
      outs[c]   = (uint8_t *) (dst + (size_t) gChunks[c].sorted[0] * resultC);
      banks[c]  = gChunks[c].bank;
      biases[c] = gChunks[c].bankBias;
    }
    const unsigned long long gt = IL_T0();
    const int ret = hmx_matmulq4block_gemv_i8_moe_swiglu(outs, banks, bias != nullptr ? biases : nullptr, chunks,
                                                         (const uint8_t *) src, kPad, nPad, groups, asymmetric);
    IL_ADD(3, gt);
    if (ret == 0) {
      IL_BUMP(8, chunks);
      IL_ADD(0, il_total_start);
      return 0;
    }
  } else if (canBatchedDecodeRoute) {
    const uint8_t *xs[GEMV_I8_MOE_MAX_EXPERTS];
    const uint8_t *banks[GEMV_I8_MOE_MAX_EXPERTS];
    const uint8_t *biases[GEMV_I8_MOE_MAX_EXPERTS];
    uint16_t       rweights[GEMV_I8_MOE_MAX_EXPERTS];
    for (int c = 0; c < chunks; ++c) {
      const int r = gChunks[c].sorted[0];
      xs[c]       = (const uint8_t *) (src + (size_t) r * inC);
      banks[c]    = gChunks[c].bank;
      biases[c]   = gChunks[c].bankBias;
      rweights[c] = gRouteW[r];
    }
    const unsigned long long gt = IL_T0();
    const int ret = hmx_matmulq4block_gemv_i8_moe_route((uint8_t *) dst, xs, banks, bias != nullptr ? biases : nullptr,
                                                        rweights, chunks, kPad, nPad, groups, asymmetric);
    IL_ADD(3, gt);
    if (ret == 0) {
      IL_BUMP(8, chunks);
      IL_ADD(0, il_total_start);
      return 0;
    }
    __builtin_memset(dst, 0, (size_t) outPacks * 64 * sizeof(__fp16));
  }

  const int pow2Shift = (!inputMode && (topk & (topk - 1)) == 0) ? __builtin_ctz(topk) : -1;

  // In prefill (tokens > 1), single-row (m == 1) expert chunks can be batched into 2-engine
  // Dual-DMA multi-expert GEMV launches, eliminating per-expert gather/epilogue/pool round-trips.
  const int canBatchM1Swiglu = (tokens > 1 && canFuseSwiglu && (outC % 128) == 0);
  const int canBatchM1Route  = (tokens > 1 && canFuseRoute && !srcPacked);
  int16_t   m1Idx[IL_MAX_CHUNKS];
  int       m1Count = 0;
  if (canBatchM1Swiglu || canBatchM1Route) {
    for (int c = 0; c < chunks; ++c) {
      if (gChunks[c].m == 1) {
        m1Idx[m1Count++] = (int16_t) c;
      }
    }
  }
  const int useBatchM1 = (m1Count >= 2);

  // Hold HMX execution across all multi-row expert GEMM chunks so each expert skips redundant
  // HAP_compute_res_hmx_lock/unlock syscalls (up to 4,600+ per prefill on 86-expert MoE).
  int hasHmxChunk = 0;
  for (int c = 0; c < chunks; ++c) {
    if (gChunks[c].m > 1) {
      hasHmxChunk = 1;
      break;
    }
  }
  {
    struct HmxExecHold {
      int active;

      explicit HmxExecHold(int enable) : active(enable) {
        if (active) {
          hmx_manager_enable_execution();
        }
      }

      ~HmxExecHold() {
        if (active) {
          hmx_manager_disable_execution();
        }
      }
    } hmxHold(hasHmxChunk);

    int prevActValid     = 0;
    int prevActRow0      = 0;
    int prevActM         = 0;
    int haveGatheredNext = 0;
    int firstChunk       = 0;
    while (firstChunk < chunks && useBatchM1 && gChunks[firstChunk].m == 1) {
      ++firstChunk;
    }
    if (firstChunk < chunks &&
        !(gChunks[firstChunk].m > 1 && (canFuseSwiglu || (canFuseRoute && !gChunks[firstChunk].hasDupTok)))) {
      const unsigned long long t = IL_T0();
      il_gather_stage(&shape, &gChunks[firstChunk]);
      IL_ADD(2, t);
      haveGatheredNext = 1;
    }
    for (int c = firstChunk; c < chunks; ++c) {
      const IlChunk *chunk = &gChunks[c];
      const int      m     = chunk->m;
      if (useBatchM1 && m == 1) {
        continue;
      }
      int nextC = c + 1;
      while (nextC < chunks && useBatchM1 && gChunks[nextC].m == 1) {
        ++nextC;
      }
      const int fusedEpi = (m > 1) && (canFuseSwiglu || (canFuseRoute && !chunk->hasDupTok));
      const int nextFused =
        (nextC < chunks) && (gChunks[nextC].m > 1) && (canFuseSwiglu || (canFuseRoute && !gChunks[nextC].hasDupTok));
      if (!fusedEpi && !haveGatheredNext) {
        const unsigned long long t = IL_T0();
        il_gather_stage(&shape, chunk);
        IL_ADD(2, t);
      }
      haveGatheredNext = 0;
      int                      ret;
      const unsigned long long gt = IL_T0();
      if (m == 1) {
        prevActValid = 0;
        IL_BUMP(8, 1);
        // gGroupX is an in-place scratch buffer overwritten per chunk/op: never reuse or publish
        // cross-command GEMV activation quantization cache entries for it.
        hmx_matmulq4block_gemv_i8_invalidate_act_cache();
        ret = htp_ops_matmul_q4a16_gemv_i8((uint8_t *) gGroupY, (uint8_t *) gGroupX, (uint8_t *) chunk->bank,
                                           (uint8_t *) chunk->bankBias, kPad, nPad, groups, asymmetric);
        hmx_matmulq4block_gemv_i8_invalidate_act_cache();
      } else if (fusedEpi) {
        const int      mp       = (m + 31) >> 5;
        const uint8_t *b_scale  = chunk->bank + (size_t) icP * ocP * 512;
        IlMoeStoreCtx  storeCtx = {};
        storeCtx.shape          = &shape;
        storeCtx.sorted         = chunk->sorted;
        storeCtx.overwrite      = (c == 0 && skipZeroDst) ? 1 : 0;
        int isContiguous        = srcPacked ? 1 : 0;
        int baseRow0            = 0;
        if (inputMode) {
          baseRow0 = chunk->sorted[0];
          for (int j = 0; j < m; ++j) {
            const int row = chunk->sorted[j];
            gInRowMap[j]  = row;
            if (row != baseRow0 + j) {
              isContiguous = 0;
            }
          }
        } else if (pow2Shift >= 0) {
          baseRow0 = chunk->sorted[0] >> pow2Shift;
          for (int j = 0; j < m; ++j) {
            const int row = chunk->sorted[j] >> pow2Shift;
            gInRowMap[j]  = row;
            if (row != baseRow0 + j) {
              isContiguous = 0;
            }
          }
        } else {
          baseRow0 = chunk->sorted[0] / topk;
          for (int j = 0; j < m; ++j) {
            const int row = chunk->sorted[j] / topk;
            gInRowMap[j]  = row;
            if (row != baseRow0 + j) {
              isContiguous = 0;
            }
          }
        }
        if (baseRow0 < 0 || baseRow0 + m > shape.srcRows) {
          isContiguous = 0;
        }
        const uint8_t *srcArg = isContiguous ? (const uint8_t *) (src + (size_t) baseRow0 * 64) : (const uint8_t *) src;
        HtpQ4MoeOps    moeOps = {};
        moeOps.store_ox       = canFuseSwiglu ? il_moe_store_ox_swiglu : il_moe_store_ox_route;
        moeOps.store_ctx      = &storeCtx;
        moeOps.align_oy_4     = canFuseSwiglu ? 1 : 0;
        moeOps.in_row_map     = isContiguous ? nullptr : gInRowMap;
        moeOps.in_row_major   = srcPacked ? 0 : 1;
        moeOps.in_c_stride    = inC;
        moeOps.reuse_prev_act = (isContiguous && prevActValid && prevActRow0 == baseRow0 && prevActM == m) ? 1 : 0;
        auto sizeMoeGemmTiles = [&](int reqMp, int alignNp, int &outMp, int &outNp) {
          const size_t vtcmTotal = (size_t) vtcm_manager_get_vtcm_size();
          const size_t safeVtcm  = vtcmTotal > (128u << 10) ? vtcmTotal - (128u << 10) : 0;
          const size_t perMp     = (size_t) 64 * (size_t) kPad;
          const size_t perNp     = (size_t) 80 * (size_t) kPad + 2048u;
          const int    minNp     = alignNp > 2 ? alignNp : 2;
          if (safeVtcm >= (size_t) reqMp * perMp + (size_t) minNp * perNp) {
            outMp   = reqMp;
            int cap = (int) ((safeVtcm - (size_t) reqMp * perMp) / perNp);
            outNp   = cap < ocP ? cap : ocP;
          } else {
            const size_t availAct = safeVtcm > (size_t) minNp * perNp ? safeVtcm - (size_t) minNp * perNp : 0;
            int          capMp    = (perMp > 0) ? (int) (availAct / (2 * perMp)) : 1;
            if (capMp < 1) {
              capMp = 1;
            }
            outMp                = capMp < reqMp ? capMp : reqMp;
            const size_t usedAct = (size_t) 2 * (size_t) outMp * perMp;
            int          capNp   = safeVtcm > usedAct ? (int) ((safeVtcm - usedAct) / perNp) : minNp;
            outNp                = capNp < ocP ? capNp : ocP;
          }
          // Fused epilogues consume oy tiles in fixed groups: 4 tiles (2 gate + 2 up) for SwiGLU,
          // and 2 tiles (one pack-64 vector) for routed store. Keep panel width aligned to alignNp.
          outNp &= ~(alignNp - 1);
          if (outNp < alignNp) {
            outNp = ocP < alignNp ? ocP : alignNp;
          }
        };
        int tileMp = mp, tileNp = ocP;
        sizeMoeGemmTiles(mp, canFuseSwiglu ? 4 : 2, tileMp, tileNp);
        IL_BUMP(9, mp * 32 - m);
        ret = hmx_matmulq4fp16_moe((uint8_t *) dst, srcArg, chunk->bank, b_scale, chunk->bankBias, m, kPad, nPad,
                                   tileMp, tileNp, icP, groups, asymmetric, 1, shape.srcRows, &moeOps);
        if (isContiguous && tileMp == mp && ret == 0) {
          prevActValid = 1;
          prevActRow0  = baseRow0;
          prevActM     = m;
        } else {
          prevActValid = 0;
        }
      } else {
        prevActValid        = 0;
        const int    mp     = (m + 31) >> 5;
        int          tileMp = mp, tileNp = ocP;
        const size_t vtcmTotal = (size_t) vtcm_manager_get_vtcm_size();
        const size_t safeVtcm  = vtcmTotal > (128u << 10) ? vtcmTotal - (128u << 10) : 0;
        const size_t perMp     = (size_t) 64 * (size_t) kPad;
        const size_t perNp     = (size_t) 80 * (size_t) kPad + 2048u;
        if (safeVtcm >= (size_t) mp * perMp + 2 * perNp) {
          int cap = (int) ((safeVtcm - (size_t) mp * perMp) / perNp);
          tileNp  = cap < ocP ? cap : ocP;
        } else {
          const size_t availAct = safeVtcm > 2 * perNp ? safeVtcm - 2 * perNp : 0;
          int          capMp    = (perMp > 0) ? (int) (availAct / (2 * perMp)) : 1;
          tileMp                = capMp < 1 ? 1 : (capMp < mp ? capMp : mp);
          const size_t usedAct  = (size_t) 2 * (size_t) tileMp * perMp;
          int          capNp    = safeVtcm > usedAct ? (int) ((safeVtcm - usedAct) / perNp) : 2;
          tileNp                = capNp < 1 ? 1 : (capNp < ocP ? capNp : ocP);
        }
        IL_BUMP(9, mp * 32 - m);
        if (m > 32) {
          // gGroupX is overwritten per chunk/op: pass a non-null HtpQ4MoeOps (reuse_prev_act = 0)
          // so hmx_matmulq4fp16_moe neither hits nor publishes cross-command g_act_stage entries.
          const uint8_t *b_scale = chunk->bank + (size_t) icP * ocP * 512;
          HtpQ4MoeOps    noReuse = {};
          ret =
            hmx_matmulq4fp16_moe((uint8_t *) gGroupY, (const uint8_t *) gGroupX, chunk->bank, b_scale, chunk->bankBias,
                                 m, kPad, nPad, tileMp, tileNp, icP, groups, asymmetric, 1, m, &noReuse);
        } else {
          ret = htp_ops_matmul_q4block_a16_fp16((uint8_t *) gGroupY, (uint8_t *) gGroupX, (uint8_t *) chunk->bank,
                                                (uint8_t *) chunk->bankBias, m, kPad, nPad, 0, 1, tileMp, tileNp, icP,
                                                groups, asymmetric, 1, m);
        }
      }
      IL_ADD(3, gt);
      if (ret != 0) {
        return 100 + ret;
      }
      const unsigned long long et = IL_T0();
      if (!fusedEpi) {
        if (nextC < chunks && !nextFused) {
          il_epilogue_then_gather(&shape, chunk, &gChunks[nextC]);
          haveGatheredNext = 1;
          IL_ADD(4, et);
        } else {
          il_epilogue_finish(&shape, chunk);
          IL_ADD(5, et);
        }
      }
    }
  }

  if (useBatchM1) {
    const size_t vtcmTotal = (size_t) vtcm_manager_get_vtcm_size();
    const size_t qaStride  = ((size_t) kPad + 127) & ~(size_t) 127;
    const size_t qscrStr   = asymmetric ? (((size_t) (32 + groups) * 4 + 127) & ~(size_t) 127) : 0;
    const size_t rowTmp    = (canBatchM1Swiglu && srcPacked) ? (size_t) kPad * sizeof(__fp16) : 0;
    const size_t perExp    = rowTmp + qaStride + (size_t) (kPad / 4) * 128 +
                             (asymmetric ? (size_t) groups * 128 + qscrStr : 0) +
                             (size_t) ocP * ((size_t) 512 * icP + (size_t) groups * 128);
    int          maxBatch  = (vtcmTotal > 8192 && perExp > 0) ? (int) ((vtcmTotal - 8192) / perExp) : 1;
    if (maxBatch > GEMV_I8_MOE_MAX_EXPERTS) {
      maxBatch = GEMV_I8_MOE_MAX_EXPERTS;
    }
    if (maxBatch < 1) {
      maxBatch = 1;
    }
    for (int bi = 0; bi < m1Count;) {
      int cnt = m1Count - bi;
      if (cnt > maxBatch) {
        cnt = maxBatch;
      }
      int batchRet = -1;
      if (cnt >= 2) {
        const uint8_t *banks[GEMV_I8_MOE_MAX_EXPERTS];
        const uint8_t *biases[GEMV_I8_MOE_MAX_EXPERTS];
        for (int j = 0; j < cnt; ++j) {
          const IlChunk *ck = &gChunks[m1Idx[bi + j]];
          banks[j]          = ck->bank;
          biases[j]         = ck->bankBias;
        }
        const unsigned long long gt = IL_T0();
        if (canBatchM1Swiglu) {
          uint8_t *outs[GEMV_I8_MOE_MAX_EXPERTS];
          int32_t  srcRows[GEMV_I8_MOE_MAX_EXPERTS];
          for (int j = 0; j < cnt; ++j) {
            const int r = gChunks[m1Idx[bi + j]].sorted[0];
            outs[j]     = (uint8_t *) (dst + (size_t) r * resultC);
            srcRows[j]  = inputMode ? r : (pow2Shift >= 0 ? (r >> pow2Shift) : (r / topk));
          }
          batchRet = hmx_matmulq4block_gemv_i8_moe_swiglu_batch(
            outs, banks, bias != nullptr ? biases : nullptr, (const uint8_t *) src, srcRows, (int) srcPacked,
            srcPacked ? shape.srcRows : inC, cnt, kPad, nPad, groups, asymmetric);
        } else {
          const uint8_t *xs[GEMV_I8_MOE_MAX_EXPERTS];
          int32_t        dstToks[GEMV_I8_MOE_MAX_EXPERTS];
          uint16_t       rweights[GEMV_I8_MOE_MAX_EXPERTS];
          for (int j = 0; j < cnt; ++j) {
            const int r = gChunks[m1Idx[bi + j]].sorted[0];
            xs[j]       = (const uint8_t *) (src + (size_t) r * inC);
            dstToks[j]  = gRowU[r];
            rweights[j] = gRouteW[r];
          }
          batchRet = hmx_matmulq4block_gemv_i8_moe_route_batch((uint8_t *) dst, tokens, dstToks, xs, banks,
                                                               bias != nullptr ? biases : nullptr, rweights, cnt, kPad,
                                                               nPad, groups, asymmetric);
        }
        IL_ADD(3, gt);
        if (batchRet == 0) {
          IL_BUMP(8, cnt);
          bi += cnt;
          continue;
        }
      }
      // Fallback for trailing single m == 1 chunk or tight VTCM.
      for (int j = 0; j < cnt; ++j) {
        const IlChunk           *chunk = &gChunks[m1Idx[bi + j]];
        const unsigned long long t0    = IL_T0();
        il_gather_stage(&shape, chunk);
        IL_ADD(2, t0);
        const unsigned long long gt = IL_T0();
        IL_BUMP(8, 1);
        hmx_matmulq4block_gemv_i8_invalidate_act_cache();
        int ret = htp_ops_matmul_q4a16_gemv_i8((uint8_t *) gGroupY, (uint8_t *) gGroupX, (uint8_t *) chunk->bank,
                                               (uint8_t *) chunk->bankBias, kPad, nPad, groups, asymmetric);
        hmx_matmulq4block_gemv_i8_invalidate_act_cache();
        IL_ADD(3, gt);
        if (ret != 0) {
          return 100 + ret;
        }
        const unsigned long long et = IL_T0();
        il_epilogue_finish(&shape, chunk);
        IL_ADD(5, et);
      }
      bi += cnt;
    }
  }
  IL_ADD(0, il_total_start);
  return 0;
}

// ---- Fused MoE gate_up (SwiGLU) + down_proj (route-weighted) for prefill ----
//
// Writes gate_up's SwiGLU output directly into L2-resident gGroupY in HMX activation tile layout
// [mp, kp_down, 32, 32], then runs down_proj with pre_tiled_act = 1 (single 1D L2 -> VTCM DMA
// overlapped with panel 0 weight DMA/dequant). Eliminates the entire scattered intermediate DDR
// tensor (127+ MiB/fwd on Pocket-3B), duplicate routing/histogram, and all down_proj act shuffle.

typedef struct {
  __fp16 *dstTiles;
  int     kpDown;
} IlMoeFusedSwigluHmxCtx;

static void il_moe_store_ox_swiglu_hmx(void *ctx, void *vtcm_out_ptr, const uint8_t *bias, int m, int ox, int oy_start,
                                       int oy_begin, int oy_end) {
  const IlMoeFusedSwigluHmxCtx *fc          = (const IlMoeFusedSwigluHmxCtx *) ctx;
  const __fp16                 *vtcm_output = (const __fp16 *) vtcm_out_ptr;
  const int                     baseRow     = ox * 32;
  int                           valid_xi    = m - baseRow;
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
  __fp16          *oxBase = fc->dstTiles + (size_t) ox * (size_t) fc->kpDown * 1024;
  const HVX_Vector vZero  = Q6_V_vzero();
  for (int oy = oy_begin; oy < oy_end; oy += 4) {
    const int         off   = oy - oy_start;
    const int         k0    = oy >> 1;
    __fp16           *tile0 = oxBase + (size_t) k0 * 1024;
    __fp16           *tile1 = tile0 + 1024;
    const HVX_Vector *src0  = (const HVX_Vector *) (vtcm_output + (size_t) off * 1024);
    const HVX_Vector *src1  = (const HVX_Vector *) (vtcm_output + (size_t) (off + 1) * 1024);
    const HVX_Vector *src2  = (const HVX_Vector *) (vtcm_output + (size_t) (off + 2) * 1024);
    const HVX_Vector *src3  = (const HVX_Vector *) (vtcm_output + (size_t) (off + 3) * 1024);
    HVX_Vector        vBg   = vZero;
    HVX_Vector        vBu   = vZero;
    const int         hasB  = (bias != nullptr);
    if (hasB) {
      const HVX_Vector     vb0 = vmemu((const HVX_Vector *) ((const __fp16 *) bias + oy * 32));
      const HVX_Vector     vb1 = vmemu((const HVX_Vector *) ((const __fp16 *) bias + (oy + 2) * 32));
      const HVX_VectorPair bd  = Q6_W_vdeal_VVR(vb1, vb0, -2);
      vBg                      = Q6_V_lo_W(bd);
      vBu                      = Q6_V_hi_W(bd);
    }
    int xi = 0;
    for (; xi + 2 <= valid_xi; xi += 2) {
      const int            t_idx = xi >> 1;
      const HVX_VectorPair w01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -4);
      const HVX_VectorPair w23   = Q6_W_vdeal_VVR(src3[t_idx], src2[t_idx], -4);
      const HVX_VectorPair gg    = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
      const HVX_VectorPair uu    = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
      HVX_Vector           g0    = Q6_V_lo_W(gg);
      HVX_Vector           g1    = Q6_V_hi_W(gg);
      HVX_Vector           u0    = Q6_V_lo_W(uu);
      HVX_Vector           u1    = Q6_V_hi_W(uu);
      if (hasB) {
        g0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(g0, vBg));
        g1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(g1, vBg));
        u0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(u0, vBu));
        u1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(u1, vBu));
      }
      const HVX_Vector     s0 = htp_ops_silu_pwl_fp16_vec_preloaded(g0, lut_idx, lut_slope, lut_bias);
      const HVX_Vector     s1 = htp_ops_silu_pwl_fp16_vec_preloaded(g1, lut_idx, lut_slope, lut_bias);
      const HVX_Vector     v0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u0, s0));
      const HVX_Vector     v1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u1, s1));
      const HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, 64);
      vmem((HVX_Vector *) ((uint8_t *) tile0 + (size_t) xi * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
      vmem((HVX_Vector *) ((uint8_t *) tile1 + (size_t) xi * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
    }
    if (xi < valid_xi) {
      const int            t_idx = xi >> 1;
      const HVX_VectorPair w01   = Q6_W_vdeal_VVR(src1[t_idx], src0[t_idx], -4);
      const HVX_VectorPair w23   = Q6_W_vdeal_VVR(src3[t_idx], src2[t_idx], -4);
      const HVX_VectorPair gg    = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
      const HVX_VectorPair uu    = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
      HVX_Vector           g0    = Q6_V_lo_W(gg);
      HVX_Vector           u0    = Q6_V_lo_W(uu);
      if (hasB) {
        g0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(g0, vBg));
        u0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(u0, vBu));
      }
      const HVX_Vector     s0 = htp_ops_silu_pwl_fp16_vec_preloaded(g0, lut_idx, lut_slope, lut_bias);
      const HVX_Vector     v0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u0, s0));
      const HVX_VectorPair vp = Q6_W_vdeal_VVR(vZero, v0, 64);
      vmem((HVX_Vector *) ((uint8_t *) tile0 + (size_t) xi * 64)) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
      vmem((HVX_Vector *) ((uint8_t *) tile1 + (size_t) xi * 64)) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
      xi += 2;
    }
    for (; xi < 32; xi += 2) {
      vmem((HVX_Vector *) ((uint8_t *) tile0 + (size_t) xi * 64)) = vZero;
      vmem((HVX_Vector *) ((uint8_t *) tile1 + (size_t) xi * 64)) = vZero;
    }
  }
}

// Returns -99 before touching `out` if the dynamic routing hits a corner case (e.g. duplicate
// token within one expert) so the caller can fall back cleanly to running gate_up + down_proj.
AEEResult htp_ops_indexed_linear_moe_fused_fp16(uint8_t *out, uint8_t *x, uint8_t *ids, uint8_t *w0, uint8_t *b0,
                                                uint8_t *w1, uint8_t *b1, uint8_t *probs, int32_t rows, int32_t inC,
                                                int32_t midC, int32_t outC, int32_t experts, int32_t topk,
                                                int32_t groups0, int32_t weightStride0, int32_t asym0, int32_t groups1,
                                                int32_t weightStride1, int32_t asym1, float routeEps, float routeScale,
                                                int32_t srcPacked0) {
  if (out == nullptr || x == nullptr || ids == nullptr || w0 == nullptr || w1 == nullptr || probs == nullptr) {
    return -99;
  }
  const int outC0 = midC * 2;
  if (rows <= 0 || topk <= 0 || (rows % topk) != 0 || experts <= 0 || experts > IL_MAX_EXPERTS || rows > IL_MAX_ROWS) {
    return -99;
  }
  const int tokens = rows / topk;
  if (tokens <= 1 || inC <= 0 || midC <= 0 || outC <= 0 || inC > IL_MAX_CHANNELS || outC0 > IL_MAX_CHANNELS ||
      outC > IL_MAX_CHANNELS || (inC % 64) != 0 || (midC % 64) != 0 || (outC % 64) != 0 || (outC0 % 128) != 0 ||
      groups0 <= 1 || groups1 <= 1) {
    return -99;
  }
  const int icP0 = inC >> 5;
  const int ocP0 = outC0 >> 5;
  const int icP1 = midC >> 5;
  const int ocP1 = outC >> 5;
  if ((icP0 % groups0) != 0 || (icP1 % groups1) != 0) {
    return -99;
  }
  const uint64_t expectedBankBytes0 = (uint64_t) ocP0 * ((uint64_t) 512u * (uint64_t) icP0 + (uint64_t) groups0 * 128u);
  const uint64_t expectedBankBytes1 = (uint64_t) ocP1 * ((uint64_t) 512u * (uint64_t) icP1 + (uint64_t) groups1 * 128u);
  if (weightStride0 <= 0 || weightStride1 <= 0 || (uint64_t) weightStride0 < expectedBankBytes0 ||
      (uint64_t) weightStride1 < expectedBankBytes1 ||
      (uint64_t) experts * (uint64_t) weightStride0 > (uint64_t) SIZE_MAX ||
      (uint64_t) experts * (uint64_t) weightStride1 > (uint64_t) SIZE_MAX) {
    return -99;
  }
  const size_t vtcmTotal = (size_t) vtcm_manager_get_vtcm_size();
  const size_t safeVtcm  = vtcmTotal > (128u << 10) ? vtcmTotal - (128u << 10) : 0;
  // Max row tiles that fit BOTH L2 scratch gGroupY (IL_PACK_HALVES) and down_proj single-window VTCM.
  const int    maxMpBuf  = (int) (IL_PACK_HALVES / ((size_t) icP1 * 1024u));
  const size_t perMp1    = (size_t) 64 * (size_t) midC;
  const size_t perNp1    = (size_t) 80 * (size_t) midC + 2048u;
  const int    maxMpVtcm = (safeVtcm > 2 * perNp1) ? (int) ((safeVtcm - 2 * perNp1) / perMp1) : 0;
  int          maxMp     = maxMpBuf < maxMpVtcm ? maxMpBuf : maxMpVtcm;
  if (maxMp > (IL_MAX_GROUP >> 5)) {
    maxMp = IL_MAX_GROUP >> 5;
  }
  if (maxMp < 1) {
    return -99;
  }
  if (!il_ensure_route_scratch() || !il_ensure_group_y()) {
    return AEE_ENOMEMORY;
  }
  const int maxGroup = maxMp * 32;

  const unsigned long long il_total_start = IL_T0();
  const unsigned long long il_route_start = IL_T0();
  const int32_t           *route          = (const int32_t *) ids;
  const __fp16            *src            = (const __fp16 *) x;
  __fp16                  *dst            = (__fp16 *) out;
  const int                biasStride0    = ocP0 * 32 * (int) sizeof(int16_t) + 64;
  const int                biasStride1    = ocP1 * 32 * (int) sizeof(int16_t) + 64;

  // Single combined routing histogram + duplicate check + sorted row indices.
  for (int e = 0; e < experts; ++e) {
    gCounts[e]    = 0;
    gLastTok[e]   = -1;
    gExpertDup[e] = 0;
  }
  for (int r = 0; r < rows; ++r) {
    const int e = route[r];
    if ((unsigned) e < (unsigned) experts) {
      ++gCounts[e];
    }
  }
  int total = 0;
  for (int e = 0; e < experts; ++e) {
    gOffsets[e]  = total;
    gWritePos[e] = total;
    total += gCounts[e];
  }
  int anyDup = 0;
  for (int t = 0, r = 0; t < tokens; ++t) {
    for (int k = 0; k < topk; ++k, ++r) {
      const int e = route[r];
      if ((unsigned) e < (unsigned) experts) {
        if (gLastTok[e] == t) {
          gExpertDup[e] = 1;
          anyDup        = 1;
        }
        gLastTok[e]     = t;
        const int pos   = gWritePos[e]++;
        gSorted[pos]    = r;
        gSortedTok[pos] = t;
      }
    }
  }
  if (anyDup) {
    return -99;
  }

  typedef struct {
    const uint8_t *bank0;
    const uint8_t *bias0;
    const uint8_t *bank1;
    const uint8_t *bias1;
    const int32_t *sorted;
    int            m;
  } IlFusedChunk;

  static IlFusedChunk gFusedChunks[IL_MAX_CHUNKS];

  int chunks = 0;
  for (int e = 0; e < experts; ++e) {
    const int n = gCounts[e];
    if (n <= 0) {
      continue;
    }
    const uint8_t *bk0 = w0 + (size_t) e * weightStride0;
    const uint8_t *bs0 = b0 != nullptr ? (b0 + (size_t) e * biasStride0) : nullptr;
    const uint8_t *bk1 = w1 + (size_t) e * weightStride1;
    const uint8_t *bs1 = b1 != nullptr ? (b1 + (size_t) e * biasStride1) : nullptr;
    for (int c = 0; c < n; c += maxGroup) {
      if (chunks >= IL_MAX_CHUNKS) {
        return -99;
      }
      gFusedChunks[chunks].bank0  = bk0;
      gFusedChunks[chunks].bias0  = bs0;
      gFusedChunks[chunks].bank1  = bk1;
      gFusedChunks[chunks].bias1  = bs1;
      gFusedChunks[chunks].sorted = gSorted + gOffsets[e] + c;
      gFusedChunks[chunks].m      = (n - c) < maxGroup ? (n - c) : maxGroup;
      ++chunks;
    }
  }

  const int    outPacks  = outC >> 6;
  const int    nwPool    = il_pool_width();
  const int    nwVrmpy   = nwPool < 1 ? 1 : (nwPool > 16 ? 16 : nwPool);
  const size_t qaStr0    = ((size_t) inC + 127) & ~(size_t) 127;
  const size_t qscr0     = asym0 ? (((size_t) (32 + groups0) * 4 + 127) & ~(size_t) 127) : 0;
  const size_t rowBytes0 = qaStr0 + (size_t) (inC / 4) * 128 + (asym0 ? (size_t) groups0 * 128 : 0);
  const size_t wExp0     = (size_t) ocP0 * ((size_t) 512 * icP0 + (size_t) groups0 * 128);
  const size_t fixed0 =
    (srcPacked0 ? (size_t) nwVrmpy * (size_t) inC * sizeof(__fp16) : 0) + (size_t) nwVrmpy * qscr0 + 8192;
  const size_t qaStr1      = ((size_t) midC + 127) & ~(size_t) 127;
  const size_t qscr1       = asym1 ? (((size_t) (32 + groups1) * 4 + 127) & ~(size_t) 127) : 0;
  const size_t rowBytes1   = qaStr1 + (size_t) (midC / 4) * 128 + (asym1 ? (size_t) groups1 * 128 : 0);
  const size_t wExp1       = (size_t) ocP1 * ((size_t) 512 * icP1 + (size_t) groups1 * 128);
  const size_t fixed1      = (size_t) nwVrmpy * qscr1 + 8192;
  // Batched Dual-DMA multi-row VRMPY INT8 skips INT4->FP16 weight dequantization and HMX tile
  // expansion (~13-15 us/expert vs ~23 us/expert for mp=1 persistent HMX), so route experts with
  // m <= 12 through batched VRMPY and m >= 13 through persistent in-VTCM HMX.
  const size_t wPairChk    = ((size_t) ocP0 * icP0 + (size_t) ocP1 * icP1) * 2560u + 16384u;
  const size_t perMpChk    = (size_t) (2 * icP0 + icP1 + ocP0 + ocP1) * 2048u;
  const int    ilVrmpyMaxM = (safeVtcm > wPairChk + perMpChk) ? 12 : 20;
  auto         canVrmpyM   = [&](int m) -> int {
    return m >= 1 && m <= ilVrmpyMaxM && m <= GEMV_I8_MOE_MAX_BATCH_ROWS &&
           (size_t) m * (size_t) midC <= IL_PACK_HALVES && fixed0 + wExp0 + (size_t) m * rowBytes0 <= safeVtcm &&
           fixed1 + wExp1 + (size_t) m * rowBytes1 <= safeVtcm;
  };
  const int skipZeroDst = (chunks > 0 && gFusedChunks[0].m == tokens && !canVrmpyM(gFusedChunks[0].m));
  int16_t   smallIdx[IL_MAX_CHUNKS];
  int       smallCount  = 0;
  int       hasHmxChunk = 0;
  for (int c = 0; c < chunks; ++c) {
    if (canVrmpyM(gFusedChunks[c].m)) {
      smallIdx[smallCount++] = (int16_t) c;
    } else {
      hasHmxChunk = 1;
    }
  }

  // Size persistent in-VTCM MoE HMX budget before il_route_worker so we can skip DDR zeroing of
  // dst when the persistent pipeline owns a 100% VTCM dst buffer (zeroed free behind x->vtcm_x DMA).
  const size_t persistSafeVtcm = vtcmTotal > (32u << 10) ? (vtcmTotal - (32u << 10)) : 0;
  const size_t wPairBaseBytes  = ((size_t) ocP0 * icP0 + (size_t) ocP1 * icP1) * 2560u +
                                 ((((size_t) (ocP0 > ocP1 ? ocP0 : ocP1) * 256u) + 2047u) & ~(size_t) 2047u) + 4096u;
  const size_t wScaleCacheB    = ((((size_t) ocP0 * (size_t) groups0 * 128u) + 2047u) & ~(size_t) 2047u) +
                                 ((((size_t) ocP1 * (size_t) groups1 * 128u) + 2047u) & ~(size_t) 2047u);
  const size_t perMpBytes      = (size_t) (2 * icP0 + icP1 + ocP0 + ocP1) * 2048u;
  const size_t xCacheB         = srcPacked0 ? ((size_t) (icP0 >> 1) * (size_t) tokens * 128u) : 0u;
  const size_t dstCacheB       = (size_t) outPacks * (size_t) tokens * 128u;
  int          pMaxMp          = 0;
  if (hasHmxChunk && nwPool >= 2) {
    if (persistSafeVtcm > wPairBaseBytes + wScaleCacheB + xCacheB + dstCacheB + perMpBytes) {
      pMaxMp = (int) ((persistSafeVtcm - wPairBaseBytes - wScaleCacheB - xCacheB - dstCacheB) / perMpBytes);
    } else if (persistSafeVtcm > wPairBaseBytes + wScaleCacheB + xCacheB + perMpBytes) {
      pMaxMp = (int) ((persistSafeVtcm - wPairBaseBytes - wScaleCacheB - xCacheB) / perMpBytes);
    } else if (persistSafeVtcm > wPairBaseBytes + perMpBytes) {
      pMaxMp = (int) ((persistSafeVtcm - wPairBaseBytes) / perMpBytes);
    }
    if (pMaxMp > 16) {
      pMaxMp = 16;
    }
  }
  int persistWillUseVtcmDst = 0;
  if (hasHmxChunk && pMaxMp >= 1 && !skipZeroDst && dstCacheB > 0 && dstCacheB <= (12u << 20)) {
    int       pCnt = 0, pActualMaxMp = 0, pOk = 1;
    const int pMaxRows = pMaxMp * 32;
    for (int c = 0; c < chunks && pOk; ++c) {
      if (canVrmpyM(gFusedChunks[c].m)) {
        continue;
      }
      for (int off = 0; off < gFusedChunks[c].m; off += pMaxRows) {
        if (++pCnt > IL_MAX_CHUNKS) {
          pOk = 0;
          break;
        }
        const int subM = (gFusedChunks[c].m - off) < pMaxRows ? (gFusedChunks[c].m - off) : pMaxRows;
        const int smp  = (subM + 31) >> 5;
        if (smp > pActualMaxMp) {
          pActualMaxMp = smp;
        }
      }
    }
    if (pOk && pCnt > 0) {
      size_t need = wPairBaseBytes + (size_t) pActualMaxMp * perMpBytes;
      if (need + wScaleCacheB <= persistSafeVtcm) {
        need += wScaleCacheB;
      }
      if (srcPacked0 && xCacheB > 0 && xCacheB <= (12u << 20) && need + xCacheB <= persistSafeVtcm) {
        need += xCacheB;
      }
      if (need + dstCacheB <= persistSafeVtcm) {
        persistWillUseVtcmDst = 1;
      }
    }
  }

  auto runRouteZero = [&](int doSkipZero) {
    IlRouteTask rt   = {};
    rt.dst           = dst;
    rt.pw            = (const __fp16 *) probs;
    rt.route         = route;
    rt.tokens        = tokens;
    rt.topk          = topk;
    rt.experts       = experts;
    rt.outPacks      = outPacks;
    rt.skipZeroDst   = doSkipZero;
    rt.routeEps      = routeEps;
    rt.routeScale    = routeScale;
    const int nw     = il_pool_width();
    const int slices = (nw < 2 || tokens < IL_PAR_MIN_ROWS) ? 1 : (nw < tokens ? nw : tokens);
    if (slices == 1) {
      rt.sync = nullptr;
      rt.t0   = 0;
      rt.t1   = tokens;
      il_route_worker(&rt, 0);
    } else {
      IlRouteTask        tasks[IL_MAX_WORKERS];
      worker_pool_job_t  jobs[IL_MAX_WORKERS];
      worker_synctoken_t sync;
      worker_pool_synctoken_init(&sync, (unsigned) slices);
      for (int w = 0; w < slices; ++w) {
        tasks[w]      = rt;
        tasks[w].sync = &sync;
        tasks[w].t0   = tokens * w / slices;
        tasks[w].t1   = tokens * (w + 1) / slices;
        jobs[w].fptr  = il_route_worker;
        jobs[w].dptr  = &tasks[w];
      }
      if (worker_pool_enqueue_batch(NULL, jobs, (unsigned) slices) != 0) {
        for (int w = 0; w < slices; ++w) {
          il_route_worker(&tasks[w], 0);
        }
      }
      worker_pool_synctoken_wait(&sync);
    }
  };
  runRouteZero(skipZeroDst || persistWillUseVtcmDst);
  IL_ADD(1, il_route_start);
  IL_BUMP(6, chunks * 2);
  IL_BUMP(7, rows * 2);
  if (chunks == 0) {
    IL_ADD(0, il_total_start);
    return 0;
  }

  const IlShape downShape = { gGroupY,  dst,  nullptr, gGroupY, midC, icP1 >> 1, outC, outC,
                              outPacks, topk, 1,       0,       1,    tokens,    0,    rows };
  const int     pow2Shift = ((topk & (topk - 1)) == 0) ? __builtin_ctz(topk) : -1;

  auto sizeGemmTiles = [&](int reqMp, int kPad, int ocP, int alignNp, int &outMp, int &outNp) {
    const size_t perMp = (size_t) 64 * (size_t) kPad;
    const size_t perNp = (size_t) 80 * (size_t) kPad + 2048u;
    const int    minNp = alignNp > 2 ? alignNp : 2;
    if (safeVtcm >= (size_t) reqMp * perMp + (size_t) minNp * perNp) {
      outMp   = reqMp;
      int cap = (int) ((safeVtcm - (size_t) reqMp * perMp) / perNp);
      outNp   = cap < ocP ? cap : ocP;
    } else {
      const size_t availAct = safeVtcm > (size_t) minNp * perNp ? safeVtcm - (size_t) minNp * perNp : 0;
      int          capMp    = (perMp > 0) ? (int) (availAct / (2 * perMp)) : 1;
      if (capMp < 1) {
        capMp = 1;
      }
      outMp                = capMp < reqMp ? capMp : reqMp;
      const size_t usedAct = (size_t) 2 * (size_t) outMp * perMp;
      int          capNp   = safeVtcm > usedAct ? (int) ((safeVtcm - usedAct) / perNp) : minNp;
      outNp                = capNp < ocP ? capNp : ocP;
    }
    outNp &= ~(alignNp - 1);
    if (outNp < alignNp) {
      outNp = ocP < alignNp ? ocP : alignNp;
    }
  };

  if (hasHmxChunk) {
    struct HmxExecHold {
      HmxExecHold() { hmx_manager_enable_execution(); }

      ~HmxExecHold() { hmx_manager_disable_execution(); }
    } hmxHold;

    // Try the cross-expert persistent in-VTCM HMX pipeline first: holds HMX once across all
    // chunks, keeps SwiGLU tiles in VTCM, caches pack-64 x and dst in VTCM, and overlaps gate_up /
    // down_proj / next-expert weight+scale DMA+dequant + route scatter-add.
    static HtpQ4MoePersistentChunk gPersistChunks[IL_MAX_CHUNKS];
    int                            pChunks    = 0;
    int                            persistRet = -99;
    if (pMaxMp >= 1) {
      const int pMaxRows = pMaxMp * 32;
      int       buildOk  = 1;
      for (int c = 0; c < chunks && buildOk; ++c) {
        const IlFusedChunk *ck = &gFusedChunks[c];
        if (canVrmpyM(ck->m)) {
          continue;
        }
        for (int off = 0; off < ck->m; off += pMaxRows) {
          if (pChunks >= IL_MAX_CHUNKS) {
            buildOk = 0;
            break;
          }
          const int                subM = (ck->m - off) < pMaxRows ? (ck->m - off) : pMaxRows;
          HtpQ4MoePersistentChunk *pc   = &gPersistChunks[pChunks++];
          pc->bank0                     = ck->bank0;
          pc->bias0                     = ck->bias0;
          pc->bank1                     = ck->bank1;
          pc->bias1                     = ck->bias1;
          pc->sorted                    = ck->sorted + off;
          pc->m                         = subM;
          pc->row_map_off               = (int) (pc->sorted - gSorted);
          pc->overwrite_dst             = (c == 0 && skipZeroDst) ? 1 : 0;
          IL_BUMP(9, (((subM + 31) >> 5) * 32 - subM) * 2);
        }
      }
      if (buildOk && pChunks > 0) {
        HtpQ4MoePersistentDesc pdesc = {};
        pdesc.chunks                 = gPersistChunks;
        pdesc.nchunks                = pChunks;
        pdesc.src                    = (const uint8_t *) src;
        pdesc.in_row_map             = gSortedTok;
        pdesc.src_packed             = (int) srcPacked0;
        pdesc.tokens                 = tokens;
        pdesc.inC                    = inC;
        pdesc.midC                   = midC;
        pdesc.outC                   = outC;
        pdesc.groups0                = groups0;
        pdesc.asym0                  = asym0;
        pdesc.groups1                = groups1;
        pdesc.asym1                  = asym1;
        pdesc.swiglu_store_ox        = il_moe_store_ox_swiglu_hmx;
        pdesc.route_store_ox         = il_moe_store_ox_route;
        pdesc.down_shape             = &downShape;
        pdesc.dst                    = (uint8_t *) dst;
        pdesc.dst_is_uninitialized   = persistWillUseVtcmDst;
        const unsigned long long gt  = IL_T0();
        persistRet                   = hmx_matmulq4fp16_moe_fused_persistent(&pdesc);
        IL_ADD(3, gt);
        if (persistRet != 0 && persistRet != -99) {
          return 100 + persistRet;
        }
      }
    }
    if (persistRet == -99 && persistWillUseVtcmDst && !skipZeroDst) {
      // Safety net if persistent path unexpectedly declined: zero dst before falling back.
      runRouteZero(0);
    }

    for (int c = 0; persistRet == -99 && c < chunks; ++c) {
      const IlFusedChunk *ck = &gFusedChunks[c];
      const int           m  = ck->m;
      if (canVrmpyM(m)) {
        continue;
      }
      const int mp           = (m + 31) >> 5;
      int       isContiguous = srcPacked0 ? 1 : 0;
      int       baseRow0     = 0;
      if (pow2Shift >= 0) {
        baseRow0 = ck->sorted[0] >> pow2Shift;
        for (int j = 0; j < m; ++j) {
          const int row = ck->sorted[j] >> pow2Shift;
          gInRowMap[j]  = row;
          if (row != baseRow0 + j) {
            isContiguous = 0;
          }
        }
      } else {
        baseRow0 = ck->sorted[0] / topk;
        for (int j = 0; j < m; ++j) {
          const int row = ck->sorted[j] / topk;
          gInRowMap[j]  = row;
          if (row != baseRow0 + j) {
            isContiguous = 0;
          }
        }
      }
      if (baseRow0 < 0 || baseRow0 + m > tokens) {
        isContiguous = 0;
      }

      // Stage 1: gate_up + SwiGLU directly into HMX-tiled L2 scratch gGroupY.
      const uint8_t *srcArg  = isContiguous ? (const uint8_t *) (src + (size_t) baseRow0 * 64) : (const uint8_t *) src;
      const uint8_t *bScale0 = ck->bank0 + (size_t) icP0 * ocP0 * 512;
      IlMoeFusedSwigluHmxCtx swigluCtx = { gGroupY, icP1 };
      HtpQ4MoeOps            ops0      = {};
      ops0.store_ox                    = il_moe_store_ox_swiglu_hmx;
      ops0.store_ctx                   = &swigluCtx;
      ops0.align_oy_4                  = 1;
      ops0.in_row_map                  = isContiguous ? nullptr : gInRowMap;
      ops0.in_row_major                = srcPacked0 ? 0 : 1;
      ops0.in_c_stride                 = inC;
      int tileMp0 = mp, tileNp0 = ocP0;
      sizeGemmTiles(mp, inC, ocP0, 4, tileMp0, tileNp0);
      IL_BUMP(9, (mp * 32 - m) * 2);
      const unsigned long long gt = IL_T0();
      int ret = hmx_matmulq4fp16_moe((uint8_t *) gGroupY, srcArg, ck->bank0, bScale0, ck->bias0, m, inC, outC0, tileMp0,
                                     tileNp0, icP0, groups0, asym0, 1, tokens, &ops0);
      if (ret != 0) {
        return 100 + ret;
      }

      // Stage 2: down_proj reads pre-tiled gGroupY straight from L2 -> VTCM via 1D DMA,
      // overlapped with panel 0 weight DMA/dequant, and scatter-adds weighted result to dst.
      const uint8_t *bScale1  = ck->bank1 + (size_t) icP1 * ocP1 * 512;
      IlMoeStoreCtx  routeCtx = { &downShape, ck->sorted, (c == 0 && skipZeroDst) ? 1 : 0, nullptr, 0 };
      HtpQ4MoeOps    ops1     = {};
      ops1.store_ox           = il_moe_store_ox_route;
      ops1.store_ctx          = &routeCtx;
      ops1.pre_tiled_act      = 1;
      int tileMp1 = mp, tileNp1 = ocP1;
      sizeGemmTiles(mp, midC, ocP1, 2, tileMp1, tileNp1);
      ret = hmx_matmulq4fp16_moe((uint8_t *) dst, (const uint8_t *) gGroupY, ck->bank1, bScale1, ck->bias1, m, midC,
                                 outC, tileMp1, tileNp1, icP1, groups1, asym1, 1, m, &ops1);
      IL_ADD(3, gt);
      if (ret != 0) {
        return 200 + ret;
      }
    }
  }

  // Batched Dual-DMA multi-row VRMPY INT8 for all small-m experts (1 <= m <= ilVrmpyMaxM):
  // gate_up -> contiguous L2-resident gGroupY -> down_proj -> dst.
  if (smallCount > 0) {
    for (int bi = 0; bi < smallCount;) {
      int cnt       = 0;
      int totalRows = 0;
      while (bi + cnt < smallCount && cnt < GEMV_I8_MOE_MAX_EXPERTS) {
        const int m = gFusedChunks[smallIdx[bi + cnt]].m;
        if (totalRows + m > GEMV_I8_MOE_MAX_BATCH_ROWS || (size_t) (totalRows + m) * (size_t) midC > IL_PACK_HALVES ||
            fixed0 + (size_t) (cnt + 1) * wExp0 + (size_t) (totalRows + m) * rowBytes0 > safeVtcm ||
            fixed1 + (size_t) (cnt + 1) * wExp1 + (size_t) (totalRows + m) * rowBytes1 > safeVtcm) {
          break;
        }
        totalRows += m;
        ++cnt;
      }
      const uint8_t  *banks0[GEMV_I8_MOE_MAX_EXPERTS];
      const uint8_t  *biases0[GEMV_I8_MOE_MAX_EXPERTS];
      const uint8_t  *banks1[GEMV_I8_MOE_MAX_EXPERTS];
      const uint8_t  *biases1[GEMV_I8_MOE_MAX_EXPERTS];
      int32_t         rowOff[GEMV_I8_MOE_MAX_EXPERTS];
      int32_t         rowCnt[GEMV_I8_MOE_MAX_EXPERTS];
      static int32_t  srcRows[GEMV_I8_MOE_MAX_BATCH_ROWS];
      static int32_t  dstToks[GEMV_I8_MOE_MAX_BATCH_ROWS];
      static uint16_t rweights[GEMV_I8_MOE_MAX_BATCH_ROWS];
      int             rr = 0;
      for (int j = 0; j < cnt; ++j) {
        const IlFusedChunk *ck = &gFusedChunks[smallIdx[bi + j]];
        banks0[j]              = ck->bank0;
        biases0[j]             = ck->bias0;
        banks1[j]              = ck->bank1;
        biases1[j]             = ck->bias1;
        rowOff[j]              = rr;
        rowCnt[j]              = ck->m;
        for (int k = 0; k < ck->m; ++k, ++rr) {
          const int r  = ck->sorted[k];
          const int t0 = gRowU[r];
          srcRows[rr]  = t0;
          dstToks[rr]  = t0;
          rweights[rr] = gRouteW[r];
        }
      }
      const unsigned long long gt  = IL_T0();
      int                      ret = hmx_matmulq4block_gemv_i8_moe_swiglu_m_batch(
        (uint8_t *) gGroupY, banks0, b0 != nullptr ? biases0 : nullptr, rowOff, rowCnt, (const uint8_t *) src, srcRows,
        (int) srcPacked0, srcPacked0 ? tokens : inC, cnt, totalRows, inC, outC0, groups0, asym0);
      if (ret != 0) {
        return 300 + ret;
      }
      ret = hmx_matmulq4block_gemv_i8_moe_route_m_batch((uint8_t *) dst, tokens, dstToks, (const uint8_t *) gGroupY,
                                                        banks1, b1 != nullptr ? biases1 : nullptr, rowOff, rowCnt,
                                                        rweights, cnt, totalRows, midC, outC, groups1, asym1);
      IL_ADD(3, gt);
      if (ret != 0) {
        return 400 + ret;
      }
      IL_BUMP(8, cnt * 2);
      bi += cnt;
    }
  }
  IL_ADD(0, il_total_start);
  return 0;
}

}  // extern "C"
