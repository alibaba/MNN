#pragma once

#include <HAP_mem.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "dsp/dma_utils.h"
#include "dsp/hmx_mgr.h"
#include "dsp/hmx_queue.h"
#include "dsp/hmx_utils.h"
#include "dsp/hvx_convert.h"
#include "dsp/hvx_math.h"
#include "dsp/mmap_mgr.h"
#include "dsp/ops.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "hexagon_protos.h"
#include "hexagon_types.h"
#include "htp_attn_params.h"
#include "htp_ops.h"
#include "qurt_memory.h"
#include "remote.h"
#include "transpose_hvx.h"

#define MNN_ATTENTION_HMX_COMBINE_DECODE 1
// One prefill path on every HVX arch. This used to be gated to arch >= 81 while the host reserved the
// grouped-causal workspace regardless of arch (groupedCausalWorkspaceRows in
// execution/HexagonAttention.cpp), so v79 paid for the workspace and still ran the per-M-tile path.
// The path trades K/V DMA traffic (O(qo_len^2 / group_q_rows)) for extra causal-triangle compute, so
// its value grows with sequence length. On v81 it wins everywhere. On v79 -- which was never
// K/V-DMA-bound, its pre-optimization FLASH_ATTN being 219 ms against v81's 247 ms -- it is a wash
// that only turns positive on long prompts: FLASH_ATTN at seq 1024 +2.4% (209.9 -> 214.9 ms, slower)
// but pp2048 +1.3..2.2%, with pp512/pp1024 inside that device's noise band and decode unchanged.
// Unified to keep one path; define to 0 to fall back arch-wide.
#ifndef MNN_ATTENTION_GROUP_CAUSAL_PREFILL
#  define MNN_ATTENTION_GROUP_CAUSAL_PREFILL 1
#endif
// Q rows per grouped-causal prefill block: see htp_attn_causal_group_q_rows() in htp_attn_params.h, which
// the host shares for workspace sizing. MNN_ATTENTION_CAUSAL_GROUP_Q_ROWS is the upper bound the host
// sizes for; the DSP picks a value <= it based on the actual shape's VTCM footprint.
#define MNN_ATTENTION_CAUSAL_GROUP_Q_ROWS HTP_ATTN_CAUSAL_GROUP_Q_ROWS_MAX

enum AttnHmxOutputLayoutType {
  ATTN_HMX_OUT_PACKED_FP16 = 0,
  ATTN_HMX_OUT_LINEAR_FP32_SCALED = 1,
  ATTN_HMX_OUT_LINEAR_FP16_SCALED = 2,
};

#define ATTN_HMX_MAX_PAIR_PACKS 64
#define ATTN_HMX_KV_BLOCK 256
#define ATTN_HMX_KV_BLOCK_TILES (ATTN_HMX_KV_BLOCK / 32)
#define ATTN_HMX_MAX_KP 256
// The V_BLOCK256 weight DMA emits one roi_height=1 descriptor per (k_tile block, oy):
// ceil(kp/8)*min(np,8), at most 128 for the non-paged kv bound. Shapes needing more are
// rejected at the attn_hmx_matmul entry guard.
#define ATTN_HMX_MAX_WEIGHT_DESCS 128
#define ATTN_HMX_PUSH_K_HVX_SCRATCH_BYTES (128 * 128)
// Largest KV extent the grouped-causal prefill path covers; above it the cache is walked page by page
// (sync_attention_use_online_pages). Must stay equal to HEXAGON_ATTN_FIXED_WORKSPACE_KV in
// execution/HexagonAttention.cpp, which sizes the DDR workspace for this many columns.
//
// 2048 came from the shape at which the score region stopped fitting VTCM, but that is not a hard
// bound: htp_attn_causal_group_q_rows() shrinks the Q group when the region would not fit, so 4096 fits
// with half the group (32 rows instead of 64 for Qwen3-0.6B). The point is to keep 2304..4096-token
// prompts on the grouped path: the per-head online fallback it replaces re-reads K/V once per Q head
// and measured 2.5x slower at pp2304 on v79.
//
// The softmax scratch in attention_sync_process.cc is sized by this, so a worker frame can now hold two
// 8 KB arrays; worker_pool.cc raises the worker stack to 64 KB for that.
#define ATTN_FIXED_WORKSPACE_KV           4096
// Above this KV extent grouping no longer requires the score region to fit VTCM: it falls back to the
// DDR workspace, which still beats walking the cache page by page. What has to fit there is the HMX
// kernel scratch (it grows with rows x seq_len and vtcm_seq_alloc does not bounds-check), so the group
// picker in attention_sync_setup.cc shrinks the group for it. This was the workspace limit before it
// was raised.
#define ATTN_GROUPED_SCORES_VTCM_KV       2048
// KV pages the all-page SV fusion keeps resident at once (attention_hmx.cc). The tile-layout P path
// only exists inside that fusion, so the score tile layout is limited to the same KV extent.
// Bound by the shared header: htp_attn_vtcm_kernel_bytes() reserves VTCM for that many fused pages.
#define ATTN_HMX_MAX_FUSED_PAGES          HTP_ATTN_HMX_MAX_FUSED_PAGES
#define ATTN_PREFILL_SEGMENT_Q 64

// Columns the host actually reserved for this command's workspace (FlashAttnParam::workspace_kv).
// The workspace is sized once in onBuildCmd and the command is then reused while the KV extent grows
// (a decode command is built around the first token and reused for the whole generation), so the
// non-online paths must not run past what was allocated.
static inline int sync_attention_fixed_kv(int workspace_kv) {
  if (workspace_kv <= 0) {
    // A host built before FlashAttnParam::workspace_kv allocated the old fixed 2048 columns; sizing for the
    // current limit here would let the DSP run past it.
    return ATTN_GROUPED_SCORES_VTCM_KV;
  }
  return workspace_kv < ATTN_FIXED_WORKSPACE_KV ? workspace_kv : ATTN_FIXED_WORKSPACE_KV;
}

enum AttnHmxWeightLayoutType {
  ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256 = 0,
  ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256 = 1,
};

static inline size_t attn_hmx_k_tile_index(int seq_tile, int kv_head, int k_tile, int n_kv_heads, int k_icP) {
  return ((((size_t)(seq_tile / ATTN_HMX_KV_BLOCK_TILES) * n_kv_heads + kv_head) * ATTN_HMX_KV_BLOCK_TILES +
           (seq_tile % ATTN_HMX_KV_BLOCK_TILES)) *
          k_icP +
          k_tile);
}

static inline size_t attn_hmx_v_tile_index(int dim_tile, int seq_tile, int kv_head, int n_kv_heads, int v_ocP) {
  return ((((size_t)(seq_tile / ATTN_HMX_KV_BLOCK_TILES) * n_kv_heads + kv_head) * v_ocP + dim_tile) *
          ATTN_HMX_KV_BLOCK_TILES +
          (seq_tile % ATTN_HMX_KV_BLOCK_TILES));
}

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int task_id;
  __fp16* pastK;
  __fp16* pastV;
  const __fp16* K;
  const __fp16* V;
  int past_kv_len;
  int insert_len;
  int n_kv_heads;
  int head_dim;
  int k_icP;
  int v_ocP;
  int seq_chunks;
  size_t kv_stride;
  int value_c4;
  int value_token_offset;
  int value_seq_len;
  int                kv_quant_k;
  int                kv_quant_v;
  size_t             k_scale_offset;
  size_t             v_scale_offset;
  HVX_Vector* k_hvx_scratch_base;
} PushKVTaskState;

typedef struct {
  volatile int done;
  AEEResult status;
  uint8_t** pastKPages;
  uint8_t** pastVPages;
  uint8_t* K;
  uint8_t* V;
  int32_t seq_current;
  int32_t seq_add;
  int32_t n_kv_heads;
  int32_t head_dim;
  int32_t page_count;
  int32_t page_size;
  int32_t value_c4;
  int32_t value_token_offset;
  int32_t value_seq_len;
  int32_t      kv_quant_mode;
} AsyncPushKVPagesState;

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int task_id;
  int total_heads;
  int gqa_factor;
  int qo_len;
  int qo_total_len;
  int q_offset;
  int n_kv_heads;
  int head_dim;
  int mask_stride;
  int seq_current;
  int N;
  int N_padded;
  int K_dim_padded;
  int k_icP;
  int v_ocP;
  size_t qo_stride;
  size_t worker_workspace_bytes;
  uint8_t* workspace_base;
  // Columns the host allocated for that workspace; see sync_attention_fixed_kv().
  int                    workspace_kv;
  // KV extent one HMX kernel invocation walks: page_size when paged, else N. Sizes the kernel scratch.
  int                    kv_chunk;
  // Base the HMX kernels bump-allocate their VTCM scratch from. Normally vtcm_manager_get_vtcm_base(),
  // but shifted up when the per-worker score buffers have been placed in VTCM below it.
  uint8_t               *kernel_vtcm_base;
  // Per-worker score buffer in VTCM, replacing the DDR one. NULL when it did not fit.
  // Written by the HMX score store and read by the HVX softmax -- neither goes through the DMA engine.
  // Sized for fp16 when scores_fp16 is set, since that path only uses the lower half of the fp32 buffer.
  uint8_t               *scores_vtcm;
  size_t                 scores_vtcm_stride;
  // Per-worker linear_S + temp_O in VTCM. Allocated only if it fits *after* the score buffers, so a long
  // sequence can still get the (larger) score win while these stay in DDR.
  uint8_t               *act_vtcm;
  size_t                 act_vtcm_stride;
  // Per-worker fp16 softmax staging buffer (2 * eff_cols fp16) in VTCM to eliminate L2 cache traffic.
  uint8_t               *softmax_stage_vtcm;
  size_t                 softmax_stage_vtcm_stride;
  // Per-worker fp32 super-block output accumulator (rows * head_dim * 4 B) in VTCM when >2048 tiled.
  uint8_t               *o_acc_vtcm;
  size_t                 o_acc_vtcm_stride;
  // Set when act_vtcm is live: the activation the QK/SV kernels consume (packed_Q / linear_S) is then
  // VTCM-resident and they must transform straight out of it, because the DMA engine moves DDR<->VTCM and
  // silently returns garbage for a VTCM source.
  int                    activation_in_vtcm;
  __fp16* O;
  const __fp16* Q;
  const float* mask;
  // `mask` is a valid buffer but known to be all zeros, so adding it is a no-op the softmax rows can skip.
  // Set by the mask-less vision entry, which still synthesizes the zero mask rather than passing NULL.
  int mask_zero;
  __fp16* pastK;
  __fp16* pastV;
  uint8_t** pastKPages;
  uint8_t** pastVPages;
  int page_count;
  int page_size;
  int online_block_pages;
  int online_block_size;
  AsyncPushKVPagesState* async_push;
  int async_push_seq_begin;
  float scale;
  int decode_grouped;
  int online_pages;
  int prefill_segment_q;
  int prefill_n_heads;
  int                    scores_fp16;  // ATTN_SCORES_FP16: store QK scores as fp16 (grouped-causal prefill path only)
  // ATTN_SCORES_TILE: keep the QK scores in the HMX 32x32 tile layout the accumulator store already
  // produces, so the HMX store lands directly in the score buffer and there is no separate score store.
  // Requires scores_vtcm (HMX stores go to VTCM) and scores_fp16.
  int                    scores_tile;
  // Set when scores_tile && activation_in_vtcm && head_dim % 64 == 0: workers pack Q directly into
  // HMX tiles in temp_O (skipping single-threaded hmx_queue activation transform) and SV writes HMX
  // output tiles directly into temp_O (skipping single-threaded hmx_queue output unpack).
  int                    qo_tiles_direct;
  // Grouped-causal prefill only: how many q blocks each kv_head is split into, so total_heads becomes
  // n_kv_heads * causal_q_blocks rather than just n_kv_heads. 1 = one task per kv_head (decode).
  // Without the split the task count IS n_kv_heads (8 for this model), which fills a single scheduling
  // wave only on a device with at least that many HVX threads. On 6 or 7 threads it takes two waves and
  // the tail leaves most threads idle -- measured on v81 forced to 6/7 workers, that alone erased the
  // grouped path's entire 30% advantage over the segmented path.
  int                    causal_q_blocks;
  // KV super-block tiling for >2048 grouped-causal prefill: keeps scores_tile + act_vtcm + all-page
  // fused SV resident in VTCM at full g=64 across any sequence length via online softmax over
  // causal_kv_tile_pages-page (1024-token) super-blocks. 0 when single-pass (seq <= 2048).
  int                    causal_kv_tile_pages;
  int                    causal_kv_tile_cols;
  int                    causal_group_q_rows;
  // Optional cap on concurrent VTCM worker slots (0 = full g_max_num_workers indexed by worker_index).
  // When > 0, sync_attention_run_tasks dispatches at most vtcm_slot_cap jobs and each worker claims
  // a unique slot in [0, vtcm_slot_cap) via vtcm_slot_id. Used on 8-worker targets (v81) when 6 slots
  // unlock single-pass g=128 (pp2048) or larger 6-page super-blocks (pp3072) in 8 MB VTCM.
  int                    vtcm_slot_cap;
  unsigned int           vtcm_slot_id;
  // Optional INT8 KV cache flags (from FlashAttnParam::kv_quant_mode). 0 = lossless FP16 KV.
  // Pages with index < kv_quant_start_page remain lossless FP16; pages >= kv_quant_start_page use INT8.
  int                    kv_quant_k;
  int                    kv_quant_v;
  int                    kv_quant_start_page;
  size_t                 k_scale_offset;
  size_t                 v_scale_offset;
} SyncAttentionTaskState;

// Store the QK attention scores as fp16 instead of fp32 in the grouped-causal PREFILL path. Halves the
// QK score store + the softmax read traffic (softmax math stays fp32 via register promotion). No extra
// precision loss vs today (HMX already consumes fp16). Only process_decode_group's qo_len>1 branch is
// wired; decode (qo_len==1) is unaffected. Default on; set 0 to fall back to fp32 scores.
#ifndef ATTN_SCORES_FP16
#  define ATTN_SCORES_FP16 1
#endif

// Keep the QK scores in the HMX 32x32 tile layout instead of re-laying them out to row-major.
//
// The HMX accumulator store already emits tiles (two rows interleaved per 128B vector), so pointing it
// straight at the score buffer removes the row-major score store entirely -- that pass was 112 of the
// queue thread's 268 ms at pp2048. The softmax then un-interleaves row pairs with one vdeal per 64
// columns, which is how llama.cpp's HTP flash-attention kernel reads its scores.
//
// Worth it even though the queue thread is not the busiest part of attention: with 8 workers funnelling
// QK and SV through one hmx_queue thread, what they wait on is that thread's occupancy. Halving it cut
// their combined wait from 2133 to 1411 ms and pp2048 from 3801 to 4337 tok/s (both with the phase
// timers on, so both carry that overhead).
//
// Only the grouped-causal prefill path is wired, and only when the score buffer is VTCM-resident (HMX
// stores cannot reach DDR). Set 0 to fall back to the row-major store.
#ifndef ATTN_SCORES_TILE
#  define ATTN_SCORES_TILE 1
#endif

size_t sync_attention_head_workspace_bytes(int qo_len, int seq_len);
size_t sync_attention_page_head_workspace_bytes(int qo_len, int seq_len, int head_dim);
size_t sync_attention_page_block_workspace_bytes(int qo_len, int block_len, int head_dim);
int sync_attention_can_group_decode(int qo_len, int n_heads, int n_kv_heads, int head_dim, int seq_len,
                                    int mask_stride);
int sync_attention_can_group_causal(int qo_len, int seq_current, int seq_add, int n_heads, int n_kv_heads, int head_dim,
                                    int seq_len, int mask_stride, int workspace_kv, int kv_chunk);
int sync_attention_causal_group_q_rows(int qo_len, int seq_len, int head_dim, int gqa_factor, int kv_chunk);
int sync_attention_task_rows(int qo_len, int seq_current, int seq_add, int n_heads, int n_kv_heads, int head_dim,
                             int seq_len, int mask_stride, int workspace_kv, int kv_chunk);
int sync_attention_total_tasks(int qo_len, int seq_current, int seq_add, int n_heads, int n_kv_heads, int head_dim,
                               int seq_len, int mask_stride, int workspace_kv, int kv_chunk);
int sync_attention_use_online_pages(int allow_online_pages, int head_dim, int page_size, int seq_len, int mask_stride,
                                    int workspace_kv);
// Moves the per-worker score workspace into VTCM when it fits, shifting the HMX kernels' bump base above
// it. Call after the task count is final; see the definition for why no reservation is needed.
void   sync_attention_try_vtcm_workspace(SyncAttentionTaskState *state, int task_rows);
// Fills in state->causal_q_blocks and state->total_heads for the grouped-causal prefill path. Must be
// called AFTER the page fields (page_count / page_size / online_pages) are set, because the q-block size
// depends on them; returns the worker count to run. Implemented in attention_sync_process.cc, where the
// q-block size helper lives.
int    sync_attention_finalize_causal_tasks(SyncAttentionTaskState *state);
int sync_attention_pick_task_count(int total_heads);
int push_kv_pick_task_count(int total_tasks);

void attn_hmx_matmul(uint8_t* c, const uint8_t* a, const uint8_t* b, int M, int K, int N, int max_K, int a_stride,
                     int outputLayoutType, float outputScale, int weightLayoutType, int kv_head, int n_kv_heads,
                     int output_stride, int output_row_offset, uint8_t* vtcm_base);
void attn_hmx_matmul_pages_qk(const SyncAttentionTaskState* state, float* scores, const __fp16* q_ptr, int rows,
                              int q_stride, int q_row_offset, int kv_head, int valid_end);
void attn_hmx_matmul_pages_sv(const SyncAttentionTaskState* state, __fp16* dst, __fp16* temp_O,
                              const __fp16* linear_S, int rows, int output_stride, int row_offset, int kv_head,
                              int valid_end);
void attn_hmx_matmul_page_qk_block(const SyncAttentionTaskState* state, float* scores, const __fp16* q_ptr,
                                   int rows, int q_stride, int kv_head, int page_begin, int page_end,
                                   int block_start, int block_valid);
void attn_hmx_matmul_page_sv_block(const SyncAttentionTaskState* state, __fp16* dst, __fp16* page_temp_O,
                                   const __fp16* linear_S, int rows, int kv_head, int page_begin,
                                   int page_end, int block_start, int block_valid);
void queued_attn_hmx_matmul(uint8_t* c, const uint8_t* a, const uint8_t* b, int M, int K, int N, int max_K,
                            int a_stride, int output_layout_type, float output_scale, int weight_layout_type,
                            int kv_head, int n_kv_heads, int output_stride, int output_row_offset,
                            uint8_t* vtcm_base);
void queued_attn_hmx_matmul_pages_qk(const SyncAttentionTaskState* state, float* scores, const __fp16* q_ptr,
                                     int rows, int q_stride, int q_row_offset, int kv_head, int valid_end);
void queued_attn_hmx_matmul_pages_sv(const SyncAttentionTaskState* state, __fp16* dst, __fp16* temp_O,
                                     const __fp16* linear_S, int rows, int output_stride, int row_offset,
                                     int kv_head, int valid_end);
void queued_attn_hmx_matmul_page_qk_block(const SyncAttentionTaskState* state, float* scores,
                                          const __fp16* q_ptr, int rows, int q_stride, int kv_head,
                                          int page_begin, int page_end, int block_start, int block_valid);
void queued_attn_hmx_matmul_page_sv_block(const SyncAttentionTaskState* state, __fp16* dst, __fp16* page_temp_O,
                                          const __fp16* linear_S, int rows, int kv_head, int page_begin,
                                          int page_end, int block_start, int block_valid);

AEEResult htp_ops_push_kv(uint8_t *pPastK, uint8_t *pPastV, uint8_t *pK, uint8_t *pV, int32_t seq_current,
                          int32_t seq_add, int32_t n_kv_heads, int32_t head_dim, int32_t max_kv_len, int32_t value_c4,
                          int32_t value_token_offset, int32_t value_seq_len, int32_t kv_quant_mode = 0);
AEEResult htp_ops_push_kv_pages(uint8_t **pPastKPages, uint8_t **pPastVPages, uint8_t *pK, uint8_t *pV,
                                int32_t seq_current, int32_t seq_add, int32_t n_kv_heads, int32_t head_dim,
                                int32_t page_count, int32_t page_size, int32_t value_c4, int32_t value_token_offset,
                                int32_t value_seq_len, int32_t kv_quant_mode = 0);
void push_kv_pages_async_worker(void* data, int worker_index);
int flash_attn_try_single_token_output(uint8_t* pOut, const uint8_t* pV, int32_t qo_len, int32_t seq_current,
                                       int32_t seq_add, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                                       int32_t value_c4);

int  sync_attention(__fp16 *restrict O, const __fp16 *restrict Q, const float *restrict mask, uint8_t *workspace,
                    __fp16 *pastK, __fp16 *pastV, int qo_len, int seq_current, int seq_add, int n_heads, int n_kv_heads,
                    int head_dim, float scale, int mask_stride, int workspace_kv, int kv_chunk, int mask_zero);
int  sync_attention_pages(__fp16 *restrict O, const __fp16 *restrict Q, const float *restrict mask, uint8_t *workspace,
                          uint8_t **pastKPages, uint8_t **pastVPages, int qo_len, int seq_current, int seq_add,
                          int n_heads, int n_kv_heads, int head_dim, float scale, int mask_stride, int page_count,
                          int page_size, AsyncPushKVPagesState *async_push, int allow_online_pages, int workspace_kv,
                          int kv_chunk, int kv_quant_mode = 0);
void sync_attention_run_tasks(SyncAttentionTaskState* state, int n_tasks);
int  sync_attention_try_hvx_decode(const SyncAttentionTaskState *state);
int  sync_attention_try_hvx_decode_direct(__fp16 *O, const __fp16 *Q, const __fp16 *pastK, const __fp16 *pastV,
                                          uint8_t **pastKPages, uint8_t **pastVPages, const __fp16 *newK,
                                          const __fp16 *newV, int qo_len, int seq_current, int seq_add, int n_heads,
                                          int n_kv_heads, int head_dim, float scale, int mask_stride, const void *mask,
                                          int mask_is_fp16, int page_count, int page_size, int kv_quant_mode = 0);

extern "C" AEEResult htp_ops_flash_attn(uint8_t *pOut, uint8_t *pQ, uint8_t *pK, uint8_t *pV, uint8_t *pMask,
                                        uint8_t *pWorkspace, uint8_t *pPastK, uint8_t *pPastV, int32_t qo_len,
                                        int32_t seq_current, int32_t seq_add, int32_t n_heads, int32_t n_kv_heads,
                                        int32_t head_dim, float scale, int32_t mask_stride, int32_t max_kv_len,
                                        int32_t value_c4, int32_t workspace_kv);
extern "C" AEEResult htp_ops_flash_attn_pages(uint8_t *pOut, uint8_t *pQ, uint8_t *pK, uint8_t *pV, uint8_t *pMask,
                                              uint8_t *pWorkspace, uint8_t **pPastKPages, uint8_t **pPastVPages,
                                              int32_t qo_len, int32_t seq_current, int32_t seq_add, int32_t n_heads,
                                              int32_t n_kv_heads, int32_t head_dim, float scale, int32_t mask_stride,
                                              int32_t max_kv_len, int32_t page_count, int32_t page_size,
                                              int32_t value_c4, int32_t workspace_kv, int32_t kv_quant_mode);
extern "C" AEEResult htp_ops_vision_flash_attention_fp16(uint8_t *pOut, const uint8_t *pQ, const uint8_t *pK,
                                                         const uint8_t *pV, const uint8_t *pMask, uint8_t *pWorkspace,
                                                         int batch, int tokens, int heads, int headDim, float scale,
                                                         int maskStride, int workspaceBytes);

static inline dma_desc_1d_t* attn_prepare_chained_dma_desc_2d(dma_desc_1d_t* current_descs, dma_desc_2d_t* desc,
                                                              const void* src, void* dst, uint32_t width,
                                                              uint32_t height, uint32_t src_stride,
                                                              uint32_t dst_stride);
static inline void attn_store_output_packed_fp16(uint8_t* c, __fp16* vtcm_output, int oy_start, int oy_end, int ox, int M,
                                                 int valid_xi, int output_stride, int output_row_offset);
static inline void     attn_store_output_linear_fp32(uint8_t *c, __fp16 *vtcm_output, int oy_start, int oy_end, int ox,
                                                     int N, int valid_xi, int output_stride, int output_row_offset);
static inline void     attn_store_output_linear_fp16(uint8_t *c, __fp16 *vtcm_output, int oy_start, int oy_end, int ox,
                                                     int N, int valid_xi, int output_stride, int output_row_offset);
static inline void run_locked_attn_hmx_matmul(uint8_t* c, const uint8_t* a, const uint8_t* b, int M, int K, int N,
                                              int max_K, int a_stride, int outputLayoutType, float outputScale,
                                              int weightLayoutType, int kv_head, int n_kv_heads, uint8_t* vtcm_base);
static inline void run_locked_attn_hmx_matmul_ex(uint8_t* c, const uint8_t* a, const uint8_t* b, int M, int K, int N,
                                                 int max_K, int a_stride, int outputLayoutType, float outputScale,
                                                 int weightLayoutType, int kv_head, int n_kv_heads, int output_stride,
                                                 int output_row_offset, uint8_t* vtcm_base);
static inline void run_locked_attn_hmx_matmul_pages_qk(const SyncAttentionTaskState* state, float* scores,
                                                       const __fp16* q_ptr, int rows, int q_stride, int q_row_offset,
                                                       int kv_head, int valid_end);
static inline void run_locked_attn_hmx_matmul_pages_sv(const SyncAttentionTaskState* state, __fp16* dst, __fp16* temp_O,
                                                       const __fp16* linear_S, int rows, int output_stride,
                                                       int row_offset, int kv_head, int valid_end);
static inline void sync_attention_wait_async_push(const SyncAttentionTaskState* state);
static inline void sync_attention_add_mask(float* row_scores, const float* mask_ptr, int N, int mask_start_pos);
static inline float sync_attention_max_f32(const float* row_scores, int N);
static inline float sync_attention_exp_and_sum(float* row_scores, int N, float max_value);
static inline void sync_attention_normalize_to_fp16(__fp16* row_s, float* row_scores, int N, float inv_sum);
static inline void sync_attention_zero_fp16(__fp16* row_s, int N);
static inline void sync_attention_zero_packed_output(__fp16* dst, int rows, int output_stride, int row_offset,
                                                     int head_dim);
static inline void sync_attention_accumulate_packed_output(__fp16* dst, const __fp16* src, int rows, int output_stride,
                                                           int row_offset, int head_dim);
static inline void sync_attention_add_packed_rows(__fp16* dst, const __fp16* src, int rows, int head_dim);
static inline void sync_attention_page_offsets(const SyncAttentionTaskState* state, uint8_t* worker_workspace,
                                               float** scores, __fp16** linear_S, __fp16** temp_O, int rows);
static inline void sync_attention_page_block_offsets(const SyncAttentionTaskState* state, uint8_t* worker_workspace,
                                                     float** scores, __fp16** linear_S, __fp16** accum_O,
                                                     __fp16** temp_O, float** row_max, float** row_sum,
                                                     float** row_scale, int rows);
static inline uint8_t* sync_attention_worker_workspace(const SyncAttentionTaskState* state, int worker_index);
static inline void sync_attention_workspace_offsets(const SyncAttentionTaskState* state, uint8_t* worker_workspace,
                                                    int rows, float** scores, __fp16** linear_S, __fp16** temp_O);
static inline void sync_attention_reset_online_rows(float* row_max, float* row_sum, float* row_scale, int rows);
static inline void sync_attention_run_page_qk(const SyncAttentionTaskState* state, float* scores, const __fp16* q_ptr,
                                              int rows, int q_stride, int q_row_offset, int kv_head, int valid_end);
static inline void sync_attention_run_page_sv(const SyncAttentionTaskState* state, __fp16* dst, __fp16* temp_O,
                                              const __fp16* linear_S, int rows, int output_stride, int row_offset,
                                              int kv_head, int valid_end);
static inline void sync_attention_run_page_qk_block(const SyncAttentionTaskState* state, float* scores,
                                                    const __fp16* q_ptr, int rows, int q_stride, int kv_head,
                                                    int page_begin, int page_end, int block_start, int block_valid);
static inline void sync_attention_run_page_sv_block(const SyncAttentionTaskState* state, __fp16* dst,
                                                    __fp16* page_temp_O, const __fp16* linear_S, int rows,
                                                    int kv_head, int page_begin, int page_end, int block_start,
                                                    int block_valid);
static inline int sync_attention_try_page_causal_len2(const SyncAttentionTaskState* state, int head_id,
                                                      int worker_index);

#include "attention_common.hpp"
