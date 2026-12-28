#ifndef MNN_HTP_ATTN_PARAMS_H
#define MNN_HTP_ATTN_PARAMS_H

// Grouped-causal prefill shaping, shared by the host (DDR workspace sizing in
// execution/HexagonAttention.cpp) and the DSP (task shaping in src/dsp/attention_sync_*.cc).
//
// These used to be two manually-synced constants (MNN_ATTENTION_CAUSAL_GROUP_Q_ROWS and
// HEXAGON_ATTN_CAUSAL_GROUP_Q_ROWS) whose comments told each other to stay equal. Having one definition
// instead is the point: the host now only needs the *upper bound* to size its buffer, while the DSP picks
// the best value for the actual shape, so the two can no longer disagree in a way that corrupts memory.
//
// Host-includable on purpose: plain C, no HVX types, no DSP headers.

#include <stddef.h>
#include <stdint.h>

// KV cache quantization flags (packed into FlashAttnParam::kv_quant_mode).
//   bits [7:0]  : flags (HTP_ATTN_KV_QUANT_K | HTP_ATTN_KV_QUANT_V); 0 = pure FP16 KV.
//   bits [30:8] : start_page (pages < start_page stay lossless FP16; pages >= start_page use INT8).
// Mapping from MNN RuntimeHint::attention (AttentionConfig):
//   0         -> forced pure FP16 KV (escape hatch for exact FP16 comparison)
//   8 (def)   -> seamless adaptive hybrid INT8 K (V stays FP16):
//                  - initial insert_len > 1024: start_page = 1 (page 0 / 256 tok FP16 sinks, pages 1+ INT8 K)
//                  - initial insert_len <= 1024: start_page = 4 (pages 0..3 / 1024 tok FP16, pages 4+ INT8 K)
//   9 / 1     -> explicit full-sequence INT8 K, FP16 V (start_page = 0)
//   10 / 2    -> explicit full-sequence INT8 K, INT8 V (start_page = 0)
#define HTP_ATTN_KV_QUANT_NONE              0
#define HTP_ATTN_KV_QUANT_K                 1
#define HTP_ATTN_KV_QUANT_V                 2
#define HTP_ATTN_KV_QUANT_FLAGS_MASK        0xFF
#define HTP_ATTN_KV_QUANT_START_SHIFT       8
#define HTP_ATTN_AUTO_KV_LONG_PROMPT_TOKENS 1024
#define HTP_ATTN_AUTO_KV_LONG_START_PAGE    1
#define HTP_ATTN_AUTO_KV_GROW_START_PAGE    4

static inline int32_t htp_attn_pack_kv_quant(int flags, int start_page) {
  const int f = flags & HTP_ATTN_KV_QUANT_FLAGS_MASK;
  if (f == 0) {
    return 0;
  }
  const int sp = start_page > 0 ? start_page : 0;
  return (int32_t) (f | (sp << HTP_ATTN_KV_QUANT_START_SHIFT));
}

static inline int htp_attn_kv_quant_flags(int32_t packed) {
  return (int) (packed & HTP_ATTN_KV_QUANT_FLAGS_MASK);
}

static inline int htp_attn_kv_quant_start_page(int32_t packed) {
  return (int) ((uint32_t) packed >> HTP_ATTN_KV_QUANT_START_SHIFT);
}

// Largest Q-row group for standard shapes and wide long-prefill shapes (low GQA factor).
// The host sizes its workspace using htp_attn_causal_group_q_cap(), so the DSP must never exceed it.
#define HTP_ATTN_CAUSAL_GROUP_Q_ROWS_MAX    64
#define HTP_ATTN_CAUSAL_GROUP_Q_ROWS_WIDE   128
#define HTP_ATTN_CAUSAL_GROUP_WIDE_MAX_ROWS 256

static inline int htp_attn_causal_group_q_cap(int qo_len, int gqa_factor) {
  // On long prefills (qo_len >= 1024) with low GQA factor (e.g. gqa_factor == 2 -> rows == 256),
  // widening Q-row grouping from 64 to 128 halves K/V DMA and K dequantization while retaining
  // full worker-wave parallelism and fitting completely in VTCM.
  if (qo_len >= 1024 && gqa_factor > 0 &&
      gqa_factor * HTP_ATTN_CAUSAL_GROUP_Q_ROWS_WIDE <= HTP_ATTN_CAUSAL_GROUP_WIDE_MAX_ROWS) {
    return HTP_ATTN_CAUSAL_GROUP_Q_ROWS_WIDE;
  }
  return HTP_ATTN_CAUSAL_GROUP_Q_ROWS_MAX;
}

// KV tiles per weight chunk, mirroring ATTN_HMX_KV_BLOCK_TILES on the DSP side.
#define HTP_ATTN_HMX_KV_BLOCK_TILES 8

// KV pages the all-page SV fusion holds resident, mirroring ATTN_HMX_MAX_FUSED_PAGES.
#define HTP_ATTN_HMX_MAX_FUSED_PAGES 8

static inline size_t htp_attn_align128(size_t v) {
  return (v + 127u) & ~(size_t) 127u;
}

// Single-source-of-truth KV page sizing shared by HexagonKVCacheManager (host) and the DSP kernels.
// INT8 K page: [n_kv_heads * (page_size/32) * (head_dim/32) * 1024B int8 tiles] + 128B-aligned
//              [n_kv_heads * (page_size/32) * (head_dim/32) * 32 * float per-tile-per-token scales].
// INT8 V page: [n_kv_heads * (page_size/32) * (head_dim/32) * 1024B int8 tiles] + 128B-aligned
//              [n_kv_heads * (page_size/32) * 32 * float per-token scales].
static inline size_t htp_attn_k_page_data_bytes(int n_kv_heads, int head_dim, int page_size, int quant_k) {
  const size_t k_icP = (size_t) ((head_dim + 31) / 32);
  const size_t k_ocP = (size_t) (page_size / 32);
  return (size_t) n_kv_heads * k_icP * k_ocP * 1024u * (quant_k ? sizeof(int8_t) : sizeof(int16_t));
}

static inline size_t htp_attn_k_page_scale_offset(int n_kv_heads, int head_dim, int page_size) {
  return htp_attn_align128(htp_attn_k_page_data_bytes(n_kv_heads, head_dim, page_size, 1));
}

static inline size_t htp_attn_k_page_bytes(int n_kv_heads, int head_dim, int page_size, int quant_k) {
  if (!quant_k) {
    return htp_attn_k_page_data_bytes(n_kv_heads, head_dim, page_size, 0);
  }
  const size_t k_icP      = (size_t) ((head_dim + 31) / 32);
  const size_t k_ocP      = (size_t) (page_size / 32);
  const size_t scale_off  = htp_attn_k_page_scale_offset(n_kv_heads, head_dim, page_size);
  const size_t scale_size = (size_t) n_kv_heads * k_icP * k_ocP * 32u * sizeof(float);
  return htp_attn_align128(scale_off + scale_size);
}

static inline size_t htp_attn_v_page_data_bytes(int n_kv_heads, int head_dim, int page_size, int quant_v) {
  const size_t v_ocP = (size_t) ((head_dim + 31) / 32);
  const size_t v_icP = (size_t) (page_size / 32);
  return (size_t) n_kv_heads * v_icP * v_ocP * 1024u * (quant_v ? sizeof(int8_t) : sizeof(int16_t));
}

static inline size_t htp_attn_v_page_scale_offset(int n_kv_heads, int head_dim, int page_size) {
  return htp_attn_align128(htp_attn_v_page_data_bytes(n_kv_heads, head_dim, page_size, 1));
}

static inline size_t htp_attn_v_page_bytes(int n_kv_heads, int head_dim, int page_size, int quant_v) {
  if (!quant_v) {
    return htp_attn_v_page_data_bytes(n_kv_heads, head_dim, page_size, 0);
  }
  const size_t v_icP      = (size_t) (page_size / 32);
  const size_t scale_off  = htp_attn_v_page_scale_offset(n_kv_heads, head_dim, page_size);
  const size_t scale_size = (size_t) n_kv_heads * v_icP * 32u * sizeof(float);
  return htp_attn_align128(scale_off + scale_size);
}

// VTCM the HMX kernels bump-allocate above the regions: the worse of the non-fused page loop and the
// all-page fusion.
//
// `kv_chunk` is the KV extent one kernel invocation walks. The paged kernels stage one page at a time
// (page_size, 256), while the non-paged attn_hmx_matmul takes the whole valid_end. Sizing this by
// seq_len unconditionally -- which this did -- over-estimates the paged case (the one the LLM uses) by
// 4..10x: at seq 4096 the estimate was 12.6 MB for rows=512 against ~3.3 MB actually allocated, and it
// made the group picker shrink groups for nothing (gqa 8 / seq 4096 picked 16 where 64 fits).
// vtcm_seq_alloc has no bounds check, so this must stay an upper bound -- hence the max over branches
// and over QK's head_dim-sized K and SV's KV-sized K.
static inline size_t htp_attn_vtcm_kernel_bytes(int rows, int head_dim, int kv_chunk) {
  const size_t npc    = HTP_ATTN_HMX_KV_BLOCK_TILES;
  const size_t fused    = HTP_ATTN_HMX_MAX_FUSED_PAGES;
  const size_t mp     = (size_t) ((rows + 31) / 32);
  const size_t hd_kp    = (size_t) ((head_dim + 31) / 32);
  const size_t hd_pp    = (size_t) ((head_dim + 63) / 64);
  const size_t kv_kp    = (size_t) ((kv_chunk + 31) / 32);
  const size_t kv_pp    = (size_t) ((kv_chunk + 63) / 64);
  const size_t kp       = hd_kp > kv_kp ? hd_kp : kv_kp;
  const size_t pp       = hd_pp > kv_pp ? hd_pp : kv_pp;
  const size_t output = 32u * 32u * npc * sizeof(short);
  // Non-fused: double-buffered weight over npc chunks, raw/act per M-tile.
  const size_t nonfused = 2u * npc * 32u * kp * 32u * sizeof(short) + mp * pp * 32u * 64u * sizeof(short) +
                          mp * kp * 32u * 32u * sizeof(short) + output;
  // All-page fusion: one weight set per resident page (its np is head_dim / 32), activations per
  // (page, M-tile). The tile path skips the raw/act staging, so this covers its worst case.
  const size_t fused_bytes = fused * hd_kp * 32u * kv_kp * 32u * sizeof(short) +
                             mp * kv_pp * 32u * 64u * sizeof(short) + fused * mp * kv_kp * 32u * 32u * sizeof(short) +
                             output;
  const size_t kernel = nonfused > fused_bytes ? nonfused : fused_bytes;
  return kernel + 256u /* column scales */ + 4096u /* alignment slack */;
}

// Tight kernel VTCM upper bound when BOTH scores_tile and qo_tiles_direct are active:
// QK reads packed_Q tiles directly from act_vtcm and writes scores directly to scores_vtcm
// (needs only double-buffered K weights), and fused SV reads P tiles directly from scores_vtcm
// and writes output tiles directly to act_vtcm (needs only max_fused_pages V weights).
static inline size_t htp_attn_vtcm_kernel_bytes_tile(int head_dim, int kv_chunk, int max_fused_pages) {
  const size_t npc    = HTP_ATTN_HMX_KV_BLOCK_TILES;
  const size_t fused  = (size_t) (max_fused_pages > 0 ? max_fused_pages : HTP_ATTN_HMX_MAX_FUSED_PAGES);
  const size_t hd_kp  = (size_t) ((head_dim + 31) / 32);
  const size_t kv_kp  = (size_t) ((kv_chunk + 31) / 32);
  const size_t qk_w   = 2u * npc * 32u * hd_kp * 32u * sizeof(short);
  const size_t sv_w   = fused * hd_kp * 32u * kv_kp * 32u * sizeof(short);
  const size_t kernel = qk_w > sv_w ? qk_w : sv_w;
  return kernel + 256u /* column scales */ + 4096u /* alignment slack */;
}

// Does the score region alone fit? This is the condition sync_attention_try_vtcm_workspace actually
// needs, since it places scores first and only adds the activation region if that still fits.
static inline int htp_attn_vtcm_scores_fit(int rows, int seq_len, int head_dim, int kv_chunk, int workers,
                                           size_t vtcm_size) {
  const size_t n_padded = (size_t) ((seq_len + 31) / 32 * 32);
  const size_t scores   = htp_attn_align128((size_t) rows * n_padded * sizeof(short));
  return (size_t) workers * scores + htp_attn_vtcm_kernel_bytes(rows, head_dim, kv_chunk) <= vtcm_size;
}

// Q rows per grouped-causal prefill block.
//
// Bigger is better for two reasons. K/V traffic: a block reads K/V once and reuses it across all
// gqa_factor*rows M-tiles, so total K/V DMA is ~qo_len^2/(2*group_q_rows). And submission count: each
// block costs one QK and one SV round trip through the single-threaded hmx_queue, and with 8 workers
// contending for it that queueing -- not the queue's own work -- is what sets attention's wall clock.
//
// So: the largest group whose score region fits. An earlier version required BOTH regions to fit, which
// at seq 2048 picked 32 instead of 64 and measured 3.4% faster at the time (the activation region being
// resident was worth +3.3% at pp512 and +6.2% at pp1024). That reversed once the softmax went fp16: 64
// then measured +2.7% at pp2048, because halving the submission count outweighs keeping the activation
// region in VTCM. Shorter sequences are unaffected -- 64 fits both ways there.
static inline int htp_attn_causal_group_q_rows(int qo_len, int seq_len, int head_dim, int gqa_factor, int workers,
                                               size_t vtcm_size, int kv_chunk) {
  if (workers < 1) {
    workers = 1;
  }
  // Check wide grouping (128 Q rows) on long prefills when the full tile working set
  // (scores_tile + act_vtcm + softmax stage + tight tile kernel weights) fits in VTCM.
  const int q_cap = htp_attn_causal_group_q_cap(qo_len, gqa_factor);
  if (q_cap > HTP_ATTN_CAUSAL_GROUP_Q_ROWS_MAX && qo_len >= q_cap && (head_dim % 64) == 0 &&
      head_dim <= HTP_ATTN_HMX_KV_BLOCK_TILES * 32 && kv_chunk > 0 &&
      seq_len <= HTP_ATTN_HMX_MAX_FUSED_PAGES * kv_chunk) {
    const int    rows         = gqa_factor * q_cap;
    const size_t n_padded     = (size_t) ((seq_len + 31) / 32 * 32);
    const size_t score_stride = ((size_t) rows * n_padded * sizeof(short) + 2047u) & ~(size_t) 2047u;
    const size_t act_stride   = ((size_t) rows * (size_t) head_dim * sizeof(short) + 2047u) & ~(size_t) 2047u;
    const size_t stage_stride = (2u * ((n_padded + 63u) & ~(size_t) 63u) * sizeof(short) + 2047u) & ~(size_t) 2047u;
    const int    fused_pages  = (seq_len + kv_chunk - 1) / kv_chunk;
    const size_t kern_tile    = htp_attn_vtcm_kernel_bytes_tile(head_dim, kv_chunk, fused_pages);
    if ((rows % 32) == 0 && (size_t) workers * (score_stride + act_stride + stage_stride) + kern_tile <= vtcm_size) {
      return q_cap;
    }
  }

  int q_rows = HTP_ATTN_CAUSAL_GROUP_Q_ROWS_MAX;
  if (qo_len < q_rows) {
    q_rows = qo_len;
  }
  if (q_rows < 1) {
    q_rows = 1;
  }
  // Only the full-size group is worth shrinking; below it the K/V re-read already dominates.
  if (q_rows < HTP_ATTN_CAUSAL_GROUP_Q_ROWS_MAX || gqa_factor < 1) {
    return q_rows;
  }
  for (int g = q_rows; g >= 16; g >>= 1) {
    const int rows = gqa_factor * g;
    if (htp_attn_vtcm_scores_fit(rows, seq_len, head_dim, kv_chunk, workers, vtcm_size)) {
      return g;
    }
  }
  return q_rows;
}

#endif  // MNN_HTP_ATTN_PARAMS_H
