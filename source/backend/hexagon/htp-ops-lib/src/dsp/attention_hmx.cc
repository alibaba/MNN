#include "attention_private.hpp"

static inline void attn_hmx_load_k_tiles(const __fp16* activation, const __fp16* weight, int kp) {
  for (int k = 0; k < kp; k += 32) {
    int tiles = kp - k;
    if (tiles > 32) tiles = 32;
    hmx_load_tiles_fp16(activation + (size_t)k * 1024, weight + (size_t)k * 1024, tiles);
  }
}

static inline HVX_Vector attn_hmx_scale_splat(float scale) {
  return hmx_fp16_scale_splat(scale);
}

static inline void attn_hmx_load_activation_dma(dma_desc_2d_t* desc, const uint8_t* src, __fp16* raw, int roi_width,
                                                int rows, int src_stride, int pair_packs,
                                                int clear_valid_rows_only) {
  const int raw_row_stride = pair_packs * 64;
  const int raw_width = raw_row_stride * (int)sizeof(int16_t);
  if (roi_width < raw_width) {
    if (clear_valid_rows_only) {
      for (int r = 0; r < rows; ++r) {
        memset(raw + (size_t)r * raw_row_stride, 0, (size_t)raw_row_stride * sizeof(int16_t));
      }
    } else {
      memset(raw, 0, (size_t)pair_packs * 32 * 64 * sizeof(int16_t));
    }
  }
  attn_prepare_dma_desc_2d(desc, src, raw, (uint32_t) roi_width, (uint32_t) rows,
                           (uint32_t) (src_stride * sizeof(int16_t)), (uint32_t) raw_width, 0);
  dma_wait_for_idle();
  dmstart((dma_desc_1d_t*)desc);
  dma_wait_for_idle();
}

static inline void attn_hmx_compute_output_tiles(__fp16 *vtcm_output, const __fp16 *vtcm_activation,
                                                 const __fp16 *vtcm_weight, int oy_start, int oy_end, int kp) {
  for (int oy = oy_start; oy < oy_end; ++oy) {
    __fp16* vtcm_dst = vtcm_output + (oy - oy_start) * 1024;
    int oy_offset = (oy - oy_start) * 16 * kp;
    attn_hmx_load_k_tiles(vtcm_activation, vtcm_weight + oy_offset * 64, kp);
    hmx_consume_accumulator_fp16(vtcm_dst);
  }
}

static inline void attn_hmx_drain_vtcm_tiles(const __fp16 *tiles, int ntiles) {
  HVX_Vector sink = Q6_V_vzero();
  for (int t = 0; t < ntiles; ++t) {
    sink = Q6_V_vor_VV(sink, vmem(tiles + (size_t) t * 1024 + 15 * 64));
  }
  __asm__ __volatile__("" : : "v"(sink) : "memory");
}

static inline void attn_hmx_start_weight_dma(dma_desc_2d_t *descs, const uint8_t *b, __fp16 *vtcm_weight, int oy_start,
                                             int oy_end, int kp, int layout, int kv_head, int n_kv_heads, int k_icP,
                                             int v_ocP, int wait_after, int kv_quant = 0) {
  attn_prepare_weight_dma_descs(nullptr, descs, b, vtcm_weight, oy_start, oy_end, kp, layout, kv_head, n_kv_heads,
                                k_icP, v_ocP, kv_quant);
  dma_wait_for_idle();
  dmstart((dma_desc_1d_t*)&descs[0]);
  if (wait_after) {
    dma_wait_for_idle();
  }
}

void attn_hmx_matmul(uint8_t * c, const uint8_t * a, const uint8_t * b, int M, int K, int N, int max_K,
                            int a_stride, int outputLayoutType, float outputScale,
                            int weightLayoutType, int kv_head, int n_kv_heads, int output_stride, int output_row_offset,
                            uint8_t * vtcm_base) {
  int np_chunk = ATTN_HMX_KV_BLOCK_TILES;
  int pack = 64;
  int act_src_stride = a_stride > 0 ? a_stride : pack;
  int mp = (M + 31) / 32;
  int np = N / 32;
  int kp = (K + 31) / 32;
  int pair_packs = (K + 63) / 64;
  int k_icP = (max_K + 31) / 32;
  int v_ocP = np;
  if (pair_packs > ATTN_HMX_MAX_PAIR_PACKS) {
    FARF(ERROR, "attn_hmx_matmul pair_packs overflow: %d", pair_packs);
    return;
  }
  if (kp > ATTN_HMX_MAX_KP) {
    FARF(ERROR, "attn_hmx_matmul kp overflow: %d", kp);
    return;
  }
  // The activation row stride lands in a uint16 descriptor field; refuse instead of truncating.
  if ((uint32_t)act_src_stride * (uint32_t)sizeof(int16_t) > 65535u) {
    FARF(ERROR, "attn_hmx_matmul act stride overflow: %d", act_src_stride);
    return;
  }
  // Per-oy V-weight descriptor budget; the host gates dispatchable shapes to this.
  if (((kp + ATTN_HMX_KV_BLOCK_TILES - 1) / ATTN_HMX_KV_BLOCK_TILES) * (np < np_chunk ? np : np_chunk) >
      ATTN_HMX_MAX_WEIGHT_DESCS) {
    FARF(ERROR, "attn_hmx_matmul v-desc overflow: kp=%d np=%d", kp, np);
    return;
  }

  // Bump from the caller's base, not the region start: a caller that parked its score buffer at the
  // bottom of VTCM hands the kernel the space above it. NULL keeps the old whole-region behaviour.
  uint8_t *vtcm_ptr        = vtcm_base != NULL ? vtcm_base : (uint8_t *) vtcm_manager_get_vtcm_base();
  __fp16  *vtcm_weight     = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, 2 * (size_t)np_chunk * 32 * kp * 32 * sizeof(int16_t));
  __fp16  *vtcm_activation_raw = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, (size_t)pair_packs * 32 * 64 * sizeof(int16_t));
  __fp16  *vtcm_activation = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, kp * 32 * 32 * sizeof(int16_t));
  __fp16  *vtcm_output     = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, 32 * 32 * np_chunk * sizeof(int16_t));
  __fp16  *vtcm_scales     = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, 256);

  if (outputLayoutType == ATTN_HMX_OUT_LINEAR_FP32_SCALED ||
      outputLayoutType == ATTN_HMX_OUT_LINEAR_FP16_SCALED) {
    hmx_init_column_scales(vtcm_scales, attn_hmx_scale_splat(outputScale));
  } else {
    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
  }
  hmx_set_output_scales(vtcm_scales);

  _Alignas(64) dma_desc_2d_t act_desc;
  _Alignas(64) dma_desc_2d_t weight_descs[2][ATTN_HMX_MAX_WEIGHT_DESCS];
  size_t weight_buf_elems = (size_t)np_chunk * 32 * kp * 32;
  __fp16* vtcm_weight_bufs[2] = {vtcm_weight, vtcm_weight + weight_buf_elems};

  if (M > 32 && N <= ATTN_HMX_KV_BLOCK && np <= np_chunk) {
    if (np > 0) {
      attn_hmx_start_weight_dma(weight_descs[0], b, vtcm_weight_bufs[0], 0, np, kp, weightLayoutType,
                                kv_head, n_kv_heads, k_icP, v_ocP, 1);
    }

    for (int ox = 0; ox < mp; ++ox) {
      int valid_xi = M - ox * 32;
      if (valid_xi > 32) valid_xi = 32;
      if (valid_xi <= 0) {
        break;
      }

      int roi_width = a_stride > 0 ? K * (int)sizeof(int16_t) : pair_packs * 64 * (int)sizeof(int16_t);
      size_t src_offset = a_stride > 0 ? ((size_t)ox * 32 * act_src_stride) : ((size_t)ox * 32 * 64);
      attn_hmx_load_activation_dma(&act_desc, a + src_offset * sizeof(int16_t), vtcm_activation_raw,
                                   roi_width, valid_xi, act_src_stride, pair_packs, 0);

      attn_transform_activation_hmx(vtcm_activation, vtcm_activation_raw, valid_xi, pair_packs, kp);

      attn_hmx_compute_output_tiles(vtcm_output, vtcm_activation, vtcm_weight_bufs[0], 0, np, kp);
      if (outputLayoutType == ATTN_HMX_OUT_PACKED_FP16) {
        attn_store_output_packed_fp16(c, vtcm_output, 0, np, ox, M, valid_xi, output_stride, output_row_offset);
      } else if (outputLayoutType == ATTN_HMX_OUT_LINEAR_FP16_SCALED) {
        attn_store_output_linear_fp16(c, vtcm_output, 0, np, ox, N, valid_xi, output_stride, output_row_offset);
      } else {
        attn_store_output_linear_fp32(c, vtcm_output, 0, np, ox, N, valid_xi, output_stride, output_row_offset);
      }
    }
    return;
  }

  for (int ox = 0; ox < mp; ++ox) {
    int valid_xi = M - ox * 32;
    if (valid_xi > 32) valid_xi = 32;
    if (valid_xi <= 0) {
      break;
    }

    int roi_width = a_stride > 0 ? K * (int)sizeof(int16_t) : pair_packs * 64 * (int)sizeof(int16_t);
    size_t src_offset = a_stride > 0 ? ((size_t)ox * 32 * act_src_stride) : ((size_t)ox * 32 * 64);
    attn_hmx_load_activation_dma(&act_desc, a + src_offset * sizeof(int16_t), vtcm_activation_raw,
                                 roi_width, valid_xi, act_src_stride, pair_packs, 0);

    attn_transform_activation_hmx(vtcm_activation, vtcm_activation_raw, valid_xi, pair_packs, kp);

    int current_weight_buf_idx = 0;
    if (np > 0) {
      int first_oy_end = np_chunk;
      if (first_oy_end > np) first_oy_end = np;
      attn_hmx_start_weight_dma(weight_descs[current_weight_buf_idx], b, vtcm_weight_bufs[current_weight_buf_idx],
                                0, first_oy_end, kp, weightLayoutType, kv_head, n_kv_heads, k_icP, v_ocP, 1);
    }

    for (int oy_start = 0; oy_start < np; oy_start += np_chunk) {
      int oy_end = oy_start + np_chunk;
      if (oy_end > np) oy_end = np;
      __fp16* vtcm_weight_current = vtcm_weight_bufs[current_weight_buf_idx];
      int next_oy_start = oy_start + np_chunk;
      int next_weight_buf_idx = 1 - current_weight_buf_idx;
      bool has_next_chunk = next_oy_start < np;
      if (has_next_chunk) {
        int next_oy_end = next_oy_start + np_chunk;
        if (next_oy_end > np) next_oy_end = np;
        attn_hmx_start_weight_dma(weight_descs[next_weight_buf_idx], b, vtcm_weight_bufs[next_weight_buf_idx],
                                  next_oy_start, next_oy_end, kp, weightLayoutType, kv_head, n_kv_heads,
                                  k_icP, v_ocP, 0);
      }

      attn_hmx_compute_output_tiles(vtcm_output, vtcm_activation, vtcm_weight_current, oy_start, oy_end, kp);
      if (outputLayoutType == ATTN_HMX_OUT_PACKED_FP16) {
        attn_store_output_packed_fp16(c, vtcm_output, oy_start, oy_end, ox, M, valid_xi, output_stride, output_row_offset);
      } else if (outputLayoutType == ATTN_HMX_OUT_LINEAR_FP16_SCALED) {
        attn_store_output_linear_fp16(c, vtcm_output, oy_start, oy_end, ox, N, valid_xi, output_stride,
                                     output_row_offset);
      } else {
        attn_store_output_linear_fp32(c, vtcm_output, oy_start, oy_end, ox, N, valid_xi, output_stride, output_row_offset);
      }
      if (has_next_chunk) {
        dma_wait_for_idle();
        current_weight_buf_idx = next_weight_buf_idx;
      }
    }
  }

}

// One page's contribution to a causal block: the KV rows [start, start+valid) and their padded tile count.
typedef struct {
  int page;
  int start;
  int valid;
  int n;   // valid padded up to a 32-row tile boundary
  int np;  // n / 32 tiles
} AttnPageSpan;

// Walk to the next page at or after `from` that still has KV rows below valid_end. Returns 0 when done.
static inline int attn_page_quant_k(const SyncAttentionTaskState *state, int page_idx) {
  return state->kv_quant_k && (page_idx >= state->kv_quant_start_page);
}

static inline int attn_page_quant_v(const SyncAttentionTaskState *state, int page_idx) {
  return state->kv_quant_v && (page_idx >= state->kv_quant_start_page);
}

static inline int attn_next_page_span(const SyncAttentionTaskState *state, int valid_end, int from, AttnPageSpan *out) {
  for (int p = from; p < state->page_count; ++p) {
    int ps = p * state->page_size;
    if (ps >= valid_end) {
      break;
    }
    int pv = valid_end - ps;
    if (pv > state->page_size) {
      pv = state->page_size;
    }
    if (pv <= 0) {
      continue;
    }
    int n = (pv + 31) & ~31;
    if (n < 32) {
      continue;
    }
    out->page  = p;
    out->start = ps;
    out->valid = pv;
    out->n     = n;
    out->np    = n / 32;
    return 1;
  }
  return 0;
}

static inline void attn_wait_weight_dma(void) {
  dma_wait_for_idle();
}

// Where the HMX accumulator store should put this (ox, oy_start..) block of QK scores.
//
// ATTN_SCORES_TILE: straight into the score buffer at tile (ox, col_off/32 + oy_start), which is the
// layout the accumulator store natively emits -- so attn_store_qk_scores below becomes a no-op and the
// row-major re-layout pass disappears. The caller's loop over oy writes consecutive tiles, matching the
// tile-major (ox, oy) order of the buffer.
//
// Otherwise: the small reusable staging that attn_store_qk_scores then re-lays out to row-major.
static inline __fp16 *attn_qk_output_dst(const SyncAttentionTaskState *state, __fp16 *vtcm_output, float *scores,
                                         size_t col_off, int ox, int oy_start) {
  if (!state->scores_tile) {
    return vtcm_output;
  }
  const size_t np_total = (size_t) state->N_padded / 32;
  return (__fp16 *) scores + (((size_t) ox * np_total) + col_off / 32 + (size_t) oy_start) * 1024;
}

// ATTN_SCORES_FP16: dispatch the QK score store to fp16 or fp32. `scores` is the fp32 buffer base; for
// fp16 we reinterpret it as __fp16* and offset by `col_off` elements (scores buffer is fp32-sized, so
// the fp16 data uses its lower half).
static inline void attn_store_qk_scores(const SyncAttentionTaskState *state, float *scores, size_t col_off,
                                        __fp16 *vtcm_output, int oy_start, int oy_end, int ox, int N, int valid_xi,
                                        int q_row_offset) {
  if (state->scores_tile) {
    return;  // attn_qk_output_dst pointed the accumulator store at the tiles directly
  }
  if (state->scores_fp16) {
    attn_store_output_linear_fp16((uint8_t *) ((__fp16 *) scores + col_off), vtcm_output, oy_start, oy_end, ox, N,
                                  valid_xi, state->N_padded, q_row_offset);
  } else {
    attn_store_output_linear_fp32((uint8_t *) (scores + col_off), vtcm_output, oy_start, oy_end, ox, N, valid_xi,
                                  state->N_padded, q_row_offset);
  }
}

// Stage the activation for one call: DMA it into the raw staging as usual, or -- when the source is
// already VTCM-resident -- skip both the DMA and the staging and let the transform read it in place.
// Returns the source + row stride (in __fp16) the per-M-tile transform should use, and whether aligned
// loads are safe for it.
typedef struct {
  const __fp16 *src;
  int           row_stride;
  int           aligned;
  int           from_staging;  // src is the raw staging, so the per-tile offset is tile-major
} AttnActivationSource;

static inline AttnActivationSource attn_stage_activation(const SyncAttentionTaskState *state, dma_desc_2d_t *desc,
                                                         const __fp16 *src, __fp16 *raw, int roi_width, int rows,
                                                         int src_stride, int pair_packs, int clear_valid_rows_only) {
  AttnActivationSource out;
  if (state->activation_in_vtcm) {
    out.src          = src;
    out.row_stride   = src_stride;
    // Both the base and the row stride must be 128B multiples for aligned vector loads.
    out.aligned      = ((((uintptr_t) src) | ((uintptr_t) src_stride * sizeof(__fp16))) & 127u) == 0u;
    out.from_staging = 0;
    return out;
  }
  attn_hmx_load_activation_dma(desc, (const uint8_t *) src, raw, roi_width, rows, src_stride, pair_packs,
                               clear_valid_rows_only);
  out.src          = raw;
  out.row_stride   = pair_packs * 64;
  out.aligned      = 1;
  out.from_staging = 1;
  return out;
}

static inline const __fp16 *attn_activation_tile(const AttnActivationSource *a, int ox, int pair_packs) {
  return a->from_staging ? a->src + (size_t) ox * 32 * pair_packs * 64 : a->src + (size_t) ox * 32 * a->row_stride;
}

void attn_hmx_matmul_pages_qk(const SyncAttentionTaskState* state, float* scores, const __fp16* q_ptr, int rows,
                                     int q_stride, int q_row_offset, int kv_head, int valid_end) {
  const int np_chunk = ATTN_HMX_KV_BLOCK_TILES;
  const int M = rows;
  const int K = state->head_dim;
  const int max_K = state->K_dim_padded;
  const int act_src_stride = q_stride;
  const int mp = (M + 31) / 32;
  const int kp = (K + 31) / 32;
  const int pair_packs = (K + 63) / 64;
  const int k_icP = (max_K + 31) / 32;

  if (pair_packs > ATTN_HMX_MAX_PAIR_PACKS || kp > ATTN_HMX_MAX_KP) {
    FARF(ERROR, "attn_hmx_matmul_pages_qk overflow: pair_packs=%d kp=%d", pair_packs, kp);
    return;
  }
  if (!state->qo_tiles_direct && (uint32_t) act_src_stride * (uint32_t) sizeof(int16_t) > 65535u) {
    FARF(ERROR, "attn_hmx_matmul_pages_qk act stride overflow: %d", act_src_stride);
    return;
  }

  uint8_t     *vtcm_ptr            = state->kernel_vtcm_base;
  __fp16* vtcm_weight = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 2 * (size_t)np_chunk * 32 * kp * 32 * sizeof(int16_t));
  // Raw staging holds all mp M-tiles so they can be fetched with ONE DMA transfer (the queue-thread
  // DMA wait is ~0.75us of fixed per-transfer latency, bytes-independent -- see raw_tile_elems users).
  const size_t raw_tile_elems = (size_t) pair_packs * 32 * 64;
  __fp16 *vtcm_activation_raw  = state->qo_tiles_direct ?
                                   NULL :
                                   (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, (size_t) mp * raw_tile_elems * sizeof(int16_t));
  // Plan(a) K-reuse: for M>32 (large q-block prefill) keep all mp transformed Q
  // M-tiles resident so a page's K is read ONCE and reused across every M-tile,
  // instead of re-reading the whole K per M-tile. mp==1 for the M<=32 paths.
  const size_t act_tile_elems  = (size_t) kp * 32 * 32;
  __fp16      *vtcm_activation = state->qo_tiles_direct ?
                                   NULL :
                                   (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, (size_t) mp * act_tile_elems * sizeof(int16_t));
  __fp16      *vtcm_output =
    state->scores_tile ? NULL : (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, 32 * 32 * np_chunk * sizeof(int16_t));
  __fp16* vtcm_scales = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 256);

  hmx_init_column_scales(vtcm_scales, attn_hmx_scale_splat(state->scale));
  hmx_set_output_scales(vtcm_scales);

  _Alignas(64) dma_desc_2d_t act_desc;
  _Alignas(64) dma_desc_2d_t weight_descs[2][ATTN_HMX_MAX_WEIGHT_DESCS];
  size_t weight_buf_elems = (size_t)np_chunk * 32 * kp * 32;
  __fp16* vtcm_weight_bufs[2] = {vtcm_weight, vtcm_weight + weight_buf_elems};

  if (M > 32 && valid_end <= ATTN_HMX_KV_BLOCK && !state->qo_tiles_direct) {
    __fp16 *last_tile_dst = NULL;
    int     last_tile_cnt = 0;
    for (int page = 0; page < state->page_count; ++page) {
      int page_start = page * state->page_size;
      if (page_start >= valid_end) break;
      int page_valid = valid_end - page_start;
      if (page_valid > state->page_size) page_valid = state->page_size;
      if (page_valid <= 0) continue;
      if (state->async_push != NULL && page_start + page_valid > state->async_push_seq_begin) {
        sync_attention_wait_async_push(state);
      }

      int N = (page_valid + 31) & ~31;
      int np = N / 32;
      const uint8_t* b = state->pastKPages[page];
      const int      page_qk = attn_page_quant_k(state, page);
      attn_hmx_start_weight_dma(weight_descs[0], b, vtcm_weight_bufs[0], 0, np, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256,
                                kv_head, state->n_kv_heads, k_icP, np, 1, page_qk);
      if (page_qk) {
        attn_dequant_k_tiles_inplace(vtcm_weight_bufs[0], b, state->k_scale_offset, 0, np, kp, kv_head,
                                     state->n_kv_heads, k_icP);
      }

      // All mp Q M-tiles in ONE DMA (per-transfer latency, not bytes, dominates the DMA wait).
      AttnActivationSource act = attn_stage_activation(state, &act_desc, q_ptr, vtcm_activation_raw,
                                                       K * (int) sizeof(int16_t), M, act_src_stride, pair_packs, 1);

      for (int ox = 0; ox < mp; ++ox) {
        int valid_xi = M - ox * 32;
        if (valid_xi > 32) valid_xi = 32;
        if (valid_xi <= 0) break;

        attn_transform_activation_hmx_strided(vtcm_activation, attn_activation_tile(&act, ox, pair_packs),
                                              act.row_stride, valid_xi, pair_packs, kp, act.aligned);

        __fp16 *tile_dst = attn_qk_output_dst(state, vtcm_output, scores, (size_t) page_start, ox, 0);
        attn_hmx_compute_output_tiles(tile_dst, vtcm_activation, vtcm_weight_bufs[0], 0, np, kp);
        attn_store_qk_scores(state, scores, (size_t) page_start, vtcm_output, 0, np, ox, N, valid_xi, q_row_offset);
        last_tile_dst = tile_dst;
        last_tile_cnt = np;
      }
    }
    if (state->scores_tile && last_tile_dst != NULL && last_tile_cnt > 0) {
      attn_hmx_drain_vtcm_tiles(last_tile_dst, last_tile_cnt);
    }
    return;
  }

  // Plan(a) K-reuse general path (M>32, valid_end>ATTN_HMX_KV_BLOCK): read each K
  // chunk ONCE and reuse it across all mp Q M-tiles, instead of re-reading the
  // whole K for every M-tile (the old per-ox page loop below re-read K mp times).
  // All mp Q M-tiles are preloaded + transformed up front into vtcm_activation[ox].
  // Compute is unchanged; K/V DMA bytes drop ~mp x.
  if (M > 32) {
    const __fp16 *qk_act_base = q_ptr;
    if (!state->qo_tiles_direct) {
      // All mp Q M-tiles in ONE DMA transfer, then transform each tile out of the shared raw staging.
      AttnActivationSource act = attn_stage_activation(state, &act_desc, q_ptr, vtcm_activation_raw,
                                                       K * (int) sizeof(int16_t), M, act_src_stride, pair_packs, 1);
      for (int ox = 0; ox < mp; ++ox) {
        int valid_xi = M - ox * 32;
        if (valid_xi > 32) {
          valid_xi = 32;
        }
        if (valid_xi <= 0) {
          break;
        }
        attn_transform_activation_hmx_strided(vtcm_activation + (size_t) ox * act_tile_elems,
                                              attn_activation_tile(&act, ox, pair_packs), act.row_stride, valid_xi,
                                              pair_packs, kp, act.aligned);
      }
      qk_act_base = vtcm_activation;
    }

    // Cross-page double buffering: with page_size <= ATTN_HMX_KV_BLOCK a page's K is exactly one weight
    // chunk, so the old per-page loop below fetched it synchronously (wait_after=1) with no overlap at
    // all. Fetch page p+1 while page p computes/stores instead; the weight DMA then hides behind compute.
    if (state->page_size <= ATTN_HMX_KV_BLOCK) {
      AttnPageSpan cur;
      AttnPageSpan nxt;
      int          cur_buf = 0;
      int          have    = attn_next_page_span(state, valid_end, 0, &cur);
      if (have) {
        if (state->async_push != NULL && cur.start + cur.valid > state->async_push_seq_begin) {
          sync_attention_wait_async_push(state);
        }
        attn_hmx_start_weight_dma(weight_descs[cur_buf], state->pastKPages[cur.page], vtcm_weight_bufs[cur_buf], 0,
                                  cur.np, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, kv_head, state->n_kv_heads, k_icP,
                                  cur.np, 0, attn_page_quant_k(state, cur.page));
      }
      const __fp16 *last_tile_dst = NULL;
      int           last_tile_cnt = 0;
      while (have) {
        attn_wait_weight_dma();  // cur page's K has landed
        const int nxt_buf   = 1 - cur_buf;
        const int have_next = attn_next_page_span(state, valid_end, cur.page + 1, &nxt);
        if (have_next) {
          if (state->async_push != NULL && nxt.start + nxt.valid > state->async_push_seq_begin) {
            sync_attention_wait_async_push(state);
          }
          const int nxt_qk = attn_page_quant_k(state, nxt.page);
          attn_hmx_start_weight_dma(weight_descs[nxt_buf], state->pastKPages[nxt.page], vtcm_weight_bufs[nxt_buf], 0,
                                    nxt.np, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, kv_head, state->n_kv_heads, k_icP,
                                    nxt.np, 0, nxt_qk);
          if (nxt_qk) {
            const float *n_k_scales = (const float *) (state->pastKPages[nxt.page] + state->k_scale_offset);
            const size_t nt0        = attn_hmx_k_tile_index(0, kv_head, 0, state->n_kv_heads, k_icP);
            const size_t nbytes     = (size_t) nxt.np * (size_t) k_icP * 128u;
            l2fetch(n_k_scales + nt0 * 32u, (uint32_t) nbytes, (uint32_t) nbytes, 1, 0);
          }
        }
        if (attn_page_quant_k(state, cur.page)) {
          attn_dequant_k_tiles_inplace(vtcm_weight_bufs[cur_buf], state->pastKPages[cur.page], state->k_scale_offset, 0,
                                       cur.np, kp, kv_head, state->n_kv_heads, k_icP);
        }
        for (int ox = 0; ox < mp; ++ox) {
          int valid_xi = M - ox * 32;
          if (valid_xi > 32) {
            valid_xi = 32;
          }
          if (valid_xi <= 0) {
            break;
          }
          __fp16 *dst_tiles = attn_qk_output_dst(state, vtcm_output, scores, (size_t) cur.start, ox, 0);
          attn_hmx_compute_output_tiles(dst_tiles, qk_act_base + (size_t) ox * act_tile_elems,
                                        vtcm_weight_bufs[cur_buf], 0, cur.np, kp);
          attn_store_qk_scores(state, scores, (size_t) cur.start, vtcm_output, 0, cur.np, ox, cur.n, valid_xi,
                               q_row_offset);
          last_tile_dst = dst_tiles;
          last_tile_cnt = cur.np;
        }
        cur     = nxt;
        cur_buf = nxt_buf;
        have    = have_next;
      }
      if (state->scores_tile && last_tile_dst != NULL && last_tile_cnt > 0) {
        attn_hmx_drain_vtcm_tiles(last_tile_dst, last_tile_cnt);
      }
      return;
    }

    __fp16 *last_tile_dst = NULL;
    int     last_tile_cnt = 0;
    for (int page = 0; page < state->page_count; ++page) {
      int page_start = page * state->page_size;
      if (page_start >= valid_end) {
        break;
      }
      int page_valid = valid_end - page_start;
      if (page_valid > state->page_size) {
        page_valid = state->page_size;
      }
      if (page_valid <= 0) {
        continue;
      }
      if (state->async_push != NULL && page_start + page_valid > state->async_push_seq_begin) {
        sync_attention_wait_async_push(state);
      }

      int N  = (page_valid + 31) & ~31;
      int np = N / 32;
      if (np <= 0) {
        continue;
      }
      const uint8_t *b                      = state->pastKPages[page];
      const int      page_qk                = attn_page_quant_k(state, page);
      int            current_weight_buf_idx = 0;
      int            first_oy_end           = np_chunk;
      if (first_oy_end > np) {
        first_oy_end = np;
      }
      attn_hmx_start_weight_dma(weight_descs[current_weight_buf_idx], b, vtcm_weight_bufs[current_weight_buf_idx], 0,
                                first_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, kv_head, state->n_kv_heads, k_icP,
                                np, 1, page_qk);
      if (page_qk) {
        attn_dequant_k_tiles_inplace(vtcm_weight_bufs[current_weight_buf_idx], b, state->k_scale_offset, 0,
                                     first_oy_end, kp, kv_head, state->n_kv_heads, k_icP);
      }

      for (int oy_start = 0; oy_start < np; oy_start += np_chunk) {
        int oy_end = oy_start + np_chunk;
        if (oy_end > np) {
          oy_end = np;
        }
        __fp16 *vtcm_weight_current = vtcm_weight_bufs[current_weight_buf_idx];
        int     next_oy_start       = oy_start + np_chunk;
        int     next_weight_buf_idx = 1 - current_weight_buf_idx;
        bool    has_next_chunk      = next_oy_start < np;
        int     next_oy_end         = 0;
        if (has_next_chunk) {
          next_oy_end = next_oy_start + np_chunk;
          if (next_oy_end > np) {
            next_oy_end = np;
          }
          attn_hmx_start_weight_dma(weight_descs[next_weight_buf_idx], b, vtcm_weight_bufs[next_weight_buf_idx],
                                    next_oy_start, next_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, kv_head,
                                    state->n_kv_heads, k_icP, np, 0, page_qk);
        }

        for (int ox = 0; ox < mp; ++ox) {
          int valid_xi = M - ox * 32;
          if (valid_xi > 32) {
            valid_xi = 32;
          }
          if (valid_xi <= 0) {
            break;
          }
          __fp16 *tile_dst = attn_qk_output_dst(state, vtcm_output, scores, (size_t) page_start, ox, oy_start);
          attn_hmx_compute_output_tiles(tile_dst, qk_act_base + (size_t) ox * act_tile_elems, vtcm_weight_current,
                                        oy_start, oy_end, kp);
          attn_store_qk_scores(state, scores, (size_t) page_start, vtcm_output, oy_start, oy_end, ox, N, valid_xi,
                               q_row_offset);
          last_tile_dst = tile_dst;
          last_tile_cnt = oy_end - oy_start;
        }

        if (has_next_chunk) {
          dma_wait_for_idle();
          if (page_qk) {
            attn_dequant_k_tiles_inplace(vtcm_weight_bufs[next_weight_buf_idx], b, state->k_scale_offset, next_oy_start,
                                         next_oy_end, kp, kv_head, state->n_kv_heads, k_icP);
          }
          current_weight_buf_idx = next_weight_buf_idx;
        }
      }
    }
    if (state->scores_tile && last_tile_dst != NULL && last_tile_cnt > 0) {
      attn_hmx_drain_vtcm_tiles(last_tile_dst, last_tile_cnt);
    }
    return;
  }

  for (int ox = 0; ox < mp; ++ox) {
    int valid_xi = M - ox * 32;
    if (valid_xi > 32) valid_xi = 32;
    if (valid_xi <= 0) break;

    const __fp16 *ox_act_tiles = state->qo_tiles_direct ? (q_ptr + (size_t) ox * act_tile_elems) : vtcm_activation;
    AttnActivationSource act   = {};
    if (!state->qo_tiles_direct) {
      int    roi_width  = K * (int) sizeof(int16_t);
      size_t src_offset = (size_t) ox * 32 * act_src_stride;
      // q_ptr is VTCM-resident whenever the activation region was placed there (grouped-causal prefill), and
      // a short tail block (rows <= 32) lands in this loop: go through the helper so it is read in place
      // instead of being handed to the DMA, which cannot take a VTCM source.
      act = attn_stage_activation(state, &act_desc,
                                  (const __fp16 *) ((const uint8_t *) q_ptr + src_offset * sizeof(int16_t)),
                                  vtcm_activation_raw, roi_width, valid_xi, act_src_stride, pair_packs, 0);
    }

    int qk_prefetched = 0;
    int current_page = 0;
    int current_buf = 0;
    int current_page_start = 0;
    int current_page_valid = 0;
    int current_N = 0;
    int current_np = 0;
    if (M <= 32 && np_chunk >= (state->page_size + 31) / 32 && valid_end > 0 &&
        current_page < state->page_count && current_page * state->page_size < valid_end) {
      current_page_start = current_page * state->page_size;
      current_page_valid = valid_end - current_page_start;
      if (current_page_valid > state->page_size) current_page_valid = state->page_size;
      if (state->async_push != NULL && current_page_start + current_page_valid > state->async_push_seq_begin) {
        sync_attention_wait_async_push(state);
      }
      current_N = (current_page_valid + 31) & ~31;
      current_np = current_N / 32;
      attn_hmx_start_weight_dma(weight_descs[current_buf], state->pastKPages[current_page],
                                vtcm_weight_bufs[current_buf], 0, current_np, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256,
                                kv_head, state->n_kv_heads, k_icP, current_np, 0,
                                attn_page_quant_k(state, current_page));
      qk_prefetched = current_np > 0;
    }

    if (!state->qo_tiles_direct) {
      if (act.from_staging) {
        attn_transform_activation_hmx(vtcm_activation, vtcm_activation_raw, valid_xi, pair_packs, kp);
      } else {
        attn_transform_activation_hmx_strided(vtcm_activation, act.src, act.row_stride, valid_xi, pair_packs, kp,
                                              act.aligned);
      }
    }

    if (qk_prefetched) {
      const __fp16 *last_tile_dst = NULL;
      int           last_tile_cnt = 0;
      while (current_np > 0) {
        dma_wait_for_idle();

        int next_page = current_page + 1;
        int next_buf = 1 - current_buf;
        int has_next_page = 0;
        int next_page_valid = 0;
        int next_np = 0;
        if (next_page < state->page_count && next_page * state->page_size < valid_end) {
          int next_page_start = next_page * state->page_size;
          next_page_valid = valid_end - next_page_start;
          if (next_page_valid > state->page_size) next_page_valid = state->page_size;
          if (next_page_valid > 0) {
            if (state->async_push != NULL && next_page_start + next_page_valid > state->async_push_seq_begin) {
              sync_attention_wait_async_push(state);
            }
            int next_N = (next_page_valid + 31) & ~31;
            next_np = next_N / 32;
            attn_prepare_weight_dma_descs(nullptr, weight_descs[next_buf], state->pastKPages[next_page],
                                          vtcm_weight_bufs[next_buf], 0, next_np, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256,
                                          kv_head, state->n_kv_heads, k_icP, next_np,
                                          attn_page_quant_k(state, next_page));
            dmstart((dma_desc_1d_t*)&weight_descs[next_buf][0]);
            has_next_page = 1;
          }
        }

        __fp16* vtcm_weight_current = vtcm_weight_bufs[current_buf];
        if (attn_page_quant_k(state, current_page)) {
          attn_dequant_k_tiles_inplace(vtcm_weight_current, state->pastKPages[current_page], state->k_scale_offset, 0,
                                       current_np, kp, kv_head, state->n_kv_heads, k_icP);
        }
        __fp16 *dst_tiles = attn_qk_output_dst(state, vtcm_output, scores, (size_t) current_page_start, ox, 0);
        attn_hmx_compute_output_tiles(dst_tiles, ox_act_tiles, vtcm_weight_current, 0, current_np, kp);
        // Must honour state->scores_fp16 like the other score stores: a grouped-causal prefill block
        // reaches this M<=32 path when rows <= 32 (a chunk whose page-fast clamp shrinks group_q_rows,
        // or a very short qo_len), and its softmax then reads those scores as fp16 -- an fp32 store here
        // would be read back at the wrong stride. Latent today: no tested prompt reaches it (checked with
        // a one-shot FARF on zh700 / prompt1024), so this is consistency by inspection.
        attn_store_qk_scores(state, scores, (size_t) current_page_start, vtcm_output, 0, current_np, ox, current_N,
                             valid_xi, q_row_offset);
        last_tile_dst = dst_tiles;
        last_tile_cnt = current_np;

        if (!has_next_page) {
          break;
        }
        current_page = next_page;
        current_page_start = current_page * state->page_size;
        current_page_valid = next_page_valid;
        current_N = (current_page_valid + 31) & ~31;
        current_np = next_np;
        current_buf = next_buf;
      }
      if (state->scores_tile && last_tile_dst != NULL && last_tile_cnt > 0) {
        attn_hmx_drain_vtcm_tiles(last_tile_dst, last_tile_cnt);
      }
      continue;
    }
    if (M <= 32 && np_chunk >= (state->page_size + 31) / 32) {
      continue;
    }

    __fp16 *last_tile_dst = NULL;
    int     last_tile_cnt = 0;
    for (int page = 0; page < state->page_count; ++page) {
      int page_start = page * state->page_size;
      if (page_start >= valid_end) break;
      int page_valid = valid_end - page_start;
      if (page_valid > state->page_size) page_valid = state->page_size;
      if (page_valid <= 0) continue;
      if (state->async_push != NULL && page_start + page_valid > state->async_push_seq_begin) {
        sync_attention_wait_async_push(state);
      }

      int N = (page_valid + 31) & ~31;
      int np = N / 32;
      const uint8_t* b = state->pastKPages[page];
      const int      page_qk                = attn_page_quant_k(state, page);
      int current_weight_buf_idx = 0;
      if (np > 0) {
        int first_oy_end = np_chunk;
        if (first_oy_end > np) first_oy_end = np;
        attn_hmx_start_weight_dma(weight_descs[current_weight_buf_idx], b, vtcm_weight_bufs[current_weight_buf_idx], 0,
                                  first_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, kv_head, state->n_kv_heads,
                                  k_icP, np, 1, page_qk);
        if (page_qk) {
          attn_dequant_k_tiles_inplace(vtcm_weight_bufs[current_weight_buf_idx], b, state->k_scale_offset, 0,
                                       first_oy_end, kp, kv_head, state->n_kv_heads, k_icP);
        }
      }

      for (int oy_start = 0; oy_start < np; oy_start += np_chunk) {
        int oy_end = oy_start + np_chunk;
        if (oy_end > np) oy_end = np;
        __fp16* vtcm_weight_current = vtcm_weight_bufs[current_weight_buf_idx];
        int next_oy_start = oy_start + np_chunk;
        int next_weight_buf_idx = 1 - current_weight_buf_idx;
        bool has_next_chunk = next_oy_start < np;
        int     next_oy_end         = 0;
        if (has_next_chunk) {
          next_oy_end = next_oy_start + np_chunk;
          if (next_oy_end > np) next_oy_end = np;
          attn_hmx_start_weight_dma(weight_descs[next_weight_buf_idx], b, vtcm_weight_bufs[next_weight_buf_idx],
                                    next_oy_start, next_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, kv_head,
                                    state->n_kv_heads, k_icP, np, 0, page_qk);
        }

        __fp16 *tile_dst = attn_qk_output_dst(state, vtcm_output, scores, (size_t) page_start, ox, oy_start);
        attn_hmx_compute_output_tiles(tile_dst, ox_act_tiles, vtcm_weight_current, oy_start, oy_end, kp);
        attn_store_qk_scores(state, scores, (size_t) page_start, vtcm_output, oy_start, oy_end, ox, N, valid_xi,
                             q_row_offset);
        last_tile_dst = tile_dst;
        last_tile_cnt = oy_end - oy_start;
        if (has_next_chunk) {
          dma_wait_for_idle();
          if (page_qk) {
            attn_dequant_k_tiles_inplace(vtcm_weight_bufs[next_weight_buf_idx], b, state->k_scale_offset, next_oy_start,
                                         next_oy_end, kp, kv_head, state->n_kv_heads, k_icP);
          }
          current_weight_buf_idx = next_weight_buf_idx;
        }
      }
    }
    if (state->scores_tile && last_tile_dst != NULL && last_tile_cnt > 0) {
      attn_hmx_drain_vtcm_tiles(last_tile_dst, last_tile_cnt);
    }
  }

}

// ATTN_SCORES_TILE: the SV activation (P) is already in the HMX tile layout, laid out tile-major as
// (ox, oy) -- exactly the order attn_hmx_load_k_tiles walks for a fixed ox -- so SV reads it in place and
// there is nothing to stage or transform. P is written over S, so it lives wherever the scores live,
// which in tile mode is always VTCM (scores_tile is conditioned on the score region being placed there).
// Reading it in place is also the only correct option: user DMA cannot take a VTCM source.
//
// Returns the base to read tile (ox, k) from as `base + (ox * (*kp_stride) + k) * 1024`.
static inline const __fp16 *attn_sv_tile_activation(const SyncAttentionTaskState *state, const __fp16 *p_tiles,
                                                    int page_start, int *kp_stride) {
  *kp_stride = (int) (state->N_padded / 32);  // one M-tile's tiles are np_total apart
  return p_tiles + ((size_t) page_start / 32) * 1024;
}

void attn_hmx_matmul_pages_sv(const SyncAttentionTaskState* state, __fp16* dst, __fp16* temp_O,
                                     const __fp16* linear_S, int rows, int output_stride, int row_offset, int kv_head,
                                     int valid_end) {
  const int np_chunk = ATTN_HMX_KV_BLOCK_TILES;
  const int M = rows;
  const int N = state->K_dim_padded;
  const int max_kp = (state->page_size + 31) / 32;
  const int max_pair_packs = (state->page_size + 63) / 64;
  const int np = N / 32;
  const int mp             = (M + 31) / 32;

  if (max_pair_packs > ATTN_HMX_MAX_PAIR_PACKS || max_kp > ATTN_HMX_MAX_KP) {
    FARF(ERROR, "attn_hmx_matmul_pages_sv overflow: pair_packs=%d kp=%d", max_pair_packs, max_kp);
    sync_attention_zero_packed_output(dst, rows, output_stride, row_offset, N);
    return;
  }

  // All-page fusion: keep every page's V and transformed S resident, then feed all of them into the SAME
  // HMX accumulator per output tile and read it out once. That removes the temp_O round trip and the HVX
  // cross-page accumulate entirely (measured 43 ms/run at pp2048, 13% of attention, bandwidth-bound).
  //
  // It also *shrinks* VTCM: weight is sized per page (np * 32 * kp_page * 32) instead of double-buffered
  // over the whole KV extent (2 * np_chunk * 32 * max_kp * 32), which at seq 2048 is 512 KB against 2 MB.
  //
  // M > 32 adds the ox dimension: each M-tile accumulates all pages independently, so the store happens
  // per ox. Decode keeps mp == 1 and behaves exactly as before.
  if (valid_end > 0 && valid_end <= ATTN_FIXED_WORKSPACE_KV && np <= ATTN_HMX_KV_BLOCK_TILES) {
    int fused_pages = (valid_end + state->page_size - 1) / state->page_size;
    if (fused_pages > state->page_count) fused_pages = state->page_count;
    // With only one or two pages the cross-page accumulate it removes is cheap, while its preload loop
    // waits on each page's weight DMA in turn -- the path below overlaps those with compute instead and
    // wins. Measured at pp512 (2 pages): fusing cost -1.4%, while pp1024 (4) gained 1.8% and pp2048 (8)
    // gained 6.4%. M<=32 (decode) always fuses: there the accumulate is the whole point.
    // The tile path must fuse: it is the only SV branch taught to read a tile-layout P, and the
    // per-page preload it waits on is just a DMA there, not a DMA plus a transform.
    const int fuse_min_pages = (M > 32 && !state->scores_tile) ? 3 : 1;
    if (fused_pages >= fuse_min_pages && fused_pages <= ATTN_HMX_MAX_FUSED_PAGES) {
      uint8_t *vtcm_ptr     = state->kernel_vtcm_base;
      __fp16* vtcm_weights = (__fp16*)vtcm_seq_alloc(&vtcm_ptr,
                                                     (size_t)fused_pages * np * 32 * max_kp * 32 * sizeof(int16_t));
      // The raw staging and the per-page tile copies only exist to feed the row-major transform below.
      // Tile mode reads P in place out of VTCM, so it needs neither -- and skipping them matters, because
      // the per-page copy scales with fused_pages and would otherwise reserve VTCM that is never touched.
      __fp16  *vtcm_activation_raw =
        state->scores_tile ?
          NULL :
          (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, (size_t) mp * max_pair_packs * 32 * 64 * sizeof(int16_t));
      __fp16 *vtcm_activations =
        state->scores_tile ?
          NULL :
          (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, (size_t) fused_pages * mp * max_kp * 32 * 32 * sizeof(int16_t));
      __fp16 *vtcm_output =
        state->qo_tiles_direct ? NULL : (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, 32 * 32 * np_chunk * sizeof(int16_t));
      __fp16* vtcm_scales = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 256);

      hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
      hmx_set_output_scales(vtcm_scales);

      _Alignas(64) dma_desc_2d_t act_desc;

      union {
        _Alignas(64) dma_desc_2d_t d2d[ATTN_HMX_MAX_WEIGHT_DESCS];
        _Alignas(64) dma_desc_1d_t d1d[ATTN_HMX_MAX_FUSED_PAGES * ATTN_HMX_KV_BLOCK_TILES];
      } weight_descs_u;

      dma_desc_2d_t *weight_descs = weight_descs_u.d2d;
      int            page_kp[ATTN_HMX_MAX_FUSED_PAGES];
      // Where each page's activation tiles ended up and the tile stride between M-tiles there: the tile
      // path may read P in place (stride N_padded/32) instead of from a per-page copy.
      const __fp16  *page_act_base[ATTN_HMX_MAX_FUSED_PAGES];
      int            page_act_stride[ATTN_HMX_MAX_FUSED_PAGES];

      if (state->scores_tile && state->page_size <= ATTN_HMX_KV_BLOCK) {
        // Build per-page 1D V-weight DMA descriptors. For quantized V with >= 2 pages, overlap page p+1's
        // V-DMA with page p's in-place HVX dequantization so the queue thread does not stall serially.
        // For FP16 V (no dequant), chain all pages into a single dmstart + dmwait.
        dma_desc_1d_t *v_descs    = weight_descs_u.d1d;
        int            v_desc_cnt = 0;
        int            page_desc_beg[ATTN_HMX_MAX_FUSED_PAGES];
        int            page_desc_end[ATTN_HMX_MAX_FUSED_PAGES];
        int            any_quant_v = 0;
        for (int page = 0; page < fused_pages; ++page) {
          page_desc_beg[page] = v_desc_cnt;
          int page_start      = page * state->page_size;
          int page_valid      = valid_end - page_start;
          if (page_valid > state->page_size) {
            page_valid = state->page_size;
          }
          if (page_valid <= 0) {
            page_kp[page]       = 0;
            page_desc_end[page] = v_desc_cnt;
            continue;
          }
          const int      page_qv      = attn_page_quant_v(state, page);
          const uint32_t v_tile_bytes = page_qv ? 1024u : 2048u;
          if (page_qv) {
            any_quant_v = 1;
          }
          int K                      = page_valid;
          int kp                     = (K + 31) / 32;
          page_kp[page]              = kp;
          page_act_base[page]        = attn_sv_tile_activation(state, linear_S, page_start, &page_act_stride[page]);
          const uint8_t *b_u8        = state->pastVPages[page];
          __fp16        *page_weight = vtcm_weights + (size_t) page * np * 32 * max_kp * 32;
          if (kp == ATTN_HMX_KV_BLOCK_TILES) {
            const uint8_t *src = b_u8 + attn_hmx_v_tile_index(0, 0, kv_head, state->n_kv_heads, np) * v_tile_bytes;
            dma_desc_1d_t *d   = &v_descs[v_desc_cnt++];
            d->next            = 0;
            d->dstate_order_bypass_type_length = 0;
            d->type                            = DMA_DESC_TYPE_1D;
            d->src_bypass                      = 0;
            d->dst_bypass                      = 1;
            d->ordered                         = 1;
            d->dstate                          = DMA_DESC_DSTATE_PENDING;
            d->length                          = (uint32_t) ((size_t) np * (size_t) kp * v_tile_bytes);
            d->src                             = (uint32_t) src;
            d->dst                             = (uint32_t) page_weight;
          } else {
            for (int oy = 0; oy < np; ++oy) {
              const uint8_t *src = b_u8 + attn_hmx_v_tile_index(oy, 0, kv_head, state->n_kv_heads, np) * v_tile_bytes;
              dma_desc_1d_t *d   = &v_descs[v_desc_cnt++];
              d->next            = 0;
              d->dstate_order_bypass_type_length = 0;
              d->type                            = DMA_DESC_TYPE_1D;
              d->src_bypass                      = 0;
              d->dst_bypass                      = 1;
              d->ordered                         = 1;
              d->dstate                          = DMA_DESC_DSTATE_PENDING;
              d->length                          = (uint32_t) ((size_t) kp * v_tile_bytes);
              d->src                             = (uint32_t) src;
              d->dst = (uint32_t) ((uint8_t *) page_weight + (size_t) oy * (size_t) kp * v_tile_bytes);
            }
          }
          page_desc_end[page] = v_desc_cnt;
        }
        if (v_desc_cnt > 0) {
          if (any_quant_v && fused_pages >= 2) {
            for (int page = 0; page < fused_pages; ++page) {
              for (int di = page_desc_beg[page]; di < page_desc_end[page] - 1; ++di) {
                v_descs[di].next = (uint32_t) &v_descs[di + 1];
              }
            }
            const size_t total_desc_bytes = (size_t) v_desc_cnt * sizeof(dma_desc_1d_t);
            for (size_t off = 0; off < total_desc_bytes; off += 64) {
              asm volatile("release(%0):at" : : "r"((uint8_t *) v_descs + off));
            }
            int first_page = -1;
            for (int page = 0; page < fused_pages; ++page) {
              if (page_desc_beg[page] < page_desc_end[page]) {
                first_page = page;
                break;
              }
            }
            if (first_page >= 0) {
              dma_wait_for_idle();
              dmstart(&v_descs[page_desc_beg[first_page]]);
              int cur_p = first_page;
              while (cur_p >= 0) {
                dma_wait_for_idle();
                int nxt_p = -1;
                for (int p = cur_p + 1; p < fused_pages; ++p) {
                  if (page_desc_beg[p] < page_desc_end[p]) {
                    nxt_p = p;
                    break;
                  }
                }
                if (nxt_p >= 0) {
                  dmstart(&v_descs[page_desc_beg[nxt_p]]);
                }
                if (page_kp[cur_p] > 0 && attn_page_quant_v(state, cur_p)) {
                  __fp16 *page_weight = vtcm_weights + (size_t) cur_p * np * 32 * max_kp * 32;
                  attn_dequant_v_tiles_inplace(page_weight, state->pastVPages[cur_p], state->v_scale_offset, 0, np,
                                               page_kp[cur_p], kv_head, state->n_kv_heads);
                }
                cur_p = nxt_p;
              }
            }
          } else {
            for (int di = 0; di < v_desc_cnt - 1; ++di) {
              v_descs[di].next = (uint32_t) &v_descs[di + 1];
            }
            const size_t total_desc_bytes = (size_t) v_desc_cnt * sizeof(dma_desc_1d_t);
            for (size_t off = 0; off < total_desc_bytes; off += 64) {
              asm volatile("release(%0):at" : : "r"((uint8_t *) v_descs + off));
            }
            dma_wait_for_idle();
            dmstart(&v_descs[0]);
            dma_wait_for_idle();
            if (any_quant_v) {
              for (int page = 0; page < fused_pages; ++page) {
                if (page_kp[page] <= 0 || !attn_page_quant_v(state, page)) {
                  continue;
                }
                __fp16 *page_weight = vtcm_weights + (size_t) page * np * 32 * max_kp * 32;
                attn_dequant_v_tiles_inplace(page_weight, state->pastVPages[page], state->v_scale_offset, 0, np,
                                             page_kp[page], kv_head, state->n_kv_heads);
              }
            }
          }
        }
      } else {
        for (int page = 0; page < fused_pages; ++page) {
          int page_start = page * state->page_size;
          int page_valid = valid_end - page_start;
          if (page_valid > state->page_size) {
            page_valid = state->page_size;
          }
          if (page_valid <= 0) {
            page_kp[page] = 0;
            continue;
          }
          int K          = page_valid;
          int kp         = (K + 31) / 32;
          int pair_packs = (K + 63) / 64;
          page_kp[page]  = kp;

          __fp16        *page_activation = vtcm_activations + (size_t) page * mp * max_kp * 1024;
          const uint8_t *b               = state->pastVPages[page];
          __fp16        *page_weight     = vtcm_weights + (size_t) page * np * 32 * max_kp * 32;

          const int page_qv = attn_page_quant_v(state, page);
          if (state->scores_tile) {
            // P is already in tile layout and VTCM-resident: read it in place, nothing to stage or transform.
            page_act_base[page] = attn_sv_tile_activation(state, linear_S, page_start, &page_act_stride[page]);
            attn_hmx_start_weight_dma(weight_descs, b, page_weight, 0, np, kp, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256,
                                      kv_head, state->n_kv_heads, max_kp, np, 1, page_qv);
            if (page_qv) {
              attn_dequant_v_tiles_inplace(page_weight, b, state->v_scale_offset, 0, np, kp, kv_head,
                                           state->n_kv_heads);
            }
            continue;
          }
          page_act_base[page]   = page_activation;
          page_act_stride[page] = max_kp;

          int                  roi_width = K * (int) sizeof(int16_t);
          AttnActivationSource act = attn_stage_activation(state, &act_desc, linear_S + page_start, vtcm_activation_raw,
                                                           roi_width, M, state->N_padded, pair_packs, 1);
          attn_hmx_start_weight_dma(weight_descs, b, page_weight, 0, np, kp, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, kv_head,
                                    state->n_kv_heads, max_kp, np, 0, page_qv);
          for (int ox = 0; ox < mp; ++ox) {
            int valid_xi = M - ox * 32;
            if (valid_xi > 32) {
              valid_xi = 32;
            }
            if (valid_xi <= 0) {
              break;
            }
            attn_transform_activation_hmx_strided(page_activation + (size_t) ox * max_kp * 1024,
                                                  attn_activation_tile(&act, ox, pair_packs), act.row_stride, valid_xi,
                                                  pair_packs, kp, act.aligned);
          }
          dma_wait_for_idle();
          if (page_qv) {
            attn_dequant_v_tiles_inplace(page_weight, b, state->v_scale_offset, 0, np, kp, kv_head, state->n_kv_heads);
          }
        }
      }

      if (state->qo_tiles_direct) {
        // Write HMX output tiles directly into dst (VTCM temp_O) with zero HVX unpack or mid-loop
        // HMX drains on the single-threaded hmx_queue; workers unpack to state->O in parallel.
        for (int ox = 0; ox < mp; ++ox) {
          for (int oy = 0; oy < np; ++oy) {
            __fp16 *vtcm_dst = dst + ((size_t) ox * np + oy) * 1024;
            for (int page = 0; page < fused_pages; ++page) {
              int kp = page_kp[page];
              if (kp <= 0) {
                continue;
              }
              __fp16 *page_weight = vtcm_weights + (size_t) page * np * 32 * max_kp * 32;
              int     oy_offset   = oy * 16 * kp;
              attn_hmx_load_k_tiles(page_act_base[page] + (size_t) ox * page_act_stride[page] * 1024,
                                    page_weight + oy_offset * 64, kp);
            }
            hmx_consume_accumulator_fp16(vtcm_dst);
          }
        }
        if (mp > 0 && np > 0) {
          attn_hmx_drain_vtcm_tiles(dst + (size_t) (mp - 1) * np * 1024, np);
        }
        return;
      }

      for (int ox = 0; ox < mp; ++ox) {
        int valid_xi = M - ox * 32;
        if (valid_xi > 32) {
          valid_xi = 32;
        }
        if (valid_xi <= 0) {
          break;
        }
        for (int oy = 0; oy < np; ++oy) {
          __fp16 *vtcm_dst = vtcm_output + oy * 1024;
          for (int page = 0; page < fused_pages; ++page) {
            int kp = page_kp[page];
            if (kp <= 0) {
              continue;
            }
            __fp16 *page_weight = vtcm_weights + (size_t) page * np * 32 * max_kp * 32;
            int     oy_offset   = oy * 16 * kp;
            attn_hmx_load_k_tiles(page_act_base[page] + (size_t) ox * page_act_stride[page] * 1024,
                                  page_weight + oy_offset * 64, kp);
          }
          hmx_consume_accumulator_fp16(vtcm_dst);
        }
        attn_store_output_packed_fp16((uint8_t *) dst, vtcm_output, 0, np, ox, M, valid_xi, output_stride, row_offset);
      }
      return;
    }
  }

  // Everything below reads P as row-major; the fused branch above is the only SV path taught to read the
  // tile layout. scores_tile always reaches it today -- its fuse_min_pages is 1, and valid_end <= 2048
  // with the host's page_size of 256 caps fused_pages at 8. But page_size arrives from the host at
  // runtime, so a smaller one would push fused_pages past that cap and land here, where the tile-layout
  // P would be read as rows and produce wrong output with no other symptom.
  if (state->scores_tile) {
    FARF(ERROR, "attn_hmx_matmul_pages_sv: tile-layout P on the row-major path (valid_end=%d page_size=%d)", valid_end,
         state->page_size);
    sync_attention_zero_packed_output(dst, rows, output_stride, row_offset, N);
    return;
  }

  uint8_t     *vtcm_ptr            = state->kernel_vtcm_base;
  __fp16* vtcm_weight = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 2 * (size_t)np_chunk * 32 * max_kp * 32 * sizeof(int16_t));
  // Raw staging sized for all mp M-tiles so a page's S rows load with ONE DMA transfer.
  const size_t sv_raw_tile_elems = (size_t) max_pair_packs * 32 * 64;
  __fp16 *vtcm_activation_raw = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, (size_t) mp * sv_raw_tile_elems * sizeof(int16_t));
  // Plan(a) V-reuse: for M>32 keep all mp transformed S (softmax) M-tiles resident
  // so each page's V is read ONCE and reused across every M-tile (vs re-reading V
  // per M-tile). mp==1 for the M<=32 paths.
  const size_t sv_act_tile_elems   = (size_t) max_kp * 32 * 32;
  __fp16 *vtcm_activation = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, (size_t) mp * sv_act_tile_elems * sizeof(int16_t));
  __fp16* vtcm_output = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 32 * 32 * np_chunk * sizeof(int16_t));
  __fp16* vtcm_scales = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 256);

  hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
  hmx_set_output_scales(vtcm_scales);

  _Alignas(64) dma_desc_2d_t act_desc;
  _Alignas(64) dma_desc_2d_t weight_descs[2][ATTN_HMX_MAX_WEIGHT_DESCS];
  size_t weight_buf_elems = (size_t)np_chunk * 32 * max_kp * 32;
  __fp16* vtcm_weight_bufs[2] = {vtcm_weight, vtcm_weight + weight_buf_elems};
  int wrote_output = 0;

  if (M > 32 && valid_end <= ATTN_HMX_KV_BLOCK && N <= ATTN_HMX_KV_BLOCK) {
    for (int page = 0; page < state->page_count; ++page) {
      int page_start = page * state->page_size;
      if (page_start >= valid_end) break;
      int page_valid = valid_end - page_start;
      if (page_valid > state->page_size) page_valid = state->page_size;
      if (page_valid <= 0) continue;

      int K = page_valid;
      int kp = (K + 31) / 32;
      int pair_packs = (K + 63) / 64;
      const uint8_t* b = state->pastVPages[page];
      int accum_page = wrote_output;
      uint8_t* out_ptr = accum_page ? (uint8_t*)temp_O : (uint8_t*)dst;
      int out_stride = accum_page ? 0 : output_stride;
      int out_row_offset = accum_page ? 0 : row_offset;

      const int page_qv = attn_page_quant_v(state, page);
      attn_hmx_start_weight_dma(weight_descs[0], b, vtcm_weight_bufs[0], 0, np, kp, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256,
                                kv_head, state->n_kv_heads, max_kp, np, 1, page_qv);
      if (page_qv) {
        attn_dequant_v_tiles_inplace(vtcm_weight_bufs[0], b, state->v_scale_offset, 0, np, kp, kv_head,
                                     state->n_kv_heads);
      }

      // All mp S M-tiles in ONE DMA (per-transfer latency, not bytes, dominates the DMA wait).
      AttnActivationSource act = attn_stage_activation(state, &act_desc, linear_S + page_start, vtcm_activation_raw,
                                                       K * (int) sizeof(int16_t), M, state->N_padded, pair_packs, 1);

      for (int ox = 0; ox < (M + 31) / 32; ++ox) {
        int valid_xi = M - ox * 32;
        if (valid_xi > 32) valid_xi = 32;
        if (valid_xi <= 0) break;

        attn_transform_activation_hmx_strided(vtcm_activation, attn_activation_tile(&act, ox, pair_packs),
                                              act.row_stride, valid_xi, pair_packs, kp, act.aligned);

        attn_hmx_compute_output_tiles(vtcm_output, vtcm_activation, vtcm_weight_bufs[0], 0, np, kp);
        attn_store_output_packed_fp16(out_ptr, vtcm_output, 0, np, ox, M, valid_xi, out_stride, out_row_offset);
      }

      if (accum_page) {
        sync_attention_accumulate_packed_output(dst, temp_O, rows, output_stride, row_offset, N);
      } else {
        wrote_output = 1;
      }
    }

    if (!wrote_output) {
      sync_attention_zero_packed_output(dst, rows, output_stride, row_offset, N);
    }
    return;
  }

  // Cross-page double buffering (mirrors the QK path): a page's V is fetched while the previous page's
  // S-transform / HMX / store run, instead of the old synchronous per-page fetch.
  if (state->page_size <= ATTN_HMX_KV_BLOCK && np > 0 && np <= np_chunk) {
    AttnPageSpan cur;
    AttnPageSpan nxt;
    int          cur_buf = 0;
    int          have    = attn_next_page_span(state, valid_end, 0, &cur);
    if (have) {
      attn_hmx_start_weight_dma(weight_descs[cur_buf], state->pastVPages[cur.page], vtcm_weight_bufs[cur_buf], 0, np,
                                (cur.valid + 31) / 32, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, kv_head, state->n_kv_heads,
                                max_kp, np, 0, attn_page_quant_v(state, cur.page));
    }
    while (have) {
      const int K              = cur.valid;
      const int kp             = (K + 31) / 32;
      const int pair_packs     = (K + 63) / 64;
      const int accum_page     = wrote_output;
      uint8_t  *out_ptr        = accum_page ? (uint8_t *) temp_O : (uint8_t *) dst;
      const int out_stride     = accum_page ? 0 : output_stride;
      const int out_row_offset = accum_page ? 0 : row_offset;

      // Loading S also waits out this page's V DMA (attn_hmx_load_activation_dma drains the engine). When S
      // is VTCM-resident there is no DMA to drain here, so wait for the weight DMA explicitly instead.
      AttnActivationSource act = attn_stage_activation(state, &act_desc, linear_S + cur.start, vtcm_activation_raw,
                                                       K * (int) sizeof(int16_t), M, state->N_padded, pair_packs, 1);
      if (state->activation_in_vtcm) {
        attn_wait_weight_dma();
      }

      const int nxt_buf   = 1 - cur_buf;
      const int have_next = attn_next_page_span(state, valid_end, cur.page + 1, &nxt);
      if (have_next) {
        attn_hmx_start_weight_dma(weight_descs[nxt_buf], state->pastVPages[nxt.page], vtcm_weight_bufs[nxt_buf], 0, np,
                                  (nxt.valid + 31) / 32, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, kv_head, state->n_kv_heads,
                                  max_kp, np, 0, attn_page_quant_v(state, nxt.page));
      }
      if (attn_page_quant_v(state, cur.page)) {
        attn_dequant_v_tiles_inplace(vtcm_weight_bufs[cur_buf], state->pastVPages[cur.page], state->v_scale_offset, 0,
                                     np, kp, kv_head, state->n_kv_heads);
      }

      for (int ox = 0; ox < mp; ++ox) {
        int valid_xi = M - ox * 32;
        if (valid_xi > 32) {
          valid_xi = 32;
        }
        if (valid_xi <= 0) {
          break;
        }
        attn_transform_activation_hmx_strided(vtcm_activation + (size_t) ox * sv_act_tile_elems,
                                              attn_activation_tile(&act, ox, pair_packs), act.row_stride, valid_xi,
                                              pair_packs, kp, act.aligned);
        attn_hmx_compute_output_tiles(vtcm_output, vtcm_activation + (size_t) ox * sv_act_tile_elems,
                                      vtcm_weight_bufs[cur_buf], 0, np, kp);
        attn_store_output_packed_fp16(out_ptr, vtcm_output, 0, np, ox, M, valid_xi, out_stride, out_row_offset);
      }

      if (accum_page) {
        sync_attention_accumulate_packed_output(dst, temp_O, rows, output_stride, row_offset, N);
      } else {
        wrote_output = 1;
      }

      cur     = nxt;
      cur_buf = nxt_buf;
      have    = have_next;
    }

    if (!wrote_output) {
      sync_attention_zero_packed_output(dst, rows, output_stride, row_offset, N);
    }
    return;
  }

  for (int page = 0; page < state->page_count; ++page) {
    int page_start = page * state->page_size;
    if (page_start >= valid_end) break;
    int page_valid = valid_end - page_start;
    if (page_valid > state->page_size) page_valid = state->page_size;
    if (page_valid <= 0) continue;

    int K = page_valid;
    int kp = (K + 31) / 32;
    int pair_packs = (K + 63) / 64;
    const uint8_t* b = state->pastVPages[page];
    int accum_page = wrote_output;
    uint8_t       *out_ptr        = accum_page ? (uint8_t *) temp_O : (uint8_t *) dst;
    int            out_stride     = accum_page ? 0 : output_stride;
    int            out_row_offset = accum_page ? 0 : row_offset;

    // Plan(a) V-reuse: preload + transform all mp S M-tiles for this page so each
    // V chunk is read ONCE and reused across every M-tile (ox inner), instead of
    // re-reading the whole page's V per M-tile. Stage via attn_stage_activation so
    // VTCM-resident linear_S never hands a VTCM source address to User DMA.
    const AttnActivationSource s_act =
      attn_stage_activation(state, &act_desc, linear_S + page_start, vtcm_activation_raw, K * (int) sizeof(int16_t), M,
                            state->N_padded, pair_packs, 1);
    for (int ox = 0; ox < mp; ++ox) {
      int valid_xi = M - ox * 32;
      if (valid_xi > 32) valid_xi = 32;
      if (valid_xi <= 0) {
        break;
      }
      attn_transform_activation_hmx_strided(vtcm_activation + (size_t) ox * sv_act_tile_elems,
                                            attn_activation_tile(&s_act, ox, pair_packs), valid_xi, pair_packs, kp,
                                            s_act.row_stride, s_act.aligned);
    }

    const int page_qv                = attn_page_quant_v(state, page);
    int current_weight_buf_idx = 0;
    if (np > 0) {
      int first_oy_end = np_chunk;
      if (first_oy_end > np) {
        first_oy_end = np;
      }
      attn_hmx_start_weight_dma(weight_descs[current_weight_buf_idx], b, vtcm_weight_bufs[current_weight_buf_idx], 0,
                                first_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, kv_head, state->n_kv_heads, max_kp,
                                np, 1, page_qv);
      if (page_qv) {
        attn_dequant_v_tiles_inplace(vtcm_weight_bufs[current_weight_buf_idx], b, state->v_scale_offset, 0,
                                     first_oy_end, kp, kv_head, state->n_kv_heads);
      }
    }

    for (int oy_start = 0; oy_start < np; oy_start += np_chunk) {
      int oy_end = oy_start + np_chunk;
      if (oy_end > np) {
        oy_end = np;
      }
      __fp16 *vtcm_weight_current = vtcm_weight_bufs[current_weight_buf_idx];
      int     next_oy_start       = oy_start + np_chunk;
      int     next_weight_buf_idx = 1 - current_weight_buf_idx;
      bool    has_next_chunk      = next_oy_start < np;
      int     next_oy_end         = 0;
      if (has_next_chunk) {
        next_oy_end = next_oy_start + np_chunk;
        if (next_oy_end > np) {
          next_oy_end = np;
        }
        attn_hmx_start_weight_dma(weight_descs[next_weight_buf_idx], b, vtcm_weight_bufs[next_weight_buf_idx],
                                  next_oy_start, next_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, kv_head,
                                  state->n_kv_heads, max_kp, np, 0, page_qv);
      }

      for (int ox = 0; ox < mp; ++ox) {
        int valid_xi = M - ox * 32;
        if (valid_xi > 32) {
          valid_xi = 32;
        }
        if (valid_xi <= 0) {
          break;
        }
        attn_hmx_compute_output_tiles(vtcm_output, vtcm_activation + (size_t) ox * sv_act_tile_elems,
                                      vtcm_weight_current, oy_start, oy_end, kp);
        attn_store_output_packed_fp16(out_ptr, vtcm_output, oy_start, oy_end, ox, M, valid_xi, out_stride,
                                      out_row_offset);
      }

      if (has_next_chunk) {
        dma_wait_for_idle();
        if (page_qv) {
          attn_dequant_v_tiles_inplace(vtcm_weight_bufs[next_weight_buf_idx], b, state->v_scale_offset, next_oy_start,
                                       next_oy_end, kp, kv_head, state->n_kv_heads);
        }
        current_weight_buf_idx = next_weight_buf_idx;
      }
    }

    if (accum_page) {
      sync_attention_accumulate_packed_output(dst, temp_O, rows, output_stride, row_offset, N);
    } else {
      wrote_output = 1;
    }
  }

  if (!wrote_output) {
    sync_attention_zero_packed_output(dst, rows, output_stride, row_offset, N);
  }
}

void attn_hmx_matmul_page_qk_block(const SyncAttentionTaskState* state, float* scores, const __fp16* q_ptr,
                                          int rows, int q_stride, int kv_head, int page_begin, int page_end,
                                          int block_start, int block_valid) {
  const int np_chunk = ATTN_HMX_KV_BLOCK_TILES;
  const int M = rows;
  const int K = state->head_dim;
  const int max_K = state->K_dim_padded;
  const int act_src_stride = q_stride;
  const int mp = (M + 31) / 32;
  const int kp = (K + 31) / 32;
  const int pair_packs = (K + 63) / 64;
  const int k_icP = (max_K + 31) / 32;

  if (page_begin < 0 || page_begin >= state->page_count || page_begin >= page_end || block_valid <= 0) {
    return;
  }
  if (page_end > state->page_count) {
    page_end = state->page_count;
  }
  if (pair_packs > ATTN_HMX_MAX_PAIR_PACKS || kp > ATTN_HMX_MAX_KP) {
    FARF(ERROR, "attn_hmx_matmul_page_qk_block overflow: pair_packs=%d kp=%d", pair_packs, kp);
    return;
  }
  if ((uint32_t) act_src_stride * (uint32_t) sizeof(int16_t) > 65535u) {
    FARF(ERROR, "attn_hmx_matmul_page_qk_block act stride overflow: %d", act_src_stride);
    return;
  }

  uint8_t *vtcm_ptr            = state->kernel_vtcm_base;
  __fp16* vtcm_weight = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 2 * (size_t)np_chunk * 32 * kp * 32 * sizeof(int16_t));
  __fp16* vtcm_activation_raw = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, (size_t)pair_packs * 32 * 64 * sizeof(int16_t));
  __fp16* vtcm_activation = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, kp * 32 * 32 * sizeof(int16_t));
  __fp16* vtcm_output = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 32 * 32 * np_chunk * sizeof(int16_t));
  __fp16* vtcm_scales = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 256);

  hmx_init_column_scales(vtcm_scales, attn_hmx_scale_splat(state->scale));
  hmx_set_output_scales(vtcm_scales);

  _Alignas(64) dma_desc_2d_t act_desc;
  _Alignas(64) dma_desc_2d_t weight_descs[2][ATTN_HMX_MAX_WEIGHT_DESCS];
  size_t weight_buf_elems = (size_t)np_chunk * 32 * kp * 32;
  __fp16* vtcm_weight_bufs[2] = {vtcm_weight, vtcm_weight + weight_buf_elems};

  for (int ox = 0; ox < mp; ++ox) {
    int valid_xi = M - ox * 32;
    if (valid_xi > 32) valid_xi = 32;
    if (valid_xi <= 0) break;

    int roi_width = K * (int)sizeof(int16_t);
    size_t src_offset = (size_t)ox * 32 * act_src_stride;
    attn_hmx_load_activation_dma(&act_desc, (const uint8_t*)q_ptr + src_offset * sizeof(int16_t),
                                 vtcm_activation_raw, roi_width, valid_xi, act_src_stride, pair_packs, 0);

    attn_transform_activation_hmx(vtcm_activation, vtcm_activation_raw, valid_xi, pair_packs, kp);

    for (int page = page_begin; page < page_end; ++page) {
      int page_start = page * state->page_size;
      int block_offset = page_start - block_start;
      if (block_offset < 0 || block_offset >= block_valid) continue;
      int page_valid = block_valid - block_offset;
      if (page_valid > state->page_size) page_valid = state->page_size;
      if (page_valid <= 0) continue;
      if (state->async_push != NULL && page_start + page_valid > state->async_push_seq_begin) {
        sync_attention_wait_async_push(state);
      }

      int N = (page_valid + 31) & ~31;
      int np = N / 32;
      const uint8_t* b = state->pastKPages[page];
      const int      page_qk                = attn_page_quant_k(state, page);
      int current_weight_buf_idx = 0;
      if (np > 0) {
        int first_oy_end = np_chunk;
        if (first_oy_end > np) first_oy_end = np;
        attn_hmx_start_weight_dma(weight_descs[current_weight_buf_idx], b, vtcm_weight_bufs[current_weight_buf_idx], 0,
                                  first_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, kv_head, state->n_kv_heads,
                                  k_icP, np, 1, page_qk);
        if (page_qk) {
          attn_dequant_k_tiles_inplace(vtcm_weight_bufs[current_weight_buf_idx], b, state->k_scale_offset, 0,
                                       first_oy_end, kp, kv_head, state->n_kv_heads, k_icP);
        }
      }

      for (int oy_start = 0; oy_start < np; oy_start += np_chunk) {
        int oy_end = oy_start + np_chunk;
        if (oy_end > np) oy_end = np;
        __fp16* vtcm_weight_current = vtcm_weight_bufs[current_weight_buf_idx];
        int next_oy_start = oy_start + np_chunk;
        int next_weight_buf_idx = 1 - current_weight_buf_idx;
        bool has_next_chunk = next_oy_start < np;
        int     next_oy_end         = 0;
        if (has_next_chunk) {
          next_oy_end = next_oy_start + np_chunk;
          if (next_oy_end > np) next_oy_end = np;
          attn_hmx_start_weight_dma(weight_descs[next_weight_buf_idx], b, vtcm_weight_bufs[next_weight_buf_idx],
                                    next_oy_start, next_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_K_BLOCK256, kv_head,
                                    state->n_kv_heads, k_icP, np, 0, page_qk);
        }

        attn_hmx_compute_output_tiles(vtcm_output, vtcm_activation, vtcm_weight_current, oy_start, oy_end, kp);
        attn_store_output_linear_fp32((uint8_t*)(scores + block_offset), vtcm_output, oy_start, oy_end, ox, N,
                                      valid_xi, state->online_block_size, 0);
        if (has_next_chunk) {
          dma_wait_for_idle();
          if (page_qk) {
            attn_dequant_k_tiles_inplace(vtcm_weight_bufs[next_weight_buf_idx], b, state->k_scale_offset, next_oy_start,
                                         next_oy_end, kp, kv_head, state->n_kv_heads, k_icP);
          }
          current_weight_buf_idx = next_weight_buf_idx;
        }
      }
    }
  }

}

void attn_hmx_matmul_page_sv_block(const SyncAttentionTaskState* state, __fp16* dst, __fp16* page_temp_O,
                                          const __fp16* linear_S, int rows, int kv_head, int page_begin,
                                          int page_end, int block_start, int block_valid) {
  const int np_chunk = ATTN_HMX_KV_BLOCK_TILES;
  const int M = rows;
  const int N = state->K_dim_padded;
  const int max_kp = (state->page_size + 31) / 32;
  const int max_pair_packs = (state->page_size + 63) / 64;
  const int np = N / 32;

  if (page_begin < 0 || page_begin >= state->page_count || page_begin >= page_end || block_valid <= 0) {
    sync_attention_zero_packed_output(dst, rows, rows, 0, N);
    return;
  }
  if (page_end > state->page_count) {
    page_end = state->page_count;
  }
  if (max_pair_packs > ATTN_HMX_MAX_PAIR_PACKS || max_kp > ATTN_HMX_MAX_KP) {
    FARF(ERROR, "attn_hmx_matmul_page_sv_block overflow: pair_packs=%d kp=%d", max_pair_packs, max_kp);
    sync_attention_zero_packed_output(dst, rows, rows, 0, N);
    return;
  }

  uint8_t *vtcm_ptr            = state->kernel_vtcm_base;
  __fp16* vtcm_weight = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 2 * (size_t)np_chunk * 32 * max_kp * 32 * sizeof(int16_t));
  __fp16* vtcm_activation_raw = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, (size_t)max_pair_packs * 32 * 64 * sizeof(int16_t));
  __fp16* vtcm_activation = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, max_kp * 32 * 32 * sizeof(int16_t));
  __fp16* vtcm_output = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 32 * 32 * np_chunk * sizeof(int16_t));
  __fp16* vtcm_scales = (__fp16*)vtcm_seq_alloc(&vtcm_ptr, 256);

  hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
  hmx_set_output_scales(vtcm_scales);

  _Alignas(64) dma_desc_2d_t act_desc;
  _Alignas(64) dma_desc_2d_t weight_descs[2][ATTN_HMX_MAX_WEIGHT_DESCS];
  size_t weight_buf_elems = (size_t)np_chunk * 32 * max_kp * 32;
  __fp16* vtcm_weight_bufs[2] = {vtcm_weight, vtcm_weight + weight_buf_elems};
  int wrote_output = 0;

  for (int page = page_begin; page < page_end; ++page) {
    int page_start = page * state->page_size;
    int block_offset = page_start - block_start;
    if (block_offset < 0 || block_offset >= block_valid) continue;
    int page_valid = block_valid - block_offset;
    if (page_valid > state->page_size) page_valid = state->page_size;
    if (page_valid <= 0) continue;

    int K = page_valid;
    int kp = (K + 31) / 32;
    int pair_packs = (K + 63) / 64;
    const uint8_t* b = state->pastVPages[page];
    int accum_page = wrote_output;

    for (int ox = 0; ox < (M + 31) / 32; ++ox) {
      int valid_xi = M - ox * 32;
      if (valid_xi > 32) valid_xi = 32;
      if (valid_xi <= 0) break;

      int roi_width = K * (int)sizeof(int16_t);
      size_t src_offset = (size_t)ox * 32 * state->online_block_size + block_offset;
      attn_hmx_load_activation_dma(&act_desc, (const uint8_t*)linear_S + src_offset * sizeof(int16_t),
                                   vtcm_activation_raw, roi_width, valid_xi, state->online_block_size,
                                   pair_packs, 0);

      attn_transform_activation_hmx(vtcm_activation, vtcm_activation_raw, valid_xi, pair_packs, kp);

      const int page_qv                = attn_page_quant_v(state, page);
      int current_weight_buf_idx = 0;
      if (np > 0) {
        int first_oy_end = np_chunk;
        if (first_oy_end > np) first_oy_end = np;
        attn_hmx_start_weight_dma(weight_descs[current_weight_buf_idx], b, vtcm_weight_bufs[current_weight_buf_idx], 0,
                                  first_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, kv_head, state->n_kv_heads,
                                  max_kp, np, 1, page_qv);
        if (page_qv) {
          attn_dequant_v_tiles_inplace(vtcm_weight_bufs[current_weight_buf_idx], b, state->v_scale_offset, 0,
                                       first_oy_end, kp, kv_head, state->n_kv_heads);
        }
      }

      uint8_t* out_ptr = accum_page ? (uint8_t*)page_temp_O : (uint8_t*)dst;
      for (int oy_start = 0; oy_start < np; oy_start += np_chunk) {
        int oy_end = oy_start + np_chunk;
        if (oy_end > np) oy_end = np;
        __fp16* vtcm_weight_current = vtcm_weight_bufs[current_weight_buf_idx];
        int next_oy_start = oy_start + np_chunk;
        int next_weight_buf_idx = 1 - current_weight_buf_idx;
        bool has_next_chunk = next_oy_start < np;
        int     next_oy_end         = 0;
        if (has_next_chunk) {
          next_oy_end = next_oy_start + np_chunk;
          if (next_oy_end > np) next_oy_end = np;
          attn_hmx_start_weight_dma(weight_descs[next_weight_buf_idx], b, vtcm_weight_bufs[next_weight_buf_idx],
                                    next_oy_start, next_oy_end, kp, ATTN_HMX_WEIGHT_LAYOUT_V_BLOCK256, kv_head,
                                    state->n_kv_heads, max_kp, np, 0, page_qv);
        }

        attn_hmx_compute_output_tiles(vtcm_output, vtcm_activation, vtcm_weight_current, oy_start, oy_end, kp);
        attn_store_output_packed_fp16(out_ptr, vtcm_output, oy_start, oy_end, ox, M, valid_xi, rows, 0);
        if (has_next_chunk) {
          dma_wait_for_idle();
          if (page_qv) {
            attn_dequant_v_tiles_inplace(vtcm_weight_bufs[next_weight_buf_idx], b, state->v_scale_offset, next_oy_start,
                                         next_oy_end, kp, kv_head, state->n_kv_heads);
          }
          current_weight_buf_idx = next_weight_buf_idx;
        }
      }
    }

    if (accum_page) {
      sync_attention_add_packed_rows(dst, page_temp_O, rows, N);
    } else {
      wrote_output = 1;
    }
  }

  if (!wrote_output) {
    sync_attention_zero_packed_output(dst, rows, rows, 0, N);
  }
}
