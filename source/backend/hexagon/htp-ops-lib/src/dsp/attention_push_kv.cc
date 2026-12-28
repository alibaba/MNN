#include "attention_private.hpp"

static inline void push_k_scalar_rows(const PushKVTaskState* state, int h_kv, int seq_begin, int seq_end);
static inline void push_v_scalar_rows(const PushKVTaskState* state, int h_kv, int seq_begin, int seq_end);
static inline void push_k_hvx_rows(const PushKVTaskState* state, int h_kv, int seq_begin, int seq_end, int worker_index);
static inline void push_v_hvx_rows(const PushKVTaskState* state, int h_kv, int seq_begin, int seq_end);
static inline void push_k_scalar_rows_i8(const PushKVTaskState *state, int h_kv, int seq_begin, int seq_end);
static inline void push_v_scalar_rows_i8(const PushKVTaskState *state, int h_kv, int seq_begin, int seq_end);
static inline void push_k_hvx_rows_i8(const PushKVTaskState *state, int h_kv, int seq_begin, int seq_end,
                                      int worker_index);
static inline void push_v_hvx_rows_i8(const PushKVTaskState *state, int h_kv, int seq_begin, int seq_end);
static inline void push_kv_process_chunk(const PushKVTaskState* state, int chunk_id, int worker_index);
static inline void push_v_clear_seq_tail(const PushKVTaskState* state);
static void push_kv_worker(void* data, int worker_index);

static inline const __fp16* push_v_src_ptr(const PushKVTaskState* state, int h_kv, int local_seq, int dim_base) {
  if (!state->value_c4) {
    return state->V + (size_t)local_seq * state->kv_stride + h_kv * state->head_dim + dim_base;
  }
  const int pack = 64;
  const int channel = h_kv * state->head_dim + dim_base;
  const int token = state->value_token_offset + local_seq;
  return state->V + (size_t)(channel / pack) * state->value_seq_len * pack + (size_t)token * pack + (channel % pack);
}

AEEResult htp_ops_push_kv(uint8_t *pPastK, uint8_t *pPastV, uint8_t *pK, uint8_t *pV, int32_t seq_current,
                          int32_t seq_add, int32_t n_kv_heads, int32_t head_dim, int32_t max_kv_len, int32_t value_c4,
                          int32_t value_token_offset, int32_t value_seq_len, int32_t kv_quant_mode) {
  __fp16 *pastKBase = (__fp16 *)(pPastK);
  __fp16 *pastVBase = (__fp16 *)(pPastV);
  const __fp16 *kBase = (const __fp16 *)(pK);
  const __fp16 *vBase = (const __fp16 *)(pV);

  int K_dim = head_dim;
  int past_kv_len = seq_current;
  int insert_len = seq_add;
  int k_icP = (K_dim + 31) / 32;
  int v_ocP = (K_dim + 31) / 32;
  size_t kv_stride = n_kv_heads * head_dim;
  int seq_chunks = (insert_len + ATTN_HMX_KV_BLOCK - 1) / ATTN_HMX_KV_BLOCK;
  HVX_Vector* k_hvx_scratch = NULL;
  const int   kv_quant_k    = (kv_quant_mode & HTP_ATTN_KV_QUANT_K) ? 1 : 0;
  const int   kv_quant_v    = (kv_quant_mode & HTP_ATTN_KV_QUANT_V) ? 1 : 0;

  int total_tasks = seq_chunks * n_kv_heads;
  int worker_tasks = push_kv_pick_task_count(total_tasks);
  if (past_kv_len > 0 && insert_len <= 64) {
    worker_tasks = 1;
  }
  PushKVTaskState state = {};
  state.pastK = pastKBase;
  state.pastV = pastVBase;
  state.K = kBase;
  state.V = vBase;
  state.past_kv_len = past_kv_len;
  state.insert_len = insert_len;
  state.n_kv_heads = n_kv_heads;
  state.head_dim = head_dim;
  state.k_icP = k_icP;
  state.v_ocP = v_ocP;
  state.seq_chunks = seq_chunks;
  state.kv_stride = kv_stride;
  state.value_c4 = value_c4;
  state.value_token_offset = value_token_offset;
  state.value_seq_len = value_seq_len > 0 ? value_seq_len : insert_len;
  state.kv_quant_k         = kv_quant_k;
  state.kv_quant_v         = kv_quant_v;
  state.k_scale_offset     = kv_quant_k ? htp_attn_k_page_scale_offset(n_kv_heads, head_dim, max_kv_len) : 0;
  state.v_scale_offset     = kv_quant_v ? htp_attn_v_page_scale_offset(n_kv_heads, head_dim, max_kv_len) : 0;
  state.k_hvx_scratch_base = k_hvx_scratch;

  if (seq_add == 1) {
    for (int h_kv = 0; h_kv < n_kv_heads; ++h_kv) {
      if (kv_quant_k) {
        push_k_scalar_rows_i8(&state, h_kv, past_kv_len, past_kv_len + 1);
      } else {
        push_k_scalar_rows(&state, h_kv, past_kv_len, past_kv_len + 1);
      }
      if (kv_quant_v) {
        push_v_scalar_rows_i8(&state, h_kv, past_kv_len, past_kv_len + 1);
      } else {
        push_v_scalar_rows(&state, h_kv, past_kv_len, past_kv_len + 1);
      }
    }
    return 0;
  }

  unsigned int worker_cap = g_max_num_workers > 0 ? g_max_num_workers : 1;
  k_hvx_scratch = (HVX_Vector*)vtcm_manager_reserve_area("attn_push_k_hvx_scratch",
                                                         (size_t)worker_cap * ATTN_HMX_PUSH_K_HVX_SCRATCH_BYTES, 128);
  state.k_hvx_scratch_base = k_hvx_scratch;

  if (worker_tasks <= 1) {
    for (int chunk_id = 0; chunk_id < total_tasks; ++chunk_id) {
      push_kv_process_chunk(&state, chunk_id, 0);
    }
    push_v_clear_seq_tail(&state);
    return 0;
  }

  worker_pool_job_t job;
  job.fptr = push_kv_worker;
  job.dptr = &state;
  worker_pool_synctoken_init(&(state.sync_ctx), worker_tasks);
  for (int i = 0; i < worker_tasks; ++i) {
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&(state.sync_ctx));

  push_v_clear_seq_tail(&state);

  return 0;
}

static inline void push_k_scalar_rows(const PushKVTaskState* state, int h_kv, int seq_begin, int seq_end) {
  for (int global_seq = seq_begin; global_seq < seq_end; ++global_seq) {
    int local_seq = global_seq - state->past_kv_len;
    int seq_tile = global_seq / 32;
    int seq_inner = global_seq % 32;
    const __fp16* k_src = state->K + (size_t)local_seq * state->kv_stride + h_kv * state->head_dim;
    __fp16* k_dst_row = state->pastK + attn_hmx_k_tile_index(seq_tile, h_kv, 0, state->n_kv_heads, state->k_icP) * 1024;
    for (int dim_tile = 0; dim_tile < state->k_icP; ++dim_tile) {
      __fp16* k_dst = k_dst_row + dim_tile * 1024 + seq_inner * 2;
      int dim_base = dim_tile * 32;
      int remain = state->head_dim - dim_base;
      int valid = remain > 32 ? 32 : remain;
      int dim = 0;
      for (; dim + 1 < valid; dim += 2) {
        memcpy(k_dst + (dim / 2) * 64, k_src + dim_base + dim, sizeof(uint32_t));
      }
      if (dim < valid) {
        k_dst[(dim / 2) * 64] = k_src[dim_base + dim];
      }
    }
  }
}

static inline void push_v_scalar_rows(const PushKVTaskState* state, int h_kv, int seq_begin, int seq_end) {
  for (int global_seq = seq_begin; global_seq < seq_end; ++global_seq) {
    int local_seq = global_seq - state->past_kv_len;
    int seq_tile = global_seq / 32;
    int seq_inner = global_seq % 32;
    int seq_pair = seq_inner / 2;
    int seq_lane = seq_inner % 2;
    for (int dim_tile = 0; dim_tile < state->v_ocP; ++dim_tile) {
      __fp16* v_dst = state->pastV + attn_hmx_v_tile_index(dim_tile, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024 + seq_pair * 64 + seq_lane;
      int dim_base = dim_tile * 32;
      int remain = state->head_dim - dim_base;
      int valid = remain > 32 ? 32 : remain;
      const __fp16* v_src = push_v_src_ptr(state, h_kv, local_seq, dim_base);
      for (int dim = 0; dim < valid; ++dim) {
        v_dst[dim * 2] = v_src[dim];
      }
    }
  }
}

static inline void push_k_hvx_rows(const PushKVTaskState* state, int h_kv, int seq_begin, int seq_end, int worker_index) {
  int scalar_begin = seq_begin;
  int hvx_begin = (seq_begin + 63) & ~63;
  int hvx_end = seq_end & ~63;
  if (hvx_begin > hvx_end) {
    hvx_begin = hvx_end;
  }
  if (scalar_begin < hvx_begin) {
    push_k_scalar_rows(state, h_kv, scalar_begin, hvx_begin);
    scalar_begin = hvx_begin;
  }

  for (int window_seq = hvx_begin; window_seq < hvx_end; window_seq += 64) {
    HVX_Vector* vtcm_tile = state->k_hvx_scratch_base ? (state->k_hvx_scratch_base + worker_index * 128) : nullptr;
    if (!vtcm_tile) {
      push_k_scalar_rows(state, h_kv, window_seq, window_seq + 64);
      continue;
    }

    int seq_tile0 = window_seq / 32;
    int seq_tile1 = seq_tile0 + 1;
    const __fp16* src_base = state->K + (size_t)(window_seq - state->past_kv_len) * state->kv_stride + h_kv * state->head_dim;

    int dim_pair = 0;
    for (; dim_pair + 1 < state->k_icP; dim_pair += 2) {
      int dim_base = dim_pair * 32;
      if (dim_base + 64 > state->head_dim) {
        break;
      }
      for (int yi = 0; yi < 64; ++yi) {
        vtcm_tile[yi] = vmemu(src_base + (size_t) yi * state->kv_stride + dim_base);
      }
      hvx_transpose_64x64(vtcm_tile);

      __fp16* dst00 = state->pastK + attn_hmx_k_tile_index(seq_tile0, h_kv, dim_pair, state->n_kv_heads, state->k_icP) * 1024;
      __fp16* dst01 = state->pastK + attn_hmx_k_tile_index(seq_tile0, h_kv, dim_pair + 1, state->n_kv_heads, state->k_icP) * 1024;
      __fp16* dst10 = state->pastK + attn_hmx_k_tile_index(seq_tile1, h_kv, dim_pair, state->n_kv_heads, state->k_icP) * 1024;
      __fp16* dst11 = state->pastK + attn_hmx_k_tile_index(seq_tile1, h_kv, dim_pair + 1, state->n_kv_heads, state->k_icP) * 1024;

      for (int xi_pair = 0; xi_pair < 16; ++xi_pair) {
        HVX_Vector v0 = vtcm_tile[xi_pair * 2];
        HVX_Vector v1 = vtcm_tile[xi_pair * 2 + 1];
        HVX_VectorPair pair_left = Q6_W_vdeal_VVR(v1, v0, 64);
        vmemu(dst00 + xi_pair * 64) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(pair_left));
        vmemu(dst10 + xi_pair * 64) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(pair_left));

        HVX_Vector v2 = vtcm_tile[32 + xi_pair * 2];
        HVX_Vector v3 = vtcm_tile[32 + xi_pair * 2 + 1];
        HVX_VectorPair pair_right = Q6_W_vdeal_VVR(v3, v2, 64);
        vmemu(dst01 + xi_pair * 64) = Q6_Vh_vshuff_Vh(Q6_V_lo_W(pair_right));
        vmemu(dst11 + xi_pair * 64) = Q6_Vh_vshuff_Vh(Q6_V_hi_W(pair_right));
      }
    }

    if (dim_pair < state->k_icP) {
      push_k_scalar_rows(state, h_kv, window_seq, window_seq + 64);
    }
    scalar_begin = window_seq + 64;
  }

  if (scalar_begin < seq_end) {
    push_k_scalar_rows(state, h_kv, scalar_begin, seq_end);
  }
}

static inline void push_v_hvx_rows(const PushKVTaskState* state, int h_kv, int seq_begin, int seq_end) {
  int pair_begin = (seq_begin + 1) & ~1;
  int pair_end = seq_end & ~1;
  if (pair_begin > pair_end) {
    pair_begin = pair_end;
  }
  if (seq_begin < pair_begin) {
    push_v_scalar_rows(state, h_kv, seq_begin, pair_begin);
  }

  int full_dim_pairs = 0;
  while (full_dim_pairs + 1 < state->v_ocP && (full_dim_pairs + 2) * 32 <= state->head_dim) {
    full_dim_pairs += 2;
  }

  if (pair_begin < pair_end && full_dim_pairs > 0) {
    if (state->value_c4 && ((h_kv * state->head_dim) & 63) == 0) {
      // Invert to dim_pair-outer / seq-inner when value_c4=1: each 64-channel pack is contiguous across
      // tokens, avoiding 256 KB pack-stride L2 set aliasing and inner-loop tile address recomputation.
      for (int dim_pair = 0; dim_pair < full_dim_pairs; dim_pair += 2) {
        const int     dim_base  = dim_pair * 32;
        const __fp16 *v_src_cur = push_v_src_ptr(state, h_kv, pair_begin - state->past_kv_len, dim_base);
        int           g_seq     = pair_begin;
        while (g_seq < pair_end) {
          const int seq_tile = g_seq >> 5;
          const int seq_pair = (g_seq & 31) >> 1;
          int       t_end    = (seq_tile + 1) * 32;
          if (t_end > pair_end) {
            t_end = pair_end;
          }
          __fp16 *v_dst0 = state->pastV +
                           attn_hmx_v_tile_index(dim_pair, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024 +
                           seq_pair * 64;
          __fp16 *v_dst1 = state->pastV +
                           attn_hmx_v_tile_index(dim_pair + 1, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024 +
                           seq_pair * 64;
          for (int s = g_seq; s < t_end; s += 2) {
            HVX_Vector     v0 = vmemu(v_src_cur);
            HVX_Vector     v1 = vmemu(v_src_cur + 64);
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            vmemu(v_dst0)     = Q6_V_lo_W(vp);
            vmemu(v_dst1)     = Q6_V_hi_W(vp);
            v_src_cur += 128;
            v_dst0 += 64;
            v_dst1 += 64;
          }
          g_seq = t_end;
        }
      }
    } else {
      for (int global_seq = pair_begin; global_seq < pair_end; global_seq += 2) {
        int local_seq = global_seq - state->past_kv_len;
        int seq_tile  = global_seq / 32;
        int seq_pair  = (global_seq % 32) / 2;
        for (int dim_pair = 0; dim_pair < full_dim_pairs; dim_pair += 2) {
          int     dim_base = dim_pair * 32;
          __fp16 *v_dst0   = state->pastV +
                             attn_hmx_v_tile_index(dim_pair, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024 +
                             seq_pair * 64;
          __fp16 *v_dst1 = state->pastV +
                           attn_hmx_v_tile_index(dim_pair + 1, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024 +
                           seq_pair * 64;
          const __fp16  *v_src0 = push_v_src_ptr(state, h_kv, local_seq, dim_base);
          const __fp16  *v_src1 = push_v_src_ptr(state, h_kv, local_seq + 1, dim_base);
          HVX_Vector     v0     = vmemu(v_src0);
          HVX_Vector     v1     = vmemu(v_src1);
          HVX_VectorPair vp     = Q6_W_vshuff_VVR(v1, v0, -2);
          vmemu(v_dst0)         = Q6_V_lo_W(vp);
          vmemu(v_dst1)         = Q6_V_hi_W(vp);
        }
      }
    }
  }

  if (full_dim_pairs < state->v_ocP) {
    for (int global_seq = pair_begin; global_seq < pair_end; global_seq += 2) {
      int local_seq = global_seq - state->past_kv_len;
      int seq_tile  = global_seq / 32;
      int seq_pair  = (global_seq % 32) / 2;
      for (int dim_tile = full_dim_pairs; dim_tile < state->v_ocP; ++dim_tile) {
        __fp16       *v_dst = state->pastV +
                              attn_hmx_v_tile_index(dim_tile, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024 +
                              seq_pair * 64;
        int           dim_base = dim_tile * 32;
        int           remain   = state->head_dim - dim_base;
        int           valid    = remain > 32 ? 32 : remain;
        const __fp16 *v_src0   = push_v_src_ptr(state, h_kv, local_seq, dim_base);
        const __fp16 *v_src1   = push_v_src_ptr(state, h_kv, local_seq + 1, dim_base);
        for (int dim = 0; dim < valid; ++dim) {
          v_dst[dim * 2]     = v_src0[dim];
          v_dst[dim * 2 + 1] = v_src1[dim];
        }
      }
    }
  }

  if (pair_end < seq_end) {
    push_v_scalar_rows(state, h_kv, pair_end, seq_end);
  }
}

static inline void push_k_scalar_rows_i8(const PushKVTaskState *state, int h_kv, int seq_begin, int seq_end) {
  int8_t *pastK_i8 = (int8_t *) state->pastK;
  float  *k_scales = (float *) ((uint8_t *) state->pastK + state->k_scale_offset);
  for (int global_seq = seq_begin; global_seq < seq_end; ++global_seq) {
    const int     local_seq = global_seq - state->past_kv_len;
    const int     seq_tile  = global_seq >> 5;
    const int     seq_inner = global_seq & 31;
    const __fp16 *k_src     = state->K + (size_t) local_seq * state->kv_stride + (size_t) h_kv * state->head_dim;
    for (int dim_tile = 0; dim_tile < state->k_icP; ++dim_tile) {
      const size_t  tile_idx = attn_hmx_k_tile_index(seq_tile, h_kv, dim_tile, state->n_kv_heads, state->k_icP);
      const __fp16 *ks       = k_src + dim_tile * 32;
      int           valid    = state->head_dim - dim_tile * 32;
      if (valid > 32) {
        valid = 32;
      }
      float am = 0.0f;
      for (int d = 0; d < valid; ++d) {
        float v = fabsf((float) ks[d]);
        if (v > am) {
          am = v;
        }
      }
      if (am > 0.0f && am < 0.0025f) {
        am = 0.0025f;
      }
      const float scale                    = am > 0.0f ? (am * (1.0f / 127.0f)) : 0.0f;
      const float inv                      = am > 0.0f ? (127.0f / am) : 0.0f;
      k_scales[tile_idx * 32u + seq_inner] = scale;
      int8_t *tile_dst                     = pastK_i8 + tile_idx * 1024u + seq_inner * 4;
      for (int g = 0; g < 8; ++g) {
        int8_t   *dst4 = tile_dst + g * 128;
        const int d0   = g * 4;
        dst4[0]        = (d0 + 0 < valid) ? attn_quant_fp16_to_i8((float) ks[d0 + 0], inv) : 0;
        dst4[1]        = (d0 + 2 < valid) ? attn_quant_fp16_to_i8((float) ks[d0 + 2], inv) : 0;
        dst4[2]        = (d0 + 1 < valid) ? attn_quant_fp16_to_i8((float) ks[d0 + 1], inv) : 0;
        dst4[3]        = (d0 + 3 < valid) ? attn_quant_fp16_to_i8((float) ks[d0 + 3], inv) : 0;
      }
    }
  }
}

static inline void push_v_scalar_rows_i8(const PushKVTaskState *state, int h_kv, int seq_begin, int seq_end) {
  static const int kPerm[4] = { 0, 2, 1, 3 };
  int8_t          *pastV_i8 = (int8_t *) state->pastV;
  float           *v_scales = (float *) ((uint8_t *) state->pastV + state->v_scale_offset);
  for (int global_seq = seq_begin; global_seq < seq_end; ++global_seq) {
    const int local_seq = global_seq - state->past_kv_len;
    const int seq_tile  = global_seq >> 5;
    const int seq_inner = global_seq & 31;
    const int g         = seq_inner >> 2;
    const int sub       = seq_inner & 3;
    const int byte_slot = kPerm[sub];
    float     am        = 0.0f;
    for (int dim_tile = 0; dim_tile < state->v_ocP; ++dim_tile) {
      const int dim_base = dim_tile * 32;
      int       valid    = state->head_dim - dim_base;
      if (valid > 32) {
        valid = 32;
      }
      const __fp16 *v_src = push_v_src_ptr(state, h_kv, local_seq, dim_base);
      for (int d = 0; d < valid; ++d) {
        float v = fabsf((float) v_src[d]);
        if (v > am) {
          am = v;
        }
      }
    }
    if (am > 0.0f && am < 0.0025f) {
      am = 0.0025f;
    }
    const float scale = am > 0.0f ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv   = am > 0.0f ? (127.0f / am) : 0.0f;
    v_scales[((size_t) seq_tile * state->n_kv_heads + h_kv) * 32u + seq_inner] = scale;
    for (int dim_tile = 0; dim_tile < state->v_ocP; ++dim_tile) {
      const int dim_base = dim_tile * 32;
      int       valid    = state->head_dim - dim_base;
      if (valid > 32) {
        valid = 32;
      }
      const __fp16 *v_src = push_v_src_ptr(state, h_kv, local_seq, dim_base);
      int8_t       *v_dst =
        pastV_i8 + attn_hmx_v_tile_index(dim_tile, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024u + g * 128;
      if (sub == 0) {
        vmemu(v_dst) = Q6_V_vzero();
      }
      for (int d = 0; d < valid; ++d) {
        v_dst[d * 4 + byte_slot] = attn_quant_fp16_to_i8((float) v_src[d], inv);
      }
    }
  }
}

static inline void push_k_hvx_rows_i8(const PushKVTaskState *state, int h_kv, int seq_begin, int seq_end,
                                      int worker_index) {
  int scalar_begin = seq_begin;
  int hvx_begin    = (seq_begin + 63) & ~63;
  int hvx_end      = seq_end & ~63;
  if (hvx_begin > hvx_end) {
    hvx_begin = hvx_end;
  }
  if (scalar_begin < hvx_begin) {
    push_k_scalar_rows_i8(state, h_kv, scalar_begin, hvx_begin);
    scalar_begin = hvx_begin;
  }

  int8_t          *pastK_i8  = (int8_t *) state->pastK;
  float           *k_scales  = (float *) ((uint8_t *) state->pastK + state->k_scale_offset);
  const HVX_Vector v_absmask = Q6_Vh_vsplat_R(0x7fff);
  const HVX_Vector v_neg127  = Q6_Vb_vsplat_R((int8_t) -127);
  const HVX_Vector v_zero    = Q6_V_vzero();
  const float      k_min_am  = 0.0025f;
  const float      k_inv127  = 1.0f / 127.0f;
  const float      k_127     = 127.0f;
  uint32_t         b_min_am = 0, b_inv127 = 0, b_127 = 0;
  memcpy(&b_min_am, &k_min_am, 4);
  memcpy(&b_inv127, &k_inv127, 4);
  memcpy(&b_127, &k_127, 4);
  const HVX_Vector v_min_am = Q6_V_vsplat_R((int32_t) b_min_am);
  const HVX_Vector v_inv127 = Q6_V_vsplat_R((int32_t) b_inv127);
  const HVX_Vector v_127    = Q6_V_vsplat_R((int32_t) b_127);

  for (int window_seq = hvx_begin; window_seq < hvx_end; window_seq += 64) {
    HVX_Vector *vtcm_tile = state->k_hvx_scratch_base ? (state->k_hvx_scratch_base + worker_index * 128) : nullptr;
    if (!vtcm_tile) {
      push_k_scalar_rows_i8(state, h_kv, window_seq, window_seq + 64);
      scalar_begin = window_seq + 64;
      continue;
    }

    const int     seq_tile0 = window_seq >> 5;
    const int     seq_tile1 = seq_tile0 + 1;
    const __fp16 *src_base =
      state->K + (size_t) (window_seq - state->past_kv_len) * state->kv_stride + (size_t) h_kv * state->head_dim;

    int dim_pair = 0;
    for (; dim_pair + 1 < state->k_icP; dim_pair += 2) {
      const int dim_base = dim_pair * 32;
      if (dim_base + 64 > state->head_dim) {
        break;
      }
      for (int yi = 0; yi < 64; ++yi) {
        vtcm_tile[yi] = vmemu(src_base + (size_t) yi * state->kv_stride + dim_base);
      }
      hvx_transpose_64x64(vtcm_tile);

      for (int half = 0; half < 2; ++half) {
        const int    dt    = dim_pair + half;
        const int    dbase = half * 32;
        const size_t tid0  = attn_hmx_k_tile_index(seq_tile0, h_kv, dt, state->n_kv_heads, state->k_icP);
        const size_t tid1  = attn_hmx_k_tile_index(seq_tile1, h_kv, dt, state->n_kv_heads, state->k_icP);
        HVX_Vector   vmax  = Q6_V_vzero();
        for (int d = 0; d < 32; ++d) {
          vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vand_VV(vtcm_tile[dbase + d], v_absmask));
        }
        const HVX_VectorPair am_sf = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(vmax));
        const HVX_Vector     am0   = Q6_V_lo_W(am_sf);
        const HVX_Vector     am1   = Q6_V_hi_W(am_sf);
        const HVX_VectorPred p0    = Q6_Q_vcmp_gt_VsfVsf(am0, v_zero);
        const HVX_VectorPred p1    = Q6_Q_vcmp_gt_VsfVsf(am1, v_zero);
        const HVX_Vector     am0_c = Q6_Vsf_vmax_VsfVsf(am0, v_min_am);
        const HVX_Vector     am1_c = Q6_Vsf_vmax_VsfVsf(am1, v_min_am);
        vmemu(k_scales + tid0 * 32u) =
          Q6_V_vmux_QVV(p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(am0_c, v_inv127)), v_zero);
        vmemu(k_scales + tid1 * 32u) =
          Q6_V_vmux_QVV(p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(am1_c, v_inv127)), v_zero);
        const HVX_Vector inv0_sf = Q6_V_vmux_QVV(
          p0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hvx_my_inv_vqf32_vsf(am0_c)), v_127)),
          v_zero);
        const HVX_Vector inv1_sf = Q6_V_vmux_QVV(
          p1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hvx_my_inv_vqf32_vsf(am1_c)), v_127)),
          v_zero);
        const HVX_Vector v_inv = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(inv1_sf, inv0_sf));
        int8_t          *dst0  = pastK_i8 + tid0 * 1024u;
        int8_t          *dst1  = pastK_i8 + tid1 * 1024u;
        for (int g = 0; g < 8; ++g) {
          const HVX_Vector h0 =
            attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vtcm_tile[dbase + 4 * g + 0], v_inv)));
          const HVX_Vector h1 =
            attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vtcm_tile[dbase + 4 * g + 1], v_inv)));
          const HVX_Vector h2 =
            attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vtcm_tile[dbase + 4 * g + 2], v_inv)));
          const HVX_Vector h3 =
            attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vtcm_tile[dbase + 4 * g + 3], v_inv)));
          const HVX_Vector     b02 = Q6_Vb_vmax_VbVb(Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(h2, h0)), v_neg127);
          const HVX_Vector     b13 = Q6_Vb_vmax_VbVb(Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(h3, h1)), v_neg127);
          const HVX_VectorPair vp  = Q6_W_vshuff_VVR(b13, b02, -2);
          vmemu(dst0 + g * 128)    = Q6_V_lo_W(vp);
          vmemu(dst1 + g * 128)    = Q6_V_hi_W(vp);
        }
      }
    }

    if (dim_pair < state->k_icP) {
      push_k_scalar_rows_i8(state, h_kv, window_seq, window_seq + 64);
    }
    scalar_begin = window_seq + 64;
  }

  if (scalar_begin < seq_end) {
    push_k_scalar_rows_i8(state, h_kv, scalar_begin, seq_end);
  }
}

static inline float push_v_absmax_64_hvx(HVX_Vector vmax) {
  vmax          = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 64));
  vmax          = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 32));
  vmax          = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 16));
  vmax          = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 8));
  vmax          = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 4));
  vmax          = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 2));
  uint16_t bits = (uint16_t) (Q6_R_vextract_VR(vmax, 0) & 0xFFFF);
  __fp16 h;
  memcpy(&h, &bits, sizeof(h));
  return (float) h;
}

static inline void push_v_hvx_rows_i8(const PushKVTaskState *state, int h_kv, int seq_begin, int seq_end) {
  int quad_begin = (seq_begin + 3) & ~3;
  int quad_end   = seq_end & ~3;
  if ((state->head_dim & 63) != 0 || quad_begin >= quad_end) {
    push_v_scalar_rows_i8(state, h_kv, seq_begin, seq_end);
    return;
  }
  if (seq_begin < quad_begin) {
    push_v_scalar_rows_i8(state, h_kv, seq_begin, quad_begin);
  }

  int8_t          *pastV_i8  = (int8_t *) state->pastV;
  float           *v_scales  = (float *) ((uint8_t *) state->pastV + state->v_scale_offset);
  const HVX_Vector v_absmask = Q6_Vh_vsplat_R(0x7fff);
  const HVX_Vector v_neg127  = Q6_Vb_vsplat_R((int8_t) -127);

  const int total_rows = quad_end - quad_begin;
  if (total_rows > 0 && state->head_dim == 128 && state->v_ocP == 4) {
    // Fast single-pass register-resident i8 V packing for head_dim=128: loads each 64-elem vector once
    // instead of twice across absmax + quantize passes.
    for (int global_seq = quad_begin; global_seq < quad_end; global_seq += 4) {
      const int local_seq = global_seq - state->past_kv_len;
      const int seq_tile  = global_seq >> 5;
      const int seq_inner = global_seq & 31;
      const int g         = seq_inner >> 2;
      float    *sc4       = v_scales + ((size_t) seq_tile * state->n_kv_heads + h_kv) * 32u + seq_inner;

      const HVX_Vector a0 = vmemu(push_v_src_ptr(state, h_kv, local_seq + 0, 0));
      const HVX_Vector a1 = vmemu(push_v_src_ptr(state, h_kv, local_seq + 1, 0));
      const HVX_Vector a2 = vmemu(push_v_src_ptr(state, h_kv, local_seq + 2, 0));
      const HVX_Vector a3 = vmemu(push_v_src_ptr(state, h_kv, local_seq + 3, 0));
      const HVX_Vector b0 = vmemu(push_v_src_ptr(state, h_kv, local_seq + 0, 64));
      const HVX_Vector b1 = vmemu(push_v_src_ptr(state, h_kv, local_seq + 1, 64));
      const HVX_Vector b2 = vmemu(push_v_src_ptr(state, h_kv, local_seq + 2, 64));
      const HVX_Vector b3 = vmemu(push_v_src_ptr(state, h_kv, local_seq + 3, 64));

      const HVX_Vector vmax[4] = {
        Q6_Vhf_vmax_VhfVhf(Q6_V_vand_VV(a0, v_absmask), Q6_V_vand_VV(b0, v_absmask)),
        Q6_Vhf_vmax_VhfVhf(Q6_V_vand_VV(a1, v_absmask), Q6_V_vand_VV(b1, v_absmask)),
        Q6_Vhf_vmax_VhfVhf(Q6_V_vand_VV(a2, v_absmask), Q6_V_vand_VV(b2, v_absmask)),
        Q6_Vhf_vmax_VhfVhf(Q6_V_vand_VV(a3, v_absmask), Q6_V_vand_VV(b3, v_absmask)),
      };
      HVX_Vector v_inv[4];
      for (int q = 0; q < 4; ++q) {
        float am = push_v_absmax_64_hvx(vmax[q]);
        if (am > 0.0f && am < 0.0025f) {
          am = 0.0025f;
        }
        sc4[q]           = am > 0.0f ? (am * (1.0f / 127.0f)) : 0.0f;
        const uint16_t b = attn_fp16_bits(am > 0.0f ? (127.0f / am) : 0.0f);
        v_inv[q]         = Q6_Vh_vsplat_R((int32_t) b);
      }

      {
        const HVX_Vector     h0  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a0, v_inv[0])));
        const HVX_Vector     h1  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a1, v_inv[1])));
        const HVX_Vector     h2  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a2, v_inv[2])));
        const HVX_Vector     h3  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a3, v_inv[3])));
        const HVX_Vector     b02 = Q6_Vb_vmax_VbVb(Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(h2, h0)), v_neg127);
        const HVX_Vector     b13 = Q6_Vb_vmax_VbVb(Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(h3, h1)), v_neg127);
        const HVX_VectorPair vp  = Q6_W_vshuff_VVR(b13, b02, -2);
        int8_t *d0 = pastV_i8 + attn_hmx_v_tile_index(0, seq_tile, h_kv, state->n_kv_heads, 4) * 1024u + g * 128;
        int8_t *d1 = pastV_i8 + attn_hmx_v_tile_index(1, seq_tile, h_kv, state->n_kv_heads, 4) * 1024u + g * 128;
        vmemu(d0)  = Q6_V_lo_W(vp);
        vmemu(d1)  = Q6_V_hi_W(vp);
      }
      {
        const HVX_Vector     h0  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b0, v_inv[0])));
        const HVX_Vector     h1  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b1, v_inv[1])));
        const HVX_Vector     h2  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b2, v_inv[2])));
        const HVX_Vector     h3  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b3, v_inv[3])));
        const HVX_Vector     b02 = Q6_Vb_vmax_VbVb(Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(h2, h0)), v_neg127);
        const HVX_Vector     b13 = Q6_Vb_vmax_VbVb(Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(h3, h1)), v_neg127);
        const HVX_VectorPair vp  = Q6_W_vshuff_VVR(b13, b02, -2);
        int8_t *d0 = pastV_i8 + attn_hmx_v_tile_index(2, seq_tile, h_kv, state->n_kv_heads, 4) * 1024u + g * 128;
        int8_t *d1 = pastV_i8 + attn_hmx_v_tile_index(3, seq_tile, h_kv, state->n_kv_heads, 4) * 1024u + g * 128;
        vmemu(d0)  = Q6_V_lo_W(vp);
        vmemu(d1)  = Q6_V_hi_W(vp);
      }
    }
  } else {
    for (int global_seq = quad_begin; global_seq < quad_end; global_seq += 4) {
      const int local_seq = global_seq - state->past_kv_len;
      const int seq_tile  = global_seq >> 5;
      const int seq_inner = global_seq & 31;
      const int g         = seq_inner >> 2;
      float    *sc4       = v_scales + ((size_t) seq_tile * state->n_kv_heads + h_kv) * 32u + seq_inner;

      HVX_Vector vmax[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
      for (int dim_pair = 0; dim_pair + 1 < state->v_ocP; dim_pair += 2) {
        const int dim_base = dim_pair * 32;
        if (dim_base + 64 > state->head_dim) {
          break;
        }
        for (int q = 0; q < 4; ++q) {
          const HVX_Vector v = vmemu(push_v_src_ptr(state, h_kv, local_seq + q, dim_base));
          vmax[q]            = Q6_Vhf_vmax_VhfVhf(vmax[q], Q6_V_vand_VV(v, v_absmask));
        }
      }
      HVX_Vector v_inv[4];
      for (int q = 0; q < 4; ++q) {
        float am = push_v_absmax_64_hvx(vmax[q]);
        if (am > 0.0f && am < 0.0025f) {
          am = 0.0025f;
        }
        sc4[q]           = am > 0.0f ? (am * (1.0f / 127.0f)) : 0.0f;
        const uint16_t b = attn_fp16_bits(am > 0.0f ? (127.0f / am) : 0.0f);
        v_inv[q]         = Q6_Vh_vsplat_R((int32_t) b);
      }

      for (int dim_pair = 0; dim_pair + 1 < state->v_ocP; dim_pair += 2) {
        const int dim_base = dim_pair * 32;
        if (dim_base + 64 > state->head_dim) {
          break;
        }
        const HVX_Vector     v0  = vmemu(push_v_src_ptr(state, h_kv, local_seq + 0, dim_base));
        const HVX_Vector     v1  = vmemu(push_v_src_ptr(state, h_kv, local_seq + 1, dim_base));
        const HVX_Vector     v2  = vmemu(push_v_src_ptr(state, h_kv, local_seq + 2, dim_base));
        const HVX_Vector     v3  = vmemu(push_v_src_ptr(state, h_kv, local_seq + 3, dim_base));
        const HVX_Vector     h0  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v0, v_inv[0])));
        const HVX_Vector     h1  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v1, v_inv[1])));
        const HVX_Vector     h2  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v2, v_inv[2])));
        const HVX_Vector     h3  = attn_vhf_to_h_round(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v3, v_inv[3])));
        const HVX_Vector     b02 = Q6_Vb_vmax_VbVb(Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(h2, h0)), v_neg127);
        const HVX_Vector     b13 = Q6_Vb_vmax_VbVb(Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(h3, h1)), v_neg127);
        const HVX_VectorPair vp  = Q6_W_vshuff_VVR(b13, b02, -2);
        int8_t              *v_dst0 =
          pastV_i8 + attn_hmx_v_tile_index(dim_pair, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024u + g * 128;
        int8_t *v_dst1 = pastV_i8 +
                         attn_hmx_v_tile_index(dim_pair + 1, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024u +
                         g * 128;
        vmemu(v_dst0)  = Q6_V_lo_W(vp);
        vmemu(v_dst1)  = Q6_V_hi_W(vp);
      }
    }
  }

  if (quad_end < seq_end) {
    push_v_scalar_rows_i8(state, h_kv, quad_end, seq_end);
  }
}

static inline void push_kv_process_chunk(const PushKVTaskState* state, int chunk_id, int worker_index) {
  int seq_chunk = chunk_id / state->n_kv_heads;
  int h_kv = chunk_id % state->n_kv_heads;
  int seq_begin = state->past_kv_len + seq_chunk * ATTN_HMX_KV_BLOCK;
  int seq_end = seq_begin + ATTN_HMX_KV_BLOCK;
  int global_end = state->past_kv_len + state->insert_len;
  if (seq_begin >= global_end) {
    return;
  }
  if (seq_end > global_end) {
    seq_end = global_end;
  }
  if (state->kv_quant_k) {
    push_k_hvx_rows_i8(state, h_kv, seq_begin, seq_end, worker_index);
  } else {
    push_k_hvx_rows(state, h_kv, seq_begin, seq_end, worker_index);
  }
  if (state->kv_quant_v) {
    push_v_hvx_rows_i8(state, h_kv, seq_begin, seq_end);
  } else {
    push_v_hvx_rows(state, h_kv, seq_begin, seq_end);
  }
}

static inline void push_v_clear_seq_tail(const PushKVTaskState* state) {
  int seq_end = state->past_kv_len + state->insert_len;
  int old_seq_tail_end = (state->past_kv_len + 31) & ~31;
  int seq_tail_end = (seq_end + 31) & ~31;
  if (seq_end == seq_tail_end || old_seq_tail_end == seq_tail_end) {
    return;
  }

  if (state->kv_quant_v) {
    static const int kPerm[4] = { 0, 2, 1, 3 };
    int8_t          *pastV_i8 = (int8_t *) state->pastV;
    float           *v_scales = (float *) ((uint8_t *) state->pastV + state->v_scale_offset);
    for (int h_kv = 0; h_kv < state->n_kv_heads; ++h_kv) {
      for (int global_seq = seq_end; global_seq < seq_tail_end; ++global_seq) {
        const int seq_tile                                                         = global_seq >> 5;
        const int seq_inner                                                        = global_seq & 31;
        const int g                                                                = seq_inner >> 2;
        const int byte_slot                                                        = kPerm[seq_inner & 3];
        v_scales[((size_t) seq_tile * state->n_kv_heads + h_kv) * 32u + seq_inner] = 0.0f;
        for (int dim_tile = 0; dim_tile < state->v_ocP; ++dim_tile) {
          int8_t *v_dst = pastV_i8 +
                          attn_hmx_v_tile_index(dim_tile, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024u +
                          g * 128;
          for (int dim = 0; dim < 32; ++dim) {
            v_dst[dim * 4 + byte_slot] = 0;
          }
        }
      }
    }
    return;
  }

  for (int h_kv = 0; h_kv < state->n_kv_heads; ++h_kv) {
    for (int global_seq = seq_end; global_seq < seq_tail_end; ++global_seq) {
      int seq_tile = global_seq / 32;
      int seq_inner = global_seq % 32;
      int seq_pair = seq_inner / 2;
      int seq_lane = seq_inner % 2;
      for (int dim_tile = 0; dim_tile < state->v_ocP; ++dim_tile) {
        __fp16* v_dst = state->pastV + attn_hmx_v_tile_index(dim_tile, seq_tile, h_kv, state->n_kv_heads, state->v_ocP) * 1024 +
                        seq_pair * 64 + seq_lane;
        for (int dim = 0; dim < 32; ++dim) {
          v_dst[dim * 2] = (__fp16)0.0f;
        }
      }
    }
  }
}

static void push_kv_worker(void* data, int worker_index) {
  PushKVTaskState* state = (PushKVTaskState*)data;
  while (1) {
    unsigned int task_id = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    int total_tasks = state->seq_chunks * state->n_kv_heads;
    if ((int)task_id >= total_tasks) {
      break;
    }
    push_kv_process_chunk(state, (int)task_id, worker_index);
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

int flash_attn_try_single_token_output(uint8_t* pOut, const uint8_t* pV, int32_t qo_len, int32_t seq_current,
                                                     int32_t seq_add, int32_t n_heads, int32_t n_kv_heads,
                                                     int32_t head_dim, int32_t value_c4) {
  (void)value_c4;
  if (pOut == NULL || pV == NULL || qo_len != 1 || seq_current != 0 || seq_add != 1 ||
      n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || (head_dim % 64) != 0 ||
      (n_heads % n_kv_heads) != 0) {
    return 0;
  }

  const __fp16* v = (const __fp16*)pV;
  __fp16* out = (__fp16*)pOut;
  if (n_heads == n_kv_heads) {
    memcpy(out, v, (size_t)n_heads * head_dim * sizeof(__fp16));
    return 1;
  }

  const int gqa_factor = n_heads / n_kv_heads;
  const int packs = head_dim / 64;
  for (int h = 0; h < n_heads; ++h) {
    const int kv_h = h / gqa_factor;
    const __fp16* src = v + (size_t)kv_h * head_dim;
    __fp16* dst = out + (size_t)h * head_dim;
    for (int p = 0; p < packs; ++p) {
      vmemu(dst + p * 64) = vmemu(src + p * 64);
    }
  }
  return 1;
}

typedef struct {
  worker_synctoken_t sync_ctx;
  unsigned int       task_id;
  uint8_t          **pastKPages;
  uint8_t          **pastVPages;
  const __fp16      *K;
  const __fp16      *V;
  int                seq_current;
  int                seq_add;
  int                first_page;
  int                num_pages;
  int                page_size;
  int                n_kv_heads;
  int                head_dim;
  int                k_icP;
  int                v_ocP;
  size_t             kv_stride;
  int                value_c4;
  int                value_token_offset;
  int                value_seq_len;
  int                quant_flags;
  int                quant_start_page;
  size_t             k_scale_offset;
  size_t             v_scale_offset;
  HVX_Vector        *k_hvx_scratch_base;
  int                chunk_tokens;
  int                chunks_per_page;
  int                total_tasks;
} PushKVPagesTaskState;

static inline void push_kv_pages_process_task(const PushKVPagesTaskState *state, int task_idx, int worker_index) {
  const int per_page = state->chunks_per_page * state->n_kv_heads;
  const int page_rel = task_idx / per_page;
  const int rem      = task_idx - page_rel * per_page;
  const int sc       = rem / state->n_kv_heads;
  const int h_kv     = rem - sc * state->n_kv_heads;

  const int page_idx          = state->first_page + page_rel;
  const int page_global_start = page_idx * state->page_size;
  const int p_begin           = page_global_start < state->seq_current ? (state->seq_current - page_global_start) : 0;
  const int seq_end_global    = state->seq_current + state->seq_add;
  const int p_end =
    (page_global_start + state->page_size) > seq_end_global ? (seq_end_global - page_global_start) : state->page_size;

  int c_begin = sc * state->chunk_tokens;
  int c_end   = c_begin + state->chunk_tokens;
  if (c_begin < p_begin) {
    c_begin = p_begin;
  }
  if (c_end > p_end) {
    c_end = p_end;
  }
  if (c_begin >= c_end) {
    return;
  }

  const int       input_offset = (page_global_start + p_begin) - state->seq_current;
  const int       use_quant    = (page_idx >= state->quant_start_page) ? 1 : 0;
  PushKVTaskState ps           = {};
  ps.pastK                     = (__fp16 *) state->pastKPages[page_idx];
  ps.pastV                     = (__fp16 *) state->pastVPages[page_idx];
  ps.K                         = state->K + (size_t) input_offset * state->kv_stride;
  ps.V                         = state->value_c4 ? state->V : (state->V + (size_t) input_offset * state->kv_stride);
  ps.past_kv_len               = p_begin;
  ps.insert_len                = p_end - p_begin;
  ps.n_kv_heads                = state->n_kv_heads;
  ps.head_dim                  = state->head_dim;
  ps.k_icP                     = state->k_icP;
  ps.v_ocP                     = state->v_ocP;
  ps.kv_stride                 = state->kv_stride;
  ps.value_c4                  = state->value_c4;
  ps.value_token_offset        = state->value_token_offset + input_offset;
  ps.value_seq_len             = state->value_seq_len;
  ps.kv_quant_k                = (use_quant && (state->quant_flags & HTP_ATTN_KV_QUANT_K)) ? 1 : 0;
  ps.kv_quant_v                = (use_quant && (state->quant_flags & HTP_ATTN_KV_QUANT_V)) ? 1 : 0;
  ps.k_scale_offset            = ps.kv_quant_k ? state->k_scale_offset : 0;
  ps.v_scale_offset            = ps.kv_quant_v ? state->v_scale_offset : 0;
  ps.k_hvx_scratch_base        = state->k_hvx_scratch_base;

  if (ps.kv_quant_k) {
    push_k_hvx_rows_i8(&ps, h_kv, c_begin, c_end, worker_index);
  } else {
    push_k_hvx_rows(&ps, h_kv, c_begin, c_end, worker_index);
  }
  if (ps.kv_quant_v) {
    push_v_hvx_rows_i8(&ps, h_kv, c_begin, c_end);
  } else {
    push_v_hvx_rows(&ps, h_kv, c_begin, c_end);
  }
}

static void push_kv_pages_worker(void *data, int worker_index) {
  PushKVPagesTaskState *state = (PushKVPagesTaskState *) data;
  while (1) {
    unsigned int tid = worker_pool_atomic_inc_return(&(state->task_id)) - 1;
    if ((int) tid >= state->total_tasks) {
      break;
    }
    push_kv_pages_process_task(state, (int) tid, worker_index);
  }
  worker_pool_synctoken_jobdone(&(state->sync_ctx));
}

static AEEResult htp_ops_push_kv_pages_impl(uint8_t **pPastKPages, uint8_t **pPastVPages, uint8_t *pK, uint8_t *pV,
                                            int32_t seq_current, int32_t seq_add, int32_t n_kv_heads, int32_t head_dim,
                                            int32_t page_count, int32_t page_size, int32_t value_c4,
                                            int32_t value_token_offset, int32_t value_seq_len, int32_t kv_quant_mode,
                                            int allow_vtcm_scratch) {
  if (seq_add <= 0) {
    return 0;
  }
  if (pPastKPages == NULL || pPastVPages == NULL || pK == NULL || pV == NULL || page_count <= 0 || page_size <= 0) {
    return AEE_EBADPARM;
  }
  const int first_page = seq_current / page_size;
  const int last_page  = (seq_current + seq_add - 1) / page_size;
  if (first_page < 0 || last_page >= page_count) {
    return AEE_EBADPARM;
  }
  const int quant_flags      = htp_attn_kv_quant_flags(kv_quant_mode);
  const int quant_start_page = htp_attn_kv_quant_start_page(kv_quant_mode);
  if (seq_add == 1) {
    const int page_offset = seq_current - first_page * page_size;
    const int page_qmode  = (first_page >= quant_start_page) ? quant_flags : 0;
    return htp_ops_push_kv(pPastKPages[first_page], pPastVPages[first_page], pK, pV, page_offset, 1, n_kv_heads,
                           head_dim, page_size, value_c4, value_token_offset, value_seq_len > 0 ? value_seq_len : 1,
                           page_qmode);
  }

  const int          num_pages  = last_page - first_page + 1;
  const unsigned int worker_cap = g_max_num_workers > 0 ? g_max_num_workers : 1;
  int                chunk_tok  = ATTN_HMX_KV_BLOCK;
  while (chunk_tok > 64 && ((page_size + chunk_tok - 1) / chunk_tok) * num_pages * n_kv_heads < (int) worker_cap * 2) {
    chunk_tok >>= 1;
  }
  const int chunks_per_page = (page_size + chunk_tok - 1) / chunk_tok;
  const int total_tasks     = num_pages * chunks_per_page * n_kv_heads;
  int       worker_tasks    = push_kv_pick_task_count(total_tasks);
  if (seq_current > 0 && seq_add <= 64 && num_pages == 1) {
    worker_tasks = 1;
  }

  HVX_Vector *k_hvx_scratch =
    allow_vtcm_scratch ? (HVX_Vector *) vtcm_manager_reserve_area(
                           "attn_push_k_hvx_scratch", (size_t) worker_cap * ATTN_HMX_PUSH_K_HVX_SCRATCH_BYTES, 128) :
                         NULL;

  PushKVPagesTaskState state = {};
  state.pastKPages           = pPastKPages;
  state.pastVPages           = pPastVPages;
  state.K                    = (const __fp16 *) pK;
  state.V                    = (const __fp16 *) pV;
  state.seq_current          = seq_current;
  state.seq_add              = seq_add;
  state.first_page           = first_page;
  state.num_pages            = num_pages;
  state.page_size            = page_size;
  state.n_kv_heads           = n_kv_heads;
  state.head_dim             = head_dim;
  state.k_icP                = (head_dim + 31) / 32;
  state.v_ocP                = (head_dim + 31) / 32;
  state.kv_stride            = (size_t) n_kv_heads * (size_t) head_dim;
  state.value_c4             = value_c4;
  state.value_token_offset   = value_token_offset;
  state.value_seq_len        = value_seq_len > 0 ? value_seq_len : seq_add;
  state.quant_flags          = quant_flags;
  state.quant_start_page     = quant_start_page;
  state.k_scale_offset =
    (quant_flags & HTP_ATTN_KV_QUANT_K) ? htp_attn_k_page_scale_offset(n_kv_heads, head_dim, page_size) : 0;
  state.v_scale_offset =
    (quant_flags & HTP_ATTN_KV_QUANT_V) ? htp_attn_v_page_scale_offset(n_kv_heads, head_dim, page_size) : 0;
  state.k_hvx_scratch_base = k_hvx_scratch;
  state.chunk_tokens       = chunk_tok;
  state.chunks_per_page    = chunks_per_page;
  state.total_tasks        = total_tasks;

  if (worker_tasks <= 1) {
    for (int t = 0; t < total_tasks; ++t) {
      push_kv_pages_process_task(&state, t, 0);
    }
  } else {
    worker_pool_job_t job;
    job.fptr = push_kv_pages_worker;
    job.dptr = &state;
    worker_pool_synctoken_init(&(state.sync_ctx), worker_tasks);
    for (int i = 0; i < worker_tasks; ++i) {
      worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&(state.sync_ctx));
  }

  const int seq_end_global = seq_current + seq_add;
  for (int page_idx = first_page; page_idx <= last_page; ++page_idx) {
    const int page_global_start = page_idx * page_size;
    const int p_begin           = page_global_start < seq_current ? (seq_current - page_global_start) : 0;
    const int p_end =
      (page_global_start + page_size) > seq_end_global ? (seq_end_global - page_global_start) : page_size;
    if ((p_end & 31) != 0) {
      const int       use_quant = (page_idx >= quant_start_page) ? 1 : 0;
      PushKVTaskState ps        = {};
      ps.pastV                  = (__fp16 *) pPastVPages[page_idx];
      ps.past_kv_len            = p_begin;
      ps.insert_len             = p_end - p_begin;
      ps.n_kv_heads             = n_kv_heads;
      ps.v_ocP                  = state.v_ocP;
      ps.kv_quant_v             = (use_quant && (quant_flags & HTP_ATTN_KV_QUANT_V)) ? 1 : 0;
      ps.v_scale_offset         = ps.kv_quant_v ? state.v_scale_offset : 0;
      push_v_clear_seq_tail(&ps);
    }
  }
  return 0;
}

AEEResult htp_ops_push_kv_pages(uint8_t **pPastKPages, uint8_t **pPastVPages, uint8_t *pK, uint8_t *pV,
                                int32_t seq_current, int32_t seq_add, int32_t n_kv_heads, int32_t head_dim,
                                int32_t page_count, int32_t page_size, int32_t value_c4, int32_t value_token_offset,
                                int32_t value_seq_len, int32_t kv_quant_mode) {
  return htp_ops_push_kv_pages_impl(pPastKPages, pPastVPages, pK, pV, seq_current, seq_add, n_kv_heads, head_dim,
                                    page_count, page_size, value_c4, value_token_offset, value_seq_len, kv_quant_mode,
                                    1);
}

void push_kv_pages_async_worker(void* data, int worker_index) {
  (void)worker_index;
  AsyncPushKVPagesState* state = (AsyncPushKVPagesState*)data;
  // Run concurrently with sync_attention_pages: never reserve/touch VTCM scratch.
  state->status = htp_ops_push_kv_pages_impl(state->pastKPages, state->pastVPages, state->K, state->V,
                                             state->seq_current, state->seq_add, state->n_kv_heads, state->head_dim,
                                             state->page_count, state->page_size, state->value_c4,
                                             state->value_token_offset, state->value_seq_len, state->kv_quant_mode, 0);
  asm volatile("syncht" ::: "memory");
  __atomic_store_n(&state->done, 1, __ATOMIC_RELEASE);
}
