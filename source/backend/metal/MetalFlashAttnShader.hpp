//
//  MetalFlashAttnShader.hpp
//  MNN
//
//  Fused prefill flash-attention Metal kernels: online softmax, score never materialized.
//

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

//  prefill_flash_attn_tc -- fused prefill attention on the Metal tensor API.
//  Each simdgroup owns a 16x32 QK tile; the floating-KV path feeds PV through
//  input cooperative tensors, while FP8 stages Q/P in threadgroup memory. See
//  skills/metal-optimize/kernel-dev-and-optimize.md for the coop-tensor lane
//  layout. Macros: ftype, HEAD_DIM, GROUP_SIZE, ATTENTION_C4, HAS_MASK,
//  FATC_QK_K32/K128, FATC_QUERY_NSG, FATC_HEADDIM_NSG, FATC_PV_N. Tiles: 16 queries/row-group, 32 kv/step.
#include "MetalShaderSource.hpp"
static inline MNN_METAL_SHADER(gPrefillFlashAttnTc, R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if defined(FP8_KV) || defined(FATC_FP8_OUTPUT)
#include <metal_numeric>
#endif)metal", "") R"metal(
using namespace metal;
using namespace mpp::tensor_ops;

)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
using fatc_kv_storage = uchar;
using fatc_kv_type = metal_fp8_e4m3_format;)metal", "#if 0") R"metal(
#else
using fatc_kv_storage = ftype;
using fatc_kv_type = ftype;
#endif

struct FaParam {
    int query_seq_len;
    int q_seq_piece_len;
    int key_seq_len;
    int head_num;
    int group;
    int head_dim;
    float scale;
    int max_kv_len;
    int batch;
    int kv_align_len;
    int mask_batch;
    int mask_head_num;
    int mask_q_len;
    int mask_k_len;
    float v_scale;
    float k_scale;
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FATC_FP8_OUTPUT
    int pack_output;
#endif)metal", "") R"metal(
};

static inline long fatc_mask_offset(constant FaParam& param, int b, int hn, int q, int k) {
    int mask_b = param.mask_batch <= 1 ? 0 : b;
    int mask_h = param.mask_head_num <= 1 ? 0 : hn;
    int mask_q = param.mask_q_len <= 1 ? 0 : min(q, param.mask_q_len - 1);
    int mask_k_start = max(param.key_seq_len - param.mask_k_len, 0);
    int local_k = param.mask_k_len <= 1 ? 0 : clamp(k - mask_k_start, 0, param.mask_k_len - 1);
    return ((long(mask_b) * param.mask_head_num + mask_h) * param.mask_q_len + mask_q) * (long)param.mask_k_len + local_k;
}

#ifndef FATC_QUERY_NSG
#define FATC_QUERY_NSG    4
#endif
#ifndef FATC_HEADDIM_NSG
#define FATC_HEADDIM_NSG    1
#endif
#define FATC_NSG   (FATC_QUERY_NSG * FATC_HEADDIM_NSG)
#define FATC_Q_SEQ_TILE_SIZE    (FATC_QUERY_NSG * 16)       // queries per threadgroup (16 per row-group)
// kv columns per step (matmul2d N for QK). Widening N inflates s_acc; prefer
// widening K (FATC_QK_K) instead, whose capacity is K-independent.
// A 128-byte padded P stride leaves room for a 64-wide KV tile.
#ifndef FATC_KV_SEQ_TILE_SIZE
#define FATC_KV_SEQ_TILE_SIZE    32
#endif
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if FATC_KV_SEQ_TILE_SIZE != 32 && (!defined(FP8_KV) || !defined(FATC_O_CT) || !defined(FATC_KV_DEV_TENSOR))
#error "Wide KV tile requires FP8 persistent O and device K/V tensors"
#endif)metal", "") R"metal(
#define FATC_TK    (FATC_KV_SEQ_TILE_SIZE / 16)      // kv frags
#define FATC_HEADDIM_TILE16_COUNT    (FATC_HEADDIM_SIZE_PER_SG / 16)     // head_dim frags
#define FATC_NEG   (-1.0e30f)

// Scalar score capacity per lane; cooperative indices are converted at the MMA boundary.
#define FATC_SCAP  (FATC_KV_SEQ_TILE_SIZE / 2)

#define FATC_HEADDIM_SIZE_PER_SG (HEAD_DIM / FATC_HEADDIM_NSG)
#if FATC_HEADDIM_NSG > 1 && !defined(FATC_O_CT)
#error "FATC_HEADDIM_NSG requires FATC_O_CT (only the persistent-CT PV path is d-sliced)"
#endif

// One destination coop tensor per PV output tile; expanded through
// FATC_O_FOREACH since cooperative tensors are not default-constructible.
#ifndef FATC_PV_N
#define FATC_PV_N 32
#endif
#if FATC_PV_N != 32 && FATC_PV_N != 64
#error "FATC_PV_N must be 32 or 64"
#endif
)metal" MNN_METAL_FP8_SOURCE(R"metal(#if FATC_PV_N != 32 && (!defined(FP8_KV) || !defined(FATC_O_CT) || !defined(FATC_KV_DEV_TENSOR))
#error "Wide PV requires FP8 persistent O and device K/V tensors"
#endif)metal", "") R"metal(
#if FATC_HEADDIM_SIZE_PER_SG % FATC_PV_N != 0
#error "D-slices must contain whole PV tiles"
#endif
#define FATC_OCAP (FATC_PV_N / 2)
#define FATC_HEADDIM_TILE_COUNT (FATC_HEADDIM_SIZE_PER_SG / FATC_PV_N)
#if FATC_HEADDIM_TILE_COUNT == 1
#define FATC_O_FOREACH(F) F(0, ct_o0)
#elif FATC_HEADDIM_TILE_COUNT == 2
#define FATC_O_FOREACH(F) F(0, ct_o0) F(1, ct_o1)
#elif FATC_HEADDIM_TILE_COUNT == 4
#define FATC_O_FOREACH(F) F(0, ct_o0) F(1, ct_o1) F(2, ct_o2) F(3, ct_o3)
#elif FATC_HEADDIM_TILE_COUNT == 8
#define FATC_O_FOREACH(F) F(0, ct_o0) F(1, ct_o1) F(2, ct_o2) F(3, ct_o3) \
                           F(4, ct_o4) F(5, ct_o5) F(6, ct_o6) F(7, ct_o7)
#else
#error "prefill_flash_attn_tc supports HEAD_DIM 64 / 128 / 256"
#endif

// QK accumulate width. FATC_QK_K32 doubles K per matmul2d (two 16-K frags)
// with the K=16 layout replicated and +16 offset in the upper half.
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
// A full-slice QK call avoids accumulator transfers without widening its destination.
#define FATC_QK_K FATC_HEADDIM_SIZE_PER_SG)metal", "#if 0") R"metal(
#elif defined(FATC_QK_K128)
#define FATC_QK_K 128
#elif defined(FATC_QK_K32)
#define FATC_QK_K 32
#else
#define FATC_QK_K 16
#endif
#define FATC_NH    (FATC_QK_K / 16)        // 16-K halves per QK call
#define FATC_TDK   (FATC_HEADDIM_SIZE_PER_SG / FATC_QK_K)  // QK accumulate steps

// PV accumulate width. FATC_PV_K32 / FATC_PV_K64 consumes the whole kv tile in one
// matmul2d, cutting PV call count. Layout matches QK's +16 upper-half K.
#ifdef FATC_PV_K64
#define FATC_PV_K 64
#elif defined(FATC_PV_K32)
#define FATC_PV_K 32
#else
#define FATC_PV_K 16
#endif
#define FATC_PV_NH (FATC_PV_K / 16)        // 16-K halves per PV call
#if (defined(FATC_PV_K32) || defined(FATC_PV_K64)) && !defined(FATC_O_CT)
#error "FATC_PV_K32/FATC_PV_K64 requires FATC_O_CT (only the persistent-CT PV path is wide-K)"
#endif

// Pass K/V to matmul2d as device-tensor slices instead of hand-filling the
// right input coop tensor; the matmul issues the loads itself.
#ifdef FATC_KV_DEV_TENSOR
#ifndef FATC_O_CT
#error "FATC_KV_DEV_TENSOR requires FATC_O_CT (only the persistent-CT PV path is generalized)"
#endif
#endif

// QK uses transpose_b (K stored [kv][d], supplied as [n=kv][k=d]); PV uses
// non-transposed B now that the V cache is row-major [kv][d] as well, so both
// device reads stay contiguous along d (4 consecutive halves per lane).
#define FATC_DESC_QK matmul2d_descriptor(16, FATC_KV_SEQ_TILE_SIZE, FATC_QK_K, false, true, true, \
                                       matmul2d_descriptor::mode::multiply_accumulate)
#define FATC_DESC_PV matmul2d_descriptor(16, FATC_PV_N, FATC_PV_K, false, false, true, \
                                       matmul2d_descriptor::mode::multiply_accumulate)

// Scalar tiles keep [column-fragment][row-half][four columns] order on both layouts.
static inline ushort fatc_col(ushort j) {
#ifdef MNN_METAL_COOP_PRE_G17
    return (j & 1) + (j >> 1) * 8;
#else
    return j;
#endif
}
static inline ushort fatc_acc_index(ushort i) {
#ifdef MNN_METAL_COOP_PRE_G17
    return (i & ~12) | ((i & 4) << 1) | ((i & 8) >> 1);
#else
    return i;
#endif
}
static inline ushort fatc_left_index(ushort i, ushort k) {
    return k == 32 ? fatc_acc_index(i) : i;
}
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
#define FATC_K_TYPE uchar)metal", "#if 0") R"metal(
#elif defined(QUANT_K)
#define FATC_K_TYPE char
#else
#define FATC_K_TYPE ftype
#endif
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
#define FATC_V_TYPE uchar)metal", "#if 0") R"metal(
#elif defined(QUANT_V)
#define FATC_V_TYPE char
#else
#define FATC_V_TYPE ftype
#endif

static inline ftype4 fatc_load4(const device ftype* p) {
#ifdef MNN_METAL_COOP_PRE_G17
    return ftype4(p[0], p[1], p[8], p[9]);
#else
    return *(const device ftype4*)p;
#endif
}
#ifdef QUANT_V
static inline float4 fatc_load_v_char4(const device char* p) {
#ifdef MNN_METAL_COOP_PRE_G17
    return float4(p[0], p[1], p[8], p[9]);
#else
    return float4(*(const device char4*)p);
#endif
}
#endif

kernel void prefill_flash_attn_tc(
    const device ftype* Q         [[buffer(0)]],
    device ftype* O               [[buffer(1)]],
    const device FATC_K_TYPE* K   [[buffer(2)]],
    const device FATC_V_TYPE* V   [[buffer(3)]],
    constant FaParam& param       [[buffer(4)]],
    constant int& seq_idx         [[buffer(5)]],
#ifdef HAS_MASK
    const device ftype* Mask      [[buffer(8)]],
#endif
#if defined(QUANT_K) && defined(DYNAMIC_QUANT_K)
    const device ftype* k_scales  [[buffer(9)]],
#endif
#if defined(QUANT_V) && defined(DYNAMIC_QUANT_V)
    const device ftype* v_scales  [[buffer(10)]],
#endif
    uint3 tgpig  [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const int hb = int(tgpig.y);
    const int b  = hb / param.head_num;
    const int h  = hb % param.head_num;
    const int kh = h / param.group;

    const int seq_q = param.query_seq_len;
    const int seq_k = param.key_seq_len;
    const int kv_valid_offset = seq_k - seq_q;
    const int kv_heads = param.head_num / param.group;
    // Each row group owns 16 queries; its SIMD-groups split the head dimension.
#ifdef FATC_QREV
    const int q_tiles = (param.q_seq_piece_len + FATC_Q_SEQ_TILE_SIZE - 1) / FATC_Q_SEQ_TILE_SIZE;
    const int q_tile  = q_tiles - 1 - int(tgpig.x);
#else
    const int q_tile  = int(tgpig.x);
#endif
    const int row_group = int(sgitg) / FATC_HEADDIM_NSG;
    const int d_group   = int(sgitg) % FATC_HEADDIM_NSG;
    const int q_block_base = q_tile * FATC_Q_SEQ_TILE_SIZE + seq_idx * param.q_seq_piece_len;
    const int q_row_base = q_block_base + row_group * 16;
    const int d_base = d_group * FATC_HEADDIM_SIZE_PER_SG;

    // Lanes own the same two rows, but pre-g17 packs pairs of columns instead of four consecutive columns.
    const ushort qid = tiisg >> 2;
    const ushort fm  = (qid & 4) | ((tiisg >> 1) & 3);
#ifdef MNN_METAL_COOP_PRE_G17
    const ushort fn  = ((tiisg >> 3) & 1) * 4 + (tiisg & 1) * 2;
#else
    const ushort fn  = ((qid & 2) | (tiisg & 1)) * 4;
#endif

    matmul2d<FATC_DESC_QK, metal::execution_simdgroup> mm;
    matmul2d<FATC_DESC_PV, metal::execution_simdgroup> mm_pv;

)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
    // Packed numeric tensors require 128-byte row strides, including in threadgroup memory.
    constexpr int q_rs = (FATC_HEADDIM_SIZE_PER_SG + 127) / 128 * 128;
    constexpr int p_rs = (FATC_KV_SEQ_TILE_SIZE + 127) / 128 * 128;
    threadgroup uchar q_storage[FATC_NSG * 16 * q_rs];
    threadgroup uchar p_storage[FATC_NSG * 16 * p_rs];
    auto* q_bytes = q_storage + int(sgitg) * 16 * q_rs;
    auto* p_bytes = p_storage + int(sgitg) * 16 * p_rs;
    auto t_q = tensor<threadgroup metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        q_bytes, dextents<int32_t, 2>(FATC_HEADDIM_SIZE_PER_SG, 16), array<int, 2>{1, q_rs});
    auto t_p = tensor<threadgroup metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        p_bytes, dextents<int32_t, 2>(FATC_KV_SEQ_TILE_SIZE, 16), array<int, 2>{1, p_rs});
    for (int quad = int(tiisg); quad < 16 * FATC_HEADDIM_SIZE_PER_SG / 4; quad += 32) {
        const int row = quad / (FATC_HEADDIM_SIZE_PER_SG / 4), d = (quad % (FATC_HEADDIM_SIZE_PER_SG / 4)) * 4;
        const int qr = q_row_base + row;
        const long off = ((long)b * seq_q * param.head_num + (long)qr * param.head_num + h) * HEAD_DIM + d_base + d;
        const float4 q = qr < seq_q ? float4(*(const device ftype4*)(Q + off)) : float4(0);
        *((threadgroup packed_vec<uchar, 4>*)(q_bytes + row * q_rs + d)) =
            pack<metal_fp8_e4m3_format>(q).as_storage_type();
    }
    // Causal KV limits differ per simdgroup; each owns disjoint scratch and synchronizes independently.
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif)metal", "") R"metal(

#ifdef FATC_KV_DEV_TENSOR
    // Handles span all seq_k rows of this kv head, so slice() also does the
    // tail-row edge checking that the staged path had to do by hand.
    const int kv_row_stride_t = param.batch * kv_heads * param.head_dim;
    const long kv_head_off = ((long)b * kv_heads + kh) * param.head_dim;
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
    // D64 heads can start halfway through the required 128-byte tensor alignment.
    const int kv_head_pad = int(kv_head_off % 128);)metal", "#if 0") R"metal(
#else
    constexpr int kv_head_pad = 0;
#endif
    const array<int, 2> kv_strides = {1, kv_row_stride_t};
    // Element type must be non-const: tensor_ops only accepts unqualified
    // element types. The handles are still only ever read.
    auto t_k = tensor<device fatc_kv_type, dextents<int32_t, 2>, tensor_inline>(
        (device fatc_kv_storage*)(K + kv_head_off - kv_head_pad),
        dextents<int32_t, 2>(param.head_dim + kv_head_pad, seq_k), kv_strides);
    auto t_v = tensor<device fatc_kv_type, dextents<int32_t, 2>, tensor_inline>(
        (device fatc_kv_storage*)(V + kv_head_off - kv_head_pad),
        dextents<int32_t, 2>(param.head_dim + kv_head_pad, seq_k), kv_strides);
#endif

#ifdef FATC_O_CT
    // One persistent coop_tensor destination per PV tile keeps O in
    // registers across the kv loop. Reference input CTs are grabbed once so
    // decltype() can spell out the destination CT type; they are shadowed
    // inside the inner loops.
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
    auto ct_a_ref = t_p.slice(0, 0);)metal", "#if 0") R"metal(
#else
    auto ct_a_ref = mm_pv.get_left_input_cooperative_tensor<float, ftype, float>();
#endif
#ifdef FATC_KV_DEV_TENSOR
    // The destination CT type depends on both operand types, so the reference B
    // must be the same tensor-slice type that run() will be handed below.
    auto ct_b_ref = t_v.slice(0, 0);
#else
    auto ct_b_ref = mm_pv.get_right_input_cooperative_tensor<float, ftype, float>();
#endif
    (void)ct_a_ref; (void)ct_b_ref;
    // MPP's __is_cooperative_tensor_type_v strips cv/ref but not the address
    // space, so a thread-space CT type must be unwrapped before being fed back.
#define FATC_DECL_O(IDX, CT) \
    auto CT = mm_pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a_ref)>, metal::remove_addrspace_t<decltype(ct_b_ref)>, float>();
    FATC_O_FOREACH(FATC_DECL_O)
#undef FATC_DECL_O
#define FATC_ZERO_O(IDX, CT) CT[i] = 0.0f;
    for (ushort i = 0; i < FATC_OCAP; i++) {
        FATC_O_FOREACH(FATC_ZERO_O)
    }
#undef FATC_ZERO_O
#else
    // O accumulator: HEAD_DIM/32 destination tiles of 16x32, 16 floats each.
    float o_acc[FATC_HEADDIM_TILE_COUNT][16];
    for (int t = 0; t < FATC_HEADDIM_TILE_COUNT; t++) {
        for (int i = 0; i < 16; i++) {
            o_acc[t][i] = 0.0f;
        }
    }
#endif
    // A lane owns exactly two query rows (fm and fm+8), so the softmax state is
    // two running maxima and two running sums.
    float run_max[2] = {FATC_NEG, FATC_NEG};
    float run_sum[2] = {0.0f, 0.0f};

    const int q_row_stride = param.head_num * param.head_dim;
    const int k_row_stride = param.batch * kv_heads * param.head_dim;
    const int v_row_stride = param.batch * kv_heads * param.head_dim;
    const device ftype* q_lane = Q + ((long)b * seq_q * param.head_num + h) * param.head_dim
                                  + (long)(q_row_base + int(fm)) * q_row_stride + int(fn) + d_base;
    const device FATC_K_TYPE* k_head = K + ((long)b * kv_heads + kh) * param.head_dim + int(fn) + d_base;
    const device FATC_V_TYPE* v_head = V + ((long)b * kv_heads + kh) * param.head_dim + int(fn);

    // Tile-level causal bounds: blocks fully above the diagonal never run, and
    // blocks fully below it skip masking entirely.
#if FATC_HEADDIM_NSG > 1
    const int kv_lim = min(seq_k, q_block_base + FATC_Q_SEQ_TILE_SIZE + kv_valid_offset);
#else
    const int kv_lim = min(seq_k, q_row_base + 16 + kv_valid_offset);
#endif
    const int kv_no_mask_end = q_row_base + kv_valid_offset;
    const int q_valid_rows = seq_q - q_row_base;   // rows >= this are padding

#if defined(FATC_Q_CT)
    // Reuse the QK left operands across all KV tiles.
#if FATC_TDK == 1
#define FATC_Q_FOREACH(F) F(0, ct_q0)
#elif FATC_TDK == 2
#define FATC_Q_FOREACH(F) F(0, ct_q0) F(1, ct_q1)
#elif FATC_TDK == 4
#define FATC_Q_FOREACH(F) F(0, ct_q0) F(1, ct_q1) F(2, ct_q2) F(3, ct_q3)
#elif FATC_TDK == 8
#define FATC_Q_FOREACH(F) F(0, ct_q0) F(1, ct_q1) F(2, ct_q2) F(3, ct_q3) \
                           F(4, ct_q4) F(5, ct_q5) F(6, ct_q6) F(7, ct_q7)
#else
#error "FATC_Q_CT expects FATC_TDK in {1, 2, 4, 8}"
#endif
#define FATC_FILL_Q(dd, ctq)                                                                      \
    {                                                                                              \
        for (ushort h = 0; h < FATC_NH; h++) {                                                    \
            const device ftype* qp = q_lane + ((dd) * FATC_NH + int(h)) * 16;                     \
            for (ushort g = 0; g < 2; g++) {                                                       \
                const bool row_ok = (int(fm) + g * 8) < q_valid_rows;                              \
                ftype4 qv = row_ok ? fatc_load4(qp + g * 8 * q_row_stride) : ftype4(0);             \
                for (ushort j = 0; j < 4; j++) {                                                   \
                    ctq[fatc_left_index(h * 8 + g * 4 + j, FATC_QK_K)] = qv[j]; \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
    }
#define FATC_DECL_Q(IDX, CT) auto CT = mm.get_left_input_cooperative_tensor<ftype, ftype, float>();
    FATC_Q_FOREACH(FATC_DECL_Q)
#undef FATC_DECL_Q
    FATC_Q_FOREACH(FATC_FILL_Q)
#undef FATC_FILL_Q
#elif defined(FATC_Q_REG) && !defined(MNN_METAL_COOP_PRE_G17)
    // Load Q for this q-tile once; reuse across every kv0 tile.
    // Footprint per lane is FATC_HEADDIM_TILE16_COUNT*8 halves = HEAD_DIM/2 bytes: 128 B at
    // HEAD_DIM=128, 256 B at HEAD_DIM=256. Watch occupancy if HEAD_DIM grows.
    ftype q_reg[FATC_HEADDIM_TILE16_COUNT][8];
    for (int dd = 0; dd < FATC_HEADDIM_TILE16_COUNT; dd++) {
        const device ftype* qp = q_lane + dd * 16;
        for (ushort g = 0; g < 2; g++) {
            const bool row_ok = (int(fm) + g * 8) < q_valid_rows;
            ftype4 qv = row_ok ? fatc_load4(qp + g * 8 * q_row_stride) : ftype4(0);
            for (ushort j = 0; j < 4; j++) {
                q_reg[dd][g * 4 + j] = qv[j];
            }
        }
    }
#endif

#if FATC_HEADDIM_NSG > 1
    threadgroup float s_xchg[FATC_NSG][32 * FATC_SCAP];
#endif

    for (int kv0 = 0; kv0 < kv_lim; kv0 += FATC_KV_SEQ_TILE_SIZE) {
        // ---- QK: S[16 q][FATC_KV_SEQ_TILE_SIZE kv], accumulated over head_dim ----
        float s_acc[FATC_SCAP];
        for (int i = 0; i < FATC_SCAP; i++) {
            s_acc[i] = 0.0f;
        }
        for (int dd = 0; dd < FATC_TDK; dd++) {
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
            auto ct_a = t_q.slice(dd * FATC_QK_K, 0);)metal", "#if 0") R"metal(
#elif defined(FATC_Q_CT)
#if FATC_TDK == 1
            thread auto& ct_a = ct_q0;
#elif FATC_TDK == 2
            thread auto& ct_a = (dd == 0) ? ct_q0 : ct_q1;
#elif FATC_TDK == 4
            thread auto& ct_a = (dd == 0) ? ct_q0 : (dd == 1) ? ct_q1 : (dd == 2) ? ct_q2 : ct_q3;
#else
            thread auto& ct_a = (dd == 0) ? ct_q0 : (dd == 1) ? ct_q1 : (dd == 2) ? ct_q2
                              : (dd == 3) ? ct_q3 : (dd == 4) ? ct_q4 : (dd == 5) ? ct_q5
                              : (dd == 6) ? ct_q6 : ct_q7;
#endif
#else
            auto ct_a = mm.get_left_input_cooperative_tensor<ftype, ftype, float>();
#endif
#ifdef FATC_KV_DEV_TENSOR
            // B operand is the K tile itself: origin (k = dd*QK_K, n = this
            // tile's first kv row), extents from the descriptor. No per-lane fill.
            auto ct_b = t_k.slice(kv_head_pad + d_base + dd * FATC_QK_K, kv0);
#else
            auto ct_b = mm.get_right_input_cooperative_tensor<ftype, ftype, float>();
#endif
#ifdef FATC_Q_CT
            auto ct_c = mm.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_q0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
#else
            auto ct_c = mm.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
#endif

)metal" MNN_METAL_FP8_SOURCE(R"metal(#if defined(FP8_KV)
            // Q was quantized before the KV loop; scaling follows FP32 accumulation.)metal", "#if 0") R"metal(
#elif defined(FATC_Q_CT)
            // A was filled once before the kv loop.
#elif defined(FATC_Q_REG) && !defined(MNN_METAL_COOP_PRE_G17)
            // K=32 extends the K=16 A layout along K: element i sits at
            // (k = fn + (i&3) + ((i>>3)&1)*16, m = fm + ((i>>2)&1)*8), i.e.
            // 16-K frag (i>>3) of this step.
            for (ushort i = 0; i < FATC_QK_K / 2; i++) {
                ct_a[i] = q_reg[dd * FATC_NH + (i >> 3)][i & 7];
            }
#else
            for (ushort h = 0; h < FATC_NH; h++) {
                // A[m=q][k=d]: k = fn + (j&3) + h*16, m = fm + (j>>2)*8
                const device ftype* qp = q_lane + (dd * FATC_NH + h) * 16;
                for (ushort g = 0; g < 2; g++) {
                    const bool row_ok = (int(fm) + g * 8) < q_valid_rows;
                    ftype4 qv = row_ok ? fatc_load4(qp + g * 8 * q_row_stride) : ftype4(0);
                    for (ushort j = 0; j < 4; j++) {
                        ct_a[fatc_left_index(h * 8 + g * 4 + j, FATC_QK_K)] = qv[j];
                    }
                }
            }
#endif
#if defined(FATC_KV_DEV_TENSOR)
            // no B fill: matmul2d reads the K tile directly
#else
#ifdef MNN_METAL_COOP_PRE_G17
            const long headOffset = ((long)b * kv_heads + kh) * param.head_dim;
#if defined(QUANT_K) && defined(DYNAMIC_QUANT_K)
            // Share each token's scale and bias across its D slices. Loading them per slot
            // in flattened operand order produces incorrect results on G16 at HEAD_DIM=64.
            #pragma unroll
            for (ushort j = 0; j < 8; ++j) {
                const int kv = kv0 + fn + (j & 1) + (j >> 1) * 8;
                const int k_tok = kv * param.batch + b;
                const bool validKv = kv < seq_k;
                const float ks = validKv ? float(k_scales[k_tok * 2]) : 0.0f;
                const float kb = validKv ? float(k_scales[k_tok * 2 + 1]) : 0.0f;
                #pragma unroll
                for (ushort i = 0; i < FATC_QK_K / 8; ++i) {
                    const int d = d_base + dd * FATC_QK_K + fm + i * 8;
                    ftype kval = ftype(0);
                    if (validKv) {
                        kval = ftype(float(K[headOffset + (long)kv * k_row_stride + d]) * ks + kb);
                    }
                    ct_b[i * 8 + j] = kval;
                }
            }
#else
            // Keep cooperative operand indices static on older GPU compilers.
            #pragma unroll
            for (ushort i = 0; i < FATC_QK_K; ++i) {
                const int d = d_base + dd * FATC_QK_K + fm + (i >> 3) * 8;
                const int kv = kv0 + fn + (i & 1) + ((i >> 1) & 3) * 8;
                ftype kval = ftype(0);
                if (kv < seq_k) {
#ifdef QUANT_K
                    kval = ftype(float(K[headOffset + (long)kv * k_row_stride + d]) * param.k_scale);
#else
                    kval = K[headOffset + (long)kv * k_row_stride + d];
#endif
                }
                ct_b[i] = kval;
            }
#endif
#else
            // B stored [n=kv][k=d]: k = fn + (j&3) + h*16, n = fm + g*8 + f*16
            for (ushort h = 0; h < FATC_NH; h++) {
                const device FATC_K_TYPE* kp = k_head + (dd * FATC_NH + h) * 16;
                for (ushort f = 0; f < 2; f++) {
                for (ushort g = 0; g < 2; g++) {
                        const int kv = kv0 + int(fm) + g * 8 + f * 16;
                        ftype4 kvv = ftype4(0);
                        if (kv < seq_k) {
#ifdef QUANT_K
#ifdef DYNAMIC_QUANT_K
                            const int k_tok = kv * param.batch + b;
                            const float ks = float(k_scales[k_tok * 2]);
                            const float kb = float(k_scales[k_tok * 2 + 1]);
                            kvv = ftype4(float4(*(const device char4*)(kp + kv * k_row_stride)) * ks + kb);
#else
                            kvv = ftype4(float4(*(const device char4*)(kp + kv * k_row_stride)) * param.k_scale);
#endif
#else
                            kvv = *(const device ftype4*)(kp + kv * k_row_stride);
#endif
                        }
                    for (ushort j = 0; j < 4; j++) {
                            ct_b[h * 16 + f * 8 + g * 4 + j] = kvv[j];
                        }
                    }
                }
            }
#endif
#endif
            // D capacity is K-independent (it tracks N), so the accumulate
            // carry-in fill is the same for both QK widths.
            for (ushort i = 0; i < FATC_SCAP; i++) {
                ct_c[fatc_acc_index(i)] = s_acc[i];
            }
            mm.run(ct_a, ct_b, ct_c);
            for (ushort i = 0; i < FATC_SCAP; i++) {
                s_acc[i] = ct_c[fatc_acc_index(i)];
            }
        }

#if FATC_HEADDIM_NSG > 1
        {
            threadgroup float* slot = &s_xchg[sgitg][int(tiisg) * FATC_SCAP];
            for (ushort i = 0; i < FATC_SCAP; i++) {
                slot[i] = s_acc[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int rg = row_group * FATC_HEADDIM_NSG;
            for (ushort i = 0; i < FATC_SCAP; i++) {
                float v = s_xchg[rg][int(tiisg) * FATC_SCAP + i];
                for (int p = 1; p < FATC_HEADDIM_NSG; p++) {
                    v += s_xchg[rg + p][int(tiisg) * FATC_SCAP + i];
                }
                s_acc[i] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif

        // Scale the complete FP32 dot product (including all head-dim shards).
        // Scaling FP16 Q first can overflow even when the final score is finite.
        for (ushort i = 0; i < FATC_SCAP; i++) {
            s_acc[i] = (s_acc[i] * param.scale) * M_LOG2E_F;
        }

        // ---- mask, in the scalar score layout ----
        const bool tile_all_valid = (kv0 + FATC_KV_SEQ_TILE_SIZE - 1) <= kv_no_mask_end && (kv0 + FATC_KV_SEQ_TILE_SIZE) <= seq_k;
        if (!tile_all_valid) {
            for (ushort i = 0; i < FATC_SCAP; i++) {
                const int qr = q_row_base + int(fm) + ((i >> 2) & 1) * 8;
                const int kv = kv0 + int(fn) + fatc_col(i & 3) + (i >> 3) * 16;
                const bool ok = (kv < seq_k) && (kv <= qr + kv_valid_offset);
                s_acc[i] = ok ? s_acc[i] : FATC_NEG;
            }
        }
#ifdef HAS_MASK
        for (ushort i = 0; i < FATC_SCAP; i++) {
            const int qr = q_row_base + int(fm) + ((i >> 2) & 1) * 8;
            const int kv = kv0 + int(fn) + fatc_col(i & 3) + (i >> 3) * 16;
            if (s_acc[i] > FATC_NEG && kv < seq_k && qr < seq_q) {
                s_acc[i] += M_LOG2E_F * float(Mask[fatc_mask_offset(param, b, h, qr, kv)]);
            }
        }
#endif

        // ---- online softmax; element i belongs to row half (i>>2)&1 ----
        float m_new[2] = {run_max[0], run_max[1]};
        for (ushort i = 0; i < FATC_SCAP; i++) {
            const ushort r = (i >> 2) & 1;
            m_new[r] = max(m_new[r], s_acc[i]);
        }
        float tile_sum[2] = {0.0f, 0.0f};
        float factor[2];
    for (int r = 0; r < 2; r++) {
            // Row-mates are the lanes differing in bits 0 and 3.
            m_new[r] = max(m_new[r], simd_shuffle_xor(m_new[r], 1u));
            m_new[r] = max(m_new[r], simd_shuffle_xor(m_new[r], 8u));
        }
        for (ushort i = 0; i < FATC_SCAP; i++) {
            const ushort r = (i >> 2) & 1;
            const float p = exp2(s_acc[i] - m_new[r]);
            s_acc[i] = p;
            tile_sum[r] += p;
        }
        for (int r = 0; r < 2; r++) {
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifndef FATC_FP8_OUTPUT)metal", "#if 1") R"metal(
            tile_sum[r] += simd_shuffle_xor(tile_sum[r], 1u);
            tile_sum[r] += simd_shuffle_xor(tile_sum[r], 8u);
#endif
            factor[r] = (run_max[r] == FATC_NEG) ? 0.0f : exp2(run_max[r] - m_new[r]);
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifndef FATC_FP8_OUTPUT)metal", "#if 1") R"metal(
            run_sum[r] = run_sum[r] * factor[r] + tile_sum[r];
#endif
            run_max[r] = m_new[r];
        }
#ifdef FATC_O_CT
#define FATC_RESCALE_O(IDX, CT) CT[fatc_acc_index(i)] *= f;
        for (ushort i = 0; i < FATC_OCAP; i++) {
            const float f = factor[(i >> 2) & 1];
            FATC_O_FOREACH(FATC_RESCALE_O)
        }
#undef FATC_RESCALE_O
#else
    for (int t = 0; t < FATC_HEADDIM_TILE_COUNT; t++) {
        for (ushort i = 0; i < 16; i++) {
                o_acc[t][i] *= factor[(i >> 2) & 1];
            }
        }
#endif

#ifdef FATC_O_CT
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort frag = 0; frag < FATC_TK; frag++) {
            for (ushort r = 0; r < 2; r++) {
                const ushort i = frag * 8 + r * 4;
                const float4 p = float4(s_acc[i], s_acc[i + 1], s_acc[i + 2], s_acc[i + 3]);
                *((threadgroup packed_vec<uchar, 4>*)(p_bytes + (int(fm) + r * 8) * p_rs + int(fn) + frag * 16)) =
                    pack<metal_fp8_e4m3_format>(p).as_storage_type();
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif)metal", "") R"metal(
        // Persistent-CT PV: run() accumulates into ct_oX directly, so the
        // per-iteration ct_c pack/unpack goes away and O never leaves regs.
        // FATC_PV_NH kv frags per call, so FATC_TK/FATC_PV_NH steps.
        for (int ik = 0; ik < FATC_TK / FATC_PV_NH; ik++) {
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FP8_KV
            auto ct_a = t_p.slice(ik * FATC_PV_K, 0);)metal", "#if 0") R"metal(
#else
            auto ct_a = mm_pv.get_left_input_cooperative_tensor<float, ftype, float>();
            for (ushort j = 0; j < 8 * FATC_PV_NH; j++) {
                ct_a[fatc_left_index(j, FATC_PV_K)] = s_acc[ik * 8 * FATC_PV_NH + j];
            }
#endif
#ifdef FATC_KV_DEV_TENSOR
            // V straight from the tile: origin (n = T_IDX*FATC_PV_N along head_dim,
            // k = this call's kv frag base).
            // run() takes non-const lvalue refs, so the slice must be named.
#define FATC_PV_ONE(T_IDX, CT_O) \
            { \
                auto ct_b = t_v.slice(kv_head_pad + d_base + (T_IDX) * FATC_PV_N, kv0 + ik * FATC_PV_K); \
                mm_pv.run(ct_a, ct_b, CT_O); \
            }
#else
#ifdef QUANT_V
#ifdef DYNAMIC_QUANT_V
            const device ftype* batch_v_scales = v_scales + (long)b * param.max_kv_len * 2;
#define FATC_LOAD_V4(ptr, kv_idx) \
    ftype4(fatc_load_v_char4(ptr) * float(batch_v_scales[(kv_idx) * 2]) + float(batch_v_scales[(kv_idx) * 2 + 1]))
#else
#define FATC_LOAD_V4(ptr, kv_idx) ftype4(fatc_load_v_char4(ptr) * param.v_scale)
#endif
#else
#define FATC_LOAD_V4(ptr, kv_idx) fatc_load4(ptr)
#endif
#define FATC_PV_ONE(T_IDX, CT_O) \
            { \
                auto ct_b = mm_pv.get_right_input_cooperative_tensor<float, ftype, float>(); \
                for (ushort hh = 0; hh < FATC_PV_NH; hh++) { \
                for (ushort f = 0; f < 2; f++) { \
                    for (ushort g = 0; g < 2; g++) { \
                        const int kv = kv0 + (ik * FATC_PV_NH + hh) * 16 + int(fm) + g * 8; \
                        ftype4 vv = (kv < seq_k) ? FATC_LOAD_V4(v_head + (long)kv * v_row_stride + d_base + (T_IDX) * 32 + f * 16, kv) : ftype4(0); \
                        for (ushort j = 0; j < 4; j++) { \
                            const ushort i = hh * 16 + f * 8 + g * 4 + j; \
                            ct_b[fatc_acc_index(i)] = vv[j]; \
                        } \
                    } \
                } \
                } \
                mm_pv.run(ct_a, ct_b, CT_O); \
            }
#endif
            FATC_O_FOREACH(FATC_PV_ONE)
#undef FATC_PV_ONE
        }
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FATC_FP8_OUTPUT
        // Issue PV before the independent row reduction. Preserve the original fused FP32 rounding.
        for (int r = 0; r < 2; r++) {
            tile_sum[r] += simd_shuffle_xor(tile_sum[r], 1u);
            tile_sum[r] += simd_shuffle_xor(tile_sum[r], 8u);
            run_sum[r] = fma(run_sum[r], factor[r], tile_sum[r]);
        }
#endif)metal", "") R"metal(
#else
        // ---- PV: O[16 q][32 d] += P[16 q][16 kv] * V ----
        // P needs no shuffling: the QK destination element carrying (m, kv) is
        // exactly the one the PV left operand wants at (m, k=kv).
        for (int ik = 0; ik < FATC_TK; ik++) {
    for (int t = 0; t < FATC_HEADDIM_TILE16_COUNT / 2; t++) {
                auto ct_a = mm_pv.get_left_input_cooperative_tensor<float, ftype, float>();
                auto ct_b = mm_pv.get_right_input_cooperative_tensor<float, ftype, float>();
                auto ct_c = mm_pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

                for (ushort j = 0; j < 8; j++) {
                    ct_a[j] = s_acc[ik * 8 + (j >> 2) * 4 + (j & 3)];
                }
                // B stored [k=kv][n=d]: k = kv0 + ik*16 + fm + g*8,
                // n = d = t*32 + fn + f*16 + (j&3) (4 consecutive)
            for (ushort f = 0; f < 2; f++) {
            for (ushort g = 0; g < 2; g++) {
                        const int kv = kv0 + ik * 16 + int(fm) + g * 8;
                        ftype4 vv = fatc_load4(v_head + (long)kv * v_row_stride + t * 32 + f * 16);
                for (ushort j = 0; j < 4; j++) {
                            const ushort i = f * 8 + g * 4 + j;
                            ct_b[fatc_acc_index(i)] = vv[j];
                            ct_c[fatc_acc_index(i)] = o_acc[t][i];
                        }
                    }
                }
                mm_pv.run(ct_a, ct_b, ct_c);
        for (ushort i = 0; i < 16; i++) {
                    o_acc[t][i] = ct_c[fatc_acc_index(i)];
                }
            }
        }
#endif
    }

    float inv_s[2];
    for (int r = 0; r < 2; r++) {
        inv_s[r] = (run_sum[r] > 0.0f) ? (1.0f / run_sum[r]) : 0.0f;
    }
#ifdef FATC_O_CT
    // Unpack the persistent destination CTs into a scalar array once, so the
    // existing store loop below stays generic.
    float o_acc[FATC_HEADDIM_TILE_COUNT][FATC_OCAP];
#define FATC_UNPACK_O(IDX, CT) o_acc[IDX][i] = CT[fatc_acc_index(i)];
    for (ushort i = 0; i < FATC_OCAP; i++) {
        FATC_O_FOREACH(FATC_UNPACK_O)
    }
#undef FATC_UNPACK_O
#endif
)metal" MNN_METAL_FP8_SOURCE(R"metal(#ifdef FATC_FP8_OUTPUT
    if (param.pack_output) {
        // D128, full query tiles. Preserve the FP16 rounding of the C4 store before packing.
        for (ushort r = 0; r < 2; ++r) {
            const int qr = q_row_base + int(fm) + r * 8;
            const long off = ((long)qr * param.head_num + h) * param.head_dim;
            for (int tile = 0; tile < 2; ++tile) {
                uint4 words;
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int t = tile * 2 + (z >> 1);
                    const int i = 4 * r + 8 * (z & 1);
                    const float4 v(o_acc[t][i], o_acc[t][i + 1], o_acc[t][i + 2], o_acc[t][i + 3]);
                    const half4 rounded = half4(v * inv_s[r]);
                    words[z] = as_type<uint>(pack<metal_fp8_e4m3_format>(float4(rounded)).as_storage_type());
                }
                for (int z = 0; z < 4; ++z) {
                    ((device uint*)O)[off / 4 + tile * 16 + fn / 4 + z * 4] = words[z];
                }
            }
        }
        return;
    }
#endif)metal", "") R"metal(
    for (int t = 0; t < FATC_HEADDIM_TILE_COUNT; t++) {
        for (ushort i = 0; i < FATC_OCAP; i++) {
            const ushort r = (i >> 2) & 1;
            const int qr = q_row_base + int(fm) + r * 8;
            if (qr >= seq_q) {
                continue;
            }
            const int d = d_base + t * FATC_PV_N + int(fn) + fatc_col(i & 3) + (i >> 3) * 16;
            const float v = o_acc[t][i] * inv_s[r];
#ifdef ATTENTION_C4
            long o_off = (long)(h * (param.head_dim / 4) + (d / 4)) * 4 * param.batch * seq_q
                       + (long)(b * seq_q + qr) * 4
                       + (d & 3);
#else
            long o_off = ((long)(b * seq_q + qr) * param.head_num + h) * param.head_dim + d;
#endif
            O[o_off] = ftype(v);
        }
    }
}
)metal");

// prefill_flash_attn_sg -- fused prefill without tensor cooperative inputs.
// Macros: ftype, HEAD_DIM (64/128), HAS_MASK, ATTENTION_C4, FASG_LOADBATCH/FASG_VB.
static inline MNN_METAL_SHADER(gPrefillFlashAttnSg, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;

struct FaParam {
    int query_seq_len;
    int q_seq_piece_len;
    int key_seq_len;
    int head_num;
    int group;
    int head_dim;
    float scale;
    int max_kv_len;
    int batch;
    int kv_align_len;
    int mask_batch;
    int mask_head_num;
    int mask_q_len;
    int mask_k_len;
    float v_scale;
    float k_scale;
};

static inline long fasg_mask_offset(constant FaParam& param, int b, int hn, int q, int k) {
    int mask_b = param.mask_batch <= 1 ? 0 : b;
    int mask_h = param.mask_head_num <= 1 ? 0 : hn;
    int mask_q = param.mask_q_len <= 1 ? 0 : min(q, param.mask_q_len - 1);
    int mask_k_start = max(param.key_seq_len - param.mask_k_len, 0);
    int local_k = param.mask_k_len <= 1 ? 0 : clamp(k - mask_k_start, 0, param.mask_k_len - 1);
    return (((long)(mask_b) * param.mask_head_num + mask_h) * param.mask_q_len + mask_q) * (long)param.mask_k_len + local_k;
}

static inline short2 fasg_frag_coord(ushort lane) {
    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + short(lane % 2) * 2;
    return short2(fn, fm);
}

static inline thread float2& fasg_elems(thread simdgroup_float8x8& m) {
    return reinterpret_cast<thread float2&>(m.thread_elements());
}
static inline thread half2& fasg_elems_h(thread simdgroup_half8x8& m) {
    return reinterpret_cast<thread half2&>(m.thread_elements());
}

// BQ is FASG_NSG * 8: 8 q rows per simdgroup times the simdgroup count. 8
// simdgroups (256 threads) give a 64-row q tile for head_dim <= 128; head_dim=256
// uses 4 simdgroups (32-row q tile) to stay well within 32 KB smem and register budget.
#ifndef FASG_NSG
#define FASG_NSG    8
#endif
#define FASG_PAD    8
#define FASG_BQ     (FASG_NSG * 8)
#if HEAD_DIM < 128
#define FASG_BK     32
#else
#define FASG_BK     16
#endif
#define FASG_LDQ    (HEAD_DIM + FASG_PAD)
#define FASG_LDV    (HEAD_DIM + FASG_PAD)
#define FASG_NK     (FASG_BK / 8)
#define FASG_ND     (HEAD_DIM / 8)

// FASG_VB: how many V fragments FASG_LOADBATCH issues before any MMA consumes
// one. The host only sets LOADBATCH when FASG_VB divides FASG_ND.
#ifndef FASG_VB
#define FASG_VB     4
#endif

#ifdef QUANT_K
#define FASG_K_TYPE char
#define FASG_K4_TYPE char4
#else
#define FASG_K_TYPE ftype
#define FASG_K4_TYPE ftype4
#endif

#ifdef QUANT_V
#define FASG_V_TYPE char
#define FASG_V4_TYPE char4
#else
#define FASG_V_TYPE ftype
#define FASG_V4_TYPE ftype4
#endif

// Stage one kv tile into smem, coalesced along head_dim. Rows past seq_k are
// zero-filled; the softmax masks them out regardless.
static inline void fasg_stage_kv(threadgroup half* Ks, threadgroup half* Vs,
                                 const device FASG_K_TYPE* k_head, const device FASG_V_TYPE* v_head,
#if defined(QUANT_K) && defined(DYNAMIC_QUANT_K)
                                 const device ftype* k_scales,
#endif
#if defined(QUANT_V) && defined(DYNAMIC_QUANT_V)
                                 const device ftype* v_scales,
#endif
                                 constant FaParam& param, int b,
                                 int kv_block, int seq_k, int k_row_stride, int tid) {
    for (int i = tid; i < FASG_BK * (HEAD_DIM / 4); i += FASG_NSG * 32) {
        int kv_local = i / (HEAD_DIM / 4);
        int d = (i % (HEAD_DIM / 4)) * 4;
        int kv_abs = kv_block + kv_local;
        half4 k4 = half4(0.0h);
        half4 v4 = half4(0.0h);
        if (kv_abs < seq_k) {
            const long row = (long)kv_abs * k_row_stride + d;
#ifdef QUANT_K
#ifdef DYNAMIC_QUANT_K
            int k_tok = kv_abs * param.batch + b;
            float ks = float(k_scales[k_tok * 2]);
            float kb = float(k_scales[k_tok * 2 + 1]);
            k4 = half4(float4(*(const device FASG_K4_TYPE*)(k_head + row)) * ks + kb);
#else
            k4 = half4(float4(*(const device FASG_K4_TYPE*)(k_head + row)) * param.k_scale);
#endif
#else
            k4 = half4(*(const device FASG_K4_TYPE*)(k_head + row));
#endif
#ifdef QUANT_V
#ifdef DYNAMIC_QUANT_V
            long v_tok = (long)b * param.max_kv_len + kv_abs;
            float vs = float(v_scales[v_tok * 2]);
            float vb = float(v_scales[v_tok * 2 + 1]);
            v4 = half4(float4(*(const device FASG_V4_TYPE*)(v_head + row)) * vs + vb);
#else
            v4 = half4(float4(*(const device FASG_V4_TYPE*)(v_head + row)) * param.v_scale);
#endif
#else
            v4 = half4(*(const device FASG_V4_TYPE*)(v_head + row));
#endif
        }
        *((threadgroup half4*)&Ks[kv_local * FASG_LDV + d]) = k4;
        *((threadgroup half4*)&Vs[kv_local * FASG_LDV + d]) = v4;
    }
}

kernel void prefill_flash_attn_sg(
    const device ftype* Q           [[buffer(0)]],
    device ftype* O                 [[buffer(1)]],
    const device FASG_K_TYPE* K     [[buffer(2)]],
    const device FASG_V_TYPE* V     [[buffer(3)]],
    constant FaParam& param         [[buffer(4)]],
    constant int& seq_idx           [[buffer(5)]],
    constant int& kv_start_arg      [[buffer(6)]],
    constant int& kv_len_arg        [[buffer(7)]],
#ifdef HAS_MASK
    const device ftype* Mask        [[buffer(8)]],
#endif
#if defined(QUANT_K) && defined(DYNAMIC_QUANT_K)
    const device ftype* k_scales    [[buffer(9)]],
#endif
#if defined(QUANT_V) && defined(DYNAMIC_QUANT_V)
    const device ftype* v_scales    [[buffer(10)]],
#endif
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const int block_q = int(tgpig.x);
    const int hb      = int(tgpig.y);
    const int b       = hb / param.head_num;
    const int h       = hb % param.head_num;
    const int kh      = h / param.group;
    const int seq_q   = param.query_seq_len;
    const int seq_k   = param.key_seq_len;
    const int kv_heads = param.head_num / param.group;
    const int kv_valid_offset = seq_k - seq_q;
    const int q_row_base = block_q * FASG_BQ + seq_idx * param.q_seq_piece_len;
    const int tid = int(sgitg) * 32 + int(tiisg);
    const int q_row_sg = int(sgitg) * 8;
    const short2 fcoord = fasg_frag_coord(tiisg);
    const int fn = int(fcoord.x);
    const int fm = int(fcoord.y);

    // Qs is dead once mQreg is loaded, so Ks/Vs reuse the same threadgroup storage.
    threadgroup union {
        half Qs[FASG_BQ * FASG_LDQ];
        struct {
            half Ks[FASG_BK * FASG_LDV];
            half Vs[FASG_BK * FASG_LDV];
        } kv;
    } smem;
    threadgroup half* Qs = smem.Qs;
    threadgroup half* Ks = smem.kv.Ks;
    threadgroup half* Vs = smem.kv.Vs;

    const int k_row_stride = param.batch * kv_heads * HEAD_DIM;

    // Cooperative Q load, coalesced along head_dim.
    for (int i = tid; i < FASG_BQ * (HEAD_DIM / 4); i += FASG_NSG * 32) {
        int row = i / (HEAD_DIM / 4);
        int col = (i % (HEAD_DIM / 4)) * 4;
        int q_abs = q_row_base + row;
        half4 v = half4(0.0h);
        if (q_abs < seq_q) {
            long q_off = ((long)(b * seq_q + q_abs) * param.head_num + h) * param.head_dim + col;
            v = half4(*(const device ftype4*)(Q + q_off));
        }
        *((threadgroup half4*)&Qs[row * FASG_LDQ + col]) = v;
    }

    simdgroup_float8x8 mO[FASG_ND];
    for (int i = 0; i < FASG_ND; i++) {
        mO[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    float M = -INFINITY;
    float S = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Q is a kv-loop invariant; keep its ND fragments in registers so the QK
    // loop issues one smem load per MMA instead of two.
    simdgroup_half8x8 mQreg[FASG_ND];
    for (int dd = 0; dd < FASG_ND; dd++) {
        simdgroup_load(mQreg[dd], Qs + q_row_sg * FASG_LDQ + dd * 8, FASG_LDQ);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int kv_lo = kv_start_arg;
    const int kv_hi = kv_start_arg + kv_len_arg;
    const device FASG_K_TYPE* k_head = K + ((long)b * kv_heads + kh) * HEAD_DIM;
    const device FASG_V_TYPE* v_head = V + ((long)b * kv_heads + kh) * HEAD_DIM;
    // Last kv column any q row in this tile can attend to.
    const int max_attend_k = q_row_base + FASG_BQ - 1 + kv_valid_offset;

    for (int kv_block = kv_lo; kv_block < kv_hi; kv_block += FASG_BK) {
        if (kv_block > max_attend_k) {
            break;
        }

        fasg_stage_kv(Ks, Vs, k_head, v_head,
#if defined(QUANT_K) && defined(DYNAMIC_QUANT_K)
                      k_scales,
#endif
#if defined(QUANT_V) && defined(DYNAMIC_QUANT_V)
                      v_scales,
#endif
                      param, b, kv_block, seq_k, k_row_stride, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 mS[FASG_NK];
        for (int kf = 0; kf < FASG_NK; kf++) {
            mS[kf] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
#ifdef FASG_LOADBATCH
        // Issue every K load for this slab before any MMA consumes it so loads
        // overlap with MMAs; indices must be compile-time constants, so the
        // batch loops stay fully unrolled.
#pragma clang loop unroll(full)
        for (int dd = 0; dd < FASG_ND; dd++) {
            simdgroup_half8x8 mKb[FASG_NK];
#pragma clang loop unroll(full)
            for (int kf = 0; kf < FASG_NK; kf++) {
                simdgroup_load(mKb[kf], Ks + kf * 8 * FASG_LDV + dd * 8, FASG_LDV, ulong2(0, 0), true);
            }
#pragma clang loop unroll(full)
            for (int kf = 0; kf < FASG_NK; kf++) {
                simdgroup_multiply_accumulate(mS[kf], mQreg[dd], mKb[kf], mS[kf]);
            }
        }
#else
        for (int dd = 0; dd < FASG_ND; dd++) {
            simdgroup_half8x8 mQ = mQreg[dd];
            for (int kf = 0; kf < FASG_NK; kf++) {
                simdgroup_half8x8 mK;
                simdgroup_load(mK, Ks + kf * 8 * FASG_LDV + dd * 8, FASG_LDV, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(mS[kf], mQ, mK, mS[kf]);
            }
        }
#endif

        // P stays half so PV runs on the same half MMA path as QK; only the
        // O accumulator is float.
        simdgroup_half8x8 mP[FASG_NK];
        {
            const int q_abs = q_row_base + q_row_sg + fm;
            float ev[FASG_NK][2];
            float rmax = M;
            for (int kf = 0; kf < FASG_NK; kf++) {
                // Keep Q unscaled in half; apply scale in the FP32 score domain.
                float2 sp = (fasg_elems(mS[kf]) * param.scale) * M_LOG2E_F;
                ev[kf][0] = sp.x;
                ev[kf][1] = sp.y;
                for (int j = 0; j < 2; j++) {
                    int kv_col = kv_block + kf * 8 + fn + j;
                    bool in_bounds = (q_abs < seq_q) && (kv_col < seq_k) &&
                                     (kv_col <= q_abs + kv_valid_offset);
                    if (!in_bounds) {
                        ev[kf][j] = -INFINITY;
                    }
#ifdef HAS_MASK
                    else {
                        ev[kf][j] += float(Mask[fasg_mask_offset(param, b, h, q_abs, kv_col)]) *
                                     M_LOG2E_F;
                    }
#endif
                }
                rmax = fmax(rmax, fmax(ev[kf][0], ev[kf][1]));
            }
            rmax = fmax(rmax, simd_shuffle_xor(rmax, 1));
            rmax = fmax(rmax, simd_shuffle_xor(rmax, 8));

            const float factor = (M == -INFINITY) ? 0.0f : fast::exp2(M - rmax);
            M = rmax;
            for (int dd = 0; dd < FASG_ND; dd++) {
                float2 ov = fasg_elems(mO[dd]);
                ov *= factor;
                fasg_elems(mO[dd]) = ov;
            }

            float rsum = 0.0f;
            for (int kf = 0; kf < FASG_NK; kf++) {
                float vx = (ev[kf][0] == -INFINITY) ? 0.0f : fast::exp2(ev[kf][0] - rmax);
                float vy = (ev[kf][1] == -INFINITY) ? 0.0f : fast::exp2(ev[kf][1] - rmax);
                rsum += vx + vy;
                fasg_elems_h(mP[kf]) = half2(half(vx), half(vy));
            }
            rsum += simd_shuffle_xor(rsum, 1);
            rsum += simd_shuffle_xor(rsum, 8);
            S = S * factor + rsum;
        }

#ifdef FASG_LOADBATCH
#pragma clang loop unroll(full)
        for (int kf = 0; kf < FASG_NK; kf++) {
#pragma clang loop unroll(full)
            for (int d0 = 0; d0 < FASG_ND; d0 += FASG_VB) {
                simdgroup_half8x8 mVb[FASG_VB];
#pragma clang loop unroll(full)
                for (int j = 0; j < FASG_VB; j++) {
                    simdgroup_load(mVb[j], Vs + kf * 8 * FASG_LDV + (d0 + j) * 8, FASG_LDV);
                }
#pragma clang loop unroll(full)
                for (int j = 0; j < FASG_VB; j++) {
                    simdgroup_multiply_accumulate(mO[d0 + j], mP[kf], mVb[j], mO[d0 + j]);
                }
            }
        }
#else
        for (int kf = 0; kf < FASG_NK; kf++) {
            for (int dd = 0; dd < FASG_ND; dd++) {
                simdgroup_half8x8 mVh;
                simdgroup_load(mVh, Vs + kf * 8 * FASG_LDV + dd * 8, FASG_LDV);
                simdgroup_multiply_accumulate(mO[dd], mP[kf], mVh, mO[dd]);
            }
        }
#endif
        // Keeps the next iteration's staging from clobbering the tile the MMAs
        // above just read.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int q_abs = q_row_base + q_row_sg + fm;
    if (q_abs >= seq_q) {
        return;
    }
    const float inv_S = (S > 0.0f) ? (1.0f / S) : 0.0f;
    for (int dd = 0; dd < FASG_ND; dd++) {
        float2 op = fasg_elems(mO[dd]);
        int d0 = dd * 8 + fn;
        int d1 = d0 + 1;
#ifdef ATTENTION_C4
        long o0 = (long)(h * (param.head_dim / 4) + (d0 / 4)) * 4 * param.batch * seq_q
                + (long)(b * seq_q + q_abs) * 4 + (d0 & 3);
        long o1 = (long)(h * (param.head_dim / 4) + (d1 / 4)) * 4 * param.batch * seq_q
                + (long)(b * seq_q + q_abs) * 4 + (d1 & 3);
#else
        long o0 = ((long)(b * seq_q + q_abs) * param.head_num + h) * param.head_dim + d0;
        long o1 = ((long)(b * seq_q + q_abs) * param.head_num + h) * param.head_dim + d1;
#endif
        O[o0] = ftype(op.x * inv_S);
        O[o1] = ftype(op.y * inv_S);
    }
}
)metal");

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* MNN_METAL_ENABLED */
