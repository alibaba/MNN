#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED: one M=1 decode GEMV over the members of a FusedLinear group,
// reading each member's own DSP_OP_MATMUL_Q4A16_GEMV_I8 weight blob (no concatenated copy).
// params:  the 10 GEMV_I8 ints (K at [1], scale blocks at [8], asymmetric at [9]),
//          [10] gateUp, [11] memberCount, [12 + p] N of member p (DSP_GEMV_I8_MAX_SEGMENTS slots).
// inputs:  activation, then per member: weight blob, bias (fp16, fd -1 when absent).
// outputs: gateUp == 0: one per member. gateUp == 1 (members gate, up): one, holding up * silu(gate).
#define DSP_GEMV_I8_MAX_SEGMENTS 5

struct DSPHyperConnectionParam {
  int32_t phase, rows, streams, hidden, rank, inject;
  float epsilon;
};

// DSP_OP_LINEAR_ATTN (OpType_LinearAttention, packed C4 layout, batch 1).
// inputs:  qkv, in1 (gate or raw a), in2 (beta or raw b), convWeight [Dc,1,K], gateConst ([coef, bias] fp32,
//          fd -1 unless gateFold); in1 / in2 / gateConst are fd -1 for short_conv.
// outputs: out, convState, rnnState (fd -1 for short_conv), convOut workspace (fd -1 for short_conv).
#define DSP_LINEAR_ATTN_GATED_DELTA   0
#define DSP_LINEAR_ATTN_SHORT_CONV    1
// gated_delta_rule workspace = seqLen * convDim fp32 conv output, then per-worker vector scratch.
#define DSP_LINEAR_ATTN_MAX_WORKERS   16
#define DSP_LINEAR_ATTN_SCRATCH_BYTES (88 * 128 + 80 * 1024)

struct DSPLinearAttnParam {
  int32_t type;
  int32_t seqLen;
  int32_t convDim;
  int32_t numKHeads;
  int32_t numVHeads;
  int32_t headKDim;
  int32_t headVDim;
  int32_t kernelSize;
  int32_t useL2Norm;
  int32_t gateFold;
};

// DSP_OP_GATED_RMS_NORM (OpType_GatedRMSNorm, packed C4 layout, inside % pack == 0):
//   out = (rmsnorm(x) * gamma + beta) * silu(z).
// x is [outside = batch * heads][inside]; z and out are [batch][heads * inside].
// inputs:  x, z, gamma (fp32, fd -1 when absent), beta (fp32, fd -1 when absent or zero). outputs: out.
struct DSPGatedRMSNormParam {
  int32_t batch;
  int32_t heads;
  int32_t inside;
  float   epsilon;
};

// hmx_matmulq4fp16 only double-buffers a weight panel from this many oy up, and the host mirrors it when it
// decides whether an int4 GEMM is worth splitting into row windows. Shared so the two cannot drift apart.
#define DSP_Q4_MIN_DOUBLE_BUFFER_NP 4

struct DSPCommandGroup {
    int* commands; // interleaved: cmdFd, cmdOffset, cmdSize (negative means dirty)
};

struct DSPQueueCommandGroupReq {
    unsigned int id;
    int profile;
    int groupFd;
    int groupOffset;
    int count;
    int syncGroupFd;
    int syncGroupOffset;
    int syncGroupSize;
    int profileFd;
    int profileOffset;
    int profileSize;
    int reserved;
};

struct DSPQueueCommandGroupRsp {
    unsigned int id;
    int status;
};

// type definition for op types
enum DSPOpType {
  DSP_OP_RESERVED_0 = 0,
  DSP_OP_POOL2D_FP16,
  DSP_OP_CONV_DEPTHWISE2D_FP16,
  DSP_OP_RASTER_BLIT,
  DSP_OP_UNARY,
  DSP_OP_BINARY_BLIT,
  DSP_OP_LOOP_BLIT,
  DSP_OP_TENSOR_CONVERT,
  DSP_OP_LAYER_NORM,
  DSP_OP_LAYER_NORM_PACKED,
  DSP_OP_WEIGHT_REORDER,
  DSP_OP_WEIGHT_REORDER_INT4,
  DSP_OP_IM2COL_CONVOLUTION_FP16,
  DSP_OP_SCALE,
  DSP_OP_ROPE,
  DSP_OP_ROPE_FUSE_LAYERNORM,
  DSP_OP_ADD_FUSE_LAYERNORM,
  DSP_OP_CONV1X1_DIRECT_FP16,
  DSP_OP_FLASH_ATTN,
  DSP_OP_BINARY_ELEMENTWISE,
  DSP_OP_GET_INFO,
  // INT4 (W4A16) matmul with quantized weights and FP16 activations
  DSP_OP_RESERVED_21,
  DSP_OP_MATMUL_Q4A16_FP16,
  DSP_OP_SHARED_GATHER,
  DSP_OP_ZERO,
  DSP_OP_CAST,
  DSP_OP_SELECT,
  DSP_OP_TOPKV2_K1_FP16,
  DSP_OP_SOFTMAX,
  DSP_OP_REDUCTION,
  DSP_OP_RELU6,
  DSP_OP_MASKED_REDUCTION,
  DSP_OP_TMAC_A16W1,
  DSP_OP_FLASH_ATTENTION_BLOCK,
  DSP_OP_MATMUL_Q4A16_BLOCK_FP16,
  DSP_OP_POST_ATTN_REDUCE_FUSE,
  DSP_OP_LSTM,
  DSP_OP_RELU,
  DSP_OP_BATCH_MATMUL,
  DSP_OP_PRELU,
  DSP_OP_CONV1X1_DIRECT_W8A16_SYM_PER_CHANNEL = 40,
  DSP_OP_MATMUL_Q4A16_GEMV_I8                 = 41,
  DSP_OP_MATMUL_W8A16_BLOCK_FP16              = 42,
  DSP_OP_VISION_ATTENTION_FP16                = 43,
  DSP_OP_VISION_FLASH_ATTENTION_FP16          = 44,
  DSP_OP_MATMUL_W8A16_GEMV_I8                 = 45,
  DSP_OP_INTERP                               = 46,
  DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED           = 47,
  DSP_OP_LINEAR_ATTN                          = 48,
  DSP_OP_GATED_RMS_NORM                       = 49,
  DSP_OP_CONCAT_C64                           = 50,
  DSP_OP_TOPKV2_FP16                          = 51,
  DSP_OP_HYPER_CONNECTION                     = 52,
  // Top-k with k > 1 and the fused MoE route (sigmoid + bias). Kept separate from
  // TOPKV2_K1_FP16 so a host built against this header still runs an older skel for k = 1.
  DSP_OP_TOPKV2_SMALL_FP16                    = 53,
  // MoE expert projection: one weight bank per expert, selected by routing ids.
  DSP_OP_INDEXED_LINEAR_FP16                  = 54,
  // Interleaved RoPE pairs with the Q/K norm applied after rotation.
  DSP_OP_ROPE_ILV_POSTNORM                    = 55,
  // Dense prefill fused gate/up Q4A16 block matmul with VTCM SwiGLU (up * silu(gate)).
  DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16       = 56,
  DSP_OP_QUANTIZE_I8                          = 57,
  DSP_OP_DEQUANTIZE_I8                        = 58,
  DSP_OP_REQUANTIZE_I8                        = 59,
  DSP_OP_CONV2D_W8A8                          = 60,
  DSP_OP_COMMAND_GROUP                        = 99,
  DSP_OP_MAX                                  = 100
};

// Skel capability bits, reported in getInfo word 19 (bits 0 and 1 are reserved).
enum DSPCapability {
  DSP_CAP_GEMV_I8_FUSED       = 1u << 2,
  DSP_CAP_LINEAR_ATTN         = 1u << 3,
  DSP_CAP_GATED_RMS_NORM      = 1u << 4,
  DSP_CAP_Q4_ROW_WINDOW       = 1u << 5,   // Q4A16 block matmul row-window params[11..12]
  DSP_CAP_DECONV_S2_PHASE     = 1u << 6,   // Stride-2 deconv parity-phase scattered store
  DSP_CAP_CONV_DENSEK_SMALLIC = 1u << 7,   // Dense-K small-ic conv over NCHW fp16 staging (512B slack)
  DSP_CAP_CONV_CROUTON        = 1u << 8,   // Crouton tap-window fp16 conv
  DSP_CAP_INTERP              = 1u << 9,   // DSP_OP_INTERP (nearest-neighbour)
  DSP_CAP_CONCAT_C64          = 1u << 10,  // DSP_OP_CONCAT_C64 (direct pack64 concat)
  DSP_CAP_TOPKV2              = 1u << 11,  // DSP_OP_TOPKV2_FP16 (general largest-k)
  DSP_CAP_IM2COL_ABI_V2       = 1u << 12,  // HmxIm2ColConvParam ABI v2 (srcZeroInsert2/denseKSmallIc)
  DSP_CAP_ATTN_VFIX           = 1u << 13,  // Vision flash attention fixes (kv>=993, causal, unaligned dim)
  DSP_CAP_SOFTMAX_PADZERO     = 1u << 14,  // DSP_OP_SOFTMAX optional padTo tail zeroing
  DSP_CAP_HYPER_CONNECTION    = 1u << 15,
  DSP_CAP_GEMV_I8_FIVE        = 1u << 16,
  DSP_CAP_TOPKV2_SMALL        = 1u << 17,  // DSP_OP_TOPKV2_SMALL_FP16 (small-k / fused MoE route)
  DSP_CAP_INDEXED_LINEAR      = 1u << 18,  // DSP_OP_INDEXED_LINEAR_FP16
  DSP_CAP_ROPE_ILV            = 1u << 19,  // DSP_OP_ROPE_ILV_POSTNORM
  DSP_CAP_Q4_BLOCK_GATEUP     = 1u << 20,  // DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16
  DSP_CAP_ATTN_KV_QUANT       = 1u << 21,  // Paged FlashAttn INT8 K / K+V + hybrid kv_quant_start_page
  DSP_CAP_TOPKV2_ARGMAX       = 1u << 22,  // DSP_OP_TOPKV2_K1_FP16 allowing null values output (ArgMax)
  DSP_CAP_CONV1X1_W8A8        = 1u << 23,  // W8A8 Conv1x1 and INT8 quantize/dequantize/requantize ops
};

enum { DSP_TOPKV2_SMALL_MAX_K = 16 };

#ifdef __cplusplus
}  // extern "C"

// Host and skel are built separately and exchange these values over FastRPC.
static_assert(DSP_OP_MATMUL_Q4A16_GEMV_I8 == 41, "DSP_OP_MATMUL_Q4A16_GEMV_I8 must stay 41");
static_assert(DSP_OP_MATMUL_W8A16_GEMV_I8 == 45, "DSP_OP_MATMUL_W8A16_GEMV_I8 must stay 45");
static_assert(DSP_OP_INTERP == 46, "DSP_OP_INTERP must stay 46 (reused a reserved slot)");
static_assert(DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED == 47, "DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED must stay 47");
static_assert(DSP_OP_LINEAR_ATTN == 48, "DSP_OP_LINEAR_ATTN must stay 48");
static_assert(sizeof(DSPLinearAttnParam) == 40, "DSPLinearAttnParam ABI changed");
static_assert(sizeof(DSPHyperConnectionParam) == 28, "DSPHyperConnectionParam ABI changed");
static_assert(DSP_OP_GATED_RMS_NORM == 49, "DSP_OP_GATED_RMS_NORM must stay 49");
static_assert(sizeof(DSPGatedRMSNormParam) == 16, "DSPGatedRMSNormParam ABI changed");
static_assert(DSP_OP_CONCAT_C64 == 50, "DSP_OP_CONCAT_C64 must stay 50");
static_assert(DSP_OP_TOPKV2_FP16 == 51, "DSP_OP_TOPKV2_FP16 must stay 51");
static_assert(DSP_OP_HYPER_CONNECTION == 52, "DSP_OP_HYPER_CONNECTION must stay 52");
static_assert(DSP_OP_TOPKV2_SMALL_FP16 == 53, "DSP_OP_TOPKV2_SMALL_FP16 must stay 53");
static_assert(DSP_OP_INDEXED_LINEAR_FP16 == 54, "DSP_OP_INDEXED_LINEAR_FP16 must stay 54");
static_assert(DSP_OP_ROPE_ILV_POSTNORM == 55, "DSP_OP_ROPE_ILV_POSTNORM must stay 55");
static_assert(DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16 == 56, "DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16 must stay 56");
static_assert(DSP_OP_QUANTIZE_I8 == 57, "DSP_OP_QUANTIZE_I8 must stay 57");
static_assert(DSP_OP_DEQUANTIZE_I8 == 58, "DSP_OP_DEQUANTIZE_I8 must stay 58");
static_assert(DSP_OP_REQUANTIZE_I8 == 59, "DSP_OP_REQUANTIZE_I8 must stay 59");
static_assert(DSP_OP_CONV2D_W8A8 == 60, "DSP_OP_CONV2D_W8A8 must stay 60");
static_assert(DSP_CAP_CONV1X1_W8A8 == (1u << 23), "DSP_CAP_CONV1X1_W8A8 must stay bit 23");
#endif
