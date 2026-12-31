#include <HAP_mem.h>
#include <hexagon_types.h>
#include <qurt_memory.h>
#include <stddef.h>
#include <stdint.h>

#include "dsp/hmx_mgr.h"
#include "dsp/int8_cnn.h"
#include "dsp/mmap_mgr.h"
#include "dsp/ops.h"
#include "dsp/power.h"
#include "dsp/vtcm_mgr.h"
#include "dsp/worker_pool.h"
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "htp_command.h"
#include "htp_ops.h"
#include "qurt.h"
#include "schema/current/Command_generated.h"

// Must match matmul_q4fp16.c: HMX prefill phase profiling into profile[] slots 200..210 (diagnostic, off).
#ifndef HTP_MM_PHASE_PROFILE
#  define HTP_MM_PHASE_PROFILE 0
#endif

// Must match ops/matmul_q4fp16.c: prefill GEMM resource unit costs into profile[104..117] (diagnostic, off).
#ifndef HTP_MM_MICROBENCH
#  define HTP_MM_MICROBENCH 0
#endif

// Must match linear_attention_ops.cc: chunked-prefill stage times into profile[229..243] (diagnostic, off).
#ifndef HTP_LA_PHASE_PROFILE
#  define HTP_LA_PHASE_PROFILE 0
#endif

// Must match linear_attention_ops.cc: HMX-vs-HVX self-check into profile[229..232] (diagnostic, off).
#ifndef HTP_LA_HMX_SELFCHECK
#  define HTP_LA_HMX_SELFCHECK 0
#endif

// Must match linear_attention_ops.cc: HMX / dispatch unit costs into profile[229..232] (diagnostic, off).
#ifndef HTP_LA_MICROBENCH
#  define HTP_LA_MICROBENCH 0
#endif

// Must match im2col_convolution_fp16.cc: fp16 im2col conv phase breakdown into profile[140..145] (diagnostic, off).
#ifndef HTP_IM2COL_PHASE_PROFILE
#  define HTP_IM2COL_PHASE_PROFILE 0
#endif

extern "C" {

extern AEEResult htp_ops_matmul_q4a16_fp16(uint8_t* output, uint8_t* activation, uint8_t* weight, uint8_t* bias,
                                      int32 m, int32 k, int32 n,
                                      int32 weight_type, int32 layout_type,
                                      int32 mp, int32 np, int32 kp,
                                      int32 scale_block_num,
                                      int32 scale_asymmetric);

extern AEEResult htp_ops_matmul_q4block_a16_fp16(uint8_t *output, uint8_t *activation, uint8_t *weight, uint8_t *bias,
                                                 int32 m, int32 k, int32 n, int32 weight_type, int32 layout_type,
                                                 int32 mp, int32 np, int32 kp, int32 scale_block_num,
                                                 int32 scale_asymmetric, int32 weight_is_vrmpy, int32 row_stride);
extern AEEResult htp_ops_matmul_q4block_gateup_a16_fp16(uint8_t *output, uint8_t *activation, uint8_t *weight_gate,
                                                        uint8_t *bias_gate, uint8_t *weight_up, uint8_t *bias_up,
                                                        int32 m, int32 k, int32 n, int32 weight_type, int32 layout_type,
                                                        int32 mp, int32 np, int32 kp, int32 scale_block_num,
                                                        int32 scale_asymmetric, int32 weight_is_vrmpy,
                                                        int32 row_stride);

extern AEEResult htp_ops_tmac_a16w1_fp16(uint8_t* output, uint8_t* activation,
                                        uint8_t* weight, uint8_t* scale, uint8_t* bias,
                                        int32 m, int32 ic, int32 oc, int32 scale_block_num,
                                        int32 scale_asymmetric, int32 output_bytes);

extern AEEResult htp_ops_matmul_q4a16_gemv_i8(uint8_t *output, uint8_t *activation, uint8_t *weight, uint8_t *bias,
                                              int32 k, int32 n, int32 scale_block_num, int32 scale_asymmetric);

extern AEEResult htp_ops_pool2d_fp16(uint8_t* output, uint8_t* input,
        int32 batch, int32 ih, int32 iw, int32 oh, int32 ow, int32 c4,
        int32 kernelY, int32 kernelX, int32 strideY, int32 strideX,
        int32 padY, int32 padX, int32 padType, int32 countType, int32 poolType);

extern AEEResult htp_ops_conv_depthwise2d_fp16(uint8_t* output, uint8_t* input, uint8_t* weight, uint8_t* bias, int32 batch, int32 ih, int32 iw, int32 oh, int32 ow, int32 c4, int32 kernelY, int32 kernelX, int32 strideY, int32 strideX, int32 padY, int32 padX, int32 dilateY, int32 dilateX, int32 relu, int32 relu6);

extern AEEResult htp_ops_raster_blit(uint8_t* dst, uint8_t** src, int src_number, uint8_t* region, int32_t regionCount, int32_t bytes);

extern AEEResult htp_ops_unary(uint8_t* dst, uint8_t* src, int32 size, int32 type, int32 bytes);

extern AEEResult htp_ops_cast(uint8_t* dst, const uint8_t* src, int32_t size, int32_t castType);

extern AEEResult htp_ops_binary_blit(uint8_t* dst, const uint8_t* src0, const uint8_t* src1, uint8_t* region, int32 regionCount, int32 bytes, int32 type);

extern AEEResult htp_ops_loop_blit(uint8_t* dst, uint8_t* src0, uint8_t* src1, uint8_t* iter0, uint8_t* iter1, uint8_t* iter2, int32 cmdKind, int32 type, int32 bytes, uint8_t* param);
extern AEEResult htp_ops_batch_matmul(uint8_t* dst, uint8_t* src0, uint8_t* src1, uint8_t* iter0, uint8_t* iter1, uint8_t* iter2, int32 bytes, uint8_t* param);

extern AEEResult htp_ops_tensor_convert(uint8_t* dst, uint8_t* src, int32 batch, int32 area, int32 channel, int32 bytes, int32 type);

extern AEEResult htp_ops_layer_norm(uint8_t* dst, uint8_t* src, uint8_t* gamma, uint8_t* beta, int32 outter, int32 inner, float epsilon, int32 rmsNorm);

extern AEEResult htp_ops_layer_norm_packed(uint8_t* dst, uint8_t* src, uint8_t* gamma, uint8_t* beta, int32 batch, int32 channels, float epsilon, int32 rmsNorm);
extern AEEResult htp_ops_layer_norm_packed_fuse_sigmoid_mul(uint8_t *dst, const uint8_t *src, const uint8_t *z,
                                                            const uint8_t *gamma, int32_t batch, int32_t channels,
                                                            float epsilon);
extern AEEResult htp_ops_ln64_sigmoid_mul_t2p(uint8_t *dst, const uint8_t *x, const uint8_t *z, const uint8_t *gamma,
                                              int32_t T, int32_t Hv, float epsilon, int32_t dstAliasesInput);
extern AEEResult htp_ops_add3_fuse_layernorm(uint8_t *dst, uint8_t *add_out, const uint8_t *src0, const uint8_t *src1,
                                             const uint8_t *src2, const uint8_t *scale1, const uint8_t *gamma,
                                             int32_t batch, int32_t channels, float epsilon, int32_t stage_dst,
                                             int32_t stage_add_out, int32_t hmx_act_mode);

extern AEEResult htp_ops_scale(uint8_t* dst, uint8_t* src, uint8_t* scaleBias, int32_t plane, int32_t cPack,
                               int32_t hasBias);

extern AEEResult htp_ops_rope(uint8_t *qOut, uint8_t *qIn, uint8_t *kOut, uint8_t *kIn, uint8_t *cEven, uint8_t *cOdd,
                              uint8_t *sEven, uint8_t *sOdd, int32 batch_seq, int32 numHead, int32 kvnumHead,
                              int32 headDim, int32 ropeDim, int32 inputC4);

extern AEEResult htp_ops_rope_ilv_postnorm_fp16(uint8_t *qOut, uint8_t *kOut, const uint8_t *qIn, const uint8_t *kIn,
                                                const uint8_t *cos, const uint8_t *sin, const uint8_t *qGamma,
                                                const uint8_t *kGamma, int32 batch_seq, int32 num_head,
                                                int32 kv_num_head, int32 head_dim, float q_eps, float k_eps,
                                                int32 q_rms, int32 k_rms);

extern AEEResult htp_ops_rope_fuse_layernorm(uint8_t *qOut, uint8_t *qIn, uint8_t *kOut, uint8_t *kIn, uint8_t *cEven,
                                             uint8_t *cOdd, uint8_t *sEven, uint8_t *sOdd, uint8_t *qGamma,
                                             uint8_t *kGamma, int32 batch_seq, int32 numHead, int32 kvnumHead,
                                             int32 headDim, int32 ropeDim, float qEps, float kEps, int32 qRmsNorm,
                                             int32 kRmsNorm, int32 inputC4);

extern AEEResult htp_ops_add_fuse_layernorm(uint8_t* dst, uint8_t* addOut, uint8_t* src0, uint8_t* src1, uint8_t* gamma, uint8_t* beta, int32 batch, int32 channels, float epsilon, int32 rmsNorm);
extern AEEResult htp_ops_add_fuse_layernorm_stage(uint8_t *dst, uint8_t *addOut, uint8_t *src0, uint8_t *src1,
                                                  uint8_t *gamma, uint8_t *beta, int32 batch, int32 channels,
                                                  float epsilon, int32 rmsNorm, int32_t hmx_act_mode);

extern AEEResult htp_ops_flash_attn(uint8_t *o, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *mask, uint8_t *workspace,
                                    uint8_t *pastK, uint8_t *pastV, int32 qo_len, int32 seq_current, int32 seq_add,
                                    int32 n_heads, int32 n_kv_heads, int32 head_dim, float scale, int32 mask_stride,
                                    int32 max_kv_len, int32 value_c4, int32 workspace_kv);
extern AEEResult htp_ops_flash_attn_pages(uint8_t *o, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *mask,
                                          uint8_t *workspace, uint8_t **pastKPages, uint8_t **pastVPages, int32 qo_len,
                                          int32 seq_current, int32 seq_add, int32 n_heads, int32 n_kv_heads,
                                          int32 head_dim, float scale, int32 mask_stride, int32 max_kv_len,
                                          int32 page_count, int32 page_size, int32 value_c4, int32 workspace_kv,
                                          int32 kv_quant_mode);
extern AEEResult htp_ops_flash_attention_block(uint8_t* m_new, uint8_t* l_new, uint8_t* out_new,
                                                uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* mask,
                                                uint8_t* running_m, uint8_t* running_l, uint8_t* running_out,
                                                uint8_t* workspace,
                                                int32 batch, int32 heads, int32 tokens, int32 chunk, int32 head_dim,
                                                float scale);

extern AEEResult htp_ops_getInfo_impl(uint8_t* dst);

extern AEEResult htp_ops_weight_reorder(uint8_t* dst, uint8_t* src, const WeightReorderParam* params);
extern AEEResult htp_ops_weight_reorder_int4(uint8_t* dst, uint8_t* srcInt4, int32 ic, int32 oc, int32 alphaSize);

extern AEEResult htp_ops_binary_elementwise(uint8_t* dst, uint8_t* src0, uint8_t* src1,
                                            int32 outSize, int32 in0Size, int32 in1Size,
                                            int32 type, int32 bytes, int32 inputBytes,
                                            int32 inputIsFloat, int32 outputIsFloat,
                                            const int32_t* broadcastParams, int32 broadcastParamCount);
extern AEEResult htp_ops_select(uint8_t* dst, uint8_t* cond, uint8_t* src1, uint8_t* src2, int32 outSize, int32 condSize, int32 in1Size, int32 in2Size, int32 bytes, int32 condBytes, int32 channelSize, int32 innerSize);
extern AEEResult htp_ops_shared_gather(uint8_t *dst, uint8_t *indices, uint8_t *weight, int32 selectSize, int32 ic,
                                       int32 oc, int32 bytes, int32 isInt4, int32 scaleBlockNum, int32 scaleAsymmetric);
extern AEEResult htp_ops_zero(uint8_t* dst, int32 size);
extern "C" AEEResult htp_ops_hyper_connection(const DSPHyperConnectionParam *p, uint8_t *const *in,
                                              uint8_t *const *out);
extern "C" AEEResult htp_ops_gated_rms_norm(const DSPGatedRMSNormParam *p, const uint8_t *x, const uint8_t *z,
                                            const uint8_t *gamma, const uint8_t *beta, uint8_t *out);
extern "C" AEEResult htp_ops_binary_mul_sigmoid_fp16(uint8_t *dst, const uint8_t *a, const uint8_t *b, int32_t size);
extern "C" AEEResult htp_ops_c64_c1_sigmoid_fp16(uint8_t *dst, const uint8_t *src, int32_t batch);
extern "C" AEEResult htp_ops_linear_attention(const DSPLinearAttnParam *p, const uint8_t *qkv, const uint8_t *in1,
                                              const uint8_t *in2, const uint8_t *conv_w, const uint8_t *gate_const,
                                              uint8_t *out, uint8_t *conv_state, uint8_t *rnn_state, uint8_t *conv_out);
extern "C" AEEResult htp_ops_linear_attention_fused_post(const DSPLinearAttnParam *p, const uint8_t *qkv,
                                                         const uint8_t *in1, const uint8_t *in2, const uint8_t *conv_w,
                                                         const uint8_t *gate_const, uint8_t *out, uint8_t *conv_state,
                                                         uint8_t *rnn_state, uint8_t *conv_out, const uint8_t *post_z,
                                                         const uint8_t *post_gamma, uint8_t *post_dst, float post_eps);
extern AEEResult htp_ops_topkv2_k1_fp16(uint8_t* values, uint8_t* indices, uint8_t* input, int32 rowSize, int32 rows);
extern AEEResult htp_ops_topkv2_fp16(uint8_t* values, uint8_t* indices, uint8_t* input, int32_t rowSize, int32_t rows,
                                     int32_t k);
extern AEEResult htp_ops_topkv2_small_fp16(uint8_t *values, uint8_t *indices, const uint8_t *input, const uint8_t *bias,
                                           int32 rowSize, int32 rows, int32 k);
extern AEEResult htp_ops_topkv2_small_pack64_fp16(uint8_t *values, uint8_t *indices, const uint8_t *input,
                                                  const uint8_t *bias, int32 rowSize, int32 rows, int32 k,
                                                  int32 stageInput);
extern AEEResult htp_ops_indexed_linear_fp16(uint8_t *out, uint8_t *x, uint8_t *ids, uint8_t *weights, uint8_t *alpha,
                                             uint8_t *bias, uint8_t *probs, int32 rows, int32 inC, int32 outC,
                                             int32 experts, int32 topk, int32 inputMode, int32 groups, int32 groupSize,
                                             int32 weightStride, int32 fuseSilu, int32 asym, int32 routeWeight,
                                             float routeEps, float routeScale, int32 srcPacked);
extern AEEResult htp_ops_indexed_linear_moe_fused_fp16(uint8_t *out, uint8_t *x, uint8_t *ids, uint8_t *w0, uint8_t *b0,
                                                       uint8_t *w1, uint8_t *b1, uint8_t *probs, int32 rows, int32 inC,
                                                       int32 midC, int32 outC, int32 experts, int32 topk, int32 groups0,
                                                       int32 weightStride0, int32 asym0, int32 groups1,
                                                       int32 weightStride1, int32 asym1, float routeEps,
                                                       float routeScale, int32 srcPacked0);
extern AEEResult htp_ops_softmax(uint8_t* dst, const uint8_t* src, int32 outside, int32 channel, int32 inside, int32 bytes, int32 padTo);
extern AEEResult htp_ops_reduction(uint8_t* dst, const uint8_t* src, int32 outside, int32 reduce, int32 inside, int32 type, int32 bytes);
extern AEEResult htp_ops_masked_reduction(uint8_t* dst, const uint8_t* src, const uint8_t* mask, int32 outside, int32 reduce, int32 inside, int32 type, int32 bytes);
extern AEEResult htp_ops_relu6(uint8_t* dst, const uint8_t* src, int32 size, int32 bytes, float minValue, float maxValue);
extern AEEResult htp_ops_relu(uint8_t* dst, const uint8_t* src, int32 size, int32 bytes, float slope);
extern AEEResult htp_ops_prelu(uint8_t* dst, const uint8_t* src, const uint8_t* slope, int32 size, int32 bytes,
                               int32 plane, int32 channel, int32 slopeCount, int32 pack, int32 batch);
extern AEEResult htp_ops_lstm(uint8_t* y, uint8_t* yh, uint8_t* yc, const uint8_t* x, const uint8_t* w,
                              const uint8_t* r, const uint8_t* b, const uint8_t* h0, const uint8_t* c0,
                              const uint8_t* packedW, const uint8_t* packedR,
                              int32 seqLength, int32 batch, int32 inputSize, int32 hiddenSize,
                              int32 direction, int32 bytes, int32 outputCount, int32 scratchBytes,
                              uint8_t* scratch, const int32* sizes, int32 packedWeightBytes);
extern AEEResult htp_ops_im2col_convolution_fp16(uint8_t* output, uint8_t* input, uint8_t* weight, uint8_t* bias,
                                                 const HmxIm2ColConvParam* params);
extern AEEResult htp_ops_concat_c64(uint8_t* dst, uint8_t** srcs, int srcCount, const int32_t* params, int paramCount);
extern AEEResult htp_ops_interp_nearest_fp16(uint8_t* dst, const uint8_t* src, int32_t batch, int32_t cPack,
                                             int32_t inH, int32_t inW, int32_t outH, int32_t outW, float hScale,
                                             float hOffset, float wScale, float wOffset);

using TensorVector = flatbuffers::Vector<flatbuffers::Offset<DSPCOMMAND::Tensor>>;

static int htp_profile_unary_bucket(const int32_t* intParams) {
    if (intParams == nullptr) {
        return -1;
    }
    const int32_t opType = intParams[1];
    if (opType >= 1 && opType <= 14) {
        return 119 + opType;
    }
    return -1;
}

static void sync_tensor_vector(MmapManager* mmap_manager, const TensorVector* tensors, qurt_mem_cache_op_t cache_op) {
    if (tensors == nullptr) {
        return;
    }
    for (size_t i = 0; i < tensors->size(); i++) {
        auto tensor = tensors->Get(i);
        if (tensor->fd() >= 0 && tensor->size() > 0) {
            void* ptr = mmap_manager_get_map_local(mmap_manager, tensor->fd());
            if (ptr) {
                ptr = (void*)((uint8_t*)ptr + tensor->offset());
                qurt_mem_cache_clean((qurt_addr_t)ptr, tensor->size(), cache_op, QURT_MEM_DCACHE);
            }
        }
    }
}

static const DSPCOMMAND::SyncGroup *get_sync_group_ptr(MmapManager *mmap_manager, int32 syncGroupFd,
                                                       int32 syncGroupOffset, int32 syncGroupSize) {
  if (syncGroupFd < 0 || syncGroupSize <= 0) {
    return nullptr;
  }
  void *sync_base = mmap_manager_get_map_local(mmap_manager, syncGroupFd);
  if (!sync_base) {
    return nullptr;
  }
  return flatbuffers::GetRoot<DSPCOMMAND::SyncGroup>((uint8_t *) sync_base + syncGroupOffset);
}

static void sync_group_tensors(MmapManager* mmap_manager, int32 syncGroupFd, int32 syncGroupOffset, int32 syncGroupSize, bool before_execute) {
    if (syncGroupFd < 0 || syncGroupSize <= 0) {
        return;
    }
    void* sync_base = mmap_manager_get_map_local(mmap_manager, syncGroupFd);
    if (!sync_base) {
        return;
    }
    uint8_t* sync_ptr = (uint8_t*)sync_base + syncGroupOffset;
    if (before_execute) {
        qurt_mem_cache_clean((qurt_addr_t)sync_ptr, syncGroupSize, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }
    const DSPCOMMAND::SyncGroup* syncGroup = flatbuffers::GetRoot<DSPCOMMAND::SyncGroup>(sync_ptr);
    if (syncGroup) {
        sync_tensor_vector(mmap_manager, before_execute ? syncGroup->inputs() : syncGroup->outputs(),
                           before_execute ? QURT_MEM_CACHE_INVALIDATE : QURT_MEM_CACHE_FLUSH);
    }
}

// Commands run one at a time on the queue thread, so a plain counter is enough.
static unsigned long g_command_seq = 0;

extern "C" unsigned long htp_ops_command_seq(void) {
  return g_command_seq;
}

static int64_t cmd_conservative_io_bytes(const DSPCOMMAND::Command *ck, bool isOut, size_t idx);

static bool tensor_has_bytes(const DSPCOMMAND::Tensor *tensor, int64_t required) {
  return tensor != nullptr && required >= 0 && required <= INT32_MAX && tensor->size() >= required;
}

static bool tensor_sized_product(int64_t *result, const int64_t *factors, size_t factorCount) {
  if (result == nullptr || factors == nullptr) {
    return false;
  }
  int64_t value = 1;
  for (size_t i = 0; i < factorCount; ++i) {
    if (factors[i] <= 0 || value > INT32_MAX / factors[i]) {
      return false;
    }
    value *= factors[i];
  }
  *result = value;
  return true;
}

static bool conv_w8a8_buffers_valid(const flatbuffers::Vector<flatbuffers::Offset<DSPCOMMAND::Tensor>> *inputs,
                                    const flatbuffers::Vector<flatbuffers::Offset<DSPCOMMAND::Tensor>> *outputs,
                                    const DSPConv2DInt8Param                                           *p) {
  if (inputs == nullptr || outputs == nullptr || p == nullptr || inputs->size() != 4 || outputs->size() != 1 ||
      p->batch <= 0 || p->inputHeight <= 0 || p->inputWidth <= 0 || p->inputChannels <= 0 || p->outputChannels <= 0 ||
      p->channelPack <= 0) {
    return false;
  }
  const int64_t inputBlocks          = (static_cast<int64_t>(p->inputChannels) + p->channelPack - 1) / p->channelPack;
  const int64_t outputBlocks         = (static_cast<int64_t>(p->outputChannels) + p->channelPack - 1) / p->channelPack;
  const int64_t inputTiles           = (static_cast<int64_t>(p->inputChannels) + 31) / 32;
  const int64_t outputTiles          = (static_cast<int64_t>(p->outputChannels) + 31) / 32;
  const int64_t paddedOutputChannels = outputTiles * 32;
  const int64_t inputFactors[]       = {
    p->batch, inputBlocks, p->inputHeight, p->inputWidth, p->channelPack,
  };
  const int64_t outputFactors[] = {
    p->batch, outputBlocks, p->outputHeight, p->outputWidth, p->channelPack,
  };
  const int64_t weightFactors[] = { inputTiles, outputTiles, 1024 };
  const int64_t biasFactors[]   = {
    paddedOutputChannels,
    static_cast<int64_t>(sizeof(int32_t)),
  };
  const int64_t requantFactors[] = {
    paddedOutputChannels,
    static_cast<int64_t>(sizeof(DSPRequantParam)),
  };
  int64_t inputBytes   = 0;
  int64_t outputBytes  = 0;
  int64_t weightBytes  = 0;
  int64_t biasBytes    = 0;
  int64_t requantBytes = 0;
  if (!tensor_sized_product(&inputBytes, inputFactors, sizeof(inputFactors) / sizeof(inputFactors[0])) ||
      !tensor_sized_product(&outputBytes, outputFactors, sizeof(outputFactors) / sizeof(outputFactors[0])) ||
      !tensor_sized_product(&weightBytes, weightFactors, sizeof(weightFactors) / sizeof(weightFactors[0])) ||
      !tensor_sized_product(&biasBytes, biasFactors, sizeof(biasFactors) / sizeof(biasFactors[0])) ||
      !tensor_sized_product(&requantBytes, requantFactors, sizeof(requantFactors) / sizeof(requantFactors[0]))) {
    return false;
  }
  return tensor_has_bytes(inputs->Get(0), inputBytes) && tensor_has_bytes(inputs->Get(1), weightBytes) &&
         tensor_has_bytes(inputs->Get(2), biasBytes) && tensor_has_bytes(inputs->Get(3), requantBytes) &&
         tensor_has_bytes(outputs->Get(0), outputBytes);
}

int htp_execute_command(MmapManager* mmap_manager, const DSPCOMMAND::Command* command) {
  ++g_command_seq;
  int32_t opType  = command->type();
  auto    inputs  = command->inputs();
  auto    outputs = command->outputs();
  auto    params  = command->params();

  uint8_t *mapped_ptrs[64];
  int      mapped_ptrs_size = 0;
  if (inputs->size() + outputs->size() > 64) {
    FARF(ERROR, "htp_execute_command: too many tensors inputs=%d outputs=%d", (int) inputs->size(),
         (int) outputs->size());
    return AEE_EBADPARM;
  }

    for (size_t i = 0; i < inputs->size(); i++) {
        auto tensor = inputs->Get(i);
        if (tensor->fd() >= 0) {
            void* map_ptr = mmap_manager_get_map_local(mmap_manager, tensor->fd());
            if (map_ptr) {
                mapped_ptrs[mapped_ptrs_size++] = (uint8_t*)map_ptr + tensor->offset();
            } else {
                FARF(ERROR, "htp_execute_command: mmap failed for input fd %d", tensor->fd());
                return 73;
            }
        } else {
            mapped_ptrs[mapped_ptrs_size++] = NULL;
        }
    }

    for (size_t i = 0; i < outputs->size(); i++) {
        auto tensor = outputs->Get(i);
        if (tensor->fd() >= 0) {
            void* map_ptr = mmap_manager_get_map_local(mmap_manager, tensor->fd());
            if (map_ptr) {
                mapped_ptrs[mapped_ptrs_size++] = (uint8_t*)map_ptr + tensor->offset();
            } else {
                FARF(ERROR, "htp_execute_command: mmap failed for output fd %d", tensor->fd());
                return 73;
            }
        } else {
            mapped_ptrs[mapped_ptrs_size++] = NULL;
        }
    }

    int ret = 0;
    const int32_t* intParams = params ? params->data() : nullptr;
    const float* floatParams = (const float*)intParams;

    switch(opType) {
      case DSP_OP_QUANTIZE_I8:
        {
          if (inputs->size() != 1 || outputs->size() != 1 || params == nullptr ||
              params->size() * sizeof(int32_t) != sizeof(DSPQuantizeParam)) {
            ret = AEE_EBADPARM;
            break;
          }
          const DSPQuantizeParam *quant      = reinterpret_cast<const DSPQuantizeParam *>(intParams);
          const int64_t           inputBytes = static_cast<int64_t>(quant->size) * quant->bytes;
          if (!tensor_has_bytes(inputs->Get(0), inputBytes) || !tensor_has_bytes(outputs->Get(0), quant->size)) {
            ret = AEE_EBADPARM;
            break;
          }
          ret = htp_ops_quantize_i8_nc(mapped_ptrs[1], mapped_ptrs[0], quant->size, quant->bytes, quant->scale,
                                       quant->zero, quant->batch, quant->channels, quant->area, quant->pack);
          break;
        }
      case DSP_OP_DEQUANTIZE_I8:
        {
          if (inputs->size() != 1 || outputs->size() != 1 || params == nullptr ||
              params->size() * sizeof(int32_t) != sizeof(DSPQuantizeParam)) {
            ret = AEE_EBADPARM;
            break;
          }
          const DSPQuantizeParam *quant       = reinterpret_cast<const DSPQuantizeParam *>(intParams);
          const int64_t           outputBytes = static_cast<int64_t>(quant->size) * quant->bytes;
          if (!tensor_has_bytes(inputs->Get(0), quant->size) || !tensor_has_bytes(outputs->Get(0), outputBytes)) {
            ret = AEE_EBADPARM;
            break;
          }
          ret =
            htp_ops_dequantize_i8(mapped_ptrs[1], mapped_ptrs[0], quant->size, quant->bytes, quant->scale, quant->zero);
          break;
        }
      case DSP_OP_REQUANTIZE_I8:
        {
          if (inputs->size() != 1 || outputs->size() != 1 || params == nullptr ||
              params->size() * sizeof(int32_t) != sizeof(DSPRequantizeCommandParam)) {
            ret = AEE_EBADPARM;
            break;
          }
          const DSPRequantizeCommandParam *requant = reinterpret_cast<const DSPRequantizeCommandParam *>(intParams);
          if (!tensor_has_bytes(inputs->Get(0), static_cast<int64_t>(requant->size) * sizeof(int32_t)) ||
              !tensor_has_bytes(outputs->Get(0), requant->size)) {
            ret = AEE_EBADPARM;
            break;
          }
          ret = htp_ops_requantize_i8(mapped_ptrs[1], reinterpret_cast<const int32_t *>(mapped_ptrs[0]), requant->size,
                                      &requant->requant);
          break;
        }
      case DSP_OP_CONV2D_W8A8:
        {
          if (inputs->size() != 4 || outputs->size() != 1 || params == nullptr ||
              params->size() * sizeof(int32_t) != sizeof(DSPConv2DInt8Param)) {
            ret = AEE_EBADPARM;
            break;
          }
          const DSPConv2DInt8Param *conv = reinterpret_cast<const DSPConv2DInt8Param *>(intParams);
          if (!conv_w8a8_buffers_valid(inputs, outputs, conv)) {
            ret = AEE_EBADPARM;
            break;
          }
          ret = htp_ops_dispatch_conv2d_w8a8(mapped_ptrs[4], mapped_ptrs[0], mapped_ptrs[1], mapped_ptrs[2],
                                             mapped_ptrs[3], intParams, static_cast<int32_t>(params->size()));
          break;
        }
        case DSP_OP_MATMUL_Q4A16_FP16: {
            int m = intParams[0];
            int k = intParams[1];
            int n = intParams[2];
            int weight_type = intParams[3];
            int layout_type = intParams[4];
            int mp = intParams[5];
            int np = intParams[6];
            int kp = intParams[7];
            int scale_block_num = params && params->size() > 8 ? intParams[8] : 1;
            int scale_asymmetric = params && params->size() > 9 ? intParams[9] : 0;
            ret = htp_ops_matmul_q4a16_fp16(
                                        mapped_ptrs[inputs->size()], // output
                                        mapped_ptrs[0], // activation (FP16)
                                        mapped_ptrs[1], // qweight (INT4 super-blocks)
                                        mapped_ptrs[2], // bias (FP16)
                                        m, k, n, weight_type, layout_type, mp, np, kp, scale_block_num, scale_asymmetric);
            break;
        }
        case DSP_OP_MATMUL_Q4A16_BLOCK_FP16: {
            int m = intParams[0];
            int k = intParams[1];
            int n = intParams[2];
            int weight_type = intParams[3];
            int layout_type = intParams[4];
            int mp = intParams[5];
            int np = intParams[6];
            int kp = intParams[7];
            int scale_block_num = params && params->size() > 8 ? intParams[8] : 1;
            int scale_asymmetric = params && params->size() > 9 ? intParams[9] : 0;
            int weight_is_vrmpy  = params && params->size() > 10 ? intParams[10] : 0;
            // [11]: row stride of the pack-64 activation / output when this command is a row window of them,
            // [12]: the window's first row; pack-64 rows are 128 bytes apart inside a pack.
            int row_stride       = params && params->size() > 11 ? intParams[11] : m;
            int row_offset       = params && params->size() > 12 ? intParams[12] : 0;
            ret = htp_ops_matmul_q4block_a16_fp16(mapped_ptrs[inputs->size()] + (size_t) row_offset * 128,  // output
                                                  mapped_ptrs[0] + (size_t) row_offset * 128,  // activation (FP16)
                                                  mapped_ptrs[1],  // qweight (vrmpy INT4 tiles when weight_is_vrmpy)
                                                  mapped_ptrs[2],  // bias (FP16)
                                                  m, k, n, weight_type, layout_type, mp, np, kp, scale_block_num,
                                                  scale_asymmetric, weight_is_vrmpy, row_stride);
            break;
        }
        case DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16:
          {
            if (inputs->size() < 5 || outputs->size() < 1 || params == nullptr || params->size() < 8) {
              ret = AEE_EBADPARM;
              break;
            }
            int m                = intParams[0];
            int k                = intParams[1];
            int n                = intParams[2];
            int weight_type      = intParams[3];
            int layout_type      = intParams[4];
            int mp               = intParams[5];
            int np               = intParams[6];
            int kp               = intParams[7];
            int scale_block_num  = params && params->size() > 8 ? intParams[8] : 1;
            int scale_asymmetric = params && params->size() > 9 ? intParams[9] : 0;
            int weight_is_vrmpy  = params && params->size() > 10 ? intParams[10] : 0;
            int row_stride       = params && params->size() > 11 ? intParams[11] : m;
            int row_offset       = params && params->size() > 12 ? intParams[12] : 0;
            if (mapped_ptrs[0] == nullptr || mapped_ptrs[inputs->size()] == nullptr || row_offset < 0) {
              ret = AEE_EBADPARM;
              break;
            }
            ret = htp_ops_matmul_q4block_gateup_a16_fp16(
              mapped_ptrs[inputs->size()] + (size_t) row_offset * 128, mapped_ptrs[0] + (size_t) row_offset * 128,
              mapped_ptrs[1], mapped_ptrs[2], mapped_ptrs[3], mapped_ptrs[4], m, k, n, weight_type, layout_type, mp, np,
              kp, scale_block_num, scale_asymmetric, weight_is_vrmpy, row_stride);
            break;
          }
        case DSP_OP_MATMUL_Q4A16_GEMV_I8: {
            int k = intParams[1];
            int n = intParams[2];
            int scale_block_num = params && params->size() > 8 ? intParams[8] : 1;
            int scale_asymmetric = params && params->size() > 9 ? intParams[9] : 0;
            ret = htp_ops_matmul_q4a16_gemv_i8(mapped_ptrs[inputs->size()],  // output (FP16)
                                               mapped_ptrs[0],               // activation (FP16)
                                               mapped_ptrs[1],  // vrmpy int4 weight + fp32 scales (+ qbias when asym)
                                               mapped_ptrs[2],  // bias (FP16)
                                               k, n, scale_block_num, scale_asymmetric);
            break;
        }
        case DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED:
          {
            const int nmem   = params && params->size() >= 12 ? intParams[11] : 0;
            const int gateUp = nmem > 0 ? intParams[10] : 0;
            if (nmem < 1 || nmem > DSP_GEMV_I8_MAX_SEGMENTS || params->size() < 12 + nmem ||
                (int) inputs->size() != 1 + 2 * nmem ||
                (int) outputs->size() != (gateUp ? 1 : nmem) || mapped_ptrs[0] == nullptr) {
              ret = AEE_EBADPARM;
              break;
            }
            const uint8_t *weights[DSP_GEMV_I8_MAX_SEGMENTS];
            const uint8_t *biases[DSP_GEMV_I8_MAX_SEGMENTS];
            for (int p = 0; p < nmem; ++p) {
              weights[p] = mapped_ptrs[1 + 2 * p];
              biases[p]  = mapped_ptrs[2 + 2 * p];
            }
            ret = hmx_matmulq4block_gemv_i8_fused(&mapped_ptrs[inputs->size()], weights, biases, intParams + 12, nmem,
                                                  gateUp, mapped_ptrs[0], intParams[1], intParams[8], intParams[9]);
            break;
          }
        case DSP_OP_MATMUL_W8A16_GEMV_I8:
          {
            int k               = intParams[1];
            int n               = intParams[2];
            int scale_block_num = params && params->size() > 8 ? intParams[8] : 1;
            ret                 = hmx_matmulw8a16block_gemv_i8(mapped_ptrs[inputs->size()],  // output (FP16)
                                                               mapped_ptrs[0],               // activation (FP16)
                                                               mapped_ptrs[1],  // int8 weight (HMX layout, no second copy)
                                                               mapped_ptrs[2],  // fp32 block scales
                                                               mapped_ptrs[3],  // bias (FP16)
                                                               k, n, scale_block_num);
            break;
          }
        case DSP_OP_TMAC_A16W1: {
            int m = intParams[0];
            int ic = intParams[1];
            int oc = intParams[2];
            int scale_block_num = intParams[3];
            int scale_asymmetric = intParams[4];
            int output_bytes = intParams[5];
            ret = htp_ops_tmac_a16w1_fp16(
                                        mapped_ptrs[inputs->size()], // output
                                        mapped_ptrs[0], // activation (FP16)
                                        mapped_ptrs[1], // packed W1 weights
                                        mapped_ptrs[2], // FP32 block scales
                                        mapped_ptrs[3], // bias (FP16, optional)
                                        m, ic, oc, scale_block_num, scale_asymmetric, output_bytes);
            break;
        }
        case DSP_OP_POOL2D_FP16: {
            int batch = intParams[0];
            int ih = intParams[1];
            int iw = intParams[2];
            int oh = intParams[3];
            int ow = intParams[4];
            int c4 = intParams[5];
            int kernelY = intParams[6];
            int kernelX = intParams[7];
            int strideY = intParams[8];
            int strideX = intParams[9];
            int padY = intParams[10];
            int padX = intParams[11];
            int padType = intParams[12];
            int countType = intParams[13];
            int poolType = intParams[14];
            ret = htp_ops_pool2d_fp16(mapped_ptrs[inputs->size()],
                                       mapped_ptrs[0],
                                       batch, ih, iw, oh, ow, c4,
                                       kernelY, kernelX, strideY, strideX,
                                       padY, padX, padType, countType, poolType);
            break;
        }
        case DSP_OP_CONV_DEPTHWISE2D_FP16: {
            ret = htp_ops_conv_depthwise2d_fp16(mapped_ptrs[inputs->size()],
                                                 mapped_ptrs[0],
                                                 mapped_ptrs[1],
                                                 mapped_ptrs[2],
                                                 intParams[0], intParams[1], intParams[2], intParams[3], intParams[4], intParams[5],
                                                 intParams[6], intParams[7], intParams[8], intParams[9], intParams[10], intParams[11],
                                                 intParams[12], intParams[13], intParams[14], intParams[15]);
            break;
        }
        case DSP_OP_RASTER_BLIT: {
            if (params == nullptr || params->size() < 3 || outputs == nullptr || outputs->size() < 1) {
              ret = AEE_EBADPARM;
              break;
            }
            int32_t regionCount = intParams[0];
            int32_t bytes = intParams[1];
            int32_t src_number = intParams[2];
            if (regionCount < 0 || bytes <= 0 || src_number < 0 || src_number > 10 || inputs == nullptr ||
                (size_t) src_number != inputs->size() || (size_t) src_number >= 64 ||
                (size_t) params->size() < 3u + (size_t) regionCount * 12u) {
              ret = AEE_EBADPARM;
              break;
            }
            uint8_t* regionPtr = (uint8_t*)&intParams[3];

            uint8_t* src_ptrs[10] = {NULL};
            for (int i = 0; i < src_number; i++) {
              src_ptrs[i] = mapped_ptrs[i];
            }

            ret = htp_ops_raster_blit(mapped_ptrs[src_number],
                                       src_ptrs,
                                       src_number,
                                       regionPtr,
                                       regionCount,
                                      bytes);
            break;
        }
        case DSP_OP_LINEAR_ATTN:
          {
            if (inputs->size() != 5 || outputs->size() != 4 || params == nullptr ||
                params->size() * sizeof(int32_t) != sizeof(DSPLinearAttnParam)) {
              ret = AEE_EBADPARM;
              break;
            }
            const uint8_t *const *in  = (const uint8_t *const *) mapped_ptrs;
            uint8_t             **out = mapped_ptrs + inputs->size();
            ret = htp_ops_linear_attention((const DSPLinearAttnParam *) intParams, in[0], in[1], in[2], in[3], in[4],
                                           out[0], out[1], out[2], out[3]);
            break;
          }
        case DSP_OP_HYPER_CONNECTION: {
          const auto *p = (const DSPHyperConnectionParam *) intParams;
          if (!p || params->size() * sizeof(int32_t) != sizeof(*p) || p->phase < 0 || p->phase > 3 ||
              p->inject < 0 || p->inject > 1 || inputs->size() != (p->phase == 1 ? 1 : p->phase == 3 ? 3 : 2) ||
              outputs->size() != (p->phase == 1 && p->inject ? 2 : 1)) {
            ret = AEE_EBADPARM;
            break;
          }
          ret = htp_ops_hyper_connection(p, mapped_ptrs, mapped_ptrs + inputs->size());
          break;
        }
        case DSP_OP_GATED_RMS_NORM:
          {
            if (inputs->size() != 4 || outputs->size() != 1 || params == nullptr ||
                params->size() * sizeof(int32_t) != sizeof(DSPGatedRMSNormParam)) {
              ret = AEE_EBADPARM;
              break;
            }
            ret = htp_ops_gated_rms_norm((const DSPGatedRMSNormParam *) intParams, mapped_ptrs[0], mapped_ptrs[1],
                                         mapped_ptrs[2], mapped_ptrs[3], mapped_ptrs[4]);
            break;
          }
        case DSP_OP_ZERO: {
            ret = htp_ops_zero(mapped_ptrs[inputs->size()], intParams[0]);
            break;
        }
        case DSP_OP_UNARY: {
            ret = htp_ops_unary(mapped_ptrs[inputs->size()],
                                mapped_ptrs[0],
                                intParams[0], intParams[1], intParams[2]);
            break;
        }
        case DSP_OP_CAST: {
            ret = htp_ops_cast(mapped_ptrs[inputs->size()],
                               mapped_ptrs[0],
                               intParams[0], intParams[1]);
            break;
        }
        case DSP_OP_BINARY_BLIT: {
            int32_t regionCount = intParams[0];
            int32_t bytes = intParams[1];
            int32_t type = intParams[2];
            uint8_t* regionPtr = (uint8_t*)&intParams[3];
            ret = htp_ops_binary_blit(mapped_ptrs[inputs->size()],
                                      mapped_ptrs[0],
                                      mapped_ptrs[1],
                                      regionPtr,
                                      regionCount,
                                      bytes,
                                      type);
            break;
        }
        case DSP_OP_LOOP_BLIT: {
            ret = htp_ops_loop_blit(mapped_ptrs[inputs->size()],
                                     mapped_ptrs[0],
                                     mapped_ptrs[1],
                                     mapped_ptrs[2],
                                     mapped_ptrs[3],
                                     mapped_ptrs[4],
                                     intParams[0], intParams[1], intParams[2],
                                     (uint8_t*)&intParams[3]);
            break;
        }
        case DSP_OP_BATCH_MATMUL: {
            ret = htp_ops_batch_matmul(mapped_ptrs[inputs->size()],
                                       mapped_ptrs[0],
                                       mapped_ptrs[1],
                                       mapped_ptrs[2],
                                       mapped_ptrs[3],
                                       mapped_ptrs[4],
                                       intParams[0],
                                       (uint8_t*)&intParams[1]);
            break;
        }
        case DSP_OP_TENSOR_CONVERT: {
            ret = htp_ops_tensor_convert(mapped_ptrs[inputs->size()],
                                          mapped_ptrs[0],
                                          intParams[0], intParams[1], intParams[2], intParams[3], intParams[4]);
            break;
        }
        case DSP_OP_LAYER_NORM: {
            ret = htp_ops_layer_norm(mapped_ptrs[3],
                                      mapped_ptrs[0],
                                      mapped_ptrs[1],
                                      mapped_ptrs[2],
                                      intParams[0], intParams[1], floatParams[2], intParams[3]);
            break;
        }
        case DSP_OP_LAYER_NORM_PACKED: {
            ret = htp_ops_layer_norm_packed(mapped_ptrs[3],
                                             mapped_ptrs[0],
                                             mapped_ptrs[1],
                                             mapped_ptrs[2],
                                             intParams[0], intParams[1], floatParams[2], intParams[3]);
            break;
        }
        case DSP_OP_CONCAT_C64: {
            const int paramCount = params ? (int)params->size() : 0;
            ret = htp_ops_concat_c64(mapped_ptrs[inputs->size()], mapped_ptrs, (int)inputs->size(), intParams,
                                     paramCount);
            break;
        }
        case DSP_OP_INTERP: {
            ret = htp_ops_interp_nearest_fp16(mapped_ptrs[inputs->size()], mapped_ptrs[0],
                                              intParams[0], intParams[1], intParams[2], intParams[3],
                                              intParams[4], intParams[5],
                                              floatParams[6], floatParams[7], floatParams[8], floatParams[9]);
            break;
        }
        case DSP_OP_SCALE: {
            ret = htp_ops_scale(mapped_ptrs[2],
                                 mapped_ptrs[0],
                                 mapped_ptrs[1],
                                 intParams[0], intParams[1],
                                 params->size() > 2 ? intParams[2] : 1);
            break;
        }
    case DSP_OP_ROPE:
      {
        const size_t ropeHalfBytes = (size_t)(intParams[4] / 2) * sizeof(uint16_t);
        uint8_t *cEven = mapped_ptrs[2];
        uint8_t *cOdd  = cEven + ropeHalfBytes;
        uint8_t *sEven = mapped_ptrs[3];
        uint8_t *sOdd  = sEven + ropeHalfBytes;
        ret = htp_ops_rope(mapped_ptrs[4], mapped_ptrs[0], mapped_ptrs[5], mapped_ptrs[1], cEven,
                           cOdd, sEven, sOdd, intParams[0], intParams[1], intParams[2],
                           intParams[3], intParams[4], params && params->size() > 5 ? intParams[5] : 0);
        break;
      }
    case DSP_OP_ROPE_ILV_POSTNORM:
      {
        if (params == nullptr || params->size() != 8 || inputs->size() != 6 || outputs->size() != 2) {
          ret = AEE_EBADPARM;
          break;
        }
        ret = htp_ops_rope_ilv_postnorm_fp16(mapped_ptrs[6], mapped_ptrs[7], mapped_ptrs[0], mapped_ptrs[1],
                                             mapped_ptrs[2], mapped_ptrs[3], mapped_ptrs[4], mapped_ptrs[5],
                                             intParams[0], intParams[1], intParams[2], intParams[3], floatParams[4],
                                             floatParams[5], intParams[6], intParams[7]);
        break;
      }
    case DSP_OP_ROPE_FUSE_LAYERNORM:
      {
        const size_t ropeHalfBytes = (size_t)(intParams[4] / 2) * sizeof(uint16_t);
        uint8_t *cEven = mapped_ptrs[2];
        uint8_t *cOdd  = cEven + ropeHalfBytes;
        uint8_t *sEven = mapped_ptrs[3];
        uint8_t *sOdd  = sEven + ropeHalfBytes;
        ret = htp_ops_rope_fuse_layernorm(mapped_ptrs[6], mapped_ptrs[0], mapped_ptrs[7], mapped_ptrs[1],
                                          cEven, cOdd, sEven, sOdd,
                                          mapped_ptrs[4], mapped_ptrs[5], intParams[0], intParams[1], intParams[2],
                                          intParams[3], intParams[4], floatParams[5], floatParams[6], intParams[7],
                                          intParams[8], params && params->size() > 9 ? intParams[9] : 0);
        break;
      }
        case DSP_OP_ADD_FUSE_LAYERNORM: {
            ret = htp_ops_add_fuse_layernorm(mapped_ptrs[4],
                                              mapped_ptrs[5],
                                              mapped_ptrs[0],
                                              mapped_ptrs[1],
                                              mapped_ptrs[2],
                                              mapped_ptrs[3],
                                              intParams[0], intParams[1], floatParams[2], intParams[3]);
            break;
        }
        case DSP_OP_FLASH_ATTN: {
            uint8_t* qPtr = mapped_ptrs[0];
            uint8_t* kPtr = mapped_ptrs[1];
            uint8_t* vPtr = mapped_ptrs[2];
            uint8_t* maskPtr = NULL;
            if (inputs->size() > 3 && inputs->Get(3)->fd() >= 0) {
                maskPtr = mapped_ptrs[3];
            }
            int32_t seq_current = intParams[1];
            int32_t seq_add = intParams[2];
            int32_t page_count = intParams[9];
            int32_t page_size = intParams[10];
            int32_t page_table_capacity = (params && params->size() > 11) ? intParams[11] : 0;
            int32_t value_c4 = (params && params->size() > 12) ? intParams[12] : 0;
            // Columns the host reserved for the per-worker workspace. The command outlives the build
            // (a decode command is reused while the KV extent grows), so this -- not ATTN_FIXED_WORKSPACE_KV
            // -- is the real bound; 0 from an older host falls back to the compile-time limit.
            int32_t workspace_kv        = (params && params->size() > 13) ? intParams[13] : 0;
            int32_t kv_quant_mode       = (params && params->size() > 14) ? intParams[14] : 0;

            uint8_t* outPtr = mapped_ptrs[inputs->size()];
            uint8_t* workspacePtr = mapped_ptrs[inputs->size() + 1];
            if (page_count > 0 && page_table_capacity > 0) {
                if (inputs->size() <= 4 || mapped_ptrs[4] == NULL || page_count > page_table_capacity) {
                    FARF(ERROR, "DSP_OP_FLASH_ATTN page table mismatch: page_count=%d capacity=%d inputs=%d",
                         page_count, page_table_capacity, (int)inputs->size());
                    ret = AEE_EBADPARM;
                    break;
                }
                const int32_t* pageTable = reinterpret_cast<const int32_t*>(mapped_ptrs[4]);
                std::vector<uint8_t*> pastKPages(page_count);
                std::vector<uint8_t*> pastVPages(page_count);
                for (int i = 0; i < page_count; ++i) {
                    int32_t kFd = pageTable[4 * i + 0];
                    int32_t kOffset = pageTable[4 * i + 1];
                    int32_t vFd = pageTable[4 * i + 2];
                    int32_t vOffset = pageTable[4 * i + 3];
                    void* kMap = mmap_manager_get_map_local(mmap_manager, kFd);
                    void* vMap = mmap_manager_get_map_local(mmap_manager, vFd);
                    if (kFd < 0 || vFd < 0 || kMap == NULL || vMap == NULL) {
                        FARF(ERROR, "DSP_OP_FLASH_ATTN page table map failed: page=%d kfd=%d vfd=%d",
                             i, kFd, vFd);
                        ret = AEE_EBADPARM;
                        break;
                    }
                    pastKPages[i] = (uint8_t*)kMap + kOffset;
                    pastVPages[i] = (uint8_t*)vMap + vOffset;
                }
                if (ret != 0) {
                    break;
                }
                ret = htp_ops_flash_attn_pages(outPtr, qPtr, kPtr, vPtr, maskPtr, workspacePtr, pastKPages.data(),
                                               pastVPages.data(), intParams[0], seq_current, seq_add, intParams[3],
                                               intParams[4], intParams[5], floatParams[6], intParams[7], intParams[8],
                                               page_count, page_size, value_c4, workspace_kv, kv_quant_mode);
            } else if (page_count > 0 && inputs->size() >= (uint32_t)(4 + 2 * page_count)) {
                std::vector<uint8_t*> pastKPages(page_count);
                std::vector<uint8_t*> pastVPages(page_count);
                for (int i = 0; i < page_count; ++i) {
                    pastKPages[i] = mapped_ptrs[4 + 2 * i];
                    pastVPages[i] = mapped_ptrs[5 + 2 * i];
                }
                ret = htp_ops_flash_attn_pages(outPtr, qPtr, kPtr, vPtr, maskPtr, workspacePtr, pastKPages.data(),
                                               pastVPages.data(), intParams[0], seq_current, seq_add, intParams[3],
                                               intParams[4], intParams[5], floatParams[6], intParams[7], intParams[8],
                                               page_count, page_size, value_c4, workspace_kv, kv_quant_mode);
            } else {
                if (page_count > 0) {
                    FARF(ERROR, "DSP_OP_FLASH_ATTN page inputs mismatch: page_count=%d inputs=%d",
                         page_count, (int)inputs->size());
                    ret = AEE_EBADPARM;
                    break;
                }
                uint8_t* pastKPtr = mapped_ptrs[4];
                uint8_t* pastVPtr = mapped_ptrs[5];
                ret = htp_ops_flash_attn(outPtr, qPtr, kPtr, vPtr, maskPtr, workspacePtr, pastKPtr, pastVPtr,
                                         intParams[0], seq_current, seq_add, intParams[3], intParams[4], intParams[5],
                                         floatParams[6], intParams[7], intParams[8], value_c4, workspace_kv);
            }
            break;
        }
        case DSP_OP_FLASH_ATTENTION_BLOCK: {
            ret = htp_ops_flash_attention_block(mapped_ptrs[inputs->size()],
                                                  mapped_ptrs[inputs->size() + 1],
                                                  mapped_ptrs[inputs->size() + 2],
                                                  mapped_ptrs[0],
                                                  mapped_ptrs[1],
                                                  mapped_ptrs[2],
                                                  inputs->size() > 3 ? mapped_ptrs[3] : NULL,
                                                  mapped_ptrs[4],
                                                  mapped_ptrs[5],
                                                  mapped_ptrs[6],
                                                  outputs->size() > 3 ? mapped_ptrs[inputs->size() + 3] : NULL,
                                                  intParams[0], intParams[1], intParams[2],
                                                  intParams[3], intParams[4], floatParams[5]);
            break;
        }
        case DSP_OP_BINARY_ELEMENTWISE: {
            ret = htp_ops_binary_elementwise(mapped_ptrs[2],
                                              mapped_ptrs[0],
                                              mapped_ptrs[1],
                                              intParams[0], intParams[1], intParams[2], intParams[3], intParams[4],
                                              intParams[5], intParams[6], intParams[7],
                                              params && params->size() > 8 ? intParams + 8 : nullptr,
                                              params ? (int32_t)params->size() - 8 : 0);
            break;
        }
        case DSP_OP_SELECT: {
            ret = htp_ops_select(mapped_ptrs[3],
                                 mapped_ptrs[0],
                                 mapped_ptrs[1],
                                 mapped_ptrs[2],
                                 intParams[0], intParams[1], intParams[2], intParams[3], intParams[4], intParams[5],
                                 intParams[6], intParams[7]);
            break;
        }
        case DSP_OP_TOPKV2_K1_FP16: {
            ret = htp_ops_topkv2_k1_fp16(mapped_ptrs[inputs->size()],
                                         mapped_ptrs[inputs->size() + 1],
                                         mapped_ptrs[0],
                                         intParams[0], intParams[1]);
            break;
        }
        case DSP_OP_TOPKV2_FP16: {
            ret = htp_ops_topkv2_fp16(mapped_ptrs[inputs->size()],
                                      mapped_ptrs[inputs->size() + 1],
                                      mapped_ptrs[0],
                                      intParams[0], intParams[1], intParams[2]);
            break;
        }
        case DSP_OP_TOPKV2_SMALL_FP16:
          {
            const auto numInputs = inputs->size();
            if (params == nullptr || params->size() != 3 || numInputs < 1 || numInputs > 2 || outputs->size() != 2 ||
                (numInputs == 2 && mapped_ptrs[1] == nullptr)) {
              ret = AEE_EBADPARM;
              break;
            }
            ret = htp_ops_topkv2_small_fp16(mapped_ptrs[numInputs], mapped_ptrs[numInputs + 1], mapped_ptrs[0],
                                            numInputs == 2 ? mapped_ptrs[1] : nullptr, intParams[0], intParams[1],
                                            intParams[2]);
            break;
          }
        case DSP_OP_INDEXED_LINEAR_FP16:
          {
            const auto numInputs = inputs->size();
            const bool route     = params != nullptr && params->size() == 15 && intParams[11] != 0;
            if (params == nullptr || params->size() != 15 || numInputs != (route ? 5u : 4u) || outputs->size() != 1) {
              ret = AEE_EBADPARM;
              break;
            }
            ret = htp_ops_indexed_linear_fp16(mapped_ptrs[numInputs], mapped_ptrs[0], mapped_ptrs[1], mapped_ptrs[2],
                                              nullptr, mapped_ptrs[3], route ? mapped_ptrs[4] : nullptr, intParams[0],
                                              intParams[1], intParams[2], intParams[3], intParams[4], intParams[5],
                                              intParams[6], intParams[7], intParams[8], intParams[9], intParams[10],
                                              intParams[11], floatParams[12], floatParams[13], intParams[14]);
            break;
          }
        case DSP_OP_SOFTMAX: {
            // padTo: packed-flat pack-tail lanes the kernel zeroes itself; absent (size 4) from
            // old hosts, which zero the tail host-side instead.
            ret = htp_ops_softmax(mapped_ptrs[inputs->size()],
                                  mapped_ptrs[0],
                                  intParams[0], intParams[1], intParams[2], intParams[3],
                                  params && params->size() > 4 ? intParams[4] : 0);
            break;
        }
        case DSP_OP_REDUCTION: {
            ret = htp_ops_reduction(mapped_ptrs[inputs->size()],
                                    mapped_ptrs[0],
                                    intParams[0], intParams[1], intParams[2], intParams[3], intParams[4]);
            break;
        }
        case DSP_OP_MASKED_REDUCTION: {
            ret = htp_ops_masked_reduction(mapped_ptrs[inputs->size()],
                                           mapped_ptrs[0],
                                           mapped_ptrs[1],
                                           intParams[0], intParams[1], intParams[2], intParams[3], intParams[4]);
            break;
        }
        case DSP_OP_RELU6: {
            ret = htp_ops_relu6(mapped_ptrs[inputs->size()],
                                mapped_ptrs[0],
                                intParams[0], intParams[1], floatParams[2], floatParams[3]);
            break;
        }
        case DSP_OP_RELU: {
            ret = htp_ops_relu(mapped_ptrs[inputs->size()],
                               mapped_ptrs[0],
                               intParams[0], intParams[1], floatParams[2]);
            break;
        }
        case DSP_OP_PRELU: {
            ret = htp_ops_prelu(mapped_ptrs[inputs->size()],
                                mapped_ptrs[0],
                                mapped_ptrs[1],
                                intParams[0], intParams[1], intParams[2],
                                intParams[3], intParams[4], intParams[5],
                                params && params->size() > 6 ? intParams[6] : 1);
            break;
        }
        case DSP_OP_LSTM: {
            const int outputBase = inputs->size();
            const int outputCount = intParams[6];
            uint8_t* yh = outputCount > 1 ? mapped_ptrs[outputBase + 1] : nullptr;
            uint8_t* yc = outputCount > 2 ? mapped_ptrs[outputBase + 2] : nullptr;
            uint8_t* scratch = outputs->size() > outputCount ? mapped_ptrs[outputBase + outputCount] : nullptr;
            const uint8_t* packedW = inputs->size() > 6 ? mapped_ptrs[6] : nullptr;
            const uint8_t* packedR = inputs->size() > 7 ? mapped_ptrs[7] : nullptr;
            const int32 packedWeightBytes = params && params->size() > 17 ? intParams[17] : 0;
            ret = htp_ops_lstm(mapped_ptrs[outputBase], yh, yc,
                               mapped_ptrs[0], mapped_ptrs[1], mapped_ptrs[2], mapped_ptrs[3],
                               mapped_ptrs[4], mapped_ptrs[5], packedW, packedR,
                               intParams[0], intParams[1], intParams[2], intParams[3],
                               intParams[4], intParams[5], outputCount, intParams[16],
                               scratch, intParams + 7, packedWeightBytes);
            break;
        }
        case DSP_OP_WEIGHT_REORDER: {
            const WeightReorderParam* reorderParams = reinterpret_cast<const WeightReorderParam*>(intParams);
            ret = htp_ops_weight_reorder(mapped_ptrs[1],
                                          mapped_ptrs[0],
                                          reorderParams);
            break;
        }
        case DSP_OP_WEIGHT_REORDER_INT4: {
            ret = htp_ops_weight_reorder_int4(mapped_ptrs[1],
                                               mapped_ptrs[0],
                                               intParams[0], intParams[1], intParams[2]);
            break;
        }
        case DSP_OP_IM2COL_CONVOLUTION_FP16: {
            HmxIm2ColConvParam im2colParams = {};
            size_t             paramBytes   = params ? params->size() * sizeof(int32_t) : 0;
            // Host/skel ABI guard: refuse a version-skewed param blob instead of misreading it.
            if (paramBytes != sizeof(im2colParams)) {
              ret = AEE_EBADPARM;
              break;
            }
            memcpy(&im2colParams, intParams, paramBytes);
            ret = htp_ops_im2col_convolution_fp16(mapped_ptrs[inputs->size()], mapped_ptrs[0], mapped_ptrs[1],
                                                  mapped_ptrs[2], &im2colParams);
            break;
        }
        case DSP_OP_CONV1X1_DIRECT_W8A16_SYM_PER_CHANNEL: {
            HmxIm2ColConvParam im2colParams = {};
            size_t             paramBytes   = params ? params->size() * sizeof(int32_t) : 0;
            // Host/skel ABI guard: refuse a version-skewed param blob instead of misreading it.
            if (paramBytes != sizeof(im2colParams)) {
              ret = AEE_EBADPARM;
              break;
            }
            memcpy(&im2colParams, intParams, paramBytes);
            ret = hmx_conv1x1_direct_w8a16_sym_per_channel(mapped_ptrs[inputs->size()], mapped_ptrs[0], mapped_ptrs[1],
                                                           mapped_ptrs[2], &im2colParams);
            break;
          }
        case DSP_OP_MATMUL_W8A16_BLOCK_FP16:
          {
            HmxIm2ColConvParam matmulParams = {};
            size_t             paramBytes   = params ? params->size() * sizeof(int32_t) : 0;
            if (paramBytes != sizeof(matmulParams)) {
              ret = AEE_EBADPARM;  // host/skel ABI mismatch (see DSP_CAP_IM2COL_ABI_V2)
              break;
            }
            memcpy(&matmulParams, intParams, paramBytes);
            ret = hmx_matmul_w8a16_block_fp16(mapped_ptrs[inputs->size()], mapped_ptrs[0], mapped_ptrs[1],
                                              mapped_ptrs[2], &matmulParams);
            break;
          }
        case DSP_OP_CONV1X1_DIRECT_FP16: {
            HmxIm2ColConvParam im2colParams = {};
            size_t             paramBytes   = params ? params->size() * sizeof(int32_t) : 0;
            // Host/skel ABI guard: refuse a version-skewed param blob instead of misreading it.
            if (paramBytes != sizeof(im2colParams)) {
              ret = AEE_EBADPARM;
              break;
            }
            memcpy(&im2colParams, intParams, paramBytes);
            ret = htp_ops_conv1x1_direct_fp16(mapped_ptrs[inputs->size()], mapped_ptrs[0], mapped_ptrs[1],
                                              mapped_ptrs[2], &im2colParams);
            break;
          }
        case DSP_OP_VISION_ATTENTION_FP16:
          {
            ret = htp_ops_vision_attention_fp16(mapped_ptrs[inputs->size()], mapped_ptrs[0], mapped_ptrs[1],
                                                mapped_ptrs[2], inputs->size() > 3 ? mapped_ptrs[3] : nullptr,
                                                outputs->size() > 1 ? mapped_ptrs[inputs->size() + 1] : nullptr,
                                                intParams[0], intParams[1], intParams[2], intParams[3], floatParams[4],
                                                intParams[5], intParams[6]);
            break;
          }
        case DSP_OP_VISION_FLASH_ATTENTION_FP16:
          {
            ret = htp_ops_vision_flash_attention_fp16(mapped_ptrs[inputs->size()], mapped_ptrs[0], mapped_ptrs[1],
                                                      mapped_ptrs[2], inputs->size() > 3 ? mapped_ptrs[3] : nullptr,
                                                      outputs->size() > 1 ? mapped_ptrs[inputs->size() + 1] : nullptr,
                                                      intParams[0], intParams[1], intParams[2], intParams[3],
                                                      floatParams[4], intParams[5], intParams[6]);
            break;
          }
        case DSP_OP_GET_INFO: {
            ret = htp_ops_getInfo_impl(mapped_ptrs[0]);
            break;
        }
        case DSP_OP_SHARED_GATHER: {
            ret = htp_ops_shared_gather(mapped_ptrs[inputs->size()], mapped_ptrs[0], mapped_ptrs[1], intParams[0],
                                        intParams[1], intParams[2], intParams[3], intParams[4],
                                        params->size() > 5 ? intParams[5] : 1, params->size() > 6 ? intParams[6] : 0);
            break;
        }
        default:
            ret = opType;
            break;
    }

    // Preserve VTCM staged Q4 activation across non-VTCM ops that do not alias the input buffer
    // (e.g. TENSOR_CONVERT / UNARY / TOPKV2 between shared_expert_gate, router, and shared_expert/gate_up).
    // Any op that touches VTCM automatically bumps vtcm_manager_get_gen().
    if (opType != DSP_OP_MATMUL_Q4A16_BLOCK_FP16 && opType != DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16) {
      if (opType == DSP_OP_UNARY && params && params->size() >= 3) {
        const size_t outBytes = (size_t) intParams[0] * (size_t) intParams[2];
        hmx_matmulq4fp16_invalidate_act_if_overlap(mapped_ptrs[inputs->size()], outBytes);
      } else if (opType == DSP_OP_TENSOR_CONVERT && params && params->size() >= 5) {
        const size_t pack      = 64;
        const size_t cPad      = ((size_t) intParams[2] + pack - 1) / pack * pack;
        const size_t elemBytes = intParams[3] > 0 ? (size_t) intParams[3] : 2u;
        const size_t outBytes  = (size_t) intParams[0] * (size_t) intParams[1] * cPad * elemBytes;
        hmx_matmulq4fp16_invalidate_act_if_overlap(mapped_ptrs[inputs->size()], outBytes);
      } else if (opType == DSP_OP_TOPKV2_SMALL_FP16 && params && params->size() >= 3 && outputs->size() >= 2) {
        const size_t rows    = (size_t) intParams[1];
        const size_t k       = (size_t) intParams[2];
        const size_t valCols = inputs->size() >= 2 ? (size_t) intParams[0] : k;
        hmx_matmulq4fp16_invalidate_act_if_overlap(mapped_ptrs[inputs->size()], rows * valCols * 2u);
        hmx_matmulq4fp16_invalidate_act_if_overlap(mapped_ptrs[inputs->size() + 1], rows * k * 4u);
      } else if (opType == DSP_OP_RASTER_BLIT && outputs && outputs->size() >= 1) {
        const int64_t blitBytes = cmd_conservative_io_bytes(command, true, 0);
        if (blitBytes > 0) {
          hmx_matmulq4fp16_invalidate_act_if_overlap(mapped_ptrs[inputs->size()], (size_t) blitBytes);
        } else {
          hmx_matmulq4fp16_invalidate_act_stage();
        }
      } else {
        hmx_matmulq4fp16_invalidate_act_stage();
      }
    }

    return ret;
}

// A VTCM overflow is reported as this base plus the DSPOpType that overflowed, so the host's
// "execute_command_group failed with code N" names the op instead of just saying out-of-memory.
static constexpr int kVtcmOverflowStatusBase = 0x5000;

static int execute_parsed_command(MmapManager *mmap_manager, const DSPCOMMAND::Command *command,
                                  int *profile = nullptr) {
  if (command == nullptr) {
    FARF(ERROR, "execute_single_command: Failed to parse FlatBuffers Command");
    return 72;
  }
  unsigned long long start_time = 0;
  if (profile) {
    start_time = HAP_perf_get_time_us();
  }

  const unsigned int vtcmOverflowBefore = htp_vtcm_overflow_count();
  int                ret                = htp_execute_command(mmap_manager, command);
  if (ret == 0 && htp_vtcm_overflow_count() != vtcmOverflowBefore) {
    // vtcm_seq_alloc clamped a request back into VTCM, so this op's buffers alias each other and
    // its output is garbage. Report the op type in the code: the host only prints the return value,
    // and FARF does not reach logcat on every arch.
    FARF(ERROR, "[HTP] op %d overflowed VTCM by %u bytes", (int) command->type(), htp_vtcm_overflow_worst_bytes());
    return kVtcmOverflowStatusBase + (int) command->type();
  }

  if (profile) {
    unsigned long long end_time = HAP_perf_get_time_us();
    int                opType   = command->type();
    profile[opType] += (int) (end_time - start_time);
#if HTP_MM_PHASE_PROFILE
        // HMX prefill phase breakdown into spare slots 200..231: 200..212 plus 224 and 228..231 are
        // microseconds, the rest are traffic / shape counters (see getDSPOpName). 229..231 (pre-loop
        // submits, next-panel submits, allocation) share their slots with the LA profiler, whose names the
        // host prints for them; the two profilers are never enabled together.
        extern unsigned long long g_mm_phase_us[32];
        for (int _p = 0; _p < 32; ++_p) {
          profile[200 + _p] = (int) g_mm_phase_us[_p];
        }
        // MoE projection stages in 104..115; shares the range with the microbench,
        // which is never enabled together with this profiler.
        extern unsigned long long g_il_phase_us[10];
        for (int _p = 0; _p < 10; ++_p) {
          profile[104 + _p] = (int) g_il_phase_us[_p];
        }
#endif
#if HTP_MM_MICROBENCH
        extern unsigned long long g_mm_mb[16];
        for (int _p = 0; _p < 16; ++_p) {
          profile[104 + _p] = (int) g_mm_mb[_p];
        }
#endif
#if HTP_IM2COL_PHASE_PROFILE
        extern unsigned long long g_im2col_phase_us[8];
        for (int _p = 0; _p < 6; ++_p) {
          profile[140 + _p] = (int) g_im2col_phase_us[_p];
        }
        extern unsigned long long g_im2col_fill_worker_us[30];
        for (int _p = 0; _p < 30; ++_p) {
          profile[150 + _p] = (int) g_im2col_fill_worker_us[_p];
        }
#endif
        {
          // Vision flash-attention phase breakdown; stays zero (thus unprinted) when the skel was
          // built with HTP_ATTN_PHASE_PROFILE off.
          extern unsigned long long g_attn_phase_us[8];
          for (int _p = 0; _p < 6; ++_p) {
            profile[180 + _p] = (int) g_attn_phase_us[_p];
          }
          extern unsigned long long g_attn_sync_us[8];
          for (int _p = 0; _p < 5; ++_p) {
            profile[186 + _p] = (int) g_attn_sync_us[_p];
          }
        }
#if HTP_LA_HMX_SELFCHECK
        extern unsigned long long g_la_sc[4];
        for (int _p = 0; _p < 4; ++_p) {
          profile[229 + _p] = (int) g_la_sc[_p];
        }
#endif
#if HTP_LA_MICROBENCH
        extern unsigned long long g_la_mb_us[6];
        for (int _p = 0; _p < 6; ++_p) {
          profile[229 + _p] = (int) g_la_mb_us[_p];
        }
#endif
#if HTP_LA_PHASE_PROFILE
        // Summed over workers, in microseconds (qtimer is 19.2 MHz). Divide by the worker count for the
        // stage's share of the op's wall clock.
        extern unsigned long long g_la_phase_ticks[32][15];
        for (int _p = 0; _p < 15; ++_p) {
          unsigned long long _sum = 0;
          for (int _w = 0; _w < 32; ++_w) {
            _sum += g_la_phase_ticks[_w][_p];
          }
          profile[229 + _p] = (int) (_sum * 10 / 192);
        }
#endif
        if (opType == DSP_OP_TENSOR_CONVERT) {
            auto params = command->params();
            const int32_t* intParams = params ? params->data() : nullptr;
            if (intParams) {
                const int convertType = intParams[4];
                if (convertType >= 0 && convertType < 4) {
                    profile[100 + convertType] += (int)(end_time - start_time);
                }
            }
        } else if (opType == DSP_OP_UNARY) {
            auto params = command->params();
            const int32_t* intParams = params ? params->data() : nullptr;
            const int bucket = htp_profile_unary_bucket(intParams);
            if (bucket >= 120 && bucket <= 133) {
                profile[bucket] += (int)(end_time - start_time);
            }
        }
  }

    return ret;
}

static int execute_single_command(MmapManager *mmap_manager, int32 cmdFd, int32 cmdOffset, int32 cmdSize, int32 dirty,
                                  int *profile = nullptr) {
  void *cmd_base = NULL;
  if ((cmd_base = mmap_manager_get_map_local(mmap_manager, cmdFd)) == NULL) {
    FARF(ERROR, "execute_single_command: mmap failed for cmdFd %d", cmdFd);
    return 71;
  }
  uint8_t *cmd_ptr = (uint8_t *) cmd_base + cmdOffset;
  if (dirty) {
    qurt_mem_cache_clean((qurt_addr_t) cmd_ptr, cmdSize, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
  }
  return execute_parsed_command(mmap_manager, flatbuffers::GetRoot<DSPCOMMAND::Command>(cmd_ptr), profile);
}

static constexpr int kMaxCommandSize = 4096;
static constexpr int kCommandEntrySize = 3;

static bool command_is_dirty(const int* commands, int index) {
    return commands[index * kCommandEntrySize + 2] <= 0;
}

static int command_size(const int* commands, int index) {
    const int size = commands[index * kCommandEntrySize + 2];
    return size == 0 ? kMaxCommandSize : (size < 0 ? -size : size);
}

struct GroupLiveEvent {
  int32_t fd;
  uint8_t isOut;
  int64_t off;
  int64_t end;
};

struct GroupBucketEvent {
  int32_t  cmdIdx;
  uint32_t off;
  uint32_t end;
};

static inline int64_t safe_mul_i64(int64_t a, int64_t b) {
  if (a <= 0 || b <= 0 || a > INT64_MAX / b) {
    return -1;
  }
  return a * b;
}

static inline int64_t safe_mul3_i64(int64_t a, int64_t b, int64_t c) {
  return safe_mul_i64(safe_mul_i64(a, b), c);
}

static inline int64_t safe_mul4_i64(int64_t a, int64_t b, int64_t c, int64_t d) {
  return safe_mul_i64(safe_mul3_i64(a, b, c), d);
}

static inline int64_t round_up_64(int64_t v) {
  if (v <= 0 || v > INT64_MAX - 63) {
    return -1;
  }
  return ((v + 63) / 64) * 64;
}

// Strict lower bound on the contiguous byte range [0, return) starting at outputs[outIdx].offset()
// that command `ck` unconditionally overwrites on successful execution.
// Returns 0 whenever full contiguous write coverage cannot be proven from ck's own parameters.
static int64_t cmd_guaranteed_write_bytes(const DSPCOMMAND::Command *ck, size_t outIdx) {
  if (ck == nullptr) {
    return 0;
  }
  auto outs   = ck->outputs();
  auto params = ck->params();
  if (outs == nullptr || outIdx >= outs->size() || params == nullptr || params->size() == 0) {
    return 0;
  }
  const int32_t *ip   = params->data();
  const size_t   npar = params->size();
  int64_t        res  = 0;
  switch (ck->type()) {
    case DSP_OP_MATMUL_Q4A16_BLOCK_FP16:
    case DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16:
      if (outIdx == 0 && npar >= 8) {
        const int32_t m         = ip[0];
        const int32_t n         = ip[2];
        const int32_t rowStride = npar > 11 ? ip[11] : m;
        const int32_t rowOffset = npar > 12 ? ip[12] : 0;
        if (m > 0 && n > 0 && rowOffset == 0 && (rowStride <= 0 || rowStride == m)) {
          if ((n % 64) == 0) {
            res = safe_mul3_i64(m, n, 2);
          } else if (m == 1 && (n % 32) == 0) {
            res = safe_mul_i64(n, 2);
          }
        }
      }
      break;
    case DSP_OP_MATMUL_Q4A16_FP16:
      if (outIdx == 0 && npar >= 8) {
        const int32_t m = ip[0];
        const int32_t n = ip[2];
        if (m > 0 && n > 0 && (n % 64) == 0) {
          res = safe_mul3_i64(m, n, 2);
        }
      }
      break;
    case DSP_OP_MATMUL_Q4A16_GEMV_I8:
    case DSP_OP_MATMUL_W8A16_GEMV_I8:
      if (outIdx == 0 && npar >= 3) {
        const int32_t n = ip[2];
        if (n > 0 && (n % 32) == 0) {
          res = safe_mul_i64(n, 2);
        }
      }
      break;
    case DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED:
      if (npar >= 12) {
        const int32_t gateUp = ip[10];
        const int32_t nmem   = ip[11];
        if (nmem >= 1 && nmem <= DSP_GEMV_I8_MAX_SEGMENTS && npar >= (size_t) (12 + nmem)) {
          if (gateUp != 0) {
            if (outIdx == 0 && nmem == 2 && ip[12] == ip[13] && ip[12] > 0 && (ip[12] % 32) == 0) {
              res = safe_mul_i64(ip[12], 2);
            }
          } else if (outIdx < (size_t) nmem) {
            const int32_t n = ip[12 + outIdx];
            if (n > 0 && (n % 32) == 0) {
              res = safe_mul_i64(n, 2);
            }
          }
        }
      }
      break;
    case DSP_OP_LAYER_NORM:
      if (outIdx == 0 && npar >= 2) {
        res = safe_mul3_i64(ip[0], ip[1], 2);
      }
      break;
    case DSP_OP_LAYER_NORM_PACKED:
      if (outIdx == 0 && npar >= 2) {
        const int32_t batch = ip[0];
        const int32_t ch    = ip[1];
        if (batch > 0 && ch > 0) {
          if ((ch % 64) == 0) {
            res = safe_mul3_i64(batch, ch, 2);
          } else if (batch == 1) {
            res = safe_mul_i64(ch, 2);
          }
        }
      }
      break;
    case DSP_OP_ADD_FUSE_LAYERNORM:
      if (outIdx < 2 && npar >= 2) {
        const int32_t batch = ip[0];
        const int32_t ch    = ip[1];
        if (batch > 0 && ch > 0) {
          if ((ch % 64) == 0) {
            res = safe_mul3_i64(batch, ch, 2);
          } else if (batch == 1) {
            res = safe_mul_i64(ch, 2);
          }
        }
      }
      break;
    case DSP_OP_GATED_RMS_NORM:
      if (outIdx == 0 && npar * sizeof(int32_t) == sizeof(DSPGatedRMSNormParam)) {
        const DSPGatedRMSNormParam *p = (const DSPGatedRMSNormParam *) ip;
        if (p->batch > 0 && p->heads > 0 && p->inside > 0 && (p->inside % 64) == 0) {
          res = safe_mul4_i64(p->batch, p->heads, p->inside, 2);
        }
      }
      break;
    case DSP_OP_BINARY_ELEMENTWISE:
      if (outIdx == 0 && npar >= 5) {
        const int32_t bytes = ip[4];
        if (bytes == 1 || bytes == 2 || bytes == 4) {
          res = safe_mul_i64(ip[0], bytes);
        }
      }
      break;
    case DSP_OP_UNARY:
      if (outIdx == 0 && npar >= 3) {
        const int32_t bytes = ip[2];
        if (bytes == 1 || bytes == 2 || bytes == 4) {
          res = safe_mul_i64(ip[0], bytes);
        }
      }
      break;
    case DSP_OP_CAST:
      if (outIdx == 0 && npar >= 2) {
        const int32_t ct = ip[1];
        if (ct == 0 || ct == 2) {
          res = safe_mul_i64(ip[0], 2);
        } else if (ct == 1 || ct == 3) {
          res = safe_mul_i64(ip[0], 4);
        }
      }
      break;
    case DSP_OP_TENSOR_CONVERT:
      if (outIdx == 0 && npar >= 5) {
        const int32_t batch = ip[0];
        const int32_t area  = ip[1];
        const int32_t c     = ip[2];
        const int32_t bytes = ip[3];
        const int32_t ct    = ip[4];
        if (batch > 0 && area > 0 && c > 0 && (bytes == 1 || bytes == 2 || bytes == 4)) {
          if (ct == 0 || ct == 2) {
            res = safe_mul4_i64(batch, area, c, bytes);
          } else if (ct == 1) {
            if ((c % 64) == 0) {
              res = safe_mul4_i64(batch, area, c, bytes);
            } else if (batch == 1 && area == 1) {
              res = safe_mul_i64(c, bytes);
            }
          } else if (ct == 3) {
            const int64_t ca = safe_mul_i64(c, area);
            if (ca > 0 && (ca % 64) == 0) {
              res = safe_mul3_i64(batch, ca, bytes);
            }
          }
        }
      }
      break;
    case DSP_OP_SOFTMAX:
      if (outIdx == 0 && npar >= 4) {
        const int32_t bytes = ip[3];
        if (bytes == 2 || bytes == 4) {
          res = safe_mul4_i64(ip[0], ip[1], ip[2], bytes);
        }
      }
      break;
    case DSP_OP_ROPE:
    case DSP_OP_ROPE_ILV_POSTNORM:
    case DSP_OP_ROPE_FUSE_LAYERNORM:
      if (outIdx < 2 && npar >= 4 && ip[3] > 0 && (ip[3] % 64) == 0) {
        const int64_t ch = safe_mul_i64(outIdx == 0 ? ip[1] : ip[2], ip[3]);
        if (ch > 0) {
          res = safe_mul3_i64(ip[0], ch, 2);
        }
      }
      break;
    case DSP_OP_ZERO:
      if (outIdx == 0 && ip[0] > 0) {
        res = (int64_t) ip[0];
      }
      break;
    case DSP_OP_RELU:
    case DSP_OP_RELU6:
      if (outIdx == 0 && npar >= 2 && (ip[1] == 2 || ip[1] == 4)) {
        res = safe_mul_i64(ip[0], ip[1]);
      }
      break;
    case DSP_OP_SCALE:
      if (outIdx == 0 && npar >= 2) {
        res = safe_mul3_i64(ip[0], ip[1], 128);
      }
      break;
    case DSP_OP_TOPKV2_SMALL_FP16:
      if (outIdx < 2 && npar >= 3) {
        const int32_t rowSize = ip[0];
        const int32_t rows    = ip[1];
        const int32_t k       = ip[2];
        if (rowSize > 0 && rows > 0 && k > 0 && k <= rowSize) {
          if (outIdx == 0) {
            const bool hasBias = (ck->inputs() && ck->inputs()->size() == 2 && ck->inputs()->Get(1)->fd() >= 0);
            res                = safe_mul3_i64(rows, hasBias ? rowSize : k, 2);
          } else {
            res = safe_mul3_i64(rows, k, 4);
          }
        }
      }
      break;
    case DSP_OP_TOPKV2_FP16:
      if (outIdx < 2 && npar >= 3 && ip[0] > 0 && ip[1] > 0 && ip[2] > 0 && ip[2] <= ip[0]) {
        res = safe_mul3_i64(ip[1], ip[2], outIdx == 0 ? 2 : 4);
      }
      break;
    case DSP_OP_TOPKV2_K1_FP16:
      if (outIdx < 2 && npar >= 2 && ip[0] > 0 && ip[1] > 0) {
        res = safe_mul_i64(ip[1], outIdx == 0 ? 2 : 4);
      }
      break;
    case DSP_OP_INDEXED_LINEAR_FP16:
      // Expert IDs are data-dependent (out-of-range IDs may be skipped), so do not treat as unconditional overwrite.
      break;
    case DSP_OP_LINEAR_ATTN:
      if (outIdx == 0 && npar * sizeof(int32_t) == sizeof(DSPLinearAttnParam)) {
        const DSPLinearAttnParam *p = (const DSPLinearAttnParam *) ip;
        if (p->type == DSP_LINEAR_ATTN_GATED_DELTA && p->seqLen > 0 && p->headVDim > 0 && (p->headVDim % 64) == 0) {
          const int64_t ch = safe_mul_i64(p->numVHeads, p->headVDim);
          if (ch > 0) {
            res = safe_mul3_i64(p->seqLen, ch, 2);
          }
        }
      }
      break;
    case DSP_OP_FLASH_ATTN:
      if (outIdx == 0 && npar >= 6 && ip[0] > 0 && ip[1] >= 0 && ip[2] >= 0 && (int64_t) ip[1] + ip[2] > 0 &&
          ip[3] > 0 && ip[5] > 0 && (ip[5] % 64) == 0) {
        const int64_t ch = safe_mul_i64(ip[3], ip[5]);
        if (ch > 0) {
          res = safe_mul3_i64(ip[0], ch, 2);
        }
      }
      break;
    case DSP_OP_RASTER_BLIT:
      if (outIdx == 0 && npar == 15) {
        const int32_t regionCount = ip[0];
        const int32_t bytes       = ip[1];
        const int32_t dstOff      = ip[5];
        const int64_t s0          = ip[6];
        const int64_t s1          = ip[7];
        const int64_t s2          = ip[8];
        if (regionCount == 1 && bytes > 0 && dstOff == 0 && s0 > 0 && s1 > 0 && s2 > 0 && ip[14] == 1 &&
            (s1 == 1 || ip[13] == s2) && (s0 == 1 || (int64_t) ip[12] == safe_mul_i64(s1, s2))) {
          res = safe_mul4_i64(s0, s1, s2, bytes);
        }
      }
      break;
    default:
      break;
  }
  return res > 0 ? res : 0;
}

// Conservative upper bound on the byte span [0, return) accessed from inputs[idx] (when !isOut)
// or outputs[idx] (when isOut). Returns -1 if the span cannot be bounded safely, in which case
// callers must assume access may reach the end of the underlying buffer.
static int64_t cmd_conservative_io_bytes(const DSPCOMMAND::Command *ck, bool isOut, size_t idx) {
  if (ck == nullptr) {
    return -1;
  }
  auto vec    = isOut ? ck->outputs() : ck->inputs();
  auto params = ck->params();
  if (vec == nullptr || idx >= vec->size() || params == nullptr || params->size() == 0) {
    return -1;
  }
  const int32_t *ip   = params->data();
  const size_t   npar = params->size();
  switch (ck->type()) {
    case DSP_OP_MATMUL_Q4A16_BLOCK_FP16:
    case DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16:
    case DSP_OP_MATMUL_Q4A16_FP16:
      if (npar >= 8) {
        const int32_t m         = ip[0];
        const int32_t k         = ip[1];
        const int32_t n         = ip[2];
        const int32_t rowStride = (ck->type() != DSP_OP_MATMUL_Q4A16_FP16 && npar > 11) ? ip[11] : m;
        const int32_t rowOffset = (ck->type() != DSP_OP_MATMUL_Q4A16_FP16 && npar > 12) ? ip[12] : 0;
        if (m <= 0 || k <= 0 || n <= 0 || rowOffset < 0) {
          return -1;
        }
        const int64_t endRows = (int64_t) rowOffset + m;
        const int64_t effMs   = (rowStride > endRows) ? (int64_t) rowStride : endRows;
        if (!isOut && idx == 0) {
          return safe_mul3_i64(round_up_64(k), effMs, 2);
        }
        if (isOut && idx == 0) {
          return safe_mul3_i64(round_up_64(n), effMs, 2);
        }
      }
      return -1;
    case DSP_OP_MATMUL_Q4A16_GEMV_I8:
    case DSP_OP_MATMUL_W8A16_GEMV_I8:
      if (npar >= 3) {
        if (!isOut && idx == 0) {
          return safe_mul_i64(round_up_64(ip[1]), 2);
        }
        if (isOut && idx == 0) {
          return safe_mul_i64(round_up_64(ip[2]), 2);
        }
      }
      return -1;
    case DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED:
      if (npar >= 12) {
        const int32_t gateUp = ip[10];
        const int32_t nmem   = ip[11];
        if (!isOut && idx == 0) {
          return safe_mul_i64(round_up_64(ip[1]), 2);
        }
        if (isOut && nmem >= 1 && nmem <= DSP_GEMV_I8_MAX_SEGMENTS && npar >= (size_t) (12 + nmem)) {
          const size_t seg = gateUp ? 0 : idx;
          if ((gateUp && idx == 0) || (!gateUp && idx < (size_t) nmem)) {
            return safe_mul_i64(round_up_64(ip[12 + seg]), 2);
          }
        }
      }
      return -1;
    case DSP_OP_LAYER_NORM:
      if (npar >= 2) {
        if ((!isOut && idx == 0) || (isOut && idx == 0)) {
          return safe_mul3_i64(ip[0], ip[1], 2);
        }
        if (!isOut && (idx == 1 || idx == 2)) {
          return safe_mul_i64(ip[1], 4);
        }
      }
      return -1;
    case DSP_OP_LAYER_NORM_PACKED:
      if (npar >= 2) {
        if ((!isOut && idx == 0) || (isOut && idx == 0)) {
          return safe_mul3_i64(ip[0], round_up_64(ip[1]), 2);
        }
        if (!isOut && (idx == 1 || idx == 2)) {
          return safe_mul_i64(round_up_64(ip[1]), 4);
        }
      }
      return -1;
    case DSP_OP_ADD_FUSE_LAYERNORM:
      if (npar >= 2) {
        if ((!isOut && idx < 2) || (isOut && idx < 2)) {
          return safe_mul3_i64(ip[0], round_up_64(ip[1]), 2);
        }
        if (!isOut && (idx == 2 || idx == 3)) {
          return safe_mul_i64(round_up_64(ip[1]), 4);
        }
      }
      return -1;
    case DSP_OP_GATED_RMS_NORM:
      if (npar * sizeof(int32_t) == sizeof(DSPGatedRMSNormParam)) {
        const DSPGatedRMSNormParam *p = (const DSPGatedRMSNormParam *) ip;
        if ((!isOut && idx < 2) || (isOut && idx == 0)) {
          const int64_t a = safe_mul4_i64(p->batch, p->heads, round_up_64(p->inside), 2);
          const int64_t b = safe_mul3_i64(p->batch, round_up_64(safe_mul_i64(p->heads, p->inside)), 2);
          return (a > 0 && b > 0) ? (a > b ? a : b) : -1;
        }
        if (!isOut && (idx == 2 || idx == 3)) {
          return safe_mul_i64(round_up_64(p->inside), 4);
        }
      }
      return -1;
    case DSP_OP_BINARY_ELEMENTWISE:
      if (npar >= 6) {
        if (isOut && idx == 0 && (ip[4] == 1 || ip[4] == 2 || ip[4] == 4)) {
          return safe_mul_i64(ip[0], ip[4]);
        }
        if (!isOut && idx < 2 && (ip[5] == 1 || ip[5] == 2 || ip[5] == 4)) {
          return safe_mul_i64(ip[idx == 0 ? 1 : 2], ip[5]);
        }
      }
      return -1;
    case DSP_OP_UNARY:
      if (npar >= 3 && idx == 0 && (ip[2] == 1 || ip[2] == 2 || ip[2] == 4)) {
        return safe_mul_i64(ip[0], ip[2]);
      }
      return -1;
    case DSP_OP_CAST:
      if (npar >= 2 && idx == 0) {
        const int32_t ct = ip[1];
        if (ct >= 0 && ct <= 3) {
          const int32_t eb = isOut ? ((ct == 0 || ct == 2) ? 2 : 4) : ((ct == 0 || ct == 3) ? 2 : 4);
          return safe_mul_i64(ip[0], eb);
        }
      }
      return -1;
    case DSP_OP_TENSOR_CONVERT:
      if (npar >= 5 && idx == 0 && (ip[3] == 1 || ip[3] == 2 || ip[3] == 4)) {
        const int32_t batch = ip[0];
        const int32_t area  = ip[1];
        const int32_t c     = ip[2];
        const int32_t bytes = ip[3];
        const int32_t ct    = ip[4];
        if (ct == 0) {
          return isOut ? safe_mul4_i64(batch, area, c, bytes) : safe_mul4_i64(batch, area, round_up_64(c), bytes);
        }
        if (ct == 1) {
          return isOut ? safe_mul4_i64(batch, area, round_up_64(c), bytes) : safe_mul4_i64(batch, area, c, bytes);
        }
        if (ct == 2) {
          return safe_mul4_i64(batch, area, c, bytes);
        }
        if (ct == 3) {
          return isOut ? safe_mul3_i64(batch, round_up_64(safe_mul_i64(c, area)), bytes) :
                         safe_mul4_i64(batch, area, round_up_64(c), bytes);
        }
      }
      return -1;
    case DSP_OP_SOFTMAX:
      if (npar >= 4 && idx == 0 && (ip[3] == 2 || ip[3] == 4)) {
        const int32_t padTo = npar > 4 ? ip[4] : 0;
        const int32_t ch    = padTo > ip[1] ? padTo : ip[1];
        return safe_mul4_i64(ip[0], ch, ip[2], ip[3]);
      }
      return -1;
    case DSP_OP_ROPE:
    case DSP_OP_ROPE_ILV_POSTNORM:
    case DSP_OP_ROPE_FUSE_LAYERNORM:
      if (npar >= 4) {
        const int32_t bseq = ip[0];
        const int32_t nh   = ip[1];
        const int32_t kvh  = ip[2];
        const int32_t hd   = ip[3];
        if (idx == 0) {
          return safe_mul3_i64(bseq, round_up_64(safe_mul_i64(nh, hd)), 2);
        }
        if (idx == 1) {
          return safe_mul3_i64(bseq, round_up_64(safe_mul_i64(kvh, hd)), 2);
        }
        if (!isOut && (idx == 2 || idx == 3)) {
          const int32_t rd = (ck->type() != DSP_OP_ROPE_ILV_POSTNORM && npar > 4 && ip[4] > hd) ? ip[4] : hd;
          return safe_mul3_i64(bseq, rd, 2);
        }
        if (!isOut && (idx == 4 || idx == 5)) {
          return safe_mul_i64(round_up_64(hd), 4);
        }
      }
      return -1;
    case DSP_OP_ZERO:
      if (isOut && idx == 0 && ip[0] > 0) {
        return (int64_t) ip[0];
      }
      return -1;
    case DSP_OP_RELU:
    case DSP_OP_RELU6:
      if (npar >= 2 && idx == 0 && (ip[1] == 2 || ip[1] == 4)) {
        return safe_mul_i64(ip[0], ip[1]);
      }
      return -1;
    case DSP_OP_SCALE:
      if (npar >= 2 && idx == 0) {
        return safe_mul3_i64(ip[0], ip[1], 128);
      }
      return -1;
    case DSP_OP_TOPKV2_SMALL_FP16:
      if (npar >= 3 && ip[0] > 0 && ip[1] > 0 && ip[2] > 0 && ip[2] <= ip[0]) {
        if (!isOut) {
          if (idx == 0) {
            return safe_mul3_i64(ip[1], ip[0], 2);
          }
          if (idx == 1) {
            return safe_mul_i64(ip[0], 2);
          }
        } else if (idx < 2) {
          const bool hasBias = (ck->inputs() && ck->inputs()->size() == 2 && ck->inputs()->Get(1)->fd() >= 0);
          return idx == 0 ? safe_mul3_i64(ip[1], hasBias ? ip[0] : ip[2], 2) : safe_mul3_i64(ip[1], ip[2], 4);
        }
      }
      return -1;
    case DSP_OP_TOPKV2_FP16:
      if (npar >= 3 && ip[0] > 0 && ip[1] > 0 && ip[2] > 0 && ip[2] <= ip[0]) {
        if (!isOut && idx == 0) {
          return safe_mul3_i64(ip[1], ip[0], 2);
        }
        if (isOut && idx < 2) {
          return safe_mul3_i64(ip[1], ip[2], idx == 0 ? 2 : 4);
        }
      }
      return -1;
    case DSP_OP_TOPKV2_K1_FP16:
      if (npar >= 2 && ip[0] > 0 && ip[1] > 0) {
        if (!isOut && idx == 0) {
          return safe_mul3_i64(ip[1], ip[0], 2);
        }
        if (isOut && idx < 2) {
          return safe_mul_i64(ip[1], idx == 0 ? 2 : 4);
        }
      }
      return -1;
    case DSP_OP_INDEXED_LINEAR_FP16:
      if (npar == 15) {
        const int32_t rows        = ip[0];
        const int32_t inC         = ip[1];
        const int32_t outC        = ip[2];
        const int32_t experts     = ip[3];
        const int32_t topk        = ip[4];
        const int32_t inputMode   = ip[5];
        const int32_t fuseSilu    = ip[9];
        const int32_t routeWeight = ip[11];
        if (rows <= 0 || inC <= 0 || outC <= 0 || experts <= 0 || topk <= 0) {
          return -1;
        }
        if (!isOut) {
          if (idx == 0) {
            const int32_t toks = (inputMode == 0 && (rows % topk) == 0) ? (rows / topk) : rows;
            return safe_mul3_i64(toks, round_up_64(inC), 2);
          }
          if (idx == 1) {
            return safe_mul_i64(rows, 4);
          }
          if (idx == 4) {
            const int32_t toks = (rows % topk == 0) ? (rows / topk) : rows;
            return safe_mul3_i64(toks, experts, 2);
          }
        } else if (idx == 0) {
          if (routeWeight != 0) {
            if ((rows % topk) != 0) {
              return -1;
            }
            return safe_mul3_i64(rows / topk, round_up_64(outC), 2);
          }
          const int32_t resC = fuseSilu ? (outC >> 1) : outC;
          return safe_mul3_i64(rows, round_up_64(resC), 2);
        }
      }
      return -1;
    case DSP_OP_LINEAR_ATTN:
      if (npar * sizeof(int32_t) == sizeof(DSPLinearAttnParam)) {
        const DSPLinearAttnParam *p = (const DSPLinearAttnParam *) ip;
        if (p->seqLen <= 0 || p->convDim <= 0 || p->kernelSize <= 0) {
          return -1;
        }
        if (!isOut) {
          if (idx == 0) {
            return safe_mul3_i64(p->seqLen, round_up_64(p->convDim), 2);
          }
          if (idx == 1 || idx == 2) {
            return safe_mul3_i64(round_up_64(p->numVHeads), p->seqLen, 2);
          }
          if (idx == 3) {
            return safe_mul3_i64(p->convDim, p->kernelSize, 2);
          }
          if (idx == 4) {
            return safe_mul_i64(p->numVHeads, 8);
          }
        } else if (idx == 0) {
          return safe_mul3_i64(p->seqLen, round_up_64(safe_mul_i64(p->numVHeads, p->headVDim)), 2);
        }
      }
      return -1;
    case DSP_OP_FLASH_ATTN:
      if (npar >= 8) {
        const int32_t qoLen   = ip[0];
        const int32_t seqAdd  = ip[2];
        const int32_t nHeads  = ip[3];
        const int32_t nKv     = ip[4];
        const int32_t headDim = ip[5];
        const int32_t maskStr = ip[7];
        if (!isOut) {
          if (idx == 0) {
            return safe_mul3_i64(qoLen, round_up_64(safe_mul_i64(nHeads, headDim)), 2);
          }
          if (idx == 1 || idx == 2) {
            return safe_mul3_i64(seqAdd, round_up_64(safe_mul_i64(nKv, headDim)), 2);
          }
          if (idx == 3 && maskStr > 0) {
            return safe_mul3_i64(qoLen, maskStr, 4);
          }
        } else if (idx == 0) {
          return safe_mul3_i64(qoLen, round_up_64(safe_mul_i64(nHeads, headDim)), 2);
        }
      }
      return -1;
    case DSP_OP_RASTER_BLIT:
      if (npar >= 3) {
        const int32_t regionCount = ip[0];
        const int32_t bytes       = ip[1];
        if (regionCount <= 0 || bytes <= 0 || npar < (size_t) (3 + regionCount * 12)) {
          return -1;
        }
        int64_t maxEnd = 0;
        for (int32_t r = 0; r < regionCount; ++r) {
          const int32_t *rp = ip + 3 + r * 12;
          if (!isOut && rp[0] != (int32_t) idx) {
            continue;
          }
          if (isOut && idx != 0) {
            return -1;
          }
          const int64_t base = isOut ? rp[2] : rp[1];
          const int64_t s0   = rp[3];
          const int64_t s1   = rp[4];
          const int64_t s2   = rp[5];
          const int64_t st0  = isOut ? rp[9] : rp[6];
          const int64_t st1  = isOut ? rp[10] : rp[7];
          const int64_t st2  = isOut ? rp[11] : rp[8];
          if (base < 0 || s0 <= 0 || s1 <= 0 || s2 <= 0 || st0 < 0 || st1 < 0 || st2 < 0) {
            return -1;
          }
          const int64_t d0 = (s0 > 1 && st0 > 0) ? safe_mul_i64(s0 - 1, st0) : 0;
          const int64_t d1 = (s1 > 1 && st1 > 0) ? safe_mul_i64(s1 - 1, st1) : 0;
          const int64_t d2 = (s2 > 1 && st2 > 0) ? safe_mul_i64(s2 - 1, st2) : 0;
          if (d0 < 0 || d1 < 0 || d2 < 0 || base > INT64_MAX - 1 - d0 || base + d0 > INT64_MAX - 1 - d1 ||
              base + d0 + d1 > INT64_MAX - 1 - d2) {
            return -1;
          }
          const int64_t endB = safe_mul_i64(base + d0 + d1 + d2 + 1, bytes);
          if (endB < 0) {
            return -1;
          }
          if (endB > maxEnd) {
            maxEnd = endB;
          }
        }
        return maxEnd;
      }
      return -1;
    case DSP_OP_REDUCTION:
      if (npar >= 5 && idx == 0 && (ip[4] == 2 || ip[4] == 4)) {
        return isOut ? safe_mul3_i64(ip[0], ip[2], ip[4]) : safe_mul4_i64(ip[0], ip[1], ip[2], ip[4]);
      }
      return -1;
    case DSP_OP_MASKED_REDUCTION:
      if (npar >= 5 && (ip[4] == 2 || ip[4] == 4)) {
        if (isOut && idx == 0) {
          return safe_mul3_i64(ip[0], ip[2], ip[4]);
        }
        if (!isOut && idx == 0) {
          return safe_mul4_i64(ip[0], ip[1], ip[2], ip[4]);
        }
        if (!isOut && idx == 1) {
          return safe_mul4_i64(ip[0], ip[1], ip[2], 4);
        }
      }
      return -1;
    case DSP_OP_SELECT:
      if (npar >= 6) {
        if (isOut && idx == 0 && (ip[4] == 1 || ip[4] == 2 || ip[4] == 4)) {
          return safe_mul_i64(ip[0], ip[4]);
        }
        if (!isOut && idx == 0 && (ip[5] == 1 || ip[5] == 2 || ip[5] == 4)) {
          return safe_mul_i64(ip[1], ip[5]);
        }
        if (!isOut && (idx == 1 || idx == 2) && (ip[4] == 1 || ip[4] == 2 || ip[4] == 4)) {
          return safe_mul_i64(ip[idx == 1 ? 2 : 3], ip[4]);
        }
      }
      return -1;
    default:
      return -1;
  }
}

struct GroupCmdIndex {
  MmapManager                             *mmap_manager = nullptr;
  const int                               *commands     = nullptr;
  int                                      count        = 0;
  const DSPCOMMAND::SyncGroup             *syncGroup    = nullptr;
  std::vector<const DSPCOMMAND::Command *> cmds;
  std::vector<uint8_t>                     loaded;
  bool                                     liveBuilt    = false;
  int                                      firstNullCmd = 0;
  int16_t                                  fdToBucket[256];
  std::vector<int32_t>                     bucketFds;
  std::vector<GroupLiveEvent>              syncOuts;
  std::vector<int>                         bucketStart;
  std::vector<GroupBucketEvent>            bucketEvents;

  void init(MmapManager *mm, const int *c, int n, const DSPCOMMAND::SyncGroup *sg) {
    mmap_manager = mm;
    commands     = c;
    count        = n;
    syncGroup    = sg;
    cmds.assign(n, nullptr);
    loaded.assign(n, 0);
    liveBuilt    = false;
    firstNullCmd = n;
  }

  inline int find_bucket(int32_t fd) const {
    if (fd < 0) {
      return -1;
    }
    if (fd < 256) {
      return (int) fdToBucket[fd];
    }
    for (size_t j = 0; j < bucketFds.size(); ++j) {
      if (bucketFds[j] == fd) {
        return (int) j;
      }
    }
    return -1;
  }

  inline int get_or_add_bucket(int32_t fd) {
    if (fd < 0) {
      return -1;
    }
    int b = find_bucket(fd);
    if (b >= 0) {
      return b;
    }
    b = (int) bucketFds.size();
    bucketFds.push_back(fd);
    if (fd < 256) {
      fdToBucket[fd] = (int16_t) b;
    }
    return b;
  }

  const DSPCOMMAND::Command *get(int idx) {
    if (idx < 0 || idx >= count) {
      return nullptr;
    }
    if (!loaded[idx]) {
      loaded[idx]    = 1;
      void *cmd_base = mmap_manager_get_map_local(mmap_manager, commands[idx * kCommandEntrySize]);
      if (cmd_base != nullptr) {
        uint8_t *cmd_ptr = (uint8_t *) cmd_base + commands[idx * kCommandEntrySize + 1];
        if (command_is_dirty(commands, idx)) {
          qurt_mem_cache_clean((qurt_addr_t) cmd_ptr, command_size(commands, idx), QURT_MEM_CACHE_INVALIDATE,
                               QURT_MEM_DCACHE);
        }
        cmds[idx] = flatbuffers::GetRoot<DSPCOMMAND::Command>(cmd_ptr);
      }
    }
    return cmds[idx];
  }

  void ensure_live_index() {
    if (liveBuilt) {
      return;
    }
    liveBuilt    = true;
    firstNullCmd = count;
    memset(fdToBucket, -1, sizeof(fdToBucket));
    bucketFds.reserve(64);
    if (syncGroup != nullptr && syncGroup->outputs() != nullptr) {
      auto souts = syncGroup->outputs();
      syncOuts.reserve(souts->size());
      for (size_t s = 0; s < souts->size(); ++s) {
        auto          st  = souts->Get(s);
        const int32_t sfd = st->fd();
        if (sfd >= 0) {
          const int64_t soff = st->offset();
          const int64_t send = st->size() > 0 ? (soff + st->size()) : 0xffffffffll;
          syncOuts.push_back({ sfd, 1, soff, send });
        }
      }
    }
    // Pass 1: parse commands once and register writable output fds.
    for (int k = 0; k < count; ++k) {
      const DSPCOMMAND::Command *ck = get(k);
      if (ck == nullptr) {
        if (firstNullCmd == count) {
          firstNullCmd = k;
        }
        continue;
      }
      if (auto couts = ck->outputs()) {
        for (size_t m = 0; m < couts->size(); ++m) {
          get_or_add_bucket(couts->Get(m)->fd());
        }
      }
    }
    const size_t     nb = bucketFds.size();
    std::vector<int> counts(nb, 0);
    // Pass 2: count events per bucket.
    for (int k = 0; k < firstNullCmd; ++k) {
      const DSPCOMMAND::Command *ck = cmds[k];
      if (auto cins = ck->inputs()) {
        for (size_t m = 0; m < cins->size(); ++m) {
          const int b = find_bucket(cins->Get(m)->fd());
          if (b >= 0) {
            ++counts[(size_t) b];
          }
        }
      }
      if (auto couts = ck->outputs()) {
        for (size_t m = 0; m < couts->size(); ++m) {
          const int b = find_bucket(couts->Get(m)->fd());
          if (b >= 0) {
            ++counts[(size_t) b];
          }
        }
      }
    }
    bucketStart.resize(nb + 1u);
    int totalEv = 0;
    for (size_t b = 0; b < nb; ++b) {
      bucketStart[b] = totalEv;
      totalEv += counts[b];
      counts[b] = bucketStart[b];
    }
    bucketStart[nb] = totalEv;
    bucketEvents.resize((size_t) totalEv);
    // Pass 3: scatter events into per-fd buckets (preserving cmdIdx order, inputs before outputs).
    // cmdIdx encodes (k << 1) | isOut so every event fits in 12 bytes.
    for (int k = 0; k < firstNullCmd; ++k) {
      const DSPCOMMAND::Command *ck = cmds[k];
      if (auto cins = ck->inputs()) {
        for (size_t m = 0; m < cins->size(); ++m) {
          auto      ct = cins->Get(m);
          const int b  = find_bucket(ct->fd());
          if (b < 0) {
            continue;
          }
          const int64_t ioff   = ct->offset();
          int64_t       rbytes = cmd_conservative_io_bytes(ck, false, m);
          if (rbytes < 0 && ct->size() > 0) {
            rbytes = ct->size();
          }
          const int64_t iend = (rbytes < 0 || rbytes >= 0xffffffffll) ? 0xffffffffll : (ioff + rbytes);
          bucketEvents[(size_t) counts[(size_t) b]++] = {
            k << 1, ioff > 0 ? (uint32_t) (ioff < 0xffffffffll ? ioff : 0xffffffffll) : 0u,
            iend > 0 ? (uint32_t) (iend < 0xffffffffll ? iend : 0xffffffffll) : 0u
          };
        }
      }
      if (auto couts = ck->outputs()) {
        for (size_t m = 0; m < couts->size(); ++m) {
          auto      ct = couts->Get(m);
          const int b  = find_bucket(ct->fd());
          if (b < 0) {
            continue;
          }
          const int64_t ooff   = ct->offset();
          const int64_t wbytes = cmd_guaranteed_write_bytes(ck, m);
          const int64_t oend =
            (ooff >= 0 && wbytes > 0) ? (wbytes >= 0xffffffffll ? 0xffffffffll : (ooff + wbytes)) : ooff;
          bucketEvents[(size_t) counts[(size_t) b]++] = {
            (k << 1) | 1, ooff > 0 ? (uint32_t) (ooff < 0xffffffffll ? ooff : 0xffffffffll) : 0u,
            oend > 0 ? (uint32_t) (oend < 0xffffffffll ? oend : 0xffffffffll) : 0u
          };
        }
      }
    }
  }
};

static bool is_tensor_dead_after(GroupCmdIndex &gidx, int afterIdx, int fd, int off, int64_t bytes) {
  if (fd < 0 || bytes <= 0 || off < 0) {
    return false;
  }
  gidx.ensure_live_index();
  const int64_t qOff = (int64_t) off;
  const int64_t qEnd = qOff + bytes;
  for (size_t s = 0; s < gidx.syncOuts.size(); ++s) {
    const GroupLiveEvent &se = gidx.syncOuts[s];
    if (se.fd == fd && se.off < qEnd && qOff < se.end) {
      return false;
    }
  }
  const int b = gidx.find_bucket(fd);
  if (b < 0 || qEnd >= 0xffffffffll) {
    return false;
  }
  const uint32_t          uOff = (uint32_t) qOff;
  const uint32_t          uEnd = (uint32_t) qEnd;
  const int               lo0  = gidx.bucketStart[(size_t) b];
  const int               hi0  = gidx.bucketStart[(size_t) b + 1u];
  const GroupBucketEvent *ev   = gidx.bucketEvents.data();
  const int32_t           key  = (afterIdx + 1) << 1;
  int                     lo   = lo0;
  int                     hi   = hi0;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (ev[mid].cmdIdx < key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  for (int e = lo; e < hi0; ++e) {
    if ((ev[e].cmdIdx & 1) == 0) {
      if (ev[e].off < uEnd && uOff < ev[e].end) {
        return false;
      }
    } else {
      if (ev[e].end > ev[e].off && ev[e].off <= uOff && ev[e].end >= uEnd) {
        return true;  // A later command unconditionally overwrites the entire [uOff, uEnd) range before any reader.
      }
    }
  }
  // Cannot prove cross-command-group absence of readers once the current group ends.
  return false;
}

static bool are_tensors_dead_after(GroupCmdIndex &gidx, int afterIdx, const DSPCOMMAND::Tensor *const *ts, int nt,
                                   int64_t bytes) {
  if (nt <= 0) {
    return true;
  }
  if (nt == 1) {
    return is_tensor_dead_after(gidx, afterIdx, ts[0]->fd(), ts[0]->offset(), bytes);
  }
  // Fast batch check when all tensors share one fd (the common dynamic-arena case).
  const int fd0    = ts[0]->fd();
  bool      sameFd = (nt <= 12 && fd0 >= 0 && bytes > 0);
  for (int i = 1; i < nt && sameFd; ++i) {
    if (ts[i]->fd() != fd0) {
      sameFd = false;
    }
  }
  if (!sameFd) {
    for (int i = 0; i < nt; ++i) {
      if (!is_tensor_dead_after(gidx, afterIdx, ts[i]->fd(), ts[i]->offset(), bytes)) {
        return false;
      }
    }
    return true;
  }
  gidx.ensure_live_index();
  uint32_t uOff[12], uEnd[12];
  for (int i = 0; i < nt; ++i) {
    const int64_t qOff = ts[i]->offset();
    const int64_t qEnd = qOff + bytes;
    if (qOff < 0 || qEnd >= 0xffffffffll) {
      return false;
    }
    for (size_t s = 0; s < gidx.syncOuts.size(); ++s) {
      const GroupLiveEvent &se = gidx.syncOuts[s];
      if (se.fd == fd0 && se.off < qEnd && qOff < se.end) {
        return false;
      }
    }
    uOff[i] = (uint32_t) qOff;
    uEnd[i] = (uint32_t) qEnd;
  }
  const int b = gidx.find_bucket(fd0);
  if (b < 0) {
    return false;
  }
  const int               lo0 = gidx.bucketStart[(size_t) b];
  const int               hi0 = gidx.bucketStart[(size_t) b + 1u];
  const GroupBucketEvent *ev  = gidx.bucketEvents.data();
  const int32_t           key = (afterIdx + 1) << 1;
  int                     lo  = lo0;
  int                     hi  = hi0;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (ev[mid].cmdIdx < key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  uint32_t activeMask = (1u << nt) - 1u;
  for (int e = lo; e < hi0 && activeMask != 0u; ++e) {
    const uint32_t eOff  = ev[e].off;
    const uint32_t eEnd  = ev[e].end;
    const int      isOut = ev[e].cmdIdx & 1;
    uint32_t       m     = activeMask;
    while (m != 0u) {
      const int idx = __builtin_ctz(m);
      m &= (m - 1u);
      if (!isOut) {
        if (eOff < uEnd[idx] && uOff[idx] < eEnd) {
          return false;
        }
      } else {
        if (eEnd > eOff && eOff <= uOff[idx] && eEnd >= uEnd[idx]) {
          activeMask &= ~(1u << idx);
        }
      }
    }
  }
  // Only dead when every queried tensor was overwritten before the end of this group.
  return activeMask == 0u;
}

static inline bool cmd_range_overlaps(int fd0, int64_t off0, int64_t sz0, int fd1, int64_t off1, int64_t sz1) {
  if (fd0 < 0 || fd1 < 0 || fd0 != fd1) {
    return false;
  }
  return !(off0 + sz0 <= off1 || off1 + sz1 <= off0);
}

static bool rope_cmd_independent_of(const DSPCOMMAND::Command *rope, int actFd, int64_t actOff, int64_t actBytes,
                                    int vFd, int64_t vOff, int64_t vBytes) {
  if (rope == nullptr) {
    return false;
  }
  const int t = rope->type();
  if (t != DSP_OP_ROPE && t != DSP_OP_ROPE_ILV_POSTNORM && t != DSP_OP_ROPE_FUSE_LAYERNORM) {
    return false;
  }
  auto ins    = rope->inputs();
  auto outs   = rope->outputs();
  auto params = rope->params();
  if (ins == nullptr || outs == nullptr || params == nullptr || outs->size() != 2 || ins->size() < 4 ||
      params->size() < 4) {
    return false;
  }
  const int32_t *ip   = params->data();
  const int64_t  bseq = ip[0];
  const int64_t  nh   = ip[1];
  const int64_t  kvh  = ip[2];
  const int64_t  hd   = ip[3];
  if (bseq <= 0 || nh <= 0 || kvh <= 0 || hd <= 0) {
    return false;
  }
  const int64_t qBytes  = ((nh * hd + 63) / 64) * 64 * bseq * 2;
  const int64_t kBytes  = ((kvh * hd + 63) / 64) * 64 * bseq * 2;
  const int64_t csBytes = bseq * hd * 2;
  const int64_t gBytes  = hd * 4;
  // RoPE outputs must not overwrite act or V.
  for (int oi = 0; oi < 2; ++oi) {
    auto          ot  = outs->Get(oi);
    const int64_t osz = (oi == 0) ? qBytes : kBytes;
    if (cmd_range_overlaps(ot->fd(), ot->offset(), osz, actFd, actOff, actBytes) ||
        cmd_range_overlaps(ot->fd(), ot->offset(), osz, vFd, vOff, vBytes)) {
      return false;
    }
  }
  // RoPE inputs must not depend on V.
  for (size_t ii = 0; ii < ins->size(); ++ii) {
    auto          it  = ins->Get(ii);
    const int64_t isz = (ii == 0) ? qBytes : (ii == 1) ? kBytes : (ii < 4) ? csBytes : gBytes;
    if (cmd_range_overlaps(it->fd(), it->offset(), isz, vFd, vOff, vBytes)) {
      return false;
    }
  }
  return true;
}

static bool extract_gemv_i8_info(const DSPCOMMAND::Command *cmd, int &actFd, int &actOff, int &outFd, int &outOff,
                                 int &K, int &N, int &nblk, int &asym) {
  if (cmd == nullptr || cmd->type() != DSP_OP_MATMUL_Q4A16_GEMV_I8) {
    return false;
  }
  auto ins    = cmd->inputs();
  auto outs   = cmd->outputs();
  auto params = cmd->params();
  if (ins == nullptr || outs == nullptr || params == nullptr || ins->size() != 3 || outs->size() != 1 ||
      params->size() < 3) {
    return false;
  }
  const int32_t *ip = params->data();
  K                 = ip[1];
  N                 = ip[2];
  nblk              = params->size() > 8 ? ip[8] : 1;
  asym              = params->size() > 9 ? (ip[9] ? 1 : 0) : 0;
  if (K <= 0 || (K % 64) != 0 || N <= 0 || (N % 32) != 0 || nblk <= 0 || ((K / 32) % nblk) != 0) {
    return false;
  }
  actFd  = ins->Get(0)->fd();
  actOff = ins->Get(0)->offset();
  outFd  = outs->Get(0)->fd();
  outOff = outs->Get(0)->offset();
  if (actFd < 0 || outFd < 0 || ins->Get(1)->fd() < 0) {
    return false;
  }
  // Output must not alias activation.
  if (cmd_range_overlaps(actFd, actOff, (int64_t) K * 2, outFd, outOff, (int64_t) N * 2)) {
    return false;
  }
  return true;
}

static int execute_coalesced_gemv_i8(MmapManager *mmap_manager, const DSPCOMMAND::Command *const *cmds, int nmem, int K,
                                     int nblk, int asym, int *profile) {
  uint8_t       *outs[DSP_GEMV_I8_MAX_SEGMENTS];
  const uint8_t *weights[DSP_GEMV_I8_MAX_SEGMENTS];
  const uint8_t *biases[DSP_GEMV_I8_MAX_SEGMENTS];
  int32_t        ns[DSP_GEMV_I8_MAX_SEGMENTS];
  auto           tAct    = cmds[0]->inputs()->Get(0);
  void          *actBase = mmap_manager_get_map_local(mmap_manager, tAct->fd());
  if (actBase == nullptr) {
    return 73;
  }
  uint8_t *actPtr = (uint8_t *) actBase + tAct->offset();
  for (int p = 0; p < nmem; ++p) {
    auto  ins   = cmds[p]->inputs();
    auto  out   = cmds[p]->outputs()->Get(0);
    void *wBase = mmap_manager_get_map_local(mmap_manager, ins->Get(1)->fd());
    void *oBase = mmap_manager_get_map_local(mmap_manager, out->fd());
    if (wBase == nullptr || oBase == nullptr) {
      return 73;
    }
    weights[p] = (const uint8_t *) wBase + ins->Get(1)->offset();
    outs[p]    = (uint8_t *) oBase + out->offset();
    if (ins->Get(2)->fd() >= 0) {
      void *bBase = mmap_manager_get_map_local(mmap_manager, ins->Get(2)->fd());
      if (bBase == nullptr) {
        return 73;
      }
      biases[p] = (const uint8_t *) bBase + ins->Get(2)->offset();
    } else {
      biases[p] = nullptr;
    }
    ns[p] = cmds[p]->params()->data()[2];
  }
  unsigned long long start_time         = profile ? HAP_perf_get_time_us() : 0;
  const unsigned int vtcmOverflowBefore = htp_vtcm_overflow_count();
  ++g_command_seq;
  int ret = hmx_matmulq4block_gemv_i8_fused(outs, weights, biases, ns, nmem, 0, actPtr, K, nblk, asym);
  if (ret == 0 && htp_vtcm_overflow_count() != vtcmOverflowBefore) {
    return kVtcmOverflowStatusBase + DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED;
  }
  if (profile) {
    profile[DSP_OP_MATMUL_Q4A16_GEMV_I8_FUSED] += (int) (HAP_perf_get_time_us() - start_time);
  }
  return ret;
}

static bool can_fuse_moe_indexed_linear_pair(GroupCmdIndex &gidx, int i, const DSPCOMMAND::Command *c0,
                                             const DSPCOMMAND::Command *c1) {
  if (c0 == nullptr || c1 == nullptr || c0->type() != DSP_OP_INDEXED_LINEAR_FP16 ||
      c1->type() != DSP_OP_INDEXED_LINEAR_FP16) {
    return false;
  }
  auto ins0  = c0->inputs();
  auto outs0 = c0->outputs();
  auto par0  = c0->params();
  auto ins1  = c1->inputs();
  auto outs1 = c1->outputs();
  auto par1  = c1->params();
  if (!ins0 || !outs0 || !par0 || !ins1 || !outs1 || !par1 || par0->size() != 15 || par1->size() != 15 ||
      ins0->size() != 4 || outs0->size() != 1 || ins1->size() != 5 || outs1->size() != 1) {
    return false;
  }
  const int32_t *p0 = par0->data();
  const int32_t *p1 = par1->data();
  // c0: gate_up (mode=0, fuseSilu!=0, routeWeight==0); c1: down_proj (mode=1, fuseSilu==0, routeWeight!=0, !srcPacked)
  if (p0[5] != 0 || p0[9] == 0 || p0[11] != 0 || p1[5] != 1 || p1[9] != 0 || p1[11] == 0 || p1[14] != 0) {
    return false;
  }
  const int rows    = p0[0];
  const int inC     = p0[1];
  const int outC0   = p0[2];
  const int experts = p0[3];
  const int topk    = p0[4];
  const int midC    = p1[1];
  const int outC    = p1[2];
  if (p1[0] != rows || p1[3] != experts || p1[4] != topk || topk <= 0 || (rows % topk) != 0) {
    return false;
  }
  const int tokens = rows / topk;
  if (tokens <= 1 || outC0 != 2 * midC || (inC % 64) != 0 || (midC % 64) != 0 || (outC % 64) != 0 ||
      (outC0 % 128) != 0 || p0[6] <= 1 || p1[6] <= 1) {
    return false;
  }
  // Intermediate mid buffer: c0.out[0] == c1.in[0], same ids buffer c0.in[1] == c1.in[1].
  auto midOut = outs0->Get(0);
  auto midIn  = ins1->Get(0);
  auto ids0   = ins0->Get(1);
  auto ids1   = ins1->Get(1);
  if (midOut->fd() < 0 || midOut->fd() != midIn->fd() || midOut->offset() != midIn->offset() || ids0->fd() < 0 ||
      ids0->fd() != ids1->fd() || ids0->offset() != ids1->offset()) {
    return false;
  }
  const int     midFd    = midOut->fd();
  const int     midOff   = midOut->offset();
  const int64_t midBytes = (int64_t) rows * (int64_t) midC * 2;
  // Output of c1 must not alias c0 input x, ids, or probs.
  auto          dstOut   = outs1->Get(0);
  const int64_t dstBytes = (int64_t) ((outC + 63) / 64 * 64) * (int64_t) tokens * 2;
  const int64_t xBytes   = (int64_t) ((inC + 63) / 64 * 64) * (int64_t) tokens * 2;
  if (cmd_range_overlaps(dstOut->fd(), dstOut->offset(), dstBytes, ins0->Get(0)->fd(), ins0->Get(0)->offset(),
                         xBytes) ||
      cmd_range_overlaps(dstOut->fd(), dstOut->offset(), dstBytes, ids0->fd(), ids0->offset(), (int64_t) rows * 4) ||
      cmd_range_overlaps(dstOut->fd(), dstOut->offset(), dstBytes, ins1->Get(4)->fd(), ins1->Get(4)->offset(),
                         (int64_t) tokens * experts * 2)) {
    return false;
  }
  // Ensure mid is dead after c1: not exported in syncGroup->outputs() and never read before reuse.
  return is_tensor_dead_after(gidx, i + 1, midFd, midOff, midBytes);
}

static int execute_fused_moe_pair(MmapManager *mmap_manager, const DSPCOMMAND::Command *c0,
                                  const DSPCOMMAND::Command *c1, int *profile) {
  auto mapTensor = [&](const DSPCOMMAND::Tensor *t, bool optional, uint8_t *&ptr) -> bool {
    if (t->fd() < 0) {
      ptr = nullptr;
      return optional;
    }
    void *base = mmap_manager_get_map_local(mmap_manager, t->fd());
    if (base == nullptr) {
      return false;
    }
    ptr = (uint8_t *) base + t->offset();
    return true;
  };
  uint8_t *x, *ids, *w0, *b0, *w1, *b1, *probs, *out;
  if (!mapTensor(c0->inputs()->Get(0), false, x) || !mapTensor(c0->inputs()->Get(1), false, ids) ||
      !mapTensor(c0->inputs()->Get(2), false, w0) || !mapTensor(c0->inputs()->Get(3), true, b0) ||
      !mapTensor(c1->inputs()->Get(2), false, w1) || !mapTensor(c1->inputs()->Get(3), true, b1) ||
      !mapTensor(c1->inputs()->Get(4), false, probs) || !mapTensor(c1->outputs()->Get(0), false, out)) {
    return 73;
  }
  const int32_t *p0 = c0->params()->data();
  const int32_t *p1 = c1->params()->data();
  const float   *f1 = (const float *) p1;

  unsigned long long start_time         = profile ? HAP_perf_get_time_us() : 0;
  const unsigned int vtcmOverflowBefore = htp_vtcm_overflow_count();
  ++g_command_seq;
  hmx_matmulq4fp16_invalidate_act_stage();
  int ret =
    htp_ops_indexed_linear_moe_fused_fp16(out, x, ids, w0, b0, w1, b1, probs, p0[0], p0[1], p1[1], p1[2], p0[3], p0[4],
                                          p0[6], p0[8], p0[10], p1[6], p1[8], p1[10], f1[12], f1[13], p0[14]);
  if (ret == -99) {
    return -99;  // Corner case fallback before touching out.
  }
  if (ret == 0 && htp_vtcm_overflow_count() != vtcmOverflowBefore) {
    return kVtcmOverflowStatusBase + DSP_OP_INDEXED_LINEAR_FP16;
  }
  if (profile) {
    profile[DSP_OP_INDEXED_LINEAR_FP16] += (int) (HAP_perf_get_time_us() - start_time);
#if HTP_MM_PHASE_PROFILE
    extern unsigned long long g_mm_phase_us[32];
    for (int _p = 0; _p < 32; ++_p) {
      profile[200 + _p] = (int) g_mm_phase_us[_p];
    }
    extern unsigned long long g_il_phase_us[10];
    for (int _p = 0; _p < 10; ++_p) {
      profile[104 + _p] = (int) g_il_phase_us[_p];
    }
#endif
  }
  return ret;
}

static inline bool same_tensor_loc(const DSPCOMMAND::Tensor *a, const DSPCOMMAND::Tensor *b) {
  return a != nullptr && b != nullptr && a->fd() >= 0 && a->fd() == b->fd() && a->offset() == b->offset();
}

static inline bool cmd_io_overlaps(const DSPCOMMAND::Command *cmd, bool isOut, size_t idx, int fd, int off,
                                   int64_t bytes) {
  if (cmd == nullptr || fd < 0 || bytes <= 0) {
    return false;
  }
  auto vec = isOut ? cmd->outputs() : cmd->inputs();
  if (vec == nullptr || idx >= vec->size()) {
    return false;
  }
  auto t = vec->Get(idx);
  if (t == nullptr || t->fd() < 0) {
    return false;
  }
  int64_t tsz = cmd_conservative_io_bytes(cmd, isOut, idx);
  if (tsz < 0) {
    tsz = t->size() > 0 ? t->size() : 0xffffffffll;
  }
  if (tsz <= 0) {
    return false;
  }
  return cmd_range_overlaps(fd, off, bytes, t->fd(), t->offset(), tsz);
}

// Fuses [optional FP16->FP16 CAST] + LAYER_NORM_PACKED(RMSNorm, ch=64) + [optional independent RASTER_BLIT]
// + UNARY(SIGMOID, FP16) + BINARY(MUL, FP16, no broadcast) into one register-resident HVX pass.
static int try_execute_fused_ln_sigmoid_mul(GroupCmdIndex &gidx, int i, int *profile, int &consumed) {
  MmapManager               *mmap_manager = gidx.mmap_manager;
  const int                  count        = gidx.count;
  const DSPCOMMAND::Command *c0           = gidx.get(i);
  if (c0 == nullptr) {
    return -99;
  }
  const DSPCOMMAND::Command *c_cast = nullptr;
  int                        idx_ln = i;
  if (c0->type() == DSP_OP_CAST) {
    auto ins = c0->inputs();
    auto out = c0->outputs();
    auto par = c0->params();
    if (!ins || !out || !par || ins->size() != 1 || out->size() != 1 || par->size() < 2 || par->data()[1] != 0) {
      return -99;
    }
    c_cast = c0;
    idx_ln = i + 1;
  }
  if (idx_ln + 2 >= count) {
    return -99;
  }
  const DSPCOMMAND::Command *c_ln = gidx.get(idx_ln);
  if (c_ln == nullptr || c_ln->type() != DSP_OP_LAYER_NORM_PACKED) {
    return -99;
  }
  auto lnIns  = c_ln->inputs();
  auto lnOuts = c_ln->outputs();
  auto lnPar  = c_ln->params();
  if (!lnIns || !lnOuts || !lnPar || lnIns->size() != 3 || lnOuts->size() != 1 || lnPar->size() < 4) {
    return -99;
  }
  const int32_t *lp       = lnPar->data();
  const int32_t  batch    = lp[0];
  const int32_t  channels = lp[1];
  float          epsilon  = 0.0f;
  __builtin_memcpy(&epsilon, &lp[2], sizeof(float));
  const int32_t rmsNorm = lp[3];
  if (batch <= 0 || channels != 64 || rmsNorm == 0 || lnIns->Get(1)->fd() < 0 || lnIns->Get(2)->fd() >= 0) {
    return -99;
  }
  const int64_t totalElems = (int64_t) batch * (int64_t) channels;
  const int64_t bytes      = totalElems * 2;
  if (c_cast != nullptr) {
    if ((int64_t) c_cast->params()->data()[0] != totalElems ||
        !same_tensor_loc(c_cast->outputs()->Get(0), lnIns->Get(0))) {
      return -99;
    }
  }
  auto xT     = c_cast != nullptr ? c_cast->inputs()->Get(0) : lnIns->Get(0);
  auto gammaT = lnIns->Get(1);
  auto lnOutT = lnOuts->Get(0);
  if (xT->fd() < 0 || lnOutT->fd() < 0) {
    return -99;
  }
  if (c_cast != nullptr && cmd_range_overlaps(c_cast->outputs()->Get(0)->fd(), c_cast->outputs()->Get(0)->offset(),
                                              bytes, xT->fd(), xT->offset(), bytes)) {
    return -99;
  }

  int                        idx_sig = idx_ln + 1;
  const DSPCOMMAND::Command *c_blit  = nullptr;
  const DSPCOMMAND::Command *c_next  = gidx.get(idx_sig);
  if (c_next == nullptr) {
    return -99;
  }
  if (c_next->type() == DSP_OP_RASTER_BLIT || c_next->type() == DSP_OP_LOOP_BLIT) {
    if (idx_sig + 2 >= count) {
      return -99;
    }
    // Verify the blit is independent of x, gamma, cast_out, and ln_out so running it before the fused op is safe.
    if (auto bins = c_next->inputs()) {
      for (size_t m = 0; m < bins->size(); ++m) {
        if (cmd_io_overlaps(c_next, false, m, lnOutT->fd(), lnOutT->offset(), bytes) ||
            (c_cast != nullptr && cmd_io_overlaps(c_next, false, m, c_cast->outputs()->Get(0)->fd(),
                                                  c_cast->outputs()->Get(0)->offset(), bytes))) {
          return -99;
        }
      }
    }
    if (auto bouts = c_next->outputs()) {
      for (size_t m = 0; m < bouts->size(); ++m) {
        if (cmd_io_overlaps(c_next, true, m, xT->fd(), xT->offset(), bytes) ||
            cmd_io_overlaps(c_next, true, m, gammaT->fd(), gammaT->offset(), (int64_t) channels * 4) ||
            cmd_io_overlaps(c_next, true, m, lnOutT->fd(), lnOutT->offset(), bytes) ||
            (c_cast != nullptr && cmd_io_overlaps(c_next, true, m, c_cast->outputs()->Get(0)->fd(),
                                                  c_cast->outputs()->Get(0)->offset(), bytes))) {
          return -99;
        }
      }
    }
    c_blit = c_next;
    ++idx_sig;
  }
  if (idx_sig + 1 >= count) {
    return -99;
  }
  const DSPCOMMAND::Command *c_sig = gidx.get(idx_sig);
  const DSPCOMMAND::Command *c_mul = gidx.get(idx_sig + 1);
  if (c_sig == nullptr || c_mul == nullptr || c_sig->type() != DSP_OP_UNARY ||
      c_mul->type() != DSP_OP_BINARY_ELEMENTWISE) {
    return -99;
  }
  auto sigIns  = c_sig->inputs();
  auto sigOuts = c_sig->outputs();
  auto sigPar  = c_sig->params();
  if (!sigIns || !sigOuts || !sigPar || sigIns->size() != 1 || sigOuts->size() != 1 || sigPar->size() < 3) {
    return -99;
  }
  const int32_t *sp = sigPar->data();
  if ((int64_t) sp[0] != totalElems || sp[1] != 4 || sp[2] != 2) {  // HTP_OPS_UNARY_SIGMOID=4, bytes=2
    return -99;
  }
  auto mulIns  = c_mul->inputs();
  auto mulOuts = c_mul->outputs();
  auto mulPar  = c_mul->params();
  if (!mulIns || !mulOuts || !mulPar || mulIns->size() != 2 || mulOuts->size() != 1 || mulPar->size() < 9) {
    return -99;
  }
  const int32_t *mp = mulPar->data();
  // outSize == in0Size == in1Size == totalElems, MUL(3), bytes=2, inputBytes=2, float->float, broadcastDims=0
  if ((int64_t) mp[0] != totalElems || (int64_t) mp[1] != totalElems || (int64_t) mp[2] != totalElems || mp[3] != 3 ||
      mp[4] != 2 || mp[5] != 2 || mp[6] != 1 || mp[7] != 1 || mp[8] != 0) {
    return -99;
  }
  auto zT      = sigIns->Get(0);
  auto sigOutT = sigOuts->Get(0);
  auto dstT    = mulOuts->Get(0);
  if (zT->fd() < 0 || sigOutT->fd() < 0 || dstT->fd() < 0) {
    return -99;
  }
  const bool mulMatches = (same_tensor_loc(mulIns->Get(0), lnOutT) && same_tensor_loc(mulIns->Get(1), sigOutT)) ||
                          (same_tensor_loc(mulIns->Get(0), sigOutT) && same_tensor_loc(mulIns->Get(1), lnOutT));
  if (!mulMatches) {
    return -99;
  }
  // Ensure z is independent of cast_out and ln_out, and sig_out does not alias z (in-place sigmoid would mutate z).
  if (cmd_range_overlaps(zT->fd(), zT->offset(), bytes, lnOutT->fd(), lnOutT->offset(), bytes) ||
      cmd_range_overlaps(zT->fd(), zT->offset(), bytes, sigOutT->fd(), sigOutT->offset(), bytes) ||
      (c_cast != nullptr && cmd_range_overlaps(zT->fd(), zT->offset(), bytes, c_cast->outputs()->Get(0)->fd(),
                                               c_cast->outputs()->Get(0)->offset(), bytes))) {
    return -99;
  }
  // Allow dst == x or dst == z (exact same offset, row-by-row safe), reject partial overlap or gamma overlap.
  if (cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, gammaT->fd(), gammaT->offset(), (int64_t) channels * 4) ||
      (!same_tensor_loc(dstT, xT) &&
       cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, xT->fd(), xT->offset(), bytes)) ||
      (!same_tensor_loc(dstT, zT) &&
       cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, zT->fd(), zT->offset(), bytes))) {
    return -99;
  }
  const int idx_mul = idx_sig + 1;
  // All skipped intermediate tensors must be dead after c_mul.
  if (c_cast != nullptr && !same_tensor_loc(c_cast->outputs()->Get(0), dstT) &&
      !is_tensor_dead_after(gidx, idx_mul, c_cast->outputs()->Get(0)->fd(), c_cast->outputs()->Get(0)->offset(),
                            bytes)) {
    return -99;
  }
  if (!same_tensor_loc(lnOutT, dstT) && !is_tensor_dead_after(gidx, idx_mul, lnOutT->fd(), lnOutT->offset(), bytes)) {
    return -99;
  }
  if (!same_tensor_loc(sigOutT, dstT) &&
      !is_tensor_dead_after(gidx, idx_mul, sigOutT->fd(), sigOutT->offset(), bytes)) {
    return -99;
  }

  void *xBase = mmap_manager_get_map_local(mmap_manager, xT->fd());
  void *zBase = mmap_manager_get_map_local(mmap_manager, zT->fd());
  void *gBase = mmap_manager_get_map_local(mmap_manager, gammaT->fd());
  void *dBase = mmap_manager_get_map_local(mmap_manager, dstT->fd());
  if (!xBase || !zBase || !gBase || !dBase) {
    return 73;
  }
  if (c_blit != nullptr) {
    int bret = execute_parsed_command(mmap_manager, c_blit, profile);
    if (bret != 0) {
      return bret;
    }
  }
  uint8_t           *dstPtr     = (uint8_t *) dBase + dstT->offset();
  const uint8_t     *xPtr       = (const uint8_t *) xBase + xT->offset();
  const uint8_t     *zPtr       = (const uint8_t *) zBase + zT->offset();
  const uint8_t     *gPtr       = (const uint8_t *) gBase + gammaT->offset();
  unsigned long long start_time = profile ? HAP_perf_get_time_us() : 0;
  ++g_command_seq;
  hmx_matmulq4fp16_invalidate_act_if_overlap(dstPtr, (size_t) bytes);
  int ret = htp_ops_layer_norm_packed_fuse_sigmoid_mul(dstPtr, xPtr, zPtr, gPtr, batch, channels, epsilon);
  if (ret == 0) {
    if (profile) {
      profile[DSP_OP_LAYER_NORM_PACKED] += (int) (HAP_perf_get_time_us() - start_time);
    }
    consumed = idx_mul - i + 1;
  }
  return ret;
}

static bool is_flat_identity_blit(const DSPCOMMAND::Command *cmd, int64_t expectedBytes) {
  if (cmd == nullptr || cmd->type() != DSP_OP_RASTER_BLIT) {
    return false;
  }
  auto ins  = cmd->inputs();
  auto outs = cmd->outputs();
  auto par  = cmd->params();
  if (!ins || !outs || !par || ins->size() != 1 || outs->size() != 1 || par->size() != 15) {
    return false;
  }
  const int32_t *p = par->data();
  if (p[0] != 1 || p[1] <= 0 || p[2] != 1) {
    return false;
  }
  // HtpOpsRasterRegion at p[3..14]: srcIndex, srcOff, dstOff, size[3], srcStride[3], dstStride[3]
  const int64_t s0 = p[6], s1 = p[7], s2 = p[8];
  if (p[3] != 0 || p[4] != 0 || p[5] != 0 || s0 <= 0 || s1 <= 0 || s2 <= 0) {
    return false;
  }
  if (p[11] != 1 || p[14] != 1) {
    return false;
  }
  if (s1 > 1 && (p[10] != s2 || p[13] != s2)) {
    return false;
  }
  if (s0 > 1 && ((int64_t) p[9] != s1 * s2 || (int64_t) p[12] != s1 * s2)) {
    return false;
  }
  return s0 * s1 * s2 * (int64_t) p[1] == expectedBytes;
}

// Collapses the 10-command LinearAttn post-processing chain into one pass:
//   [0] RASTER_BLIT (flat identity: x[T, Hv, 64] -> t0)
//   [1] CAST (FP16->FP16: t0 -> t1)
//   [2] LAYER_NORM_PACKED (RMSNorm, batch=T*Hv, ch=64, no beta: t1, gamma -> t2)
//   [3] TENSOR_CONVERT (NC4HW4->NCHW, batch=T, area=1, C=Hv*64: z[Hv, T, 64] -> t3)
//   [4] RASTER_BLIT (flat identity: t3 -> t4)
//   [5] TENSOR_CONVERT (NCHW->NC4HW4, batch=T*Hv, area=1, C=64: t4 -> t5)
//   [6] UNARY (SIGMOID, FP16: t5 -> t6)
//   [7] BINARY_ELEMENTWISE (MUL, FP16, flat: t2 * t6 -> t7)
//   [8] RASTER_BLIT (flat identity: t7 -> t8)
//   [9] TENSOR_CONVERT (NCHW->NC4HW4, batch=T, area=1, C=Hv*64: t8 -> dst[Hv, T, 64])
struct LinearAttnPost10Match {
  const DSPCOMMAND::Tensor *xT;
  const DSPCOMMAND::Tensor *zT;
  const DSPCOMMAND::Tensor *gammaT;
  const DSPCOMMAND::Tensor *dstT;
  int32_t                   T;
  int32_t                   Hv;
  float                     epsilon;
  int64_t                   bytes;
  int                       dstAliases;
};

static bool match_linear_attn_post10(GroupCmdIndex &gidx, int i, LinearAttnPost10Match &out) {
  if (i + 9 >= gidx.count) {
    return false;
  }
  const DSPCOMMAND::Command *cs[10];
  for (int k = 0; k < 10; ++k) {
    cs[k] = gidx.get(i + k);
    if (cs[k] == nullptr) {
      return false;
    }
  }
  if (cs[0]->type() != DSP_OP_RASTER_BLIT || cs[1]->type() != DSP_OP_CAST ||
      cs[2]->type() != DSP_OP_LAYER_NORM_PACKED || cs[3]->type() != DSP_OP_TENSOR_CONVERT ||
      cs[4]->type() != DSP_OP_RASTER_BLIT || cs[5]->type() != DSP_OP_TENSOR_CONVERT || cs[6]->type() != DSP_OP_UNARY ||
      cs[7]->type() != DSP_OP_BINARY_ELEMENTWISE || cs[8]->type() != DSP_OP_RASTER_BLIT ||
      cs[9]->type() != DSP_OP_TENSOR_CONVERT) {
    return false;
  }
  auto lnIns = cs[2]->inputs(), lnOuts = cs[2]->outputs();
  auto lnPar = cs[2]->params();
  if (!lnIns || !lnOuts || !lnPar || lnIns->size() != 3 || lnOuts->size() != 1 || lnPar->size() < 4) {
    return false;
  }
  const int32_t *lp       = lnPar->data();
  const int32_t  batch    = lp[0];
  const int32_t  channels = lp[1];
  float          epsilon  = 0.0f;
  __builtin_memcpy(&epsilon, &lp[2], sizeof(float));
  if (batch <= 0 || channels != 64 || lp[3] == 0 || lnIns->Get(1)->fd() < 0 || lnIns->Get(2)->fd() >= 0) {
    return false;
  }
  const int64_t totalElems = (int64_t) batch * 64;
  const int64_t bytes      = totalElems * 2;

  auto tc3Ins = cs[3]->inputs(), tc3Outs = cs[3]->outputs();
  auto tc3Par = cs[3]->params();
  auto tc5Ins = cs[5]->inputs(), tc5Outs = cs[5]->outputs();
  auto tc5Par = cs[5]->params();
  auto tc9Ins = cs[9]->inputs(), tc9Outs = cs[9]->outputs();
  auto tc9Par = cs[9]->params();
  if (!tc3Ins || !tc3Outs || !tc3Par || tc3Par->size() < 5 || !tc5Ins || !tc5Outs || !tc5Par || tc5Par->size() < 5 ||
      !tc9Ins || !tc9Outs || !tc9Par || tc9Par->size() < 5) {
    return false;
  }
  const int32_t *p3 = tc3Par->data();
  const int32_t *p5 = tc5Par->data();
  const int32_t *p9 = tc9Par->data();
  const int32_t  T  = p3[0];
  const int32_t  C  = p3[2];
  if (T <= 0 || p3[1] != 1 || C <= 0 || (C % 64) != 0 || p3[3] != 2 || p3[4] != 0) {
    return false;
  }
  const int32_t Hv = C / 64;
  if ((int64_t) T * (int64_t) Hv != (int64_t) batch) {
    return false;
  }
  if (p5[0] != batch || p5[1] != 1 || p5[2] != 64 || p5[3] != 2 || p5[4] != 1) {
    return false;
  }
  if (p9[0] != T || p9[1] != 1 || p9[2] != C || p9[3] != 2 || p9[4] != 1) {
    return false;
  }

  if (!is_flat_identity_blit(cs[0], bytes) || !is_flat_identity_blit(cs[4], bytes) ||
      !is_flat_identity_blit(cs[8], bytes)) {
    return false;
  }
  auto castIns = cs[1]->inputs(), castOuts = cs[1]->outputs();
  auto castPar = cs[1]->params();
  if (!castIns || !castOuts || !castPar || castIns->size() != 1 || castOuts->size() != 1 || castPar->size() < 2 ||
      (int64_t) castPar->data()[0] != totalElems || castPar->data()[1] != 0) {
    return false;
  }
  auto sigIns = cs[6]->inputs(), sigOuts = cs[6]->outputs();
  auto sigPar = cs[6]->params();
  if (!sigIns || !sigOuts || !sigPar || sigIns->size() != 1 || sigOuts->size() != 1 || sigPar->size() < 3 ||
      (int64_t) sigPar->data()[0] != totalElems || sigPar->data()[1] != 4 || sigPar->data()[2] != 2) {
    return false;
  }
  auto mulIns = cs[7]->inputs(), mulOuts = cs[7]->outputs();
  auto mulPar = cs[7]->params();
  if (!mulIns || !mulOuts || !mulPar || mulIns->size() != 2 || mulOuts->size() != 1 || mulPar->size() < 9) {
    return false;
  }
  const int32_t *mp = mulPar->data();
  if ((int64_t) mp[0] != totalElems || (int64_t) mp[1] != totalElems || (int64_t) mp[2] != totalElems || mp[3] != 3 ||
      mp[4] != 2 || mp[5] != 2 || mp[6] != 1 || mp[7] != 1 || mp[8] != 0) {
    return false;
  }

  auto xT     = cs[0]->inputs()->Get(0);
  auto t0     = cs[0]->outputs()->Get(0);
  auto t1     = castOuts->Get(0);
  auto t2     = lnOuts->Get(0);
  auto zT     = tc3Ins->Get(0);
  auto t3     = tc3Outs->Get(0);
  auto t4     = cs[4]->outputs()->Get(0);
  auto t5     = tc5Outs->Get(0);
  auto t6     = sigOuts->Get(0);
  auto t7     = mulOuts->Get(0);
  auto t8     = cs[8]->outputs()->Get(0);
  auto dstT   = tc9Outs->Get(0);
  auto gammaT = lnIns->Get(1);

  if (!same_tensor_loc(t0, castIns->Get(0)) || !same_tensor_loc(t1, lnIns->Get(0)) ||
      !same_tensor_loc(t3, cs[4]->inputs()->Get(0)) || !same_tensor_loc(t4, tc5Ins->Get(0)) ||
      !same_tensor_loc(t5, sigIns->Get(0)) || !same_tensor_loc(t7, cs[8]->inputs()->Get(0)) ||
      !same_tensor_loc(t8, tc9Ins->Get(0))) {
    return false;
  }
  const bool mulMatches = (same_tensor_loc(mulIns->Get(0), t2) && same_tensor_loc(mulIns->Get(1), t6)) ||
                          (same_tensor_loc(mulIns->Get(0), t6) && same_tensor_loc(mulIns->Get(1), t2));
  if (!mulMatches || xT->fd() < 0 || zT->fd() < 0 || dstT->fd() < 0) {
    return false;
  }
  if (cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, gammaT->fd(), gammaT->offset(), 256) ||
      cmd_range_overlaps(t0->fd(), t0->offset(), bytes, zT->fd(), zT->offset(), bytes) ||
      cmd_range_overlaps(t1->fd(), t1->offset(), bytes, zT->fd(), zT->offset(), bytes) ||
      cmd_range_overlaps(t2->fd(), t2->offset(), bytes, zT->fd(), zT->offset(), bytes)) {
    return false;
  }
  const bool dstOverlapsX = cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, xT->fd(), xT->offset(), bytes);
  const bool dstOverlapsZ = cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, zT->fd(), zT->offset(), bytes);
  const int  dstAliases   = (dstOverlapsX || (dstOverlapsZ && !same_tensor_loc(dstT, zT))) ? 1 : 0;
  const DSPCOMMAND::Tensor *elided[9] = { t0, t1, t2, t3, t4, t5, t6, t7, t8 };
  const DSPCOMMAND::Tensor *uniq[9];
  int                       nUniq = 0;
  for (int e = 0; e < 9; ++e) {
    auto et = elided[e];
    if (same_tensor_loc(et, dstT)) {
      continue;
    }
    bool dup = false;
    for (int prev = 0; prev < nUniq; ++prev) {
      if (same_tensor_loc(uniq[prev], et)) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      uniq[nUniq++] = et;
    }
  }
  if (!are_tensors_dead_after(gidx, i + 9, uniq, nUniq, bytes)) {
    return false;
  }
  out.xT         = xT;
  out.zT         = zT;
  out.gammaT     = gammaT;
  out.dstT       = dstT;
  out.T          = T;
  out.Hv         = Hv;
  out.epsilon    = epsilon;
  out.bytes      = bytes;
  out.dstAliases = dstAliases;
  return true;
}

// Fuses LINEAR_ATTN (prefill HMX, dv==64) + its 10-op post-processing chain into a single pass,
// writing RMSNorm64(o, gamma) * Sigmoid(z) directly from Phase C FP32 registers to dst[Hv, T, 64]
// and eliminating the 21 MiB/fwd strided DDR round-trip through la->out.
static int try_execute_fused_linear_attn_with_post10(GroupCmdIndex &gidx, int i, int *profile, int &consumed) {
  MmapManager *mmap_manager = gidx.mmap_manager;
  if (i + 10 >= gidx.count) {
    return -99;
  }
  const DSPCOMMAND::Command *cla = gidx.get(i);
  if (cla == nullptr || cla->type() != DSP_OP_LINEAR_ATTN) {
    return -99;
  }
  auto laIns = cla->inputs(), laOuts = cla->outputs();
  auto laPar = cla->params();
  if (!laIns || !laOuts || !laPar || laIns->size() != 5 || laOuts->size() != 4 ||
      laPar->size() * sizeof(int32_t) != sizeof(DSPLinearAttnParam)) {
    return -99;
  }
  const DSPLinearAttnParam *p = (const DSPLinearAttnParam *) laPar->data();
  if (p->type != DSP_LINEAR_ATTN_GATED_DELTA || p->seqLen <= 1 || !p->useL2Norm || p->headVDim != 64 ||
      (p->headKDim % 64) != 0 || p->headKDim > 128) {
    return -99;
  }
  LinearAttnPost10Match m;
  if (!match_linear_attn_post10(gidx, i + 1, m)) {
    return -99;
  }
  auto laOut0 = laOuts->Get(0);
  if (m.T != p->seqLen || m.Hv != p->numVHeads || !same_tensor_loc(laOut0, m.xT)) {
    return -99;
  }
  // laOut0 is skipped by the fused kernel, so it must be dead after the 11-op window (unless dst aliases it).
  if (!same_tensor_loc(laOut0, m.dstT) &&
      !is_tensor_dead_after(gidx, i + 10, laOut0->fd(), laOut0->offset(), m.bytes)) {
    return -99;
  }
  // dst may equal zT (row-wise in-place per head), but must not partially overlap zT or touch any LA inputs/states.
  if (cmd_range_overlaps(m.dstT->fd(), m.dstT->offset(), m.bytes, m.zT->fd(), m.zT->offset(), m.bytes) &&
      !same_tensor_loc(m.dstT, m.zT)) {
    return -99;
  }
  const int64_t inSizes[5] = {
    (int64_t) p->seqLen * p->convDim * 2,
    (int64_t) ((p->numVHeads + 63) / 64) * p->seqLen * 64 * 2,
    (int64_t) ((p->numVHeads + 63) / 64) * p->seqLen * 64 * 2,
    (int64_t) p->convDim * p->kernelSize * 2,
    (int64_t) 2 * p->numVHeads * 4,
  };
  const int64_t stateSizes[3] = {
    (int64_t) (p->convDim / 64) * (p->kernelSize - 1) * 64 * 4,
    (int64_t) p->numVHeads * p->headKDim * p->headVDim * 4,
    (int64_t) p->seqLen * p->convDim * 4 + (int64_t) DSP_LINEAR_ATTN_MAX_WORKERS * DSP_LINEAR_ATTN_SCRATCH_BYTES,
  };
  // When numKHeads != numVHeads, htp_ops_linear_attention guarantees a.fuse_conv == 0, so qkv (in[0])
  // is completely consumed by la_conv_worker before la_hmx_prefill writes post_dst.
  const int firstInCheck = (p->numKHeads != p->numVHeads) ? 1 : 0;
  for (int k = firstInCheck; k < 5; ++k) {
    auto t = laIns->Get(k);
    if (t->fd() >= 0 && cmd_range_overlaps(m.dstT->fd(), m.dstT->offset(), m.bytes, t->fd(), t->offset(), inSizes[k])) {
      return -99;
    }
  }
  for (int k = 0; k < 3; ++k) {
    auto t = laOuts->Get(k + 1);
    if (t->fd() >= 0) {
      if (cmd_range_overlaps(m.dstT->fd(), m.dstT->offset(), m.bytes, t->fd(), t->offset(), stateSizes[k]) ||
          cmd_range_overlaps(m.zT->fd(), m.zT->offset(), m.bytes, t->fd(), t->offset(), stateSizes[k]) ||
          cmd_range_overlaps(m.gammaT->fd(), m.gammaT->offset(), 256, t->fd(), t->offset(), stateSizes[k])) {
        return -99;
      }
    }
  }

  const uint8_t *inPtrs[5]  = { nullptr };
  uint8_t       *outPtrs[4] = { nullptr };
  for (int k = 0; k < 5; ++k) {
    auto t = laIns->Get(k);
    if (t->fd() >= 0) {
      void *b = mmap_manager_get_map_local(mmap_manager, t->fd());
      if (!b) {
        return 73;
      }
      inPtrs[k] = (const uint8_t *) b + t->offset();
    }
  }
  for (int k = 0; k < 4; ++k) {
    auto t = laOuts->Get(k);
    if (t->fd() >= 0) {
      void *b = mmap_manager_get_map_local(mmap_manager, t->fd());
      if (!b) {
        return 73;
      }
      outPtrs[k] = (uint8_t *) b + t->offset();
    }
  }
  void *zBase = mmap_manager_get_map_local(mmap_manager, m.zT->fd());
  void *gBase = mmap_manager_get_map_local(mmap_manager, m.gammaT->fd());
  void *dBase = mmap_manager_get_map_local(mmap_manager, m.dstT->fd());
  if (!zBase || !gBase || !dBase) {
    return 73;
  }
  const uint8_t     *zPtr       = (const uint8_t *) zBase + m.zT->offset();
  const uint8_t     *gPtr       = (const uint8_t *) gBase + m.gammaT->offset();
  uint8_t           *dstPtr     = (uint8_t *) dBase + m.dstT->offset();
  unsigned long long start_time = profile ? HAP_perf_get_time_us() : 0;
  ++g_command_seq;
  hmx_matmulq4fp16_invalidate_act_stage();
  int ret = htp_ops_linear_attention_fused_post(p, inPtrs[0], inPtrs[1], inPtrs[2], inPtrs[3], inPtrs[4], outPtrs[0],
                                                outPtrs[1], outPtrs[2], outPtrs[3], zPtr, gPtr, dstPtr, m.epsilon);
  if (ret == 0) {
    if (profile) {
      profile[DSP_OP_LINEAR_ATTN] += (int) (HAP_perf_get_time_us() - start_time);
    }
    consumed = 11;
  }
  return ret;
}

static int try_execute_fused_linear_attn_post10(GroupCmdIndex &gidx, int i, int *profile, int &consumed) {
  MmapManager          *mmap_manager = gidx.mmap_manager;
  LinearAttnPost10Match m;
  if (!match_linear_attn_post10(gidx, i, m)) {
    return -99;
  }

  void *xBase = mmap_manager_get_map_local(mmap_manager, m.xT->fd());
  void *zBase = mmap_manager_get_map_local(mmap_manager, m.zT->fd());
  void *gBase = mmap_manager_get_map_local(mmap_manager, m.gammaT->fd());
  void *dBase = mmap_manager_get_map_local(mmap_manager, m.dstT->fd());
  if (!xBase || !zBase || !gBase || !dBase) {
    return 73;
  }
  uint8_t           *dstPtr     = (uint8_t *) dBase + m.dstT->offset();
  const uint8_t     *xPtr       = (const uint8_t *) xBase + m.xT->offset();
  const uint8_t     *zPtr       = (const uint8_t *) zBase + m.zT->offset();
  const uint8_t     *gPtr       = (const uint8_t *) gBase + m.gammaT->offset();
  unsigned long long start_time = profile ? HAP_perf_get_time_us() : 0;
  ++g_command_seq;
  if (m.dstAliases) {
    hmx_matmulq4fp16_invalidate_act_stage();
  } else {
    hmx_matmulq4fp16_invalidate_act_if_overlap(dstPtr, (size_t) m.bytes);
  }
  int ret = htp_ops_ln64_sigmoid_mul_t2p(dstPtr, xPtr, zPtr, gPtr, m.T, m.Hv, m.epsilon, m.dstAliases);
  if (ret == 0) {
    if (profile) {
      profile[DSP_OP_LAYER_NORM_PACKED] += (int) (HAP_perf_get_time_us() - start_time);
    }
    consumed = 10;
  }
  return ret;
}

// Decides whether ADD_FUSE_LAYERNORM / ADD3_FUSE_LAYERNORM can stage its normalized output
// directly into HMX activation tile layout at vtcm_base+0 for immediately following Q4 prefill matmul(s):
//   0 = normal DDR write only
//   1 = write DDR AND stage HMX tiles at vtcm_base+0
static int32_t decide_ln_hmx_act_mode(GroupCmdIndex &gidx, int lnIdx, const DSPCOMMAND::Tensor *dstT, int32_t batch,
                                      int32_t channels, size_t vtcmTotal) {
  if (dstT == nullptr || dstT->fd() < 0 || batch < 64 || (batch & 31) != 0 || channels <= 0 || (channels & 63) != 0 ||
      lnIdx + 1 >= gidx.count) {
    return 0;
  }
  const int    mp       = batch / 32;
  const int    kp       = channels / 32;
  const size_t actBytes = (size_t) mp * (size_t) kp * 2048u;
  if (vtcmTotal == 0 || actBytes > vtcmTotal / 4u) {
    return 0;
  }
  int lastIdx = lnIdx;
  for (int k = lnIdx + 1; k < gidx.count; ++k) {
    const DSPCOMMAND::Command *ck = gidx.get(k);
    if (ck == nullptr) {
      break;
    }
    const int t = ck->type();
    if (t != DSP_OP_MATMUL_Q4A16_BLOCK_FP16 && t != DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16) {
      break;
    }
    auto ins  = ck->inputs();
    auto outs = ck->outputs();
    auto par  = ck->params();
    if (!ins || !outs || !par || ins->size() < 3 || outs->size() < 1 || par->size() < 9) {
      break;
    }
    if (!same_tensor_loc(ins->Get(0), dstT)) {
      break;
    }
    const int32_t *p = par->data();
    const int      m = p[0], kk = p[1], n = p[2];
    const int      rowStride = par->size() > 11 ? p[11] : m;
    const int      rowOffset = par->size() > 12 ? p[12] : 0;
    const int      effMs     = rowStride >= m ? rowStride : m;
    if (m != batch || kk != channels || n <= 0 || p[4] != 1 || p[5] < mp || p[8] <= 1 || effMs != batch ||
        rowOffset != 0) {
      break;
    }
    auto          oT   = outs->Get(0);
    const int64_t outB = (int64_t) ((n + 63) / 64) * (int64_t) batch * 128;
    if (cmd_range_overlaps(oT->fd(), oT->offset(), outB, dstT->fd(), dstT->offset(), (int64_t) actBytes)) {
      break;
    }
    lastIdx = k;
  }
  if (lastIdx == lnIdx) {
    return 0;
  }
  // Always preserve DDR writeback of the LayerNorm output while still staging into VTCM
  // for following MatMuls: command tensors do not carry byte extents and a subsequent
  // command group may still read dstT.
  return 1;
}

static int try_execute_staged_add_layernorm(GroupCmdIndex &gidx, int i, size_t vtcmTotal, int *profile) {
  MmapManager               *mmap_manager = gidx.mmap_manager;
  const DSPCOMMAND::Command *c0           = gidx.get(i);
  if (c0 == nullptr || c0->type() != DSP_OP_ADD_FUSE_LAYERNORM) {
    return -99;
  }
  auto ins  = c0->inputs();
  auto outs = c0->outputs();
  auto par  = c0->params();
  if (!ins || !outs || !par || ins->size() != 4 || outs->size() != 2 || par->size() < 4) {
    return -99;
  }
  const int32_t *p        = par->data();
  const int32_t  batch    = p[0];
  const int32_t  channels = p[1];
  float          epsilon  = 0.0f;
  __builtin_memcpy(&epsilon, &p[2], sizeof(float));
  const int32_t rmsNorm = p[3];
  if (rmsNorm == 0 || ins->Get(2)->fd() < 0 || ins->Get(3)->fd() >= 0) {
    return -99;
  }
  auto          dstT       = outs->Get(0);
  auto          addOutT    = outs->Get(1);
  const int32_t hmxActMode = decide_ln_hmx_act_mode(gidx, i, dstT, batch, channels, vtcmTotal);
  if (hmxActMode == 0) {
    return -99;
  }
  auto s0T    = ins->Get(0);
  auto s1T    = ins->Get(1);
  auto gammaT = ins->Get(2);
  if (s0T->fd() < 0 || s1T->fd() < 0 || addOutT->fd() < 0 || same_tensor_loc(dstT, addOutT)) {
    return -99;
  }
  void *s0Base  = mmap_manager_get_map_local(mmap_manager, s0T->fd());
  void *s1Base  = mmap_manager_get_map_local(mmap_manager, s1T->fd());
  void *gBase   = mmap_manager_get_map_local(mmap_manager, gammaT->fd());
  void *dstBase = mmap_manager_get_map_local(mmap_manager, dstT->fd());
  void *addBase = mmap_manager_get_map_local(mmap_manager, addOutT->fd());
  if (!s0Base || !s1Base || !gBase || !dstBase || !addBase) {
    return 73;
  }
  unsigned long long start_time         = profile ? HAP_perf_get_time_us() : 0;
  const unsigned int vtcmOverflowBefore = htp_vtcm_overflow_count();
  ++g_command_seq;
  hmx_matmulq4fp16_invalidate_act_stage();
  int ret = htp_ops_add_fuse_layernorm_stage(
    (uint8_t *) dstBase + dstT->offset(), (uint8_t *) addBase + addOutT->offset(), (uint8_t *) s0Base + s0T->offset(),
    (uint8_t *) s1Base + s1T->offset(), (uint8_t *) gBase + gammaT->offset(), nullptr, batch, channels, epsilon,
    rmsNorm, hmxActMode);
  if (ret == -99) {
    return -99;
  }
  if (ret == 0 && htp_vtcm_overflow_count() != vtcmOverflowBefore) {
    return kVtcmOverflowStatusBase + DSP_OP_ADD_FUSE_LAYERNORM;
  }
  if (profile && ret == 0) {
    profile[DSP_OP_ADD_FUSE_LAYERNORM] += (int) (HAP_perf_get_time_us() - start_time);
  }
  return ret;
}

// Fuses [optional per-row broadcast MUL(src1, scale1)] + BINARY_ADD(src1, src2 -> mid)
// + ADD_FUSE_LAYERNORM(src0, mid -> add_out, dst) into one pass.
static int try_execute_fused_add3_layernorm(GroupCmdIndex &gidx, int i, size_t vtcmTotal, int *profile, int &consumed) {
  MmapManager *mmap_manager = gidx.mmap_manager;
  const int    count        = gidx.count;
  if (i + 1 >= count) {
    return -99;
  }
  const DSPCOMMAND::Command *c_mul  = nullptr;
  const DSPCOMMAND::Command *c_add  = gidx.get(i);
  const DSPCOMMAND::Command *c_ln   = gidx.get(i + 1);
  int                        idx_ln = i + 1;
  if (c_add == nullptr || c_ln == nullptr) {
    return -99;
  }
  // Check 3-op pattern: BINARY_MUL(broadcast row_mul) + BINARY_ADD + ADD_FUSE_LAYERNORM
  if (c_add->type() == DSP_OP_BINARY_ELEMENTWISE && c_ln->type() == DSP_OP_BINARY_ELEMENTWISE && i + 2 < count) {
    const DSPCOMMAND::Command *c2 = gidx.get(i + 2);
    if (c2 != nullptr && c2->type() == DSP_OP_ADD_FUSE_LAYERNORM) {
      c_mul  = c_add;
      c_add  = c_ln;
      c_ln   = c2;
      idx_ln = i + 2;
    }
  }
  if (c_add->type() != DSP_OP_BINARY_ELEMENTWISE || c_ln->type() != DSP_OP_ADD_FUSE_LAYERNORM) {
    return -99;
  }
  auto ins0  = c_add->inputs();
  auto outs0 = c_add->outputs();
  auto par0  = c_add->params();
  auto ins1  = c_ln->inputs();
  auto outs1 = c_ln->outputs();
  auto par1  = c_ln->params();
  if (!ins0 || !outs0 || !par0 || !ins1 || !outs1 || !par1 || ins0->size() != 2 || outs0->size() != 1 ||
      par0->size() < 9 || ins1->size() != 4 || outs1->size() != 2 || par1->size() < 4) {
    return -99;
  }
  const int32_t *p0       = par0->data();
  const int32_t *p1       = par1->data();
  const int32_t  batch    = p1[0];
  const int32_t  channels = p1[1];
  float          epsilon  = 0.0f;
  __builtin_memcpy(&epsilon, &p1[2], sizeof(float));
  const int32_t rmsNorm = p1[3];
  if (batch <= 0 || channels <= 0 || (channels % 64) != 0 || rmsNorm == 0 || ins1->Get(2)->fd() < 0 ||
      ins1->Get(3)->fd() >= 0) {
    return -99;
  }
  const int64_t totalElems = (int64_t) batch * (int64_t) channels;
  const int64_t bytes      = totalElems * 2;
  const int32_t loopUnit   = channels / 64;
  // c_add: flat FP16 ADD with no broadcast
  if ((int64_t) p0[0] != totalElems || (int64_t) p0[1] != totalElems || (int64_t) p0[2] != totalElems || p0[3] != 1 ||
      p0[4] != 2 || p0[5] != 2 || p0[6] != 1 || p0[7] != 1 || p0[8] != 0) {
    return -99;
  }
  auto                      midT    = outs0->Get(0);
  auto                      s1T     = ins0->Get(0);
  auto                      s2T     = ins0->Get(1);
  const DSPCOMMAND::Tensor *scale1T = nullptr;
  const DSPCOMMAND::Tensor *mulOutT = nullptr;
  if (c_mul != nullptr) {
    auto mIns  = c_mul->inputs();
    auto mOuts = c_mul->outputs();
    auto mPar  = c_mul->params();
    if (!mIns || !mOuts || !mPar || mIns->size() != 2 || mOuts->size() != 1 || mPar->size() < 33) {
      return -99;
    }
    const int32_t *mp = mPar->data();
    // Per-row broadcast MUL: outDims=[loopUnit, batch, 64], in0Strides=[batch*64, 64, 1], in1Strides=[0, 64, 0]
    if ((int64_t) mp[0] != totalElems || (int64_t) mp[1] != totalElems || (int64_t) mp[2] != (int64_t) batch * 64 ||
        mp[3] != 3 || mp[4] != 2 || mp[5] != 2 || mp[6] != 1 || mp[7] != 1 || mp[8] != 3 || mp[9] != loopUnit ||
        mp[10] != batch || mp[11] != 64 || mp[17] != batch * 64 || mp[18] != 64 || mp[19] != 1 || mp[25] != 0 ||
        mp[26] != 64 || mp[27] != 0) {
      return -99;
    }
    mulOutT   = mOuts->Get(0);
    scale1T   = mIns->Get(1);
    auto mSrc = mIns->Get(0);
    if (scale1T->fd() < 0 || mSrc->fd() < 0) {
      return -99;
    }
    if (same_tensor_loc(s1T, mulOutT) && !same_tensor_loc(s2T, mulOutT)) {
      s1T = mSrc;
    } else if (same_tensor_loc(s2T, mulOutT) && !same_tensor_loc(s1T, mulOutT)) {
      s2T = s1T;
      s1T = mSrc;
    } else {
      return -99;
    }
  }
  auto                      lnIn0 = ins1->Get(0);
  auto                      lnIn1 = ins1->Get(1);
  const DSPCOMMAND::Tensor *s0T   = nullptr;
  if (same_tensor_loc(lnIn0, midT) && !same_tensor_loc(lnIn1, midT)) {
    s0T = lnIn1;
  } else if (same_tensor_loc(lnIn1, midT) && !same_tensor_loc(lnIn0, midT)) {
    s0T = lnIn0;
  } else {
    return -99;
  }
  auto dstT    = outs1->Get(0);
  auto addOutT = outs1->Get(1);
  auto gammaT  = ins1->Get(2);
  if (s0T->fd() < 0 || s1T->fd() < 0 || s2T->fd() < 0 || dstT->fd() < 0 || addOutT->fd() < 0) {
    return -99;
  }
  // Allow exact in-place aliasing directly; when dstT or addOutT partially overlaps an input
  // or overlaps scale1T (common when MNN's dynamic arena reuses s1T/s2T/scale1T after c_mul/c_add
  // for c_ln's outputs), stage that output in VTCM until all workers finish reading inputs, then DMA-flush.
  auto partial_overlap = [bytes](const DSPCOMMAND::Tensor *a, const DSPCOMMAND::Tensor *b) -> bool {
    return cmd_range_overlaps(a->fd(), a->offset(), bytes, b->fd(), b->offset(), bytes) && !same_tensor_loc(a, b);
  };
  const int64_t gammaBytes = (int64_t) channels * 4;
  if (cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, addOutT->fd(), addOutT->offset(), bytes) ||
      cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, gammaT->fd(), gammaT->offset(), gammaBytes) ||
      cmd_range_overlaps(addOutT->fd(), addOutT->offset(), bytes, gammaT->fd(), gammaT->offset(), gammaBytes) ||
      cmd_range_overlaps(midT->fd(), midT->offset(), bytes, s0T->fd(), s0T->offset(), bytes)) {
    return -99;
  }
  int32_t stageDst = (partial_overlap(dstT, s0T) || partial_overlap(dstT, s1T) || partial_overlap(dstT, s2T)) ? 1 : 0;
  int32_t stageAdd =
    (partial_overlap(addOutT, s0T) || partial_overlap(addOutT, s1T) || partial_overlap(addOutT, s2T)) ? 1 : 0;
  if (scale1T != nullptr) {
    const int64_t scBytes = (int64_t) batch * 128;
    if (cmd_range_overlaps(mulOutT->fd(), mulOutT->offset(), bytes, scale1T->fd(), scale1T->offset(), scBytes) ||
        cmd_range_overlaps(mulOutT->fd(), mulOutT->offset(), bytes, s0T->fd(), s0T->offset(), bytes) ||
        cmd_range_overlaps(mulOutT->fd(), mulOutT->offset(), bytes, s2T->fd(), s2T->offset(), bytes)) {
      return -99;
    }
    if (cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, scale1T->fd(), scale1T->offset(), scBytes)) {
      stageDst = 1;
    }
    if (cmd_range_overlaps(addOutT->fd(), addOutT->offset(), bytes, scale1T->fd(), scale1T->offset(), scBytes)) {
      stageAdd = 1;
    }
    if (!same_tensor_loc(mulOutT, dstT) && !same_tensor_loc(mulOutT, addOutT) &&
        !is_tensor_dead_after(gidx, idx_ln, mulOutT->fd(), mulOutT->offset(), bytes)) {
      return -99;
    }
  }
  if (!same_tensor_loc(midT, dstT) && !same_tensor_loc(midT, addOutT) &&
      !is_tensor_dead_after(gidx, idx_ln, midT->fd(), midT->offset(), bytes)) {
    return -99;
  }

  void *s0Base  = mmap_manager_get_map_local(mmap_manager, s0T->fd());
  void *s1Base  = mmap_manager_get_map_local(mmap_manager, s1T->fd());
  void *s2Base  = mmap_manager_get_map_local(mmap_manager, s2T->fd());
  void *gBase   = mmap_manager_get_map_local(mmap_manager, gammaT->fd());
  void *dstBase = mmap_manager_get_map_local(mmap_manager, dstT->fd());
  void *addBase = mmap_manager_get_map_local(mmap_manager, addOutT->fd());
  void *scBase  = scale1T != nullptr ? mmap_manager_get_map_local(mmap_manager, scale1T->fd()) : nullptr;
  if (!s0Base || !s1Base || !s2Base || !gBase || !dstBase || !addBase || (scale1T != nullptr && !scBase)) {
    return 73;
  }

  unsigned long long start_time         = profile ? HAP_perf_get_time_us() : 0;
  const unsigned int vtcmOverflowBefore = htp_vtcm_overflow_count();
  ++g_command_seq;
  if (batch > 1) {
    hmx_matmulq4fp16_invalidate_act_stage();
  } else {
    hmx_matmulq4fp16_invalidate_act_if_overlap((uint8_t *) dstBase + dstT->offset(), (size_t) bytes);
    hmx_matmulq4fp16_invalidate_act_if_overlap((uint8_t *) addBase + addOutT->offset(), (size_t) bytes);
  }
  const int32_t  hmxActMode = decide_ln_hmx_act_mode(gidx, idx_ln, dstT, batch, channels, vtcmTotal);
  const uint8_t *scPtr      = scale1T != nullptr ? ((const uint8_t *) scBase + scale1T->offset()) : nullptr;
  int            ret        = htp_ops_add3_fuse_layernorm(
    (uint8_t *) dstBase + dstT->offset(), (uint8_t *) addBase + addOutT->offset(),
    (const uint8_t *) s0Base + s0T->offset(), (const uint8_t *) s1Base + s1T->offset(),
    (const uint8_t *) s2Base + s2T->offset(), scPtr, (const uint8_t *) gBase + gammaT->offset(), batch, channels,
    epsilon, stageDst, stageAdd, hmxActMode);
  if (ret == -99 && hmxActMode > 0) {
    ret = htp_ops_add3_fuse_layernorm(
      (uint8_t *) dstBase + dstT->offset(), (uint8_t *) addBase + addOutT->offset(),
      (const uint8_t *) s0Base + s0T->offset(), (const uint8_t *) s1Base + s1T->offset(),
      (const uint8_t *) s2Base + s2T->offset(), scPtr, (const uint8_t *) gBase + gammaT->offset(), batch, channels,
      epsilon, stageDst, stageAdd, 0);
  }
  if (ret == -99) {
    return -99;
  }
  if (ret == 0 && htp_vtcm_overflow_count() != vtcmOverflowBefore) {
    return kVtcmOverflowStatusBase + DSP_OP_ADD_FUSE_LAYERNORM;
  }
  if (profile && ret == 0) {
    profile[DSP_OP_ADD_FUSE_LAYERNORM] += (int) (HAP_perf_get_time_us() - start_time);
  }
  if (ret == 0) {
    consumed = c_mul != nullptr ? 3 : 2;
  }
  return ret;
}

// Fuses UNARY(SIGMOID, b -> t) + BINARY_ELEMENTWISE(MUL, a * t -> dst) for flat FP16 (FullAttn output gating).
static int try_execute_fused_sigmoid_mul(GroupCmdIndex &gidx, int i, size_t vtcmTotal, int *profile, int &consumed) {
  MmapManager *mmap_manager = gidx.mmap_manager;
  if (i + 1 >= gidx.count) {
    return -99;
  }
  const DSPCOMMAND::Command *c_sig = gidx.get(i);
  const DSPCOMMAND::Command *c_mul = gidx.get(i + 1);
  if (c_sig == nullptr || c_mul == nullptr || c_sig->type() != DSP_OP_UNARY ||
      c_mul->type() != DSP_OP_BINARY_ELEMENTWISE) {
    return -99;
  }
  auto sIns = c_sig->inputs(), sOuts = c_sig->outputs();
  auto sPar = c_sig->params();
  auto mIns = c_mul->inputs(), mOuts = c_mul->outputs();
  auto mPar = c_mul->params();
  if (!sIns || !sOuts || !sPar || sIns->size() != 1 || sOuts->size() != 1 || sPar->size() < 3 || !mIns || !mOuts ||
      !mPar || mIns->size() != 2 || mOuts->size() != 1 || mPar->size() < 9) {
    return -99;
  }
  const int32_t *sp = sPar->data();
  const int32_t *mp = mPar->data();
  const int32_t  n  = sp[0];
  if (n <= 0 || sp[1] != 4 || sp[2] != 2 || mp[0] != n || mp[1] != n || mp[2] != n || mp[3] != 3 || mp[4] != 2 ||
      mp[5] != 2 || mp[6] != 1 || mp[7] != 1 || mp[8] != 0) {
    return -99;
  }
  auto                      bT   = sIns->Get(0);
  auto                      sigT = sOuts->Get(0);
  auto                      dstT = mOuts->Get(0);
  auto                      m0   = mIns->Get(0);
  auto                      m1   = mIns->Get(1);
  const DSPCOMMAND::Tensor *aT   = nullptr;
  if (same_tensor_loc(m0, sigT) && !same_tensor_loc(m1, sigT)) {
    aT = m1;
  } else if (same_tensor_loc(m1, sigT) && !same_tensor_loc(m0, sigT)) {
    aT = m0;
  } else {
    return -99;
  }
  if (aT->fd() < 0 || bT->fd() < 0 || dstT->fd() < 0) {
    return -99;
  }
  const int64_t bytes = (int64_t) n * 2;
  if (cmd_range_overlaps(sigT->fd(), sigT->offset(), bytes, aT->fd(), aT->offset(), bytes) ||
      (!same_tensor_loc(dstT, aT) &&
       cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, aT->fd(), aT->offset(), bytes)) ||
      (!same_tensor_loc(dstT, bT) &&
       cmd_range_overlaps(dstT->fd(), dstT->offset(), bytes, bT->fd(), bT->offset(), bytes))) {
    return -99;
  }
  if (!same_tensor_loc(sigT, dstT) && !is_tensor_dead_after(gidx, i + 1, sigT->fd(), sigT->offset(), bytes)) {
    return -99;
  }
  void *aBase = mmap_manager_get_map_local(mmap_manager, aT->fd());
  void *bBase = mmap_manager_get_map_local(mmap_manager, bT->fd());
  void *dBase = mmap_manager_get_map_local(mmap_manager, dstT->fd());
  if (!aBase || !bBase || !dBase) {
    return 73;
  }
  uint8_t       *dstPtr = (uint8_t *) dBase + dstT->offset();
  const uint8_t *aPtr   = (const uint8_t *) aBase + aT->offset();
  const uint8_t *bPtr   = (const uint8_t *) bBase + bT->offset();
  (void) vtcmTotal;

  unsigned long long start_time = profile ? HAP_perf_get_time_us() : 0;
  ++g_command_seq;
  hmx_matmulq4fp16_invalidate_act_if_overlap(dstPtr, (size_t) bytes);
  int ret = htp_ops_binary_mul_sigmoid_fp16(dstPtr, aPtr, bPtr, n);
  if (ret == 0) {
    if (profile) {
      profile[DSP_OP_BINARY_ELEMENTWISE] += (int) (HAP_perf_get_time_us() - start_time);
    }
    consumed = 2;
  }
  return ret;
}

// Fuses TENSOR_CONVERT(NC4HW4->NCHW, area=1, C=1, FP16) + UNARY(SIGMOID, FP16)
// + [optional 1 independent command, e.g. shared_expert/gate_up] + TENSOR_CONVERT(NCHW->NC4HW4, area=1, C=1, FP16)
// into one tiny HVX pass (htp_ops_c64_c1_sigmoid_fp16), preserving g_act_stage.
static int try_execute_fused_c64_c1_sigmoid(GroupCmdIndex &gidx, int i, int *profile, int &consumed) {
  MmapManager *mmap_manager = gidx.mmap_manager;
  const int    count        = gidx.count;
  if (i + 2 >= count) {
    return -99;
  }
  const DSPCOMMAND::Command *c_tc0 = gidx.get(i);
  const DSPCOMMAND::Command *c_sig = gidx.get(i + 1);
  if (c_tc0 == nullptr || c_sig == nullptr || c_tc0->type() != DSP_OP_TENSOR_CONVERT || c_sig->type() != DSP_OP_UNARY) {
    return -99;
  }
  auto tc0Ins = c_tc0->inputs(), tc0Outs = c_tc0->outputs();
  auto tc0Par = c_tc0->params();
  auto sigIns = c_sig->inputs(), sigOuts = c_sig->outputs();
  auto sigPar = c_sig->params();
  if (!tc0Ins || !tc0Outs || !tc0Par || tc0Ins->size() != 1 || tc0Outs->size() != 1 || tc0Par->size() < 5 || !sigIns ||
      !sigOuts || !sigPar || sigIns->size() != 1 || sigOuts->size() != 1 || sigPar->size() < 3) {
    return -99;
  }
  const int32_t *tp0 = tc0Par->data();
  const int32_t *sp  = sigPar->data();
  const int32_t  M   = tp0[0];
  if (M <= 0 || tp0[1] != 1 || tp0[2] != 1 || tp0[3] != 2 || tp0[4] != 0 || sp[0] != M || sp[1] != 4 || sp[2] != 2) {
    return -99;
  }
  auto g0T = tc0Ins->Get(0);
  auto g1T = tc0Outs->Get(0);
  auto g2T = sigOuts->Get(0);
  if (!same_tensor_loc(sigIns->Get(0), g1T)) {
    return -99;
  }
  const DSPCOMMAND::Command *c_mid = nullptr;
  int                        idx1  = i + 2;
  const DSPCOMMAND::Command *c_tc1 = gidx.get(idx1);
  if (c_tc1 == nullptr) {
    return -99;
  }
  if (c_tc1->type() != DSP_OP_TENSOR_CONVERT) {
    if (i + 3 >= count) {
      return -99;
    }
    const DSPCOMMAND::Command *cand1 = gidx.get(i + 3);
    if (cand1 == nullptr || cand1->type() != DSP_OP_TENSOR_CONVERT) {
      return -99;
    }
    c_mid = c_tc1;
    c_tc1 = cand1;
    idx1  = i + 3;
  }
  auto tc1Ins = c_tc1->inputs(), tc1Outs = c_tc1->outputs();
  auto tc1Par = c_tc1->params();
  if (!tc1Ins || !tc1Outs || !tc1Par || tc1Ins->size() != 1 || tc1Outs->size() != 1 || tc1Par->size() < 5) {
    return -99;
  }
  const int32_t *tp1 = tc1Par->data();
  if (tp1[0] != M || tp1[1] != 1 || tp1[2] != 1 || tp1[3] != 2 || tp1[4] != 1 ||
      !same_tensor_loc(tc1Ins->Get(0), g2T)) {
    return -99;
  }
  auto g3T = tc1Outs->Get(0);
  if (g0T->fd() < 0 || g3T->fd() < 0) {
    return -99;
  }
  const int64_t c4Bytes = (int64_t) M * 128;
  const int64_t nBytes  = (int64_t) M * 2;
  if (!same_tensor_loc(g0T, g3T) &&
      cmd_range_overlaps(g0T->fd(), g0T->offset(), c4Bytes, g3T->fd(), g3T->offset(), c4Bytes)) {
    return -99;
  }
  if (!same_tensor_loc(g1T, g3T) && !is_tensor_dead_after(gidx, idx1, g1T->fd(), g1T->offset(), nBytes)) {
    return -99;
  }
  if (!same_tensor_loc(g2T, g3T) && !is_tensor_dead_after(gidx, idx1, g2T->fd(), g2T->offset(), nBytes)) {
    return -99;
  }
  if (c_mid != nullptr) {
    // Reject queue-thread HMX ops: Thread 0 may still hold the exclusive HMX lock across
    // non-queue-thread ops (c0 is DSP_OP_TENSOR_CONVERT), which would deadlock the HMX queue thread.
    if (c_mid->type() == DSP_OP_FLASH_ATTN || c_mid->type() == DSP_OP_IM2COL_CONVOLUTION_FP16) {
      return -99;
    }
    // c_mid will execute BEFORE the fused sigmoid: verify c_mid neither reads g1/g2/g3 nor overwrites g0/g2/g3.
    if (auto ins = c_mid->inputs()) {
      for (size_t k = 0; k < ins->size(); ++k) {
        if (cmd_io_overlaps(c_mid, false, k, g1T->fd(), g1T->offset(), nBytes) ||
            cmd_io_overlaps(c_mid, false, k, g2T->fd(), g2T->offset(), nBytes) ||
            cmd_io_overlaps(c_mid, false, k, g3T->fd(), g3T->offset(), c4Bytes)) {
          return -99;
        }
      }
    }
    if (auto outs = c_mid->outputs()) {
      for (size_t k = 0; k < outs->size(); ++k) {
        if (cmd_io_overlaps(c_mid, true, k, g0T->fd(), g0T->offset(), c4Bytes) ||
            cmd_io_overlaps(c_mid, true, k, g2T->fd(), g2T->offset(), nBytes) ||
            cmd_io_overlaps(c_mid, true, k, g3T->fd(), g3T->offset(), c4Bytes)) {
          return -99;
        }
      }
    }
  }
  void *sBase = mmap_manager_get_map_local(mmap_manager, g0T->fd());
  void *dBase = mmap_manager_get_map_local(mmap_manager, g3T->fd());
  if (!sBase || !dBase) {
    return 73;
  }
  if (c_mid != nullptr) {
    int mret = execute_parsed_command(mmap_manager, c_mid, profile);
    if (mret != 0) {
      return mret;
    }
  }
  uint8_t           *dstPtr     = (uint8_t *) dBase + g3T->offset();
  const uint8_t     *srcPtr     = (const uint8_t *) sBase + g0T->offset();
  unsigned long long start_time = profile ? HAP_perf_get_time_us() : 0;
  ++g_command_seq;
  hmx_matmulq4fp16_invalidate_act_if_overlap(dstPtr, (size_t) c4Bytes);
  int ret = htp_ops_c64_c1_sigmoid_fp16(dstPtr, srcPtr, M);
  if (ret == 0) {
    if (profile) {
      profile[DSP_OP_UNARY] += (int) (HAP_perf_get_time_us() - start_time);
    }
    consumed = idx1 - i + 1;
  }
  return ret;
}

// Elides TENSOR_CONVERT(NC4HW4->NCHW, area=1, 1 <= C <= 128, FP16) + [optional flat RASTER_BLIT]
// directly feeding TOPKV2_SMALL_FP16(rowSize=C, rows=batch) (e.g. 64- or 86-expert MoE routers).
static int try_execute_fused_tc64_topk(GroupCmdIndex &gidx, int i, int *profile, int &consumed) {
  MmapManager *mmap_manager = gidx.mmap_manager;
  const int    count        = gidx.count;
  if (i + 1 >= count) {
    return -99;
  }
  const DSPCOMMAND::Command *c_tc = gidx.get(i);
  if (c_tc == nullptr || c_tc->type() != DSP_OP_TENSOR_CONVERT) {
    return -99;
  }
  auto tcIns = c_tc->inputs(), tcOuts = c_tc->outputs();
  auto tcPar = c_tc->params();
  if (!tcIns || !tcOuts || !tcPar || tcIns->size() != 1 || tcOuts->size() != 1 || tcPar->size() < 5) {
    return -99;
  }
  const int32_t *tp = tcPar->data();
  const int32_t  T  = tp[0];
  const int32_t  C  = tp[2];
  if (T <= 0 || tp[1] != 1 || C <= 0 || C > 128 || tp[3] != 2 || tp[4] != 0) {
    return -99;
  }
  const int32_t              c4       = (C + 63) / 64;
  const int64_t              inBytes  = (int64_t) T * c4 * 64 * 2;
  const int64_t              outBytes = (int64_t) T * C * 2;
  auto                       tcInT    = tcIns->Get(0);
  auto                       tcOutT   = tcOuts->Get(0);
  int                        idx_tk   = i + 1;
  const DSPCOMMAND::Command *c_blit   = nullptr;
  const DSPCOMMAND::Command *c_next   = gidx.get(idx_tk);
  if (c_next == nullptr) {
    return -99;
  }
  auto feedT = tcOutT;
  if (c_next->type() == DSP_OP_RASTER_BLIT) {
    if (!is_flat_identity_blit(c_next, outBytes) || !same_tensor_loc(c_next->inputs()->Get(0), tcOutT) ||
        idx_tk + 1 >= count) {
      return -99;
    }
    c_blit = c_next;
    feedT  = c_blit->outputs()->Get(0);
    ++idx_tk;
    c_next = gidx.get(idx_tk);
    if (c_next == nullptr) {
      return -99;
    }
  }
  if (c_next->type() != DSP_OP_TOPKV2_SMALL_FP16) {
    return -99;
  }
  auto tkIns = c_next->inputs(), tkOuts = c_next->outputs();
  auto tkPar = c_next->params();
  if (!tkIns || !tkOuts || !tkPar || tkIns->size() < 1 || tkOuts->size() != 2 || tkPar->size() < 3) {
    return -99;
  }
  const int32_t *kp = tkPar->data();
  if (kp[0] != C || kp[1] != T || kp[2] <= 0 || kp[2] > C || !same_tensor_loc(tkIns->Get(0), feedT)) {
    return -99;
  }
  const DSPCOMMAND::Tensor *biasT = tkIns->size() >= 2 ? tkIns->Get(1) : nullptr;
  auto                      valT  = tkOuts->Get(0);
  auto                      idxT  = tkOuts->Get(1);
  if (tcInT->fd() < 0 || valT->fd() < 0 || idxT->fd() < 0) {
    return -99;
  }
  const bool    hasBias   = (biasT != nullptr && biasT->fd() >= 0);
  const int64_t biasBytes = (int64_t) C * 2;
  const int64_t valBytes  = hasBias ? outBytes : ((int64_t) T * kp[2] * 2);
  const int64_t idxBytes  = (int64_t) T * kp[2] * 4;
  if ((hasBias &&
       cmd_range_overlaps(tcOutT->fd(), tcOutT->offset(), outBytes, biasT->fd(), biasT->offset(), biasBytes)) ||
      (c_blit != nullptr && hasBias &&
       cmd_range_overlaps(feedT->fd(), feedT->offset(), outBytes, biasT->fd(), biasT->offset(), biasBytes))) {
    return -99;
  }
  // Optional trailing flat identity RASTER_BLIT reshaping top-k indices [T, K] -> [T*K]:
  // only elide the blit when it is in-place (same_tensor_loc), preserving original idxT
  // writeback whenever candIdxT is a distinct buffer that a later command group could read.
  int  idx_last = idx_tk;
  auto dstIdxT  = idxT;
  if (idx_tk + 1 < count) {
    const DSPCOMMAND::Command *c_iblit = gidx.get(idx_tk + 1);
    if (c_iblit != nullptr && c_iblit->type() == DSP_OP_RASTER_BLIT && is_flat_identity_blit(c_iblit, idxBytes) &&
        same_tensor_loc(c_iblit->inputs()->Get(0), idxT)) {
      auto candIdxT = c_iblit->outputs()->Get(0);
      if (candIdxT->fd() >= 0 && same_tensor_loc(idxT, candIdxT) &&
          !cmd_range_overlaps(candIdxT->fd(), candIdxT->offset(), idxBytes, valT->fd(), valT->offset(), valBytes) &&
          (!hasBias || !cmd_range_overlaps(candIdxT->fd(), candIdxT->offset(), idxBytes, biasT->fd(), biasT->offset(),
                                           biasBytes))) {
        dstIdxT  = candIdxT;
        idx_last = idx_tk + 1;
      }
    }
  }
  const int32_t stageInput =
    (cmd_range_overlaps(valT->fd(), valT->offset(), valBytes, tcInT->fd(), tcInT->offset(), inBytes) ||
     cmd_range_overlaps(dstIdxT->fd(), dstIdxT->offset(), idxBytes, tcInT->fd(), tcInT->offset(), inBytes)) ?
      1 :
      0;
  const bool tcOutCovered = (same_tensor_loc(tcOutT, valT) && valBytes >= outBytes) ||
                            (same_tensor_loc(tcOutT, dstIdxT) && idxBytes >= outBytes);
  if (!tcOutCovered && !is_tensor_dead_after(gidx, idx_last, tcOutT->fd(), tcOutT->offset(), outBytes)) {
    return -99;
  }
  if (c_blit != nullptr) {
    const bool feedCovered = (same_tensor_loc(feedT, valT) && valBytes >= outBytes) ||
                             (same_tensor_loc(feedT, dstIdxT) && idxBytes >= outBytes);
    if (!feedCovered && !is_tensor_dead_after(gidx, idx_last, feedT->fd(), feedT->offset(), outBytes)) {
      return -99;
    }
  }
  void *inBase  = mmap_manager_get_map_local(mmap_manager, tcInT->fd());
  void *valBase = mmap_manager_get_map_local(mmap_manager, valT->fd());
  void *idxBase = mmap_manager_get_map_local(mmap_manager, dstIdxT->fd());
  void *bBase   = hasBias ? mmap_manager_get_map_local(mmap_manager, biasT->fd()) : nullptr;
  if (!inBase || !valBase || !idxBase || (hasBias && !bBase)) {
    return 73;
  }
  uint8_t           *valPtr     = (uint8_t *) valBase + valT->offset();
  uint8_t           *idxPtr     = (uint8_t *) idxBase + dstIdxT->offset();
  const uint8_t     *inPtr      = (const uint8_t *) inBase + tcInT->offset();
  const uint8_t     *bPtr       = hasBias ? ((const uint8_t *) bBase + biasT->offset()) : nullptr;
  unsigned long long start_time = profile ? HAP_perf_get_time_us() : 0;
  ++g_command_seq;
  hmx_matmulq4fp16_invalidate_act_if_overlap(valPtr, (size_t) valBytes);
  hmx_matmulq4fp16_invalidate_act_if_overlap(idxPtr, (size_t) idxBytes);
  int ret = (C == 64 && !stageInput) ?
              htp_ops_topkv2_small_fp16(valPtr, idxPtr, inPtr, bPtr, kp[0], kp[1], kp[2]) :
              htp_ops_topkv2_small_pack64_fp16(valPtr, idxPtr, inPtr, bPtr, kp[0], kp[1], kp[2], stageInput);
  if (ret == -99) {
    return -99;
  }
  if (ret == 0) {
    if (profile) {
      profile[DSP_OP_TOPKV2_SMALL_FP16] += (int) (HAP_perf_get_time_us() - start_time);
    }
    consumed = idx_last - i + 1;
  }
  return ret;
}

static inline bool cmd_uses_hmx_queue_thread(int32_t opType) {
  return opType == DSP_OP_FLASH_ATTN || opType == DSP_OP_IM2COL_CONVOLUTION_FP16;
}

static inline bool cmd_uses_thread0_hmx(int32_t opType) {
  return opType == DSP_OP_MATMUL_Q4A16_BLOCK_FP16 || opType == DSP_OP_MATMUL_Q4A16_BLOCK_GATEUP_FP16 ||
         opType == DSP_OP_MATMUL_Q4A16_FP16 || opType == DSP_OP_INDEXED_LINEAR_FP16 || opType == DSP_OP_LINEAR_ATTN ||
         opType == DSP_OP_FLASH_ATTENTION_BLOCK || opType == DSP_OP_VISION_ATTENTION_FP16 ||
         opType == DSP_OP_VISION_FLASH_ATTENTION_FP16 || opType == DSP_OP_LSTM;
}

struct Q4PrefillCmdInfo {
  int actFd, actOff;
  int wFd, wOff;
  int biasFd, biasOff;
  int outFd, outOff;
  int m, k, n;
  int scaleBlockNum, scaleAsym, weightIsVrmpy;
  int rowStride, rowOffset;
};

static bool extract_q4block_prefill_info(const DSPCOMMAND::Command *cmd, Q4PrefillCmdInfo &out) {
  if (cmd == nullptr || cmd->type() != DSP_OP_MATMUL_Q4A16_BLOCK_FP16) {
    return false;
  }
  auto ins  = cmd->inputs();
  auto outs = cmd->outputs();
  auto par  = cmd->params();
  if (!ins || !outs || !par || ins->size() < 3 || outs->size() < 1 || par->size() < 11) {
    return false;
  }
  const int32_t *p = par->data();
  const int      m = p[0];
  const int      k = p[1];
  const int      n = p[2];
  if (m <= 32 || k <= 0 || (k % 64) != 0 || n <= 0 || p[4] != 1 || p[8] <= 1) {
    return false;
  }
  auto aT = ins->Get(0);
  auto wT = ins->Get(1);
  auto bT = ins->Get(2);
  auto oT = outs->Get(0);
  if (aT->fd() < 0 || wT->fd() < 0 || oT->fd() < 0) {
    return false;
  }
  out.actFd         = aT->fd();
  out.actOff        = aT->offset();
  out.wFd           = wT->fd();
  out.wOff          = wT->offset();
  out.biasFd        = bT->fd();
  out.biasOff       = bT->offset();
  out.outFd         = oT->fd();
  out.outOff        = oT->offset();
  out.m             = m;
  out.k             = k;
  out.n             = n;
  out.scaleBlockNum = p[8];
  out.scaleAsym     = p[9];
  out.weightIsVrmpy = p[10];
  out.rowStride     = par->size() > 11 ? p[11] : m;
  out.rowOffset     = par->size() > 12 ? p[12] : 0;
  return out.rowOffset >= 0;
}

static int try_execute_coalesced_matmul_q4block(GroupCmdIndex &gidx, int i, int *profile, int &consumed) {
  MmapManager               *mmap_manager = gidx.mmap_manager;
  const int                  count        = gidx.count;
  Q4PrefillCmdInfo           infos[HTP_Q4_COALESCED_MAX_SEGS];
  const DSPCOMMAND::Command *c0 = gidx.get(i);
  if (!extract_q4block_prefill_info(c0, infos[0])) {
    return -99;
  }
  const int     minStride = infos[0].rowOffset + infos[0].m;
  const int     effMs     = infos[0].rowStride >= minStride ? infos[0].rowStride : minStride;
  const int64_t actBytes  = (int64_t) ((infos[0].k + 63) / 64) * (int64_t) effMs * 128;
  const int64_t out0B     = (int64_t) ((infos[0].n + 63) / 64) * (int64_t) effMs * 128;
  if (cmd_range_overlaps(infos[0].outFd, infos[0].outOff, out0B, infos[0].actFd, infos[0].actOff, actBytes)) {
    return -99;
  }
  int64_t outBytes[HTP_Q4_COALESCED_MAX_SEGS];
  outBytes[0] = out0B;
  int nseg    = 1;
  int scanIdx = i + 1;
  int deferIdx[2];
  int nDefer = 0;

  auto cmd_conflicts_range = [](const DSPCOMMAND::Command *cmd, bool checkIns, int fd, int off, int64_t bytes) -> bool {
    if (checkIns) {
      if (auto ins = cmd->inputs()) {
        for (size_t m = 0; m < ins->size(); ++m) {
          if (cmd_io_overlaps(cmd, false, m, fd, off, bytes)) {
            return true;
          }
        }
      }
    }
    if (auto outs = cmd->outputs()) {
      for (size_t m = 0; m < outs->size(); ++m) {
        if (cmd_io_overlaps(cmd, true, m, fd, off, bytes)) {
          return true;
        }
      }
    }
    return false;
  };

  while (nseg < HTP_Q4_COALESCED_MAX_SEGS && scanIdx < count) {
    const DSPCOMMAND::Command *cn = gidx.get(scanIdx);
    Q4PrefillCmdInfo           cur;
    if (extract_q4block_prefill_info(cn, cur) && cur.actFd == infos[0].actFd && cur.actOff == infos[0].actOff &&
        cur.m == infos[0].m && cur.k == infos[0].k && cur.scaleBlockNum == infos[0].scaleBlockNum &&
        cur.scaleAsym == infos[0].scaleAsym && cur.weightIsVrmpy == infos[0].weightIsVrmpy &&
        cur.rowStride == infos[0].rowStride && cur.rowOffset == infos[0].rowOffset) {
      const int64_t curOutB = (int64_t) ((cur.n + 63) / 64) * (int64_t) effMs * 128;
      if (cmd_range_overlaps(cur.outFd, cur.outOff, curOutB, infos[0].actFd, infos[0].actOff, actBytes)) {
        break;
      }
      bool ov = false;
      for (int p = 0; p < nseg; ++p) {
        if (cmd_range_overlaps(cur.outFd, cur.outOff, curOutB, infos[p].outFd, infos[p].outOff, outBytes[p])) {
          ov = true;
          break;
        }
      }
      // If we deferred any tiny post-op on an earlier segment's output, ensure this segment's
      // output does not collide with those deferred ops' inputs or outputs.
      for (int d = 0; !ov && d < nDefer; ++d) {
        if (cmd_conflicts_range(gidx.get(deferIdx[d]), true, cur.outFd, cur.outOff, curOutB)) {
          ov = true;
        }
      }
      if (ov) {
        break;
      }
      infos[nseg]    = cur;
      outBytes[nseg] = curOutB;
      ++nseg;
      ++scanIdx;
      continue;
    }
    // Look past up to 2 tiny non-VTCM post-ops (e.g. TENSOR_CONVERT / UNARY_SIGMOID on
    // shared_expert_gate's N=1 output) so shared_expert_gate + router coalesce into one HMX launch.
    if (nDefer == 0 && cn != nullptr && (cn->type() == DSP_OP_UNARY || cn->type() == DSP_OP_TENSOR_CONVERT)) {
      int  peek = scanIdx;
      int  cand[2];
      int  nCand = 0;
      bool ok    = true;
      while (peek < count && nCand < 2) {
        const DSPCOMMAND::Command *pc = gidx.get(peek);
        if (pc == nullptr) {
          ok = false;
          break;
        }
        if (pc->type() == DSP_OP_MATMUL_Q4A16_BLOCK_FP16) {
          break;
        }
        if (pc->type() != DSP_OP_UNARY && pc->type() != DSP_OP_TENSOR_CONVERT) {
          ok = false;
          break;
        }
        // Deferred op must not overwrite shared act or any already-coalesced segment's output.
        if (cmd_conflicts_range(pc, false, infos[0].actFd, infos[0].actOff, actBytes)) {
          ok = false;
          break;
        }
        for (int p = 0; p < nseg && ok; ++p) {
          if (cmd_conflicts_range(pc, false, infos[p].outFd, infos[p].outOff, outBytes[p])) {
            ok = false;
          }
        }
        if (!ok) {
          break;
        }
        cand[nCand++] = peek++;
      }
      Q4PrefillCmdInfo after;
      if (ok && nCand > 0 && peek < count && extract_q4block_prefill_info(gidx.get(peek), after) &&
          after.actFd == infos[0].actFd && after.actOff == infos[0].actOff && after.m == infos[0].m &&
          after.k == infos[0].k && after.scaleBlockNum == infos[0].scaleBlockNum &&
          after.scaleAsym == infos[0].scaleAsym && after.weightIsVrmpy == infos[0].weightIsVrmpy &&
          after.rowStride == infos[0].rowStride && after.rowOffset == infos[0].rowOffset) {
        const int64_t afterOutB = (int64_t) ((after.n + 63) / 64) * (int64_t) effMs * 128;
        bool          conflict =
          cmd_range_overlaps(after.outFd, after.outOff, afterOutB, infos[0].actFd, infos[0].actOff, actBytes);
        for (int p = 0; !conflict && p < nseg; ++p) {
          if (cmd_range_overlaps(after.outFd, after.outOff, afterOutB, infos[p].outFd, infos[p].outOff, outBytes[p])) {
            conflict = true;
          }
        }
        for (int d = 0; !conflict && d < nCand; ++d) {
          if (cmd_conflicts_range(gidx.get(cand[d]), true, after.outFd, after.outOff, afterOutB)) {
            conflict = true;
          }
        }
        if (!conflict) {
          for (int d = 0; d < nCand; ++d) {
            deferIdx[nDefer++] = cand[d];
          }
          infos[nseg]    = after;
          outBytes[nseg] = afterOutB;
          ++nseg;
          scanIdx = peek + 1;
          continue;
        }
      }
    }
    break;
  }
  if (nseg < 2) {
    return -99;
  }

  void *actBase = mmap_manager_get_map_local(mmap_manager, infos[0].actFd);
  if (!actBase) {
    return 73;
  }
  const uint8_t    *actPtr = (const uint8_t *) actBase + infos[0].actOff + (size_t) infos[0].rowOffset * 128;
  HtpQ4CoalescedSeg segs[HTP_Q4_COALESCED_MAX_SEGS];
  const int         icP = (infos[0].k + 31) / 32;
  for (int s = 0; s < nseg; ++s) {
    void *oBase = mmap_manager_get_map_local(mmap_manager, infos[s].outFd);
    void *wBase = mmap_manager_get_map_local(mmap_manager, infos[s].wFd);
    void *bBase = infos[s].biasFd >= 0 ? mmap_manager_get_map_local(mmap_manager, infos[s].biasFd) : nullptr;
    if (!oBase || !wBase || (infos[s].biasFd >= 0 && !bBase)) {
      return 73;
    }
    const int      ocP  = (infos[s].n + 31) / 32;
    const uint8_t *wPtr = (const uint8_t *) wBase + infos[s].wOff;
    segs[s].c           = (uint8_t *) oBase + infos[s].outOff + (size_t) infos[0].rowOffset * 128;
    segs[s].b           = wPtr;
    segs[s].b_scale     = wPtr + (size_t) icP * (size_t) ocP * 512u;
    segs[s].bias        = bBase ? ((const uint8_t *) bBase + infos[s].biasOff) : nullptr;
    segs[s].n           = infos[s].n;
  }

  unsigned long long start_time         = profile ? HAP_perf_get_time_us() : 0;
  const unsigned int vtcmOverflowBefore = htp_vtcm_overflow_count();
  ++g_command_seq;
  int ret = hmx_matmulq4fp16_coalesced(segs, nseg, actPtr, infos[0].m, infos[0].k, effMs, infos[0].scaleBlockNum,
                                       infos[0].scaleAsym, infos[0].weightIsVrmpy);
  if (ret == -99) {
    return -99;
  }
  if (ret == 0 && htp_vtcm_overflow_count() != vtcmOverflowBefore) {
    return kVtcmOverflowStatusBase + DSP_OP_MATMUL_Q4A16_BLOCK_FP16;
  }
  if (ret == 0) {
    if (profile) {
      profile[DSP_OP_MATMUL_Q4A16_BLOCK_FP16] += (int) (HAP_perf_get_time_us() - start_time);
    }
    for (int d = 0; d < nDefer; ++d) {
      ret = execute_parsed_command(mmap_manager, gidx.get(deferIdx[d]), profile);
      if (ret != 0) {
        return ret;
      }
    }
    consumed = scanIdx - i;
  }
  return ret;
}

static int execute_command_group_loop(MmapManager *mmap_manager, const int *commands, int count,
                                      const DSPCOMMAND::SyncGroup *syncGroup, int *profile) {
  hmx_matmulq4fp16_invalidate_act_stage();

  struct GroupHmxHold {
    bool held = false;

    void acquire() {
      if (!held) {
        hmx_manager_enable_execution();
        held = true;
      }
    }

    void release() {
      if (held) {
        hmx_manager_disable_execution();
        held = false;
      }
    }

    ~GroupHmxHold() { release(); }
  } hmxHold;

  if (count <= 0) {
    return 0;
  }
  GroupCmdIndex gidx;
  gidx.init(mmap_manager, commands, count, syncGroup);
  const size_t vtcmTotal = (size_t) vtcm_manager_get_vtcm_size();
  int          i         = 0;
  while (i < count) {
    const DSPCOMMAND::Command *c0 = gidx.get(i);
    if (c0 == nullptr) {
      return 71;
    }
    if (cmd_uses_hmx_queue_thread(c0->type())) {
      hmxHold.release();
    } else if (cmd_uses_thread0_hmx(c0->type())) {
      hmxHold.acquire();
    }
    if (c0->type() == DSP_OP_LINEAR_ATTN && i + 10 < count) {
      int consumed = 0;
      int fret     = try_execute_fused_linear_attn_with_post10(gidx, i, profile, consumed);
      if (fret == 0 && consumed > 0) {
        i += consumed;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
    }
    if (c0->type() == DSP_OP_RASTER_BLIT && i + 9 < count) {
      int consumed = 0;
      int fret     = try_execute_fused_linear_attn_post10(gidx, i, profile, consumed);
      if (fret == 0 && consumed > 0) {
        i += consumed;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
    }
    if (c0->type() == DSP_OP_CAST || c0->type() == DSP_OP_LAYER_NORM_PACKED) {
      int consumed = 0;
      int fret     = try_execute_fused_ln_sigmoid_mul(gidx, i, profile, consumed);
      if (fret == 0 && consumed > 0) {
        i += consumed;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
    }
    if (c0->type() == DSP_OP_UNARY && i + 1 < count) {
      int consumed = 0;
      int fret     = try_execute_fused_sigmoid_mul(gidx, i, vtcmTotal, profile, consumed);
      if (fret == 0 && consumed > 0) {
        i += consumed;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
    }
    if (c0->type() == DSP_OP_TENSOR_CONVERT && i + 1 < count) {
      int consumed = 0;
      int fret     = try_execute_fused_tc64_topk(gidx, i, profile, consumed);
      if (fret == 0 && consumed > 0) {
        i += consumed;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
      fret = try_execute_fused_c64_c1_sigmoid(gidx, i, profile, consumed);
      if (fret == 0 && consumed > 0) {
        i += consumed;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
    }
    if (c0->type() == DSP_OP_BINARY_ELEMENTWISE && i + 1 < count) {
      int consumed = 0;
      int fret     = try_execute_fused_add3_layernorm(gidx, i, vtcmTotal, profile, consumed);
      if (fret == 0 && consumed > 0) {
        i += consumed;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
    }
    if (c0->type() == DSP_OP_ADD_FUSE_LAYERNORM && i + 1 < count) {
      int fret = try_execute_staged_add_layernorm(gidx, i, vtcmTotal, profile);
      if (fret == 0) {
        ++i;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
    }
    if (c0->type() == DSP_OP_INDEXED_LINEAR_FP16 && i + 1 < count) {
      const DSPCOMMAND::Command *c1 = gidx.get(i + 1);
      if (can_fuse_moe_indexed_linear_pair(gidx, i, c0, c1)) {
        int fret = execute_fused_moe_pair(mmap_manager, c0, c1, profile);
        if (fret == 0) {
          i += 2;
          continue;
        }
        if (fret != -99) {
          return fret;
        }
      }
    }
    if (c0->type() == DSP_OP_MATMUL_Q4A16_GEMV_I8 && i + 1 < count) {
      int actFd, actOff, outFd0, outOff0, K, N0, nblk, asym;
      if (extract_gemv_i8_info(c0, actFd, actOff, outFd0, outOff0, K, N0, nblk, asym)) {
        const DSPCOMMAND::Command *members[DSP_GEMV_I8_MAX_SEGMENTS];
        int                        outFds[DSP_GEMV_I8_MAX_SEGMENTS];
        int                        outOffs[DSP_GEMV_I8_MAX_SEGMENTS];
        int                        outNs[DSP_GEMV_I8_MAX_SEGMENTS];
        members[0]              = c0;
        outFds[0]               = outFd0;
        outOffs[0]              = outOff0;
        outNs[0]                = N0;
        int          nmem       = 1;
        int          totalNp    = N0 / 32;
        const size_t perNp      = (size_t) 512 * (K / 32) + (size_t) nblk * 128;
        const size_t asymBytes  = asym ? (size_t) nblk * 128 + (((size_t) (32 + nblk) * 4 + 127) & ~(size_t) 127) : 0;
        const size_t fixedBytes = (size_t) K + (size_t) (K / 4) * 128 + asymBytes + 4096;
        while (nmem < DSP_GEMV_I8_MAX_SEGMENTS && i + nmem < count) {
          const DSPCOMMAND::Command *cn = gidx.get(i + nmem);
          int                        aFd, aOff, oFd, oOff, cK, cN, cNblk, cAsym;
          if (!extract_gemv_i8_info(cn, aFd, aOff, oFd, oOff, cK, cN, cNblk, cAsym) || aFd != actFd || aOff != actOff ||
              cK != K || cNblk != nblk || cAsym != asym) {
            break;
          }
          const int newNp = totalNp + cN / 32;
          if (fixedBytes + (size_t) newNp * perNp > vtcmTotal) {
            break;
          }
          bool overlap = false;
          for (int p = 0; p < nmem; ++p) {
            if (cmd_range_overlaps(oFd, oOff, (int64_t) cN * 2, outFds[p], outOffs[p], (int64_t) outNs[p] * 2)) {
              overlap = true;
              break;
            }
          }
          if (overlap) {
            break;
          }
          members[nmem] = cn;
          outFds[nmem]  = oFd;
          outOffs[nmem] = oOff;
          outNs[nmem]   = cN;
          totalNp       = newNp;
          ++nmem;
        }
        // Check Q -> K -> RoPE -> V pattern: coalesce V into Q+K and run RoPE immediately after.
        const DSPCOMMAND::Command *deferredRope = nullptr;
        if (nmem == 2 && i + 3 < count && nmem < DSP_GEMV_I8_MAX_SEGMENTS) {
          const DSPCOMMAND::Command *cRope = gidx.get(i + 2);
          const DSPCOMMAND::Command *cV    = gidx.get(i + 3);
          int                        vActFd, vActOff, vOutFd, vOutOff, vK, vN, vNblk, vAsym;
          if (extract_gemv_i8_info(cV, vActFd, vActOff, vOutFd, vOutOff, vK, vN, vNblk, vAsym) && vActFd == actFd &&
              vActOff == actOff && vK == K && vNblk == nblk && vAsym == asym &&
              fixedBytes + (size_t) (totalNp + vN / 32) * perNp <= vtcmTotal &&
              !cmd_range_overlaps(vOutFd, vOutOff, (int64_t) vN * 2, outFds[0], outOffs[0], (int64_t) outNs[0] * 2) &&
              !cmd_range_overlaps(vOutFd, vOutOff, (int64_t) vN * 2, outFds[1], outOffs[1], (int64_t) outNs[1] * 2) &&
              rope_cmd_independent_of(cRope, actFd, actOff, (int64_t) K * 2, vOutFd, vOutOff, (int64_t) vN * 2)) {
            members[2]   = cV;
            nmem         = 3;
            deferredRope = cRope;
          }
        }
        if (nmem >= 2) {
          int ret = execute_coalesced_gemv_i8(mmap_manager, members, nmem, K, nblk, asym, profile);
          if (ret != 0) {
            return ret;
          }
          if (deferredRope != nullptr) {
            ret = execute_parsed_command(mmap_manager, deferredRope, profile);
            if (ret != 0) {
              return ret;
            }
            i += 4;
          } else {
            i += nmem;
          }
          continue;
        }
      }
    }
    if (c0->type() == DSP_OP_MATMUL_Q4A16_BLOCK_FP16 && i + 1 < count) {
      int consumed = 0;
      int fret     = try_execute_coalesced_matmul_q4block(gidx, i, profile, consumed);
      if (fret == 0 && consumed > 0) {
        i += consumed;
        continue;
      }
      if (fret != -99) {
        return fret;
      }
    }
    int ret = execute_parsed_command(mmap_manager, c0, profile);
    if (ret != 0) {
      return ret;
    }
    ++i;
  }
  return 0;
}

class LocalVtcmGuard {
public:
  explicit LocalVtcmGuard(int commandCount) {
    if (commandCount <= 0) {
      return;
    }
    power_exec_enter();
    mEntered = true;
    if (vtcm_manager_is_acquired()) {
      return;
    }
    mStatus = vtcm_manager_acquire();
  }

  ~LocalVtcmGuard() {
    if (!mEntered) {
      return;
    }
    const bool needRelease = vtcm_manager_needs_release() || !power_is_acquired();
    power_exec_exit_release_vtcm(needRelease ? 1 : 0);
  }

  int status() const { return mStatus; }
private:
  int  mStatus  = AEE_SUCCESS;
  bool mEntered = false;
};

AEEResult htp_ops_execute_command_group(remote_handle64 handle, int32 groupFd, int32 groupOffset, int32 count,
                                        int32 syncGroupFd, int32 syncGroupOffset, int32 syncGroupSize) {
  if (handle == 0 || handle == (remote_handle64) -1) {
    return AEE_EBADSTATE;
  }
  if (count < 0 || count > 4096) {
    return AEE_EBADPARM;
  }
  LocalVtcmGuard vtcmGuard(count);
  if (vtcmGuard.status() != AEE_SUCCESS) {
    return vtcmGuard.status();
  }
  MmapManager *mmap_manager = mmap_manager_init_local();
  if (mmap_manager == nullptr) {
    return -1;
  }

  void *group_base = NULL;
  if ((group_base = mmap_manager_get_map_local(mmap_manager, groupFd)) == NULL) {
    mmap_manager_destroy_local(mmap_manager);
    return -1;
  }
  uint8_t *group_ptr = (uint8_t *) group_base + groupOffset;

  size_t group_size = 8u + (size_t) count * (size_t) kCommandEntrySize * sizeof(int);
  qurt_mem_cache_clean((qurt_addr_t) group_ptr, group_size, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);

  int *commands = (int *) (group_ptr + 8);

  if (syncGroupFd >= 0 && syncGroupSize > 0) {
    sync_group_tensors(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize, true);
  }

  ++g_command_seq;
  const DSPCOMMAND::SyncGroup *syncGroup =
    get_sync_group_ptr(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize);
  int ret = execute_command_group_loop(mmap_manager, commands, count, syncGroup, nullptr);

  if (syncGroupFd >= 0 && syncGroupSize > 0) {
    sync_group_tensors(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize, false);
  }

  mmap_manager_destroy_local(mmap_manager);
  return ret;
}

AEEResult htp_ops_execute_command_group_profile(remote_handle64 handle, int32 groupFd, int32 groupOffset, int32 count,
                                                int32 syncGroupFd, int32 syncGroupOffset, int32 syncGroupSize,
                                                int32 profileFd, int32 profileOffset, int32 profileSize) {
  if (handle == 0 || handle == (remote_handle64) -1) {
    return AEE_EBADSTATE;
  }
  if (count < 0 || count > 4096) {
    return AEE_EBADPARM;
  }
  LocalVtcmGuard vtcmGuard(count);
  if (vtcmGuard.status() != AEE_SUCCESS) {
    return vtcmGuard.status();
  }
  MmapManager *mmap_manager = mmap_manager_init_local();
  if (mmap_manager == nullptr) {
    return -1;
  }

  void *group_base = NULL;
  if ((group_base = mmap_manager_get_map_local(mmap_manager, groupFd)) == NULL) {
    mmap_manager_destroy_local(mmap_manager);
    return -1;
  }
  uint8_t *group_ptr = (uint8_t *) group_base + groupOffset;

  size_t group_size = 8u + (size_t) count * (size_t) kCommandEntrySize * sizeof(int);
  qurt_mem_cache_clean((qurt_addr_t) group_ptr, group_size, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);

  int *commands = (int *) (group_ptr + 8);

  // Group-level breakdown into profile[146..149]: total wall, pre-sync cache ops, command loop,
  // post-sync cache ops. The host prints them next to the per-op slots.
  const unsigned long long t_group0 = HAP_perf_get_time_us();
  if (syncGroupFd >= 0 && syncGroupSize > 0) {
    sync_group_tensors(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize, true);
  }
  const unsigned long long t_sync_in = HAP_perf_get_time_us();

  int *profile = NULL;
  if (profileFd >= 0 && profileSize >= 256 * (int) sizeof(int)) {
    void *profile_base = mmap_manager_get_map_local(mmap_manager, profileFd);
    if (profile_base) {
      profile = (int *) ((uint8_t *) profile_base + profileOffset);
      qurt_mem_cache_clean((qurt_addr_t) profile, profileSize, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }
  }

  ++g_command_seq;
  const DSPCOMMAND::SyncGroup *syncGroup =
    get_sync_group_ptr(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize);
  int                      ret    = execute_command_group_loop(mmap_manager, commands, count, syncGroup, profile);
  const unsigned long long t_cmds = HAP_perf_get_time_us();

  if (syncGroupFd >= 0 && syncGroupSize > 0) {
    sync_group_tensors(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize, false);
  }
  const unsigned long long t_sync_out = HAP_perf_get_time_us();

  if (profile != NULL) {
    profile[146] += (int) (t_sync_out - t_group0);
    profile[147] += (int) (t_sync_in - t_group0);
    profile[148] += (int) (t_cmds - t_sync_in);
    profile[149] += (int) (t_sync_out - t_cmds);
    qurt_mem_cache_clean((qurt_addr_t) profile, profileSize, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
  }

  mmap_manager_destroy_local(mmap_manager);
  return ret;
}

}  // extern "C"
