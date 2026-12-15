#include <HAP_mem.h>
#include <hexagon_types.h>
#include <qurt_memory.h>
#include <stddef.h>
#include <stdint.h>

#include "dsp/int8_cnn.h"
#include "dsp/mmap_mgr.h"
#include "dsp/ops.h"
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

extern AEEResult htp_ops_scale(uint8_t* dst, uint8_t* src, uint8_t* scaleBias, int32_t plane, int32_t cPack,
                               int32_t hasBias);

extern AEEResult htp_ops_rope(uint8_t *qOut, uint8_t *qIn, uint8_t *kOut, uint8_t *kIn, uint8_t *cEven, uint8_t *cOdd,
                              uint8_t *sEven, uint8_t *sOdd, int32 batch_seq, int32 numHead, int32 kvnumHead,
                              int32 headDim, int32 ropeDim, int32 inputC4);

extern AEEResult htp_ops_rope_fuse_layernorm(uint8_t *qOut, uint8_t *qIn, uint8_t *kOut, uint8_t *kIn, uint8_t *cEven,
                                             uint8_t *cOdd, uint8_t *sEven, uint8_t *sOdd, uint8_t *qGamma,
                                             uint8_t *kGamma, int32 batch_seq, int32 numHead, int32 kvnumHead,
                                             int32 headDim, int32 ropeDim, float qEps, float kEps, int32 qRmsNorm,
                                             int32 kRmsNorm, int32 inputC4);

extern AEEResult htp_ops_add_fuse_layernorm(uint8_t* dst, uint8_t* addOut, uint8_t* src0, uint8_t* src1, uint8_t* gamma, uint8_t* beta, int32 batch, int32 channels, float epsilon, int32 rmsNorm);

extern AEEResult htp_ops_flash_attn(uint8_t *o, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *mask, uint8_t *workspace,
                                    uint8_t *pastK, uint8_t *pastV, int32 qo_len, int32 seq_current, int32 seq_add,
                                    int32 n_heads, int32 n_kv_heads, int32 head_dim, float scale, int32 mask_stride,
                                    int32 max_kv_len, int32 value_c4, int32 workspace_kv);
extern AEEResult htp_ops_flash_attn_pages(uint8_t *o, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *mask,
                                          uint8_t *workspace, uint8_t **pastKPages, uint8_t **pastVPages, int32 qo_len,
                                          int32 seq_current, int32 seq_add, int32 n_heads, int32 n_kv_heads,
                                          int32 head_dim, float scale, int32 mask_stride, int32 max_kv_len,
                                          int32 page_count, int32 page_size, int32 value_c4, int32 workspace_kv);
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
extern "C" AEEResult htp_ops_gated_rms_norm(const DSPGatedRMSNormParam *p, const uint8_t *x, const uint8_t *z,
                                            const uint8_t *gamma, const uint8_t *beta, uint8_t *out);
extern "C" AEEResult htp_ops_linear_attention(const DSPLinearAttnParam *p, const uint8_t *qkv, const uint8_t *in1,
                                              const uint8_t *in2, const uint8_t *conv_w, const uint8_t *gate_const,
                                              uint8_t *out, uint8_t *conv_state, uint8_t *rnn_state, uint8_t *conv_out);
extern AEEResult htp_ops_topkv2_k1_fp16(uint8_t* values, uint8_t* indices, uint8_t* input, int32 rowSize, int32 rows);
extern AEEResult htp_ops_topkv2_fp16(uint8_t* values, uint8_t* indices, uint8_t* input, int32_t rowSize, int32_t rows,
                                     int32_t k);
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
            const int nmem   = params && params->size() >= 12 + DSP_GEMV_I8_MAX_SEGMENTS ? intParams[11] : 0;
            const int gateUp = nmem > 0 ? intParams[10] : 0;
            if (nmem < 1 || nmem > DSP_GEMV_I8_MAX_SEGMENTS || (int) inputs->size() != 1 + 2 * nmem ||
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
            int32_t regionCount = intParams[0];
            int32_t bytes = intParams[1];
            int32_t src_number = intParams[2];
            uint8_t* regionPtr = (uint8_t*)&intParams[3];

            uint8_t* src_ptrs[10] = {NULL};
            for (int i = 0; i < src_number && i < 10; i++) {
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
                                               page_count, page_size, value_c4, workspace_kv);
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
                                               page_count, page_size, value_c4, workspace_kv);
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

    return ret;
}

// A VTCM overflow is reported as this base plus the DSPOpType that overflowed, so the host's
// "execute_command_group failed with code N" names the op instead of just saying out-of-memory.
static constexpr int kVtcmOverflowStatusBase = 0x5000;

static int execute_single_command(MmapManager* mmap_manager, int32 cmdFd, int32 cmdOffset, int32 cmdSize, int32 dirty, int* profile = nullptr) {
    void* cmd_base = NULL;
    if ((cmd_base = mmap_manager_get_map_local(mmap_manager, cmdFd)) == NULL) {
        FARF(ERROR, "execute_single_command: mmap failed for cmdFd %d", cmdFd);
        return 71;
    }

    uint8_t* cmd_ptr = (uint8_t*)cmd_base + cmdOffset;

    if (dirty) {
        qurt_mem_cache_clean((qurt_addr_t)cmd_ptr, cmdSize, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }

    const DSPCOMMAND::Command* command = flatbuffers::GetRoot<DSPCOMMAND::Command>(cmd_ptr);
    if (command == nullptr) {
        FARF(ERROR, "execute_single_command: Failed to parse FlatBuffers Command");
        return 72;
    }
    unsigned long long start_time = 0;
    if (profile) {
        start_time = HAP_perf_get_time_us();
    }

    const unsigned int vtcmOverflowBefore = htp_vtcm_overflow_count();
    int ret = htp_execute_command(mmap_manager, command);
    if (ret == 0 && htp_vtcm_overflow_count() != vtcmOverflowBefore) {
      // vtcm_seq_alloc clamped a request back into VTCM, so this op's buffers alias each other and
      // its output is garbage. Report the op type in the code: the host only prints the return value,
      // and FARF does not reach logcat on every arch.
      FARF(ERROR, "[HTP] op %d overflowed VTCM by %u bytes", (int) command->type(), htp_vtcm_overflow_worst_bytes());
      return kVtcmOverflowStatusBase + (int) command->type();
    }

    if (profile) {
        unsigned long long end_time = HAP_perf_get_time_us();
        int opType = command->type();
        profile[opType] += (int)(end_time - start_time);
#if HTP_MM_PHASE_PROFILE
        // HMX prefill phase breakdown into spare slots 200..231: 200..212 plus 224 and 228..231 are
        // microseconds, the rest are traffic / shape counters (see getDSPOpName). 229..231 (pre-loop
        // submits, next-panel submits, allocation) share their slots with the LA profiler, whose names the
        // host prints for them; the two profilers are never enabled together.
        extern unsigned long long g_mm_phase_us[32];
        for (int _p = 0; _p < 32; ++_p) {
          profile[200 + _p] = (int) g_mm_phase_us[_p];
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

static constexpr int kMaxCommandSize = 4096;
static constexpr int kCommandEntrySize = 3;

static bool command_is_dirty(const int* commands, int index) {
    return commands[index * kCommandEntrySize + 2] <= 0;
}

static int command_size(const int* commands, int index) {
    const int size = commands[index * kCommandEntrySize + 2];
    return size == 0 ? kMaxCommandSize : (size < 0 ? -size : size);
}

class LocalVtcmGuard {
public:
    explicit LocalVtcmGuard(int commandCount) {
        if (commandCount <= 0 || vtcm_manager_is_acquired()) {
            return;
        }
        mStatus = vtcm_manager_acquire();
        mAcquired = (mStatus == AEE_SUCCESS);
    }
    ~LocalVtcmGuard() {
        if (mAcquired) {
            vtcm_manager_release();
        }
    }
    int status() const {
        return mStatus;
    }
private:
    int mStatus = AEE_SUCCESS;
    bool mAcquired = false;
};

AEEResult htp_ops_execute_command_group(remote_handle64 handle, int32 groupFd, int32 groupOffset, int32 count, int32 syncGroupFd, int32 syncGroupOffset, int32 syncGroupSize) {
    if (handle == 0 || handle == (remote_handle64)-1) {
        return AEE_EBADSTATE;
    }
    LocalVtcmGuard vtcmGuard(count);
    if (vtcmGuard.status() != AEE_SUCCESS) {
        return vtcmGuard.status();
    }
    MmapManager* mmap_manager = mmap_manager_init_local();
    if (mmap_manager == nullptr) {
        return -1;
    }

    void* group_base = NULL;
    if ((group_base = mmap_manager_get_map_local(mmap_manager, groupFd)) == NULL) {
        mmap_manager_destroy_local(mmap_manager);
        return -1;
    }
    uint8_t* group_ptr = (uint8_t*)group_base + groupOffset;

    int group_size = 8 + count * kCommandEntrySize * (int)sizeof(int);
    qurt_mem_cache_clean((qurt_addr_t)group_ptr, group_size, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);

    int* commands = (int*)(group_ptr + 8);

    if (syncGroupFd >= 0 && syncGroupSize > 0) {
        sync_group_tensors(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize, true);
    }

    int ret = 0;
    for (int i = 0; i < count; i++) {
        ret = execute_single_command(mmap_manager, commands[i * kCommandEntrySize],
                                     commands[i * kCommandEntrySize + 1],
                                     command_size(commands, i), command_is_dirty(commands, i));
        if (ret != 0) break;
    }

    if (syncGroupFd >= 0 && syncGroupSize > 0) {
        sync_group_tensors(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize, false);
    }

    mmap_manager_destroy_local(mmap_manager);
    return ret;
}

AEEResult htp_ops_execute_command_group_profile(remote_handle64 handle, int32 groupFd, int32 groupOffset, int32 count, int32 syncGroupFd, int32 syncGroupOffset, int32 syncGroupSize, int32 profileFd, int32 profileOffset, int32 profileSize) {
    if (handle == 0 || handle == (remote_handle64)-1) {
        return AEE_EBADSTATE;
    }
    LocalVtcmGuard vtcmGuard(count);
    if (vtcmGuard.status() != AEE_SUCCESS) {
        return vtcmGuard.status();
    }
    MmapManager* mmap_manager = mmap_manager_init_local();
    if (mmap_manager == nullptr) {
        return -1;
    }

    void* group_base = NULL;
    if ((group_base = mmap_manager_get_map_local(mmap_manager, groupFd)) == NULL) {
        mmap_manager_destroy_local(mmap_manager);
        return -1;
    }
    uint8_t* group_ptr = (uint8_t*)group_base + groupOffset;

    int group_size = 8 + count * kCommandEntrySize * (int)sizeof(int);
    qurt_mem_cache_clean((qurt_addr_t)group_ptr, group_size, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);

    int* commands = (int*)(group_ptr + 8);

    // Group-level breakdown into profile[146..149]: total wall, pre-sync cache ops, command loop,
    // post-sync cache ops. The host prints them next to the per-op slots.
    const unsigned long long t_group0 = HAP_perf_get_time_us();
    if (syncGroupFd >= 0 && syncGroupSize > 0) {
        sync_group_tensors(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize, true);
    }
    const unsigned long long t_sync_in = HAP_perf_get_time_us();

    int* profile = NULL;
    if (profileFd >= 0) {
        void* profile_base = mmap_manager_get_map_local(mmap_manager, profileFd);
        if (profile_base) {
            profile = (int*)((uint8_t*)profile_base + profileOffset);
            qurt_mem_cache_clean((qurt_addr_t)profile, profileSize, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        }
    }

    int ret = 0;
    for (int i = 0; i < count; i++) {
        ret = execute_single_command(mmap_manager, commands[i * kCommandEntrySize],
                                     commands[i * kCommandEntrySize + 1],
                                     command_size(commands, i), command_is_dirty(commands, i), profile);
        if (ret != 0) break;
    }
    const unsigned long long t_cmds = HAP_perf_get_time_us();

    if (syncGroupFd >= 0 && syncGroupSize > 0) {
        sync_group_tensors(mmap_manager, syncGroupFd, syncGroupOffset, syncGroupSize, false);
    }
    const unsigned long long t_sync_out = HAP_perf_get_time_us();

    if (profile != NULL) {
        profile[146] += (int)(t_sync_out - t_group0);
        profile[147] += (int)(t_sync_in - t_group0);
        profile[148] += (int)(t_cmds - t_sync_in);
        profile[149] += (int)(t_sync_out - t_cmds);
        qurt_mem_cache_clean((qurt_addr_t)profile, profileSize, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    }

    mmap_manager_destroy_local(mmap_manager);
    return ret;
}

}  // extern "C"
