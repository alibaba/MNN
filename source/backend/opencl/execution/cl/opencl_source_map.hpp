#include <map> 
#include <string> 
#include <vector> 
namespace MNN { 
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* argmax_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* attention_flash_decode_partial_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* attention_flash_decode_reduce_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* attention_flash_prefill_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* attention_kv_rearrange_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* attention_long_layout_buf;
#endif
extern const char* binary;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* binary_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
extern const char* binary_subgroup_buf;
#endif
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* buffer_convert_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* buffer_convert_filter_buf;
#endif
extern const char* buffer_convert_quant;
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
extern const char* buffer_convert_subgroup_buf;
#endif
#endif
extern const char* buffer_to_image;
extern const char* cast;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* cast_buf;
#endif
extern const char* conv_2d;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* conv_2d_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
extern const char* conv_2d_c16_subgroup_buf;
#endif
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
extern const char* conv_2d_c1_subgroup_buf;
#endif
#endif
extern const char* conv_2d_int;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* conv_2d_int_buf;
#endif
extern const char* copy_buffer_to_image2d;
extern const char* deconv_2d;
extern const char* depthwise_conv2d;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* depthwise_conv2d_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
extern const char* depthwise_conv2d_subgroup_buf;
#endif
#endif
extern const char* depthwise_deconv2d;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* fused_proj_gemv_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gated_rms_norm_buf;
#endif
extern const char* gemm;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gemm_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gemm_conv1x1_int4_b4_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gemm_conv1x1_int4_b8_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gemm_conv1x1_int8_b4_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gemm_conv1x1_int8_b8_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gemm_conv1x1_inverse_quant_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gemm_conv1x1_layout_buf;
#endif
extern const char* gemm_int;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* gemv_conv1x1_buf;
#endif
extern const char* glmem_convert;
extern const char* grid_sample;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* grid_sample_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* groupnorm_buf;
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
extern const char* hyper_connection;
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* indexed_linear_buf;
#endif
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* input_transe_buf;
#endif
extern const char* interp;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* interp_buf;
#endif
extern const char* layernorm;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* layernorm_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* linear_attention_buf;
#endif
extern const char* loop;
extern const char* matmul;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* matmul_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* matmul_local_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* matmul_params_buf;
#endif
extern const char* nearest;
extern const char* pooling;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* pooling_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
extern const char* pooling_subgroup_buf;
#endif
#endif
extern const char* range;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* range_buf;
#endif
extern const char* raster;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* raster_buf;
#endif
extern const char* reduction;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* reduction_buf;
#endif
extern const char* roi_pooling;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* rope_buf;
#endif
extern const char* scale;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* scale_buf;
#endif
extern const char* select;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* select_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* self_attention_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* shared_gather_buf;
#endif
extern const char* softmax;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* softmax_buf;
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* sparse_attention_buf;
#endif
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* sparse_attention_indexer_buf;
#endif
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* splitgelu_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* strassen_binary_buf;
#endif
extern const char* topkv2;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* topkv2_buf;
#endif
extern const char* unary;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* unary_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
extern const char* unary_subgroup_buf;
#endif
#endif
extern const char* winogradTransformDest2_3_1;
extern const char* winogradTransformDest2_5_1;
extern const char* winogradTransformSource2_3_1;
extern const char* winogradTransformSource2_5_1;
#ifndef MNN_OPENCL_BUFFER_CLOSED
extern const char* winogradTransform_buf;
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
extern const char* winogradTransform_subgroup_buf;
#endif
#endif
const std::map<std::string, const char*> OpenCLProgramMap = 
 { 
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "argmax_buf", argmax_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "attention_flash_decode_partial_buf", attention_flash_decode_partial_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "attention_flash_decode_reduce_buf", attention_flash_decode_reduce_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "attention_flash_prefill_buf", attention_flash_prefill_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "attention_kv_rearrange_buf", attention_kv_rearrange_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "attention_long_layout_buf", attention_long_layout_buf },
#endif
  { "binary", binary },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "binary_buf", binary_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
  { "binary_subgroup_buf", binary_subgroup_buf },
#endif
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "buffer_convert_buf", buffer_convert_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "buffer_convert_filter_buf", buffer_convert_filter_buf },
#endif
  { "buffer_convert_quant", buffer_convert_quant },
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
  { "buffer_convert_subgroup_buf", buffer_convert_subgroup_buf },
#endif
#endif
  { "buffer_to_image", buffer_to_image },
  { "cast", cast },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "cast_buf", cast_buf },
#endif
  { "conv_2d", conv_2d },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "conv_2d_buf", conv_2d_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
  { "conv_2d_c16_subgroup_buf", conv_2d_c16_subgroup_buf },
#endif
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
  { "conv_2d_c1_subgroup_buf", conv_2d_c1_subgroup_buf },
#endif
#endif
  { "conv_2d_int", conv_2d_int },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "conv_2d_int_buf", conv_2d_int_buf },
#endif
  { "copy_buffer_to_image2d", copy_buffer_to_image2d },
  { "deconv_2d", deconv_2d },
  { "depthwise_conv2d", depthwise_conv2d },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "depthwise_conv2d_buf", depthwise_conv2d_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
  { "depthwise_conv2d_subgroup_buf", depthwise_conv2d_subgroup_buf },
#endif
#endif
  { "depthwise_deconv2d", depthwise_deconv2d },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "fused_proj_gemv_buf", fused_proj_gemv_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gated_rms_norm_buf", gated_rms_norm_buf },
#endif
  { "gemm", gemm },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gemm_buf", gemm_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gemm_conv1x1_int4_b4_buf", gemm_conv1x1_int4_b4_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gemm_conv1x1_int4_b8_buf", gemm_conv1x1_int4_b8_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gemm_conv1x1_int8_b4_buf", gemm_conv1x1_int8_b4_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gemm_conv1x1_int8_b8_buf", gemm_conv1x1_int8_b8_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gemm_conv1x1_inverse_quant_buf", gemm_conv1x1_inverse_quant_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gemm_conv1x1_layout_buf", gemm_conv1x1_layout_buf },
#endif
  { "gemm_int", gemm_int },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "gemv_conv1x1_buf", gemv_conv1x1_buf },
#endif
  { "glmem_convert", glmem_convert },
  { "grid_sample", grid_sample },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "grid_sample_buf", grid_sample_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "groupnorm_buf", groupnorm_buf },
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
  { "hyper_connection", hyper_connection },
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "indexed_linear_buf", indexed_linear_buf },
#endif
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "input_transe_buf", input_transe_buf },
#endif
  { "interp", interp },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "interp_buf", interp_buf },
#endif
  { "layernorm", layernorm },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "layernorm_buf", layernorm_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "linear_attention_buf", linear_attention_buf },
#endif
  { "loop", loop },
  { "matmul", matmul },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "matmul_buf", matmul_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "matmul_local_buf", matmul_local_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "matmul_params_buf", matmul_params_buf },
#endif
  { "nearest", nearest },
  { "pooling", pooling },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "pooling_buf", pooling_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
  { "pooling_subgroup_buf", pooling_subgroup_buf },
#endif
#endif
  { "range", range },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "range_buf", range_buf },
#endif
  { "raster", raster },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "raster_buf", raster_buf },
#endif
  { "reduction", reduction },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "reduction_buf", reduction_buf },
#endif
  { "roi_pooling", roi_pooling },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "rope_buf", rope_buf },
#endif
  { "scale", scale },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "scale_buf", scale_buf },
#endif
  { "select", select },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "select_buf", select_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "self_attention_buf", self_attention_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "shared_gather_buf", shared_gather_buf },
#endif
  { "softmax", softmax },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "softmax_buf", softmax_buf },
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "sparse_attention_buf", sparse_attention_buf },
#endif
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "sparse_attention_indexer_buf", sparse_attention_indexer_buf },
#endif
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "splitgelu_buf", splitgelu_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "strassen_binary_buf", strassen_binary_buf },
#endif
  { "topkv2", topkv2 },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "topkv2_buf", topkv2_buf },
#endif
  { "unary", unary },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "unary_buf", unary_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
  { "unary_subgroup_buf", unary_subgroup_buf },
#endif
#endif
  { "winogradTransformDest2_3_1", winogradTransformDest2_3_1 },
  { "winogradTransformDest2_5_1", winogradTransformDest2_5_1 },
  { "winogradTransformSource2_3_1", winogradTransformSource2_3_1 },
  { "winogradTransformSource2_5_1", winogradTransformSource2_5_1 },
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "winogradTransform_buf", winogradTransform_buf },
#endif
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifdef MNN_SUPPORT_INTEL_SUBGROUP
  { "winogradTransform_subgroup_buf", winogradTransform_subgroup_buf },
#endif
#endif
};
}
const std::map<std::string, std::string> OpenCLProgramMd5Map = 
 { 
  { "argmax_buf", "b2f13c1b92aafe0b18cbeaf9a9cd62c8" },
  { "attention_flash_decode_partial_buf", "8411b6840e4e2944f324fc785508f14a" },
  { "attention_flash_decode_reduce_buf", "ee5863a2929f49be765aa9eb74e48b94" },
  { "attention_flash_prefill_buf", "d46f704c87eb54f0ed3e4dcc58d73114" },
  { "attention_kv_rearrange_buf", "d48136f22d46cf724db3b66a4de6371d" },
  { "attention_long_layout_buf", "f21607f18ed0773ca7487b2db1e7a22c" },
  { "binary", "d32eead23c1a492c12a35a3b7c94dc18" },
  { "binary_buf", "4ec08b49515179a483a7afb4edf736d8" },
  { "binary_subgroup_buf", "8444f988543cd4a4d9b124442f02f999" },
  { "buffer_convert_buf", "3669c88712290812cf8305f65879c97c" },
  { "buffer_convert_filter_buf", "18c54b82937c64b1ad0a03ad1f7c4e94" },
  { "buffer_convert_quant", "283e551da4b8123a211c39fa083a5dcd" },
  { "buffer_convert_subgroup_buf", "d968b717e537464a7fa08e742c9a0319" },
  { "buffer_to_image", "bad95040692206db84b5a1bcc0b6f248" },
  { "cast", "129055345fd1d576eb398635c81701ab" },
  { "cast_buf", "f39e5c1ca2fa4b39eac2af1c7934ba85" },
  { "conv_2d", "7b7d05b90b1427c4f23946708dfbcfdd" },
  { "conv_2d_buf", "973a0e7ac86cf93d3889f926dd3621b8" },
  { "conv_2d_c16_subgroup_buf", "81f9027f323b6890d08d49dab10a15e4" },
  { "conv_2d_c1_subgroup_buf", "04a28a410c79fa6917827d16e189f322" },
  { "conv_2d_int", "b8572aab896fe18b701d8ae1c0cc6ff8" },
  { "conv_2d_int_buf", "07508b89eac7049163d7589a2ecc45c9" },
  { "copy_buffer_to_image2d", "a72ed287711f9bb78a2cfa9726a1fa92" },
  { "deconv_2d", "287f563ddb48cfa1f282f50ce1bb34c2" },
  { "depthwise_conv2d", "a23dd590e0bdcdd60987e8bab5ed529f" },
  { "depthwise_conv2d_buf", "d1c201a09afccebe794d50027acabdc1" },
  { "depthwise_conv2d_subgroup_buf", "3e37457e72b7e629655aa04bd03e559e" },
  { "depthwise_deconv2d", "810f69205dede9b38e4858aad621fa71" },
  { "fused_proj_gemv_buf", "5554743adf3693f1157f2eb7aba71942" },
  { "gated_rms_norm_buf", "1886377f059c2e18d14919eaa84f6b0b" },
  { "gemm", "5729018147348682e02762ed5ec14d0c" },
  { "gemm_buf", "16f8888d4681b95b553d5f1f8f303436" },
  { "gemm_conv1x1_int4_b4_buf", "b3e7ba464769746d375a4041b4e71b6c" },
  { "gemm_conv1x1_int4_b8_buf", "23d0d14ece2a4a5d32bac1ef83fd718e" },
  { "gemm_conv1x1_int8_b4_buf", "d88c8970d79335d2d22ed6c0871eb0c6" },
  { "gemm_conv1x1_int8_b8_buf", "278fe8a2a04dda13dae8d91b9ecf977b" },
  { "gemm_conv1x1_inverse_quant_buf", "67b312b4710634c005ce4bd5db747c58" },
  { "gemm_conv1x1_layout_buf", "c5a4e1a71876be66216033eebba63f2d" },
  { "gemm_int", "ac185893a5325673838b247d102cb718" },
  { "gemv_conv1x1_buf", "e5152c7ffc837ed70418fd4360473c3f" },
  { "glmem_convert", "ee4866b2d889824e48d58fa3a78795d4" },
  { "grid_sample", "0e08897ea35a57c04b834b2a83be8383" },
  { "grid_sample_buf", "8b4bd3d6f9154b6dc6fafac3fce1c11e" },
  { "groupnorm_buf", "7f4b041b77ba98165ab624d94444f327" },
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
  { "hyper_connection", "370446ab5fd839ae75814d772c0c7219" },
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "indexed_linear_buf", "9323ef96480e69c905b8a305a187e7a5" },
#endif
#endif
  { "input_transe_buf", "c80482cd531add8582edc242bcbfa947" },
  { "interp", "e549db5550b01a0bf984151d306cab9a" },
  { "interp_buf", "2e5ff1b5184be705580ab6a221864a0c" },
  { "layernorm", "8b6efad46ef79b5fd254efc28563744e" },
  { "layernorm_buf", "a496b8b1b2c74fcb6286ad5be7a13503" },
  { "linear_attention_buf", "695e7226325d5e83f0333ebea329ddcc" },
  { "loop", "a2599600173dade5ae43125104f8e7ed" },
  { "matmul", "a3e51ece4be2eb0f28266718b313c24e" },
  { "matmul_buf", "c16b97f576a6b7d804fed52e0bdc7ad8" },
  { "matmul_local_buf", "2497e20b734f5b77d021524648437b75" },
  { "matmul_params_buf", "34fba2156345dcdb8fb07a4081a92fd1" },
  { "nearest", "e8b2081c5e50ae6d370989f816cda543" },
  { "pooling", "900d1388836badea36a7e06ad7763b0d" },
  { "pooling_buf", "806c95095431e361be2af7f4e9eae65e" },
  { "pooling_subgroup_buf", "9c935c0caabe2ee20822fcfd7722472e" },
  { "range", "97feaf25d837a325382c162ad77ae0ca" },
  { "range_buf", "899103bf2a2daf9486fdd5d61fbec5e7" },
  { "raster", "0cf8ee1f7927d0027ce0f07ad564266e" },
  { "raster_buf", "7e9c4013c436cc929c8e1b4d69cf1bd4" },
  { "reduction", "e13e9d81d5712356f05703d44e9ec4c0" },
  { "reduction_buf", "c16506adcebf7760a1a3c96ce0d386ee" },
  { "roi_pooling", "ba4a81b7ec7058d14afb377c18674a76" },
  { "rope_buf", "7563227be8dff191e863a94a1f873455" },
  { "scale", "95773334e603db663c594945a064b9cc" },
  { "scale_buf", "9176b8e86fd4d326e7fa14640ce13b48" },
  { "select", "e02c236bf03e98b1799cb5959c52960c" },
  { "select_buf", "6c12fe9273ab292a76fbc12cfa4afae0" },
  { "self_attention_buf", "653a99a0693d9173084de43e577f9cfd" },
  { "shared_gather_buf", "1e1bd38a7a5d88d890c195866ba4beb3" },
  { "softmax", "aaa633bb6dd2c40f4379d09d754b5adc" },
  { "softmax_buf", "48254a71790eab606852009d667259cd" },
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "sparse_attention_buf", "ef00ae63454611f4d18d0e14d2e17398" },
#endif
#endif
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED
  { "sparse_attention_indexer_buf", "60985bf3a40e1d9b8d0857786746614b" },
#endif
#endif
  { "splitgelu_buf", "86d5b31ea14330d2b99273e4e868bd35" },
  { "strassen_binary_buf", "1ec57b4f87beb05457f6ef00de593d9d" },
  { "topkv2", "8cea07bb2956df69992691127dbf2f84" },
  { "topkv2_buf", "a0feee8e261e9eca5ee520f402d7ba79" },
  { "unary", "74343ac0107d0bdcbd26aaea1c8d13ac" },
  { "unary_buf", "5f3ae7726bcda076082f8e5a63a73a20" },
  { "unary_subgroup_buf", "31e3768f899da6da45084f617b13c282" },
  { "winogradTransformDest2_3_1", "f2aaa52d652565e70a44868d4f6028e9" },
  { "winogradTransformDest2_5_1", "4f3d0d6b3e0ee7f0bff97acfbbdf653f" },
  { "winogradTransformSource2_3_1", "5cae94a94c822b4b6f82e238ab518f4a" },
  { "winogradTransformSource2_5_1", "f0ee12556faf4fe0222e2a4e64c53c5c" },
  { "winogradTransform_buf", "efa5fda527fce5820ba48b90a4707fa7" },
  { "winogradTransform_subgroup_buf", "904f2a0f1a062378418c6c90133ed5e0" },
};
