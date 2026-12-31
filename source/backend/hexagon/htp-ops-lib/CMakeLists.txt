cmake_minimum_required(VERSION 3.14.3)
project(htp_ops C CXX ASM)
# cmake_policy(SET CMP0115 OLD)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(MNN_HTP_OPS_STUB_NAME MNN_htpops)
set(MNN_HTP_OPS_SKEL_NAME MNN_htpops_skel)

if(HEXAGON_SDK_ROOT)
    include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
else()
    include(${HEXAGON_CMAKE_ROOT}/hexagon_fun.cmake)
endif()
set(ignoreVar ${DEPENDENCIES}${V})

# NOTE(hzx): QAIC generated code are located in ${CMAKE_CURRENT_BINARY_DIR}
set(common_incs
    ${CMAKE_CURRENT_SOURCE_DIR}/include/
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../3rd_party/flatbuffers/include/
    ${CMAKE_CURRENT_BINARY_DIR}
    ${HEXAGON_SDK_ROOT}/incs/
    ${HEXAGON_SDK_ROOT}/incs/stddef/
    ${HEXAGON_SDK_ROOT}/rtos/qurt/
    ${HEXAGON_SDK_ROOT}/utils/examples/
)
include_directories(${common_incs})

if(${OS_TYPE} MATCHES "HLOS")
    # HLOS dynamic binary
    add_library(htp_ops SHARED
        ${CMAKE_CURRENT_BINARY_DIR}/htp_ops_stub.c
        ${HEXAGON_SDK_ROOT}/utils/examples/dsp_capabilities_utils.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/host/op_export.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/host/session.c
    )
    set_target_properties(htp_ops PROPERTIES OUTPUT_NAME ${MNN_HTP_OPS_STUB_NAME})

    # Build interface files
    build_idl(include/htp_ops.idl htp_ops)

    # Find the DSP from provided domain value, default is CDSP
    choose_dsprpc(${DSP_TYPE} dsprpc)
    link_custom_library(htp_ops ${dsprpc})

    # Copy binaries from ship to CMAKE_CURRENT_BINARY_DIR folder
    copy_binaries(htp_ops)

else()

    # Shared skel library
    add_library(htp_ops_skel SHARED
        ${CMAKE_CURRENT_BINARY_DIR}/htp_ops_skel.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/commu.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/execute_command.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/linear_attention_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/blit_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/tensor_convert.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/layer_norm_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/matmul_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/matmul_q4block_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/tmac_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/int8_quant_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/int8_conv_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/conv1x1_w8a16_sym_per_channel.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/im2col_convolution_fp16.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/pool_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/interp_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/concat_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/conv_depthwise_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/attention_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/attention_hmx.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/attention_hmx_queue.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/attention_sync_setup.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/attention_push_kv.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/attention_sync_process.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/attention_entry.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/flash_attention_block_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/pwl.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/unary_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/cast_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/eltwise_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/lstm_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/topk_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/indexed_linear_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/softmax_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/loop_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/rope_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/scale_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/shared_gather_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/power.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/hmx_mgr.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/hmx_queue.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/worker_pool.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/mmap_mgr.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/vtcm_mgr.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/matmul_q4fp16.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/matmul_q4fp16_mle32.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/matmul_q4block_fp16_mle32.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/matmul_q4block_gemv_i8.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/matmul_w8a16_gemv_i8.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/tmac_a16w1_fp16.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/int8_requant_hvx.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/int8_conv_hvx.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/pool_fp16.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/depthwise_conv_fp16.c
    )
    set_target_properties(htp_ops_skel PROPERTIES OUTPUT_NAME ${MNN_HTP_OPS_SKEL_NAME})
    build_idl(include/htp_ops.idl htp_ops_skel)
    set(HTP_OPS_PWL_VARIANT "learned8" CACHE STRING
        "FP16 PWL implementation: uniform32, companded16, or learned8")
    set_property(CACHE HTP_OPS_PWL_VARIANT PROPERTY STRINGS uniform32 companded16 learned8)
    if(HTP_OPS_PWL_VARIANT STREQUAL "uniform32")
        target_compile_definitions(htp_ops_skel PRIVATE
            HTP_OPS_PWL_COMPANDED16=0 HTP_OPS_PWL_LEARNED8=0)
    elseif(HTP_OPS_PWL_VARIANT STREQUAL "companded16")
        target_compile_definitions(htp_ops_skel PRIVATE
            HTP_OPS_PWL_COMPANDED16=1 HTP_OPS_PWL_LEARNED8=0)
    elseif(HTP_OPS_PWL_VARIANT STREQUAL "learned8")
        # Learned eight-segment tables currently specialize SiLU/MulSiLU.
        # Other activations retain the one-bank companded implementation.
        target_compile_definitions(htp_ops_skel PRIVATE
            HTP_OPS_PWL_COMPANDED16=1 HTP_OPS_PWL_LEARNED8=1)
    else()
        message(FATAL_ERROR "Unsupported HTP_OPS_PWL_VARIANT=${HTP_OPS_PWL_VARIANT}")
    endif()
    message(STATUS "Hexagon FP16 PWL variant: ${HTP_OPS_PWL_VARIANT}")
    # A cache variable rather than a declared build switch, matching HTP_OPS_PWL_VARIANT above: these are
    # internal knobs of this DSP sub-project, driven by sync_remote_build.sh / build.sh, and not user-facing
    # build settings. test.sh's doc_check scans these files as plain text and requires every declared build
    # switch to appear in docs/compile/cmake.md -- so avoid spelling the declaration keyword here too, or
    # the comment itself gets parsed as a declaration.
    set(HTP_OPS_MM_PHASE_PROFILE OFF CACHE BOOL "Enable fp16 HMX matmul phase profiling")
    if(HTP_OPS_MM_PHASE_PROFILE)
        target_compile_definitions(htp_ops_skel PRIVATE HTP_MM_PHASE_PROFILE=1)
    endif()
    set(HTP_OPS_IM2COL_PHASE_PROFILE OFF CACHE BOOL "Enable fp16 im2col convolution phase profiling")
    if(HTP_OPS_IM2COL_PHASE_PROFILE)
        target_compile_definitions(htp_ops_skel PRIVATE HTP_IM2COL_PHASE_PROFILE=1)
    endif()
    set(HTP_OPS_W8A8_HMX_ENABLE ON CACHE BOOL
        "Enable the v73 W8A8 Conv1x1 HMX route")
    if(HTP_OPS_W8A8_HMX_ENABLE)
        target_compile_definitions(htp_ops_skel PRIVATE
            HTP_OPS_W8A8_HMX_ENABLE=1)
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16)
        target_compile_definitions(htp_ops_skel PRIVATE $<$<COMPILE_LANGUAGE:CXX>:_Alignas=alignas>)
    endif()

    # Enable HMX inline assembly and size-conscious codegen (no C++ exceptions/unwind on DSP;
    # hide internal DSP symbols so only QAIC's htp_ops_skel.c entrypoints are exported).
    # Note: do NOT enable -flto on DSP skels, as Hexagon LTO drops -fno-zero-initialized-in-bss.
    set(HTP_OPS_DSP_FLAGS "-mhmx -fno-exceptions -fno-asynchronous-unwind-tables -ffunction-sections -fdata-sections -fvisibility=hidden -fmerge-all-constants")
    set(HTP_OPS_DSP_ARCH "${DSP_ARCH}")
    if(NOT HTP_OPS_DSP_ARCH)
        set(HTP_OPS_DSP_ARCH "${HEXAGON_ARCH}")
    endif()
    string(REGEX REPLACE "^[vV]" "" HTP_OPS_DSP_ARCH_NUMBER "${HTP_OPS_DSP_ARCH}")
    if(HTP_OPS_DSP_ARCH_NUMBER LESS 79)
        # HVX < v79 (e.g. v75 / Snapdragon 8 Gen 3) implements QFloat (qf16/qf32) in hardware
        # rather than native HVX IEEE-FP (-mhvx-ieee-fp). Lower IEEE-FP intrinsics to QFloat.
        set(HTP_OPS_DSP_FLAGS "${HTP_OPS_DSP_FLAGS} -include \"${CMAKE_CURRENT_SOURCE_DIR}/include/dsp/hvx_ieee_compat.h\"")
    endif()
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${HTP_OPS_DSP_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${HTP_OPS_DSP_FLAGS} -fvisibility-inlines-hidden")
    set_source_files_properties(
        ${CMAKE_CURRENT_BINARY_DIR}/htp_ops_skel.c
        PROPERTIES COMPILE_OPTIONS "-fvisibility=default"
    )
    target_link_options(htp_ops_skel PRIVATE -Wl,--gc-sections)
    # Compile hand-written HVX memory-bound ops with -Os to prevent compiler unrolling of
    # scalar tail loops / switch tables while keeping vector inner loops intact.
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/eltwise_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/rope_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/layer_norm_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/blit_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/topk_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/tensor_convert.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/unary_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/softmax_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/cast_ops.cc
        PROPERTIES COMPILE_OPTIONS "-Os"
    )
    # Compile cold setup and legacy non-LLM ops with -Oz; keep all hot GEMM/GEMV/Attention/MoE
    # kernels and per-token dispatch/setup paths (execute_command, attention_sync_setup, commu, mmap_mgr) at -O2/-O3.
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/power.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/loop_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/lstm_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/pool_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/pool_fp16.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/interp_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/concat_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/conv_depthwise_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/depthwise_conv_fp16.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/im2col_convolution_fp16.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/conv1x1_w8a16_sym_per_channel.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/tmac_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/ops/tmac_a16w1_fp16.c
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/scale_ops.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dsp/shared_gather_ops.cc
        PROPERTIES COMPILE_OPTIONS "-Oz"
    )
    target_compile_definitions(htp_ops_skel PRIVATE HTP_OPS_SKEL_ARCH=0x${HTP_OPS_DSP_ARCH_NUMBER})

    # Link C++ libraries
    target_link_libraries(htp_ops_skel ${HEXAGON_LIB_DIR}/${HEXAGON_ARCH}/G0/pic/libc++abi.so.1)
    target_link_libraries(htp_ops_skel ${HEXAGON_LIB_DIR}/${HEXAGON_ARCH}/G0/pic/libc++.so.1)

    # Copy binaries from ship to CMAKE_CURRENT_BINARY_DIR folder
    copy_binaries(htp_ops_skel)

endif()
