# source/backend/hexagon/CMakeLists.txt

if(NOT MNN_HEXAGON)
    return()
endif()

if(MNN_BUILD_TEST)
    add_executable(test_hexagon_quant_contract
        ${CMAKE_CURRENT_LIST_DIR}/tests/test_hexagon_quant_contract.cpp
        ${CMAKE_CURRENT_LIST_DIR}/backend/HexagonQuantization.cpp
    )
    target_include_directories(test_hexagon_quant_contract
        PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/backend
            ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/include
    )

    add_executable(test_hexagon_int8_abi_contract
        ${CMAKE_CURRENT_LIST_DIR}/tests/test_hexagon_int8_abi_contract.cpp
    )
    target_include_directories(test_hexagon_int8_abi_contract
        PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/backend
            ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/include
    )

    add_executable(test_hexagon_command_status
        ${CMAKE_CURRENT_LIST_DIR}/tests/test_hexagon_command_status.cpp
    )
    target_include_directories(test_hexagon_command_status
        PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/backend
    )

    add_executable(test_hexagon_int8_requant_contract
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/tests/int8_requant_contract_test.cpp
        ${CMAKE_CURRENT_LIST_DIR}/backend/HexagonQuantization.cpp
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/src/dsp/int8_quant_ops.cc
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/src/dsp/ops/int8_requant_hvx.c
    )
    target_include_directories(test_hexagon_int8_requant_contract
        PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/backend
            ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/include
    )

    add_executable(test_hexagon_int8_conv_contract
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/tests/int8_conv_contract_test.cpp
        ${CMAKE_CURRENT_LIST_DIR}/backend/HexagonQuantization.cpp
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/src/dsp/int8_quant_ops.cc
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/src/dsp/int8_conv_ops.cc
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/src/dsp/ops/int8_requant_hvx.c
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/src/dsp/ops/int8_conv_hvx.c
    )
    target_include_directories(test_hexagon_int8_conv_contract
        PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/backend
            ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/include
    )
endif()

if(NOT ANDROID OR NOT CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
    message(STATUS "Hexagon backend is available only for Android arm64-v8a")
    return()
endif()
if(MNN_NPU_BACKENDS_SHARED AND NOT MNN_BUILD_SHARED_LIBS)
    message(FATAL_ERROR "Hexagon shared plugin (MNN_NPU_BACKENDS_SHARED=ON) requires MNN_BUILD_SHARED_LIBS=ON")
endif()

file(GLOB HEXAGON_BACKEND_SRCS ${CMAKE_CURRENT_LIST_DIR}/backend/*.cpp ${CMAKE_CURRENT_LIST_DIR}/backend/*.cc)
file(GLOB HEXAGON_EXECUTION_SRCS ${CMAKE_CURRENT_LIST_DIR}/execution/*.cpp)

# Multi-arch MHSK skel bundle embedded directly into .rodata (used by both plugin and integrated modes).
set(MNN_HEXAGON_SKEL_BUNDLE "" CACHE STRING
    "Path to multi-arch MHSK skel bundle (.bundle) to embed into Hexagon backend")
set(_MNN_HEXAGON_BUNDLE_FILE "${MNN_HEXAGON_SKEL_BUNDLE}")
set(_MNN_HEXAGON_BUNDLE_PARTS "")
if(NOT _MNN_HEXAGON_BUNDLE_FILE)
    if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/outputs/libMNN_htpops_skel.bundle")
        set(_MNN_HEXAGON_BUNDLE_FILE "${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/outputs/libMNN_htpops_skel.bundle")
    elseif(EXISTS "${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/prebuilt/libMNN_htpops_skel.bundle")
        set(_MNN_HEXAGON_BUNDLE_FILE "${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/prebuilt/libMNN_htpops_skel.bundle")
    else()
        file(GLOB _MNN_HEXAGON_PREBUILT_PARTS
            "${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/prebuilt/libMNN_htpops_skel.bundle.part*")
        list(SORT _MNN_HEXAGON_PREBUILT_PARTS)
        if(_MNN_HEXAGON_PREBUILT_PARTS)
            set(_MNN_HEXAGON_BUNDLE_PARTS "${_MNN_HEXAGON_PREBUILT_PARTS}")
        else()
            set(_MNN_HEXAGON_BUNDLE_FILE "${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/outputs/libMNN_htpops_skel.bundle")
        endif()
    endif()
endif()
if(_MNN_HEXAGON_BUNDLE_PARTS)
    set(_MNN_HEXAGON_INCBIN_LINES "")
    set(_MNN_HEXAGON_DEPENDS "")
    foreach(_part ${_MNN_HEXAGON_BUNDLE_PARTS})
        get_filename_component(_part_abs "${_part}" ABSOLUTE)
        string(APPEND _MNN_HEXAGON_INCBIN_LINES "    .incbin \"${_part_abs}\"\n")
        list(APPEND _MNN_HEXAGON_DEPENDS "${_part_abs}")
    endforeach()
    set(_MNN_HEXAGON_BUNDLE_DESC "${_MNN_HEXAGON_DEPENDS}")
else()
    if(NOT EXISTS "${_MNN_HEXAGON_BUNDLE_FILE}")
        message(FATAL_ERROR
            "Hexagon backend requires a multi-arch skel bundle (${_MNN_HEXAGON_BUNDLE_FILE}). "
            "Build the DSP skel libraries and pack them with: "
            "python3 source/backend/hexagon/htp-ops-lib/tools/pack_skel_bundle.py "
            "-o source/backend/hexagon/htp-ops-lib/outputs/libMNN_htpops_skel.bundle "
            "source/backend/hexagon/htp-ops-lib/outputs/libMNN_htpops_skelV*.so "
            "(or pass -DMNN_HEXAGON_SKEL_BUNDLE=<path>).")
    endif()
    get_filename_component(_MNN_HEXAGON_BUNDLE_ABS "${_MNN_HEXAGON_BUNDLE_FILE}" ABSOLUTE)
    set(_MNN_HEXAGON_INCBIN_LINES "    .incbin \"${_MNN_HEXAGON_BUNDLE_ABS}\"\n")
    set(_MNN_HEXAGON_DEPENDS "${_MNN_HEXAGON_BUNDLE_ABS}")
    set(_MNN_HEXAGON_BUNDLE_DESC "${_MNN_HEXAGON_BUNDLE_ABS}")
endif()
set(_MNN_HEXAGON_BUNDLE_ASM "${CMAKE_CURRENT_BINARY_DIR}/mnn_hexagon_skel_bundle_data.S")
set(_MNN_HEXAGON_BUNDLE_ASM_CONTENT
"/* Auto-generated by source/backend/hexagon/CMakeLists.txt */\n\
.section .rodata,\"a\",%progbits\n\
.global g_mnn_htp_skel_bundle_data\n\
.hidden g_mnn_htp_skel_bundle_data\n\
.type g_mnn_htp_skel_bundle_data, %object\n\
.balign 8\n\
g_mnn_htp_skel_bundle_data:\n\
${_MNN_HEXAGON_INCBIN_LINES}\
g_mnn_htp_skel_bundle_end:\n\
.size g_mnn_htp_skel_bundle_data, g_mnn_htp_skel_bundle_end - g_mnn_htp_skel_bundle_data\n\
.global g_mnn_htp_skel_bundle_size\n\
.hidden g_mnn_htp_skel_bundle_size\n\
.type g_mnn_htp_skel_bundle_size, %object\n\
.balign 8\n\
g_mnn_htp_skel_bundle_size:\n\
    .quad g_mnn_htp_skel_bundle_end - g_mnn_htp_skel_bundle_data\n\
.size g_mnn_htp_skel_bundle_size, 8\n\
.section .note.GNU-stack,\"\",%progbits\n"
)
set(_MNN_HEXAGON_NEED_WRITE TRUE)
if(EXISTS "${_MNN_HEXAGON_BUNDLE_ASM}")
    file(READ "${_MNN_HEXAGON_BUNDLE_ASM}" _MNN_HEXAGON_EXISTING_ASM)
    if(_MNN_HEXAGON_EXISTING_ASM STREQUAL "${_MNN_HEXAGON_BUNDLE_ASM_CONTENT}")
        set(_MNN_HEXAGON_NEED_WRITE FALSE)
    endif()
endif()
if(_MNN_HEXAGON_NEED_WRITE)
    file(WRITE "${_MNN_HEXAGON_BUNDLE_ASM}" "${_MNN_HEXAGON_BUNDLE_ASM_CONTENT}")
endif()
set_source_files_properties("${_MNN_HEXAGON_BUNDLE_ASM}" PROPERTIES
    OBJECT_DEPENDS "${_MNN_HEXAGON_DEPENDS}"
)
message(STATUS "Hexagon backend embedding skel bundle: ${_MNN_HEXAGON_BUNDLE_DESC}")

set(MNN_HEXAGON_SRCS
    ${HEXAGON_BACKEND_SRCS}
    ${HEXAGON_EXECUTION_SRCS}
    ${CMAKE_CURRENT_LIST_DIR}/backend/htp_ops_embedded_host.c
    ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/src/host/skel_bundle.c
    ${_MNN_HEXAGON_BUNDLE_ASM}
)

if(MNN_NPU_BACKENDS_SHARED)
    if (MNN_BUILD_FOR_ANDROID_COMMAND)
        set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "../../../")
    endif()
    add_library(MNN_Hexagon SHARED ${MNN_HEXAGON_SRCS})
    set_target_properties(MNN_Hexagon PROPERTIES OUTPUT_NAME "MNN_Backend_Hexagon")
    target_compile_definitions(MNN_Hexagon PRIVATE MNN_HEXAGON_EXPLICIT_PLUGIN=1)
    # Optimize cold host glue for binary size while keeping per-token hot dispatch and LZMA1 unpack at -O2.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        set(_MNN_HEXAGON_HOST_OPT_FLAGS -ffunction-sections -fdata-sections -fmerge-all-constants)
        set(_MNN_HEXAGON_HOST_LINK_FLAGS " -Wl,--gc-sections")
        set(_MNN_HEXAGON_IS_DEBUG FALSE)
        if(CMAKE_BUILD_TYPE STREQUAL "Debug")
            set(_MNN_HEXAGON_IS_DEBUG TRUE)
        endif()
        if(NOT _MNN_HEXAGON_IS_DEBUG)
            if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                set(_MNN_HEXAGON_HOST_OPT_FLAGS -Oz -flto ${_MNN_HEXAGON_HOST_OPT_FLAGS})
                set(_MNN_HEXAGON_HOST_LINK_FLAGS " -flto${_MNN_HEXAGON_HOST_LINK_FLAGS}")
                if(ANDROID)
                    # Android NDK Clang links with lld; ANDROID_RELA packed relocations are supported since API 23.
                    set(_MNN_HEXAGON_HOST_LINK_FLAGS "${_MNN_HEXAGON_HOST_LINK_FLAGS} -Wl,--icf=safe")
                    if(ANDROID_PLATFORM_LEVEL AND NOT ANDROID_PLATFORM_LEVEL LESS 23)
                        set(_MNN_HEXAGON_HOST_LINK_FLAGS "${_MNN_HEXAGON_HOST_LINK_FLAGS} -Wl,--pack-dyn-relocs=android")
                    endif()
                endif()
            else()
                set(_MNN_HEXAGON_HOST_OPT_FLAGS -Os ${_MNN_HEXAGON_HOST_OPT_FLAGS})
            endif()
        endif()
        target_compile_options(MNN_Hexagon PRIVATE
            $<$<COMPILE_LANGUAGE:C>:${_MNN_HEXAGON_HOST_OPT_FLAGS}>
            $<$<COMPILE_LANGUAGE:CXX>:${_MNN_HEXAGON_HOST_OPT_FLAGS}>
        )
        if(NOT _MNN_HEXAGON_IS_DEBUG)
            set_source_files_properties(
                ${CMAKE_CURRENT_LIST_DIR}/backend/HexagonRuntime.cpp
                ${CMAKE_CURRENT_LIST_DIR}/backend/HexagonCommand.cpp
                ${CMAKE_CURRENT_LIST_DIR}/backend/HexagonBackend.cpp
                ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/src/host/skel_bundle.c
                PROPERTIES COMPILE_FLAGS "-O2"
            )
        endif()
        # Export only MNNRegisterHexagonRuntime so libc++_static weak vtables are kept local.
        set(_MNN_HEXAGON_EXPORT_MAP "${CMAKE_CURRENT_BINARY_DIR}/mnn_hexagon_exports.map")
        set(_MNN_HEXAGON_EXPORT_MAP_CONTENT "{\n  global:\n    MNNRegisterHexagonRuntime;\n  local:\n    *;\n};\n")
        set(_MNN_HEXAGON_WRITE_MAP TRUE)
        if(EXISTS "${_MNN_HEXAGON_EXPORT_MAP}")
            file(READ "${_MNN_HEXAGON_EXPORT_MAP}" _MNN_HEXAGON_EXISTING_MAP)
            if(_MNN_HEXAGON_EXISTING_MAP STREQUAL "${_MNN_HEXAGON_EXPORT_MAP_CONTENT}")
                set(_MNN_HEXAGON_WRITE_MAP FALSE)
            endif()
        endif()
        if(_MNN_HEXAGON_WRITE_MAP)
            file(WRITE "${_MNN_HEXAGON_EXPORT_MAP}" "${_MNN_HEXAGON_EXPORT_MAP_CONTENT}")
        endif()
        set(_MNN_HEXAGON_HOST_LINK_FLAGS "${_MNN_HEXAGON_HOST_LINK_FLAGS} -Wl,--version-script=${_MNN_HEXAGON_EXPORT_MAP}")
        set_property(TARGET MNN_Hexagon APPEND_STRING PROPERTY LINK_FLAGS "${_MNN_HEXAGON_HOST_LINK_FLAGS}")
        set_property(TARGET MNN_Hexagon APPEND PROPERTY LINK_DEPENDS "${_MNN_HEXAGON_EXPORT_MAP}")
    endif()
    target_link_libraries(MNN_Hexagon PRIVATE MNN ${CMAKE_DL_LIBS})
    if(ANDROID AND MNN_USE_LOGCAT)
        target_link_libraries(MNN_Hexagon PRIVATE log)
    endif()
else()
    add_library(MNN_Hexagon OBJECT ${MNN_HEXAGON_SRCS})
endif()

# MNN_HEXAGON_ENABLED is defined globally in root CMakeLists for the integrated OBJECT build.
if (MNN_HEXAGON_ASAN)
    target_compile_definitions(MNN_Hexagon PRIVATE -DMNN_HEXAGON_ASAN=1)
endif()
# App-only: holding the DSP power vote between command flushes matters for untrusted app processes;
# for command line tools the original per-flush acquire/release is kept. Off by default. Only the
# .cpp behavior is guarded, so the class layout (and thus the header) is identical either way.
if (MNN_HEXAGON_APP_POWER_HOLD)
    target_compile_definitions(MNN_Hexagon PRIVATE -DMNN_HEXAGON_APP_POWER_HOLD=1)
endif()
if (MNN_GPU_TIME_PROFILE)
    target_compile_definitions(MNN_Hexagon PRIVATE -DMNN_GPU_TIME_PROFILE)
endif()

target_include_directories(MNN_Hexagon
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/backend
        ${CMAKE_CURRENT_LIST_DIR}/execution
        ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/include
        ${CMAKE_CURRENT_LIST_DIR}
)

if(MNN_BUILD_TEST AND NOT MNN_NPU_BACKENDS_SHARED)
    add_executable(test_hexagon_quant_tensor_contract
        ${CMAKE_CURRENT_LIST_DIR}/tests/test_hexagon_quant_tensor_contract.cpp
    )
    target_include_directories(test_hexagon_quant_tensor_contract
        PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/backend
            ${CMAKE_CURRENT_LIST_DIR}/execution
            ${CMAKE_CURRENT_LIST_DIR}/htp-ops-lib/include
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_SOURCE_DIR}/include
            ${CMAKE_SOURCE_DIR}/source
            ${CMAKE_SOURCE_DIR}/schema/current
            ${CMAKE_SOURCE_DIR}/3rd_party
            ${CMAKE_SOURCE_DIR}/3rd_party/flatbuffers/include
    )
    target_link_libraries(test_hexagon_quant_tensor_contract PRIVATE MNN)

    add_executable(test_hexagon_w8a8_device_contract
        ${CMAKE_CURRENT_LIST_DIR}/tests/test_hexagon_w8a8_device_contract.cpp
    )
    target_include_directories(test_hexagon_w8a8_device_contract
        PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/backend
            ${CMAKE_CURRENT_LIST_DIR}/execution
    )
    target_link_libraries(test_hexagon_w8a8_device_contract PRIVATE MNN)
endif()
