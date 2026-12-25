if (APPLE OR WIN32 OR
    (NOT CMAKE_SYSTEM_NAME MATCHES "^(OHOS|OpenHarmony|Android|Linux)$"))
    message(STATUS "MNN_CANN is supported only on OHOS / Android / Linux targets (current: ${CMAKE_SYSTEM_NAME}); skipping.")
    return()
endif()

if (CMAKE_SYSTEM_NAME MATCHES "^Android" AND
    NOT CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
    message(STATUS "CANN backend is available only for Android arm64-v8a; skipping ${CMAKE_ANDROID_ARCH_ABI}.")
    return()
endif()

if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND
    NOT CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a" AND
    NOT OHOS_ARCH STREQUAL "arm64-v8a")
    message(STATUS "MNN_CANN requires arm64-v8a / aarch64 target (current: ${CMAKE_SYSTEM_PROCESSOR}); skipping.")
    return()
endif()

file(GLOB BACKEND_SRCS ${CMAKE_CURRENT_LIST_DIR}/backend/*.cpp)
file(GLOB EXEC_SRCS ${CMAKE_CURRENT_LIST_DIR}/execution/*.cpp)
set(MNN_CANN_SRCS ${BACKEND_SRCS} ${EXEC_SRCS})

set(_CANN_API_INCLUDE "$ENV{CANN_API_INCLUDE_DIR}")
if (DEFINED CANN_API_INCLUDE_DIR AND NOT "${CANN_API_INCLUDE_DIR}" STREQUAL "")
    set(_CANN_API_INCLUDE "${CANN_API_INCLUDE_DIR}")
endif()

IF(MNN_NPU_BACKENDS_SHARED)
    add_library(MNN_CANN SHARED
                ${MNN_CANN_SRCS}
                ${CMAKE_CURRENT_LIST_DIR}/CannBackendPlugin.cpp)
    set_target_properties(MNN_CANN PROPERTIES
                          OUTPUT_NAME "MNN_Backend_CANN")
    target_compile_definitions(MNN_CANN PRIVATE MNN_CANN_EXPLICIT_PLUGIN=1)
    target_link_libraries(MNN_CANN PRIVATE MNN ${CMAKE_DL_LIBS})
ELSE()
    add_library(MNN_CANN OBJECT ${MNN_CANN_SRCS})
ENDIF()

if (NOT MNN_CANN_EMBED_OMC)
    target_compile_definitions(MNN_CANN PRIVATE MNN_CANN_DISABLE_EMBED_OMC=1)
endif()

# Optimize cold control-plane, driver, and descriptor-encoding translation units for binary size (-Os),
# while keeping per-token CPU-hot files (CANNCpuPagedDecode.cpp, CANNExecutionBackend.cpp) at default optimization.
# Note: Use -Os rather than Clang -Oz so trivial STL accessors stay inlined instead of inflating .eh_frame unwind tables.
set(_CANN_COLD_SRCS ${MNN_CANN_SRCS})
list(REMOVE_ITEM _CANN_COLD_SRCS
     "${CMAKE_CURRENT_LIST_DIR}/backend/CANNCpuPagedDecode.cpp"
     "${CMAKE_CURRENT_LIST_DIR}/backend/CANNExecutionBackend.cpp")
if (MNN_NPU_BACKENDS_SHARED)
    list(APPEND _CANN_COLD_SRCS "${CMAKE_CURRENT_LIST_DIR}/CannBackendPlugin.cpp")
endif()
set_source_files_properties(${_CANN_COLD_SRCS} APPEND PROPERTIES COMPILE_OPTIONS "-Os")

if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)" OR
    CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a" OR
    OHOS_ARCH STREQUAL "arm64-v8a")
    if (MNN_NPU_BACKENDS_SHARED OR MNN_ARM82)
        target_compile_options(MNN_CANN PRIVATE -march=armv8.2-a+dotprod+fp16)
    else()
        # Keep generic libMNN.so registration/probing paths ARMv8.0-safe when MNN_ARM82=OFF;
        # only the paged-decode worker (reachable exclusively on an active Kirin DaVinci NPU) uses SDOT.
        set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/backend/CANNCpuPagedDecode.cpp
                                    PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16")
    endif()
endif()
target_include_directories(MNN_CANN PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/
    ${CMAKE_CURRENT_LIST_DIR}/omc/
    ${CMAKE_CURRENT_LIST_DIR}/backend/
    ${CMAKE_CURRENT_LIST_DIR}/execution/
    ${CMAKE_CURRENT_LIST_DIR}/include/
    ${CMAKE_SOURCE_DIR}/include/
    ${CMAKE_SOURCE_DIR}/source/
    ${CMAKE_SOURCE_DIR}/schema/current/
    ${CMAKE_SOURCE_DIR}/3rd_party/
    ${CMAKE_SOURCE_DIR}/3rd_party/flatbuffers/include/
    ${CMAKE_SOURCE_DIR}/3rd_party/half/
)
if (NOT "${_CANN_API_INCLUDE}" STREQUAL "")
    target_include_directories(MNN_CANN PRIVATE ${_CANN_API_INCLUDE})
endif()

set(MNN_NPU_PUB_HDRS
    ${MNN_NPU_PUB_HDRS}
    "${CMAKE_CURRENT_LIST_DIR}/include/MNNCannBackend.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/MNNCannPlugin.hpp"
    "${CMAKE_CURRENT_LIST_DIR}/include/MNNCannSession.hpp"
    PARENT_SCOPE)
