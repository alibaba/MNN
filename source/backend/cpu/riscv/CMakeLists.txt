IF(NOT DEFINED ARCHS)
  set(ARCHS ${CMAKE_SYSTEM_PROCESSOR})
ENDIF()

# Standard RVV sources only; vendor sources are listed explicitly below.
FILE(GLOB MNN_RVV_SRC ${CMAKE_CURRENT_LIST_DIR}/rvv/*.cpp)

if (CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64" OR ARCHS STREQUAL "riscv64")
    message(STATUS "Enabling RVV Optimizations")
    set(MNN_RVV_MARCH "rv64gcv" CACHE STRING "RISC-V ISA string used for RVV optimized kernels")
    set(MNN_RVV_MCPU "" CACHE STRING "Optional RISC-V CPU name used to tune RVV optimized kernels")
    set(MNN_RVV_MTUNE "" CACHE STRING "Optional RISC-V CPU tune name used for RVV optimized kernels")
    option(MNN_RVV_FAST_MATH "Enable fast-math for RVV optimized kernels" OFF)
    option(MNN_RVV_TORQ_TILE "Use XuanTie TORQ-Tile kernels on RVV targets" OFF)
    option(MNN_RVV_SPACEMIT_IME2 "Enable SpacemiT K3 IME2 kernels" OFF)

    # Keep vendor-only ISA extensions out of the standard RVV objects, including
    # when an existing build cache still has the old combined ISA string.
    string(REPLACE "_xsmtvdotii" "" MNN_RVV_BASE_MARCH "${MNN_RVV_MARCH}")
    if (NOT MNN_RVV_BASE_MARCH STREQUAL MNN_RVV_MARCH)
        message(STATUS "Restricting xsmtvdotii to the SpacemiT IME2 target")
    endif()

    if (MNN_RVV_SPACEMIT_IME2)
        include(CheckCXXSourceCompiles)
        include(CMakePushCheckState)
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-march=${MNN_RVV_BASE_MARCH}_xsmtvdotii -mabi=lp64d")
        if (MNN_RVV_MCPU)
            string(APPEND CMAKE_REQUIRED_FLAGS " -mcpu=${MNN_RVV_MCPU}")
        endif()
        unset(MNN_IME2_HAS_ZVFH CACHE)
        check_cxx_source_compiles("#ifndef __riscv_zvfh
            #error No vector half arithmetic
            #endif
            int main() { return 0; }" MNN_IME2_HAS_ZVFH)
        cmake_pop_check_state()
        if (NOT MNN_IME2_HAS_ZVFH)
            message(WARNING "IME2 configured without Zvfh: FP16 prefill is disabled; integer kernels remain enabled.")
        endif()
        # The IME2 target supplies the mutually exclusive K3 registration
        # entry point. Standard RVV kernels stay in MNNRVV as fallbacks.
        list(REMOVE_ITEM MNN_RVV_SRC
            ${CMAKE_CURRENT_LIST_DIR}/rvv/MNNRvvFastPathRegistration.cpp
        )
    endif()

    add_library(MNNRVV OBJECT ${MNN_RVV_SRC} ${CMAKE_CURRENT_LIST_DIR}/common/MNNRiscvFastPathRegistration.cpp)
    if (MNN_RVV_TORQ_TILE)
        include(${CMAKE_CURRENT_LIST_DIR}/xuantie/torq-tile/TorqTile.cmake)
        mnn_add_torq_tile(${CMAKE_CURRENT_LIST_DIR}/xuantie/torq-tile)
    endif()
    target_include_directories(MNNRVV PRIVATE ${CMAKE_CURRENT_LIST_DIR}/rvv/)
    target_compile_definitions(MNNCPU PRIVATE MNN_USE_RVV)
    target_compile_definitions(MNNRVV PRIVATE MNN_USE_RVV)
    if (TARGET MNNTransform)
        target_compile_definitions(MNNTransform PRIVATE MNN_USE_RVV)
    endif()
    target_compile_options(MNNRVV PRIVATE -march=${MNN_RVV_BASE_MARCH} -mabi=lp64d)
    if (MNN_RVV_MCPU)
        target_compile_options(MNNRVV PRIVATE -mcpu=${MNN_RVV_MCPU})
    endif()
    if (MNN_RVV_MTUNE)
        target_compile_options(MNNRVV PRIVATE -mtune=${MNN_RVV_MTUNE})
    endif()
    if (MNN_RVV_FAST_MATH)
        target_compile_options(MNNRVV PRIVATE -ffast-math)
        if (MNN_RVV_TORQ_TILE)
            # Match CPUReduction's division rounding and preserve the depthwise infinity checks.
            set_property(SOURCE ${CMAKE_CURRENT_LIST_DIR}/xuantie/torq-tile/MNNTorqTileOps.cpp
                         APPEND PROPERTY COMPILE_OPTIONS -fno-fast-math)
        endif()
    endif()
    list(APPEND MNN_OBJECTS_TO_LINK $<TARGET_OBJECTS:MNNRVV>)
    list(APPEND MNN_TARGETS MNNRVV)

    if (MNN_RVV_SPACEMIT_IME2)
        set_property(SOURCE
            ${CMAKE_CURRENT_LIST_DIR}/rvv/MNNLinearAttentionKernels.cpp
            ${CMAKE_CURRENT_LIST_DIR}/rvv/MNNNorm.cpp
            ${CMAKE_CURRENT_LIST_DIR}/rvv/RVVBackend.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS MNN_USE_SPACEMIT_IME2)
        set(MNN_SPACEMIT_IME2_RUNTIME_SRC
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2AttentionFunctions.cpp
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2FastPathRegistration.cpp
        )
        if (MNN_LOW_MEMORY)
            list(APPEND MNN_SPACEMIT_IME2_RUNTIME_SRC
                ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2ConvInt8Executor.cpp
            )
        endif()
        set(MNN_SPACEMIT_IME2_SRC
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2AttentionKernels.cpp
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2GemmI8I4Local.cpp
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2GemmInt8.cpp
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2HalfGemm.cpp
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2HalfAttention.cpp
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2HalfProjection.cpp
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/MNNSpacemitIme2TiedBit.cpp
        )
        set(MNN_SPACEMIT_IME2_MARCH "${MNN_RVV_BASE_MARCH}_xsmtvdotii")

        add_library(MNNSpacemitIme2Runtime OBJECT ${MNN_SPACEMIT_IME2_RUNTIME_SRC})
        target_include_directories(MNNSpacemitIme2Runtime PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/rvv/
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/
        )
        target_compile_definitions(MNNSpacemitIme2Runtime PRIVATE MNN_USE_RVV MNN_USE_SPACEMIT_IME2)
        target_compile_options(MNNSpacemitIme2Runtime PRIVATE
            -march=${MNN_RVV_BASE_MARCH}
            -mabi=lp64d
        )
        if (MNN_RVV_MCPU)
            target_compile_options(MNNSpacemitIme2Runtime PRIVATE -mcpu=${MNN_RVV_MCPU})
        endif()
        if (MNN_RVV_MTUNE)
            target_compile_options(MNNSpacemitIme2Runtime PRIVATE -mtune=${MNN_RVV_MTUNE})
        endif()
        if (MNN_RVV_FAST_MATH)
            target_compile_options(MNNSpacemitIme2Runtime PRIVATE -ffast-math)
        endif()

        add_library(MNNSpacemitIme2 OBJECT ${MNN_SPACEMIT_IME2_SRC})
        target_include_directories(MNNSpacemitIme2 PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}/rvv/
            ${CMAKE_CURRENT_LIST_DIR}/spacemit_ime2/
        )
        target_compile_definitions(MNNSpacemitIme2 PRIVATE MNN_USE_RVV MNN_USE_SPACEMIT_IME2)
        target_compile_options(MNNSpacemitIme2 PRIVATE
            -march=${MNN_SPACEMIT_IME2_MARCH}
            -mabi=lp64d
            -fno-stack-protector
        )
        if (MNN_RVV_MCPU)
            target_compile_options(MNNSpacemitIme2 PRIVATE -mcpu=${MNN_RVV_MCPU})
        endif()
        if (MNN_RVV_MTUNE)
            target_compile_options(MNNSpacemitIme2 PRIVATE -mtune=${MNN_RVV_MTUNE})
        endif()
        if (MNN_RVV_FAST_MATH)
            target_compile_options(MNNSpacemitIme2 PRIVATE -ffast-math)
        endif()
        list(APPEND MNN_OBJECTS_TO_LINK $<TARGET_OBJECTS:MNNSpacemitIme2Runtime>)
        list(APPEND MNN_OBJECTS_TO_LINK $<TARGET_OBJECTS:MNNSpacemitIme2>)
        list(APPEND MNN_TARGETS MNNSpacemitIme2Runtime)
        list(APPEND MNN_TARGETS MNNSpacemitIme2)
    endif()
else()
    message(WARNING "RVV optimizations are only supported on riscv64 architecture")
endif()
