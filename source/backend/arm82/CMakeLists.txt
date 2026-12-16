
file(GLOB MNN_ARM82_SRCS "${CMAKE_CURRENT_LIST_DIR}/*.cpp" "${CMAKE_CURRENT_LIST_DIR}/compute/*.cpp")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^armv7" OR ARCHS MATCHES "^armv7(;armv7s)?")
    file(GLOB MNN_ARM82_SRCS_ASM "${CMAKE_CURRENT_LIST_DIR}/asm/arm32/*")
    add_library(MNN_Arm82 OBJECT ${MNN_ARM82_SRCS} ${MNN_ARM82_SRCS_ASM})
    target_compile_options(MNN_Arm82 PRIVATE -march=armv8.2-a+fp16 -mfpu=neon-fp-armv8 -mfloat-abi=softfp -DENABLE_ARMV82)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^aarch64" OR ARCHS STREQUAL "arm64" OR ARCHS STREQUAL "ARM64")
    file(GLOB MNN_ARM82_SRCS_ASM "${CMAKE_CURRENT_LIST_DIR}/asm/arm64/*")
    if(NOT MNN_SUPPORT_TRANSFORMER_FUSE)
        list(REMOVE_ITEM MNN_ARM82_SRCS_ASM ${CMAKE_CURRENT_LIST_DIR}/asm/arm64/MNNRMSNormWithGammaFP16.S)
    endif()
    if (MNN_LOW_MEMORY)
        file(GLOB MNN_ARM82_SRCS_ASM ${MNN_ARM82_SRCS_ASM} ${CMAKE_CURRENT_LIST_DIR}/asm/arm64/low_memory/*)
        if (NOT MNN_SUPPORT_SUB4BIT_WEIGHT)
            list(REMOVE_ITEM MNN_ARM82_SRCS_ASM
                ${CMAKE_CURRENT_LIST_DIR}/asm/arm64/low_memory/MNNGemmInt8AddBiasScale_ARMV82_w2_Unit_FP16.S
                ${CMAKE_CURRENT_LIST_DIR}/asm/arm64/low_memory/MNNGemmInt8AddBiasScale_ARMV82_w3_Unit_FP16.S
                ${CMAKE_CURRENT_LIST_DIR}/asm/arm64/low_memory/MNNGemmInt8AddBiasScale_ARMV86_w2_Unit_FP16.S
                ${CMAKE_CURRENT_LIST_DIR}/asm/arm64/low_memory/MNNGemmInt8AddBiasScale_ARMV86_w3_Unit_FP16.S
            )
        endif()
    endif()
    if (MNN_SME2)
        file(GLOB MNN_SME2_SRCS_ASM_FP16 ${MNN_SME2_SRCS_ASM_FP16} ${CMAKE_CURRENT_LIST_DIR}/asm/arm64/sme2_asm/*)
        #set_source_files_properties(${MNN_SME2_SRCS_ASM_FP16} PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize;-march=armv8.6-a+sve+sve2+sme+sme2+fp16")
        set_source_files_properties(${MNN_SME2_SRCS_ASM_FP16} PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize;-march=armv8.2-a+fp16")
    endif()
    set_source_files_properties(${MNN_ARM82_SRCS} PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16")
    set_source_files_properties(${MNN_ARM82_SRCS_ASM} PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16")

    add_library(MNN_Arm82 OBJECT ${MNN_ARM82_SRCS} ${MNN_ARM82_SRCS_ASM} ${MNN_SME2_SRCS_ASM_FP16})
    if (MNN_LOW_MEMORY)
        target_compile_options(MNN_Arm82 PRIVATE -DMNN_LOW_MEMORY)
    endif()

    target_compile_options(MNN_Arm82 PRIVATE -march=armv8.2-a+fp16 -DENABLE_ARMV82)
else()
# Building fat binary requires multiple separate builds and lipo-by-hand under CMake's design
endif()

target_include_directories(MNN_Arm82 PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_include_directories(MNN_Arm82 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/compute/)
target_include_directories(MNN_Arm82 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/asm/)
