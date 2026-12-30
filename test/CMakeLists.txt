set(TEST_DEPS ${MNN_DEPS})
if(MNN_WITH_PLUGIN)
  include(${CMAKE_CURRENT_LIST_DIR}/plugin/CMakeLists.txt)
  list(APPEND TEST_DEPS plugin_matmul)
endif()

if (CMAKE_SYSTEM_NAME MATCHES "^Android")
  list(APPEND TEST_DEPS android)
endif()

if(APPLE)
  file(GLOB_RECURSE Files ${CMAKE_CURRENT_LIST_DIR}/*.cpp ${CMAKE_CURRENT_LIST_DIR}/*.mm)
else()
  file(GLOB_RECURSE Files ${CMAKE_CURRENT_LIST_DIR}/*.cpp)
endif()

if(NOT MNN_BUILD_TRAIN)
  file(GLOB_RECURSE GradTestFiles ${CMAKE_CURRENT_LIST_DIR}/grad/*.cpp)
  file(GLOB_RECURSE NNTestFiles ${CMAKE_CURRENT_LIST_DIR}/nn/*.cpp)
  list(REMOVE_ITEM Files ${GradTestFiles} ${NNTestFiles})
endif()

if(NOT (APPLE AND MNN_METAL AND MNN_METAL_FP8))
  list(REMOVE_ITEM Files
    ${CMAKE_CURRENT_LIST_DIR}/op/MetalFp8Test.cpp
    ${CMAKE_CURRENT_LIST_DIR}/op/MetalFp8ConvolutionTest.mm
    ${CMAKE_CURRENT_LIST_DIR}/op/MetalMatMulFp8Test.mm)
endif()

add_executable(run_test.out ${Files})
if(TARGET MNNRVV)
  target_compile_definitions(run_test.out PRIVATE MNN_USE_RVV)
endif()
set_property(SOURCE
  ${CMAKE_CURRENT_LIST_DIR}/backend/riscv/RVVReductionReluTest.cpp
  ${CMAKE_CURRENT_LIST_DIR}/backend/cpu/RVVMatrixDeconvTest.cpp
  ${CMAKE_CURRENT_LIST_DIR}/backend/cpu/RVVImageProcessTest.cpp
  ${CMAKE_CURRENT_LIST_DIR}/backend/cpu/RVVC4AffineTest.cpp
  ${CMAKE_CURRENT_LIST_DIR}/backend/cpu/RVVMatMulTest.cpp
  APPEND PROPERTY
  COMPILE_DEFINITIONS MNN_TEST_RVV_ENABLED=$<BOOL:${MNN_USE_RVV}>)
set_property(SOURCE ${CMAKE_CURRENT_LIST_DIR}/backend/cpu/RVVAbsMaxTest.cpp APPEND PROPERTY
  COMPILE_DEFINITIONS MNN_TEST_RVV_ENABLED=$<BOOL:${MNN_USE_RVV}>)
set_property(SOURCE ${CMAKE_CURRENT_LIST_DIR}/backend/cpu/RVVConvRunLineDepthwiseTest.cpp APPEND PROPERTY
  COMPILE_DEFINITIONS MNN_TEST_RVV_ENABLED=$<BOOL:${MNN_USE_RVV}>)
if (TARGET MNNRVV AND MNN_RVV_TORQ_TILE AND NOT MNN_BUILD_SHARED_LIBS)
  set_property(SOURCE
    ${CMAKE_CURRENT_LIST_DIR}/backend/cpu/RVVConvRunLineDepthwiseTest.cpp
    ${CMAKE_CURRENT_LIST_DIR}/op/ReductionTest.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS MNN_TEST_TORQ_TILE_ENABLED)
endif()
if(TARGET MNNSpacemitIme2 AND MNN_LOW_MEMORY)
  set_property(SOURCE ${CMAKE_CURRENT_LIST_DIR}/op/ConvolutionTest.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS MNN_TEST_SPACEMIT_IME2_GEMM)
endif()
target_link_libraries(run_test.out ${MNN_DEPS})
if (MSVC)
  target_compile_options(run_test.out PRIVATE /bigobj)
endif()
if (MNN_SUPPORT_BF16)
    target_compile_options(run_test.out PRIVATE -DMNN_SUPPORT_BF16)
endif()
if (NOT MNN_BUILD_SHARED_LIBS)
  if(APPLE)
    set(TEST_DEPS -Wl,-all_load ${TEST_DEPS} -Wl,-noall_load)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(TEST_DEPS -Wl,--whole-archive ${TEST_DEPS} -Wl,--no-whole-archive)
  elseif(MSVC)
    foreach (DEPEND ${TEST_DEPS})
      target_link_options(run_test.out PRIVATE /WHOLEARCHIVE:$<TARGET_FILE:${DEPEND}>)
    endforeach ()
  endif()
else()
  target_link_libraries(run_test.out ${TEST_DEPS})
endif()
target_include_directories(run_test.out PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/
    ${CMAKE_CURRENT_LIST_DIR}/../transformers/llm/engine/src/)
if (MNN_BUILD_LLM AND MNN_SEP_BUILD AND TARGET llm)
  # The sampler and attention mask cases in test/llm are guarded by MNN_BUILD_LLM and call into libllm.
  target_compile_definitions(run_test.out PRIVATE MNN_BUILD_LLM)
  target_link_libraries(run_test.out llm)
endif()
if (APPLE)
  find_library(FOUNDATION Foundation REQUIRED)
  target_link_libraries(run_test.out ${FOUNDATION})
endif()
if (APPLE AND MNN_METAL AND MNN_METAL_FP8)
  if(MNN_METAL_TENSOR)
    target_compile_definitions(run_test.out PRIVATE MNN_METAL_TENSOR)
  endif()
  set_property(SOURCE
    ${CMAKE_CURRENT_LIST_DIR}/op/MetalMatMulFp8Test.mm
    ${CMAKE_CURRENT_LIST_DIR}/op/MetalFp8ConvolutionTest.mm
    APPEND PROPERTY COMPILE_OPTIONS -fobjc-arc)
  # Internal GEMM tests link against the real backend in static builds, without exporting private symbols.
  set_property(SOURCE ${CMAKE_CURRENT_LIST_DIR}/op/MetalMatMulFp8Test.mm APPEND PROPERTY
    COMPILE_DEFINITIONS
    MNN_TEST_METAL_MATMUL_ENABLED=$<AND:$<BOOL:${MNN_METAL_TENSOR}>,$<NOT:$<BOOL:${MNN_BUILD_SHARED_LIBS}>>>)
  find_library(METAL Metal REQUIRED)
  target_link_libraries(run_test.out ${METAL})
endif()
if (MNN_METAL AND APPLE)
  # The Metal weight-quant numeric tests are gated on MNN_METAL_ENABLED; mirror
  # the backend define so they compile. They exercise Metal through the public API.
  target_compile_definitions(run_test.out PRIVATE MNN_METAL_ENABLED=1)
endif()

if(TARGET MNNSpacemitIme2 AND NOT MNN_BUILD_SHARED_LIBS)
  set_property(SOURCE ${CMAKE_CURRENT_LIST_DIR}/backend/riscv/SpacemitIme2W4BatchTest.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS MNN_TEST_SPACEMIT_IME2_GEMM)
endif()
