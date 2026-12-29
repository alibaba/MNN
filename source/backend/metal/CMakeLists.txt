if(NOT CMAKE_VERSION VERSION_LESS 3.12)
  set(MNN_METAL_GLOB_OPTIONS CONFIGURE_DEPENDS)
endif()
FILE(GLOB MNN_Metal_SRC ${MNN_METAL_GLOB_OPTIONS} ${CMAKE_CURRENT_LIST_DIR}/*.mm ${CMAKE_CURRENT_LIST_DIR}/*.hpp ${CMAKE_CURRENT_LIST_DIR}/*.h ${CMAKE_CURRENT_LIST_DIR}/*.cpp)
IF(MNN_SUPPORT_RENDER)
    file(GLOB MNN_Metal_Render_SRC ${MNN_METAL_GLOB_OPTIONS} ${CMAKE_CURRENT_LIST_DIR}/render/*.mm ${CMAKE_CURRENT_LIST_DIR}/render/*.hpp ${CMAKE_CURRENT_LIST_DIR}/render/*.cpp)
    list(APPEND MNN_Metal_SRC ${MNN_Metal_Render_SRC})
ENDIF()
FILE(GLOB MNN_Metal_KERNELS_SRC ${CMAKE_CURRENT_LIST_DIR}/*.metal)

if(MNN_METAL_COMPRESS_SHADER_SOURCE)
  # Keep optional headers in the SDK, but only pack shaders used by this build.
  set(MNN_Metal_SHADER_INPUTS ${MNN_Metal_SRC})
  if(NOT MNN_EXPERT_STREAMING)
    list(REMOVE_ITEM MNN_Metal_SHADER_INPUTS ${CMAKE_CURRENT_LIST_DIR}/MetalExpertShader.hpp)
  endif()
  if(CMAKE_VERSION VERSION_LESS 3.12)
    find_package(PythonInterp 3.6 REQUIRED)
    set(MNN_METAL_SHADER_PYTHON ${PYTHON_EXECUTABLE})
  else()
    find_package(Python3 3.6 REQUIRED COMPONENTS Interpreter)
    set(MNN_METAL_SHADER_PYTHON ${Python3_EXECUTABLE})
  endif()
  set(MNN_METAL_SHADER_CODEC lz4)
  if(CMAKE_SYSTEM_NAME STREQUAL "iOS" AND MNN_REDUCE_SIZE)
    set(MNN_METAL_SHADER_CODEC zlib)
    list(APPEND MNN_EXTRA_DEPENDS z)
  endif()
  set(MNN_METAL_SHADER_DATA_DIR ${CMAKE_CURRENT_BINARY_DIR}/metal_shader_source/${MNN_METAL_SHADER_CODEC})
  if(MNN_SUPPORT_RENDER)
    string(APPEND MNN_METAL_SHADER_DATA_DIR "/render")
  endif()
  if(MNN_METAL_TENSOR AND MNN_METAL_FP8)
    string(APPEND MNN_METAL_SHADER_DATA_DIR "/fp8")
  else()
    set(MNN_METAL_SHADER_OPTIONS --no-fp8)
  endif()
  set(MNN_METAL_SHADER_DATA_HPP ${MNN_METAL_SHADER_DATA_DIR}/MetalShaderSourceData.hpp)
  set(MNN_METAL_SHADER_DATA_CPP ${MNN_METAL_SHADER_DATA_DIR}/MetalShaderSourceData.cpp)
  add_custom_command(
      OUTPUT ${MNN_METAL_SHADER_DATA_HPP} ${MNN_METAL_SHADER_DATA_CPP}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${MNN_METAL_SHADER_DATA_DIR}
      COMMAND ${MNN_METAL_SHADER_PYTHON} -B ${CMAKE_CURRENT_LIST_DIR}/generate_compressed_shaders.py
              --codec ${MNN_METAL_SHADER_CODEC} --header ${MNN_METAL_SHADER_DATA_HPP}
              --source ${MNN_METAL_SHADER_DATA_CPP} ${MNN_METAL_SHADER_OPTIONS}
              ${MNN_Metal_SHADER_INPUTS}
      DEPENDS ${CMAKE_CURRENT_LIST_DIR}/generate_compressed_shaders.py
              ${CMAKE_CURRENT_LIST_DIR}/../../../tools/script/pack_embedded_sources.py
              ${MNN_Metal_SHADER_INPUTS}
      VERBATIM)
  add_custom_target(MNNMetalShaderSourceData
      DEPENDS ${MNN_METAL_SHADER_DATA_HPP} ${MNN_METAL_SHADER_DATA_CPP})
  set_source_files_properties(${MNN_METAL_SHADER_DATA_CPP} PROPERTIES GENERATED TRUE)
  list(APPEND MNN_Metal_SRC ${MNN_METAL_SHADER_DATA_CPP})
endif()

add_library(MNNMetal OBJECT ${MNN_Metal_SRC} "${CMAKE_CURRENT_LIST_DIR}/MetalOPRegister.mm")
target_compile_options(MNNMetal PRIVATE -DMNN_METAL_ENABLED=1)
if(MNN_METAL_COMPRESS_SHADER_SOURCE)
  add_dependencies(MNNMetal MNNMetalShaderSourceData)
  target_compile_definitions(MNNMetal PRIVATE MNN_METAL_COMPRESS_SHADER_SOURCE)
  if(MNN_METAL_SHADER_CODEC STREQUAL "zlib")
    target_compile_definitions(MNNMetal PRIVATE MNN_METAL_SHADER_ZLIB)
  endif()
  target_include_directories(MNNMetal PRIVATE ${MNN_METAL_SHADER_DATA_DIR})
endif()
if(MNN_METAL_TENSOR)
  target_compile_options(MNNMetal PRIVATE -DMNN_METAL_TENSOR)
endif()
if(MNN_METAL_OP_PROFILE)
  target_compile_options(MNNMetal PRIVATE -DMNN_METAL_OP_PROFILE=1)
endif()
set_property(TARGET MNNMetal APPEND_STRING PROPERTY COMPILE_FLAGS "-fobjc-arc")

list(APPEND MNN_OBJECTS_TO_LINK $<TARGET_OBJECTS:MNNMetal>)
