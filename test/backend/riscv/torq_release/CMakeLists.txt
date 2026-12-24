cmake_minimum_required(VERSION 3.16)
project(MNNTorqReleaseTest LANGUAGES C CXX)

# Simulate a toolchain with a scalar ISA in its Release flags.
if (NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()
string(APPEND CMAKE_CXX_FLAGS_RELEASE " -march=rv64gc")
set(MNN_USE_RVV ON CACHE BOOL "")
set(MNN_RVV_TORQ_TILE ON CACHE BOOL "")
set(MNN_BUILD_TOOLS OFF CACHE BOOL "")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../.." mnn)

get_target_property(torq_binary_dir torq_tile BINARY_DIR)
file(STRINGS "${torq_binary_dir}/include/torq_tile/tqt_compile_config.h" rvv REGEX "^#define TORQ_TILE_HAS_RVV 1$")
if (NOT rvv)
    message(FATAL_ERROR "The Release toolchain flags disabled the TORQ-Tile RVV kernels")
endif()
