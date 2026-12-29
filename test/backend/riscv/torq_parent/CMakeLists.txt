cmake_minimum_required(VERSION 3.16)
project(MNNTorqParentTest LANGUAGES C CXX)

# Configure with an RV64 cross toolchain and -DPARENT_TORQ_SOURCE=<pinned checkout>.
if (NOT IS_DIRECTORY "${PARENT_TORQ_SOURCE}/src")
    message(FATAL_ERROR "Set PARENT_TORQ_SOURCE to the TORQ-Tile checkout used by MNN")
endif()
function(add_parent_torq)
    string(APPEND CMAKE_CXX_FLAGS " -march=rv64gcv -mabi=lp64d")
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    add_subdirectory("${PARENT_TORQ_SOURCE}" parent-torq EXCLUDE_FROM_ALL)
endfunction()
add_parent_torq()
get_property(parent_options TARGET torq_tile PROPERTY COMPILE_OPTIONS)

set(MNN_USE_RVV ON CACHE BOOL "")
set(MNN_RVV_TORQ_TILE ON CACHE BOOL "")
set(MNN_BUILD_TOOLS OFF CACHE BOOL "")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../.." mnn)

get_property(options_after TARGET torq_tile PROPERTY COMPILE_OPTIONS)
if (NOT "${options_after}" STREQUAL "${parent_options}")
    message(FATAL_ERROR "MNN modified the parent project's TORQ-Tile compile options")
endif()
get_target_property(rvv_defines MNNRVV COMPILE_DEFINITIONS)
if (NOT "MNN_USE_TORQ_TILE" IN_LIST rvv_defines)
    message(FATAL_ERROR "MNN did not enable the TORQ-Tile adapters")
endif()
get_target_property(cpu_defines MNNCPU COMPILE_DEFINITIONS)
if ("MNN_USE_TORQ_TILE" IN_LIST cpu_defines)
    message(FATAL_ERROR "The generic MNNCPU target must not depend on TORQ-Tile")
endif()

get_target_property(torq_type torq_tile TYPE)
if (NOT MNN_BUILD_SHARED_LIBS AND torq_type STREQUAL "SHARED_LIBRARY")
    get_target_property(mnn_sources MNN SOURCES)
    get_target_property(mnn_links MNN LINK_LIBRARIES)
    if ("$<TARGET_OBJECTS:torq_tile>" IN_LIST mnn_sources OR NOT "torq_tile" IN_LIST mnn_links)
        message(FATAL_ERROR "Static MNN must link the parent's TORQ-Tile shared library without embedding its objects")
    endif()
endif()

if (MNN_BUILD_SHARED_LIBS AND CMAKE_EXECUTABLE_FORMAT STREQUAL "ELF")
    # The enclosing application controls the exported MNN ABI.
    set(parent_map "${CMAKE_CURRENT_SOURCE_DIR}/Parent.map")
    target_link_options(MNN PRIVATE "LINKER:--version-script=${parent_map}")
    set_property(TARGET MNN APPEND PROPERTY LINK_DEPENDS "${parent_map}")
    add_custom_target(check_torq_parent
        COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DMNN_LIB=$<TARGET_FILE:MNN>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/CheckExports.cmake"
        DEPENDS MNN VERBATIM)
else()
    add_custom_target(check_torq_parent DEPENDS MNN)
endif()
