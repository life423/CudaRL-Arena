cmake_minimum_required(VERSION 3.24)
project(DecoderOscillatorV3 LANGUAGES CXX)
option(CUDARL_DECODER_OSCILLATOR_V3 "Isolated frozen oscillator replay" OFF)
if(NOT CUDARL_DECODER_OSCILLATOR_V3)
    return()
endif()

# The original diagnostic is hash-pinned and has no library target. Reuse its
# trial definitions, sampling and scorer verbatim, excluding its decoder loop,
# batch entry point and main. No change to any previous experiment or runtime.
set(driver "${CMAKE_CURRENT_SOURCE_DIR}/../map.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${driver}")
file(SHA256 "${driver}" driver_sha)
if(NOT driver_sha STREQUAL "ce33d32dcf331a6f76d70cdffdd31024c9ac8e2007dd3c485354e949cafc817f")
    message(FATAL_ERROR "Unexpected v1 map implementation")
endif()
file(READ "${driver}" v1)
string(FIND "${v1}" "void diagnostic_decision(" decode)
string(FIND "${v1}" "struct Stats {" stats)
string(FIND "${v1}" "void batch(" entry)
math(EXPR scoring_length "${entry}-${stats}")
string(SUBSTRING "${v1}" 0 ${decode} top)
string(SUBSTRING "${v1}" ${stats} ${scoring_length} scoring)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/v1_scoring.h" "${top}\n${scoring}\n} // namespace stall_map\n")
set(CUDARL_DECODER_STALL_MAP ON CACHE BOOL "Use frozen replay configuration" FORCE)
add_subdirectory(.. harness)
set_target_properties(decoder_map PROPERTIES OUTPUT_NAME decoder_map_v3
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/oscillator.cpp;${CMAKE_CURRENT_SOURCE_DIR}/../../../src/core/checkpoint.cpp")
target_include_directories(decoder_map PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_BINARY_DIR}")
