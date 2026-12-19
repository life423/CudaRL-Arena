cmake_minimum_required(VERSION 3.24)
project(DecoderHeadroomV2 LANGUAGES CXX)
option(CUDARL_DECODER_HEADROOM_V2 "Opt in to the frozen post-tanh trim study" OFF)
if(NOT CUDARL_DECODER_HEADROOM_V2)
    return()
endif()

# Compile the identical v1 driver against an isolated header. Neither the
# production include directory nor any existing study is modified. Fail closed
# if the source used by the frozen map ever changes.
set(native "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/rl/flexible_tail_fast_steering.h")
file(SHA256 "${native}" native_hash)
if(NOT native_hash STREQUAL "a839bba73ce16d845e76f7b7854e03f57e158e810098d5d4848c864894c8ab01")
    message(FATAL_ERROR "Decoder source differs from the pinned v1 study")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${native}")
set(old [=[    const float yaw_latent = world.applied_offset == 0.f ? latent[0] : latent[0] + world.applied_offset;
    world.targets[0] = tanhf(yaw_latent);]=])
set(new [=[    const float b = world.applied_offset;
    world.targets[0] = (1.f - fabsf(b)) * tanhf(latent[0]) + b;]=])
file(READ "${native}" baseline)
string(REPLACE "${old}" "${new}" study "${baseline}")
if(study STREQUAL baseline)
    message(FATAL_ERROR "Active yaw target mix not found")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/private/rl")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/private/rl/flexible_tail_fast_steering.h" "${study}")

# Preserve the v1 internal CLI (same trial schema) and use a separate v2
# executable and launcher. The generated header is private to this target.
set(CUDARL_DECODER_STALL_MAP ON CACHE BOOL "Use existing frozen replay" FORCE)
add_subdirectory(.. harness)
target_include_directories(decoder_map BEFORE PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/private")
set_target_properties(decoder_map PROPERTIES OUTPUT_NAME decoder_map_v2)
