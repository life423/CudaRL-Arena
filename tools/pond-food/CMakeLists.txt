cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()
project(PondFood LANGUAGES CXX CUDA)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
find_package(CUDAToolkit REQUIRED)

set(source_root "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
set(habitat_path "${CMAKE_CURRENT_SOURCE_DIR}/../../flexible-tail-preview/habitat.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${habitat_path}")
file(READ "${habitat_path}" habitat)
string(JSON habitat_schema GET "${habitat}" schema)
if(NOT habitat_schema EQUAL 1)
    message(FATAL_ERROR "Unsupported flexible-tail habitat descriptor")
endif()
foreach(dimension IN ITEMS water_radius_x_m water_radius_z_m flat_radius_x_m
                           flat_radius_z_m floor_y_m reference_scale_m)
    string(JSON ${dimension} GET "${habitat}" ${dimension})
endforeach()
configure_file("../pond-flexible-tail-check/habitat_config.h.in" habitat_config.h @ONLY)

# The same definitions as the visit-memory (version 4/5) whole-pond chooser.
set(food_definitions CUDARL_WHOLE_POND=1 CUDARL_RELIABLE_CHOOSER=1 CUDARL_APPENDED_COVERAGE=1
    CUDARL_LOCAL_WET_CLEARANCE=1 CUDARL_LOCAL_CAPSULE_FOOTPRINT=1 CUDARL_CERTIFY_CAPSULE=1
    CUDARL_WHOLE_POND_COMMIT=1 CUDARL_WHOLE_POND_STALE=1)

add_executable(food_live_train live_train.cu
    "${source_root}/nn/mlp_gpu.cu" "${source_root}/nn/gemm.cu" "${source_root}/nn/adam.cu"
    "${source_root}/rl/ppo_kernels.cu" "${source_root}/core/checkpoint.cpp")
set_target_properties(food_live_train PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Static)
target_compile_features(food_live_train PRIVATE cxx_std_17)
target_compile_definitions(food_live_train PRIVATE ${food_definitions} CUDARL_PARALLEL_FORECAST=1)
target_include_directories(food_live_train PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
set_property(SOURCE live_train.cu APPEND PROPERTY COMPILE_OPTIONS --fmad=false)
