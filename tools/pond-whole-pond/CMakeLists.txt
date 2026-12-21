cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()
project(PondWholePond LANGUAGES CXX CUDA)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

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

# One definition set for training, evaluation and the Godot bridge: the
# 15-request chooser interface, the local clearance certificate (guard and
# senses), and no legacy approach penalty.
set(whole_pond_definitions CUDARL_WHOLE_POND=1 CUDARL_RELIABLE_CHOOSER=1 CUDARL_APPENDED_COVERAGE=1
    CUDARL_LOCAL_WET_CLEARANCE=1 CUDARL_LOCAL_CAPSULE_FOOTPRINT=1 CUDARL_CERTIFY_CAPSULE=1)

add_executable(whole_pond_train train.cu
    "${source_root}/nn/mlp_gpu.cu" "${source_root}/nn/gemm.cu" "${source_root}/nn/adam.cu"
    "${source_root}/rl/ppo_kernels.cu" "${source_root}/core/checkpoint.cpp")
set_target_properties(whole_pond_train PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Static)
target_compile_features(whole_pond_train PRIVATE cxx_std_17)
# Section pruning returns the identical gap value (it only skips sections
# that cannot lower the running minimum), so GPU guards match CPU evaluation.
target_compile_definitions(whole_pond_train PRIVATE ${whole_pond_definitions} CUDARL_PARALLEL_FORECAST=1)
target_include_directories(whole_pond_train PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
# Match host arithmetic so CPU evaluation reproduces GPU training physics.
set_property(SOURCE train.cu APPEND PROPERTY COMPILE_OPTIONS --fmad=false)

add_executable(whole_pond_evaluate evaluate.cpp "${source_root}/core/checkpoint.cpp")
target_compile_features(whole_pond_evaluate PRIVATE cxx_std_17)
target_compile_definitions(whole_pond_evaluate PRIVATE ${whole_pond_definitions})
target_include_directories(whole_pond_evaluate PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(whole_pond_evaluate PRIVATE Threads::Threads)

# Heading-commit chooser (version 3): the same trainer and evaluator, with
# actions that pick a held target heading instead of a course rate.
add_executable(whole_pond_commit_train train.cu
    "${source_root}/nn/mlp_gpu.cu" "${source_root}/nn/gemm.cu" "${source_root}/nn/adam.cu"
    "${source_root}/rl/ppo_kernels.cu" "${source_root}/core/checkpoint.cpp")
set_target_properties(whole_pond_commit_train PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Static)
target_compile_features(whole_pond_commit_train PRIVATE cxx_std_17)
target_compile_definitions(whole_pond_commit_train PRIVATE ${whole_pond_definitions} CUDARL_PARALLEL_FORECAST=1 CUDARL_WHOLE_POND_COMMIT=1)
target_include_directories(whole_pond_commit_train PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(whole_pond_commit_evaluate evaluate.cpp "${source_root}/core/checkpoint.cpp")
target_compile_features(whole_pond_commit_evaluate PRIVATE cxx_std_17)
target_compile_definitions(whole_pond_commit_evaluate PRIVATE ${whole_pond_definitions} CUDARL_WHOLE_POND_COMMIT=1)
target_include_directories(whole_pond_commit_evaluate PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(whole_pond_commit_evaluate PRIVATE Threads::Threads)

# Visit-memory chooser (version 4): heading commit plus a whole-pond memory of
# when each patch was last visited and long-range senses of it.
add_executable(whole_pond_stale_train train.cu
    "${source_root}/nn/mlp_gpu.cu" "${source_root}/nn/gemm.cu" "${source_root}/nn/adam.cu"
    "${source_root}/rl/ppo_kernels.cu" "${source_root}/core/checkpoint.cpp")
set_target_properties(whole_pond_stale_train PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Static)
target_compile_features(whole_pond_stale_train PRIVATE cxx_std_17)
target_compile_definitions(whole_pond_stale_train PRIVATE ${whole_pond_definitions} CUDARL_PARALLEL_FORECAST=1 CUDARL_WHOLE_POND_COMMIT=1 CUDARL_WHOLE_POND_STALE=1)
target_include_directories(whole_pond_stale_train PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(whole_pond_stale_evaluate evaluate.cpp "${source_root}/core/checkpoint.cpp")
target_compile_features(whole_pond_stale_evaluate PRIVATE cxx_std_17)
target_compile_definitions(whole_pond_stale_evaluate PRIVATE ${whole_pond_definitions} CUDARL_WHOLE_POND_COMMIT=1 CUDARL_WHOLE_POND_STALE=1)
target_include_directories(whole_pond_stale_evaluate PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(whole_pond_stale_evaluate PRIVATE Threads::Threads)
