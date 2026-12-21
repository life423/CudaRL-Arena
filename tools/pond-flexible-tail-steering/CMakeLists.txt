cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()
project(PondFlexibleTailSteering LANGUAGES CXX CUDA)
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

# An optimizer session cannot be resumed against changed task, dynamics, math,
# model layout, or generated habitat geometry.
set(task_identity "flexible-tail-steering-session-v6;sm_${CMAKE_CUDA_ARCHITECTURES};fmad=false")
option(CUDARL_TURN_SPEED "Separate rate-response training with graded speed cost" OFF)
option(CUDARL_DIVERSE_REQUESTS "Practice rate transitions and signed initial course errors" OFF)
option(CUDARL_SPEED_ERROR "Research motor with direct signed speed feedback" OFF)
option(CUDARL_SPLIT_MOTOR "Restrict the propulsion outputs to speed and gait state" OFF)
option(CUDARL_HEADING_STEPS "Practice sudden held-heading changes at zero course rate (heading-commit chooser)" OFF)
if(CUDARL_HEADING_STEPS)
    if(NOT CUDARL_TURN_SPEED OR CUDARL_DIVERSE_REQUESTS)
        message(FATAL_ERROR "Heading-step practice uses the turn-speed objective without the diverse schedule")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/heading-steps.cuh")
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/heading-steps.cuh" heading_hash)
    string(APPEND task_identity ";heading-steps-v1;${heading_hash}")
    add_compile_definitions(CUDARL_HEADING_STEPS=1)
    option(CUDARL_HEADING_STEPS_WIDE "Heading-step practice v2: also 135 and 180 degree requests" OFF)
    if(CUDARL_HEADING_STEPS_WIDE)
        string(APPEND task_identity ";heading-steps-v2-wide")
        add_compile_definitions(CUDARL_HEADING_STEPS_WIDE=1)
    endif()
    option(CUDARL_HEADING_STEPS_SLOW "Heading-step practice v3: also 3 and 5 mm/s requests" OFF)
    if(CUDARL_HEADING_STEPS_SLOW)
        string(APPEND task_identity ";heading-steps-v3-slow")
        add_compile_definitions(CUDARL_HEADING_STEPS_SLOW=1 CUDARL_SLOW_SPEEDS=1)
    endif()
endif()
if(CUDARL_SPLIT_MOTOR)
    if(NOT CUDARL_SPEED_ERROR)
        message(FATAL_ERROR "Split motor requires the speed-error parent")
    endif()
    add_compile_definitions(CUDARL_SPLIT_MOTOR=1)
    string(APPEND task_identity ";split-motor-v1")
endif()
if(CUDARL_SPEED_ERROR)
    if(NOT CUDARL_DIVERSE_REQUESTS)
        message(FATAL_ERROR "Direct speed comparison requires the diverse request schedule")
    endif()
    add_compile_definitions(CUDARL_SPEED_ERROR=1)
    string(APPEND task_identity ";motor-speed-error-v1")
endif()
if(CUDARL_DIVERSE_REQUESTS)
    if(NOT CUDARL_TURN_SPEED)
        message(FATAL_ERROR "Diverse practice requires the turn-speed parent objective")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/diverse-requests.cuh")
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/diverse-requests.cuh" sampler_hash)
    string(APPEND task_identity ";diverse-requests-v1;${sampler_hash}")
endif()
if(CUDARL_TURN_SPEED)
    string(APPEND task_identity ";turn-speed-huber-v1")
endif()
foreach(path IN ITEMS train.cu session.cuh
    ../../src/rl/flexible_tail_beat_course.h
    ../../src/rl/flexible_tail_steering_policy.h
    ../../src/rl/flexible_tail_stroke_metrics.h
    ../../src/rl/flexible_tail_bank_observation.h
    ../../src/rl/flexible_tail_fast_steering.h ../../src/rl/flexible_tail_yaw_offset.h
    ../../src/rl/flexible_tail_gait.h ../../src/rl/flexible_tail_navigation.h
    ../../src/rl/flexible_tail_transition.h ../../src/rl/flexible_tail_motor.h
    ../../src/physics/flexible_tail.h ../../src/environment/flexible_tail_clearance.h
    ../../src/environment/pond_geometry_v1.h ../../src/nn/mlp_gpu.cu
    ../../src/nn/gemm.cu ../../src/nn/adam.cu ../../src/rl/gaussian_kernels.cu
    ../../src/rl/gaussian_math.h ../../src/rl/ppo_kernels.cu ../../src/rl/ppo_math.h
    ../../flexible-tail-preview/habitat.json)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${path}")
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${path}" component_hash)
    string(APPEND task_identity ";${component_hash}")
endforeach()
string(SHA256 task_identity_hash "${task_identity}")

add_executable(pond_flexible_tail_steering_ppo train.cu
    "${source_root}/nn/mlp_gpu.cu" "${source_root}/nn/gemm.cu" "${source_root}/nn/adam.cu"
    "${source_root}/rl/gaussian_kernels.cu" "${source_root}/rl/ppo_kernels.cu"
    "${source_root}/core/checkpoint.cpp")
set_target_properties(pond_flexible_tail_steering_ppo PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Static)
target_compile_features(pond_flexible_tail_steering_ppo PRIVATE cxx_std_17)
target_compile_definitions(pond_flexible_tail_steering_ppo PRIVATE
    CUDARL_STEERING_TASK_ID="${task_identity_hash}")
if(CUDARL_TURN_SPEED)
    target_compile_definitions(pond_flexible_tail_steering_ppo PRIVATE CUDARL_TURN_SPEED=1)
endif()
target_include_directories(pond_flexible_tail_steering_ppo PRIVATE
    "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(pond_flexible_tail_steering_ppo PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

add_executable(pond_flexible_tail_steering_evaluate evaluate.cpp "${source_root}/core/checkpoint.cpp")
target_compile_features(pond_flexible_tail_steering_evaluate PRIVATE cxx_std_17)
target_include_directories(pond_flexible_tail_steering_evaluate PRIVATE
    "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(pond_flexible_tail_steering_evaluate PRIVATE Threads::Threads)

if(CUDARL_TURN_SPEED)
    # Standalone evaluation and replay. Both use the unmodified motor decoder.
    add_executable(turn_speed_grid turn-speed-grid.cpp "${source_root}/core/checkpoint.cpp")
    target_compile_features(turn_speed_grid PRIVATE cxx_std_17)
    target_include_directories(turn_speed_grid PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(turn_speed_grid PRIVATE Threads::Threads)
    get_target_property(replay_sources pond_flexible_tail_steering_ppo SOURCES)
    list(REMOVE_ITEM replay_sources train.cu)
    add_executable(turn_speed_replay turn-speed-replay.cu ${replay_sources})
    if(CUDARL_DIVERSE_REQUESTS)
        target_compile_definitions(pond_flexible_tail_steering_ppo PRIVATE CUDARL_DIVERSE_REQUESTS=1)
        target_compile_definitions(turn_speed_replay PRIVATE CUDARL_DIVERSE_REQUESTS=1)
        add_executable(diverse_transfer diverse-transfer.cpp "${source_root}/core/checkpoint.cpp")
        target_compile_features(diverse_transfer PRIVATE cxx_std_17)
        target_include_directories(diverse_transfer PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(diverse_transfer PRIVATE Threads::Threads)
    endif()
    set_target_properties(turn_speed_replay PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Static)
    target_compile_features(turn_speed_replay PRIVATE cxx_std_17)
    target_include_directories(turn_speed_replay PRIVATE "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(turn_speed_replay PRIVATE CUDARL_TURN_SPEED=1 CUDARL_STEERING_TASK_ID="${task_identity_hash}")
    target_compile_options(turn_speed_replay PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
endif()

add_executable(pond_flexible_tail_beat_feedback_check beat-feedback-check.cpp "${source_root}/core/checkpoint.cpp")
target_compile_features(pond_flexible_tail_beat_feedback_check PRIVATE cxx_std_17)
target_include_directories(pond_flexible_tail_beat_feedback_check PRIVATE
    "${source_root}" "${source_root}/nn" "${CMAKE_CURRENT_BINARY_DIR}")
