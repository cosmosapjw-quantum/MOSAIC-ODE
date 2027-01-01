cmake_minimum_required(VERSION 3.22)
project(MOSAIC_ODE LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(WEAVEODE_ENABLE_WARNINGS "Enable strict compiler warnings" ON)

option(WEAVEODE_ENABLE_CUDA "Build optional CUDA device kernels" OFF)
option(WEAVEODE_ENABLE_NVRTC "Build optional NVRTC runtime RHS compiler helper" OFF)
option(WEAVEODE_ENABLE_LIBTORCH "Build optional LibTorch C++20/CUDA bridge target and smoke test" OFF)
option(MOSAIC_PACKAGE_GPU "Build relocatable LibTorch/CUDA companion libraries for the wheel" OFF)

if(WEAVEODE_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "WEAVEODE_ENABLE_CUDA=ON but no CUDA compiler was found")
  endif()
  if(NOT WEAVEODE_ENABLE_LIBTORCH AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native")
  endif()
  enable_language(CUDA)
  add_library(weaveode_cuda OBJECT
    cuda/candidate_score.cu
    cuda/vector_candidate_score.cu
    cuda/topology_h0.cu
    cuda/online_low_rank.cu
    cuda/block_krylov.cu
    cuda/conditional_graph.cu)
  target_include_directories(weaveode_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(weaveode_cuda PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
endif()

add_library(weaveode_core STATIC
  cpp/core.cpp
  cpp/capabilities.cpp
  cpp/routing/work_model.cpp
  cpp/cowork/companion_loader.cpp
  cpp/cowork/rhs_ast.cpp
  cpp/cowork/integrated_driver.cpp
  cpp/integrators/dopri5_session.cpp
  cpp/integrators/lawson_exp.cpp
  cpp/integrators/rodas5p_causal.cpp
  cpp/integrators/bdf_nordsieck.cpp
  cpp/integrators/poly_session.cpp)
target_include_directories(weaveode_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(weaveode_core PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(weaveode_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(weaveode_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(weaveode_c_api_smoke tests/c/test_c_api.c)
target_link_libraries(weaveode_c_api_smoke PRIVATE weaveode_core)
target_include_directories(weaveode_c_api_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(weaveode_c_api_smoke PROPERTIES LINKER_LANGUAGE CXX)

enable_testing()
add_test(NAME c_api_smoke COMMAND weaveode_c_api_smoke)

add_executable(weaveode_candidate_bundle_smoke tests/cpp/test_candidate_bundle.cpp)
target_link_libraries(weaveode_candidate_bundle_smoke PRIVATE weaveode_core)
target_include_directories(weaveode_candidate_bundle_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME candidate_bundle_smoke COMMAND weaveode_candidate_bundle_smoke)

add_executable(weaveode_c_api_v2_smoke tests/c/test_c_api_v2.c)
target_link_libraries(weaveode_c_api_v2_smoke PRIVATE weaveode_core)
target_include_directories(weaveode_c_api_v2_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(weaveode_c_api_v2_smoke PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  LINKER_LANGUAGE CXX)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(weaveode_c_api_v2_smoke PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME c_api_v2_smoke COMMAND weaveode_c_api_v2_smoke)

add_executable(weaveode_capabilities_units_test tests/cpp/test_capabilities_and_units.cpp)
target_link_libraries(weaveode_capabilities_units_test PRIVATE weaveode_core)
target_include_directories(weaveode_capabilities_units_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(weaveode_capabilities_units_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME capabilities_and_units COMMAND weaveode_capabilities_units_test)

add_executable(weaveode_poly_cpu_backbone_test tests/cpp/test_poly_cpu_backbone.cpp)
target_link_libraries(weaveode_poly_cpu_backbone_test PRIVATE weaveode_core)
target_include_directories(weaveode_poly_cpu_backbone_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(weaveode_poly_cpu_backbone_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME poly_cpu_backbone COMMAND weaveode_poly_cpu_backbone_test)

add_executable(weaveode_rodas5p_persistent_session_test tests/cpp/test_rodas5p_persistent_session.cpp)
target_link_libraries(weaveode_rodas5p_persistent_session_test PRIVATE weaveode_core)
target_include_directories(weaveode_rodas5p_persistent_session_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(weaveode_rodas5p_persistent_session_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME rodas5p_persistent_session COMMAND weaveode_rodas5p_persistent_session_test)

add_executable(weaveode_dense_events_autoswitch_test tests/cpp/test_dense_events_autoswitch.cpp)
target_link_libraries(weaveode_dense_events_autoswitch_test PRIVATE weaveode_core)
target_include_directories(weaveode_dense_events_autoswitch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(weaveode_dense_events_autoswitch_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME dense_events_autoswitch COMMAND weaveode_dense_events_autoswitch_test)

add_executable(weaveode_companion_loader_test tests/cpp/test_companion_loader.cpp)
target_link_libraries(weaveode_companion_loader_test PRIVATE weaveode_core)
target_include_directories(weaveode_companion_loader_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(weaveode_companion_loader_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME companion_loader COMMAND weaveode_companion_loader_test)

add_executable(weaveode_nvrtc_fast_ode tests/cuda/test_nvrtc_fast_ode.cpp)
target_link_libraries(weaveode_nvrtc_fast_ode PRIVATE weaveode_core ${CMAKE_DL_LIBS})
target_include_directories(weaveode_nvrtc_fast_ode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(weaveode_nvrtc_fast_ode PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME nvrtc_fast_ode COMMAND weaveode_nvrtc_fast_ode)

if(WEAVEODE_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(mosaic_cuda_fast SHARED
    cuda/nd_shadow_probe.cu
    cuda/block_banded_pcr.cu
    cuda/pde_window_precond.cu
    cuda/vector_topology_homotopy.cu
    cuda/vector_online_graph.cu
    cuda/device_trajectory_kernels.cu
    cuda/closed_loop_jfnk.cu
    cuda/fast_companion_api.cu)
  target_include_directories(mosaic_cuda_fast PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mosaic_cuda_fast PRIVATE weaveode_core CUDA::cudart)
  target_link_options(mosaic_cuda_fast PRIVATE
    "-Wl,--exclude-libs,ALL"
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cuda/mosaic_cuda_fast.map")
  set_target_properties(mosaic_cuda_fast PROPERTIES
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cuda/mosaic_cuda_fast.map")
  set_source_files_properties(
    cuda/nd_shadow_probe.cu
    cuda/block_banded_pcr.cu
    cuda/pde_window_precond.cu
    cuda/vector_topology_homotopy.cu
    cuda/vector_online_graph.cu
    cuda/device_trajectory_kernels.cu
    cuda/closed_loop_jfnk.cu
    PROPERTIES COMPILE_OPTIONS "--fmad=false")
  set_target_properties(mosaic_cuda_fast PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  if(MOSAIC_PACKAGE_GPU)
    set_target_properties(mosaic_cuda_fast PROPERTIES
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH "$ORIGIN/../nvidia/cuda_runtime/lib;$ORIGIN/../nvidia/cu13/lib")
  endif()

  add_executable(weaveode_nd_shadow_probe tests/cuda/test_nd_shadow_probe.cpp)
  target_link_libraries(weaveode_nd_shadow_probe PRIVATE weaveode_core ${CMAKE_DL_LIBS})
  target_include_directories(weaveode_nd_shadow_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(WEAVEODE_ENABLE_WARNINGS)
    target_compile_options(weaveode_nd_shadow_probe PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME nd_shadow_probe COMMAND weaveode_nd_shadow_probe)
  set_tests_properties(nd_shadow_probe PROPERTIES
    ENVIRONMENT "MOSAIC_CUDA_FAST_LIB=$<TARGET_FILE:mosaic_cuda_fast>")

  add_executable(weaveode_full_dim_pde_kernels tests/cuda/test_full_dim_pde_kernels.cpp)
  target_link_libraries(weaveode_full_dim_pde_kernels PRIVATE weaveode_core ${CMAKE_DL_LIBS})
  target_include_directories(weaveode_full_dim_pde_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(WEAVEODE_ENABLE_WARNINGS)
    target_compile_options(weaveode_full_dim_pde_kernels PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME full_dim_pde_kernels COMMAND weaveode_full_dim_pde_kernels)
  set_tests_properties(full_dim_pde_kernels PROPERTIES
    ENVIRONMENT "MOSAIC_CUDA_FAST_LIB=$<TARGET_FILE:mosaic_cuda_fast>")

  add_executable(weaveode_vector_modules tests/cuda/test_vector_modules.cpp)
  target_link_libraries(weaveode_vector_modules PRIVATE weaveode_core ${CMAKE_DL_LIBS})
  target_include_directories(weaveode_vector_modules PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(WEAVEODE_ENABLE_WARNINGS)
    target_compile_options(weaveode_vector_modules PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME vector_modules COMMAND weaveode_vector_modules)
  set_tests_properties(vector_modules PROPERTIES
    ENVIRONMENT "MOSAIC_CUDA_FAST_LIB=$<TARGET_FILE:mosaic_cuda_fast>")

  add_executable(weaveode_device_trajectory_kernels tests/cuda/test_device_trajectory_kernels.cpp)
  target_link_libraries(weaveode_device_trajectory_kernels PRIVATE weaveode_core ${CMAKE_DL_LIBS})
  target_include_directories(weaveode_device_trajectory_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(WEAVEODE_ENABLE_WARNINGS)
    target_compile_options(weaveode_device_trajectory_kernels PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME device_trajectory_kernels COMMAND weaveode_device_trajectory_kernels)
  set_tests_properties(device_trajectory_kernels PROPERTIES
    ENVIRONMENT "MOSAIC_CUDA_FAST_LIB=$<TARGET_FILE:mosaic_cuda_fast>")

  add_executable(weaveode_closed_loop_jfnk tests/cuda/test_closed_loop_jfnk.cpp)
  target_link_libraries(weaveode_closed_loop_jfnk PRIVATE weaveode_core ${CMAKE_DL_LIBS})
  target_include_directories(weaveode_closed_loop_jfnk PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(WEAVEODE_ENABLE_WARNINGS)
    target_compile_options(weaveode_closed_loop_jfnk PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME closed_loop_jfnk COMMAND weaveode_closed_loop_jfnk)
  set_tests_properties(closed_loop_jfnk PROPERTIES
    ENVIRONMENT "MOSAIC_CUDA_FAST_LIB=$<TARGET_FILE:mosaic_cuda_fast>")

  add_executable(weaveode_recovery_pivoted_schur tests/cuda/test_recovery_pivoted_schur.cu)
  target_include_directories(weaveode_recovery_pivoted_schur PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(weaveode_recovery_pivoted_schur PRIVATE CUDA::cudart)
  set_source_files_properties(tests/cuda/test_recovery_pivoted_schur.cu PROPERTIES
    COMPILE_OPTIONS "--fmad=false")
  set_target_properties(weaveode_recovery_pivoted_schur PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  add_test(NAME recovery_pivoted_schur COMMAND weaveode_recovery_pivoted_schur)
endif()

if(WEAVEODE_ENABLE_NVRTC)
  find_package(CUDAToolkit REQUIRED)
  add_library(weaveode_nvrtc STATIC cuda/runtime_rhs_nvrtc.cpp)
  target_compile_definitions(weaveode_nvrtc PRIVATE WEAVEODE_ENABLE_NVRTC=1)
  target_link_libraries(weaveode_nvrtc PRIVATE CUDA::nvrtc)
  set_target_properties(weaveode_nvrtc PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if(WEAVEODE_ENABLE_CUDA AND WEAVEODE_ENABLE_NVRTC)
  find_package(CUDAToolkit REQUIRED)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  add_library(mosaic_nvrtc_fast SHARED
    cuda/nvrtc_fast_companion.cpp)
  target_include_directories(mosaic_nvrtc_fast PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mosaic_nvrtc_fast PRIVATE
    weaveode_core CUDA::cudart CUDA::nvrtc CUDA::cuda_driver OpenSSL::Crypto)
  target_link_options(mosaic_nvrtc_fast PRIVATE
    "-Wl,--exclude-libs,ALL"
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cuda/mosaic_nvrtc_fast.map")
  set_target_properties(mosaic_nvrtc_fast PROPERTIES
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cuda/mosaic_nvrtc_fast.map"
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  if(WEAVEODE_ENABLE_WARNINGS)
    target_compile_options(mosaic_nvrtc_fast PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  if(MOSAIC_PACKAGE_GPU)
    set_target_properties(mosaic_nvrtc_fast PROPERTIES
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH "$ORIGIN/../nvidia/cuda_runtime/lib;$ORIGIN/../nvidia/cuda_nvrtc/lib;$ORIGIN/../nvidia/cu13/lib")
  endif()
  set_tests_properties(nvrtc_fast_ode PROPERTIES
    ENVIRONMENT "MOSAIC_CUDA_NVRTC_LIB=$<TARGET_FILE:mosaic_nvrtc_fast>;MOSAIC_NVRTC_EXPECT_GPU=1")
endif()

if(WEAVEODE_ENABLE_LIBTORCH)
  if(NOT DEFINED Torch_DIR)
    set(_WEAVEODE_PYTHON "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
      set(_WEAVEODE_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
    else()
      find_package(Python3 COMPONENTS Interpreter QUIET)
      if(Python3_FOUND)
        set(_WEAVEODE_PYTHON "${Python3_EXECUTABLE}")
      endif()
    endif()
    if(_WEAVEODE_PYTHON)
      execute_process(
        COMMAND "${_WEAVEODE_PYTHON}" -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE _TORCH_CMAKE_PREFIX
        RESULT_VARIABLE _TORCH_PREFIX_RC
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
      if(_TORCH_PREFIX_RC EQUAL 0 AND _TORCH_CMAKE_PREFIX)
        list(PREPEND CMAKE_PREFIX_PATH "${_TORCH_CMAKE_PREFIX}")
      endif()
    endif()
  endif()
  find_package(Torch REQUIRED)
  get_filename_component(_TORCH_PREFIX_REAL "${TORCH_INSTALL_PREFIX}" REALPATH)
  file(GLOB _WEAVEODE_NVIDIA_LIBDIRS
    "${_TORCH_PREFIX_REAL}/../nvidia/*/lib"
    "${_TORCH_PREFIX_REAL}/../nvidia/*/lib64")
  set(_WEAVEODE_LIBTORCH_RPATHS "${_TORCH_PREFIX_REAL}/lib")
  set(_WEAVEODE_LIBTORCH_LINK_FLAGS "-Wl,-rpath-link,${_TORCH_PREFIX_REAL}/lib")
  foreach(_nvdir IN LISTS _WEAVEODE_NVIDIA_LIBDIRS)
    list(APPEND _WEAVEODE_LIBTORCH_RPATHS "${_nvdir}")
    list(APPEND _WEAVEODE_LIBTORCH_LINK_FLAGS "-Wl,-rpath-link,${_nvdir}")
  endforeach()
  list(APPEND _WEAVEODE_LIBTORCH_LINK_FLAGS "-Wl,--allow-shlib-undefined")

  add_executable(weaveode_libtorch_bridge_smoke tests/cpp/test_libtorch_bridge.cpp)
  target_link_libraries(weaveode_libtorch_bridge_smoke PRIVATE weaveode_core "${TORCH_LIBRARIES}")
  target_include_directories(weaveode_libtorch_bridge_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(WEAVEODE_ENABLE_CUDA)
    target_compile_definitions(weaveode_libtorch_bridge_smoke PRIVATE WEAVEODE_LIBTORCH_HAS_CUDA=1)
  endif()
  target_link_options(weaveode_libtorch_bridge_smoke PRIVATE ${_WEAVEODE_LIBTORCH_LINK_FLAGS})
  set_target_properties(weaveode_libtorch_bridge_smoke PROPERTIES
    BUILD_RPATH "${_WEAVEODE_LIBTORCH_RPATHS}")
  add_test(NAME libtorch_bridge_smoke COMMAND weaveode_libtorch_bridge_smoke)
endif()

if(WEAVEODE_ENABLE_LIBTORCH AND WEAVEODE_ENABLE_CUDA AND WEAVEODE_ENABLE_NVRTC)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  if(MOSAIC_PACKAGE_GPU)
    add_library(mosaic_gpu SHARED cuda/device_arena.cpp cuda/nvrtc_cache.cpp cuda/package_probe.cpp)
    set_target_properties(mosaic_gpu PROPERTIES
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH "$ORIGIN/../torch/lib;$ORIGIN/../nvidia/cu13/lib;$ORIGIN/../nvidia/cuda_runtime/lib;$ORIGIN/../nvidia/cuda_nvrtc/lib")
    target_link_options(mosaic_gpu PRIVATE ${_WEAVEODE_LIBTORCH_LINK_FLAGS})
  else()
    add_library(mosaic_gpu STATIC cuda/device_arena.cpp cuda/nvrtc_cache.cpp)
  endif()
  target_link_libraries(mosaic_gpu PUBLIC weaveode_core CUDA::cudart
    PRIVATE weaveode_nvrtc CUDA::nvrtc CUDA::cuda_driver OpenSSL::Crypto "${TORCH_LIBRARIES}")
  function(mosaic_gpu_test name source)
    add_executable(weaveode_${name} ${source})
    target_link_libraries(weaveode_${name} PRIVATE mosaic_gpu)
    target_link_options(weaveode_${name} PRIVATE ${_WEAVEODE_LIBTORCH_LINK_FLAGS})
    set_target_properties(weaveode_${name} PROPERTIES BUILD_RPATH "${_WEAVEODE_LIBTORCH_RPATHS}")
    add_test(NAME ${name} COMMAND weaveode_${name})
  endfunction()
  mosaic_gpu_test(arena_nvrtc_parity tests/cuda/test_arena_nvrtc_parity.cpp)
  if(TARGET CUDA::cupti)
    target_link_libraries(weaveode_arena_nvrtc_parity PRIVATE CUDA::cupti)
    target_compile_definitions(weaveode_arena_nvrtc_parity PRIVATE MOSAIC_CUPTI)
  endif()
endif()

if(TARGET mosaic_gpu)
  target_sources(mosaic_gpu PRIVATE cpp/cowork/cowork_scheduler.cpp cuda/shadow_regime_probe.cu)
  set_target_properties(mosaic_gpu PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  mosaic_gpu_test(cowork_switcher tests/cpp/test_cowork_switcher.cpp)
  if(TARGET mosaic_cuda_fast)
    set_tests_properties(cowork_switcher PROPERTIES
      ENVIRONMENT "MOSAIC_CUDA_FAST_LIB=$<TARGET_FILE:mosaic_cuda_fast>")
  endif()
endif()
if(TARGET mosaic_gpu)
  target_sources(mosaic_gpu PRIVATE cuda/causal_stage_sweep.cu)
  set_source_files_properties(cuda/causal_stage_sweep.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
  mosaic_gpu_test(window_and_causal tests/cuda/test_window.cpp)
endif()
if(TARGET mosaic_gpu)
  target_sources(mosaic_gpu PRIVATE cuda/reduced_topology.cu)
  mosaic_gpu_test(topology_eess tests/cuda/test_topology_eess.cpp)
  # See node report for qualified scope.
endif()
if(TARGET mosaic_gpu)
  target_sources(mosaic_gpu PRIVATE cuda/homotopy.cu)
  mosaic_gpu_test(homotopy tests/cuda/test_homotopy.cpp)
  # See node report for qualified scope.
endif()
if(TARGET mosaic_gpu)
  target_sources(mosaic_gpu PRIVATE cuda/shared_krylov.cu)
  mosaic_gpu_test(shared_krylov tests/cuda/test_shared_krylov.cpp)
  # See node report for qualified scope.
endif()
if(TARGET mosaic_gpu)
  target_sources(mosaic_gpu PRIVATE cuda/online_adapter.cu)
  mosaic_gpu_test(online_adapter tests/cuda/test_online_adapter.cpp)
  set_source_files_properties(cuda/online_adapter.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
endif()
if(TARGET mosaic_gpu)
  target_sources(mosaic_gpu PRIVATE cuda/graph_epoch.cu)
  mosaic_gpu_test(graph_epoch tests/cuda/test_graph_epoch.cpp)
  # See node report for qualified scope.
endif()

add_executable(mosaic_cohort_cpu EXCLUDE_FROM_ALL benchmarks/cohort_cpu.cpp)
target_link_libraries(mosaic_cohort_cpu PRIVATE weaveode_core)

add_executable(mosaic_cohort_cpu_v10r EXCLUDE_FROM_ALL benchmarks/cohort_cpu_v10r.cpp)
target_link_libraries(mosaic_cohort_cpu_v10r PRIVATE weaveode_core)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(mosaic_cohort_cpu_v10r PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(mosaic_cohort_cpu_v10p EXCLUDE_FROM_ALL benchmarks/cohort_cpu_v10p.cpp)
target_link_libraries(mosaic_cohort_cpu_v10p PRIVATE weaveode_core)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(mosaic_cohort_cpu_v10p PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(mosaic_cohort_cowork_v10r EXCLUDE_FROM_ALL benchmarks/cohort_cowork_v10r.cpp)
target_link_libraries(mosaic_cohort_cowork_v10r PRIVATE weaveode_core ${CMAKE_DL_LIBS})
target_include_directories(mosaic_cohort_cowork_v10r PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(mosaic_cohort_cowork_v10r PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(mosaic_cohort_cowork_v10p EXCLUDE_FROM_ALL benchmarks/cohort_cowork_v10p.cpp)
target_link_libraries(mosaic_cohort_cowork_v10p PRIVATE weaveode_core ${CMAKE_DL_LIBS})
target_include_directories(mosaic_cohort_cowork_v10p PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(mosaic_cohort_cowork_v10p PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(mosaic_native_factorial_driver benchmarks/native_factorial_driver.cpp)
target_link_libraries(mosaic_native_factorial_driver PRIVATE weaveode_core ${CMAKE_DL_LIBS})
target_include_directories(mosaic_native_factorial_driver PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WEAVEODE_ENABLE_WARNINGS)
  target_compile_options(mosaic_native_factorial_driver PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_test(NAME native_factorial_driver_base
  COMMAND mosaic_native_factorial_driver --flags B --case 0 --tau 1e-4 --rtol 1e-4 --atol 1e-6 --ic-builtin --no-stdout-traj)

# P05/P06 research targets. Keep the default runtime, ABI and wheel independent
# of the candidate, even when the CUDA research library is built.
add_executable(mosaic_p56_cpu_test tests/cpp/test_p56_cpu.cpp)
add_test(NAME p56_cpu_pi COMMAND mosaic_p56_cpu_test)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(mosaic_p56_cohort benchmarks/p56_cohort.cpp)
  target_link_libraries(mosaic_p56_cohort PRIVATE ${CMAKE_DL_LIBS})
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mosaic_p56_cohort PRIVATE -ffp-contract=off)
    target_compile_options(mosaic_p56_cpu_test PRIVATE -ffp-contract=off)
  endif()
  if(WEAVEODE_ENABLE_CUDA)
    add_library(mosaic_p56_cuda SHARED benchmarks/p56_cuda.cu)
    add_executable(mosaic_p56_schur_test tests/cuda/test_p56_schur.cu)
    foreach(p56_target mosaic_p56_cuda mosaic_p56_schur_test)
      set_target_properties(${p56_target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
      target_compile_options(${p56_target} PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>)
    endforeach()
    add_test(NAME p56_cooperative_schur COMMAND mosaic_p56_schur_test)
  endif()
endif()

# P57 research-only driver. CUDA initialization may overlap CPU integration.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(Threads REQUIRED)
  add_executable(mosaic_p57_cohort benchmarks/p57_cohort.cpp)
  target_link_libraries(mosaic_p57_cohort PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mosaic_p57_cohort PRIVATE -ffp-contract=off)
  endif()
  if(WEAVEODE_ENABLE_CUDA)
    add_library(mosaic_p57_cuda SHARED benchmarks/p57_cuda.cu)
    add_executable(mosaic_p57_cached_test tests/cuda/test_p57_cached.cu)
    foreach(p57_target mosaic_p57_cuda mosaic_p57_cached_test)
      set_target_properties(${p57_target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
      target_compile_options(${p57_target} PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>)
    endforeach()
    add_test(NAME p57_cached_schur COMMAND mosaic_p57_cached_test)
  endif()
endif()

# P58 diagnostics are opt-in and have no effect on the installed solver.
option(MOSAIC_P58_RESEARCH "Build Linux single-IVP crossover diagnostics" OFF)
if(MOSAIC_P58_RESEARCH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(mosaic_p58_recovery benchmarks/p58_recovery.cpp)
  target_link_libraries(mosaic_p58_recovery PRIVATE weaveode_core Threads::Threads ${CMAKE_DL_LIBS})
  target_include_directories(mosaic_p58_recovery PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(mosaic_p58_recovery PRIVATE -ffp-contract=off)
  add_executable(mosaic_p58_transfer benchmarks/p58_transfer.cpp)
  target_link_libraries(mosaic_p58_transfer PRIVATE weaveode_core Threads::Threads ${CMAKE_DL_LIBS})
  target_include_directories(mosaic_p58_transfer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(mosaic_p58_transfer PRIVATE -ffp-contract=off)
  find_path(P58_CBLAS_INCLUDE cblas.h)
  find_library(P58_BLAS openblas)
  if(P58_BLAS AND P58_CBLAS_INCLUDE)
    add_executable(mosaic_p58_geo_cpu benchmarks/p58_geo_cpu.cpp)
    target_include_directories(mosaic_p58_geo_cpu PRIVATE ${P58_CBLAS_INCLUDE})
    target_link_libraries(mosaic_p58_geo_cpu PRIVATE ${P58_BLAS})
    target_compile_options(mosaic_p58_geo_cpu PRIVATE -ffp-contract=off)
    if(WEAVEODE_ENABLE_CUDA)
      add_executable(mosaic_p58_geo_gpu benchmarks/p58_geo.cu)
      target_include_directories(mosaic_p58_geo_gpu PRIVATE ${P58_CBLAS_INCLUDE})
      target_link_libraries(mosaic_p58_geo_gpu PRIVATE ${P58_BLAS})
      set_target_properties(mosaic_p58_geo_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
      target_compile_options(mosaic_p58_geo_gpu PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>)
    endif()
  endif()
  add_executable(mosaic_p58_chain benchmarks/p58_chain.cpp)
  target_include_directories(mosaic_p58_chain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_executable(mosaic_p58_cohort benchmarks/p57_cohort.cpp)
  target_compile_definitions(mosaic_p58_cohort PRIVATE MOSAIC_P58)
  target_compile_options(mosaic_p58_cohort PRIVATE -ffp-contract=off)
  target_link_libraries(mosaic_p58_cohort PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  if(WEAVEODE_ENABLE_CUDA)
    foreach(suffix small register)
      add_library(mosaic_p58_${suffix} SHARED benchmarks/p58_small.cu)
      add_executable(mosaic_p58_${suffix}_test tests/cuda/test_p58_small.cu)
      foreach(t mosaic_p58_${suffix} mosaic_p58_${suffix}_test)
        set_target_properties(${t} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        target_compile_options(${t} PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>)
        if(suffix STREQUAL "register")
          target_compile_definitions(${t} PRIVATE MOSAIC_P58_REGISTER)
        endif()
      endforeach()
      add_test(NAME p58_${suffix} COMMAND mosaic_p58_${suffix}_test)
    endforeach()
  endif()
endif()
