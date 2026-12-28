# Copyright 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

cmake_minimum_required(VERSION 3.31.8)

project(tritontensorrtbackend LANGUAGES C CXX)

# Use C++20 standard as Triton's minimum required.
set(TRITON_MIN_CXX_STANDARD 20 CACHE STRING "The minimum C++ standard which features are requested to build this target.")

#
# Options
#
option(TRITON_ENABLE_GPU "Enable GPU support in backend." ON)
option(TRITON_ENABLE_STATS "Include statistics collections in backend." ON)
option(TRITON_ENABLE_NVTX "Include nvtx markers collection in backend." OFF)
set(TRITON_TENSORRT_LIB_PATHS "" CACHE PATH "Paths to TensorRT libraries. Multiple paths may be specified by separating them with a semicolon.")
set(TRITON_TENSORRT_INCLUDE_PATHS "" CACHE PATH "Paths to TensorRT includes. Multiple paths may be specified by separating them with a semicolon.")

set(TRITON_REPO_ORGANIZATION "https://github.com/triton-inference-server" CACHE STRING "Git repository to pull from")
set(TRITON_BACKEND_REPO_TAG "main" CACHE STRING "Tag for triton-inference-server/backend repo.")
set(TRITON_CORE_REPO_TAG "main" CACHE STRING "Tag for triton-inference-server/core repo.")
set(TRITON_COMMON_REPO_TAG "main" CACHE STRING "Tag for triton-inference-server/common repo.")
set(TRT_MODEL_CONNECT_REPO_TAG "rel-0.1.1" CACHE STRING "TensorRT Model Connect tag or branch to build the SDK from")
set(TRT_MODEL_CONNECT_REPO "https://github.com/NVIDIA/TensorRT-Model-Connect.git" CACHE STRING "TensorRT Model Connect repository to build the SDK from")
# The model families that implement structured_ranking, text_continuation, or
# text_generation, the tasks the backend serves: those with a class in
# families/<family>/runtime that derives from IStructuredRanking,
# ITextContinuation, or ITextGeneration. Some of them link ICU (libicuuc and
# libicui18n), which the Triton image must provide at runtime.
set(TRT_MODEL_CONNECT_FAMILIES
  apertus bailing_hybrid biogpt bloom codegen cohere2_moe cosmos3_edge
  deepseek_ocr deepseek_v2 elf_flow ernie4_5_moe falcon flint gemma glm glm4
  gpt2 gpt_bigcode gpt_neo gpt_neox gpt_oss granite granitemoe hstu hunyuan
  internlm internvl k2_horizon k2_horizon_uno kimi_linear kolibri1 laguna
  lance lfm2 lfm2_moe lfm3 llama llava locateanything mamba mellum
  minicpmv4_6 minimax_m2 mistral mixtral molmo2 mpt muse_glimmer
  nemotron nemotron_bolt nemotron_h nemotron_labs_diffusion nemotron_omni
  olmo olmo2 olmo3 openai_gpt opt pegasus phi phi4_multimodal phi_moe qwen
  qwen2_5_omni qwen3_5 qwen3_5_moe qwen3_8 qwen3_8_flash_next qwen3_omni
  qwen3_vl_moe qwen_moe qwen_vl rwkv smollm3 stablelm starcoder2 t5 t5gemma2
  xglm
  CACHE STRING "TensorRT Model Connect model families to build and install with the backend")
# minicpmv4_6 needs ICU 72 or newer, which RHEL 9 does not ship.
find_package(ICU COMPONENTS uc QUIET)
if(ICU_FOUND AND ICU_VERSION VERSION_LESS 72)
  message(STATUS "Leaving out minicpmv4_6, which needs ICU 72 or newer; found ICU ${ICU_VERSION}")
  list(REMOVE_ITEM TRT_MODEL_CONNECT_FAMILIES minicpmv4_6)
endif()
message(STATUS "TensorRT Model Connect families: ${TRT_MODEL_CONNECT_FAMILIES}")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(TRITON_TENSORRT_BACKEND_LIBNAME triton_tensorrt)
set(TRITON_TENSORRT_BACKEND_INSTALLDIR ${CMAKE_INSTALL_PREFIX}/backends/tensorrt)


if(LINUX)
  file(STRINGS "/etc/os-release" DISTRO_ID_LIKE REGEX "ID_LIKE")
  if(${DISTRO_ID_LIKE} MATCHES "rhel|centos")
    if(${CMAKE_SYSTEM_PROCESSOR} STREQUAL "aarch64")
      set(CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH} "/usr/local/cuda/targets/sbsa-linux/lib")
    else()
      set(CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH} "/usr/local/cuda/targets/x86_64-linux/lib")
    endif()
  endif(${DISTRO_ID_LIKE} MATCHES "rhel|centos")
endif(LINUX)

#
# Dependencies
#
# FetchContent's composability isn't very good. We must include the
# transitive closure of all repos so that we can override the tag.
#
include(FetchContent)

FetchContent_Declare(
  repo-common
  GIT_REPOSITORY ${TRITON_REPO_ORGANIZATION}/common.git
  GIT_TAG ${TRITON_COMMON_REPO_TAG}
)
FetchContent_Declare(
  repo-core
  GIT_REPOSITORY ${TRITON_REPO_ORGANIZATION}/core.git
  GIT_TAG ${TRITON_CORE_REPO_TAG}
)
FetchContent_Declare(
  repo-backend
  GIT_REPOSITORY ${TRITON_REPO_ORGANIZATION}/backend.git
  GIT_TAG ${TRITON_BACKEND_REPO_TAG}
)
FetchContent_MakeAvailable(repo-common repo-core repo-backend)

#
# CUDA
#
if(${TRITON_ENABLE_GPU})
  find_package(CUDAToolkit REQUIRED)
  message(STATUS "Using CUDA ${CUDAToolkit_VERSION}")
  if(NOT DEFINED CUDAToolkit_VERSION)
    message( FATAL_ERROR "Unable to determine CUDAToolkit_VERSION, CMake will exit." )
  endif()

  if(CUDAToolkit_VERSION VERSION_GREATER "10.1" OR CUDAToolkit_VERSION VERSION_EQUAL "10.1")
    add_definitions(-DTRITON_ENABLE_CUDA_GRAPH=1)
  else()
    message(WARNING "CUDA ${CUDAToolkit_VERSION} does not support CUDA graphs.")
  endif()
else()
  message( FATAL_ERROR "TensorRT backend requires TRITON_ENABLE_GPU=1, CMake will exit." )
endif() # TRITON_ENABLE_GPU

if(${TRITON_ENABLE_NVTX})
  add_definitions(-DTRITON_ENABLE_NVTX=1)
endif() # TRITON_ENABLE_NVTX

add_library(
  triton-tensorrt-backend SHARED
  src/tensorrt.cc
  src/shape_tensor.cc
  src/tensorrt_utils.cc
  src/triton_filesystem.cc
  src/shared_library.cc
  src/logging.cc
  src/output_allocator.cc
  src/io_binding_info.cc
  src/plan/instance_state.cc
  src/plan/loader.cc
  src/plan/model.cc
  src/plan/model_instance.cc
  src/plan/model_state.cc
  src/model_connect/model_state.cc
  src/model_connect/instance_state.cc
  src/model_connect/ranking_instance_state.cc
  src/model_connect/text_continuation_instance_state.cc
  src/model_connect/text_generation_instance_state.cc
)
# Shared library implementing the Triton Backend API
configure_file(src/libtriton_tensorrt.ldscript libtriton_tensorrt.ldscript COPYONLY)

target_include_directories(
  triton-tensorrt-backend
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

add_library(
  TritonTensorRTBackend::triton-tensorrt-backend ALIAS triton-tensorrt-backend
)

target_include_directories(
    triton-tensorrt-backend
    PRIVATE ${TRITON_TENSORRT_INCLUDE_PATHS}
  )

target_compile_features(triton-tensorrt-backend PRIVATE cxx_std_${TRITON_MIN_CXX_STANDARD})
target_compile_options(
  triton-tensorrt-backend PRIVATE
  $<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>,$<CXX_COMPILER_ID:GNU>>:
    -Wall -Wextra -Wno-unused-parameter -Wno-type-limits -Wno-deprecated-declarations>
  $<$<CXX_COMPILER_ID:MSVC>:/Wall /D_WIN32_WINNT=0x0A00 /EHsc /Zc:preprocessor>
)

# C/C++ defines that are used directly by this backend.
target_compile_definitions(
    triton-tensorrt-backend
    PRIVATE TRITON_ENABLE_GPU=1
)

if (WIN32)
  set_target_properties(
    triton-tensorrt-backend
    PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      OUTPUT_NAME ${TRITON_TENSORRT_BACKEND_LIBNAME}
      SKIP_BUILD_RPATH TRUE
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH_USE_LINK_PATH FALSE
      INSTALL_RPATH "$\{ORIGIN\}"
  )
else ()
  set_target_properties(
    triton-tensorrt-backend
    PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      OUTPUT_NAME ${TRITON_TENSORRT_BACKEND_LIBNAME}
      SKIP_BUILD_RPATH TRUE
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH_USE_LINK_PATH FALSE
      INSTALL_RPATH "$\{ORIGIN\}"
      LINK_DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libtriton_tensorrt.ldscript
      LINK_FLAGS "-Wl,--version-script libtriton_tensorrt.ldscript"
  )
endif()

FOREACH(p ${TRITON_TENSORRT_LIB_PATHS})
    set(TRITON_TENSORRT_LDFLAGS ${TRITON_TENSORRT_LDFLAGS} "-L${p}")
ENDFOREACH(p)

# NOTE: TRT 10 for Windows added the version suffix to the library names. See the release notes:
# https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html#tensorrt-10
find_library(NVINFER_LIBRARY NAMES nvinfer nvinfer_10 REQUIRED)
find_library(NVINFER_PLUGIN_LIBRARY NAMES nvinfer_plugin nvinfer_plugin_10)
target_link_libraries(
  triton-tensorrt-backend
  PRIVATE
    triton-core-serverapi   # from repo-core
    triton-core-serverstub  # from repo-core
    triton-backend-utils    # from repo-backend
    -lpthread
    ${NVINFER_LIBRARY}
    ${NVINFER_PLUGIN_LIBRARY}
)

target_link_libraries(
    triton-tensorrt-backend
    PRIVATE ${TRITON_TENSORRT_LDFLAGS}
)

target_link_libraries(
    triton-tensorrt-backend
    PRIVATE
      CUDA::cudart
)

#
# TensorRT Multi-Device (MD) support — TRT-28040.
# Links NCCL so the backend can drive a sharded engine across multiple GPUs in
# a single process. NCCL ships in the NGC TensorRT/Triton images. When disabled
# the backend builds with no NCCL dependency and the MD code path is compiled
# out (see TRITON_ENABLE_TRT_MULTI_DEVICE).
#
option(TRITON_ENABLE_TENSORRT_MULTI_DEVICE
       "Enable TensorRT Multi-Device (NCCL) execution" ON)
if(TRITON_ENABLE_TENSORRT_MULTI_DEVICE)
  find_path(NCCL_INCLUDE_DIR
    NAMES nccl.h
    HINTS ${CUDAToolkit_INCLUDE_DIRS} /usr/include /usr/local/cuda/include)
  find_library(NCCL_LIBRARY
    NAMES nccl
    HINTS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64)
  if(NOT NCCL_LIBRARY OR NOT NCCL_INCLUDE_DIR)
    message(FATAL_ERROR
      "NCCL not found (nccl.h / libnccl). Required for "
      "TRITON_ENABLE_TENSORRT_MULTI_DEVICE=ON; set NCCL_INCLUDE_DIR / "
      "NCCL_LIBRARY or pass -DTRITON_ENABLE_TENSORRT_MULTI_DEVICE=OFF.")
  endif()
  message(STATUS "TensorRT Multi-Device enabled: ${NCCL_LIBRARY}")
  target_compile_definitions(triton-tensorrt-backend
    PRIVATE TRITON_ENABLE_TRT_MULTI_DEVICE=1)
  target_include_directories(triton-tensorrt-backend PRIVATE ${NCCL_INCLUDE_DIR})
  target_link_libraries(triton-tensorrt-backend PRIVATE ${NCCL_LIBRARY})
endif()

# The SDK's core libraries and TRT_MODEL_CONNECT_FAMILIES are built from
# TRT_MODEL_CONNECT_REPO_TAG as part of this project and installed beside the
# backend library. The SDK loads model families from the directory of
# libtrtmc_runtime.so.

# The SDK requires nlohmann_json 3.11 or newer while it configures:
# https://github.com/NVIDIA/TensorRT-Model-Connect/blob/main/CMakeLists.txt#L21
# Use an installed copy if there is one. Otherwise fetch it here, because
# third_party builds its copy only at build time, which is too late for the SDK.
# OVERRIDE_FIND_PACKAGE makes the SDK's find_package() use the fetched copy.
#
# TODO: Remove this nlohmann_json block once
# https://github.com/NVIDIA/TensorRT-Model-Connect/pull/4391 is merged and
# TRT_MODEL_CONNECT_REPO_TAG points to a release that includes it. The SDK then
# fetches nlohmann_json itself.
find_package(nlohmann_json 3.11 QUIET)
if(nlohmann_json_FOUND)
  message(STATUS "Using installed nlohmann_json ${nlohmann_json_VERSION}: ${nlohmann_json_DIR}")
else()
  FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW ON
    EXCLUDE_FROM_ALL
    OVERRIDE_FIND_PACKAGE
  )
endif()

# The SDK builds against the same TensorRT headers and library as the backend.
# The RHEL manylinux image installs TensorRT into the CUDA toolkit's include directory.
find_path(TRTMC_TRT_INCLUDE_DIR
  NAMES NvInferRuntime.h
  HINTS ${TRITON_TENSORRT_INCLUDE_PATHS} ${CUDAToolkit_INCLUDE_DIRS}
  REQUIRED
)

set(TRTMC_TRT_LIBRARY ${NVINFER_LIBRARY} CACHE FILEPATH "" FORCE)
# A cache variable, because the SDK's own set(CACHE) call discards a normal
# variable of the same name (policy CMP0126).
set(TRTMC_BUILD_FAMILIES ${TRT_MODEL_CONNECT_FAMILIES} CACHE STRING "" FORCE)
set(TRTMC_BUILD_TESTS OFF)
set(TRTMC_ENABLE_BYOK OFF)

# EXCLUDE_FROM_ALL leaves out the SDK's command-line tools and install rules.
FetchContent_Declare(
  trt-model-connect
  GIT_REPOSITORY ${TRT_MODEL_CONNECT_REPO}
  GIT_TAG ${TRT_MODEL_CONNECT_REPO_TAG}
  GIT_SHALLOW ON
  EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(trt-model-connect)

# The SDK loads its TensorRT backend and the families at runtime, so nothing
# links them. A family can build more than one library (qwen3_8 adds a TensorRT
# plugin), so take every shared library its directory defines.
set(TRTMC_TARGETS trtmc_c trtmc_core trtmc_runtime trtmc_backend_trt)
foreach(FAMILY IN LISTS TRT_MODEL_CONNECT_FAMILIES)
  get_property(FAMILY_TARGETS
    DIRECTORY ${trt-model-connect_SOURCE_DIR}/families/${FAMILY}/runtime
    PROPERTY BUILDSYSTEM_TARGETS)
  foreach(FAMILY_TARGET IN LISTS FAMILY_TARGETS)
    get_target_property(FAMILY_TARGET_TYPE ${FAMILY_TARGET} TYPE)
    if(FAMILY_TARGET_TYPE STREQUAL "SHARED_LIBRARY")
      list(APPEND TRTMC_TARGETS ${FAMILY_TARGET})
    endif()
  endforeach()
endforeach()
add_dependencies(triton-tensorrt-backend ${TRTMC_TARGETS})
# Link the libraries by path: triton-tensorrt-backend is exported, and CMake
# rejects an exported target that links targets outside its export set.
target_include_directories(triton-tensorrt-backend BEFORE PRIVATE
  $<TARGET_PROPERTY:trtmc_runtime,INTERFACE_INCLUDE_DIRECTORIES>
  $<TARGET_PROPERTY:trtmc_c,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(triton-tensorrt-backend PRIVATE
  $<TARGET_LINKER_FILE:trtmc_c> $<TARGET_LINKER_FILE:trtmc_runtime>)

install(
  TARGETS ${TRTMC_TARGETS}
  LIBRARY DESTINATION ${TRITON_TENSORRT_BACKEND_INSTALLDIR}
)


#
# Install
#
include(GNUInstallDirs)
set(INSTALL_CONFIGDIR ${CMAKE_INSTALL_LIBDIR}/cmake/TritonTensorRTBackend)

if (NOT WIN32)
  install(
    TARGETS
      triton-tensorrt-backend
    EXPORT
      triton-tensorrt-backend-targets
    LIBRARY DESTINATION ${TRITON_TENSORRT_BACKEND_INSTALLDIR}
    ARCHIVE DESTINATION ${TRITON_TENSORRT_BACKEND_INSTALLDIR}
  )
else()
  install(
    TARGETS
      triton-tensorrt-backend
    EXPORT
      triton-tensorrt-backend-targets
    RUNTIME DESTINATION ${TRITON_TENSORRT_BACKEND_INSTALLDIR}
    ARCHIVE DESTINATION ${TRITON_TENSORRT_BACKEND_INSTALLDIR}
  )
endif() # WIN32

install(
  EXPORT
    triton-tensorrt-backend-targets
  FILE
    TritonTensorRTBackendTargets.cmake
  NAMESPACE
    TritonTensorRTBackend::
  DESTINATION
    ${INSTALL_CONFIGDIR}
)

include(CMakePackageConfigHelpers)
configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/cmake/TritonTensorRTBackendConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/TritonTensorRTBackendConfig.cmake
  INSTALL_DESTINATION ${INSTALL_CONFIGDIR}
)

install(
  FILES
    ${CMAKE_CURRENT_BINARY_DIR}/TritonTensorRTBackendConfig.cmake
  DESTINATION ${INSTALL_CONFIGDIR}
)

#
# Export from build tree
#
export(
  EXPORT triton-tensorrt-backend-targets
  FILE ${CMAKE_CURRENT_BINARY_DIR}/TritonTensorRTBackendTargets.cmake
  NAMESPACE TritonTensorRTBackend::
)

export(PACKAGE TritonTensorRTBackend)
