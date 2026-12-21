// Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#pragma once

#include <cstdint>
#include <string>

#include "triton/core/tritonbackend.h"
#include "trtmc/trtmc.h"

#define TRTMC_API_VERSION_MAJOR 1
#define TRTMC_API_VERSION_MINOR 0
#define TRTMC_API_STR_(value) #value
#define TRTMC_API_STR(value) TRTMC_API_STR_(value)

#define RETURN_IF_TRTMC_ERROR(TRTMC, FN, ...)                         \
  do {                                                                \
    trtmc_error* trtmc_macro_error = nullptr;                         \
    const trtmc_status trtmc_macro_status =                           \
        (FN)(__VA_ARGS__, &trtmc_macro_error);                        \
    RETURN_IF_ERROR(                                                  \
        ::triton::backend::tensorrt::model_connect::TrtmcStatusError( \
            (TRTMC), trtmc_macro_status, trtmc_macro_error));         \
  } while (false)

namespace triton::backend::tensorrt::model_connect {

// One SDK status, as a Triton error. Releases the SDK error object.
inline TRITONSERVER_Error*
TrtmcStatusError(
    const trtmc_core_api_v1* trtmc, trtmc_status status, trtmc_error* error)
{
  if (status == TRTMC_OK) {
    if (error != nullptr) {
      trtmc->error_release(error);
    }
    return nullptr;
  }

  std::string message = "TensorRT Model Connect request failed";
  if (error != nullptr) {
    const trtmc_string_view detail = trtmc->error_message(error);
    if (detail.data != nullptr && detail.size > 0) {
      message.assign(detail.data, static_cast<size_t>(detail.size));
    }
    trtmc->error_release(error);
  }

  TRITONSERVER_Error_Code code = TRITONSERVER_ERROR_INTERNAL;
  switch (status) {
    case TRTMC_INVALID_ARGUMENT:
    case TRTMC_INVALID_CONFIG:
      code = TRITONSERVER_ERROR_INVALID_ARG;
      break;
    case TRTMC_UNSUPPORTED:
    case TRTMC_VERSION_MISMATCH:
      code = TRITONSERVER_ERROR_UNSUPPORTED;
      break;
    case TRTMC_OUT_OF_MEMORY:
    case TRTMC_BUSY:
      code = TRITONSERVER_ERROR_UNAVAILABLE;
      break;
    default:
      break;
  }
  return TRITONSERVER_ErrorNew(code, message.c_str());
}

// The trtmc C API at the version this backend was built against.
inline TRITONSERVER_Error*
GetTrtmcApi(const trtmc_core_api_v1** trtmc)
{
  *trtmc = nullptr;
  const trtmc_status status =
      trtmc_get_api(TRTMC_API_VERSION_MAJOR, TRTMC_API_VERSION_MINOR, trtmc);
  if (status != TRTMC_OK || *trtmc == nullptr) {
    *trtmc = nullptr;
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_UNSUPPORTED,
        "trtmc_get_api(" TRTMC_API_STR(TRTMC_API_VERSION_MAJOR) ", "
        TRTMC_API_STR(TRTMC_API_VERSION_MINOR) ") did not return the "
        "TensorRT Model Connect trtmc API");
  }
  return nullptr;
}

enum class TaskKind {
  kStructuredRanking,
  kTextGeneration,
  kTextContinuation,
  kUnsupported
};

inline TaskKind
TaskKindFor(const std::string& task)
{
  if (task == TRTMC_TASK_STRUCTURED_RANKING) {
    return TaskKind::kStructuredRanking;
  } else if (task == "text_generation") {
    return TaskKind::kTextGeneration;
  } else if (task == TRTMC_TASK_TEXT_CONTINUATION) {
    return TaskKind::kTextContinuation;
  } else {
    return TaskKind::kUnsupported;
  }
}

// The structured_ranking feature and output types: TYPE_FP32, TYPE_INT32, and
// TYPE_INT64.
inline bool
RankingTensorType(TRITONSERVER_DataType triton_type, uint32_t* type)
{
  switch (triton_type) {
    case TRITONSERVER_TYPE_FP32:
      *type = TRTMC_RANKING_FLOAT32;
      return true;
    case TRITONSERVER_TYPE_INT32:
      *type = TRTMC_RANKING_INT32;
      return true;
    case TRITONSERVER_TYPE_INT64:
      *type = TRTMC_RANKING_INT64;
      return true;
    default:
      return false;
  }
}

// The Triton data type of a structured_ranking type, or
// TRITONSERVER_TYPE_INVALID.
inline TRITONSERVER_DataType
RankingTensorDataType(const uint32_t type)
{
  switch (type) {
    case TRTMC_RANKING_FLOAT32:
      return TRITONSERVER_TYPE_FP32;
    case TRTMC_RANKING_INT32:
      return TRITONSERVER_TYPE_INT32;
    case TRTMC_RANKING_INT64:
      return TRITONSERVER_TYPE_INT64;
    default:
      return TRITONSERVER_TYPE_INVALID;
  }
}

}  // namespace triton::backend::tensorrt::model_connect
