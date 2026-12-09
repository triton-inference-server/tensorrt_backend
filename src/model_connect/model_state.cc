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

#include "model_connect/model_state.hh"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "model_connect/trtmc_utils.hh"
#include "tensorrt.hh"
#include "triton/backend/backend_common.h"
#include "trtmc/trtmc.h"

namespace triton::backend::tensorrt::model_connect {

namespace {

TRITONSERVER_Error*
ParseTensorGroup(
    common::TritonJson::Value& model_config, const char* group,
    std::vector<NamedTensor>* tensors)
{
  common::TritonJson::Value array;
  RETURN_IF_ERROR(model_config.MemberAsArray(group, &array));
  for (size_t index = 0; index < array.ArraySize(); ++index) {
    common::TritonJson::Value tensor;
    RETURN_IF_ERROR(array.IndexAsObject(index, &tensor));

    NamedTensor parsed;
    const char* data_type = nullptr;
    size_t data_type_len = 0;
    RETURN_IF_ERROR(
        tensor.MemberAsString("data_type", &data_type, &data_type_len));
    parsed.datatype = ModelConfigDataTypeToTritonServerDataType(
        std::string(data_type, data_type_len));

    const char* tensor_name = nullptr;
    size_t tensor_name_len = 0;
    RETURN_IF_ERROR(
        tensor.MemberAsString("name", &tensor_name, &tensor_name_len));
    parsed.name.assign(tensor_name, tensor_name_len);

    // Triton hands the backend tensors in the reshape shape when one is given,
    // and in the dims shape otherwise.
    common::TritonJson::Value reshape;
    if (tensor.Find("reshape", &reshape)) {
      RETURN_IF_ERROR(backend::ParseShape(reshape, "shape", &parsed.shape));
    } else {
      RETURN_IF_ERROR(backend::ParseShape(tensor, "dims", &parsed.shape));
    }
    tensors->push_back(std::move(parsed));
  }
  return nullptr;
}

// structured_ranking reads TYPE_FP32, TYPE_INT32, and TYPE_INT64 features and
// returns one TYPE_FP32 score matrix, [rows, candidates]. With batching, the
// batch dimension is the rows.
TRITONSERVER_Error*
RequireRankingTensors(
    const std::vector<NamedTensor>& inputs,
    const std::vector<NamedTensor>& outputs, const int max_batch_size)
{
  for (const NamedTensor& input : inputs) {
    uint32_t type = 0;
    if (!RankingFeatureType(input.datatype, &type)) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INVALID_ARG,
          TOSTRING(
              "model_connect input '"
              << input.name << "' must be TYPE_FP32, TYPE_INT32, or TYPE_INT64")
              .c_str());
    }
  }
  if (outputs.size() != 1 || outputs[0].datatype != TRITONSERVER_TYPE_FP32) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INVALID_ARG,
        "model_connect structured_ranking requires one TYPE_FP32 output");
  }
  if (outputs[0].shape.size() + (max_batch_size > 0 ? 1 : 0) != 2) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INVALID_ARG,
        TOSTRING(
            "model_connect structured_ranking output '"
            << outputs[0].name
            << "' must be [rows, candidates]: two dims, or one dim when "
               "max_batch_size is greater than 0")
            .c_str());
  }
  return nullptr;
}

TRITONSERVER_Error*
ReadBundleTask(const std::string& path, std::string* task, std::string* family)
{
  const trtmc_core_api_v1* trtmc = nullptr;
  RETURN_IF_ERROR(GetTrtmcApi(&trtmc));

  trtmc_bundle* bundle = nullptr;
  const trtmc_string_view bundle_path{path.data(), path.size()};
  RETURN_IF_TRTMC_ERROR(trtmc, trtmc->bundle_open, bundle_path, &bundle);
  trtmc_bundle_info_v1 bundle_info{};
  trtmc_error* error = nullptr;
  const trtmc_status status = trtmc->bundle_info(bundle, &bundle_info, &error);
  TRITONSERVER_Error* info_error = TrtmcStatusError(trtmc, status, error);
  if (info_error == nullptr) {
    if (bundle_info.task.data != nullptr && bundle_info.task.size > 0) {
      task->assign(
          bundle_info.task.data, static_cast<size_t>(bundle_info.task.size));
    }
    if (bundle_info.family.data != nullptr && bundle_info.family.size > 0) {
      family->assign(
          bundle_info.family.data,
          static_cast<size_t>(bundle_info.family.size));
    }
  }
  trtmc->bundle_release(bundle);
  RETURN_IF_ERROR(info_error);
  if (task->empty()) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INVALID_ARG,
        "model_connect bundle header task is empty");
  }
  return nullptr;
}

}  // namespace

TRITONSERVER_Error*
ModelState::Create(TRITONBACKEND_Model* triton_model, ModelState** state)
{
  *state = nullptr;
  try {
    std::unique_ptr<ModelState> model_state(new ModelState(triton_model));
    RETURN_IF_ERROR(model_state->ValidateModelConfig());
    *state = model_state.release();
  }
  catch (const BackendModelException& ex) {
    RETURN_ERROR_IF_TRUE(
        ex.err_ == nullptr, TRITONSERVER_ERROR_INTERNAL,
        std::string("unexpected nullptr in BackendModelException"));
    RETURN_IF_ERROR(ex.err_);
  }
  catch (const std::exception& ex) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INTERNAL,
        (std::string("failed to create model_connect model state: ") +
         ex.what())
            .c_str());
  }
  return nullptr;
}

ModelState::ModelState(TRITONBACKEND_Model* triton_model)
    : BackendModel(triton_model)
{
}

TRITONSERVER_Error*
ModelState::ValidateTensors()
{
  RETURN_IF_ERROR(ParseTensorGroup(ModelConfig(), "input", &inputs_));
  RETURN_IF_ERROR(ParseTensorGroup(ModelConfig(), "output", &outputs_));
  if (TaskKindFor(bundle_task_) == TaskKind::kStructuredRanking) {
    return RequireRankingTensors(inputs_, outputs_, MaxBatchSize());
  }
  return nullptr;
}

TRITONSERVER_Error*
ModelState::ValidateModelConfig()
{
  std::string bundle_name = "model.bundle";
  common::TritonJson::Value filename;
  if (ModelConfig().Find("default_model_filename", &filename)) {
    std::string default_model_filename;
    RETURN_IF_ERROR(filename.AsString(&default_model_filename));
    if (!default_model_filename.empty()) {
      bundle_name = std::move(default_model_filename);
    }
  }

  if (!bundle_name.empty() && bundle_name.front() == '/') {
    bundle_path_ = bundle_name;
  } else {
    bundle_path_ =
        JoinPath({RepositoryPath(), std::to_string(Version()), bundle_name});
  }

  std::error_code exists_error;
  if (!std::filesystem::is_regular_file(bundle_path_, exists_error)) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INVALID_ARG,
        ("model_connect bundle '" + bundle_path_ +
         "' was not found for model '" + Name() + "'")
            .c_str());
  }

  RETURN_IF_ERROR(ReadBundleTask(bundle_path_, &bundle_task_, &bundle_family_));
  if (TaskKindFor(bundle_task_) == TaskKind::kUnsupported) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_UNSUPPORTED,
        (std::string("model_connect bundle task '") + bundle_task_ +
         "' is not supported")
            .c_str());
  }
  RETURN_IF_ERROR(ParseParameters());
  return ValidateTensors();
}

TRITONSERVER_Error*
ModelState::ParseParameters()
{
  common::TritonJson::Value params;
  if (!ModelConfig().Find("parameters", &params)) {
    return nullptr;
  }

  RETURN_IF_ERROR(TryParseModelStringParameter(
      params, "kv_cache_size_bytes", &this->params.kv_cache_size_bytes,
      uint64_t{0}));
  RETURN_IF_ERROR(TryParseModelStringParameter(
      params, "kv_cache_memory_ratio", &this->params.kv_cache_memory_ratio,
      0.0));

  if (this->params.kv_cache_size_bytes != 0) {
    LOG_MESSAGE(
        TRITONSERVER_LOG_INFO, TOSTRING(
                                   "'kv_cache_size_bytes' set to '"
                                   << this->params.kv_cache_size_bytes
                                   << "' for model '" << Name() << "'")
                                   .c_str());
  }
  if (this->params.kv_cache_memory_ratio != 0.0) {
    if (!std::isfinite(this->params.kv_cache_memory_ratio) ||
        this->params.kv_cache_memory_ratio < 0.0 ||
        this->params.kv_cache_memory_ratio > 1.0) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INVALID_ARG,
          ("Invalid value for 'kv_cache_memory_ratio': '" +
           std::to_string(this->params.kv_cache_memory_ratio) +
           "' for model '" + Name() + "'. Must be a float in (0, 1].")
              .c_str());
    }
    LOG_MESSAGE(
        TRITONSERVER_LOG_INFO, TOSTRING(
                                   "'kv_cache_memory_ratio' set to '"
                                   << this->params.kv_cache_memory_ratio
                                   << "' for model '" << Name() << "'")
                                   .c_str());
  }
  return nullptr;
}

}  // namespace triton::backend::tensorrt::model_connect
