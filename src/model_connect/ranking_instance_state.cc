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

#include "model_connect/ranking_instance_state.hh"

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "model_connect/scoped_defer.hh"
#include "model_connect/trtmc_utils.hh"
#include "tensorrt.hh"
#include "triton/backend/backend_common.h"
#include "triton/backend/backend_input_collector.h"
#include "triton/backend/backend_output_responder.h"

namespace triton::backend::tensorrt::model_connect {

namespace {

// Reads the name, data type, and shape of each configured input in one request
// and adds them to the batch on the batch dimension. A failure leaves the batch
// unchanged. ModelState rejects allow_ragged_batch, so Triton has already
// matched the other dimensions of the requests in one execute.
TRITONSERVER_Error*
AppendToBatch(
    TRITONBACKEND_Request* request, const char* host_policy,
    const std::vector<NamedTensor>& config_inputs,
    std::vector<NamedTensor>* batch)
{
  std::vector<NamedTensor> tensors;
  tensors.reserve(config_inputs.size());
  for (const NamedTensor& config : config_inputs) {
    TRITONBACKEND_Input* input = nullptr;
    RETURN_IF_ERROR(
        TRITONBACKEND_RequestInput(request, config.name.c_str(), &input));
    NamedTensor tensor;
    const int64_t* shape = nullptr;
    uint32_t dims = 0;
    RETURN_IF_ERROR(TRITONBACKEND_InputPropertiesForHostPolicy(
        input, host_policy, nullptr, &tensor.datatype, &shape, &dims, nullptr,
        nullptr));
    tensor.name = config.name;
    tensor.shape.assign(shape, shape + dims);
    tensors.push_back(std::move(tensor));
  }
  if (batch->empty()) {
    *batch = std::move(tensors);
    return nullptr;
  }
  for (size_t i = 0; i < tensors.size(); ++i) {
    (*batch)[i].shape[0] += tensors[i].shape[0];
  }
  return nullptr;
}

// Checks each response output against the configured output at the same index:
// its data type, and its shape, where -1 in the configuration matches any
// extent. With batching, rows is the batch size and leads every shape.
// Without batching, rows is 0.
TRITONSERVER_Error*
ValidateOutputs(
    const std::vector<NamedTensor>& config_outputs,
    const std::vector<NamedTensor>& response_outputs, const int64_t rows)
{
  for (size_t output_index = 0; output_index < response_outputs.size();
       ++output_index) {
    const NamedTensor& config_output = config_outputs[output_index];
    const NamedTensor& response_output = response_outputs[output_index];
    if (response_output.datatype != config_output.datatype) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INTERNAL,
          TOSTRING(
              "model_connect output '"
              << config_output.name << "' is TYPE_"
              << TRITONSERVER_DataTypeString(response_output.datatype)
              << ", expected TYPE_"
              << TRITONSERVER_DataTypeString(config_output.datatype))
              .c_str());
    }
    std::vector<int64_t> expected_shape = config_output.shape;
    if (rows > 0) {
      expected_shape.insert(expected_shape.begin(), rows);
    }
    bool shape_matches = response_output.shape.size() == expected_shape.size();
    for (size_t axis = 0; shape_matches && axis < expected_shape.size();
         ++axis) {
      shape_matches = expected_shape[axis] == -1 ||
                      expected_shape[axis] == response_output.shape[axis];
    }
    if (!shape_matches) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INTERNAL,
          TOSTRING(
              "model_connect output '"
              << config_output.name << "' has shape "
              << backend::ShapeToString(response_output.shape) << ", expected "
              << backend::ShapeToString(expected_shape))
              .c_str());
    }
  }
  return nullptr;
}

// One run call. The features borrow the host inputs. Each configured output
// borrows the result's tensor of the same name, which keep releases after the
// response write finishes. Result tensors the configuration does not name are
// left out. With batching, every output leads with the rows of the inputs.
TRITONSERVER_Error*
RunRankingTask(
    const trtmc_core_api_v1* trtmc, trtmc_model* model,
    const trtmc_structured_ranking_api_v1* ranking, ModelState* model_state,
    const std::vector<NamedTensor>& inputs, std::vector<NamedTensor>* outputs)
{
  std::vector<trtmc_ranking_feature_v1> features;
  features.reserve(inputs.size());
  for (const NamedTensor& input : inputs) {
    trtmc_ranking_feature_v1& feature = features.emplace_back();
    feature.name = {input.name.data(), input.name.size()};
    // ValidateInput accepted this datatype.
    RankingTensorType(input.datatype, &feature.type);
    feature.shape = input.shape.data();
    feature.rank = input.shape.size();
    feature.data = input.bytes.data();
    feature.byte_size = input.bytes.size();
  }
  const trtmc_structured_ranking_request_v1 request{
      features.data(), features.size()};
  trtmc_result* raw = nullptr;
  RETURN_IF_TRTMC_ERROR(trtmc, ranking->run, model, &request, nullptr, &raw);
  std::shared_ptr<void> keep(raw, [trtmc](void* result) {
    if (trtmc != nullptr && result != nullptr) {
      trtmc->result_release(static_cast<trtmc_result*>(result));
    }
  });

  trtmc_structured_ranking_result_view_v1 result_view{};
  RETURN_IF_TRTMC_ERROR(trtmc, ranking->result_view, raw, &result_view);
  for (const NamedTensor& config_output : model_state->Outputs()) {
    const trtmc_ranking_output_v1* result_output = nullptr;
    for (uint64_t result_index = 0; result_index < result_view.output_count;
         ++result_index) {
      const trtmc_string_view& result_name =
          result_view.outputs[result_index].name;
      if (std::string_view(result_name.data, result_name.size) ==
          config_output.name) {
        result_output = &result_view.outputs[result_index];
        break;
      }
    }
    if (result_output == nullptr) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INTERNAL,
          TOSTRING(
              "model_connect bundle did not return output '"
              << config_output.name << "'")
              .c_str());
    }

    NamedTensor& response_output = outputs->emplace_back();
    response_output.name = config_output.name;
    response_output.datatype = RankingTensorDataType(result_output->type);
    response_output.shape.assign(
        result_output->shape, result_output->shape + result_output->rank);
    response_output.external = result_output->data;
    response_output.external_size = result_output->byte_size;
    response_output.external_keep = keep;
  }
  // ModelState requires an input.
  const int64_t rows =
      model_state->MaxBatchSize() > 0 ? inputs.front().shape[0] : 0;
  return ValidateOutputs(model_state->Outputs(), *outputs, rows);
}

}  // namespace

struct RankingInstanceState::Metrics {
  struct TritonMetric {
    TRITONSERVER_MetricFamily* family{nullptr};
    TRITONSERVER_Metric* metric{nullptr};
    std::function<double(const trtmc_ranking_cache_stats_v1&)> read;
  };

  std::vector<TritonMetric> metrics;
  std::atomic<bool> stop{false};
  std::mutex wait_mu;
  std::condition_variable cv;
  std::thread publisher;

  ~Metrics()
  {
    {
      std::lock_guard<std::mutex> lock(wait_mu);
      stop.store(true);
    }
    cv.notify_all();
    if (publisher.joinable()) {
      publisher.join();
    }
    for (TritonMetric& metric : metrics) {
      if (metric.metric != nullptr) {
        LOG_IF_ERROR(
            TRITONSERVER_MetricDelete(metric.metric),
            "failed to delete model_connect metric");
        metric.metric = nullptr;
      }
    }
    for (TritonMetric& metric : metrics) {
      if (metric.family != nullptr) {
        LOG_IF_ERROR(
            TRITONSERVER_MetricFamilyDelete(metric.family),
            "failed to delete model_connect metric family");
        metric.family = nullptr;
      }
    }
  }
};

RankingInstanceState::RankingInstanceState(
    ModelState* model_state, TRITONBACKEND_ModelInstance* triton_model_instance)
    : ModelInstanceState(model_state, triton_model_instance)
{
}

RankingInstanceState::~RankingInstanceState()
{
  // The publisher reads model_.
  metrics_.reset();
  if (trtmc_ != nullptr && model_ != nullptr) {
    trtmc_->model_release(model_);
  }
}

TRITONSERVER_Error*
RankingInstanceState::LoadModel()
{
  RETURN_IF_ERROR(GetTrtmcApi(&trtmc_));

  const std::string& bundle_path = model_state_->BundlePath();
  const trtmc_string_view bundle{bundle_path.data(), bundle_path.size()};
  RETURN_IF_TRTMC_ERROR(trtmc_, trtmc_->model_load, bundle, nullptr, &model_);

  const trtmc_string_view task{
      TRTMC_TASK_STRUCTURED_RANKING, sizeof(TRTMC_TASK_STRUCTURED_RANKING) - 1};
  const trtmc_api_header* api = nullptr;
  RETURN_IF_TRTMC_ERROR(
      trtmc_, trtmc_->model_get_task_api, model_, task, TRTMC_API_VERSION_MAJOR,
      TRTMC_API_VERSION_MINOR, &api);
  if (api == nullptr || api->major != TRTMC_API_VERSION_MAJOR ||
      api->minor != TRTMC_API_VERSION_MINOR ||
      api->byte_size < sizeof(trtmc_structured_ranking_api_v1)) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_UNSUPPORTED,
        "loaded bundle does not provide structured_ranking "
        "API " TRTMC_API_STR(TRTMC_API_VERSION_MAJOR) "." TRTMC_API_STR(
            TRTMC_API_VERSION_MINOR));
  }
  ranking_ = reinterpret_cast<const trtmc_structured_ranking_api_v1*>(api);

  // A family without a cache rejects configure_cache, so it is called only
  // when the model sets a budget.
  const Parameters& parameters = model_state_->Parameters();
  if (parameters.kv_cache_size_bytes != 0 ||
      parameters.kv_cache_memory_ratio != 0) {
    RETURN_IF_TRTMC_ERROR(
        trtmc_, ranking_->configure_cache, model_,
        parameters.kv_cache_size_bytes, parameters.kv_cache_memory_ratio);
  }
  return StartMetrics();
}

// The configuration allows only ranking feature types and Triton checks each
// request against it, so another type here is an internal error.
TRITONSERVER_Error*
RankingInstanceState::ValidateInput(
    TRITONBACKEND_Input* /* input */, const char* name,
    const TRITONSERVER_DataType datatype, const int64_t* shape,
    const uint32_t dims) const
{
  uint32_t type = 0;
  if (!RankingTensorType(datatype, &type)) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INTERNAL,
        (std::string("unexpected datatype TYPE_") +
         TRITONSERVER_DataTypeString(datatype) + " for inference input '" +
         (name != nullptr ? name : "") + "'")
            .c_str());
  }
  if (model_state_->MaxBatchSize() > 0 &&
      (shape == nullptr || dims == 0 || shape[0] < 1)) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INVALID_ARG,
        "model_connect ranking input has no batch dimension");
  }
  return nullptr;
}

// Without batching, or with one request left, each request runs through
// RunRequest. Otherwise a request whose inputs cannot be read stays out of the
// batch. A run failure fails every request in the batch. A copy or response
// write failure fails only that request.
TRITONSERVER_Error*
RankingInstanceState::Execute(
    TRITONBACKEND_Request** requests, const uint32_t request_count,
    std::vector<TRITONBACKEND_Response*>& responses)
{
  size_t valid_request_count = 0;
  for (const TRITONBACKEND_Response* response : responses) {
    valid_request_count += response != nullptr ? 1 : 0;
  }
  if (model_state_->MaxBatchSize() == 0 || valid_request_count < 2) {
    // Non-batching path
    return RunRequest(
        requests, request_count, responses,
        [this](
            std::vector<NamedTensor>& inputs,
            std::vector<NamedTensor>* outputs) {
          return RunRankingTask(
              trtmc_, model_, ranking_, model_state_, inputs, outputs);
        });
  }

  const char* host_policy = HostPolicyName().c_str();
  std::vector<size_t> batch_indices;
  std::vector<TRITONBACKEND_Request*> batch_requests;
  std::vector<TRITONBACKEND_Response*> batch_responses;
  std::vector<NamedTensor> batch_inputs;
  for (uint32_t r = 0; r < request_count; ++r) {
    if (responses[r] == nullptr) {
      continue;
    }

    RESPOND_AND_SET_NULL_IF_ERROR(
        &responses[r],
        AppendToBatch(
            requests[r], host_policy, model_state_->Inputs(), &batch_inputs));
    if (responses[r] != nullptr) {
      batch_indices.push_back(r);
      batch_requests.push_back(requests[r]);
      batch_responses.push_back(responses[r]);
    }
  }
  if (batch_requests.empty()) {
    return nullptr;
  }
  // The collector and responder send and clear a failed response in
  // batch_responses. The caller must see the same responses.
  ScopedDefer sync_responses([&] {
    for (size_t i = 0; i < batch_indices.size(); ++i) {
      responses[batch_indices[i]] = batch_responses[i];
    }
  });

  for (NamedTensor& tensor : batch_inputs) {
    int64_t bytes = 0;
    RETURN_IF_ERROR(
        backend::GetByteSize(tensor.datatype, tensor.shape, &bytes));
    tensor.bytes.assign(static_cast<size_t>(bytes), 0);
  }
  const uint32_t batch_request_count =
      static_cast<uint32_t>(batch_requests.size());

  cudaStream_t copy_stream = nullptr;
  BackendInputCollector collector(
      batch_requests.data(), batch_request_count, &batch_responses,
      model_state_->TritonMemoryManager(), model_state_->EnablePinnedInput(),
      copy_stream, nullptr, nullptr, 0, host_policy, false, false);
  for (NamedTensor& tensor : batch_inputs) {
    collector.ProcessTensor(
        tensor.name.c_str(),
        reinterpret_cast<char*>(
            tensor.bytes.empty() ? nullptr : tensor.bytes.data()),
        tensor.bytes.size(), TRITONSERVER_MEMORY_CPU, 0);
  }
  if (collector.Finalize()) {
    RETURN_IF_CUDA_ERROR(
        cudaStreamSynchronize(copy_stream), TRITONSERVER_ERROR_INTERNAL,
        std::string("failed to synchronize model_connect copy"));
  }

  // The outputs borrow the run result, which outputs holds until the
  // responder has copied it. Each output leads with the batch rows.
  std::vector<NamedTensor> outputs;
  SET_TIMESTAMP(compute_start_ns_);
  RETURN_IF_ERROR(RunRankingTask(
      trtmc_, model_, ranking_, model_state_, batch_inputs, &outputs));
  SET_TIMESTAMP(compute_end_ns_);
  for (uint32_t r = 0; r < batch_request_count; ++r) {
    if (batch_responses[r] == nullptr) {
      continue;
    }
    std::vector<const NamedTensor*> requested;
    RESPOND_AND_SET_NULL_IF_ERROR(
        &batch_responses[r],
        FindRequestedOutputs(batch_requests[r], outputs, &requested));
  }

  BackendOutputResponder responder(
      batch_requests.data(), batch_request_count, &batch_responses,
      model_state_->TritonMemoryManager(), true /* first_dim_batching */,
      model_state_->EnablePinnedOutput(), copy_stream, nullptr, false);
  for (const NamedTensor& output : outputs) {
    std::vector<int64_t> shape = output.shape;
    const char* data =
        output.external_keep
            ? static_cast<const char*>(output.external)
            : (output.bytes.empty()
                   ? nullptr
                   : reinterpret_cast<const char*>(output.bytes.data()));
    responder.ProcessTensor(
        output.name, output.datatype, shape, data, TRITONSERVER_MEMORY_CPU, 0);
  }
  if (responder.Finalize()) {
    RETURN_IF_CUDA_ERROR(
        cudaStreamSynchronize(copy_stream), TRITONSERVER_ERROR_INTERNAL,
        std::string("failed to synchronize model_connect copy"));
  }
  return nullptr;
}

TRITONSERVER_Error*
RankingInstanceState::StartMetrics()
{
  metrics_ = std::make_unique<Metrics>();

  const std::string& model = model_state_->Name();
  const std::string version = std::to_string(model_state_->Version());
  const std::string device = std::to_string(DeviceId());
  const std::string& instance = Name();
  std::vector<const TRITONSERVER_Parameter*> labels{
      TRITONSERVER_ParameterNew(
          "model", TRITONSERVER_PARAMETER_STRING, model.c_str()),
      TRITONSERVER_ParameterNew(
          "version", TRITONSERVER_PARAMETER_STRING, version.c_str()),
      TRITONSERVER_ParameterNew(
          "device", TRITONSERVER_PARAMETER_STRING, device.c_str()),
      TRITONSERVER_ParameterNew(
          "instance", TRITONSERVER_PARAMETER_STRING, instance.c_str())};
  ScopedDefer delete_labels([&labels] {
    for (const TRITONSERVER_Parameter* label : labels) {
      TRITONSERVER_ParameterDelete(const_cast<TRITONSERVER_Parameter*>(label));
    }
    labels.clear();
  });
  for (const TRITONSERVER_Parameter* label : labels) {
    if (label == nullptr) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INTERNAL,
          "failed to create model_connect metric label");
    }
  }

  // Each entry is one published metric. Append here to add another.
  struct MetricSpec {
    const char* name;
    const char* description;
    double (*read)(const trtmc_ranking_cache_stats_v1&);
  };

  // Shared definitions. Each instance creates its own gauges from this
  // table and reads that instance's cache statistics.
  static constexpr MetricSpec kMetrics[] = {
      {"hstu_kv_cache_supported", "1 when this instance has a managed KV cache",
       [](const trtmc_ranking_cache_stats_v1& stats) {
         return stats.supported != 0 ? 1.0 : 0.0;
       }},
      {"hstu_kv_cache_budget_bytes", "KV cache budget in bytes",
       [](const trtmc_ranking_cache_stats_v1& stats) {
         return static_cast<double>(stats.budget_bytes);
       }},
      {"hstu_kv_cache_reserved_bytes", "Resident KV cache storage in bytes",
       [](const trtmc_ranking_cache_stats_v1& stats) {
         return static_cast<double>(stats.reserved_bytes);
       }},
      {"hstu_kv_cache_used_bytes",
       "KV cache bytes active for the current request",
       [](const trtmc_ranking_cache_stats_v1& stats) {
         return static_cast<double>(stats.used_bytes);
       }},
      {"hstu_kv_cache_peak_bytes",
       "Maximum active KV cache bytes since this instance loaded",
       [](const trtmc_ranking_cache_stats_v1& stats) {
         return static_cast<double>(stats.peak_bytes);
       }},
      {"hstu_kv_cache_active_sequences",
       "Sequences currently using the KV cache",
       [](const trtmc_ranking_cache_stats_v1& stats) {
         return static_cast<double>(stats.active_sequences);
       }},
      {"hstu_kv_cache_allocation_failures", "KV cache allocation failures",
       [](const trtmc_ranking_cache_stats_v1& stats) {
         return static_cast<double>(stats.allocation_failures);
       }},
  };

  bool first = true;
  for (const MetricSpec& spec : kMetrics) {
    metrics_->metrics.push_back(Metrics::TritonMetric{});
    Metrics::TritonMetric& metric = metrics_->metrics.back();
    metric.read = spec.read;
    TRITONSERVER_Error* err = TRITONSERVER_MetricFamilyNew(
        &metric.family, TRITONSERVER_METRIC_KIND_GAUGE, spec.name,
        spec.description);
    if (err != nullptr) {
      if (TRITONSERVER_ErrorCode(err) == TRITONSERVER_ERROR_UNSUPPORTED &&
          first) {
        // Metrics are not enabled in Triton.
        metrics_->metrics.clear();
        TRITONSERVER_ErrorDelete(err);
        return nullptr;
      }
      return err;
    }
    first = false;
    err = TRITONSERVER_MetricNew(
        &metric.metric, metric.family, labels.data(), labels.size());
    if (err != nullptr) {
      return err;
    }
  }

  try {
    metrics_->publisher = std::thread([this, metrics = metrics_.get()] {
      LOG_IF_ERROR(
          PollMetrics(metrics), "model_connect cache statistics stopped");
    });
  }
  catch (const std::exception& ex) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INTERNAL,
        (std::string("failed to start model_connect metrics: ") + ex.what())
            .c_str());
  }
  return nullptr;
}

TRITONSERVER_Error*
RankingInstanceState::PollMetrics(Metrics* metrics)
{
  while (true) {
    // cache_stats waits for any run in progress on the model lock, so every
    // gauge is set from one read.
    trtmc_ranking_cache_stats_v1 stats{};
    RETURN_IF_TRTMC_ERROR(trtmc_, ranking_->cache_stats, model_, &stats);
    for (const Metrics::TritonMetric& metric : metrics->metrics) {
      LOG_IF_ERROR(
          TRITONSERVER_MetricSet(metric.metric, metric.read(stats)),
          "failed to update model_connect metric");
    }
    std::unique_lock<std::mutex> lock(metrics->wait_mu);
    if (metrics->cv.wait_for(lock, std::chrono::milliseconds(10), [metrics] {
          return metrics->stop.load();
        })) {
      return nullptr;
    }
  }
}

}  // namespace triton::backend::tensorrt::model_connect
