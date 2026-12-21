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

#include <memory>
#include <vector>

#include "model_connect/instance_state.hh"
#include "trtmc/trtmc.h"

namespace triton::backend::tensorrt::model_connect {

// structured_ranking through the trtmc C API. With max_batch_size greater than
// 0, the requests in one execute are concatenated on the batch dimension and
// scored with one run call. With max_batch_size 0, each request is scored on
// its own. Each run returns named outputs, and the configured ones are sent.
// The task's KV cache statistics are published as Triton gauges for the life of
// the instance.
class RankingInstanceState : public ModelInstanceState {
 public:
  RankingInstanceState(
      ModelState* model_state,
      TRITONBACKEND_ModelInstance* triton_model_instance);
  // Stops the metrics, then releases the loaded model.
  ~RankingInstanceState() override;

 private:
  TRITONSERVER_Error* LoadModel() override;
  TRITONSERVER_Error* ValidateInput(
      TRITONBACKEND_Input* input, const char* name,
      TRITONSERVER_DataType datatype, const int64_t* shape,
      uint32_t dims) const override;
  // With max_batch_size 0 or one pending request, scores each request through
  // RunRequest. Otherwise the collector concatenates the valid requests on the
  // batch dimension, run is called once, and the responder splits every output
  // on its batch dimension into the responses.
  TRITONSERVER_Error* Execute(
      TRITONBACKEND_Request** requests, uint32_t request_count,
      std::vector<TRITONBACKEND_Response*>& responses) override;

  struct Metrics;
  // Creates this instance's gauges and samples them until the instance is
  // destroyed.
  TRITONSERVER_Error* StartMetrics();
  // Writes the current metric values until the instance begins to shut down,
  // or returns the error that stops it first. metrics outlives the thread,
  // which ~Metrics joins.
  TRITONSERVER_Error* PollMetrics(Metrics* metrics);

  const trtmc_core_api_v1* trtmc_{nullptr};
  trtmc_model* model_{nullptr};
  // Owned by model_. Valid until model_release.
  const trtmc_structured_ranking_api_v1* ranking_{nullptr};
  std::unique_ptr<Metrics> metrics_;
};

}  // namespace triton::backend::tensorrt::model_connect
