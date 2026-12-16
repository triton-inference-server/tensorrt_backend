// Copyright 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <limits>

#include "triton/backend/backend_input_collector.h"

namespace triton { namespace backend { namespace tensorrt {

// One model instance owns the reservation. Only its execution thread can
// acquire slices and submit reads, all on the instance's input-copy stream.
class PinnedInputBuffer final
    : private BackendInputCollector::PinnedInputStaging {
 public:
  explicit PinnedInputBuffer(TRITONBACKEND_MemoryManager* manager)
      : manager_(manager)
  {
  }

  // Called once, after the instance has initialized its input bindings.
  void SetCapacity(size_t bytes) { capacity_ = bytes; }

  static TRITONSERVER_Error* AddToProfileSize(uint64_t bytes, size_t* total)
  {
    const size_t padding = Padding(bytes);
    const size_t remaining = std::numeric_limits<size_t>::max() - *total;
    RETURN_ERROR_IF_FALSE(
        (padding <= remaining) && (bytes <= remaining - padding),
        TRITONSERVER_ERROR_INVALID_ARG,
        std::string("automatic pinned input buffer size overflows"));
    *total += bytes + padding;
    return nullptr;
  }

  // Check the input-copy stream before this execution queues work on it.
  // If the stream is idle, earlier copies have finished reading the pinned
  // buffer and the CPU can overwrite it. Checking later could skip reuse
  // because this execution has already queued unrelated work on the stream.
  TRITONSERVER_Error* BeginExecution(
      cudaStream_t stream, BackendInputCollector::PinnedInputStaging** staging)
  {
    *staging = nullptr;
    if (capacity_ == 0) {
      return nullptr;
    }
    if (memory_) {
      const auto ready = cudaStreamQuery(stream);
      if (ready == cudaErrorNotReady) {
        return nullptr;
      }
      if (ready != cudaSuccess) {
        return TRITONSERVER_ErrorNew(
            TRITONSERVER_ERROR_INTERNAL, cudaGetErrorString(ready));
      }
    }
    offset_ = 0;
    *staging = this;
    return nullptr;
  }

  // Before destroying the input-copy stream, wait for its copies to finish
  // reading the pinned buffer, then return the buffer to Triton's pool.
  // If synchronization fails, keep the buffer out of the pool because a
  // copy may still be reading it.
  TRITONSERVER_Error* Release(cudaStream_t stream)
  {
    if (memory_) {
      const auto err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        memory_.release();
        return TRITONSERVER_ErrorNew(
            TRITONSERVER_ERROR_INTERNAL,
            (std::string("retaining pinned input allocation after input stream "
                         "synchronization failed: ") +
             cudaGetErrorString(err))
                .c_str());
      }
      memory_.reset();
    }
    return nullptr;
  }

 private:
  static size_t Padding(uint64_t offset)
  {
    constexpr size_t alignment = 256;
    return (alignment - offset % alignment) % alignment;
  }

  char* Acquire(size_t byte_size) override
  {
    const size_t remaining = capacity_ - offset_;
    const size_t padding = Padding(offset_);
    if ((byte_size == 0) || (padding > remaining) ||
        (byte_size > remaining - padding)) {
      return nullptr;
    }
    if (!memory_) {
      BackendMemory* memory;
      auto* err = BackendMemory::Create(
          manager_, BackendMemory::AllocationType::CPU_PINNED_POOL, 0,
          capacity_, &memory);
      if (err != nullptr) {
        LOG_MESSAGE(
            TRITONSERVER_LOG_WARN,
            ("Disabling pinned input buffer reuse for this instance after a " +
             std::to_string(capacity_) +
             "-byte pool reservation failed: " + TRITONSERVER_ErrorMessage(err))
                .c_str());
        TRITONSERVER_ErrorDelete(err);
        capacity_ = 0;
        return nullptr;
      }
      memory_.reset(memory);
    }
    char* slice = memory_->MemoryPtr() + offset_ + padding;
    offset_ += padding + byte_size;
    return slice;
  }

  TRITONBACKEND_MemoryManager* const manager_;
  size_t capacity_{0};
  size_t offset_{0};
  std::unique_ptr<BackendMemory> memory_;
};

}}}  // namespace triton::backend::tensorrt
