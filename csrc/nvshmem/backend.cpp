#include "nvshmem/backend.hpp"

#include "nvshmem/move.cuh"

#include <ATen/ATen.h>
#include <nvshmemx.h>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace expertep::nvshmem_backend {
namespace {

size_t TensorBytes(const torch::Tensor& tensor) {
  return static_cast<size_t>(tensor.numel()) *
         static_cast<size_t>(tensor.element_size());
}

void CheckCuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(context) + ": " + cudaGetErrorString(status));
  }
}

bool DebugEnabledForRank(int rank) {
  const char* enabled = std::getenv("EXPERTEP_DEBUG");
  if (enabled == nullptr || std::string(enabled) == "0") {
    return false;
  }
  const char* rank_filter = std::getenv("EXPERTEP_DEBUG_RANK");
  if (rank_filter == nullptr || rank_filter[0] == '\0') {
    return true;
  }
  return std::atoi(rank_filter) == rank;
}

int DebugMoveLimit(int rank) {
  if (!DebugEnabledForRank(rank)) {
    return 0;
  }
  const char* limit = std::getenv("EXPERTEP_DEBUG_MOVES");
  if (limit == nullptr || limit[0] == '\0') {
    return 4;
  }
  const int value = std::atoi(limit);
  return value < 0 ? 0 : value;
}

#define EXPERTEP_DLOG(rank, message)                                      \
  do {                                                                    \
    if (DebugEnabledForRank(rank)) {                                      \
      std::cerr << "[expertep][rank " << (rank) << "] " << message        \
                << std::endl;                                             \
    }                                                                     \
  } while (0)

void RecordEventPair(
    cudaStream_t stream,
    cudaEvent_t* start_event,
    cudaEvent_t* done_event,
    const char* name) {
  CheckCuda(
      cudaEventCreateWithFlags(start_event, cudaEventDefault),
      (std::string("cudaEventCreateWithFlags(") + name + " start)").c_str());
  CheckCuda(
      cudaEventCreateWithFlags(done_event, cudaEventDefault),
      (std::string("cudaEventCreateWithFlags(") + name + " done)").c_str());
  CheckCuda(
      cudaEventRecord(*start_event, stream),
      (std::string("cudaEventRecord(") + name + " start)").c_str());
}

void EnqueueWaitKernel(
    const torch::Tensor& expert_moves,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    cudaStream_t stream) {
  if (signal_base == nullptr || signal_stride_u64 == 0) {
    throw std::runtime_error("signal buffer is not initialized");
  }
  if (!expert_moves.is_cuda()) {
    throw std::invalid_argument("rebalance expert_moves must be CUDA");
  }
  if (static_cast<uint64_t>(expert_moves.size(0)) > signal_stride_u64) {
    throw std::out_of_range(
        "expert_moves rows exceed per-rank-pair signal buffer stride");
  }

  EXPERTEP_DLOG(
      rank,
      "nvshmem wait enqueue moves=" << expert_moves.size(0)
                                    << " epoch=" << signal_epoch
                                    << " signal_stride=" << signal_stride_u64);
  LaunchTmpWaitKernel(
      expert_moves.data_ptr<int64_t>(),
      expert_moves.size(0),
      expert_moves.stride(0),
      signal_base,
      signal_stride_u64,
      signal_epoch,
      rank,
      world_size,
      num_sms,
      DebugMoveLimit(rank),
      stream);
  CheckCuda(cudaGetLastError(), "LaunchTmpWaitKernel");
}

void EnqueueAcceptCopies(
    const std::vector<ResolvedLocalCopy>& copies,
    int rank,
    cudaStream_t stream) {
  EXPERTEP_DLOG(rank, "nvshmem accept copy enqueue count=" << copies.size());
  for (const auto& copy : copies) {
    if (copy.src_ptr == nullptr || copy.dst_ptr == nullptr || copy.nbytes == 0) {
      throw std::invalid_argument("invalid NVSHMEM accept copy");
    }
    CheckCuda(
        cudaMemcpyAsync(
            copy.dst_ptr,
            copy.src_ptr,
            copy.nbytes,
            cudaMemcpyDeviceToDevice,
            stream),
        "cudaMemcpyAsync(nvshmem accept)");
  }
}

}  // namespace

EventHandle Rebalance(
    const torch::Tensor& expert_moves,
    const DeviceBufferEntry* device_buffer_table,
    uint64_t max_registered_buffers,
    const torch::Tensor& send_buffer,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    bool wait_for_remote,
    cudaStream_t stream) {
  if (signal_base == nullptr || signal_stride_u64 == 0) {
    throw std::runtime_error("signal buffer is not initialized");
  }
  if (static_cast<uint64_t>(expert_moves.size(0)) > signal_stride_u64) {
    throw std::out_of_range(
        "expert_moves rows exceed per-rank-pair signal buffer stride");
  }

  cudaEvent_t start_event = nullptr;
  cudaEvent_t done_event = nullptr;
  RecordEventPair(stream, &start_event, &done_event, "nvshmem rebalance");

  void* send_buffer_ptr = nullptr;
  uint64_t send_buffer_nbytes = 0;
  if (send_buffer.defined() && send_buffer.numel() > 0) {
    send_buffer_ptr = send_buffer.data_ptr();
    send_buffer_nbytes = static_cast<uint64_t>(TensorBytes(send_buffer));
  }
  EXPERTEP_DLOG(
      rank,
      "nvshmem rebalance post enqueue moves=" << expert_moves.size(0)
                                              << " epoch=" << signal_epoch
                                              << " wait_for_remote="
                                              << wait_for_remote
                                              << " send_buffer_nbytes="
                                              << send_buffer_nbytes
                                              << " debug_moves="
                                              << DebugMoveLimit(rank));
  LaunchTmpPostKernel(
      expert_moves.data_ptr<int64_t>(),
      expert_moves.size(0),
      expert_moves.stride(0),
      device_buffer_table,
      max_registered_buffers,
      send_buffer_ptr,
      send_buffer_nbytes,
      signal_base,
      signal_stride_u64,
      signal_epoch,
      rank,
      world_size,
      num_sms,
      DebugMoveLimit(rank),
      stream);
  CheckCuda(cudaGetLastError(), "LaunchTmpPostKernel");

  if (wait_for_remote) {
    EnqueueWaitKernel(
        expert_moves,
        signal_base,
        signal_stride_u64,
        signal_epoch,
        rank,
        world_size,
        num_sms,
        stream);
  }

  CheckCuda(
      cudaEventRecord(done_event, stream),
      "cudaEventRecord(nvshmem rebalance done)");
  return EventHandle(start_event, done_event, expert_moves, signal_epoch);
}

EventHandle Accept(
    const std::vector<ResolvedLocalCopy>& copies,
    const EventHandle* previous_event,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    int rank,
    int world_size,
    int num_sms,
    bool quiet_send_buffer,
    bool stream_has_rebalance_dependency,
    cudaStream_t rebalance_stream,
    cudaStream_t stream) {
  cudaEvent_t start_event = nullptr;
  cudaEvent_t done_event = nullptr;
  RecordEventPair(stream, &start_event, &done_event, "nvshmem accept");
  EXPERTEP_DLOG(
      rank,
      "nvshmem accept enqueue copies=" << copies.size()
                                       << " has_previous_event="
                                       << (previous_event != nullptr)
                                       << " quiet=" << quiet_send_buffer
                                       << " stream_has_rebalance_dependency="
                                       << stream_has_rebalance_dependency);

  if (quiet_send_buffer) {
    EXPERTEP_DLOG(rank, "nvshmem accept quiet_on_stream start");
    if (!stream_has_rebalance_dependency && rebalance_stream != nullptr) {
      EXPERTEP_DLOG(
          rank,
          "nvshmem accept synchronize rebalance stream before quiet");
      CheckCuda(
          cudaStreamSynchronize(rebalance_stream),
          "cudaStreamSynchronize(nvshmem rebalance before quiet)");
    }
    nvshmemx_quiet_on_stream(stream);
    EXPERTEP_DLOG(rank, "nvshmem accept quiet_on_stream enqueued");
  }

  std::vector<torch::Tensor> retained_tensors;
  if (previous_event != nullptr && previous_event->HasExpertMoves()) {
    const torch::Tensor& expert_moves = previous_event->ExpertMoves();
    retained_tensors.push_back(expert_moves);
    EnqueueWaitKernel(
        expert_moves,
        signal_base,
        signal_stride_u64,
        previous_event->SignalEpoch(),
        rank,
        world_size,
        num_sms,
        stream);
  }

  EnqueueAcceptCopies(copies, rank, stream);

  CheckCuda(
      cudaEventRecord(done_event, stream),
      "cudaEventRecord(nvshmem accept done)");
  return EventHandle(start_event, done_event, std::move(retained_tensors));
}

}  // namespace expertep::nvshmem_backend
