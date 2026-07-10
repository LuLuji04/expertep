#include "nvshmem/backend.hpp"

#include "nvshmem/move.cuh"

#include <ATen/ATen.h>
#include <nvshmemx.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace expertep::nvshmem_backend {
namespace {

constexpr uint64_t kDefaultTileBytes = 512ull << 10;
constexpr uint64_t kMinTileBytes = 4ull << 10;

size_t TensorBytes(const torch::Tensor& tensor) {
  return static_cast<size_t>(tensor.numel()) *
         static_cast<size_t>(tensor.element_size());
}

uint64_t CeilDiv(uint64_t value, uint64_t divisor) {
  return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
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

uint64_t CountTilesForCopies(
    const std::vector<ResolvedSendBufferCopy>& copies,
    uint64_t tile_bytes) {
  uint64_t tiles = 0;
  for (const auto& copy : copies) {
    const uint64_t copy_tiles =
        CeilDiv(static_cast<uint64_t>(copy.nbytes), tile_bytes);
    if (tiles > std::numeric_limits<uint64_t>::max() - copy_tiles) {
      throw std::overflow_error("NVSHMEM remote tile count overflow");
    }
    tiles += copy_tiles;
  }
  return tiles;
}

int DeviceSms() {
  int device = 0;
  CheckCuda(cudaGetDevice(&device), "cudaGetDevice");
  cudaDeviceProp props{};
  CheckCuda(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
  return std::max(props.multiProcessorCount, 1);
}

int ResolveWorkerCtas(int requested_num_sms, uint64_t remote_tiles) {
  if (remote_tiles == 0) {
    return 0;
  }
  const int device_sms = DeviceSms();
  int limit = requested_num_sms > 0 ? requested_num_sms : device_sms;
  limit = std::max(1, std::min(limit, device_sms));
  return static_cast<int>(
      std::min<uint64_t>(remote_tiles, static_cast<uint64_t>(limit)));
}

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

void EnqueueSignalKernel(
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
  EXPERTEP_DLOG(
      rank,
      "nvshmem signal enqueue moves=" << expert_moves.size(0)
                                      << " epoch=" << signal_epoch
                                      << " signal_stride="
                                      << signal_stride_u64);
  LaunchTmpSignalKernel(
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
  CheckCuda(cudaGetLastError(), "LaunchTmpSignalKernel");
}

void EnqueueSendBufferCopies(
    const std::vector<ResolvedSendBufferCopy>& copies,
    void* send_buffer_base,
    uint64_t send_buffer_nbytes,
    int rank,
    cudaStream_t stream) {
  EXPERTEP_DLOG(rank, "nvshmem send staging copy enqueue count=" << copies.size());
  if (copies.empty()) {
    return;
  }
  if (send_buffer_base == nullptr || send_buffer_nbytes == 0) {
    throw std::invalid_argument("send buffer is not initialized");
  }
  auto* base = static_cast<char*>(send_buffer_base);
  for (const auto& copy : copies) {
    if (copy.src_ptr == nullptr || copy.nbytes == 0 ||
        copy.dst_offset > send_buffer_nbytes ||
        copy.nbytes > send_buffer_nbytes - copy.dst_offset) {
      throw std::invalid_argument("invalid NVSHMEM send staging copy");
    }
    CheckCuda(
        cudaMemcpyAsync(
            base + copy.dst_offset,
            copy.src_ptr,
            copy.nbytes,
            cudaMemcpyDeviceToDevice,
            stream),
        "cudaMemcpyAsync(nvshmem send staging)");
  }
}

void EnqueueLocalMoveCopies(
    const std::vector<ResolvedLocalCopy>& copies,
    int rank,
    cudaStream_t stream) {
  EXPERTEP_DLOG(rank, "nvshmem local move copy enqueue count=" << copies.size());
  for (const auto& copy : copies) {
    if (copy.src_ptr == nullptr || copy.dst_ptr == nullptr || copy.nbytes == 0) {
      throw std::invalid_argument("invalid NVSHMEM local move copy");
    }
    CheckCuda(
        cudaMemcpyAsync(
            copy.dst_ptr,
            copy.src_ptr,
            copy.nbytes,
            cudaMemcpyDeviceToDevice,
            stream),
        "cudaMemcpyAsync(nvshmem local move)");
  }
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

uint64_t ResolveTileBytes() {
  const char* value = std::getenv("EXPERTEP_NVSHMEM_TILE_BYTES");
  if (value == nullptr || value[0] == '\0') {
    return kDefaultTileBytes;
  }

  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (errno != 0 || end == value || parsed == 0) {
    return kDefaultTileBytes;
  }
  return std::max<uint64_t>(static_cast<uint64_t>(parsed), kMinTileBytes);
}

uint64_t CountRemoteTilesForSource(
    const std::vector<ExpertMove>& moves,
    int source_rank,
    uint64_t tile_bytes) {
  if (tile_bytes == 0) {
    throw std::invalid_argument("NVSHMEM tile bytes must be non-zero");
  }
  uint64_t tiles = 0;
  for (const auto& move : moves) {
    if (move.src_rank != source_rank || move.dst_rank == source_rank ||
        move.nbytes == 0) {
      continue;
    }
    const uint64_t move_tiles =
        CeilDiv(static_cast<uint64_t>(move.nbytes), tile_bytes);
    if (tiles > std::numeric_limits<uint64_t>::max() - move_tiles) {
      throw std::overflow_error("NVSHMEM remote tile count overflow");
    }
    tiles += move_tiles;
  }
  return tiles;
}

uint64_t SignalStrideForMoves(
    const std::vector<ExpertMove>& moves,
    int world_size,
    uint64_t tile_bytes) {
  (void)world_size;
  (void)tile_bytes;
  return std::max<uint64_t>(
      static_cast<uint64_t>(moves.size()), static_cast<uint64_t>(1));
}

EventHandle Rebalance(
    const torch::Tensor& expert_moves,
    const DeviceBufferEntry* device_buffer_table,
    uint64_t max_registered_buffers,
    const std::vector<ResolvedLocalCopy>& local_move_copies,
    const std::vector<ResolvedSendBufferCopy>& send_buffer_copies,
    const torch::Tensor& send_buffer,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    uint64_t tile_bytes,
    bool wait_for_remote,
    cudaStream_t stream) {
  if (signal_base == nullptr || signal_stride_u64 == 0) {
    throw std::runtime_error("signal buffer is not initialized");
  }
  if (static_cast<uint64_t>(expert_moves.size(0)) > signal_stride_u64) {
    throw std::out_of_range(
        "expert_moves rows exceed per-rank-pair signal buffer stride");
  }
  if (tile_bytes == 0) {
    throw std::invalid_argument("NVSHMEM tile bytes must be non-zero");
  }
  const uint64_t remote_tile_count =
      CountTilesForCopies(send_buffer_copies, tile_bytes);
  const int worker_ctas = ResolveWorkerCtas(num_sms, remote_tile_count);

  cudaEvent_t start_event = nullptr;
  cudaEvent_t done_event = nullptr;
  RecordEventPair(stream, &start_event, &done_event, "nvshmem rebalance");

  void* send_buffer_ptr = nullptr;
  uint64_t send_buffer_nbytes = 0;
  if (send_buffer.defined() && send_buffer.numel() > 0) {
    send_buffer_ptr = send_buffer.data_ptr();
    send_buffer_nbytes = static_cast<uint64_t>(TensorBytes(send_buffer));
  }
  EnqueueSendBufferCopies(
      send_buffer_copies, send_buffer_ptr, send_buffer_nbytes, rank, stream);
  EnqueueLocalMoveCopies(local_move_copies, rank, stream);
  EXPERTEP_DLOG(
      rank,
      "nvshmem rebalance post enqueue moves=" << expert_moves.size(0)
                                              << " epoch=" << signal_epoch
                                              << " wait_for_remote="
                                              << wait_for_remote
                                              << " local_move_copies="
                                              << local_move_copies.size()
                                              << " send_buffer_nbytes="
                                              << send_buffer_nbytes
                                              << " tile_bytes=" << tile_bytes
                                              << " remote_tiles="
                                              << remote_tile_count
                                              << " worker_ctas=" << worker_ctas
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
      remote_tile_count,
      tile_bytes,
      worker_ctas,
      DebugMoveLimit(rank),
      stream);
  CheckCuda(cudaGetLastError(), "LaunchTmpPostKernel");

  if (wait_for_remote) {
    nvshmemx_quiet_on_stream(stream);
    EnqueueSignalKernel(
        expert_moves,
        signal_base,
        signal_stride_u64,
        signal_epoch,
        rank,
        world_size,
        num_sms,
        stream);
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
  return EventHandle(
      start_event, done_event, expert_moves, signal_epoch, tile_bytes);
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
    EnqueueSignalKernel(
        expert_moves,
        signal_base,
        signal_stride_u64,
        previous_event->SignalEpoch(),
        rank,
        world_size,
        num_sms,
        stream);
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
