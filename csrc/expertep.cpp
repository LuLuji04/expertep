#include "expertep.hpp"

#include "backend_common.hpp"
#include "nccl/backend.hpp"
#include "nvshmem/backend.hpp"
#include "tent/backend.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace expertep {
namespace {

void CheckDescriptorTensor(
    const torch::Tensor& tensor,
    int64_t cols,
    const char* name) {
  if (!tensor.defined()) {
    throw std::invalid_argument(std::string(name) + " is undefined");
  }
  if (tensor.scalar_type() != torch::kInt64) {
    throw std::invalid_argument(std::string(name) + " must be int64");
  }
  if (tensor.dim() != 2 || tensor.size(1) != cols) {
    throw std::invalid_argument(
        std::string(name) + " must have shape [N, expected_cols]");
  }
  if (!tensor.is_contiguous()) {
    throw std::invalid_argument(std::string(name) + " must be contiguous");
  }
}

int64_t Read(const int64_t* row, int64_t col) {
  return row[col];
}

size_t TensorBytes(const torch::Tensor& tensor) {
  return static_cast<size_t>(tensor.numel()) *
         static_cast<size_t>(tensor.element_size());
}

uint64_t CeilDivU64(uint64_t value, uint64_t divisor) {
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

#define EXPERTEP_DLOG(rank, message)                                      \
  do {                                                                    \
    if (DebugEnabledForRank(rank)) {                                      \
      std::cerr << "[expertep][rank " << (rank) << "] " << message        \
                << std::endl;                                             \
    }                                                                     \
  } while (0)

void StreamWaitStream(cudaStream_t dst, cudaStream_t src, const char* label) {
  if (dst == src) {
    return;
  }
  cudaEvent_t event = nullptr;
  CheckCuda(
      cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
      "cudaEventCreateWithFlags(stream wait)");
  CheckCuda(cudaEventRecord(event, src), "cudaEventRecord(stream wait)");
  CheckCuda(cudaStreamWaitEvent(dst, event, 0), label);
  CheckCuda(cudaEventDestroy(event), "cudaEventDestroy(stream wait)");
}

std::vector<ExpertMove> ParseExpertMoves(const torch::Tensor& tensor) {
  CheckDescriptorTensor(tensor, kExpertMoveCols, "expert_moves");
  const auto cpu_tensor = tensor.device().is_cpu() ? tensor : tensor.cpu();
  const auto* data = cpu_tensor.data_ptr<int64_t>();
  std::vector<ExpertMove> moves;
  moves.reserve(cpu_tensor.size(0));

  for (int64_t i = 0; i < cpu_tensor.size(0); ++i) {
    const int64_t* row = data + i * kExpertMoveCols;
    moves.push_back(ExpertMove{
        .src_rank = static_cast<int>(Read(row, kMoveSrcRank)),
        .dst_rank = static_cast<int>(Read(row, kMoveDstRank)),
        .layer_id = static_cast<int>(Read(row, kMoveLayerId)),
        .expert_id = static_cast<int>(Read(row, kMoveExpertId)),
        .tensor_kind = static_cast<uint32_t>(Read(row, kMoveTensorKind)),
        .src_expert_buffer_id =
            static_cast<uint64_t>(Read(row, kMoveSrcBufferId)),
        .dst_buffer_id = static_cast<uint64_t>(Read(row, kMoveDstBufferId)),
        .src_offset = static_cast<size_t>(Read(row, kMoveSrcOffset)),
        .dst_offset = static_cast<size_t>(Read(row, kMoveDstOffset)),
        .nbytes = static_cast<size_t>(Read(row, kMoveNbytes)),
        .flags = static_cast<uint32_t>(Read(row, kMoveFlags)),
        .send_buffer_offset =
            static_cast<size_t>(Read(row, kMoveReserved1)),
    });
  }
  return moves;
}

}  // namespace

struct EventHandle::State {
  cudaEvent_t start_event = nullptr;
  cudaEvent_t done_event = nullptr;
  torch::Tensor expert_moves;
  std::vector<torch::Tensor> retained_tensors;
  uint64_t signal_epoch = 0;
  uint64_t signal_tile_bytes = 0;

  ~State() {
    if (start_event != nullptr) {
      cudaEventDestroy(start_event);
    }
    if (done_event != nullptr) {
      cudaEventDestroy(done_event);
    }
  }
};

EventHandle::EventHandle() : state_(std::make_shared<State>()) {
  cudaEventCreateWithFlags(&state_->done_event, cudaEventDisableTiming);
  cudaEventRecord(state_->done_event, at::cuda::getCurrentCUDAStream().stream());
}

EventHandle::EventHandle(cudaEvent_t start_event, cudaEvent_t done_event)
    : state_(std::make_shared<State>()) {
  state_->start_event = start_event;
  state_->done_event = done_event;
}

EventHandle::EventHandle(
    cudaEvent_t start_event,
    cudaEvent_t done_event,
    std::vector<torch::Tensor> retained_tensors)
    : EventHandle(start_event, done_event) {
  state_->retained_tensors = std::move(retained_tensors);
}

EventHandle::EventHandle(
    cudaEvent_t start_event,
    cudaEvent_t done_event,
    torch::Tensor expert_moves,
    uint64_t signal_epoch,
    uint64_t signal_tile_bytes)
    : EventHandle(start_event, done_event) {
  state_->expert_moves = std::move(expert_moves);
  state_->signal_epoch = signal_epoch;
  state_->signal_tile_bytes = signal_tile_bytes;
}

void EventHandle::Wait() const {
  if (state_ != nullptr && state_->done_event != nullptr) {
    cudaEventSynchronize(state_->done_event);
  }
}

bool EventHandle::Done() const {
  return state_ == nullptr || state_->done_event == nullptr ||
         cudaEventQuery(state_->done_event) == cudaSuccess;
}

cudaEvent_t EventHandle::Event() const {
  return state_ == nullptr ? nullptr : state_->done_event;
}

float EventHandle::ElapsedMs() const {
  if (state_ == nullptr || state_->start_event == nullptr ||
      state_->done_event == nullptr) {
    return 0.0f;
  }
  float ms = 0.0f;
  return cudaEventElapsedTime(&ms, state_->start_event, state_->done_event) ==
                 cudaSuccess
             ? ms
             : -1.0f;
}

bool EventHandle::HasExpertMoves() const {
  return state_ != nullptr && state_->expert_moves.defined();
}

const torch::Tensor& EventHandle::ExpertMoves() const {
  if (!HasExpertMoves()) {
    throw std::runtime_error("event does not carry expert_moves");
  }
  return state_->expert_moves;
}

uint64_t EventHandle::SignalEpoch() const {
  return state_ == nullptr ? 0 : state_->signal_epoch;
}

uint64_t EventHandle::SignalTileBytes() const {
  return state_ == nullptr ? 0 : state_->signal_tile_bytes;
}

namespace {

class ExpertEpBuffer final : public Buffer {
 public:
  ExpertEpBuffer(int rank, int world_size, Config default_config)
      : rank_(rank),
        world_size_(world_size),
        default_config_(std::move(default_config)),
        max_registered_buffers_(default_config_.max_registered_buffers),
        host_buffer_table_(max_registered_buffers_ + 1) {
    if (rank < 0 || world_size <= 0 || rank >= world_size) {
      throw std::invalid_argument("invalid rank/world_size");
    }
    if (max_registered_buffers_ == 0) {
      throw std::invalid_argument("max_registered_buffers must be positive");
    }
    CheckCuda(
        cudaStreamCreateWithFlags(&comm_stream_, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags");
    CheckCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_buffer_table_),
            host_buffer_table_.size() * sizeof(DeviceBufferEntry)),
        "cudaMalloc(device_buffer_table)");
    CheckCuda(
        cudaMemset(
            device_buffer_table_,
            0,
            host_buffer_table_.size() * sizeof(DeviceBufferEntry)),
        "cudaMemset(device_buffer_table)");
  }

  ~ExpertEpBuffer() override {
    if (comm_stream_ != nullptr) {
      if (send_buffer_needs_quiet_) {
        nvshmemx_quiet_on_stream(comm_stream_);
        send_buffer_needs_quiet_ = false;
      }
      cudaStreamSynchronize(comm_stream_);
    }
    ReleaseRecvBuffers();
    if (owns_signal_buffer_ && signal_base_ != nullptr) {
      nvshmem_free(signal_base_);
      signal_base_ = nullptr;
    }
    if (device_buffer_table_ != nullptr) {
      cudaFree(device_buffer_table_);
    }
    if (comm_stream_ != nullptr) {
      cudaStreamDestroy(comm_stream_);
    }
  }

  bool IsAvailable() const override {
    // TODO: return real NVSHMEM/IPC runtime availability after Sync().
    return true;
  }

  cudaStream_t CommStream() const override { return comm_stream_; }

  uint64_t RegisterExpertBuffer(
      void* ptr,
      size_t nbytes,
      ExpertBufferRole role,
      bool remote_writable) override {
    if (role == ExpertBufferRole::kRecv) {
      throw std::invalid_argument("expert buffer cannot use recv role");
    }
    return RegisterBuffer(ptr, nbytes, role, remote_writable);
  }

  uint64_t RegisterRecvBuffer(
      void* ptr,
      size_t nbytes,
      bool remote_writable) override {
    return RegisterBuffer(ptr, nbytes, ExpertBufferRole::kRecv, remote_writable);
  }

  void RegisterSignalBuffer(void* ptr, size_t nbytes) override {
    if (owns_signal_buffer_ && signal_base_ != nullptr && signal_base_ != ptr) {
      CheckCuda(cudaStreamSynchronize(comm_stream_), "sync before signal reset");
      nvshmem_free(signal_base_);
    }
    owns_signal_buffer_ = false;
    SetSignalBuffer(ptr, nbytes);
  }

  void SetSignalBuffer(void* ptr, size_t nbytes) {
    if (ptr == nullptr || nbytes == 0) {
      throw std::invalid_argument("cannot register empty signal buffer");
    }
    const size_t total_u64 = nbytes / sizeof(uint64_t);
    const size_t num_pairs =
        static_cast<size_t>(world_size_) * static_cast<size_t>(world_size_);
    if (total_u64 < num_pairs) {
      throw std::invalid_argument(
          "signal buffer must hold at least world_size * world_size uint64s");
    }
    signal_base_ = reinterpret_cast<uint64_t*>(ptr);
    signal_capacity_u64_ = total_u64;
    signal_stride_u64_ = total_u64 / num_pairs;
    signal_targets_.assign(signal_capacity_u64_, 0);
    CheckCuda(
        cudaMemsetAsync(signal_base_, 0, nbytes, comm_stream_),
        "cudaMemsetAsync(signal_buffer)");
    CheckCuda(cudaStreamSynchronize(comm_stream_), "sync signal buffer memset");
  }

  void UnregisterBuffer(uint64_t buffer_id) override {
    tent_backend::UnregisterBuffer(buffer_id);
    buffers_.erase(buffer_id);
    for (auto it = tensor_buffer_ids_.begin(); it != tensor_buffer_ids_.end();) {
      if (it->second == buffer_id) {
        it = tensor_buffer_ids_.erase(it);
      } else {
        ++it;
      }
    }
    if (buffer_id <= max_registered_buffers_) {
      host_buffer_table_[buffer_id] = DeviceBufferEntry{};
      SyncBufferEntry(buffer_id);
    }
  }

  std::optional<EventHandle> rebalance(
      const std::vector<torch::Tensor>& expert_weights,
      const torch::Tensor& old_physical_to_logical_map,
      const torch::Tensor& new_physical_to_logical_map,
      const Config& config,
      std::optional<EventHandle>& previous_event,
      bool async) override {
    ScopedConfig scoped_config(default_config_, config);
    const int64_t num_local_physical_experts =
        ValidateExpertTensorList(expert_weights);
    const torch::Tensor old_map =
        MapToCpuInt64(old_physical_to_logical_map, "old_physical_to_logical_map");
    const torch::Tensor new_map =
        MapToCpuInt64(new_physical_to_logical_map, "new_physical_to_logical_map");
    ValidateDistributionMaps(old_map, new_map, num_local_physical_experts);
    EnsureRecvBuffers(expert_weights);

    std::vector<uint64_t> expert_buffer_ids;
    std::vector<uint64_t> recv_buffer_ids;
    std::vector<size_t> bytes_per_expert;
    expert_buffer_ids.reserve(expert_weights.size());
    recv_buffer_ids.reserve(recv_buffers_.size());
    bytes_per_expert.reserve(expert_weights.size());
    for (size_t i = 0; i < expert_weights.size(); ++i) {
      expert_buffer_ids.push_back(RegisterTensorBuffer(
          expert_weights[i], ExpertBufferRole::kActiveExpert, false));
      recv_buffer_ids.push_back(
          RegisterTensorBuffer(recv_buffers_[i], ExpertBufferRole::kRecv, true));
      bytes_per_expert.push_back(
          TensorBytes(expert_weights[i]) /
          static_cast<size_t>(num_local_physical_experts));
    }

    size_t send_buffer_bytes = 0;
    const bool use_nvshmem_backend = UseNvshmem();
    torch::Tensor expert_moves_cpu = BuildDistributionExpertMoves(
        old_map,
        new_map,
        expert_buffer_ids,
        recv_buffer_ids,
        bytes_per_expert,
        num_local_physical_experts,
        use_nvshmem_backend ? &send_buffer_bytes : nullptr);
    const auto expert_moves_host = ParseExpertMoves(expert_moves_cpu);
    size_t local_moves = 0;
    size_t remote_send_moves = 0;
    size_t remote_recv_moves = 0;
    size_t total_remote_bytes = 0;
    for (const auto& move : expert_moves_host) {
      if (move.src_rank == rank_ && move.dst_rank == rank_) {
        ++local_moves;
      } else {
        if (move.src_rank == rank_) {
          ++remote_send_moves;
          total_remote_bytes += move.nbytes;
        }
        if (move.dst_rank == rank_) {
          ++remote_recv_moves;
        }
      }
    }
    EXPERTEP_DLOG(
        rank_,
        "rebalance enter method=" << default_config_.method
                                  << " async=" << async
                                  << " moves=" << expert_moves_host.size()
                                  << " local=" << local_moves
                                  << " remote_send=" << remote_send_moves
                                  << " remote_recv=" << remote_recv_moves
                                  << " remote_send_bytes=" << total_remote_bytes
                                  << " send_buffer_bytes=" << send_buffer_bytes);

    if (previous_event.has_value() && previous_event->Event() != nullptr) {
      EXPERTEP_DLOG(rank_, "rebalance wait previous event on comm stream");
      CheckCuda(
          cudaStreamWaitEvent(comm_stream_, previous_event->Event(), 0),
          "cudaStreamWaitEvent(rebalance previous)");
    }
    cudaStream_t current_stream = at::cuda::getCurrentCUDAStream().stream();

    if (UseNccl()) {
      EXPERTEP_DLOG(rank_, "rebalance dispatch nccl");
      StreamWaitStream(
          comm_stream_, current_stream, "cudaStreamWaitEvent(rebalance current)");
      EventHandle event = nccl_backend::Rebalance(
          rank_, ResolveRebalanceMoves(expert_moves_host), comm_stream_);
      if (async) {
        return event;
      }
      event.Wait();
      return std::nullopt;
    }
    if (UseTent()) {
      EXPERTEP_DLOG(rank_, "rebalance dispatch tent");
      StreamWaitStream(
          comm_stream_, current_stream, "cudaStreamWaitEvent(rebalance current)");
      EventHandle event = tent_backend::Rebalance(
          rank_, world_size_, ResolveRebalanceMoves(expert_moves_host), comm_stream_);
      if (async) {
        return event;
      }
      event.Wait();
      return std::nullopt;
    }

    if (use_nvshmem_backend) {
      const uint64_t tile_bytes = nvshmem_backend::ResolveTileBytes();
      const uint64_t signal_stride =
          nvshmem_backend::SignalStrideForMoves(
              expert_moves_host, world_size_, tile_bytes);
      EXPERTEP_DLOG(
          rank_,
          "rebalance dispatch nvshmem recv wait_for_remote="
              << (!async) << " tile_bytes=" << tile_bytes
              << " signal_stride=" << signal_stride);
      EnsureSignalCapacity(static_cast<size_t>(signal_stride));
      PrepareNvshmemSignalTargets(expert_moves_cpu, tile_bytes);
      const torch::Tensor expert_moves = expert_moves_cpu.to(
          torch::TensorOptions()
              .dtype(torch::kInt64)
              .device(torch::kCUDA, at::cuda::current_device()),
          /*non_blocking=*/true,
          /*copy=*/true);
      StreamWaitStream(
          comm_stream_, current_stream, "cudaStreamWaitEvent(rebalance current)");
      torch::Tensor& send_buffer = EnsureSendBufferCapacity(send_buffer_bytes);
      const auto local_move_copies =
          ResolveLocalMoveCopies(expert_moves_host);
      const auto send_buffer_copies =
          ResolveSendBufferCopies(expert_moves_host, send_buffer_bytes);
      const uint64_t signal_epoch = NextSignalEpoch(signal_stride);
      EventHandle post_event =
          nvshmem_backend::Rebalance(
              expert_moves,
              device_buffer_table_,
              max_registered_buffers_,
              local_move_copies,
              send_buffer_copies,
              send_buffer,
              signal_base_,
              signal_stride_u64_,
              signal_epoch,
              rank_,
              world_size_,
              default_config_.num_sms,
              tile_bytes,
              !async,
              comm_stream_);
      if (send_buffer_bytes > 0) {
        send_buffer_needs_quiet_ = true;
        EXPERTEP_DLOG(rank_, "rebalance marked send buffer dirty");
      }
      if (async) {
        EXPERTEP_DLOG(rank_, "rebalance return async event");
        return post_event;
      }
      post_event.Wait();
      EXPERTEP_DLOG(rank_, "rebalance synchronous wait complete");
      return std::nullopt;
    }

    throw std::invalid_argument(
        "unsupported ExpertEP rebalance method: " + default_config_.method);
  }

  void accept(
      const std::vector<torch::Tensor>& expert_weights,
      const Config& config,
      std::optional<EventHandle>& previous_event) override {
    ScopedConfig scoped_config(default_config_, config);
    ValidateExpertTensorList(expert_weights);
    EnsureRecvBuffers(expert_weights);
    const bool use_nvshmem_backend = UseNvshmem();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool has_previous_event =
        previous_event.has_value() && previous_event->Event() != nullptr;
    EXPERTEP_DLOG(
        rank_,
        "accept enter method=" << default_config_.method
                               << " has_previous_event=" << has_previous_event
                               << " quiet_send_buffer="
                               << send_buffer_needs_quiet_);
    if (previous_event.has_value() && previous_event->Event() != nullptr) {
      EXPERTEP_DLOG(rank_, "accept wait previous event on current stream");
      CheckCuda(
          cudaStreamWaitEvent(stream, previous_event->Event(), 0),
          "cudaStreamWaitEvent(accept previous)");
    }

    if (UseNccl()) {
      EXPERTEP_DLOG(rank_, "accept dispatch nccl");
      EventHandle event =
          nccl_backend::Accept(ResolveAcceptCopies(expert_weights, recv_buffers_), stream);
      event.Wait();
      EXPERTEP_DLOG(rank_, "accept nccl complete");
      return;
    }
    if (UseTent()) {
      EXPERTEP_DLOG(rank_, "accept dispatch tent");
      EventHandle event =
          tent_backend::Accept(ResolveAcceptCopies(expert_weights, recv_buffers_), stream);
      event.Wait();
      EXPERTEP_DLOG(rank_, "accept tent complete");
      return;
    }
    if (use_nvshmem_backend) {
      const bool quiet_send_buffer = send_buffer_needs_quiet_;
      EXPERTEP_DLOG(
          rank_,
          "accept dispatch nvshmem recv quiet=" << quiet_send_buffer);
      EventHandle event = nvshmem_backend::Accept(
          ResolveAcceptCopies(expert_weights, recv_buffers_),
          previous_event.has_value() ? &(*previous_event) : nullptr,
          signal_base_,
          signal_stride_u64_,
          rank_,
          world_size_,
          default_config_.num_sms,
          quiet_send_buffer,
          has_previous_event,
          comm_stream_,
          stream);
      if (quiet_send_buffer) {
        send_buffer_needs_quiet_ = false;
        EXPERTEP_DLOG(rank_, "accept cleared send buffer dirty flag");
      }
      event.Wait();
      EXPERTEP_DLOG(rank_, "accept nvshmem recv complete");
      return;
    }

    throw std::invalid_argument(
        "unsupported ExpertEP accept method: " + default_config_.method);
  }

 private:
  struct ScopedConfig {
    ScopedConfig(Config& target, const Config& replacement)
        : target(target), saved(target) {
      target = replacement;
    }
    ~ScopedConfig() {
      target = saved;
    }
    Config& target;
    Config saved;
  };

  torch::Tensor& EnsureSendBufferCapacity(size_t required_bytes) {
    if (required_bytes == 0) {
      return send_buffer_;
    }
    if (required_bytes >
        static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      throw std::out_of_range("send buffer allocation is too large");
    }
    if (send_buffer_needs_quiet_) {
      throw std::runtime_error(
          "send buffer is still dirty; call accept before the next rebalance");
    }
    const bool needs_resize =
        !send_buffer_.defined() || send_buffer_capacity_bytes_ < required_bytes;
    if (needs_resize) {
      send_buffer_ = at::empty(
          {static_cast<int64_t>(required_bytes)},
          torch::TensorOptions()
              .dtype(torch::kUInt8)
              .device(torch::kCUDA, at::cuda::current_device()));
      send_buffer_capacity_bytes_ = required_bytes;
    }
    return send_buffer_;
  }

  torch::Tensor AllocateRecvBufferLike(const torch::Tensor& reference) const {
    if (UseNvshmem()) {
      void* ptr = nvshmem_malloc(TensorBytes(reference));
      if (ptr == nullptr) {
        throw std::runtime_error(
            "nvshmem_malloc failed while allocating ExpertEP recv buffer");
      }
      return at::from_blob(
          ptr,
          reference.sizes().vec(),
          [](void* data) {
            if (data != nullptr) {
              nvshmem_free(data);
            }
          },
          reference.options());
    }
    return at::empty(reference.sizes(), reference.options());
  }

  static bool TensorMatchesReference(
      const torch::Tensor& tensor,
      const torch::Tensor& reference) {
    return tensor.defined() && tensor.is_cuda() && tensor.is_contiguous() &&
           tensor.device() == reference.device() &&
           tensor.scalar_type() == reference.scalar_type() &&
           tensor.sizes() == reference.sizes();
  }

  void ReleaseRecvBuffers() {
    if (!recv_buffer_ids_.empty()) {
      CheckCuda(
          cudaStreamSynchronize(comm_stream_),
          "cudaStreamSynchronize(before recv buffer release)");
    }
    for (const uint64_t buffer_id : recv_buffer_ids_) {
      UnregisterBuffer(buffer_id);
    }
    recv_buffer_ids_.clear();
    recv_buffers_.clear();
    recv_buffers_use_nvshmem_ = false;
  }

  void EnsureRecvBuffers(const std::vector<torch::Tensor>& expert_weights) {
    if (recv_buffers_.empty()) {
      recv_buffers_.reserve(expert_weights.size());
      recv_buffer_ids_.reserve(expert_weights.size());
      recv_buffers_use_nvshmem_ = UseNvshmem();
      for (const auto& expert_weight : expert_weights) {
        recv_buffers_.push_back(AllocateRecvBufferLike(expert_weight));
        recv_buffer_ids_.push_back(RegisterTensorBuffer(
            recv_buffers_.back(), ExpertBufferRole::kRecv, true));
      }
      EXPERTEP_DLOG(
          rank_,
          "recv buffers ready count=" << recv_buffers_.size()
                                      << " nvshmem="
                                      << recv_buffers_use_nvshmem_);
      return;
    }

    if (recv_buffers_.size() != expert_weights.size()) {
      throw std::invalid_argument(
          "expert tensor count changed after recv buffer initialization; "
          "create a new Buffer for a different layout");
    }
    if (recv_buffers_use_nvshmem_ != UseNvshmem()) {
      throw std::invalid_argument(
          "backend allocator changed after recv buffer initialization; "
          "create a new Buffer for a different backend");
    }
    for (size_t i = 0; i < expert_weights.size(); ++i) {
      if (!TensorMatchesReference(recv_buffers_[i], expert_weights[i])) {
        throw std::invalid_argument(
            "expert tensor shape, dtype, or device changed after recv buffer "
            "initialization; create a new Buffer for a different layout");
      }
    }
  }

  static void CheckCudaContiguousTensor(
      const torch::Tensor& tensor,
      const char* name) {
    if (!tensor.defined()) {
      throw std::invalid_argument(std::string(name) + " is undefined");
    }
    if (!tensor.is_cuda()) {
      throw std::invalid_argument(std::string(name) + " must be CUDA");
    }
    if (!tensor.is_contiguous()) {
      throw std::invalid_argument(std::string(name) + " must be contiguous");
    }
  }

  static torch::Tensor MapToCpuInt64(
      const torch::Tensor& tensor,
      const char* name) {
    if (!tensor.defined()) {
      throw std::invalid_argument(std::string(name) + " is undefined");
    }
    if (tensor.scalar_type() != torch::kInt64) {
      throw std::invalid_argument(std::string(name) + " must be int64");
    }
    if (tensor.dim() != 1) {
      throw std::invalid_argument(std::string(name) + " must be 1-D");
    }
    torch::Tensor cpu_tensor = tensor.device().is_cpu() ? tensor : tensor.cpu();
    if (!cpu_tensor.is_contiguous()) {
      cpu_tensor = cpu_tensor.contiguous();
    }
    return cpu_tensor;
  }

  static int64_t ValidateExpertTensorList(
      const std::vector<torch::Tensor>& expert_weights) {
    if (expert_weights.empty()) {
      throw std::invalid_argument("expert_weights must be non-empty");
    }

    CheckCudaContiguousTensor(expert_weights[0], "expert_weights[0]");
    if (expert_weights[0].dim() < 1 || expert_weights[0].size(0) <= 0) {
      throw std::invalid_argument(
          "expert_weights tensors must have shape [num_local_experts, ...]");
    }
    const int64_t num_local_physical_experts = expert_weights[0].size(0);
    const auto device = expert_weights[0].device();

    for (size_t i = 0; i < expert_weights.size(); ++i) {
      CheckCudaContiguousTensor(expert_weights[i], "expert_weights");
      if (expert_weights[i].device() != device) {
        throw std::invalid_argument("all expert tensors must be on one device");
      }
      if (expert_weights[i].dim() < 1 ||
          expert_weights[i].size(0) != num_local_physical_experts) {
        throw std::invalid_argument(
            "all expert tensors must have the same first dimension");
      }
      if (TensorBytes(expert_weights[i]) %
              static_cast<size_t>(num_local_physical_experts) !=
          0) {
        throw std::invalid_argument(
            "expert tensor bytes must be divisible by num_local_experts");
      }
    }
    return num_local_physical_experts;
  }

  void ValidateDistributionMaps(
      const torch::Tensor& old_map,
      const torch::Tensor& new_map,
      int64_t num_local_physical_experts) const {
    if (old_map.dim() != 1 || new_map.dim() != 1) {
      throw std::invalid_argument("old/new maps must be 1-D tensors");
    }
    const int64_t expected =
        static_cast<int64_t>(world_size_) * num_local_physical_experts;
    if (old_map.numel() != expected || new_map.numel() != expected) {
      throw std::invalid_argument(
          "old/new maps must have world_size * num_local_experts elements");
    }
  }

  uint64_t RegisterTensorBuffer(
      const torch::Tensor& tensor,
      ExpertBufferRole role,
      bool remote_writable) {
    const auto ptr = reinterpret_cast<uintptr_t>(tensor.data_ptr());
    const auto it = tensor_buffer_ids_.find(ptr);
    if (it != tensor_buffer_ids_.end()) {
      const auto& info = Lookup(it->second);
      if (info.nbytes != TensorBytes(tensor) || info.role != role ||
          (remote_writable && !info.remote_writable)) {
        throw std::invalid_argument(
            "tensor was already registered with incompatible metadata");
      }
      if (UseTent()) {
        tent_backend::RegisterBuffer(
            it->second, tensor.data_ptr(), TensorBytes(tensor));
      }
      return it->second;
    }

    const uint64_t buffer_id =
        RegisterBuffer(tensor.data_ptr(), TensorBytes(tensor), role, remote_writable);
    tensor_buffer_ids_.emplace(ptr, buffer_id);
    return buffer_id;
  }

  int NumGpusPerNode() const {
    if (default_config_.num_gpus_per_node <= 0) {
      return world_size_;
    }
    if (default_config_.num_gpus_per_node > world_size_ ||
        world_size_ % default_config_.num_gpus_per_node != 0) {
      throw std::invalid_argument(
          "config.num_gpus_per_node must divide world_size");
    }
    return default_config_.num_gpus_per_node;
  }

  static bool Contains(const std::vector<int>& values, int value) {
    return std::find(values.begin(), values.end(), value) != values.end();
  }

  static void PushUnique(std::vector<int>& values, int value) {
    if (!Contains(values, value)) {
      values.push_back(value);
    }
  }

  static int64_t ChunkIndexFromElementIndex(
      int64_t num_elements,
      int64_t num_chunks,
      int64_t element_index) {
    if (num_elements <= 0 || num_chunks <= 0 ||
        element_index < 0 || element_index >= num_elements) {
      throw std::invalid_argument("invalid chunk mapping");
    }
    const int64_t short_chunk_size = num_elements / num_chunks;
    const int64_t num_long_chunks = num_elements % num_chunks;
    const int64_t num_elements_for_long_chunks =
        num_long_chunks * (short_chunk_size + 1);
    if (element_index < num_elements_for_long_chunks) {
      return element_index / (short_chunk_size + 1);
    }
    if (short_chunk_size == 0) {
      throw std::invalid_argument("invalid sparse chunk mapping");
    }
    return num_long_chunks +
           (element_index - num_elements_for_long_chunks) / short_chunk_size;
  }

  static int ChunkValueFromElementValue(
      const std::vector<int>& chunk_values,
      const std::vector<int>& element_values,
      int element_value) {
    const auto it =
        std::find(element_values.begin(), element_values.end(), element_value);
    if (it == element_values.end()) {
      throw std::invalid_argument("element is not present in chunk mapping");
    }
    const int64_t element_index =
        static_cast<int64_t>(std::distance(element_values.begin(), it));
    const int64_t chunk_index = ChunkIndexFromElementIndex(
        static_cast<int64_t>(element_values.size()),
        static_cast<int64_t>(chunk_values.size()),
        element_index);
    return chunk_values[chunk_index];
  }

  static std::vector<int> SourceRanksForLogical(
      const int64_t* old_map,
      int64_t num_physical_experts,
      int64_t num_local_physical_experts,
      int64_t logical_id) {
    std::vector<int> ranks;
    for (int64_t src_slot = 0; src_slot < num_physical_experts; ++src_slot) {
      if (old_map[src_slot] != logical_id) {
        continue;
      }
      const int src_rank =
          static_cast<int>(src_slot / num_local_physical_experts);
      PushUnique(ranks, src_rank);
    }
    return ranks;
  }

  static std::vector<int> DestinationRanksNeedingComm(
      const int64_t* old_map,
      const int64_t* new_map,
      int64_t num_physical_experts,
      int64_t num_local_physical_experts,
      int64_t logical_id,
      const std::vector<int>& source_ranks) {
    (void)old_map;
    std::vector<int> ranks;
    for (int64_t dst_slot = 0; dst_slot < num_physical_experts; ++dst_slot) {
      if (new_map[dst_slot] != logical_id) {
        continue;
      }
      const int dst_rank =
          static_cast<int>(dst_slot / num_local_physical_experts);
      if (!Contains(source_ranks, dst_rank)) {
        PushUnique(ranks, dst_rank);
      }
    }
    return ranks;
  }

  static int64_t FirstSourceSlotOnRank(
      const int64_t* old_map,
      int64_t num_local_physical_experts,
      int64_t logical_id,
      int src_rank) {
    const int64_t begin =
        static_cast<int64_t>(src_rank) * num_local_physical_experts;
    const int64_t end = begin + num_local_physical_experts;
    for (int64_t src_slot = begin; src_slot < end; ++src_slot) {
      if (old_map[src_slot] == logical_id) {
        return src_slot;
      }
    }
    throw std::invalid_argument("source rank does not hold logical expert");
  }

  static int64_t ChooseSourceSlot(
      const int64_t* old_map,
      const int64_t* new_map,
      int64_t num_physical_experts,
      int64_t num_local_physical_experts,
      int num_gpus_per_node,
      int64_t logical_id,
      int dst_rank) {
    for (int64_t local = 0; local < num_local_physical_experts; ++local) {
      const int64_t src_slot =
          static_cast<int64_t>(dst_rank) * num_local_physical_experts + local;
      if (old_map[src_slot] == logical_id) {
        return src_slot;
      }
    }

    const std::vector<int> source_ranks = SourceRanksForLogical(
        old_map,
        num_physical_experts,
        num_local_physical_experts,
        logical_id);
    if (source_ranks.empty()) {
      throw std::invalid_argument("new map references a missing logical expert");
    }

    const int dst_node = dst_rank / num_gpus_per_node;
    std::vector<int> same_node_source_ranks;
    std::vector<int> source_nodes;
    for (const int src_rank : source_ranks) {
      const int src_node = src_rank / num_gpus_per_node;
      PushUnique(source_nodes, src_node);
      if (src_node == dst_node) {
        same_node_source_ranks.push_back(src_rank);
      }
    }

    const std::vector<int> need_comm_dst_ranks = DestinationRanksNeedingComm(
        old_map,
        new_map,
        num_physical_experts,
        num_local_physical_experts,
        logical_id,
        source_ranks);

    std::vector<int> same_node_dst_ranks;
    for (const int need_rank : need_comm_dst_ranks) {
      if (need_rank / num_gpus_per_node == dst_node) {
        same_node_dst_ranks.push_back(need_rank);
      }
    }
    if (!same_node_source_ranks.empty() &&
        Contains(same_node_dst_ranks, dst_rank)) {
      const int chosen_src_rank = ChunkValueFromElementValue(
          same_node_source_ranks, same_node_dst_ranks, dst_rank);
      return FirstSourceSlotOnRank(
          old_map, num_local_physical_experts, logical_id, chosen_src_rank);
    }

    std::vector<int> cross_node_dst_ranks;
    for (const int need_rank : need_comm_dst_ranks) {
      const int need_node = need_rank / num_gpus_per_node;
      if (!Contains(source_nodes, need_node)) {
        cross_node_dst_ranks.push_back(need_rank);
      }
    }
    if (Contains(cross_node_dst_ranks, dst_rank)) {
      const int chosen_src_rank =
          ChunkValueFromElementValue(source_ranks, cross_node_dst_ranks, dst_rank);
      return FirstSourceSlotOnRank(
          old_map, num_local_physical_experts, logical_id, chosen_src_rank);
    }

    return FirstSourceSlotOnRank(
        old_map, num_local_physical_experts, logical_id, source_ranks.front());
  }

  torch::Tensor BuildDistributionExpertMoves(
      const torch::Tensor& old_map,
      const torch::Tensor& new_map,
      const std::vector<uint64_t>& expert_buffer_ids,
      const std::vector<uint64_t>& recv_buffer_ids,
      const std::vector<size_t>& bytes_per_expert,
      int64_t num_local_physical_experts,
      size_t* send_buffer_bytes) const {
    const int64_t num_physical_experts = old_map.numel();
    const int64_t num_tensors = static_cast<int64_t>(expert_buffer_ids.size());
    const int64_t num_moves = num_physical_experts * num_tensors;
    torch::Tensor rows = at::empty(
        {num_moves, kExpertMoveCols},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));

    const auto* old_data = old_map.data_ptr<int64_t>();
    const auto* new_data = new_map.data_ptr<int64_t>();
    const int num_gpus_per_node = NumGpusPerNode();
    auto* out = rows.data_ptr<int64_t>();
    int64_t row_idx = 0;
    for (int64_t dst_slot = 0; dst_slot < num_physical_experts; ++dst_slot) {
      const int dst_rank =
          static_cast<int>(dst_slot / num_local_physical_experts);
      const int64_t dst_local = dst_slot % num_local_physical_experts;
      const int64_t logical_id = new_data[dst_slot];
      if (logical_id < 0) {
        throw std::invalid_argument("new map contains a negative logical expert");
      }

      const int64_t src_slot = ChooseSourceSlot(
          old_data,
          new_data,
          num_physical_experts,
          num_local_physical_experts,
          num_gpus_per_node,
          logical_id,
          dst_rank);
      const int src_rank =
          static_cast<int>(src_slot / num_local_physical_experts);
      const int64_t src_local = src_slot % num_local_physical_experts;

      for (int64_t tensor_kind = 0; tensor_kind < num_tensors; ++tensor_kind) {
        const size_t nbytes = bytes_per_expert[tensor_kind];
        int64_t* row = out + row_idx * kExpertMoveCols;
        row[kMoveSrcRank] = src_rank;
        row[kMoveDstRank] = dst_rank;
        row[kMoveLayerId] = 0;
        row[kMoveExpertId] = logical_id;
        row[kMoveTensorKind] = tensor_kind;
        row[kMoveSrcBufferId] =
            static_cast<int64_t>(expert_buffer_ids[tensor_kind]);
        row[kMoveDstBufferId] = static_cast<int64_t>(recv_buffer_ids[tensor_kind]);
        row[kMoveSrcOffset] = static_cast<int64_t>(
            static_cast<size_t>(src_local) * nbytes);
        row[kMoveDstOffset] = static_cast<int64_t>(
            static_cast<size_t>(dst_local) * nbytes);
        row[kMoveNbytes] = static_cast<int64_t>(nbytes);
        row[kMoveFlags] = 0;
        row[kMoveReserved0] = 0;
        if (send_buffer_bytes != nullptr && src_rank == rank_ &&
            dst_rank != rank_) {
          if (*send_buffer_bytes >
              static_cast<size_t>(std::numeric_limits<int64_t>::max()) -
                  nbytes) {
            throw std::out_of_range("send buffer staging offsets are too large");
          }
          row[kMoveReserved1] = static_cast<int64_t>(*send_buffer_bytes);
          *send_buffer_bytes += nbytes;
        } else {
          row[kMoveReserved1] = 0;
        }
        ++row_idx;
      }
    }

    return rows;
  }

  void EnsureSignalCapacity(size_t signal_stride_u64) {
    signal_stride_u64 = std::max<size_t>(signal_stride_u64, 1);
    if (signal_base_ != nullptr && signal_stride_u64_ >= signal_stride_u64) {
      if (signal_targets_.size() != signal_capacity_u64_) {
        signal_targets_.assign(signal_capacity_u64_, 0);
      }
      return;
    }
    if (signal_base_ != nullptr && !owns_signal_buffer_) {
      throw std::out_of_range(
          "registered signal buffer is too small for generated rebalance");
    }

    if (owns_signal_buffer_ && signal_base_ != nullptr) {
      CheckCuda(cudaStreamSynchronize(comm_stream_), "sync before signal realloc");
      nvshmem_free(signal_base_);
      signal_base_ = nullptr;
      signal_capacity_u64_ = 0;
      signal_stride_u64_ = 0;
    }

    const size_t num_pairs =
        static_cast<size_t>(world_size_) * static_cast<size_t>(world_size_);
    const size_t required_u64 = num_pairs * signal_stride_u64;
    void* ptr = nvshmem_malloc(required_u64 * sizeof(uint64_t));
    if (ptr == nullptr) {
      throw std::runtime_error(
          "nvshmem_malloc failed while allocating ExpertEP signal buffer");
    }
    CheckCuda(
        cudaMemset(ptr, 0, required_u64 * sizeof(uint64_t)),
        "cudaMemset(signal buffer)");
    owns_signal_buffer_ = true;
    SetSignalBuffer(ptr, required_u64 * sizeof(uint64_t));
    nvshmem_barrier_all();
  }

  void PrepareNvshmemSignalTargets(
      torch::Tensor& expert_moves_cpu,
      uint64_t tile_bytes) {
    CheckDescriptorTensor(expert_moves_cpu, kExpertMoveCols, "expert_moves");
    if (tile_bytes == 0) {
      throw std::invalid_argument("NVSHMEM tile bytes must be non-zero");
    }
    if (signal_base_ == nullptr || signal_stride_u64_ == 0 ||
        signal_targets_.size() != signal_capacity_u64_) {
      throw std::runtime_error("signal buffer is not initialized");
    }

    auto* rows = expert_moves_cpu.data_ptr<int64_t>();
    const int64_t num_moves = expert_moves_cpu.size(0);
    for (int64_t move_idx = 0; move_idx < num_moves; ++move_idx) {
      int64_t* row = rows + move_idx * kExpertMoveCols;
      row[kMoveReserved0] = 0;

      const int src_rank = static_cast<int>(row[kMoveSrcRank]);
      const int dst_rank = static_cast<int>(row[kMoveDstRank]);
      if (dst_rank != rank_ || src_rank == rank_) {
        continue;
      }
      if (src_rank < 0 || src_rank >= world_size_) {
        throw std::invalid_argument("move source rank out of range");
      }
      if (static_cast<uint64_t>(move_idx) >= signal_stride_u64_) {
        throw std::out_of_range(
            "expert_moves rows exceed per-rank-pair signal buffer stride");
      }

      const uint64_t nbytes = static_cast<uint64_t>(row[kMoveNbytes]);
      const uint64_t expected_tiles = CeilDivU64(nbytes, tile_bytes);
      if (expected_tiles == 0) {
        throw std::invalid_argument("remote move nbytes is zero");
      }

      const size_t slot =
          (static_cast<size_t>(src_rank) * static_cast<size_t>(world_size_) +
           static_cast<size_t>(dst_rank)) *
              static_cast<size_t>(signal_stride_u64_) +
          static_cast<size_t>(move_idx);
      if (slot >= signal_targets_.size()) {
        throw std::out_of_range("signal target slot out of range");
      }
      if (signal_targets_[slot] >
          std::numeric_limits<uint64_t>::max() - expected_tiles) {
        throw std::overflow_error("NVSHMEM signal target counter overflow");
      }
      signal_targets_[slot] += expected_tiles;
      if (signal_targets_[slot] >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error("NVSHMEM signal target exceeds int64 range");
      }
      row[kMoveReserved0] = static_cast<int64_t>(signal_targets_[slot]);
    }
  }

  uint64_t RegisterBuffer(
      void* ptr,
      size_t nbytes,
      ExpertBufferRole role,
      bool remote_writable) {
    if (ptr == nullptr || nbytes == 0) {
      throw std::invalid_argument("cannot register empty buffer");
    }
    const uint64_t id = next_buffer_id_++;
    if (id > max_registered_buffers_) {
      throw std::out_of_range("registered buffer count exceeds configured max");
    }
    DeviceBufferEntry device_entry{
        .base_addr = reinterpret_cast<uintptr_t>(ptr),
        .nbytes = static_cast<uint64_t>(nbytes),
        .role = static_cast<uint32_t>(role),
        .remote_writable = remote_writable ? 1u : 0u,
    };
    buffers_.emplace(id, ExpertBufferInfo{
                             .buffer_id = id,
                             .owner_rank = rank_,
                             .local_addr = reinterpret_cast<uintptr_t>(ptr),
                             .nbytes = nbytes,
                             .role = role,
                             .remote_writable = remote_writable,
    });
    host_buffer_table_[id] = device_entry;
    SyncBufferEntry(id);
    if (UseTent()) {
      tent_backend::RegisterBuffer(id, ptr, nbytes);
    }
    return id;
  }

  void SyncBufferEntry(uint64_t buffer_id) {
    CheckCuda(
        cudaMemcpy(
            device_buffer_table_ + buffer_id,
            host_buffer_table_.data() + buffer_id,
            sizeof(DeviceBufferEntry),
            cudaMemcpyHostToDevice),
        "cudaMemcpy(device_buffer_table entry)");
  }

  const ExpertBufferInfo& Lookup(uint64_t buffer_id) const {
    const auto it = buffers_.find(buffer_id);
    if (it == buffers_.end()) {
      throw std::invalid_argument("unknown buffer id");
    }
    return it->second;
  }

  static void ValidateRange(
      const ExpertBufferInfo& buffer,
      size_t offset,
      size_t nbytes) {
    if (offset > buffer.nbytes || nbytes > buffer.nbytes - offset) {
      throw std::out_of_range("buffer range out of bounds");
    }
  }

  std::vector<ResolvedRebalanceMove> ResolveRebalanceMoves(
      const std::vector<ExpertMove>& moves) const {
    std::vector<ResolvedRebalanceMove> resolved;
    resolved.reserve(moves.size());

    for (const auto& move : moves) {
      if (move.src_rank < 0 || move.src_rank >= world_size_ ||
          move.dst_rank < 0 || move.dst_rank >= world_size_) {
        throw std::invalid_argument("move rank out of range");
      }
      if (move.nbytes == 0) {
        throw std::invalid_argument("move nbytes is zero");
      }
      if (move.src_rank != rank_ && move.dst_rank != rank_) {
        continue;
      }

      const void* src_ptr = nullptr;
      void* dst_ptr = nullptr;
      if (move.src_rank == rank_) {
        const auto& src = Lookup(move.src_expert_buffer_id);
        ValidateRange(src, move.src_offset, move.nbytes);
        if (src.role == ExpertBufferRole::kRecv) {
          throw std::invalid_argument("move source must be expert buffer");
        }
        src_ptr =
            reinterpret_cast<const void*>(src.local_addr + move.src_offset);
      }
      if (move.dst_rank == rank_) {
        const auto& dst = Lookup(move.dst_buffer_id);
        ValidateRange(dst, move.dst_offset, move.nbytes);
        if (dst.role != ExpertBufferRole::kRecv) {
          throw std::invalid_argument(
              "rebalance destination must be recv buffer");
        }
        dst_ptr = reinterpret_cast<void*>(dst.local_addr + move.dst_offset);
      }

      resolved.push_back(ResolvedRebalanceMove{
          .src_rank = move.src_rank,
          .dst_rank = move.dst_rank,
          .src_buffer_id = move.src_expert_buffer_id,
          .dst_buffer_id = move.dst_buffer_id,
          .src_offset = move.src_offset,
          .dst_offset = move.dst_offset,
          .src_ptr = src_ptr,
          .dst_ptr = dst_ptr,
          .nbytes = move.nbytes,
      });
    }

    return resolved;
  }

  std::vector<ResolvedSendBufferCopy> ResolveSendBufferCopies(
      const std::vector<ExpertMove>& moves,
      size_t send_buffer_nbytes) const {
    std::vector<ResolvedSendBufferCopy> resolved;

    for (const auto& move : moves) {
      if (move.src_rank != rank_ || move.dst_rank == rank_) {
        continue;
      }
      if (move.send_buffer_offset > send_buffer_nbytes ||
          move.nbytes > send_buffer_nbytes - move.send_buffer_offset) {
        throw std::out_of_range("send buffer staging range out of bounds");
      }

      const auto& src = Lookup(move.src_expert_buffer_id);
      ValidateRange(src, move.src_offset, move.nbytes);
      if (src.role == ExpertBufferRole::kRecv) {
        throw std::invalid_argument("move source must be expert buffer");
      }

      resolved.push_back(ResolvedSendBufferCopy{
          .src_ptr =
              reinterpret_cast<const void*>(src.local_addr + move.src_offset),
          .dst_offset = move.send_buffer_offset,
          .nbytes = move.nbytes,
      });
    }

    return resolved;
  }

  std::vector<ResolvedLocalCopy> ResolveLocalMoveCopies(
      const std::vector<ExpertMove>& moves) const {
    std::vector<ResolvedLocalCopy> resolved;

    for (const auto& move : moves) {
      if (move.src_rank != rank_ || move.dst_rank != rank_) {
        continue;
      }

      const auto& src = Lookup(move.src_expert_buffer_id);
      ValidateRange(src, move.src_offset, move.nbytes);
      if (src.role == ExpertBufferRole::kRecv) {
        throw std::invalid_argument("local move source must be expert buffer");
      }

      const auto& dst = Lookup(move.dst_buffer_id);
      ValidateRange(dst, move.dst_offset, move.nbytes);
      if (dst.role != ExpertBufferRole::kRecv) {
        throw std::invalid_argument(
            "local move destination must be recv buffer");
      }

      resolved.push_back(ResolvedLocalCopy{
          .src_ptr =
              reinterpret_cast<const void*>(src.local_addr + move.src_offset),
          .dst_ptr = reinterpret_cast<void*>(dst.local_addr + move.dst_offset),
          .nbytes = move.nbytes,
      });
    }

    return resolved;
  }

  static std::vector<ResolvedLocalCopy> ResolveAcceptCopies(
      const std::vector<torch::Tensor>& expert_weights,
      const std::vector<torch::Tensor>& recv_buffers) {
    std::vector<ResolvedLocalCopy> copies;
    copies.reserve(expert_weights.size());
    for (size_t i = 0; i < expert_weights.size(); ++i) {
      copies.push_back(ResolvedLocalCopy{
          .src_ptr = recv_buffers[i].data_ptr(),
          .dst_ptr = expert_weights[i].data_ptr(),
          .nbytes = TensorBytes(expert_weights[i]),
      });
    }
    return copies;
  }

  bool UseNvshmem() const {
    return default_config_.method.empty() || default_config_.method == "auto" ||
           default_config_.method == "nvshmem" ||
           default_config_.method == "nvshmem_tmp" ||
           default_config_.method == "intranode" ||
           default_config_.method == "intranode_tmp";
  }

  bool UseNccl() const {
    return default_config_.method == "nccl";
  }

  bool UseTent() const {
    return default_config_.method == "tent" ||
           default_config_.method == "mooncake" ||
           default_config_.method == "mooncake_tent";
  }

  uint64_t NextSignalEpoch(uint64_t signal_stride_u64) {
    const uint64_t epoch = next_signal_epoch_;
    next_signal_epoch_ += std::max<uint64_t>(signal_stride_u64, 1) + 1;
    if (next_signal_epoch_ == 0) {
      next_signal_epoch_ = 1;
    }
    return epoch;
  }

  int rank_;
  int world_size_;
  Config default_config_;
  uint64_t max_registered_buffers_;
  cudaStream_t comm_stream_ = nullptr;
  uint64_t next_buffer_id_ = 1;
  uint64_t next_signal_epoch_ = 1;
  std::vector<DeviceBufferEntry> host_buffer_table_;
  DeviceBufferEntry* device_buffer_table_ = nullptr;
  uint64_t* signal_base_ = nullptr;
  size_t signal_capacity_u64_ = 0;
  uint64_t signal_stride_u64_ = 0;
  std::vector<uint64_t> signal_targets_;
  bool owns_signal_buffer_ = false;
  torch::Tensor send_buffer_;
  size_t send_buffer_capacity_bytes_ = 0;
  bool send_buffer_needs_quiet_ = false;
  std::vector<torch::Tensor> recv_buffers_;
  std::vector<uint64_t> recv_buffer_ids_;
  bool recv_buffers_use_nvshmem_ = false;
  std::unordered_map<uint64_t, ExpertBufferInfo> buffers_;
  std::unordered_map<uintptr_t, uint64_t> tensor_buffer_ids_;
};

}  // namespace

std::unique_ptr<Buffer> CreateBuffer(
    int rank,
    int world_size,
    const Config& default_config) {
  return std::make_unique<ExpertEpBuffer>(rank, world_size, default_config);
}

}  // namespace expertep
