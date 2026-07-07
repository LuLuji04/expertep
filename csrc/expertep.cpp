#include "expertep.hpp"

#include "backend_common.hpp"
#include "nccl/backend.hpp"
#include "nvshmem/kernels.cuh"
#include "tent/backend.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <nvshmem.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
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

void CheckCuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(context) + ": " + cudaGetErrorString(status));
  }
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
    });
  }
  return moves;
}

std::vector<AcceptMove> ParseAcceptMoves(const torch::Tensor& tensor) {
  CheckDescriptorTensor(tensor, kAcceptMoveCols, "accept_moves");
  const auto cpu_tensor = tensor.device().is_cpu() ? tensor : tensor.cpu();
  const auto* data = cpu_tensor.data_ptr<int64_t>();
  std::vector<AcceptMove> moves;
  moves.reserve(cpu_tensor.size(0));

  for (int64_t i = 0; i < cpu_tensor.size(0); ++i) {
    const int64_t* row = data + i * kAcceptMoveCols;
    moves.push_back(AcceptMove{
        .layer_id = static_cast<int>(Read(row, kAcceptLayerId)),
        .expert_id = static_cast<int>(Read(row, kAcceptExpertId)),
        .tensor_kind = static_cast<uint32_t>(Read(row, kAcceptTensorKind)),
        .src_buffer_id = static_cast<uint64_t>(Read(row, kAcceptSrcBufferId)),
        .dst_expert_buffer_id =
            static_cast<uint64_t>(Read(row, kAcceptDstBufferId)),
        .src_offset = static_cast<size_t>(Read(row, kAcceptSrcOffset)),
        .dst_offset = static_cast<size_t>(Read(row, kAcceptDstOffset)),
        .nbytes = static_cast<size_t>(Read(row, kAcceptNbytes)),
        .flags = static_cast<uint32_t>(Read(row, kAcceptFlags)),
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
    uint64_t signal_epoch)
    : EventHandle(start_event, done_event) {
  state_->expert_moves = std::move(expert_moves);
  state_->signal_epoch = signal_epoch;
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
      cudaStreamSynchronize(comm_stream_);
    }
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
    if (role == ExpertBufferRole::kTmp) {
      throw std::invalid_argument("expert buffer cannot use tmp role");
    }
    return RegisterBuffer(ptr, nbytes, role, remote_writable);
  }

  uint64_t RegisterTmpBuffer(
      void* ptr,
      size_t nbytes,
      bool remote_writable) override {
    return RegisterBuffer(ptr, nbytes, ExpertBufferRole::kTmp, remote_writable);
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
      const std::vector<torch::Tensor>& tmp_expert_weights,
      const torch::Tensor& old_physical_to_logical_map,
      const torch::Tensor& new_physical_to_logical_map,
      const Config& config,
      std::optional<EventHandle>& previous_event,
      bool async) override {
    ScopedConfig scoped_config(default_config_, config);
    const int64_t num_local_physical_experts =
        ValidateExpertTensorLists(expert_weights, tmp_expert_weights);
    const torch::Tensor old_map =
        MapToCpuInt64(old_physical_to_logical_map, "old_physical_to_logical_map");
    const torch::Tensor new_map =
        MapToCpuInt64(new_physical_to_logical_map, "new_physical_to_logical_map");
    ValidateDistributionMaps(old_map, new_map, num_local_physical_experts);

    std::vector<uint64_t> expert_buffer_ids;
    std::vector<uint64_t> tmp_buffer_ids;
    std::vector<size_t> bytes_per_expert;
    expert_buffer_ids.reserve(expert_weights.size());
    tmp_buffer_ids.reserve(tmp_expert_weights.size());
    bytes_per_expert.reserve(expert_weights.size());
    for (size_t i = 0; i < expert_weights.size(); ++i) {
      expert_buffer_ids.push_back(RegisterTensorBuffer(
          expert_weights[i], ExpertBufferRole::kActiveExpert, false));
      tmp_buffer_ids.push_back(
          RegisterTensorBuffer(tmp_expert_weights[i], ExpertBufferRole::kTmp, true));
      bytes_per_expert.push_back(
          TensorBytes(expert_weights[i]) /
          static_cast<size_t>(num_local_physical_experts));
    }

    const torch::Tensor expert_moves_cpu = BuildDistributionExpertMoves(
        old_map,
        new_map,
        expert_buffer_ids,
        tmp_buffer_ids,
        bytes_per_expert,
        num_local_physical_experts);
    const auto expert_moves_host = ParseExpertMoves(expert_moves_cpu);

    if (previous_event.has_value() && previous_event->Event() != nullptr) {
      CheckCuda(
          cudaStreamWaitEvent(comm_stream_, previous_event->Event(), 0),
          "cudaStreamWaitEvent(rebalance previous)");
    }

    if (UseNccl()) {
      EventHandle event = nccl_backend::Rebalance(
          rank_, ResolveRebalanceMoves(expert_moves_host), comm_stream_);
      if (async) {
        return event;
      }
      event.Wait();
      return std::nullopt;
    }
    if (UseTent()) {
      EventHandle event = tent_backend::Rebalance(
          rank_, world_size_, ResolveRebalanceMoves(expert_moves_host), comm_stream_);
      if (async) {
        return event;
      }
      event.Wait();
      return std::nullopt;
    }

    const torch::Tensor expert_moves = expert_moves_cpu.to(
        torch::TensorOptions()
            .dtype(torch::kInt64)
            .device(torch::kCUDA, at::cuda::current_device()),
        /*non_blocking=*/true,
        /*copy=*/true);
    EnsureSignalCapacity(static_cast<size_t>(expert_moves.size(0)));
    EventHandle post_event =
        EnqueueIntranodeTmpRebalance(expert_moves, comm_stream_);
    if (async) {
      return post_event;
    }
    cudaStream_t wait_stream = at::cuda::getCurrentCUDAStream().stream();
    CheckCuda(
        cudaStreamWaitEvent(wait_stream, post_event.Event(), 0),
        "cudaStreamWaitEvent(rebalance post)");
    EventHandle ready_event = EnqueueIntranodeTmpWait(
        expert_moves, post_event.SignalEpoch(), wait_stream);
    ready_event.Wait();
    return std::nullopt;
  }

  std::optional<EventHandle> accept(
      const std::vector<torch::Tensor>& expert_weights,
      const std::vector<torch::Tensor>& tmp_expert_weights,
      const Config& config,
      std::optional<EventHandle>& previous_event,
      bool async) override {
    ValidateExpertTensorLists(expert_weights, tmp_expert_weights);
    ScopedConfig scoped_config(default_config_, config);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (previous_event.has_value() && previous_event->Event() != nullptr) {
      CheckCuda(
          cudaStreamWaitEvent(stream, previous_event->Event(), 0),
          "cudaStreamWaitEvent(accept previous)");
    }

    if (UseNccl()) {
      EventHandle event =
          nccl_backend::Accept(ResolveAcceptCopies(expert_weights, tmp_expert_weights), stream);
      if (async) {
        return event;
      }
      event.Wait();
      return std::nullopt;
    }
    if (UseTent()) {
      EventHandle event =
          tent_backend::Accept(ResolveAcceptCopies(expert_weights, tmp_expert_weights), stream);
      if (async) {
        return event;
      }
      event.Wait();
      return std::nullopt;
    }

    cudaEvent_t start_event = nullptr;
    cudaEvent_t done_event = nullptr;
    CheckCuda(cudaEventCreateWithFlags(&start_event, cudaEventDefault),
              "cudaEventCreateWithFlags(accept start)");
    CheckCuda(cudaEventCreateWithFlags(&done_event, cudaEventDefault),
              "cudaEventCreateWithFlags(accept done)");
    CheckCuda(cudaEventRecord(start_event, stream), "cudaEventRecord(accept start)");

    if (previous_event.has_value() && previous_event->HasExpertMoves()) {
      if (signal_base_ == nullptr || signal_stride_u64_ == 0) {
        throw std::runtime_error("signal buffer is not initialized");
      }
      const torch::Tensor& expert_moves = previous_event->ExpertMoves();
      if (!expert_moves.is_cuda()) {
        throw std::invalid_argument("rebalance expert_moves must be CUDA");
      }
      LaunchIntranodeTmpWaitKernel(
          expert_moves.data_ptr<int64_t>(),
          expert_moves.size(0),
          expert_moves.stride(0),
          signal_base_,
          signal_stride_u64_,
          previous_event->SignalEpoch(),
          rank_,
          world_size_,
          default_config_.num_sms,
          stream);
      CheckCuda(cudaGetLastError(), "LaunchIntranodeTmpWaitKernel");
    }

    for (size_t i = 0; i < expert_weights.size(); ++i) {
      CheckCuda(
          cudaMemcpyAsync(
              expert_weights[i].data_ptr(),
              tmp_expert_weights[i].data_ptr(),
              TensorBytes(expert_weights[i]),
              cudaMemcpyDeviceToDevice,
              stream),
          "cudaMemcpyAsync(distribution accept)");
    }

    CheckCuda(cudaEventRecord(done_event, stream), "cudaEventRecord(accept done)");
    EventHandle event(start_event, done_event);
    if (async) {
      return event;
    }
    event.Wait();
    return std::nullopt;
  }

  std::optional<EventHandle> Rebalance(
      const torch::Tensor& expert_moves,
      bool zero_copy,
      const std::optional<EventHandle>& previous_event,
      bool async) override {
    CheckDescriptorTensor(expert_moves, kExpertMoveCols, "expert_moves");
    if (!expert_moves.is_cuda()) {
      auto moves = ParseExpertMoves(expert_moves);
      if (zero_copy) {
        ValidateMovesDirect(moves);
      } else {
        ValidateMovesToTmp(moves);
      }
      throw std::invalid_argument(
          "expert_moves must be a CUDA tensor for ExpertEP rebalance");
    }

    if (previous_event.has_value() && previous_event->Event() != nullptr) {
      cudaStreamWaitEvent(comm_stream_, previous_event->Event(), 0);
    }
    EventHandle event =
        EnqueueDeviceRebalance(expert_moves, zero_copy, comm_stream_);
    if (async) {
      return event;
    }
    event.Wait();
    return std::nullopt;
  }

  std::optional<EventHandle> Accept(
      const torch::Tensor& accept_moves,
      const std::optional<EventHandle>& previous_event,
      bool async) override {
    CheckDescriptorTensor(accept_moves, kAcceptMoveCols, "accept_moves");
    cudaStream_t launch_stream = at::cuda::getCurrentCUDAStream().stream();
    if (previous_event.has_value() && previous_event->Event() != nullptr) {
      cudaStreamWaitEvent(launch_stream, previous_event->Event(), 0);
    }

    EventHandle event =
        EnqueueAccept(accept_moves, previous_event, launch_stream);
    if (async) {
      return event;
    }
    event.Wait();
    return std::nullopt;
  }

  Config Tune(const torch::Tensor& representative_moves) override {
    CheckDescriptorTensor(
        representative_moves, kExpertMoveCols, "representative_moves");
    return default_config_;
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

  static int64_t ValidateExpertTensorLists(
      const std::vector<torch::Tensor>& expert_weights,
      const std::vector<torch::Tensor>& tmp_expert_weights) {
    if (expert_weights.empty()) {
      throw std::invalid_argument("expert_weights must be non-empty");
    }
    if (expert_weights.size() != tmp_expert_weights.size()) {
      throw std::invalid_argument(
          "expert_weights and tmp_expert_weights must have the same length");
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
      CheckCudaContiguousTensor(tmp_expert_weights[i], "tmp_expert_weights");
      if (expert_weights[i].device() != device ||
          tmp_expert_weights[i].device() != device) {
        throw std::invalid_argument("all expert tensors must be on one device");
      }
      if (expert_weights[i].scalar_type() != tmp_expert_weights[i].scalar_type()) {
        throw std::invalid_argument("expert/tmp tensor dtypes must match");
      }
      if (expert_weights[i].sizes() != tmp_expert_weights[i].sizes()) {
        throw std::invalid_argument("expert/tmp tensor shapes must match");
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

  static int64_t ChooseSourceSlot(
      const int64_t* old_map,
      int64_t num_physical_experts,
      int64_t num_local_physical_experts,
      int64_t logical_id,
      int dst_rank) {
    int64_t best_slot = -1;
    int best_cost = std::numeric_limits<int>::max();
    for (int64_t src_slot = 0; src_slot < num_physical_experts; ++src_slot) {
      if (old_map[src_slot] != logical_id) {
        continue;
      }
      const int src_rank =
          static_cast<int>(src_slot / num_local_physical_experts);
      const int cost = src_rank == dst_rank ? 0 : 1;
      if (cost < best_cost) {
        best_cost = cost;
        best_slot = src_slot;
        if (best_cost == 0) {
          break;
        }
      }
    }
    if (best_slot < 0) {
      throw std::invalid_argument("new map references a missing logical expert");
    }
    return best_slot;
  }

  torch::Tensor BuildDistributionExpertMoves(
      const torch::Tensor& old_map,
      const torch::Tensor& new_map,
      const std::vector<uint64_t>& expert_buffer_ids,
      const std::vector<uint64_t>& tmp_buffer_ids,
      const std::vector<size_t>& bytes_per_expert,
      int64_t num_local_physical_experts) const {
    const int64_t num_physical_experts = old_map.numel();
    const int64_t num_tensors = static_cast<int64_t>(expert_buffer_ids.size());
    const int64_t num_moves = num_physical_experts * num_tensors;
    torch::Tensor rows = at::empty(
        {num_moves, kExpertMoveCols},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));

    const auto* old_data = old_map.data_ptr<int64_t>();
    const auto* new_data = new_map.data_ptr<int64_t>();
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
          num_physical_experts,
          num_local_physical_experts,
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
        row[kMoveDstBufferId] = static_cast<int64_t>(tmp_buffer_ids[tensor_kind]);
        row[kMoveSrcOffset] = static_cast<int64_t>(
            static_cast<size_t>(src_local) * nbytes);
        row[kMoveDstOffset] = static_cast<int64_t>(
            static_cast<size_t>(dst_local) * nbytes);
        row[kMoveNbytes] = static_cast<int64_t>(nbytes);
        row[kMoveFlags] = 0;
        row[kMoveReserved0] = 0;
        row[kMoveReserved1] = 0;
        ++row_idx;
      }
    }

    return rows;
  }

  void EnsureSignalCapacity(size_t signal_stride_u64) {
    signal_stride_u64 = std::max<size_t>(signal_stride_u64, 1);
    if (signal_base_ != nullptr && signal_stride_u64_ >= signal_stride_u64) {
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
    owns_signal_buffer_ = true;
    SetSignalBuffer(ptr, required_u64 * sizeof(uint64_t));
  }

  EventHandle EnqueueDeviceRebalanceWait(
      const torch::Tensor& expert_moves,
      uint64_t signal_epoch,
      cudaStream_t stream) {
    cudaEvent_t start_event = nullptr;
    cudaEvent_t done_event = nullptr;
    CheckCuda(cudaEventCreateWithFlags(&start_event, cudaEventDefault),
              "cudaEventCreateWithFlags(rebalance wait start)");
    CheckCuda(cudaEventCreateWithFlags(&done_event, cudaEventDefault),
              "cudaEventCreateWithFlags(rebalance wait done)");
    CheckCuda(
        cudaEventRecord(start_event, stream),
        "cudaEventRecord(rebalance wait start)");
    LaunchNvshmemWaitKernel(
        expert_moves.data_ptr<int64_t>(),
        expert_moves.size(0),
        expert_moves.stride(0),
        signal_base_,
        signal_stride_u64_,
        signal_epoch,
        rank_,
        world_size_,
        default_config_.num_sms,
        stream);
    CheckCuda(cudaGetLastError(), "LaunchNvshmemWaitKernel");
    CheckCuda(
        cudaEventRecord(done_event, stream),
        "cudaEventRecord(rebalance wait done)");
    return EventHandle(start_event, done_event, {expert_moves});
  }

  EventHandle EnqueueIntranodeTmpRebalance(
      const torch::Tensor& expert_moves,
      cudaStream_t stream) {
    if (!UseIntranodeTmp()) {
      throw std::invalid_argument(
          "distribution-level rebalance currently supports only "
          "method=auto, method=nvshmem, method=nvshmem_tmp, "
          "method=intranode, or method=intranode_tmp");
    }
    if (signal_base_ == nullptr || signal_stride_u64_ == 0) {
      throw std::runtime_error("signal buffer is not initialized");
    }
    if (static_cast<uint64_t>(expert_moves.size(0)) > signal_stride_u64_) {
      throw std::out_of_range(
          "expert_moves rows exceed per-rank-pair signal buffer stride");
    }

    cudaEvent_t start_event = nullptr;
    cudaEvent_t done_event = nullptr;
    CheckCuda(cudaEventCreateWithFlags(&start_event, cudaEventDefault),
              "cudaEventCreateWithFlags(intranode rebalance start)");
    CheckCuda(cudaEventCreateWithFlags(&done_event, cudaEventDefault),
              "cudaEventCreateWithFlags(intranode rebalance done)");
    CheckCuda(
        cudaEventRecord(start_event, stream),
        "cudaEventRecord(intranode rebalance start)");

    const uint64_t signal_epoch = NextSignalEpoch(expert_moves.size(0));
    LaunchIntranodeTmpPostKernel(
        expert_moves.data_ptr<int64_t>(),
        expert_moves.size(0),
        expert_moves.stride(0),
        device_buffer_table_,
        max_registered_buffers_,
        signal_base_,
        signal_stride_u64_,
        signal_epoch,
        rank_,
        world_size_,
        default_config_.num_sms,
        stream);
    CheckCuda(cudaGetLastError(), "LaunchIntranodeTmpPostKernel");

    CheckCuda(
        cudaEventRecord(done_event, stream),
        "cudaEventRecord(intranode rebalance done)");
    return EventHandle(start_event, done_event, expert_moves, signal_epoch);
  }

  EventHandle EnqueueIntranodeTmpWait(
      const torch::Tensor& expert_moves,
      uint64_t signal_epoch,
      cudaStream_t stream) {
    cudaEvent_t start_event = nullptr;
    cudaEvent_t done_event = nullptr;
    CheckCuda(cudaEventCreateWithFlags(&start_event, cudaEventDefault),
              "cudaEventCreateWithFlags(intranode wait start)");
    CheckCuda(cudaEventCreateWithFlags(&done_event, cudaEventDefault),
              "cudaEventCreateWithFlags(intranode wait done)");
    CheckCuda(
        cudaEventRecord(start_event, stream),
        "cudaEventRecord(intranode wait start)");
    LaunchIntranodeTmpWaitKernel(
        expert_moves.data_ptr<int64_t>(),
        expert_moves.size(0),
        expert_moves.stride(0),
        signal_base_,
        signal_stride_u64_,
        signal_epoch,
        rank_,
        world_size_,
        default_config_.num_sms,
        stream);
    CheckCuda(cudaGetLastError(), "LaunchIntranodeTmpWaitKernel");
    CheckCuda(
        cudaEventRecord(done_event, stream),
        "cudaEventRecord(intranode wait done)");
    return EventHandle(start_event, done_event, {expert_moves});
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
        if (src.role == ExpertBufferRole::kTmp) {
          throw std::invalid_argument("move source must be expert buffer");
        }
        src_ptr =
            reinterpret_cast<const void*>(src.local_addr + move.src_offset);
      }
      if (move.dst_rank == rank_) {
        const auto& dst = Lookup(move.dst_buffer_id);
        ValidateRange(dst, move.dst_offset, move.nbytes);
        if (dst.role != ExpertBufferRole::kTmp) {
          throw std::invalid_argument("tmp rebalance destination must be tmp");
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

  static std::vector<ResolvedLocalCopy> ResolveAcceptCopies(
      const std::vector<torch::Tensor>& expert_weights,
      const std::vector<torch::Tensor>& tmp_expert_weights) {
    std::vector<ResolvedLocalCopy> copies;
    copies.reserve(expert_weights.size());
    for (size_t i = 0; i < expert_weights.size(); ++i) {
      copies.push_back(ResolvedLocalCopy{
          .src_ptr = tmp_expert_weights[i].data_ptr(),
          .dst_ptr = expert_weights[i].data_ptr(),
          .nbytes = TensorBytes(expert_weights[i]),
      });
    }
    return copies;
  }

  void ValidateCommonMove(const ExpertMove& move) const {
    if (move.src_rank < 0 || move.src_rank >= world_size_ ||
        move.dst_rank < 0 || move.dst_rank >= world_size_) {
      throw std::invalid_argument("move rank out of range");
    }
    if (move.nbytes == 0) {
      throw std::invalid_argument("move nbytes is zero");
    }
    if (move.src_rank != rank_ && move.dst_rank != rank_) {
      throw std::invalid_argument("local move must involve local rank");
    }
    if (move.src_rank == rank_) {
      const auto& src = Lookup(move.src_expert_buffer_id);
      ValidateRange(src, move.src_offset, move.nbytes);
      if (src.role == ExpertBufferRole::kTmp) {
        throw std::invalid_argument("move source must be expert buffer");
      }
    }
    if (move.dst_rank == rank_) {
      const auto& dst = Lookup(move.dst_buffer_id);
      ValidateRange(dst, move.dst_offset, move.nbytes);
      if (!dst.remote_writable) {
        throw std::invalid_argument("move destination must be remote writable");
      }
    }
  }

  void ValidateMovesToTmp(const std::vector<ExpertMove>& moves) const {
    for (const auto& move : moves) {
      ValidateCommonMove(move);
      if (move.dst_rank == rank_) {
        const auto& dst = Lookup(move.dst_buffer_id);
        if (dst.role != ExpertBufferRole::kTmp) {
          throw std::invalid_argument("tmp rebalance destination must be tmp");
        }
      }
    }
  }

  void ValidateMovesDirect(const std::vector<ExpertMove>& moves) const {
    for (const auto& move : moves) {
      ValidateCommonMove(move);
      if (move.dst_rank == rank_) {
        const auto& dst = Lookup(move.dst_buffer_id);
        if (dst.role != ExpertBufferRole::kRedundantExpert &&
            dst.role != ExpertBufferRole::kInactiveExpert) {
          throw std::invalid_argument(
              "direct rebalance destination must be redundant/inactive expert");
        }
      }
    }
  }

  EventHandle EnqueueDeviceRebalance(
      const torch::Tensor& expert_moves,
      bool zero_copy,
      cudaStream_t stream) {
    if (!UseNvshmemDevice()) {
      throw std::invalid_argument(
          "only method=auto and method=nvshmem_device are implemented");
    }
    if (signal_base_ == nullptr || signal_stride_u64_ == 0) {
      throw std::runtime_error("RegisterSignalBuffer must be called first");
    }
    if (static_cast<uint64_t>(expert_moves.size(0)) > signal_stride_u64_) {
      throw std::out_of_range(
          "expert_moves rows exceed per-rank-pair signal buffer stride");
    }
    cudaEvent_t start_event = nullptr;
    cudaEvent_t done_event = nullptr;
    cudaEventCreateWithFlags(&start_event, cudaEventDefault);
    cudaEventCreateWithFlags(&done_event, cudaEventDefault);
    cudaEventRecord(start_event, stream);

    const uint64_t signal_epoch = NextSignalEpoch(expert_moves.size(0));
    LaunchNvshmemPostKernel(
        expert_moves.data_ptr<int64_t>(),
        expert_moves.size(0),
        expert_moves.stride(0),
        device_buffer_table_,
        max_registered_buffers_,
        signal_base_,
        signal_stride_u64_,
        signal_epoch,
        zero_copy,
        rank_,
        world_size_,
        default_config_.num_sms,
        stream);
    CheckCuda(cudaGetLastError(), "LaunchNvshmemPostKernel");

    cudaEventRecord(done_event, stream);
    return EventHandle(start_event, done_event, expert_moves, signal_epoch);
  }

  EventHandle EnqueueAccept(
      const torch::Tensor& accept_moves,
      const std::optional<EventHandle>& previous_event,
      cudaStream_t stream) {
    cudaEvent_t start_event = nullptr;
    cudaEvent_t done_event = nullptr;
    cudaEventCreateWithFlags(&start_event, cudaEventDefault);
    cudaEventCreateWithFlags(&done_event, cudaEventDefault);
    cudaEventRecord(start_event, stream);

    if (previous_event.has_value() && previous_event->HasExpertMoves()) {
      if (signal_base_ == nullptr || signal_stride_u64_ == 0) {
        throw std::runtime_error("RegisterSignalBuffer must be called first");
      }
      const torch::Tensor& expert_moves = previous_event->ExpertMoves();
      if (!expert_moves.is_cuda()) {
        throw std::invalid_argument("rebalance expert_moves must be CUDA");
      }
      LaunchNvshmemWaitKernel(
          expert_moves.data_ptr<int64_t>(),
          expert_moves.size(0),
          expert_moves.stride(0),
          signal_base_,
          signal_stride_u64_,
          previous_event->SignalEpoch(),
          rank_,
          world_size_,
          default_config_.num_sms,
          stream);
      CheckCuda(cudaGetLastError(), "LaunchNvshmemWaitKernel");
    }

    if (accept_moves.size(0) > 0) {
      if (accept_moves.is_cuda()) {
        LaunchLocalAcceptKernel(
            accept_moves.data_ptr<int64_t>(),
            accept_moves.size(0),
            accept_moves.stride(0),
            device_buffer_table_,
            max_registered_buffers_,
            default_config_.num_sms,
            stream);
        CheckCuda(cudaGetLastError(), "LaunchLocalAcceptKernel");
      } else {
        auto accepts = ParseAcceptMoves(accept_moves);
        EnqueueHostAcceptCopies(accepts, stream);
      }
    }

    cudaEventRecord(done_event, stream);
    return EventHandle(start_event, done_event);
  }

  void EnqueueHostAcceptCopies(
      const std::vector<AcceptMove>& accepts,
      cudaStream_t stream) {
    for (const auto& accept : accepts) {
      const auto& src = Lookup(accept.src_buffer_id);
      const auto& dst = Lookup(accept.dst_expert_buffer_id);
      ValidateRange(src, accept.src_offset, accept.nbytes);
      ValidateRange(dst, accept.dst_offset, accept.nbytes);
      if (src.role != ExpertBufferRole::kTmp &&
          src.role != ExpertBufferRole::kRedundantExpert &&
          src.role != ExpertBufferRole::kInactiveExpert) {
        throw std::invalid_argument(
            "accept source must be tmp/redundant/inactive buffer");
      }
      if (dst.role == ExpertBufferRole::kTmp) {
        throw std::invalid_argument("accept destination must be expert buffer");
      }
      const void* src_ptr =
          reinterpret_cast<const void*>(src.local_addr + accept.src_offset);
      void* dst_ptr =
          reinterpret_cast<void*>(dst.local_addr + accept.dst_offset);
      CheckCuda(
          cudaMemcpyAsync(
              dst_ptr,
              src_ptr,
              accept.nbytes,
              cudaMemcpyDeviceToDevice,
              stream),
          "cudaMemcpyAsync(accept)");
    }
  }

  bool UseNvshmemDevice() const {
    return default_config_.method.empty() || default_config_.method == "auto" ||
           default_config_.method == "nvshmem_device";
  }

  bool UseIntranodeTmp() const {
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

  uint64_t NextSignalEpoch(int64_t num_moves) {
    const uint64_t epoch = next_signal_epoch_;
    next_signal_epoch_ +=
        static_cast<uint64_t>(std::max<int64_t>(num_moves, 1)) + 1;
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
  bool owns_signal_buffer_ = false;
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
