#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include <torch/types.h>

namespace expertep {

enum class ExpertBufferRole : uint32_t {
  kActiveExpert = 0,
  kRedundantExpert = 1,
  kInactiveExpert = 2,
  kTmp = 3,
};

constexpr int64_t kExpertMoveCols = 13;
constexpr int64_t kAcceptMoveCols = 10;

enum ExpertMoveCol : int64_t {
  kMoveSrcRank = 0,
  kMoveDstRank = 1,
  kMoveLayerId = 2,
  kMoveExpertId = 3,
  kMoveTensorKind = 4,
  kMoveSrcBufferId = 5,
  kMoveDstBufferId = 6,
  kMoveSrcOffset = 7,
  kMoveDstOffset = 8,
  kMoveNbytes = 9,
  kMoveFlags = 10,
  kMoveReserved0 = 11,
  kMoveReserved1 = 12,
};

enum AcceptMoveCol : int64_t {
  kAcceptLayerId = 0,
  kAcceptExpertId = 1,
  kAcceptTensorKind = 2,
  kAcceptSrcBufferId = 3,
  kAcceptDstBufferId = 4,
  kAcceptSrcOffset = 5,
  kAcceptDstOffset = 6,
  kAcceptNbytes = 7,
  kAcceptFlags = 8,
  kAcceptReserved0 = 9,
};

struct Config {
  std::string method = "auto";
  size_t coalesce_threshold_bytes = 4096;
  size_t wave_bytes = 64ull << 20;
  size_t max_registered_buffers = 4096;
  int num_sms = 0;
};

struct ExpertBufferInfo {
  uint64_t buffer_id;
  int owner_rank;
  uintptr_t local_addr;
  size_t nbytes;
  ExpertBufferRole role;
  bool remote_writable;
};

struct ExpertMove {
  int src_rank;
  int dst_rank;
  int layer_id;
  int expert_id;
  uint32_t tensor_kind;
  uint64_t src_expert_buffer_id;
  uint64_t dst_buffer_id;
  size_t src_offset;
  size_t dst_offset;
  size_t nbytes;
  uint32_t flags;
};

struct AcceptMove {
  int layer_id;
  int expert_id;
  uint32_t tensor_kind;
  uint64_t src_buffer_id;
  uint64_t dst_expert_buffer_id;
  size_t src_offset;
  size_t dst_offset;
  size_t nbytes;
  uint32_t flags;
};

struct DeviceBufferEntry {
  uintptr_t base_addr;
  uint64_t nbytes;
  uint32_t role;
  uint32_t remote_writable;
};

class EventHandle {
 public:
  EventHandle();
  EventHandle(cudaEvent_t start_event, cudaEvent_t done_event);
  EventHandle(
      cudaEvent_t start_event,
      cudaEvent_t done_event,
      std::vector<torch::Tensor> retained_tensors);
  EventHandle(
      cudaEvent_t start_event,
      cudaEvent_t done_event,
      torch::Tensor expert_moves,
      uint64_t signal_epoch);

  void Wait() const;
  bool Done() const;
  cudaEvent_t Event() const;
  float ElapsedMs() const;
  bool HasExpertMoves() const;
  const torch::Tensor& ExpertMoves() const;
  uint64_t SignalEpoch() const;

 private:
  struct State;
  std::shared_ptr<State> state_;
};

class Buffer {
 public:
  virtual ~Buffer() = default;

  virtual bool IsAvailable() const = 0;

  virtual cudaStream_t CommStream() const = 0;

  virtual uint64_t RegisterExpertBuffer(
      void* ptr,
      size_t nbytes,
      ExpertBufferRole role,
      bool remote_writable) = 0;

  virtual uint64_t RegisterTmpBuffer(
      void* ptr,
      size_t nbytes,
      bool remote_writable) = 0;

  virtual void RegisterSignalBuffer(void* ptr, size_t nbytes) = 0;

  virtual void UnregisterBuffer(uint64_t buffer_id) = 0;

  // High-level tmp-buffer EPLB API.
  //
  // expert_weights and tmp_expert_weights are one layer's local expert tensors.
  // Each tensor must have shape [num_local_physical_experts, ...], and the two
  // vectors must have matching shapes, dtypes, and tensor count.
  //
  // old/new_physical_to_logical_map describe the full layer distribution with
  // shape [world_size * num_local_physical_experts]. rebalance writes the target
  // distribution for this rank into tmp_expert_weights.
  virtual std::optional<EventHandle> rebalance(
      const std::vector<torch::Tensor>& expert_weights,
      const std::vector<torch::Tensor>& tmp_expert_weights,
      const torch::Tensor& old_physical_to_logical_map,
      const torch::Tensor& new_physical_to_logical_map,
      const Config& config,
      std::optional<EventHandle>& previous_event,
      bool async) = 0;

  // Commit tmp-buffer results back into the real expert weights.
  virtual std::optional<EventHandle> accept(
      const std::vector<torch::Tensor>& expert_weights,
      const std::vector<torch::Tensor>& tmp_expert_weights,
      const Config& config,
      std::optional<EventHandle>& previous_event,
      bool async) = 0;

  // Low-level descriptor API kept for tests and debugging.
  virtual std::optional<EventHandle> Rebalance(
      const torch::Tensor& expert_moves,
      bool zero_copy,
      const std::optional<EventHandle>& previous_event,
      bool async) = 0;

  virtual std::optional<EventHandle> Accept(
      const torch::Tensor& accept_moves,
      const std::optional<EventHandle>& previous_event,
      bool async) = 0;

  virtual Config Tune(const torch::Tensor& representative_moves) = 0;
};

std::unique_ptr<Buffer> CreateBuffer(
    int rank,
    int world_size,
    const Config& default_config);

void SetGlobalNcclComm(void* comm);
void ClearGlobalNcclComm();
void* GetGlobalNcclComm();

}  // namespace expertep
