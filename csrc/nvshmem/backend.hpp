#pragma once

#include "backend_common.hpp"
#include "expertep.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <vector>

namespace expertep::nvshmem_backend {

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
    cudaStream_t stream);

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
    cudaStream_t stream);

}  // namespace expertep::nvshmem_backend
