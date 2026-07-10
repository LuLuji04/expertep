#pragma once

#include "backend_common.hpp"
#include "expertep.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <vector>

namespace expertep::nvshmem_backend {

uint64_t ResolveTileBytes();

uint64_t CountRemoteTilesForSource(
    const std::vector<ExpertMove>& moves,
    int source_rank,
    uint64_t tile_bytes);

uint64_t SignalStrideForMoves(
    const std::vector<ExpertMove>& moves,
    int world_size,
    uint64_t tile_bytes);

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
