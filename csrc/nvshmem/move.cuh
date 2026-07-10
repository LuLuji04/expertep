#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

#include "expertep.hpp"

namespace expertep {

void LaunchTmpPostKernel(
    const int64_t* expert_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* buffer_table,
    uint64_t max_buffers,
    void* send_buffer_base,
    uint64_t send_buffer_nbytes,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    uint64_t remote_tile_count,
    uint64_t tile_bytes,
    int worker_ctas,
    int debug_move_limit,
    cudaStream_t stream);

void LaunchTmpWaitKernel(
    const int64_t* expert_moves,
    int64_t num_moves,
    int64_t stride,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    int debug_move_limit,
    cudaStream_t stream);

void LaunchTmpSignalKernel(
    const int64_t* expert_moves,
    int64_t num_moves,
    int64_t stride,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    int debug_move_limit,
    cudaStream_t stream);

}  // namespace expertep
