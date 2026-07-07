#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

#include "expertep.hpp"

namespace expertep {

void LaunchNvshmemPostKernel(
    const int64_t* expert_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* buffer_table,
    uint64_t max_buffers,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    bool zero_copy,
    int rank,
    int world_size,
    int num_sms,
    cudaStream_t stream);

void LaunchNvshmemWaitKernel(
    const int64_t* expert_moves,
    int64_t num_moves,
    int64_t stride,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    cudaStream_t stream);

void LaunchLocalAcceptKernel(
    const int64_t* accept_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* buffer_table,
    uint64_t max_buffers,
    int num_sms,
    cudaStream_t stream);

void LaunchIntranodeTmpPostKernel(
    const int64_t* expert_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* buffer_table,
    uint64_t max_buffers,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    cudaStream_t stream);

void LaunchIntranodeTmpWaitKernel(
    const int64_t* expert_moves,
    int64_t num_moves,
    int64_t stride,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int num_sms,
    cudaStream_t stream);

}  // namespace expertep
