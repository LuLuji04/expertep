#include "kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

namespace expertep {
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr uint32_t kRoleTmp = static_cast<uint32_t>(ExpertBufferRole::kTmp);
constexpr uint32_t kRoleRedundant =
    static_cast<uint32_t>(ExpertBufferRole::kRedundantExpert);
constexpr uint32_t kRoleInactive =
    static_cast<uint32_t>(ExpertBufferRole::kInactiveExpert);

__device__ __forceinline__ int64_t ReadCol(
    const int64_t* rows,
    int64_t stride,
    int64_t row,
    int64_t col) {
  return rows[row * stride + col];
}

__device__ __forceinline__ bool IsValidRange(
    const DeviceBufferEntry& entry,
    uint64_t offset,
    uint64_t nbytes) {
  return entry.base_addr != 0 && offset <= entry.nbytes &&
         nbytes <= entry.nbytes - offset;
}

__device__ __forceinline__ uint64_t SignalIndex(
    int src_rank,
    int dst_rank,
    int64_t move_index,
    int world_size,
    uint64_t signal_stride_u64) {
  return (static_cast<uint64_t>(src_rank) * static_cast<uint64_t>(world_size) +
          static_cast<uint64_t>(dst_rank)) *
             signal_stride_u64 +
         static_cast<uint64_t>(move_index);
}

__device__ void CopyLocalBlock(
    char* dst,
    const char* src,
    uint64_t nbytes) {
  for (uint64_t offset = threadIdx.x; offset < nbytes; offset += blockDim.x) {
    dst[offset] = src[offset];
  }
}

__device__ __forceinline__ uint64_t MoveSignalValue(
    const int64_t* rows,
    int64_t stride,
    int64_t row,
    uint64_t signal_epoch) {
  const uint64_t descriptor_value =
      static_cast<uint64_t>(ReadCol(rows, stride, row, kMoveReserved0));
  if (descriptor_value != 0) {
    return descriptor_value;
  }
  return signal_epoch + static_cast<uint64_t>(row) + 1;
}

__global__ void NvshmemPutSignalKernel(
    const int64_t* __restrict__ expert_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* __restrict__ buffer_table,
    uint64_t max_buffers,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    bool zero_copy,
    int rank,
    int world_size) {
  const int64_t move_idx = static_cast<int64_t>(blockIdx.x);
  if (move_idx >= num_moves) {
    return;
  }

  const int src_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveSrcRank));
  const int dst_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveDstRank));
  const uint64_t src_buffer_id =
      static_cast<uint64_t>(ReadCol(expert_moves, stride, move_idx, kMoveSrcBufferId));
  const uint64_t dst_buffer_id =
      static_cast<uint64_t>(ReadCol(expert_moves, stride, move_idx, kMoveDstBufferId));
  const uint64_t src_offset =
      static_cast<uint64_t>(ReadCol(expert_moves, stride, move_idx, kMoveSrcOffset));
  const uint64_t dst_offset =
      static_cast<uint64_t>(ReadCol(expert_moves, stride, move_idx, kMoveDstOffset));
  const uint64_t nbytes =
      static_cast<uint64_t>(ReadCol(expert_moves, stride, move_idx, kMoveNbytes));

  if (src_rank < 0 || src_rank >= world_size || dst_rank < 0 ||
      dst_rank >= world_size || nbytes == 0 || src_buffer_id == 0 ||
      dst_buffer_id == 0 || src_buffer_id > max_buffers ||
      dst_buffer_id > max_buffers) {
    return;
  }

  const DeviceBufferEntry src = buffer_table[src_buffer_id];
  const DeviceBufferEntry dst = buffer_table[dst_buffer_id];
  if (!IsValidRange(src, src_offset, nbytes) ||
      !IsValidRange(dst, dst_offset, nbytes)) {
    return;
  }
  if (src.role == kRoleTmp) {
    return;
  }
  if (zero_copy) {
    if (dst.role != kRoleRedundant && dst.role != kRoleInactive) {
      return;
    }
  } else if (dst.role != kRoleTmp) {
    return;
  }

  const char* src_ptr = reinterpret_cast<const char*>(src.base_addr + src_offset);
  char* dst_ptr = reinterpret_cast<char*>(dst.base_addr + dst_offset);
  uint64_t* signal_ptr =
      signal_base == nullptr
          ? nullptr
          : signal_base +
                SignalIndex(
                    src_rank,
                    dst_rank,
                    move_idx,
                    world_size,
                    signal_stride_u64);
  const uint64_t signal_value =
      MoveSignalValue(expert_moves, stride, move_idx, signal_epoch);

  if (src_rank == rank) {
    if (signal_ptr == nullptr || dst.remote_writable == 0) {
      return;
    }
    if (dst_rank == rank) {
      CopyLocalBlock(dst_ptr, src_ptr, nbytes);
      __syncthreads();
      if (threadIdx.x == 0) {
        signal_ptr[0] = signal_value;
      }
    } else {
      nvshmemx_putmem_signal_nbi_block(
          dst_ptr,
          src_ptr,
          nbytes,
          signal_ptr,
          signal_value,
          NVSHMEM_SIGNAL_SET,
          dst_rank);
    }
    return;
  }
}

__global__ void NvshmemWaitSignalKernel(
    const int64_t* __restrict__ expert_moves,
    int64_t num_moves,
    int64_t stride,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size) {
  const int64_t move_idx = static_cast<int64_t>(blockIdx.x);
  if (move_idx >= num_moves) {
    return;
  }

  const int src_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveSrcRank));
  const int dst_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveDstRank));
  if (src_rank < 0 || src_rank >= world_size || dst_rank < 0 ||
      dst_rank >= world_size || signal_base == nullptr) {
    return;
  }
  if (dst_rank == rank) {
    uint64_t* signal_ptr =
        signal_base +
        SignalIndex(src_rank, dst_rank, move_idx, world_size, signal_stride_u64);
    const uint64_t signal_value =
        MoveSignalValue(expert_moves, stride, move_idx, signal_epoch);
    if (threadIdx.x == 0) {
      nvshmem_signal_wait_until(signal_ptr, NVSHMEM_CMP_EQ, signal_value);
    }
  }
}

__global__ void LocalAcceptKernel(
    const int64_t* __restrict__ accept_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* __restrict__ buffer_table,
    uint64_t max_buffers) {
  const int64_t move_idx = static_cast<int64_t>(blockIdx.x);
  if (move_idx >= num_moves) {
    return;
  }

  const uint64_t src_buffer_id = static_cast<uint64_t>(
      ReadCol(accept_moves, stride, move_idx, kAcceptSrcBufferId));
  const uint64_t dst_buffer_id = static_cast<uint64_t>(
      ReadCol(accept_moves, stride, move_idx, kAcceptDstBufferId));
  const uint64_t src_offset = static_cast<uint64_t>(
      ReadCol(accept_moves, stride, move_idx, kAcceptSrcOffset));
  const uint64_t dst_offset = static_cast<uint64_t>(
      ReadCol(accept_moves, stride, move_idx, kAcceptDstOffset));
  const uint64_t nbytes =
      static_cast<uint64_t>(ReadCol(accept_moves, stride, move_idx, kAcceptNbytes));

  if (nbytes == 0 || src_buffer_id == 0 || dst_buffer_id == 0 ||
      src_buffer_id > max_buffers || dst_buffer_id > max_buffers) {
    return;
  }

  const DeviceBufferEntry src = buffer_table[src_buffer_id];
  const DeviceBufferEntry dst = buffer_table[dst_buffer_id];
  if (!IsValidRange(src, src_offset, nbytes) ||
      !IsValidRange(dst, dst_offset, nbytes)) {
    return;
  }
  if (src.role != kRoleTmp && src.role != kRoleRedundant &&
      src.role != kRoleInactive) {
    return;
  }
  if (dst.role == kRoleTmp) {
    return;
  }

  const char* src_ptr = reinterpret_cast<const char*>(src.base_addr + src_offset);
  char* dst_ptr = reinterpret_cast<char*>(dst.base_addr + dst_offset);
  CopyLocalBlock(dst_ptr, src_ptr, nbytes);
}

int GridForMoves(int64_t num_moves, int num_sms) {
  if (num_moves <= 0) {
    return 0;
  }
  (void)num_sms;
  return static_cast<int>(num_moves);
}

}  // namespace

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
    cudaStream_t stream) {
  const int blocks = GridForMoves(num_moves, num_sms);
  if (blocks == 0) {
    return;
  }
  NvshmemPutSignalKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      expert_moves,
      num_moves,
      stride,
      buffer_table,
      max_buffers,
      signal_base,
      signal_stride_u64,
      signal_epoch,
      zero_copy,
      rank,
      world_size);
}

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
    cudaStream_t stream) {
  const int blocks = GridForMoves(num_moves, num_sms);
  if (blocks == 0) {
    return;
  }
  NvshmemWaitSignalKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      expert_moves,
      num_moves,
      stride,
      signal_base,
      signal_stride_u64,
      signal_epoch,
      rank,
      world_size);
}

void LaunchLocalAcceptKernel(
    const int64_t* accept_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* buffer_table,
    uint64_t max_buffers,
    int num_sms,
    cudaStream_t stream) {
  const int blocks = GridForMoves(num_moves, num_sms);
  if (blocks == 0) {
    return;
  }
  LocalAcceptKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      accept_moves, num_moves, stride, buffer_table, max_buffers);
}

}  // namespace expertep
