#include "move.cuh"

#include <cstdint>
#include <cstdio>

#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

namespace expertep {
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr uint32_t kRoleRecv = static_cast<uint32_t>(ExpertBufferRole::kRecv);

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

__device__ void CopyLocalBlock(char* dst, const char* src, uint64_t nbytes) {
  for (uint64_t offset = threadIdx.x; offset < nbytes; offset += blockDim.x) {
    dst[offset] = src[offset];
  }
}

__global__ void TmpPostKernel(
    const int64_t* __restrict__ expert_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* __restrict__ buffer_table,
    uint64_t max_buffers,
    uint8_t* send_buffer_base,
    uint64_t send_buffer_nbytes,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int debug_move_limit) {
  const int64_t move_idx = static_cast<int64_t>(blockIdx.x);
  if (move_idx >= num_moves) {
    return;
  }

  const int src_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveSrcRank));
  const int dst_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveDstRank));
  const uint64_t src_buffer_id = static_cast<uint64_t>(
      ReadCol(expert_moves, stride, move_idx, kMoveSrcBufferId));
  const uint64_t dst_buffer_id = static_cast<uint64_t>(
      ReadCol(expert_moves, stride, move_idx, kMoveDstBufferId));
  const uint64_t src_offset = static_cast<uint64_t>(
      ReadCol(expert_moves, stride, move_idx, kMoveSrcOffset));
  const uint64_t dst_offset = static_cast<uint64_t>(
      ReadCol(expert_moves, stride, move_idx, kMoveDstOffset));
  const uint64_t nbytes =
      static_cast<uint64_t>(ReadCol(expert_moves, stride, move_idx, kMoveNbytes));
  const uint64_t send_buffer_offset = static_cast<uint64_t>(
      ReadCol(expert_moves, stride, move_idx, kMoveReserved1));

  const bool debug_move =
      debug_move_limit > 0 && move_idx < static_cast<int64_t>(debug_move_limit);
  if (debug_move && threadIdx.x == 0) {
    printf(
        "[expertep][rank %d][TmpPostKernel] move=%lld src=%d dst=%d "
        "src_buf=%llu dst_buf=%llu src_off=%llu dst_off=%llu "
        "send_off=%llu bytes=%llu epoch=%llu\n",
        rank,
        static_cast<long long>(move_idx),
        src_rank,
        dst_rank,
        static_cast<unsigned long long>(src_buffer_id),
        static_cast<unsigned long long>(dst_buffer_id),
        static_cast<unsigned long long>(src_offset),
        static_cast<unsigned long long>(dst_offset),
        static_cast<unsigned long long>(send_buffer_offset),
        static_cast<unsigned long long>(nbytes),
        static_cast<unsigned long long>(signal_epoch));
  }

  if (src_rank < 0 || src_rank >= world_size || dst_rank < 0 ||
      dst_rank >= world_size || nbytes == 0 || src_buffer_id == 0 ||
      dst_buffer_id == 0 || src_buffer_id > max_buffers ||
      dst_buffer_id > max_buffers || signal_base == nullptr) {
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpPostKernel] move=%lld skip=invalid_desc\n",
          rank,
          static_cast<long long>(move_idx));
    }
    return;
  }
  if (src_rank != rank) {
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpPostKernel] move=%lld skip=not_source\n",
          rank,
          static_cast<long long>(move_idx));
    }
    return;
  }

  const DeviceBufferEntry src = buffer_table[src_buffer_id];
  const DeviceBufferEntry dst = buffer_table[dst_buffer_id];
  if (!IsValidRange(src, src_offset, nbytes) ||
      !IsValidRange(dst, dst_offset, nbytes) || src.role == kRoleRecv ||
      dst.role != kRoleRecv || dst.remote_writable == 0) {
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpPostKernel] move=%lld skip=invalid_range "
          "src_base=%llu src_nbytes=%llu src_role=%u dst_base=%llu "
          "dst_nbytes=%llu dst_role=%u dst_remote=%u\n",
          rank,
          static_cast<long long>(move_idx),
          static_cast<unsigned long long>(src.base_addr),
          static_cast<unsigned long long>(src.nbytes),
          src.role,
          static_cast<unsigned long long>(dst.base_addr),
          static_cast<unsigned long long>(dst.nbytes),
          dst.role,
          dst.remote_writable);
    }
    return;
  }

  const char* src_ptr = reinterpret_cast<const char*>(src.base_addr + src_offset);
  char* dst_ptr = reinterpret_cast<char*>(dst.base_addr + dst_offset);
  uint64_t* signal_ptr =
      signal_base +
      SignalIndex(src_rank, dst_rank, move_idx, world_size, signal_stride_u64);
  const uint64_t signal_value =
      MoveSignalValue(expert_moves, stride, move_idx, signal_epoch);

  if (dst_rank == rank) {
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpPostKernel] move=%lld action=local_copy "
          "signal=%llu\n",
          rank,
          static_cast<long long>(move_idx),
          static_cast<unsigned long long>(signal_value));
    }
    CopyLocalBlock(dst_ptr, src_ptr, nbytes);
    __syncthreads();
    if (threadIdx.x == 0) {
      signal_ptr[0] = signal_value;
    }
  } else {
    if (send_buffer_base == nullptr ||
        send_buffer_offset > send_buffer_nbytes ||
        nbytes > send_buffer_nbytes - send_buffer_offset) {
      if (debug_move && threadIdx.x == 0) {
        printf(
            "[expertep][rank %d][TmpPostKernel] move=%lld skip=send_buffer "
            "send_nbytes=%llu\n",
            rank,
            static_cast<long long>(move_idx),
            static_cast<unsigned long long>(send_buffer_nbytes));
      }
      return;
    }
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpPostKernel] move=%lld action=remote_put "
          "signal=%llu peer=%d\n",
          rank,
          static_cast<long long>(move_idx),
          static_cast<unsigned long long>(signal_value),
          dst_rank);
    }
    char* send_ptr =
        reinterpret_cast<char*>(send_buffer_base + send_buffer_offset);
    CopyLocalBlock(send_ptr, src_ptr, nbytes);
    __syncthreads();
    nvshmemx_putmem_signal_nbi_block(
        dst_ptr,
        send_ptr,
        nbytes,
        signal_ptr,
        signal_value,
        NVSHMEM_SIGNAL_SET,
        dst_rank);
  }
}

__global__ void TmpWaitKernel(
    const int64_t* __restrict__ expert_moves,
    int64_t num_moves,
    int64_t stride,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    int rank,
    int world_size,
    int debug_move_limit) {
  const int64_t move_idx = static_cast<int64_t>(blockIdx.x);
  if (move_idx >= num_moves || signal_base == nullptr) {
    return;
  }

  const int src_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveSrcRank));
  const int dst_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveDstRank));
  const bool debug_move =
      debug_move_limit > 0 && move_idx < static_cast<int64_t>(debug_move_limit);
  if (src_rank < 0 || src_rank >= world_size || dst_rank < 0 ||
      dst_rank >= world_size || dst_rank != rank) {
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpWaitKernel] move=%lld skip=not_destination "
          "src=%d dst=%d\n",
          rank,
          static_cast<long long>(move_idx),
          src_rank,
          dst_rank);
    }
    return;
  }

  uint64_t* signal_ptr =
      signal_base +
      SignalIndex(src_rank, dst_rank, move_idx, world_size, signal_stride_u64);
  const uint64_t signal_value =
      MoveSignalValue(expert_moves, stride, move_idx, signal_epoch);
  if (threadIdx.x == 0) {
    if (debug_move) {
      printf(
          "[expertep][rank %d][TmpWaitKernel] move=%lld wait src=%d dst=%d "
          "signal=%llu\n",
          rank,
          static_cast<long long>(move_idx),
          src_rank,
          dst_rank,
          static_cast<unsigned long long>(signal_value));
    }
    nvshmem_signal_wait_until(signal_ptr, NVSHMEM_CMP_GE, signal_value);
    if (debug_move) {
      printf(
          "[expertep][rank %d][TmpWaitKernel] move=%lld done signal=%llu\n",
          rank,
          static_cast<long long>(move_idx),
          static_cast<unsigned long long>(signal_value));
    }
  }
}

int GridForMoves(int64_t num_moves, int num_sms) {
  (void)num_sms;
  return num_moves <= 0 ? 0 : static_cast<int>(num_moves);
}

}  // namespace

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
    int debug_move_limit,
    cudaStream_t stream) {
  const int blocks = GridForMoves(num_moves, num_sms);
  if (blocks == 0) {
    return;
  }
  TmpPostKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      expert_moves,
      num_moves,
      stride,
      buffer_table,
      max_buffers,
      reinterpret_cast<uint8_t*>(send_buffer_base),
      send_buffer_nbytes,
      signal_base,
      signal_stride_u64,
      signal_epoch,
      rank,
      world_size,
      debug_move_limit);
}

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
    cudaStream_t stream) {
  const int blocks = GridForMoves(num_moves, num_sms);
  if (blocks == 0) {
    return;
  }
  TmpWaitKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      expert_moves,
      num_moves,
      stride,
      signal_base,
      signal_stride_u64,
      signal_epoch,
      rank,
      world_size,
      debug_move_limit);
}

}  // namespace expertep
