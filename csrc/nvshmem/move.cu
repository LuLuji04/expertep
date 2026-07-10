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

__device__ __forceinline__ uint64_t CeilDivU64(
    uint64_t value,
    uint64_t divisor) {
  return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
}

__device__ __forceinline__ uint64_t MinU64(uint64_t a, uint64_t b) {
  return a < b ? a : b;
}

struct RemoteTile {
  int64_t move_idx;
  int dst_rank;
  uint64_t src_buffer_id;
  uint64_t dst_buffer_id;
  uint64_t src_offset;
  uint64_t dst_offset;
  uint64_t nbytes;
  uint64_t send_buffer_offset;
  uint64_t tile_offset;
  uint64_t tile_nbytes;
  uint64_t tile_index_in_move;
};

__device__ bool LocateRemoteTile(
    const int64_t* __restrict__ expert_moves,
    int64_t num_moves,
    int64_t stride,
    uint64_t tile_id,
    uint64_t tile_bytes,
    int rank,
    RemoteTile* out) {
  uint64_t skipped_tiles = 0;
  for (int64_t move_idx = 0; move_idx < num_moves; ++move_idx) {
    const int src_rank =
        static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveSrcRank));
    const int dst_rank =
        static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveDstRank));
    const uint64_t nbytes = static_cast<uint64_t>(
        ReadCol(expert_moves, stride, move_idx, kMoveNbytes));
    if (src_rank != rank || dst_rank == rank || nbytes == 0) {
      continue;
    }

    const uint64_t move_tiles = CeilDivU64(nbytes, tile_bytes);
    if (tile_id >= skipped_tiles + move_tiles) {
      skipped_tiles += move_tiles;
      continue;
    }

    const uint64_t tile_index_in_move = tile_id - skipped_tiles;
    const uint64_t tile_offset = tile_index_in_move * tile_bytes;
    out->move_idx = move_idx;
    out->dst_rank = dst_rank;
    out->src_buffer_id = static_cast<uint64_t>(
        ReadCol(expert_moves, stride, move_idx, kMoveSrcBufferId));
    out->dst_buffer_id = static_cast<uint64_t>(
        ReadCol(expert_moves, stride, move_idx, kMoveDstBufferId));
    out->src_offset = static_cast<uint64_t>(
        ReadCol(expert_moves, stride, move_idx, kMoveSrcOffset));
    out->dst_offset = static_cast<uint64_t>(
        ReadCol(expert_moves, stride, move_idx, kMoveDstOffset));
    out->nbytes = nbytes;
    out->send_buffer_offset = static_cast<uint64_t>(
        ReadCol(expert_moves, stride, move_idx, kMoveReserved1));
    out->tile_offset = tile_offset;
    out->tile_nbytes = MinU64(tile_bytes, nbytes - tile_offset);
    out->tile_index_in_move = tile_index_in_move;
    return true;
  }
  return false;
}

__global__ void TmpPostKernel(
    const int64_t* __restrict__ expert_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* __restrict__ buffer_table,
    uint64_t max_buffers,
    uint64_t* signal_base,
    uint64_t signal_stride_u64,
    uint64_t signal_epoch,
    uint64_t tile_bytes,
    int rank,
    int world_size,
    int debug_move_limit) {
  (void)buffer_table;
  (void)max_buffers;
  (void)tile_bytes;
  const int64_t move_idx = static_cast<int64_t>(blockIdx.x);
  if (move_idx >= num_moves) {
    return;
  }

  const int src_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveSrcRank));
  const int dst_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveDstRank));

  const bool debug_move =
      debug_move_limit > 0 && move_idx < static_cast<int64_t>(debug_move_limit);
  if (debug_move && threadIdx.x == 0) {
    printf(
        "[expertep][rank %d][TmpPostKernel] move=%lld src=%d dst=%d "
        "epoch=%llu\n",
        rank,
        static_cast<long long>(move_idx),
        src_rank,
        dst_rank,
        static_cast<unsigned long long>(signal_epoch));
  }

  if (src_rank < 0 || src_rank >= world_size || dst_rank < 0 ||
      dst_rank >= world_size || signal_base == nullptr) {
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpPostKernel] move=%lld skip=invalid_desc\n",
          rank,
          static_cast<long long>(move_idx));
    }
    return;
  }
  if (src_rank != rank || dst_rank != rank) {
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpPostKernel] move=%lld skip=not_local\n",
          rank,
          static_cast<long long>(move_idx));
    }
    return;
  }
  uint64_t* signal_ptr =
      signal_base +
      SignalIndex(src_rank, dst_rank, move_idx, world_size, signal_stride_u64);
  const uint64_t signal_value =
      MoveSignalValue(expert_moves, stride, move_idx, signal_epoch);
  if (threadIdx.x == 0) {
    if (debug_move && threadIdx.x == 0) {
      printf(
          "[expertep][rank %d][TmpPostKernel] move=%lld action=local_ready "
          "signal=%llu\n",
          rank,
          static_cast<long long>(move_idx),
          static_cast<unsigned long long>(signal_value));
    }
    signal_ptr[0] = signal_value;
  }
}

__global__ void TmpPostKernelRemoteTiles(
    const int64_t* __restrict__ expert_moves,
    int64_t num_moves,
    int64_t stride,
    const DeviceBufferEntry* __restrict__ buffer_table,
    uint64_t max_buffers,
    uint8_t* send_buffer_base,
    uint64_t send_buffer_nbytes,
    uint64_t remote_tile_count,
    uint64_t tile_bytes,
    int rank,
    int world_size,
    int debug_move_limit) {
  if (send_buffer_base == nullptr || tile_bytes == 0) {
    return;
  }

  for (uint64_t tile_id = static_cast<uint64_t>(blockIdx.x);
       tile_id < remote_tile_count;
       tile_id += static_cast<uint64_t>(gridDim.x)) {
    RemoteTile tile{};
    if (!LocateRemoteTile(
            expert_moves,
            num_moves,
            stride,
            tile_id,
            tile_bytes,
            rank,
            &tile)) {
      continue;
    }

    const bool debug_move =
        debug_move_limit > 0 &&
        tile.move_idx < static_cast<int64_t>(debug_move_limit);
    if (tile.dst_rank < 0 || tile.dst_rank >= world_size ||
        tile.src_buffer_id == 0 || tile.dst_buffer_id == 0 ||
        tile.src_buffer_id > max_buffers || tile.dst_buffer_id > max_buffers ||
        tile.tile_nbytes == 0) {
      if (debug_move && threadIdx.x == 0) {
        printf(
            "[expertep][rank %d][TmpPostKernelRemoteTiles] tile=%llu "
            "move=%lld skip=invalid_desc\n",
            rank,
            static_cast<unsigned long long>(tile_id),
            static_cast<long long>(tile.move_idx));
      }
      continue;
    }

    const DeviceBufferEntry src = buffer_table[tile.src_buffer_id];
    const DeviceBufferEntry dst = buffer_table[tile.dst_buffer_id];
    if (!IsValidRange(src, tile.src_offset, tile.nbytes) ||
        !IsValidRange(dst, tile.dst_offset, tile.nbytes) ||
        src.role == kRoleRecv || dst.role != kRoleRecv ||
        dst.remote_writable == 0 ||
        tile.send_buffer_offset > send_buffer_nbytes ||
        tile.nbytes > send_buffer_nbytes - tile.send_buffer_offset) {
      if (debug_move && threadIdx.x == 0) {
        printf(
            "[expertep][rank %d][TmpPostKernelRemoteTiles] tile=%llu "
            "move=%lld skip=invalid_range src_role=%u dst_role=%u "
            "dst_remote=%u send_off=%llu send_nbytes=%llu\n",
            rank,
            static_cast<unsigned long long>(tile_id),
            static_cast<long long>(tile.move_idx),
            src.role,
            dst.role,
            dst.remote_writable,
            static_cast<unsigned long long>(tile.send_buffer_offset),
            static_cast<unsigned long long>(send_buffer_nbytes));
      }
      continue;
    }

    const uint64_t dst_tile_offset = tile.dst_offset + tile.tile_offset;
    const uint64_t send_tile_offset =
        tile.send_buffer_offset + tile.tile_offset;
    char* dst_ptr = reinterpret_cast<char*>(dst.base_addr + dst_tile_offset);
    char* send_ptr =
        reinterpret_cast<char*>(send_buffer_base + send_tile_offset);

    if (debug_move && threadIdx.x == 0 &&
        (tile.tile_index_in_move == 0 ||
         tile.tile_offset + tile.tile_nbytes == tile.nbytes)) {
      printf(
          "[expertep][rank %d][TmpPostKernelRemoteTiles] tile=%llu "
          "move=%lld tile_in_move=%llu peer=%d dst_off=%llu send_off=%llu "
          "bytes=%llu\n",
          rank,
          static_cast<unsigned long long>(tile_id),
          static_cast<long long>(tile.move_idx),
          static_cast<unsigned long long>(tile.tile_index_in_move),
          tile.dst_rank,
          static_cast<unsigned long long>(dst_tile_offset),
          static_cast<unsigned long long>(send_tile_offset),
          static_cast<unsigned long long>(tile.tile_nbytes));
    }

    nvshmemx_putmem_nbi_block(
        dst_ptr,
        send_ptr,
        tile.tile_nbytes,
        tile.dst_rank);
  }
}

__global__ void TmpSignalKernel(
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
  if (move_idx >= num_moves || signal_base == nullptr ||
      static_cast<uint64_t>(move_idx) >= signal_stride_u64) {
    return;
  }

  const int src_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveSrcRank));
  const int dst_rank =
      static_cast<int>(ReadCol(expert_moves, stride, move_idx, kMoveDstRank));
  if (src_rank != rank || dst_rank == rank || dst_rank < 0 ||
      dst_rank >= world_size) {
    return;
  }

  if (threadIdx.x == 0) {
    uint64_t* signal_ptr =
        signal_base +
        SignalIndex(src_rank, dst_rank, move_idx, world_size, signal_stride_u64);
    const uint64_t signal_value =
        MoveSignalValue(expert_moves, stride, move_idx, signal_epoch);
    if (debug_move_limit > 0 &&
        move_idx < static_cast<int64_t>(debug_move_limit)) {
      printf(
          "[expertep][rank %d][TmpSignalKernel] move=%lld peer=%d "
          "signal=%llu\n",
          rank,
          static_cast<long long>(move_idx),
          dst_rank,
          static_cast<unsigned long long>(signal_value));
    }
    nvshmemx_signal_op(
        signal_ptr, signal_value, NVSHMEM_SIGNAL_SET, dst_rank);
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
  if (move_idx >= num_moves || signal_base == nullptr ||
      static_cast<uint64_t>(move_idx) >= signal_stride_u64) {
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

int GridForRemoteTiles(uint64_t remote_tile_count, int worker_ctas) {
  if (remote_tile_count == 0 || worker_ctas <= 0) {
    return 0;
  }
  const uint64_t max_blocks = static_cast<uint64_t>(worker_ctas);
  return static_cast<int>(
      remote_tile_count < max_blocks ? remote_tile_count : max_blocks);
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
    uint64_t remote_tile_count,
    uint64_t tile_bytes,
    int worker_ctas,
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
      signal_base,
      signal_stride_u64,
      signal_epoch,
      tile_bytes,
      rank,
      world_size,
      debug_move_limit);
  const int remote_blocks = GridForRemoteTiles(remote_tile_count, worker_ctas);
  if (remote_blocks == 0) {
    return;
  }
  TmpPostKernelRemoteTiles<<<remote_blocks, kThreadsPerBlock, 0, stream>>>(
      expert_moves,
      num_moves,
      stride,
      buffer_table,
      max_buffers,
      reinterpret_cast<uint8_t*>(send_buffer_base),
      send_buffer_nbytes,
      remote_tile_count,
      tile_bytes,
      rank,
      world_size,
      debug_move_limit);
}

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
    cudaStream_t stream) {
  const int blocks = GridForMoves(num_moves, num_sms);
  if (blocks == 0) {
    return;
  }
  TmpSignalKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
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
