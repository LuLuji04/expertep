#include "nccl/backend.hpp"

#include <nccl.h>

#include <stdexcept>
#include <string>

namespace expertep {
namespace nccl_backend {
namespace {

ncclComm_t g_comm = nullptr;

void CheckCuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(context) + ": " + cudaGetErrorString(status));
  }
}

void CheckNccl(ncclResult_t status, const char* context) {
  if (status != ncclSuccess) {
    throw std::runtime_error(
        std::string(context) + ": " + ncclGetErrorString(status));
  }
}

void RecordEventPair(
    cudaStream_t stream,
    cudaEvent_t* start_event,
    cudaEvent_t* done_event,
    const char* name) {
  CheckCuda(
      cudaEventCreateWithFlags(start_event, cudaEventDefault),
      (std::string("cudaEventCreateWithFlags(") + name + " start)").c_str());
  CheckCuda(
      cudaEventCreateWithFlags(done_event, cudaEventDefault),
      (std::string("cudaEventCreateWithFlags(") + name + " done)").c_str());
  CheckCuda(
      cudaEventRecord(*start_event, stream),
      (std::string("cudaEventRecord(") + name + " start)").c_str());
}

}  // namespace

void SetComm(void* comm) {
  g_comm = reinterpret_cast<ncclComm_t>(comm);
}

void ClearComm() {
  g_comm = nullptr;
}

void* GetComm() {
  return reinterpret_cast<void*>(g_comm);
}

EventHandle Rebalance(
    int rank,
    const std::vector<ResolvedRebalanceMove>& moves,
    cudaStream_t stream) {
  if (g_comm == nullptr) {
    throw std::runtime_error(
        "method=nccl requires expertep.init_nccl(...) before rebalance");
  }

  cudaEvent_t start_event = nullptr;
  cudaEvent_t done_event = nullptr;
  RecordEventPair(stream, &start_event, &done_event, "nccl rebalance");

  for (const auto& move : moves) {
    if (move.src_rank == rank && move.dst_rank == rank) {
      if (move.src_ptr == nullptr || move.dst_ptr == nullptr) {
        throw std::invalid_argument("invalid local NCCL rebalance move");
      }
      CheckCuda(
          cudaMemcpyAsync(
              move.dst_ptr,
              move.src_ptr,
              move.nbytes,
              cudaMemcpyDeviceToDevice,
              stream),
          "cudaMemcpyAsync(nccl local rebalance)");
    }
  }

  bool has_nccl_op = false;
  for (const auto& move : moves) {
    if (move.src_rank == rank && move.dst_rank == rank) {
      continue;
    }
    if (move.dst_rank == rank) {
      if (move.dst_ptr == nullptr) {
        throw std::invalid_argument("invalid NCCL receive move");
      }
      if (!has_nccl_op) {
        CheckNccl(ncclGroupStart(), "ncclGroupStart");
        has_nccl_op = true;
      }
      CheckNccl(
          ncclRecv(
              move.dst_ptr,
              move.nbytes,
              ncclUint8,
              move.src_rank,
              g_comm,
              stream),
          "ncclRecv");
    }
    if (move.src_rank == rank) {
      if (move.src_ptr == nullptr) {
        throw std::invalid_argument("invalid NCCL send move");
      }
      if (!has_nccl_op) {
        CheckNccl(ncclGroupStart(), "ncclGroupStart");
        has_nccl_op = true;
      }
      CheckNccl(
          ncclSend(
              move.src_ptr,
              move.nbytes,
              ncclUint8,
              move.dst_rank,
              g_comm,
              stream),
          "ncclSend");
    }
  }
  if (has_nccl_op) {
    CheckNccl(ncclGroupEnd(), "ncclGroupEnd");
  }

  CheckCuda(
      cudaEventRecord(done_event, stream),
      "cudaEventRecord(nccl rebalance done)");
  return EventHandle(start_event, done_event);
}

EventHandle Accept(
    const std::vector<ResolvedLocalCopy>& copies,
    cudaStream_t stream) {
  cudaEvent_t start_event = nullptr;
  cudaEvent_t done_event = nullptr;
  RecordEventPair(stream, &start_event, &done_event, "nccl accept");

  for (const auto& copy : copies) {
    if (copy.src_ptr == nullptr || copy.dst_ptr == nullptr || copy.nbytes == 0) {
      throw std::invalid_argument("invalid NCCL accept copy");
    }
    CheckCuda(
        cudaMemcpyAsync(
            copy.dst_ptr,
            copy.src_ptr,
            copy.nbytes,
            cudaMemcpyDeviceToDevice,
            stream),
        "cudaMemcpyAsync(nccl accept)");
  }

  CheckCuda(
      cudaEventRecord(done_event, stream),
      "cudaEventRecord(nccl accept done)");
  return EventHandle(start_event, done_event);
}

}  // namespace nccl_backend

void SetGlobalNcclComm(void* comm) {
  nccl_backend::SetComm(comm);
}

void ClearGlobalNcclComm() {
  nccl_backend::ClearComm();
}

void* GetGlobalNcclComm() {
  return nccl_backend::GetComm();
}

}  // namespace expertep
