#pragma once

#include "backend_common.hpp"
#include "expertep.hpp"

#include <cuda_runtime_api.h>

#include <vector>

namespace expertep::nccl_backend {

void SetComm(void* comm);
void ClearComm();
void* GetComm();

EventHandle Rebalance(
    int rank,
    const std::vector<ResolvedRebalanceMove>& moves,
    cudaStream_t stream);

EventHandle Accept(
    const std::vector<ResolvedLocalCopy>& copies,
    cudaStream_t stream);

}  // namespace expertep::nccl_backend
