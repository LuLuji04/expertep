#pragma once

#include "backend_common.hpp"
#include "expertep.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <vector>

namespace expertep::tent_backend {

void RegisterBuffer(uint64_t buffer_id, void* ptr, size_t nbytes);

void UnregisterBuffer(uint64_t buffer_id);

EventHandle Rebalance(
    int rank,
    int world_size,
    const std::vector<ResolvedRebalanceMove>& moves,
    cudaStream_t stream);

EventHandle Accept(
    const std::vector<ResolvedLocalCopy>& copies,
    cudaStream_t stream);

}  // namespace expertep::tent_backend
