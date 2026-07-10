#pragma once

#include <cstddef>
#include <cstdint>

namespace expertep {

struct ResolvedRebalanceMove {
  int src_rank;
  int dst_rank;
  uint64_t src_buffer_id;
  uint64_t dst_buffer_id;
  size_t src_offset;
  size_t dst_offset;
  const void* src_ptr;
  void* dst_ptr;
  size_t nbytes;
};

struct ResolvedLocalCopy {
  const void* src_ptr;
  void* dst_ptr;
  size_t nbytes;
};

struct ResolvedSendBufferCopy {
  const void* src_ptr;
  size_t dst_offset;
  size_t nbytes;
};

}  // namespace expertep
