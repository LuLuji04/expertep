#include "expertep.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <torch/extension.h>

#include <cstring>
#include <optional>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

namespace {

bool g_nvshmem_initialized = false;
bool g_nccl_initialized = false;
ncclComm_t g_nccl_comm = nullptr;

size_t TensorBytes(const torch::Tensor& tensor) {
  return static_cast<size_t>(tensor.numel()) *
         static_cast<size_t>(tensor.element_size());
}

void CheckCudaTensor(const torch::Tensor& tensor, const char* name) {
  if (!tensor.defined()) {
    throw std::invalid_argument(std::string(name) + " is undefined");
  }
  if (!tensor.is_cuda()) {
    throw std::invalid_argument(std::string(name) + " must be a CUDA tensor");
  }
  if (!tensor.is_contiguous()) {
    throw std::invalid_argument(std::string(name) + " must be contiguous");
  }
}

std::optional<expertep::EventHandle> OptionalEvent(py::handle event) {
  if (event.is_none()) {
    return std::nullopt;
  }
  return event.cast<expertep::EventHandle>();
}

py::object OptionalEventObject(std::optional<expertep::EventHandle> event) {
  if (!event.has_value()) {
    return py::none();
  }
  return py::cast(std::move(*event));
}

void CheckNvshmemStatus(int status, const char* context) {
  if (status != 0) {
    throw std::runtime_error(
        std::string(context) + " failed with status " +
        std::to_string(status));
  }
}

void CheckNcclStatus(ncclResult_t status, const char* context) {
  if (status != ncclSuccess) {
    throw std::runtime_error(
        std::string(context) + ": " + ncclGetErrorString(status));
  }
}

py::bytes GetNvshmemUniqueId() {
  nvshmemx_uniqueid_t unique_id;
  CheckNvshmemStatus(
      nvshmemx_get_uniqueid(&unique_id), "nvshmemx_get_uniqueid");
  return py::bytes(
      reinterpret_cast<const char*>(&unique_id), sizeof(nvshmemx_uniqueid_t));
}

py::bytes GetNcclUniqueId() {
  ncclUniqueId unique_id;
  CheckNcclStatus(ncclGetUniqueId(&unique_id), "ncclGetUniqueId");
  return py::bytes(
      reinterpret_cast<const char*>(&unique_id), sizeof(ncclUniqueId));
}

void InitNccl(py::bytes root_unique_id, int rank, int world_size) {
  if (g_nccl_initialized) {
    return;
  }
  const std::string unique_id_bytes = root_unique_id;
  if (unique_id_bytes.size() != sizeof(ncclUniqueId)) {
    throw std::invalid_argument("invalid NCCL unique id size");
  }

  ncclUniqueId unique_id;
  std::memcpy(&unique_id, unique_id_bytes.data(), sizeof(ncclUniqueId));
  CheckNcclStatus(
      ncclCommInitRank(&g_nccl_comm, world_size, unique_id, rank),
      "ncclCommInitRank");
  g_nccl_initialized = true;
  expertep::SetGlobalNcclComm(g_nccl_comm);
}

void FinalizeNccl() {
  if (!g_nccl_initialized) {
    return;
  }
  expertep::ClearGlobalNcclComm();
  CheckNcclStatus(ncclCommDestroy(g_nccl_comm), "ncclCommDestroy");
  g_nccl_comm = nullptr;
  g_nccl_initialized = false;
}

void InitNvshmem(py::bytes root_unique_id, int rank, int world_size) {
  if (g_nvshmem_initialized) {
    return;
  }
  const std::string unique_id_bytes = root_unique_id;
  if (unique_id_bytes.size() != sizeof(nvshmemx_uniqueid_t)) {
    throw std::invalid_argument("invalid NVSHMEM unique id size");
  }

  nvshmemx_uniqueid_t unique_id;
  std::memcpy(
      &unique_id, unique_id_bytes.data(), sizeof(nvshmemx_uniqueid_t));

  nvshmemx_init_attr_t attr;
  CheckNvshmemStatus(
      nvshmemx_set_attr_uniqueid_args(rank, world_size, &unique_id, &attr),
      "nvshmemx_set_attr_uniqueid_args");
  CheckNvshmemStatus(
      nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr),
      "nvshmemx_init_attr");
  g_nvshmem_initialized = true;

  const int pe = nvshmem_my_pe();
  const int npes = nvshmem_n_pes();
  if (pe != rank || npes != world_size) {
    throw std::runtime_error(
        "NVSHMEM PE mismatch after initialization: got pe=" +
        std::to_string(pe) + "/" + std::to_string(npes) + ", expected " +
        std::to_string(rank) + "/" + std::to_string(world_size));
  }
  nvshmem_barrier_all();
}

void NvshmemBarrier() {
  if (!g_nvshmem_initialized) {
    throw std::runtime_error("NVSHMEM is not initialized");
  }
  nvshmem_barrier_all();
}

void FinalizeNvshmem() {
  if (!g_nvshmem_initialized) {
    return;
  }
  nvshmem_barrier_all();
  nvshmem_finalize();
  g_nvshmem_initialized = false;
}

torch::Tensor TensorFromSymmetricAllocation(
    void* ptr,
    const std::vector<int64_t>& sizes,
    torch::TensorOptions options) {
  if (ptr == nullptr) {
    throw std::runtime_error("nvshmem_malloc returned nullptr");
  }
  return torch::from_blob(
      ptr,
      sizes,
      [](void* data) {
        if (data != nullptr && g_nvshmem_initialized) {
          nvshmem_free(data);
        }
      },
      options);
}

torch::Tensor EmptySymmetricLike(const torch::Tensor& reference) {
  CheckCudaTensor(reference, "reference");
  if (!g_nvshmem_initialized) {
    throw std::runtime_error("NVSHMEM must be initialized first");
  }
  void* ptr = nvshmem_malloc(TensorBytes(reference));
  return TensorFromSymmetricAllocation(
      ptr, reference.sizes().vec(), reference.options());
}

torch::Tensor EmptySymmetricUInt64(int64_t numel) {
  if (numel <= 0) {
    throw std::invalid_argument("numel must be positive");
  }
  if (!g_nvshmem_initialized) {
    throw std::runtime_error("NVSHMEM must be initialized first");
  }
  void* ptr = nvshmem_malloc(static_cast<size_t>(numel) * sizeof(uint64_t));
  auto options = torch::TensorOptions()
                     .dtype(torch::kUInt64)
                     .device(torch::kCUDA, at::cuda::current_device());
  return TensorFromSymmetricAllocation(ptr, {numel}, options);
}

class PyBuffer {
 public:
  PyBuffer(int rank, int world_size, expertep::Config config)
      : buffer_(expertep::CreateBuffer(rank, world_size, config)) {}

  bool IsAvailable() const { return buffer_->IsAvailable(); }

  uint64_t RegisterExpertBuffer(
      const torch::Tensor& tensor,
      expertep::ExpertBufferRole role,
      bool remote_writable) {
    CheckCudaTensor(tensor, "tensor");
    return buffer_->RegisterExpertBuffer(
        tensor.data_ptr(), TensorBytes(tensor), role, remote_writable);
  }

  uint64_t RegisterTmpBuffer(
      const torch::Tensor& tensor,
      bool remote_writable) {
    CheckCudaTensor(tensor, "tensor");
    return buffer_->RegisterTmpBuffer(
        tensor.data_ptr(), TensorBytes(tensor), remote_writable);
  }

  void RegisterSignalBuffer(const torch::Tensor& tensor) {
    CheckCudaTensor(tensor, "signal_buffer");
    if (tensor.scalar_type() != torch::kUInt64) {
      throw std::invalid_argument("signal_buffer must be torch.uint64");
    }
    buffer_->RegisterSignalBuffer(tensor.data_ptr(), TensorBytes(tensor));
  }

  void UnregisterBuffer(uint64_t buffer_id) {
    buffer_->UnregisterBuffer(buffer_id);
  }

  py::object Rebalance(
      const torch::Tensor& expert_moves,
      bool zero_copy,
      py::object previous_event,
      bool async_finish) {
    return OptionalEventObject(buffer_->Rebalance(
        expert_moves, zero_copy, OptionalEvent(previous_event), async_finish));
  }

  py::object RebalanceExperts(
      const std::vector<torch::Tensor>& expert_weights,
      const std::vector<torch::Tensor>& tmp_expert_weights,
      const torch::Tensor& old_physical_to_logical_map,
      const torch::Tensor& new_physical_to_logical_map,
      expertep::Config config,
      py::object previous_event,
      bool async_finish) {
    auto previous = OptionalEvent(previous_event);
    return OptionalEventObject(buffer_->rebalance(
        expert_weights,
        tmp_expert_weights,
        old_physical_to_logical_map,
        new_physical_to_logical_map,
        config,
        previous,
        async_finish));
  }

  py::object Accept(
      const torch::Tensor& accept_moves,
      py::object previous_event,
      bool async_finish) {
    return OptionalEventObject(buffer_->Accept(
        accept_moves, OptionalEvent(previous_event), async_finish));
  }

  py::object AcceptExperts(
      const std::vector<torch::Tensor>& expert_weights,
      const std::vector<torch::Tensor>& tmp_expert_weights,
      expertep::Config config,
      py::object previous_event,
      bool async_finish) {
    auto previous = OptionalEvent(previous_event);
    return OptionalEventObject(buffer_->accept(
        expert_weights, tmp_expert_weights, config, previous, async_finish));
  }

 private:
  std::unique_ptr<expertep::Buffer> buffer_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "ExpertEP expert rebalance runtime";

  m.def("get_nvshmem_unique_id", &GetNvshmemUniqueId);
  m.def("get_nccl_unique_id", &GetNcclUniqueId);
  m.def(
      "init_nccl",
      &InitNccl,
      py::arg("root_unique_id"),
      py::arg("rank"),
      py::arg("world_size"));
  m.def("finalize_nccl", &FinalizeNccl);
  m.def(
      "init_nvshmem",
      &InitNvshmem,
      py::arg("root_unique_id"),
      py::arg("rank"),
      py::arg("world_size"));
  m.def("nvshmem_barrier", &NvshmemBarrier);
  m.def("finalize_nvshmem", &FinalizeNvshmem);
  m.def("empty_symmetric_like", &EmptySymmetricLike, py::arg("reference"));
  m.def(
      "empty_symmetric_uint64",
      &EmptySymmetricUInt64,
      py::arg("numel"));

  py::enum_<expertep::ExpertBufferRole>(m, "ExpertBufferRole")
      .value("ACTIVE", expertep::ExpertBufferRole::kActiveExpert)
      .value("REDUNDANT", expertep::ExpertBufferRole::kRedundantExpert)
      .value("INACTIVE", expertep::ExpertBufferRole::kInactiveExpert)
      .value("TMP", expertep::ExpertBufferRole::kTmp);

  py::class_<expertep::Config>(m, "Config")
      .def(py::init<>())
      .def_readwrite("method", &expertep::Config::method)
      .def_readwrite(
          "coalesce_threshold_bytes",
          &expertep::Config::coalesce_threshold_bytes)
      .def_readwrite("wave_bytes", &expertep::Config::wave_bytes)
      .def_readwrite(
          "max_registered_buffers",
          &expertep::Config::max_registered_buffers)
      .def_readwrite("num_sms", &expertep::Config::num_sms);

  py::class_<expertep::EventHandle>(m, "EventHandle")
      .def(py::init<>())
      .def("wait", &expertep::EventHandle::Wait)
      .def("done", &expertep::EventHandle::Done)
      .def("elapsed_ms", &expertep::EventHandle::ElapsedMs)
      .def("current_stream_wait", [](const expertep::EventHandle& event) {
        if (event.Event() != nullptr) {
          cudaStreamWaitEvent(
              at::cuda::getCurrentCUDAStream().stream(), event.Event(), 0);
        }
      });

  py::class_<PyBuffer>(m, "Buffer")
      .def(
          py::init<int, int, expertep::Config>(),
          py::arg("rank"),
          py::arg("world_size"),
          py::arg("config") = expertep::Config())
      .def("is_available", &PyBuffer::IsAvailable)
      .def(
          "register_expert_buffer",
          &PyBuffer::RegisterExpertBuffer,
          py::arg("tensor"),
          py::arg("role"),
          py::arg("remote_writable") = true)
      .def(
          "register_tmp_buffer",
          &PyBuffer::RegisterTmpBuffer,
          py::arg("tensor"),
          py::arg("remote_writable") = true)
      .def("register_signal_buffer", &PyBuffer::RegisterSignalBuffer)
      .def("unregister_buffer", &PyBuffer::UnregisterBuffer)
      .def(
          "rebalance",
          &PyBuffer::Rebalance,
          py::arg("expert_moves"),
          py::arg("zero_copy"),
          py::arg("previous_event") = py::none(),
          py::arg("async_finish") = true)
      .def(
          "rebalance",
          &PyBuffer::RebalanceExperts,
          py::arg("expert_weights"),
          py::arg("tmp_expert_weights"),
          py::arg("old_physical_to_logical_map"),
          py::arg("new_physical_to_logical_map"),
          py::arg("config") = expertep::Config(),
          py::arg("previous_event") = py::none(),
          py::arg("async_finish") = true)
      .def(
          "accept",
          &PyBuffer::Accept,
          py::arg("accept_moves"),
          py::arg("previous_event") = py::none(),
          py::arg("async_finish") = true)
      .def(
          "accept",
          &PyBuffer::AcceptExperts,
          py::arg("expert_weights"),
          py::arg("tmp_expert_weights"),
          py::arg("config") = expertep::Config(),
          py::arg("previous_event") = py::none(),
          py::arg("async_finish") = true);

  m.attr("EXPERT_MOVE_COLS") = expertep::kExpertMoveCols;
  m.attr("ACCEPT_MOVE_COLS") = expertep::kAcceptMoveCols;
}
