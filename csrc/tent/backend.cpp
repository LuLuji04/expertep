#include "tent/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <unistd.h>

#ifdef EXPERTEP_USE_TENT
#include <tent/transfer_engine.h>
#endif

namespace expertep::tent_backend {
namespace {

void CheckCuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(context) + ": " + cudaGetErrorString(status));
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

void SynchronizeStreamAtThisPoint(cudaStream_t stream, const char* name) {
  cudaEvent_t ready_event = nullptr;
  CheckCuda(
      cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming),
      (std::string("cudaEventCreateWithFlags(") + name + ")").c_str());
  CheckCuda(
      cudaEventRecord(ready_event, stream),
      (std::string("cudaEventRecord(") + name + ")").c_str());
  CheckCuda(
      cudaEventSynchronize(ready_event),
      (std::string("cudaEventSynchronize(") + name + ")").c_str());
  CheckCuda(
      cudaEventDestroy(ready_event),
      (std::string("cudaEventDestroy(") + name + ")").c_str());
}

#ifdef EXPERTEP_USE_TENT

constexpr const char* kNotifyName = "expertep_rebalance";

void CheckTent(int status, const char* context) {
  if (status != 0) {
    throw std::runtime_error(std::string(context) + " failed");
  }
}

std::string GetEnv(const char* key) {
  const char* value = std::getenv(key);
  return value == nullptr ? std::string() : std::string(value);
}

uint64_t ParseUintEnv(const char* key, uint64_t fallback) {
  const std::string value = GetEnv(key);
  if (value.empty()) {
    return fallback;
  }
  try {
    return std::stoull(value);
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string(key) + " must be an unsigned integer");
  }
}

std::string Lower(std::string value) {
  std::transform(
      value.begin(),
      value.end(),
      value.begin(),
      [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return value;
}

std::string SanitizePathPart(std::string value) {
  for (char& ch : value) {
    if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' ||
          ch == '-' || ch == '_')) {
      ch = '_';
    }
  }
  return value;
}

std::vector<std::string> SplitSegments(const std::string& value) {
  std::vector<std::string> out;
  std::string token;
  std::stringstream ss(value);
  while (std::getline(ss, token, ',')) {
    if (!token.empty()) {
      out.push_back(token);
    }
  }
  return out;
}

int TransportHintFromEnv() {
  const std::string hint = Lower(GetEnv("EXPERTEP_TENT_TRANSPORT_HINT"));
  if (hint.empty() || hint == "auto" || hint == "unspec" ||
      hint == "default") {
    return TRANSPORT_UNSPEC;
  }
  if (hint == "rdma") {
    return TRANSPORT_RDMA;
  }
  if (hint == "mnnvl") {
    return TRANSPORT_MNNVL;
  }
  if (hint == "shm") {
    return TRANSPORT_SHM;
  }
  if (hint == "nvlink") {
    return TRANSPORT_NVLINK;
  }
  if (hint == "gds") {
    return TRANSPORT_GDS;
  }
  if (hint == "iouring" || hint == "io_uring") {
    return TRANSPORT_IOURING;
  }
  if (hint == "tcp") {
    return TRANSPORT_TCP;
  }
  throw std::invalid_argument(
      "unsupported EXPERTEP_TENT_TRANSPORT_HINT=" + hint);
}

void ApplyTentConfigFromEnv() {
  const std::string config_path = GetEnv("EXPERTEP_TENT_CONFIG");
  const std::string config_path_alt = GetEnv("EXPERTEP_TENT_CONFIG_PATH");
  if (!config_path.empty()) {
    tent_load_config_from_file(config_path.c_str());
  } else if (!config_path_alt.empty()) {
    tent_load_config_from_file(config_path_alt.c_str());
  }

  const std::string log_level = GetEnv("EXPERTEP_TENT_LOG_LEVEL");
  tent_set_config(
      "log_level",
      log_level.empty() ? "warning" : log_level.c_str());

  const std::vector<std::pair<const char*, const char*>> env_to_key = {
      {"EXPERTEP_TENT_METADATA_TYPE", "metadata_type"},
      {"EXPERTEP_TENT_METADATA_SERVERS", "metadata_servers"},
      {"EXPERTEP_TENT_LOCAL_SEGMENT_NAME", "local_segment_name"},
      {"EXPERTEP_TENT_RPC_SERVER_HOSTNAME", "rpc_server_hostname"},
      {"EXPERTEP_TENT_RPC_SERVER_PORT", "rpc_server_port"},
      {"EXPERTEP_TENT_ENABLE_PROGRESS_WORKER", "enable_progress_worker"},
      {"EXPERTEP_TENT_ENABLE_RUNTIME_QUEUE", "enable_runtime_queue"},
      {"EXPERTEP_TENT_MERGE_REQUESTS", "merge_requests"},
  };
  for (const auto& [env_key, config_key] : env_to_key) {
    const std::string value = GetEnv(env_key);
    if (!value.empty()) {
      tent_set_config(config_key, value.c_str());
    }
  }
}

class TentContext {
 public:
  static TentContext& Instance() {
    static TentContext ctx;
    return ctx;
  }

  void RegisterBuffer(uint64_t buffer_id, void* ptr, size_t nbytes) {
    if (ptr == nullptr || nbytes == 0) {
      throw std::invalid_argument("cannot register empty TENT buffer");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = registered_buffers_.find(buffer_id);
    if (it != registered_buffers_.end()) {
      if (it->second.ptr != ptr || it->second.nbytes != nbytes) {
        throw std::invalid_argument(
            "TENT buffer id was registered with different memory");
      }
      return;
    }

    EnsureEngineLocked();
    CheckTent(tent_register_memory(engine_, ptr, nbytes), "tent_register_memory");
    registered_buffers_.emplace(buffer_id, RegisteredBuffer{ptr, nbytes});
    remote_buffers_.clear();
  }

  void UnregisterBuffer(uint64_t buffer_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = registered_buffers_.find(buffer_id);
    if (it == registered_buffers_.end()) {
      return;
    }
    if (engine_ != nullptr) {
      CheckTent(
          tent_unregister_memory(engine_, it->second.ptr, it->second.nbytes),
          "tent_unregister_memory");
    }
    registered_buffers_.erase(it);
    remote_buffers_.clear();
  }

  EventHandle Rebalance(
      int rank,
      int world_size,
      const std::vector<ResolvedRebalanceMove>& moves,
      cudaStream_t stream) {
    cudaEvent_t start_event = nullptr;
    cudaEvent_t done_event = nullptr;
    RecordEventPair(stream, &start_event, &done_event, "tent rebalance");

    for (const auto& move : moves) {
      if (move.src_rank == rank && move.dst_rank == rank) {
        if (move.src_ptr == nullptr || move.dst_ptr == nullptr) {
          throw std::invalid_argument("invalid local TENT rebalance move");
        }
        CheckCuda(
            cudaMemcpyAsync(
                move.dst_ptr,
                move.src_ptr,
                move.nbytes,
                cudaMemcpyDeviceToDevice,
                stream),
            "cudaMemcpyAsync(tent local rebalance)");
      }
    }

    // TENT is not CUDA-stream ordered, so make source writes and local copies
    // visible before the host submits one-sided transfers.
    SynchronizeStreamAtThisPoint(stream, "tent rebalance ready");

    {
      std::lock_guard<std::mutex> lock(mutex_);
      EnsureRankLocked(rank, world_size);
      BootstrapSegmentsLocked();

      const uint64_t epoch = next_epoch_++;
      std::vector<tent_request_t> requests;
      std::unordered_set<int> outgoing_dsts;
      std::unordered_set<int> incoming_srcs;
      const int transport_hint = TransportHintFromEnv();

      for (const auto& move : moves) {
        if (move.src_rank == rank && move.dst_rank != rank) {
          if (move.src_ptr == nullptr) {
            throw std::invalid_argument("invalid TENT source move");
          }
          tent_request_t request{};
          request.opcode = OPCODE_WRITE;
          request.source = const_cast<void*>(move.src_ptr);
          request.target_id = OpenRemoteSegmentLocked(move.dst_rank);
          request.target_offset = RemoteTargetOffsetLocked(move);
          request.length = move.nbytes;
          request.priority = 0;
          request.transport_hint = transport_hint;
          requests.push_back(request);
          outgoing_dsts.insert(move.dst_rank);
        } else if (move.dst_rank == rank && move.src_rank != rank) {
          incoming_srcs.insert(move.src_rank);
        }
      }

      if (!requests.empty()) {
        const tent_batch_id_t batch_id =
            tent_allocate_batch(engine_, requests.size());
        if (batch_id == 0) {
          throw std::runtime_error("tent_allocate_batch failed");
        }
        try {
          CheckTent(
              tent_submit(engine_, batch_id, requests.data(), requests.size()),
              "tent_submit");
          WaitBatchLocked(batch_id);
          CheckTent(tent_free_batch(engine_, batch_id), "tent_free_batch");
        } catch (...) {
          tent_free_batch(engine_, batch_id);
          throw;
        }
      }

      for (int dst_rank : outgoing_dsts) {
        SendReadyNotificationLocked(dst_rank, epoch);
      }
      WaitIncomingNotificationsLocked(rank, epoch, incoming_srcs);
    }

    CheckCuda(
        cudaEventRecord(done_event, stream),
        "cudaEventRecord(tent rebalance done)");
    return EventHandle(start_event, done_event);
  }

 private:
  struct RegisteredBuffer {
    void* ptr;
    size_t nbytes;
  };

  struct RemoteBuffer {
    uint64_t base = 0;
    uint64_t length = 0;
  };

  TentContext() = default;

  ~TentContext() {
    if (engine_ != nullptr) {
      tent_destroy_engine(engine_);
      engine_ = nullptr;
    }
  }

  void EnsureEngineLocked() {
    if (engine_ != nullptr) {
      return;
    }
    ApplyTentConfigFromEnv();
    engine_ = tent_create_engine();
    if (engine_ == nullptr) {
      throw std::runtime_error("tent_create_engine failed");
    }
    if (tent_available(engine_) == 0) {
      throw std::runtime_error("TENT engine is not available");
    }
  }

  void EnsureRankLocked(int rank, int world_size) {
    if (rank < 0 || world_size <= 0 || rank >= world_size) {
      throw std::invalid_argument("invalid TENT rank/world_size");
    }
    EnsureEngineLocked();
    if (rank_ < 0) {
      rank_ = rank;
      world_size_ = world_size;
      return;
    }
    if (rank_ != rank || world_size_ != world_size) {
      throw std::invalid_argument(
          "one process cannot reuse TENT backend with different rank/world_size");
    }
  }

  std::string LocalSegmentNameLocked() {
    char buf[1024] = {};
    CheckTent(tent_segment_name(engine_, buf, sizeof(buf)), "tent_segment_name");
    buf[sizeof(buf) - 1] = '\0';
    if (buf[0] == '\0') {
      throw std::runtime_error("TENT local segment name is empty");
    }
    return std::string(buf);
  }

  std::filesystem::path DefaultStorePathLocked() {
    const std::string master_addr =
        GetEnv("MASTER_ADDR").empty() ? "localhost" : GetEnv("MASTER_ADDR");
    const std::string master_port =
        GetEnv("MASTER_PORT").empty() ? "unknown" : GetEnv("MASTER_PORT");
    const std::string job_id = GetEnv("EXPERTEP_TENT_JOB_ID");
    std::string name = "expertep_tent_" + SanitizePathPart(master_addr) + "_" +
        SanitizePathPart(master_port) + "_" + std::to_string(world_size_);
    if (!job_id.empty()) {
      name += "_" + SanitizePathPart(job_id);
    }
    return std::filesystem::path("/tmp") / name;
  }

  std::filesystem::path StorePathLocked() {
    const std::string env_path = GetEnv("EXPERTEP_TENT_STORE");
    if (!env_path.empty()) {
      return std::filesystem::path(env_path);
    }
    return DefaultStorePathLocked();
  }

  void WriteLocalSegmentFileLocked(
      const std::filesystem::path& store,
      const std::string& local_segment) {
    std::filesystem::create_directories(store);
    const auto final_path =
        store / ("rank_" + std::to_string(rank_) + ".segment");
    const auto tmp_path =
        store / ("rank_" + std::to_string(rank_) + ".segment." +
                 std::to_string(getpid()) + ".tmp");
    {
      std::ofstream out(tmp_path);
      if (!out) {
        throw std::runtime_error("failed to write TENT segment bootstrap file");
      }
      out << local_segment << "\n";
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
      throw std::runtime_error(
          "failed to publish TENT segment bootstrap file: " + ec.message());
    }
  }

  std::string ReadSegmentFileLocked(
      const std::filesystem::path& store,
      int rank) {
    const auto path = store / ("rank_" + std::to_string(rank) + ".segment");
    std::ifstream in(path);
    std::string segment;
    if (in && std::getline(in, segment) && !segment.empty()) {
      return segment;
    }
    return std::string();
  }

  void BootstrapSegmentsLocked() {
    if (!segment_names_.empty()) {
      return;
    }

    const std::string segment_env = GetEnv("EXPERTEP_TENT_SEGMENTS");
    if (!segment_env.empty()) {
      segment_names_ = SplitSegments(segment_env);
      if (static_cast<int>(segment_names_.size()) != world_size_) {
        throw std::invalid_argument(
            "EXPERTEP_TENT_SEGMENTS count must equal world_size");
      }
      return;
    }

    const std::string local_segment = LocalSegmentNameLocked();
    const std::filesystem::path store = StorePathLocked();
    WriteLocalSegmentFileLocked(store, local_segment);

    segment_names_.assign(world_size_, std::string());
    const uint64_t timeout_ms =
        ParseUintEnv("EXPERTEP_TENT_BOOTSTRAP_TIMEOUT_MS", 30000);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeout_ms);

    while (true) {
      bool complete = true;
      for (int peer = 0; peer < world_size_; ++peer) {
        if (segment_names_[peer].empty()) {
          segment_names_[peer] = ReadSegmentFileLocked(store, peer);
        }
        complete = complete && !segment_names_[peer].empty();
      }
      if (complete) {
        return;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        throw std::runtime_error(
            "timed out waiting for TENT segment bootstrap files under " +
            store.string());
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

  tent_segment_id_t OpenRemoteSegmentLocked(int peer_rank) {
    if (peer_rank == rank_) {
      return LOCAL_SEGMENT_ID;
    }
    const auto it = segment_handles_.find(peer_rank);
    if (it != segment_handles_.end()) {
      return it->second;
    }
    if (peer_rank < 0 || peer_rank >= world_size_) {
      throw std::invalid_argument("TENT peer rank out of range");
    }
    tent_segment_id_t handle = 0;
    CheckTent(
        tent_open_segment(engine_, &handle, segment_names_[peer_rank].c_str()),
        "tent_open_segment");
    segment_handles_.emplace(peer_rank, handle);
    return handle;
  }

  const std::vector<RemoteBuffer>& RemoteBuffersLocked(int peer_rank) {
    const auto existing = remote_buffers_.find(peer_rank);
    if (existing != remote_buffers_.end()) {
      return existing->second;
    }

    const tent_segment_id_t handle = OpenRemoteSegmentLocked(peer_rank);
    tent_segment_info_t info{};
    CheckTent(tent_get_segment_info(engine_, handle, &info), "tent_get_segment_info");
    std::vector<RemoteBuffer> buffers;
    buffers.reserve(static_cast<size_t>(std::max(info.num_buffers, 0)));
    for (int i = 0; i < info.num_buffers; ++i) {
      buffers.push_back(RemoteBuffer{
          .base = info.buffers[i].base,
          .length = info.buffers[i].length,
      });
    }
    tent_free_segment_info(&info);
    auto [it, _] = remote_buffers_.emplace(peer_rank, std::move(buffers));
    return it->second;
  }

  uint64_t RemoteTargetOffsetLocked(const ResolvedRebalanceMove& move) {
    const auto& buffers = RemoteBuffersLocked(move.dst_rank);
    if (move.dst_buffer_id == 0 || move.dst_buffer_id > buffers.size()) {
      throw std::out_of_range(
          "TENT remote buffer id is not present in peer segment info");
    }
    const RemoteBuffer& remote = buffers[move.dst_buffer_id - 1];
    if (move.dst_offset > remote.length ||
        move.nbytes > remote.length - move.dst_offset) {
      throw std::out_of_range("TENT remote target range out of bounds");
    }
    return remote.base + static_cast<uint64_t>(move.dst_offset);
  }

  void WaitBatchLocked(tent_batch_id_t batch_id) {
    const uint64_t timeout_ms =
        ParseUintEnv("EXPERTEP_TENT_TRANSFER_TIMEOUT_MS", 30000);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeout_ms);

    while (true) {
      tent_status_t status{};
      CheckTent(
          tent_overall_status(engine_, batch_id, &status),
          "tent_overall_status");
      if (status.status == STATUS_COMPLETED) {
        return;
      }
      if (status.status == STATUS_FAILED || status.status == STATUS_INVALID ||
          status.status == STATUS_CANCELED || status.status == STATUS_TIMEOUT) {
        throw std::runtime_error(
            "TENT batch reached terminal failure status " +
            std::to_string(status.status));
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        throw std::runtime_error("timed out waiting for TENT batch completion");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  static bool ParseReadyMessage(
      const std::string& msg,
      uint64_t* epoch,
      int* src_rank,
      int* dst_rank) {
    std::stringstream ss(msg);
    std::string field;
    std::vector<std::string> fields;
    while (std::getline(ss, field, ':')) {
      fields.push_back(field);
    }
    if (fields.size() != 3) {
      return false;
    }
    try {
      *epoch = std::stoull(fields[0]);
      *src_rank = std::stoi(fields[1]);
      *dst_rank = std::stoi(fields[2]);
    } catch (const std::exception&) {
      return false;
    }
    return true;
  }

  bool ConsumeReadyMessage(
      int rank,
      uint64_t epoch,
      const std::unordered_set<int>& expected_sources,
      std::unordered_set<int>* seen_sources,
      const std::string& name,
      const std::string& msg) {
    if (name != kNotifyName) {
      return false;
    }
    uint64_t msg_epoch = 0;
    int src_rank = -1;
    int dst_rank = -1;
    if (!ParseReadyMessage(msg, &msg_epoch, &src_rank, &dst_rank)) {
      return false;
    }
    if (msg_epoch == epoch && dst_rank == rank &&
        expected_sources.count(src_rank) > 0) {
      seen_sources->insert(src_rank);
      return true;
    }
    return false;
  }

  void DrainNotificationsLocked(
      int rank,
      uint64_t epoch,
      const std::unordered_set<int>& expected_sources,
      std::unordered_set<int>* seen_sources) {
    std::vector<std::pair<std::string, std::string>> still_pending;
    still_pending.reserve(pending_notifications_.size());
    for (const auto& msg : pending_notifications_) {
      if (!ConsumeReadyMessage(
              rank,
              epoch,
              expected_sources,
              seen_sources,
              kNotifyName,
              msg)) {
        still_pending.emplace_back(kNotifyName, msg);
      }
    }
    pending_notifications_.clear();
    for (const auto& [name, msg] : still_pending) {
      (void)name;
      pending_notifications_.push_back(msg);
    }

    tent_notifi_info info{};
    CheckTent(tent_recv_notifs(engine_, &info), "tent_recv_notifs");
    for (int i = 0; i < info.num_records; ++i) {
      const std::string name(info.records[i].name);
      const std::string msg(info.records[i].msg);
      if (!ConsumeReadyMessage(
              rank, epoch, expected_sources, seen_sources, name, msg)) {
        if (name == kNotifyName) {
          pending_notifications_.push_back(msg);
        }
      }
    }
    tent_free_notifs(&info);
  }

  void SendReadyNotificationLocked(int dst_rank, uint64_t epoch) {
    const tent_segment_id_t handle = OpenRemoteSegmentLocked(dst_rank);
    const std::string msg = std::to_string(epoch) + ":" +
        std::to_string(rank_) + ":" + std::to_string(dst_rank);
    CheckTent(
        tent_send_notifs(engine_, handle, kNotifyName, msg.c_str()),
        "tent_send_notifs");
  }

  void WaitIncomingNotificationsLocked(
      int rank,
      uint64_t epoch,
      const std::unordered_set<int>& expected_sources) {
    if (expected_sources.empty()) {
      return;
    }

    std::unordered_set<int> seen_sources;
    const uint64_t timeout_ms =
        ParseUintEnv("EXPERTEP_TENT_NOTIFY_TIMEOUT_MS", 30000);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeout_ms);

    while (seen_sources.size() < expected_sources.size()) {
      DrainNotificationsLocked(rank, epoch, expected_sources, &seen_sources);
      if (seen_sources.size() >= expected_sources.size()) {
        return;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        throw std::runtime_error(
            "timed out waiting for TENT ready notifications");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  std::mutex mutex_;
  tent_engine_t engine_ = nullptr;
  int rank_ = -1;
  int world_size_ = 0;
  uint64_t next_epoch_ = 1;
  std::unordered_map<uint64_t, RegisteredBuffer> registered_buffers_;
  std::vector<std::string> segment_names_;
  std::unordered_map<int, tent_segment_id_t> segment_handles_;
  std::unordered_map<int, std::vector<RemoteBuffer>> remote_buffers_;
  std::vector<std::string> pending_notifications_;
};

#endif  // EXPERTEP_USE_TENT

}  // namespace

void RegisterBuffer(uint64_t buffer_id, void* ptr, size_t nbytes) {
#ifdef EXPERTEP_USE_TENT
  TentContext::Instance().RegisterBuffer(buffer_id, ptr, nbytes);
#else
  (void)buffer_id;
  (void)ptr;
  (void)nbytes;
#endif
}

void UnregisterBuffer(uint64_t buffer_id) {
#ifdef EXPERTEP_USE_TENT
  TentContext::Instance().UnregisterBuffer(buffer_id);
#else
  (void)buffer_id;
#endif
}

EventHandle Rebalance(
    int rank,
    int world_size,
    const std::vector<ResolvedRebalanceMove>& moves,
    cudaStream_t stream) {
#ifdef EXPERTEP_USE_TENT
  return TentContext::Instance().Rebalance(rank, world_size, moves, stream);
#else
  (void)rank;
  (void)world_size;
  (void)moves;
  (void)stream;
  throw std::runtime_error(
      "method=tent is registered as a backend option, but this ExpertEP build "
      "was not linked with Mooncake TENT");
#endif
}

EventHandle Accept(
    const std::vector<ResolvedLocalCopy>& copies,
    cudaStream_t stream) {
  cudaEvent_t start_event = nullptr;
  cudaEvent_t done_event = nullptr;
  RecordEventPair(stream, &start_event, &done_event, "tent accept");

  for (const auto& copy : copies) {
    if (copy.src_ptr == nullptr || copy.dst_ptr == nullptr || copy.nbytes == 0) {
      throw std::invalid_argument("invalid TENT accept copy");
    }
    CheckCuda(
        cudaMemcpyAsync(
            copy.dst_ptr,
            copy.src_ptr,
            copy.nbytes,
            cudaMemcpyDeviceToDevice,
            stream),
        "cudaMemcpyAsync(tent accept)");
  }

  CheckCuda(
      cudaEventRecord(done_event, stream),
      "cudaEventRecord(tent accept done)");
  return EventHandle(start_event, done_event);
}

}  // namespace expertep::tent_backend
