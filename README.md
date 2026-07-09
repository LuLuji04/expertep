# ExpertEP

ExpertEP is an expert-rebalance communication library, following the same
overall style as DeepEP:

- one `Buffer` object owns runtime state, communication buffers, streams, and
  transport setup;
- Python/SGLang calls high-level expert rebalance APIs;
- C++/CUDA/NVSHMEM handles the communication details internally;
- callers do not construct a generic transport plan.

Unlike DeepEP token dispatch/combine, ExpertEP moves expert-weight buffers for
EPLB rebalance.

## Runtime Flow

The intended flow mirrors DeepEP's `Buffer` lifecycle.

1. Construct `expertep::Buffer(rank, world_size, ...)`.
2. Gather local IPC/NVSHMEM handles through the outer distributed group.
3. Register or allocate expert buffers once.
4. During EPLB, pass one layer's expert tensors and old/new placement maps.
5. Use returned events/handles to overlap communication with forward.

## Expert-Oriented API

ExpertEP does not expose a generic byte transport API to EPLB. It exposes expert
rebalance operations.

### Register Long-Lived Buffers

```cpp
uint64_t RegisterExpertBuffer(void* ptr, size_t nbytes, ExpertBufferRole role);
uint64_t RegisterRecvBuffer(void* ptr, size_t nbytes);
```

High-level EPLB calls do not pass recv buffers. `Buffer` owns internal recv
buffers and initializes them from the first `expert_weights` layout it sees. The
NVSHMEM path allocates these buffers with `nvshmem_malloc`; other backends use
CUDA tensors. If the expert tensor count, shape, dtype, device, or backend
allocator changes, create a new `Buffer`.

### Runtime Calls

The public runtime interface has only two actions:

```cpp
auto event = buffer.rebalance(
    expert_weights,
    old_physical_to_logical_map,
    new_physical_to_logical_map,
    config,
    previous_event,
    async);

buffer.accept(
    expert_weights,
    config,
    event);
```

`rebalance` starts communication into the internal recv buffers. `accept` waits
for completion and commits the recv-buffer contents back into `expert_weights`.

`rebalance` launches on the `Buffer` communication stream. `accept` launches on
the current CUDA stream, matching DeepEP's style. Dependencies are expressed by
passing the previous `EventHandle`.

SGLang/EPLB should not construct or pass temp buffers for the high-level path.

### Internal Move Descriptor

Internally, ExpertEP lowers placement maps to a contiguous `torch.int64` tensor
with shape `[N, 13]`. Each row describes where communication should write:

```text
col 0:  src_rank
col 1:  dst_rank
col 2:  layer_id
col 3:  expert_id
col 4:  tensor_kind
col 5:  src_expert_buffer_id
col 6:  dst_buffer_id
col 7:  src_offset_bytes
col 8:  dst_offset_bytes
col 9:  nbytes
col 10: flags
col 11: reserved0
col 12: reserved1
```

`dst_buffer_id` refers to the receiving rank's internal recv buffer.

One logical expert can emit multiple rows, for example `w13`, `w2`, and
optional quant metadata. The backend sorts by
`dst_rank/layer_id/expert_id/tensor_kind` where ordering matters.

Runtime config is owned by `Buffer` and can be updated through tuning APIs.
Timing/stat counters should be queried from the buffer or returned handle, not
passed as hot-path arguments.

## Finding The Fastest Method

Follow DeepEP's config/tuning style rather than hard-coding one transport.

Candidate methods:

- host-side NVSHMEM put per coalesced move;
- device-side descriptor kernel issuing NVSHMEM puts;
- intranode CUDA peer copy through IPC/fabric-opened memory;
- optional NCCL P2P fallback.

The tuner should benchmark representative EPLB shapes:

```text
num destination ranks
moves per rank
bytes per rank
move size histogram
intranode/internode split
recv-buffer destination size
```

Cache the best `Config` by shape bucket:

```cpp
struct Config {
  std::string method;
  size_t coalesce_threshold_bytes;
  size_t wave_bytes;
  int num_sms;
};
```

This is analogous to DeepEP's dispatch/combine config selection, but the shape
key is expert-weight move shape rather than token dispatch shape.

## Current Layout

```text
include/expertep.hpp           # public C++ API
csrc/expertep.cpp              # API skeleton and validation
python/__init__.py             # Python entry point
test/test_intranode.py         # single-node multi-GPU rebalance test
test/test_internode.py         # multi-node rebalance test entry
```

The current C++ implementation has a descriptor-driven NVSHMEM device path:
`rebalance` posts `put+signal` work into internal recv buffers, while `accept`
waits for the matching signals and commits recv-buffer data into the active
expert buffer.

Run the single-node test from this directory with:

```bash
python test/test_intranode.py --num-processes 8
```

Run the single-node test with shapes inferred from a DeepSeek-V2-Lite model
config and DeepEP-style warmup/test counts:

```bash
python test/test_intranode.py \
  --num-processes 8 \
  --model-path /export/models/DeepSeek-V2-Lite \
  --num-warmups 50 \
  --num-tests 50
```

Run the multi-node entry with DeepEP-style node environment variables:

```bash
# node 0
WORLD_SIZE=2 RANK=0 MASTER_ADDR=<node0-ip> MASTER_PORT=8361 \
  python test/test_internode.py --num-processes 8

# node 1
WORLD_SIZE=2 RANK=1 MASTER_ADDR=<node0-ip> MASTER_PORT=8361 \
  python test/test_internode.py --num-processes 8
```

Both tests initialize NVSHMEM when needed, run correctness stress before timing,
then run a cross-rank ring benchmark with `rebalance(...)` followed by
`accept(...)` and verify that `w13`/`w2` expert rows arrived correctly.
