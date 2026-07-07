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
3. Call `buffer.Sync(...)` to make the runtime available.
4. Register or allocate expert/tmp buffers once.
5. During EPLB, submit expert move descriptors.
6. Use returned events/handles to overlap communication with forward.

## Expert-Oriented API

ExpertEP does not expose a generic byte transport API to EPLB. It exposes expert
rebalance operations.

### Register Long-Lived Buffers

```cpp
uint64_t RegisterExpertBuffer(void* ptr, size_t nbytes, ExpertBufferRole role);
uint64_t RegisterTmpBuffer(void* ptr, size_t nbytes);
```

For NVSHMEM direct writes, destination buffers must be allocated from or
registered with the ExpertEP runtime. Registration should happen once at model
initialization, not every rebalance.

### Runtime Calls

The public runtime interface has only two actions:

```cpp
auto event = buffer.Rebalance(
    expert_moves,
    zero_copy,
    previous_event,
    async);

auto accept_event = buffer.Accept(
    accept_moves,
    event,
    async);
```

`Rebalance` starts communication. `Accept` verifies completion and performs the
local commit work needed after communication.

`Rebalance` launches on the `Buffer` communication stream. `Accept` launches on
the current CUDA stream, matching DeepEP's style. Dependencies are expressed by
passing the previous `EventHandle`.

The `zero_copy` boolean selects the destination contract:

- `zero_copy=false`: `moves[*].dst_buffer_id` must be a tmp buffer.
- `zero_copy=true`: `moves[*].dst_buffer_id` must be a redundant or inactive
  expert buffer.

The C++/CUDA implementation can still have separate internal functions:

```cpp
RebalanceToTmp(...);
RebalanceDirect(...);
```

but SGLang/EPLB should only call `Rebalance(..., zero_copy, ...)`.

### `Rebalance` Input

`expert_moves` is a contiguous `torch.int64` tensor with shape `[N, 13]`.
Each row describes where communication should write:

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

For `zero_copy=false`, `dst_buffer_id` is the receiving rank's tmp buffer. This
can overlap with forward because active expert storage is not mutated.

For `zero_copy=true`, `dst_buffer_id` is the receiving rank's redundant or
inactive expert buffer. After the handle completes, EPLB can switch metadata.

Directly overwriting active expert storage is only valid if forward is fully
stopped at a safe boundary, so it is not the overlapped path.

### `Accept` Input

`accept_moves` is a contiguous `torch.int64` tensor with shape `[M, 10]`.
Each row describes local completion work after communication:

```text
col 0: layer_id
col 1: expert_id
col 2: tensor_kind
col 3: src_buffer_id
col 4: dst_expert_buffer_id
col 5: src_offset_bytes
col 6: dst_offset_bytes
col 7: nbytes
col 8: flags
col 9: reserved0
```

For tmp-buffer mode, `Accept` waits on the communication event and copies:

```text
tmp buffer -> real expert buffer
```

For zero-copy mode, `Accept` usually only waits on the communication event and
may receive an empty `accepts` list. EPLB then commits metadata outside
ExpertEP. If a local copy is still needed for a non-overlapped direct variant,
the same `AcceptMove` structure can express it.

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
redundant-slot or tmp-buffer destination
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
`Rebalance` posts `put+signal` work, while `Accept` waits for the matching
signals and optionally commits tmp-buffer data into the active expert buffer.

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

Both tests initialize NVSHMEM, allocate symmetric tmp/signal buffers, run a
cross-rank ring of `Rebalance(..., zero_copy=false)` followed by `Accept(...)`,
and verify that `w13`/`w2` expert rows arrived correctly.
