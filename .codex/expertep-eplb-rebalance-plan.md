# ExpertEP EPLB Rebalance Plan

## Summary

ExpertEP exposes a high-level tmp-buffer EPLB API so SGLang can pass one
layer's expert weights plus old/new physical-to-logical maps. ExpertEP builds
the movement plan internally and keeps the descriptor API as a raw backend/debug
interface.

## Public API

- `Buffer::rebalance(expert_weights, tmp_expert_weights, old_map, new_map, config, previous_event, async)`
  writes the target distribution into `tmp_expert_weights`.
- `Buffer::accept(expert_weights, tmp_expert_weights, config, previous_event, async)`
  commits tmp-buffer results into the real expert weights.
- `old_map` and `new_map` are single-layer int64 maps with
  `world_size * num_local_physical_experts` entries.
- Existing descriptor APIs remain as raw `Rebalance/Accept` paths for tests and
  lower-level backends.

## Implementation Path

- First version uses tmp-buffer mode only.
- The C++ planner builds a global move descriptor from old/new maps on every
  rank. Source selection prefers same-rank copies, then the first remote source.
- The high-level transport backend lives in `csrc/expert_intra.cu` and implements
  intranode tmp-buffer post/wait kernels.
- The intranode backend uses NVSHMEM one-sided writes into symmetric tmp buffers.
  This avoids unsafe cross-process CUDA pointer use until IPC handle exchange
  exists.
- Signal buffers are allocated automatically for the high-level API unless the
  caller already registered a large enough signal buffer.
- Future topology-aware transports should plug in below the planner:
  `LocalCopy`, `CudaPeer/IPC`, `Nvshmem`, `Nccl`, and later `Mooncake/TENT`.

## Tests

- Keep descriptor API tests as the raw backend correctness baseline.
- Add high-level API correctness to the existing multi-process test:
  rebalance tmp buffers from old/new maps, accept into real weights, and compare
  both against the NCCL reference.
- Validate with DeepSeek-V2-Lite shape:
  `python test/test_intranode.py --num-processes 8 --model-path /export/models/DeepSeek-V2-Lite --num-warmups 50 --num-tests 50`.
