from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_SPEC = importlib.util.spec_from_file_location(
    "expertep", os.path.join(_ROOT, "python", "__init__.py")
)
assert _SPEC is not None and _SPEC.loader is not None
expertep = importlib.util.module_from_spec(_SPEC)
sys.modules["expertep"] = expertep
_SPEC.loader.exec_module(expertep)


def require_extension() -> None:
    if not hasattr(expertep, "ExpertBufferRole") or expertep.ExpertBufferRole is None:
        raise RuntimeError(
            "expertep_cpp is not built. Run `python setup.py build_ext --inplace`."
        )


def init_dist(
    local_rank: int,
    num_local_ranks: int,
    *,
    num_nodes: int,
    node_rank: int,
    master_addr: str,
    master_port: int,
) -> tuple[int, int, dist.ProcessGroup]:
    torch.cuda.set_device(local_rank)
    global_rank = node_rank * num_local_ranks + local_rank
    world_size = num_nodes * num_local_ranks
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(global_rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    params = {
        "backend": "gloo",
        "init_method": f"tcp://{master_addr}:{master_port}",
        "world_size": world_size,
        "rank": global_rank,
        "timeout": timedelta(seconds=120),
    }
    dist.init_process_group(**params)
    group = dist.new_group(list(range(world_size)), backend="gloo")
    return global_rank, world_size, group


def init_nvshmem(rank: int, world_size: int, group: dist.ProcessGroup) -> None:
    os.environ.setdefault("NVSHMEM_DISABLE_P2P", "0")
    os.environ.setdefault("NVSHMEM_DISABLE_NVLS", "1")
    root_unique_id = expertep.get_nvshmem_unique_id() if rank == 0 else None
    unique_ids = [root_unique_id]
    dist.broadcast_object_list(unique_ids, src=0, group=group)
    expertep.init_nvshmem(unique_ids[0], rank, world_size)
    dist.barrier(group=group)


def init_nccl(rank: int, world_size: int, group: dist.ProcessGroup) -> None:
    root_unique_id = expertep.get_nccl_unique_id() if rank == 0 else None
    unique_ids = [root_unique_id]
    dist.broadcast_object_list(unique_ids, src=0, group=group)
    expertep.init_nccl(unique_ids[0], rank, world_size)
    dist.barrier(group=group)


def parse_backend_list(value: str | None) -> list[str]:
    if value is None:
        value = "nvshmem,nccl"
    allowed = {
        "auto",
        "nvshmem",
        "nvshmem_tmp",
        "intranode",
        "intranode_tmp",
        "nccl",
        "tent",
        "mooncake",
        "mooncake_tent",
    }
    backends: list[str] = []
    for item in value.split(","):
        backend = item.strip().lower()
        if not backend:
            continue
        if backend not in allowed:
            raise ValueError(
                f"unsupported backend {backend!r}; expected one of {sorted(allowed)}"
            )
        if backend not in backends:
            backends.append(backend)
    if not backends:
        raise ValueError("at least one backend must be selected")
    return backends


def parse_pattern_list(value: str | None) -> list[str]:
    if value is None:
        value = "all_to_all,random"
    aliases = {
        "all-to-all": "all_to_all",
        "all2all": "all_to_all",
        "a2a": "all_to_all",
    }
    allowed = {"ring", "all_to_all", "random"}
    patterns: list[str] = []
    for item in value.split(","):
        pattern = item.strip().lower()
        if not pattern:
            continue
        pattern = aliases.get(pattern, pattern)
        if pattern not in allowed:
            raise ValueError(
                f"unsupported pattern {pattern!r}; expected one of {sorted(allowed)}"
            )
        if pattern not in patterns:
            patterns.append(pattern)
    return patterns


def backend_uses_nvshmem(backend: str) -> bool:
    return backend in {
        "auto",
        "nvshmem",
        "nvshmem_tmp",
        "intranode",
        "intranode_tmp",
    }


def backend_needs_nvshmem(backend: str) -> bool:
    return backend_uses_nvshmem(backend)


def backend_needs_nccl(backend: str) -> bool:
    return backend == "nccl"


NCCL_SEND_RECV_KERNEL = "ncclDevKernel_SendRecv"
BACKEND_KERNEL_FILTERS = {
    "auto": ("TmpPostKernel", "TmpSignalKernel", "TmpWaitKernel"),
    "nvshmem": ("TmpPostKernel", "TmpSignalKernel", "TmpWaitKernel"),
    "nvshmem_tmp": ("TmpPostKernel", "TmpSignalKernel", "TmpWaitKernel"),
    "intranode": ("TmpPostKernel", "TmpSignalKernel", "TmpWaitKernel"),
    "intranode_tmp": ("TmpPostKernel", "TmpSignalKernel", "TmpWaitKernel"),
    "nccl": (NCCL_SEND_RECV_KERNEL,),
    "tent": ("tent", "mooncake"),
    "mooncake": ("tent", "mooncake"),
    "mooncake_tent": ("tent", "mooncake"),
}
_PROFILE_WARNED_LABELS: set[str] = set()

TIMING_CSV_FIELDS = [
    "timestamp",
    "backend",
    "pattern",
    "world_size",
    "rank",
    "scope",
    "sample_index",
    "metric",
    "kernel_filter",
    "stat",
    "latency_ms",
]


def init_timing_csv(csv_path: str | None) -> None:
    if not csv_path:
        return
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_CSV_FIELDS)
        writer.writeheader()


def kernel_filters_for_backend(backend: str) -> tuple[str, ...]:
    return BACKEND_KERNEL_FILTERS.get(backend, ())


def kernel_filter_label(kernel_filters: tuple[str, ...]) -> str:
    return "|".join(kernel_filters) if kernel_filters else "none"


def nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


@dataclass(frozen=True)
class ExpertTensorSpec:
    name: str
    tail_shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class RebalanceShape:
    source: str
    num_local_physical_experts: int
    tensor_specs: tuple[ExpertTensorSpec, ...]


def torch_dtype_from_config(value: str | None) -> torch.dtype:
    if value in (None, "bfloat16", "bf16", "torch.bfloat16"):
        return torch.bfloat16
    if value in ("float16", "fp16", "torch.float16"):
        return torch.float16
    if value in ("float32", "fp32", "torch.float32"):
        return torch.float32
    raise ValueError(f"unsupported model torch_dtype: {value}")


def load_model_shape(
    model_path: str,
    *,
    world_size: int,
    num_local_physical_experts: int | None,
) -> RebalanceShape:
    config_path = Path(model_path) / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    hidden_size = int(config["hidden_size"])
    moe_intermediate_size = int(config["moe_intermediate_size"])
    num_routed_experts = int(config["n_routed_experts"])
    dtype = torch_dtype_from_config(config.get("torch_dtype"))

    if num_local_physical_experts is None:
        if num_routed_experts % world_size != 0:
            raise RuntimeError(
                "n_routed_experts must divide world_size when "
                "--num-local-physical-experts is omitted"
            )
        num_local_physical_experts = num_routed_experts // world_size

    return RebalanceShape(
        source=(
            f"{config_path} "
            f"(hidden={hidden_size}, moe_intermediate={moe_intermediate_size}, "
            f"n_routed_experts={num_routed_experts}, dtype={dtype})"
        ),
        num_local_physical_experts=num_local_physical_experts,
        tensor_specs=(
            ExpertTensorSpec(
                "w13",
                (2 * moe_intermediate_size, hidden_size),
                dtype,
            ),
            ExpertTensorSpec(
                "w2",
                (hidden_size, moe_intermediate_size),
                dtype,
            ),
        ),
    )


def make_toy_shape(num_local_physical_experts: int | None) -> RebalanceShape:
    if num_local_physical_experts is None:
        num_local_physical_experts = 4
    return RebalanceShape(
        source="toy",
        num_local_physical_experts=num_local_physical_experts,
        tensor_specs=(
            ExpertTensorSpec("w13", (2, 3), torch.float32),
            ExpertTensorSpec("w2", (3, 2), torch.float32),
        ),
    )


def resolve_rebalance_shape(
    *,
    model_path: str | None,
    world_size: int,
    num_local_physical_experts: int | None,
) -> RebalanceShape:
    if model_path:
        return load_model_shape(
            model_path,
            world_size=world_size,
            num_local_physical_experts=num_local_physical_experts,
        )
    return make_toy_shape(num_local_physical_experts)


def make_expert_weight(
    logical_ids: torch.Tensor,
    spec: ExpertTensorSpec,
    tensor_kind: int,
) -> torch.Tensor:
    shape = (int(logical_ids.numel()), *spec.tail_shape)
    tensor = torch.empty(shape, device=logical_ids.device, dtype=spec.dtype)
    ids = logical_ids.detach().cpu().tolist()
    for row, logical_id in enumerate(ids):
        value = float(logical_id) + float(tensor_kind) / 8.0
        tensor[row].fill_(value)
    return tensor.contiguous()


def make_expert_weights(
    logical_ids: torch.Tensor,
    tensor_specs: tuple[ExpertTensorSpec, ...],
) -> list[torch.Tensor]:
    return [
        make_expert_weight(logical_ids, spec, tensor_kind)
        for tensor_kind, spec in enumerate(tensor_specs)
    ]


def assert_matches_formula(
    tensors: list[torch.Tensor],
    logical_ids: torch.Tensor,
    tensor_specs: tuple[ExpertTensorSpec, ...],
) -> None:
    for tensor_kind, (actual, spec) in enumerate(
        zip(tensors, tensor_specs, strict=True)
    ):
        expected = make_expert_weight(logical_ids, spec, tensor_kind)
        torch.testing.assert_close(actual, expected)


def build_rebalance_maps(
    *,
    pattern: str,
    world_size: int,
    num_local_physical_experts: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    num_physical_experts = world_size * num_local_physical_experts
    old_map = list(range(num_physical_experts))

    if pattern == "ring":
        new_map = [
            ((dst_rank - 1) % world_size) * num_local_physical_experts + local_idx
            for dst_rank in range(world_size)
            for local_idx in range(num_local_physical_experts)
        ]
    elif pattern == "all_to_all":
        new_map = [-1] * num_physical_experts
        next_dst_local = [0] * world_size
        for src_rank in range(world_size):
            for src_local in range(num_local_physical_experts):
                if world_size == 1:
                    dst_rank = 0
                else:
                    shift = ((src_local + seed) % (world_size - 1)) + 1
                    dst_rank = (src_rank + shift) % world_size
                dst_local = next_dst_local[dst_rank]
                next_dst_local[dst_rank] += 1
                new_map[dst_rank * num_local_physical_experts + dst_local] = (
                    src_rank * num_local_physical_experts + src_local
                )
        if any(logical_id < 0 for logical_id in new_map):
            raise RuntimeError(f"invalid all_to_all map: {new_map}")
    elif pattern == "random":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        new_map = torch.randperm(
            num_physical_experts, generator=generator, device="cpu"
        ).tolist()
        if num_physical_experts > 1 and new_map == old_map:
            new_map = new_map[1:] + new_map[:1]
    else:
        raise ValueError(f"unsupported rebalance pattern: {pattern}")

    return old_map, new_map


def chunk_index_from_element_index(
    num_elements: int,
    num_chunks: int,
    element_index: int,
) -> int:
    if (
        num_elements <= 0
        or num_chunks <= 0
        or element_index < 0
        or element_index >= num_elements
    ):
        raise RuntimeError("invalid chunk mapping")
    short_chunk_size = num_elements // num_chunks
    num_long_chunks = num_elements % num_chunks
    num_elements_for_long_chunks = num_long_chunks * (short_chunk_size + 1)
    if element_index < num_elements_for_long_chunks:
        return element_index // (short_chunk_size + 1)
    if short_chunk_size == 0:
        raise RuntimeError("invalid sparse chunk mapping")
    return num_long_chunks + (
        (element_index - num_elements_for_long_chunks) // short_chunk_size
    )


def chunk_value_from_element_value(
    chunk_values: list[int],
    element_values: list[int],
    element_value: int,
) -> int:
    element_index = element_values.index(element_value)
    chunk_index = chunk_index_from_element_index(
        len(element_values),
        len(chunk_values),
        element_index,
    )
    return chunk_values[chunk_index]


def deduplicate_ordered(values: list[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def first_source_slot_on_rank(
    old_map: list[int],
    *,
    num_local_physical_experts: int,
    logical_id: int,
    src_rank: int,
) -> int:
    begin = src_rank * num_local_physical_experts
    end = begin + num_local_physical_experts
    for src_slot in range(begin, end):
        if old_map[src_slot] == logical_id:
            return src_slot
    raise RuntimeError("source rank does not hold logical expert")


def choose_source_slot(
    old_map: list[int],
    new_map: list[int],
    *,
    num_local_physical_experts: int,
    num_gpus_per_node: int,
    logical_id: int,
    dst_rank: int,
) -> int:
    num_physical_experts = len(old_map)
    begin = dst_rank * num_local_physical_experts
    end = begin + num_local_physical_experts
    for src_slot in range(begin, end):
        if old_map[src_slot] == logical_id:
            return src_slot

    source_ranks = deduplicate_ordered(
        [
            src_slot // num_local_physical_experts
            for src_slot, old_logical_id in enumerate(old_map)
            if old_logical_id == logical_id
        ]
    )
    if not source_ranks:
        raise RuntimeError("new map references a missing logical expert")

    dst_node = dst_rank // num_gpus_per_node
    source_nodes = deduplicate_ordered(
        [src_rank // num_gpus_per_node for src_rank in source_ranks]
    )
    same_node_source_ranks = [
        src_rank
        for src_rank in source_ranks
        if src_rank // num_gpus_per_node == dst_node
    ]
    need_comm_dst_ranks = deduplicate_ordered(
        [
            dst_slot // num_local_physical_experts
            for dst_slot in range(num_physical_experts)
            if new_map[dst_slot] == logical_id
            and dst_slot // num_local_physical_experts not in source_ranks
        ]
    )

    same_node_dst_ranks = [
        need_rank
        for need_rank in need_comm_dst_ranks
        if need_rank // num_gpus_per_node == dst_node
    ]
    if same_node_source_ranks and dst_rank in same_node_dst_ranks:
        chosen_src_rank = chunk_value_from_element_value(
            same_node_source_ranks,
            same_node_dst_ranks,
            dst_rank,
        )
        return first_source_slot_on_rank(
            old_map,
            num_local_physical_experts=num_local_physical_experts,
            logical_id=logical_id,
            src_rank=chosen_src_rank,
        )

    cross_node_dst_ranks = [
        need_rank
        for need_rank in need_comm_dst_ranks
        if need_rank // num_gpus_per_node not in source_nodes
    ]
    if dst_rank in cross_node_dst_ranks:
        chosen_src_rank = chunk_value_from_element_value(
            source_ranks,
            cross_node_dst_ranks,
            dst_rank,
        )
        return first_source_slot_on_rank(
            old_map,
            num_local_physical_experts=num_local_physical_experts,
            logical_id=logical_id,
            src_rank=chosen_src_rank,
        )

    return first_source_slot_on_rank(
        old_map,
        num_local_physical_experts=num_local_physical_experts,
        logical_id=logical_id,
        src_rank=source_ranks[0],
    )


def offset_map_for_layer(
    base_map: list[int],
    *,
    layer_id: int,
    num_physical_experts: int,
) -> list[int]:
    offset = layer_id * num_physical_experts
    return [logical_id + offset for logical_id in base_map]


def summarize(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    return sum(values) / len(values), min(values), max(values)


def all_rank_max(values: list[float], group: dist.ProcessGroup) -> list[float]:
    local = torch.tensor(values, device="cpu", dtype=torch.float64)
    dist.all_reduce(local, op=dist.ReduceOp.MAX, group=group)
    return local.tolist()


def _format_summary(name: str, summary: tuple[float, float, float]) -> str:
    avg, min_value, max_value = summary
    return (
        f"{name}_avg={avg:.3f} "
        f"{name}_min={min_value:.3f} "
        f"{name}_max={max_value:.3f}"
    )


def _format_kernel_summaries(
    kernel_stats: dict[str, tuple[float, float, float]],
) -> str:
    if not kernel_stats:
        return "kernels=none"
    items = []
    for kernel_filter, summary in kernel_stats.items():
        avg, min_value, max_value = summary
        items.append(
            f"{kernel_filter}:avg={avg:.3f}/min={min_value:.3f}/max={max_value:.3f}"
        )
    return "kernels={" + ", ".join(items) + "}"


def _summarize_kernel_samples(
    kernel_filters: tuple[str, ...],
    kernel_samples: list[dict[str, float]],
) -> dict[str, tuple[float, float, float]]:
    return {
        kernel_filter: summarize(
            [sample.get(kernel_filter, 0.0) for sample in kernel_samples]
        )
        for kernel_filter in kernel_filters
    }


def _format_timing_stats(stats: dict[str, object], prefix: str) -> str:
    parts = [
        prefix,
        f"backend={stats['backend']}",
        f"pattern={stats['pattern']}",
    ]
    for key, name in (
        ("e2e", "e2e"),
        ("rebalance_event", "rebalance_event"),
        ("accept_copy", "accept_copy"),
    ):
        summary = stats.get(key)
        if summary is not None:
            parts.append(_format_summary(name, summary))
    parts.append(
        _format_kernel_summaries(
            stats.get("kernel_stats", {})  # type: ignore[arg-type]
        )
    )
    return " ".join(parts)


def _max_summary(
    gathered_stats: list[dict[str, object]],
    key: str,
) -> tuple[float, float, float] | None:
    summaries = [
        stats[key]
        for stats in gathered_stats
        if stats.get(key) is not None
    ]
    if not summaries:
        return None
    return tuple(
        max(summary[index] for summary in summaries)  # type: ignore[index]
        for index in range(3)
    )


def _max_kernel_summaries(
    gathered_stats: list[dict[str, object]],
    kernel_filters: tuple[str, ...],
) -> dict[str, tuple[float, float, float]]:
    max_stats: dict[str, tuple[float, float, float]] = {}
    for kernel_filter in kernel_filters:
        summaries = []
        for stats in gathered_stats:
            kernel_stats = stats.get("kernel_stats", {})
            if isinstance(kernel_stats, dict) and kernel_filter in kernel_stats:
                summaries.append(kernel_stats[kernel_filter])
        if summaries:
            max_stats[kernel_filter] = tuple(
                max(summary[index] for summary in summaries)
                for index in range(3)
            )
    return max_stats


def _timing_samples(
    e2e_ms: list[float],
    rebalance_event_ms: list[float] | None,
    accept_copy_ms: list[float] | None,
    kernel_samples: list[dict[str, float]],
) -> list[dict[str, object]]:
    samples: list[dict[str, object]] = []
    for sample_index, e2e_value in enumerate(e2e_ms):
        sample: dict[str, object] = {
            "sample_index": sample_index,
            "e2e": e2e_value,
            "kernels": (
                kernel_samples[sample_index]
                if sample_index < len(kernel_samples)
                else {}
            ),
        }
        if (
            rebalance_event_ms is not None
            and sample_index < len(rebalance_event_ms)
        ):
            sample["rebalance_event"] = rebalance_event_ms[sample_index]
        if accept_copy_ms is not None and sample_index < len(accept_copy_ms):
            sample["accept_copy"] = accept_copy_ms[sample_index]
        samples.append(sample)
    return samples


def _csv_latency(value: object) -> str:
    return f"{float(value):.6f}"


def _append_timing_csv_rows(
    *,
    csv_path: str | None,
    timestamp: str,
    backend: str,
    pattern: str,
    world_size: int,
    complete_stats: list[dict[str, object]],
    all_ranks_max_stats: dict[str, object],
    kernel_filters: tuple[str, ...],
) -> None:
    if not csv_path:
        return

    rows: list[dict[str, object]] = []

    def add_row(
        *,
        rank_value: object,
        scope: str,
        sample_index: object,
        metric: str,
        kernel_filter: str,
        stat: str,
        latency_ms: object,
    ) -> None:
        rows.append(
            {
                "timestamp": timestamp,
                "backend": backend,
                "pattern": pattern,
                "world_size": world_size,
                "rank": rank_value,
                "scope": scope,
                "sample_index": sample_index,
                "metric": metric,
                "kernel_filter": kernel_filter,
                "stat": stat,
                "latency_ms": _csv_latency(latency_ms),
            }
        )

    for stats in complete_stats:
        rank_value = stats["rank"]
        for sample in stats.get("samples", []):  # type: ignore[union-attr]
            sample_index = sample["sample_index"]
            for metric in ("e2e", "rebalance_event", "accept_copy"):
                if metric in sample:
                    add_row(
                        rank_value=rank_value,
                        scope="rank",
                        sample_index=sample_index,
                        metric=metric,
                        kernel_filter="",
                        stat="sample",
                        latency_ms=sample[metric],
                    )
            kernels = sample.get("kernels", {})
            if isinstance(kernels, dict):
                for kernel_filter in kernel_filters:
                    add_row(
                        rank_value=rank_value,
                        scope="rank",
                        sample_index=sample_index,
                        metric="kernel",
                        kernel_filter=kernel_filter,
                        stat="sample",
                        latency_ms=kernels.get(kernel_filter, 0.0),
                    )

        for metric in ("e2e", "rebalance_event", "accept_copy"):
            summary = stats.get(metric)
            if summary is None:
                continue
            for stat_name, value in zip(("avg", "min", "max"), summary):
                add_row(
                    rank_value=rank_value,
                    scope="rank",
                    sample_index="",
                    metric=metric,
                    kernel_filter="",
                    stat=stat_name,
                    latency_ms=value,
                )
        kernel_stats = stats.get("kernel_stats", {})
        if isinstance(kernel_stats, dict):
            for kernel_filter, summary in kernel_stats.items():
                for stat_name, value in zip(("avg", "min", "max"), summary):
                    add_row(
                        rank_value=rank_value,
                        scope="rank",
                        sample_index="",
                        metric="kernel",
                        kernel_filter=str(kernel_filter),
                        stat=stat_name,
                        latency_ms=value,
                    )

    for metric in ("e2e", "rebalance_event", "accept_copy"):
        summary = all_ranks_max_stats.get(metric)
        if summary is None:
            continue
        for stat_name, value in zip(("avg", "min", "max"), summary):
            add_row(
                rank_value="",
                scope="all_ranks_max",
                sample_index="",
                metric=metric,
                kernel_filter="",
                stat=stat_name,
                latency_ms=value,
            )
    kernel_stats = all_ranks_max_stats.get("kernel_stats", {})
    if isinstance(kernel_stats, dict):
        for kernel_filter, summary in kernel_stats.items():
            for stat_name, value in zip(("avg", "min", "max"), summary):
                add_row(
                    rank_value="",
                    scope="all_ranks_max",
                    sample_index="",
                    metric="kernel",
                    kernel_filter=str(kernel_filter),
                    stat=stat_name,
                    latency_ms=value,
                )

    if not rows:
        return
    with Path(csv_path).open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_CSV_FIELDS)
        writer.writerows(rows)


def _warn_profile_once(rank: int, label: str, exc: BaseException) -> None:
    key = f"{rank}:{label}"
    if key in _PROFILE_WARNED_LABELS:
        return
    _PROFILE_WARNED_LABELS.add(key)
    print(
        f"[rank {rank}] kernel profiler unavailable for {label}: {exc}",
        flush=True,
    )


def _event_cuda_time_us(event: object) -> float:
    for attr in ("cuda_time_total", "device_time_total", "self_cuda_time_total"):
        value = getattr(event, attr, None)
        if value is not None:
            return float(value)
    return 0.0


def _event_name(event: object) -> str:
    return str(getattr(event, "key", getattr(event, "name", "")))


def _extract_kernel_ms_by_filter(
    prof: object,
    kernel_filters: tuple[str, ...],
) -> dict[str, float]:
    if not kernel_filters:
        return {}

    kernel_us = {kernel_filter: 0.0 for kernel_filter in kernel_filters}
    for event in prof.key_averages():
        name = _event_name(event)
        for kernel_filter in kernel_filters:
            if kernel_filter in name:
                kernel_us[kernel_filter] += _event_cuda_time_us(event)

    if all(value == 0.0 for value in kernel_us.values()):
        for event in prof.events():
            name = _event_name(event)
            for kernel_filter in kernel_filters:
                if kernel_filter in name:
                    kernel_us[kernel_filter] += _event_cuda_time_us(event)

    return {
        kernel_filter: value_us / 1000.0
        for kernel_filter, value_us in kernel_us.items()
    }


def run_with_kernel_profile(
    *,
    rank: int,
    label: str,
    kernel_filters: tuple[str, ...],
    op,
):
    if not kernel_filters:
        return op(), {}

    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception as exc:
        _warn_profile_once(rank, label, exc)
        return op(), {kernel_filter: -1.0 for kernel_filter in kernel_filters}

    result = None
    op_completed = False
    try:
        torch.cuda.synchronize()
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as prof:
            result = op()
            op_completed = True
            torch.cuda.synchronize()
    except Exception as exc:
        if not op_completed:
            raise
        _warn_profile_once(rank, label, exc)
        return result, {kernel_filter: -1.0 for kernel_filter in kernel_filters}

    try:
        return result, _extract_kernel_ms_by_filter(prof, kernel_filters)
    except Exception as exc:
        _warn_profile_once(rank, label, exc)
        return result, {kernel_filter: -1.0 for kernel_filter in kernel_filters}


def build_torch_sendrecv_reference(
    *,
    rank: int,
    group: dist.ProcessGroup,
    routed_experts_weights: list[torch.Tensor],
    old_map: list[int],
    new_map: list[int],
    num_local_physical_experts: int,
    num_gpus_per_node: int,
    reference_weights: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], float]:
    world_size = dist.get_world_size(group)
    if reference_weights is None:
        reference_weights = [
            torch.empty_like(tensor) for tensor in routed_experts_weights
        ]
    if len(old_map) != len(new_map):
        raise RuntimeError("old/new maps must have matching length")
    expected_num_physical_experts = world_size * num_local_physical_experts
    if len(old_map) != expected_num_physical_experts:
        raise RuntimeError(
            "old/new maps must have world_size * num_local_physical_experts "
            "elements"
        )

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timing_stream = torch.cuda.current_stream()
    start.record(timing_stream)
    p2p_ops: list[dist.P2POp] = []
    for dst_slot, logical_id in enumerate(new_map):
        dst_rank = dst_slot // num_local_physical_experts
        dst_local = dst_slot % num_local_physical_experts
        src_slot = choose_source_slot(
            old_map,
            new_map,
            num_local_physical_experts=num_local_physical_experts,
            num_gpus_per_node=num_gpus_per_node,
            logical_id=logical_id,
            dst_rank=dst_rank,
        )
        src_rank = src_slot // num_local_physical_experts
        src_local = src_slot % num_local_physical_experts
        for tensor_kind in range(len(routed_experts_weights)):
            if src_rank == rank and dst_rank == rank:
                reference_weights[tensor_kind][dst_local].copy_(
                    routed_experts_weights[tensor_kind][src_local]
                )
            elif dst_rank == rank:
                p2p_ops.append(
                    dist.P2POp(
                        dist.irecv,
                        reference_weights[tensor_kind][dst_local],
                        src_rank,
                        group=group,
                    )
                )
            elif src_rank == rank:
                p2p_ops.append(
                    dist.P2POp(
                        dist.isend,
                        routed_experts_weights[tensor_kind][src_local],
                        dst_rank,
                        group=group,
                    )
                )
    reqs = dist.batch_isend_irecv(p2p_ops) if p2p_ops else []
    for req in reqs:
        if hasattr(req, "block_current_stream"):
            req.block_current_stream()
        else:
            req.wait()
    end.record(timing_stream)
    end.synchronize()
    for req in reqs:
        req.wait()
    return reference_weights, start.elapsed_time(end)


def benchmark_torch_sendrecv_reference(
    *,
    rank: int,
    control_group: dist.ProcessGroup,
    sendrecv_group: dist.ProcessGroup,
    routed_experts_weights: list[torch.Tensor],
    old_map: list[int],
    new_map: list[int],
    num_local_physical_experts: int,
    num_gpus_per_node: int,
    expected_logical_ids: torch.Tensor,
    tensor_specs: tuple[ExpertTensorSpec, ...],
    pattern: str,
    num_warmups: int,
    num_tests: int,
    csv_path: str | None = None,
    csv_timestamp: str = "",
) -> None:
    reference_weights = [
        torch.empty_like(tensor) for tensor in routed_experts_weights
    ]
    for _ in range(num_warmups):
        reference_weights, _ = build_torch_sendrecv_reference(
            rank=rank,
            group=sendrecv_group,
            routed_experts_weights=routed_experts_weights,
            old_map=old_map,
            new_map=new_map,
            num_local_physical_experts=num_local_physical_experts,
            num_gpus_per_node=num_gpus_per_node,
            reference_weights=reference_weights,
        )

    e2e_times_ms: list[float] = []
    kernel_samples: list[dict[str, float]] = []
    for _ in range(num_tests):
        (reference_weights, elapsed_ms), kernel_ms = run_with_kernel_profile(
            rank=rank,
            label="torch_sendrecv_ref",
            kernel_filters=(NCCL_SEND_RECV_KERNEL,),
            op=lambda: build_torch_sendrecv_reference(
                rank=rank,
                group=sendrecv_group,
                routed_experts_weights=routed_experts_weights,
                old_map=old_map,
                new_map=new_map,
                num_local_physical_experts=num_local_physical_experts,
                num_gpus_per_node=num_gpus_per_node,
                reference_weights=reference_weights,
            ),
        )
        e2e_times_ms.append(elapsed_ms)
        kernel_samples.append(kernel_ms)

    assert_matches_formula(reference_weights, expected_logical_ids, tensor_specs)
    print_backend_timing_stats(
        rank=rank,
        group=control_group,
        backend="torch_sendrecv_ref",
        kernel_filters=(NCCL_SEND_RECV_KERNEL,),
        kernel_samples=kernel_samples,
        e2e_ms=e2e_times_ms,
        pattern=pattern,
        csv_path=csv_path,
        csv_timestamp=csv_timestamp,
    )


def print_backend_timing_stats(
    *,
    rank: int,
    group: dist.ProcessGroup,
    backend: str,
    kernel_filters: tuple[str, ...],
    kernel_samples: list[dict[str, float]],
    e2e_ms: list[float],
    rebalance_event_ms: list[float] | None = None,
    accept_copy_ms: list[float] | None = None,
    pattern: str = "ring",
    csv_path: str | None = None,
    csv_timestamp: str = "",
) -> None:
    local_stats: dict[str, object] = {
        "rank": rank,
        "backend": backend,
        "pattern": pattern,
        "samples": _timing_samples(
            e2e_ms,
            rebalance_event_ms,
            accept_copy_ms,
            kernel_samples,
        ),
        "e2e": summarize(e2e_ms),
        "rebalance_event": (
            summarize(rebalance_event_ms) if rebalance_event_ms else None
        ),
        "accept_copy": summarize(accept_copy_ms) if accept_copy_ms else None,
        "kernel_stats": _summarize_kernel_samples(kernel_filters, kernel_samples),
    }
    gathered_stats: list[dict[str, object] | None] = [
        None for _ in range(dist.get_world_size(group))
    ]
    dist.all_gather_object(gathered_stats, local_stats, group=group)
    if rank == 0:
        complete_stats = [stats for stats in gathered_stats if stats is not None]
        complete_stats.sort(key=lambda stats: int(stats["rank"]))
        for stats in complete_stats:
            print(
                _format_timing_stats(
                    stats,
                    prefix=f"[timing][rank {stats['rank']}]",
                ),
                flush=True,
            )
        max_stats: dict[str, object] = {
            "backend": backend,
            "pattern": pattern,
            "e2e": _max_summary(complete_stats, "e2e"),
            "rebalance_event": _max_summary(complete_stats, "rebalance_event"),
            "accept_copy": _max_summary(complete_stats, "accept_copy"),
            "kernel_stats": _max_kernel_summaries(complete_stats, kernel_filters),
        }
        print(
            _format_timing_stats(max_stats, prefix="[timing][all-ranks-max]"),
            flush=True,
        )
        _append_timing_csv_rows(
            csv_path=csv_path,
            timestamp=csv_timestamp,
            backend=backend,
            pattern=pattern,
            world_size=dist.get_world_size(group),
            complete_stats=complete_stats,
            all_ranks_max_stats=max_stats,
            kernel_filters=kernel_filters,
        )


def map_local_slice(
    global_map: list[int],
    *,
    rank: int,
    num_local_physical_experts: int,
) -> list[int]:
    begin = rank * num_local_physical_experts
    end = begin + num_local_physical_experts
    return global_map[begin:end]


def movement_counts_for_rank(
    new_map: list[int],
    *,
    rank: int,
    layer_id: int,
    num_physical_experts: int,
    num_local_physical_experts: int,
    num_tensors: int,
) -> dict[str, int]:
    layer_offset = layer_id * num_physical_experts
    counts = {
        "send": 0,
        "recv": 0,
        "local": 0,
        "remote_send": 0,
        "remote_recv": 0,
    }
    for dst_slot, logical_id in enumerate(new_map):
        src_slot = logical_id - layer_offset
        src_rank = src_slot // num_local_physical_experts
        dst_rank = dst_slot // num_local_physical_experts
        if src_rank == rank:
            counts["send"] += num_tensors
            if dst_rank == rank:
                counts["local"] += num_tensors
            else:
                counts["remote_send"] += num_tensors
        if dst_rank == rank:
            counts["recv"] += num_tensors
            if src_rank != rank:
                counts["remote_recv"] += num_tensors
    return counts


def print_stress_stage(
    *,
    rank: int,
    backend: str,
    pattern: str,
    layer_id: int,
    seed: int,
    stage: str,
    counts: dict[str, int],
    extra: str = "",
) -> None:
    extra_text = f" {extra}" if extra else ""
    print(
        f"[stress][rank {rank}] backend={backend} pattern={pattern} "
        f"layer={layer_id} seed={seed} stage={stage} "
        f"send_moves={counts['send']} recv_moves={counts['recv']} "
        f"local_moves={counts['local']} "
        f"remote_send_moves={counts['remote_send']} "
        f"remote_recv_moves={counts['remote_recv']}"
        f"{extra_text}",
        flush=True,
    )


def _debug_distribution_enabled() -> bool:
    value = os.environ.get("EXPERTEP_DEBUG_DISTRIBUTION", "0")
    return value not in {"", "0", "false", "False", "FALSE"}


def _debug_distribution_max_items() -> int:
    try:
        return max(1, int(os.environ.get("EXPERTEP_DEBUG_DISTRIBUTION_MAX", "128")))
    except ValueError:
        return 128


def _truncate_list(values: list[object], max_items: int) -> list[object | str]:
    if len(values) <= max_items:
        return values
    head_items = max_items // 2
    tail_items = max_items - head_items
    return values[:head_items] + [f"...({len(values) - max_items} more)"] + values[-tail_items:]


def _format_list(values: list[object]) -> str:
    return json.dumps(_truncate_list(values, _debug_distribution_max_items()))


def _row_first_values(tensor: torch.Tensor) -> list[float]:
    if tensor.numel() == 0:
        return []
    rows = tensor.detach().reshape(tensor.shape[0], -1)
    return [float(value) for value in rows[:, 0].float().cpu().tolist()]


def _decode_logical_ids(first_values: list[float], tensor_kind: int) -> list[int | float]:
    decoded: list[int | float] = []
    offset = float(tensor_kind) / 8.0
    for value in first_values:
        logical_id = value - offset
        rounded = round(logical_id)
        if abs(logical_id - rounded) < 1e-3:
            decoded.append(int(rounded))
        else:
            decoded.append(round(logical_id, 4))
    return decoded


def _format_tensor_distribution(
    tensors: list[torch.Tensor],
    tensor_specs: tuple[ExpertTensorSpec, ...],
) -> str:
    entries: list[dict[str, object]] = []
    for tensor_kind, (tensor, spec) in enumerate(zip(tensors, tensor_specs, strict=True)):
        first_values = _row_first_values(tensor)
        entries.append(
            {
                "tensor": spec.name,
                "decoded_ids": _truncate_list(
                    _decode_logical_ids(first_values, tensor_kind),
                    _debug_distribution_max_items(),
                ),
                "first_values": _truncate_list(
                    [round(value, 4) for value in first_values],
                    _debug_distribution_max_items(),
                ),
            }
        )
    return json.dumps(entries)


def print_distribution_debug(
    *,
    rank: int,
    backend: str,
    pattern: str,
    layer_id: int,
    seed: int,
    phase: str,
    old_map: list[int],
    new_map: list[int],
    old_local_ids: torch.Tensor,
    expected_local_ids: torch.Tensor,
    current_weights: list[torch.Tensor],
    tensor_specs: tuple[ExpertTensorSpec, ...],
) -> None:
    old_local = [int(value) for value in old_local_ids.detach().cpu().tolist()]
    expected_local = [
        int(value) for value in expected_local_ids.detach().cpu().tolist()
    ]
    prefix = (
        f"[stress-debug][rank {rank}] backend={backend} pattern={pattern} "
        f"layer={layer_id} seed={seed} phase={phase}"
    )
    print(f"{prefix} old_global_map={_format_list(old_map)}", flush=True)
    print(f"{prefix} old_local_ids={_format_list(old_local)}", flush=True)
    print(f"{prefix} expected_global_map={_format_list(new_map)}", flush=True)
    print(f"{prefix} expected_local_ids={_format_list(expected_local)}", flush=True)
    print(
        f"{prefix} current_weights="
        f"{_format_tensor_distribution(current_weights, tensor_specs)}",
        flush=True,
    )


def run_rebalance_accept_coverage_case(
    *,
    rank: int,
    world_size: int,
    group: dist.ProcessGroup,
    shape: RebalanceShape,
    num_local_physical_experts: int,
    patterns: list[str],
    num_layers: int,
    random_seed: int,
    backends: list[str],
    num_sms: int = 0,
) -> None:
    if num_layers < 0:
        raise RuntimeError("num-coverage-layers must be >= 0")
    if not patterns or num_layers == 0:
        return

    num_physical_experts = world_size * num_local_physical_experts
    if rank == 0:
        print(
            "[stress] correctness: "
            f"patterns={patterns}, num_layers={num_layers}, "
            f"random_seed={random_seed}, backends={backends}",
            flush=True,
        )

    for pattern_idx, pattern in enumerate(patterns):
        layer_old_maps: list[list[int]] = []
        layer_new_maps: list[list[int]] = []
        layer_old_ids: list[torch.Tensor] = []
        layer_new_ids: list[torch.Tensor] = []
        layer_seeds: list[int] = []
        for layer_id in range(num_layers):
            if pattern == "all_to_all":
                pattern_seed = layer_id * num_local_physical_experts
            else:
                pattern_seed = random_seed + pattern_idx * 1009 + layer_id
            layer_seeds.append(pattern_seed)
            base_old_map, base_new_map = build_rebalance_maps(
                pattern=pattern,
                world_size=world_size,
                num_local_physical_experts=num_local_physical_experts,
                seed=pattern_seed,
            )
            old_map = offset_map_for_layer(
                base_old_map,
                layer_id=layer_id,
                num_physical_experts=num_physical_experts,
            )
            new_map = offset_map_for_layer(
                base_new_map,
                layer_id=layer_id,
                num_physical_experts=num_physical_experts,
            )
            layer_old_maps.append(old_map)
            layer_new_maps.append(new_map)
            layer_old_ids.append(
                torch.tensor(
                    map_local_slice(
                        old_map,
                        rank=rank,
                        num_local_physical_experts=num_local_physical_experts,
                    ),
                    device="cuda",
                    dtype=torch.int64,
                )
            )
            layer_new_ids.append(
                torch.tensor(
                    map_local_slice(
                        new_map,
                        rank=rank,
                        num_local_physical_experts=num_local_physical_experts,
                    ),
                    device="cuda",
                    dtype=torch.int64,
                )
            )

        for backend in backends:
            if rank == 0:
                print(
                    f"[stress] backend={backend} pattern={pattern} "
                    f"num_layers={num_layers} start",
                    flush=True,
                )
            backend_config = expertep.Config()
            backend_config.method = backend
            backend_config.num_sms = num_sms
            backend_buffer = expertep.Buffer(
                rank=rank, world_size=world_size, config=backend_config
            )
            layer_backend_weights: list[list[torch.Tensor]] = []
            for layer_id in range(num_layers):
                layer_backend_weights.append(
                    make_expert_weights(
                        layer_old_ids[layer_id], shape.tensor_specs
                    )
                )
            if not layer_backend_weights:
                continue

            for layer_id, (old_map, new_map) in enumerate(
                zip(layer_old_maps, layer_new_maps, strict=True)
            ):
                counts = movement_counts_for_rank(
                    new_map,
                    rank=rank,
                    layer_id=layer_id,
                    num_physical_experts=num_physical_experts,
                    num_local_physical_experts=num_local_physical_experts,
                    num_tensors=len(shape.tensor_specs),
                )
                backend_weights = layer_backend_weights[layer_id]
                old_map_cpu = torch.tensor(old_map, device="cpu", dtype=torch.int64)
                new_map_cpu = torch.tensor(new_map, device="cpu", dtype=torch.int64)
                rebalance_event = backend_buffer.rebalance(
                    backend_weights,
                    old_map_cpu,
                    new_map_cpu,
                    backend_config,
                    None,
                    True,
                )
                backend_buffer.accept(
                    backend_weights,
                    backend_config,
                    rebalance_event,
                )
                dist.barrier(group=group)
                if _debug_distribution_enabled():
                    print_distribution_debug(
                        rank=rank,
                        backend=backend,
                        pattern=pattern,
                        layer_id=layer_id,
                        seed=layer_seeds[layer_id],
                        phase="before_check",
                        old_map=old_map,
                        new_map=new_map,
                        old_local_ids=layer_old_ids[layer_id],
                        expected_local_ids=layer_new_ids[layer_id],
                        current_weights=backend_weights,
                        tensor_specs=shape.tensor_specs,
                    )
                try:
                    assert_matches_formula(
                        backend_weights,
                        layer_new_ids[layer_id],
                        shape.tensor_specs,
                    )
                except Exception as exc:
                    print_stress_stage(
                        rank=rank,
                        backend=backend,
                        pattern=pattern,
                        layer_id=layer_id,
                        seed=layer_seeds[layer_id],
                        stage="correctness_failed",
                        counts=counts,
                        extra=f"error={type(exc).__name__}: {exc}",
                    )
                    print_distribution_debug(
                        rank=rank,
                        backend=backend,
                        pattern=pattern,
                        layer_id=layer_id,
                        seed=layer_seeds[layer_id],
                        phase="correctness_failed",
                        old_map=old_map,
                        new_map=new_map,
                        old_local_ids=layer_old_ids[layer_id],
                        expected_local_ids=layer_new_ids[layer_id],
                        current_weights=backend_weights,
                        tensor_specs=shape.tensor_specs,
                    )
                    raise
                dist.barrier(group=group)
            dist.barrier(group=group)
            if rank == 0:
                print(
                    f"[stress] backend={backend} pattern={pattern} "
                    f"num_layers={num_layers} correctness=pass",
                    flush=True,
                )


def run_rebalance_accept_case(
    *,
    rank: int,
    world_size: int,
    local_rank: int,
    group: dist.ProcessGroup,
    model_path: str | None,
    num_local_physical_experts: int | None,
    num_warmups: int,
    num_tests: int,
    backends: list[str] | None = None,
    benchmark_patterns: list[str] | None = None,
    coverage_patterns: list[str] | None = None,
    coverage_num_layers: int = 0,
    coverage_random_seed: int = 1234,
    num_sms: int = 0,
    include_torch_sendrecv_ref: bool = False,
    csv_path: str | None = None,
    csv_timestamp: str = "",
) -> None:
    require_extension()
    if num_warmups < 0 or num_tests <= 0:
        raise RuntimeError("num-warmups must be >= 0 and num-tests must be > 0")
    if backends is None:
        backends = ["nvshmem", "nccl"]
    if benchmark_patterns is None:
        benchmark_patterns = ["ring", "all_to_all", "random"]

    shape = resolve_rebalance_shape(
        model_path=model_path,
        world_size=world_size,
        num_local_physical_experts=num_local_physical_experts,
    )
    num_local_physical_experts = shape.num_local_physical_experts

    benchmark_maps: list[tuple[str, int, list[int], list[int]]] = []
    for pattern_idx, pattern in enumerate(benchmark_patterns):
        if pattern == "all_to_all":
            pattern_seed = 0
        else:
            pattern_seed = coverage_random_seed + pattern_idx * 1009
        old_map, new_map = build_rebalance_maps(
            pattern=pattern,
            world_size=world_size,
            num_local_physical_experts=num_local_physical_experts,
            seed=pattern_seed,
        )
        benchmark_maps.append((pattern, pattern_seed, old_map, new_map))

    if include_torch_sendrecv_ref:
        sendrecv_group = dist.new_group(
            list(range(world_size)),
            timeout=timedelta(seconds=120),
            backend="nccl",
        )
        for pattern, pattern_seed, old_map, new_map in benchmark_maps:
            old_logical_ids = torch.tensor(
                map_local_slice(
                    old_map,
                    rank=rank,
                    num_local_physical_experts=num_local_physical_experts,
                ),
                device="cuda",
                dtype=torch.int64,
            )
            new_logical_ids = torch.tensor(
                map_local_slice(
                    new_map,
                    rank=rank,
                    num_local_physical_experts=num_local_physical_experts,
                ),
                device="cuda",
                dtype=torch.int64,
            )
            routed_experts_weights = make_expert_weights(
                old_logical_ids, shape.tensor_specs
            )
            if rank == 0:
                print(
                    f"[benchmark] backend=torch_sendrecv_ref pattern={pattern} "
                    f"seed={pattern_seed}",
                    flush=True,
                )
            benchmark_torch_sendrecv_reference(
                rank=rank,
                control_group=group,
                sendrecv_group=sendrecv_group,
                routed_experts_weights=routed_experts_weights,
                old_map=old_map,
                new_map=new_map,
                num_local_physical_experts=num_local_physical_experts,
                num_gpus_per_node=world_size,
                expected_logical_ids=new_logical_ids,
                tensor_specs=shape.tensor_specs,
                pattern=pattern,
                num_warmups=num_warmups,
                num_tests=num_tests,
                csv_path=csv_path,
                csv_timestamp=csv_timestamp,
            )
            dist.barrier(group=group)
        dist.destroy_process_group(sendrecv_group)

    if coverage_patterns is not None:
        run_rebalance_accept_coverage_case(
            rank=rank,
            world_size=world_size,
            group=group,
            shape=shape,
            num_local_physical_experts=num_local_physical_experts,
            patterns=coverage_patterns,
            num_layers=coverage_num_layers,
            random_seed=coverage_random_seed,
            backends=backends,
            num_sms=num_sms,
        )

    for pattern, pattern_seed, old_map, new_map in benchmark_maps:
        old_logical_ids = torch.tensor(
            map_local_slice(
                old_map,
                rank=rank,
                num_local_physical_experts=num_local_physical_experts,
            ),
            device="cuda",
            dtype=torch.int64,
        )
        new_logical_ids = torch.tensor(
            map_local_slice(
                new_map,
                rank=rank,
                num_local_physical_experts=num_local_physical_experts,
            ),
            device="cuda",
            dtype=torch.int64,
        )
        old_map_cpu = torch.tensor(old_map, device="cpu", dtype=torch.int64)
        new_map_cpu = torch.tensor(new_map, device="cpu", dtype=torch.int64)

        for backend in backends:
            if rank == 0:
                print(
                    f"[benchmark] backend={backend} pattern={pattern} "
                    f"seed={pattern_seed}",
                    flush=True,
                )
            backend_config = expertep.Config()
            backend_config.method = backend
            backend_config.num_sms = num_sms
            backend_buffer = expertep.Buffer(
                rank=rank, world_size=world_size, config=backend_config
            )
            backend_source_template = make_expert_weights(
                old_logical_ids, shape.tensor_specs
            )
            backend_weights = [
                torch.empty_like(tensor) for tensor in backend_source_template
            ]

            def reset_backend_tensors() -> None:
                for dst, src in zip(
                    backend_weights, backend_source_template, strict=True
                ):
                    dst.copy_(src)

            def run_high_level_once() -> tuple[float, float, float]:
                reset_backend_tensors()
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                accept_start = torch.cuda.Event(enable_timing=True)
                accept_end = torch.cuda.Event(enable_timing=True)
                stream = torch.cuda.current_stream()
                start.record(stream)
                rebalance_event = backend_buffer.rebalance(
                    backend_weights,
                    old_map_cpu,
                    new_map_cpu,
                    backend_config,
                    None,
                    True,
                )
                accept_start.record(stream)
                backend_buffer.accept(
                    backend_weights,
                    backend_config,
                    rebalance_event,
                )
                accept_end.record(stream)
                end.record(stream)
                end.synchronize()
                torch.cuda.synchronize()
                return (
                    rebalance_event.elapsed_ms(),
                    accept_start.elapsed_time(accept_end),
                    start.elapsed_time(end),
                )

            for _ in range(num_warmups):
                run_high_level_once()

            backend_rebalance_times_ms: list[float] = []
            backend_accept_times_ms: list[float] = []
            backend_total_times_ms: list[float] = []
            backend_kernel_samples: list[dict[str, float]] = []
            backend_kernel_filters = kernel_filters_for_backend(backend)
            for _ in range(num_tests):
                (rebalance_ms, accept_ms, total_ms), kernel_ms = run_with_kernel_profile(
                    rank=rank,
                    label=f"high_level_{backend}_{pattern}",
                    kernel_filters=backend_kernel_filters,
                    op=run_high_level_once,
                )
                backend_rebalance_times_ms.append(rebalance_ms)
                backend_accept_times_ms.append(accept_ms)
                backend_total_times_ms.append(total_ms)
                backend_kernel_samples.append(kernel_ms)

            if _debug_distribution_enabled():
                print_distribution_debug(
                    rank=rank,
                    backend=backend,
                    pattern=pattern,
                    layer_id=0,
                    seed=pattern_seed,
                    phase="before_check",
                    old_map=old_map,
                    new_map=new_map,
                    old_local_ids=old_logical_ids,
                    expected_local_ids=new_logical_ids,
                    current_weights=backend_weights,
                    tensor_specs=shape.tensor_specs,
                )
            try:
                assert_matches_formula(
                    backend_weights, new_logical_ids, shape.tensor_specs
                )
            except Exception:
                print_distribution_debug(
                    rank=rank,
                    backend=backend,
                    pattern=pattern,
                    layer_id=0,
                    seed=pattern_seed,
                    phase="correctness_failed",
                    old_map=old_map,
                    new_map=new_map,
                    old_local_ids=old_logical_ids,
                    expected_local_ids=new_logical_ids,
                    current_weights=backend_weights,
                    tensor_specs=shape.tensor_specs,
                )
                raise
            print_backend_timing_stats(
                rank=rank,
                group=group,
                backend=backend,
                kernel_filters=backend_kernel_filters,
                kernel_samples=backend_kernel_samples,
                e2e_ms=backend_total_times_ms,
                rebalance_event_ms=backend_rebalance_times_ms,
                accept_copy_ms=backend_accept_times_ms,
                pattern=pattern,
                csv_path=csv_path,
                csv_timestamp=csv_timestamp,
            )
            dist.barrier(group=group)
