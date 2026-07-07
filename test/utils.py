from __future__ import annotations

import importlib.util
import json
import inspect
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
        "backend": "nccl",
        "init_method": f"tcp://{master_addr}:{master_port}",
        "world_size": world_size,
        "rank": global_rank,
        "timeout": timedelta(seconds=120),
    }
    if "device_id" in inspect.signature(dist.init_process_group).parameters:
        params["device_id"] = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(**params)
    group = dist.new_group(list(range(world_size)))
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


def backend_uses_symmetric_tmp(backend: str) -> bool:
    return backend in {
        "auto",
        "nvshmem",
        "nvshmem_tmp",
        "intranode",
        "intranode_tmp",
    }


NCCL_SEND_RECV_KERNEL = "ncclDevKernel_SendRecv"
RAW_NVSHMEM_KERNEL_FILTERS = (
    "NvshmemPutSignalKernel",
    "NvshmemWaitSignalKernel",
    "LocalAcceptKernel",
)
BACKEND_KERNEL_FILTERS = {
    "auto": ("IntranodeTmpPostKernel", "IntranodeTmpWaitKernel"),
    "nvshmem": ("IntranodeTmpPostKernel", "IntranodeTmpWaitKernel"),
    "nvshmem_tmp": ("IntranodeTmpPostKernel", "IntranodeTmpWaitKernel"),
    "intranode": ("IntranodeTmpPostKernel", "IntranodeTmpWaitKernel"),
    "intranode_tmp": ("IntranodeTmpPostKernel", "IntranodeTmpWaitKernel"),
    "nccl": (NCCL_SEND_RECV_KERNEL,),
    "tent": ("tent", "mooncake"),
    "mooncake": ("tent", "mooncake"),
    "mooncake_tent": ("tent", "mooncake"),
}
_PROFILE_WARNED_LABELS: set[str] = set()


def kernel_filters_for_backend(backend: str) -> tuple[str, ...]:
    return BACKEND_KERNEL_FILTERS.get(backend, ())


def kernel_filter_label(kernel_filters: tuple[str, ...]) -> str:
    return "|".join(kernel_filters) if kernel_filters else "none"


def nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def row_nbytes(tensor: torch.Tensor) -> int:
    assert tensor.is_contiguous()
    return nbytes(tensor) // tensor.shape[0]


def first_value(tensor: torch.Tensor) -> float:
    return float(tensor[0].flatten()[0].item())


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


def summarize(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    return sum(values) / len(values), min(values), max(values)


def all_rank_max(values: list[float], group: dist.ProcessGroup) -> list[float]:
    local = torch.tensor(values, device="cuda", dtype=torch.float64)
    dist.all_reduce(local, op=dist.ReduceOp.MAX, group=group)
    return local.cpu().tolist()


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


def _extract_kernel_ms(prof: object, kernel_filters: tuple[str, ...]) -> float:
    if not kernel_filters:
        return 0.0

    kernel_us = 0.0
    for event in prof.key_averages():
        name = _event_name(event)
        if any(pattern in name for pattern in kernel_filters):
            kernel_us += _event_cuda_time_us(event)

    if kernel_us == 0.0:
        for event in prof.events():
            name = _event_name(event)
            if any(pattern in name for pattern in kernel_filters):
                kernel_us += _event_cuda_time_us(event)

    return kernel_us / 1000.0


def run_with_kernel_profile(
    *,
    rank: int,
    label: str,
    kernel_filters: tuple[str, ...],
    op,
):
    if not kernel_filters:
        return op(), 0.0

    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception as exc:
        _warn_profile_once(rank, label, exc)
        return op(), -1.0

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
        return result, -1.0

    try:
        return result, _extract_kernel_ms(prof, kernel_filters)
    except Exception as exc:
        _warn_profile_once(rank, label, exc)
        return result, -1.0


def build_nccl_reference(
    *,
    rank: int,
    group: dist.ProcessGroup,
    routed_experts_weights: list[torch.Tensor],
    nccl_reference_weights: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], float]:
    world_size = dist.get_world_size(group)
    incoming_rank = (rank - 1 + world_size) % world_size
    next_rank = (rank + 1) % world_size
    if nccl_reference_weights is None:
        nccl_reference_weights = [
            torch.empty_like(tensor) for tensor in routed_experts_weights
        ]

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timing_stream = torch.cuda.current_stream()
    start.record(timing_stream)
    p2p_ops = [
        dist.P2POp(
            dist.irecv,
            nccl_reference_weights[tensor_kind],
            incoming_rank,
            group=group,
        )
        for tensor_kind in range(len(routed_experts_weights))
    ] + [
        dist.P2POp(
            dist.isend,
            routed_experts_weights[tensor_kind],
            next_rank,
            group=group,
        )
        for tensor_kind in range(len(routed_experts_weights))
    ]
    reqs = dist.batch_isend_irecv(p2p_ops)
    for req in reqs:
        # ProcessGroupNCCL runs collectives/P2P on internal communication streams.
        # A plain req.wait() before recording `end` only times the CPU-side wait
        # path. block_current_stream() inserts a GPU dependency from the current
        # stream to the NCCL work, so the CUDA event pair captures the device-side
        # NCCL work envelope.
        if hasattr(req, "block_current_stream"):
            req.block_current_stream()
        else:
            req.wait()
    end.record(timing_stream)
    end.synchronize()
    for req in reqs:
        req.wait()
    elapsed_ms = start.elapsed_time(end)
    return nccl_reference_weights, elapsed_ms


def benchmark_nccl_reference(
    *,
    rank: int,
    group: dist.ProcessGroup,
    routed_experts_weights: list[torch.Tensor],
    num_warmups: int,
    num_tests: int,
) -> tuple[list[torch.Tensor], list[float], list[float]]:
    nccl_reference_weights = [
        torch.empty_like(tensor) for tensor in routed_experts_weights
    ]
    for _ in range(num_warmups):
        nccl_reference_weights, _ = build_nccl_reference(
            rank=rank,
            group=group,
            routed_experts_weights=routed_experts_weights,
            nccl_reference_weights=nccl_reference_weights,
        )

    e2e_times_ms: list[float] = []
    kernel_times_ms: list[float] = []
    for _ in range(num_tests):
        (nccl_reference_weights, elapsed_ms), kernel_ms = run_with_kernel_profile(
            rank=rank,
            label="torch_nccl_ref",
            kernel_filters=(NCCL_SEND_RECV_KERNEL,),
            op=lambda: build_nccl_reference(
                rank=rank,
                group=group,
                routed_experts_weights=routed_experts_weights,
                nccl_reference_weights=nccl_reference_weights,
            ),
        )
        e2e_times_ms.append(elapsed_ms)
        kernel_times_ms.append(kernel_ms)

    return nccl_reference_weights, e2e_times_ms, kernel_times_ms


def print_backend_timing_stats(
    *,
    rank: int,
    group: dist.ProcessGroup,
    backend: str,
    kernel_filters: tuple[str, ...],
    kernel_ms: list[float],
    e2e_ms: list[float],
    rebalance_event_ms: list[float] | None = None,
    accept_copy_ms: list[float] | None = None,
) -> None:
    if rebalance_event_ms is None:
        rebalance_event_ms = []
    if accept_copy_ms is None:
        accept_copy_ms = []
    kernel_avg, kernel_min, kernel_max = summarize(kernel_ms)
    e2e_avg, e2e_min, e2e_max = summarize(e2e_ms)
    rebalance_avg, rebalance_min, rebalance_max = summarize(rebalance_event_ms)
    accept_avg, accept_min, accept_max = summarize(accept_copy_ms)
    print(
        f"[rank {rank}] backend={backend} timing_ms "
        f"kernel_filter={kernel_filter_label(kernel_filters)} "
        f"kernel_avg={kernel_avg:.3f} "
        f"kernel_min={kernel_min:.3f} "
        f"kernel_max={kernel_max:.3f} "
        f"e2e_avg={e2e_avg:.3f} "
        f"e2e_min={e2e_min:.3f} "
        f"e2e_max={e2e_max:.3f} "
        f"rebalance_event_avg={rebalance_avg:.3f} "
        f"rebalance_event_min={rebalance_min:.3f} "
        f"rebalance_event_max={rebalance_max:.3f} "
        f"accept_copy_avg={accept_avg:.3f} "
        f"accept_copy_min={accept_min:.3f} "
        f"accept_copy_max={accept_max:.3f}",
        flush=True,
    )

    max_values = all_rank_max(
        [
            kernel_avg,
            kernel_min,
            kernel_max,
            e2e_avg,
            e2e_min,
            e2e_max,
            rebalance_avg,
            rebalance_min,
            rebalance_max,
            accept_avg,
            accept_min,
            accept_max,
        ],
        group,
    )
    if rank == 0:
        print(
            f"[all ranks max] backend={backend} timing_ms "
            f"kernel_filter={kernel_filter_label(kernel_filters)} "
            f"kernel_avg={max_values[0]:.3f} "
            f"kernel_min={max_values[1]:.3f} "
            f"kernel_max={max_values[2]:.3f} "
            f"e2e_avg={max_values[3]:.3f} "
            f"e2e_min={max_values[4]:.3f} "
            f"e2e_max={max_values[5]:.3f} "
            f"rebalance_event_avg={max_values[6]:.3f} "
            f"rebalance_event_min={max_values[7]:.3f} "
            f"rebalance_event_max={max_values[8]:.3f} "
            f"accept_copy_avg={max_values[9]:.3f} "
            f"accept_copy_min={max_values[10]:.3f} "
            f"accept_copy_max={max_values[11]:.3f}",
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
    layer_id: int = 0,
) -> None:
    require_extension()
    if num_warmups < 0 or num_tests <= 0:
        raise RuntimeError("num-warmups must be >= 0 and num-tests must be > 0")
    if backends is None:
        backends = ["nvshmem", "nccl"]

    shape = resolve_rebalance_shape(
        model_path=model_path,
        world_size=world_size,
        num_local_physical_experts=num_local_physical_experts,
    )
    num_local_physical_experts = shape.num_local_physical_experts

    local_physical_to_logical_map = [
        rank * num_local_physical_experts + i
        for i in range(num_local_physical_experts)
    ]
    incoming_rank = (rank - 1 + world_size) % world_size
    expected_physical_to_logical_map = [
        incoming_rank * num_local_physical_experts + i
        for i in range(num_local_physical_experts)
    ]
    next_rank = (rank + 1) % world_size

    old_logical_ids = torch.tensor(
        local_physical_to_logical_map, device="cuda", dtype=torch.int64
    )
    new_logical_ids = torch.tensor(
        expected_physical_to_logical_map, device="cuda", dtype=torch.int64
    )

    routed_experts_weights = make_expert_weights(old_logical_ids, shape.tensor_specs)
    destination_experts_weights = [
        torch.empty_like(tensor) for tensor in routed_experts_weights
    ]
    for tensor in destination_experts_weights:
        tensor.fill_(-333.0)
    bytes_per_rank = sum(nbytes(tensor) for tensor in routed_experts_weights)

    if rank == 0:
        tensor_shape_desc = ", ".join(
            f"{spec.name}={(num_local_physical_experts, *spec.tail_shape)}"
            f"/{spec.dtype}"
            for spec in shape.tensor_specs
        )
        print(
            "[expertep] rebalance shape: "
            f"source={shape.source}, "
            f"num_local_physical_experts={num_local_physical_experts}, "
            f"bytes_per_rank={bytes_per_rank}, tensors=[{tensor_shape_desc}], "
            f"num_warmups={num_warmups}, num_tests={num_tests}, "
            f"backends={backends}",
            flush=True,
        )

    print(f"[rank {rank}] building NCCL send/recv reference", flush=True)
    (
        nccl_reference_weights,
        nccl_ref_e2e_times_ms,
        nccl_ref_kernel_times_ms,
    ) = benchmark_nccl_reference(
        rank=rank,
        group=group,
        routed_experts_weights=routed_experts_weights,
        num_warmups=num_warmups,
        num_tests=num_tests,
    )
    assert_matches_formula(nccl_reference_weights, new_logical_ids, shape.tensor_specs)
    print_backend_timing_stats(
        rank=rank,
        group=group,
        backend="torch_nccl_ref",
        kernel_filters=(NCCL_SEND_RECV_KERNEL,),
        kernel_ms=nccl_ref_kernel_times_ms,
        e2e_ms=nccl_ref_e2e_times_ms,
    )

    temp_buffers = [
        expertep.empty_symmetric_like(tensor) for tensor in routed_experts_weights
    ]
    for tensor in temp_buffers:
        tensor.fill_(-777.0)
    torch.cuda.synchronize()

    config = expertep.Config()
    config.method = "auto"
    buffer = expertep.Buffer(rank=rank, world_size=world_size, config=config)

    source_buffer_ids = [
        buffer.register_expert_buffer(
            tensor, expertep.ExpertBufferRole.ACTIVE, True
        )
        for tensor in routed_experts_weights
    ]
    destination_buffer_ids = [
        buffer.register_expert_buffer(
            tensor, expertep.ExpertBufferRole.ACTIVE, True
        )
        for tensor in destination_experts_weights
    ]
    tmp_buffer_ids = [
        buffer.register_tmp_buffer(tensor, True) for tensor in temp_buffers
    ]

    global_num_physical_experts = world_size * num_local_physical_experts
    global_physical_to_logical_map = list(range(global_num_physical_experts))
    global_expected_physical_to_logical_map = [
        ((dst_rank - 1) % world_size) * num_local_physical_experts + local_idx
        for dst_rank in range(world_size)
        for local_idx in range(num_local_physical_experts)
    ]
    expert_move_rows: list[list[int]] = []
    for src_rank in range(world_size):
        dst_rank = (src_rank + 1) % world_size
        for src_location in range(num_local_physical_experts):
            logical_expert_id = (
                src_rank * num_local_physical_experts + src_location
            )
            for tensor_kind, tensor in enumerate(routed_experts_weights):
                bytes_per_row = row_nbytes(tensor)
                expert_move_rows.append(
                    [
                        src_rank,
                        dst_rank,
                        layer_id,
                        logical_expert_id,
                        tensor_kind,
                        source_buffer_ids[tensor_kind],
                        tmp_buffer_ids[tensor_kind],
                        src_location * bytes_per_row,
                        src_location * bytes_per_row,
                        bytes_per_row,
                        0,
                        0,
                        0,
                    ]
                )

    accept_move_rows: list[list[int]] = []
    for dst_location, logical_expert_id in enumerate(expected_physical_to_logical_map):
        for tensor_kind, tensor in enumerate(routed_experts_weights):
            bytes_per_row = row_nbytes(tensor)
            accept_move_rows.append(
                [
                    layer_id,
                    logical_expert_id,
                    tensor_kind,
                    tmp_buffer_ids[tensor_kind],
                    destination_buffer_ids[tensor_kind],
                    dst_location * bytes_per_row,
                    dst_location * bytes_per_row,
                    bytes_per_row,
                    0,
                    0,
                ]
            )

    expert_moves = torch.tensor(
        expert_move_rows, device="cuda", dtype=torch.int64
    )
    accept_moves = torch.tensor(
        accept_move_rows, device="cuda", dtype=torch.int64
    )
    signal_stride = max(int(expert_moves.shape[0]), 1)
    signal = expertep.empty_symmetric_uint64(world_size * world_size * signal_stride)
    signal.zero_()
    buffer.register_signal_buffer(signal)

    print(
        f"[rank {rank}] local_rank={local_rank} send_to={next_rank} "
        f"recv_from={incoming_rank} local_map={local_physical_to_logical_map} "
        f"expected_map={expected_physical_to_logical_map} "
        f"global_map={global_physical_to_logical_map} "
        f"rebalance_moves={expert_moves.shape[0]} accept_moves={accept_moves.shape[0]}",
        flush=True,
    )
    print(
        f"[rank {rank}] source_before_first={first_value(routed_experts_weights[0])} "
        f"destination_before_first={first_value(destination_experts_weights[0])} "
        f"tmp_before_first={first_value(temp_buffers[0])} "
        f"nccl_ref_first={first_value(nccl_reference_weights[0])}",
        flush=True,
    )

    empty_accept_moves = torch.empty(
        (0, expertep.ACCEPT_MOVE_COLS), device="cuda", dtype=torch.int64
    )

    def run_expertep_once() -> tuple[float, float, float, float]:
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream()
        start.record(stream)
        rebalance_event = buffer.rebalance(expert_moves, False, None, True)
        wait_event = buffer.accept(empty_accept_moves, rebalance_event, True)
        wait_event.wait()
        accept_event = buffer.accept(accept_moves, wait_event, True)
        end.record(stream)
        end.synchronize()
        accept_event.wait()
        torch.cuda.synchronize()
        return (
            rebalance_event.elapsed_ms(),
            wait_event.elapsed_ms(),
            accept_event.elapsed_ms(),
            start.elapsed_time(end),
        )

    print(f"[rank {rank}] warming up ExpertEP rebalance/accept", flush=True)
    for _ in range(num_warmups):
        run_expertep_once()

    print(f"[rank {rank}] benchmarking ExpertEP rebalance/accept", flush=True)
    rebalance_post_times_ms: list[float] = []
    rebalance_wait_times_ms: list[float] = []
    accept_copy_times_ms: list[float] = []
    raw_e2e_times_ms: list[float] = []
    raw_kernel_times_ms: list[float] = []
    for _ in range(num_tests):
        (post_ms, wait_ms, accept_ms, e2e_ms), kernel_ms = run_with_kernel_profile(
            rank=rank,
            label="expertep_raw_nvshmem",
            kernel_filters=RAW_NVSHMEM_KERNEL_FILTERS,
            op=run_expertep_once,
        )
        rebalance_post_times_ms.append(post_ms)
        rebalance_wait_times_ms.append(wait_ms)
        accept_copy_times_ms.append(accept_ms)
        raw_e2e_times_ms.append(e2e_ms)
        raw_kernel_times_ms.append(kernel_ms)

    print(
        f"[rank {rank}] tmp_after_rebalance_first={first_value(temp_buffers[0])}",
        flush=True,
    )
    for actual_tmp, expected in zip(
        temp_buffers, nccl_reference_weights, strict=True
    ):
        torch.testing.assert_close(actual_tmp, expected)
    print(f"[rank {rank}] tmp buffer matches NCCL reference after rebalance", flush=True)

    print(
        f"[rank {rank}] destination_after_accept_first="
        f"{first_value(destination_experts_weights[0])}",
        flush=True,
    )
    for actual, expected in zip(
        destination_experts_weights, nccl_reference_weights, strict=True
    ):
        torch.testing.assert_close(actual, expected)
    print(f"[rank {rank}] ExpertEP result matches NCCL reference", flush=True)

    print_backend_timing_stats(
        rank=rank,
        group=group,
        backend="expertep_raw_nvshmem",
        kernel_filters=RAW_NVSHMEM_KERNEL_FILTERS,
        kernel_ms=raw_kernel_times_ms,
        e2e_ms=raw_e2e_times_ms,
        rebalance_event_ms=[
            post + wait
            for post, wait in zip(
                rebalance_post_times_ms, rebalance_wait_times_ms
            )
        ],
        accept_copy_ms=accept_copy_times_ms,
    )

    old_map_cpu = torch.tensor(
        global_physical_to_logical_map, device="cpu", dtype=torch.int64
    )
    new_map_cpu = torch.tensor(
        global_expected_physical_to_logical_map, device="cpu", dtype=torch.int64
    )

    for backend in backends:
        backend_config = expertep.Config()
        backend_config.method = backend
        backend_buffer = expertep.Buffer(
            rank=rank, world_size=world_size, config=backend_config
        )
        backend_source_template = make_expert_weights(
            old_logical_ids, shape.tensor_specs
        )
        backend_weights = [
            torch.empty_like(tensor) for tensor in backend_source_template
        ]
        if backend_uses_symmetric_tmp(backend):
            backend_tmp_buffers = [
                expertep.empty_symmetric_like(tensor)
                for tensor in backend_source_template
            ]
        else:
            backend_tmp_buffers = [
                torch.empty_like(tensor) for tensor in backend_source_template
            ]

        def reset_backend_tensors() -> None:
            for dst, src in zip(
                backend_weights, backend_source_template, strict=True
            ):
                dst.copy_(src)
            for tensor in backend_tmp_buffers:
                tensor.fill_(-999.0)

        def run_high_level_once() -> tuple[float, float, float]:
            reset_backend_tensors()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream()
            start.record(stream)
            rebalance_event = backend_buffer.rebalance(
                backend_weights,
                backend_tmp_buffers,
                old_map_cpu,
                new_map_cpu,
                backend_config,
                None,
                True,
            )
            accept_event = backend_buffer.accept(
                backend_weights,
                backend_tmp_buffers,
                backend_config,
                rebalance_event,
                True,
            )
            end.record(stream)
            end.synchronize()
            accept_event.wait()
            torch.cuda.synchronize()
            return (
                rebalance_event.elapsed_ms(),
                accept_event.elapsed_ms(),
                start.elapsed_time(end),
            )

        try:
            print(
                f"[rank {rank}] warming up high-level backend={backend}",
                flush=True,
            )
            for _ in range(num_warmups):
                run_high_level_once()

            print(
                f"[rank {rank}] benchmarking high-level backend={backend}",
                flush=True,
            )
            backend_rebalance_times_ms: list[float] = []
            backend_accept_times_ms: list[float] = []
            backend_total_times_ms: list[float] = []
            backend_kernel_times_ms: list[float] = []
            backend_kernel_filters = kernel_filters_for_backend(backend)
            for _ in range(num_tests):
                (rebalance_ms, accept_ms, total_ms), kernel_ms = (
                    run_with_kernel_profile(
                        rank=rank,
                        label=f"high_level_{backend}",
                        kernel_filters=backend_kernel_filters,
                        op=run_high_level_once,
                    )
                )
                backend_rebalance_times_ms.append(rebalance_ms)
                backend_accept_times_ms.append(accept_ms)
                backend_total_times_ms.append(total_ms)
                backend_kernel_times_ms.append(kernel_ms)

            for actual_tmp, expected in zip(
                backend_tmp_buffers, nccl_reference_weights, strict=True
            ):
                torch.testing.assert_close(actual_tmp, expected)
            for actual, expected in zip(
                backend_weights, nccl_reference_weights, strict=True
            ):
                torch.testing.assert_close(actual, expected)
            print(
                f"[rank {rank}] high-level backend={backend} "
                "matches NCCL reference",
                flush=True,
            )
            print_backend_timing_stats(
                rank=rank,
                group=group,
                backend=backend,
                kernel_filters=backend_kernel_filters,
                kernel_ms=backend_kernel_times_ms,
                e2e_ms=backend_total_times_ms,
                rebalance_event_ms=backend_rebalance_times_ms,
                accept_copy_ms=backend_accept_times_ms,
            )
        except RuntimeError as exc:
            print(
                f"[rank {rank}] high-level backend={backend} unavailable: {exc}",
                flush=True,
            )
        dist.barrier(group=group)
