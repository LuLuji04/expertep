from __future__ import annotations

import argparse
import copy
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from utils import (
    backend_needs_nccl,
    backend_needs_nvshmem,
    expertep,
    init_dist,
    init_timing_csv,
    init_nccl,
    init_nvshmem,
    parse_backend_list,
    parse_pattern_list,
    run_rebalance_accept_case,
)


def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace) -> None:
    rank, world_size, group = init_dist(
        local_rank,
        num_local_ranks,
        num_nodes=1,
        node_rank=0,
        master_addr=args.master_addr,
        master_port=args.master_port,
    )
    try:
        backends = parse_backend_list(args.backends)
        if len(backends) != 1:
            raise RuntimeError(
                "test_loop expects exactly one backend; main() is responsible "
                "for spawning one fresh job per backend"
            )
        backend = backends[0]
        coverage_patterns = parse_pattern_list(args.coverage_patterns)
        if rank == 0:
            print(
                "[expertep-intranode] distributed single-node launch: "
                f"backend={backend}, num_ranks={world_size}, "
                f"num_local_ranks={num_local_ranks}",
                flush=True,
            )
            if coverage_patterns and args.num_coverage_layers > 0:
                print(
                    "[expertep-intranode] correctness stress enabled: "
                    f"patterns={coverage_patterns}, "
                    f"num_layers={args.num_coverage_layers}, "
                    f"random_seed={args.coverage_random_seed}",
                    flush=True,
                )
        if backend_needs_nvshmem(backend):
            init_nvshmem(rank, world_size, group)
        if backend_needs_nccl(backend):
            init_nccl(rank, world_size, group)
        run_rebalance_accept_case(
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            group=group,
            model_path=args.model_path,
            num_local_physical_experts=args.num_local_physical_experts,
            num_warmups=args.num_warmups,
            num_tests=args.num_tests,
            backends=backends,
            benchmark_patterns=args.benchmark_patterns,
            coverage_patterns=coverage_patterns,
            coverage_num_layers=args.num_coverage_layers,
            coverage_random_seed=args.coverage_random_seed,
            num_sms=args.num_sms,
            include_torch_sendrecv_ref=args.include_sendrecv_baseline,
            csv_path=args.csv_path,
            csv_timestamp=args.csv_timestamp,
        )
        dist.barrier(group=group)
    finally:
        try:
            expertep.finalize_nccl()
        except Exception:
            pass
        try:
            expertep.finalize_nvshmem()
        except Exception:
            pass
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test ExpertEP intranode rebalance")
    parser.add_argument(
        "--num-processes",
        type=int,
        default=None,
        help="number of local GPU processes to spawn; defaults to visible CUDA devices",
    )
    parser.add_argument(
        "--num-local-physical-experts",
        type=int,
        default=None,
        help=(
            "number of physical expert rows per rank; defaults to 4 for toy "
            "shape or n_routed_experts / world_size when --model-path is set"
        ),
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="model directory whose config.json supplies DeepSeek MoE expert shapes",
    )
    parser.add_argument(
        "--num-warmups",
        type=int,
        default=0,
        help="number of warmup iterations for NCCL and ExpertEP timing",
    )
    parser.add_argument(
        "--num-tests",
        type=int,
        default=1,
        help="number of measured iterations for NCCL and ExpertEP timing",
    )
    parser.add_argument(
        "--backends",
        default="nvshmem,nccl,tent",
        help=(
            "comma-separated high-level backends to benchmark: "
            "nvshmem,nccl,tent"
        ),
    )
    parser.add_argument(
        "--coverage-patterns",
        default="random",
        help=(
            "comma-separated correctness stress patterns to run before the "
            "benchmark: ring,all_to_all,random; set empty string to skip"
        ),
    )
    parser.add_argument(
        "--benchmark-patterns",
        default="ring,all_to_all,random",
        help=(
            "comma-separated benchmark patterns to time after correctness "
            "stress: ring,all_to_all,random; set empty string to skip timing"
        ),
    )
    parser.add_argument(
        "--num-coverage-layers",
        type=int,
        default=64,
        help=(
            "number of layers to run as one correctness stress group; "
            "0 skips extra coverage"
        ),
    )
    parser.add_argument(
        "--coverage-random-seed",
        type=int,
        default=1234,
        help="base seed for random EPLB map coverage",
    )
    parser.add_argument(
        "--skip-sendrecv-baseline",
        action="store_true",
        help="skip the PyTorch batch_isend_irecv send/recv performance baseline",
    )
    parser.add_argument(
        "--num-sms",
        type=int,
        default=0,
        help=(
            "max NVSHMEM worker CTAs for tiled post; 0 uses the current GPU SM "
            "count"
        ),
    )
    parser.add_argument(
        "--csv-dir",
        default="logs/csv",
        help=(
            "directory for timing CSV output; relative paths are resolved from "
            "the expertep repo root"
        ),
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="disable timing CSV output",
    )
    parser.add_argument(
        "--master-addr",
        default=os.getenv("MASTER_ADDR", "127.0.0.1"),
        help="distributed master address",
    )
    parser.add_argument(
        "--master-port",
        type=int,
        default=int(os.getenv("MASTER_PORT", "8361")),
        help="distributed master port",
    )
    return parser.parse_args()


def worker_ctas_label(num_sms: int) -> str:
    return "worker_ctas_auto" if num_sms == 0 else f"worker_ctas_{num_sms}"


def main() -> None:
    args = parse_args()
    backends = parse_backend_list(args.backends)
    args.benchmark_patterns = parse_pattern_list(args.benchmark_patterns)
    if args.num_processes is None:
        args.num_processes = torch.cuda.device_count()
    if args.num_processes <= 0:
        raise RuntimeError("num-processes must be positive")
    if torch.cuda.device_count() < args.num_processes:
        raise RuntimeError(
            f"requested {args.num_processes} processes but only "
            f"{torch.cuda.device_count()} CUDA devices are visible"
        )
    if args.num_coverage_layers < 0:
        raise RuntimeError("num-coverage-layers must be >= 0")
    repo_root = Path(__file__).resolve().parents[1]
    args.csv_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.no_csv:
        args.csv_path = None
    else:
        csv_dir = Path(args.csv_dir)
        if not csv_dir.is_absolute():
            csv_dir = repo_root / csv_dir
        args.csv_path = str(
            csv_dir
            / f"intranode_timing_{worker_ctas_label(args.num_sms)}_{args.csv_timestamp}.csv"
        )
        init_timing_csv(args.csv_path)
        print(
            f"[expertep-intranode] timing csv: {args.csv_path}",
            flush=True,
        )
    print(
        "[expertep-intranode] default test config: "
        f"backends={backends}, coverage_patterns={parse_pattern_list(args.coverage_patterns)}, "
        f"benchmark_patterns={args.benchmark_patterns}, "
        f"coverage_layers={args.num_coverage_layers}, "
        f"num_warmups={args.num_warmups}, num_tests={args.num_tests}, "
        f"worker_ctas={args.num_sms}, "
        f"sendrecv_baseline={not args.skip_sendrecv_baseline}",
        flush=True,
    )
    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    user_tent_job_id = os.environ.get("EXPERTEP_TENT_JOB_ID")
    user_tent_store = os.environ.get("EXPERTEP_TENT_STORE")
    base_master_port = args.master_port
    for backend_index, backend in enumerate(backends):
        backend_args = copy.copy(args)
        backend_args.backends = backend
        backend_args.master_port = base_master_port + backend_index
        backend_args.include_sendrecv_baseline = (
            backend_index == 0 and not args.skip_sendrecv_baseline
        )
        os.environ["MASTER_PORT"] = str(backend_args.master_port)
        if user_tent_job_id is None:
            os.environ["EXPERTEP_TENT_JOB_ID"] = (
                f"intranode_{os.getpid()}_{backend}_{backend_args.master_port}"
            )
        if user_tent_store is None:
            os.environ["EXPERTEP_TENT_STORE"] = (
                f"/tmp/expertep_tent_intranode_"
                f"{os.getpid()}_{backend}_{backend_args.master_port}"
            )
        mp.spawn(
            test_loop,
            args=(backend_args.num_processes, backend_args),
            nprocs=backend_args.num_processes,
        )


if __name__ == "__main__":
    main()
