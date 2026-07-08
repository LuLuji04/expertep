from __future__ import annotations

import argparse
import copy
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from utils import (
    backend_needs_nccl,
    backend_needs_nvshmem,
    expertep,
    init_dist,
    init_nccl,
    init_nvshmem,
    parse_backend_list,
    run_rebalance_accept_case,
)


def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace) -> None:
    rank, world_size, group = init_dist(
        local_rank,
        num_local_ranks,
        num_nodes=args.num_nodes,
        node_rank=args.node_rank,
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
        if rank == 0:
            print(
                "[expertep-internode] distributed multi-node launch: "
                f"backend={backend}, num_nodes={args.num_nodes}, "
                f"num_local_ranks={num_local_ranks}, num_ranks={world_size}",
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
    parser = argparse.ArgumentParser(description="Test ExpertEP internode rebalance")
    parser.add_argument(
        "--num-processes",
        type=int,
        default=torch.cuda.device_count(),
        help="number of GPU processes to spawn on this node",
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
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=int(os.getenv("WORLD_SIZE", "1")),
        help="number of participating nodes; mirrors DeepEP WORLD_SIZE usage",
    )
    parser.add_argument(
        "--node-rank",
        type=int,
        default=int(os.getenv("RANK", "0")),
        help="rank of this node; mirrors DeepEP RANK usage",
    )
    parser.add_argument(
        "--allow-single-node",
        action="store_true",
        help="allow running the internode entry on one node for launch debugging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backends = parse_backend_list(args.backends)
    if args.num_nodes < 2 and not args.allow_single_node:
        raise RuntimeError(
            "test_internode.py expects multiple nodes. Set WORLD_SIZE/RANK as in "
            "DeepEP or pass --allow-single-node for launch debugging."
        )
    if args.node_rank < 0 or args.node_rank >= args.num_nodes:
        raise RuntimeError("node rank must be in [0, num_nodes)")
    if args.num_processes <= 0:
        raise RuntimeError("num-processes must be positive")
    if torch.cuda.device_count() < args.num_processes:
        raise RuntimeError(
            f"requested {args.num_processes} processes but only "
            f"{torch.cuda.device_count()} CUDA devices are visible"
        )
    base_master_port = args.master_port
    user_tent_job_id = os.environ.get("EXPERTEP_TENT_JOB_ID")
    user_tent_store = os.environ.get("EXPERTEP_TENT_STORE")
    for backend_index, backend in enumerate(backends):
        backend_args = copy.copy(args)
        backend_args.backends = backend
        backend_args.master_port = base_master_port + backend_index
        os.environ["MASTER_PORT"] = str(backend_args.master_port)
        if user_tent_job_id is None:
            os.environ["EXPERTEP_TENT_JOB_ID"] = (
                f"internode_{os.getpid()}_{backend}_{backend_args.master_port}"
            )
        if user_tent_store is None:
            os.environ["EXPERTEP_TENT_STORE"] = (
                f"/tmp/expertep_tent_internode_"
                f"{os.getpid()}_{backend}_{backend_args.master_port}"
            )
        mp.spawn(
            test_loop,
            args=(backend_args.num_processes, backend_args),
            nprocs=backend_args.num_processes,
        )


if __name__ == "__main__":
    main()
