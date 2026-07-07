from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from utils import (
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
        if rank == 0:
            print(
                "[expertep-internode] distributed multi-node launch: "
                f"num_nodes={args.num_nodes}, num_local_ranks={num_local_ranks}, "
                f"num_ranks={world_size}",
                flush=True,
            )
            print(
                "[expertep-internode] testing cross-rank ring rebalance with "
                "NVSHMEM raw path and high-level backend comparison "
                f"backends={backends}",
                flush=True,
            )
        init_nvshmem(rank, world_size, group)
        if "nccl" in backends:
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
    mp.spawn(test_loop, args=(args.num_processes, args), nprocs=args.num_processes)


if __name__ == "__main__":
    main()
