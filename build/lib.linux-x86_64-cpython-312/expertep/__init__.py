"""Python entry point for ExpertEP."""

import torch  # noqa: F401

try:
    from expertep_cpp import (  # type: ignore
        ACCEPT_MOVE_COLS,
        EXPERT_MOVE_COLS,
        Buffer,
        Config,
        EventHandle,
        ExpertBufferRole,
        empty_symmetric_like,
        empty_symmetric_uint64,
        finalize_nccl,
        finalize_nvshmem,
        get_nccl_unique_id,
        get_nvshmem_unique_id,
        init_nccl,
        init_nvshmem,
        nvshmem_barrier,
    )
except ImportError as exc:  # pragma: no cover
    _IMPORT_ERROR = exc

    def _missing_extension(*args, **kwargs):
        raise ImportError(
            "expertep_cpp is not built. Run `python setup.py develop` or "
            "`pip install -e .` from /export/lyj/ep/expertep first."
        ) from _IMPORT_ERROR

    Buffer = _missing_extension
    Config = _missing_extension
    EventHandle = _missing_extension
    ExpertBufferRole = None
    empty_symmetric_like = _missing_extension
    empty_symmetric_uint64 = _missing_extension
    finalize_nccl = _missing_extension
    finalize_nvshmem = _missing_extension
    get_nccl_unique_id = _missing_extension
    get_nvshmem_unique_id = _missing_extension
    init_nccl = _missing_extension
    init_nvshmem = _missing_extension
    nvshmem_barrier = _missing_extension
    EXPERT_MOVE_COLS = 13
    ACCEPT_MOVE_COLS = 10

__all__ = [
    "ACCEPT_MOVE_COLS",
    "EXPERT_MOVE_COLS",
    "Buffer",
    "Config",
    "EventHandle",
    "ExpertBufferRole",
    "empty_symmetric_like",
    "empty_symmetric_uint64",
    "finalize_nccl",
    "finalize_nvshmem",
    "get_nccl_unique_id",
    "get_nvshmem_unique_id",
    "init_nccl",
    "init_nvshmem",
    "nvshmem_barrier",
]
