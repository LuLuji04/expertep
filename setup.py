import importlib.util
import os
from pathlib import Path

import setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent


def requested_backends() -> set[str]:
    value = os.getenv("BACKEND", "auto")
    backends = {item.strip().lower() for item in value.split(",") if item.strip()}
    return backends or {"auto"}


def wants_tent(backends: set[str]) -> bool:
    return bool(backends & {"auto", "tent", "mooncake", "mooncake_tent"})


def find_nvshmem_dir() -> str:
    env_dir = os.getenv("NVSHMEM_DIR")
    if env_dir:
        return env_dir
    spec = importlib.util.find_spec("nvidia.nvshmem")
    if spec is None or spec.submodule_search_locations is None:
        raise ModuleNotFoundError(
            "NVSHMEM_DIR is not set and nvidia.nvshmem is not installed")
    return spec.submodule_search_locations[0]


def find_nvshmem_host_lib(nvshmem_dir: str) -> str:
    for path in Path(nvshmem_dir, "lib").glob("libnvshmem_host.so*"):
        return path.name
    raise FileNotFoundError("libnvshmem_host.so not found under NVSHMEM_DIR/lib")


def find_nccl_dir() -> str:
    env_dir = os.getenv("NCCL_DIR")
    if env_dir:
        return env_dir
    spec = importlib.util.find_spec("nvidia.nccl")
    if spec is not None and spec.submodule_search_locations is not None:
        return spec.submodule_search_locations[0]
    for candidate in ("/usr/local/cuda", "/usr"):
        if Path(candidate, "include", "nccl.h").exists():
            return candidate
    raise ModuleNotFoundError(
        "NCCL_DIR is not set and nvidia.nccl is not installed")


def find_nccl_lib(nccl_dir: str) -> str:
    lib_dir = Path(nccl_dir, "lib")
    for path in sorted(lib_dir.glob("libnccl.so*")):
        if path.is_file() or path.is_symlink():
            return path.name
    raise FileNotFoundError("libnccl.so not found under NCCL_DIR/lib")


def find_mooncake_tent() -> dict[str, str] | None:
    source_candidates = []
    build_candidates = []

    mooncake_dir = os.getenv("MOONCAKE_DIR")
    if mooncake_dir:
        source_candidates.append(Path(mooncake_dir))
        build_candidates.append(Path(mooncake_dir) / "build")

    mooncake_build_dir = os.getenv("MOONCAKE_BUILD_DIR")
    if mooncake_build_dir:
        build_path = Path(mooncake_build_dir)
        build_candidates.insert(0, build_path)
        if not mooncake_dir and build_path.name == "build":
            source_candidates.insert(0, build_path.parent)

    default_source = ROOT.parent / "Mooncake"
    source_candidates.append(default_source)
    build_candidates.append(default_source / "build")

    for source_dir in source_candidates:
        include_dir = source_dir / "mooncake-transfer-engine" / "tent" / "include"
        if not (include_dir / "tent" / "transfer_engine.h").exists():
            continue
        for build_dir in build_candidates:
            lib_dir = build_dir / "mooncake-transfer-engine" / "tent" / "src"
            lib_path = lib_dir / "libtent_shared.so"
            if not lib_path.exists():
                continue
            return {
                "include_dir": str(include_dir),
                "lib_dir": str(lib_dir),
                "common_lib_dir": str(build_dir / "mooncake-common"),
                "cuda_plugin_dir": str(
                    build_dir / "mooncake-transfer-engine" / "tent" /
                    "plugins" / "cuda"
                ),
            }
    return None


if __name__ == "__main__":
    backends = requested_backends()
    nvshmem_dir = find_nvshmem_dir()
    nvshmem_host_lib = find_nvshmem_host_lib(nvshmem_dir)
    nccl_dir = find_nccl_dir()
    nccl_lib = find_nccl_lib(nccl_dir)
    mooncake_tent = find_mooncake_tent() if wants_tent(backends) else None

    os.environ["TORCH_CUDA_ARCH_LIST"] = os.getenv("TORCH_CUDA_ARCH_LIST", "9.0")

    cxx_flags = [
        "-O3",
        "-std=c++17",
        "-Wno-deprecated-declarations",
        "-Wno-unused-variable",
    ]
    nvcc_flags = [
        "-O3",
        "-std=c++17",
        "-rdc=true",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-Xcompiler",
        "-O3",
    ]

    include_dirs = [
        str(ROOT / "include"),
        str(ROOT / "csrc"),
        f"{nvshmem_dir}/include",
        f"{nccl_dir}/include",
    ]
    library_dirs = [f"{nvshmem_dir}/lib", f"{nccl_dir}/lib"]
    extra_link_args = [
        "-lcuda",
        f"-l:{nvshmem_host_lib}",
        "-l:libnvshmem_device.a",
        f"-l:{nccl_lib}",
        f"-Wl,-rpath,{nvshmem_dir}/lib",
        f"-Wl,-rpath,{nccl_dir}/lib",
    ]
    if mooncake_tent is not None:
        cxx_flags.append("-DEXPERTEP_USE_TENT")
        include_dirs.append(mooncake_tent["include_dir"])
        library_dirs.append(mooncake_tent["lib_dir"])
        extra_link_args.extend([
            "-l:libtent_shared.so",
            f"-Wl,-rpath,{mooncake_tent['lib_dir']}",
            f"-Wl,-rpath,{mooncake_tent['common_lib_dir']}",
            f"-Wl,-rpath,{mooncake_tent['cuda_plugin_dir']}",
        ])
        print(
            "Building ExpertEP with Mooncake TENT from "
            f"{mooncake_tent['lib_dir']}"
        )
    else:
        if wants_tent(backends):
            print(
                "Mooncake TENT libtent_shared.so not found; "
                "method=tent will keep stub behavior"
            )
        else:
            print(
                f"BACKEND={','.join(sorted(backends))} does not request TENT; "
                "method=tent will keep stub behavior"
            )

    sources = [
        str(ROOT / "csrc/expertep.cpp"),
        str(ROOT / "csrc/expertep_py.cpp"),
        str(ROOT / "csrc/nccl/backend.cpp"),
        str(ROOT / "csrc/tent/backend.cpp"),
        str(ROOT / "csrc/nvshmem/expert_inter.cu"),
        str(ROOT / "csrc/nvshmem/expert_intra.cu"),
    ]

    setuptools.setup(
        name="expertep",
        version="0.1.0",
        packages=["expertep"],
        package_dir={"expertep": "python"},
        ext_modules=[
            CUDAExtension(
                name="expertep_cpp",
                sources=sources,
                include_dirs=include_dirs,
                library_dirs=library_dirs,
                extra_compile_args={
                    "cxx": cxx_flags,
                    "nvcc": nvcc_flags,
                    "nvcc_dlink": [
                        "-dlink",
                        f"-L{nvshmem_dir}/lib",
                        "-lnvshmem_device",
                    ],
                },
                extra_link_args=extra_link_args,
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )
