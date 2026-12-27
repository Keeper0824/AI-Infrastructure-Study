#!/usr/bin/env python3
"""收集并导出本机 Python / CUDA / PyTorch / Triton / vLLM / Transformers / GPU / Git 环境快照。

标准用法（在 mini_basalt/ 目录下运行）：
    python env/collect_env.py --out env/versions.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

TRACKED_MODULES: tuple[str, ...] = (
    "torch",
    "triton",
    "vllm",
    "transformers",
    "numpy",
    "yaml",
    "pytest",
    "matplotlib",
    "flashinfer",
)


def _run_cmd(cmd: list[str], cwd: Path | None = None, timeout: float = 5.0) -> str | None:
    """安全执行只读命令行探测，失败时返回 None。"""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (proc.stdout or proc.stderr or "").strip()
    return output if proc.returncode == 0 and output else None


def _inspect_module(name: str) -> dict[str, Any]:
    """收集单个 Python 模块的版本与源码 __file__ 路径。"""
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        return {
            "installed": False,
            "version": None,
            "file": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "installed": True,
        "version": getattr(mod, "__version__", None),
        "file": getattr(mod, "__file__", None),
    }


def _collect_git_info(repo_dir: Path) -> dict[str, Any]:
    commit = _run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir)
    short_commit = _run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir)
    branch = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir)
    status = _run_cmd(["git", "status", "--porcelain"], cwd=repo_dir)
    return {
        "commit": commit,
        "short_commit": short_commit,
        "branch": branch,
        "is_dirty": bool(status) if commit is not None else None,
    }


def _collect_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": False,
        "torch_cuda_version": None,
        "cudnn_version": None,
        "nvcc_version": _run_cmd(["nvcc", "--version"]),
        "driver_version": _run_cmd(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        ),
        "device_count": 0,
        "devices": [],
    }
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info

    info["torch_cuda_version"] = getattr(torch.version, "cuda", None)
    try:
        info["cudnn_version"] = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        info["cudnn_version"] = None

    cuda_ok = bool(torch.cuda.is_available())
    info["cuda_available"] = cuda_ok
    if not cuda_ok:
        return info

    count = int(torch.cuda.device_count())
    info["device_count"] = count
    devices: list[dict[str, Any]] = []
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        major, minor = int(props.major), int(props.minor)
        total_bytes = int(props.total_memory)
        devices.append(
            {
                "index": idx,
                "name": props.name,
                "total_memory_bytes": total_bytes,
                "total_memory_mib": round(total_bytes / (1024**2), 2),
                "total_memory_gib": round(total_bytes / (1024**3), 2),
                "compute_capability": [major, minor],
                "sm_arch": f"sm_{major}{minor}",
                "multi_processor_count": int(props.multi_processor_count),
            }
        )
    info["devices"] = devices
    return info


def collect_environment(repo_dir: Path | None = None) -> dict[str, Any]:
    """收集完整环境清单字典，可供 manifest 复用。"""
    resolved_cwd = Path.cwd().resolve()
    git_dir = (repo_dir or resolved_cwd).resolve()

    modules = {name: _inspect_module(name) for name in TRACKED_MODULES}
    gpu = _collect_gpu_info()
    git = _collect_git_info(git_dir)

    return {
        "schema_version": 1,
        "collected_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cwd": str(resolved_cwd),
            "cwd_is_windows_mount": str(resolved_cwd).startswith("/mnt/"),
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "git": git,
        "gpu": gpu,
        "modules": modules,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect Mini-Basalt runtime environment versions and hardware metadata."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("env/versions.json"),
        help="Output JSON path (default: env/versions.json).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress concise stdout summary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = collect_environment()
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.quiet:
        mods = payload["modules"]
        gpu_devs = payload["gpu"]["devices"]
        gpu_desc = (
            f"{gpu_devs[0]['name']} ({gpu_devs[0]['sm_arch']}, {gpu_devs[0]['total_memory_gib']} GiB)"
            if gpu_devs
            else "No CUDA GPU detected"
        )
        print(f"[collect_env] Saved -> {out_path}")
        print(
            f"  Python={payload['python']['version']} | "
            f"PyTorch={mods['torch']['version']} | "
            f"CUDA={payload['gpu']['torch_cuda_version']} | "
            f"Triton={mods['triton']['version']} | "
            f"vLLM={mods['vllm']['version']} | "
            f"Transformers={mods['transformers']['version']}"
        )
        print(f"  GPU={gpu_desc} | Git={payload['git']['short_commit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
