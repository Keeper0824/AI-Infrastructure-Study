#!/usr/bin/env python3
"""Mini-Basalt 本地自动回归入口（区分 CPU / GPU 套件，无 GPU 自动 skip 并记录原因）。

标准用法（在 mini_basalt/ 目录下执行）：
    python tools/regress.py --suite smoke
    python tools/regress.py --suite cpu
    python tools/regress.py --suite gpu
    python tools/regress.py --suite all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.common import make_run_dir, write_json, write_manifest  # noqa: E402


def _probe_gpu() -> tuple[bool, str]:
    if os.environ.get("MINI_BASALT_FORCE_NO_GPU", "").strip() in {"1", "true", "yes"}:
        return False, "GPU disabled via MINI_BASALT_FORCE_NO_GPU=1"
    try:
        import torch
    except ImportError as exc:
        return False, f"PyTorch not installed ({exc})"
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is False"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    return True, f"{name} (sm_{cap[0]}{cap[1]})"


def build_pytest_command(suite: str, extra_args: list[str], has_gpu: bool) -> tuple[list[str], str | None]:
    """按套件与 GPU 可用性组装 pytest 命令；若无 GPU 且仅请求 gpu 套件则返回 skip 原因。"""
    base = [sys.executable, "-m", "pytest"]
    if suite == "cpu":
        return base + ["-m", "cpu and not slow", *extra_args], None
    if suite == "gpu":
        if not has_gpu:
            return [], "Requested gpu suite, but no CUDA GPU is available; skipped cleanly."
        return base + ["-m", "gpu and not slow", *extra_args], None
    if suite == "smoke":
        marker = "not slow" if has_gpu else "cpu and not slow"
        return base + ["-m", marker, *extra_args], None
    if suite == "all":
        return base + [*extra_args], None
    raise ValueError(f"Unsupported suite: {suite}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mini-Basalt automated regression runner.")
    parser.add_argument(
        "--suite",
        choices=("smoke", "cpu", "gpu", "all"),
        default="smoke",
        help="Regression suite to execute (default: smoke).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/raw/regress"),
        help="Root directory for non-overwriting regression logs.",
    )
    parser.add_argument(
        "--pytest-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional arguments forwarded to pytest.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    has_gpu, gpu_reason = _probe_gpu()
    run_id, run_dir = make_run_dir(args.out, prefix=f"regress_{args.suite}")

    cmd, skip_reason = build_pytest_command(args.suite, list(args.pytest_args), has_gpu)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "suite": args.suite,
        "has_gpu": has_gpu,
        "gpu_status": gpu_reason,
        "command": cmd,
        "skipped": skip_reason is not None,
        "skip_reason": skip_reason,
        "returncode": 0,
    }

    if skip_reason is not None:
        print(f"[regress] SKIPPED: {skip_reason}")
        write_json(run_dir / "summary.json", summary)
        write_manifest(
            run_dir,
            run_id=run_id,
            experiment=f"regress_{args.suite}",
            command=[sys.executable, *sys.argv],
            artifacts={"summary": str(run_dir / "summary.json")},
            notes=[skip_reason],
        )
        return 0

    print(f"[regress] GPU={has_gpu} ({gpu_reason})")
    print(f"[regress] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)

    log_path = run_dir / "pytest_output.log"
    log_path.write_text(
        f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}\n",
        encoding="utf-8",
    )
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)

    # pytest exit code 5 表示未收集到匹配用例（非失败），在此单独记录
    summary["returncode"] = int(proc.returncode)
    summary["log_file"] = str(log_path)
    write_json(run_dir / "summary.json", summary)
    write_manifest(
        run_dir,
        run_id=run_id,
        experiment=f"regress_{args.suite}",
        command=[sys.executable, *sys.argv],
        artifacts={
            "summary": str(run_dir / "summary.json"),
            "log": str(log_path),
        },
        notes=[f"gpu_status: {gpu_reason}"],
    )
    print(f"[regress] Report saved -> {run_dir / 'summary.json'} (rc={proc.returncode})")
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
