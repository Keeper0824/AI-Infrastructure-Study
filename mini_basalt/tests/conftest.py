"""Pytest 公共夹具与 CPU/GPU Marker 自动跳过逻辑。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

MINI_BASALT_ROOT = Path(__file__).resolve().parents[1]
if str(MINI_BASALT_ROOT) not in sys.path:
    sys.path.insert(0, str(MINI_BASALT_ROOT))

from analysis.common import load_yaml  # noqa: E402


def _detect_cuda() -> tuple[bool, str]:
    if os.environ.get("MINI_BASALT_FORCE_NO_GPU", "").strip() in {"1", "true", "yes"}:
        return False, "GPU disabled via MINI_BASALT_FORCE_NO_GPU=1"
    try:
        import torch
    except ImportError as exc:
        return False, f"PyTorch not installed ({exc})"
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is False (no visible CUDA GPU)"
    try:
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        return True, f"CUDA available: {name} (sm_{cap[0]}{cap[1]})"
    except Exception as exc:  # noqa: BLE001
        return False, f"CUDA device query failed: {type(exc).__name__}: {exc}"


CUDA_AVAILABLE, CUDA_STATUS_REASON = _detect_cuda()


def pytest_report_header(config: pytest.Config) -> list[str]:
    return [f"mini_basalt gpu_status: {CUDA_STATUS_REASON}"]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if CUDA_AVAILABLE:
        return
    skip_gpu = pytest.mark.skip(reason=f"[auto-skip gpu] {CUDA_STATUS_REASON}")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


@pytest.fixture(scope="session")
def project_root() -> Path:
    return MINI_BASALT_ROOT


@pytest.fixture(scope="session")
def has_cuda() -> bool:
    return CUDA_AVAILABLE


@pytest.fixture(scope="session")
def smoke_config() -> dict[str, Any]:
    return load_yaml(MINI_BASALT_ROOT / "configs" / "smoke.yaml")


@pytest.fixture(scope="session")
def granite_config() -> dict[str, Any]:
    return load_yaml(MINI_BASALT_ROOT / "configs" / "granite.yaml")


@pytest.fixture(scope="session")
def sweep_config() -> dict[str, Any]:
    return load_yaml(MINI_BASALT_ROOT / "configs" / "sweep.yaml")
