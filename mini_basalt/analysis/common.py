"""Mini-Basalt 公共工程基础模块：计时、精度评估、序列化、哈希与防覆盖 manifest 落盘。"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import random
import statistics
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import yaml

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only minimal fallback
    torch = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 确定性种子与配置读取
# ---------------------------------------------------------------------------


def set_deterministic_seed(seed: int) -> None:
    """统一固定 Python / NumPy / PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置文件并返回字典。"""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return {} if data is None else dict(data)


# ---------------------------------------------------------------------------
# 哈希与防覆盖 run_id 目录生成
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_bytes(canonical.encode("utf-8"))


def generate_run_id(prefix: str = "run") -> str:
    """生成带 UTC 时间戳与短随机后缀的唯一 run_id。"""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    clean_prefix = prefix.strip().replace(" ", "_")
    return f"{clean_prefix}_{stamp}_{suffix}" if clean_prefix else f"{stamp}_{suffix}"


def make_run_dir(
    root: str | Path,
    prefix: str = "run",
    run_id: str | None = None,
) -> tuple[str, Path]:
    """在 root 下创建防覆盖的独占运行目录，若目标目录已存在则抛出 FileExistsError。"""
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    chosen_id = run_id or generate_run_id(prefix=prefix)
    target = base / chosen_id
    target.mkdir(parents=False, exist_ok=False)
    return chosen_id, target


# ---------------------------------------------------------------------------
# JSON / JSONL / CSV 读写与结构化事件记录器
# ---------------------------------------------------------------------------


def write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=indent, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return target


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(dict(rec), ensure_ascii=False, default=str) + "\n")
    return target


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), ensure_ascii=False, default=str) + "\n")
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                records.append(json.loads(text))
    return records


def write_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError("Cannot infer CSV fieldnames from empty rows.")
        seen: list[str] = []
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.append(key)
        fieldnames = seen
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))
    return target


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class EventLogger:
    """轻量只读/只追加 JSONL 事件记录器，自动补充单调纳秒时间戳。"""

    def __init__(self, path: str | Path, *, overwrite: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and self.path.exists():
            self.path.unlink()
        self._records: list[dict[str, Any]] = []

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "ts_ns": time.perf_counter_ns(),
            "event": event_type,
            **fields,
        }
        self._records.append(record)
        append_jsonl(self.path, record)
        return record

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self._records)


# ---------------------------------------------------------------------------
# CUDA Event + 边界同步墙钟计时封装（禁止在被测函数内插入逐算子同步）
# ---------------------------------------------------------------------------


@dataclass
class TimingResult:
    """统一计时统计结果（单位统一毫秒 ms）。"""

    device: str
    warmup: int
    repeat: int
    wall_ms_samples: list[float]
    cuda_ms_samples: list[float] | None = None
    wall_ms_median: float = 0.0
    wall_ms_mean: float = 0.0
    wall_ms_min: float = 0.0
    wall_ms_max: float = 0.0
    cuda_ms_median: float | None = None
    cuda_ms_mean: float | None = None
    cuda_ms_min: float | None = None
    cuda_ms_max: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sync_cuda_if_needed(use_cuda: bool, device_index: int | None = None) -> None:
    if use_cuda and torch is not None:
        torch.cuda.synchronize(device_index)


def time_callable(
    fn: Callable[[], Any],
    *,
    warmup: int = 2,
    repeat: int = 5,
    use_cuda: bool | None = None,
    device_index: int | None = None,
) -> TimingResult:
    """同时采集 CUDA Event 设备耗时与边界同步墙钟耗时。

    计时纪律（对齐规划 2.3 节）：
    - 先执行 warmup 轮次预热（不计入样本）；
    - 每轮仅在测量边界做 synchronize，不在 fn 内部插入逐算子同步；
    - 返回中位数、均值、极值与全部原始样本，避免样本不足时伪造 P99。
    """
    if repeat <= 0:
        raise ValueError(f"repeat must be positive, got {repeat}")
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")

    cuda_available = bool(torch is not None and torch.cuda.is_available())
    do_cuda = cuda_available if use_cuda is None else bool(use_cuda)
    if do_cuda and not cuda_available:
        raise RuntimeError("CUDA timing requested, but torch.cuda.is_available() is False.")

    for _ in range(warmup):
        fn()
    _sync_cuda_if_needed(do_cuda, device_index)

    wall_samples: list[float] = []
    cuda_samples: list[float] | None = [] if do_cuda else None

    for _ in range(repeat):
        if do_cuda and torch is not None:
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            _sync_cuda_if_needed(True, device_index)
            t0_ns = time.perf_counter_ns()
            start_evt.record()
            fn()
            end_evt.record()
            _sync_cuda_if_needed(True, device_index)
            t1_ns = time.perf_counter_ns()
            wall_samples.append((t1_ns - t0_ns) / 1e6)
            assert cuda_samples is not None
            cuda_samples.append(float(start_evt.elapsed_time(end_evt)))
        else:
            t0_ns = time.perf_counter_ns()
            fn()
            t1_ns = time.perf_counter_ns()
            wall_samples.append((t1_ns - t0_ns) / 1e6)

    result = TimingResult(
        device=f"cuda:{device_index or 0}" if do_cuda else "cpu",
        warmup=warmup,
        repeat=repeat,
        wall_ms_samples=wall_samples,
        cuda_ms_samples=cuda_samples,
        wall_ms_median=float(statistics.median(wall_samples)),
        wall_ms_mean=float(statistics.fmean(wall_samples)),
        wall_ms_min=float(min(wall_samples)),
        wall_ms_max=float(max(wall_samples)),
    )
    if cuda_samples is not None:
        result.cuda_ms_median = float(statistics.median(cuda_samples))
        result.cuda_ms_mean = float(statistics.fmean(cuda_samples))
        result.cuda_ms_min = float(min(cuda_samples))
        result.cuda_ms_max = float(max(cuda_samples))
    return result


# ---------------------------------------------------------------------------
# 数值精度评估（兼容 C2 accuracy.py 指标口径）
# ---------------------------------------------------------------------------


@dataclass
class AccuracyMetrics:
    max_abs_err: float
    rmse: float
    rel_l2: float
    has_nan: bool
    has_inf: bool
    numel: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_accuracy_metrics(actual: Any, reference: Any) -> AccuracyMetrics:
    """在 FP64 下计算 max_abs_err / RMSE / rel_L2，并检查 NaN/Inf。"""
    if torch is not None and isinstance(actual, torch.Tensor):
        a = actual.detach().to(dtype=torch.float64, device="cpu")
        r = reference.detach().to(dtype=torch.float64, device="cpu")
        if a.shape != r.shape:
            raise ValueError(f"Shape mismatch: actual {tuple(a.shape)} vs reference {tuple(r.shape)}")
        has_nan = bool(torch.isnan(a).any().item() or torch.isnan(r).any().item())
        has_inf = bool(torch.isinf(a).any().item() or torch.isinf(r).any().item())
        diff = a - r
        max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
        rmse = float(torch.sqrt(torch.mean(diff * diff)).item()) if diff.numel() > 0 else 0.0
        ref_norm = float(torch.linalg.vector_norm(r).item()) if r.numel() > 0 else 0.0
        diff_norm = float(torch.linalg.vector_norm(diff).item()) if diff.numel() > 0 else 0.0
        rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else (0.0 if diff_norm == 0.0 else float("inf"))
        return AccuracyMetrics(
            max_abs_err=max_abs,
            rmse=rmse,
            rel_l2=rel_l2,
            has_nan=has_nan,
            has_inf=has_inf,
            numel=int(a.numel()),
        )

    a_np = np.asarray(actual, dtype=np.float64)
    r_np = np.asarray(reference, dtype=np.float64)
    if a_np.shape != r_np.shape:
        raise ValueError(f"Shape mismatch: actual {a_np.shape} vs reference {r_np.shape}")
    has_nan = bool(np.isnan(a_np).any() or np.isnan(r_np).any())
    has_inf = bool(np.isinf(a_np).any() or np.isinf(r_np).any())
    diff_np = a_np - r_np
    max_abs = float(np.max(np.abs(diff_np))) if diff_np.size > 0 else 0.0
    rmse = float(np.sqrt(np.mean(diff_np * diff_np))) if diff_np.size > 0 else 0.0
    ref_norm = float(np.linalg.norm(r_np))
    diff_norm = float(np.linalg.norm(diff_np))
    rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else (0.0 if diff_norm == 0.0 else float("inf"))
    return AccuracyMetrics(
        max_abs_err=max_abs,
        rmse=rmse,
        rel_l2=rel_l2,
        has_nan=has_nan,
        has_inf=has_inf,
        numel=int(a_np.size),
    )


# ---------------------------------------------------------------------------
# 实验元数据 Manifest 落盘（供题 27 audit.py 追溯）
# ---------------------------------------------------------------------------


@dataclass
class RunManifest:
    run_id: str
    experiment: str
    command: list[str]
    created_at_utc: str
    cwd: str
    cwd_is_windows_mount: bool
    seed: int | None = None
    model_name: str | None = None
    model_revision: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    input_hashes: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    env: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def write_manifest(
    run_dir: str | Path,
    *,
    run_id: str,
    experiment: str,
    command: Sequence[str],
    config: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    artifacts: Mapping[str, str] | None = None,
    seed: int | None = None,
    model_name: str | None = None,
    model_revision: str | None = None,
    notes: Sequence[str] | None = None,
    include_env: bool = True,
) -> Path:
    """将完整实验元数据与输入/输出哈希落盘到 run_dir/manifest.json。"""
    env_payload: dict[str, Any] = {}
    if include_env:
        from env.collect_env import collect_environment

        env_payload = collect_environment(repo_dir=PROJECT_ROOT)

    cwd_str = str(Path.cwd().resolve())
    manifest = RunManifest(
        run_id=run_id,
        experiment=experiment,
        command=list(command),
        created_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        cwd=cwd_str,
        cwd_is_windows_mount=cwd_str.startswith("/mnt/"),
        seed=seed,
        model_name=model_name,
        model_revision=model_revision,
        config=dict(config or {}),
        input_hashes=dict(input_hashes or {}),
        artifacts=dict(artifacts or {}),
        env=env_payload,
        notes=list(notes or []),
    )
    return write_json(Path(run_dir) / "manifest.json", asdict(manifest))
