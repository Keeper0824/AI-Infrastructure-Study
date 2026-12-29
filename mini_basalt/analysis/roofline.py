"""题 04：Roofline 算术强度、拐点与理论时间下界建模及绘图外壳。

参考规划与教材：
- 规划文档：实习规划.md 题 04
- 教材参考：experiments/ch04/04-03/run.py, ch08/08-01/efficiency.py
  （禁止直接套用教材外置显卡参数，必须由 bench/roofline.py 实测本机 RTX 5070 Ti）
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from analysis.common import read_csv

Regime = Literal["compute-bound", "memory-bound", "ridge"]


@dataclass(frozen=True)
class HardwareCalibration:
    """本机实测可持续算力 P_sust 与显存带宽 BW_sust 校准结果。"""

    device_name: str
    dtype: str
    peak_sust_flops_per_s: float
    bw_sust_bytes_per_s: float
    gemm_shape: tuple[int, int, int]
    bw_buffer_bytes: int
    warmup: int = 2
    repeat: int = 5

    @property
    def peak_sust_tflops(self) -> float:
        return self.peak_sust_flops_per_s / 1e12

    @property
    def bw_sust_gbps(self) -> float:
        return self.bw_sust_bytes_per_s / 1e9

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["peak_sust_tflops"] = self.peak_sust_tflops
        data["bw_sust_gbps"] = self.bw_sust_gbps
        return data


@dataclass
class RooflinePoint:
    """单个工作负载点（Prefill 或单步 Decode）的 Roofline 预测与实测对照记录。"""

    label: str
    phase: Literal["prefill", "decode"]
    batch_size: int
    seq_len: int
    flops: float
    bytes_moved: float
    arithmetic_intensity: float
    ai_ridge: float
    t_compute_ms: float
    t_memory_ms: float
    t_floor_ms: float
    predicted_regime: Regime
    measured_cuda_ms: float | None = None
    measured_wall_ms: float | None = None
    efficiency_vs_floor: float | None = None
    gap_ratio: float | None = None

    def attach_measurement(self, cuda_ms: float | None, wall_ms: float) -> None:
        """挂载实测时间并计算效率与偏差倍率（用于挑出偏差最大点做 NCU/NSYS 归因）。"""
        self.measured_cuda_ms = cuda_ms
        self.measured_wall_ms = wall_ms
        ref_ms = cuda_ms if (cuda_ms is not None and cuda_ms > 0.0) else wall_ms
        if ref_ms > 0.0 and self.t_floor_ms > 0.0:
            self.efficiency_vs_floor = self.t_floor_ms / ref_ms
            self.gap_ratio = ref_ms / self.t_floor_ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 核心 TODO：Roofline 算术强度、拐点与理论时间下界计算
# ---------------------------------------------------------------------------


def compute_arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    """计算算术强度 `AI`（单位：FLOP/byte）。

    契约与边界：
    - `flops >= 0.0`，`bytes_moved > 0.0`；不合法时抛出 `ValueError`。
    - 返回浮点数 `AI`（FLOP/byte）。
    - 验收标准：见 `实习规划.md` 题 04 与 `tests/test_roofline.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q04-ROOF-1): Compute arithmetic intensity AI (FLOP/byte) with input validation"
    # )
    if flops < 0.0:
        raise ValueError("flops must be non-negative")
    if bytes_moved <= 0.0:
        raise ValueError("bytes_moved must be positive")
    return flops / bytes_moved


def compute_ridge_point(
    peak_sust_flops_per_s: float,
    bw_sust_bytes_per_s: float,
) -> float:
    """计算本机实测 Roofline 拐点算术强度 `AI*`（单位：FLOP/byte）。

    契约与边界：
    - `peak_sust_flops_per_s > 0.0`（本机实测可持续算力，禁止硬编码纸面峰值）；
    - `bw_sust_bytes_per_s > 0.0`（本机超 L2 大数组实测带宽）；
    - 非正输入抛出 `ValueError`。
    - 返回浮点数 `AI*`（FLOP/byte）。
    """
    # raise NotImplementedError(
    #     "TODO(Q04-ROOF-2): Compute hardware ridge arithmetic intensity AI* = P_sust / BW_sust"
    # )
    if peak_sust_flops_per_s <= 0.0:
        raise ValueError("peak_sust_flops_per_s must be positive")
    if bw_sust_bytes_per_s <= 0.0:
        raise ValueError("bw_sust_bytes_per_s must be positive")
    return peak_sust_flops_per_s / bw_sust_bytes_per_s


def predict_time_floor(
    *,
    label: str,
    phase: Literal["prefill", "decode"],
    batch_size: int,
    seq_len: int,
    flops: float,
    bytes_moved: float,
    calibration: HardwareCalibration,
    ridge_rel_tol: float = 1e-6,
) -> RooflinePoint:
    """基于本机校准参数预测单次前向的 Roofline 理论时间下界与瓶颈类型。

    契约与输入/输出：
    - 输入工作负载的 `flops`（总有效矩阵 FLOPs）与 `bytes_moved`（总数据搬运字节）及 `calibration`。
    - 返回 `RooflinePoint`（时间单位统一为毫秒 `ms`）：
      - `arithmetic_intensity` (`AI`) 与 `ai_ridge` (`AI*`)；
      - `t_compute_ms`（纯算力下界，ms）；
      - `t_memory_ms`（纯带宽下界，ms）；
      - `t_floor_ms`（`max(t_compute_ms, t_memory_ms)`，ms）；
      - `predicted_regime`：当 `AI` 与 `AI*` 相对差距在 `ridge_rel_tol` 内判 `"ridge"`，
        高于拐点判 `"compute-bound"`，低于拐点判 `"memory-bound"`。

    关键约束：
    - 必须校验 `flops >= 0`, `bytes_moved > 0` 与 `calibration` 参数为正。
    - 注意若后续实测时间远高于 `t_floor_ms`（例如小 batch Launch Gap / Python 调度开销），
      应如实归因，绝不强行贴 `"memory-bound"` 标签。
    - 验收标准：见 `实习规划.md` 题 04 与 `tests/test_roofline.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q04-ROOF-3): Predict compute/memory bounds, t_floor_ms, and bottleneck regime"
    # )
    if flops < 0.0:
        raise ValueError("flops must be non-negative")
    if bytes_moved <= 0.0:
        raise ValueError("bytes_moved must be positive")
    if calibration.peak_sust_flops_per_s <= 0.0:
        raise ValueError("calibration.peak_sust_flops_per_s must be positive")
    if calibration.bw_sust_bytes_per_s <= 0.0:
        raise ValueError("calibration.bw_sust_bytes_per_s must be positive")
    
    return RooflinePoint(
        label=label,
        phase=phase,
        batch_size=batch_size,
        seq_len=seq_len,
        flops=flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=compute_arithmetic_intensity(flops, bytes_moved),
        ai_ridge=compute_ridge_point(calibration.peak_sust_flops_per_s, calibration.bw_sust_bytes_per_s),
        t_compute_ms=(flops / calibration.peak_sust_flops_per_s) * 1000.0,
        t_memory_ms=(bytes_moved / calibration.bw_sust_bytes_per_s) * 1000.0,
        t_floor_ms=max((flops / calibration.peak_sust_flops_per_s) * 1000.0, (bytes_moved / calibration.bw_sust_bytes_per_s) * 1000.0),
        predicted_regime=(
            "ridge" if abs(compute_arithmetic_intensity(flops, bytes_moved) - compute_ridge_point(calibration.peak_sust_flops_per_s, calibration.bw_sust_bytes_per_s))/compute_ridge_point(calibration.peak_sust_flops_per_s, calibration.bw_sust_bytes_per_s) <= ridge_rel_tol
            else "compute-bound" if compute_arithmetic_intensity(flops, bytes_moved) > compute_ridge_point(calibration.peak_sust_flops_per_s, calibration.bw_sust_bytes_per_s)
            else "memory-bound"
        )
    )


# ---------------------------------------------------------------------------
# 异常点筛选与“预测 vs 实测”绘图外壳（AI 完整实现）
# ---------------------------------------------------------------------------


def find_max_deviation_point(points: Sequence[RooflinePoint]) -> RooflinePoint:
    """从已挂载实测值的 RooflinePoint 列表中定位预测与实测偏差倍率最大的单个点。"""
    measured = [p for p in points if p.gap_ratio is not None]
    if not measured:
        raise ValueError("No RooflinePoint contains attached measured timings.")
    return max(measured, key=lambda p: abs((p.gap_ratio or 1.0) - 1.0))


def plot_roofline_comparison(
    csv_path: Path,
    out_path: Path,
    *,
    subtitle: str = "",
) -> Path:
    """绘制 Prefill / Decode 预测下界 `t_floor_ms` vs 实测耗时对比图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(csv_path)
    if not rows:
        raise ValueError(f"Empty roofline CSV: {csv_path}")

    labels = [r["label"] for r in rows]
    t_floor = [float(r["t_floor_ms"]) for r in rows]
    t_cuda = [float(r["measured_cuda_ms"]) if r.get("measured_cuda_ms") not in ("", "None", None) else 0.0 for r in rows]
    t_wall = [float(r["measured_wall_ms"]) if r.get("measured_wall_ms") not in ("", "None", None) else 0.0 for r in rows]

    xs = list(range(len(labels)))
    width = 0.27

    fig, ax = plt.subplots(figsize=(max(8.0, 1.15 * len(labels)), 4.8))
    ax.bar([x - width for x in xs], t_floor, width=width, label="Predicted t_floor (ms)")
    ax.bar(xs, t_cuda, width=width, label="Measured CUDA Event (ms)")
    ax.bar([x + width for x in xs], t_wall, width=width, label="Measured Wall Sync (ms)")

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Latency (ms)")
    title = "Q04 Roofline: Predicted Lower Bound vs Measured Latency"
    if subtitle:
        title = f"{title}\n{subtitle}"
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
