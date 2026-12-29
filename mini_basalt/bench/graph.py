#!/usr/bin/env python3
"""题 09（P1 加分）：GPU 输入准备与 CUDA Graph 捕获 / 重放 / Padding / 回退盈亏点建模。

标准用法（完成 TODO 后在 mini_basalt/ 下运行）：
    python -m pytest tests/test_graph.py
    python bench/graph.py --buckets 1 4 16 --out results/raw/09
    python bench/graph.py --buckets 1 4 16 --profile --out results/raw/09

上游源码与参考：
- vllm/v1/worker/gpu/model_runner.py (`GPUModelRunner.prepare_inputs`, `capture_model`)
- vllm/compilation/cuda_graph.py (`CUDAGraphWrapper.__call__`)
- 教材：experiments/ch05/05-08/run.py
- 规划文档：实习规划.md 题 09
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.common import (  # noqa: E402
    set_deterministic_seed,
    time_callable,
    write_csv,
    write_json,
    write_manifest,
)
from labs.tiny_decoder import RMSNorm  # noqa: E402

BreakevenStatus = Literal["breakeven", "no_breakeven"]


# ---------------------------------------------------------------------------
# 轻量静态 FFN 堆叠负载与数据结构（AI 完整实现）
# ---------------------------------------------------------------------------


class _StaticFFNLayer(nn.Module):
    """单层无动态分支 Pre-Norm RMSNorm + SwiGLU FFN（对齐 Granite 隐维与专家中间维）。"""

    def __init__(self, hidden_size: int, ffn_hidden_size: int, rms_norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(ffn_hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class SmallFFNStack(nn.Module):
    """用于实测小 batch Launch Gap 与 CUDA Graph 收益的多层静态前馈栈。

    说明：
    - 输入/输出 shape 均为 `[M, hidden_size]`，无数据依赖控制流，适合捕获 CUDA Graph；
    - 默认 `num_layers=12, hidden_size=1024, ffn_hidden_size=512`（每层 7 个小算子，共 ~84 个小 Kernel），
      在 `M in {1, 4, 16}` 下能清晰复现小 batch CPU Launch Gap 与静态图重放加速。
    """

    def __init__(
        self,
        *,
        num_layers: int = 12,
        hidden_size: int = 1024,
        ffn_hidden_size: int = 512,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.ffn_hidden_size = int(ffn_hidden_size)
        self.layers = nn.ModuleList(
            [_StaticFFNLayer(hidden_size, ffn_hidden_size) for _ in range(self.num_layers)]
        )
        self.final_norm = RMSNorm(hidden_size)
        self._init_deterministic(seed)

    def _init_deterministic(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name.endswith("norm.weight") or name == "final_norm.weight":
                    param.fill_(1.0)
                else:
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.final_norm(h)


@dataclass
class CapturedBucket:
    """单个已捕获 bucket 的静态输入/输出地址与 CUDA Graph 句柄。"""

    bucket_size: int
    graph: Any  # torch.cuda.CUDAGraph
    static_input: torch.Tensor
    static_output: torch.Tensor
    capture_ms: float


@dataclass(frozen=True)
class BreakevenResult:
    """CUDA Graph 捕获开销与单次调用净节省的盈亏点核算结果。"""

    eager_ms: float
    graph_ms: float
    capture_overhead_ms: float
    net_saving_per_call_ms: float
    has_breakeven: bool
    breakeven_calls: int | None
    status: BreakevenStatus

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BucketRunStats:
    """重放 / Padding 重放 / Eager 回退调用计数统计。"""

    replay_hits: int = 0
    padded_replay_hits: int = 0
    fallback_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 核心 TODO 1 & 2：盈亏点公式与 Bucket 选择（纯 CPU 可测）
# ---------------------------------------------------------------------------


def compute_breakeven_calls(
    capture_overhead_ms: float,
    eager_ms: float,
    graph_ms: float,
) -> BreakevenResult:
    """计算 CUDA Graph 捕获成本的回本调用次数 `ceil(capture_overhead / net_saving_per_call)`。

    契约与输入/输出：
    - `capture_overhead_ms`: 捕获该 bucket 图的一次性额外耗时（ms，须 `>= 0.0`，否则抛 `ValueError`）。
    - `eager_ms`: 同尺寸 Eager 单次调用耗时（ms，须 `> 0.0`，否则抛 `ValueError`）。
    - `graph_ms`: 同尺寸 Graph 重放（含必要拷贝/padding）单次调用耗时（ms，须 `> 0.0`，否则抛 `ValueError`）。
    - 返回 `BreakevenResult`：
      - `net_saving_per_call_ms = eager_ms - graph_ms`；
      - 当 `net_saving_per_call_ms <= 0.0` 时（图重放未能比 Eager 更快），**必须明确标“无盈亏点”**：
        `has_breakeven = False`、`breakeven_calls = None`、`status = "no_breakeven"`
        （绝不可返回负数、0 或无穷大！）；
      - 当 `net_saving_per_call_ms > 0.0` 时：
        `has_breakeven = True`、`status = "breakeven"`，
        若 `capture_overhead_ms == 0.0` 则 `breakeven_calls = 0`，
        否则 `breakeven_calls = ceil(capture_overhead_ms / net_saving_per_call_ms)`。
    - 验收标准：见 `实习规划.md` 题 09 与 `tests/test_graph.py`。
    """
    raise NotImplementedError(
        "TODO(Q09-GRAPH-1): Compute CUDA Graph breakeven call count and handle net_saving <= 0 as no_breakeven"
    )


def select_bucket(num_tokens: int, buckets: Sequence[int]) -> int | None:
    """从已捕获 bucket 集合中选出能够容纳 `num_tokens` 的最小 bucket；超出最大 bucket 时返回 `None`。

    契约与输入/输出：
    - `num_tokens`: 当前实际输入 batch/token 数（须 `>= 1`，否则抛 `ValueError`）。
    - `buckets`: 已捕获的候选 bucket 尺寸序列（可能未排序或含重复项，允许为空）。
    - 返回满足 `b >= num_tokens` 的最小正整数 `b`；若无满足项（或 `buckets` 为空）返回 `None`（触发 Eager 回退）。
    - 验收标准：见 `tests/test_graph.py`。
    """
    raise NotImplementedError(
        "TODO(Q09-GRAPH-2): Return smallest bucket >= num_tokens or None for eager fallback"
    )


# ---------------------------------------------------------------------------
# 核心 TODO 3～5：静态缓冲预分配、图捕获、重放（含 Padding+Copy）与 Eager 回退
# ---------------------------------------------------------------------------


class CUDAGraphBucketRunner:
    """面向固定 bucket 的 CUDA Graph 捕获/重放/Padding/回退执行器。

    工程底座已初始化的状态：
    - `self.module`: 处于 `eval()` 模式的静态前向模块；
    - `self.hidden_size`: 输入/输出特征维；
    - `self.dtype`, `self.device`: 捕获目标精度与设备；
    - `self.captured: dict[int, CapturedBucket]`: 已捕获的 `{bucket_size: CapturedBucket}`；
    - `self.stats: BucketRunStats`: 精确记录命中、padding 重放与 fallback 次数；
    - `self._graph_pool`: 可选共享 CUDA Graph 内存池句柄（跨 bucket 复用中间显存）。
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> None:
        if hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
        self.device = torch.device(device)
        self.dtype = dtype
        self.hidden_size = int(hidden_size)
        self.module = module.to(device=self.device, dtype=self.dtype).eval()
        self.captured: dict[int, CapturedBucket] = {}
        self.stats = BucketRunStats()
        self._graph_pool: Any = None

    @property
    def bucket_sizes(self) -> list[int]:
        return sorted(self.captured.keys())

    def reset_stats(self) -> None:
        self.stats = BucketRunStats()

    def warmup_and_capture(
        self,
        buckets: Sequence[int],
        *,
        warmup_iters: int = 3,
    ) -> dict[int, CapturedBucket]:
        """按指定 bucket 列表预分配静态输入/输出张量，完成侧流预热并捕获 CUDA Graph。

        契约与输入/输出：
        - `buckets`: 非空正整数序列（如 `[1, 4, 16]`，非法值或空序列抛 `ValueError`）；
        - `warmup_iters`: 每个 bucket 捕获前的预热轮次（须 `>= 1`）；
        - 若当前 `self.device.type != "cuda"` 或 CUDA 不可用，抛出 `RuntimeError`；
        - 返回 `self.captured`（`dict[int, CapturedBucket]`）。

        关键硬件与 PyTorch CUDA Graph 红线：
        1. **必须在独立侧流（side stream）预热**：捕获前在 `torch.cuda.Stream()` 上跑完 `warmup_iters` 次前向
           并与当前流做好 `wait_stream` 同步，避免 cuBLAS/缓存分配器在捕获期间做非法同步初始化；
        2. **静态显存地址不变量**：为每个 bucket 预分配固定地址的 `static_input`（shape `[B, H]`）
           与 `static_output`（shape `[B, H]`），并在 `with torch.inference_mode(), torch.cuda.graph(...)`
           内把 `self.module(static_input)` 的结果写入 `static_output`（如原地 `copy_` 或绑定输出引用）；
        3. **捕获耗时口径**：测量每个 bucket 捕获阶段（可记同步边界墙钟）的 `capture_ms`，存入 `CapturedBucket`；
        4. 可按降序捕获并复用 `torch.cuda.graphs.graph_pool_handle()`（或 `graph.pool()`）共享中间缓冲显存；
        5. 上游参考：`vllm/v1/worker/gpu/model_runner.py` (`capture_model`)、`vllm/compilation/cuda_graph.py`；
           验收标准见 `实习规划.md` 题 09 与 `tests/test_graph.py`。
        """
        raise NotImplementedError(
            "TODO(Q09-GRAPH-3): Warmup on side CUDA stream, capture CUDAGraph per bucket, and store static buffers"
        )

    def replay(
        self,
        x: torch.Tensor,
        *,
        allow_pad: bool = True,
    ) -> torch.Tensor:
        """按输入张量行数 `M` 路由至【固定图重放 / Padding+Copy 重放 / Eager 回退】。

        契约与输入/输出：
        - `x`: 2D 张量，shape `[M, self.hidden_size]`（非 2D 或末维不匹配抛 `ValueError`）。
        - `allow_pad`: 为 `True` 时，非 bucket 尺寸 `M < max(buckets)` 允许拷入最小覆盖 bucket 的前 `M` 行重放
          并切片返回前 `M` 行；为 `False` 时仅精确命中才走图，其余走 `fallback`。
        - 返回 shape 为 `[M, self.hidden_size]` 的独立输出张量（与输入同 dtype / device）。

        必须满足的关键坑点与不变量：
        1. **严禁替换静态输入引用**：必须把 `x` 的数据**原地拷贝**进已捕获的 `cb.static_input`
           （`copy_`），绝不可写 `cb.static_input = x`，否则图重放仍读取旧地址，导致“输入更新后输出不随动”！
        2. **输出隔离防篡改**：重放后必须返回拷贝/切片拷贝（如 `.clone()`），避免下一次 `replay()` 覆写掉
           调用方还持有的上一次输出张量；
        3. **统计计数精确**：
           - 精确命中 bucket -> `self.stats.replay_hits += 1`；
           - 非 bucket 走 padding+copy -> `self.stats.padded_replay_hits += 1`；
           - 无覆盖 bucket、或 `allow_pad=False` 且未精确命中、或 `x` 设备/精度不匹配 -> 调用 `self.fallback(x)`；
        4. **输入更新随动校验**：相同 shape 先后传入不同 `x1`, `x2`，输出必须分别与 Eager 前向对齐且互不污染。
        5. 验收标准：见 `实习规划.md` 题 09 与 `tests/test_graph.py`。
        """
        raise NotImplementedError(
            "TODO(Q09-GRAPH-4): Copy input into static buffer (with optional padding), replay CUDAGraph, slice/clone output, or fallback"
        )

    def fallback(self, x: torch.Tensor) -> torch.Tensor:
        """动态超限或未捕获形状的 Eager 回退路径。

        契约与输入/输出：
        - `x`: 2D 张量，shape `[M, self.hidden_size]`（维度不合法抛 `ValueError`）。
        - 在 `torch.inference_mode()` 下直接执行 `self.module(x)`，递增 `self.stats.fallback_calls += 1`，
          返回输出张量（shape `[M, self.hidden_size]`）。
        """
        raise NotImplementedError(
            "TODO(Q09-GRAPH-5): Run eager fallback under torch.inference_mode() and increment fallback_calls"
        )


# ---------------------------------------------------------------------------
# 基准扫描、绘图与 CLI 外壳（AI 完整实现）
# ---------------------------------------------------------------------------


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping[name.strip().lower()]


def _nvtx_push(label: str, enabled: bool) -> None:
    if enabled and torch.cuda.is_available():
        torch.cuda.nvtx.range_push(label)


def _nvtx_pop(enabled: bool) -> None:
    if enabled and torch.cuda.is_available():
        torch.cuda.nvtx.range_pop()


def plot_graph_benchmark(rows: Sequence[dict[str, Any]], out_path: Path) -> Path:
    """绘制不同 M 下 Eager vs CUDA Graph（固定/Padding/回退）延迟对比柱状图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"M={r['m']} ({r['route']})" for r in rows]
    eager_ms = [float(r["eager_cuda_ms"]) for r in rows]
    graph_ms = [float(r["graph_cuda_ms"]) for r in rows]

    xs = list(range(len(labels)))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(7.5, 1.2 * len(labels)), 4.6))
    ax.bar([x - width / 2 for x in xs], eager_ms, width=width, label="Eager (CUDA ms)")
    ax.bar([x + width / 2 for x in xs], graph_ms, width=width, label="CUDA Graph / Route (CUDA ms)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("Q09 CUDA Graph Capture/Replay vs Eager (Fixed, Padded, Fallback)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def run_graph_benchmark(
    *,
    buckets: Sequence[int] = (1, 4, 16),
    test_ms: Sequence[int] = (1, 3, 4, 12, 16, 20),
    num_layers: int = 12,
    hidden_size: int = 1024,
    ffn_hidden_size: int = 512,
    dtype_name: str = "bfloat16",
    warmup: int = 5,
    repeat: int = 20,
    profile_nvtx: bool = False,
    out_dir: Path = Path("results/raw/09"),
    figures_dir: Path = Path("results/figures"),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """对比 Eager / 固定图 / Padding+Copy 图 / 超限回退并计算每个点的盈亏回本调用次数。"""
    if not torch.cuda.is_available():
        raise RuntimeError("Q09 CUDA Graph benchmark requires a CUDA GPU.")

    set_deterministic_seed(seed)
    dtype = _dtype_from_name(dtype_name)
    device = torch.device("cuda")
    model = SmallFFNStack(
        num_layers=num_layers,
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden_size,
        seed=seed,
    )
    runner = CUDAGraphBucketRunner(model, hidden_size=hidden_size, dtype=dtype, device=device)

    _nvtx_push("q09_warmup_and_capture", profile_nvtx)
    captured = runner.warmup_and_capture(buckets, warmup_iters=3)
    _nvtx_pop(profile_nvtx)

    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for m in test_ms:
            x = torch.randn((m, hidden_size), device=device, dtype=dtype)
            bucket = select_bucket(m, runner.bucket_sizes)
            if bucket is None:
                route = "fallback"
                capture_ms = 0.0
            elif bucket == m:
                route = "fixed_graph"
                capture_ms = float(captured[bucket].capture_ms)
            else:
                route = f"padded_to_{bucket}"
                capture_ms = float(captured[bucket].capture_ms)

            # 正确性核验
            ref = runner.fallback(x)
            out = runner.replay(x, allow_pad=True)
            max_abs_err = float((out.float() - ref.float()).abs().max().item())

            _nvtx_push(f"eager_M{m}", profile_nvtx)
            eager_t = time_callable(lambda: runner.module(x), warmup=warmup, repeat=repeat, use_cuda=True)
            _nvtx_pop(profile_nvtx)

            _nvtx_push(f"graph_{route}_M{m}", profile_nvtx)
            graph_t = time_callable(
                lambda: runner.replay(x, allow_pad=True),
                warmup=warmup,
                repeat=repeat,
                use_cuda=True,
            )
            _nvtx_pop(profile_nvtx)

            assert eager_t.cuda_ms_median is not None and graph_t.cuda_ms_median is not None
            be = compute_breakeven_calls(
                capture_overhead_ms=capture_ms,
                eager_ms=eager_t.cuda_ms_median,
                graph_ms=graph_t.cuda_ms_median,
            )
            speedup = eager_t.cuda_ms_median / graph_t.cuda_ms_median
            row = {
                "m": m,
                "route": route,
                "bucket_used": bucket,
                "capture_ms": round(capture_ms, 4),
                "eager_cuda_ms": round(eager_t.cuda_ms_median, 4),
                "eager_wall_ms": round(eager_t.wall_ms_median, 4),
                "graph_cuda_ms": round(graph_t.cuda_ms_median, 4),
                "graph_wall_ms": round(graph_t.wall_ms_median, 4),
                "speedup": round(speedup, 3),
                "net_saving_ms": round(be.net_saving_per_call_ms, 4),
                "has_breakeven": be.has_breakeven,
                "breakeven_calls": be.breakeven_calls,
                "status": be.status,
                "max_abs_err": round(max_abs_err, 6),
            }
            rows.append(row)
            print(
                f"[graph] M={m:2d} route={route:13s} eager={row['eager_cuda_ms']:.3f}ms "
                f"graph={row['graph_cuda_ms']:.3f}ms speedup={row['speedup']:.2f}x "
                f"breakeven={row['breakeven_calls']} ({row['status']})"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv(out_dir / "graph_bench.csv", rows)
    json_path = write_json(
        out_dir / "graph_bench.json",
        {
            "buckets": list(buckets),
            "test_ms": list(test_ms),
            "dtype": dtype_name,
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "ffn_hidden_size": ffn_hidden_size,
            "stats": runner.stats.to_dict(),
            "rows": rows,
        },
    )
    fig_path = plot_graph_benchmark(rows, figures_dir / "q09_cuda_graph_breakeven.png")
    write_manifest(
        out_dir,
        run_id="q09_cuda_graph",
        experiment="q09_cuda_graph_breakeven",
        command=[sys.executable, *sys.argv],
        config={"buckets": list(buckets), "test_ms": list(test_ms), "dtype": dtype_name},
        artifacts={"csv": str(csv_path), "json": str(json_path), "figure": str(fig_path)},
        seed=seed,
    )
    print(f"[graph] Saved -> {csv_path}, {fig_path}")
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Q09 CUDA Graph capture/replay/padding/fallback benchmark.")
    parser.add_argument("--buckets", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--test-ms", type=int, nargs="+", default=[1, 3, 4, 12, 16, 20])
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--ffn-hidden-size", type=int, default=512)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--profile", action="store_true", help="Emit NVTX ranges for Nsight Systems profiling.")
    parser.add_argument("--out", type=Path, default=Path("results/raw/09"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_graph_benchmark(
        buckets=args.buckets,
        test_ms=args.test_ms,
        num_layers=args.num_layers,
        hidden_size=args.hidden_size,
        ffn_hidden_size=args.ffn_hidden_size,
        dtype_name=args.dtype,
        warmup=args.warmup,
        repeat=args.repeat,
        profile_nvtx=args.profile,
        out_dir=args.out,
        figures_dir=args.figures,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
