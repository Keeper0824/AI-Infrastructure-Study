#!/usr/bin/env python3
"""题 01 Part B：Triton Causal + GQA FlashAttention Forward 骨架与长序列扫描/绘图外壳。

标准扫描用法（完成 TODO 后在 mini_basalt/ 下运行）：
    python labs/flash_attention.py --sweep --config configs/sweep.yaml --out results/raw/01
    python labs/flash_attention.py --plot results/raw/01/flash_attn_sweep.csv --figures results/figures

上游参考：
- Triton 官方 Fused Attention 教程
- PyTorch `torch.nn.functional.scaled_dot_product_attention` (SDPA)
- 规划文档：实习规划.md 题 01 Part B
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environment fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.common import (  # noqa: E402
    load_yaml,
    read_csv,
    set_deterministic_seed,
    time_callable,
    write_csv,
    write_json,
    write_manifest,
)


# ---------------------------------------------------------------------------
# 核心 TODO：Triton Causal + GQA FlashAttention Forward Kernel 与启动封装
# ---------------------------------------------------------------------------


def _triton_jit_decorator(fn: Any) -> Any:
    return triton.jit(fn) if triton is not None else fn


@_triton_jit_decorator
def _flash_attn_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    H_Q,
    H_KV,
    N_CTX,
    SM_SCALE,
    HEAD_DIM: tl.constexpr if tl is not None else int,
    BLOCK_M: tl.constexpr if tl is not None else int,
    BLOCK_N: tl.constexpr if tl is not None else int,
    IS_CAUSAL: tl.constexpr if tl is not None else bool,
) -> None:
    """Triton FlashAttention Forward Kernel（支持 Causal 跳块、非整除 N 与零拷贝 GQA）。

    契约与硬件/数值不变量（严禁物化 N x N 全局中间矩阵）：
    1. Grid 规划：
       - `pid_m = tl.program_id(0)` 对应查询块下标 `0 .. cdiv(N_CTX, BLOCK_M) - 1`；
       - `pid_bh = tl.program_id(1)` 对应展开的 `(batch, h_q)` 索引 `0 .. B * H_Q - 1`。
       - 每个程序块一次性加载对应 `Q` 块 `(BLOCK_M, HEAD_DIM)` 并保持常驻寄存器，
         仅沿 `K / V` 序列维度按 `BLOCK_N` 分块流式扫描。
    2. 零拷贝 GQA 映射：
       - 由 `h_q = pid_bh % H_Q` 直接在 Kernel 内推导 `h_kv = h_q // (H_Q // H_KV)` 来计算
         `K / V` 基址指针，绝不在 Host 侧对 K/V 做 `repeat_interleave` 显存拷贝。
    3. FP32 Online Softmax 数值稳定不变量：
       - 沿 K/V 分块循环在 FP32 下维护逐行运行最大值 `m_i`、指数归一化分母 `l_i` 与输出累加器 `acc`；
       - 每当新块更新行最大值时，必须对旧 `l_i` 与旧 `acc` 同步执行在线重缩放；
       - 仅在循环结束的 Epilogue 统一除以 `l_i` 并写回目标 dtype（推荐 `exp2` + `log2(e)` 缩放）。
    4. Causal 两段跳块优化（当 `IS_CAUSAL=True`）：
       - 内层循环上限短路截断至当前 Q 块可见最远边界 `min(N_CTX, start_m + BLOCK_M)`；
       - 拆分为两段：完全可见前缀块（无逐元素因果比较的紧循环）+ 对角线边界块（精确 `k_idx <= q_idx` 掩码）。
    5. 非整除 `N_CTX` 边界防 `NaN` 坑点：
       - 所有 `Q / K / V / O` 访存必须带 `q_idx < N_CTX` 或 `k_idx < N_CTX` 掩码保护；
       - 越界 K 位置分数必须屏蔽为 `-inf`；同时防范越界 Q 行或全屏蔽行出现 `-inf - (-inf)` 或 `0 / 0` 产生 `NaN`。
    6. 验收标准：见 `实习规划.md` 题 01 Part B 与 `tests/test_flash_attn.py`。
    """
    # pass  # TODO(Q01-FA-1): Implement Triton FlashAttention Forward kernel body
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch_idx = pid_bh // H_Q
    head_idx = pid_bh % H_Q
    kv_head_idx = head_idx // (H_Q // H_KV)

    Q_ptr=Q_ptr + batch_idx * stride_qb + head_idx * stride_qh
    K_ptr=K_ptr + batch_idx * stride_kb + kv_head_idx * stride_kh
    V_ptr=V_ptr + batch_idx * stride_vb + kv_head_idx * stride_vh
    O_ptr=O_ptr + batch_idx * stride_ob + head_idx * stride_oh
    
    offset_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offset_d = tl.arange(0, HEAD_DIM)
    Q_ptrs = Q_ptr + offset_m[:, None] * stride_qm + offset_d[None, :] * stride_qd
    q = tl.load(Q_ptrs, mask=offset_m[:, None] < N_CTX, other=0.0)

    m,l,acc,a = tl.full([BLOCK_M],float('-inf'), dtype=tl.float32), \
        tl.zeros([BLOCK_M], dtype=tl.float32), \
            tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32), \
                tl.zeros([BLOCK_M], dtype=tl.float32)

    scale = SM_SCALE * 1.4426950408889634
    i = tl.minimum(N_CTX, (pid_m + 1) * BLOCK_M) if IS_CAUSAL else N_CTX 
    prefix_end=pid_m*BLOCK_M//BLOCK_N*BLOCK_N if IS_CAUSAL else 0
    if IS_CAUSAL:
        for start_n in range(0, prefix_end, BLOCK_N):
            offset_n = start_n + tl.arange(0, BLOCK_N)
            K_ptrs = K_ptr + offset_n[:, None] * stride_kn + offset_d[None, :] * stride_kd
            V_ptrs = V_ptr + offset_n[:, None] * stride_vn + offset_d[None, :] * stride_vd
            k = tl.load(K_ptrs)
            v = tl.load(V_ptrs)
            score = tl.dot(q, tl.trans(k)) * scale
            m_old = m
            m = tl.maximum(tl.max(score, axis=1), m_old)
            m_safe = tl.where(m == float('-inf'), 0.0, m)
            p = tl.exp2(score - m_safe[:, None])
            a = tl.where(m_old == float('-inf'), 0.0, tl.exp2(m_old - m_safe))
            l = tl.sum(p, axis=1)+l*a
            acc = acc*a[:, None] + tl.dot(p.to(v.dtype), v)

        for start_n in range(prefix_end, i, BLOCK_N):
            offset_n = start_n + tl.arange(0, BLOCK_N)
            K_ptrs = K_ptr + offset_n[:, None] * stride_kn + offset_d[None, :] * stride_kd
            V_ptrs = V_ptr + offset_n[:, None] * stride_vn + offset_d[None, :] * stride_vd
            k = tl.load(K_ptrs, mask=offset_n[:, None] < N_CTX, other=0.0)
            v = tl.load(V_ptrs, mask=offset_n[:, None] < N_CTX, other=0.0)
            score = tl.dot(q, tl.trans(k)) * scale
            causal_mask = (offset_n[None, :] <= offset_m[:, None]) & (offset_n[None, :] < N_CTX)
            score = tl.where(causal_mask, score, float('-inf'))
            m_old = m
            m = tl.maximum(tl.max(score, axis=1), m_old)
            m_safe = tl.where(m == float('-inf'), 0.0, m)
            p = tl.exp2(score - m_safe[:, None])
            a = tl.where(m_old == float('-inf'), 0.0, tl.exp2(m_old - m_safe))
            l = tl.sum(p, axis=1)+l*a
            acc = acc*a[:, None] + tl.dot(p.to(v.dtype), v)

    else:
        for start_n in range(0, i, BLOCK_N):
            offset_n = start_n + tl.arange(0, BLOCK_N)
            K_ptrs = K_ptr + offset_n[:, None] * stride_kn + offset_d[None, :] * stride_kd
            V_ptrs = V_ptr + offset_n[:, None] * stride_vn + offset_d[None, :] * stride_vd
            k = tl.load(K_ptrs, mask=offset_n[:, None] < N_CTX, other=0.0)
            v = tl.load(V_ptrs, mask=offset_n[:, None] < N_CTX, other=0.0)
            score = tl.dot(q, tl.trans(k)) * scale
            score = tl.where(offset_n[None, :] < N_CTX, score, float('-inf'))
            m_old = m
            m = tl.maximum(tl.max(score, axis=1), m_old)
            m_safe = tl.where(m == float('-inf'), 0.0, m)
            p = tl.exp2(score - m_safe[:, None])
            a = tl.where(m_old == float('-inf'), 0.0, tl.exp2(m_old - m_safe))
            l = tl.sum(p, axis=1)+l*a
            acc = acc*a[:, None] + tl.dot(p.to(v.dtype), v)

    O_ptrs = O_ptr + offset_m[:, None] * stride_om + offset_d[None, :] * stride_od
    l_safe = tl.where(l > 0.0, l, 1.0)
    out = tl.where(l[:, None] > 0.0, acc / l_safe[:, None], 0.0)
    tl.store(O_ptrs, out.to(O_ptr.dtype.element_ty), mask=offset_m[:, None] < N_CTX)

def triton_flash_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Triton Causal + GQA FlashAttention Forward 对外接口。

    契约与输入/输出：
    - `q`: CUDA 张量，shape `[B, H_q, N, D]`，dtype 支持 `float16 / bfloat16 / float32`。
    - `k`, `v`: CUDA 张量，shape `[B, H_kv, N, D]`，与 `q` 同 dtype / device，要求 `H_q % H_kv == 0`。
    - `causal`: 是否启用因果自回归掩码。
    - `sm_scale`: 注意力缩放因子，默认 `1.0 / math.sqrt(D)`。
    - 输出：`o`，shape `[B, H_q, N, D]`，同 dtype / device，零 `NaN / Inf`。

    必须校验与满足的约束：
    1. 校验输入张量位于 CUDA、4D 维度合法、`D in {32, 64, 128}`、`H_q % H_kv == 0`、`k.shape == v.shape`。
    2. 正确选择 `BLOCK_M / BLOCK_N / num_warps / num_stages` 并按 `(cdiv(N, BLOCK_M), B * H_q)`
       启动 `_flash_attn_fwd_kernel`（注意在 Blackwell `sm_120` 上避免过高寄存器溢出）。
    3. 严禁在函数内部通过 `repeat_interleave` 复制扩展 K/V 显存（必须由 Kernel 零拷贝完成 GQA）。
    4. 严禁回退调用 `F.scaled_dot_product_attention` 或显式物化 `N x N` 分数矩阵。
    5. 验收标准：覆盖 `N in {64, 128, 257, 512, 1023, 2048}`, `D in {64, 128}`,
       `causal in {True, False}`, MHA & GQA；详见 `tests/test_flash_attn.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q01-FA-2): Validate inputs, configure 2D Triton grid, and launch _flash_attn_fwd_kernel"
    # )
    if tl is None:
        raise RuntimeError("Triton is not available. Please install Triton to run this kernel.")
    if 'cuda' not in q.device.type or 'cuda' not in k.device.type or 'cuda' not in v.device.type:
        raise RuntimeError("This kernel must be run on a CUDA device.")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("All input tensors must be 4D.")
    if k.shape != v.shape:
        raise ValueError("K and V tensors must have the same shape.")
    Bq, Hq, Nq, Dq = q.shape
    Bk, Hk, Nk, Dk = k.shape
    Bv, Hv, Nv, Dv = v.shape
    if Bq != Bk or Bq != Bv or Hq % Hk != 0 or Dq != Dk or Dq != Dv or Nv != Nk or Nq != Nk:
        raise ValueError("Batch sizes of Q, K, and V must match.")
    if q.device != k.device or q.device != v.device:
        raise ValueError("All tensors must be on the same CUDA device.")
    if Dq not in {32, 64, 128}:
        raise ValueError("Head dimension D must be one of {32, 64, 128}.")
    if q.dtype not in {torch.float16, torch.bfloat16, torch.float32} or \
    k.dtype not in {torch.float16, torch.bfloat16, torch.float32} or \
        v.dtype not in {torch.float16, torch.bfloat16, torch.float32} or \
        q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("All tensors must have the same dtype, which must be one of {float16, bfloat16, float32}.")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(Dq)

    o = torch.empty_like(q)

    BLOCK_M = 64
    BLOCK_N = 64 if Dq <= 64 else 32

    grid = (triton.cdiv(Nq, BLOCK_M), Bq * Hq)

    _flash_attn_fwd_kernel[grid](
        q,k,v,o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        Hq, Hk, Nq, sm_scale,
        HEAD_DIM=Dq,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IS_CAUSAL=causal,
    )

    return o


# ---------------------------------------------------------------------------
# 长序列 N in {512..16384} 延迟 / 峰值显存 / OOM 扫描与绘图外壳（AI 完整实现）
# ---------------------------------------------------------------------------


def effective_attention_flops(
    batch_size: int,
    num_q_heads: int,
    seq_len: int,
    head_dim: int,
    *,
    causal: bool = True,
) -> int:
    """按规划题 01 约定计算 Attention 有效矩阵 FLOPs（Causal 为非因果的一半：2 * B * H_q * N^2 * D）。"""
    full_flops = 4 * int(batch_size) * int(num_q_heads) * int(seq_len) * int(seq_len) * int(head_dim)
    return full_flops // 2 if causal else full_flops


def _run_sdpa_with_backend_name(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    sm_scale: float,
) -> tuple[torch.Tensor, str]:
    """执行 PyTorch SDPA 并探测实际可用的加速后端名称。"""
    enable_gqa = q.shape[1] != k.shape[1]
    k_in = k
    v_in = v
    kwargs: dict[str, Any] = {"is_causal": causal, "scale": sm_scale}
    if enable_gqa:
        try:
            out = F.scaled_dot_product_attention(q, k_in, v_in, enable_gqa=True, **kwargs)
            return out, _probe_sdpa_backend_label(q, k_in, v_in, causal=causal, sm_scale=sm_scale, enable_gqa=True)
        except TypeError:
            from labs.kv import map_kv_heads

            k_in = map_kv_heads(k, q.shape[1])
            v_in = map_kv_heads(v, q.shape[1])
    out = F.scaled_dot_product_attention(q, k_in, v_in, **kwargs)
    return out, _probe_sdpa_backend_label(q, k_in, v_in, causal=causal, sm_scale=sm_scale, enable_gqa=False)


def _probe_sdpa_backend_label(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    sm_scale: float,
    enable_gqa: bool,
) -> str:
    if not hasattr(torch.nn.attention, "sdpa_kernel") or not hasattr(torch.nn.attention, "SDPBackend"):
        return "sdpa_default"
    SDPBackend = torch.nn.attention.SDPBackend
    candidates = [
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("cudnn", SDPBackend.CUDNN_ATTENTION),
        ("efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]
    for label, backend in candidates:
        try:
            with torch.nn.attention.sdpa_kernel([backend]):
                extra = {"enable_gqa": True} if enable_gqa else {}
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale, **extra)
            return label
        except Exception:  # noqa: BLE001
            continue
    return "sdpa_unknown"


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float32": torch.float32}
    return mapping[name.strip().lower()]


def run_flash_attention_sweep(
    cfg: dict[str, Any],
    *,
    out_dir: Path,
    seq_lens: Sequence[int] | None = None,
    head_dims: Sequence[int] | None = None,
    warmup: int | None = None,
    repeat: int | None = None,
) -> list[dict[str, Any]]:
    """三路对照扫描（Standard Eager vs Triton FlashAttn vs PyTorch SDPA）并落盘 CSV + Manifest。"""
    if not torch.cuda.is_available():
        raise RuntimeError("FlashAttention long-sequence sweep requires a CUDA GPU.")

    sweep_cfg = cfg.get("flash_attention_sweep", {})
    timing_cfg = cfg.get("timing", {})
    batch_size = int(sweep_cfg.get("batch_size", 2))
    num_heads = int(sweep_cfg.get("num_heads", 8))
    causal = bool(sweep_cfg.get("causal", True))
    dtype_name = str(sweep_cfg.get("dtype", "float16"))
    dtype = _dtype_from_name(dtype_name)
    dims = list(head_dims or sweep_cfg.get("head_dims", [64, 128]))
    lengths = list(seq_lens or sweep_cfg.get("seq_lens", [512, 1024, 2048, 4096, 8192, 16384]))
    n_warmup = int(warmup if warmup is not None else timing_cfg.get("warmup_rounds", 2))
    n_repeat = int(repeat if repeat is not None else timing_cfg.get("measured_rounds", 5))

    set_deterministic_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda")
    rows: list[dict[str, Any]] = []

    for head_dim in dims:
        sm_scale = 1.0 / math.sqrt(head_dim)
        for seq_len in lengths:
            flops = effective_attention_flops(batch_size, num_heads, seq_len, head_dim, causal=causal)
            for impl in ("eager", "triton_flash", "sdpa"):
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                row: dict[str, Any] = {
                    "impl": impl,
                    "sdpa_backend": "",
                    "batch_size": batch_size,
                    "num_q_heads": num_heads,
                    "num_kv_heads": num_heads,
                    "seq_len": seq_len,
                    "head_dim": head_dim,
                    "dtype": dtype_name,
                    "causal": causal,
                    "flops_convention": "2*B*H*N^2*D" if causal else "4*B*H*N^2*D",
                    "effective_flops": flops,
                    "status": "ok",
                    "cuda_ms_median": None,
                    "wall_ms_median": None,
                    "effective_tflops": None,
                    "peak_memory_bytes": None,
                    "peak_memory_mib": None,
                    "error": "",
                }
                q = k = v = None
                try:
                    q = torch.randn((batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype)
                    k = torch.randn((batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype)
                    v = torch.randn((batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype)

                    if impl == "eager":
                        from labs.tiny_decoder import eager_causal_attention

                        fn = lambda: eager_causal_attention(q, k, v, causal=causal, sm_scale=sm_scale)
                    elif impl == "triton_flash":
                        fn = lambda: triton_flash_attention_fwd(q, k, v, causal=causal, sm_scale=sm_scale)
                    else:
                        _, backend_label = _run_sdpa_with_backend_name(q, k, v, causal=causal, sm_scale=sm_scale)
                        row["sdpa_backend"] = backend_label
                        fn = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)

                    torch.cuda.reset_peak_memory_stats(device)
                    timing = time_callable(fn, warmup=n_warmup, repeat=n_repeat, use_cuda=True)
                    peak_bytes = int(torch.cuda.max_memory_allocated(device))
                    assert timing.cuda_ms_median is not None
                    tflops = (flops / (timing.cuda_ms_median * 1e-3)) / 1e12

                    row["cuda_ms_median"] = round(timing.cuda_ms_median, 4)
                    row["wall_ms_median"] = round(timing.wall_ms_median, 4)
                    row["effective_tflops"] = round(tflops, 3)
                    row["peak_memory_bytes"] = peak_bytes
                    row["peak_memory_mib"] = round(peak_bytes / (1024**2), 2)
                except torch.cuda.OutOfMemoryError as exc:
                    row["status"] = "OOM"
                    row["error"] = str(exc).splitlines()[0]
                except Exception as exc:  # noqa: BLE001
                    row["status"] = "ERROR"
                    row["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    del q, k, v
                    gc.collect()
                    torch.cuda.empty_cache()

                rows.append(row)
                print(
                    f"[flash_sweep] D={head_dim:3d} N={seq_len:5d} impl={impl:12s} "
                    f"status={row['status']:5s} cuda_ms={row['cuda_ms_median']} "
                    f"tflops={row['effective_tflops']} peak_mib={row['peak_memory_mib']}"
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv(out_dir / "flash_attn_sweep.csv", rows)
    json_path = write_json(out_dir / "flash_attn_sweep.json", rows)
    write_manifest(
        out_dir,
        run_id="q01_flash_attn_sweep",
        experiment="q01_flash_attention_sweep",
        command=[sys.executable, *sys.argv],
        config=cfg,
        artifacts={"csv": str(csv_path), "json": str(json_path)},
        seed=int(cfg.get("seed", 42)),
    )
    return rows


def plot_flash_attention_sweep(csv_path: Path, figures_dir: Path) -> list[Path]:
    """根据扫描 CSV 绘制延迟/TFLOP/s 曲线与 O(N^2) vs O(N) 峰值显存曲线（含 Eager OOM 标注）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(csv_path)
    figures_dir.mkdir(parents=True, exist_ok=True)
    dims = sorted({int(r["head_dim"]) for r in rows})
    saved: list[Path] = []

    for metric_key, ylabel, title_prefix, fname in (
        ("effective_tflops", "Effective TFLOP/s (Causal: 2*B*H*N^2*D)", "FlashAttention Throughput", "q01_flash_attn_tflops.png"),
        ("peak_memory_mib", "Peak Allocated VRAM (MiB)", "Peak Memory O(N^2) vs O(N)", "q01_flash_attn_peak_memory.png"),
    ):
        fig, axes = plt.subplots(1, len(dims), figsize=(6.5 * max(1, len(dims)), 4.5), squeeze=False)
        for idx, dim in enumerate(dims):
            ax = axes[0][idx]
            for impl, marker in (("eager", "o"), ("triton_flash", "s"), ("sdpa", "^")):
                subset = [r for r in rows if int(r["head_dim"]) == dim and r["impl"] == impl]
                ok_pts = [
                    (int(r["seq_len"]), float(r[metric_key]))
                    for r in subset
                    if r["status"] == "ok" and r[metric_key] not in ("", "None")
                ]
                oom_pts = [int(r["seq_len"]) for r in subset if r["status"] == "OOM"]
                if ok_pts:
                    xs, ys = zip(*sorted(ok_pts))
                    ax.plot(xs, ys, marker=marker, linewidth=2, label=impl)
                for n_oom in oom_pts:
                    ax.axvline(n_oom, linestyle="--", alpha=0.45, color="red")
                    ax.text(n_oom, ax.get_ylim()[1] * 0.85, f"{impl} OOM\nN={n_oom}", fontsize=8, color="red", ha="right")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Sequence Length N")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title_prefix} (D={dim})")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend()
        fig.tight_layout()
        out_path = figures_dir / fname
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        saved.append(out_path)
    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Q01 Part B Triton FlashAttention sweep & plot CLI.")
    parser.add_argument("--config", type=Path, default=Path("configs/sweep.yaml"))
    parser.add_argument("--sweep", action="store_true", help="Run N in {512..16384} latency & VRAM sweep.")
    parser.add_argument("--plot", type=Path, default=None, help="Plot from an existing flash_attn_sweep.csv.")
    parser.add_argument("--out", type=Path, default=Path("results/raw/01"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--seq-lens", type=int, nargs="*", default=None)
    parser.add_argument("--head-dims", type=int, nargs="*", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.sweep:
        cfg = load_yaml(args.config)
        run_flash_attention_sweep(
            cfg,
            out_dir=args.out,
            seq_lens=args.seq_lens,
            head_dims=args.head_dims,
        )
        csv_path = args.out / "flash_attn_sweep.csv"
        figs = plot_flash_attention_sweep(csv_path, args.figures)
        print("[flash_sweep] Figures saved:", [str(p) for p in figs])
        return 0
    if args.plot is not None:
        figs = plot_flash_attention_sweep(args.plot, args.figures)
        print("[flash_sweep] Figures saved:", [str(p) for p in figs])
        return 0
    print("Specify --sweep to run benchmark or --plot <csv> to generate figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
