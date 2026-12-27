"""题 01 Part B 自动化黑盒验收测试集：Triton Causal + GQA FlashAttention Forward。

覆盖规划题 01 Part B 全部精度与边界矩阵：
- N in {64, 128, 257, 512, 1023, 2048}（必含非 2 次幂奇数长度 257、1023）
- D in {64, 128}
- causal in {True, False}
- MHA 与零拷贝 GQA（含 Granite 16 Q / 8 KV 比例）
- max_abs_err / RMSE / rel_L2 与零 NaN / Inf 硬断言
- O(N) 峰值显存增长验证
"""

from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn.functional as F

from analysis.common import compute_accuracy_metrics
from labs.flash_attention import triton_flash_attention_fwd


def _high_precision_sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """测试专用高精度黑盒参考（小 N 用 FP64，大 N 用 FP32）。"""
    seq_len = int(q.shape[2])
    ref_dtype = torch.float64 if seq_len <= 512 else torch.float32
    q_r = q.to(ref_dtype)
    k_r = k.to(ref_dtype)
    v_r = v.to(ref_dtype)
    if q_r.shape[1] != k_r.shape[1]:
        factor = q_r.shape[1] // k_r.shape[1]
        k_r = k_r.repeat_interleave(factor, dim=1)
        v_r = v_r.repeat_interleave(factor, dim=1)
    scale = (1.0 / math.sqrt(q.shape[-1])) if sm_scale is None else sm_scale
    return F.scaled_dot_product_attention(q_r, k_r, v_r, is_causal=causal, scale=scale)


@pytest.mark.cpu
def test_flash_attn_cpu_input_validation_contract() -> None:
    """CPU 契约校验：未完成 TODO 时报 NotImplementedError；完成后对非 CUDA 输入应明确报 ValueError/RuntimeError。"""
    q = torch.randn((1, 4, 64, 64), dtype=torch.float16)
    k = torch.randn((1, 4, 64, 64), dtype=torch.float16)
    v = torch.randn((1, 4, 64, 64), dtype=torch.float16)
    try:
        triton_flash_attention_fwd(q, k, v, causal=True)
    except NotImplementedError:
        raise
    except (ValueError, RuntimeError):
        return
    pytest.fail("Expected ValueError/RuntimeError for CPU input tensors in triton_flash_attention_fwd")


@pytest.mark.gpu
@pytest.mark.parametrize("seq_len", [64, 128, 257, 512, 1023, 2048])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
def test_flash_attn_mha_accuracy_matrix(
    seq_len: int,
    head_dim: int,
    causal: bool,
) -> None:
    torch.manual_seed(1000 + seq_len + head_dim + int(causal))
    batch_size, num_heads = 2, 4
    q = torch.randn((batch_size, num_heads, seq_len, head_dim), device="cuda", dtype=torch.float16)
    k = torch.randn((batch_size, num_heads, seq_len, head_dim), device="cuda", dtype=torch.float16)
    v = torch.randn((batch_size, num_heads, seq_len, head_dim), device="cuda", dtype=torch.float16)

    out = triton_flash_attention_fwd(q, k, v, causal=causal)
    ref = _high_precision_sdpa_reference(q, k, v, causal=causal)

    assert out.shape == q.shape
    assert out.dtype == q.dtype
    assert out.device == q.device

    metrics = compute_accuracy_metrics(out, ref)
    assert not metrics.has_nan, f"NaN detected at N={seq_len}, D={head_dim}, causal={causal}"
    assert not metrics.has_inf, f"Inf detected at N={seq_len}, D={head_dim}, causal={causal}"
    assert metrics.max_abs_err <= 2e-2, f"max_abs_err={metrics.max_abs_err:.4e} exceeded tolerance"
    assert metrics.rmse <= 5e-3, f"rmse={metrics.rmse:.4e} exceeded tolerance"
    assert metrics.rel_l2 <= 1e-2, f"rel_l2={metrics.rel_l2:.4e} exceeded tolerance"


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads"),
    [
        (8, 4),
        (8, 2),
        (8, 1),
        (16, 8),  # Granite 3.0 1B-A400M 真实 GQA 头比
    ],
)
@pytest.mark.parametrize("seq_len", [128, 257, 1023])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
def test_flash_attn_gqa_accuracy_and_zero_nan(
    num_q_heads: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool,
) -> None:
    torch.manual_seed(2000 + seq_len + num_q_heads * 10 + num_kv_heads)
    batch_size = 2
    q = torch.randn((batch_size, num_q_heads, seq_len, head_dim), device="cuda", dtype=torch.float16)
    k = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), device="cuda", dtype=torch.float16)
    v = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), device="cuda", dtype=torch.float16)
    k_ptr_before = k.data_ptr()
    v_ptr_before = v.data_ptr()

    out = triton_flash_attention_fwd(q, k, v, causal=causal)
    ref = _high_precision_sdpa_reference(q, k, v, causal=causal)

    assert out.shape == (batch_size, num_q_heads, seq_len, head_dim)
    assert k.data_ptr() == k_ptr_before and v.data_ptr() == v_ptr_before

    metrics = compute_accuracy_metrics(out, ref)
    assert not metrics.has_nan and not metrics.has_inf
    assert metrics.max_abs_err <= 2e-2, f"GQA max_abs_err={metrics.max_abs_err:.4e}"
    assert metrics.rel_l2 <= 1e-2, f"GQA rel_l2={metrics.rel_l2:.4e}"


@pytest.mark.gpu
def test_flash_attn_bf16_odd_short_and_custom_scale() -> None:
    torch.manual_seed(3003)
    q = torch.randn((1, 4, 65, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 2, 65, 64), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, 2, 65, 64), device="cuda", dtype=torch.bfloat16)
    custom_scale = 0.2

    out = triton_flash_attention_fwd(q, k, v, causal=True, sm_scale=custom_scale)
    ref = _high_precision_sdpa_reference(q, k, v, causal=True, sm_scale=custom_scale)
    metrics = compute_accuracy_metrics(out, ref)

    assert out.dtype == torch.bfloat16
    assert not metrics.has_nan and not metrics.has_inf
    assert metrics.max_abs_err <= 3e-2
    assert metrics.rel_l2 <= 2e-2


@pytest.mark.gpu
def test_flash_attn_linear_peak_memory_scaling() -> None:
    """验证 FlashAttention 不物化 N x N 分数矩阵：N 翻倍时额外峰值显存增长近似 O(N) 而非 O(N^2)。"""
    def _measure_extra_peak_bytes(seq_len: int) -> int:
        gc.collect()
        torch.cuda.empty_cache()
        q = torch.randn((2, 8, seq_len, 64), device="cuda", dtype=torch.float16)
        k = torch.randn((2, 8, seq_len, 64), device="cuda", dtype=torch.float16)
        v = torch.randn((2, 8, seq_len, 64), device="cuda", dtype=torch.float16)
        # 预热一次消除 Triton 编译缓存干扰
        _ = triton_flash_attention_fwd(q, k, v, causal=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = triton_flash_attention_fwd(q, k, v, causal=True)
        torch.cuda.synchronize()
        extra_peak = int(torch.cuda.max_memory_allocated() - base)
        del q, k, v, out
        gc.collect()
        torch.cuda.empty_cache()
        return extra_peak

    extra_2048 = _measure_extra_peak_bytes(2048)
    extra_4096 = _measure_extra_peak_bytes(4096)
    # 若物化了 [2, 8, 4096, 4096] FP32 分数矩阵，仅 S 就需 1 GiB，远超线性 O(N) 额外开销
    assert extra_4096 < 128 * 1024 * 1024, (
        f"Extra peak memory at N=4096 is {extra_4096 / (1024**2):.1f} MiB; suspected N x N materialization"
    )
    if extra_2048 > 0:
        assert extra_4096 / extra_2048 < 3.0
