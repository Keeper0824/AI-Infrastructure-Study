"""题 09（P1 加分）自动化黑盒验收测试集：CUDA Graph 捕获/重放、Padding+Copy、回退与盈亏点。

覆盖规划题 09 全部核心契约与边界反例：
1. 盈亏点公式：`ceil(capture_overhead / net_saving_per_call)`；净节省 `<= 0` 时必须明确标 `"no_breakeven"` (`None`)；
2. Bucket 选择：精确命中、最小向上覆盖、超出最大 bucket 返回 `None`（触发回退）；
3. CPU Eager 回退正确性与计数；
4. GPU 动态输入更新随动校验：同一静态图先后传入不同 `x1`, `x2`，输出必须随输入更新且互不覆写污染；
5. GPU 非 bucket 尺寸 Padding+Copy 切片还原、超限 Eager 回退与静态输入/输出地址不变性。
"""

from __future__ import annotations

import pytest
import torch

from bench.graph import (
    CUDAGraphBucketRunner,
    SmallFFNStack,
    compute_breakeven_calls,
    select_bucket,
)


@pytest.mark.cpu
def test_breakeven_calls_positive_zero_and_no_breakeven() -> None:
    """规划题 09 盈亏点验收：正净节省向上取整，净节省 <= 0 明确标无盈亏点。"""
    # 10.0 / (2.0 - 0.7) = 10.0 / 1.3 = 7.692... -> ceil = 8
    be = compute_breakeven_calls(capture_overhead_ms=10.0, eager_ms=2.0, graph_ms=0.7)
    assert be.has_breakeven is True
    assert be.status == "breakeven"
    assert be.net_saving_per_call_ms == pytest.approx(1.3)
    assert be.breakeven_calls == 8

    # 整除边界：6.0 / (2.5 - 1.0) = 4.0 -> 4
    be_exact = compute_breakeven_calls(capture_overhead_ms=6.0, eager_ms=2.5, graph_ms=1.0)
    assert be_exact.has_breakeven is True
    assert be_exact.breakeven_calls == 4

    # 捕获开销为 0 且有正收益 -> 0 次即回本
    be_zero = compute_breakeven_calls(capture_overhead_ms=0.0, eager_ms=2.0, graph_ms=1.0)
    assert be_zero.has_breakeven is True
    assert be_zero.breakeven_calls == 0

    # 净节省 == 0 -> 无盈亏点
    no_be_eq = compute_breakeven_calls(capture_overhead_ms=10.0, eager_ms=1.5, graph_ms=1.5)
    assert no_be_eq.has_breakeven is False
    assert no_be_eq.breakeven_calls is None
    assert no_be_eq.status == "no_breakeven"

    # 净节省 < 0（Graph 更慢，如大 padding 开销）-> 无盈亏点
    no_be_neg = compute_breakeven_calls(capture_overhead_ms=10.0, eager_ms=1.0, graph_ms=1.4)
    assert no_be_neg.has_breakeven is False
    assert no_be_neg.breakeven_calls is None
    assert no_be_neg.status == "no_breakeven"
    assert no_be_neg.net_saving_per_call_ms == pytest.approx(-0.4)

    with pytest.raises(ValueError):
        compute_breakeven_calls(-1.0, 2.0, 1.0)
    with pytest.raises(ValueError):
        compute_breakeven_calls(1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        compute_breakeven_calls(1.0, 2.0, -0.5)


@pytest.mark.cpu
def test_select_bucket_exact_padding_and_oversize_fallback() -> None:
    buckets = [16, 1, 4, 4]  # 故意乱序且含重复
    assert select_bucket(1, buckets) == 1
    assert select_bucket(2, buckets) == 4
    assert select_bucket(3, buckets) == 4
    assert select_bucket(4, buckets) == 4
    assert select_bucket(5, buckets) == 16
    assert select_bucket(16, buckets) == 16
    assert select_bucket(17, buckets) is None
    assert select_bucket(1, []) is None

    with pytest.raises(ValueError):
        select_bucket(0, buckets)
    with pytest.raises(ValueError):
        select_bucket(-3, buckets)


@pytest.mark.cpu
def test_fallback_executes_eager_and_tracks_counter_cpu() -> None:
    model = SmallFFNStack(num_layers=2, hidden_size=64, ffn_hidden_size=128, seed=42)
    runner = CUDAGraphBucketRunner(model, hidden_size=64, dtype=torch.float32, device="cpu")
    g = torch.Generator().manual_seed(901)
    x = torch.randn((5, 64), generator=g, dtype=torch.float32)

    out = runner.fallback(x)
    with torch.inference_mode():
        ref = runner.module(x)

    assert out.shape == (5, 64)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)
    assert runner.stats.fallback_calls == 1


@pytest.mark.gpu
def test_cuda_graph_capture_and_dynamic_input_update_reflected_in_output() -> None:
    """核心反例校验：捕获固定 bucket 后更换输入张量，重放输出必须随输入更新且不覆写前一次输出。"""
    model = SmallFFNStack(num_layers=4, hidden_size=256, ffn_hidden_size=128, seed=42)
    runner = CUDAGraphBucketRunner(model, hidden_size=256, dtype=torch.bfloat16, device="cuda")

    captured = runner.warmup_and_capture([1, 4, 16], warmup_iters=2)
    assert sorted(captured.keys()) == [1, 4, 16]
    assert all(cb.capture_ms > 0.0 for cb in captured.values())

    cb4 = captured[4]
    in_ptr_before = cb4.static_input.data_ptr()
    out_ptr_before = cb4.static_output.data_ptr()

    torch.manual_seed(902)
    x1 = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
    x2 = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16) * 2.0 - 1.5

    out1 = runner.replay(x1)
    out1_snapshot = out1.clone()
    out2 = runner.replay(x2)

    with torch.inference_mode():
        ref1 = runner.module(x1)
        ref2 = runner.module(x2)

    # 1. 静态输入/输出缓冲区物理地址在整个重放过程中必须保持不变
    assert cb4.static_input.data_ptr() == in_ptr_before
    assert cb4.static_output.data_ptr() == out_ptr_before

    # 2. 两次重放必须分别对齐对应新输入，且第二次重放不得覆写第一次返回的输出张量
    torch.testing.assert_close(out1, ref1, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out2, ref2, atol=2e-2, rtol=2e-2)
    assert torch.equal(out1, out1_snapshot), "Second replay mutated previously returned output tensor!"
    assert (out1 - out2).abs().max().item() > 1e-1, "Graph output stayed stale after input update!"
    assert runner.stats.replay_hits == 2
    assert runner.stats.padded_replay_hits == 0
    assert runner.stats.fallback_calls == 0


@pytest.mark.gpu
def test_cuda_graph_non_bucket_padding_and_oversize_fallback() -> None:
    """验证非 bucket 尺寸 (M=3, 11) 走 Padding+Copy 切片还原，超限 (M=20) 及禁 pad 走 Eager 回退。"""
    model = SmallFFNStack(num_layers=4, hidden_size=256, ffn_hidden_size=128, seed=42)
    runner = CUDAGraphBucketRunner(model, hidden_size=256, dtype=torch.bfloat16, device="cuda")
    runner.warmup_and_capture([1, 4, 16], warmup_iters=2)

    torch.manual_seed(903)
    for m in (3, 11):
        x = torch.randn((m, 256), device="cuda", dtype=torch.bfloat16)
        out = runner.replay(x, allow_pad=True)
        with torch.inference_mode():
            ref = runner.module(x)
        assert out.shape == (m, 256)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    assert runner.stats.padded_replay_hits == 2
    assert runner.stats.fallback_calls == 0

    # 超出最大 bucket (20 > 16) -> 自动回退 Eager
    x_big = torch.randn((20, 256), device="cuda", dtype=torch.bfloat16)
    out_big = runner.replay(x_big, allow_pad=True)
    with torch.inference_mode():
        ref_big = runner.module(x_big)
    assert out_big.shape == (20, 256)
    torch.testing.assert_close(out_big, ref_big, atol=2e-2, rtol=2e-2)
    assert runner.stats.fallback_calls == 1

    # 非 bucket 且 allow_pad=False -> 走 Eager 回退
    x_nopad = torch.randn((3, 256), device="cuda", dtype=torch.bfloat16)
    out_nopad = runner.replay(x_nopad, allow_pad=False)
    with torch.inference_mode():
        ref_nopad = runner.module(x_nopad)
    torch.testing.assert_close(out_nopad, ref_nopad, atol=2e-2, rtol=2e-2)
    assert runner.stats.fallback_calls == 2
