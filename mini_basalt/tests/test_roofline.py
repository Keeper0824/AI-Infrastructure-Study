"""题 04 自动化黑盒验收测试集：本机 Roofline 模型公式、瓶颈判别与 Prefill/Decode 拆测契约。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from analysis.roofline import (
    HardwareCalibration,
    compute_arithmetic_intensity,
    compute_ridge_point,
    predict_time_floor,
)
from bench.roofline import (
    benchmark_prefill_and_decode_split,
    calibrate_gemm_tflops,
    calibrate_memory_bandwidth_gbps,
)


@pytest.mark.cpu
def test_arithmetic_intensity_and_ridge_point() -> None:
    assert compute_arithmetic_intensity(1000.0, 100.0) == pytest.approx(10.0)
    assert compute_ridge_point(100e12, 800e9) == pytest.approx(125.0)

    with pytest.raises(ValueError):
        compute_arithmetic_intensity(-1.0, 10.0)
    with pytest.raises(ValueError):
        compute_arithmetic_intensity(10.0, 0.0)
    with pytest.raises(ValueError):
        compute_ridge_point(0.0, 800e9)
    with pytest.raises(ValueError):
        compute_ridge_point(100e12, -10.0)


@pytest.mark.cpu
def test_predict_time_floor_regime_classification() -> None:
    cal = HardwareCalibration(
        device_name="Synthetic-RTX",
        dtype="bfloat16",
        peak_sust_flops_per_s=100e12,   # 100 TFLOP/s
        bw_sust_bytes_per_s=800e9,      # 800 GB/s -> AI* = 125 FLOP/B
        gemm_shape=(4096, 4096, 4096),
        bw_buffer_bytes=512 * 1024 * 1024,
    )

    # 高算术强度 Prefill：AI = 500 > 125 -> compute-bound
    pf = predict_time_floor(
        label="prefill_high_ai",
        phase="prefill",
        batch_size=4,
        seq_len=2048,
        flops=500e9,
        bytes_moved=1e9,
        calibration=cal,
    )
    assert pf.arithmetic_intensity == pytest.approx(500.0)
    assert pf.ai_ridge == pytest.approx(125.0)
    assert pf.t_compute_ms == pytest.approx(5.0)
    assert pf.t_memory_ms == pytest.approx(1.25)
    assert pf.t_floor_ms == pytest.approx(5.0)
    assert pf.predicted_regime == "compute-bound"

    # 低算术强度 Decode：AI = 10 < 125 -> memory-bound
    dc = predict_time_floor(
        label="decode_low_ai",
        phase="decode",
        batch_size=1,
        seq_len=512,
        flops=10e9,
        bytes_moved=1e9,
        calibration=cal,
    )
    assert dc.arithmetic_intensity == pytest.approx(10.0)
    assert dc.t_compute_ms == pytest.approx(0.1)
    assert dc.t_memory_ms == pytest.approx(1.25)
    assert dc.t_floor_ms == pytest.approx(1.25)
    assert dc.predicted_regime == "memory-bound"

    # 拐点：AI = 125 -> ridge
    ridge = predict_time_floor(
        label="ridge_exact",
        phase="prefill",
        batch_size=1,
        seq_len=128,
        flops=125e9,
        bytes_moved=1e9,
        calibration=cal,
    )
    assert ridge.predicted_regime == "ridge"
    assert ridge.t_compute_ms == pytest.approx(ridge.t_memory_ms)


class _FixedKVProbeModel(torch.nn.Module):
    """记录每次调用的 seq_len 与历史 KV 长度，校验 Decode 计时不污染固定 KV 快照。"""

    def __init__(self, vocab_size: int = 64) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = torch.nn.Embedding(vocab_size, 16)
        self.head = torch.nn.Linear(16, vocab_size, bias=False)
        self.decode_observed_past_lens: list[int] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[torch.Tensor] | None = None,
        use_cache: bool = True,
    ) -> Any:
        h = self.embed(input_ids)
        logits = self.head(h)
        if past_key_values is None:
            new_cache = [h.clone()] if use_cache else None
            return SimpleNamespace(logits=logits, past_key_values=new_cache)

        # 刻意模拟 HF 原地/追加历史长度的行为，检验调用方是否正确隔离了快照
        past_len = int(past_key_values[0].shape[1])
        self.decode_observed_past_lens.append(past_len)
        updated = torch.cat([past_key_values[0], h], dim=1)
        past_key_values[0] = updated
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


@pytest.mark.cpu
def test_benchmark_prefill_and_decode_split_preserves_fixed_kv_snapshot() -> None:
    model = _FixedKVProbeModel(vocab_size=64).eval()
    res = benchmark_prefill_and_decode_split(
        model,
        seq_len=32,
        batch_size=2,
        vocab_size=64,
        device="cpu",
        warmup=1,
        repeat=3,
    )
    assert res["seq_len"] == 32
    assert res["batch_size"] == 2
    assert res["prefill_wall_ms_median"] > 0.0
    assert res["decode_wall_ms_median"] > 0.0
    # 全部预热与正式 Decode 轮次看到的历史 KV 长度必须严格锁定在 32，绝不可累积增长
    assert len(model.decode_observed_past_lens) >= 4
    assert all(plen == 32 for plen in model.decode_observed_past_lens), (
        f"KV snapshot mutated across decode iterations: {model.decode_observed_past_lens}"
    )


@pytest.mark.gpu
def test_calibrate_gemm_and_memory_bandwidth_cuda_smoke() -> None:
    gemm = calibrate_gemm_tflops(1024, 1024, 1024, dtype=torch.bfloat16, device="cuda", warmup=1, repeat=2)
    assert gemm["sustained_flops_per_s"] > 0.0
    assert gemm["sustained_tflops"] > 0.0
    assert gemm["flops"] == 2 * 1024 * 1024 * 1024

    buf_bytes = 64 * 1024 * 1024
    bw = calibrate_memory_bandwidth_gbps(buf_bytes, dtype=torch.bfloat16, device="cuda", warmup=1, repeat=2)
    assert bw["sustained_bytes_per_s"] > 0.0
    assert bw["sustained_gbps"] > 0.0
    assert bw["total_traffic_bytes"] == 2 * buf_bytes
