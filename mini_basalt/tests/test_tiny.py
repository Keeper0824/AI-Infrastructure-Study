"""题 01 Part A 自动化黑盒验收测试集：TinyDecoder、RMSNorm、RoPE、因果掩码与反例注入。

覆盖规划题 01 Part A 全部硬验收条件：
- 固定微型配置 (vocab=256, L=2, H=128, H_q=4, H_kv=4, D=32, FFN=256, 无 bias/dropout)
- RMSNorm / Rotary / Eager Causal Attention / SwiGLU 分组件校验
- B in {1, 2}, T in {1, 7, 32} 下 Eager vs SDPA (及 GPU 下 Triton FlashAttn) 输出对齐 (atol=1e-5, rtol=1e-4)
- 修改 pos > 5 的 token，断言 pos 0..5 logits 严格不变
- 故意破坏因果 mask 反例，确认未来信息泄漏被精准捕获
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from labs.tiny_decoder import (
    RMSNorm,
    Rotary,
    SwiGLUMLP,
    TinyDecoder,
    TinyDecoderConfig,
    eager_causal_attention,
)


def _check_no_future_leakage(model: TinyDecoder, *, prefix_end: int = 5, seq_len: int = 16) -> float:
    """修改 pos > prefix_end 的全部 token，返回 pos 0..prefix_end 的最大 logits 差值。"""
    model.eval()
    g = torch.Generator().manual_seed(2026)
    ids_a = torch.randint(0, model.cfg.vocab_size, (2, seq_len), generator=g, dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[:, prefix_end + 1 :] = (ids_b[:, prefix_end + 1 :] + 17) % model.cfg.vocab_size

    with torch.inference_mode():
        logits_a = model(ids_a)
        logits_b = model(ids_b)

    prefix_diff = (logits_a[:, : prefix_end + 1, :] - logits_b[:, : prefix_end + 1, :]).abs().max().item()
    return float(prefix_diff)


@pytest.mark.cpu
def test_rmsnorm_matches_pytorch_reference_fp32_and_bf16() -> None:
    g = torch.Generator().manual_seed(11)
    norm = RMSNorm(hidden_size=128, eps=1e-5)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(128, generator=g) * 0.5 + 1.0)

    x_fp32 = torch.randn((2, 7, 128), generator=g, dtype=torch.float32) * 3.0 + 1.5
    out_fp32 = norm(x_fp32)
    ref_fp32 = F.rms_norm(x_fp32, (128,), norm.weight, norm.eps)
    assert out_fp32.shape == x_fp32.shape
    assert out_fp32.dtype == torch.float32
    torch.testing.assert_close(out_fp32, ref_fp32, atol=1e-5, rtol=1e-4)

    # BF16 输入须保持输出 dtype 为 BF16 且内部归约稳定
    norm_bf16 = RMSNorm(hidden_size=128, eps=1e-5).to(dtype=torch.bfloat16)
    with torch.no_grad():
        norm_bf16.weight.copy_(norm.weight.to(torch.bfloat16))
    x_bf16 = x_fp32.to(torch.bfloat16)
    out_bf16 = norm_bf16(x_bf16)
    ref_bf16 = F.rms_norm(x_bf16.float(), (128,), norm_bf16.weight.float(), norm_bf16.eps).to(torch.bfloat16)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()
    torch.testing.assert_close(out_bf16, ref_bf16, atol=2e-2, rtol=2e-2)


@pytest.mark.cpu
def test_rotary_preserves_norm_and_respects_past_len_offset() -> None:
    g = torch.Generator().manual_seed(22)
    rotary = Rotary(head_dim=32, max_seq_len=128, theta=10000.0)
    x = torch.randn((2, 4, 16, 32), generator=g, dtype=torch.float32)

    y_full = rotary.apply(x, past_len=0)
    assert y_full.shape == x.shape
    assert y_full.dtype == x.dtype

    # 旋转变换正交保 L2 范数
    torch.testing.assert_close(
        torch.linalg.vector_norm(y_full, dim=-1),
        torch.linalg.vector_norm(x, dim=-1),
        atol=1e-5,
        rtol=1e-4,
    )

    # 携带 past_len=7 偏移旋转后半段，必须与整段旋转结果切片一致
    y_tail = rotary.apply(x[:, :, 7:, :], past_len=7)
    torch.testing.assert_close(y_tail, y_full[:, :, 7:, :], atol=1e-5, rtol=1e-4)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("batch_size", "seq_len", "num_q_heads", "num_kv_heads", "causal"),
    [
        (1, 1, 4, 4, True),
        (2, 7, 4, 4, True),
        (2, 32, 4, 4, True),
        (2, 16, 4, 2, True),
        (2, 16, 4, 1, True),
        (2, 11, 4, 4, False),
    ],
)
def test_eager_causal_attention_matches_sdpa_reference(
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    causal: bool,
) -> None:
    g = torch.Generator().manual_seed(33 + seq_len + num_kv_heads)
    head_dim = 32
    q = torch.randn((batch_size, num_q_heads, seq_len, head_dim), generator=g, dtype=torch.float32)
    k = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), generator=g, dtype=torch.float32)
    v = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), generator=g, dtype=torch.float32)

    out = eager_causal_attention(q, k, v, past_len=0, causal=causal)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()

    repeat_factor = num_q_heads // num_kv_heads
    k_ref = k.repeat_interleave(repeat_factor, dim=1)
    v_ref = v.repeat_interleave(repeat_factor, dim=1)
    ref = F.scaled_dot_product_attention(q, k_ref, v_ref, is_causal=causal)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.cpu
def test_swiglu_mlp_bias_free_and_matches_reference() -> None:
    cfg = TinyDecoderConfig()
    mlp = SwiGLUMLP(cfg)
    assert mlp.gate_proj.bias is None
    assert mlp.up_proj.bias is None
    assert mlp.down_proj.bias is None

    g = torch.Generator().manual_seed(44)
    x = torch.randn((2, 7, cfg.hidden_size), generator=g, dtype=torch.float32)
    out = mlp(x)
    ref = mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    assert out.shape == x.shape
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.cpu
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("seq_len", [1, 7, 32])
def test_tiny_decoder_eager_vs_sdpa_parity(batch_size: int, seq_len: int) -> None:
    cfg = TinyDecoderConfig(
        vocab_size=256,
        num_layers=2,
        hidden_size=128,
        num_q_heads=4,
        num_kv_heads=4,
        head_dim=32,
        ffn_hidden_size=256,
        attn_backend="eager",
        seed=42,
    )
    model = TinyDecoder(cfg).eval()
    g = torch.Generator().manual_seed(55 + batch_size * 100 + seq_len)
    ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), generator=g, dtype=torch.long)

    with torch.inference_mode():
        model.set_backend("eager")
        logits_eager = model(ids)
        model.set_backend("sdpa")
        logits_sdpa = model(ids)

    assert logits_eager.shape == (batch_size, seq_len, cfg.vocab_size)
    assert torch.isfinite(logits_eager).all()
    torch.testing.assert_close(logits_eager, logits_sdpa, atol=1e-5, rtol=1e-4)


@pytest.mark.cpu
def test_tiny_decoder_causal_mask_blocks_future_tokens_after_pos5() -> None:
    cfg = TinyDecoderConfig(seed=42)
    model = TinyDecoder(cfg, disable_causal_mask=False).eval()
    prefix_diff = _check_no_future_leakage(model, prefix_end=5, seq_len=16)
    assert prefix_diff <= 1e-6, f"Future tokens leaked into positions 0..5 (max_diff={prefix_diff})"


@pytest.mark.cpu
def test_broken_causal_mask_counterexample_is_caught() -> None:
    """反例验证：故意破坏因果掩码时，修改 pos > 5 必然导致 pos 0..5 logits 变化而被捕获。"""
    cfg = TinyDecoderConfig(seed=42)
    broken_model = TinyDecoder(cfg, disable_causal_mask=True).eval()
    prefix_diff = _check_no_future_leakage(broken_model, prefix_end=5, seq_len=16)
    assert prefix_diff > 1e-4, (
        "Counterexample failed: disabling causal mask did not cause observable leakage into positions 0..5"
    )


@pytest.mark.gpu
def test_tiny_decoder_three_way_eager_sdpa_triton_flash_cuda() -> None:
    """GPU 三路对照：同一权重下比较 Eager / SDPA / Triton FlashAttn。"""
    cfg = TinyDecoderConfig(
        vocab_size=256,
        num_layers=2,
        hidden_size=128,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=64,
        ffn_hidden_size=256,
        attn_backend="eager",
        seed=42,
    )
    model = TinyDecoder(cfg).to(device="cuda", dtype=torch.float16).eval()
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(0, cfg.vocab_size, (2, 32), generator=g, dtype=torch.long).to("cuda")

    with torch.inference_mode():
        model.set_backend("eager")
        logits_eager = model(ids)
        model.set_backend("sdpa")
        logits_sdpa = model(ids)
        model.set_backend("triton_flash")
        logits_triton = model(ids)

    assert torch.isfinite(logits_triton).all()
    torch.testing.assert_close(logits_triton, logits_eager, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(logits_triton, logits_sdpa, atol=2e-2, rtol=2e-2)
