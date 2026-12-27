"""题 02 自动化黑盒验收测试集：增量 KV Cache、RoPE 偏移、非方阵掩码与 GQA 字节减半。

覆盖规划题 02 全部黄金测试例：
1. `KVCache` (`[B, H_kv, T, D]`) 的 `append / get / reset` 状态与零残留不变量；
2. 非方阵因果掩码边界例：`past_len=5, cur_len=2` -> 第 0 行可见 6 位 (0..5)、第 1 行可见 7 位 (0..6)；
3. 19-token 同权重三路严格等价：全量重算 vs `7 + 1x12` 逐 token vs `7 + 5 + 7` 分块；
4. `H_kv = 4 -> 2 -> 1` 持久 KV 字节严格按比例减半 / 四分之一。
"""

from __future__ import annotations

import pytest
import torch

from labs.kv import KVCache, build_causal_mask, map_kv_heads
from labs.tiny_decoder import TinyDecoder, TinyDecoderConfig


@pytest.mark.cpu
def test_kv_cache_append_get_reset_contract() -> None:
    cache = KVCache(num_layers=2, num_kv_heads=2, head_dim=32)
    assert cache.seq_len(0) == 0
    assert cache.get(0) is None
    assert cache.nbytes() == 0

    g = torch.Generator().manual_seed(101)
    k1 = torch.randn((2, 2, 7, 32), generator=g)
    v1 = torch.randn((2, 2, 7, 32), generator=g)
    k_all, v_all = cache.append(0, k1, v1)
    assert k_all.shape == (2, 2, 7, 32)
    assert v_all.shape == (2, 2, 7, 32)
    assert cache.seq_len(0) == 7
    assert cache.seq_len(1) == 0

    k2 = torch.randn((2, 2, 5, 32), generator=g)
    v2 = torch.randn((2, 2, 5, 32), generator=g)
    k_all2, v_all2 = cache.append(0, k2, v2)
    assert k_all2.shape == (2, 2, 12, 32)
    torch.testing.assert_close(k_all2[:, :, :7, :], k1)
    torch.testing.assert_close(k_all2[:, :, 7:, :], k2)
    torch.testing.assert_close(v_all2[:, :, 7:, :], v2)

    got = cache.get(0)
    assert got is not None
    torch.testing.assert_close(got[0], k_all2)
    torch.testing.assert_close(got[1], v_all2)

    cache.reset()
    assert cache.seq_len(0) == 0
    assert cache.get(0) is None
    assert cache.nbytes() == 0


@pytest.mark.cpu
def test_non_square_causal_mask_golden_past5_cur2() -> None:
    """规划题 02 黄金边界例：past_len=5, q_len=2, k_len=7。"""
    mask = build_causal_mask(q_len=2, k_len=7, past_len=5)
    assert mask.dtype == torch.bool
    assert mask.shape == (2, 7)

    expected = torch.tensor(
        [
            [True, True, True, True, True, True, False],  # pos 5 可见 0..5（6 个位置）
            [True, True, True, True, True, True, True],   # pos 6 可见 0..6（7 个位置）
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask, expected)
    assert int(mask[0].sum().item()) == 6
    assert int(mask[1].sum().item()) == 7

    # 单步 Decode：past_len=11, q_len=1, k_len=12 应全部可见
    dec_mask = build_causal_mask(q_len=1, k_len=12, past_len=11)
    assert dec_mask.shape == (1, 12)
    assert bool(dec_mask.all().item())

    # 常规方阵：past_len=0, q_len=4, k_len=4 应为标准下三角
    sq_mask = build_causal_mask(q_len=4, k_len=4, past_len=0)
    assert torch.equal(sq_mask, torch.tril(torch.ones((4, 4), dtype=torch.bool)))

    with pytest.raises(ValueError):
        build_causal_mask(q_len=2, k_len=6, past_len=5)


@pytest.mark.cpu
@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
def test_map_kv_heads_gqa_indexing(num_kv_heads: int) -> None:
    num_q_heads = 4
    group_size = num_q_heads // num_kv_heads
    # 为每个 KV 头填充独特标记值便于精确核对映射下标
    x_kv = torch.arange(num_kv_heads, dtype=torch.float32).view(1, num_kv_heads, 1, 1).expand(2, num_kv_heads, 5, 8).clone()
    mapped = map_kv_heads(x_kv, num_q_heads=num_q_heads)
    assert mapped.shape == (2, num_q_heads, 5, 8)
    for h_q in range(num_q_heads):
        expected_kv_idx = h_q // group_size
        assert torch.all(mapped[:, h_q, :, :] == float(expected_kv_idx))

    with pytest.raises(ValueError):
        map_kv_heads(torch.zeros((1, 3, 4, 8)), num_q_heads=4)


@pytest.mark.cpu
@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
def test_19_token_full_vs_incremental_vs_chunked_7_5_7(num_kv_heads: int) -> None:
    """规划题 02 核心对照：19-token 全量 vs (7 + 1x12) vs (7 + 5 + 7) 数值严格对齐。"""
    cfg = TinyDecoderConfig(
        vocab_size=256,
        num_layers=2,
        hidden_size=128,
        num_q_heads=4,
        num_kv_heads=num_kv_heads,
        head_dim=32,
        ffn_hidden_size=256,
        attn_backend="eager",
        seed=42,
    )
    model = TinyDecoder(cfg).eval()
    g = torch.Generator().manual_seed(777)
    ids = torch.randint(0, cfg.vocab_size, (2, 19), generator=g, dtype=torch.long)

    with torch.inference_mode():
        # 路径 1：一次全量重算
        logits_full = model(ids, past_kv=None)

        # 路径 2：前 7 个 Prefill 后逐 1 个追加 12 步
        kv_step = model.make_kv_cache()
        step_chunks = [model(ids[:, :7], past_kv=kv_step)]
        for pos in range(7, 19):
            step_chunks.append(model(ids[:, pos : pos + 1], past_kv=kv_step))
        logits_step = torch.cat(step_chunks, dim=1)

        # 路径 3：按 7 + 5 + 7 分块推进（模拟 Chunked Prefill）
        kv_chunked = model.make_kv_cache()
        c1 = model(ids[:, :7], past_kv=kv_chunked)
        c2 = model(ids[:, 7:12], past_kv=kv_chunked)
        c3 = model(ids[:, 12:19], past_kv=kv_chunked)
        logits_chunked = torch.cat([c1, c2, c3], dim=1)

    for layer_idx in range(cfg.num_layers):
        assert kv_step.seq_len(layer_idx) == 19
        assert kv_chunked.seq_len(layer_idx) == 19

    torch.testing.assert_close(logits_step, logits_full, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(logits_chunked, logits_full, atol=1e-5, rtol=1e-4)


@pytest.mark.cpu
def test_gqa_persistent_kv_bytes_strictly_halve() -> None:
    """规划题 02 验收：H_kv 由 4 -> 2 -> 1 时持久 KV 张量字节严格减半 / 四分之一。"""
    seq_len = 19
    batch_size = 2
    g = torch.Generator().manual_seed(888)
    ids = torch.randint(0, 256, (batch_size, seq_len), generator=g, dtype=torch.long)

    bytes_by_hkv: dict[int, int] = {}
    for h_kv in (4, 2, 1):
        cfg = TinyDecoderConfig(num_q_heads=4, num_kv_heads=h_kv, seed=42)
        model = TinyDecoder(cfg).eval()
        kv = model.make_kv_cache()
        with torch.inference_mode():
            _ = model(ids, past_kv=kv)
        expected_bytes = 2 * cfg.num_layers * batch_size * h_kv * seq_len * cfg.head_dim * 4
        assert kv.nbytes() == expected_bytes
        bytes_by_hkv[h_kv] = kv.nbytes()

    assert bytes_by_hkv[2] * 2 == bytes_by_hkv[4]
    assert bytes_by_hkv[1] * 4 == bytes_by_hkv[4]


@pytest.mark.cpu
def test_kv_cache_reset_prevents_stale_history_leak() -> None:
    cfg = TinyDecoderConfig(num_q_heads=4, num_kv_heads=2, seed=42)
    model = TinyDecoder(cfg).eval()
    kv = model.make_kv_cache()

    g = torch.Generator().manual_seed(999)
    req_a = torch.randint(0, cfg.vocab_size, (1, 11), generator=g, dtype=torch.long)
    req_b = torch.randint(0, cfg.vocab_size, (1, 9), generator=g, dtype=torch.long)

    with torch.inference_mode():
        _ = model(req_a, past_kv=kv)
        assert kv.seq_len(0) == 11
        kv.reset()
        assert kv.seq_len(0) == 0
        logits_b_reused = model(req_b, past_kv=kv)
        logits_b_clean = model(req_b, past_kv=None)

    torch.testing.assert_close(logits_b_reused, logits_b_clean, atol=1e-5, rtol=1e-4)
