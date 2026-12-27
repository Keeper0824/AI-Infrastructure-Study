"""题 03 自动化黑盒验收测试集：推理资源三本账（容量 / 读取 / 写入）、MoE 去重、预算槽位与 MLA 两行对照。

覆盖规划题 03 & 题 17 全部手算锚点：
- TinyDecoder 静态权重账本与真实 PyTorch 参数字节 0 偏差；
- Granite 3.0 1B-A400M Base BF16 单 token KV = 48 KiB (49,152 B)，2048 token = 96 MiB；
- MHA (16) / GQA (8) / MQA (1) 严格 16:8:1 缩放与分页块取整容量 ceil(tokens / B) * B；
- 单专家权重 = 3 MiB，768 专家 = 2304 MiB，预算 256/512/1024/1536/2304 MiB -> 85/170/341/512/768 槽；
- Decode MoE 去重权重读取（batch=1 最坏 576 MiB，batch=4 去重不重复计费）；
- MLA 紧凑保存 vs 展开读取两行对照。
"""

from __future__ import annotations

import pytest

from analysis.ledger import (
    KIB,
    MIB,
    actual_module_weight_bytes,
    decode_traffic,
    granite_3_0_1b_a400m_spec,
    kv_bytes,
    layer_flops,
    mla_kv_comparison,
    pool_slots,
    textbook_mla_spec,
    tiny_decoder_spec,
    weight_bytes,
)
from labs.tiny_decoder import TinyDecoder, TinyDecoderConfig


@pytest.mark.cpu
@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
def test_tiny_decoder_weight_bytes_matches_actual_parameters_exact_zero_diff(num_kv_heads: int) -> None:
    cfg = TinyDecoderConfig(num_q_heads=4, num_kv_heads=num_kv_heads, seed=42)
    model = TinyDecoder(cfg)
    spec = tiny_decoder_spec(cfg, dtype_bytes=4)

    summary = weight_bytes(spec)
    actual = actual_module_weight_bytes(model)
    assert summary.total_bytes == actual, (
        f"Weight ledger mismatch for H_kv={num_kv_heads}: ledger={summary.total_bytes}, actual={actual}"
    )
    assert summary.router_bytes == 0


@pytest.mark.cpu
def test_granite_kv_48kib_per_token_and_96mib_2048_anchor() -> None:
    spec = granite_3_0_1b_a400m_spec(dtype_bytes=2, num_kv_heads=8)

    kv_2048 = kv_bytes(spec, seq_len=2048, batch_size=1)
    assert kv_2048.bytes_per_token == 48 * KIB == 49_152
    assert kv_2048.effective_kv_bytes == 96 * MIB == 100_663_296
    assert kv_2048.block_rounded_kv_bytes == 96 * MIB

    kv_512_b4 = kv_bytes(spec, seq_len=512, batch_size=4)
    assert kv_512_b4.effective_kv_bytes == 96 * MIB


@pytest.mark.cpu
def test_granite_mha_gqa_mqa_scaling_and_block_rounding() -> None:
    mha = kv_bytes(granite_3_0_1b_a400m_spec(num_kv_heads=16), seq_len=512, batch_size=1)
    gqa = kv_bytes(granite_3_0_1b_a400m_spec(num_kv_heads=8), seq_len=512, batch_size=1)
    mqa = kv_bytes(granite_3_0_1b_a400m_spec(num_kv_heads=1), seq_len=512, batch_size=1)

    assert mha.bytes_per_token == 96 * KIB
    assert gqa.bytes_per_token == 48 * KIB
    assert mqa.bytes_per_token == 6 * KIB
    assert mha.effective_kv_bytes == 2 * gqa.effective_kv_bytes == 16 * mqa.effective_kv_bytes

    # 分页块取整：块长 16 下 17 token 向上取整至 32 token，反映尾块内部碎片
    kv_unaligned = kv_bytes(granite_3_0_1b_a400m_spec(), seq_len=17, batch_size=2, block_size=16)
    assert kv_unaligned.effective_tokens_per_req == 17
    assert kv_unaligned.rounded_tokens_per_req == 32
    assert kv_unaligned.effective_kv_bytes == 2 * 17 * 48 * KIB
    assert kv_unaligned.block_rounded_kv_bytes == 2 * 32 * 48 * KIB


@pytest.mark.cpu
def test_granite_expert_3mib_and_pool_slots_table_anchors() -> None:
    spec = granite_3_0_1b_a400m_spec(dtype_bytes=2)
    w = weight_bytes(spec)

    # 单专家 BF16 = (2 * 512 * 1024 + 1024 * 512) * 2 = 3 MiB
    assert w.single_expert_bytes == 3 * MIB
    assert w.ffn_or_all_experts_bytes == 24 * 32 * 3 * MIB == 2304 * MIB
    # tie_word_embeddings=True 不在 total_bytes 中重复计算 lm_head
    untied_spec = spec.__class__(**{**spec.__dict__, "tie_word_embeddings": False})
    w_untied = weight_bytes(untied_spec)
    tied_expected_diff = spec.vocab_size * spec.hidden_size * spec.dtype_bytes
    assert w.embedding_bytes == tied_expected_diff
    assert w_untied.total_bytes - w.total_bytes == tied_expected_diff

    # 规划题 17 共享专家池标尺表
    expected_table = [
        (256, 85, 1.0),
        (512, 170, 2.0),
        (1024, 341, 1.0),
        (1536, 512, 0.0),
        (2304, 768, 0.0),
    ]
    for budget_mib, exp_slots, exp_rem_mib in expected_table:
        ps = pool_slots(budget_mib, w.single_expert_bytes, total_experts=768, temp_slots=2)
        assert ps.resident_slots == exp_slots
        assert ps.temp_slots == 2
        assert ps.total_allocated_slots == exp_slots + 2
        assert ps.remainder_mib == pytest.approx(exp_rem_mib, abs=1e-6)

    # 超出全驻留预算时应封顶于 total_experts
    ps_over = pool_slots(4096, w.single_expert_bytes, total_experts=768, temp_slots=2)
    assert ps_over.resident_slots == 768


@pytest.mark.cpu
def test_decode_traffic_three_ledgers_and_moe_deduplication() -> None:
    spec = granite_3_0_1b_a400m_spec(dtype_bytes=2)

    # 单请求最坏触达 24 * 8 = 192 个专家 -> 576 MiB（规划题 18 手算锚点）
    dec_b1 = decode_traffic(spec, history_len=512, batch_size=1)
    assert dec_b1.unique_experts_per_layer == 8
    assert dec_b1.unique_expert_weight_read_bytes == 24 * 8 * 3 * MIB == 576 * MIB
    assert dec_b1.kv_history_read_bytes == 512 * 48 * KIB
    assert dec_b1.kv_new_write_bytes == 1 * 48 * KIB
    assert dec_b1.resident_kv_bytes == 513 * 48 * KIB
    assert dec_b1.total_read_bytes == (
        dec_b1.non_expert_weight_read_bytes
        + dec_b1.unique_expert_weight_read_bytes
        + dec_b1.kv_history_read_bytes
    )

    # batch=4 时同批共享专家去重：仅读取 unique_experts=14 而非 4*8=32
    dec_b4_dedup = decode_traffic(
        spec,
        history_len=512,
        batch_size=4,
        active_unique_experts_per_layer=14,
    )
    assert dec_b4_dedup.unique_expert_weight_read_bytes == 24 * 14 * 3 * MIB
    assert dec_b4_dedup.resident_weight_bytes == dec_b1.resident_weight_bytes
    assert dec_b4_dedup.kv_new_write_bytes == 4 * 48 * KIB


@pytest.mark.cpu
def test_layer_flops_breakdown_and_moe_active_top_k() -> None:
    spec_k8 = granite_3_0_1b_a400m_spec(dtype_bytes=2)
    spec_k4 = spec_k8.__class__(**{**spec_k8.__dict__, "top_k": 4})

    f_k8 = layer_flops(spec_k8, seq_len=1, batch_size=1, past_len=512)
    f_k4 = layer_flops(spec_k4, seq_len=1, batch_size=1, past_len=512)

    for key in ("qkv_o_proj", "attention", "ffn_or_moe", "lm_head", "total_flops"):
        assert key in f_k8 and f_k8[key] > 0

    assert f_k8["total_flops"] == (
        f_k8["qkv_o_proj"] + f_k8["attention"] + f_k8["ffn_or_moe"] + f_k8["lm_head"]
    )
    # 激活专家数翻倍 (4 -> 8) 时 MoE FFN FLOPs 应近似翻倍（而非受全量 num_experts=32 支配）
    ratio = f_k8["ffn_or_moe"] / f_k4["ffn_or_moe"]
    assert 1.9 <= ratio <= 2.05


@pytest.mark.cpu
def test_mla_compact_vs_expanded_two_row_comparison() -> None:
    mla = textbook_mla_spec()
    compact, expanded = mla_kv_comparison(mla, history_len=2048, batch_size=1)

    assert compact.path == "compact"
    assert expanded.path == "expanded"

    # 紧凑每 token = L * (kv_lora_rank + qk_rope_head_dim) * dtype_bytes = 64 * 576 * 2 = 73,728 B
    expected_compact_bpt = mla.num_layers * (mla.kv_lora_rank + mla.qk_rope_head_dim) * mla.dtype_bytes
    # 展开每 token = L * H * (qk_nope_head_dim + qk_rope_head_dim + v_head_dim) * dtype_bytes = 64 * 96 * 320 * 2
    expected_expanded_bpt = (
        mla.num_layers
        * mla.num_heads
        * (mla.qk_nope_head_dim + mla.qk_rope_head_dim + mla.v_head_dim)
        * mla.dtype_bytes
    )

    assert compact.bytes_per_token == expected_compact_bpt
    assert expanded.bytes_per_token == expected_expanded_bpt
    assert compact.resident_kv_bytes == expected_compact_bpt * 2048
    assert expanded.resident_kv_bytes == expected_expanded_bpt * 2048
    assert compact.decode_history_read_bytes < expanded.decode_history_read_bytes
    assert expanded.decode_history_read_bytes / compact.decode_history_read_bytes == pytest.approx(
        expected_expanded_bpt / expected_compact_bpt, rel=1e-6
    )
