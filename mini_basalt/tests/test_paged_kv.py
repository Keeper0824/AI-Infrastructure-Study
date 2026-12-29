"""题 07 自动化黑盒验收测试集：Paged KV 块表映射、原子失败、取消回收、抢占重算与 1000 次随机 Fuzz。

覆盖规划题 07 全部黄金手算例与不变量：
1. 二级映射锚点：`block_table == [2, 0]` 且 `block_size == 4` 时，逻辑位置 `4` 严格映射到物理槽 `0`；
2. 块耗尽黄金例（块长 4、总计 3 块，A 占 5 token / 2 块，B 占 4 token / 1 块，B 再追加 +1 token）：
   - 分支 ① 原子分配失败（抛出 `OutOfKVBlocksError` 且零状态污染）；
   - 分支 ② 取消释放 A 后 B 顺利分配（同时验证双次 `free` 不重复入队）；
   - 分支 ③ 抢占 A -> B 完成释放 -> 重算 A 并用 `TinyDecoder` 验证与无抢占输出逐位一致；
3. 边界长度 `block_size - 1`、`block_size`、`block_size + 1` 与尾块内部碎片核验；
4. 1000 次固定种子随机追加 / 取消 / 抢占重算 / 释放 Fuzz，每步与连续张量逐位置精确比对，
   结束后校验空闲块 100% 回收。
"""

from __future__ import annotations

import random

import pytest
import torch

from labs.paged_kv import OutOfKVBlocksError, PagedKVCache
from labs.tiny_decoder import TinyDecoder, TinyDecoderConfig


def _make_kv_tensors(
    cache: PagedKVCache,
    num_tokens: int,
    *,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (cache.num_layers, num_tokens, cache.num_kv_heads, cache.head_dim)
    k = torch.randn(shape, generator=gen, dtype=cache.dtype, device=cache.device)
    v = torch.randn(shape, generator=gen, dtype=cache.dtype, device=cache.device)
    return k, v


@pytest.mark.cpu
def test_slot_of_golden_block_table_2_0_block_size_4() -> None:
    """规划题 07 黄金映射锚点：block_table=[2, 0], block_size=4 -> logical_pos=4 映射至物理槽 0。"""
    cache = PagedKVCache(num_blocks=3, block_size=4, num_layers=2, num_kv_heads=2, head_dim=8)
    g = torch.Generator().manual_seed(701)

    # 通过真实分配/释放让空闲队列头部精确呈 [2, 0]，零侵入构造 block_table=[2, 0]
    k1, v1 = _make_kv_tensors(cache, 1, gen=g)
    cache.append("tmp0", k1, v1)  # 占块 0
    cache.append("tmp1", k1, v1)  # 占块 1
    cache.append("tmp2", k1, v1)  # 占块 2
    cache.free("tmp2")            # free_blocks = [2]
    cache.free("tmp0")            # free_blocks = [2, 0]

    k5, v5 = _make_kv_tensors(cache, 5, gen=g)
    slots = cache.append("target", k5, v5, token_ids=[10, 11, 12, 13, 14])
    assert cache.block_table("target") == [2, 0]
    assert slots == [8, 9, 10, 11, 0]
    assert cache.slot_of("target", 0) == 8
    assert cache.slot_of("target", 3) == 11
    assert cache.slot_of("target", 4) == 0
    assert cache.slot_of("target", 7) == 3

    with pytest.raises(IndexError):
        cache.slot_of("target", -1)
    with pytest.raises(IndexError):
        cache.slot_of("target", 8)
    with pytest.raises(KeyError):
        cache.slot_of("missing", 0)

    k_back, v_back = cache.gather_kv("target")
    assert torch.equal(k_back, k5)
    assert torch.equal(v_back, v5)
    cache.check_invariants()


@pytest.mark.cpu
def test_block_exhaustion_branch1_atomic_failure_zero_leak() -> None:
    """黄金例分支 ①：3 物理块（块长 4），A=5(2块)、B=4(1块)，B 再追加 +1 必须原子失败且零污染。"""
    cache = PagedKVCache(num_blocks=3, block_size=4, num_layers=2, num_kv_heads=2, head_dim=8)
    g = torch.Generator().manual_seed(702)

    ka, va = _make_kv_tensors(cache, 5, gen=g)
    kb, vb = _make_kv_tensors(cache, 4, gen=g)
    kb_extra, vb_extra = _make_kv_tensors(cache, 1, gen=g)

    cache.append("A", ka, va, token_ids=[1, 2, 3, 4, 5])
    cache.append("B", kb, vb, token_ids=[10, 11, 12, 13])
    assert cache.free_block_count() == 0
    assert cache.active_block_count() == 3
    bt_b_before = cache.block_table("B")

    # 追加失败必须抛出 OutOfKVBlocksError，且 B 的块表、长度、历史与物理数据毫发无损
    with pytest.raises(OutOfKVBlocksError):
        cache.append("B", kb_extra, vb_extra, token_ids=[14])

    assert cache.block_table("B") == bt_b_before
    assert cache.seq_len("B") == 4
    assert cache.token_history("B") == [10, 11, 12, 13]
    assert cache.free_block_count() == 0
    assert torch.equal(cache.gather_kv("A")[0], ka)
    assert torch.equal(cache.gather_kv("B")[0], kb)
    cache.check_invariants()


@pytest.mark.cpu
def test_block_exhaustion_branch2_cancel_a_frees_for_b_and_double_free_safe() -> None:
    """黄金例分支 ②：取消释放 A 后 B 顺利追加 +1 token；重复 free(A) 绝不重复入队。"""
    cache = PagedKVCache(num_blocks=3, block_size=4, num_layers=2, num_kv_heads=2, head_dim=8)
    g = torch.Generator().manual_seed(703)

    ka, va = _make_kv_tensors(cache, 5, gen=g)
    kb, vb = _make_kv_tensors(cache, 4, gen=g)
    kb_extra, vb_extra = _make_kv_tensors(cache, 1, gen=g)

    cache.append("A", ka, va, token_ids=[1, 2, 3, 4, 5])
    cache.append("B", kb, vb, token_ids=[10, 11, 12, 13])

    freed = cache.free("A")
    assert len(freed) == 2
    assert cache.free_block_count() == 2
    assert not cache.has_request("A")
    # 双次 free 幂等且绝不重复入队
    assert cache.free("A") == []
    assert cache.free_block_count() == 2
    cache.check_invariants()

    # 现在 B 追加 +1 token 必须成功
    cache.append("B", kb_extra, vb_extra, token_ids=[14])
    assert cache.seq_len("B") == 5
    assert len(cache.block_table("B")) == 2
    assert cache.free_block_count() == 1
    k_b_all, v_b_all = cache.gather_kv("B")
    assert torch.equal(k_b_all, torch.cat([kb, kb_extra], dim=1))
    assert torch.equal(v_b_all, torch.cat([vb, vb_extra], dim=1))

    # 清空全部请求后 100% 回收
    cache.free("B")
    assert cache.free_block_count() == 3
    assert cache.active_block_count() == 0
    cache.check_invariants()


@pytest.mark.cpu
def test_block_exhaustion_branch3_preempt_a_and_recompute_exact_parity() -> None:
    """黄金例分支 ③：抢占 A -> B 顺利完成并释放 -> 从历史 token 重算 A，与无抢占输出逐位一致。"""
    cfg = TinyDecoderConfig(
        vocab_size=256,
        num_layers=2,
        hidden_size=128,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        ffn_hidden_size=256,
        attn_backend="eager",
        seed=42,
    )
    model = TinyDecoder(cfg).eval()
    cache = PagedKVCache(
        num_blocks=3,
        block_size=4,
        num_layers=cfg.num_layers,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
        device="cpu",
    )

    tokens_a = [3, 17, 42, 99, 128]
    next_token_a = [201]
    tokens_b = [5, 6, 7, 8]
    next_token_b = [9]

    def _run_and_extract_kv(token_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kv = model.make_kv_cache()
        ids = torch.tensor([token_ids], dtype=torch.long)
        with torch.inference_mode():
            logits = model(ids, past_kv=kv)
        # 转换为 [L, T, H_kv, D]
        ks = torch.stack([kv.get(l)[0][0].transpose(0, 1) for l in range(cfg.num_layers)], dim=0)  # type: ignore[index]
        vs = torch.stack([kv.get(l)[1][0].transpose(0, 1) for l in range(cfg.num_layers)], dim=0)  # type: ignore[index]
        return ks, vs, logits

    # 1. A(5) 与 B(4) 填满 3 块
    ka, va, _ = _run_and_extract_kv(tokens_a)
    kb, vb, _ = _run_and_extract_kv(tokens_b)
    cache.append("A", ka, va, token_ids=tokens_a)
    cache.append("B", kb, vb, token_ids=tokens_b)

    # 2. B 再追加 1 token 触发抢占 A
    with pytest.raises(OutOfKVBlocksError):
        cache.allocate("B", 1)
    preempted_a = cache.preempt("A")
    assert preempted_a.request_id == "A"
    assert preempted_a.saved_token_ids == tokens_a
    assert preempted_a.num_tokens_before_preempt == 5
    assert len(preempted_a.freed_blocks) == 2
    assert not cache.has_request("A")
    assert cache.free_block_count() == 2
    cache.check_invariants()

    # 3. B 完成并释放
    kb_all_ref, vb_all_ref, _ = _run_and_extract_kv(tokens_b + next_token_b)
    cache.append("B", kb_all_ref[:, -1:, :, :], vb_all_ref[:, -1:, :, :], token_ids=next_token_b)
    assert cache.seq_len("B") == 5
    cache.free("B")
    assert cache.free_block_count() == 3

    # 4. 物理块恢复后从保存的完整历史 token 重算 A 并继续生成下一 token
    recomputed_tokens_a = preempted_a.saved_token_ids + next_token_a
    ka_recomp, va_recomp, logits_recomp = _run_and_extract_kv(recomputed_tokens_a)
    cache.append("A", ka_recomp, va_recomp, token_ids=recomputed_tokens_a)
    assert cache.seq_len("A") == 6
    assert "A" not in cache.preempted_requests()

    # 与无抢占连续运行结果逐位对齐
    ka_clean, va_clean, logits_clean = _run_and_extract_kv(tokens_a + next_token_a)
    ka_paged, va_paged = cache.gather_kv("A")
    torch.testing.assert_close(ka_paged, ka_clean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(va_paged, va_clean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(logits_recomp, logits_clean, atol=1e-6, rtol=1e-6)
    cache.check_invariants()


@pytest.mark.cpu
@pytest.mark.parametrize("block_size", [4, 8])
def test_boundary_lengths_and_internal_fragmentation(block_size: int) -> None:
    """校验 block_size - 1 / block_size / block_size + 1 三种长度边界与尾块碎片统计。"""
    cache = PagedKVCache(num_blocks=16, block_size=block_size, num_layers=2, num_kv_heads=2, head_dim=8)
    g = torch.Generator().manual_seed(704 + block_size)

    for idx, length in enumerate((block_size - 1, block_size, block_size + 1)):
        rid = f"req_{idx}"
        k, v = _make_kv_tensors(cache, length, gen=g)
        cache.append(rid, k, v, token_ids=list(range(length)))
        expected_blocks = (length + block_size - 1) // block_size
        assert len(cache.block_table(rid)) == expected_blocks
        k_back, v_back = cache.gather_kv(rid)
        assert torch.equal(k_back, k)
        assert torch.equal(v_back, v)

    stats = cache.fragmentation_stats()
    # (B-1) 浪费 1 槽，B 浪费 0 槽，(B+1) 浪费 (B-1) 槽 -> 共浪费 B 槽
    assert stats["wasted_tail_slots"] == block_size
    assert stats["active_blocks"] + stats["free_blocks"] == cache.num_blocks
    cache.check_invariants()


@pytest.mark.cpu
def test_random_fuzz_1000_steps_matches_contiguous_reference() -> None:
    """固定种子 1000 次随机追加 / 取消 / 抢占重算 / 释放压测，与连续参考张量逐位比对。"""
    rng = random.Random(202607)
    gen = torch.Generator().manual_seed(202607)
    block_size = 4
    num_blocks = 12
    cache = PagedKVCache(
        num_blocks=num_blocks,
        block_size=block_size,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
    )

    # 连续张量参考真相：active_ref[rid] = (k_tensor, v_tensor, token_ids)
    active_ref: dict[str, tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
    preempted_ref: dict[str, tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
    next_req_num = 0

    for _ in range(1000):
        action = rng.choices(
            ["append_existing", "new_req", "free", "preempt", "recompute"],
            weights=[40, 25, 15, 10, 10],
            k=1,
        )[0]

        if action == "new_req" or (action == "append_existing" and not active_ref):
            rid = f"r{next_req_num}"
            next_req_num += 1
            t_new = rng.randint(1, 7)
            k, v = _make_kv_tensors(cache, t_new, gen=gen)
            toks = [rng.randint(0, 255) for _ in range(t_new)]
            try:
                cache.append(rid, k, v, token_ids=toks)
                active_ref[rid] = (k, v, toks)
            except OutOfKVBlocksError:
                assert not cache.has_request(rid)

        elif action == "append_existing":
            rid = rng.choice(list(active_ref.keys()))
            t_new = rng.randint(1, 5)
            k, v = _make_kv_tensors(cache, t_new, gen=gen)
            toks = [rng.randint(0, 255) for _ in range(t_new)]
            old_k, old_v, old_toks = active_ref[rid]
            old_len = cache.seq_len(rid)
            try:
                cache.append(rid, k, v, token_ids=toks)
                active_ref[rid] = (
                    torch.cat([old_k, k], dim=1),
                    torch.cat([old_v, v], dim=1),
                    old_toks + toks,
                )
            except OutOfKVBlocksError:
                # 原子失败不得污染旧状态
                assert cache.seq_len(rid) == old_len

        elif action == "free" and active_ref:
            rid = rng.choice(list(active_ref.keys()))
            freed = cache.free(rid)
            assert len(freed) > 0
            assert cache.free(rid) == []  # 顺带持续锤炼 double-free 安全
            del active_ref[rid]

        elif action == "preempt" and active_ref:
            rid = rng.choice(list(active_ref.keys()))
            old_k, old_v, old_toks = active_ref.pop(rid)
            snap = cache.preempt(rid)
            assert snap.saved_token_ids == old_toks
            assert snap.num_tokens_before_preempt == len(old_toks)
            preempted_ref[rid] = (old_k, old_v, old_toks)

        elif action == "recompute" and preempted_ref:
            rid = rng.choice(list(preempted_ref.keys()))
            saved_k, saved_v, saved_toks = preempted_ref[rid]
            try:
                cache.append(rid, saved_k, saved_v, token_ids=saved_toks)
                active_ref[rid] = preempted_ref.pop(rid)
            except OutOfKVBlocksError:
                assert not cache.has_request(rid)

        # 每一步校验全部物理不变量与任意抽查活跃请求内容逐位对齐
        cache.check_invariants()
        if active_ref:
            check_rid = rng.choice(list(active_ref.keys()))
            ref_k, ref_v, ref_toks = active_ref[check_rid]
            got_k, got_v = cache.gather_kv(check_rid)
            assert torch.equal(got_k, ref_k)
            assert torch.equal(got_v, ref_v)
            assert cache.token_history(check_rid) == ref_toks

    # 结束后清空全部活跃请求，验证 100% 块回收
    for rid in list(active_ref.keys()):
        cache.free(rid)
    for rid in list(preempted_ref.keys()):
        cache.free(rid)
    assert cache.active_block_count() == 0
    assert cache.free_block_count() == num_blocks
    cache.check_invariants()
