"""题 08 自动化黑盒验收测试集：链式前缀缓存、8/4/0 命中失配、共享引用计数、淘汰清旧键与数值对齐。

覆盖规划题 08 全部黄金测试例与不变量：
1. 链式块哈希：确定性、父块变化敏感性、`model_ctx` 隔离与防序列拼接碰撞；
2. 经典 `8 / 4 / 0` 失配测试（块长 4，写入 0..9 共 10 token，仅发布前 2 整块，尾块 8..9 禁止发布）：
   - ① 原串 -> 命中 8 token；
   - ② 改下标 5 -> 命中 4 token；
   - ③ 改下标 0 -> 命中 0 token；
   - ④ 第一块不同但第二块完全相同 -> 命中 0 token（父块链式约束）；
3. 双请求共享 + 部分取消（`ref_count: 2 -> 1` 不可驱逐）+ 全部释放后强制 LRU 淘汰并彻底清除旧键；
4. 按唯一物理块检查总容量守恒与 `hit_tokens / queried_tokens` 报告；
5. 结合题 02 `TinyDecoder` 验证“前缀命中复用 KV + 尾块增量”与“全量重算”logits 严格对齐。
"""

from __future__ import annotations

import pytest
import torch

from labs.prefix import (
    OutOfPrefixBlocksError,
    PrefixCacheBlockPool,
    compute_block_hash,
)
from labs.tiny_decoder import TinyDecoder, TinyDecoderConfig


def _publish_prefix_blocks(
    pool: PrefixCacheBlockPool,
    block_ids: list[int],
    token_ids: list[int],
    *,
    model_ctx: str = "default",
) -> list[str]:
    """辅助函数：仅对前 `len(token_ids) // block_size` 个满块依次链式发布共享。"""
    bs = pool.block_size
    num_full = len(token_ids) // bs
    hashes: list[str] = []
    parent: str | None = None
    for idx in range(num_full):
        chunk = token_ids[idx * bs : (idx + 1) * bs]
        h = pool.publish_full(block_ids[idx], parent, chunk, model_ctx=model_ctx)
        hashes.append(h)
        parent = h
    return hashes


@pytest.mark.cpu
def test_chained_block_hash_determinism_parent_binding_and_collision_safety() -> None:
    h_a = compute_block_hash(None, [0, 1, 2, 3], model_ctx="granite")
    h_a_repeat = compute_block_hash(None, [0, 1, 2, 3], model_ctx="granite")
    assert h_a == h_a_repeat
    assert len(h_a) == 64

    # 不同父块 + 相同第二块 token -> 哈希必须不同
    h_b = compute_block_hash(None, [10, 11, 12, 13], model_ctx="granite")
    h_child_from_a = compute_block_hash(h_a, [4, 5, 6, 7], model_ctx="granite")
    h_child_from_b = compute_block_hash(h_b, [4, 5, 6, 7], model_ctx="granite")
    assert h_child_from_a != h_child_from_b

    # 不同模型上下文隔离
    assert compute_block_hash(None, [0, 1, 2, 3], model_ctx="other") != h_a

    # 序列边界防拼接碰撞：[1, 23] vs [12, 3]
    assert compute_block_hash(None, [1, 23]) != compute_block_hash(None, [12, 3])

    with pytest.raises(ValueError):
        compute_block_hash(None, [])


@pytest.mark.cpu
def test_prefix_cache_golden_8_4_0_and_different_parent_same_second_block() -> None:
    """规划题 08 经典 8 / 4 / 0 命中失配与父块链式约束测试（块长 4，10 token）。"""
    pool = PrefixCacheBlockPool(num_blocks=6, block_size=4)
    base_tokens = list(range(10))  # 0..9：整块 [0..3], [4..7]，尾块 [8..9]

    req_blocks = pool.allocate_blocks(3)
    published = _publish_prefix_blocks(pool, req_blocks, base_tokens)
    assert len(published) == 2

    # 未满尾块 [8, 9] 绝不允许发布共享
    with pytest.raises(ValueError):
        pool.publish_full(req_blocks[2], published[-1], [8, 9])

    # ① 原串 -> 精确命中前 2 整块 = 8 token（尾块不共享）
    res_8 = pool.lookup_longest(base_tokens)
    assert res_8.matched_tokens == 8
    assert res_8.matched_block_ids == req_blocks[:2]
    assert res_8.queried_tokens == 10
    assert res_8.hit_rate == pytest.approx(0.8)

    # ② 修改下标 5 -> 第 0 块命中、第 1 块失配 -> 命中 4 token
    mut_idx5 = list(base_tokens)
    mut_idx5[5] = 999
    res_4 = pool.lookup_longest(mut_idx5)
    assert res_4.matched_tokens == 4
    assert res_4.matched_block_ids == req_blocks[:1]

    # ③ 修改下标 0 -> 第 0 块即失配 -> 命中 0 token
    mut_idx0 = list(base_tokens)
    mut_idx0[0] = 999
    res_0 = pool.lookup_longest(mut_idx0)
    assert res_0.matched_tokens == 0
    assert res_0.matched_block_ids == []

    # ④ 第一块完全不同，但第二块与原串完全相同 [4,5,6,7] -> 受父块链式约束必须命中 0 token
    diff_parent_same_b1 = [100, 101, 102, 103, 4, 5, 6, 7, 8, 9]
    res_parent_miss = pool.lookup_longest(diff_parent_same_b1)
    assert res_parent_miss.matched_tokens == 0
    assert res_parent_miss.matched_block_ids == []

    # 累计命中率报告核对：(8 + 4 + 0 + 0) / (10 * 4) = 12 / 40 = 0.3
    m = pool.metrics()
    assert m.total_queries == 4
    assert m.total_queried_tokens == 40
    assert m.total_hit_tokens == 12
    assert m.hit_token_ratio == pytest.approx(12 / 40)
    pool.check_invariants()


@pytest.mark.cpu
def test_dual_request_sharing_partial_cancel_and_eviction_purges_old_keys() -> None:
    """双请求共享前 2 块 -> 取消其一保护不被驱逐 -> 全部释放后容量压力淘汰并彻底清旧键。"""
    pool = PrefixCacheBlockPool(num_blocks=4, block_size=4)
    tokens_ab = list(range(10))  # 需 2 共享整块 + 1 私有尾块

    # 1. 请求 A 申请 3 块并发布前 2 整块
    blocks_a = pool.allocate_blocks(3)
    _publish_prefix_blocks(pool, blocks_a, tokens_ab)
    shared = blocks_a[:2]
    tail_a = blocks_a[2]

    # 2. 请求 B 命中前 2 块并共享引用，仅额外申请 1 个尾块 -> 全部 4 个唯一物理块用满
    hit_b = pool.lookup_longest(tokens_ab)
    assert hit_b.matched_block_ids == shared
    pool.acquire(shared)
    tail_b = pool.allocate_blocks(1)[0]

    assert pool.block_meta(shared[0]).ref_count == 2
    assert pool.block_meta(shared[1]).ref_count == 2
    m_shared = pool.metrics()
    # 按唯一物理块检查容量守恒（共享块只计一次，绝不重复计成 6 块）
    assert m_shared.active_unique_blocks == 4
    assert m_shared.cached_idle_blocks == 0
    assert m_shared.free_blocks == 0
    pool.check_invariants()

    # 3. 取消请求 A：shared 引用计数 2 -> 1（仍 ACTIVE，不可驱逐），tail_a 回到 FREE
    pool.release(blocks_a)
    assert pool.block_meta(shared[0]).ref_count == 1
    assert pool.block_meta(shared[0]).state == "ACTIVE"
    assert pool.block_meta(tail_a).state == "FREE"
    with pytest.raises(OutOfPrefixBlocksError):
        pool.evict(1)
    pool.check_invariants()

    # 4. 释放请求 B：shared 降为 0 进入 CACHED_IDLE（可命中、可淘汰），tail_b 回到 FREE
    pool.release([*shared, tail_b])
    assert pool.block_meta(shared[0]).state == "CACHED_IDLE"
    assert pool.block_meta(shared[1]).state == "CACHED_IDLE"
    assert pool.lookup_longest(tokens_ab).matched_tokens == 8
    pool.check_invariants()

    # 5. 容量压力：请求 C 需要全部 4 个物理块（只有 2 FREE，强制淘汰 2 个 CACHED_IDLE 块）
    tokens_c = list(range(100, 116))  # 4 个全新整块
    blocks_c = pool.allocate_blocks(4)
    assert len(set(blocks_c)) == 4
    assert pool.metrics().evictions == 2

    # 核心红线：旧键必须已被彻底清除，查原串 0..9 必须未命中！
    assert pool.lookup_longest(tokens_ab).matched_tokens == 0

    # 发布 C 的新整块并验证新前缀可命中
    _publish_prefix_blocks(pool, blocks_c, tokens_c)
    assert pool.lookup_longest(tokens_c).matched_tokens == 16
    pool.check_invariants()

    # 释放全部并检查双重释放保护
    pool.release(blocks_c)
    with pytest.raises(ValueError):
        pool.release([blocks_c[0]])
    pool.check_invariants()


@pytest.mark.cpu
def test_lru_eviction_order_and_atomic_insufficient_evict() -> None:
    """验证 LRU 淘汰优先驱逐最早释放的空闲缓存块，且不足时原子失败。"""
    pool = PrefixCacheBlockPool(num_blocks=3, block_size=4)

    b0 = pool.allocate_blocks(1)[0]
    pool.publish_full(b0, None, [1, 2, 3, 4])
    b1 = pool.allocate_blocks(1)[0]
    pool.publish_full(b1, None, [5, 6, 7, 8])
    b2 = pool.allocate_blocks(1)[0]
    pool.publish_full(b2, None, [9, 10, 11, 12])

    # 先释放 b0，再释放 b1，b2 保持 ACTIVE
    pool.release([b0])
    pool.release([b1])

    # 请求淘汰 3 块但仅有 2 个可淘汰块 -> 原子失败，不淘汰任何块
    with pytest.raises(OutOfPrefixBlocksError):
        pool.evict(3)
    assert pool.lookup_longest([1, 2, 3, 4]).matched_tokens == 4
    assert pool.lookup_longest([5, 6, 7, 8]).matched_tokens == 4

    # 淘汰 1 块必须先淘汰更早进入 LRU 的 b0，保留 b1
    evicted = pool.evict(1)
    assert evicted == [b0]
    assert pool.lookup_longest([1, 2, 3, 4]).matched_tokens == 0
    assert pool.lookup_longest([5, 6, 7, 8]).matched_tokens == 4
    pool.check_invariants()


@pytest.mark.cpu
def test_prefix_hit_kv_reuse_matches_tiny_decoder_full_recompute_logits() -> None:
    """规划题 08 数值对照：前缀命中复用前 8 token KV + 尾块 2 token 增量与全量重算 logits 严格一致。"""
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
    pool = PrefixCacheBlockPool(num_blocks=6, block_size=4)

    seq_a = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]
    seq_b = [11, 22, 33, 44, 55, 66, 77, 88, 123, 234]  # 共享前 8 token，尾块 2 token 不同

    # 请求 A 全量运行并将前 2 整块 KV 存入物理块映射（按 physical_block_id 索引）
    kv_a = model.make_kv_cache()
    with torch.inference_mode():
        _ = model(torch.tensor([seq_a], dtype=torch.long), past_kv=kv_a)

    blocks_a = pool.allocate_blocks(3)
    _publish_prefix_blocks(pool, blocks_a, seq_a)
    stored_block_kv: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for blk_idx in range(2):
        bid = blocks_a[blk_idx]
        s, e = blk_idx * 4, (blk_idx + 1) * 4
        stored_block_kv[bid] = [
            (kv_a.get(l)[0][:, :, s:e, :].clone(), kv_a.get(l)[1][:, :, s:e, :].clone())  # type: ignore[index]
            for l in range(cfg.num_layers)
        ]

    # 请求 B 查前缀缓存命中 8 token，仅增量计算剩余 2 token
    hit = pool.lookup_longest(seq_b)
    assert hit.matched_tokens == 8
    pool.acquire(hit.matched_block_ids)

    kv_b_reused = model.make_kv_cache()
    for bid in hit.matched_block_ids:
        for layer_idx, (k_blk, v_blk) in enumerate(stored_block_kv[bid]):
            kv_b_reused.append(layer_idx, k_blk, v_blk)

    with torch.inference_mode():
        logits_b_inc = model(torch.tensor([seq_b[hit.matched_tokens :]], dtype=torch.long), past_kv=kv_b_reused)
        logits_b_full = model(torch.tensor([seq_b], dtype=torch.long), past_kv=None)

    torch.testing.assert_close(
        logits_b_inc,
        logits_b_full[:, hit.matched_tokens :, :],
        atol=1e-5,
        rtol=1e-4,
    )
    pool.release(hit.matched_block_ids)
    pool.release(blocks_a)
    pool.check_invariants()
