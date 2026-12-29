#!/usr/bin/env python3
"""题 08：链式前缀缓存（Prefix Cache）、共享引用计数与 LRU 淘汰清旧键。

标准用法（完成 TODO 后在 mini_basalt/ 下运行）：
    python -m pytest tests/test_prefix.py

上游源码与参考：
- vllm/v1/core/kv_cache_utils.py (`hash_block_tokens`)
- vllm/v1/core/block_pool.py (`BlockPool.get_cached_block`, `cache_full_blocks`, `touch`, `free_blocks`)
- vllm/v1/core/kv_cache_manager.py (`get_computed_blocks`)
- tests/v1/core/test_prefix_caching.py
- 规划文档：实习规划.md 题 08
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

GENESIS_PARENT_HASH = "GENESIS"
BlockState = Literal["FREE", "CACHED_IDLE", "ACTIVE"]


# ---------------------------------------------------------------------------
# 异常与数据结构（AI 完整实现）
# ---------------------------------------------------------------------------


class OutOfPrefixBlocksError(RuntimeError):
    """前缀缓存块池无可用空闲块且无可淘汰缓存块时抛出的异常（要求零污染）。"""


@dataclass
class PrefixBlockMeta:
    """单个物理块在前缀缓存中的元数据（清晰刻画 FREE / CACHED_IDLE / ACTIVE 三态）。"""

    physical_block_id: int
    ref_count: int = 0
    block_hash: str | None = None
    parent_hash: str | None = None
    tokens: tuple[int, ...] | None = None
    model_ctx: str = ""

    @property
    def state(self) -> BlockState:
        if self.ref_count > 0:
            return "ACTIVE"
        if self.block_hash is not None:
            return "CACHED_IDLE"
        return "FREE"

    def to_dict(self) -> dict[str, Any]:
        return {
            "physical_block_id": self.physical_block_id,
            "state": self.state,
            "ref_count": self.ref_count,
            "block_hash": self.block_hash,
            "parent_hash": self.parent_hash,
            "tokens": list(self.tokens) if self.tokens is not None else None,
            "model_ctx": self.model_ctx,
        }


@dataclass(frozen=True)
class PrefixLookupResult:
    """单次最长前缀匹配查询结果。"""

    matched_block_ids: list[int]
    matched_hashes: list[str]
    matched_tokens: int
    queried_tokens: int
    hit_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PrefixCacheMetrics:
    """前缀缓存命中率与唯一物理块容量守恒统计报告。"""

    total_queries: int
    total_queried_tokens: int
    total_hit_tokens: int
    hit_token_ratio: float
    evictions: int
    active_unique_blocks: int
    cached_idle_blocks: int
    free_blocks: int
    total_blocks: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 核心 TODO 1：链式块哈希键生成
# ---------------------------------------------------------------------------


def compute_block_hash(
    parent_hash: str | None,
    block_tokens: Sequence[int],
    *,
    model_ctx: str = "default",
) -> str:
    """计算绑定父块摘要与模型上下文的确定性链式块哈希（SHA-256 十六进制串）。

    契约与输入/输出：
    - `parent_hash`: 前一逻辑整块的哈希摘要；第 0 块传入 `None`（逻辑上绑定 `GENESIS_PARENT_HASH`）。
    - `block_tokens`: 当前整块的 token ID 序列（必须非空，空序列抛出 `ValueError`）。
    - `model_ctx`: 模型/权重上下文标识（防止不同模型或不同 KV 精度配置之间误命中）。
    - 返回 64 字符小写 SHA-256 十六进制摘要字符串。

    必须满足的不变量与边界坑点：
    1. 确定性：相同 `(parent_hash, tuple(block_tokens), model_ctx)` 在任何进程中产出完全一致的哈希；
    2. 父块链式绑定：即使 `block_tokens` 完全相同，只要 `parent_hash` 不同，哈希必须不同
       （防止不同上下文前缀后的相同片段误复用错误 KV）；
    3. 边界防碰撞：序列化 token 序列时不可简单拼接数字字符串（如 `[1, 23]` 与 `[12, 3]` 绝不可碰撞）；
    4. 上游参考：`vllm/v1/core/kv_cache_utils.py` (`hash_block_tokens`)；
       验收标准见 `实习规划.md` 题 08 与 `tests/test_prefix.py`。
    """
    raise NotImplementedError(
        "TODO(Q08-PREFIX-1): Compute deterministic chained SHA-256 hash over (parent_hash, block_tokens, model_ctx)"
    )


# ---------------------------------------------------------------------------
# 核心 TODO 2～6：带共享引用计数与 LRU 淘汰的前缀缓存块池
# ---------------------------------------------------------------------------


class PrefixCacheBlockPool:
    """支持整块前缀共享、引用计数保护与 LRU 淘汰清旧键的物理块池。

    工程底座已初始化的状态容器（均按唯一物理块 ID `0 .. num_blocks - 1` 索引）：
    - `self.num_blocks`: 物理块总数；
    - `self.block_size`: 单块 token 数（仅满块允许发布共享，未满尾块绝不发布）；
    - `self._blocks: list[PrefixBlockMeta]` — 每个物理块的元数据；
    - `self._hash_to_block: dict[str, int]` — 当前有效 `block_hash -> physical_block_id` 索引；
    - `self._free_blocks: OrderedDict[int, None]` — 未缓存空闲块队列（`FREE`：`ref_count == 0` 且无哈希）；
    - `self._evictable_lru: OrderedDict[int, None]` — 可淘汰缓存块 LRU 队列（`CACHED_IDLE`：`ref_count == 0` 且有哈希；
      队首为最久未用 LRU 端，队尾为最近释放 MRU 端）；
    - 统计计数器：`self._total_queries`, `self._total_queried_tokens`, `self._total_hit_tokens`, `self._evictions`。
    """

    def __init__(self, *, num_blocks: int, block_size: int) -> None:
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")

        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)

        self._blocks: list[PrefixBlockMeta] = [
            PrefixBlockMeta(physical_block_id=bid) for bid in range(self.num_blocks)
        ]
        self._hash_to_block: dict[str, int] = {}
        self._free_blocks: OrderedDict[int, None] = OrderedDict((bid, None) for bid in range(self.num_blocks))
        self._evictable_lru: OrderedDict[int, None] = OrderedDict()

        self._total_queries: int = 0
        self._total_queried_tokens: int = 0
        self._total_hit_tokens: int = 0
        self._evictions: int = 0

    # ------------------------------------------------------------------
    # 工程辅助与不变量审计（AI 完整实现）
    # ------------------------------------------------------------------

    def _validate_block_id(self, block_id: int) -> None:
        if not (0 <= block_id < self.num_blocks):
            raise IndexError(f"physical_block_id={block_id} out of range [0, {self.num_blocks})")

    def block_meta(self, block_id: int) -> PrefixBlockMeta:
        self._validate_block_id(block_id)
        return self._blocks[block_id]

    def allocate_blocks(self, num_blocks: int) -> list[int]:
        """原子申请 `num_blocks` 个物理块（不足时自动调用 `evict()` 驱逐 LRU 空闲缓存块，并置为 ACTIVE）。"""
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be >= 0, got {num_blocks}")
        if num_blocks == 0:
            return []

        available = len(self._free_blocks) + len(self._evictable_lru)
        if available < num_blocks:
            raise OutOfPrefixBlocksError(
                f"Insufficient prefix blocks: requested={num_blocks}, "
                f"free={len(self._free_blocks)}, evictable={len(self._evictable_lru)}"
            )

        need_evict = max(0, num_blocks - len(self._free_blocks))
        if need_evict > 0:
            self.evict(need_evict)

        chosen = list(self._free_blocks.keys())[:num_blocks]
        self.acquire(chosen)
        return chosen

    def metrics(self) -> PrefixCacheMetrics:
        """返回累计 `hit_tokens / queried_tokens` 命中率与按唯一物理块核算的容量守恒报告。"""
        active_unique = sum(1 for m in self._blocks if m.ref_count > 0)
        cached_idle = len(self._evictable_lru)
        free_cnt = len(self._free_blocks)
        ratio = (
            self._total_hit_tokens / self._total_queried_tokens
            if self._total_queried_tokens > 0
            else 0.0
        )
        return PrefixCacheMetrics(
            total_queries=self._total_queries,
            total_queried_tokens=self._total_queried_tokens,
            total_hit_tokens=self._total_hit_tokens,
            hit_token_ratio=ratio,
            evictions=self._evictions,
            active_unique_blocks=active_unique,
            cached_idle_blocks=cached_idle,
            free_blocks=free_cnt,
            total_blocks=self.num_blocks,
        )

    def check_invariants(self) -> None:
        """校验四态互斥、唯一物理块守恒与哈希表无悬空/旧键残留不变量。"""
        active_ids = {m.physical_block_id for m in self._blocks if m.ref_count > 0}
        idle_ids = set(self._evictable_lru.keys())
        free_ids = set(self._free_blocks.keys())

        if active_ids & idle_ids or active_ids & free_ids or idle_ids & free_ids:
            raise AssertionError(
                f"Block state overlap: active={active_ids}, idle={idle_ids}, free={free_ids}"
            )
        if active_ids | idle_ids | free_ids != set(range(self.num_blocks)):
            raise AssertionError(
                f"Unique block conservation violated: active({len(active_ids)}) + "
                f"idle({len(idle_ids)}) + free({len(free_ids)}) != {self.num_blocks}"
            )
        for bid in idle_ids:
            meta = self._blocks[bid]
            if meta.ref_count != 0 or meta.block_hash is None:
                raise AssertionError(f"Invalid CACHED_IDLE block {bid}: {meta}")
        for bid in free_ids:
            meta = self._blocks[bid]
            if meta.ref_count != 0 or meta.block_hash is not None:
                raise AssertionError(f"Invalid FREE block {bid}: {meta}")
        for h, bid in self._hash_to_block.items():
            meta = self._blocks[bid]
            if meta.block_hash != h:
                raise AssertionError(
                    f"Stale hash mapping detected: hash {h[:12]}... -> block {bid} (actual={meta.block_hash})"
                )

    # ------------------------------------------------------------------
    # 核心 TODO：最长前缀查询、满块发布、引用计数与 LRU 淘汰
    # ------------------------------------------------------------------

    def lookup_longest(
        self,
        token_ids: Sequence[int],
        *,
        model_ctx: str = "default",
    ) -> PrefixLookupResult:
        """按块长 `self.block_size` 沿父块链顺序查找最长连续命中的整块前缀。

        契约与输入/输出：
        - `token_ids`: 待查询请求的完整 token ID 序列（长度可为任意 `>= 0`）。
        - `model_ctx`: 模型上下文标识。
        - 返回 `PrefixLookupResult`：
          - `matched_block_ids`: 连续命中的物理块 ID 列表；
          - `matched_hashes`: 对应的链式块哈希列表；
          - `matched_tokens`: `len(matched_block_ids) * self.block_size`；
          - `queried_tokens`: `len(token_ids)`；
          - `hit_rate`: `matched_tokens / queried_tokens`（空查询为 `0.0`）。

        必须满足的不变量与边界坑点：
        1. 仅按整块（`len(token_ids) // self.block_size` 块）查询，不足一整块的尾部零头绝不参与匹配；
        2. 严格连续前缀语义：从第 0 块开始按链式 `parent_hash` 依次查询 `self._hash_to_block`，
           **一旦某一块未命中必须立即停止**（即使后续块文本恰好相同，也不得跨越失配块命中）；
        3. 只读查询：本方法**不修改任何块的 `ref_count` 或队列归属**（调用方决定复用时再显式 `acquire`）；
        4. 统计记账：每次调用累加 `self._total_queries += 1`、`self._total_queried_tokens += len(token_ids)`
           与 `self._total_hit_tokens += matched_tokens`；
        5. 黄金例（规划题 08）：块长 `4`、已发布 `0..7`（尾块 `8..9` 不共享）时，
           原串命中 `8`、改下标 `5` 命中 `4`、改下标 `0` 命中 `0`、改第一块留相同第二块命中 `0`。
        """
        raise NotImplementedError(
            "TODO(Q08-PREFIX-2): Walk full blocks with chained parent_hash and stop at first miss"
        )

    def publish_full(
        self,
        physical_block_id: int,
        parent_hash: str | None,
        block_tokens: Sequence[int],
        *,
        model_ctx: str = "default",
    ) -> str:
        """将一个**已写满整块**且当前处于 `ACTIVE` 状态的物理块发布到前缀哈希索引中。

        契约与输入/输出：
        - `physical_block_id`: 目标物理块 ID（须合法且当前 `ref_count >= 1`，否则抛 `IndexError`/`ValueError`）。
        - `parent_hash`: 前一逻辑整块的哈希（第 0 块为 `None`）。
        - `block_tokens`: 当前整块的 token ID 序列（**长度必须严格等于 `self.block_size`**，
          未满尾块或超长输入必须抛出 `ValueError`，确保尾块绝不被发布共享！）。
        - `model_ctx`: 模型上下文标识。
        - 返回发布后的链式哈希字符串 `block_hash`。

        必须满足的不变量与边界坑点：
        1. 若该物理块此前曾绑定过旧的 `block_hash`，发布新键前必须先从 `self._hash_to_block` 清除旧键；
        2. 更新 `meta.block_hash`、`meta.parent_hash`、`meta.tokens`、`meta.model_ctx` 并写入
           `self._hash_to_block[block_hash] = physical_block_id`（若相同哈希已存在且指向不同块，
           亦须保持索引与元数据一致、不可留下悬空映射）；
        3. 上游参考：`vllm/v1/core/block_pool.py` (`cache_full_blocks`)；
           验收标准见 `实习规划.md` 题 08 与 `tests/test_prefix.py`。
        """
        raise NotImplementedError(
            "TODO(Q08-PREFIX-3): Publish a full ACTIVE block into the chained hash table (reject partial tail blocks)"
        )

    def acquire(self, block_ids: Sequence[int]) -> None:
        """对指定物理块列表增加共享引用计数，并将从 `0 -> 1` 的块移出空闲/可淘汰队列。

        契约与输入/输出：
        - `block_ids`: 待引用的物理块 ID 序列（所有 ID 须合法，否则先校验并抛出 `IndexError`）。
        - 原地更新元数据与队列，无返回值。

        必须满足的不变量：
        1. 对 `block_ids` 中每个块（允许在单次共享调用或多次请求间叠加），`meta.ref_count += 1`；
        2. 若块原本处于 `self._free_blocks` 或 `self._evictable_lru`（`ref_count == 0`），
           必须在引用计数变为 `1` 时立即将其移出对应队列（变成 `ACTIVE`，绝不可在被引用期间被 `evict`）；
        3. 上游参考：`vllm/v1/core/block_pool.py` (`touch`)。
        """
        raise NotImplementedError(
            "TODO(Q08-PREFIX-4): Increment ref_count and remove 0->1 blocks from free/evictable LRU queues"
        )

    def release(self, block_ids: Sequence[int]) -> None:
        """对指定物理块列表减少引用计数；当 `ref_count` 降至 `0` 时按是否已发布哈希分流回对应队列。

        契约与输入/输出：
        - `block_ids`: 待释放引用的物理块 ID 序列（所有 ID 须合法；若某块当前 `ref_count == 0`，
          必须抛出 `ValueError` 防止双重释放导致负引用计数）。
        - 原地更新元数据与队列，无返回值。

        必须满足的不变量与边界坑点：
        1. 当 `ref_count` 仍 `> 0`（仍有其他并发请求共享该块）时，该块继续保持 `ACTIVE`，绝不可进入淘汰队列；
        2. 当 `ref_count` 恰好降至 `0` 时：
           - 若 `meta.block_hash is not None`（已发布整块），进入 `self._evictable_lru` 的 **MRU 队尾**
             （转为 `CACHED_IDLE`：后续请求仍可命中，但容量紧张时可按 LRU 淘汰）；
           - 若 `meta.block_hash is None`（未发布的尾块或未写入块），回到 `self._free_blocks`（转为 `FREE`）；
        3. 上游参考：`vllm/v1/core/block_pool.py` (`free_blocks`)。
        """
        raise NotImplementedError(
            "TODO(Q08-PREFIX-5): Decrement ref_count and route 1->0 blocks to evictable_lru or free_blocks"
        )

    def evict(self, num_blocks: int = 1) -> list[int]:
        """按 LRU 顺序从 `CACHED_IDLE` 队列驱逐 `num_blocks` 个缓存块，彻底清除其旧哈希映射并回收到 `FREE`。

        契约与输入/输出：
        - `num_blocks`: 需要驱逐的块数（须 `>= 1`，否则抛 `ValueError`）。
        - 返回被驱逐并清空为 `FREE` 状态的物理块 ID 列表（长度为 `num_blocks`）。

        必须满足的不变量与关键红线（规划题 08）：
        1. **原子性与引用保护**：仅允许驱逐 `self._evictable_lru` 中 `ref_count == 0` 的块；
           若可淘汰块数 `< num_blocks`，必须原子抛出 `OutOfPrefixBlocksError`，绝不执行部分淘汰！
        2. **LRU 顺序**：从 `self._evictable_lru` 队首（最久未用端 `last=False`）依次弹出；
        3. **彻底清除旧哈希映射（核心红线）**：每淘汰一个物理块，必须将其旧 `meta.block_hash`
           从 `self._hash_to_block` 中彻底删除，并将 `meta.block_hash / parent_hash / tokens` 全部清空，
           `meta.model_ctx` 置空，然后把该物理块放回 `self._free_blocks` 并累加 `self._evictions += 1`；
           确保被淘汰的旧前缀后续再查询时绝不会误命中已被复用的物理块！
        4. 验收标准：见 `实习规划.md` 题 08 与 `tests/test_prefix.py`。
        """
        raise NotImplementedError(
            "TODO(Q08-PREFIX-6): Atomically evict LRU idle cached blocks, purge old hashes from index, and move to free_blocks"
        )
