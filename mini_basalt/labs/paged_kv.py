#!/usr/bin/env python3
"""题 07：Paged KV 物理块分配、二级槽位映射、原子失败、抢占重算与取消回收。

标准用法（完成 TODO 后在 mini_basalt/ 下运行）：
    python -m pytest tests/test_paged_kv.py

上游源码与参考：
- vllm/v1/core/kv_cache_manager.py (`KVCacheManager.get_computed_blocks`, `allocate_slots`, `free`)
- vllm/v1/core/block_pool.py (`BlockPool.get_new_blocks`, `free_blocks`)
- vllm/v1/worker/gpu/model_runner.py (`block_table`, `slot_mapping`)
- vllm/v1/core/sched/scheduler.py (`Scheduler._preempt_request`, `finish_requests`)
- 规划文档：实习规划.md 题 07
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch


# ---------------------------------------------------------------------------
# 异常与数据结构（AI 完整实现）
# ---------------------------------------------------------------------------


class OutOfKVBlocksError(RuntimeError):
    """物理 KV 块耗尽时抛出的异常（要求触发时对缓存状态零污染）。"""


@dataclass(frozen=True)
class PreemptedRequest:
    """被抢占请求释放物理块后的重算快照（保留完整历史 token 以便后续重算）。"""

    request_id: str
    saved_token_ids: list[int]
    num_tokens_before_preempt: int
    freed_blocks: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 分页 KV 块池与二级映射管理器（工程壳由 AI 实现，5 个核心操作留 TODO）
# ---------------------------------------------------------------------------


class PagedKVCache:
    """无共享语义的分页 KV 块池（题 07 核心；前缀共享在题 08 `labs/prefix.py` 扩展）。

    物理池张量排布：
    - `self._k_pool`: shape `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`
    - `self._v_pool`: shape `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`
    - 逻辑位置 `logical_pos` 对应的物理槽位编号定义为：
      `physical_slot = block_table[logical_pos // block_size] * block_size + (logical_pos % block_size)`。

    工程底座已初始化的状态容器：
    - `self._free_blocks: deque[int]` — 空闲物理块 FIFO 队列（初始为 `0 .. num_blocks - 1`）；
    - `self._block_tables: dict[str, list[int]]` — 每条活跃请求的物理块表；
    - `self._seq_lens: dict[str, int]` — 每条活跃请求已写入的逻辑 token 长度；
    - `self._token_histories: dict[str, list[int]]` — 每条活跃请求记录的历史 token ID（供抢占重算）；
    - `self._preempted: dict[str, PreemptedRequest]` — 当前处于“被抢占待重算”状态的请求记录。
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        num_layers: int = 2,
        num_kv_heads: int = 2,
        head_dim: int = 16,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if num_layers < 1 or num_kv_heads < 1 or head_dim < 1:
            raise ValueError(
                f"Invalid KV dimensions: L={num_layers}, H_kv={num_kv_heads}, D={head_dim}"
            )

        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)

        pool_shape = (
            self.num_layers,
            self.num_blocks,
            self.block_size,
            self.num_kv_heads,
            self.head_dim,
        )
        self._k_pool = torch.zeros(pool_shape, dtype=self.dtype, device=self.device)
        self._v_pool = torch.zeros(pool_shape, dtype=self.dtype, device=self.device)

        self._free_blocks: deque[int] = deque(range(self.num_blocks))
        self._block_tables: dict[str, list[int]] = {}
        self._seq_lens: dict[str, int] = {}
        self._token_histories: dict[str, list[int]] = {}
        self._preempted: dict[str, PreemptedRequest] = {}

    # ------------------------------------------------------------------
    # 只读观测、回读与不变量审计辅助接口（AI 完整实现）
    # ------------------------------------------------------------------

    def has_request(self, request_id: str) -> bool:
        return request_id in self._block_tables

    def block_table(self, request_id: str) -> list[int]:
        if request_id not in self._block_tables:
            raise KeyError(f"Unknown active request_id: {request_id!r}")
        return list(self._block_tables[request_id])

    def seq_len(self, request_id: str) -> int:
        return int(self._seq_lens.get(request_id, 0))

    def token_history(self, request_id: str) -> list[int]:
        if request_id in self._token_histories:
            return list(self._token_histories[request_id])
        if request_id in self._preempted:
            return list(self._preempted[request_id].saved_token_ids)
        raise KeyError(f"Unknown request_id: {request_id!r}")

    def free_block_count(self) -> int:
        return len(self._free_blocks)

    def active_block_count(self) -> int:
        return sum(len(bt) for bt in self._block_tables.values())

    def preempted_requests(self) -> dict[str, PreemptedRequest]:
        return dict(self._preempted)

    def fragmentation_stats(self) -> dict[str, Any]:
        """量化当前所有活跃请求的尾块内部碎片。"""
        used_tokens = sum(self._seq_lens.values())
        allocated_slots = self.active_block_count() * self.block_size
        wasted_slots = allocated_slots - used_tokens
        frag_ratio = (wasted_slots / allocated_slots) if allocated_slots > 0 else 0.0
        return {
            "active_requests": len(self._block_tables),
            "active_blocks": self.active_block_count(),
            "free_blocks": self.free_block_count(),
            "total_blocks": self.num_blocks,
            "used_tokens": used_tokens,
            "allocated_slots": allocated_slots,
            "wasted_tail_slots": wasted_slots,
            "internal_fragmentation_ratio": frag_ratio,
        }

    def check_invariants(self) -> None:
        """校验无共享模式下的核心物理块守恒与互斥不变量。"""
        active_list: list[int] = []
        for bt in self._block_tables.values():
            active_list.extend(bt)
        free_list = list(self._free_blocks)

        if len(set(active_list)) != len(active_list):
            raise AssertionError(f"Duplicate physical block across active requests: {active_list}")
        if len(set(free_list)) != len(free_list):
            raise AssertionError(f"Duplicate physical block in free_blocks queue: {free_list}")
        overlap = set(active_list) & set(free_list)
        if overlap:
            raise AssertionError(f"Physical blocks both active and free: {overlap}")
        all_blocks = set(active_list) | set(free_list)
        if all_blocks != set(range(self.num_blocks)):
            raise AssertionError(
                f"Block conservation violated: active({len(active_list)}) + free({len(free_list)}) != {self.num_blocks}"
            )

    def gather_kv(self, request_id: str) -> tuple[torch.Tensor, torch.Tensor]:
        """通过 `slot_of` 将请求的分页物理块回读拼装为连续张量 `[L, T, H_kv, D]`（用于逐位对账）。"""
        if request_id not in self._block_tables:
            raise KeyError(f"Unknown active request_id: {request_id!r}")
        length = self._seq_lens[request_id]
        k_out = torch.empty(
            (self.num_layers, length, self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        v_out = torch.empty_like(k_out)
        for pos in range(length):
            slot = self.slot_of(request_id, pos)
            blk = slot // self.block_size
            off = slot % self.block_size
            k_out[:, pos, :, :] = self._k_pool[:, blk, off, :, :]
            v_out[:, pos, :, :] = self._v_pool[:, blk, off, :, :]
        return k_out, v_out

    # ------------------------------------------------------------------
    # 核心 TODO：5 个分页 KV 块池与映射操作
    # ------------------------------------------------------------------

    def allocate(self, request_id: str, num_new_tokens: int) -> list[int]:
        """为 `request_id` 原子预留容纳新增 `num_new_tokens` 个 token 所需的全部物理块。

        契约与输入/输出：
        - `request_id`: 非空请求 ID（新请求会自动初始化空块表，已存在请求在现有块表基础上扩容；
          若该请求此前处于 `self._preempted` 中，成功重新分配时应清除其旧抢占记录）。
        - `num_new_tokens`: 本次计划新增写入的 token 数（须 `>= 1`，否则抛 `ValueError`）。
        - 返回本次**新从空闲队列弹出的物理块 ID 列表**（若尾块剩余槽位已足够容纳，则返回空列表 `[]`）。

        必须满足的不变量与原子性红线：
        1. 块数计算：当前已写入长度 `cur_len = self._seq_lens.get(request_id, 0)`，
           目标总块数为 `ceil((cur_len + num_new_tokens) / self.block_size)`，
           新增需求块数为 `max(0, target_blocks - len(current_block_table))`。
        2. **原子性检查（最关键坑点）**：在弹出任何块之前，先检查 `len(self._free_blocks) >= blocks_needed`；
           若空闲块不足，必须立即抛出 `OutOfKVBlocksError`，且绝不可对 `self._free_blocks`、
           `self._block_tables`、`self._seq_lens` 或 `self._token_histories` 留下任何部分修改！
        3. 弹出顺序：按 FIFO 从 `self._free_blocks` 左端（`popleft()`）依次取出物理块追加到该请求块表末尾。
        4. `allocate` 仅预留物理块容量，不推进 `self._seq_lens`（实际长度推进由 `append` 完成）。
        5. 验收标准：见 `实习规划.md` 题 07 与 `tests/test_paged_kv.py`。
        """
        raise NotImplementedError(
            "TODO(Q07-PAGED-1): Atomically allocate needed physical blocks from free_blocks or raise OutOfKVBlocksError"
        )

    def append(
        self,
        request_id: str,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        token_ids: Sequence[int] | None = None,
    ) -> list[int]:
        """向 `request_id` 追加写入 `T_new` 个 token 的 K / V 张量，并返回本次写入的物理槽位列表 `slot_mapping`。

        契约与输入/输出：
        - `request_id`: 非空请求 ID。
        - `keys`, `values`: shape 必须为 `[num_layers, T_new, num_kv_heads, head_dim]`，
          要求 `T_new >= 1`、二者同 shape，且 `dtype == self.dtype`、`device == self.device`（不合法抛 `ValueError`）。
        - `token_ids`: 可选，长度为 `T_new` 的整型 token ID 序列（若提供但长度不等于 `T_new` 抛 `ValueError`）；
          提供时同步追加到 `self._token_histories[request_id]` 供后续抢占重算使用。
        - 返回 `slot_mapping: list[int]`（长度为 `T_new`），第 `t` 项为写入该 token 的物理槽位编号。

        必须满足的不变量与边界坑点：
        1. 写入前须先通过 `self.allocate(request_id, T_new)` 完成原子块预留；
           若块不足抛出 `OutOfKVBlocksError`，绝不可污染物理池、块表、`seq_len` 或 `token_history`。
        2. 严格通过 `self.slot_of(request_id, old_len + t)` 计算物理槽位并将第 `t` 个 token 写入
           `self._k_pool` 与 `self._v_pool` 对应 `(block_id, offset)`。
        3. 全部写入完成后，将 `self._seq_lens[request_id]` 更新为 `old_len + T_new`。
        4. 支持跨越单个或多个块边界（如 `block_size - 1`、`block_size`、`block_size + 1`）。
        5. 验收标准：见 `实习规划.md` 题 07 与 `tests/test_paged_kv.py`。
        """
        raise NotImplementedError(
            "TODO(Q07-PAGED-2): Validate KV tensors, allocate blocks atomically, write into physical slots, and return slot_mapping"
        )

    def slot_of(self, request_id: str, logical_pos: int) -> int:
        """将请求内的逻辑 token 位置 `logical_pos` 映射到全局一维物理槽位编号。

        契约与输入/输出：
        - `request_id`: 活跃请求 ID（不存在时抛出 `KeyError`）。
        - `logical_pos`: 逻辑 token 下标（须满足 `0 <= logical_pos < len(block_table) * self.block_size`，
          越界或负数抛出 `IndexError`）。
        - 返回整型全局物理槽位编号 `physical_block_id * self.block_size + (logical_pos % self.block_size)`。

        黄金锚点（规划题 07）：
        - 当 `block_table == [2, 0]` 且 `block_size == 4` 时：
          - `logical_pos = 0..3` -> 物理槽 `8, 9, 10, 11`；
          - `logical_pos = 4` -> 严格映射到物理槽 `0`。
        """
        raise NotImplementedError(
            "TODO(Q07-PAGED-3): Map (request_id, logical_pos) via block_table to physical slot index"
        )

    def preempt(self, request_id: str) -> PreemptedRequest:
        """抢占指定活跃请求：回收其全部物理块并保存完整 token 历史以待后续重算。

        契约与输入/输出：
        - `request_id`: 必须是当前活跃请求（不存在时抛出 `KeyError`）。
        - 返回 `PreemptedRequest`，包含 `request_id`、抢占前完整 `saved_token_ids`、
          `num_tokens_before_preempt` 与本次释放的 `freed_blocks`。

        必须满足的不变量与边界坑点：
        1. 将该请求占用的全部物理块归还至 `self._free_blocks`（不重复入队）；
        2. 彻底清除该请求在 `self._block_tables`、`self._seq_lens`、`self._token_histories` 中的活跃记录；
        3. 将构造好的 `PreemptedRequest` 记录至 `self._preempted[request_id]`，
           便于调用方在物理块充足后从完整历史重新 `append` 重算；
        4. 操作完成后须保持 `active_blocks + free_blocks == total_blocks`。
        5. 验收标准：见 `实习规划.md` 题 07 与 `tests/test_paged_kv.py`。
        """
        raise NotImplementedError(
            "TODO(Q07-PAGED-4): Preempt active request, release all its physical blocks, and snapshot token history for recompute"
        )

    def free(self, request_id: str) -> list[int]:
        """释放指定请求占用的全部物理块并清理其状态（取消或完成时调用）。

        契约与输入/输出：
        - `request_id`: 目标请求 ID。
        - 返回本次实际归还至空闲队列的物理块 ID 列表；若请求已释放或不存在，返回 `[]`。

        必须满足的不变量与边界坑点：
        1. **防重复入队（Double-Free 安全）**：对同一 `request_id` 连续调用多次 `free()`，
           第 2 次及以后必须安全返回 `[]`，绝不可把同一物理块再次压入 `self._free_blocks`！
        2. 若该请求同时存在于 `self._preempted` 中（例如被抢占后又被取消），也应一并清理其待重算记录；
        3. 清空全部活跃请求后，空闲块数必须 100% 恢复至 `self.num_blocks`。
        4. 验收标准：见 `实习规划.md` 题 07 与 `tests/test_paged_kv.py`。
        """
        raise NotImplementedError(
            "TODO(Q07-PAGED-5): Free request blocks idempotently without double-enqueuing into free_blocks"
        )
