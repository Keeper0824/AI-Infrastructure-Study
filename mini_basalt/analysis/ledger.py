#!/usr/bin/env python3
"""题 03：推理资源账本（静态容量 / 单步读取 / 单步新增写入）与 GQA / MQA / MLA 对比。

标准用法（完成 TODO 后在 mini_basalt/ 下运行）：
    python analysis/ledger.py --config configs/granite.yaml --out results/raw/03

参考规划与教材：
- 规划文档：实习规划.md 题 03 & 题 17 容量标尺
- 教材参考：experiments/ch02/02-02/run.py, ch02/02-03/run.py, ch03/03-01/run.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.common import load_yaml, write_csv, write_json, write_manifest  # noqa: E402
from labs.tiny_decoder import TinyDecoderConfig  # noqa: E402

KIB = 1024
MIB = 1024**2
GIB = 1024**3


# ---------------------------------------------------------------------------
# 模型与账本数据结构（AI 完整实现）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """统一描述稠密模型（TinyDecoder）或 MoE 模型（Granite 3.0 1B-A400M Base）。"""

    name: str
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    ffn_hidden_size: int
    vocab_size: int
    dtype_bytes: int = 2
    tie_word_embeddings: bool = True
    has_bias: bool = False
    is_moe: bool = False
    num_experts: int = 1
    top_k: int = 1
    norms_per_layer: int = 2
    has_final_norm: bool = True


@dataclass(frozen=True)
class MLASpec:
    """Multi-head Latent Attention（MLA）参数规格（对齐教材 ch02/02-03 Kimi K3 / DeepSeek MLA）。"""

    name: str
    num_layers: int
    num_heads: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    v_head_dim: int
    dtype_bytes: int = 2


@dataclass(frozen=True)
class WeightBytesSummary:
    embedding_bytes: int
    norm_bytes: int
    qkv_o_bytes: int
    router_bytes: int
    ffn_or_all_experts_bytes: int
    single_expert_bytes: int
    lm_head_bytes: int
    total_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVBytesSummary:
    bytes_per_token: int
    effective_kv_bytes: int
    block_rounded_kv_bytes: int
    effective_tokens_per_req: int
    rounded_tokens_per_req: int
    batch_size: int
    block_size: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DecodeTrafficSummary:
    """单步 Decode 三本账：静态容量 / 读取流量 / 新增写入。"""

    # 1. 静态容量账
    resident_weight_bytes: int
    resident_kv_bytes: int
    # 2. 单步读取账
    non_expert_weight_read_bytes: int
    unique_expert_weight_read_bytes: int
    kv_history_read_bytes: int
    total_read_bytes: int
    # 3. 单步新增写入账
    kv_new_write_bytes: int
    # 辅助记账字段
    unique_experts_per_layer: int
    batch_size: int
    history_len: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PoolSlotsSummary:
    budget_mib: float
    single_expert_bytes: int
    resident_slots: int
    temp_slots: int
    total_allocated_slots: int
    remainder_bytes: int
    remainder_mib: float
    resident_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MLAComparisonRow:
    path: str  # "compact" or "expanded"
    bytes_per_token: int
    resident_kv_bytes: int
    decode_history_read_bytes: int
    decode_new_write_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def granite_3_0_1b_a400m_spec(
    *,
    dtype_bytes: int = 2,
    num_kv_heads: int | None = None,
) -> ModelSpec:
    """返回冻结的 Granite 3.0 1B-A400M Base 规格（支持覆盖 H_kv 以做 MHA/GQA/MQA 对照）。"""
    return ModelSpec(
        name="ibm-granite/granite-3.0-1b-a400m-base",
        num_layers=24,
        hidden_size=1024,
        num_q_heads=16,
        num_kv_heads=8 if num_kv_heads is None else int(num_kv_heads),
        head_dim=64,
        ffn_hidden_size=512,
        vocab_size=49152,
        dtype_bytes=int(dtype_bytes),
        tie_word_embeddings=True,
        has_bias=False,
        is_moe=True,
        num_experts=32,
        top_k=8,
    )


def tiny_decoder_spec(cfg: TinyDecoderConfig, *, dtype_bytes: int = 4) -> ModelSpec:
    """由题 01/02 的 TinyDecoderConfig 构造对应 ModelSpec（用于与真实参数张量 0 偏差对账）。"""
    return ModelSpec(
        name="tiny_decoder",
        num_layers=cfg.num_layers,
        hidden_size=cfg.hidden_size,
        num_q_heads=cfg.num_q_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        ffn_hidden_size=cfg.ffn_hidden_size,
        vocab_size=cfg.vocab_size,
        dtype_bytes=int(dtype_bytes),
        tie_word_embeddings=False,
        has_bias=False,
        is_moe=False,
        num_experts=1,
        top_k=1,
    )


def textbook_mla_spec() -> MLASpec:
    """教材 ch02/02-03 MLA 参数样例（参考 DeepSeek/Kimi 典型 MLA 维度：latent=512, rope=64, nope=128, v=128）。"""
    return MLASpec(
        name="textbook_mla_64l",
        num_layers=64,
        num_heads=96,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        dtype_bytes=2,
    )


def actual_module_weight_bytes(module: nn.Module) -> int:
    """核算 PyTorch 模块实际参数字节数（共享 storage 的绑定权重只计一次）。"""
    seen_ptrs: set[int] = set()
    total = 0
    for param in module.parameters():
        ptr = int(param.untyped_storage().data_ptr())
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total += int(param.numel() * param.element_size())
    return total


# ---------------------------------------------------------------------------
# 核心 TODO：推理资源账本 6 个核心计算函数
# ---------------------------------------------------------------------------


def layer_flops(
    spec: ModelSpec,
    *,
    seq_len: int,
    batch_size: int = 1,
    past_len: int = 0,
    lm_head_last_token_only: bool = True,
) -> dict[str, int]:
    """按功能组核算整模型前向矩阵乘 FLOPs（严格遵守 1 MAC = 2 FLOPs 约定）。

    契约与输入/输出：
    - `spec`: `ModelSpec`。
    - `seq_len`: 本步新处理的 token 数 `T_cur >= 1`（Prefill 为 `P`，Decode 为 `1`）。
    - `batch_size`: 批大小 `B >= 1`。
    - `past_len`: 已有历史 KV 长度 `S >= 0`（Prefill 为 `0`，Decode 为上下文历史长度）。
    - `lm_head_last_token_only`: 若为 `True`，LM Head 仅对每个样本的末位 1 个 token 计算；
      否则对全部 `B * seq_len` 个 token 计算。
    - 返回字典，必含整型键：
      `"qkv_o_proj"`, `"attention"`, `"ffn_or_moe"`, `"lm_head"`, `"total_flops"`。

    数学约定与关键坑点：
    1. 每项矩阵乘 `M x K` 乘 `K x N` 记作 `2 * M * K * N` FLOPs。
    2. `qkv_o_proj`: 覆盖全部 `num_layers` 层的 Q/K/V/O 四个线性投影（注意 GQA 下 K/V 投影宽度为 `H_kv * D`）。
    3. `attention`: 覆盖全部 `num_layers` 层的 `QK^T` 与 `PV` 两次矩阵乘；
       - 当 `past_len == 0` 且 `seq_len > 1`（因果 Prefill）时，需明确计入因果有效对数或按统一有效矩阵乘口径
         （要求在 `seq_len=1` Decode 时严格读取全部 `past_len + 1` 个键位置）。
    4. `ffn_or_moe`: SwiGLU 含 gate / up / down 三个线性投影；对 MoE 模型，**每个 token 仅激活 `top_k` 个专家**
       （此外如包含 router 门控投影也应合理计入或并入 MoE 计算），绝不可乘以全量 `num_experts`！
    5. `total_flops` 必须严格等于前四项分项之和。
    6. 验收标准：见 `实习规划.md` 题 03 与 `tests/test_ledger.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q03-LEDGER-1): Compute per-component matrix FLOPs (qkv_o_proj, attention, ffn_or_moe, lm_head, total_flops)"
    # )
    q_o_proj_flops = 2 * 2 * spec.num_layers * seq_len * batch_size * spec.hidden_size * spec.head_dim * spec.num_q_heads
    kv_proj_flops = 2 * 2 * spec.num_layers * seq_len * batch_size * spec.hidden_size * spec.head_dim * spec.num_kv_heads
    qkv_o_proj_flops = q_o_proj_flops + kv_proj_flops
    attention_flops = 2 * spec.num_layers * seq_len * batch_size * \
        (spec.num_q_heads * spec.head_dim) * (past_len + seq_len) + \
            2 * spec.num_layers * seq_len * batch_size * \
                (spec.num_q_heads * spec.head_dim) * (past_len + seq_len)

    if spec.is_moe:
        ffn_or_moe_flops = 2 * spec.num_layers * seq_len * batch_size * spec.hidden_size * spec.ffn_hidden_size * 3 * spec.top_k + \
            2 * spec.num_layers * seq_len * batch_size * spec.hidden_size * spec.num_experts
    else:
        ffn_or_moe_flops = 2 * spec.num_layers * seq_len * batch_size * spec.hidden_size * spec.ffn_hidden_size * 3

    if lm_head_last_token_only:
        lm_head_flops = 2 * batch_size * spec.hidden_size * spec.vocab_size # 1*H*V
    else:
        lm_head_flops = 2 * seq_len * batch_size * spec.hidden_size * spec.vocab_size # T*H*V

    total_flops = qkv_o_proj_flops + attention_flops + ffn_or_moe_flops + lm_head_flops

    return {
        "qkv_o_proj": qkv_o_proj_flops,
        "attention": attention_flops,
        "ffn_or_moe": ffn_or_moe_flops,
        "lm_head": lm_head_flops,
        "total_flops": total_flops
    }

def weight_bytes(spec: ModelSpec) -> WeightBytesSummary:
    """核算模型静态权重字节分解（要求与微型模型实际参数字节 0 偏差）。

    契约与输入/输出：
    - `spec`: `ModelSpec`。
    - 返回 `WeightBytesSummary`，所有字段单位均为字节 (`B`)。

    必须满足的不变量与边界坑点：
    1. `embedding_bytes`: 词表嵌入权重字节。
    2. `norm_bytes`: 每层 `norms_per_layer` 个 RMSNorm 权重 +（若 `has_final_norm`）最终 RMSNorm 权重。
    3. `qkv_o_bytes`: 全部层的 Q/K/V/O 投影权重总字节（注意 GQA 中 K/V 投影为 `hidden_size x (H_kv * D)`）。
    4. `router_bytes`: 若 `is_moe=True`，计入全部层 Router 门控矩阵 (`hidden_size x num_experts`)；否则为 `0`。
    5. `single_expert_bytes`: 单个 SwiGLU 专家/FFN 块（gate + up + down）字节数；
       对 Granite BF16 须精确等于 `3 MiB` (`3,145,728 B`)。
    6. `ffn_or_all_experts_bytes`: 全部层的全量专家（`num_layers * num_experts * single_expert_bytes`）
       或稠密 FFN 权重总字节。
    7. `lm_head_bytes`: 若 `tie_word_embeddings=True`，逻辑上与 Embedding 共享存储，**不可在 `total_bytes` 中重复计入**！
    8. 对 `TinyDecoder`（`tie_word_embeddings=False`），`weight_bytes(tiny_decoder_spec(cfg)).total_bytes`
       必须与 `actual_module_weight_bytes(TinyDecoder(cfg))` 精确 0 字节偏差。
    9. 验收标准：见 `实习规划.md` 题 03 与 `tests/test_ledger.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q03-LEDGER-2): Compute exact static weight byte breakdown matching PyTorch parameter storage"
    # )
    embedding = spec.vocab_size * spec.hidden_size
    Norm = spec.num_layers * spec.norms_per_layer * spec.hidden_size
    if spec.has_final_norm:
        Norm += spec.hidden_size
    qkv_o = 4 * spec.num_layers * spec.hidden_size * spec.head_dim * spec.num_q_heads
    if spec.num_kv_heads != spec.num_q_heads:
        qkv_o -= 2 * spec.num_layers * spec.hidden_size * spec.head_dim * (spec.num_q_heads - spec.num_kv_heads)
    router = spec.num_layers * spec.hidden_size * spec.num_experts if spec.is_moe else 0
    single_expert = 3 * spec.hidden_size * spec.ffn_hidden_size
    ffn_or_all_experts = spec.num_layers * spec.num_experts * single_expert if spec.is_moe else spec.num_layers * single_expert
    lm_head = spec.hidden_size * spec.vocab_size if not spec.tie_word_embeddings else 0
    total = embedding + Norm + qkv_o + router + ffn_or_all_experts + lm_head
    return WeightBytesSummary(
        embedding_bytes=embedding * spec.dtype_bytes,
        norm_bytes=Norm * spec.dtype_bytes,
        qkv_o_bytes=qkv_o * spec.dtype_bytes,
        router_bytes=router * spec.dtype_bytes, 
        single_expert_bytes=single_expert * spec.dtype_bytes,
        ffn_or_all_experts_bytes=ffn_or_all_experts * spec.dtype_bytes,
        lm_head_bytes=lm_head * spec.dtype_bytes,
        total_bytes=total * spec.dtype_bytes,
    )

def kv_bytes(
    spec: ModelSpec,
    *,
    seq_len: int,
    batch_size: int = 1,
    block_size: int | None = None,
) -> KVBytesSummary:
    """核算 KV Cache 有效容量与分页块取整容量（不含框架预分配与临时工作区）。

    契约与输入/输出：
    - `spec`: `ModelSpec`。
    - `seq_len`: 单条请求的 token 长度 (`>= 0`)。
    - `batch_size`: 并发请求数 (`>= 1`)。
    - `block_size`: 可选分页块大小 `B` (`>= 1`)；提供时计算块取整 token 数 `ceil(seq_len / B) * B`。
    - 返回 `KVBytesSummary`（单位全部为字节 `B`）。

    手算锚点与约束（规划题 03）：
    1. Granite BF16 (`L=24, H_kv=8, D=64, dtype_bytes=2`)：
       - `bytes_per_token == 49,152 B` (`48 KiB/token`)；
       - `seq_len=2048, batch_size=1` 时 `effective_kv_bytes == 100,663,296 B` (`96 MiB`)。
    2. 切换 `H_kv` 从 `16 (MHA) -> 8 (GQA) -> 1 (MQA)` 时，KV 字节应严格按 `16 : 8 : 1` 缩放。
    3. 当 `block_size` 非空且 `seq_len` 不能被 `block_size` 整除时，
       `block_rounded_kv_bytes > effective_kv_bytes`（反映尾块内部碎片）。
    4. 验收标准：见 `tests/test_ledger.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q03-LEDGER-3): Compute per-token, effective, and block-rounded KV cache bytes"
    # )

    bytes_per_token = 2 * spec.num_kv_heads * spec.head_dim  * spec.dtype_bytes * spec.num_layers
    effective_kv_bytes = bytes_per_token * seq_len * batch_size
    if block_size is not None and block_size > 0:
        rounded_tokens_per_req = ((seq_len + block_size - 1) // block_size) * block_size
    else:
        rounded_tokens_per_req = seq_len
    block_rounded_kv_bytes = bytes_per_token * rounded_tokens_per_req * batch_size

    return KVBytesSummary(
        bytes_per_token=bytes_per_token,
        effective_kv_bytes=effective_kv_bytes,
        block_rounded_kv_bytes=block_rounded_kv_bytes,
        effective_tokens_per_req=seq_len,
        rounded_tokens_per_req=rounded_tokens_per_req,
        batch_size=batch_size,
        block_size=block_size
    )   


def decode_traffic(
    spec: ModelSpec,
    *,
    history_len: int,
    batch_size: int = 1,
    active_unique_experts_per_layer: int | None = None,
) -> DecodeTrafficSummary:
    """拆分单步 Decode 的静态容量、历史读取（含 MoE 去重权重读取）与新增 KV 写入三本账。

    契约与输入/输出：
    - `spec`: `ModelSpec`。
    - `history_len`: 本步开始前每条请求已存在的历史上下文长度 (`>= 0`)。
    - `batch_size`: 本步并行 Decode 的请求数 (`>= 1`)。
    - `active_unique_experts_per_layer`: 可选，指定本步每层去重后实际命中的唯一专家数
      （默认：MoE 取最坏上界 `min(spec.num_experts, batch_size * spec.top_k)`，稠密模型取 `1`）。
    - 返回 `DecodeTrafficSummary`。

    核心不变量（规划题 03 & 题 18）：
    1. 严格区分三本账：不可把常驻容量、单步读取、新增写入混成一项“显存需求”。
    2. MoE 权重去重读取：同批多个 token 选中同一专家时，该专家权重每步只计读取 1 次
       （即每层读取 `unique_experts_per_layer * single_expert_bytes`），而非按 `batch_size * top_k` 重复计费；
       而静态常驻容量 `resident_weight_bytes` 仍为全模型静态权重字节。
    3. `kv_history_read_bytes` 为本步全部 `batch_size` 条请求读取历史上下文（及当前新写入项，按一致口径
       计 `history_len + 1` 或 `history_len` —— 本项目统一约定：单步读取历史 `history_len` 的既有 KV，
       并新增写入 `batch_size * 1` token 的新 KV；`resident_kv_bytes` 为本步结束后 `history_len + 1` 的总 KV）。
    4. `total_read_bytes == non_expert_weight_read_bytes + unique_expert_weight_read_bytes + kv_history_read_bytes`。
    5. 验收标准：见 `tests/test_ledger.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q03-LEDGER-4): Compute single-step decode capacity, deduplicated read traffic, and new KV writes"
    # )
    resident_weight_bytes = weight_bytes(spec).total_bytes
    resident_kv_bytes = kv_bytes(spec, seq_len=history_len + 1, batch_size=batch_size).effective_kv_bytes
    if active_unique_experts_per_layer is not None:
        unique_experts_per_layer = active_unique_experts_per_layer
    else:
        unique_experts_per_layer = min(spec.num_experts, batch_size * spec.top_k) if spec.is_moe else 1
    unique_expert_weight_read_bytes = unique_experts_per_layer * spec.num_layers * weight_bytes(spec).single_expert_bytes

    non_expert_weight_read_bytes = resident_weight_bytes - weight_bytes(spec).ffn_or_all_experts_bytes
    kv_history_read_bytes = kv_bytes(spec, seq_len=history_len, batch_size=batch_size).effective_kv_bytes
    total_read_bytes = non_expert_weight_read_bytes + unique_expert_weight_read_bytes + kv_history_read_bytes
    kv_new_write_bytes = kv_bytes(spec, seq_len=1,batch_size=batch_size).effective_kv_bytes

    return DecodeTrafficSummary(
        resident_weight_bytes=resident_weight_bytes,
        resident_kv_bytes=resident_kv_bytes,
        non_expert_weight_read_bytes=non_expert_weight_read_bytes,
        unique_expert_weight_read_bytes=unique_expert_weight_read_bytes,
        kv_history_read_bytes=kv_history_read_bytes,
        total_read_bytes=total_read_bytes,
        kv_new_write_bytes=kv_new_write_bytes,
        unique_experts_per_layer=unique_experts_per_layer,
        batch_size=batch_size,
        history_len=history_len
    )

def pool_slots(
    budget_mib: float,
    single_expert_bytes: int,
    *,
    total_experts: int,
    temp_slots: int = 2,
) -> PoolSlotsSummary:
    """计算给定显存预算（MiB）下的常驻专家槽数、对齐余数与总分配槽位（含临时槽）。

    契约与输入/输出：
    - `budget_mib`: 常驻专家池预算（MiB，`>= 0`）。
    - `single_expert_bytes`: 单个专家权重字节数 (`> 0`，Granite BF16 为 `3 MiB = 3,145,728 B`)。
    - `total_experts`: 目标范围专家总数（Granite 全模型 `768`，单层 `32`）。
    - `temp_slots`: 固定临时旁路槽数（规划统一为 `2`）。
    - 返回 `PoolSlotsSummary`。

    黄金锚点校验（规划题 17 标尺表）：
    - `single_expert_bytes = 3 MiB, total_experts = 768`：
      - `budget_mib = 256` -> `resident_slots = 85`, `remainder_mib = 1.0`
      - `budget_mib = 512` -> `resident_slots = 170`, `remainder_mib = 2.0`
      - `budget_mib = 1024` -> `resident_slots = 341`, `remainder_mib = 1.0`
      - `budget_mib = 1536` -> `resident_slots = 512`, `remainder_mib = 0.0`
      - `budget_mib = 2304` -> `resident_slots = 768`, `remainder_mib = 0.0`
    - 当预算超过全驻留所需字节时，`resident_slots` 应封顶于 `total_experts`。
    """
    # raise NotImplementedError(
    #     "TODO(Q03-LEDGER-5): Compute resident expert slot count, alignment remainder, and resident ratio"
    # )
    if total_experts <= 0:
        raise ValueError("total_experts must be greater than 0")
    resident_slots= min(total_experts, int(budget_mib * MIB)//single_expert_bytes)
    total_allocate_slots = resident_slots + temp_slots
    remainder_bytes = int(budget_mib * MIB) - resident_slots * single_expert_bytes
    remainder_mib = remainder_bytes / MIB
    resident_ratio = resident_slots / total_experts

    return PoolSlotsSummary(
        budget_mib=budget_mib,
        single_expert_bytes=single_expert_bytes,
        resident_slots=resident_slots,
        temp_slots=temp_slots,
        total_allocated_slots=total_allocate_slots,
        remainder_bytes=remainder_bytes,
        remainder_mib=remainder_mib,
        resident_ratio=resident_ratio
    )

def mla_kv_comparison(
    mla: MLASpec,
    *,
    history_len: int,
    batch_size: int = 1,
) -> tuple[MLAComparisonRow, MLAComparisonRow]:
    """对比 MLA 相同 token 数下的“紧凑保存路径”与“显式展开路径”两行账本。

    契约与输入/输出：
    - `mla`: `MLASpec`（含 `num_layers`, `num_heads`, `kv_lora_rank`, `qk_rope_head_dim`,
      `qk_nope_head_dim`, `v_head_dim`, `dtype_bytes`）。
    - `history_len`, `batch_size`: 历史 token 数与并发请求数。
    - 返回 `(compact_row, expanded_row)`：
      - `compact_row` (`path="compact"`): 每层每 token 仅保存压缩潜向量 + 解耦 RoPE Key
        （`kv_lora_rank + qk_rope_head_dim` 维），吸收路径直接读取紧凑状态；
      - `expanded_row` (`path="expanded"`): 显式展开保存/读取每个头的完整 Key
        （`qk_nope_head_dim + qk_rope_head_dim`）与完整 Value（`v_head_dim`）。

    核心洞察检验：
    - `compact_row.bytes_per_token` 远小于 `expanded_row.bytes_per_token`，
      直观展示“为何 MLA 紧凑保存若未做权重吸收、走展开路径执行，无法等比例降低读取流量”。
    - 验收标准：见 `实习规划.md` 题 03 与 `tests/test_ledger.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q03-LEDGER-6): Return (compact_row, expanded_row) comparing MLA compact storage vs expanded read traffic"
    # )
    bytes_per_token_compact = (mla.kv_lora_rank + mla.qk_rope_head_dim) * mla.num_layers * mla.dtype_bytes
    resident_kv_bytes_compact = bytes_per_token_compact * history_len * batch_size
    decode_history_read_bytes_compact = bytes_per_token_compact * history_len * batch_size
    decode_new_write_bytes_compact = bytes_per_token_compact * 1 * batch_size

    bytes_per_token_expanded = (mla.qk_nope_head_dim + mla.qk_rope_head_dim + mla.v_head_dim) * mla.num_heads * mla.num_layers * mla.dtype_bytes
    resident_kv_bytes_expanded = bytes_per_token_expanded * history_len * batch_size
    decode_history_read_bytes_expanded = bytes_per_token_expanded * history_len * batch_size
    decode_new_write_bytes_expanded = bytes_per_token_expanded * 1 * batch_size

    return(MLAComparisonRow(
        path="compact",
        bytes_per_token=bytes_per_token_compact,
        resident_kv_bytes=resident_kv_bytes_compact,
        decode_history_read_bytes=decode_history_read_bytes_compact,
        decode_new_write_bytes=decode_new_write_bytes_compact
    ), MLAComparisonRow(
        path="expanded",
        bytes_per_token=bytes_per_token_expanded,
        resident_kv_bytes=resident_kv_bytes_expanded,
        decode_history_read_bytes=decode_history_read_bytes_expanded,
        decode_new_write_bytes=decode_new_write_bytes_expanded
    ))

# ---------------------------------------------------------------------------
# CLI 账本导出外壳（AI 完整实现，产出 results/raw/03/ledger.csv）
# ---------------------------------------------------------------------------


def generate_ledger_report(out_dir: Path) -> Path:
    """运行 Granite MHA/GQA/MQA + 预算 + MLA 完整账本扫描并落盘至 ledger.csv。"""
    rows: list[dict[str, Any]] = []
    for variant, h_kv in (("MHA", 16), ("GQA", 8), ("MQA", 1)):
        spec = granite_3_0_1b_a400m_spec(dtype_bytes=2, num_kv_heads=h_kv)
        w = weight_bytes(spec)
        for seq_len in (128, 512, 2048):
            for batch in (1, 4):
                kv = kv_bytes(spec, seq_len=seq_len, batch_size=batch, block_size=16)
                dec = decode_traffic(spec, history_len=seq_len, batch_size=batch)
                prefill_f = layer_flops(spec, seq_len=seq_len, batch_size=batch, past_len=0)
                decode_f = layer_flops(spec, seq_len=1, batch_size=batch, past_len=seq_len)
                rows.append(
                    {
                        "model": spec.name,
                        "variant": variant,
                        "num_kv_heads": h_kv,
                        "seq_len": seq_len,
                        "batch_size": batch,
                        "weight_total_mib": round(w.total_bytes / MIB, 4),
                        "single_expert_mib": round(w.single_expert_bytes / MIB, 4),
                        "kv_bytes_per_token": kv.bytes_per_token,
                        "kv_effective_mib": round(kv.effective_kv_bytes / MIB, 4),
                        "kv_block16_mib": round(kv.block_rounded_kv_bytes / MIB, 4),
                        "decode_read_mib": round(dec.total_read_bytes / MIB, 4),
                        "decode_unique_expert_read_mib": round(dec.unique_expert_weight_read_bytes / MIB, 4),
                        "decode_kv_write_bytes": dec.kv_new_write_bytes,
                        "prefill_gflops": round(prefill_f["total_flops"] / 1e9, 4),
                        "decode_gflops": round(decode_f["total_flops"] / 1e9, 4),
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv(out_dir / "ledger.csv", rows)

    mla_compact, mla_expanded = mla_kv_comparison(textbook_mla_spec(), history_len=2048, batch_size=1)
    budgets = [
        pool_slots(b, 3 * MIB, total_experts=768, temp_slots=2).to_dict()
        for b in (256, 512, 1024, 1536, 2304)
    ]
    write_json(
        out_dir / "ledger_extra.json",
        {
            "mla_comparison": [mla_compact.to_dict(), mla_expanded.to_dict()],
            "granite_pool_slots": budgets,
        },
    )
    write_manifest(
        out_dir,
        run_id="q03_ledger",
        experiment="q03_resource_ledger",
        command=[sys.executable, *sys.argv],
        artifacts={"csv": str(csv_path), "extra_json": str(out_dir / "ledger_extra.json")},
    )
    return csv_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Q03 inference resource ledger generator.")
    parser.add_argument("--config", type=Path, default=Path("configs/granite.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/raw/03"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _ = load_yaml(args.config)
    csv_path = generate_ledger_report(args.out)
    print(f"[ledger] Saved -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
