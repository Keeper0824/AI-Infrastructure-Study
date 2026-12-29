"""题 02：增量 KV Cache、非方阵因果掩码与 GQA 头映射。

参考上游源码与规划：
- 规划文档：实习规划.md 题 02
- 上游参考：transformers/models/granitemoe/modeling_granitemoe.py
  (GraniteMoeAttention.forward, repeat_kv, GraniteMoeModel.forward)
"""

from __future__ import annotations

import torch


class KVCache:
    """连续张量增量 KV Cache（张量排布严格为 `[B, H_kv, T, D]`）。

    说明：
    - 本模块仅负责连续张量语义下的增量 KV + GQA 验证；
      分页块表与物理槽位映射留待阶段 2 题 07 (`labs/paged_kv.py`)。
    """

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int) -> None:
        if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError(
                f"Invalid KVCache dimensions: L={num_layers}, H_kv={num_kv_heads}, D={head_dim}"
            )
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self._keys: list[torch.Tensor | None] = [None] * self.num_layers
        self._values: list[torch.Tensor | None] = [None] * self.num_layers

    def _validate_layer_idx(self, layer_idx: int) -> None:
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx={layer_idx} out of range [0, {self.num_layers})")

    def seq_len(self, layer_idx: int = 0) -> int:
        """返回指定层当前已缓存的 token 长度 T（未写入时为 0）。"""
        self._validate_layer_idx(layer_idx)
        k = self._keys[layer_idx]
        return 0 if k is None else int(k.shape[2])

    def nbytes(self) -> int:
        """统计全部层持久 KV 张量占用的精确字节总数（不重复计算共享 storage）。"""
        seen_ptrs: set[int] = set()
        total = 0
        for tensor in (*self._keys, *self._values):
            if tensor is None:
                continue
            storage = tensor.untyped_storage()
            ptr = int(storage.data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total += int(tensor.numel() * tensor.element_size())
        return total

    def append(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """向指定层追加当前步的 K / V 张量，并返回追加后的完整 `(k_all, v_all)`。

        契约与输入/输出：
        - `layer_idx`: 层号，满足 `0 <= layer_idx < self.num_layers`。
        - `k`, `v`: 当前步新产生的 Key / Value，shape 必须为 `[B, H_kv, T_new, D]`，
          其中 `H_kv == self.num_kv_heads`、`D == self.head_dim`，且二者同 shape / dtype / device。
        - 返回 `(k_all, v_all)`，shape 为 `[B, H_kv, T_past + T_new, D]`。

        必须满足的不变量与边界坑点：
        1. 持久缓存仅保存 `H_kv` 个头，绝不可在存入前按 `H_q` 展开复制（保证 GQA 字节减半）。
        2. 追加到非空层时，须校验 `B`、`H_kv`、`D`、`dtype`、`device` 与历史缓存一致。
        3. 支持任意 `T_new >= 1`（既支持 Prefill 整段写入，也支持 Decode 单步 `T_new=1` 和 Chunked `7+5+7`）。
        4. 验收标准：见 `实习规划.md` 题 02 与 `tests/test_kv.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q02-KV-1): Append [B, H_kv, T_new, D] K/V tensors into layer cache and return full (k_all, v_all)"
        # )
        self._validate_layer_idx(layer_idx)
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError(f"Invalid input: k.ndim={k.ndim}, v.ndim={v.ndim}, expected 4")
        if k.shape[1] != self.num_kv_heads or v.shape[1] != self.num_kv_heads:
            raise ValueError(f"Invalid input: k.shape[1]={k.shape[1]}, v.shape[1]={v.shape[1]}, expected {self.num_kv_heads}")
        if k.shape[3] != self.head_dim or v.shape[3] != self.head_dim:
            raise ValueError(f"Invalid input: k.shape[3]={k.shape[3]}, v.shape[3]={v.shape[3]}, expected {self.head_dim}")
        if k.shape[0] != v.shape[0] or k.shape[2] != v.shape[2] or k.dtype != v.dtype or k.device != v.device:
            raise ValueError(f"Invalid input: k and v must have same batch, time, dtype, device")
        if k.shape[2] < 1:
            raise ValueError(f"Invalid input: k.shape[2]={k.shape[2]}, expected >= 1")

        if self._keys[layer_idx] is None:
            self._keys[layer_idx] = k
            self._values[layer_idx] = v
        else:
            if k.shape[0] != self._keys[layer_idx].shape[0] or k.dtype != self._keys[layer_idx].dtype or k.device != self._keys[layer_idx].device:
                raise ValueError(f"Invalid input: k batch/dtype/device mismatch with cached k")
            k_all = torch.cat([self._keys[layer_idx], k], dim=2)
            v_all = torch.cat([self._values[layer_idx], v], dim=2)
            self._keys[layer_idx] = k_all
            self._values[layer_idx] = v_all
        return self._keys[layer_idx], self._values[layer_idx]

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """读取指定层当前已缓存的 `(k, v)`；若该层尚无数据则返回 `None`。

        契约与不变量：
        - 须校验 `layer_idx` 合法性；
        - 非空时返回 `(k, v)`，shape 为 `[B, H_kv, T_cached, D]`；
        - 验收标准：见 `tests/test_kv.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q02-KV-2): Return cached (k, v) for layer_idx or None if empty"
        # )
        self._validate_layer_idx(layer_idx)
        return (self._keys[layer_idx], self._values[layer_idx]) if self._keys[layer_idx] is not None else None

    def reset(self) -> None:
        """清空所有层的历史 KV 缓存。

        契约与不变量：
        - 调用后对任意层满足 `seq_len(l) == 0`、`get(l) is None`，且 `nbytes() == 0`；
        - 再次运行新请求时绝不能残留旧请求状态。
        - 验收标准：见 `tests/test_kv.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q02-KV-3): Clear all cached K/V tensors across every layer"
        # )
        for i in range(self.num_layers):
            self._keys[i] = None
            self._values[i] = None

def build_causal_mask(
    q_len: int,
    k_len: int,
    past_len: int = 0,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """构造携带历史长度偏移 `past_len` 的布尔因果可见性掩码（支持非方阵）。

    契约与输入/输出：
    - `q_len`: 当前查询 token 数 (`q_len >= 1`)。
    - `k_len`: 总键 token 数 (`k_len >= 1`)，增量场景下满足 `k_len == past_len + q_len`。
    - `past_len`: 已缓存的历史 token 数 (`past_len >= 0`)。
    - 返回 `torch.bool` 张量，shape `[q_len, k_len]`，位于 `device`。

    数学语义与边界坑点：
    1. `mask[i, j] == True` 当且仅当第 `i` 个查询（绝对位置 `past_len + i`）允许关注第 `j` 个键，
       即满足 `key_pos <= past_len + query_index`；禁止位置为 `False`。
    2. 黄金边界例（规划题 02）：当 `past_len = 5, q_len = 2, k_len = 7` 时，
       第 0 行可见位置 `0..5`（共 6 个 `True`），第 1 行可见位置 `0..6`（共 7 个 `True`）。
    3. 当 `q_len <= 0`、`k_len <= 0`、`past_len < 0` 或 `past_len + q_len > k_len` 时抛出 `ValueError`。
    4. 严禁依赖默认方阵下三角对齐（当 `q_len != k_len` 时主对角线已发生右移）。
    5. 验收标准：见 `实习规划.md` 题 02 与 `tests/test_kv.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q02-KV-4): Build non-square boolean causal visibility mask [q_len, k_len] with past_len offset"
    # )
    if q_len <= 0 or k_len <= 0 or past_len < 0 or past_len + q_len > k_len:
        raise ValueError(
            f"Invalid lengths: q_len={q_len}, k_len={k_len}, past_len={past_len}"
        )

    return torch.tril(torch.ones(q_len, k_len, dtype=torch.bool, device=device), diagonal=past_len)


def map_kv_heads(x_kv: torch.Tensor, num_q_heads: int) -> torch.Tensor:
    """按 GQA 头分组语义将 `[B, H_kv, T, D]` 映射到 `[B, H_q, T, D]`。

    契约与输入/输出：
    - `x_kv`: shape `[B, H_kv, T, D]`。
    - `num_q_heads`: 目标 Q 头数 `H_q`，须满足 `H_q >= H_kv` 且 `H_q % H_kv == 0`。
    - 返回 shape `[B, H_q, T, D]`，同 dtype / device。

    必须满足的不变量：
    1. 第 `h_q` 个查询头必须严格对应第 `h_kv = h_q // (H_q // H_kv)` 个 KV 头。
    2. 当 `H_q == H_kv`（MHA）时应直接返回等价张量，避免不必要拷贝。
    3. 若 `x_kv.ndim != 4` 或 `H_q` 不可被 `H_kv` 整除，抛出 `ValueError`。
    4. 上游参考：`transformers/models/granitemoe/modeling_granitemoe.py` (`repeat_kv`)。
    """
    # raise NotImplementedError(
    #     "TODO(Q02-KV-5): Map [B, H_kv, T, D] KV heads to [B, H_q, T, D] via h_kv = h_q // (H_q // H_kv)"
    # )
    if x_kv.ndim != 4:
        raise ValueError(f"Invalid input: x_kv.ndim={x_kv.ndim}, expected 4")
    if num_q_heads <= 0 or num_q_heads < x_kv.shape[1] or num_q_heads % x_kv.shape[1] != 0:
        raise ValueError(f"Invalid input: num_q_heads={num_q_heads}, H_kv={x_kv.shape[1]}")

    H_kv = x_kv.shape[1]
    if num_q_heads == H_kv: # MHA case, no need to expand
        return x_kv
    H_q = num_q_heads # GQA case, expand H_kv to H_q
    H_q_per_kv = H_q // H_kv
    return x_kv.unsqueeze(2).expand(-1, -1, H_q_per_kv, -1, -1).reshape(x_kv.shape[0], H_q, x_kv.shape[2], x_kv.shape[3])

