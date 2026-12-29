"""题 01 Part A & 题 02：现代微型两层 Decoder（RMSNorm + RoPE + Causal GQA Attention + SwiGLU）。

固定微型配置（对齐规划题 01）：
- vocab_size=256, num_layers=2, hidden_size=128, num_q_heads=4, num_kv_heads=4 (题 02 可配 4/2/1),
  head_dim=32, ffn_hidden_size=256, 无 bias, 禁用 dropout, 固定种子初始化。

上游参考：
- transformers/models/granitemoe/modeling_granitemoe.py
  (GraniteMoeRMSNorm, apply_rotary_pos_emb, eager_attention_forward, GraniteMoeAttention)
- 规划文档：实习规划.md 题 01 / 题 02
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from labs.kv import KVCache, build_causal_mask, map_kv_heads
import labs.flash_attention

AttnBackend = Literal["eager", "sdpa", "triton_flash"]


@dataclass(frozen=True)
class TinyDecoderConfig:
    """微型 Decoder 冻结超参数配置。"""

    vocab_size: int = 256
    num_layers: int = 2
    hidden_size: int = 128
    num_q_heads: int = 4
    num_kv_heads: int = 4
    head_dim: int = 32
    ffn_hidden_size: int = 256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_seq_len: int = 2048
    attn_backend: AttnBackend = "eager"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_q_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) * head_dim ({self.head_dim}) "
                f"!= hidden_size ({self.hidden_size})"
            )
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.attn_backend not in ("eager", "sdpa", "triton_flash"):
            raise ValueError(f"Unsupported attn_backend: {self.attn_backend!r}")


class RMSNorm(nn.Module):
    """无偏置 RMSNorm 层。"""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """沿末维对输入张量执行 RMSNorm 并乘以可学习缩放参数 `self.weight`。

        契约与输入/输出：
        - `x`: shape `[..., hidden_size]`，任意浮点 dtype (`fp32 / fp16 / bf16`)。
        - 输出：与 `x` 完全相同的 shape、dtype 与 device。

        数学定义与数值约束：
        1. 归约均方根（`mean(x^2)` 与 `rsqrt(... + eps)`）必须在 FP32 精度下完成，
           避免 FP16/BF16 下平方和溢出或精度损失，最后再转回输入 dtype 乘 `self.weight`。
        2. 不减去均值（区别于 LayerNorm），无 bias。
        3. 上游参考：`GraniteMoeRMSNorm.forward`；验收见 `tests/test_tiny.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q01-TINY-1): Implement FP32-accumulated RMSNorm over last dimension"
        # )

        x_fp32 = x.to(torch.float32)
        rsqrt = torch.rsqrt(torch.mean(x_fp32*x_fp32,dim=-1,keepdim=True)+self.eps)
        return (rsqrt * x_fp32 * self.weight).to(x.dtype)


class Rotary(nn.Module):
    """旋转位置编码（RoPE），支持携带 `past_len` 偏移的增量解码。"""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.theta = float(theta)

    def apply(self, x: torch.Tensor, past_len: int = 0) -> torch.Tensor:
        """对 `[B, H, T, D]` 张量施加从绝对位置 `past_len` 起始的旋转位置编码。

        契约与输入/输出：
        - `x`: shape `[B, H, T, D]`，其中 `D == self.head_dim`（偶数）。
        - `past_len`: 历史缓存长度 (`>= 0`)；序列下标 `i in [0, T)` 对应的绝对位置为 `past_len + i`。
        - 返回与 `x` 同 shape、同 dtype、同 device 的旋转后张量。

        数学定义与不变量：
        1. 采用与 HuggingFace / GraniteMoE 一致的前半/后半配对旋转（rotate-half）约定，
           频率底数为 `self.theta`。
        2. 正交保范数：旋转后每个头向量的 L2 范数应与输入严格一致（在浮点容差内）。
        3. 增量等价性：对整段 `[0..P+T)` 一次施加 RoPE 的后 `T` 位，必须与对后 `T` 位传入
           `past_len=P` 单独施加 RoPE 的结果逐位/容差一致。
        4. 上游参考：`apply_rotary_pos_emb` in `modeling_granitemoe.py`；
           验收见 `tests/test_tiny.py` 与 `tests/test_kv.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q01-TINY-2): Apply RoPE to [B, H, T, D] starting at absolute position past_len"
        # )

        inv_freq = self.theta ** (-torch.arange(0, self.head_dim, 2, device=x.device).float() / self.head_dim)
        pos = past_len + torch.arange(x.shape[2], device=x.device)
        sinusoid_inp = torch.einsum("i,j->ij", pos.to(dtype=torch.float32), inv_freq)
        sin, cos = sinusoid_inp.sin().unsqueeze(0).unsqueeze(0), sinusoid_inp.cos().unsqueeze(0).unsqueeze(0)
        x1 = x[..., :self.head_dim//2]
        x2 = x[..., self.head_dim//2:]
        x_rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return x_rotated.to(x.dtype)          

def eager_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    past_len: int = 0,
    causal: bool = True,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """显式物化分数/概率矩阵的标准 Eager Attention（同时作为题 01 O(N^2) 显存对照组）。

    契约与输入/输出：
    - `q`: shape `[B, H_q, T_q, D]`。
    - `k`, `v`: shape `[B, H_kv, T_k, D]`，要求 `H_q % H_kv == 0` 且同 dtype / device。
    - `past_len`: 历史长度偏移（当 `causal=True` 时用于构造非方阵掩码）。
    - `causal`: `True` 时屏蔽未来位置；`False` 时不做因果掩码（双向注意力 / 反例对照组）。
    - `sm_scale`: 缩放因子，默认为 `1 / sqrt(D)`。
    - 输出：shape `[B, H_q, T_q, D]`，与 `q` 同 dtype / device。

    必须满足的数值与边界约束：
    1. 支持 GQA（通过 `labs.kv.map_kv_heads` 将 K/V 映射至 `H_q` 头）与 MHA。
    2. 显式计算缩放注意力分数 `S`（shape `[B, H_q, T_q, T_k]`）；当 `causal=True` 时，
       结合 `labs.kv.build_causal_mask(T_q, T_k, past_len)` 将不可见位置置为 `-inf`。
    3. Softmax 须在 FP32 下计算以保证数值稳定，无 `NaN/Inf`，随后与 `V` 相乘转回 `q.dtype`。
    4. 验收标准：见 `实习规划.md` 题 01 / 题 02 与 `tests/test_tiny.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q01-TINY-3): Implement explicit standard eager attention with causal mask and GQA"
    # )
    mask = build_causal_mask(q.shape[2], k.shape[2], past_len, device=q.device) if causal else None
    # Map K and V to the same number of heads as Q
    x_k = map_kv_heads(k, q.shape[1])
    x_v = map_kv_heads(v, q.shape[1])
    score = torch.matmul(q, x_k.transpose(-2, -1)) * (sm_scale if sm_scale is not None else 1.0 / (q.shape[-1] ** 0.5))
    if mask is not None:
        score = score.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float('-inf'))
    attn = torch.softmax(score.to(torch.float32), dim=-1).to(q.dtype)
    return torch.matmul(attn, x_v)

class Attention(nn.Module):
    """支持 `eager` / `sdpa` / `triton_flash` 后端切换与增量 KV Cache 的多头/分组注意力层。"""

    def __init__(
        self,
        cfg: TinyDecoderConfig,
        layer_idx: int,
        *,
        disable_causal_mask: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.num_q_heads = cfg.num_q_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.backend: AttnBackend = cfg.attn_backend
        # 供反例单测使用：设为 True 时故意破坏因果掩码，验证测试能捕获未来信息泄漏
        self.disable_causal_mask = bool(disable_causal_mask)

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_q_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_q_heads * cfg.head_dim, cfg.hidden_size, bias=False)
        self.rotary = Rotary(cfg.head_dim, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: KVCache | None = None,
    ) -> torch.Tensor:
        """执行 QKV 投影、RoPE（含 past_len 偏移）、KV 更新、Attention 后端分发与输出投影。

        契约与输入/输出：
        - `x`: shape `[B, T_cur, hidden_size]`。
        - `past_kv`: 可选 `KVCache` 实例；传入时须读取该层已有 `past_len` 并将旋转后的 K 与 V
          追加写入 `past_kv.append(self.layer_idx, k, v)`。
        - 输出：shape `[B, T_cur, hidden_size]`，同 dtype / device。

        必须满足的执行顺序与不变量：
        1. 顺序不可颠倒：Q/K 投影 -> reshape 为 `[B, H, T_cur, D]` -> 对 Q/K 施加偏移为 `past_len` 的 RoPE
           -> 若 `past_kv is not None` 则追加并取回完整 `(k_all, v_all)` -> Attention -> 合并多头 -> `o_proj`。
        2. 因果开关：`causal = not self.disable_causal_mask`。
        3. 后端分发：
           - `"eager"`: 调用 `eager_causal_attention`；
           - `"sdpa"`: 调用 `torch.nn.functional.scaled_dot_product_attention`（注意非方阵 `past_len > 0`
             与 GQA 映射时的显式 mask 与头映射对齐）；
           - `"triton_flash"`: 调用 `labs.flash_attention.triton_flash_attention_fwd`（仅方阵 CUDA 前向）。
        4. 验收标准：见 `tests/test_tiny.py` 与 `tests/test_kv.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q01-TINY-4): Implement Attention.forward with RoPE(past_len), KVCache update, and backend dispatch"
        # )
        B,T=x.shape[0],x.shape[1]
        Q=self.q_proj(x).view(B,T,self.num_q_heads,self.head_dim).transpose(1,2)
        K=self.k_proj(x).view(B,T,self.num_kv_heads,self.head_dim).transpose(1,2)
        V=self.v_proj(x).view(B,T,self.num_kv_heads,self.head_dim).transpose(1,2)
        past_len=past_kv.seq_len(self.layer_idx) if past_kv is not None else 0
        Q=self.rotary.apply(Q,past_len=past_len)
        K=self.rotary.apply(K,past_len=past_len)
        if past_kv is not None:
            k,v=past_kv.append(self.layer_idx,K,V)
        else:
            k,v=K,V
        causal=not self.disable_causal_mask
        if self.backend=="eager":
            out=eager_causal_attention(Q,k,v,past_len=past_len,causal=causal)
        elif self.backend=="sdpa":
            mask=build_causal_mask(Q.shape[2],k.shape[2],past_len=past_len,device=Q.device) if causal else None
            if Q.shape[1]!=k.shape[1]:
                k=map_kv_heads(k,Q.shape[1])
                v=map_kv_heads(v,Q.shape[1])
            else:
                k=k.contiguous()
                v=v.contiguous()
            out=torch.nn.functional.scaled_dot_product_attention(Q,k,v,attn_mask=mask)
        elif self.backend=="triton_flash":
            if Q.shape[2]!=k.shape[2]:
                raise ValueError(f"triton_flash backend only supports square attention, got Q.shape[2]={Q.shape[2]}, k.shape[2]={k.shape[2]}")
            out=labs.flash_attention.triton_flash_attention_fwd(Q,k,v,causal=causal)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

        O=out.transpose(1,2).contiguous().view(B,T,self.num_q_heads*self.head_dim)
        return self.o_proj(O)

class SwiGLUMLP(nn.Module):
    """无偏置 SwiGLU 前馈层（gate / up / down 三投影）。"""

    def __init__(self, cfg: TinyDecoderConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行 SwiGLU FFN 前向：`down_proj(SiLU(gate_proj(x)) * up_proj(x))`。

        契约与输入/输出：
        - `x`: shape `[B, T, hidden_size]`。
        - 输出：shape `[B, T, hidden_size]`，同 dtype / device，无 bias 与 dropout。
        - 验收标准：见 `tests/test_tiny.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q01-TINY-5): Implement bias-free SwiGLU MLP forward pass"
        # )
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """Pre-Norm Decoder Block（RMSNorm -> Attention -> Residual -> RMSNorm -> SwiGLU -> Residual）。"""

    def __init__(
        self,
        cfg: TinyDecoderConfig,
        layer_idx: int,
        *,
        disable_causal_mask: bool = False,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = Attention(cfg, layer_idx=layer_idx, disable_causal_mask=disable_causal_mask)
        self.mlp_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, past_kv: KVCache | None = None) -> torch.Tensor:
        """执行单个 Pre-Norm 残差 Decoder Block 前向。

        契约与输入/输出：
        - `x`: shape `[B, T_cur, hidden_size]`。
        - `past_kv`: 可选 `KVCache`。
        - 输出：shape `[B, T_cur, hidden_size]`。
        """
        # raise NotImplementedError(
        #     "TODO(Q01-TINY-6): Implement Pre-Norm residual Decoder Block forward pass"
        # )
        residual = x
        x=self.attn_norm(x)
        x=residual+self.attn(x,past_kv=past_kv)
        residual = x
        x=self.mlp_norm(x)
        x=residual+self.mlp(x)
        return x


class TinyDecoder(nn.Module):
    """固定微型配置两层 Decoder（含确定性权重初始化）。"""

    def __init__(
        self,
        cfg: TinyDecoderConfig | None = None,
        *,
        disable_causal_mask: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg or TinyDecoderConfig()
        self.disable_causal_mask = bool(disable_causal_mask)

        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.layers = nn.ModuleList(
            [
                Block(self.cfg, layer_idx=i, disable_causal_mask=self.disable_causal_mask)
                for i in range(self.cfg.num_layers)
            ]
        )
        self.final_norm = RMSNorm(self.cfg.hidden_size, eps=self.cfg.rms_norm_eps)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)

        self.reset_parameters_deterministic(self.cfg.seed)

    def reset_parameters_deterministic(self, seed: int) -> None:
        """使用独立 CPU Generator 确定性初始化全部权重，保证不同后端/配置间可严格复用同权。"""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name.endswith("norm.weight") or name == "final_norm.weight":
                    param.fill_(1.0)
                else:
                    scale = 0.02
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * scale)

    def set_backend(self, backend: AttnBackend) -> None:
        """运行时切换全部注意力层的计算后端（不改权重）。"""
        if backend not in ("eager", "sdpa", "triton_flash"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        for layer in self.layers:
            assert isinstance(layer, Block)
            layer.attn.backend = backend

    def make_kv_cache(self) -> KVCache:
        """按当前模型配置创建空的连续 KVCache。"""
        return KVCache(
            num_layers=self.cfg.num_layers,
            num_kv_heads=self.cfg.num_kv_heads,
            head_dim=self.cfg.head_dim,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kv: KVCache | None = None,
    ) -> torch.Tensor:
        """执行完整微型 Decoder 前向：Embedding -> L 层 Block -> Final RMSNorm -> LM Head。

        契约与输入/输出：
        - `input_ids`: `torch.long` 整型张量，shape `[B, T_cur]`，值域 `[0, vocab_size)`。
        - `past_kv`: 可选 `KVCache`；传入时每层原地追加新 K/V。
        - 返回：词表 logits，shape `[B, T_cur, vocab_size]`。

        必须满足的不变量：
        1. 在 `disable_causal_mask=False` 时，修改位置 `pos > k` 的 token 绝不能影响位置 `0..k` 的输出 logits。
        2. 同一条 19-token 序列在全量、`7 + 1x12` 逐 token、`7 + 5 + 7` 分块三种方式下对应位置 logits 一致。
        3. 验收标准：见 `实习规划.md` 题 01 / 题 02 与 `tests/test_tiny.py`、`tests/test_kv.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q01-TINY-7): Implement TinyDecoder.forward (Embedding -> Blocks -> Final RMSNorm -> LM Head)"
        # )
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x, past_kv=past_kv)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits
