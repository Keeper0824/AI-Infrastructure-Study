#!/usr/bin/env python3
"""题 05：HF 与 vLLM V1 端到端离线冒烟与进程隔离调度脚本。

标准用法（在 mini_basalt/ 目录下执行，对齐规划 3.3 节）：
    python tools/smoke.py --config configs/smoke.yaml --backend hf
    python tools/smoke.py --config configs/smoke.yaml --backend vllm
    python tools/smoke.py --config configs/smoke.yaml --backend both
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.common import (  # noqa: E402
    load_yaml,
    read_json,
    set_deterministic_seed,
    sha256_json,
    write_json,
    write_manifest,
)
from tools.probe_v1 import (  # noqa: E402
    ENV_PROBE_ENABLED,
    ENV_PROBE_EVENTS_PATH,
    V1ReadOnlyProbe,
)


# ---------------------------------------------------------------------------
# 冻结 128-token 输入载荷与 SHA-256 哈希校验（AI 完整实现）
# ---------------------------------------------------------------------------


@dataclass
class FrozenInputPayload:
    model_name: str
    revision: str
    prompt_len: int
    token_ids: list[int]
    sha256: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_frozen_input(
    token_file: str | Path,
    *,
    token_ids: Sequence[int],
    model_name: str,
    revision: str,
    source: str = "tokenizer",
) -> FrozenInputPayload:
    ids = [int(t) for t in token_ids]
    digest = sha256_json(ids)
    payload = FrozenInputPayload(
        model_name=model_name,
        revision=revision,
        prompt_len=len(ids),
        token_ids=ids,
        sha256=digest,
        source=source,
    )
    write_json(token_file, payload.to_dict())
    return payload


def verify_frozen_input(
    token_file: str | Path,
    *,
    expected_len: int | None = None,
) -> FrozenInputPayload:
    """读取并严格校验固定输入 token 文件的长度与 SHA-256 摘要。"""
    raw = read_json(token_file)
    ids = [int(t) for t in raw["token_ids"]]
    actual_hash = sha256_json(ids)
    recorded_hash = str(raw["sha256"])
    if actual_hash != recorded_hash:
        raise ValueError(
            f"Frozen input SHA-256 mismatch for {token_file}: "
            f"expected {recorded_hash}, got {actual_hash}"
        )
    if len(ids) != int(raw["prompt_len"]):
        raise ValueError(
            f"Frozen input prompt_len mismatch: header={raw['prompt_len']} vs len={len(ids)}"
        )
    if expected_len is not None and len(ids) != expected_len:
        raise ValueError(
            f"Frozen input length mismatch: expected {expected_len}, got {len(ids)}"
        )
    return FrozenInputPayload(
        model_name=str(raw["model_name"]),
        revision=str(raw["revision"]),
        prompt_len=len(ids),
        token_ids=ids,
        sha256=actual_hash,
        source=str(raw.get("source", "unknown")),
    )


def generate_or_load_frozen_input(
    token_file: str | Path,
    *,
    prompt_len: int,
    model_name: str,
    revision: str,
    seed_text: str,
    tokenizer_revision: str | None = None,
    token_ids_override: Sequence[int] | None = None,
) -> FrozenInputPayload:
    """若固定输入文件已存在则校验并返回；否则生成并冻结保存。"""
    path = Path(token_file)
    if path.exists():
        return verify_frozen_input(path, expected_len=prompt_len)

    if token_ids_override is not None:
        ids = [int(t) for t in token_ids_override]
        if len(ids) != prompt_len:
            raise ValueError(f"token_ids_override length {len(ids)} != prompt_len {prompt_len}")
        return save_frozen_input(
            path,
            token_ids=ids,
            model_name=model_name,
            revision=revision,
            source="override",
        )

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, revision=tokenizer_revision or revision)
    repeated = seed_text * max(1, (prompt_len // 4) + 8)
    ids = tok.encode(repeated, add_special_tokens=False)[:prompt_len]
    if len(ids) != prompt_len:
        raise RuntimeError(
            f"Tokenizer produced only {len(ids)} tokens (< {prompt_len}); lengthen seed_text."
        )
    return save_frozen_input(
        path,
        token_ids=ids,
        model_name=model_name,
        revision=revision,
        source="hf_tokenizer",
    )


# ---------------------------------------------------------------------------
# HF 全量 vs 增量末位 logits 对比数据结构与核心 TODO
# ---------------------------------------------------------------------------


@dataclass
class StepLogitsDiff:
    step_idx: int
    max_abs_err: float
    rmse: float
    rel_l2: float
    argmax_full: int
    argmax_inc: int
    argmax_match: bool
    within_tol: bool
    has_nan_or_inf: bool
    top2_margin_full: float


@dataclass
class MinimalCounterexample:
    """首处失败或分歧步的最小可复现反例定位记录。"""

    step_idx: int
    reason: str
    worst_vocab_idx: int
    full_value: float
    inc_value: float
    max_abs_err: float
    argmax_full: int
    argmax_inc: int


@dataclass
class LogitsComparisonReport:
    num_steps: int
    atol: float
    rtol: float
    all_within_tol: bool
    all_argmax_match: bool
    steps: list[StepLogitsDiff] = field(default_factory=list)
    minimal_counterexample: MinimalCounterexample | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_step_logits(
    full_step_logits: Sequence[torch.Tensor],
    inc_step_logits: Sequence[torch.Tensor],
    *,
    atol: float = 2e-2,
    rtol: float = 2e-2,
) -> LogitsComparisonReport:
    """逐步对比 HF 全量重算与 `past_key_values` 增量的末位 logits，并定位最小反例。

    契约与输入/输出：
    - `full_step_logits`: 长度为 `S` 的序列，每项为第 `s` 步末位 logits，shape `[V]` 或 `[1, V]`。
    - `inc_step_logits`: 长度为 `S` 的序列，与 `full_step_logits` 逐项同 shape。
    - `atol`, `rtol`: 数值误差容差（FP32 默认参考 `1e-5 / 1e-4`，BF16 默认参考 `2e-2 / 2e-2`）。
    - 返回 `LogitsComparisonReport`，包含每步 `StepLogitsDiff`、汇总布尔标志及
      `minimal_counterexample`（全部通过时为 `None`）。

    必须满足的不变量与边界坑点：
    1. 若两序列长度不等、为空、或某步词表维度不一致，必须显式抛出 `ValueError`。
    2. 统一按 1D 向量 `[V]` 在高精度（FP64/FP32）下核算 `max_abs_err`、`rmse`、`rel_l2`
       以及 `torch.allclose(..., atol=atol, rtol=rtol)` 语义；严禁静默放过 `NaN` / `Inf`。
    3. 必须同时记录全量末位 logits 的 `top2_margin_full`（第一与第二大 logit 差值），
       用于诊断 BF16 下 argmax 翻牌是否源于极小 margin。
    4. `minimal_counterexample` 必须定位到 **最早发生异常的步 `step_idx`**（存在 NaN/Inf、
       超出容差或 `argmax` 不一致），并记录该步误差最大的词表下标 `worst_vocab_idx` 与两侧数值。
    5. 验收标准：见 `实习规划.md` 题 05 与 `tests/test_smoke_v1.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q05-SMOKE-1): Implement step-by-step full vs incremental logits comparison "
    #     "and earliest minimal counterexample localization"
    # )

    if len(full_step_logits) != len(inc_step_logits):
        raise ValueError(
            f"Step logits length mismatch: full={len(full_step_logits)} vs inc={len(inc_step_logits)}"
        )
    if len(full_step_logits) == 0 or len(inc_step_logits) == 0:
        raise ValueError("Step logits sequences are empty")

    for f, i in zip(full_step_logits, inc_step_logits):
        if f.shape != i.shape:
            raise ValueError(f"Step logits shape mismatch: full={f.shape} vs inc={i.shape}")
        
    steps = []
    minimal_counterexample = None
    from analysis.common import compute_accuracy_metrics
    for step_idx, (full_logits, inc_logits) in enumerate(zip(full_step_logits, inc_step_logits)):
        if full_logits.ndim > 1:
            full_logits = full_logits.squeeze(0)
        if inc_logits.ndim > 1:
            inc_logits = inc_logits.squeeze(0)
        full_logits = full_logits.detach().to(dtype=torch.float64,device="cpu")
        inc_logits = inc_logits.detach().to(dtype=torch.float64,device="cpu")
        accuary = compute_accuracy_metrics(inc_logits,full_logits)
        argmax_full = int(torch.argmax(full_logits))
        argmax_inc = int(torch.argmax(inc_logits))
        argmax_match = argmax_full == argmax_inc
        if accuary.has_nan or accuary.has_inf:
            within_tol = False
        else:
            within_tol = torch.allclose(inc_logits, full_logits, atol=atol, rtol=rtol)
        top2 = torch.topk(full_logits, 2)
        top2 = float(top2.values[0] - top2.values[1])
        steps.append(StepLogitsDiff(
            step_idx=step_idx,    
            max_abs_err=accuary.max_abs_err,
            rmse=accuary.rmse,
            rel_l2=accuary.rel_l2,
            argmax_full=argmax_full,
            argmax_inc=argmax_inc,
            argmax_match=argmax_match,
            within_tol=within_tol,
            has_nan_or_inf=accuary.has_nan or accuary.has_inf,
            top2_margin_full=top2
        ))
        if minimal_counterexample is None and (not within_tol or not argmax_match or accuary.has_nan or accuary.has_inf):
            if accuary.has_nan or accuary.has_inf:
                bad_mask = torch.isnan(full_logits) | torch.isnan(inc_logits) | torch.isinf(full_logits) | torch.isinf(inc_logits)
                worst_vocab_idx = int(torch.nonzero(bad_mask, as_tuple=False)[0,0].item())
            else:
                worst_vocab_idx = int(torch.argmax(torch.abs(full_logits - inc_logits)))
            minimal_counterexample = MinimalCounterexample(
                step_idx=step_idx,
                reason="NaN/Inf" if accuary.has_nan or accuary.has_inf else "Out of tolerance" if not within_tol else "Argmax mismatch",
                worst_vocab_idx=worst_vocab_idx,
                full_value=float(full_logits[worst_vocab_idx]),
                inc_value=float(inc_logits[worst_vocab_idx]),
                max_abs_err=accuary.max_abs_err,
                argmax_full=argmax_full,
                argmax_inc=argmax_inc
            )

    return LogitsComparisonReport(
        num_steps=len(full_step_logits),
        atol=atol,
        rtol=rtol,
        all_within_tol=all(step.within_tol for step in steps),
        all_argmax_match=all(step.argmax_match for step in steps),
        steps=steps,
        minimal_counterexample=minimal_counterexample
    )


def run_hf_full_vs_incremental(
    model: Any,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    *,
    atol: float = 2e-2,
    rtol: float = 2e-2,
    device: torch.device | str | None = None,
) -> tuple[list[int], list[int], LogitsComparisonReport]:
    """在同一模型权重下运行 HF 全量重算 vs `past_key_values` 增量贪心生成并逐步对齐末位 logits。

    契约与输入/输出：
    - `model`: HuggingFace CausalLM 实例或兼容 duck-type 对象，支持
      `model(input_ids=..., past_key_values=..., use_cache=...)` 并返回带 `.logits`
      （shape `[1, T, V]`）和 `.past_key_values` 的输出对象。
    - `prompt_ids`: 非空初始输入 token ID 列表，长度 `P >= 1`。
    - `max_new_tokens`: 固定生成步数 `O >= 1`（冒烟阶段忽略 EOS，保证两条路径长度精确为 `O`）。
    - 返回 `(full_output_ids, inc_output_ids, report)`：
      两条路径各自生成的 `max_new_tokens` 个 token ID 列表，以及 `compare_step_logits` 报告。

    必须满足的不变量与边界坑点：
    1. 必须在 `model.eval()` 与 `torch.inference_mode()` 下执行，贪心解码（严禁采样随机性）。
    2. 全量路径每步传入完整前缀（`use_cache=False`），取末位 logits `[V]` 做 argmax；
       增量路径第 0 步做完整 Prefill（`use_cache=True`）产出第 1 个 token，
       后续 `max_new_tokens - 1` 步每次仅传入最新单个 token `[1, 1]` 与上一步 `past_key_values`。
    3. 增量路径总前向调用次数应严格等于 `1 (Prefill) + (max_new_tokens - 1) (Decode)`。
    4. 验收标准：见 `实习规划.md` 题 05 与 `tests/test_smoke_v1.py`。
    5. 上游参考：`transformers/models/granitemoe/modeling_granitemoe.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q05-SMOKE-2): Implement HF full recompute vs past_key_values incremental greedy loop"
    # )
    prompt_list = list(prompt_ids)
    if len(prompt_list) == 0 or max_new_tokens <= 0:
        raise ValueError("prompt_ids must be non-empty and max_new_tokens must be positive")

    model.eval()
    with torch.inference_mode():
        model.to(device)

        full_output_ids = []
        inc_output_ids = []
        full_step_logits: list[torch.Tensor]=[]
        inc_step_logits: list[torch.Tensor]=[]

        for _ in range(max_new_tokens):
            input=torch.tensor([prompt_list + full_output_ids], device=device)
            model_output = model(input_ids=input, use_cache=False,past_key_values=None)
            logits = model_output.logits[0, -1, :].detach()
            full_step_logits.append(logits)
            next_token = int(torch.argmax(logits).item())
            full_output_ids.append(next_token)

        for _ in range(max_new_tokens):
            if len(inc_output_ids) == 0:
                input=torch.tensor([prompt_list], device=device)
                model_output = model(input_ids=input, use_cache=True,past_key_values=None)
                logits = model_output.logits[0, -1, :].detach()
                inc_step_logits.append(logits)
                next_token = int(torch.argmax(logits).item())
                inc_output_ids.append(next_token)
                past_key_values = model_output.past_key_values
            else:
                input=torch.tensor([[inc_output_ids[-1]]], device=device)
                model_output = model(input_ids=input, use_cache=True,past_key_values=past_key_values)
                logits = model_output.logits[0, -1, :].detach()
                inc_step_logits.append(logits)
                next_token = int(torch.argmax(logits).item())
                inc_output_ids.append(next_token)
                past_key_values = model_output.past_key_values
        
        report = compare_step_logits(full_step_logits,inc_step_logits,atol=atol,rtol=rtol)

    return full_output_ids, inc_output_ids, report


# ---------------------------------------------------------------------------
# 后端进程隔离调度壳与子进程执行入口（AI 完整实现）
# ---------------------------------------------------------------------------


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name!r}")
    return mapping[key]


def _gpu_memory_snapshot() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    return {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(0),
        "allocated_bytes": int(torch.cuda.memory_allocated(0)),
        "reserved_bytes": int(torch.cuda.memory_reserved(0)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
    }


def _release_gpu_memory() -> dict[str, Any]:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return _gpu_memory_snapshot()


def _run_hf_worker(cfg: dict[str, Any], payload: FrozenInputPayload, out_dir: Path) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    set_deterministic_seed(int(cfg.get("seed", 42)))
    model_cfg = cfg["model"]
    gen_cfg = cfg["generation"]
    dtype_name = str(model_cfg.get("dtype", "bfloat16"))
    dtype = _dtype_from_name(dtype_name)
    tol_key = "fp32" if dtype == torch.float32 else "bf16"
    tols = cfg.get("tolerances", {}).get(tol_key, {"atol": 2e-2, "rtol": 2e-2})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        revision=model_cfg["revision"],
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    full_ids, inc_ids, report = run_hf_full_vs_incremental(
        model,
        payload.token_ids,
        int(gen_cfg["max_new_tokens"]),
        atol=float(tols["atol"]),
        rtol=float(tols["rtol"]),
        device=device,
    )
    mem_peak = _gpu_memory_snapshot()
    del model
    mem_after = _release_gpu_memory()

    result = {
        "backend": "hf",
        "model_name": model_cfg["name"],
        "revision": model_cfg["revision"],
        "dtype": dtype_name,
        "device": str(device),
        "input_len": payload.prompt_len,
        "input_sha256": payload.sha256,
        "max_new_tokens": int(gen_cfg["max_new_tokens"]),
        "full_output_ids": full_ids,
        "incremental_output_ids": inc_ids,
        "output_ids": inc_ids,
        "logits_comparison": report.to_dict(),
        "gpu_memory_peak": mem_peak,
        "gpu_memory_after_release": mem_after,
    }
    write_json(out_dir / "smoke_hf.json", result)
    return result


def _run_vllm_worker(
    cfg: dict[str, Any],
    payload: FrozenInputPayload,
    out_dir: Path,
    *,
    enable_probe: bool,
) -> dict[str, Any]:
    set_deterministic_seed(int(cfg.get("seed", 42)))
    model_cfg = cfg["model"]
    gen_cfg = cfg["generation"]
    probe_cfg = cfg.get("probe", {})
    events_path = out_dir / Path(probe_cfg.get("events_file", "probe_events.jsonl")).name

    if enable_probe:
        # 启用进程内 InprocClient，确保只读探针直接挂载到真实 EngineCore 实例所在进程
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ[ENV_PROBE_ENABLED] = "1"
        os.environ[ENV_PROBE_EVENTS_PATH] = str(events_path)
    else:
        os.environ[ENV_PROBE_ENABLED] = "0"

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_cfg["name"],
        revision=model_cfg["revision"],
        tokenizer_revision=model_cfg.get("tokenizer_revision", model_cfg["revision"]),
        dtype=str(model_cfg.get("dtype", "bfloat16")),
        max_model_len=int(model_cfg.get("max_model_len", 512)),
        max_num_seqs=int(model_cfg.get("max_num_seqs", 1)),
        enforce_eager=bool(model_cfg.get("enforce_eager", True)),
        enable_prefix_caching=bool(model_cfg.get("enable_prefix_caching", False)),
        gpu_memory_utilization=float(model_cfg.get("gpu_memory_utilization", 0.70)),
    )

    probe: V1ReadOnlyProbe | None = None
    if enable_probe:
        probe = V1ReadOnlyProbe(events_path=events_path, enabled=True)
        # 在进程内模式下解包 InprocClient -> 真实 EngineCore 实例
        llm_engine = getattr(llm, "llm_engine", None)
        engine_client = getattr(llm_engine, "engine_core", llm_engine)
        engine_core = getattr(engine_client, "engine_core", engine_client)
        probe.attach(engine_core)

    params = SamplingParams(
        temperature=float(gen_cfg.get("temperature", 0.0)),
        max_tokens=int(gen_cfg["max_new_tokens"]),
        ignore_eos=bool(gen_cfg.get("ignore_eos", True)),
    )
    outputs = llm.generate([{"prompt_token_ids": payload.token_ids}], params, use_tqdm=False)
    out = outputs[0].outputs[0]
    token_ids = [int(t) for t in out.token_ids]

    if probe is not None:
        probe.detach()

    mem_peak = _gpu_memory_snapshot()
    del llm
    mem_after = _release_gpu_memory()

    result = {
        "backend": "vllm",
        "model_name": model_cfg["name"],
        "revision": model_cfg["revision"],
        "dtype": str(model_cfg.get("dtype", "bfloat16")),
        "input_len": payload.prompt_len,
        "input_sha256": payload.sha256,
        "max_new_tokens": int(gen_cfg["max_new_tokens"]),
        "output_ids": token_ids,
        "output_text": getattr(out, "text", None),
        "probe_enabled": bool(enable_probe),
        "probe_events_file": str(events_path) if enable_probe else None,
        "gpu_memory_peak": mem_peak,
        "gpu_memory_after_release": mem_after,
    }
    write_json(out_dir / "smoke_vllm.json", result)
    return result


def run_backend_isolated(
    backend: str,
    config_path: Path,
    *,
    out_dir: Path,
    token_file: Path,
    enable_probe: bool = False,
) -> dict[str, Any]:
    """以独立子进程顺序执行单个后端，确保进程退出后显存完全归还系统。"""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--config",
        str(config_path),
        "--backend",
        backend,
        "--out",
        str(out_dir),
        "--token-file",
        str(token_file),
        "--worker-mode",
    ]
    if enable_probe:
        cmd.append("--enable-probe")

    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated smoke worker failed for backend={backend} (rc={proc.returncode})")
    return read_json(out_dir / f"smoke_{backend}.json")


def merge_smoke_summary(out_dir: Path, payload: FrozenInputPayload) -> dict[str, Any]:
    """合并已完成的 HF / vLLM 隔离运行结果至 smoke.json 并计算首处分歧。"""
    summary: dict[str, Any] = {
        "model_name": payload.model_name,
        "revision": payload.revision,
        "input_len": payload.prompt_len,
        "input_sha256": payload.sha256,
        "backends": {},
        "cross_backend_match": None,
        "first_divergence_step": None,
    }
    for name in ("hf", "vllm"):
        p = out_dir / f"smoke_{name}.json"
        if p.exists():
            summary["backends"][name] = read_json(p)

    if "hf" in summary["backends"] and "vllm" in summary["backends"]:
        hf_ids = summary["backends"]["hf"]["output_ids"]
        vllm_ids = summary["backends"]["vllm"]["output_ids"]
        first_diff = None
        for idx, (a, b) in enumerate(zip(hf_ids, vllm_ids)):
            if a != b:
                first_diff = {"step": idx, "hf_id": a, "vllm_id": b}
                break
        if first_diff is None and len(hf_ids) != len(vllm_ids):
            first_diff = {"step": min(len(hf_ids), len(vllm_ids)), "len_hf": len(hf_ids), "len_vllm": len(vllm_ids)}
        summary["cross_backend_match"] = first_diff is None
        summary["first_divergence_step"] = first_diff

    write_json(out_dir / "smoke.json", summary)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Q05 end-to-end HF vs vLLM V1 offline smoke runner with process isolation."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    parser.add_argument("--backend", choices=("hf", "vllm", "both"), required=True)
    parser.add_argument("--out", type=Path, default=None, help="Output directory (defaults to config output.dir).")
    parser.add_argument("--token-file", type=Path, default=None, help="Override frozen 128-token JSON path.")
    parser.add_argument("--enable-probe", action="store_true", help="Attach V1ReadOnlyProbe in vLLM backend.")
    parser.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml(args.config)
    out_dir = args.out or Path(cfg.get("output", {}).get("dir", "results/raw/05"))
    out_dir.mkdir(parents=True, exist_ok=True)
    token_file = args.token_file or Path(cfg["input"]["token_file"])

    payload = generate_or_load_frozen_input(
        token_file,
        prompt_len=int(cfg["input"]["prompt_len"]),
        model_name=str(cfg["model"]["name"]),
        revision=str(cfg["model"]["revision"]),
        tokenizer_revision=str(cfg["model"].get("tokenizer_revision", cfg["model"]["revision"])),
        seed_text=str(cfg["input"]["seed_text"]),
    )

    if args.worker_mode:
        if args.backend == "hf":
            _run_hf_worker(cfg, payload, out_dir)
        elif args.backend == "vllm":
            _run_vllm_worker(cfg, payload, out_dir, enable_probe=args.enable_probe)
        else:
            raise ValueError("--worker-mode requires a single backend (hf or vllm).")
        return 0

    backends = ("hf", "vllm") if args.backend == "both" else (args.backend,)
    for backend in backends:
        print(f"[smoke] Launching isolated subprocess for backend={backend} ...")
        run_backend_isolated(
            backend,
            args.config,
            out_dir=out_dir,
            token_file=token_file,
            enable_probe=args.enable_probe if backend == "vllm" else False,
        )

    summary = merge_smoke_summary(out_dir, payload)
    write_manifest(
        out_dir,
        run_id=f"q05_smoke_{args.backend}",
        experiment="q05_smoke_v1",
        command=[sys.executable, *sys.argv],
        config=cfg,
        input_hashes={str(token_file): payload.sha256},
        artifacts={"summary": str(out_dir / "smoke.json")},
        seed=int(cfg.get("seed", 42)),
        model_name=str(cfg["model"]["name"]),
        model_revision=str(cfg["model"]["revision"]),
    )
    print(f"[smoke] Summary written -> {out_dir / 'smoke.json'} (match={summary['cross_backend_match']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
