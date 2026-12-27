"""题 05 自动化冒烟与 TDD 验收测试集。

覆盖：
1. 固定 128-token 输入载荷生成、读取与 SHA-256 防篡改校验（底座验收）；
2. `tools/smoke.py` 的全量 vs 增量末位 logits 逐步对比与最小反例定位（TODO Q05-SMOKE-1/2）；
3. `tools/probe_v1.py` 挂载在模拟 `EngineCore` 上的只读生命周期事件采集与零侵入卸载（TODO Q05-PROBE-1/2）。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from analysis.common import read_jsonl
from tools.probe_v1 import VALID_PROBE_STAGES, V1ReadOnlyProbe
from tools.smoke import (
    compare_step_logits,
    generate_or_load_frozen_input,
    run_hf_full_vs_incremental,
    verify_frozen_input,
)


# ---------------------------------------------------------------------------
# 1. 底座能力验证：128-token 冻结文件与 SHA-256 校验
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_frozen_128_token_input_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    token_file = tmp_path / "smoke_input_128.json"
    fixed_ids = list(range(10, 138))

    payload = generate_or_load_frozen_input(
        token_file,
        prompt_len=128,
        model_name="ibm-granite/granite-3.0-1b-a400m-base",
        revision="d91cbed802d85eb1b32374623331f6ab2b37403a",
        seed_text="unused",
        token_ids_override=fixed_ids,
    )
    assert payload.prompt_len == 128
    assert payload.token_ids == fixed_ids

    reloaded = verify_frozen_input(token_file, expected_len=128)
    assert reloaded.sha256 == payload.sha256
    assert reloaded.token_ids == fixed_ids

    # 篡改单个 token 但不更新哈希，必须报错拦截
    raw = json.loads(token_file.read_text(encoding="utf-8"))
    raw["token_ids"][0] += 1
    token_file.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_frozen_input(token_file, expected_len=128)


# ---------------------------------------------------------------------------
# 2. 题 05 TODO(Q05-SMOKE-1/2)：HF 全量 vs 增量末位 logits 对比与反例定位
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_compare_step_logits_exact_match() -> None:
    g = torch.Generator().manual_seed(42)
    full_logits = [torch.randn(1, 64, generator=g, dtype=torch.float32) for _ in range(4)]
    inc_logits = [t.clone() for t in full_logits]

    report = compare_step_logits(full_logits, inc_logits, atol=1e-5, rtol=1e-4)
    assert report.num_steps == 4
    assert report.all_within_tol is True
    assert report.all_argmax_match is True
    assert report.minimal_counterexample is None
    assert len(report.steps) == 4
    for idx, step in enumerate(report.steps):
        assert step.step_idx == idx
        assert step.max_abs_err == pytest.approx(0.0, abs=1e-12)
        assert step.argmax_match is True
        assert step.top2_margin_full >= 0.0


@pytest.mark.cpu
def test_compare_step_logits_locates_earliest_counterexample() -> None:
    g = torch.Generator().manual_seed(7)
    full_logits = [torch.randn(32, generator=g, dtype=torch.float32) for _ in range(4)]
    inc_logits = [t.clone() for t in full_logits]

    # 在 step=1 注入超容差且翻转 argmax 的误差，在 step=3 注入更大误差
    # 最小反例必须精准定位到最早失配的 step=1
    best_tok = int(torch.argmax(full_logits[1]).item())
    alt_tok = (best_tok + 1) % 32
    inc_logits[1][alt_tok] = float(full_logits[1][best_tok].item()) + 2.5
    inc_logits[3][0] += 10.0

    report = compare_step_logits(full_logits, inc_logits, atol=1e-4, rtol=1e-4)
    assert report.all_within_tol is False
    assert report.all_argmax_match is False
    assert report.minimal_counterexample is not None
    assert report.minimal_counterexample.step_idx == 1
    assert report.minimal_counterexample.worst_vocab_idx == alt_tok
    assert report.minimal_counterexample.argmax_full == best_tok
    assert report.minimal_counterexample.argmax_inc == alt_tok


@pytest.mark.cpu
def test_compare_step_logits_rejects_nan_and_mismatch() -> None:
    full_logits = [torch.zeros(16), torch.ones(16)]
    inc_logits = [torch.zeros(16), torch.tensor([float("nan")] + [1.0] * 15)]

    report = compare_step_logits(full_logits, inc_logits, atol=1e-2, rtol=1e-2)
    assert report.all_within_tol is False
    assert report.minimal_counterexample is not None
    assert report.minimal_counterexample.step_idx == 1
    assert report.steps[1].has_nan_or_inf is True

    with pytest.raises(ValueError):
        compare_step_logits(full_logits, full_logits[:1])


class _MockCausalLM(torch.nn.Module):
    """确定性模拟 CausalLM：校验 1 次 Prefill + (O-1) 次单 token Decode 与缓存漂移反例。"""

    def __init__(self, vocab_size: int = 32, inject_cache_bug_at_len: int | None = None) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.inject_cache_bug_at_len = inject_cache_bug_at_len
        self.call_seq_lens: list[int] = []
        g = torch.Generator().manual_seed(123)
        self.embed = torch.nn.Parameter(torch.randn(vocab_size, 16, generator=g), requires_grad=False)
        self.proj = torch.nn.Parameter(torch.randn(16, vocab_size, generator=g), requires_grad=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        assert input_ids.ndim == 2 and input_ids.shape[0] == 1
        self.call_seq_lens.append(int(input_ids.shape[1]))
        h = self.embed[input_ids]  # [1, T_cur, 16]
        if past_key_values is not None:
            # 用单向量累计前缀和做可逆增量状态
            past_len = int(past_key_values[0, 0, 0].item())
            state = past_key_values[:, :, 1:]
            seq_states = []
            cur = state
            for i in range(h.shape[1]):
                cur = cur + h[:, i : i + 1, :]
                seq_states.append(cur)
            states = torch.cat(seq_states, dim=1)
            total_len = past_len + h.shape[1]
        else:
            states = torch.cumsum(h, dim=1)
            total_len = int(h.shape[1])

        logits = states @ self.proj
        if (
            use_cache
            and self.inject_cache_bug_at_len is not None
            and total_len >= self.inject_cache_bug_at_len
        ):
            logits = logits.clone()
            logits[:, -1, 0] += 5.0

        next_cache = None
        if use_cache:
            len_tag = torch.full((1, 1, 1), float(total_len), dtype=states.dtype, device=states.device)
            next_cache = torch.cat([len_tag, states[:, -1:, :]], dim=-1)
        return SimpleNamespace(logits=logits, past_key_values=next_cache)


@pytest.mark.cpu
def test_run_hf_full_vs_incremental_parity_and_call_pattern() -> None:
    prompt_ids = [1, 3, 5, 7, 9, 11, 13]
    model = _MockCausalLM(vocab_size=32)

    full_ids, inc_ids, report = run_hf_full_vs_incremental(
        model, prompt_ids, max_new_tokens=4, atol=1e-5, rtol=1e-4
    )
    assert len(full_ids) == 4
    assert full_ids == inc_ids
    assert report.all_within_tol is True
    assert report.all_argmax_match is True
    assert report.minimal_counterexample is None

    # 校验前向调用序列长度：全量 [7, 8, 9, 10] + 增量 [7, 1, 1, 1]（1 次 Prefill + 3 次单 token Decode）
    assert sorted(model.call_seq_lens) == sorted([7, 8, 9, 10, 7, 1, 1, 1])


@pytest.mark.cpu
def test_run_hf_full_vs_incremental_catches_cache_bug() -> None:
    prompt_ids = [2, 4, 6, 8, 10]
    # 第 2 步增量总长 = 5 + 2 = 7 时注入漂移（step_idx=2）
    buggy_model = _MockCausalLM(vocab_size=32, inject_cache_bug_at_len=7)
    _, _, report = run_hf_full_vs_incremental(
        buggy_model, prompt_ids, max_new_tokens=4, atol=1e-4, rtol=1e-4
    )
    assert report.all_within_tol is False
    assert report.minimal_counterexample is not None
    assert report.minimal_counterexample.step_idx == 2


# ---------------------------------------------------------------------------
# 3. 题 05 TODO(Q05-PROBE-1/2)：V1 EngineCore 只读探针测试（轻量 Mock）
# ---------------------------------------------------------------------------


@dataclass
class _MockRequest:
    request_id: str
    prompt_len: int
    max_new_tokens: int
    num_computed_tokens: int = 0
    output_token_ids: list[int] | None = None

    def __post_init__(self) -> None:
        if self.output_token_ids is None:
            self.output_token_ids = []


class _MockScheduler:
    def __init__(self, req: _MockRequest) -> None:
        self.requests: dict[str, _MockRequest] = {req.request_id: req}

    def schedule(self) -> Any:
        scheduled: dict[str, int] = {}
        for rid, req in self.requests.items():
            if len(req.output_token_ids) >= req.max_new_tokens:
                continue
            if req.num_computed_tokens < req.prompt_len:
                scheduled[rid] = req.prompt_len - req.num_computed_tokens
            else:
                scheduled[rid] = 1
        return SimpleNamespace(
            num_scheduled_tokens=scheduled,
            total_num_scheduled_tokens=sum(scheduled.values()),
        )

    def update_from_output(self, scheduler_output: Any, model_runner_output: Any) -> Any:
        finished: list[str] = []
        outputs: dict[str, list[int]] = {}
        for rid, n_tok in scheduler_output.num_scheduled_tokens.items():
            req = self.requests[rid]
            req.num_computed_tokens += n_tok
            sampled = int(model_runner_output.sampled_token_ids[rid])
            req.output_token_ids.append(sampled)
            outputs[rid] = list(req.output_token_ids)
            if len(req.output_token_ids) >= req.max_new_tokens:
                finished.append(rid)
        return SimpleNamespace(finished_req_ids=finished, outputs=outputs)


class _MockModelExecutor:
    def execute_model(self, scheduler_output: Any) -> Any:
        sampled = {}
        for rid, n_tok in scheduler_output.num_scheduled_tokens.items():
            sampled[rid] = (hash(rid) % 17 + n_tok) % 100
        return SimpleNamespace(sampled_token_ids=sampled)


class _MockEngineCore:
    """最小 duck-type EngineCore，模拟 1 次 Prefill(128) + 3 次 Decode(1) 的 4 步生命周期。"""

    def __init__(self, req: _MockRequest) -> None:
        self.scheduler = _MockScheduler(req)
        self.model_executor = _MockModelExecutor()

    def step(self) -> Any:
        sched_out = self.scheduler.schedule()
        if sched_out.total_num_scheduled_tokens == 0:
            return None
        model_out = self.model_executor.execute_model(sched_out)
        return self.scheduler.update_from_output(sched_out, model_out)


@pytest.mark.cpu
def test_v1_probe_lifecycle_events_and_zero_interference(tmp_path: Path) -> None:
    events_file = tmp_path / "probe_events.jsonl"

    # 1) 无探针基线输出
    req_ref = _MockRequest(request_id="req-0", prompt_len=128, max_new_tokens=4)
    core_ref = _MockEngineCore(req_ref)
    for _ in range(4):
        core_ref.step()
    baseline_tokens = list(req_ref.output_token_ids)

    # 2) 开启探针运行同请求
    req_probed = _MockRequest(request_id="req-0", prompt_len=128, max_new_tokens=4)
    core_probed = _MockEngineCore(req_probed)
    probe = V1ReadOnlyProbe(events_path=events_file, enabled=True)
    probe.attach(core_probed)
    assert probe.is_attached is True

    for _ in range(4):
        core_probed.step()

    # 贪心输出严格零改变
    assert req_probed.output_token_ids == baseline_tokens

    # JSONL 事件完整性校验
    records = read_jsonl(events_file)
    assert len(records) > 0
    stages_seen = {rec["event"] for rec in records}
    assert set(VALID_PROBE_STAGES).issubset(stages_seen)
    assert all("req-0" in rec["request_ids"] for rec in records)
    assert all(rec["pid"] == os.getpid() for rec in records)
    # 4 步产生 0..3 的 step_id，仅在最后一步出现 finish
    finish_steps = [rec["step_id"] for rec in records if rec["event"] == "finish"]
    assert len(finish_steps) == 1

    # 3) 卸载后无残留、不再记录事件
    probe.detach()
    assert probe.is_attached is False
    count_before = len(probe.events)
    core_probed.step()
    assert len(probe.events) == count_before


@pytest.mark.cpu
def test_v1_probe_disabled_emits_no_events(tmp_path: Path) -> None:
    events_file = tmp_path / "disabled_events.jsonl"
    req = _MockRequest(request_id="req-off", prompt_len=128, max_new_tokens=4)
    core = _MockEngineCore(req)

    probe = V1ReadOnlyProbe(events_path=events_file, enabled=False)
    probe.attach(core)
    for _ in range(4):
        core.step()
    probe.detach()

    assert len(probe.events) == 0
    assert not events_file.exists()
