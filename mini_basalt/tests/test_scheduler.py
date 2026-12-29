"""题 06 自动化黑盒验收测试集：分阶段基线 vs V1 统一 token 预算调度（Continuous Batching & Chunked Prefill）。

覆盖规划题 06 全部硬验收与黄金手算例：
1. 黄金手算例（预算 4，A: 6->3 @ t0，B: 2->2 @ t1）逐轮精确校验：
   - 第 0 轮：A 分 4 个（中间分块不出 token）；
   - 第 1 轮：A 分 2 个（末块出首 token）+ B 分 2 个（出首 token）；
   - 第 2 轮：A:1 + B:1（B 结束立即释放槽位）；
   - 第 3 轮：A:1（全部完成）。
2. 长短请求混排队头阻塞对比：验证 `unified` 相对 `staged` 消除 Decode 停顿（最大输出间隔显著下降）且总步数更优；
3. 预算守恒与并发上限：`sum(scheduled) <= budget`、`budget_left >= 0`、`len(running) <= max_num_seqs`；
4. 请求结束立即释放槽位补入新请求（Continuous Batching）；
5. 运行中/等待中请求取消（`cancel`）及其幂等性与槽位立即回收。
"""

from __future__ import annotations

import pytest

from labs.scheduler import (
    Request,
    TokenBudgetScheduler,
    generate_arrival_queue,
    make_golden_arrival_queue,
    make_hol_blocking_arrival_queue,
    run_simulation,
)


@pytest.mark.cpu
def test_unified_golden_budget4_a6_b2_step_by_step() -> None:
    """规划题 06 黄金手算例：预算 4，A(6->3 @ t0)，B(2->2 @ t1) 逐轮严格核对。"""
    summary = run_simulation(
        make_golden_arrival_queue(),
        token_budget=4,
        max_num_seqs=4,
        policy="unified",
    )

    assert summary.total_steps == 4
    assert summary.first_token_steps == {"A": 1, "B": 1}
    assert summary.finish_steps == {"A": 3, "B": 2}
    assert summary.max_output_gaps == {"A": 1, "B": 1}
    assert summary.finish_reasons == {"A": "length", "B": "length"}

    # Step 0: A 吃掉 4 个 Prefill token（中间块不出 token）
    s0 = summary.steps[0]
    assert s0.step_id == 0
    assert s0.phase == "prefill"
    assert s0.computed_before == {"A": 0}
    assert s0.scheduled_tokens == {"A": 4}
    assert s0.total_scheduled_tokens == 4
    assert s0.budget_left == 0
    assert s0.admitted_requests == ["A"]
    assert s0.emitted_tokens == []
    assert s0.finished_requests == {}

    # Step 1: A 吃掉剩余 2 个 Prefill（出首 token）+ B 吃掉 2 个 Prefill（出首 token）
    s1 = summary.steps[1]
    assert s1.step_id == 1
    assert s1.phase == "prefill"
    assert s1.computed_before == {"A": 4, "B": 0}
    assert s1.scheduled_tokens == {"A": 2, "B": 2}
    assert s1.total_scheduled_tokens == 4
    assert s1.budget_left == 0
    assert s1.admitted_requests == ["B"]
    assert set(s1.emitted_tokens) == {"A", "B"}
    assert s1.finished_requests == {}

    # Step 2: A 和 B 均进入 Decode（各 1 token），B 产出第 2 个 token 立即完成
    s2 = summary.steps[2]
    assert s2.step_id == 2
    assert s2.phase == "decode"
    assert s2.computed_before == {"A": 6, "B": 2}
    assert s2.scheduled_tokens == {"A": 1, "B": 1}
    assert s2.total_scheduled_tokens == 2
    assert s2.budget_left == 2
    assert set(s2.emitted_tokens) == {"A", "B"}
    assert s2.finished_requests == {"B": "length"}

    # Step 3: 仅 A 继续 Decode 产出第 3 个 token 并完成
    s3 = summary.steps[3]
    assert s3.step_id == 3
    assert s3.phase == "decode"
    assert s3.computed_before == {"A": 7}
    assert s3.scheduled_tokens == {"A": 1}
    assert s3.total_scheduled_tokens == 1
    assert s3.budget_left == 3
    assert s3.emitted_tokens == ["A"]
    assert s3.finished_requests == {"A": "length"}


@pytest.mark.cpu
def test_staged_vs_unified_eliminates_decode_head_of_line_blocking() -> None:
    """长请求 B(8->2 @ t1) 在短请求 A(4->4 @ t0) Decode 期间到达，对比分阶段阻塞 vs 统一混排。"""
    queue = make_hol_blocking_arrival_queue()
    staged = run_simulation(queue, token_budget=4, max_num_seqs=4, policy="staged")
    unified = run_simulation(queue, token_budget=4, max_num_seqs=4, policy="unified")

    # 分阶段基线：每步严格禁止混排（绝不出现 phase == "mixed"）
    assert all(st.phase in ("prefill", "decode", "idle") for st in staged.steps)
    # 第 1、2 轮被 B 的 Prefill 独占，A 的 Decode 被阻断两轮（t=0 出第 1 个 token，t=3 才出第 2 个）
    assert staged.steps[1].phase == "prefill"
    assert staged.steps[1].scheduled_tokens == {"B": 4}
    assert staged.steps[2].phase == "prefill"
    assert staged.steps[2].scheduled_tokens == {"B": 4}
    assert staged.max_output_gaps["A"] == 3
    assert staged.total_steps == 6

    # 统一预算策略：第 1、2、3 轮均实现 Decode + Chunked Prefill 混排，A 零停顿完成
    assert unified.steps[1].phase == "mixed"
    assert unified.steps[1].scheduled_tokens == {"A": 1, "B": 3}
    assert unified.steps[2].phase == "mixed"
    assert unified.steps[2].scheduled_tokens == {"A": 1, "B": 3}
    assert unified.steps[3].phase == "mixed"
    assert unified.steps[3].scheduled_tokens == {"A": 1, "B": 2}
    assert unified.max_output_gaps["A"] == 1
    assert unified.max_output_gaps["A"] < staged.max_output_gaps["A"]
    assert unified.total_steps == 5
    assert unified.total_steps < staged.total_steps


@pytest.mark.cpu
@pytest.mark.parametrize("policy", ["staged", "unified"])
def test_budget_conservation_and_immediate_slot_backfill(policy: str) -> None:
    """并发槽上限 max_num_seqs=2 下，验证预算硬守恒与请求结束立即补入新请求（Continuous Batching）。"""
    queue = generate_arrival_queue(
        [
            ("R1", 2, 1, 0),  # 第 0 轮即完成，立即释放槽位
            ("R2", 2, 2, 0),  # 第 0 轮 Prefill，第 1 轮 Decode 结束
            ("R3", 3, 2, 0),  # 等待至第 1 轮立即补位进入
            ("R4", 2, 1, 1),  # 等待后续空位补入
        ]
    )
    budget = 4
    summary = run_simulation(queue, token_budget=budget, max_num_seqs=2, policy=policy)

    # 1. 每轮预算硬守恒
    for st in summary.steps:
        assert sum(st.scheduled_tokens.values()) == st.total_scheduled_tokens
        assert 0 <= st.total_scheduled_tokens <= budget
        assert st.budget_left == budget - st.total_scheduled_tokens
        assert len(st.scheduled_tokens) <= 2

    # 2. 第 0 轮仅接纳 R1/R2，且 R1 在第 0 轮结束后立即释放槽位，第 1 轮 R3 必须立即补入
    assert summary.steps[0].admitted_requests == ["R1", "R2"]
    assert summary.steps[0].finished_requests == {"R1": "length"}
    assert "R3" in summary.steps[1].admitted_requests

    # 3. 全部请求均正常完成且每个请求恰好产出 max_new_tokens 个 token
    assert all(reason == "length" for reason in summary.finish_reasons.values())
    assert summary.first_token_steps["R1"] == 0
    assert summary.finish_steps["R1"] == 0


@pytest.mark.cpu
def test_chunked_prefill_single_output_token_and_no_early_emission() -> None:
    """超长 Prompt (10 tokens, max_new_tokens=1) 在预算 3 下拆成 3+3+3+1，前 3 块绝不可出 token。"""
    queue = generate_arrival_queue([("LONG", 10, 1, 0)])
    summary = run_simulation(queue, token_budget=3, max_num_seqs=2, policy="unified")

    assert summary.total_steps == 4
    assert [st.scheduled_tokens["LONG"] for st in summary.steps] == [3, 3, 3, 1]
    assert summary.steps[0].emitted_tokens == []
    assert summary.steps[1].emitted_tokens == []
    assert summary.steps[2].emitted_tokens == []
    assert summary.steps[3].emitted_tokens == ["LONG"]
    assert summary.steps[3].finished_requests == {"LONG": "length"}
    assert summary.first_token_steps["LONG"] == 3
    assert summary.finish_steps["LONG"] == 3


@pytest.mark.cpu
def test_cancel_running_and_waiting_requests_idempotent_and_frees_slot() -> None:
    """验证 cancel 对运行中与等待中请求的即时取消、槽位回收与幂等性。"""
    sched = TokenBudgetScheduler(token_budget=4, max_num_seqs=2, policy="unified")
    sched.add_request(Request("A", prompt_len=6, max_new_tokens=3, arrival_step=0))
    sched.add_request(Request("B", prompt_len=2, max_new_tokens=3, arrival_step=0))
    sched.add_request(Request("C", prompt_len=2, max_new_tokens=1, arrival_step=0))

    # Step 0: A 占满预算 4，B 和 C 仍在 waiting（绝不可在 budget_left==0 时接纳 0-token 请求）
    s0 = sched.schedule()
    assert s0.scheduled_tokens == {"A": 4}
    assert len(sched.running) == 1
    sched.update(s0)

    # 取消运行中的 A 和等待中的 B
    assert sched.cancel("A") is True
    assert sched.cancel("A") is False  # 幂等：重复取消返回 False
    assert sched.cancel("B") is True
    assert sched.cancel("NON_EXISTENT") is False

    assert sched.all_requests["A"].status == "CANCELLED"
    assert sched.all_requests["A"].finish_reason == "cancelled"
    assert sched.all_requests["B"].status == "CANCELLED"
    assert sched.all_requests["B"].finish_reason == "cancelled"
    assert len(sched.running) == 0

    # Step 1: A/B 绝不再被调度，C 立即独占槽位完成
    s1 = sched.schedule()
    assert s1.scheduled_tokens == {"C": 2}
    assert "A" not in s1.scheduled_tokens and "B" not in s1.scheduled_tokens
    sched.update(s1)
    assert sched.all_requests["C"].status == "FINISHED"
    assert not sched.has_unfinished_requests()
