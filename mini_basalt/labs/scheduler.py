#!/usr/bin/env python3
"""题 06：分阶段基线 vs vLLM V1 统一 token 预算调度器（Continuous Batching & Chunked Prefill）。

标准用法（完成 TODO 后在 mini_basalt/ 下运行）：
    python labs/scheduler.py --out results/raw/06

上游源码与参考：
- vllm/v1/request.py (`Request`)
- vllm/v1/core/sched/scheduler.py (`Scheduler.schedule`, `Scheduler.update_from_output`)
- vllm/v1/core/sched/output.py (`SchedulerOutput`)
- 教材：experiments/ch08/08-02/run.py (`replay`), ch08/08-03/observer.py (`ObservedScheduler`)
- 规划文档：实习规划.md 题 06
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.common import write_json, write_jsonl, write_manifest  # noqa: E402

RequestStatus = Literal["WAITING", "RUNNING", "FINISHED", "CANCELLED"]
FinishReason = Literal["length", "cancelled"] | None
SchedulePolicy = Literal["staged", "unified"]
StepPhase = Literal["prefill", "decode", "mixed", "idle"]


# ---------------------------------------------------------------------------
# 请求状态数据结构与到达队列生成器（AI 完整实现）
# ---------------------------------------------------------------------------


@dataclass
class Request:
    """教学级推理请求状态机（时间单位严格为调度轮次 step）。

    口径约定（对齐 vLLM V1 `num_computed_tokens`）：
    - `prompt_len >= 1`, `max_new_tokens >= 1`, `arrival_step >= 0`。
    - Prefill 阶段：`num_computed_tokens` 从 `0` 推进至 `prompt_len`；
      仅当推进至 `prompt_len` 的末块完成时才产出第 1 个输出 token（`num_output_tokens == 1`）。
    - Decode 阶段：每推进 1 个 token，产出 1 个新输出 token；
      当 `num_output_tokens == max_new_tokens` 时完成，总计推进 `prompt_len + max_new_tokens - 1` 个 token。
    """

    request_id: str
    prompt_len: int
    max_new_tokens: int
    arrival_step: int = 0
    status: RequestStatus = "WAITING"
    num_computed_tokens: int = 0
    num_output_tokens: int = 0
    first_token_step: int | None = None
    finish_step: int | None = None
    finish_reason: FinishReason = None
    output_steps: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.prompt_len < 1:
            raise ValueError(f"prompt_len must be >= 1, got {self.prompt_len}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.arrival_step < 0:
            raise ValueError(f"arrival_step must be >= 0, got {self.arrival_step}")

    @property
    def is_prefill_done(self) -> bool:
        return self.num_computed_tokens >= self.prompt_len

    @property
    def remaining_prefill_tokens(self) -> int:
        return max(0, self.prompt_len - self.num_computed_tokens)

    @property
    def remaining_output_tokens(self) -> int:
        return max(0, self.max_new_tokens - self.num_output_tokens)

    @property
    def next_needed_tokens(self) -> int:
        """当前步该请求最多需要推进的 token 数（Prefill 剩余量或 Decode 的 1 token）。"""
        if self.status in ("FINISHED", "CANCELLED") or self.remaining_output_tokens == 0:
            return 0
        if not self.is_prefill_done:
            return self.remaining_prefill_tokens
        return 1

    @property
    def max_output_gap(self) -> int:
        """相邻两次产出 token 之间的最大轮次间隔（不足 2 个输出 token 时为 0）。"""
        if len(self.output_steps) < 2:
            return 0
        return max(b - a for a, b in zip(self.output_steps[:-1], self.output_steps[1:]))

    def clone_fresh(self) -> Request:
        """复制一条初始状态的全新请求（便于不同调度策略复用完全一致的到达队列）。"""
        return Request(
            request_id=self.request_id,
            prompt_len=self.prompt_len,
            max_new_tokens=self.max_new_tokens,
            arrival_step=self.arrival_step,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepRecord:
    """单个调度轮次（step）的结构化日志记录。"""

    step_id: int
    phase: StepPhase
    computed_before: dict[str, int]
    scheduled_tokens: dict[str, int]
    total_scheduled_tokens: int
    budget_left: int
    admitted_requests: list[str] = field(default_factory=list)
    emitted_tokens: list[str] = field(default_factory=list)
    finished_requests: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SimulationSummary:
    """完整到达队列仿真汇总统计（严格以 step 为时间单位）。"""

    policy: SchedulePolicy
    token_budget: int
    max_num_seqs: int
    total_steps: int
    first_token_steps: dict[str, int | None]
    finish_steps: dict[str, int | None]
    max_output_gaps: dict[str, int]
    finish_reasons: dict[str, FinishReason]
    avg_budget_utilization: float
    steps: list[StepRecord]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "token_budget": self.token_budget,
            "max_num_seqs": self.max_num_seqs,
            "total_steps": self.total_steps,
            "first_token_steps": dict(self.first_token_steps),
            "finish_steps": dict(self.finish_steps),
            "max_output_gaps": dict(self.max_output_gaps),
            "finish_reasons": dict(self.finish_reasons),
            "avg_budget_utilization": self.avg_budget_utilization,
            "steps": [s.to_dict() for s in self.steps],
        }


def generate_arrival_queue(
    specs: Sequence[tuple[str, int, int, int]],
) -> list[Request]:
    """根据 `(request_id, prompt_len, max_new_tokens, arrival_step)` 规格列表构造到达队列。"""
    reqs = [
        Request(
            request_id=rid,
            prompt_len=int(prompt_len),
            max_new_tokens=int(max_new_tokens),
            arrival_step=int(arrival_step),
        )
        for rid, prompt_len, max_new_tokens, arrival_step in specs
    ]
    reqs.sort(key=lambda r: r.arrival_step)
    return reqs


def make_golden_arrival_queue() -> list[Request]:
    """规划题 06 黄金手算例到达队列：A(6->3 @ t0), B(2->2 @ t1)。"""
    return generate_arrival_queue(
        [
            ("A", 6, 3, 0),
            ("B", 2, 2, 1),
        ]
    )


def make_hol_blocking_arrival_queue() -> list[Request]:
    """长短请求队头阻塞对照队列：A(4->4 @ t0) 进入 Decode 后，长请求 B(8->2 @ t1) 到达。"""
    return generate_arrival_queue(
        [
            ("A", 4, 4, 0),
            ("B", 8, 2, 1),
        ]
    )


# ---------------------------------------------------------------------------
# 核心 TODO：双策略（分阶段基线 vs V1 统一 token 预算）调度器
# ---------------------------------------------------------------------------


class TokenBudgetScheduler:
    """支持 `staged`（分阶段基线）与 `unified`（V1 统一 token 预算）的调度器。

    工程底座已提供状态容器与入队接口：
    - `self.token_budget`: 单步全局 token 上限 (`>= 1`)；
    - `self.max_num_seqs`: 同时处于 `RUNNING` 状态的请求数上限 (`>= 1`)；
    - `self.policy`: `"staged"` 或 `"unified"`；
    - `self.waiting`: 等待接纳队列（FCFS 顺序）；
    - `self.running`: 运行中队列（FCFS 顺序）；
    - `self.finished`: 已结束或已取消请求字典 `{request_id: Request}`；
    - `self.all_requests`: 全部注册请求字典 `{request_id: Request}`；
    - `self.step_id`: 当前步号（从 `0` 开始，每完成一次 `update` 后自增 `1`）；
    - `self.history`: 历史 `StepRecord` 列表。
    """

    def __init__(
        self,
        *,
        token_budget: int,
        max_num_seqs: int = 8,
        policy: SchedulePolicy = "unified",
    ) -> None:
        if token_budget < 1:
            raise ValueError(f"token_budget must be >= 1, got {token_budget}")
        if max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be >= 1, got {max_num_seqs}")
        if policy not in ("staged", "unified"):
            raise ValueError(f"Unsupported policy: {policy!r}; expected 'staged' or 'unified'")

        self.token_budget = int(token_budget)
        self.max_num_seqs = int(max_num_seqs)
        self.policy: SchedulePolicy = policy

        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: dict[str, Request] = {}
        self.all_requests: dict[str, Request] = {}
        self.step_id: int = 0
        self.history: list[StepRecord] = []

    def add_request(self, req: Request) -> None:
        """将新到达请求加入 `waiting` 队列（校验 `request_id` 唯一）。"""
        if req.request_id in self.all_requests:
            raise ValueError(f"Duplicate request_id: {req.request_id!r}")
        req.status = "WAITING"
        self.all_requests[req.request_id] = req
        self.waiting.append(req)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> StepRecord:
        """按当前 `self.policy` 与全局 `self.token_budget` 生成本轮调度决策。

        契约与输入/输出：
        - 无入参，基于当前 `self.running`、`self.waiting`、`self.token_budget`、`self.max_num_seqs` 决策。
        - 返回 `StepRecord`（此时尚未推进 `num_computed_tokens` 与 `step_id`，待 `update()` 执行）：
          - `step_id`: 当前 `self.step_id`；
          - `phase`: `"prefill"` / `"decode"` / `"mixed"` / `"idle"`；
          - `computed_before`: 本步所有被调度请求在推进前的 `num_computed_tokens` 快照；
          - `scheduled_tokens`: `{request_id: tokens > 0}`，仅包含本步实际分得 token 的请求；
          - `total_scheduled_tokens`: `sum(scheduled_tokens.values())`；
          - `budget_left`: `self.token_budget - total_scheduled_tokens`；
          - `admitted_requests`: 本步从 `waiting` 新接纳进入 `running` 的 `request_id` 列表。

        必须满足的策略语义与不变量：
        1. 预算与并发硬守恒：
           - `0 <= total_scheduled_tokens <= self.token_budget`；
           - `budget_left == self.token_budget - total_scheduled_tokens >= 0`；
           - `len(self.running) <= self.max_num_seqs`。
        2. 策略 ① `policy == "unified"`（vLLM V1 统一 token 预算，FCFS）：
           - 优先按 FCFS 顺序为 `self.running` 中所有请求分配 token（Decode 请求每条需 `1` token，
             未完成 Prefill 的请求最多分得 `min(remaining_prefill_tokens, budget_left)`）；
           - 随后在 `budget_left > 0` 且 `len(self.running) < self.max_num_seqs` 时，
             按 FCFS 顺序从 `self.waiting` 接纳新请求进入 `self.running`（状态置为 `"RUNNING"`），
             并支持 Prefill 切块（最多分得 `min(remaining_prefill_tokens, budget_left)`）；
           - 当同一轮同时包含 Prefill 请求与 Decode 请求时，`phase` 标为 `"mixed"`；
             仅含 Prefill 标 `"prefill"`，仅含 Decode 标 `"decode"`，无调度请求标 `"idle"`。
        3. 策略 ② `policy == "staged"`（分阶段基线，单步严格禁止 Prefill 与 Decode 混排）：
           - 优先判断本步是否需要执行 `"prefill"` 阶段：若 `self.running` 中存在尚未完成 Prefill 的请求，
             或 `self.waiting` 非空且 `len(self.running) < self.max_num_seqs`，则本步仅执行 `"prefill"` 阶段
             （仅调度 Prefill 请求并按预算切块，绝不调度任何已进入 Decode 的请求）；
           - 否则若 `self.running` 中存在 Decode 请求，本步仅执行 `"decode"` 阶段（按 FCFS 每条分配 `1` token，
             不接纳新请求、不做 Prefill）；
           - 若无任何可调度请求，`phase` 为 `"idle"`。
        4. 关键边界坑点：
           - 绝不可给单条请求分配超过其 `next_needed_tokens` 或剩余预算的 token；
           - 绝不可在 `budget_left == 0` 时把 `waiting` 请求接纳进 `running` 却分配 `0` token；
           - 验收标准见 `实习规划.md` 题 06 与 `tests/test_scheduler.py`。
           - 上游参考：`vllm/v1/core/sched/scheduler.py` (`Scheduler.schedule`)。
        """
        raise NotImplementedError(
            "TODO(Q06-SCHED-1): Implement staged vs unified token-budget scheduling decision"
        )

    def update(self, step_record: StepRecord) -> StepRecord:
        """按本轮 `step_record` 推进请求计算进度、判定首 token / 输出产出与完成释放。

        契约与输入/输出：
        - `step_record`: 由同一轮 `schedule()` 返回的 `StepRecord`。
        - 原地推进各被调度请求状态、更新 `step_record.emitted_tokens` 与 `step_record.finished_requests`，
          将该记录追加至 `self.history`，并将 `self.step_id` 加 `1` 后返回 `step_record`。

        必须满足的状态机不变量与边界坑点：
        1. 计算进度推进：对 `step_record.scheduled_tokens` 中的每条请求，
           `req.num_computed_tokens += n_tokens`。
        2. Chunked Prefill 产出红线：
           - 若该请求推进前尚未完成 Prefill（`computed_before < req.prompt_len`）：
             - 当推进后仍满足 `req.num_computed_tokens < req.prompt_len`（中间分块），**绝不产出 token**；
             - 当推进后恰好达到 `req.num_computed_tokens == req.prompt_len`（末块完成），
               **产出第 1 个输出 token**（`num_output_tokens += 1`，记录 `first_token_step = step_record.step_id`，
               追加至 `req.output_steps` 与 `step_record.emitted_tokens`）。
           - 若该请求推进前已完成 Prefill（处于 Decode 阶段），本步每调度 `1` token 即产出 `1` 个新 token
             （`num_output_tokens += 1`，追加至 `req.output_steps` 与 `step_record.emitted_tokens`）。
        3. 完成与立即释放槽位：
           - 若 `req.num_output_tokens >= req.max_new_tokens`，立即将 `req.status = "FINISHED"`、
             `req.finish_reason = "length"`、`req.finish_step = step_record.step_id`，
             将其从 `self.running` 移除并移入 `self.finished`，同时写入 `step_record.finished_requests`；
           - 保证下一轮 `schedule()` 可以立即使用释放出的并发槽位补入新请求。
        4. `step_record.step_id` 必须与当前 `self.step_id` 匹配（不匹配抛 `ValueError`）；
           处理完成后将 `step_record` 写入 `self.history` 并递增 `self.step_id += 1`。
        5. 验收标准见 `实习规划.md` 题 06 与 `tests/test_scheduler.py`；
           上游参考：`vllm/v1/core/sched/scheduler.py` (`Scheduler.update_from_output`)。
        """
        raise NotImplementedError(
            "TODO(Q06-SCHED-2): Advance request states, emit tokens on final prefill chunk/decode, and free finished slots"
        )

    def cancel(self, request_id: str) -> bool:
        """取消指定 `WAITING` 或 `RUNNING` 请求并立即释放其槽位。

        契约与输入/输出：
        - `request_id`: 目标请求 ID。
        - 返回 `bool`：若成功取消一条未结束请求返回 `True`；若请求不存在、已完成或已取消则返回 `False`。

        必须满足的不变量：
        1. 若请求在 `self.waiting` 或 `self.running` 中，立即将其移除；
        2. 将 `req.status = "CANCELLED"`、`req.finish_reason = "cancelled"`、`req.finish_step = self.step_id`，
           并存入 `self.finished`；
        3. 幂等性：重复调用 `cancel(request_id)` 必须返回 `False` 且不修改已记录的 `finish_reason` 或 `finish_step`；
        4. 已取消请求在后续 `schedule()` 中绝不可再次被调度。
        """
        raise NotImplementedError(
            "TODO(Q06-SCHED-3): Cancel waiting/running request idempotently and release its slot"
        )


# ---------------------------------------------------------------------------
# 仿真驱动与 CLI 导出外壳（AI 完整实现）
# ---------------------------------------------------------------------------


def run_simulation(
    arrivals: Sequence[Request],
    *,
    token_budget: int,
    max_num_seqs: int = 8,
    policy: SchedulePolicy = "unified",
    cancel_events: Mapping[int, Sequence[str]] | None = None,
    max_steps: int = 10_000,
) -> SimulationSummary:
    """在统一到达队列上完整运行指定调度策略并返回统计摘要。"""
    scheduler = TokenBudgetScheduler(
        token_budget=token_budget,
        max_num_seqs=max_num_seqs,
        policy=policy,
    )
    pending = sorted((r.clone_fresh() for r in arrivals), key=lambda r: r.arrival_step)
    pending_idx = 0
    cancel_map = {int(k): list(v) for k, v in (cancel_events or {}).items()}

    while pending_idx < len(pending) or scheduler.has_unfinished_requests():
        if scheduler.step_id >= max_steps:
            raise RuntimeError(f"Simulation exceeded max_steps={max_steps}; possible scheduler stall.")

        cur_step = scheduler.step_id
        while pending_idx < len(pending) and pending[pending_idx].arrival_step <= cur_step:
            scheduler.add_request(pending[pending_idx])
            pending_idx += 1

        for rid in cancel_map.get(cur_step, ()):
            scheduler.cancel(rid)

        if not scheduler.has_unfinished_requests() and pending_idx >= len(pending):
            break

        rec = scheduler.schedule()
        scheduler.update(rec)

    active_steps = [s for s in scheduler.history if s.total_scheduled_tokens > 0]
    avg_util = (
        sum(s.total_scheduled_tokens / token_budget for s in active_steps) / len(active_steps)
        if active_steps
        else 0.0
    )

    ordered_ids = [r.request_id for r in arrivals]
    return SimulationSummary(
        policy=policy,
        token_budget=token_budget,
        max_num_seqs=max_num_seqs,
        total_steps=len(scheduler.history),
        first_token_steps={rid: scheduler.all_requests[rid].first_token_step for rid in ordered_ids},
        finish_steps={rid: scheduler.all_requests[rid].finish_step for rid in ordered_ids},
        max_output_gaps={rid: scheduler.all_requests[rid].max_output_gap for rid in ordered_ids},
        finish_reasons={rid: scheduler.all_requests[rid].finish_reason for rid in ordered_ids},
        avg_budget_utilization=avg_util,
        steps=list(scheduler.history),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Q06 Staged vs Unified token-budget scheduler simulator.")
    parser.add_argument("--budget", type=int, default=4, help="Global token budget per step.")
    parser.add_argument("--max-num-seqs", type=int, default=8, help="Maximum concurrent running requests.")
    parser.add_argument("--out", type=Path, default=Path("results/raw/06"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    scenarios = {
        "golden_a6_b2": make_golden_arrival_queue(),
        "hol_blocking_a4_b8": make_hol_blocking_arrival_queue(),
    }
    report: dict[str, Any] = {}
    step_rows: list[dict[str, Any]] = []
    for name, queue in scenarios.items():
        report[name] = {}
        for policy in ("staged", "unified"):
            summary = run_simulation(
                queue,
                token_budget=args.budget,
                max_num_seqs=args.max_num_seqs,
                policy=policy,
            )
            report[name][policy] = summary.to_dict()
            for st in summary.steps:
                step_rows.append({"scenario": name, "policy": policy, **st.to_dict()})

    json_path = write_json(args.out / "schedule_sim.json", report)
    jsonl_path = write_jsonl(args.out / "schedule_steps.jsonl", step_rows)
    write_manifest(
        args.out,
        run_id="q06_scheduler_sim",
        experiment="q06_scheduler_comparison",
        command=[sys.executable, *sys.argv],
        config={"token_budget": args.budget, "max_num_seqs": args.max_num_seqs},
        artifacts={"summary_json": str(json_path), "steps_jsonl": str(jsonl_path)},
    )
    print(f"[scheduler] Saved -> {json_path} & {jsonl_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
