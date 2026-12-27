#!/usr/bin/env python3
"""题 05：vLLM V1 EngineCore 可开关只读探针骨架。

参考上游源码：
- vllm/v1/engine/core.py (EngineCore.step / EngineCore.step_with_batch_queue)
- vllm/v1/engine/output_processor.py
- 规划文档：实习规划.md 题 05
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from analysis.common import EventLogger

VALID_PROBE_STAGES: tuple[str, ...] = (
    "schedule",
    "execute",
    "sample",
    "update",
    "finish",
)

ENV_PROBE_ENABLED = "MINI_BASALT_V1_PROBE_ENABLED"
ENV_PROBE_EVENTS_PATH = "MINI_BASALT_V1_PROBE_EVENTS_PATH"


@dataclass
class ProbeEvent:
    """单条只读探针事件记录（落盘至 JSONL）。"""

    step_id: int
    stage: str
    request_ids: list[str]
    pid: int
    ts_ns: int
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class V1ReadOnlyProbe:
    """挂载在 vLLM V1 EngineCore 执行进程上的可开关只读探针。

    工程底座已提供：
    - 开关状态管理 (`enabled`)
    - JSONL 事件落盘 (`record`, `events`)
    - 环境变量配置工厂 (`from_env`)

    待手写核心 TODO：
    - `attach(engine_core)`：挂接只读生命周期事件采集钩子；
    - `detach()`：无残留恢复原始方法。
    """

    def __init__(
        self,
        events_path: str | Path | None = None,
        *,
        enabled: bool = True,
        overwrite: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.events_path = Path(events_path) if events_path is not None else None
        self._logger: EventLogger | None = (
            EventLogger(self.events_path, overwrite=overwrite)
            if (self.enabled and self.events_path is not None)
            else None
        )
        self._events: list[ProbeEvent] = []
        self._attached_target: Any | None = None
        self._original_methods: dict[str, Any] = {}
        self._step_counter: int = 0

    @classmethod
    def from_env(cls) -> V1ReadOnlyProbe:
        """从子进程环境变量构建探针实例（适配 V1 多进程 EngineCore 架构）。"""
        enabled_raw = os.environ.get(ENV_PROBE_ENABLED, "0").strip().lower()
        enabled = enabled_raw in {"1", "true", "yes", "on"}
        events_path = os.environ.get(ENV_PROBE_EVENTS_PATH)
        return cls(events_path=events_path, enabled=enabled)

    @property
    def is_attached(self) -> bool:
        return self._attached_target is not None

    @property
    def events(self) -> list[ProbeEvent]:
        return list(self._events)

    def record(
        self,
        stage: str,
        step_id: int,
        request_ids: Sequence[str],
        payload: Mapping[str, Any] | None = None,
    ) -> ProbeEvent | None:
        """校验并记录单条只读事件；当 enabled=False 时不记录、不写磁盘。"""
        if stage not in VALID_PROBE_STAGES:
            raise ValueError(f"Invalid probe stage {stage!r}; expected one of {VALID_PROBE_STAGES}")
        if not self.enabled:
            return None

        event = ProbeEvent(
            step_id=int(step_id),
            stage=stage,
            request_ids=[str(rid) for rid in request_ids],
            pid=os.getpid(),
            ts_ns=time.perf_counter_ns(),
            payload=dict(payload or {}),
        )
        self._events.append(event)
        if self._logger is not None:
            self._logger.emit(
                stage,
                step_id=event.step_id,
                request_ids=event.request_ids,
                pid=event.pid,
                payload=event.payload,
            )
        return event

    def attach(self, engine_core: Any) -> None:
        """将可开关只读探针挂载到 V1 EngineCore 实例上。

        契约与输入/输出：
        - `engine_core`: vLLM V1 `EngineCore` 实例或同接口对象，典型方法/组件包括：
          `scheduler.schedule()`, `model_executor.execute_model(...)`（或 `execute_model`）,
          `scheduler.update_from_output(...)` 以及步进入口 `step()` / `step_with_batch_queue()`。
        - 挂载后，每次执行一个 engine step 须按 `request_id` 与递增 `step_id` 采集并记录：
          `schedule` -> `execute` -> `sample` -> `update` ->（请求结束时）`finish` 事件。

        必须满足的不变量：
        1. 严格只读：绝不修改调度结果、模型输入、logits、采样 token ID 或请求内部状态；
           探针开启与关闭时，相同输入与贪心配置下的输出必须逐位一致。
        2. 开关有效：当 `self.enabled == False` 时，不产出任何事件且不写入 JSONL。
        3. 可恢复性：在 `self._original_methods` 保存被包装的原始属性/方法，供 `detach()` 还原；
           重复挂载同一或不同对象前须做防重入检查（如抛 `RuntimeError` 或幂等处理）。

        关键边界坑点：
        - vLLM V1 默认可能启用独立 `EngineCore` 子进程，必须确认探针实际挂载在执行步进的进程
          （事件字段 `pid` 应等于 `EngineCore` 所在进程 PID）。
        - 兼容单步 `step()` 与带队列 `step_with_batch_queue()` 两种入口；单步内可能存在多个并发
          `request_id` 或 0 个完成请求（仅在请求实际结束时发出 `finish`）。
        - 验收标准：见 `实习规划.md` 题 05 与 `tests/test_smoke_v1.py`。
        - 上游参考：`vllm/v1/engine/core.py`, `vllm/v1/engine/output_processor.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q05-PROBE-1): Attach read-only EngineCore probe capturing "
        #     "schedule/execute/sample/update/finish events by (request_id, step_id)"
        # )
        if self._attached_target is not None:
            raise RuntimeError("Probe is already attached to an EngineCore instance.")
        
        self._attached_target = engine_core
        self._original_methods= {
            "schedule": (engine_core.scheduler,"schedule", engine_core.scheduler.schedule),
            "execute": (engine_core.model_executor, "execute_model", engine_core.model_executor.execute_model),
            "update": (engine_core.scheduler, "update_from_output", engine_core.scheduler.update_from_output),
        }   
        setattr(engine_core.scheduler, "schedule", self._wrap_schedule(engine_core.scheduler.schedule))
        setattr(engine_core.model_executor, "execute_model", self._wrap_execute(engine_core.model_executor
.execute_model))
        setattr(engine_core.scheduler, "update_from_output", self._wrap_update(engine_core.scheduler.update_from_output))

    def _wrap_schedule(self, original_schedule):
        def wrapped_schedule(*args, **kwargs):
            sched_out = original_schedule(*args, **kwargs)
            schedule = getattr(sched_out, "num_scheduled_tokens", None) or {}
            if schedule:
                request_ids = list(schedule.keys())
                self.record(stage="schedule", step_id=self._step_counter, payload={"num_scheduled_tokens": schedule}, request_ids=request_ids)
            return sched_out
        return wrapped_schedule

    def _wrap_execute(self, original_execute):
        def wrapped_execute(*args, **kwargs):
            sched_out = args[0] if args else kwargs.get("sched_out")
            schedule = getattr(sched_out, "num_scheduled_tokens", None) or {}
            request_ids = list(schedule.keys())
            self.record(stage="execute", step_id=self._step_counter, request_ids=request_ids)
            result = original_execute(*args, **kwargs)
            sampled=getattr(result, "sampled_token_ids", None)
            if sampled:
                self.record(stage="sample", step_id=self._step_counter, request_ids=request_ids, payload={"sampled_token_ids": sampled})
            return result
        return wrapped_execute

    def _wrap_update(self, original_update):
        def wrapped_update(*args, **kwargs):
            sched_out = args[0] if args else kwargs.get("sched_out")
            schedule = getattr(sched_out, "num_scheduled_tokens", None) or {}
            request_ids = list(schedule.keys())
            self.record(stage="update", step_id=self._step_counter, request_ids=request_ids)
            result = original_update(*args, **kwargs)
            updated=getattr(result, "finished_req_ids", None)
            if updated:
                self.record(stage="finish", step_id=self._step_counter, request_ids=list(updated))
            self._step_counter += 1
            return result
        return wrapped_update

    def detach(self) -> None:
        """卸载探针并无残留还原 `engine_core` 上的全部原始方法。

        契约与不变量：
        - 若当前未挂载（`self._attached_target is None`），应作为安全空操作直接返回。
        - 卸载后原对象方法恢复为挂载前的原始可调用对象，`self.is_attached` 变为 `False`；
          后续调用 `engine_core.step()` 不再产生新的探针事件。
        - 验收标准：见 `tests/test_smoke_v1.py`。
        """
        # raise NotImplementedError(
        #     "TODO(Q05-PROBE-2): Detach probe and restore original EngineCore callables"
        # )
        if self._attached_target is None:
            return
        for (obj, method_name, original_method) in self._original_methods.values():
            setattr(obj, method_name, original_method)
        self._attached_target = None
        self._original_methods.clear()
