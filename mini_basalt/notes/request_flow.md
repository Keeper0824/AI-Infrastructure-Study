# vLLM V1 真实请求端到端追踪记录（Request Flow）

> 对应 `实习规划.md` 题 05 与题 06。  
> 参考上游提交：[`vllm@f5f31fa1`](https://github.com/vllm-project/vllm/blob/f5f31fa185807b8d4d1c323e0dac5e8f6bdc299e/vllm/v1/engine/core.py)

## 1 实验条件与证据锚点

- `run_id`：_待填写_
- 模型与 `revision`：`ibm-granite/granite-3.0-1b-a400m-base` (`d91cbed802d85eb1b32374623331f6ab2b37403a`)
- 输入文件与 SHA-256：_待填写_（固定 `128` 输入 token，`4` 输出 token，`temperature=0`，`ignore_eos=True`）
- 环境快照：`env/versions.json`
- 冒烟摘要：`results/raw/05/smoke.json`
- 探针日志：`results/raw/05/probe_events.jsonl`

## 2 四层模块调用图（前端 → 调度 → 执行 → 回写）

```text
[待题 05 完成后补齐本机实测调用链]
LLM.generate
  -> LLMEngine.add_request / step
    -> EngineCore (独立执行进程)
       1. schedule  (...)
       2. execute   (...)
       3. sample    (...)
       4. update    (...)
  -> OutputProcessor (...)
```

## 3 同一 `request_id` 的完整请求时序表（`128 -> 4`）

| `step_id` | 阶段 (`schedule/execute/sample/update/finish`) | `num_computed_before` | `num_scheduled_tokens` | 产出 token ID | 关键观察 |
|---:|---|---:|---:|---:|---|
| 0 | _待填写_ | _待填写_ | _待填写_ | _待填写_ | _待填写_ |

> **核心自检问答**：生成 `4` 个 token 为什么只做了 `1` 次 Prefill + `3` 次单 token 前向？  
> _待结合实测事件日志用 2～3 句话填写。_

## 4 HF vs vLLM 贪心一致性与探针零侵入验证

- HF 全量重算 vs HF `past_key_values` 增量末位 logits 最大误差：_待填写_
- HF vs vLLM 输出 token ID 对比与首处分歧（如有）：_待填写_
- 开启/关闭 `tools/probe_v1.py` 贪心输出完全一致确认：_待填写_

## 5 题 06 真机长短混排调度核对（连续 3 轮手算）

- 日志来源：`results/raw/06/schedule.jsonl`（预算档位 `512` vs `2048`）
- 连续 3 轮校验 `sum(num_scheduled_tokens.values()) == total_num_scheduled_tokens`：

| `step_id` | 活跃请求与各自 `num_scheduled_tokens` | 手算求和 | 日志 `total_num_scheduled_tokens` | 进入/退出请求标注 |
|---:|---|---:|---:|---|
| _待填写_ | _待填写_ | _待填写_ | _待填写_ | _待填写_ |
