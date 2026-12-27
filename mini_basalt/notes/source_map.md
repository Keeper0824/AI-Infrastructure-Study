# 上游源码与本机符号映射笔记（Source Map）

> 对应 `实习规划.md` 2.4 节与题 05 / 06 / 07 / 08 / 11 / 14 / 15 / 16。  
> 以本机实际安装版本（见 `env/versions.json`）为准；若本机文件路径或符号名与参考 commit 存在差异，在“本机等价符号”列中如实注明。

## 1 上游参考快照

| 上游仓库 | 参考 Commit | 关键入口文件 | 第一遍阅读聚焦问题 |
|---|---|---|---|
| [vLLM V1](https://github.com/vllm-project/vllm/blob/f5f31fa185807b8d4d1c323e0dac5e8f6bdc299e/vllm/v1/engine/core.py) | `f5f31fa1` | `vllm/v1/engine/core.py` | 一次调度如何组装为 GPU 输入，采样结果如何回写到请求状态？ |
| [Transformers (GraniteMoE)](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/granitemoe/modeling_granitemoe.py) | `228fb459` | `src/transformers/models/granitemoe/modeling_granitemoe.py` | GraniteMoE 的 Router、专家权重张量排布与 Top-8 加权归并怎么写？ |
| [Basalt](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/include/basalt/core/expert_cache.hpp) | `a8d15db1` | `include/basalt/core/expert_cache.hpp` | `(layer, expert) -> slot` 如何映射，何时允许淘汰、换入与缩容？ |
| [Granite 3.0 1B-A400M Config](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/blob/d91cbed802d85eb1b32374623331f6ab2b37403a/config.json) | `d91cbed8` | `config.json` | 层数、专家数、Top-K、投影维度、KV 头数与最大上下文长度的权威数值 |

## 2 本机快速检索命令

```bash
rg -n 'class EngineCore|def step_with_batch_queue|class SchedulerOutput|def allocate_slots' vllm/v1
rg -n 'class GraniteMoeMoE|select_experts\(|class RoutedExpertsCapturer' vllm/model_executor
rg -n 'ExpertCache::(admit|fill_slot|shrink|grow)|Engine::adapt|class SwapRanker' include src
```

## 3 vLLM V1 核心调用链映射（待题 05～08 填写）

| 阶段职责 | 上游参考符号 (`f5f31fa1`) | 本机安装路径与等价符号 (`__file__` + 行号) | 关键状态与输入/输出字段 |
|---|---|---|---|
| 前端提交 | `LLM.generate` / `LLMEngine.add_request` | _待填写_ | _待填写_ |
| 引擎核心步进 | `EngineCore.step` / `step_with_batch_queue` | _待填写_ | _待填写_ |
| 统一预算调度 | `Scheduler.schedule` / `update_from_output` | _待填写_ | _待填写_ |
| Paged KV 分配 | `KVCacheManager.allocate_slots` / `BlockPool` | _待填写_ | _待填写_ |
| 前缀缓存 | `hash_block_tokens` / `get_computed_blocks` | _待填写_ | _待填写_ |
| GPU 执行准备 | `GPUModelRunner.prepare_inputs` / `execute_model` | _待填写_ | _待填写_ |
| 输出回写 | `OutputProcessor.process_outputs` | _待填写_ | _待填写_ |

## 4 GraniteMoE 与专家路由映射（待题 11 / 14 / 15 填写）

| 组件 | Transformers (`228fb459`) | vLLM 本机后端 | 权重 Shape / Dtype / 注意事项 |
|---|---|---|---|
| RMSNorm | `GraniteMoeRMSNorm` | _待填写_ | _待填写_ |
| Attention & RoPE | `GraniteMoeAttention` | _待填写_ | _待填写_ |
| Top-K Router | `GraniteMoeTopKRouter` | _待填写_ | _待填写_ |
| Experts 前向 | `GraniteMoeExperts` | _待填写_ | _待填写_ |
| 路由捕获 | N/A（forward hook） | `RoutedExpertsCapturer` | _待填写_ |

## 5 卸载与预取机制对照笔记（待题 18 填写）

- **vLLM `UVAOffloader` / `PrefetchOffloader`（模块级预取）vs Mini-Basalt（路由后专家级按需加载）**：
  - 决策时点：_待填写_
  - 搬运粒度：_待填写_
  - 可提前重叠窗口：_待填写_
