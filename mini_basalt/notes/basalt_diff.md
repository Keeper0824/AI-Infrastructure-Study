# Basalt 上游机制 vs Mini-Basalt 个人原型对照表（Basalt Diff）

> 对应 `实习规划.md` 2.4 节与题 16（面试“哪些是你自己写的，哪些复用了上游”核心凭据）。  
> 上游参考提交：[`jesdga95/basalt@a8d15db1`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/include/basalt/core/expert_cache.hpp)

## 1 上游源码精读锚点

- 缓存槽位与映射：[`expert_cache.hpp`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/include/basalt/core/expert_cache.hpp) · [`expert_cache.cpp`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/src/core/expert_cache.cpp)
- 分层缺失服务：[`expert_tier.hpp`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/include/basalt/core/expert_tier.hpp) · [`expert_tier.cpp`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/src/core/expert_tier.cpp)
- 换入/换出排序：[`tier_rank.hpp`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/src/models/qwen4exp/serve/tier_rank.hpp) · [`tiers.cpp`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/src/models/qwen4exp/serve/tiers.cpp) · [`adaptive.md`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/docs/configuration/adaptive.md)
- 上游边界单测：[`expert_tier_test.cpp`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/tests/core/expert_tier_test.cpp) · [`tier_rank_test.cpp`](https://github.com/jesdga95/basalt/blob/a8d15db1d8030df9289c6cb172ff39b097d87747/tests/models/qwen4exp/serve/tier_rank_test.cpp)

## 2 三栏差异对照表（待题 16 精读后填写）

| 设计维度 | 上游 Basalt 机制 (`a8d15db1`) | Mini-Basalt 保留范围 | 个人自研假设与取舍边界 |
|---|---|---|---|
| **专家放在哪** (`(layer, expert) -> slot`) | _待填写：谁持有数据、何时可读、何时可覆写_ | 只读 CPU pinned 正本 + GPU 固定常驻槽 + 2 临时槽 | 无 D2H 写回，不自研量化权重格式 |
| **缺失怎么服务** (`lookup / await_reads / promote`) | _待填写：CPU 算 vs 拷贝分支_ | 仅做 H2D 到 GPU 槽/临时槽 + GPU 计算 | 不做 CPU 侧专家算子与分布式通信 |
| **怎么选换入/换出** (`SwapRanker / adapt`) | _待填写：全局 vs 按层、衰减、上限_ | `0 槽 / 全驻留 / Static / LRU` 基线 | 题 21 迁移成本净收益公式（EWMA + H2D 实测校准 + 最短驻留 + 每窗换入上限） |
| **双流与并发保护** | _待填写_ | `copy_ready` / `compute_done` 双向 CUDA Event + `generation` + `pins` | 题 20 单卡双流重叠与 1000 次乱序回归 |
| **容量弹性与故障断言** | _待填写：shrink/grow/分段测试_ | 6 类故障注入拦截 + 100 轮零泄漏；可选题 22 弹性逻辑回放 | 严格区分逻辑预算回放与物理显存池分段复用 |

## 3 从上游单测改写的边界反例记录（待题 16 填写）

1. 来自 `expert_tier_test.cpp` 的反例：_待填写_ → 对应本地测试 `tests/test_oracle.py::...`
2. 来自 `tier_rank_test.cpp` 的反例：_待填写_ → 对应本地测试 `tests/test_cpp_diff.py::...`
