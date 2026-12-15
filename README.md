# AIHT2027 课题 3.2 · Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器

魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）方向三「推理经济性」课题 3.2 的参赛仓库。

- 赛事主页：https://modelscope.cn/active/AIHT2027
- Mentor：Zhangheng Huang（SGLang Maintainer，SGLang KV Cache 负责人）、Yichi Zhang（RadixArk MTS，SGLang Maintainer）
- 课题原文要点：整理 AgentX Weka 多轮会话轨迹，构建回放器和纯 CPU 的 KV 缓存仿真器，对比不同缓存策略下的仿真命中率与 SGLang 实测值。

## 当前状态（2026-12-14 立项）

- [x] 离线仿真器原型已跑通：合成轨迹生成、JSONL 回放、四种逐出策略对比，14 个单元测试全过。
- [x] 合成轨迹基线已实测（下文表格），结果存 `results/benchmark.json`。
- [ ] 真实 AgentX Weka 轨迹未接入：获取途径待向 Mentor 确认，这是当前最大阻塞，见 `RESEARCH.md`。
- [ ] 仿真与 SGLang 实测的校准未做：需要 GPU 推理环境跑同一份轨迹。

## 快速开始

只依赖 Python 标准库（本机验证用 Python 3.14），不需要虚拟环境、不需要 GPU。

```bash
# 跑单元测试（预期输出: Ran 14 tests ... OK）
python3 -m unittest discover -s tests -v

# 跑基准：合成轨迹上对比四种策略，终端打印表格并存 results/benchmark.json，
# 同时把合成轨迹存到 data/synthetic_trace.jsonl
python3 scripts/run_benchmark.py

# 回放一份已存的 JSONL 轨迹（格式见下文），不再生成合成轨迹
python3 scripts/run_benchmark.py --trace data/synthetic_trace.jsonl --capacities 128 256 512
```

## 方法

把一次请求抽象成一串 KV 块（块粒度仿真），块命中缓存表示不用重算，未命中表示要重算。

- 轨迹格式：一行一条请求，字段 `session_id`、`turn_index`、`prompt_blocks`。
  块 id 的冒号前缀表示归属：`shared:...` 是所有会话共享的系统前缀，
  `session-N:...` 是归属该会话的块。真实轨迹接入时由适配层按此格式写入。
- 合成轨迹（无真实数据时的替代品）：每轮 prompt = 共享前缀 + 会话前缀 + 之前各轮的新块 + 本轮新块，
  贴近多轮 Agent 对话只追加不改写的形态；会话按轮交错排列，模拟多会话并发。
- 四种逐出策略：`lru`（最久未访问优先逐出）、`fifo`（先入先出）、
  `lfu`（访问次数最少优先逐出）、`session_aware`（优先逐出其他会话的块，保护当前会话和共享块）。
- 明确的边界：当前请求正在用的块不参与逐出；当前请求比缓存容量还大时，装不下的块不入缓存。

## 合成轨迹基线结果（实测，2026-12-14）

轨迹：20 会话 × 8 轮、交错排列、种子 2027，共 160 轮、8159 个 prompt 块（每轮去重后）。数字由 `results/benchmark.json` 原样抄录，复跑命令见上。

| 容量（块） | lru | fifo | lfu | session_aware |
| --- | --- | --- | --- | --- |
| 128 | 0.3118 | 0.3118 | 0.3118 | 0.3118 |
| 256 | 0.3118 | 0.3118 | 0.3118 | 0.3118 |
| 512 | 0.3916 | 0.5129 | 0.6284 | 0.3916 |

如实解读，不吹：

1. 容量 128/256 时四种策略命中率完全相同。原因是小容量下每轮新块插入很快把缓存打满，
   逐出对象基本由访问顺序决定，不同策略挑中的是同一批块。
2. 容量 512 时 LFU 命中率最高（0.6284），其次 FIFO（0.5129）。
3. 本仓原假设 `session_aware` 能赢 LRU，在这条合成交错轨迹上不成立（与 LRU 完全相同）。
   原因要比“刚访问过”更具体：在本仓合成 prompt 里，当前会话的全部历史块都在本轮 prompt 中，
   所以它们先被排除在受害候选之外（本轮块不参与逐出），`session_aware` 的保护档没有额外候选可保护，
   两者自然挑中同一批受害块。`session_aware` 只有在当前会话存在“已缓存但不在当轮 prompt 中”的块
   （分支、上下文截断、工具输出块未进 prompt）时才可能与 LRU 分化，手工判别场景已在测试中覆盖；
   真实 AgentX 轨迹是否有这种形态仍是待验证问题，见 `RESEARCH.md`。

## 验收判据

完成定义是能跑的命令加数字，不是文档写了就算数：

- [x] `python3 -m unittest discover -s tests -v` 输出 `OK`（14 个测试）。
- [x] `python3 scripts/run_benchmark.py` 输出对比表且 `results/benchmark.json` 生成。
- [ ] 真实轨迹回放：拿到 AgentX Weka 轨迹后用同一命令 `--trace <文件>` 跑通并存档结果。
- [ ] 仿真与实测校准：同一轨迹在 SGLang 上跑，命中率/TTFT 与仿真对比，差异写进结论。

## 仓库结构

```
src/kv_cache_simulator.py   仿真器本体：轨迹生成、存读、四种逐出策略
scripts/run_benchmark.py    基准入口：生成或回放轨迹，跑对比表并存结果
tests/                      单元测试（标准库 unittest）
data/synthetic_trace.jsonl  合成轨迹样本（生成器输出，可直接回放）
results/benchmark.json      基准实测数字
RESEARCH.md                 研究问题、数据与算力需求、里程碑、风险
```

## 赛程时间（官网公布）

- 报名截止：2027 年 1 月 10 日 18:00（北京时间），滚动初筛。
- 立项实战：初筛通过后至 2027 年 3 月上旬，期间与 Mentor 推进，并在魔搭社区与 GitHub 提交最终代码、模型/数据集、demo、复现说明、实验结果。

## 来源说明

- 课题、Mentor、赛程均来自赛事主页 https://modelscope.cn/active/AIHT2027（2026-12-14 读取）。
- 立项时用 GitHub 搜索找过现成的 KV cache 仿真器参考，搜索超时未取到结果。
  本仓为原创标准库实现，没有复制外部代码；后续若引用上游实现会在此登记。

## 许可证

MIT，见 `LICENSE`。
