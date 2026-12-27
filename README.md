# dsh-ollama-memory

[![npm](https://img.shields.io/npm/v/@haichongck/dsh-ollama-memory.svg)](https://www.npmjs.com/package/@haichongck/dsh-ollama-memory)
[![listed in awesome-dsh-plugins](https://img.shields.io/badge/awesome--dsh--plugins-listed-2f6bff)](https://github.com/dshworks/awesome-dsh-plugins)
[![verified against dsh 0.3.0-rc.4](https://img.shields.io/badge/verified%20against-0.3.0--rc.4-22c55e)](https://github.com/dshworks/awesome-dsh-plugins/blob/main/data/plugins.json)
[![license](https://img.shields.io/badge/license-MIT-64748b)](LICENSE)

[中文](#中文) · [English](#english)

## 中文

给 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)（dsh）加**跨会话长期记忆**的插件，全程本地、不联网：

**两层结构**

| 层 | 载体 | 特点 |
|---|---|---|
| 核心记忆 | `~/.dsh/ollama-memory/memory.md` | 称呼、偏好等必须每轮在场的事实，自动注入系统提示；有字节上限，超限拒写并告警 |
| 向量库 | `~/.dsh/ollama-memory/memory.db`（SQLite） | 项目约定、决定、踩坑、进度；用本机 Ollama 嵌入模型向量化，按需语义检索 |

**检索（v1.4 P0）**：混合检索，但**词法锚点优先、向量降级为候选**。

- 词法命中率达到 `lexicalMinScore`（默认 0.4）的条目是锚点层，永远排在纯向量候选之前；
- 只有词法没有强命中时，才用库内两两余弦的背景均值/方差计算向量的 z-score，并要求 top1-top2 余弦有足够间隔（`vectorMinZ` / `vectorMinMargin`）；
- 没有达到门槛时返回空结果并标 `abstained: true`，不再硬凑 Top-K；
- 词法切词去停用词、英文按完整词边界匹配、`tags` 命中权重略高于正文。

排序分 = 余弦相似度 × 时间衰减（约束 10 年 / 决定 2 年 / 笔记 180 天 / 进度 120 天）+ 0.25×词法命中，再乘命中热度（log 抑制正反馈）；结果按相似度 0.92 去重；向量以 float32 BLOB 存储（比 JSON 文本小 3 倍），活库走进程内索引，2000 条时单次检索约 20–50 ms。本地 25 条正例 + 7 条无关负例回归：MRR@5 0.791、Top-1 0.72、Recall@5 0.92、无关查询 7/7 拒答（自建小型评测集，结果随库变化）。

**记忆治理**

- 结构化类别：`note / constraint / decision / artifact / progress`
- 存入去重：与既有最高余弦 ≥ 阈值（默认 0.95）视为同一件事，不重复存
- 作废取代：`memory_supersede` 用新条目取代旧条目，旧条目退出检索但可查
- 容量治理：活跃条目超上限自动归档最旧的
- 产物过时检测：记忆内容里的文件路径被改动/删除时，检索结果标注 `stale`

**指令文件体积哨兵（v1.2）**

盯住三份「每轮都注入」的指令文件，超预算只告警、不擅自改写（压缩需要语义判断，得由模型来做）：

| 文件 | 默认上限 |
|---|---|
| `~/.dsh/AGENTS.md`（全局） | 4096 B |
| `<工作区>/AGENTS.md` | 1024 B |
| 核心记忆 `memory.md` | 2048 B |

平时系统提示里**什么都不多出来**（前缀稳定、不破坏缓存）；一旦超限，每轮都会出现告警段，提示先蒸馏再写回。另有 `memory_budget` 工具可随时查字节数/余量，以及一个每 15 分钟复查的离线哨兵（状态变化时记一条日志）。

**工具面**：`memory_save / memory_search / memory_list / memory_supersede / memory_delete / memory_core_get / memory_core_set / memory_budget`

### 依赖

- **Ollama**（本机服务，默认 `http://127.0.0.1:11434`）
- 一个已拉取的嵌入模型，默认 `qwen3-embedding:0.6b`：`ollama pull qwen3-embedding:0.6b`
- Node ≥ 22.5（内置 `node:sqlite`）

### 安装

dsh 0.2.1+：**插件 → 发现**里添加市场索引源后搜索 `dsh-ollama-memory` 安装；或手动：

```sh
dsh plugin --profile <p> add npm:dsh-ollama-memory
```

### 配置（安装后在插件卡片上直接改）

| 字段 | 默认 | 说明 |
|---|---|---|
| `ollamaUrl` | `http://127.0.0.1:11434` | Ollama 地址 |
| `embedModel` | `qwen3-embedding:0.6b` | 嵌入模型（需已 pull） |
| `dbPath` / `corePath` | `~/.dsh/ollama-memory/…` | 向量库 / 核心记忆路径 |
| `topN` | 5 | 检索默认条数 |
| `coreMaxBytes` | 2048 | 核心记忆字节上限 |
| `maxMemories` | 2000 | 活跃条目上限（超出归档最旧） |
| `dedupThreshold` | 0.95 | 存入去重余弦阈值 |
| `coreWarnRatio` | 0.8 | 核心记忆水位告警线 |
| `timeDecayDays` | 180 | 检索时间衰减半衰期（天） |
| `lexicalMinScore` | 0.4 | 词法锚点最低命中率（低于它不算强词法命中） |
| `vectorMinZ` | 1.6 | 纯向量候选的 z-score 门槛（相对库内余弦背景） |
| `vectorMinMargin` | 0.015 | 纯向量候选 top1-top2 的最小余弦间隔 |
| `globalAgentsPath` / `globalAgentsMaxBytes` | `~/.dsh/AGENTS.md` / `4096` | 全局指令文件路径与字节上限 |
| `workspaceAgentsPath` / `workspaceAgentsMaxBytes` | 留空则自动枚举工作区 / `1024` | 工作区指令文件路径与字节上限 |

Ollama 不可用时 `memory_search` 降级为本地关键词检索（结果标 `degraded: true`，同样应用词法门槛）；其他工具返回 `{ok:false, error}` 并说明原因，不影响会话本身。

已收录于 [awesome-dsh-plugins](https://github.com/dshworks/awesome-dsh-plugins) 市场索引（条目 `dsh-ollama-memory`），并在 dsh `0.3.0-rc.4` 上复验（[#322](https://github.com/dshworks/awesome-dsh-plugins/pull/322)）。

MIT License.

## English

> Listed in the [awesome-dsh-plugins](https://github.com/dshworks/awesome-dsh-plugins) registry (row `dsh-ollama-memory`, verified against dsh `0.3.0-rc.4`; registry re-check in [#322](https://github.com/dshworks/awesome-dsh-plugins/pull/322)).


Two-layer long-term memory for DeepSeek Harness, fully local: a small **core memory** file (always injected into the system prompt, byte-capped) plus a **SQLite vector store** embedded by a local Ollama model. Since v1.4, retrieval is lexical-anchor-first: rows with enough lexical hits rank ahead of vector-only candidates; vector candidates must pass a corpus-calibrated z-score and top1-top2 margin gate, otherwise `memory_search` returns `abstained: true` with no rows. Includes stopword filtering, ASCII word-boundary matching, tag weighting, save-time dedup, supersede semantics (new entry retires the old one), capacity governance (archive oldest over limit), stale-file detection, and an **instruction-file budget sentinel** that watches global/workspace `AGENTS.md` and the core memory against configurable byte caps and raises a per-turn warning only when one is exceeded. Requires Ollama with an embedding model (default `qwen3-embedding:0.6b`) and Node ≥ 22.5. All settings are editable on the plugin card after install. MIT licensed.
