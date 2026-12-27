# Agent Memory Engine

[![CI](https://github.com/ljftwq-dev/agent-memory-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ljftwq-dev/agent-memory-engine/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-memory-engine-ljf.svg)](https://pypi.org/project/agent-memory-engine-ljf/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

English version: [README.md](README.md)

![Agent Memory Engine 架构](docs/images/architecture.png)

_架构总览——完整说明见 [docs/architecture.md](docs/architecture.md)。_

![Dashboard](docs/images/screenshots/dashboard.png)

_Web 仪表盘——召回查询、浏览最近记忆、查看多 agent 实时会话。_

一个为编程 agent（opencode / claude-code / 任何能讲 HTTP 的 agent）设计的**长期记忆引擎**。让 agent 跨重启“记住”过去的会话：每个新回合自动**召回**相关历史，每个完成的回合自动**存入**一条新记忆。

> **为什么？** 编程 agent 会"失忆"——每个新会话都从零开始，过去的决策、修复、约定全没了。这个引擎给它们廉价、持久的记忆：每个回合自动召回相关历史，每个完成的回合自动存入一条新记忆。
>
> 灵感来自上交大的 [MemRL 论文](https://arxiv.org/abs/2601.03192)，做了一个工程取舍：借鉴它的**两阶段检索 + 门控**，放弃完整 RL（对话没有干净的奖励信号——见 [design.md](docs/design.md)）。

> **重度自用（dogfooded），不是玩具 demo。** 作者的日常生产环境已积累 **3,300+ 条真实记忆**、**140+ 个 agent 会话**、连续 **4.5 个月**多 agent 实战。本设计的难点——近重复合并、"语义锚"短查询、会话隔离——全部来自这批真实负载的打磨，而非纸上谈兵。

---

## 为什么不同（对比 Mem0 / Zep）

大多数记忆层只做**纯语义召回**——最近邻结果直接塞进 prompt。本引擎不一样：

| 特性 | 带来的价值 |
|---|---|
| **两阶段检索 + 门控** | 宽网 KNN 召回（15 条）→ 丢弃纯噪声 → 用 `score = α·strength + (1-α)·sim` 重排 → 取 top-k。**不再把“语义相邻但无用”的垃圾塞进你的 prompt。** |
| **混合召回（vector + BM25）** | 向量 KNN 抓语义匹配 + FTS5 BM25 抓关键词匹配，用 RRF（倒数秩融合）合并。能捞回纯向量路径漏掉的关键词命中。用 `AME_HYBRID_ENABLE=0` 关闭。 |
| **交叉编码器重排（可选）** | 混合融合之后，用一个 cross-encoder（bge-reranker-v2-m3）对 `(query, candidate)` 对重新打分——经典的两阶段 IR 模式（廉价宽召回 → 精确重排）。默认关闭；模型没加载会优雅跳过。用 `AME_RERANKER_ENABLE=1` 开启。 |
| **多 agent 协同** | 各会话注册自己当前的任务，兄弟会话通过 `GET /sessions/active` 看到“谁在干什么”。一个先做完的 agent 能直接接手兄弟会话的未竟工作，省去你写交接文档。 |
| **LLM 摘要** | 可选地在 embedding 之前把每个回合浓缩成一句语义话（比原始对话检索效果更好）。没配 LLM 时自动回退到原文。 |
| **艾宾浩斯衰减** | 经常被召回的记忆衰减更慢（每次召回 `τ *= 1.5`，可用 `AME_TAU_MAX_DAYS` 设上限），长期不用的自然淡出。用进废退，不需要 RL 训练。 |
| **单个 SQLite 文件** | 结构化数据 + 向量索引都在一个 `.db` 里。不需要单独的向量服务器、不跑额外进程——直接拷文件即可。 |
| **agent 与 LLM 无关** | 纯 HTTP。默认 embedder 是 BGE-m3（本地、免费）；LLM 摘要支持任何 OpenAI 兼容端点（GLM / OpenAI / Ollama）。 |

---

## 基准测试

在 40 条编程 agent 记忆 + 24 个手工标注查询（分级相关性）上的检索质量消融实验。衰减已中和，数字反映纯检索/重排质量。完整方法见 [`benchmark/README.md`](benchmark/README.md)。

| 配置 | nDCG@5 | Recall@5 |
|---|---|---|
| 纯向量 | 0.842 | 0.875 |
| 混合（vector + BM25，RRF） | 0.868 | 0.896 |
| **混合 + cross-encoder 重排** | **0.927** | **0.979** |

每一步都值回票价：

| 步骤 | nDCG@5 提升 | Recall@5 提升 |
|---|---|---|
| +混合（RRF 融合） | +0.026 | +0.021 |
| +重排器（cross-encoder） | +0.059 | +0.083 |

cross-encoder 是最大的单步收益——联合阅读 `(query, candidate)` 比分开编码更准，正如 IR 理论预测的那样。

这个基准没有说明的东西：40 条记忆、24 个手工标注查询，是作者自己标注的单一数据集上的小样本，几个百分点的差异当噪声看；需要真实模型，所以不在 CI 里跑；只衡量排序质量，不衡量延迟。重排器的分数是批内相对分（见[已知局限](#已知局限)）。

_2026-07-28 复现（BGE-m3 + bge-reranker-v2-m3）。自己跑：`python benchmark/run_benchmark.py`。_

---

## 快速开始

> **在线 demo（免安装）：** https://ljftwq-dev.github.io/agent-memory-engine/demo/
> 在浏览器里跑 `all-MiniLM-L6-v2` —— 真实语义召回演示数据。

**从 PyPI 安装：**
```bash
pip install agent-memory-engine-ljf
```

**从源码安装：**
```bash
git clone https://github.com/ljftwq-dev/agent-memory-engine
cd agent-memory-engine
pip install -e ".[all]"        # 核心 + 真实 embedding + 开发依赖
cp .env.example .env           # 按需调整（默认值开箱即用）

python -m engine.server        # 启动 HTTP 服务（默认端口 :8765）
```

**Windows 一行安装**（PowerShell）：
```powershell
irm https://raw.githubusercontent.com/ljftwq-dev/agent-memory-engine/main/install.ps1 | iex
```

引擎有两种工作模式：

- **没装 embedding 模型** → 自动哈希兜底（确定性、可复现、*无真实语义*）。适合试 API，召回质量不行。想要真实语义就装 `[embed]` 扩展（BGE-m3）。这种状态下存进去的记忆会一直带着哈希向量；等真模型装好后，`python -m engine.reembed` 能把它们列出来（服务启动时也会打印数量），加 `--fix` 重新嵌入。
- **装了 BGE-m3** → 完整的多语言语义 embedding。

任何 agent 都通过 HTTP 和它对话：

```
GET  /health                 服务状态
GET  /metrics                使用量计数（可观测性）
GET  /recall?q=&k=3          两阶段语义召回（核心）
GET  /recent?k=5             最近 k 条记忆（按时间）
GET  /search?q=              关键词 LIKE 匹配
GET  /letters?n=3            最近的信，按时间正序
GET  /engram/lookup?q=       概念目录查询（"关于 X 我们知道什么"）
GET  /engrams?n=10           概念目录总览，置信度高的在前
GET  /bootstrap              冷启动包（信 + 目录 + 错误教训 + 会话）
GET  /sessions/active        其他 agent 当前在做什么
GET  /social/fan             一张粉丝卡（?platform=&uid=）
GET  /social/fans            粉丝卡列表，好感高的在前
GET  /social/mood            当前情绪 + 最近的情绪事件
POST /remember               存一条记忆 {topic, summary, raw?, kind?}
POST /forget                 跑一次艾宾浩斯衰减 {purge?, threshold?}
POST /letter/write           追加一封写给未来自己的信
POST /engram/upsert          登记/刷新一个概念
POST /session/register       登记一个会话 {session_id, task}
POST /session/heartbeat      刷新会话心跳 {session_id, progress?, task?}
POST /session/finish         标记会话完成 {session_id, result?}
POST /social/fan             新建/更新一张粉丝卡
POST /social/mood            设置情绪 {label, valence?, arousal?}
```

调门槛/池子大小/衰减参数时，看看使用量趋势：

```bash
curl -s http://127.0.0.1:8765/metrics
# {"ok": true, "memories_total": 412, "recalls_served": 89,
#  "avg_results_per_recall": 2.7, "remembers": 64, "remember_merges": 9,
#  "forgets": 12, "last_forget_purged": 3, "embed_mode": "...", ...}
```

（计数器是进程级的——服务重启后归零。）

### 安全

服务默认只绑 `127.0.0.1`——不开端口外网就摸不到。一旦要进一步暴露
（Docker 发布到非回环地址、反代、共享主机），请打开 Bearer Token 鉴权：

```bash
export AME_API_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
python -m engine.server
curl -s -H "Authorization: Bearer $AME_API_TOKEN" http://127.0.0.1:8765/recall?q=test
```

设置了 `AME_API_TOKEN` 后，所有端点都要求 `Authorization: Bearer` 头——
唯独 `/health` 和 `/metrics` 保持开放，健康检查不受影响。

MCP 代理（`agent-memory-mcp`）是另一个进程：要在它的 `env` 里传入同一个
`AME_API_TOKEN`，它才会带上这个头。不传的话每个工具都会返回
`engine HTTP server answered 401 Unauthorized`。

这个 token 是什么、不是什么：一个共享的静态密钥，以明文头发送。在
localhost 上这足够了；它**不是**按用户区分的，而且这里的 HTTP 没有 TLS——
超出本机范围的访问应放在 TLS 反向代理或隧道后面。MCP 代理走 stdio，根本
不带 `Authorization`：它的安全边界就是启动它的进程（你的 IDE）。绑定非回环
地址又没设 token 时，启动会打印警告。

### 只读模式

`python -m engine.server --read-only` 对所有 POST 端点返回 403，并且原本带写副作用的
GET 端点（`/recall` 刷新 strength/τ、`/engram/lookup` 与 `/bootstrap` 累加命中计数）
变成纯读——适合做面板，或在另一个进程持有数据库时开一个只读的查看端口。

### 并发模型

一个服务进程独占数据库文件。进程内每次写操作只拿一次进程内锁，并且**在锁内提交**：
写者排队，读者（多线程）不会被写者阻塞；连接使用 WAL 模式。

5 秒 `busy_timeout` 只兜得住来自其他进程的**短时**争用：各个 CLI
（`python -m engine.remember`、`engine.forget` 等）是独立进程，写的时候没有这把锁。
如果服务端恰好持有数据库超过 5 秒，这时落下的 CLI 写入会报 `database is locked`——
数据不会损坏，重试即可。不要在同一个文件上跑两个服务。MCP 代理**不是**第二个写者：
它是 stdio→HTTP 代理，从不打开数据库。

想要 LLM 摘要？在 `.env` 里设 `AME_LLM_BASE_URL` + `AME_LLM_API_KEY`（任何 OpenAI 兼容端点）。留空就是一个纯检索引擎——照样完全可用。

### 设备健康（GPU 与静默 CPU 降级）

`GET /health` 返回 `embed_device` —— 嵌入模型实际落在的设备：

| `embed_device` | 含义 | 处置 |
|---|---|---|
| `cuda` | 正常——GPU 快速路径（recall 约 0.1 秒） | 无 |
| `cpu` | 降级——装载时 CUDA 不可用 | 系统热身后重启服务 |
| `null` 且 `embed_mode: hash-fallback` | 模型彻底没装上 | 查日志、修模型路径 |

加载器显式钉 device，落到 CPU 时打醒目 `WARNING`——降级在日志和 `/health` 里都看得见，不再是无声变慢。装载中途 CUDA 失败会显式重试一次 CPU："慢而活着"好过"死"。

**Windows 自启提示**：把服务注册为登录任务时，加约 2 分钟触发延迟——登录瞬间启动会和 GPU 驱动竞态，这是 CPU 降级（或 CUDA 上下文损坏）最常见的原因。

灌点演示数据试试：

```bash
python examples/seed_demo.py
python -m engine.recall "vector search" -k 3
```

---

## 仓库结构

```
agent-memory-engine/
├── engine/            核心引擎
│   ├── config.py      .env / 环境变量加载（无硬编码路径）
│   ├── db.py          SQLite + sqlite-vec schema、FTS5 索引、会话、备份
│   ├── embed.py       BGE-m3 embedder + 确定性哈希兜底
│   ├── bm25.py        纯 Python BM25（仅当 SQLite 没有 FTS5 时用）
│   ├── tokenize.py    ASCII + 中文分词（jieba 可选）
│   ├── recall.py      混合检索 + 门控 + 艾宾浩斯重排（核心）
│   ├── reranker.py    可选的 cross-encoder 精确重排
│   ├── remember.py    存储 + 可选 LLM 摘要 + 去重合并 + 记忆类型
│   ├── forget.py      艾宾浩斯衰减循环（夜间 cron）
│   ├── reembed.py     找出并修复哈希兜底期间存入的记忆
│   ├── letters.py     只追加的信箱（写给未来自己）
│   ├── engram.py      概念级目录（engram 层）
│   ├── consolidate.py 夜间聚类、重定型、蒸馏
│   ├── bootstrap.py   冷启动包
│   ├── social.py      粉丝卡 + 持久情绪（人格 agent）
│   ├── server.py      标准库 HTTP 服务 + 网页面板
│   └── mcp_server.py  stdio MCP 代理（转到 HTTP 服务）
├── benchmark/         数据集 + 指标 + run_benchmark.py
├── examples/          opencode 插件、Claude Code / Cursor MCP 配置、seed_demo.py
├── tests/             pytest 测试（哈希兜底 embedder、临时 DB）
└── docs/              architecture.md、design.md、图片、在线 demo
```

_（有一个测试保证这份清单和 `engine/` 里的模块一致。）_

---

## 设计原理（一段话讲清）

**问题**：纯语义匹配会造成*上下文污染*——“语义相近” ≠ “有用”，于是把相邻的垃圾铲进 prompt。
**解法（宽进严出）**：
1. **门控只杀纯噪声**（distance > threshold）。混合模式下 BM25 命中可绕过门控。
2. **融合 + 重排决定相关性**：混合模式下相关性 = RRF 融合后的 vector + BM25 排名；否则 `sim = 1 - distance`。如果开了 cross-encoder 重排，用它精确的 `(query, candidate)` 分数替换该相关性。最终 `score = α·strength + (1-α)·相关性`，取 top-k。
3. **`strength` 是轻量级 Utility**：艾宾浩斯 `exp(-Δt/τ)`，每次召回 `τ *= 1.5`（默认无上限，`AME_TAU_MAX_DAYS` 可设上限）。常被召回的记忆保持强健。这替代了 MemRL 的 Q 值，且不需要奖励数据。
4. **不上完整 RL**：对话没有干净的奖励信号；编一个代理奖励带来的噪声比 Q 值本身还大。

完整论述：[`docs/design.md`](docs/design.md)。

---

## 已知局限

- **重排器分数是相对的。** 开启 cross-encoder 后，原始分数在每一批候选内做 min-max 归一化，批内最佳恒为 1.0——哪怕整批都不相关。挡噪声靠的是距离门控，重排器只给活下来的排序。
- **BM25 命中绕过距离门控**（设计如此：这正是混合召回的救回机制）。查询和一个无关记忆共用一个常见词，就可能把它带进来。调低 `AME_BM25_POOL`，或设 `AME_HYBRID_ENABLE=0` 对比。
- **哈希兜底会留痕。** 模型不可用时存入的记忆带着伪随机向量；模型装好后用 `python -m engine.reembed` 找出并修复。
- **单进程、单用户。** 一个服务进程独占 DB 文件；token 是共享的（没有按用户的鉴权）；其他写者只靠 SQLite 5 秒 busy timeout 兜底（见[并发模型](#并发模型)）。
- **基准很小。** 见[基准测试](#基准测试)下面的说明。

---

## 配置（`.env`）

| 键 | 默认值 | 含义 |
|---|---|---|
| `AME_DB_PATH` | `~/.agent-memory/memory.db` | 数据库路径 |
| `AME_EMBED_MODEL` | `BAAI/bge-m3` | embedding 模型（本地免费） |
| `AME_EMBED_DIM` | `1024` | 向量维度（需与模型匹配） |
| `AME_LLM_BASE_URL` | （空 = 关闭） | OpenAI 兼容 API base |
| `AME_LLM_API_KEY` | （空） | LLM 密钥 |
| `AME_LLM_MODEL` | `glm-4-flash` | 摘要用的模型名 |
| `AME_RECALL_THRESHOLD` | `0.9` | 距离门控（越大越松） |
| `AME_RECALL_POOL` | `15` | 阶段 A 宽网召回数 |
| `AME_ALPHA` | `0.5` | 重排中 strength 的权重（0..1） |
| `AME_MIN_STRENGTH` | `0.05` | 丢弃实时强度低于此值的记忆 |
| `AME_DEDUP_THRESHOLD` | `0.45` | 存储时距离 ≤ 此值则合并进已有记忆 |
| `AME_HYBRID_ENABLE` | `1` | vector + BM25 混合召回（0 = 纯向量） |
| `AME_BM25_POOL` | `15` | 阶段 A BM25 召回数（混合模式） |
| `AME_RERANKER_ENABLE` | `0` | 融合后用 cross-encoder 精确重排（可选开启） |
| `AME_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | cross-encoder 模型（多语言） |
| `AME_RERANKER_POOL` | `0` | 重排多少条候选（0 = 全部） |
| `AME_BACKUP_ENABLE` | `1` | 定期安全快照记忆库 |
| `AME_BACKUP_INTERVAL_HOURS` | `6` | 快照频率 |
| `AME_BACKUP_KEEP` | `5` | 只保留最新的 N 份备份 |
| `AME_SESSION_TIMEOUT_HOURS` | `2` | 会话超过此时长无心跳即判为过期 |
| `AME_JIEBA_WORDS` | （空） | 逗号分隔的领域词，让 jieba 把它们当作整词（如 `机器学习,因子库`） |
| `AME_RECALL_UPDATE` | `1` | `GET /recall` 是否刷新 strength/τ，请求里 `?update=0` 可单独关闭（`0` = 召回永不强化） |
| `AME_TAU_MAX_DAYS` | `0` | τ 的上限（天）；`0` = 不设上限（历史行为） |
| `AME_CORS_ORIGIN` | （空） | `Access-Control-Allow-Origin`，给另一个源上的浏览器 UI 用；空 = 仅同源，`*` = 任意页面 |
| `AME_DEBUG_ERRORS` | `0` | `1` = 在 HTTP 500 响应体里带上 Python traceback |

---

## 测试

```bash
pip install -e ".[dev,mcp,jieba]"
pytest -q
ruff check .
```

测试跑在哈希兜底 embedder 上（不下载模型），所以快、CI 友好。只装 `.[dev]` 时 MCP 和 jieba 相关的用例会被跳过，所以 CI 里专门有一个 job 装齐全部扩展，只要有跳过就判失败。覆盖：创建、精确匹配召回、门控、去重合并、艾宾浩斯衰减、召回时强化、向量维度一致性、混合 RRF 救回/归一化、重排兜底 + mock 提升行为、记忆类型、信箱、概念目录、只读模式、bearer token 鉴权、写锁纪律（每个写路径都在持锁时提交）、各 HTTP 路由的响应形状，以及 MCP 代理。

---

## 版本

`0.x` 阶段：小版本可能改变行为——CHANGELOG 里会写明；补丁版本只修问题。改动先记在 [CHANGELOG.md](CHANGELOG.md) 的 `[Unreleased]` 段，发版时归入版本段；安全修复落在 `main` 和下一个版本里。受支持的版本：最新一版。

---

## 许可证

MIT
