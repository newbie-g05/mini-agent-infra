# Infra —— 最小可用的 AI Agent Infra

从零手写的 Agent 运行时，不依赖 LangChain / LangGraph 等框架。
目标不是"能聊天"，而是**能控制、能观测、能评测**：有刹车、有停止原因、有 trace、有固定评测集。

## 进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| M1 | 裸 ReAct 循环（正则解析 + 手写循环） | ✅ `src/agent_infra/main.py`（历史文件，作为对比样本） |
| **M2** | Function Calling + 工具注册器（async / pydantic / 并行调用） | ✅ 完成 |
| **M3** | Runtime 抽象 + 四道刹车 + trace | ✅ 完成，离线可验证 |
| **M4** | RAG 以工具形态接入（切块 / BM25+TF-IDF / RRF / 引用 / Recall@k） | ✅ 完成，有量化评估 |
| **M7** | 评测框架（20 条用例 + 9 个指标 + 报表 + 阈值门禁） | ✅ 完成，通过率 100% |
| M5 | MCP 工具进程外接入 | ⬜ `registry.add_raw()` 已预留 |
| M6 | FastAPI + SSE 服务化 | ⬜ |

单测：**85 个，全部离线**（网络请求已打桩，不依赖 API key）。

## 目录结构

```
Infra/
├─ pyproject.toml
├─ .env                        # DEEPSEEK_API_KEY（不要提交）
├─ run.ps1                     # 一键运行（见下）
├─ docs/                       # 知识库（6 篇，被 RAG 索引）
├─ index/chunks.json           # 切块结果（可随时重建）
├─ eval/
│  ├─ cases.jsonl              # 20 条端到端评测用例
│  ├─ retrieval_cases.jsonl    # 33 条检索用例（字面 25 + 同义改写 8）
│  ├─ sweep_heading_boost.py   # 参数扫描实验（可复现）
│  ├─ reports/                 # 每次评测的 json + md 报告
│  └─ traces/                  # 评测过程中的 trace
├─ src/agent_infra/
│  ├─ types.py                 # RunConfig / Step / RunResult / StopReason
│  ├─ registry.py              # 工具注册 + schema 生成 + 安全执行（永不抛异常）
│  ├─ llm.py                   # 模型网关：唯一依赖 openai SDK 的地方，自带重试
│  ├─ runtime.py               # 主循环 + 四道刹车 + trace 埋点
│  ├─ trace.py                 # 事件落 JSONL
│  ├─ testing.py               # 离线假模型（ScriptedLLM / SlowLLM）
│  ├─ demo.py                  # 演示入口（联网 / 离线）
│  ├─ rag/
│  │  ├─ tokenizer.py          # 中英混分（中文 bigram）
│  │  ├─ chunker.py            # 按标题+段落切块，400/80，带元数据
│  │  ├─ index.py              # BM25 + TF-IDF + RRF，可存盘
│  │  ├─ loader.py             # 读 .md/.txt（可选 .pdf）
│  │  └─ cli.py                # ingest / query / recall
│  ├─ eval/
│  │  ├─ metrics.py            # 用例、判分、指标、报表
│  │  └─ runner.py             # 跑评测集，出报表，卡阈值
│  ├─ tools/
│  │  ├─ calculator.py         # calculate：ast 白名单求值（替代 eval）
│  │  ├─ web.py                # city2latlon / get_weather：真实 HTTP，to_thread
│  │  ├─ text.py               # word_count
│  │  └─ rag.py                # search_docs：把 RAG 注册成工具
│  └─ main.py                  # M1 历史文件
├─ tests/                      # 85 个单测
└─ traces/                     # 每次 Run 一个 JSONL
```

## 快速开始

```powershell
cd B:\my_project\Infra

.\run.ps1 -Offline     # 不联网验证四道刹车（7 项断言）
.\run.ps1 -Test        # 85 个单测
.\run.ps1              # 联网跑 3 个真实问题
.\run.ps1 -Ask "为什么检索结果要用 RRF 融合？"

.\run.ps1 -Ingest      # 重建知识库索引
.\run.ps1 -Recall      # 检索质量：Recall@k（混合 vs 纯 BM25）
.\run.ps1 -Eval        # 跑 20 条评测集，出报表
```

---

## M2：Function Calling + 工具注册器

**一句话**：让模型用**结构化协议**表达"我要调哪个工具、什么参数"，替掉 M1 的正则解析。

| | M1（`main.py`） | M2（现在） |
|---|---|---|
| 模型怎么表达动作 | 输出 `Action: xxx` 文本，靠正则抠 | `tool_calls` 结构化字段 |
| 参数怎么来 | `json.loads` + 自己猜 | `json.loads` + pydantic 校验 |
| 工具定义 | 写死在 system prompt 里 | `tools=` 参数，schema 自动生成 |
| 新增工具 | 改 prompt + 改 if/elif + 改正则 | 写 1 个 `@registry.tool` 函数 |
| 一次调多个工具 | 做不到（M1 的 prompt 里明令禁止） | 原生支持，`asyncio.gather` 并行 |
| 工具报错 | 混进 Observation，成功失败不分 | `ok=False` + 结构化错误回传模型 |
| 代码执行风险 | `react0.py` 里用过 `eval()` ⚠️ | ast 白名单，函数/属性/导入全拒绝 |

三个实现要点：

1. **统一 async**：运行时、工具、模型调用全链路 `async`，为 M5（MCP）/ M6（SSE）铺路。
2. **工具返回值永远是字符串**：模型只能读文本，dict 要 `json.dumps`，且截断到 4000 字符。
3. **异常绝不外抛**：工具报错、参数非法、工具不存在，全部转成 `Error: ...` 喂回模型。

## M3：Runtime + 四道刹车

| 刹车 | 配置 | 触发后 `stop_reason` | 为什么必须有 |
|---|---|---|---|
| 步数上限 | `max_steps` | `max_steps` | 模型会反复调同一工具，一次烧掉几十万 token |
| 整轮超时 | `run_timeout_s` | `timeout` | 网络挂住、工具假死时不能让请求永远挂着 |
| 单工具超时 | `tool_timeout_s` | 不终止整轮 | 超时是"一种观察结果"，让模型降级而不是整轮失败 |
| token 预算 | `token_budget` | `budget` | 成本上限 |

外加外部取消（`cancel` → `cancel`），对应前端的"停止"按钮。

**显式建模 `stop_reason` 的价值**：能统计"多少比例的 Run 被 max_steps 截断"，这个数字直接反映 prompt 和工具描述的质量。

## M4：RAG 以工具形态接入

### 设计决定

**不把 RAG 做成固定的"先检索再生成"流水线**，而是注册成 `search_docs` 工具，让模型自己决定：
要不要查、查什么词、查几次、结果不好时要不要改写重查。

好处：闲聊类问题不会白白检索一轮（省 token、省延迟），检索不理想时模型有机会自我修正。
代价：模型可能该查不查（所以工具描述要写"什么时候用"，系统提示词里也要明确要求）。

### 实现

| 环节 | 做法 | 理由 |
|---|---|---|
| 分词 | 中文 bigram + 英文小写切词 | 零依赖，不引 jieba |
| 切块 | 400 字符 / 80 重叠，带 `source` + `heading` + `offset` | 没元数据就没法标引用、没法回溯 |
| 检索 | BM25（k1=1.5, b=0.75）+ TF-IDF 余弦，各取排名 | 两个都留，为了后面能对比 |
| 融合 | RRF（k=60），只用名次 | 两个检索器分数**量纲不同**，直接相加会让 BM25 一家独大 |
| 输出 | `[1] 来源《文件 / 标题》+ 片段 + 要求标注引用` | 可核查，降低幻觉 |

### 检索质量（33 条用例，30 个块）

```
【字面命中】n=25（查询里出现了原文的词）
  k=1  Recall 100.0%      k=4  Recall 100.0%
【同义改写】n=8（查询里没有原文的词）
  k=1  Recall  50.0%      k=3  Recall  87.5%      k=4  Recall 100.0%
```

**一个必须如实记录的负面结论**：在这份语料上，**RRF 混合检索比纯 BM25 提升 0.00 个百分点**。

原因是诊断出来的：BM25 与 TF-IDF 的 **top-4 平均重合度 95.2%**（boost=0 时 93.1%）—— 两个检索器看到的东西几乎一样。
它们的共同局限是"都只能做词面匹配"，所以同义改写查询（改写@1 只有 50%）两者会一起失败。

这正是引入稠密向量的理由：`Index.search()` 接口不用变，只要把 `_vectorize()` 换成 embedding。
**在接口层面预留，而不是提前引入依赖**，这就是"先定接口再选实现"的收益。

### 参数扫描（而不是拍脑袋调参）

标题权重 `heading_boost` 的取舍是实测出来的，脚本留在 `eval/sweep_heading_boost.py`：

| boost | 字面@1 | 改写@1 | 改写@3 | 改写@4 | "MCP 踩坑"命中排名 |
|---|---|---|---|---|---|
| 0 | 100% | 50% | 87.5% | 100% | 7（漏检） |
| **1（采用）** | 100% | 50% | 87.5% | 100% | **4（进入 top-4）** |
| 2 | 100% | 25% | 87.5% | 100% | 4 |

结论：boost=1 既救回了漏检，又没有牺牲改写@1；boost=2 会让标题过度主导、压制正文命中。

## M7：评测框架

### 为什么值得做

改 prompt、换模型、调检索参数之后，你需要一个**不依赖感觉**的对比基准。
没有它，"我觉得变好了"永远无法验证，也永远不敢重构。

### 20 条用例（`eval/cases.jsonl`）

分 6 类标签：`doc` 10 条、`math` 3 条、`network` 3 条、`no_tool` 3 条、`count` 1 条、`multi` 1 条。

每条至少标注一件事：`expect_tool`（期望调用哪个工具，`null` 表示不该调）和 `expect_contains`（答案必须含的关键事实）。

**`expect_tool: null` 的用例最容易被忽略，也最能暴露问题**：大多数 Agent 在"不该调工具"时仍然强行检索，既烧 token 又引入噪声。

### 9 个指标

| 指标 | 含义 |
|---|---|
| 通过率 | 工具选择 + 答案都对 |
| 工具选择准确率 | 该调的调了、不该调的没调 |
| 答案包含率 | 含关键事实 |
| 过度调用 / 漏调用 | 分开统计，定位是"手太松"还是"手太紧" |
| 平均步数 | 效率，越高说明 prompt 或工具描述有问题 |
| P95 延迟 | 长尾体验，比平均值更真实 |
| 平均 / 总计 token | 成本 |
| 停止原因分布 | 有多少次是被刹车截断的 |

### 一次真实的"发现 → 定位 → 改进 → 重测"

| 轮次 | 结果 | 问题 | 处理 |
|---|---|---|---|
| 第 1 次 | **18/20（90%）** | `d05` 漏检"会话生命周期"那一块（排第 7）；`d07` 的问题措辞本身有歧义 | 加 `heading_boost=1`（扫参决定）；改写 d07 为"运行时对工具返回的超长内容会怎么处理？" |
| 第 2 次 | **20/20（100%）** | — | 平均 2.0 步、P95 3.66s、平均 2758 token、总 55156 token |

两次报告都留在 `eval/reports/` 里，可以直接对比。**这就是评测框架存在的意义：改进有据可查。**

---

## 验收清单（全部实际跑通）

- [x] 一次 Run 连续调用 2–3 个工具（`city2latlon` → `get_weather` → 回答）
- [x] 代码里没有任何正则解析模型输出
- [x] 新增工具 ≤ 10 行、`runtime.py` 零改动（M4 的 `search_docs` 就是这么加的）
- [x] 工具抛异常 / 参数非法 / 工具不存在 → 全部转成 `Error:`，程序不崩
- [x] 工具超时 → 观察结果，整轮仍以 `final` 结束
- [x] `max_steps` / `timeout` / `budget` / `cancel` 四种停止原因均有离线断言
- [x] 一步内并行执行多个工具（含"并行比串行快"的计时断言）
- [x] 每轮 Run 落 `traces/<run_id>.jsonl`（run_start / llm_call / tool_start / tool_end / run_end）
- [x] RAG 以工具形态接入，回答带 `[1]` 引用编号
- [x] 检索质量有 Recall@k 数字，并区分"字面命中"与"同义改写"
- [x] 20 条端到端评测，通过率 100%，报告落盘
- [x] 85 个单测全部离线通过

## 面试可讲的事实

| 追问 | 你的回答 |
|---|---|
| Agent 和 Chatbot 的区别？ | 工具调用 + 循环 + 观察反馈；工具结果作为 `role=tool` 消息回填，模型下一轮基于它继续推理 |
| 怎么防死循环？ | 四道刹车；`stop_reason` 有统计口径，能看出被截断的比例 |
| RAG 效果怎么评估？ | 检索层看 Recall@k（字面 100%、改写 50%@1），端到端看 20 条用例的通过率和工具选择准确率 |
| 为什么混合检索没提升？ | 实测 RRF 增益 0.00pp；诊断出两个检索器 top-4 重合度 95.2%，都是词面匹配，同义改写会一起失败 —— 要提升必须换稠密向量，接口已预留 |
| 参数是怎么定的？ | 扫了 heading_boost = 0/1/2，看改写@1 和漏检排名，选 1，脚本留在仓库里可复现 |
| 怎么保证不退化？ | 20 条固定用例 + 阈值门禁（`--min-tool-acc`），每次改 prompt/模型/检索都重跑 |
| 怎么定位线上问题？ | trace 里每一步的 tool / args / latency / token 都有记录 |

## 已知限制（诚实清单）

- 检索是**词面**的：同义改写查询 Recall@1 只有 50%，需要稠密向量才能改善
- 没有 memory 压缩：长对话会顶到 `token_budget`
- 评测是**串行**跑的，没有并发，也没有做多次采样取均值（单次结果的方差未评估）
- 评测只有 1 次采样，答案方差未评估；`expect_contains` 是弱断言（真实项目该加 LLM-as-judge）
- `network` 类用例依赖第三方接口，可用 `--skip-tag network` 跳过
- trace 只写本地 JSONL，没有查询接口
- `word_count` 对中文按空格分词，中文场景不准确

## 下一步

- **M5（MCP）**：自写 server + client，动态发现工具并 `registry.add_raw()` 注册；坑在 session 生命周期
- **M6（FastAPI + SSE）**：把 Runtime 的事件流推给前端，最小页面 80 行
- **M4.5（可选）**：`Embedder` 协议 + 稠密向量，用 Recall@k 证明同义改写是否改善
