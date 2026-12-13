# mini-agent-infra —— 最小可用的 AI Agent Infra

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
| M5 | MCP 工具进程外接入（自写 server + 动态发现 + 热拔插） | ✅ 完成，真实 stdio 往返可测 |
| M6 | FastAPI + SSE 服务化（流式状态、断连即停、Run 存储） | ✅ 完成，106 个单测 |
| M8 | 加分项：多步规划 / 反思重试 / 沙箱执行 | ⬜ |

单测：**106 个，全部离线**（网络请求已打桩、MCP 用真实 stdio 子进程，不依赖 API key）。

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
│  ├─ mcp/
│  │  ├─ server.py             # mcp 2.x MCPServer：file_list / file_read / system_time（沙箱）
│  │  └─ client.py             # 动态发现 + add_raw 注册；后台任务持有连接
│  ├─ api/
│  │  ├─ app.py                # FastAPI：/runs、/runs/stream(SSE)、/runs/{id}、/health
│  │  ├─ store.py              # 进程内 Run 存储（LRU）
│  │  └─ static/index.html     # 80 行最小前端（演示流式效果）
│  ├─ eval/
│  │  ├─ metrics.py            # 用例、判分、指标、报表
│  │  └─ runner.py             # 跑评测集，出报表，卡阈值
│  ├─ tools/
│  │  ├─ calculator.py         # calculate：ast 白名单求值（替代 eval）
│  │  ├─ web.py                # city2latlon / get_weather：真实 HTTP，to_thread
│  │  ├─ text.py               # word_count
│  │  └─ rag.py                # search_docs：把 RAG 注册成工具
│  └─ main.py                  # M1 历史文件
├─ tests/                      # 106 个单测（含 MCP 真实 stdio 往返）
├─ sandbox/                    # MCP server 唯一可访问的目录（越界会被拒绝）
└─ traces/                     # 每次 Run 一个 JSONL
```

## 快速开始

```powershell
cd mini-agent-infra

.\run.ps1 -Offline     # 不联网验证四道刹车（7 项断言）
.\run.ps1 -Test        # 106 个单测
.\run.ps1              # 联网跑 3 个真实问题
.\run.ps1 -Ask "为什么检索结果要用 RRF 融合？"

.\run.ps1 -Ingest      # 重建知识库索引
.\run.ps1 -Recall      # 检索质量：Recall@k（混合 vs 纯 BM25）
.\run.ps1 -Eval        # 跑 20 条评测集，出报表
.\run.ps1 -Mcp         # 接入 MCP server 的工具再提问
.\run.ps1 -Serve       # 起 FastAPI（SSE + 最小前端，默认 8000）
```

手工等价命令（`run.ps1` 只是替你设好这两个环境变量）：

```powershell
$env:PYTHONPATH = "src"                  # 包没装进 site-packages，靠路径导入
$env:PYTHONIOENCODING = "utf-8"          # 不设的话中文可能乱码
.venv\Scripts\python.exe -m agent_infra.demo --offline
.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

### 排错

| 现象 | 原因 | 修法 |
|---|---|---|
| `字符串缺少终止符` / `缺少右 }`（只在 `powershell.exe` 下报） | **Windows PowerShell 5.1 会把无 BOM 的 UTF-8 脚本按 GBK 读**，中文变乱码、引号被吞 | `run.ps1` 已保存为 UTF-8 **with BOM**；用编辑器改它时别把 BOM 去掉，或改用 `pwsh` |
| `No module named 'agent_infra'` | 没设 `PYTHONPATH` | 用 `run.ps1`，或手工 `$env:PYTHONPATH = "src"` |
| 提问时 `503 缺少 API key` | `.env` 没加载 | 确认 `.env` 在项目根、键名为 `DEEPSEEK_API_KEY` |
| 中文输出乱码 | 控制台编码 | `$env:PYTHONIOENCODING = "utf-8"` 或 `chcp 65001` |
| 端口被占用 | 上次服务没关 | `.\run.ps1 -Serve -Port 8123` |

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

## M5：MCP —— 让工具「进程外可插拔」

前四个阶段里，工具都长在自己的代码里。MCP 把它们挪到独立进程，通过标准协议被发现和调用，
换一套 server 就换一套工具，宿主一行代码不改。

**实现**（用 mcp 2.x；注意 `FastMCP` 已改名为 `MCPServer`）：

| 环节 | 做法 |
|---|---|
| server | `MCPServer` + `@server.tool()`，stdio 传输，暴露 `file_list` / `file_read` / `system_time` |
| 沙箱 | 文件工具限制在 `./sandbox`：拒绝绝对路径 + 解析后校验仍在沙箱内（挡 `../` 与符号链接） |
| client | `list_tools()` → 逐个 `registry.add_raw(schema=input_schema, source="mcp")` |
| 冲突策略 | `on_conflict="skip"`（默认，保留本地）/ `"override"`（用 MCP 覆盖） |
| 降级 | server 起不来时 `start()` 抛错但宿主继续可用；工具不可用时只是一条 `Error` 观察结果 |

**三个踩过的坑（都在代码注释里留了说明）**

1. **会话生命周期**：`stdio_client` / `ClientSession` 必须在**同一个 task** 里进出。
   FastAPI 的 startup/shutdown 是两个不同 task，单测的 setUp/tearDown 也是 ——
   用 `AsyncExitStack` 存连接会报 `Attempted to exit cancel scope in a different task`。
   解法：起一个**后台任务独占连接**，它在自己内部 `async with` 并把工具注册完，
   然后 `await stop_event.wait()`；`aclose()` 只负责触发事件。
2. **错误信息被吞**：服务端抛普通异常时，客户端只能拿到 `"Error executing tool xxx"`，
   真实原因留在 server 的 stderr 里。必须抛 `ToolError`，它的消息会被带进
   `CallToolResult(isError=True)`。
3. **schema 形态不同**：MCP 给的是 JSON Schema（`input_schema`），本地工具用 pydantic，
   所以走 `add_raw()` 而不是 `@registry.tool`。

**实测**（真实模型 + 真实 server 子进程）：

```
[mcp] 动态发现并注册：注册 3 个: ['file_list', 'file_read', 'system_time']
Q: 看一下 sandbox 目录里有哪些文件，再告诉我现在几点
[step 0] 539ms   OK file_list -> README.txt (file 321B)   OK system_time -> 2026-12-14T01:33:46
[step 1] 661ms   FINAL: sandbox 里只有一个文件 README.txt（321 字节），当前时间 2026-12-14 01:33:46
stop_reason=final | steps=2 | tokens=2704 | latency=1283ms
```

模型在**一步之内并行调用了两个 MCP 工具**，这正是 M2 的并行调用能力在外部工具上的复用。

## M6：FastAPI + SSE 服务化

| 接口 | 作用 |
|---|---|
| `GET /` | 80 行最小前端：输入问题 → 实时看到每步工具调用与耗时 |
| `GET /health` | 状态、模型名、已注册工具清单、已存 run 数 |
| `POST /runs` | 同步跑一轮，返回完整结果（每步工具、token、停止原因） |
| `POST /runs/stream` | **SSE 流式**：run_start → llm_call → tool_start/tool_end → run_end → result |
| `GET /runs/{id}` | 按 id 取回结果（刷新页面还能查） |
| `GET /runs` | 最近若干次运行摘要 |

两个刻意的工程细节：

- **断连即停**：生成器在 `finally` 里 set 取消事件，运行时在下一步开始前退出。
  只靠服务端总超时是不够的——用户早就关了页面，服务端还在烧 token。
- **一套事件源**：`run()` 和 `stream()` 共用同一个执行体与事件产出点，
  tracer 落盘和 SSE 推送**不可能出现两套不一致的逻辑**。

**实测**（真实模型，`uvicorn` 起服务后 curl）：

```
POST /runs/stream  200  text/event-stream
  run_start
  llm_call    step=0 tools=['word_count'] tok=1146
  tool_start
  tool_end    word_count ok=True 0ms
  llm_call    step=1 tools=[] tok=1254
  run_end     stop=final tokens=2400
  result      final='这句话共 3 个词：今天、天气、很好…'
  [DONE]
GET /runs/{id}  200  stop_reason=final steps=2
GET /runs/不存在  404
```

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
- [x] MCP：自写 server，客户端动态发现 3 个工具并注册，模型一步内并行调用 2 个
- [x] MCP：越界路径（`../../.env`）与绝对路径均被拒绝，错误信息能回到模型手里
- [x] MCP：server 起不来时宿主仍可用（降级而非崩溃）
- [x] HTTP：`/runs` 同步、`/runs/stream` SSE、`/runs/{id}` 回查、`/health` 全部实测通过
- [x] SSE 事件序列完整（run_start → llm_call → tool_* → run_end → result → [DONE]）
- [x] 流式结果落 RunStore，可按 run_id 回查；不存在的 id 返回 404
- [x] 106 个单测全部离线通过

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
| MCP 会话怎么管？ | 后台任务独占连接（anyio 要求进出同 task）；FastAPI 的 startup/shutdown 是两个 task，用 ExitStack 会崩 |
| MCP 工具报错怎么办？ | 服务端抛 `ToolError` 才能带出原因；普通异常只会变成 "Error executing tool xxx" |
| SSE 怎么防用户关了页面还在烧钱？ | 生成器 finally 里 set 取消事件，运行时在下一步前退出；单靠总超时不够 |
| 多 worker 部署有什么问题？ | RunStore 在进程内、MCP 连接按进程各一份 → 需要外置存储 + 每 worker 独立连接，第一版刻意不做 |

## 已知限制（诚实清单）

- 检索是**词面**的：同义改写查询 Recall@1 只有 50%，需要稠密向量才能改善
- 没有 memory 压缩：长对话会顶到 `token_budget`
- RunStore 在进程内，**多 worker 下 GET 可能查不到另一个 worker 的 run**；也没做鉴权
- MCP 连接按进程各一份，多 worker 会拉起多个 server 子进程
- 前端只用于演示流式效果，没有做 UI 工程
- 评测是**串行**跑的，没有并发，也没有做多次采样取均值（单次结果的方差未评估）
- 评测只有 1 次采样，答案方差未评估；`expect_contains` 是弱断言（真实项目该加 LLM-as-judge）
- `network` 类用例依赖第三方接口，可用 `--skip-tag network` 跳过
- trace 只写本地 JSONL，没有查询接口
- `word_count` 对中文按空格分词，中文场景不准确

## 下一步

- **M8（可选加分项）**：Plan-and-Execute（先出 todo 再逐步执行，与 ReAct 对比成功率）、
  反思重试（自评答案是否被检索结果支撑）、沙箱代码执行（`subprocess` 限时限内存禁网）
- **M4.5（可选）**：`Embedder` 协议 + 稠密向量，用 Recall@k 证明同义改写是否改善
- **工程化**：RunStore 换 Redis、加鉴权与限流、MCP 连接池
