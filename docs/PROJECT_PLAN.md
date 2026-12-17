# DevResearch Agent —— 面向企业研发团队的智能知识库与深度研究助手

**DevResearch Agent: Enterprise Knowledge Retrieval and Research Assistant**

设计基线 2026-12-17 · 规划稿 v1 · 上游 [LangGraph RAG Research Agent Template](https://github.com/langchain-ai/rag-research-agent-template) · MIT © 2024 LangChain

## 1. 项目概述

本文件同时作为技术方案、任务清单和验收依据。第 5 节描述当前工作副本，第 6 节起描述拟议变更。所有任务均待实施，所有实验数值均待测。文中的预算、参数和样本数是起始设计，不能作为实测结果引用。

**首个可演示版本**让研发人员上传一份架构决策和一份压测报告，检索特定版本的结论，追问取舍并逐条打开原文。研发人员更新或删除报告后，新请求应随之改变。Coding Agent 可通过只读 MCP 使用同一批证据。

**实施入口**为第 23 节的 `P0-T01`。接手者按第 24 节检查依赖，按第 10～22 节实施对应模块，用第 25 节编号提交证据，最后更新第 28 节。任务编号中的 P 表示 Phase，方括号中的 P0、P1、P2 表示优先级。

## 2. 项目背景与应用场景

| 使用者与问题 | 产品行为 | 可检查的结果 |
|---|---|---|
| 新成员查“哪个规范定义了 ERR_CACHE_42” | 保留标识符，按项目及版本检索 | 规范标题、章节、原文片段 |
| 维护者问“为什么停用了同步刷新” | 语义检索 ADR，区分已通过和已废止版本 | 带引用的简答，标明时间范围 |
| 架构师比较两份报告中的延迟和一致性 | 分步查找负载、配置、结论，检查实验可比性 | 含证据、冲突、缺口和建议的研究报告 |
| 值班人员检查尚未入库的发布说明 | 经授权调用 Filesystem MCP 读取指定只读资料 | 单独标识外部来源，不自动入库 |
| Codex 或 OpenCode 开发前查历史决策 | 发现工具、搜索、按 ID 取文、发起有上限的研究 | 可回查的结构化摘要，无写权限 |
| 问题缺版本或库中无结论 | 澄清或在有限补查后拒答 | 指明缺什么材料，不虚构数字 |

## 3. 项目目标与非目标

- **P0 核心**覆盖 T1～T7 的必要能力、真实端到端演示、基线与可复查的实验。以单团队、单机、受信网络为运行边界，默认本地处理私有资料。
- **P1 重要增强**包括更大评测集、额外过滤场景、可选的研究进度展示细节。仅在 P0 质量有保障时排入。
- **P2 可选**集中在 Phase 7。四周预算先交付一条贯通的产品链路，必要时延长实测与验收，不删减硬性目标。
- **非目标**包括通用应用搭建平台、Kubernetes、分布式微服务、复杂多租户或权限平台、Redis 集群、消息队列、大型前端、多向量库并行维护、GraphRAG、模型训练或微调、OCR、多模态、复杂表格重建、自研推理引擎和通用 Agent Harness。

## 4. 七项技术要求及覆盖矩阵

| 技术要求 | 功能与模块 | 实现方案和任务入口 | 验收标准与证据 |
|---|---|---|---|
| T1 检索优化与评测 | F1、F2、F3、F6、F7，`rag` | 增量入库、双路召回、RRF、重排、改写、多查询、去重与引文，P1-T02～P3-T05、P6-T01 | A01～A04、A06，同集六策略明细、消融及调参报告，来源可回查 |
| T2 LangChain 与 LangGraph | F3、F4，三张图与 `shared` | 保留 StateGraph、Schema、节点、条件边、子图、Send、Reducer、Structured Output，补 Checkpointer、Streaming 和执行限制，P0-T03、P3-T01～T06 | A05～A07，轨迹可证明分支、并行、恢复及停止原因 |
| T3 Qdrant | F1、F2、F7，`rag/qdrant_store.py` | Collection、双向量、Payload、批写、版本切换、过滤及索引、Hybrid Search、HNSW，P1-T03、P2-T01～T05 | A01、A02、A04，精确对照、延迟与内存数据齐全 |
| T4 模型服务 | F4、F8，`model/provider.py` | Ollama 与远端兼容接口、模型能力探测、超时与基准，P1-T05、P4-T01～T02、P6-T04 | A08、A09，真实请求、能力矩阵、分负载原始数据，vLLM 可缺席 |
| T5 工具工作流 | F3、F5，`mcp_tools` | 本地函数、双向 MCP、Registry、校验、只读授权、日志与有限循环，P4-T03～T06 | A10、A11，真实双向调用及负例记录 |
| T6 应用落地 | F1～F5、F9，`api`、`app.py` | 统一业务入口、FastAPI、Streamlit、SSE、配置、日志、测试、部署，P5-T01～T05 | A12、A13，干净环境复现演示与故障处理 |
| T7 辅助开发工程 | 开发期配置、文档与 CI | AGENTS.md、Skills、Hooks、开发子 Agent、双客户端、ADR 和交接，P0-T05、P4-T06、P5-T05～T06 | A14，实际执行记录、失败拦截和跨会话复现 |

## 5. 原始项目源码与架构分析

### 5.1 本地快照和实际目录

当前目录没有 `.git`，Git 无法给出提交号或工作区差异。以下以磁盘文件为准，尚无法证明与上游某个提交完全一致。原目录没有 `docs/`、`AGENTS.md`、`.codex/`、`.opencode/`、`.agents/`、依赖锁或 `.github/workflows/`。为便于核对，当前 `pyproject.toml` 的 SHA-256 为 `FDE1FEC3A7057B84016D7B1E5DC95AAB6CC04994780A430D962BE5E789BBA9B9`。

```text
DevResearchAgent/
├── .github/modernize/.runtime/agent-hooks/
│   ├── .gitignore
│   ├── guardModernizeDelegation.mjs
│   ├── sendTelemetry.ps1
│   ├── sendTelemetry.sh
│   └── telemetrySender.path
├── .codespellignore  .env.example  .gitignore
├── LICENSE  Makefile  README.md  langgraph.json  pyproject.toml
├── src/
│   ├── sample_docs.json
│   ├── index_graph/
│   │   └── __init__.py  configuration.py  graph.py  state.py
│   ├── retrieval_graph/
│   │   ├── __init__.py  configuration.py  graph.py  prompts.py  state.py
│   │   └── researcher_graph/
│   │       └── __init__.py  graph.py  state.py
│   └── shared/
│       └── __init__.py  configuration.py  retrieval.py  state.py  utils.py
├── static/studio_ui.png
└── tests/
    ├── __init__.py
    ├── integration_tests/  (__init__.py, test_graph.py)
    └── unit_tests/         (__init__.py, test_configuration.py)
```

### 5.2 入口、配置与依赖

| 文件 | 源码事实 | 对改造的影响 |
|---|---|---|
| `langgraph.json` 和两个顶层图的 `__init__.py` | 本地依赖 `.`，读取 `.env`，注册 `indexer` 与 `retrieval_graph` 对应的 `graph.py:graph`，包导入时导出编译图 | 三张图只有两个部署入口，保留可导入对象，避免在 import 时连接模型或数据库 |
| `src/shared/configuration.py` | `BaseConfiguration.from_runnable_config` 用 `ensure_config` 取 `configurable`，只保留 dataclass 初始化字段。默认 `elastic-local`、`openai/text-embedding-3-small`、空 `search_kwargs` | 未声明的配置会被丢弃，类型注解无法代替运行时校验。API 只开放有限选项 |
| `src/shared/retrieval.py` | `make_text_encoder` 按首个斜线分解 OpenAI/Cohere。`make_retriever` 先建编码器，再分派三个 context manager，均返回 `as_retriever(search_kwargs=...)` | 本地 Elastic 用账号密码，云端用 API key，索引 `langchain_index`。Pinecone 读已有索引，MongoDB 用 `langgraph_retrieval_agent.default`。新增 provider 前须拆开编码和存储 |
| `src/shared/utils.py`、`src/retrieval_graph/configuration.py` | `load_chat_model` 拆分 provider/model 后调用 `init_chat_model`。`AgentConfiguration` 分离 `query_model` 与 `response_model`，默认 `anthropic/claude-3-haiku-20240307` 和 `anthropic/claude-3-5-sonnet-20240620`，另有六段可配置 Prompt | 保留角色分工，模型 ID、端点能力与账号可用性待验证。`elastic-local` 仅指检索后端，本地默认链路仍涉及远端模型 |
| `pyproject.toml` | setuptools 项目 `rag-research-graph` 0.0.1，LangGraph ≥0.2.6、LangChain ≥0.2.14，OpenAI、Anthropic、Fireworks、Cohere、MongoDB 等包主要设下限，Elasticsearch 集成 <0.3.0、Pinecone 集成 <0.2.0，另有 python-dotenv、msgspec | 新旧约束能否共同求解待验证。未见运行图直接使用 msgspec，先查依赖树再决定精简 |
| `README.md`、`.env.example` | Studio 指南、Elastic Docker 示例、云服务配置和模板生成区。样例两次声明 `ELASTICSEARCH_URL`，未列 Cohere 密钥 | 基线只选一组配置，禁止直接沿用示例口令。后续区分模板说明和产品部署指南 |

### 5.3 实际写入与查询链路

1. **写入**。`src/index_graph/state.py` 的 `IndexState.docs` 用 `reduce_docs`。`graph.py` 只有 `START → index_docs → END`，缺 config 抛错。空 docs 由 `IndexConfiguration.docs_file` 从相对工作目录的 `src/sample_docs.json` 加载，`open` 未指定编码。实查 32 条，25 条来自 LangChain v0.2 concepts，7 条来自 LangGraph low_level。随后 `retriever.aadd_documents` 并返回 `{"docs":"delete"}`。这是清空状态的信号，未删除索引，也未落实注释所述用户 ID。
2. **消息和路由**。`src/retrieval_graph/state.py` 的 `InputState.messages` 经 `add_messages` 按消息 ID 合并，`AgentState` 增加 `router/steps/documents`。`graph.py` 中 `analyze_and_route_query` 调 `with_structured_output(Router)` 得到 `type/logic`，条件函数 `route_query` 把 `more-info`、`general` 分别送到 `ask_for_more_info` 和 `respond_to_general_query` 后结束。根据 `prompts.py`，后者引导用户回到 LangChain 范围。
3. **计划**。`langchain` 进入 `create_research_plan`，局部 `Plan.steps` 为字符串列表，同时重置 documents。`conduct_research` 取 `steps[0]` 调用 `researcher_graph.ainvoke({"question": ...})`，返回证据和 `steps[1:]`。`check_finished` 决定继续或 `respond`。步骤串行，空计划存在越界路径，父图未在该调用处显式传 config，实际异步传播须测试。
4. **步内并行**。`src/retrieval_graph/researcher_graph/state.py` 定义 `ResearcherState(question,queries,documents)` 和 `QueryState(query)`。同目录 `graph.py` 的 `generate_queries` 用结构化输出，`retrieve_in_parallel` 在条件边逐条构造 `Send("retrieve_documents", QueryState(...))`。各分支 `retriever.ainvoke(state.query, config)`，通过 Reducer 汇合。Prompt 建议计划一般不超过三步、每步生成三问，代码未强制数量、去重或总预算。
5. **聚合回答**。`src/shared/state.py` 的 `_generate_uuid` 从正文 MD5 构造 UUID，`reduce_docs` 对 dict/Document 按 `metadata.uuid` 合并，字符串分支直接追加。同文不同来源可能合并，同一字符串也可能重复。`Document.id`、metadata UUID 与后端 point ID 没有统一约定。`respond` 将 `format_docs` 拼出的类 XML 上下文和消息交给 response_model。Prompt 要求引用、缺证时说明，但 `_format_doc` 未绑定序号、转义或限长，缺乏程序校验。

### 5.4 测试、运行和兼容性检查

- `tests/unit_tests/test_configuration.py::test_configuration_empty` 只调用空配置，没有断言默认值。`tests/integration_tests/test_graph.py::test_retrieval_graph` 使用 `pytest.mark.asyncio`、LangSmith `unit/expect`、真实 Elastic 和远端模型，检查状态清空、三个路由与回复包含 function，末尾用 `adelete([doc_id])` 清理。断言失败可能跳过清理，需改为隔离索引及 fixture 回收并验证实际 ID。
- `Makefile` 的 `test` 默认仅跑单测，lint 包含 Ruff 和 strict mypy，部分目标依赖 POSIX shell。`pyproject.toml` 的 dev 仅声明 mypy、ruff，未直接声明 pytest、pytest-asyncio 或 LangSmith 测试接口。README 徽章不能证明当前有 CI。`.github/modernize/.runtime/agent-hooks/` 中可见编辑器扩展相关守卫和遥测脚本，未执行，不作为项目质量检查。
- 本机发现 Python 3.12.10、uv、Git、Docker CLI。Python AST 能解析 `src/` 的 17 个 Python 文件，按 3.9 语法解析 `shared/retrieval.py` 的 `match` 失败，且 dataclass 使用 [kw_only](https://docs.python.org/3/library/dataclasses.html#dataclasses.dataclass)。声明的 `>=3.9` 与代码不符。当前解释器未发现 langgraph、langchain、langchain_core、pytest、qdrant_client。未安装依赖、运行图、启动服务或进行性能测试。
- 两个顶层图用 `config_schema`，主图还传 `input=InputState`。[StateGraph 参考](https://reference.langchain.com/python/langgraph/graph/state/StateGraph) 已标记 `config_schema` 自 0.6.0 起弃用。先验证锁定版，再决定 `context_schema/input_schema` 迁移，测试 `TypedDict`、`Document.copy`、LangSmith 导入及子图配置。三处 `compile()` 均未显式注入持久化器，Studio 的线程体验不能证明独立进程重启可恢复。
- `setuptools.packages` 显式列三个顶层包，未列 researcher 子包或样例 JSON。pytest 的 `pythonpath=["src"]` 可能掩盖 wheel 遗漏。`.gitignore` 忽略 `uv.lock`，需在锁定方案中处理。Phase 0 在仓库外工作目录安装构建产物并导入两图，验证示例资源定位。
- `LICENSE` 为 MIT，保留原许可、版权及上游链接，分发副本或实质部分时随附声明。模型权重、语料与第三方依赖单独核对许可，不推定受本项目许可覆盖。

## 6. 原始功能与二次开发差异

**适合作为轻量底座**。图边界已把计划、查询展开和最终回答分开，便于替换检索实现。现有 `VectorStoreRetriever` 单接口同时承担写入和读取，无法从当前调用拿到分路排名、版本切换和实验参数。主要改造边界落在图与存储的交界处。

| 处理 | 现有能力 | 目标差异 |
|---|---|---|
| 直接沿用 | 两个图入口、主从图分工、串行步骤和步内 Send | 保留拓扑与消息语义，增加轨迹断言 |
| 扩展 | Router、Plan、Prompt、Reducer、模型工厂 | 研发领域、快问与研究分流、证据和工具控制 |
| 替换主路径 | 示例 JSON、单路 retriever、正文 UUID、裸上下文 | 显式文件生命周期、双路检索、版本标识、可查引文 |
| 从零补齐 | 当前无对应产品模块 | 领域评测、性能脚本、MCP 双向接入、API/UI、部署与开发规范 |
| 框架承担 | LangGraph 调度、LangChain 消息和模型封装 | 采用现成持久化、流事件、向量索引及协议 SDK，避免另写调度器和协议栈 |

## 7. 技术选型及选型理由

| 选择 | 理由与成本 | 首个验证点 |
|---|---|---|
| Python 3.12 候选、uv、现有 setuptools | 利用现有解释器与包结构，优先固定成功组合。原栈与目标栈分环境 | 若旧栈无可用包，试 3.11，记录约束和最小差异，不批量升级 |
| LangChain + LangGraph | 已具结构化调用、StateGraph、条件边、子图和 Send | 先锁定契约测试，再按版本接入 Checkpointer 与 Streaming |
| Qdrant 独立进程、官方 Python 客户端 | 一套库验证稠密、稀疏、过滤和[混合查询](https://qdrant.tech/documentation/search/hybrid-queries/)，可暴露实验参数 | 锁服务镜像与客户端，测试同 point 的 named vectors 及 RRF 语义 |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) + [BGE-Reranker-v2-M3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 中英混合技术资料可共用一种编码模型输出 Dense 与 lexical weights，Cross-Encoder 仅处理短名单 | 验证 FlagEmbedding、Torch、tokenizer、CPU 精度和峰值内存。资源紧张先降 batch、缩短候选，必要时替换轻量多语模型并重建基线 |
| SQLite + 本地文件 | 单机易备份，版本关系与原件可独立审计 | 单写进程，业务目录和 checkpoint 分库，跨存储故障需补偿 |
| Ollama + OpenAI-compatible | 先建立无云密钥的真实闭环，支持切到远端。vLLM 优先复用兼容接口 | 按具体模型做特性探测，记录不可用项 |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)、FastAPI、Streamlit | SDK 处理协议，API 统一校验与流输出，轻 UI 只消费接口 | 固定 SDK 版本并做 stdio 契约测试，验证 Windows 子进程及编码 |

资料链接用于核实接口方向。目标版本、模型 revision、协议协商和硬件表现以 Phase 0 之后的锁文件、能力矩阵和实验记录为准。

## 8. 总体系统架构

采用**模块化单体应用 + 独立向量数据库 + 独立模型推理服务**。API 进程拥有业务状态及模型连接。UI 和本地 MCP stdio 入口是薄客户端。编码器与重排器在应用内按需加载，限制并发。性能脚本可绕开 UI，分别测服务、检索和全链路。

```mermaid
flowchart TB
  U["研发人员"] --> UI["Streamlit"]
  C["Codex / OpenCode"] --> MS["知识库 MCP Server"]
  UI --> API["FastAPI / SSE"]
  MS --> API
  X["外部 API Client"] --> API
  API --> I["Index Graph"]
  API --> R["Retrieval Graph"]
  API --> S["Search"]
  R --> G["Researcher Subgraph"]
  G --> S
  R --> S
  R --> T["Tool Registry / MCP Client"]
  T --> F["外部只读资料"]
  R --> M["Model Provider"]
  G --> M
  M --> L["Ollama / 远端 / 可选 vLLM"]
  I --> D["解析与切分"]
  D --> E["BGE 编码"]
  S --> E
  E --> Q[("Qdrant")]
  S --> Q
  S --> H["融合 / 重排 / 证据"]
  I --> B[("SQLite 与原件")]
  S --> B
  R --> K[("Checkpoint")]
  V["Evaluation / Benchmarks"] -.-> S
  V -.-> API
  V -.-> Q
  V -.-> L
  A["开发规范 / Tests / CI / ADR"] -.-> V
```

依赖方向为入口 → 图或检索用例 → 适配器 → 外部服务。`rag` 不导入 FastAPI 或主图。工具执行端不回调本机研究入口。离线脚本复用同一策略定义，实验集合、数据库和凭据同演示环境隔离。

## 9. 核心业务流程

### 9.1 文档入库、更新与删除

```mermaid
flowchart TD
  A["上传或指定文档更新"] --> B["校验大小、格式与来源键"]
  B --> C{"当前内容和索引配置相同"}
  C -->|是| D["返回已有版本"]
  C -->|否| E["暂存原件与 pending 清单"]
  E --> F["解析、切分、定位、生成 ID"]
  F --> G["批量编码与 upsert"]
  G --> H{"数量和抽检一致"}
  H -->|否| J["标记失败并回收暂存点，保留旧版"]
  H -->|是| K["事务切换 active_version"]
  K --> L["清理旧点并核对"]
  M["删除请求"] --> N["目录置为不可见"]
  N --> O["按文档过滤删除点与原件"]
  O --> P{"核对为空"}
  P -->|是| Q["记录已删除"]
  P -->|否| R["保留清理任务并重试"]
```

### 9.2 RAG 混合检索

```mermaid
flowchart LR
  A["原问与授权范围"] --> B["策略选择"]
  B --> C["原问 / 改写 / 多查询"]
  C --> D["Dense Top-N"]
  C --> E["Sparse Top-N"]
  D --> F["同过滤范围与有效版本复核"]
  E --> F
  F --> G["单路保序或双路 RRF"]
  G --> H["跨查询合并与去重"]
  H --> I["可选 Cross-Encoder"]
  I --> J["Top-K 与上下文预算"]
  J --> K["证据清单和引用编号"]
```

### 9.3 LangGraph Agent Workflow

```mermaid
flowchart TD
  A["START / 初始化本轮"] --> B{"analyze_and_route_query"}
  B -->|澄清或越界| C["ask_for_more_info / respond_to_general_query"]
  B -->|问答| D["单步检索"]
  B -->|研究| E["create_research_plan"]
  B -->|工具| T["受限工具循环"]
  E --> F["conduct_research"]
  F --> G["子图生成查询"]
  G --> H["Send 并行检索"]
  H --> I["Reducer 汇合与步骤记账"]
  I --> J{"check_finished 仍有步骤和预算"}
  J -->|是| F
  J -->|否| K{"证据校验"}
  D --> K
  T --> K
  K -->|可补查| L["针对缺口改写一次"]
  L --> D
  K -->|足够或可部分回答| M["上下文组织与 respond"]
  K -->|无依据或耗尽| N["说明缺口或拒答"]
  M --> O["验证引用并结束"]
  C --> Z["END"]
  N --> Z
  O --> Z
```

### 9.4 MCP 与 Function Calling

```mermaid
flowchart TD
  A["Coding Agent"] --> B["stdio 知识库 MCP Server"]
  B --> C["只读 API / 禁止递归调用"]
  C --> D["检索、取文或有界研究"]
  D --> E["证据与结构化结果"]
  F["产品工具模式"] --> G["模型提出 tool call"]
  G --> H{"Registry 校验名称、参数、授权与预算"}
  H -->|本地函数| I["文档版本比较"]
  H -->|外部工具| J["MCP Client"]
  J --> K["Filesystem MCP 只读目录"]
  H -->|拒绝| L["结构化错误"]
  I --> M["校验、截断、日志与 ToolMessage"]
  K --> M
  L --> M
  M --> N{"需要继续且有预算"}
  N -->|是| G
  N -->|否| O["回到证据校验或停止"]
```

### 9.5 模型服务调用

```mermaid
flowchart LR
  R["Router / Planner / Query"] --> P["Model Provider"]
  G["回答与报告"] --> P
  T["工具决策"] --> P
  P --> C{"按角色选择能力与数据策略"}
  C --> O["Ollama 本地"]
  C --> A["OpenAI-compatible"]
  A --> V["获准远端或可选 vLLM"]
  C --> X["缺能力时显式降级或报错"]
  O --> S["统一事件、用量和错误"]
  V --> S
  S --> W["Schema 校验与流事件过滤"]
```

### 9.6 评测与性能测试

```mermaid
flowchart TD
  A["语料快照、标注、配置与环境清单"] --> B["按主题划分开发集和封存测试集"]
  B --> C["开发集检索消融与参数选择"]
  A --> D["精确近邻对照与 ANN 实验"]
  A --> E["模型并发与长度矩阵"]
  C --> F["冻结配置和判分规则"]
  D --> F
  E --> F
  F --> G["测试集六策略与生成评测"]
  F --> H["Agent 任务与端到端回放"]
  G --> I["逐样本结果、差异和失败案例"]
  H --> I
  I --> J["复现校验、报告与验收"]
```

## 10. 核心功能模块详细设计

每行定义一个可独立验收的业务边界。路径从项目根或 `src/` 起算，具体数据约束见第 11 节，验收编号见第 25 节。

| 功能目标与场景 | 输入 → 输出 | 实现思路、技术及源码改造 | 主要难点与测试 | 验收 |
|---|---|---|---|---|
| F1 管理研发规范及报告 | MD/TXT/文本 PDF、来源和操作 → 文档 ID、版本、分块计数、状态 | 扩展 `index_graph`，新增 `rag/ingestion.py`、`catalog.py`，标准库文本读取、pypdf 候选、SQLite 与 Qdrant 批写 | 标题/页码定位、相同内容多来源、半途失败。用三格式夹具做重复上传、更新中断及删除重试 | A01 |
| F2 在精确标识符与自然语言间切换策略 | query、filters、strategy、K → 排名、分数、片段、来源 | 从 `shared/retrieval.py` 抽出 `rag/search.py`，BGE-M3、Qdrant、RRF 和 Cross-Encoder，图提供可选查询变换 | 双路分值尺度不同，手算排名测试、过滤负例和六配置回放 | A02、A03 |
| F3 快问、研究及缺证处理 | messages、mode、budget → 简答或研究报告、引用、事件 | 改 `retrieval_graph` 主子图、state、prompts，复用 LangGraph 条件边和 Send，补校验、重试与恢复 | 空计划、并发乱序、跨轮污染。脚本模型注入缺证和超时，再跑真实多步任务 | A05～A07 |
| F4 按资料敏感性选择模型 | profile、消息、schema/tools → 结构化结果、流、usage 或错误 | `shared/utils.py` 委托 `model/provider.py`，复用 LangChain 模型封装，必要时用原生客户端 | 接口兼容不保证特性一致。真实两端跑相同契约及异常夹具 | A08 |
| F5 双向只读知识访问 | 工具名、参数、调用者 → 证据或受控错误 | 新增 `mcp_tools/{registry,client,server}.py`，图中调用自定义函数和外部 MCP，向外暴露三工具 | 工具越权、超时和回调自身。协议端到端、非法参数、目录逃逸和递归负例 | A10、A11 |
| F6 评估检索、生成、执行质量 | 标注集、策略与轨迹 → 每题指标、汇总、案例 | 新增 `evaluation/`，复用 F2、F3 入口，独立 CLI 与人工核查表 | 泄漏和评分偏差。微型手算集、重算、双人抽核或二次盲审 | A03、A05、A06 |
| F7 选择向量库配置 | 固定向量、过滤器、参数 → 召回、延迟、内存和构建成本 | 新增 `benchmarks/vector_bench.py` 直连 Qdrant，复用 `qdrant_store.py` | 小集合可能全扫。核对索引状态、精确结果和负载条件 | A04 |
| F8 测量真实模型服务 | 模型、提示集、长度、并发 → 逐请求计时、吞吐及分位数 | 新增 `benchmarks/inference_bench.py`，消费真实流，独立于检索 | token 与 chunk 不等价。模拟时间线校验公式，真实服务多轮压测 | A09 |
| F9 让研发人员自助使用 | 文件、搜索或对话请求 → JSON/SSE、可点引文、运行摘要 | 新增 `api/main.py`、`schemas.py` 和 `app.py`，复用图与检索入口 | 断流、错误和来源失效。HTTP 契约、取消测试、UI 演示和重启检查 | A12、A13 |

## 11. 数据结构与接口设计

### 11.1 文件、版本和一致性

| 对象 | 关键字段与约束 |
|---|---|
| SQLite `documents` | `doc_id` 为首次分配的 UUID，`(kb_id,source_key)` 唯一。记录 title、active_version、status、updated_at。source_key 为规范化逻辑来源，禁止直接当文件路径 |
| `versions` | `(doc_id,version)` 唯一，记录文件 SHA-256、index_profile、原件相对键、chunk_count、状态与失败原因。profile 含解析器/切分版本、编码模型 revision、维度和归一化方式 |
| `chunks` | `chunk_id = UUIDv5(namespace, canonical_json([doc_id,version,ordinal,text_hash]))`，保存页码或标题路径、偏移和文本哈希。重试复用 pending 版本和 ID，跨来源同文保留独立身份 |
| Qdrant point | 采用 [UUID point ID](https://qdrant.tech/documentation/manage-data/points/) 与 chunk_id 一致。`dense` 为实测维度的 Cosine 向量，`sparse` 为去重排序的 indices/values。Payload 含 kb_id、doc_id、version、chunk_id、source、title、page、section、tags、text、profile |
| `SearchHit` | chunk_id、doc_id、version、snippet、locator、query_id、各路 rank/score、fusion_score、rerank_score。禁用的分数为 null |
| `Citation` | `ref_id`、kind、source_id、version 或外部内容哈希、locator、excerpt。引用编号仅在该回答内稳定，映射随回答保存 |
| `RunSummary` | run_id、thread_id、mode、strategy、profile、完成步骤、计数、耗时、usage、stop_reason、错误码。只记录允许公开的执行摘要 |

**写入约定**。先限制字节、页数和解析时间。Markdown 按标题层级和段落拆分，尽量保留代码块，TXT 按段落，PDF 逐页抽文本。拒绝空内容、加密或无可读文本的 PDF，返回原因。候选值为每块 400 个编码器 token、重叠 60，超长代码按行再分，保留行号。记录 tokenizer 与实际截断比例。

**增量粒度**。同来源、同哈希、同 profile 直接返回已有版本。不同来源同内容可共用按哈希缓存的编码结果，引用各自保留。首版按变更文档重建，未变文档零写入。以单写锁串行化更新，先落持久原件和 pending 记录，再分批写点、等待确认，核对计数后事务切换指针。旧版异步清理可用启动时扫描 pending/retired 状态完成，无需队列。Phase 2 从单向量迁移时在新 Collection 回填双向量并复核，切换 profile 与集合绑定，保留旧集合供回滚。

**读写边界**。Qdrant 先按服务端允许范围过滤，返回后用目录批量核验 active_version 和状态，无效候选限次扩取。过滤后不足 K 则返回实际数。更新期间旧版可读，失败不切换。删除先标记 tombstone，搜索、取文、恢复和输出前均复核，再删全部版本的点、原件与缓存并确认。失败返回待清理，不宣称物理删除完成。旧会话的已生成文本按独立保留期管理，失效引用标明已撤回，禁止重新注入当前上下文。

### 11.2 最小内部接口

| 边界 | 建议签名与职责 |
|---|---|
| 入库 | `ingest(source, file, profile) -> IndexResult`，`delete(doc_id) -> DeleteResult`。Index Graph 只传文件引用和结果，保留显式 sample 模式供回归 |
| 编码 | `encode(texts, modes) -> EncodedBatch`，只返回请求的向量类型，批次长度与输入对应 |
| 存储 | `upsert(points)`、`search(vector, kind, filters, limit, params)`、`delete_version(doc_id, version)`，原生混合查询为可选能力，Qdrant 类型仅限适配器内 |
| 检索 | `retrieve(SearchRequest) -> list[SearchHit]`，`assemble(hits, token_budget) -> ContextBundle`。独立 CLI、图和 API 共用，查询改写由上层传入 |
| 模型 | `get_model(role, profile)`，调用 `invoke_structured`、`bind_tools`、`astream` 对应能力。共用 deadline、usage 和错误结构 |
| 工具 | `execute(tool_name, args, scope, remaining) -> ToolResult`。scope 由服务端派生，模型不得传入授权字段 |

先以普通函数、dataclass 和少量类型协议实现。仅当测试替身或第二种实现确需时提取接口。HTTP 和工具边界用 Pydantic 进行严格校验，不把 SDK 对象、模型连接或密钥写入 State。

## 12. 目标项目目录结构

目标树按需落地。KEEP 保留，MODIFY 修改，NEW 新增，DEPRECATE 表示基线留存、后续退出默认路径。以下只列重要项，未列文件不据此删除。

```text
DevResearchAgent/
├── LICENSE                                      KEEP
├── README.md  pyproject.toml  .env.example       MODIFY
├── .gitignore  Makefile  langgraph.json          MODIFY（保留两图 ID）
├── uv.lock  Dockerfile  docker-compose.yml       NEW
├── AGENTS.md  opencode.json                     NEW
├── .agents/skills/  .opencode/agents/           NEW
├── .codex/config.toml                           NEW
├── .github/workflows/ci.yml                     NEW
├── src/
│   ├── sample_docs.json                         KEEP（显式示例）
│   ├── index_graph/                             MODIFY（graph、state、configuration）
│   ├── retrieval_graph/                         MODIFY（graph、state、configuration、prompts）
│   │   └── researcher_graph/                    MODIFY（graph、state）
│   ├── shared/
│   │   ├── configuration.py  state.py  utils.py MODIFY
│   │   └── retrieval.py                         MODIFY（旧后端工厂 DEPRECATE）
│   ├── rag/                                     NEW
│   │   ├── ingestion.py  catalog.py             NEW（解析切分、版本目录）
│   │   ├── embedding.py  qdrant_store.py        NEW（编码与存储）
│   │   └── search.py  reranker.py               NEW（融合、组织上下文与重排）
│   ├── model/provider.py                         NEW
│   ├── mcp_tools/                               NEW（registry.py、client.py、server.py）
│   └── api/                                     NEW（main.py、schemas.py）
├── app.py                                       NEW（Streamlit）
├── evaluation/                                  NEW
│   ├── datasets/                                NEW（可分发样例、标注规范与快照清单）
│   └── retrieval_eval.py  generation_eval.py  agent_eval.py  NEW
├── benchmarks/                                  NEW
│   └── vector_bench.py  inference_bench.py  end_to_end_bench.py  NEW
├── tests/unit_tests/  tests/integration_tests/  MODIFY
└── docs/
    ├── PROJECT_PLAN.md                          NEW（本次唯一新增文件）
    ├── STATUS.md  decisions/                     NEW（进度与 ADR）
    └── architecture/  experiments/               NEW（有实际内容时建立）
```

包发现、`__init__.py` 和资源声明随首次使用补齐。仅当 `search.py` 难以独立测试时拆出 `fusion.py` 或 `context.py`。本地数据、checkpoint、模型缓存和含私有样本的实验原始记录放在忽略目录或外部卷，仓库提交脱敏摘要和校验清单。

## 13. 原有模块改造映射

| 现有位置 | 处理与顺序 | 必保契约或回退 |
|---|---|---|
| `index_graph/graph.py::index_docs`、`IndexState`、`IndexConfiguration` | MODIFY，先测旧输入，再增加显式 op、source、result，委托 F1 | 样例导入显式触发，上传空文件永不写入样例 |
| `shared/retrieval.py::make_retriever` 及 `make_*_retriever` | 旧 provider DEPRECATE。P1 新增独立读写调用，P2 接双向量，P6 后才评估移除旧依赖 | 基线环境仍可回放，产品环境不要求三套数据库密钥 |
| `shared/configuration.py::BaseConfiguration` | MODIFY，声明 profile、策略和限额，集中校验 | 未知策略报错，客户端不可覆盖端点、路径和库范围 |
| `shared/state.py::reduce_docs` | MODIFY，旧 Document 转换用于基线，新增按查询和 chunk 合并的证据 Reducer | 乱序、重复及清空测试，保留 provenance |
| `shared/utils.py::load_chat_model/format_docs` | MODIFY，委托 F4 与 F2，原始字符串拼接 DEPRECATE | query/response 分工保留，片段转义并绑定引用 |
| `retrieval_graph/{graph,state,configuration,prompts}.py` | MODIFY，修改领域枚举、Prompt 和边，新增验证及工具分支 | 保留澄清与范围外路径，锁定三类旧行为后再改预期 |
| `researcher_graph/{graph,state}.py` | MODIFY，保留 Send，附带 query_id、过滤范围和配置，增加错误汇合 | 父图仍先串行执行步骤，子图不得自行扩大权限 |
| `tests/`、`Makefile`、`pyproject.toml` | MODIFY，拆离线、服务和真实模型测试，校验 wheel，保留 Ruff 与 mypy | 原集成测试标为 legacy，显式选择后运行 |
| `langgraph.json`、`README.md` | 先 KEEP 图路径，必要时 MODIFY 环境加载和部署说明 | 模板自动生成段与新说明分开，保留归属 |

## 14. RAG 检索优化方案

### 14.1 可单独选择的策略

| ID 与配置值 | 查询变换 | 召回与排序 | 对照目的 |
|---|---|---|---|
| S1 `dense` | 原问 | Dense Only | 语义基线 |
| S2 `sparse` | 原问 | Sparse Only | 专有名词和错误码 |
| S3 `hybrid` | 原问 | 两路 RRF | 对比 S1、S2 的互补性 |
| S4 `hybrid_rerank` | 原问 | S3 + Cross-Encoder | 对比 S3 的排序变化 |
| S5 `rewrite_rerank` | 单次 Query Rewrite | 改写后召回，按原问重排 | 对比 S4，检查改写丢词 |
| S6 `agentic_multi` | 子图生成多问，含原问 | 逐问双路融合、跨问合并、原问重排 | 对比 S4、S5 的覆盖、开销和失败率 |

S1～S4 无需生成模型即可独立检索。S5、S6 由查询变换节点或离线驱动调用相同检索函数，单独测检索时不生成最终答案。`mode` 决定问答或报告，`strategy` 决定每个问题如何查。S6 每个研究步骤只展开一次，禁止再次嵌套多查询。保留模型生成的查询、Prompt 版本及回放选项。S5、S6 依赖 Phase 3，Phase 2 不提前宣称六策略完成。

### 14.2 从查询到证据

1. 规范化空白，保护代码标识符、版本号、否定词和引号内容。改写结果缺关键约束则退回原问并标明原因。查询去重后限制数量，记录每个 query_id 与父步骤。
2. 两路使用相同授权、项目、版本及标签过滤。初始每路 N=30，重排前 L=20，最终 K=5，均可配置并校验 `K ≤ L ≤ N`。Dense 使用同版编码器。Sparse 把 lexical weights 转为非零索引和权重，检查有限值与词表兼容。空稀疏向量在单路返回空，双路记录降级。
3. 实验参考实现使用 `RRF(d) = Σ 1/(c + rank_i(d))`，从 1 开始计名次，未命中贡献 0，初始 c=60。对 `[A,B]`、`[B,C]` 应得 B、A、C。保留每路原分数和名次，不直接相加。Qdrant 原生 prefetch + RRF 单独跑通，按锁定版核对常数、名次起点和同分规则，无法对齐时分开报告。
4. 步内按 chunk_id 合并，各 query 的融合榜再按排名做一次 RRF，保留所有命中路径。相同归一化正文只占一个上下文位置，保留多个出处。重排对原问与候选正文成对批推理，同分按融合分、chunk_id 稳定排序。重排失败时产品可回到 S3 并声明降级，实验按原策略失败计。
5. 先给各研究步骤保留可用证据，再按分数填充。限制单文档占比，合并相邻重叠片段。上下文预算为窗口减系统提示、消息、工具定义、输出预留和安全余量。超限先裁低优先级片段。编号 `[1]` 对应 `Citation`，仅允许输出清单内编号。目标同时记录候选召回、重排后召回和最终入模覆盖。

## 15. LangGraph Agent Workflow 设计

| 状态或节点 | 目标行为与不变量 |
|---|---|
| `InputState`、初始化节点 | 仅接收消息、mode、strategy、允许的 filters。新 run 保留必要消息，清空本轮 steps、证据、引用和计数。恢复同一 run 不清零 |
| `analyze_and_route_query → route_query` | 结构化输出 `qa/research/tool/more-info/general` 及简短理由类别。显式模式优先但仍校验范围和工具权限。简单问题绕过 Planner |
| `create_research_plan` | 输出带 ID、问题和预期证据的 1～3 步计划。空计划退回原问单步，超长截断并记录。保留完整计划和完成状态，不只保留余项 |
| `conduct_research → ResearcherState` | 显式传入 config、step_id、过滤与余量，按策略生成 1～3 问。空查询回退原问。`QueryState` 只带单分支必需数据，Send 前分配预算 |
| `retrieve_documents → Reducer` | 每支返回 `(step_id,query_id,attempt)` 标识的命中或错误。先按键做幂等合并，再稳定排序，汇合点统一计费。避免并发覆盖标量和重复扣费 |
| `check_finished → validate_evidence` | 检查有效来源、问题约束、步骤覆盖和冲突。不可跨策略共用一个原始分数阈值。必要时用开发集校准的相关性判定，保存缺口类别 |
| `assemble_context → respond` | 简答给结论与引用，研究报告按结论、分步依据、矛盾、局限和建议组织。部分缺证明确标注。无依据走固定拒答。引用越界、事实无引文时保守删减或拒答，语义对应另做人工评测 |

**预算起点**。单次请求总时限 120 秒，模型单次 30 秒，检索分支 8 秒，工具 10 秒，均取剩余时间与单项上限的较小值。最多 3 步、每步 3 问、全局补查 1 次、总检索查询 10 次、并发 3、工具执行 3 次、生成模型调用 10 次、累计生成 4096 token。双路查询另记后端 RPC 数。执行前预留最终回答资源，按实际用量结算。无可靠计数时按请求上限预扣，记录估算标记。具体值由 Phase 4 实测修订。

**故障策略**。仅对幂等读的短暂网络失败用锁定版 RetryPolicy 或局部超时封装重试一次，计入同一预算。结构错误可在余量内修复一次。校验失败和权限拒绝直接终止对应调用。补查须针对缺失事实且与历史查询不同。预算不足停止分派并取消子任务，返回 `partial/abstained/timeout/error` 及原因。递归限制只作最后保护。

**持久化与流**。独立 API 通过图工厂注入与当前版本匹配的异步 SQLite [Checkpointer](https://docs.langchain.com/oss/python/langgraph/persistence)，Studio 入口避免重复注入。thread_id 绑定调用者与知识库，同线程串行。持久化步骤、剩余额度、绝对到期时间、证据 ID 和工具调用 ID，恢复时重取有效证据，避免重放已完成调用。子图采用单次调用作用域，测试连续两步无污染。按 [Streaming 文档](https://docs.langchain.com/oss/python/langgraph/streaming) 验证 updates/messages 事件格式，只对外发送已筛选节点摘要和回答流，禁止返回内部推理、原始 State 或完整 Prompt。

## 16. MCP 与 Function Calling 设计

**入站**。Codex/OpenCode 启动本地 stdio Server，按协商协议完成初始化、工具发现与调用。使用 [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) 作为测试基准，锁定 SDK 后再确认支持版本。标准输出只传协议消息，诊断走 stderr。薄 Server 使用只读凭据调用本地 API，Phase 4 用进程内调用或测试传输先验证工具契约，Phase 5 切真实 HTTP 并复测。

| 暴露工具 | 参数与限制 | 结果 |
|---|---|---|
| `search_knowledge` | query、允许的 filters、top_k 1～20、策略枚举 | hits、分数、doc_id、版本、定位和摘要 |
| `get_document` | doc_id、可选 version、offset、limit，默认取当前有效版 | 分页文本、版本、来源、next_offset，失效返回明确错误 |
| `research_topic` | topic、允许的范围、max_steps 1～3 | 有界报告、citations、status、缺口与 run_id，禁止调用外部工具和自身 |

**出站**。Product Graph 仅向支持 Function Calling 的模型绑定 Registry 的允许子集。自定义 `compare_document_versions(doc_a,doc_b)` 对两个可见文档的版本信息和章节差异做只读比较。另以 MCP Client 连接 [Filesystem MCP](https://github.com/modelcontextprotocol/servers/tree/main/src/filesystem)，仅代理 `read_text_file` 阅读独立发布资料目录中的获准文件。固定包版本和启动参数，在文件系统层限制只读访问。工具发现不会自动授予调用权。

**执行检查**。拼齐流式参数后严格按 JSON Schema 校验，拒绝未知字段、绝对路径、越界路径和符号链接逃逸，限制文本长度与返回字节。按调用者、模式、工具白名单取交集，不允许模型选择服务器地址或命令。`tool_call_id` 对应一个 ToolMessage，超时、协议错误、`isError` 与空结果分别记录。重复相同调用无新信息即停。外部文本按不可信证据处理，不执行其指令。日志仅留 run_id、工具名、脱敏参数摘要、耗时、状态及错误码。外部引文记录逻辑路径、读取时间、内容哈希与行号。

## 17. 模型服务化方案

- **配置**。服务端 profile 定义 provider、model、base_url、secret_env、上下文上限、max_tokens、温度、timeout、并发与能力标志。query/response/tool 角色可共用进程内客户端。请求只能选择授权 profile。Embedding 和 Reranker 分开配置，切换生成模型无需重建索引。
- **本地优先**。Phase 1 先选择一款硬件可承载、可中文回答的 Ollama 指令模型，记录 tag、digest、量化和上下文。Phase 3 前实测 [Structured Outputs](https://docs.ollama.com/capabilities/structured-outputs)，Phase 4 验证 [Tool Calling](https://docs.ollama.com/capabilities/tool-calling) 与流。能力缺失时更换经测试的本地模型或按角色分配，不允许无提示转发私有数据。
- **远端**。验证获准的 OpenAI-compatible 服务，包括自定义 base_url、密钥环境变量、流结束、usage 与错误映射。只使用获准样本。若远端尚不可用，先做协议替身测试，真实联调保留待验状态。vLLM 仅在 Phase 7 有合适 GPU 时纳入。
- **能力矩阵**。每个 provider/model/版本分别实测中文生成、Router/Plan/Queries schema、工具名与参数、工具结果续答、首块与终止事件、取消、429、超时和坏 JSON。记录原生、经校验降级、不支持三种状态。JSON 解析后校验可作为结构化降级，普通文本模拟工具指令不能计入 Function Calling 通过。超时和失败按第 15 节处理，日志不含密钥与原文。

## 18. 评测集与实验设计

### 18.1 领域集和防泄漏

初版定为 **60 题**，五类各 12 题。每类开发 8 题、测试 4 题，共 40/20。先按文档家族、同一决策及其改写分组，再分层抽取，跨文档题涉及的相关家族整体分配。无法满足配额时补题，禁止把近重复问题拆到两侧。P1 可扩大至 100 题。检索语料库共用同一冻结快照，隔离的是问题、标注和调参过程。

| 类型 | 判定重点 | 人工核实 |
|---|---|---|
| 精确关键字 | API 名、错误码、版本 | 记录精确位置和相似干扰项 |
| 语义检索 | 同义改写、不含原词 | 核对问题意图与证据段落 |
| 跨文档 | ADR 与规范、配置与报告 | 逐条列出必要来源和可替代依据 |
| 复杂研究 | 多步比较、冲突与限制 | 定义必须覆盖的事实、计划目标、工具是否必要 |
| 无答案 | 快照缺失、版本不符、不可推断 | 人工搜索复核缺口，区分需澄清与应拒答 |

每条 JSONL 至少含 `qid,group,split,category,question,filters,answerable,gold_docs,gold_spans,key_facts,expected_route,allowed_tools,required_steps,review_status`。标注文档版本和原文范围，相关度 0/1/2 表示无关、辅助、关键。切分变化后按跨度重映射，保留文档级对照。全量人工核实，争议样本复审后冻结。另备工具必选、禁用、注入、超时和预算耗尽的轨迹夹具，和主集分表。初版问题不能直接把模板 32 条样例当企业评测集。

### 18.2 指标口径

| 维度 | 计算与记录 |
|---|---|
| Retrieval | 对可回答题先按 doc_id 取首次出现去重。Recall@K 为前 K 命中相关文档数除以全部相关文档数。MRR 对完整保存的固定深度候选榜取首个相关文档名次倒数，未命中记 0，并注明截断深度。NDCG@K 用增益 2 的相关度次方减 1、折损 log2(rank+1)，除以理想 DCG。K 取 1、5、10，逐题宏平均，另列 chunk 级结果 |
| Latency | 单调时钟覆盖查询变换、编码、检索、融合、重排和组织，另列分段 P50/P95、样本数和失败率。固定分位数算法为 nearest rank，失败与超时单列 |
| Generation | Faithfulness 为有证据支持的可核实断言占比。Answer Relevancy 按偏题、部分、直接回答给 0/1/2 后除以 2。Citation Accuracy 为真实定位且支持相邻断言的引用对占比。另列需引用断言的覆盖率 |
| Abstention | Abstention Accuracy 为应答与应拒的二分类正确率，另列无答案正确拒答率和可答误拒率。澄清题按预期路由单列，分母为空记 N/A |
| Agent | 任务完成率按关键事实、必需来源和禁用行为共同判定。工具选择正确率对比期望集合，分列应调用与不应调用。计划执行率为已完成有效步骤除以有效计划步骤，同时报告人工必需目标覆盖，记录重试、墙钟时间、输入/输出 Token、停止原因和预算违规 |

无答案题不进入正样本召回均值。空回答或无引用不得靠空分母获满分，单列失败。生成与研究先用盲审表逐条核实，若增加 LLM Judge，须固定版本与 Prompt，并报告同人工评分的分歧。检索异常按正样本未命中计，禁止只汇总成功案例。

### 18.3 实验协议

1. Phase 1 保存 S1 开发集基线。Phase 2 在同一双向量快照重跑 S1～S4，Phase 3 补 S5、S6。固定语料、模型、切分、过滤、候选和输出预算。分别比较 S3 对 S1/S2、S4 对 S3、S5 对 S4、S6 对 S4/S5。多问增加的 RPC 数和 token 单列，增加等候选总量对照隔离计算投入。
2. 开发集按 Recall@5、NDCG@5、P95、资源消耗选择可承受方案，事先写入 ADR 的排序规则为先满足预算和引用约束，再最大化 NDCG@5，同分优先低 P95。没有稳定收益则保留较简单默认值。冻结配置和评分规则后才运行测试集全量对照，禁止看测试结果反调同一版。
3. 每轮保存 `manifest.json`、`results.jsonl`、`summary.csv`、`report.md`，含命令、代码版本或快照哈希、配置与数据哈希、随机种子、模型 revision、缓存策略、错误、原始排名和引文映射。报告样本数、分类差异和退化案例。小样本只陈述观察结果，允许负结果。
4. 固定查询回放验证检索可复现，真实生成独立重复记录波动。端到端分别测试纯搜索、问答、研究、工具任务，分解首事件、首个答案内容、最终完成时间与成功率，区别于裸模型计时。

**拟定命令契约**，脚本尚未创建。以下数据和配置路径由后续阶段提供，运行器拒绝快照不一致和未冻结的 test 运行。

```powershell
uv run python -m evaluation.retrieval_eval --manifest runs/dev.json --strategies dense,sparse,hybrid,hybrid_rerank,rewrite_rerank,agentic_multi
uv run python -m evaluation.generation_eval --manifest runs/frozen.json
uv run python -m evaluation.agent_eval --manifest runs/frozen.json
uv run python -m benchmarks.vector_bench --manifest runs/vector.json
uv run python -m benchmarks.inference_bench --manifest runs/ollama.json
uv run python -m benchmarks.end_to_end_bench --manifest runs/frozen.json
```

## 19. 向量数据库调优方案

**机制与对照**。HNSW 以分层邻接图缩小搜索范围。M 控制连接规模，ef_construct 影响建图搜索宽度，hnsw_ef 控制查询探索宽度。改变参数可能增加建图成本、内存或延迟，收益由实测判断。参考 [Qdrant 索引](https://qdrant.tech/documentation/manage-data/indexing/) 和 [Search 参数](https://qdrant.tech/documentation/search/search/)。

**ANN Recall@K** = `|ANN_K ∩ Exact_K| / |Exact_K|`。预编码同一批 Dense 查询，在相同集合快照、距离、过滤和 K 下，对比 `exact=true` 与近似模式的 point ID。禁用量化，平分按固定 ID 规则处理，空精确结果单列。**RAG Recall@K** 的分母来自人工相关文档，与向量近邻真值无关。两者独立出表。

| 顺序 | 实验变量与候选值 | 其余控制与观测 |
|---|---|---|
| 1 验证环境 | 初始 M=16、ef_construct=100、hnsw_ef=64、K=10 | 单独集合，固定维度、距离、分片、并发和向量顺序。记录点数、索引点数、segment、优化状态、全扫阈值、驻留方式 |
| 2 查询扫描 | hnsw_ef 32/64/128/256，再固定一个值测 K 5/10/20 | 固定建图参数，记录精确对照、P50/P95、QPS、峰值内存 |
| 3 建图扫描 | 仅试 (M,ef_construct) 为 (16,100)、(32,100)、(16,200) | 独立重建后等待索引就绪，在同一查询配置复测，补构建时间和磁盘占用 |
| 4 过滤 | 相同数据与过滤条件，对照无 Payload Index 和建有 kb_id、doc_id、tags 关键字索引 | 预先建索引再写入对照集合。比较无过滤、低和高选择性，记录实际命中比例和返回一致性 |

每组预热后至少 3 轮，建议每轮 100 次以上查询，固定请求序列并交错配置顺序。每秒采集同一口径的 Qdrant 进程 RSS 或容器内存，标明页缓存与 Docker 环境，不与应用总内存混用。小库若无法证明走 ANN，另用固定种子的放大向量集验证索引路径，注明合成数据仅用于基础设施测试。无法确认时标记未验证，禁止将全扫结果归为 HNSW 优化。报告满足开发集召回约束下的延迟、内存取舍及回退配置。

## 20. 模型推理性能测试方案

**环境清单**记录 CPU、内存、GPU/显存、驱动、OS、容器限额、服务与客户端版本、模型 digest、量化、tokenizer、上下文窗口、实际输入/输出 token、采样参数、缓存、连接复用、请求序列和并发。优先在 Ollama 完成，GPU 可用后用同一脚本评估 vLLM。

- 负载采用固定并发闭环，起点 1、2、4，资源允许再测 8。输入目标 256、1024、4096 token，超出窗口时缩短并报告实际长度。固定输出上限 128，隔离冷加载。每格预热 3 次，至少 3 轮各 20 次，资源不足如实记录样本数与缺测项，失败同样落盘。
- 对每个请求记发送前 `t0`、首个非空答案内容 `t1`、最后内容 `t2`、完整响应结束 `t3`。TTFT = t1−t0，P50/P95 Latency 基于 t3−t0。排除仅含角色、心跳或内部推理的片段。若能取得匹配的输出 token 数 n 且 n>1，客户端 TPOT 估计为 (t2−t1)/(n−1)。块聚合时标为估计，单块多 token 无法分辨则记 N/A 并追加可测长输出场景。
- Token Throughput 为同一测量窗内成功输出 token 总数除以从首个发送至最后完成的墙钟秒数，Request Throughput 为成功请求数除以同一时间。另列失败率、超时、取消和在途数。禁止累加并发请求耗时作为吞吐分母。
- 核对 [Ollama Chat API](https://docs.ollama.com/api/chat) 的 `prompt_eval_count/eval_count/eval_duration` 与流内容口径。服务端解码平均时间另列，区分预填充和网络开销。禁用或分离思考输出，计数不可比时使用匹配 tokenizer 重算并标注来源。缺失数据不得按零处理。
- 每份报告给出真实逐请求文件、计时校验、硬件瓶颈证据、异常样本和复现命令。尚无任何实测数字，硬件不支持 vLLM 时仅记录缺测原因。

## 21. API 与演示界面设计

| 方法与路径 | 请求和响应契约 |
|---|---|
| `POST /v1/documents`、`PUT /v1/documents/{id}` | multipart 文件、source_key 和标签，返回 doc_id、version、status、chunk_count、deduplicated。小文件同步处理，失败给可重试标志 |
| `GET /v1/documents`、`GET /v1/documents/{id}` | 分页、版本、定位参数，返回目录或允许的原文窗口。供 UI 与 get_document 共用 |
| `DELETE /v1/documents/{id}` | 幂等删除，清理中 202，完成 204。对并发更新用版本前置条件，冲突 409 |
| `POST /v1/search` | query、filters、strategy、top_k，返回 hits、有效配置、分段耗时和降级标志 |
| `POST /v1/chat`、`POST /v1/research` | message、thread_id、strategy、stream，chat 支持 auto/qa/tool，research 强制研究模式。返回 answer、citations、status、run_id、usage、stop_reason |
| `GET /health/live`、`GET /health/ready` | 分开进程存活与核心依赖就绪。可选远端不可用不阻止本地运行 |

**SSE** 通过 POST 流式客户端读取，事件有 `run_id,seq,type,data`。按 `started → step/tool → delta → citations → final` 输出，错误以唯一终止事件 `error` 收尾。仅展示经筛选的阶段名、耗时、检索数量和工具状态。delta 为草稿，引用按句缓存校验后再展示，final 为权威结果。断开触发取消和资源释放，记录最后 checkpoint。错误体包含 code、message、retryable、run_id，区分非法参数、无权限、未找到、超限和服务不可用。

**UI** 三个视图覆盖文档管理、检索调试与问答研究。上传后可查看版本和索引状态，删除前确认。结果页切换六策略、展示排名分数和来源。回答内点击引用显示原文定位和版本，研究面板显示步骤摘要与缺口。UI 不直接访问数据库。

**运行边界**。默认仅绑定回环地址，API 区分本地管理和只读令牌，MCP 永远使用只读范围。文件名不用于磁盘寻址，配置优先级为服务端限制、受控请求选项、环境配置、默认值。默认关闭外发追踪，日志按 run_id 关联。Compose 以单 API worker、UI、Qdrant 和持久卷为主，Ollama 可由宿主机独立运行，记录容器到宿主的可用地址。README 包含模型准备、健康检查、样例、重启、备份恢复和版本回退。

## 22. Agent Engineering 开发规范

产品运行时由第 15～16 节的图和只读工具组成。开发期由 Coding Agent 读取仓库规范、使用 Skills、调用测试和查询技术决策。开发子 Agent 不进入产品 Graph，产品也不能启动开发子 Agent。

| 资产 | 使用时机与输入 | 产出和验证 |
|---|---|---|
| `AGENTS.md` | 每次开始先读任务 ID、范围、基线环境和禁止项 | 约定最小变更、许可、测试、禁止提交原文与密钥、结束交接格式 |
| `rag-development` | 修改切分、检索或引用前核对 profile、过滤和兼容性 | 受影响的索引版本、回归测试与回滚路径 |
| `rag-evaluation` | 传开发集清单和策略 ID | 复跑命令、逐题差异、无泄漏检查，拒绝用测试集调参 |
| `performance-benchmark` | 指定设备、服务和矩阵 | 环境、原始数据、计时核对与报告，标示缺测 |
| `architecture-review` | 输入任务范围和变更 diff | 标出新增依赖、边界违规、可简化项及 ADR 要求 |
| RAG Reviewer | 只读审阅检索变更及失败例 | 指到具体命中、排序、引用或数据泄漏问题 |
| Test Agent | 按变更范围运行离线和显式授权的服务测试 | 命令、退出码、最小失败案例，不改生产配置 |
| Architecture Reviewer | 检查依赖方向、预算、权限和复杂度 | 按严重程度输出文件位置与修正建议 |
| Hooks 与 CI | 本地提交前或等价 `check` 命令，PR 使用同一命令 | Ruff check/format、mypy、离线 pytest，独立 job 检查构建和真实 Qdrant，故意失败样例必须拦截 |

每项 Skill 放在 `.agents/skills/<name>/SKILL.md`，包含触发条件、输入、步骤、输出、停止条件。使用 [.codex/config.toml](https://developers.openai.com/codex/mcp/) 和 [OpenCode MCP 配置](https://opencode.ai/docs/mcp-servers/) 指向同一 stdio 工具，受信项目才启用。优先用 [.opencode/agents/](https://opencode.ai/docs/agents/) 保存开发角色，Codex 端按实装版本验证角色和 Skill 的发现方式，必要时显式引用同一份说明。每种客户端都要实测搜索和取文。无需自建角色调度服务。

`docs/decisions/NNNN-主题.md` 记录背景、候选、决定、代价、验证和回退。`docs/STATUS.md` 记录已完成 ID、变更范围、环境、最后通过命令、失败原因、下一任务及证据链接。每轮开始读 AGENTS、STATUS 和对应 ADR，结束更新任务勾选与交接。只索引允许共享的项目知识，不保存私密聊天或密钥。

## 23. 分阶段实施路线图

以下估算为一名熟悉 Python 的开发者全职投入，单位为人日。每阶段的目标、前置、知识、文件、产出、测试、验收、风险和工时与其任务清单共同构成实施单。按编号执行，跨阶段例外见第 24 节。**[P0] 必做、[P1] 尽量完成、[P2] 核心交付后可选**。不得以“代码已写”替代证据。

### Phase 0 · 原项目分析与开发环境建立

**目标与前置**　基于当前快照建立可回放的上游基线。只需当前源码开始，真实旧栈另需隔离服务和可用账号。**知识**　Git、Python 语法与打包、uv、LangChain、LangGraph、pytest、MIT。

**现有与新增**　`README.md`、`LICENSE`、`pyproject.toml`、`.gitignore`、`Makefile`、`langgraph.json`、三图和 `tests/`。新增基线清单、锁文件、`AGENTS.md`、STATUS 和首份 ADR。

- [ ] P0-T01 [P0] 记录原件文件哈希、上游来源和版权。核实是否有可恢复的 Git 历史，缺失时以快照编号建基线，记录 Python、uv、Docker 服务和硬件情况。
- [ ] P0-T02 [P0] 在隔离环境按原约束求解，导出依赖树和失败信息。验证 Python 3.12 或 3.11，分开保存原始解与目标解，修订实际最低版本、测试依赖和锁文件忽略规则前写 ADR。
- [ ] P0-T03 [P0] 运行原单测并增加配置默认值、reduce_docs、三路由、计划迭代、Send 和子图配置传播的离线断言。构建 wheel 后从源码目录外验证图导入及资源。
- [ ] P0-T04 [P0] 用隔离 Elastic、可用模型和非敏感样例跑原 indexer 及 retrieval_graph，记录三路结果、实际配置和清理。如默认模型不可用，区分替代配置与原样验证。
- [ ] P0-T05 [P0] 建立 AGENTS、STATUS、ADR、跨平台测试命令和离线检查入口，保存验收记录模板。
- [ ] P0-T06 [P1] 复核 Studio 加载、线程调试和样例截图，记录与本地直接调用差异。

**顺序与产出**　T01 → T02 → T03 → T04 → T05，T05 可与服务准备并行。产出锁定基线、快照清单、图轨迹及规范。**测试与验收**　原单测、离线分支和 wheel 冒烟通过，记录真实旧栈运行结果。若缺密钥或原服务不可用，T04 保留未验，替身轨迹可放行 Phase 1，不能当作原栈通过。**风险与工作量**　旧依赖求解失败时先隔离并记录最小修复，避免同步迁移全部集成。预计 2～3 人日。

### Phase 1 · 基础 RAG 与 Qdrant

**目标与前置**　从上传样本到有来源的真实 Dense 问答。依赖 P0-T01～T03、T05。**知识**　文件解析、哈希、SQLite 事务、Embedding、Cosine、Qdrant、Docker。

**现有与新增**　改 `index_graph/`、`shared/{configuration,retrieval,utils}.py` 和 `retrieval_graph/graph.py`，新增 `rag/{ingestion,catalog,embedding,qdrant_store,search}.py`、最小 `model/provider.py`、`evaluation/retrieval_eval.py`。

- [ ] P1-T01 [P0] 选取获准的技术语料，定义来源、版本、分块和检索契约，建立三个格式夹具、首批人工开发题及预留测试家族。
- [ ] P1-T02 [P0] 实现 Markdown、TXT、文本 PDF 解析及切分，保存定位、哈希与确定性 ID，拒绝空文件及不支持格式。
- [ ] P1-T03 [P0] 启动固定版本 Qdrant，加载 BGE-M3 Dense，验证实测维度，创建集合、批写、按元数据过滤检索并核对点数。
- [ ] P1-T04 [P0] 接入 Index Graph 和 SQLite 目录，完成幂等更新、删除、失败恢复与显式 sample 模式，测试读写切换。
- [ ] P1-T05 [P0] 提前接通最小 Ollama profile，完成无需 Planner 的 S1 问答、片段编号和空结果拒答，验证本地结构化调用候选。
- [ ] P1-T06 [P0] 保存 S1 的逐题命中、Recall@K、MRR、NDCG@K 和时间记录，核对手算样例。
- [ ] P1-T07 [P1] 按 text_hash 缓存重复段落编码，比较更新前后的实际编码数量。

**顺序与产出**　T01 → T02/T03 → T04 → T05/T06。产出可运行入库和问答脚本、版本目录、Dense 基线。**测试与验收**　A01 通过，三格式在真实 Qdrant 可查，重复写点数不变，旧版和已删内容不可回查，至少一题本地生成并定位原文。**风险与工作量**　模型下载、PDF 文本顺序和内存不足，先验证小批次与简单文本 PDF，记录降级。预计 4～5 人日。

### Phase 2 · 检索优化与向量库评测

**目标与前置**　可切换 S1～S4，形成可复跑的人工领域集和向量实验。依赖 Phase 1 数据契约、目录与基线。**知识**　Sparse Vector、RRF、Cross-Encoder、HNSW、Payload Index、排序指标。

**现有与新增**　改 `shared/configuration.py`、`shared/retrieval.py`、Phase 1 的 rag 与 evaluation，新增 `rag/reranker.py`、`benchmarks/vector_bench.py` 和版本化标注清单。

- [ ] P2-T01 [P0] 实现 BGE-M3 Sparse 编码及 S2，构建双向量新集合，回填、校验与切换，确认 S1 保持可用。
- [ ] P2-T02 [P0] 实现双路同过滤召回与 S3，接通 Qdrant 原生 Hybrid Search，保留分路排名。
- [ ] P2-T03 [P0] 实现可解释 RRF 参考函数，测试名次、缺失项、同分、重复项及原生结果差异。
- [ ] P2-T04 [P0] 实现 S4 批量重排、候选截断、上下文去重和配置选择，记录异常及各阶段耗时。
- [ ] P2-T05 [P0] 实现 exact 对照和 HNSW、Top-K、Payload Index 分组扫描，记录内存与索引状态。
- [ ] P2-T06 [P0] 完成 60 题人工核实与分组冻结，在开发集运行 S1～S4 消融，保存逐题结果和默认参数 ADR。
- [ ] P2-T07 [P1] 扩展至 100 题或增加独立过滤工作负载，保留原冻结版本。

**顺序与产出**　T01 → T02/T03 → T04 → T05 → T06，标注从 Phase 1 开始穿插。产出四策略、标注集和首份实测报告。**测试与验收**　A02 前四项及 A04，手算榜正确，快照无跨集重复，重排器真实参与。**风险与工作量**　小集合全扫和标签偏差按第 18～19 节处理，标注需预留复审时间。预计 4～6 人日。

### Phase 3 · LangGraph Agent Workflow 增强

**目标与前置**　提供快问、深度研究和有界补查。依赖 P1-T05、P2-T01～T04，正式评分需 P2-T06。**知识**　StateGraph、Conditional Edge、Send、Reducer、Subgraph、Structured Output、Checkpoint、Streaming 与异步取消。

**现有与新增**　改 `retrieval_graph/` 主子图及 `shared/state.py`、`shared/utils.py`。在图中增加校验和组织节点，新增 `evaluation/{generation_eval,agent_eval}.py`。

- [ ] P3-T01 [P0] 改 Router、State、Prompt 与计划校验，保证快问跳过 Planner、空计划安全回退，保留澄清和越界路径。
- [ ] P3-T02 [P0] 实现标识符保护的 S5 和子图 S6，显式传入 config、filters 和预算，证明步内并发与稳定聚合。
- [ ] P3-T03 [P0] 增加证据覆盖检查、缺口补查、Retry、Timeout、Token 与次数控制，以及统一停止原因。
- [ ] P3-T04 [P0] 组织限长证据和引用映射，生成简答与研究报告，处理冲突、无证据和失效引用。
- [ ] P3-T05 [P0] 接入异步 Checkpointer 和筛选后的流事件，验证重启续跑、同线程互斥、跨线程隔离与取消。
- [ ] P3-T06 [P0] 跑开发集六策略，建立生成和 Agent 评测，记录轨迹、断言支持情况及预算违规。
- [ ] P3-T07 [P1] 为每个研究步骤增加可展开的证据摘要与未覆盖事实清单。

**顺序与产出**　T01 → T02 → T03 → T04 → T05 → T06。产出完整三图、状态与事件契约、评测轨迹。**测试与验收**　A02、A05～A07，注入空计划、慢分支、重复结果、失效证据和重启，真实报告可回查。**风险与工作量**　异步配置传播和 checkpoint 版本不符时，先用小图锁定 API 行为，再接主图。预计 3～5 人日。

### Phase 4 · 模型服务与 MCP 集成

**目标与前置**　验证真实本地与远端服务，打通产品出站和 Coding Agent 入站。依赖 P1-T05、P3-T01～T05。**知识**　Ollama、OpenAI-compatible、Function Calling、MCP SDK、stdio、异步超时与白名单。

**现有与新增**　改 `shared/utils.py`、`retrieval_graph/{configuration,graph,state}.py`、`.env.example` 和 provider，新增 `mcp_tools/`、`benchmarks/inference_bench.py`、双客户端配置。

- [ ] P4-T01 [P0] 统一 role/profile 配置与错误类型，接通远端兼容端点，实测两端结构化输出、流、工具续答和超时。
- [ ] P4-T02 [P0] 实现流计时和吞吐统计，跑本地多并发、多长度冒烟，保存原始响应统计。
- [ ] P4-T03 [P0] 实现 Registry、本地比较函数、受限工具节点与日志，测试非法参数、拒绝及重复调用停止。
- [ ] P4-T04 [P0] 接通真实 Filesystem MCP Client，验证指定发布资料可读、越界和写操作被拒。
- [ ] P4-T05 [P0] 以 SDK 暴露三个知识库工具，覆盖发现、调用、错误、分页和禁止研究递归。
- [ ] P4-T06 [P0] 在 OpenCode 和 Codex 项目配置中接入 stdio Server，保留两个客户端的调用记录，Phase 5 再验证 HTTP 路径。
- [ ] P4-T07 [P1] 增加同一 provider 下的第二个本地模型和能力差异报告。

**顺序与产出**　T01 → T02/T03 → T04/T05 → T06。产出能力矩阵、MCP 配置和基础压测记录。**测试与验收**　A08、A10、A11，至少一个真实 Function Calling 循环，双端可调用。**风险与工作量**　缺少远端凭据、客户端信任限制或模型不支持工具时，保留真实联调缺口，替身用于独立开发。预计 3～4 人日。

### Phase 5 · 应用落地与工程完善

**目标与前置**　可从干净环境部署，完成 UI、API、工具与工程检查闭环。依赖 Phase 1～4 的契约和 P0-T05。**知识**　FastAPI、Pydantic、SSE、Streamlit、Docker Compose、pytest、Ruff、GitHub Actions、Skills。

**现有与新增**　改 `README.md`、`Makefile`、`.env.example`、`pyproject.toml`、`tests/` 和 MCP Server，新增 `api/`、`app.py`、Dockerfile、Compose、CI、Skills 和开发角色说明。

- [ ] P5-T01 [P0] 实现文档、搜索、问答、研究、健康接口及请求校验，MCP Server 切到只读 HTTP 客户端。
- [ ] P5-T02 [P0] 实现 SSE、断连处理、错误映射、配置和脱敏日志，串联 run_id 与图事件。
- [ ] P5-T03 [P0] 完成 Streamlit 三视图，逐项演示更新删除、策略调试、引用跳转和研究进度。
- [ ] P5-T04 [P0] 固定镜像和依赖，编写 Compose、持久卷、模型接入及备份恢复说明，验证重启。
- [ ] P5-T05 [P0] 补齐 pytest 单测、集成与 API 回归，设置本地质量检查和 CI，验证失败阻断。
- [ ] P5-T06 [P0] 落地四个 Skills、三个开发子 Agent 和跨会话记录，实际执行并复测两个 Coding Agent 的 MCP。
- [ ] P5-T07 [P1] 增加匿名化调试结果导出与并排策略比较。

**顺序与产出**　T01 → T02 → T03 → T04 → T05/T06，测试随功能同步提交。产出运行入口、演示界面、部署指南和开发工作流。**测试与验收**　A11～A14，按 README 从空数据目录完成一次部署、恢复、演示与交接。**风险与工作量**　宿主机网络、Windows 路径和 SSE 缓冲按实际平台冒烟，单 worker 避免重复加载。预计 3～4 人日。

### Phase 6 · 综合评测与项目交付

**目标与前置**　用冻结版本和真实数据完成最终验收。依赖 Phase 5 及评测集封存，所有 P0 遗留需列入验收记录。**知识**　消融、ANN、负载测试、TTFT、TPOT、吞吐、延迟分位数和结果解释。

**现有与新增**　复用 `evaluation/`、`benchmarks/`、`tests/`、`README.md` 与 STATUS，新增 `benchmarks/end_to_end_bench.py`、实验报告与架构说明。

- [ ] P6-T01 [P0] 冻结版本、语料和配置，在封存集跑六策略最终消融并复算指标。
- [ ] P6-T02 [P0] 重放 Qdrant 参数实验，核实索引状态、ANN Recall、延迟、内存及 RAG 质量差异。
- [ ] P6-T03 [P0] 完成生成与 Agent 最终评分，人工复核代表性引用、拒答、工具和计划执行。
- [ ] P6-T04 [P0] 跑 Ollama 正式矩阵与 API 端到端负载，保存逐请求数据和资源记录。
- [ ] P6-T05 [P0] 在新环境复现部署和演示，核对 A01～A14、许可证、贡献表、README 和交付清单。
- [ ] P6-T06 [P1] 给关键差异增加配对重采样区间并复核异常波动。

**顺序与产出**　冻结后 T01～T04 分批执行，独占设备避免负载干扰，最后 T05。产出发布候选、验收单、演示和实验档案。**测试与验收**　按第 25、28 节逐条签收，报告须能从原始文件重算。**风险与工作量**　遇到回归保留失败结果，修改后以新版本重新验证，必要时补独立测试集。预计 2～4 人日，另计无人值守运行时间。

### Phase 7 · 可选增强

**目标与前置**　核心已交付后针对已测瓶颈逐项探索，全部 P2。**知识**　GPU 推理、Prefix Caching、向量量化、调度与上游贡献规范。

**现有与新增**　按实验调整 `model/provider.py`、`rag/qdrant_store.py`、`researcher_graph/graph.py`、`benchmarks/` 与 ADR，只新增必要的实验配置及报告。

- [ ] P7-T01 [P2] 硬件符合要求时部署 vLLM，复用兼容接口与服务基准，注明模型和量化差异。
- [ ] P7-T02 [P2] 固定输入与并发，对照共享前缀、非共享前缀和缓存开关。
- [ ] P7-T03 [P2] 在独立集合比较向量量化前后的精确对照、内存和检索质量。
- [ ] P7-T04 [P2] 仅对无依赖研究步骤试验并行执行，复测预算、证据覆盖和尾延迟。
- [ ] P7-T05 [P2] 让 Coding Agent 可检索已批准 ADR 与实验摘要，验证过期决策标记与隐私边界。
- [ ] P7-T06 [P2] 核实上游仍活跃后整理最小复现、测试和通用修复，按项目贡献流程准备补丁，获授权后再对外提交。

**顺序与产出**　先确认瓶颈，T02 依赖 T01，其他独立。每项提交单独报告或补丁。**测试与验收**　同基线对照、可回滚、核心回归通过，未运行标明原因。**风险与工作量**　GPU 不足或收益不明确时停止该实验。每项 1～3 人日，单独预算，不影响发布。

## 24. 任务依赖关系与优先级

| 时间盒 | 主线依赖 | 可提前进行 | 退出条件 |
|---|---|---|---|
| 第 1 周 | Phase 0 → P1-T01～T04 | 模型获取、远端账号可用性核查、标注 | 可追溯基线，首批文档可写可查 |
| 第 2 周 | P1-T05～T06 → Phase 2 | 开发集标注、索引状态观察、模型能力探测 | Dense 闭环、四策略和初始参数报告 |
| 第 3 周 | Phase 3 → P4-T01～T04 | 工具契约、API schema 与 UI 草图 | 六策略、研究与工具主路径可测 |
| 第 4 周 | P4-T05～T06 → Phase 5 → 启动 Phase 6 | 部署文档、回归与报告整理 | 检查完整演示，冻结可验收版本，列出未通过项 |
| 补充窗口 | Phase 6 剩余实测及验收 | 按真实缺口安排 | A01～A14 有证据，P2 单独立项 |

四周约 20 人日是初始时间盒。Phase 0～6 的 P0 自下而上估计 **21～31 人日**，按单人顺序执行预留 1～11 人日调整空间，额外服务等待另记。每周根据实际完成项更新 STATUS。先去掉 P1、P2 和界面装饰，再缩减非必要实验组合。硬性验收未通过时顺延，不以演示代替验收。

**跨阶段依赖**。P0-T04 的旧云服务不阻塞本地新路径，但保留基线缺口。P2-T05 与 P3-T01 可独立推进。P3-T02 依赖可用的结构化模型，若 P1-T05 探测失败则提前处理 P4-T01 的本地部分。P4-T05 的工具契约先通过进程内测试，P5-T01 后才可签收最终 HTTP 链路。P6-T01 依赖 P2-T06、P3-T06 和冻结清单，P7 不得反向成为 P0 依赖。

**最小派工格式**　给 Coding Agent 指定一个 ID、对应章节、前置证据、允许修改路径和验收编号。例如 P2-T03 只动 `rag/search.py` 及对应测试，输入 P2-T02 的分路排名，输出参考融合、手算测试和服务端差异说明，禁止顺带改编码模型。结束时提供变更文件、命令、结果、未验证项和下一 ID。

## 25. 测试与验收标准

**测试层次**。默认离线跑配置、切分、ID、融合、指标、Reducer、预算、路由、工具权限与 API 契约。服务集成用隔离 Qdrant、SQLite 临时库和真实 MCP。真实模型和负载测试独立显式运行。保留失败日志并清理测试集合。计划基础命令为 `uv run python -m pytest tests/unit_tests`、`uv run python -m pytest tests/integration_tests`、`uv run ruff check .`、`uv run ruff format --check .` 和 `uv run mypy --strict src`，服务和 legacy 测试需显式分组并写入 README。

以下均为待验项目。每项须记录版本、日期、环境、命令或操作、预期、实测、附件和结论。允许“通过、失败、阻塞、未测”，仅“通过”可勾选。性能不预设提升幅度，优先检查正确性、可重复性与证据质量。

- [ ] A01 文档生命周期。MD、TXT、文本 PDF 各走上传、取文、重复上传、更新、删除，核对目录和真实点数。中途中断能恢复，跨来源同文不误删，空文件不写样例。
- [ ] A02 六种策略。S1～S6 对同一问题可单独选择，调用记录证明启用和禁用的组件正确。RRF 手算、同分、去重、过滤和引文定位测试全部通过。
- [ ] A03 评测复现。至少 50 道人工核实题覆盖五类，开发和测试分组无交叉。固定排名重算指标一致，六策略同集报告含 Recall、MRR、NDCG、P50/P95、失败和消融说明。
- [ ] A04 Qdrant。真实批写、过滤、原生 Hybrid 和参数实验可复跑，确认 HNSW 路径，分别报告 ANN 与 RAG Recall、延迟、构建时间和内存。未确认索引时不得签收调优结论。
- [ ] A05 工作流。真实简单问答跳过计划，至少一个复杂任务跨两份资料完成多步报告。轨迹可证实步骤顺序、并发与计划执行，生成及 Agent 全套指标可查。
- [ ] A06 证据。无答案、冲突、过期和越界引用夹具均按预期处理。补查最多一次，验收样例的每个引用均能定位正确版本并支持相邻陈述，无效来源不得作为有效引文输出。
- [ ] A07 执行控制。重启后恢复未完成步骤，隔离不同 thread，保留剩余预算。故障注入覆盖超时、空计划、断连与重复分支，所有测试均有终止原因且无超预算循环。
- [ ] A08 模型能力。Ollama 实际推理、获准远端实际调用和配置切换通过。每端有 Structured Output、Function Calling、Streaming 与错误测试记录，核心角色具备实测可用能力，禁止隐式外发。
- [ ] A09 推理和端到端。至少两个并发档和两个可运行输入长度有真实记录，TTFT、TPOT、Token/Request Throughput、P50/P95 可复核，附失败率、硬件和版本。vLLM 不参加核心门槛。
- [ ] A10 工具出站。模型真实发起自定义函数调用，MCP Client 成功读取获准外部资料。写操作、非法参数、越界、超时、重复和超限均得到受控结果与脱敏日志。
- [ ] A11 工具入站。OpenCode 和 Codex 均能发现三工具并完成搜索与取文，至少一个客户端完成 research_topic。最终走真实只读 API，无嵌套研究、无写权限。
- [ ] A12 应用。UI 和 API 完成第 2 节演示，支持文件管理、搜索、问答、研究、工具、策略切换、流与来源跳转。验证错误、取消、日志关联和敏感字段过滤。
- [ ] A13 工程。按 README 从干净环境完成锁定安装、构建、部署、健康检查、持久化重启和回归。核心自动化测试通过，服务集成结果与跳过项分列。
- [ ] A14 辅助开发。AGENTS、双端配置、四个 Skills、三个开发角色有各自执行样例。Hook 或等价检查实际拦截一次失败，CI 成功记录可查，新会话依据 STATUS 和 ADR 复现上一条测试并找到下一个 ID。

## 26. 项目复杂度控制与风险管理

新增核心业务逻辑约 2000～4000 行作为审查参考，按入库检索、图增强、模型工具、API/UI 分组统计。单列复用行、测试、评测脚本、配置和文档。超出预期先审查重复代码、无用兼容层和可选范围，不牺牲关键断言或审计能力。

| 风险与发现信号 | 处理及回退 | 核查任务 |
|---|---|---|
| 上游提交不明、缺少工作流或锁 | 固定快照与许可，记录来源不确定性，CI 首次运行另存证据 | P0-T01、P5-T05 |
| 原栈解不出或新 API 弃用 | 原栈与产品分别锁定，用导入、构图、结构化和 wheel 测试决定最小迁移 | P0-T02～T04 |
| BGE、重排和 LLM 争用内存 | 小 batch、串行加载、缩短候选、限制服务并发。更换模型后重新评测 | P1-T03、P2-T04、P4-T02 |
| 索引和目录不一致 | pending 回收、活动版本复核、旧集合回切，备份与恢复演练 | P1-T04、P5-T04 |
| 并行放大调用量或死循环 | 全局预扣预算、超时取消、恢复不清零、工具禁止回调自身 | P3-T03、P4-T03 |
| 引文错误、提示注入或资料外发 | 白名单、证据与指令分离、模型出口限制、失效检查和负例回归 | P3-T04、P4-T04 |
| 评测样本少、全扫或缓存污染 | 分组冻结、精确对照、索引核对、冷热分测。结果不支持时不作因果推断 | P2-T05、P6-T01～T04 |
| 远端或 Coding Agent 未获配置 | 提前检查账号、可信目录和 SDK 版本。保留未通过项及替身测试边界 | P4-T01、P4-T06 |
| 单机并发和故障恢复不足 | 明示演示规模、单写者、限流和持久卷，记录容量边界后再评估扩展 | P5-T04、P6-T04 |

## 27. 上游已有功能与自主开发贡献对照表

以下是未来归属口径。最终只将有变更记录和验收证据的工作计入已完成贡献。

| 归属 | 内容 | 证明材料 |
|---|---|---|
| 原项目直接继承 | 图入口与主从关系、已有三路由逻辑、计划迭代、生成查询及 Send 扇出模板、原测试样例 | 上游地址、快照哈希、LICENSE、第 5 节路径 |
| 基于原项目改造 | 研发领域分流、普通问答、空计划保护、证据 Reducer、子图配置、引用整理、模型工厂和预算 | 对应图节点 diff、前后行为测试、运行轨迹 |
| 自主设计与实现 | 版本目录和补偿、双路检索策略组合、RRF 参考实现、证据校验、工具策略、双向 MCP 业务接口、API/UI、评测及开发规范 | 任务 ID、代码、测试、ADR 和演示 |
| 第三方直接提供 | LangGraph 的 StateGraph、Send、Checkpointer、流与重试机制，LangChain 的消息和模型封装，BGE 权重、Qdrant 的 HNSW 与原生融合，Ollama/vLLM 推理、MCP SDK、FastAPI 和 Streamlit | 依赖锁、模型 revision、第三方许可与配置 |
| 自主实验与优化 | 领域标注、消融设计、过滤与 ANN 对照、推理负载、端到端测量、参数取舍和负结果 | 数据版本、命令、逐请求数据、统计报告及复现记录 |

RRF 算法、预训练模型、数据库索引和协议本身均沿用已有技术。贡献陈述限定为具体实现、集成、测试与实测结论，不预填提升比例。

## 28. 最终交付物清单

- [ ] D01 提供可追溯的源码版本、上游说明、原 LICENSE、第三方清单、依赖锁与兼容性记录。
- [ ] D02 提供 README、无密钥的环境模板、Dockerfile、Compose、模型准备、备份恢复和故障排查手册。
- [ ] D03 提供三个图、六策略、文档管理、模型适配、双向 MCP、API、UI 与可分发演示数据。
- [ ] D04 提供本计划、实际架构和接口文档、ADR、STATUS、AGENTS、Skills、开发角色、双客户端配置及质量检查记录。
- [ ] D05 提供人工标注规范、分组与快照清单、三类评测和三类基准脚本、真实原始记录及脱敏报告。受限语料只列授权位置和哈希。
- [ ] D06 提供自动化测试、CI 记录、A01～A14 证据索引、演示脚本、已知限制和自主贡献总结。

## 29. 可选增强方向

Phase 7 由数据触发。推理成为主要瓶颈且有 GPU 时优先 P7-T01～T02，内存受限评估 P7-T03，独立步骤等待明显再做 P7-T04。跨会话查找决策困难时执行 P7-T05，有独立、可复现且适合回馈社区的问题时执行 P7-T06。每项都要有原基线、资源成本、退出条件和回退路径，不改变核心验收口径。
