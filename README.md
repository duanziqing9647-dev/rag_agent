# Agent RAG：技术文档问答 Agent

面向技术文档的 RAG + ReAct Agent。提问后 Agent 自主检索本地知识库，并用检索片段逐句溯源作答。Python 3.12，embedding 与向量库全部跑在本地（Ollama + Qdrant）。

三套测试集共 **708 题**（自建 38 + CRUD-RAG 200 + LongMemEval 470）｜混合召回 + LLM 重排把 **MRR 从 0.517 提到 0.867**｜**OceanBase 数据库大赛 2026（第六届）四川省第 1 名、全国第 26 名**

## 这是什么

通用大模型答不了内部技术文档：整篇塞进上下文会超长，让它自由发挥又会编造。这个系统把文档切块入向量库，检索时用 bge-m3 向量和 BM25 双路召回、RRF 融合、LLM 重排取前 3 段，再由 ReAct Agent 决定检索几次、要不要继续追问。回答里每个 `[n]` 都是系统在答案生成后逐句匹配来源补上的，不是模型自己标的。embedding 和向量库都在本地跑，文档不发往第三方；LLM 既能用本地 Ollama，也能接兼容 OpenAI 接口的服务。水平用 708 题评估集量化，检索排序从 MRR 0.517 做到 0.867。

## 快速开始

运行前提：

- Python 3.12，建议先建虚拟环境（`python -m venv .venv && source .venv/bin/activate`）。
- **Ollama 必须先在另一个终端启动**（`ollama serve`）。embedding 走本地 Ollama 的 bge-m3，即使用远程 LLM 也不能省。
- 根目录 `.env`：复制 `.env.example`，填 `LLM_PROVIDER`、`LLM_MODEL_ID`、`LLM_API_KEY`、`LLM_BASE_URL` 四个变量（配置加载器要求四个都存在）。用 Ollama 当 LLM 时，`LLM_API_KEY` 填 `unused`、`LLM_BASE_URL` 填 `http://localhost:11434`。
- 默认开启 LLM 重排，`rag.rerank_model` 为 `deepseek-chat`。换成你的服务支持的模型，或把 `rag.rerank_enabled` 设为 `false`；重排调用失败会回退到召回原序。

```bash
pip install -r requirements.txt
ollama pull bge-m3
python build_knowledge_base.py
python main.py
```

构建会写入 `qdrant_storage/`（不随仓库分发）。之后每次只逐文件比对内容哈希、重建新增或变化的文档；换分块参数或要全量重建时加 `--force`。`main.py` 是主菜单：添加文档 / 管理已添加文档 / 进入聊天 / 退出。

## 架构

| 模块 | 职责 |
|------|------|
| `core/rag_engine.py` | 文档加载、分块、向量化与检索编排 |
| `core/retrievers/` | 向量、BM25、RRF 混合、LLM 重排四种召回，共用同一个 `retrieve` 接口 |
| `core/bm25_index.py` | BM25 关键词打分的索引与查询 |
| `core/document_manager.py` | 文档增删改、离线目录同步、内容去重、并发锁 |
| `core/query_processor.py` | 意图分类、复杂问题分解、查询改写 |
| `core/context_manager.py` | 短期多轮记忆（滑动窗口，策略模式） |
| `core/long_term_memory.py` | 长期记忆入库与跨会话召回 |
| `core/llm_client.py` | LLM 客户端抽象（openai / ollama，重试、流式） |
| `core/config_manager.py` | pydantic 配置加载与校验 |
| `core/evaluator/` | 三层评估与报告渲染 |
| `agent/react_agent.py` | ReAct 循环 Thought → Action → Observation |
| `agent/tool_executor.py` | 工具注册与执行 |
| `tools/rag_tool.py` | 把知识库检索包成 Agent 可调用的工具 |
| `scripts/` | 评估编排、benchmark 导入、对比实验 |
| `utils/` | 日志、异常体系、重试、校验 |

## 核心设计

**1. 本地向量库的独占锁**
- 约束：Qdrant 本地文件模式同一时刻只允许一个进程持有存储目录，聊天运行时锁被占住。
- 做法：主菜单里文档增删改排在最前，进入聊天才初始化 RAG 引擎，聊天期间不再碰文档管理。
- 结果：不需要额外的锁或排队机制，也不会出现写入时锁冲突。

**2. 增量添加先写库、后写注册表**
- 约束：向量库和 `doc_registry.json` 是两个独立存储，任一步失败都会留下不一致。
- 做法：固定顺序，向量写入成功后才更新注册表。更新采用整篇替换，先写新版本、成功后再删旧版本。
- 结果：注册表始终是向量库的真实反映；写入失败时旧版本还在，不会出现知识空窗。

**3. 全局内容去重**
- 约束：只按路径判重，同一篇文档换个路径或文件名复制进来就会被当成新文档。
- 做法：路径指纹 + 全文 SHA256 双重校验，命中任一即拒绝。
- 结果：同一内容不会在库里出现两份，也就不存在重复片段挤占 top 3 的情况。

**4. 离线与动态两条写入通道，统一溯源**
- 约束：批量同步和运行时单篇添加是两条写路径，元数据不一致溯源就会断。
- 做法：注册表用 `origin` 区分来源；离线文档注入"文档来源"标题根，动态文档用 `source_file`；检索格式化层统一提取"文档名 + 章节路径"。离线同步逐文件比对内容哈希与分块参数，只重建变化的文件，源文件删除时只清理对应离线条目。
- 结果：两种来源的回答格式一致，读者能定位到具体文档和章节。

**5. 重排只采纳榜首**
- 约束：LLM 重排整体提升排序，但会把标注文档挤出 top 3，覆盖率反而下降。
- 做法：`rerank_top1_anchor` 只采纳重排第一名，其余槽位按召回原序回填。
- 结果：CRUD-RAG R@3 从 0.850 升到 0.884，技术文档集 R@3 从 0.684 升到 0.711。

**6. 答案后置溯源**
- 约束：让模型自己写引用编号，编号错位或凭空编号都难校验。
- 做法：检索片段只带文档和章节信息传给模型，模型不写编号；回答结束后用 embedding + IDF 词项覆盖度逐句匹配本轮来源，自动补 `[n]`。
- 结果：引用由系统计算而非模型自述，确定性、可复现，不随模型输出漂移。

## 评估体系

三套测试集 + 统一评估脚本，量化覆盖 Agent 的检索、生成、记忆三大能力。

### 测试集（708 题）

| 测试集 | 题数 | 数据来源 | 考察能力 |
|--------|:---:|---------|---------|
| 自建测试集 | 38 | `data/docs/` 10 篇技术文档 | 端到端：检索 + 生成 + 工具调用 + 拒答 + 模糊处理 |
| CRUD-RAG | 200 | 中文新闻问答基准 | 纯检索质量（MRR / Recall / nDCG） |
| LongMemEval | 470 | 中文跨会话记忆基准 | 长期记忆检索（recall_any@K） |

仓库包含三套测试题和合并后的 `full_eval_set.json`，但不含 benchmark 原始语料和预建向量库（`data/eval/benchmarks/` 被 Git 忽略），首次准备数据需要联网。

### 一键评估

```bash
./setup_eval.sh --download   # 首次：下载原始数据并导入向量库
./run_eval.sh --full         # 跑满 708 题，输出 0-100 总分
```

脚本用 `.venv/bin/python`，需要保留该虚拟环境路径。结果输出到 `data/eval/reports/full_eval_时间戳.md` 和同名 `.json`。完整评估会多次调用 LLM，可能产生费用并耗时较长。

### 总分构成（0-100）

| 维度 | 权重 | 指标 |
|------|:---:|------|
| 检索质量 | 40% | CRUD-RAG 的 MRR(15%) + nDCG(10%) + Recall(10%) + 自建集检索(5%) |
| 端到端能力 | 30% | Faithfulness(12%) + Relevance(12%) + 工具成功率(3%) + 效率(3%) |
| 长期记忆 | 30% | LongMemEval 的 recall_any@K(30%) |

### 关键实验

| 实验 | 指标 | 对照 | 采纳 |
|------|------|:---:|:---:|
| 重排开关（向量 + BM25 混合召回 vs 再加 LLM 重排） | MRR | 0.517 | 0.867 |
| `rerank_top1_anchor`（完全采用重排 vs 只采纳榜首） | CRUD-RAG R@3 | 0.850 | 0.884 |
| 同上 | 技术文档 R@3 | 0.684 | 0.711 |
| `rerank_max_chunk_chars` 从 300 调到 600 | MRR | 0.882 | 0.848（变差，保留 300） |

### 三层评估指标（`core/evaluator/`）

| 层 | 回答的问题 | 指标 | 方式 |
|----|-----------|------|------|
| ① 检索定位 | 有没有找对文档 / 章节 | P@K / R@K / MRR / nDCG | 纯函数，文档名相等 + 章节子串两级命中 |
| ② 检索内容 | 片段里是否真的包含答案 | Content@K | LLM 判相关度 0/1/2 |
| ③ 生成质量 | 答案是否忠实、是否答到点上 | Faithfulness / Relevance | LLM-as-Judge |

另有答案级溯源诊断指标（`valid_citation_rate`、`citation_coverage`、`citation_support_score`），由 `scripts/run_full_evaluation.py --only-e2e` 在 38 题端到端集上输出。它们不计入 40/30/30 权重，保证与历史结果可对比。

### 评估脚本

| 脚本 | 作用 |
|------|------|
| `setup_eval.sh` | 准备数据：索引 CRUD-RAG + LongMemEval，合并测试集 |
| `run_eval.sh` | 评估入口：`--full` 统一评估，`--crud` 只跑检索，默认只跑端到端 |
| `scripts/run_full_evaluation.py` | 统一评估主脚本，分流三类测试集并加权汇总 |
| `scripts/load_crud_rag.py` | CRUD-RAG 导入（默认读本地，`--download` 联网） |
| `scripts/load_longmemeval.py` | LongMemEval 导入（默认读本地 .gz，`--download` 联网） |
| `scripts/merge_eval_sets.py` | 合并三套测试集为 `full_eval_set.json` |

## 项目结构

```
.
├── main.py                     # 入口：主菜单（文档管理 / 进入聊天）
├── build_knowledge_base.py     # 离线增量同步：逐文件对比哈希，只重建变化的文档
├── setup_eval.sh               # 评估数据准备
├── run_eval.sh                 # 评估入口
├── requirements.txt
├── pytest.ini
├── agent/
│   ├── react_agent.py          # ReAct 循环
│   └── tool_executor.py        # 工具注册与执行
├── core/
│   ├── rag_engine.py           # 加载、分块、向量化、检索编排
│   ├── document_manager.py     # 文档生命周期、目录同步、去重、并发锁
│   ├── bm25_index.py           # BM25 索引与打分
│   ├── query_processor.py      # 意图分类、分解、改写
│   ├── context_manager.py      # 短期记忆（滑动窗口）
│   ├── long_term_memory.py     # 长期记忆
│   ├── llm_client.py           # LLM 客户端抽象
│   ├── config_manager.py       # 配置加载与校验
│   ├── retrievers/             # 向量 / BM25 / 混合 / LLM 重排
│   └── evaluator/              # 三层评估与报告
├── tools/
│   └── rag_tool.py             # 知识库检索工具
├── utils/                      # 日志、异常、重试、校验
├── scripts/                    # 评估与数据导入脚本
├── tests/
│   ├── unit/
│   └── integration/
├── config/
│   └── config.yaml             # 应用配置（环境变量可覆盖）
└── data/
    ├── docs/                   # 知识库源文档（10 篇）
    ├── eval/
    │   ├── test_set.json              # 自建 38 题
    │   ├── crud_rag_test_set.json     # CRUD-RAG 200 题
    │   ├── longmemeval_test_set.json  # LongMemEval 470 题
    │   ├── full_eval_set.json         # 合并后 708 题
    │   └── reports/                   # 评估报告与明细
    └── doc_registry.json       # 文档注册表（构建时生成）
```

为便于阅读，`core/retrievers/`、`core/evaluator/`、`scripts/`、`tests/unit`、`tests/integration`、`utils/` 只列到目录，`__init__.py` 一并省略；`qdrant_storage/`、`logs/` 这类运行时产物不在图中。

## 已知限制

- **只有 CLI，没有 HTTP 接口。** 交互走 `main.py` 的主菜单，没有服务化封装，接不了前端或 IM。对外提供服务得另加一层 API。
- **Qdrant 是本地文件模式，单进程。** 存储目录有独占锁，不能多进程或多实例并发写，这也是文档管理被排在聊天初始化之前的原因。要并发得换 Qdrant server 模式。
- **评估语料不随仓库分发。** 三套测试题在仓库里，但 CRUD-RAG / LongMemEval 的原始语料和预建向量库没有，首次评估必须联网下载并重新导入。
- **重排依赖外部 LLM。** 默认每轮检索多一次 LLM 调用，延迟和费用都随之外移；模型不可用或关闭重排时只能退回召回原序，排序质量回到未重排水平。
- **PDF / Word 转换的可选依赖没写进 `requirements.txt`。** 需要手动装：`pip install 'markitdown[pdf,docx]'`，否则只能读 Markdown 和 TXT。
- **示例知识库只有 10 篇短章节文档。** 分块 300 / 重叠 50 / top_k 3 是按这个规模调的，换成长文档或大库需要重新验证。
