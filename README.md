# Agent RAG 系统

基于 ReAct 范式的技术文档智能问答 Agent：员工提问 → Agent 自主检索知识库 → 溯源作答。支持文档增删改、离线文档增量同步、多轮对话记忆。

## 项目结构

```
agent_rag/
├── main.py                   # 入口：主菜单（添加/管理文档 / 进入聊天）
├── build_knowledge_base.py   # 离线增量同步：逐文件对比哈希，只重建变化的文档
├── core/
│   ├── rag_engine.py         # 文档加载、分块、向量化、检索
│   ├── document_manager.py   # 文档生命周期（动态增删改 + 离线目录同步、去重、并发锁）
│   ├── context_manager.py    # 多轮记忆（策略模式：抽象基类 + 滑动窗口）
│   ├── config_manager.py     # pydantic 配置加载与校验
│   ├── llm_client.py         # LLM 客户端抽象（openai/ollama、重试、流式）
│   └── evaluator/            # RAG 评估体系（三层）
│       ├── metrics.py        # ① 检索定位：P@K / R@K / MRR / nDCG
│       ├── content_judge.py  # ② 检索内容：Content@K（LLM 判相关度）
│       ├── judge.py          # ③ 生成质量：Faithfulness / Relevance
│       └── report.py         # Markdown 报告渲染
├── agent/
│   ├── react_agent.py        # ReAct 循环 Thought→Action→Observation
│   └── tool_executor.py      # 工具注册与执行
├── tools/
│   └── rag_tool.py           # 知识库检索工具（答案溯源）
├── utils/                    # 日志、异常体系、重试、校验
├── config/config.yaml        # 应用配置（环境变量可覆盖）
├── scripts/
│   └── run_evaluation.py     # 评估编排：一键跑完三层评估并生成报告
├── data/
│   ├── docs/                 # 知识库源文档（10 篇技术文档）
│   ├── eval/
│   │   ├── test_set.json     # 测试集（doc + key_sections 两级标注）
│   │   └── reports/          # 评估报告及明细
│   └── doc_registry.json     # 文档注册表：路径/内容哈希/来源/分块参数（构建时生成）
├── tests/                    # 单元测试 + 集成测试
└── qdrant_storage/           # 向量库持久化（构建时生成）
```

## 快速开始

准备 Python 环境（项目现有环境使用 Python 3.12）、已安装的 Ollama，以及可用的 LLM 服务。以下命令适用于 Linux/macOS；Windows 可使用 WSL。Ollama 即使在使用远程 LLM 时也需要运行，因为 embedding 使用本地 Ollama 模型。

```bash
# 1. 依赖
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置：复制模板，然后按下方说明编辑 .env 和重排配置
cp .env.example .env

# 3. 在单独终端启动 Ollama（若服务已运行则无需重复启动）
ollama serve

# 在当前终端准备 embedding 模型
ollama pull bge-m3

# 4. 构建知识库（首次全量；之后逐文件对比哈希，只重建新增或变化文档）
python build_knowledge_base.py
#    分块参数变更或需要强制重建全部离线文档时：python build_knowledge_base.py --force

# 5. 启动
python main.py
```

`.env` 中需要设置 `LLM_PROVIDER`、`LLM_MODEL_ID`、`LLM_API_KEY` 和 `LLM_BASE_URL`：当前配置加载器要求四个变量均存在。使用 OpenAI 官方接口时可设置 `LLM_BASE_URL=https://api.openai.com/v1`；使用兼容接口时填写对应服务地址。当前 `config/config.yaml` 直接引用上述变量，请使用这些确切名称。使用 Ollama 作为 LLM 时，仍需设置 `LLM_API_KEY` 和 `LLM_BASE_URL`（可分别填 `unused` 和 `http://localhost:11434`），并拉取 `LLM_MODEL_ID` 对应的本地模型。

默认启用 LLM 重排，`config/config.yaml` 的 `rag.rerank_model` 默认为 `deepseek-chat`。请将它改为当前 LLM 服务支持的模型，或将 `rag.rerank_enabled` 设为 `false`；重排调用失败时会回退到原召回顺序。

PDF 和 Word 文档转换需要 MarkItDown 的可选依赖，可按需安装：`pip install 'markitdown[pdf,docx]'`。转换效果取决于文档内容和格式。

## 使用说明

启动后进入主菜单：

- **1. 添加文档到知识库** — 支持 PDF / Markdown / TXT / Word，增量入库不重建；同一路径或相同内容（含换路径的副本）都会识别并拒绝重复添加
- **2. 管理已添加文档** — 查看已入库列表，支持整篇更新与移除；更新先写新版本再删旧版本，写入失败不会造成知识空窗
- **3. 进入聊天** — 多轮对话记忆（滑动窗口保留最近 5 轮）；退出聊天再进入记忆保留，关闭程序后清空
- **4. 退出**

短期记忆的窗口大小可通过 `context.window_size` 配置。长期记忆默认开启，达到质量阈值的问答会写入 Qdrant 的独立集合，跨程序重启保留；可通过 `rag.long_term_memory_enabled` 关闭。知识库和长期记忆默认都保存在本地 `qdrant_storage/`，该目录不随仓库分发。

答案溯源：检索片段只带文档/章节信息传入模型，模型不需要写来源编号；回答结束后系统用 embedding + IDF 词项覆盖度逐句匹配本轮来源并自动补 `[n]`，再打印「参考来源」与「答案-来源对应」。

Agent 达到最大迭代次数仍没有形成最终答案时，明确返回“抱歉，我无法在限定步骤内完成任务”，不会用已有片段强行拼答案，避免把幻觉包装成结论。

## 测试

```bash
pytest                 # 运行全部测试并生成覆盖率报告（htmlcov/）
```

## 评估体系

项目配备**三套测试集 + 统一评估脚本**，量化覆盖 Agent 的检索、生成、记忆三大能力。

### 测试集（708 题）

| 测试集 | 题数 | 数据来源 | 考察能力 |
|--------|:---:|---------|---------|
| 自建测试集 | 38 | `data/docs/` 10 篇技术文档 | 端到端：检索+生成+工具调用+拒答+模糊处理 |
| CRUD-RAG | 200 | 中文新闻问答基准 | 纯检索质量（MRR/Recall/nDCG） |
| LongMemEval | 470 | 中文跨会话记忆基准 | 长期记忆检索（recall_any@K） |

仓库包含三套测试题及合并后的题目文件，但不包含评估所需的 benchmark 原始语料或预建向量库。原始语料下载到 `data/eval/benchmarks/`，该目录被 Git 忽略；首次准备评估数据需要联网。下载地址以 `scripts/load_crud_rag.py` 和 `scripts/load_longmemeval.py` 为准。

### 一键使用

```bash
# 1. 首次下载原始数据并导入向量库
./setup_eval.sh --download

# 2. 运行统一评估（708 题，输出 0-100 总分）
./run_eval.sh --full
```

准备数据前请完成快速开始中的配置、启动 Ollama 并构建知识库。脚本使用 `.venv/bin/python`，需要保留该虚拟环境路径。导入会调用 embedding 模型并重建 benchmark 集合；运行时间取决于硬件和数据下载速度。完整评估还会多次调用 LLM，可能产生费用并耗费较长时间。

本地已有原始语料时，可运行 `./setup_eval.sh` 重新导入；数据和集合准备完成后可直接运行评估。

### 总分构成（0-100）

| 维度 | 权重 | 指标 |
|------|:---:|------|
| 检索质量 | 40% | CRUD-RAG 的 MRR(15%) + nDCG(10%) + Recall(10%) + 自建集检索(5%) |
| 端到端能力 | 30% | Faithfulness(12%) + Relevance(12%) + 工具成功率(3%) + 效率(3%) |
| 长期记忆 | 30% | LongMemEval 的 recall_any@K(30%) |

评估结果输出到 `data/eval/reports/full_eval_时间戳.md`（报告）和 `.json`（明细）。

### 答案级溯源指标（诊断，不计入总分）

`scripts/run_full_evaluation.py --only-e2e` 会在 38 题端到端集上额外评估答案引用质量：

- `valid_citation_rate`：答案中的引用编号是否存在；无引用记 0；
- `citation_coverage`：答案中匹配到来源的句子比例；
- `citation_support_score`：句子词项被命中片段覆盖的比例（IDF 加权，确定性、可复现）；
- `--with-llm-judge` 可额外跑 LLM 归因判断，作为参考指标单独列出。

这几项都是诊断指标，不改变 40/30/30 的总分权重，保证与历史结果可对比。

### 评估脚本说明

| 脚本 | 作用 |
|------|------|
| `setup_eval.sh` | 一键准备：索引 CRUD-RAG + LongMemEval 到向量库，合并测试集 |
| `run_eval.sh` | 评估入口：`--full` 统一评估，`--crud` 只跑检索，默认只跑端到端 |
| `scripts/run_full_evaluation.py` | 统一评估主脚本，分流三类测试集并加权汇总；`--only-e2e` 只跑 38 题端到端并输出溯源指标 |
| `scripts/load_crud_rag.py` | CRUD-RAG 数据导入（默认读本地，`--download` 联网） |
| `scripts/load_longmemeval.py` | LongMemEval 数据导入（默认读本地 .gz，`--download` 联网） |
| `scripts/merge_eval_sets.py` | 合并三个测试集为 `full_eval_set.json` |

### 旧版评估脚本（保留）

- `scripts/run_agent_evaluation.py`：端到端评估（只跑自建集，38 题）
- `scripts/run_retrieval_comparison.py`：检索模式对比（vector / hybrid / rerank）

### 三层评估指标（`core/evaluator/`）

| 层 | 回答的问题 | 指标 | 方式 |
|----|-----------|------|------|
| ① 检索定位 | 有没有找对文档/章节 | P@K / R@K / MRR / nDCG | 纯函数，文档名相等 + 章节子串两级命中 |
| ② 检索内容 | 片段内容是否真的包含答案 | Content@K | LLM 判相关度 0/1/2 |
| ③ 生成质量 | 答案是否忠实、是否答到点上 | Faithfulness / Relevance | LLM-as-Judge |

## 设计取舍

- **文档菜单在聊天初始化之前**：Qdrant 本地模式独占锁，聊天运行时占用存储目录，文档增删改需在锁空闲时进行
- **记忆对象放菜单层**：退出聊天记忆保留；`BaseContextStrategy` 抽象基类预留磁盘持久化，换实现调用方零改动
- **增量添加先写库成功、后写注册表**：任一环节失败不留脏数据，注册表始终是向量库的真实反映
- **全局内容去重**：路径指纹 + 全文 SHA256 双重校验，同一篇文档换路径复制也会被识别；更新采用整篇替换，先写新版本再清理旧版本
- **离线文档增量同步**：逐文件对比内容哈希与分块参数，只重建变化的文件；集合不删除，动态文档不受影响。注册表用 `origin` 区分离线/动态来源，源文件删除时只清理对应离线条目
- **旧版合并构建平滑迁移**：首次增量同步会清理旧版"多文件合并"产生、没有 `source_file` 的遗留点，再按文件重建
- **离线构建与动态添加双通道统一溯源**：离线文档注入"文档来源"标题根，动态文档使用 `source_file`；检索格式化层统一提取"文档名 + 章节路径"

## License

README 中原标注为 MIT；仓库目前未包含完整的许可证文件，具体授权条款请由项目权利人确认并补充。
