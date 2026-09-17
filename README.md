# Agent RAG 系统

基于 ReAct 范式的技术文档智能问答 Agent：员工提问 → Agent 自主检索知识库 → 溯源作答。支持文档动态添加、多轮对话记忆。

## 项目结构

```
agent_rag/
├── main.py                   # 入口：主菜单（添加文档 / 进入聊天）
├── build_knowledge_base.py   # 离线构建：合并 docs → 分块 → 向量化入库
├── core/
│   ├── rag_engine.py         # 文档加载、分块、向量化、检索
│   ├── document_manager.py   # 文档增量管理（add/list/remove、去重、并发锁）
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
│   │   └── report_*.md       # 评估报告（运行生成）
│   └── knowledge.txt         # 合并文本（构建时生成）
├── tests/                    # 单元测试 + 集成测试
└── qdrant_storage/           # 向量库持久化（构建时生成）
```

## 快速开始

```bash
# 1. 依赖
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置：复制模板，填写 LLM provider / model / api key
cp .env.example .env

# 3. 启动 Ollama 并准备 embedding 模型
ollama serve
ollama pull nomic-embed-text

# 4. 构建知识库（合并 data/docs/ 下文档并向量化）
python build_knowledge_base.py

# 5. 启动
python main.py
```

## 使用说明

启动后进入主菜单：

- **1. 添加文档到知识库** — 支持 PDF / Markdown / TXT / Word，增量入库不重建；重复添加有提示，内容更新需先移除旧版
- **2. 进入聊天** — 多轮对话记忆（滑动窗口保留最近 5 轮）；退出聊天再进入记忆保留，关闭程序后清空
- **3. 退出**

答案自带溯源：`[片段 1 - 文档: xxx.md | 章节: 某章 > 某节]`，可回原文核对。

## 测试

```bash
pytest                 # 运行全部测试并生成覆盖率报告（htmlcov/）
```

## 评估体系

三层评估回答"检索 + 生成到底行不行"，输出一份 Markdown 报告：

| 层 | 回答的问题 | 指标 | 方式 |
|----|-----------|------|------|
| ① 检索定位 | 有没有找对文档/章节 | P@K / R@K / MRR / nDCG | 纯函数，文档名相等 + 章节子串两级命中 |
| ② 检索内容 | 片段内容是否真的包含答案 | Content@K | LLM 判相关度 0/1/2 |
| ③ 生成质量 | 答案是否忠实、是否答到点上 | Faithfulness / Relevance | LLM-as-Judge |

运行评估（需先构建知识库）：

```bash
python scripts/run_evaluation.py
```

报告生成到 `data/eval/report_时间戳.md`，包含逐条明细、汇总均值、失败案例分析。

**测试集**：`data/eval/test_set.json` 中每条含 `question`、`relevant_docs`（`doc` + `key_sections` 两级标注）与 `reference_answer`。**更换知识库时无需改动任何评估代码**，只需重新构建向量库、并按新文档的实际标题重写 test_set.json 即可。

## 设计取舍

- **文档菜单在聊天初始化之前**：Qdrant 本地模式独占锁，聊天运行时占用存储目录，动态添加需在锁空闲时进行
- **记忆对象放菜单层**：退出聊天记忆保留；`BaseContextStrategy` 抽象基类预留磁盘持久化，换实现调用方零改动
- **增量添加先写库成功、后写注册表**：任一环节失败不留脏数据，注册表始终是向量库的真实反映
- **离线构建与动态添加双通道统一溯源**：两类文档的元数据格式不同，在检索格式化层统一提取"文档名 + 章节路径"

## License

MIT
