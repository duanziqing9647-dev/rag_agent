"""
RAG 评估编排脚本（一次跑完"检索定位 + 检索内容 + 生成质量"三层评估）

流程：
1. 加载 data/eval/test_set.json
2. 每条问题调 RAGTool.query() 检索 top_k 片段
   - 用 _extract_source 归一化成 {"doc", "section"} 喂 metrics（不含 content）
   - 原始片段（含 content）喂 content_judge
3. 基于检索片段让 LLM 生成答案（方案B：评估检索+生成链路，不走完整 Agent 循环）
4. 汇总均值、挑失败案例、渲染 Markdown 报告并写文件

运行方式（在 agent_rag/ 目录下）：
    python scripts/run_evaluation.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

# 把项目根目录（agent_rag/）加入模块搜索路径，保证可 import core/tools
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config_manager import get_config
from core.llm_client import create_llm_client
from tools.rag_tool import RAGTool, _extract_source
from core.evaluator import metrics
from core.evaluator.content_judge import content_precision_at_k
from core.evaluator.judge import faithfulness, relevance
from core.evaluator.report import render_report
from utils.logger import get_logger

logger = get_logger(__name__)

TEST_SET_PATH = PROJECT_ROOT / "data" / "eval" / "test_set.json"
REPORT_DIR = PROJECT_ROOT / "data" / "eval"

# 汇总时参与求均值的指标字段（与 report.py 列定义一致）
_METRIC_FIELDS = [
    "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k",
    "content_at_k", "faithfulness", "relevance",
]


def load_test_set() -> list:
    """加载测试集"""
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


def build_answer(question: str, results: list, rag_tool: RAGTool, llm) -> str:
    """基于检索片段让 LLM 作答（轻量生成链路）

    生成约束与 react_agent._build_initial_prompt 的 Final Answer 三要素对齐：
    1) 基于知识库的主要内容 2) 必要的补充说明 3) 信息来源标注
    """
    context = rag_tool.format_results(results)
    prompt = f"""你是一个专业的技术文档问答 Agent。

【可用信息】（来自知识库检索片段，作答只能基于这些信息）
{context}

【Final Answer 要求】（严格遵守）
1. 给出完整答案，需包含：1) 基于知识库的主要内容 2) 必要的补充说明 3) 信息来源标注
2. 不要使用检索片段之外的信息

用户问题: {question}

Final Answer: """
    return llm.generate(prompt, temperature=0)


def evaluate_one(item: dict, rag_tool: RAGTool, llm, k: int) -> dict:
    """评估单条问题，返回该条的全部指标"""
    question = item["question"]
    relevant_docs = item["relevant_docs"]

    # 1. 检索
    results = rag_tool.query(question, top_k=k)

    # 2. 归一化成 metrics 输入：只要 {"doc", "section"}（不含 content）
    retrieved = [
        {"doc": doc, "section": section}
        for r in results
        for doc, section in [_extract_source(r["heading_path"], r.get("source_file"))]
    ]

    # 3. 检索定位指标（纯函数）
    record = {
        "question": question,
        "precision_at_k": metrics.precision_at_k(retrieved, relevant_docs, k),
        "recall_at_k": metrics.recall_at_k(retrieved, relevant_docs, k),
        "mrr": metrics.mrr(retrieved, relevant_docs),
        "ndcg_at_k": metrics.ndcg_at_k(retrieved, relevant_docs, k),
    }

    # 4. 检索内容指标（LLM 判 content）
    record["content_at_k"] = content_precision_at_k(question, results, k, llm)

    # 5. 生成 + 生成质量指标（LLM 判）
    answer = build_answer(question, results, rag_tool, llm)
    contents = [r["content"] for r in results]
    record["faithfulness"] = faithfulness(question, answer, contents, llm)
    record["relevance"] = relevance(question, answer, llm)
    return record


def build_summary(records: list) -> dict:
    """对全部样本求各指标均值"""
    size = len(records)
    return {
        field: sum(rec[field] for rec in records) / size
        for field in _METRIC_FIELDS
    }


def build_failures(records: list) -> list:
    """挑出检索未命中 / 内容不相关 / 答案不忠实的案例"""
    failures = []
    for rec in records:
        reasons = []
        if rec["mrr"] == 0:
            reasons.append("检索未命中（MRR=0）")
        if rec["content_at_k"] == 0:
            reasons.append("检索内容不相关（Content@K=0）")
        if rec["faithfulness"] == 0:
            reasons.append("答案不忠实（Faithfulness=0）")
        if reasons:
            failures.append({"question": rec["question"], "reason": "；".join(reasons)})
    return failures


def main():
    config = get_config()
    k = config.rag.top_k

    # 存储路径相对路径时，锚定到项目根目录
    storage_path = config.rag.storage_path
    if not Path(storage_path).is_absolute():
        storage_path = str(PROJECT_ROOT / storage_path)

    rag_tool = RAGTool(storage_path=storage_path,
                       collection_name=config.rag.collection_name)
    llm = create_llm_client(
        provider=config.llm.provider,
        model=config.llm.model,
        api_key=config.llm.api_key,
        base_url=config.llm.base_url,
    )

    test_set = load_test_set()
    logger.info(f"开始评估，共 {len(test_set)} 条，top_k={k}")

    records = []
    for idx, item in enumerate(test_set, 1):
        logger.info(f"[{idx}/{len(test_set)}] {item['question']}")
        records.append(evaluate_one(item, rag_tool, llm, k))

    summary = build_summary(records)
    failures = build_failures(records)
    report = render_report(records, summary, failures)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n评估完成，报告已生成：{report_path}")
    print("汇总均值：")
    for field in _METRIC_FIELDS:
        print(f"  {field}: {summary[field]:.3f}")


if __name__ == "__main__":
    main()
