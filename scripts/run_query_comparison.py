"""
方案 A 对比实验：验证 Query 处理（意图分类 + 查询改写 + 问题分解）是否真正提升检索效果

对 data/eval/test_set.json 的每条问题，用三种检索表达各自检索并计算同一套
检索定位指标（P@K / R@K / MRR / nDCG），对比均值，输出 Markdown 报告：
  - baseline   ：直接用原始问题串检索（与 run_evaluation.py 一致）
  - rewrite    ：QueryProcessor.rewrite 改写后的专业检索词
  - decompose  ：QueryProcessor.decompose 拆出的子问题

公平性约束：
  - 多查询方法（rewrite/decompose）产生的片段先按(sample, heading_path)去重，
    再截断到 top_k，与 baseline 保持相同的检索预算（都只看 top_k 个片段）。
  - 命中判断逻辑与 run_evaluation.py 完全一致（复用 core.evaluator.metrics）。

运行方式（在 agent_rag/ 目录下）：
    python scripts/run_query_comparison.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

# 把项目根目录（agent_rag/）加入模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config_manager import get_config
from core.llm_client import create_llm_client
from core.query_processor import QueryProcessor
from tools.rag_tool import RAGTool, _extract_source, normalize_results
from core.evaluator import metrics
from utils.logger import get_logger

logger = get_logger(__name__)

TEST_SET_PATH = PROJECT_ROOT / "data" / "eval" / "test_set.json"
REPORT_DIR = PROJECT_ROOT / "data" / "eval"

# 参与对比的指标字段（与 metrics.py / run_evaluation.py 一致）
_METRIC_FIELDS = ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"]
_METHODS = ("baseline", "rewrite", "decompose")


def load_test_set() -> list:
    """加载测试集"""
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


def retrieve_norm(results: List[Dict]) -> List[Dict]:
    """把检索片段归一化成 metrics 需要的 {"doc", "section"}（不含 content）

    复用 normalize_results：section 优先取合并块的 sections 列表，
    解决合并块中间章节命中判断遗漏。
    """
    return normalize_results(results)


def merged_top_k(queries: List[str], rag_tool: RAGTool, k: int) -> List[Dict]:
    """多个查询的片段合并：按 (source_file, heading_path) 去重，保持检索顺序，取前 k 个

    保证 rewrite/decompose 与 baseline 检索预算一致，避免"查询更多所以召回更全"的失真。
    """
    seen = set()
    merged = []
    for q in queries:
        for r in rag_tool.query(q, top_k=k):
            key = (r.get("source_file"), r["heading_path"])
            if key in seen:
                continue
            seen.add(key)
            merged.append(r)
    return merged[:k]


def compute_metrics(question: str, results: List[Dict], relevant_docs: list, k: int) -> Dict[str, float]:
    """对单个检索结果计算全部检索定位指标"""
    retrieved = retrieve_norm(results)
    return {
        "precision_at_k": metrics.precision_at_k(retrieved, relevant_docs, k),
        "recall_at_k": metrics.recall_at_k(retrieved, relevant_docs, k),
        "mrr": metrics.mrr(retrieved, relevant_docs),
        "ndcg_at_k": metrics.ndcg_at_k(retrieved, relevant_docs, k),
    }


def build_summary(records: List[Dict]) -> Dict[str, Dict[str, float]]:
    """按方法聚合各指标均值"""
    summary = {method: {f: 0.0 for f in _METRIC_FIELDS} for method in _METHODS}
    size = len(records)
    for rec in records:
        for method in _METHODS:
            for field in _METRIC_FIELDS:
                summary[method][field] += rec[method][field] / size
    return summary


def render_report(records: List[Dict], summary: Dict[str, Dict[str, float]]) -> str:
    """渲染 Markdown 报告"""
    lines = []
    lines.append("# Query 处理对比实验报告（方案 A）")
    lines.append("")
    lines.append(f"- 样本数：{len(records)}")
    lines.append(f"- 检索预算：每种表达均取 top_k 片段（多查询去重后截断）")
    lines.append("")

    lines.append("## 汇总均值对比")
    lines.append("")
    lines.append("| 方法 | Precision@K | Recall@K | MRR | nDCG@K |")
    lines.append("|------|------------|----------|-----|--------|")
    for method in _METHODS:
        s = summary[method]
        lines.append(
            f"| {method} | {s['precision_at_k']:.3f} | {s['recall_at_k']:.3f} | "
            f"{s['mrr']:.3f} | {s['ndcg_at_k']:.3f} |"
        )
    lines.append("")

    lines.append("## 逐条明细（MRR，1.0 最高）")
    lines.append("")
    lines.append("| # | 问题 | baseline | rewrite | decompose |")
    lines.append("|---|------|----------|---------|-----------|")
    for idx, rec in enumerate(records, 1):
        q = rec["question"][:26] + ("…" if len(rec["question"]) > 26 else "")
        lines.append(
            f"| {idx} | {q} | {rec['baseline']['mrr']:.3f} | "
            f"{rec['rewrite']['mrr']:.3f} | {rec['decompose']['mrr']:.3f} |"
        )
    lines.append("")

    lines.append("## 解读指引")
    lines.append("")
    lines.append("- 若 rewrite/decompose 的 MRR / P@K 高于 baseline：说明 Query 处理确实改善了检索定位。")
    lines.append("- 若持平或更弱：说明瓶颈不在表达方式，而在底层向量检索能力（如 nomic-embed-text 的中文语义匹配不足），需靠重排序 / 混合检索（Day 11-12）兜底。")
    return "\n".join(lines)


def main():
    config = get_config()
    k = config.rag.top_k

    # 存储路径相对时锚定到项目根目录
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
    # 该实验只关心改写/分解的效果，故强制开启（与 Directory 开关无关）
    qp = QueryProcessor(llm, max_sub_questions=config.query.max_sub_questions,
                        intent_enabled=True, decomposition_enabled=True,
                        rewrite_enabled=True)

    test_set = load_test_set()
    logger.info(f"开始对比实验，共 {len(test_set)} 条，top_k={k}")

    records = []
    for idx, item in enumerate(test_set, 1):
        question = item["question"]
        relevant_docs = item["relevant_docs"]
        logger.info(f"[{idx}/{len(test_set)}] {question}")

        # 基线：原始问题串
        base_results = rag_tool.query(question, top_k=k)

        # 意图（三类方法共用一次，节省调用）
        intent = qp.classify(question)

        # 改写：改写词逐一检索后合并
        rewrite_queries = qp.rewrite(question, intent) if intent != "chitchat" else [question]
        rewrite_results = merged_top_k(rewrite_queries, rag_tool, k)

        # 分解：子问题逐一检索后合并
        decompose_queries = qp.decompose(question, intent) if intent != "chitchat" else [question]
        decompose_results = merged_top_k(decompose_queries, rag_tool, k)

        records.append({
            "question": question,
            "baseline": compute_metrics(question, base_results, relevant_docs, k),
            "rewrite": compute_metrics(question, rewrite_results, relevant_docs, k),
            "decompose": compute_metrics(question, decompose_results, relevant_docs, k),
        })

    summary = build_summary(records)
    report = render_report(records, summary)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / f"comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n对比实验完成，报告已生成：{report_path}")
    print("汇总均值：")
    for method in _METHODS:
        s = summary[method]
        print(f"  {method:10s} P@K={s['precision_at_k']:.3f} R@K={s['recall_at_k']:.3f} "
              f"MRR={s['mrr']:.3f} nDCG@K={s['ndcg_at_k']:.3f}")


if __name__ == "__main__":
    main()