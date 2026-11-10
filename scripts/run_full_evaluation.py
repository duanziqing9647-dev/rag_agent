"""统一评估脚本：一个脚本跑完所有测试集，输出总分

测试集：data/eval/full_eval_set.json（708题，三类）
  - agent_e2e (38题): 端到端评估（检索+生成+工具调用+效率）
  - retrieval (200题): 纯检索评估（MRR/Recall/nDCG）
  - memory (470题): 长期记忆检索评估（recall_any@K）

总分权重：
  检索质量 40%：retrieval 子集的 MRR(0.15) + nDCG(0.1) + Recall(0.1) + agent_e2e 检索部分(0.05)
  端到端能力 30%：agent_e2e 的 Faithfulness(0.12) + Relevance(0.12) + 工具成功率(0.03) + 效率(0.03)
  长期记忆 30%：memory 子集的 recall_any@K

运行：
  cd agent_rag
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    .venv/bin/python scripts/run_full_evaluation.py
  # 调试：--limit-e2e 5 --limit-retrieval 20 --limit-memory 50
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config_manager import get_config
from core.llm_client import create_llm_client
from core.context_manager import SlidingWindowContext
from core.query_processor import QueryProcessor
from core.rag_engine import get_qdrant_client, get_embedding
from agent.tool_executor import ToolExecutor
from agent.react_agent import ReActAgent
from tools.rag_tool import RAGTool, normalize_results
from core.evaluator import metrics
from core.evaluator.judge import (attribution, citation_stats, faithfulness,
                                  relevance, support_scores)
from utils.logger import get_logger
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

logger = get_logger(__name__)

TEST_SET_PATH = PROJECT_ROOT / "data" / "eval" / "full_eval_set.json"
RESULT_DIR = PROJECT_ROOT / "data" / "eval" / "reports"


# ============ 总分权重 ============
WEIGHTS = {
    # 检索质量 40%
    "retrieval_mrr": 0.15,
    "retrieval_ndcg": 0.10,
    "retrieval_recall": 0.10,
    "e2e_retrieval": 0.05,
    # 端到端能力 30%
    "faithfulness": 0.12,
    "relevance": 0.12,
    "tool_success": 0.03,
    "efficiency": 0.03,
    # 长期记忆 30%
    "memory_recall": 0.30,
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6, "权重之和必须为 1.0"

LATENCY_THRESHOLD = 30.0
ITERATION_THRESHOLD = 5.0


# ============ 工具执行器统计包装 ============
class InstrumentedToolExecutor(ToolExecutor):
    """统计每次 run 的工具调用次数和成功/失败数。"""

    def __init__(self):
        super().__init__()
        self.call_count = 0
        self.success_count = 0
        self.failure_count = 0

    def execute(self, tool_name, args):
        self.call_count += 1
        try:
            result = super().execute(tool_name, args)
            self.success_count += 1
            return result
        except Exception:
            self.failure_count += 1
            raise

    def reset(self):
        self.call_count = 0
        self.success_count = 0
        self.failure_count = 0

    @property
    def success_rate(self) -> float:
        if self.call_count == 0:
            return 1.0  # 没调用工具不扣分（如直接回答）
        return self.success_count / self.call_count


# ============ 各类评估 ============
def evaluate_agent_e2e(items: List[dict], limit: Optional[int] = None,
                       with_llm_judge: bool = False) -> dict:
    """端到端评估：走完整 Agent 链路

    :param with_llm_judge: 额外跑 LLM 归因判断；默认只算确定性支撑度（可复现）
    """
    if limit:
        items = items[:limit]
    if not items:
        return {}

    config = get_config()
    k = config.rag.top_k
    llm = create_llm_client(
        provider=config.llm.provider,
        model=config.llm.model,
        api_key=config.llm.api_key,
        base_url=config.llm.base_url,
    )

    storage_path = config.rag.storage_path
    if not Path(storage_path).is_absolute():
        storage_path = str(PROJECT_ROOT / storage_path)

    rag_tool = RAGTool(storage_path=storage_path, collection_name=config.rag.collection_name)
    executor = InstrumentedToolExecutor()

    # 注册 knowledge_base 工具（与 main.py 保持一致，否则 Agent 无法检索知识库）
    def rag_tool_wrapper(query: str) -> str:
        results = rag_tool.query(query, top_k=config.rag.top_k)
        return rag_tool.format_results(results)

    executor.register(
        name="knowledge_base",
        func=rag_tool_wrapper,
        description="从本地知识库中检索信息",
        parameters={"query": "查询问题（字符串）"}
    )

    query_processor = QueryProcessor(llm)
    context = SlidingWindowContext(window_size=5)

    # e2e 是单轮独立题：不注入长期记忆，避免上一题答案和引用编号污染本题；
    # 长期记忆能力由 LongMemEval 子集单独评估。
    memory = None

    agent = ReActAgent(
        llm_client=llm,
        tool_executor=executor,
        query_processor=query_processor,
        context_manager=context,
        long_term_memory=memory,
    )

    records = []
    for idx, item in enumerate(items, 1):
        question = item["question"]
        relevant_docs = item["relevant_docs"]
        logger.info(f"[E2E {idx}/{len(items)}] {question}")

        # 检索指标
        results = rag_tool.query(question, top_k=k)
        retrieved = normalize_results(results)
        record = {
            "question": question,
            "precision_at_k": metrics.precision_at_k(retrieved, relevant_docs, k),
            "recall_at_k": metrics.recall_at_k(retrieved, relevant_docs, k),
            "mrr": metrics.mrr(retrieved, relevant_docs),
            "ndcg_at_k": metrics.ndcg_at_k(retrieved, relevant_docs, k),
        }

        # Agent 完整链路：每题为独立单轮会话，先清空上一题的历史
        context.clear()
        rag_tool.reset_citations()  # 只统计本轮 Agent 实际检索产生的来源
        executor.reset()
        start = time.perf_counter()
        try:
            raw_answer = agent.run(question)
        except Exception as e:
            logger.error(f"[{question}] Agent 执行失败: {e}")
            raw_answer = "（评估时执行失败）"
        latency = time.perf_counter() - start
        record["latency"] = round(latency, 3)
        record["iterations"] = executor.call_count
        record["tool_success_rate"] = executor.success_rate

        # 后置溯源：按句子 embedding 匹配本轮来源并补 [n]，不依赖模型主动标注
        citations = rag_tool.get_citations()
        answer, citation_map = rag_tool.annotate_answer(raw_answer)

        # 答案质量（用后置标注后的答案，正文内容不变）
        contents = [r["content"] for r in results]
        record["faithfulness"] = faithfulness(question, answer, contents, llm)
        record["relevance"] = relevance(question, answer, llm)

        # 答案级溯源：编号有效性 + 确定性支撑度（IDF 词项覆盖，不调 LLM）
        c_stats = citation_stats(answer, citations)
        support = support_scores(answer, citations)
        total_sentences = citation_map.get("total", 0)
        matched_sentences = citation_map.get("matched", 0)
        record.update({
            "raw_answer": raw_answer,
            "answer": answer,
            "citations": [{"index": c["index"], "doc": c["doc"],
                           "section": c["section"], "sections": c.get("sections", [])}
                          for c in citations],
            "citation_coverage": (matched_sentences / total_sentences
                                  if total_sentences else 0.0),
            "citation_sentences": total_sentences,
            "citation_matched": matched_sentences,
            "citation_map": citation_map,
            "citation_count": len(c_stats["cited_ids"]),
            "valid_citation_rate": c_stats["valid_citation_rate"],
            "invalid_citation_ids": c_stats["invalid_ids"],
            "citation_support_score": support["score"],
            "citation_supported_rate": support["supported_rate"],
            "support_pair_count": support["total"],
            "support_invalid_count": support["invalid_pairs"],
            "support_pairs": support["pairs"],
        })
        if with_llm_judge:
            attr = attribution(question, answer, citations, llm)
            record.update({
                "attribution_accuracy": attr["accuracy"],
                "attribution_total": attr["total"],
                "attribution_supported": attr["supported"],
                "attribution_invalid_pairs": attr["invalid_pairs"],
                "attribution_unparsed": attr["unparsed"],
            })
        if c_stats["invalid_ids"]:
            logger.warning(f"[{question}] 答案引用了不存在的来源编号: {c_stats['invalid_ids']}")
        records.append(record)

    rag_tool.client.close()

    n = len(records)
    total_support_pairs = sum(r["support_pair_count"] for r in records)
    weighted_support = sum(r["citation_support_score"] * r["support_pair_count"]
                           for r in records)
    summary = {
        "count": n,
        "mrr": sum(r["mrr"] for r in records) / n,
        "ndcg_at_k": sum(r["ndcg_at_k"] for r in records) / n,
        "recall_at_k": sum(r["recall_at_k"] for r in records) / n,
        "precision_at_k": sum(r["precision_at_k"] for r in records) / n,
        "faithfulness": sum(r["faithfulness"] for r in records) / n,
        "relevance": sum(r["relevance"] for r in records) / n,
        "tool_success_rate": sum(r["tool_success_rate"] for r in records) / n,
        "avg_latency": sum(r["latency"] for r in records) / n,
        "avg_iterations": sum(r["iterations"] for r in records) / n,
        # 答案级溯源诊断指标（不计入总分）
        "valid_citation_rate": sum(r["valid_citation_rate"] for r in records) / n,
        "citation_coverage": sum(r["citation_coverage"] for r in records) / n,
        "avg_citation_sentences": sum(r["citation_sentences"] for r in records) / n,
        "avg_citation_matched": sum(r["citation_matched"] for r in records) / n,
        "citation_support_score": sum(r["citation_support_score"] for r in records) / n,
        "citation_support_score_pairs": (weighted_support / total_support_pairs
                                         if total_support_pairs else 0.0),
        "citation_supported_rate": sum(r["citation_supported_rate"] for r in records) / n,
        "support_pair_total": total_support_pairs,
        "support_invalid_pair_count": sum(r["support_invalid_count"] for r in records),
        "avg_citation_count": sum(r["citation_count"] for r in records) / n,
        "no_citation_count": sum(1 for r in records if r["citation_count"] == 0),
        "invalid_citation_question_count": sum(1 for r in records if r["invalid_citation_ids"]),
    }
    if any("attribution_total" in r for r in records):
        total_attr_pairs = sum(r["attribution_total"] for r in records)
        supported_attr_pairs = sum(r["attribution_supported"] for r in records)
        summary.update({
            "attribution_accuracy": sum(r.get("attribution_accuracy", 0) for r in records) / n,
            "attribution_pair_accuracy": (supported_attr_pairs / total_attr_pairs
                                          if total_attr_pairs else 0.0),
            "attribution_pair_total": total_attr_pairs,
            "attribution_invalid_pair_count": sum(r.get("attribution_invalid_pairs", 0) for r in records),
            "attribution_unparsed_pair_count": sum(r.get("attribution_unparsed", 0) for r in records),
        })
    # 效率得分：延迟和迭代数归一化（越低越好）
    latency_score = max(0, 1 - summary["avg_latency"] / LATENCY_THRESHOLD)
    iter_score = max(0, 1 - summary["avg_iterations"] / ITERATION_THRESHOLD)
    summary["efficiency_score"] = (latency_score + iter_score) / 2
    # 逐题明细（answer / citations / 指标），用于定位溯源失败题
    summary["records"] = records
    return summary


def evaluate_retrieval(items: List[dict], limit: Optional[int] = None) -> dict:
    """纯检索评估：CRUD-RAG 子集，只检索不生成"""
    if limit:
        items = items[:limit]
    if not items:
        return {}

    config = get_config()
    k = config.rag.top_k

    storage_path = config.rag.storage_path
    if not Path(storage_path).is_absolute():
        storage_path = str(PROJECT_ROOT / storage_path)

    rag_tool = RAGTool(
        storage_path=storage_path,
        collection_name="crud_rag_bench",
        hybrid_enabled=True,
        rerank_enabled=True,
    )

    records = []
    for idx, item in enumerate(items, 1):
        question = item["question"]
        relevant_docs = item["relevant_docs"]
        if idx % 20 == 0:
            logger.info(f"[RETRIEVAL {idx}/{len(items)}] {question[:40]}...")

        results = rag_tool.query(question, top_k=k)
        retrieved = normalize_results(results)
        records.append({
            "mrr": metrics.mrr(retrieved, relevant_docs),
            "ndcg_at_k": metrics.ndcg_at_k(retrieved, relevant_docs, k),
            "recall_at_k": metrics.recall_at_k(retrieved, relevant_docs, k),
            "precision_at_k": metrics.precision_at_k(retrieved, relevant_docs, k),
        })

    rag_tool.client.close()

    n = len(records)
    return {
        "count": n,
        "mrr": sum(r["mrr"] for r in records) / n,
        "ndcg_at_k": sum(r["ndcg_at_k"] for r in records) / n,
        "recall_at_k": sum(r["recall_at_k"] for r in records) / n,
        "precision_at_k": sum(r["precision_at_k"] for r in records) / n,
        "miss_count": sum(1 for r in records if r["mrr"] == 0),
    }


def evaluate_memory(items: List[dict], limit: Optional[int] = None,
                    top_k: int = 5) -> dict:
    """长期记忆检索评估：LongMemEval 子集

    对每题，用 question 检索 longmemeval_bench 集合（按 question_id 过滤），
    检查 answer_session_ids 是否出现在 top-K 结果中。
    """
    if limit:
        items = items[:limit]
    if not items:
        return {}

    config = get_config()
    storage_path = config.rag.storage_path
    if not Path(storage_path).is_absolute():
        storage_path = str(PROJECT_ROOT / storage_path)

    client = get_qdrant_client(storage_path)

    records = []
    for idx, item in enumerate(items, 1):
        question = item["question"]
        qid = item["question_id"]
        answer_sids = set(item["answer_session_ids"])

        if idx % 50 == 0:
            logger.info(f"[MEMORY {idx}/{len(items)}] {question[:40]}...")

        # 用 question 做 embedding，按 question_id 过滤检索
        try:
            query_vec = get_embedding(question)
        except Exception as e:
            logger.warning(f"[{qid}] embedding 失败，跳过: {e}")
            continue

        try:
            search_result = client.query_points(
                collection_name="longmemeval_bench",
                query=query_vec,
                limit=top_k,
                query_filter=Filter(
                    must=[FieldCondition(key="question_id", match=MatchValue(value=qid))]
                ),
            ).points
        except Exception as e:
            logger.warning(f"[{qid}] 检索失败，跳过: {e}")
            continue

        retrieved_sids = [hit.payload.get("session_id") for hit in search_result]
        hit = bool(answer_sids & set(retrieved_sids))
        records.append({
            "question_type": item["question_type"],
            "recall_any_at_k": 1.0 if hit else 0.0,
        })

    client.close()

    n = len(records)
    summary = {
        "count": n,
        "recall_any_at_k": sum(r["recall_any_at_k"] for r in records) / n if n else 0,
    }
    # 按 question_type 分组
    from collections import defaultdict
    by_type = defaultdict(list)
    for r in records:
        by_type[r["question_type"]].append(r["recall_any_at_k"])
    summary["by_type"] = {t: sum(v) / len(v) for t, v in by_type.items()}
    return summary


# ============ 总分计算 ============
def compute_total_score(e2e: dict, retrieval: dict, memory: dict) -> dict:
    """加权汇总总分（0-100）"""
    score = 0.0
    breakdown = {}

    # 检索质量 40%
    retrieval_part = (
        retrieval.get("mrr", 0) * WEIGHTS["retrieval_mrr"]
        + retrieval.get("ndcg_at_k", 0) * WEIGHTS["retrieval_ndcg"]
        + retrieval.get("recall_at_k", 0) * WEIGHTS["retrieval_recall"]
        + e2e.get("mrr", 0) * WEIGHTS["e2e_retrieval"]
    )
    breakdown["检索质量"] = retrieval_part * 100
    score += retrieval_part

    # 端到端能力 30%
    e2e_part = (
        e2e.get("faithfulness", 0) * WEIGHTS["faithfulness"]
        + e2e.get("relevance", 0) * WEIGHTS["relevance"]
        + e2e.get("tool_success_rate", 0) * WEIGHTS["tool_success"]
        + e2e.get("efficiency_score", 0) * WEIGHTS["efficiency"]
    )
    breakdown["端到端能力"] = e2e_part * 100
    score += e2e_part

    # 长期记忆 30%
    memory_part = memory.get("recall_any_at_k", 0) * WEIGHTS["memory_recall"]
    breakdown["长期记忆"] = memory_part * 100
    score += memory_part

    breakdown["总分"] = round(score * 100, 2)
    return breakdown


# ============ 报告 ============
def _render_e2e_lines(e2e: dict) -> List[str]:
    """渲染端到端评估的指标段落，供总报告与仅 e2e 报告复用"""
    e2e_count = e2e.get("count", 0) if e2e else 0
    lines = [f"## 端到端能力（自建 {e2e_count}题）", ""]
    if e2e:
        lines.append(f"- Faithfulness: {e2e.get('faithfulness', 0):.4f}")
        lines.append(f"- Relevance: {e2e.get('relevance', 0):.4f}")
        lines.append(f"- 工具成功率: {e2e.get('tool_success_rate', 0):.4f}")
        lines.append(f"- 平均延迟: {e2e.get('avg_latency', 0):.1f}s")
        lines.append(f"- 平均迭代: {e2e.get('avg_iterations', 0):.1f}")
        lines.append(f"- 引用有效率: {e2e.get('valid_citation_rate', 0):.4f}")
        lines.append(f"- 句子来源覆盖率: {e2e.get('citation_coverage', 0):.4f}")
        lines.append(f"- 平均匹配句子: {e2e.get('avg_citation_matched', 0):.1f}"
                     f"/{e2e.get('avg_citation_sentences', 0):.1f}")
        lines.append(f"- 引用支撑度（IDF 词项覆盖，按题）: {e2e.get('citation_support_score', 0):.4f}")
        lines.append(f"- 引用支撑度（按引用条数）: {e2e.get('citation_support_score_pairs', 0):.4f}")
        lines.append(f"- 引用被支撑比例（覆盖≥0.6）: {e2e.get('citation_supported_rate', 0):.4f}")
        lines.append(f"- 支撑判断条数: {e2e.get('support_pair_total', 0)}"
                     f"（无效编号 {e2e.get('support_invalid_pair_count', 0)}）")
        lines.append(f"- 平均引用编号数: {e2e.get('avg_citation_count', 0):.1f}")
        lines.append(f"- 无引用答案: {e2e.get('no_citation_count', 0)}/{e2e_count}")
        lines.append(f"- 含无效编号题数: {e2e.get('invalid_citation_question_count', 0)}/{e2e_count}")
        if "attribution_pair_total" in e2e:
            lines.append(f"- 归因准确率（LLM judge，按题）: {e2e.get('attribution_accuracy', 0):.4f}")
            lines.append(f"- 归因准确率（LLM judge，按条）: {e2e.get('attribution_pair_accuracy', 0):.4f}")
            lines.append(
                f"- 归因判断条数: {e2e.get('attribution_pair_total', 0)}"
                f"（无效编号 {e2e.get('attribution_invalid_pair_count', 0)}，"
                f"未解析 {e2e.get('attribution_unparsed_pair_count', 0)}）"
            )
    lines.append("")
    return lines


def render_e2e_report(e2e: dict) -> str:
    """仅 e2e 的独立报告（不计算检索/记忆总分）"""
    lines = [
        "# 端到端评估报告（仅 e2e）",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    lines.extend(_render_e2e_lines(e2e))
    return "\n".join(lines)


def render_report(e2e: dict, retrieval: dict, memory: dict,
                  breakdown: dict) -> str:
    lines = []
    lines.append("# 统一评估报告")
    lines.append("")
    lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## 总分")
    lines.append("")
    lines.append(f"**总分：{breakdown['总分']} / 100**")
    lines.append("")
    lines.append("| 维度 | 得分 | 权重 |")
    lines.append("|------|------|------|")
    lines.append(f"| 检索质量 | {breakdown['检索质量']:.2f} | 40% |")
    lines.append(f"| 端到端能力 | {breakdown['端到端能力']:.2f} | 30% |")
    lines.append(f"| 长期记忆 | {breakdown['长期记忆']:.2f} | 30% |")
    lines.append("")

    retrieval_count = retrieval.get("count", 0) if retrieval else 0
    lines.append(f"## 检索质量（CRUD-RAG {retrieval_count}题）")
    lines.append("")
    if retrieval:
        lines.append(f"- MRR: {retrieval.get('mrr', 0):.4f}")
        lines.append(f"- nDCG@K: {retrieval.get('ndcg_at_k', 0):.4f}")
        lines.append(f"- Recall@K: {retrieval.get('recall_at_k', 0):.4f}")
        lines.append(f"- 未命中: {retrieval.get('miss_count', 0)}/{retrieval_count}")
    lines.append("")

    lines.extend(_render_e2e_lines(e2e))

    memory_count = memory.get("count", 0) if memory else 0
    lines.append(f"## 长期记忆（LongMemEval {memory_count}题）")
    lines.append("")
    if memory:
        lines.append(f"- Recall_any@K: {memory.get('recall_any_at_k', 0):.4f}")
        if "by_type" in memory:
            lines.append("")
            lines.append("| 问题类型 | Recall_any@K |")
            lines.append("|---------|-------------|")
            for t, v in sorted(memory["by_type"].items()):
                lines.append(f"| {t} | {v:.4f} |")
    lines.append("")

    return "\n".join(lines)


# ============ 主流程 ============
def main():
    parser = argparse.ArgumentParser(description="统一评估：检索+端到端+长期记忆")
    parser.add_argument("--limit-e2e", type=int, default=None, help="端到端题数限制")
    parser.add_argument("--limit-retrieval", type=int, default=None, help="检索题数限制")
    parser.add_argument("--limit-memory", type=int, default=None, help="记忆题数限制")
    parser.add_argument("--only-e2e", action="store_true",
                        help="只跑端到端评估，跳过检索/长期记忆，不计算总分")
    parser.add_argument("--with-llm-judge", action="store_true",
                        help="额外跑 LLM 引用归因判断（默认只算确定性支撑度）")
    args = parser.parse_args()

    with open(TEST_SET_PATH, encoding="utf-8") as f:
        full_set = json.load(f)

    e2e_items = [d for d in full_set if d["eval_type"] == "agent_e2e"]
    retrieval_items = [d for d in full_set if d["eval_type"] == "retrieval"]
    memory_items = [d for d in full_set if d["eval_type"] == "memory"]
    logger.info(f"题目分布: e2e={len(e2e_items)}, retrieval={len(retrieval_items)}, memory={len(memory_items)}")

    # 只跑 e2e：用于答案级溯源指标，不受检索/记忆子集影响
    if args.only_e2e:
        logger.info("=== 端到端评估（仅 e2e）===")
        e2e_summary = evaluate_agent_e2e(e2e_items, args.limit_e2e,
                                         with_llm_judge=args.with_llm_judge)
        report = render_e2e_report(e2e_summary)
        print(report)

        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_path = RESULT_DIR / f"e2e_citation_{ts}.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "e2e_summary": e2e_summary,
            }, f, ensure_ascii=False, indent=2)
        report_path = RESULT_DIR / f"e2e_citation_{ts}.md"
        report_path.write_text(report, encoding="utf-8")
        print(f"\n结果已保存: {result_path}")
        print(f"报告已保存: {report_path}")
        return

    # 1. 检索评估（CRUD-RAG）
    logger.info("=== 开始检索评估（CRUD-RAG）===")
    retrieval_summary = evaluate_retrieval(retrieval_items, args.limit_retrieval)

    # 2. 长期记忆评估（LongMemEval）
    logger.info("=== 开始长期记忆评估（LongMemEval）===")
    memory_summary = evaluate_memory(memory_items, args.limit_memory)

    # 3. 端到端评估（自建集）— 放最后，因为最耗时
    logger.info("=== 开始端到端评估（自建集）===")
    e2e_summary = evaluate_agent_e2e(e2e_items, args.limit_e2e,
                                     with_llm_judge=args.with_llm_judge)

    # 4. 总分
    breakdown = compute_total_score(e2e_summary, retrieval_summary, memory_summary)

    # 5. 报告
    report = render_report(e2e_summary, retrieval_summary, memory_summary, breakdown)
    print(report)

    # 保存结果
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = RESULT_DIR / f"full_eval_{ts}.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "breakdown": breakdown,
            "e2e_summary": e2e_summary,
            "retrieval_summary": retrieval_summary,
            "memory_summary": memory_summary,
        }, f, ensure_ascii=False, indent=2)

    report_path = RESULT_DIR / f"full_eval_{ts}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n结果已保存: {result_path}")
    print(f"报告已保存: {report_path}")


if __name__ == "__main__":
    main()
