"""
LongMemEval 检索评测脚本

指标：recall_any@K — answer_session_ids 中任意一个是否出现在 top-K 检索结果中

流程：
1. 加载 longmemeval_test_set.json
2. 对每题：用 question 检索 longmemeval_bench 集合（用 question_id filter 隔离）
3. 检查返回的 session_id 是否包含 answer_session_ids 中的任意一个
4. 统计整体和按 question_type 的 recall@K

用法：
    python scripts/eval_longmemeval.py                    # 默认 top_k=5
    python scripts/eval_longmemeval.py --top-k 10         # 指定 K
    python scripts/eval_longmemeval.py --limit 50         # 只评前 50 题
"""
import os
import sys
import json
import argparse
from typing import List, Dict
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.rag_engine import get_qdrant_client, get_embedding
from core.config_manager import get_config
from qdrant_client.models import Filter, FieldCondition, MatchValue
from utils.logger import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "longmemeval_bench"
TEST_SET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "eval", "longmemeval_test_set.json")
RESULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "eval")


def evaluate_question(question: str, question_id: str, answer_session_ids: List[str],
                      top_k: int) -> Dict:
    """评测单题：检索并检查 gold session 是否在 top-K 中"""
    config = get_config()
    client = get_qdrant_client(config.rag.storage_path)

    query_vec = get_embedding(question)

    # 用 question_id filter 隔离，只检索该题自己的 sessions
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=top_k,
        query_filter=Filter(
            must=[FieldCondition(key="question_id", match=MatchValue(value=question_id))]
        ),
    ).points

    retrieved_sids = [hit.payload.get("session_id") for hit in hits if hit.payload]
    gold_set = set(answer_session_ids)

    # recall_any@K: 是否有任意一个 gold session 被召回
    hit = any(sid in gold_set for sid in retrieved_sids)

    # 计算命中位置（第一个 gold session 的排名，从 1 开始；未命中为 0）
    first_hit_rank = 0
    for rank, sid in enumerate(retrieved_sids, 1):
        if sid in gold_set:
            first_hit_rank = rank
            break

    # MRR 贡献：1/rank（未命中为 0）
    mrr_contribution = 1.0 / first_hit_rank if first_hit_rank > 0 else 0.0

    return {
        "hit": hit,
        "first_hit_rank": first_hit_rank,
        "mrr": mrr_contribution,
        "retrieved_count": len(retrieved_sids),
        "gold_count": len(gold_set),
    }


def main():
    parser = argparse.ArgumentParser(description="LongMemEval 检索评测")
    parser.add_argument("--top-k", type=int, default=5, help="检索返回数量")
    parser.add_argument("--limit", type=int, default=None, help="只评前 N 题")
    args = parser.parse_args()

    # 加载评测集
    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    if args.limit:
        test_set = test_set[:args.limit]

    logger.info(f"开始评测，共 {len(test_set)} 题，top_k={args.top_k}")

    # 逐题评测
    results = []
    by_type = defaultdict(lambda: {"total": 0, "hit": 0, "mrr_sum": 0.0})

    for idx, item in enumerate(test_set, 1):
        qid = item["question_id"]
        qtype = item["question_type"]

        r = evaluate_question(
            question=item["question"],
            question_id=qid,
            answer_session_ids=item["answer_session_ids"],
            top_k=args.top_k,
        )
        r["question_id"] = qid
        r["question_type"] = qtype
        results.append(r)

        by_type[qtype]["total"] += 1
        by_type[qtype]["hit"] += 1 if r["hit"] else 0
        by_type[qtype]["mrr_sum"] += r["mrr"]

        if idx % 50 == 0:
            logger.info(f"已评测 {idx}/{len(test_set)} 题")

    # 汇总
    total = len(results)
    hit_count = sum(1 for r in results if r["hit"])
    recall_at_k = hit_count / total if total > 0 else 0.0
    mrr = sum(r["mrr"] for r in results) / total if total > 0 else 0.0

    summary = {
        "total": total,
        "top_k": args.top_k,
        "recall_any_at_k": recall_at_k,
        "mrr": mrr,
        "by_type": {},
    }
    for qtype, stats in by_type.items():
        summary["by_type"][qtype] = {
            "count": stats["total"],
            "recall_any_at_k": stats["hit"] / stats["total"] if stats["total"] > 0 else 0.0,
            "mrr": stats["mrr_sum"] / stats["total"] if stats["total"] > 0 else 0.0,
        }

    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(RESULT_DIR, f"longmemeval_eval_{timestamp}.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)

    # 打印结果
    print("\n" + "=" * 60)
    print(f"LongMemEval 检索评测结果（top_k={args.top_k}，共 {total} 题）")
    print("=" * 60)
    print(f"  recall_any@{args.top_k}: {recall_at_k:.4f}")
    print(f"  MRR: {mrr:.4f}")
    print()
    print("按题目类型:")
    print(f"  {'类型':<25} {'题数':>6} {'Recall@K':>10} {'MRR':>10}")
    print("  " + "-" * 55)
    for qtype, stats in sorted(summary["by_type"].items(), key=lambda x: -x[1]["count"]):
        print(f"  {qtype:<25} {stats['count']:>6} {stats['recall_any_at_k']:>10.4f} {stats['mrr']:>10.4f}")
    print()
    print(f"详细结果已保存: {result_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
