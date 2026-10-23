"""
跨版本检索评估脚本（用各版本自己的 RAGTool）

用法：
  V1/V2: python eval_retrieval.py --collection crud_rag_bench_nomic
  V3:    python eval_retrieval.py --collection crud_rag_bench
"""
import argparse
import json
import os
import sys
from pathlib import Path

# 共享 Qdrant 路径
SHARED_QDRANT = "/home/duan/workspace/Agentstudy/agent_rag/qdrant_storage"
FULL_SET = "/home/duan/workspace/Agentstudy/agent_rag/data/eval/full_eval_set.json"

from tools.rag_tool import RAGTool

# 尝试导入 metrics（V1 没有，需要内联）
try:
    from core.evaluator.metrics import mrr, ndcg_at_k, recall_at_k
except ImportError:
    from math import log2
    def _is_match(retrieved_doc, retrieved_section, relevant):
        docs = retrieved_doc if isinstance(retrieved_doc, list) else [retrieved_doc]
        sections = retrieved_section if isinstance(retrieved_section, list) else [retrieved_section]
        if len(docs) == 1:
            pairs = [(docs[0], s) for s in sections]
        else:
            pairs = list(zip(docs, sections))
        key_sections = relevant["key_sections"]
        for doc, section in pairs:
            if doc != relevant["doc"]:
                continue
            if not key_sections:
                return True
            if any(ks in section for ks in key_sections):
                return True
        return False

    def mrr(retrieved, relevant_docs):
        for idx, item in enumerate(retrieved, 1):
            if any(_is_match(item["doc"], item["section"], rel) for rel in relevant_docs):
                return 1.0 / idx
        return 0.0

    def ndcg_at_k(retrieved, relevant_docs, k):
        if not relevant_docs:
            return 0.0
        def dcg(items):
            total = 0.0
            for idx, item in enumerate(items[:k], 1):
                if any(_is_match(item["doc"], item["section"], rel) for rel in relevant_docs):
                    total += 1.0 / log2(idx + 1)
            return total
        matched = [any(_is_match(it["doc"], it["section"], rel) for rel in relevant_docs) for it in retrieved]
        ideal = [it for it, h in zip(retrieved, matched) if h] + [it for it, h in zip(retrieved, matched) if not h]
        idcg = dcg(ideal)
        return dcg(retrieved) / idcg if idcg > 0 else 0.0

    def recall_at_k(retrieved, relevant_docs, k):
        if not relevant_docs or k <= 0:
            return 0.0
        topk = retrieved[:k]
        covered = sum(1 for rel in relevant_docs
                      if any(_is_match(it["doc"], it["section"], rel) for it in topk))
        return covered / len(relevant_docs)


def extract_doc_id(heading_path: str) -> str:
    """从 '文档来源: xxx' 中提取 doc_id"""
    if not heading_path:
        return ""
    if "文档来源:" in heading_path:
        return heading_path.split("文档来源:", 1)[1].strip()
    return heading_path.strip()


def normalize_results(results):
    """把 RAGTool 返回结果转成 metrics 需要的格式"""
    out = []
    for r in results:
        heading = r.get("heading_path", "")
        doc_id = extract_doc_id(heading)
        out.append({"doc": doc_id, "section": heading})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", required=True, help="Qdrant 集合名")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", default=None, help="输出文件路径")
    args = parser.parse_args()

    rag_tool = RAGTool(storage_path=SHARED_QDRANT, collection_name=args.collection)

    with open(FULL_SET, encoding="utf-8") as f:
        full = json.load(f)
    items = [d for d in full if d["eval_type"] == "retrieval"]
    print(f"评估 {len(items)} 题，集合: {args.collection}")

    records = []
    for idx, item in enumerate(items, 1):
        q = item["question"]
        relevant = item["relevant_docs"]
        try:
            results = rag_tool.query(q, top_k=args.top_k)
            retrieved = normalize_results(results)
            records.append({
                "mrr": mrr(retrieved, relevant),
                "ndcg": ndcg_at_k(retrieved, relevant, args.top_k),
                "recall": recall_at_k(retrieved, relevant, args.top_k),
            })
        except Exception as e:
            print(f"  [{idx}/{len(items)}] 错误: {e}")
            records.append({"mrr": 0, "ndcg": 0, "recall": 0})
        if idx % 50 == 0:
            print(f"  [{idx}/{len(items)}] 完成")

    rag_tool.client.close()

    n = len(records)
    summary = {
        "collection": args.collection,
        "count": n,
        "mrr": round(sum(r["mrr"] for r in records) / n, 4),
        "ndcg": round(sum(r["ndcg"] for r in records) / n, 4),
        "recall": round(sum(r["recall"] for r in records) / n, 4),
        "miss": sum(1 for r in records if r["mrr"] == 0),
    }
    print(f"\n结果: {json.dumps(summary, ensure_ascii=False, indent=2)}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"已保存到 {args.output}")


if __name__ == "__main__":
    main()
