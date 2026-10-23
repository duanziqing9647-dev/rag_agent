"""
跨版本检索对比：用 nomic（模拟 V1/V2）和 bge-m3+BM25+rerank（V3/V4）
分别在 CRUD-RAG 200 题上跑检索，对比 MRR/nDCG/Recall。

V1/V2 = nomic 嵌入 + 纯向量检索（无 BM25、无 rerank）
V3/V4 = bge-m3 嵌入 + BM25 混合 + LLM rerank
"""
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.rag_engine import get_qdrant_client, get_embedding
from core.config_manager import get_config
from tools.rag_tool import RAGTool, normalize_results
from core.evaluator import metrics
from qdrant_client.models import Distance, VectorParams, PointStruct
from utils.logger import get_logger

logger = get_logger(__name__)

CRUD_DATA = PROJECT_ROOT / "data" / "eval" / "benchmarks" / "crud_split.json"
FULL_SET = PROJECT_ROOT / "data" / "eval" / "full_eval_set.json"
NOMIC_COLLECTION = "crud_rag_bench_nomic"
BGEM3_COLLECTION = "crud_rag_bench"


def ensure_nomic_collection():
    """如果 nomic 版集合不存在，用 nomic 嵌入重建 CRUD-RAG 文档"""
    client = get_qdrant_client(str(PROJECT_ROOT / "qdrant_storage"))
    collections = [c.name for c in client.get_collections().collections]
    if NOMIC_COLLECTION in collections:
        info = client.get_collection(NOMIC_COLLECTION)
        if info.points_count > 0:
            logger.info(f"nomic 集合已存在（{info.points_count} 条），跳过构建")
            client.close()
            return
        client.delete_collection(NOMIC_COLLECTION)

    # 切换到 nomic 嵌入（显式传 model 参数，不依赖 config）
    with open(CRUD_DATA, encoding="utf-8") as f:
        data = json.load(f)

    # 提取文档
    doc_map = {}
    for task in ["questanswer_1doc", "questanswer_2docs", "questanswer_3docs"]:
        for item in data[task]:
            eid = item["ID"]
            for key in ["news1", "news2", "news3"]:
                if key in item and item[key]:
                    doc_map[f"{eid}_{key}"] = item[key]

    logger.info(f"提取 {len(doc_map)} 篇文档，开始 nomic 嵌入...")

    # 探测维度（显式指定 nomic）
    probe = get_embedding("维度探测", model="nomic-embed-text")
    dim = len(probe)
    logger.info(f"nomic 维度: {dim}")

    client.create_collection(
        collection_name=NOMIC_COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = []
    for idx, (doc_id, text) in enumerate(doc_map.items()):
        vec = get_embedding(text, model="nomic-embed-text")
        points.append(PointStruct(
            id=idx, vector=vec,
            payload={"content": text, "heading_path": f"文档来源: {doc_id}",
                     "start": 0, "end": len(text), "sections": []},
        ))
        if (idx + 1) % 500 == 0:
            client.upsert(collection_name=NOMIC_COLLECTION, points=points)
            points = []
            logger.info(f"已索引 {idx + 1}/{len(doc_map)}")
    if points:
        client.upsert(collection_name=NOMIC_COLLECTION, points=points)
    logger.info(f"nomic 集合构建完成: {len(doc_map)} 篇")
    client.close()


def run_retrieval_eval(collection_name: str, hybrid: bool, rerank: bool,
                       embedding_model: str = None) -> dict:
    """在指定集合上跑 200 题检索评估"""
    storage_path = str(PROJECT_ROOT / "qdrant_storage")
    rag_tool = RAGTool(
        storage_path=storage_path,
        collection_name=collection_name,
        hybrid_enabled=hybrid,
        rerank_enabled=rerank,
        embedding_model=embedding_model,
    )

    with open(FULL_SET, encoding="utf-8") as f:
        full = json.load(f)
    items = [d for d in full if d["eval_type"] == "retrieval"]

    records = []
    for idx, item in enumerate(items, 1):
        q = item["question"]
        relevant = item["relevant_docs"]
        results = rag_tool.query(q, top_k=3)
        retrieved = normalize_results(results)
        records.append({
            "mrr": metrics.mrr(retrieved, relevant),
            "ndcg": metrics.ndcg_at_k(retrieved, relevant, 3),
            "recall": metrics.recall_at_k(retrieved, relevant, 3),
        })
        if idx % 50 == 0:
            logger.info(f"[{collection_name}] {idx}/{len(items)}")

    rag_tool.client.close()
    n = len(records)
    return {
        "count": n,
        "mrr": round(sum(r["mrr"] for r in records) / n, 4),
        "ndcg": round(sum(r["ndcg"] for r in records) / n, 4),
        "recall": round(sum(r["recall"] for r in records) / n, 4),
        "miss": sum(1 for r in records if r["mrr"] == 0),
    }


def main():
    # 1. 确保 nomic 集合存在
    ensure_nomic_collection()

    # 2. V1/V2 风格：nomic + 纯向量
    logger.info("=== V1/V2 风格: nomic + 纯向量检索 ===")
    v1v2 = run_retrieval_eval(NOMIC_COLLECTION, hybrid=False, rerank=False,
                              embedding_model="nomic-embed-text")
    print(f"V1/V2 (nomic, vector-only): {v1v2}")

    # 3. V3/V4 风格：bge-m3 + BM25 + rerank（已有 crud_rag_bench）
    logger.info("=== V3/V4 风格: bge-m3 + BM25 + rerank ===")
    v3v4 = run_retrieval_eval(BGEM3_COLLECTION, hybrid=True, rerank=True,
                              embedding_model="bge-m3")
    print(f"V3/V4 (bge-m3, hybrid+rerank): {v3v4}")

    # 保存
    out = PROJECT_ROOT / "data" / "eval" / "reports" / "retrieval_cross_version.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"v1v2_nomic_vector": v1v2, "v3v4_bgem3_hybrid": v3v4}, f,
                  ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out}")


if __name__ == "__main__":
    main()
