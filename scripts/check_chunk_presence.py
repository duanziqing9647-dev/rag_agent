"""
定论"向量检索 vs 分块"：对完全未命中(MRR=0)的问题，直扫向量库全量 chunk，
检查目标章节标题是否真实存在于某个 chunk 的 heading_path 里。

- 若"章节标题在 chunk 元数据中存在"→ 分块正确保留了章节，问题在向量检索排序/embedding。
- 若"章节标题在 chunk 元数据中不存在"→ 问题在分块（章节被合掉/丢失/标题不一致）。

运行方式（在 agent_rag/ 目录下）：
    python scripts/check_chunk_presence.py
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config_manager import get_config
from core.rag_engine import get_qdrant_client, get_embedding
from tools.rag_tool import _extract_source, normalize_results
from core.evaluator import metrics

TEST_SET_PATH = PROJECT_ROOT / "data" / "eval" / "test_set.json"
STORAGE = PROJECT_ROOT / "qdrant_storage"


def load_test_set() -> list:
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


def main():
    config = get_config()
    k = config.rag.top_k
    collection = config.rag.collection_name

    client = get_qdrant_client(str(STORAGE))

    # 拉取全量 chunk：heading_path 列表 + (heading_path -> content)
    heading_paths = set()
    chunk_pool = []
    offset = None
    while True:
        res = client.scroll(collection_name=collection, limit=100,
                            with_vectors=False, offset=offset)
        points = res[0]
        for p in points:
            hp = p.payload.get("heading_path", "")
            heading_paths.add(hp)
            chunk_pool.append({"heading_path": hp,
                               "content": p.payload.get("content", ""),
                               "doc": _extract_source(hp, p.payload.get("source_file"))[0],
                               "section": _extract_source(hp, p.payload.get("source_file"))[1]})
        if res[1] is None:
            break
        offset = res[1]

    print(f"全量 chunk 数: {len(chunk_pool)}")
    print("=" * 80)

    for idx, item in enumerate(load_test_set(), 1):
        question = item["question"]

        # 算 baseline MRR（复用已开的 client，避免本地 Qdrant 锁冲突）
        query_vec = get_embedding(question)
        hits = client.query_points(
            collection_name=collection,
            query=query_vec,
            limit=k,
        ).points
        normalized = normalize_results([{"heading_path": hit.payload["heading_path"],
                                         "sections": hit.payload.get("sections", []),
                                         "source_file": hit.payload.get("source_file")}
                                        for hit in hits])
        if metrics.mrr(normalized, item["relevant_docs"]) > 0:
            continue

        print(f"### [{idx}] MRR=0  {question}")
        for rel in item["relevant_docs"]:
            for sec in rel["key_sections"]:
                # 章节标题是否存在于某 chunk 的 heading_path（子串，含祖先路径）
                in_heading = any(sec in c["heading_path"] for c in chunk_pool)
                # 章节标题是否出现在某 chunk 的内容正文里
                in_content = any(sec in c2.get("content", "") for c2 in chunk_pool)
                marker = "存在" if (in_heading or in_content) else "不存在"
                print(f"    章节 [{rel['doc']} | {sec}]：在 chunk 中 {marker} "
                      f"(heading_path命中={in_heading}, content命中={in_content})")
        print()


if __name__ == "__main__":
    main()