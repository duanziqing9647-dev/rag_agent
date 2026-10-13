"""
CRUD-RAG 中文基准数据准备脚本

功能：
1. 下载 CRUD-RAG 的 split_merged.json（如本地已有则跳过）
2. 提取 Read 问答任务的全部文档，去重后索引到独立 Qdrant 集合
3. 生成 200 题测试集（100 单文档 + 50 双文档 + 50 三文档），适配现有评估体系

用法：
    python scripts/load_crud_rag.py                  # 全量准备（下载+索引+生成测试集）
    python scripts/load_crud_rag.py --skip-download  # 本地已有数据，跳过下载
    python scripts/load_crud_rag.py --n-1doc 50      # 自定义各类型题目数量
"""
import os
import sys
import json
import random
import argparse
import urllib.request
from typing import List, Dict

# 确保能导入项目模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.rag_engine import get_qdrant_client, get_embedding, DOC_SOURCE_PREFIX
from core.config_manager import get_config
from qdrant_client.models import Distance, VectorParams, PointStruct
from utils.logger import get_logger

logger = get_logger(__name__)

DATA_URL = "https://raw.githubusercontent.com/IAAR-Shanghai/CRUD_RAG/main/data/crud_split/split_merged.json"
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "eval", "benchmarks", "crud_split.json")
COLLECTION_NAME = "crud_rag_bench"
OUTPUT_TEST_SET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "eval", "crud_rag_test_set.json")


def download_data():
    """下载 CRUD-RAG 数据（本地已有则跳过）"""
    if os.path.exists(DATA_PATH):
        logger.info(f"数据已存在，跳过下载: {DATA_PATH}")
        return
    logger.info(f"正在下载 CRUD-RAG 数据: {DATA_URL}")
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    logger.info(f"下载完成: {DATA_PATH}")


def extract_documents(data: dict) -> Dict[str, str]:
    """从三个 QA 子集中提取所有独立文档（按 ID+news字段 去重）

    返回 {doc_id: text}，doc_id 格式为 "{事件ID}_{news字段名}"
    例如 "64fa9b27b82641eb8ecbe14c_news1"
    """
    doc_map: Dict[str, str] = {}
    for task in ["questanswer_1doc", "questanswer_2docs", "questanswer_3docs"]:
        for item in data[task]:
            event_id = item["ID"]
            for key in ["news1", "news2", "news3"]:
                if key in item and item[key]:
                    doc_id = f"{event_id}_{key}"
                    if doc_id not in doc_map:
                        doc_map[doc_id] = item[key]
    logger.info(f"提取到 {len(doc_map)} 篇独立文档")
    return doc_map


def index_documents(doc_map: Dict[str, str]) -> None:
    """把文档索引到 Qdrant 集合 crud_rag_bench

    每篇新闻作为一个 chunk（平均 509 字，无需再分块）。
    heading_path 设为 "文档来源: {doc_id}"，与现有 normalize_results 解析逻辑兼容。
    """
    config = get_config()
    client = get_qdrant_client(config.rag.storage_path)

    # 集合已存在则删除重建
    try:
        client.delete_collection(collection_name=COLLECTION_NAME)
        logger.info(f"删除旧集合: {COLLECTION_NAME}")
    except Exception:
        pass

    # 探测 embedding 维度
    probe_vec = get_embedding("维度探测")
    embed_dim = len(probe_vec)
    logger.info(f"Embedding 维度: {embed_dim}")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=embed_dim, distance=Distance.COSINE),
    )

    # 批量索引
    points = []
    for idx, (doc_id, text) in enumerate(doc_map.items()):
        vec = get_embedding(text)
        points.append(PointStruct(
            id=idx,
            vector=vec,
            payload={
                "content": text,
                "heading_path": f"{DOC_SOURCE_PREFIX}{doc_id}",
                "start": 0,
                "end": len(text),
                "sections": [],
            },
        ))
        if (idx + 1) % 500 == 0:
            client.upsert(collection_name=COLLECTION_NAME, points=points)
            points = []
            logger.info(f"已索引 {idx + 1}/{len(doc_map)} 篇文档")

    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)

    logger.info(f"索引完成，共 {len(doc_map)} 篇文档，集合: {COLLECTION_NAME}")


def convert_test_set(data: dict, n_1doc: int, n_2doc: int, n_3doc: int) -> List[Dict]:
    """转换 CRUD-RAG 现成题目为现有评估体系的格式（抽样 + 格式映射，不生成任何内容）

    输出格式与 data/eval/test_set.json 一致：
    {
        "question": "...",
        "relevant_docs": [{"doc": "doc_id", "key_sections": []}],
        "reference_answer": "..."
    }
    """
    random.seed(42)  # 固定随机种子，保证可复现
    test_set = []

    # 单文档题
    items_1 = random.sample(data["questanswer_1doc"], min(n_1doc, len(data["questanswer_1doc"])))
    for item in items_1:
        doc_id = f"{item['ID']}_news1"
        test_set.append({
            "question": item["questions"],
            "relevant_docs": [{"doc": doc_id, "key_sections": []}],
            "reference_answer": item["answers"],
            "type": "1doc",
        })

    # 双文档题
    items_2 = random.sample(data["questanswer_2docs"], min(n_2doc, len(data["questanswer_2docs"])))
    for item in items_2:
        relevant = [
            {"doc": f"{item['ID']}_news1", "key_sections": []},
            {"doc": f"{item['ID']}_news2", "key_sections": []},
        ]
        test_set.append({
            "question": item["questions"],
            "relevant_docs": relevant,
            "reference_answer": item["answers"],
            "type": "2docs",
        })

    # 三文档题
    items_3 = random.sample(data["questanswer_3docs"], min(n_3doc, len(data["questanswer_3docs"])))
    for item in items_3:
        relevant = [
            {"doc": f"{item['ID']}_news1", "key_sections": []},
            {"doc": f"{item['ID']}_news2", "key_sections": []},
            {"doc": f"{item['ID']}_news3", "key_sections": []},
        ]
        test_set.append({
            "question": item["questions"],
            "relevant_docs": relevant,
            "reference_answer": item["answers"],
            "type": "3docs",
        })

    random.shuffle(test_set)
    return test_set


def main():
    parser = argparse.ArgumentParser(description="CRUD-RAG 数据准备")
    parser.add_argument("--download", action="store_true",
                        help="从网上下载数据（默认不下载，直接用项目自带的本地数据）")
    parser.add_argument("--n-1doc", type=int, default=100, help="单文档题数量")
    parser.add_argument("--n-2doc", type=int, default=50, help="双文档题数量")
    parser.add_argument("--n-3doc", type=int, default=50, help="三文档题数量")
    args = parser.parse_args()

    # 1. 下载数据（仅当显式指定 --download 且本地没有时）
    if args.download:
        download_data()

    if not os.path.exists(DATA_PATH):
        logger.error(f"数据文件不存在: {DATA_PATH}")
        logger.error("请运行: python scripts/load_crud_rag.py --download")
        sys.exit(1)

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"数据加载完成，各子集大小: "
                f"1doc={len(data['questanswer_1doc'])}, "
                f"2docs={len(data['questanswer_2docs'])}, "
                f"3docs={len(data['questanswer_3docs'])}")

    # 2. 提取并索引文档
    doc_map = extract_documents(data)
    index_documents(doc_map)

    # 3. 转换测试集格式
    test_set = convert_test_set(data, args.n_1doc, args.n_2doc, args.n_3doc)
    with open(OUTPUT_TEST_SET, "w", encoding="utf-8") as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)
    logger.info(f"测试集已生成: {OUTPUT_TEST_SET}（共 {len(test_set)} 题）")

    # 4. 打印使用说明
    print("\n" + "=" * 60)
    print("CRUD-RAG 数据准备完成！")
    print(f"  文档集合: {COLLECTION_NAME}（{len(doc_map)} 篇）")
    print(f"  测试集: {OUTPUT_TEST_SET}（{len(test_set)} 题）")
    print("\n运行检索评估（需临时切换集合名）：")
    print(f"  修改 config.yaml 的 collection_name 为 {COLLECTION_NAME}")
    print(f"  然后运行: ./run_eval.sh 或 python scripts/run_retrieval_comparison.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
