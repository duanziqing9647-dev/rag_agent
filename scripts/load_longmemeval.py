"""
LongMemEval 中文清洗版数据准备脚本

功能：
1. 下载 longmemeval_s_cleaned.json（如本地已有则跳过）
2. 解析所有非 abstention 题目的会话历史
3. 把每个 session 作为一条记忆索引到独立 Qdrant 集合 longmemeval_bench
4. 生成评测集（question_id, question, answer, question_type, answer_session_ids）

设计说明（方式 A：纯检索评测）：
- 不走 LongTermMemory.maybe_store（跳过 LLM 质量评分），因为评测数据本身就是"应记住的历史"
- 直接用 Qdrant client 索引，payload 含 question_id 用于评测时按题目隔离检索
- 独立集合 longmemeval_bench，不污染真实 rag_memory

用法：
    python scripts/load_longmemeval.py                  # 全量准备
    python scripts/load_longmemeval.py --skip-download  # 本地已有数据，跳过下载
    python scripts/load_longmemeval.py --limit 50       # 只处理前 50 题（冒烟测试）
"""
import os
import sys
import json
import gzip
import argparse
import urllib.request
from typing import List, Dict, Optional

# 确保能导入项目模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.rag_engine import get_qdrant_client, get_embedding
from core.config_manager import get_config
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from utils.logger import get_logger

logger = get_logger(__name__)

# 数据路径：优先用压缩版（.gz，75M，可放 git），其次用未压缩版（.json，265M）
BENCHMARK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "eval", "benchmarks")
DATA_PATH_JSON = os.path.join(BENCHMARK_DIR, "longmemeval_s_cleaned.json")
DATA_PATH_GZ = os.path.join(BENCHMARK_DIR, "longmemeval_s_cleaned.json.gz")
DATA_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
COLLECTION_NAME = "longmemeval_bench"
OUTPUT_TEST_SET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "data", "eval", "longmemeval_test_set.json")


def get_data_path() -> str:
    """返回可用的数据文件路径（优先 .json.gz，其次 .json）"""
    if os.path.exists(DATA_PATH_GZ):
        return DATA_PATH_GZ
    if os.path.exists(DATA_PATH_JSON):
        return DATA_PATH_JSON
    return DATA_PATH_GZ  # 默认返回 .gz 路径（download_data 会下载到这里）


def download_data():
    """下载 LongMemEval 数据（仅当本地不存在时调用，需要联网）"""
    target = get_data_path()
    if os.path.exists(target):
        logger.info(f"数据已存在，跳过下载: {target}")
        return
    logger.info(f"正在下载 LongMemEval 数据: {DATA_URL}")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, DATA_PATH_JSON)
    # 下载后压缩，减少体积
    logger.info("压缩为 .gz 格式...")
    with open(DATA_PATH_JSON, "rb") as f_in, gzip.open(DATA_PATH_GZ, "wb") as f_out:
        f_out.write(f_in.read())
    os.remove(DATA_PATH_JSON)
    logger.info(f"下载并压缩完成: {DATA_PATH_GZ}")


def load_json_file(path: str):
    """加载 JSON 文件，自动支持 .gz 压缩"""
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    else:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def session_to_text(session: List[Dict]) -> str:
    """把一个 session 的多轮对话转成纯文本（role: content 格式）"""
    lines = []
    for turn in session:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


# ollama bge-m3 实际 context 限制较保守，截断到 4000 字符（约 2000-2600 tokens）
MAX_EMBED_CHARS = 4000


def session_to_question(session: List[Dict]) -> str:
    """提取 session 中所有 user 消息拼接，作为 embedding 的语义键

    超过 MAX_EMBED_CHARS 则截断，避免超出 bge-m3 context length。
    """
    user_msgs = [turn.get("content", "") for turn in session if turn.get("role") == "user"]
    text = " ".join(user_msgs) if user_msgs else session_to_text(session)
    if len(text) > MAX_EMBED_CHARS:
        text = text[:MAX_EMBED_CHARS]
    return text


def index_sessions(data: List[Dict], limit: int = None) -> None:
    """把所有 session 索引到 longmemeval_bench 集合

    每个 session 作为一条记忆：
    - vector: user 消息的 embedding（语义检索键）
    - payload.question: user 消息拼接
    - payload.answer: 整个对话全文
    - payload.question_id: 所属题目 ID（评测隔离用）
    - payload.session_id: 会话 ID（匹配 answer_session_ids）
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

    # 遍历所有题目，索引每个 session
    points = []
    point_id = 0
    total_sessions = 0

    questions = data if limit is None else data[:limit]

    for q_idx, item in enumerate(questions):
        qid = item["question_id"]
        sessions = item.get("haystack_sessions", [])
        session_ids = item.get("haystack_session_ids", [])

        for s_idx, session in enumerate(sessions):
            sid = session_ids[s_idx] if s_idx < len(session_ids) else f"{qid}_session_{s_idx}"
            question_text = session_to_question(session)
            answer_text = session_to_text(session)

            if not question_text.strip():
                continue

            # 双重保护：再次截断，确保不超出 embedding context length
            if len(question_text) > MAX_EMBED_CHARS:
                question_text = question_text[:MAX_EMBED_CHARS]

            vec = get_embedding(question_text)
            points.append(PointStruct(
                id=point_id,
                vector=vec,
                payload={
                    "question": question_text,
                    "answer": answer_text,
                    "question_id": qid,
                    "session_id": sid,
                },
            ))
            point_id += 1
            total_sessions += 1

            # 每 500 条批量写入
            if len(points) >= 500:
                client.upsert(collection_name=COLLECTION_NAME, points=points)
                points = []
                logger.info(f"已索引 {total_sessions} 个 session（处理到第 {q_idx + 1}/{len(questions)} 题）")

    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)

    logger.info(f"索引完成，共 {total_sessions} 个 session，集合: {COLLECTION_NAME}")


def convert_test_set(data: List[Dict], limit: int = None) -> List[Dict]:
    """生成 LongMemEval 评测集（跳过 abstention 题）

    输出格式：
    {
        "question_id": "...",
        "question": "...",
        "answer": "...",
        "question_type": "...",
        "answer_session_ids": ["..."],
    }
    """
    test_set = []
    questions = data if limit is None else data[:limit]

    for item in questions:
        qid = item["question_id"]
        # 跳过 abstention 题（answer 不在 haystack 中，需单独评测拒答能力）
        if qid.endswith("_abs"):
            continue
        test_set.append({
            "question_id": qid,
            "question": item["question"],
            "answer": item["answer"],
            "question_type": item["question_type"],
            "answer_session_ids": item.get("answer_session_ids", []),
        })

    return test_set


def main():
    parser = argparse.ArgumentParser(description="LongMemEval 数据准备")
    parser.add_argument("--download", action="store_true",
                        help="从网上下载数据（默认不下载，直接用项目自带的本地数据）")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 题（冒烟测试）")
    args = parser.parse_args()

    # 1. 下载数据（仅当显式指定 --download 且本地没有时）
    if args.download:
        download_data()

    # 2. 加载数据（优先 .gz，其次 .json）
    data_path = get_data_path()
    if not os.path.exists(data_path):
        logger.error(f"数据文件不存在: {data_path}")
        logger.error("请运行: python scripts/load_longmemeval.py --download")
        sys.exit(1)
    logger.info(f"加载数据: {data_path}")
    data = load_json_file(data_path)
    logger.info(f"数据加载完成，共 {len(data)} 题")

    # 统计题目类型
    type_count = {}
    for item in data:
        t = item.get("question_type", "unknown")
        type_count[t] = type_count.get(t, 0) + 1
    logger.info(f"题目类型分布: {type_count}")

    # 3. 索引 sessions 到向量库
    index_sessions(data, limit=args.limit)

    # 4. 生成评测集
    test_set = convert_test_set(data, limit=args.limit)
    with open(OUTPUT_TEST_SET, "w", encoding="utf-8") as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)
    logger.info(f"评测集已生成: {OUTPUT_TEST_SET}（共 {len(test_set)} 题）")

    # 5. 打印使用说明
    print("\n" + "=" * 60)
    print("LongMemEval 数据准备完成！")
    print(f"  记忆集合: {COLLECTION_NAME}")
    print(f"  评测集: {OUTPUT_TEST_SET}（{len(test_set)} 题）")
    print("\n评测指标: recall_any@K（answer_session_ids 是否出现在 top-K 检索结果）")
    print("运行评测:")
    print(f"  .venv/bin/python scripts/eval_longmemeval.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
