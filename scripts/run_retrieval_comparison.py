"""
检索模式对比实验：纯向量 vs 混合召回（+BM25/RRF） vs 混合+LLM 重排序

目的：用 data/eval/test_set.json 的同一批 20 题、同一套检索定位指标
（P@K / R@K / MRR / nDCG，复用 core.evaluator.metrics），量化 Day 11
两个优化阶段各自带来的增量。

为什么必须分进程运行：
    Qdrant 本地模式同一 storage 同时只允许一个 client（文件锁），
    不能在一个进程里连续 new 三个 RAGTool。因此每种模式单独起进程，
    结果各自落盘成 JSON，最后再用 --report 汇总：

        python scripts/run_retrieval_comparison.py --mode vector
        python scripts/run_retrieval_comparison.py --mode hybrid
        python scripts/run_retrieval_comparison.py --mode rerank   # 会真实调用 LLM
        python scripts/run_retrieval_comparison.py --report

运行目录：agent_rag/
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# 把项目根目录（agent_rag/）加入模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config_manager import get_config
from tools.rag_tool import RAGTool, normalize_results
from core.evaluator import metrics
from utils.logger import get_logger

logger = get_logger(__name__)

TEST_SET_PATH = PROJECT_ROOT / "data" / "eval" / "test_set.json"
RESULT_DIR = PROJECT_ROOT / "data" / "eval"

# 三种模式 → RAGTool 的开关组合（显式传参，不依赖 config.yaml 当前值，保证可复现）
MODES: Dict[str, Dict[str, bool]] = {
    "vector": {"hybrid_enabled": False, "rerank_enabled": False},
    "hybrid": {"hybrid_enabled": True, "rerank_enabled": False},
    "rerank": {"hybrid_enabled": True, "rerank_enabled": True},
}
MODE_LABELS = {
    "vector": "纯向量（基线）",
    "hybrid": "混合召回（向量+BM25+RRF）",
    "rerank": "混合+LLM重排",
}
_METRIC_FIELDS = ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"]


def result_path(mode: str, tag: Optional[str] = None) -> Path:
    # tag 用于 embedding A/B 实验：如 retrieval_vector_bge.json，与默认结果隔离互不覆盖
    suffix = f"_{tag}" if tag else ""
    return RESULT_DIR / f"retrieval_{mode}{suffix}.json"


def load_test_set(path: Optional[str] = None) -> list:
    test_set_path = Path(path) if path else TEST_SET_PATH
    with open(test_set_path, encoding="utf-8") as f:
        return json.load(f)


def _doc_display(item: dict) -> str:
    """把归一化结果里的 doc 转成简短显示名（跨文档块用 ' + ' 连接）"""
    doc = item["doc"]
    if isinstance(doc, list):
        return " + ".join(doc)
    return doc


def evaluate_mode(mode: str, collection: Optional[str] = None,
                  embed_model: Optional[str] = None, tag: Optional[str] = None,
                  test_set_path: Optional[str] = None, filter_footers: bool = False,
                  rerank_top1_anchor: bool = False) -> None:
    """用指定检索模式跑全部题目，结果写入 retrieval_{mode}[_tag].json

    collection / embed_model 用于 embedding 模型 A/B：两者必须成对指向同一套向量
    （查询向量维度必须与集合一致），都不传则跟随 config.yaml（默认 nomic 集合）
    test_set_path 用于指定自定义测试集（如 CRUD-RAG），不传则用默认 test_set.json
    """
    config = get_config()
    k = config.rag.top_k
    collection = collection or config.rag.collection_name

    storage_path = config.rag.storage_path
    if not Path(storage_path).is_absolute():
        storage_path = str(PROJECT_ROOT / storage_path)

    logger.info(f"模式={mode}（{MODE_LABELS[mode]}），集合={collection}，"
                f"embedding={embed_model or config.rag.embedding_model}，构建 RAGTool …")
    rag_tool = RAGTool(
        storage_path=storage_path,
        collection_name=collection,
        embedding_model=embed_model,
        filter_footers=filter_footers,
        rerank_top1_anchor=rerank_top1_anchor,
        **MODES[mode],
    )

    test_set = load_test_set(test_set_path)
    logger.info(f"开始评估，共 {len(test_set)} 条，top_k={k}")

    records: List[dict] = []
    for idx, item in enumerate(test_set, 1):
        question = item["question"]
        relevant_docs = item["relevant_docs"]
        logger.info(f"[{idx}/{len(test_set)}] {question}")

        started = time.perf_counter()
        results = rag_tool.query(question, top_k=k)
        elapsed = time.perf_counter() - started
        retrieved = normalize_results(results)

        mrr_val = metrics.mrr(retrieved, relevant_docs)
        record = {
            "question": question,
            "category": item.get("category"),
            "latency_seconds": elapsed,
            "precision_at_k": metrics.precision_at_k(retrieved, relevant_docs, k),
            "recall_at_k": metrics.recall_at_k(retrieved, relevant_docs, k),
            "mrr": mrr_val,
            "ndcg_at_k": metrics.ndcg_at_k(retrieved, relevant_docs, k),
            # 第一个命中片段的排名（1..k），未命中为 None——比 MRR 小数更直观
            "first_hit_rank": (round(1.0 / mrr_val) if mrr_val > 0 else None),
            # top_k 实际命中文档名，供报告里逐题对比"优化到底换上来了谁"
            "top_docs": [_doc_display(r) for r in retrieved],
        }
        records.append(record)

    # 显式关闭 client，释放 Qdrant 文件锁（下一个模式进程才能打开同一 storage）
    rag_tool.client.close()

    size = len(records)
    summary = {field: sum(rec[field] for rec in records) / size
               for field in _METRIC_FIELDS}
    # 未命中题数也是直观的体感指标
    summary["avg_latency_seconds"] = sum(r["latency_seconds"] for r in records) / size
    summary["miss_count"] = sum(1 for rec in records if rec["mrr"] == 0)

    payload = {
        "filter_footers": filter_footers,
        "rerank_top1_anchor": rerank_top1_anchor,
        "filtered_contents": getattr(rag_tool._retriever, "filtered_contents", []),
        "mode": mode,
        "mode_label": MODE_LABELS[mode],
        "k": k,
        "collection": collection,
        "embedding_model": embed_model or config.rag.embedding_model,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": summary,
        "records": records,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(result_path(mode, tag), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n[{mode}] 评估完成：{result_path(mode, tag)}")
    print(f"  P@K={summary['precision_at_k']:.3f} R@K={summary['recall_at_k']:.3f} "
          f"MRR={summary['mrr']:.3f} nDCG@K={summary['ndcg_at_k']:.3f} "
          f"未命中={summary['miss_count']:.0f}/{size}")


def _load_all(tag: Optional[str] = None) -> Dict[str, dict]:
    data = {}
    for mode in MODES:
        path = result_path(mode, tag)
        if not path.exists():
            raise FileNotFoundError(
                f"缺少 {path.name}，请先运行："
                f"python scripts/run_retrieval_comparison.py --mode {mode}"
                + (f" --tag {tag}" if tag else ""))
        with open(path, encoding="utf-8") as f:
            data[mode] = json.load(f)
    return data


def render_report(data: Dict[str, dict]) -> str:
    """读取三份结果，渲染对比 Markdown"""
    vector, hybrid, rerank = data["vector"], data["hybrid"], data["rerank"]
    k = vector["k"]
    n = len(vector["records"])

    lines: List[str] = []
    lines.append("# 检索模式对比报告（Day 11：混合召回 + LLM 重排序）")
    lines.append("")
    lines.append(f"- 样本数：{n}，top_k={k}，命中规则：文档+章节两级命中")
    # A/B 实验时标明本组结果使用的集合与 embedding 模型（旧结果文件可能无此字段，用 get 兜底）
    if vector.get("embedding_model"):
        lines.append(f"- Embedding 模型：{vector.get('embedding_model')}"
                     f"（集合：{vector.get('collection', '未记录')}）")
    lines.append(f"- 数据生成时间：vector {vector['timestamp']} / "
                 f"hybrid {hybrid['timestamp']} / rerank {rerank['timestamp']}")
    lines.append("")

    # 1. 汇总均值 + 相对纯向量的增量
    lines.append("## 一、汇总均值对比")
    lines.append("")
    lines.append("| 模式 | Precision@K | Recall@K | MRR | nDCG@K | 未命中题数 |")
    lines.append("|------|------------|----------|-----|--------|-----------|")
    base = vector["summary"]
    for mode in ("vector", "hybrid", "rerank"):
        s = data[mode]["summary"]
        lines.append(
            f"| {MODE_LABELS[mode]} | {s['precision_at_k']:.3f} | "
            f"{s['recall_at_k']:.3f} | {s['mrr']:.3f} | {s['ndcg_at_k']:.3f} | "
            f"{s['miss_count']:.0f}/{n} |"
        )
    lines.append("")
    lines.append("相对纯向量基线的增量（Δ）：")
    lines.append("")
    lines.append("| 阶段 | ΔP@K | ΔR@K | ΔMRR | ΔnDCG@K |")
    lines.append("|------|------|------|------|---------|")
    for mode in ("hybrid", "rerank"):
        s = data[mode]["summary"]
        lines.append(
            f"| {MODE_LABELS[mode]} | "
            f"{s['precision_at_k'] - base['precision_at_k']:+.3f} | "
            f"{s['recall_at_k'] - base['recall_at_k']:+.3f} | "
            f"{s['mrr'] - base['mrr']:+.3f} | "
            f"{s['ndcg_at_k'] - base['ndcg_at_k']:+.3f} |"
        )
    lines.append("")

    # 2. 逐条 MRR 明细（直观看每题在三模式下的第一命中排名）
    lines.append("## 二、逐条明细（第一命中排名，1=榜首命中，—=top3 未命中）")
    lines.append("")
    lines.append("| # | 问题 | 纯向量 | 混合 | 混合+重排 |")
    lines.append("|---|------|-------|------|-----------|")
    for idx in range(n):
        q = vector["records"][idx]["question"]
        q = q[:24] + ("…" if len(q) > 24 else "")
        cells = []
        for mode in ("vector", "hybrid", "rerank"):
            rank = data[mode]["records"][idx]["first_hit_rank"]
            cells.append(str(rank) if rank is not None else "—")
        lines.append(f"| {idx + 1} | {q} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")

    # 3. 典型案例：三模式第一命中排名有变化的题，展示 top3 文档换人细节
    lines.append("## 三、排名发生变化的题目（top3 命中文档对比）")
    lines.append("")
    changed = 0
    for idx in range(n):
        ranks = {mode: data[mode]["records"][idx]["first_hit_rank"]
                 for mode in ("vector", "hybrid", "rerank")}
        if len(set(ranks.values())) == 1:
            continue  # 三模式完全一样，跳过
        changed += 1
        question = vector["records"][idx]["question"]
        lines.append(f"### {idx + 1}. {question}")
        lines.append("")
        lines.append("| 模式 | 第一命中排名 | top3 命中文档（按返回顺序） |")
        lines.append("|------|-------------|------------------------------|")
        for mode in ("vector", "hybrid", "rerank"):
            rec = data[mode]["records"][idx]
            rank = rec["first_hit_rank"]
            rank_str = f"第 {rank} 位" if rank is not None else "未命中"
            docs = "<br>".join(f"{i + 1}. {d}" for i, d in enumerate(rec["top_docs"]))
            lines.append(f"| {MODE_LABELS[mode]} | {rank_str} | {docs} |")
        lines.append("")
    if changed == 0:
        lines.append("（三模式结果完全一致，没有变化案例）")
        lines.append("")

    lines.append("## 四、解读指引")
    lines.append("")
    lines.append("- Δ 为正且逐阶段放大：说明 BM25 补了关键词短板、LLM 重排进一步改善了榜首排序。")
    lines.append("- 混合有提升、重排持平：候选池已够好或重排 prompt 判断不佳，需看第三节案例分析。")
    lines.append("- 某题重排后反而退步：以第二节排名 + 第三节文档明细定位，必要时回调 prompt。")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="检索模式对比实验")
    parser.add_argument("--mode", choices=list(MODES.keys()),
                        help="评估单个模式（每个模式独立进程运行，规避 Qdrant 文件锁）")
    parser.add_argument("--report", action="store_true",
                        help="读取三份 JSON 结果并生成对比 Markdown 报告")
    # 以下三个参数用于 embedding 模型 A/B 实验（如 bge-m3）；不传则完全跟随 config.yaml
    parser.add_argument("--collection", default=None,
                        help="A/B：要评估的 Qdrant 集合名（如 rag_collection_bgem3）")
    parser.add_argument("--embed-model", default=None,
                        help="A/B：查询向量化模型名（如 bge-m3），必须与 --collection 成对")
    parser.add_argument("--tag", default=None,
                        help="A/B：结果文件标签（如 bge），输出 retrieval_{mode}_{tag}.json 不覆盖基线")
    parser.add_argument("--test-set", default=None,
                        help="自定义测试集路径（如 data/eval/crud_rag_test_set.json），不传则用默认 test_set.json")
    parser.add_argument("--filter-footers", action="store_true", help="实验：过滤独立新闻页脚")
    parser.add_argument("--rerank-top1-anchor", action="store_true",
                        help="实验：只采纳重排榜首，其余槽位回填召回原序（保护 R@3）")
    args = parser.parse_args()

    if args.report:
        data = _load_all(args.tag)
        report = render_report(data)
        tag_suffix = f"_{args.tag}" if args.tag else ""
        report_path = RESULT_DIR / (
            f"retrieval_comparison{tag_suffix}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"对比报告已生成：{report_path}")
    elif args.mode:
        evaluate_mode(args.mode, collection=args.collection,
                      embed_model=args.embed_model, tag=args.tag,
                      test_set_path=args.test_set, filter_footers=args.filter_footers,
                      rerank_top1_anchor=args.rerank_top1_anchor)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
