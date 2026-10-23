"""
用统一的 LLM-as-Judge 给 4 个版本的答案打分。

维度：
- faithfulness（忠实度）：答案关键陈述是否有检索文档支撑（需 retrieved_docs）
- relevance（相关性）：答案是否正面回答问题

强制使用本地 Ollama qwen2.5:7b，保证跨版本公平。
"""
import json
import os
import sys
import time
from pathlib import Path

# 强制 Ollama（忽略 config 里可能的 API 设置）
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["LLM_MODEL"] = "qwen2.5:7b"
os.environ["LLM_MODEL_ID"] = "qwen2.5:7b"

from core.llm_client import create_llm_client
from core.evaluator import judge

REPORTS_DIR = Path(__file__).resolve().parent.parent / "data" / "eval" / "reports"
VERSIONS = ["v1", "v2", "v3", "v4"]


def score_one_version(version: str, client) -> dict:
    path = REPORTS_DIR / f"answers_{version}.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    answers = data["answers"]
    total = len(answers)
    faith_scores = []
    rel_scores = []
    latencies = []
    errors = 0

    for idx, item in enumerate(answers, 1):
        q = item["question"]
        a = item["answer"] or ""
        docs = item.get("retrieved_docs") or []
        lat = item.get("latency", 0)
        err = item.get("error")

        if err or not a:
            errors += 1
            faith_scores.append(0.0)
            rel_scores.append(0.0)
            if lat:
                latencies.append(lat)
            print(f"  [{idx}/{total}] {q[:30]}... -> 错误/空答案，记 0 分")
            continue

        try:
            f_score = judge.faithfulness(q, a, docs, client=client)
            r_score = judge.relevance(q, a, client=client)
        except Exception as e:
            f_score = 0.0
            r_score = 0.0
            print(f"  [{idx}/{total}] 评分异常: {e}")

        faith_scores.append(f_score)
        rel_scores.append(r_score)
        if lat:
            latencies.append(lat)
        print(f"  [{idx}/{total}] {q[:30]}... -> faith={f_score} rel={r_score}")

    return {
        "version": version,
        "count": total,
        "errors": errors,
        "faithfulness_avg": round(sum(faith_scores) / len(faith_scores), 4) if faith_scores else 0,
        "relevance_avg": round(sum(rel_scores) / len(rel_scores), 4) if rel_scores else 0,
        "latency_avg": round(sum(latencies) / len(latencies), 2) if latencies else 0,
        "faithfulness_scores": faith_scores,
        "relevance_scores": rel_scores,
    }


def main():
    client = create_llm_client(provider="ollama", model="qwen2.5:7b")
    results = {}

    for version in VERSIONS:
        path = REPORTS_DIR / f"answers_{version}.json"
        if not path.exists():
            print(f"跳过 {version}（文件不存在）")
            continue
        print(f"\n===== 评分 {version} =====")
        t0 = time.perf_counter()
        results[version] = score_one_version(version, client)
        elapsed = time.perf_counter() - t0
        r = results[version]
        print(f"  完成: faith={r['faithfulness_avg']}, rel={r['relevance_avg']}, "
              f"lat={r['latency_avg']}s, 耗时 {elapsed:.0f}s")

    # 保存每版详细分数
    for version, r in results.items():
        out = REPORTS_DIR / f"scores_{version}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        print(f"已保存 {out}")

    # 汇总
    summary = {v: {
        "faithfulness": r["faithfulness_avg"],
        "relevance": r["relevance_avg"],
        "latency_avg": r["latency_avg"],
        "count": r["count"],
        "errors": r["errors"],
    } for v, r in results.items()}

    summary_path = REPORTS_DIR / "scores_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n汇总已保存到 {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
