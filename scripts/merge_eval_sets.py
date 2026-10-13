"""合并三个测试集为统一的 full_eval_set.json

每条数据加 eval_type 字段区分评测方式：
- agent_e2e: 端到端评估（检索+生成+工具调用）
- retrieval: 纯检索评估（MRR/Recall/nDCG）
- memory: 长期记忆检索评估（recall_any@K）
"""
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent / "data" / "eval"


def main():
    full_set = []

    # 1. 自建测试集 → agent_e2e
    with open(EVAL_DIR / "test_set.json", encoding="utf-8") as f:
        agent_set = json.load(f)
    for item in agent_set:
        item["eval_type"] = "agent_e2e"
        item["collection"] = "rag_collection"
        full_set.append(item)
    print(f"自建测试集: {len(agent_set)} 题 → agent_e2e")

    # 2. CRUD-RAG → retrieval
    with open(EVAL_DIR / "crud_rag_test_set.json", encoding="utf-8") as f:
        crud_set = json.load(f)
    for item in crud_set:
        item["eval_type"] = "retrieval"
        item["collection"] = "crud_rag_bench"
        full_set.append(item)
    print(f"CRUD-RAG: {len(crud_set)} 题 → retrieval")

    # 3. LongMemEval → memory
    with open(EVAL_DIR / "longmemeval_test_set.json", encoding="utf-8") as f:
        mem_set = json.load(f)
    for item in mem_set:
        item["eval_type"] = "memory"
        item["collection"] = "longmemeval_bench"
        full_set.append(item)
    print(f"LongMemEval: {len(mem_set)} 题 → memory")

    # 输出
    out_path = EVAL_DIR / "full_eval_set.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_set, f, ensure_ascii=False, indent=2)

    print(f"\n合并完成，共 {len(full_set)} 题 → {out_path}")
    print(f"  agent_e2e: {sum(1 for d in full_set if d['eval_type']=='agent_e2e')}")
    print(f"  retrieval: {sum(1 for d in full_set if d['eval_type']=='retrieval')}")
    print(f"  memory:    {sum(1 for d in full_set if d['eval_type']=='memory')}")


if __name__ == "__main__":
    main()
