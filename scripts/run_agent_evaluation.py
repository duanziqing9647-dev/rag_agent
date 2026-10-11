"""
Agent RAG 项目通用端到端评估脚本

用途：每次做任何优化后跑一次，对比总分变化，量化优化效果。
      覆盖项目所有可优化方向，每个方向的优化都会让总分变动。

走真正的 agent.run() 链路（含 ReAct 推理、工具选择、短期记忆、查询改写），
不是 run_evaluation.py 那种"检索→直接调一次LLM"的简化链路。

总分设计（0-100，权重固定，跨运行不变）：
  检索质量 35%：  MRR 15% + nDCG@K 10% + Recall@K 10%
  答案质量 40%：  Faithfulness 20% + Relevance 20%
  效率     15%：  延迟得分 8% + 迭代轮数得分 7%
  鲁棒性   10%：  工具调用成功率 10%

各维度对应的优化方向：
  检索质量 → embedding 模型 / chunk_size / 混合召回 / 重排序
  答案质量 → prompt 工程 / LLM 选型 / 上下文筛选策略
  效率     → prompt 精简 / 工具设计 / 推理模型选型
  鲁棒性   → 错误处理 / 重试机制 / 工具参数校验

运行：
  cd agent_rag
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    .venv/bin/python scripts/run_agent_evaluation.py
  # 调试用：--limit 5 只跑前5题
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.config_manager import get_config
from core.llm_client import create_llm_client
from core.context_manager import SlidingWindowContext
from core.query_processor import QueryProcessor
from core.long_term_memory import LongTermMemory
from agent.tool_executor import ToolExecutor
from agent.react_agent import ReActAgent
from tools.rag_tool import RAGTool, normalize_results
from core.evaluator import metrics
from core.evaluator.judge import faithfulness, relevance
from utils.logger import get_logger

logger = get_logger(__name__)

TEST_SET_PATH = PROJECT_ROOT / "data" / "eval" / "test_set.json"
RESULT_DIR = PROJECT_ROOT / "data" / "eval"

# ============ 总分权重（固定，跨运行不变，禁止为"好看"而调）============
WEIGHTS = {
    "mrr": 0.15,
    "ndcg_at_k": 0.10,
    "recall_at_k": 0.10,
    "faithfulness": 0.20,
    "relevance": 0.20,
    "latency": 0.08,
    "iterations": 0.07,
    "tool_success": 0.10,
}
# 效率归一化参数（超过阈值得 0 分）
LATENCY_THRESHOLD = 30.0   # 30 秒得 0 分
ITERATION_THRESHOLD = 5.0  # 5 轮得 0 分

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6, "权重之和必须为 1.0"


# ============ 工具执行器统计包装（不改原 ToolExecutor）============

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
            return 1.0  # 没调用工具不扣分（如闲聊直接回答）
        return self.success_count / self.call_count


# ============ 指标计算 ============

def compute_overall_score(summary: Dict[str, float]) -> float:
    """汇总成 0-100 的总分。

    延迟得分 = max(0, 1 - 平均延迟 / 30)
    迭代得分 = max(0, 1 - 平均迭代轮数 / 5)
    """
    latency_score = max(0.0, 1.0 - summary["avg_latency"] / LATENCY_THRESHOLD)
    iter_score = max(0.0, 1.0 - summary["avg_iterations"] / ITERATION_THRESHOLD)

    score = (
        WEIGHTS["mrr"] * summary["mrr"]
        + WEIGHTS["ndcg_at_k"] * summary["ndcg_at_k"]
        + WEIGHTS["recall_at_k"] * summary["recall_at_k"]
        + WEIGHTS["faithfulness"] * summary["faithfulness"]
        + WEIGHTS["relevance"] * summary["relevance"]
        + WEIGHTS["latency"] * latency_score
        + WEIGHTS["iterations"] * iter_score
        + WEIGHTS["tool_success"] * summary["tool_success_rate"]
    ) * 100
    return round(score, 2)


def load_test_set() -> list:
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


# ============ 单题评估 ============

def evaluate_one(item: dict, rag_tool: RAGTool, agent: ReActAgent,
                 executor: InstrumentedToolExecutor, llm, k: int) -> dict:
    """评估单题：检索指标 + Agent 答案质量 + 延迟 + 迭代轮数 + 工具成功率"""
    question = item["question"]
    relevant_docs = item["relevant_docs"]

    # 1. 检索指标（独立跑一次 RAGTool，与 Agent 内部检索一致）
    results = rag_tool.query(question, top_k=k)
    retrieved = normalize_results(results)
    record = {
        "question": question,
        "precision_at_k": metrics.precision_at_k(retrieved, relevant_docs, k),
        "recall_at_k": metrics.recall_at_k(retrieved, relevant_docs, k),
        "mrr": metrics.mrr(retrieved, relevant_docs),
        "ndcg_at_k": metrics.ndcg_at_k(retrieved, relevant_docs, k),
    }

    # 2. 走完整 Agent 链路（含 ReAct、工具选择、短期记忆）
    executor.reset()
    start = time.perf_counter()
    try:
        answer = agent.run(question)
    except Exception as e:
        # 单题失败（如 LLM 网络断连）不中断整体评估，记为兜底答案
        logger.error(f"[{question}] Agent 执行失败，记为兜底: {e}")
        answer = "（评估时执行失败）"
    latency = time.perf_counter() - start
    record["latency"] = round(latency, 3)
    record["iterations"] = executor.call_count
    record["tool_success_rate"] = executor.success_rate

    # 3. 答案质量（LLM-as-Judge）
    contents = [r["content"] for r in results]
    record["faithfulness"] = faithfulness(question, answer, contents, llm)
    record["relevance"] = relevance(question, answer, llm)

    return record


# ============ 汇总与报告 ============

def build_summary(records: list) -> dict:
    size = len(records)
    if size == 0:
        return {}
    fields = ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k",
              "faithfulness", "relevance", "tool_success_rate"]
    summary = {f: sum(r[f] for r in records) / size for f in fields}
    summary["avg_latency"] = sum(r["latency"] for r in records) / size
    summary["avg_iterations"] = sum(r["iterations"] for r in records) / size
    summary["overall_score"] = compute_overall_score(summary)
    return summary


def render_report(records: list, summary: dict) -> str:
    n = len(records)
    lines = []
    lines.append("# Agent RAG 端到端评估报告")
    lines.append("")
    lines.append(f"- 样本数：{n}，top_k={get_config().rag.top_k}")
    lines.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # 总分（最醒目）
    lines.append("## 总分 Overall Score")
    lines.append("")
    lines.append(f"**{summary['overall_score']} / 100**")
    lines.append("")
    lines.append("权重（固定，跨运行不变）：")
    lines.append(f"- 检索质量 35%：MRR({WEIGHTS['mrr']}) + nDCG({WEIGHTS['ndcg_at_k']}) "
                 f"+ Recall({WEIGHTS['recall_at_k']})")
    lines.append(f"- 答案质量 40%：忠实度({WEIGHTS['faithfulness']}) + 相关性({WEIGHTS['relevance']})")
    lines.append(f"- 效率 15%：延迟({WEIGHTS['latency']}) + 迭代({WEIGHTS['iterations']})")
    lines.append(f"- 鲁棒性 10%：工具成功率({WEIGHTS['tool_success']})")
    lines.append("")

    # 分项均值
    lines.append("## 分项均值")
    lines.append("")
    lines.append("| 维度 | 指标 | 值 | 优化方向 |")
    lines.append("|------|------|-----|---------|")
    lines.append(f"| 检索 | Precision@K | {summary['precision_at_k']:.3f} | 检索准确率 |")
    lines.append(f"| 检索 | Recall@K | {summary['recall_at_k']:.3f} | 检索召回率 |")
    lines.append(f"| 检索 | MRR | {summary['mrr']:.3f} | 首条命中排名 |")
    lines.append(f"| 检索 | nDCG@K | {summary['ndcg_at_k']:.3f} | 排序质量 |")
    lines.append(f"| 答案 | Faithfulness | {summary['faithfulness']:.3f} | 忠实度（无幻觉）|")
    lines.append(f"| 答案 | Relevance | {summary['relevance']:.3f} | 相关性（答非所问）|")
    lines.append(f"| 效率 | Avg Latency | {summary['avg_latency']:.2f}s | 端到端延迟 |")
    lines.append(f"| 效率 | Avg Iterations | {summary['avg_iterations']:.1f} | Agent 迭代轮数 |")
    lines.append(f"| 鲁棒性 | Tool Success Rate | {summary['tool_success_rate']:.3f} | 工具调用成功率 |")
    lines.append("")

    # 逐条明细
    lines.append("## 逐条明细")
    lines.append("")
    lines.append("| # | 问题 | MRR | 忠实 | 相关 | 延迟(s) | 迭代 | 成功率 |")
    lines.append("|---|------|-----|------|------|---------|------|--------|")
    for idx, r in enumerate(records, 1):
        q = r["question"][:18] + ("…" if len(r["question"]) > 18 else "")
        lines.append(f"| {idx} | {q} | {r['mrr']:.2f} | {r['faithfulness']:.1f} | "
                     f"{r['relevance']:.1f} | {r['latency']:.1f} | {r['iterations']} | "
                     f"{r['tool_success_rate']:.2f} |")
    lines.append("")

    # 失败案例
    lines.append("## 失败案例（MRR=0 或 忠实度=0 或 相关性=0）")
    lines.append("")
    failures = [r for r in records
                if r["mrr"] == 0 or r["faithfulness"] == 0 or r["relevance"] == 0]
    if not failures:
        lines.append("（无失败案例）")
    else:
        for r in failures:
            reasons = []
            if r["mrr"] == 0:
                reasons.append("检索未命中")
            if r["faithfulness"] == 0:
                reasons.append("答案不忠实")
            if r["relevance"] == 0:
                reasons.append("答案不相关")
            lines.append(f"- **{r['question']}**：{'；'.join(reasons)}")
    lines.append("")

    return "\n".join(lines)


# ============ 主流程 ============

def main():
    parser = argparse.ArgumentParser(description="Agent RAG 通用端到端评估")
    parser.add_argument("--limit", type=int, default=None,
                        help="只跑前 N 题（调试用，默认全量）")
    args = parser.parse_args()

    config = get_config()
    k = config.rag.top_k

    # 存储路径锚定到项目根
    storage_path = config.rag.storage_path
    if not Path(storage_path).is_absolute():
        storage_path = str(PROJECT_ROOT / storage_path)

    # 初始化组件（与 main.run_chat 保持一致）
    llm = create_llm_client(
        provider=config.llm.provider,
        model=config.llm.model,
        api_key=config.llm.api_key,
        base_url=config.llm.base_url,
    )

    rag_tool = RAGTool(storage_path=storage_path,
                       collection_name=config.rag.collection_name)

    executor = InstrumentedToolExecutor()
    executor.register(
        name="knowledge_base",
        func=lambda query: rag_tool.format_results(rag_tool.query(query, top_k=k)),
        description="从本地知识库中检索信息",
        parameters={"query": "查询问题（字符串）"},
    )

    # 长期记忆（第三层）：复用 RAGTool 的 Qdrant client，每轮自动检索注入 prompt
    long_term_memory = None
    if config.rag.long_term_memory_enabled:
        long_term_memory = LongTermMemory(
            client=rag_tool.client,
            collection_name=config.rag.memory_collection_name,
            llm_client=llm,
            quality_threshold=config.rag.memory_quality_threshold,
            similarity_threshold=config.rag.memory_similarity_threshold,
            top_k=config.rag.memory_top_k,
        )

    context_manager = SlidingWindowContext(window_size=5)
    query_processor = QueryProcessor(
        llm,
        max_sub_questions=config.query.max_sub_questions,
        intent_enabled=config.query.intent_enabled,
        decomposition_enabled=config.query.decomposition_enabled,
        rewrite_enabled=config.query.rewrite_enabled,
    )
    agent = ReActAgent(llm, executor, max_iterations=config.agent.max_iterations,
                       context_manager=context_manager,
                       query_processor=query_processor,
                       long_term_memory=long_term_memory)

    # 加载测试集
    test_set = load_test_set()
    if args.limit:
        test_set = test_set[:args.limit]
    logger.info(f"开始评估，共 {len(test_set)} 题")

    records = []
    for idx, item in enumerate(test_set, 1):
        logger.info(f"[{idx}/{len(test_set)}] {item['question']}")
        records.append(evaluate_one(item, rag_tool, agent, executor, llm, k))

    summary = build_summary(records)
    report = render_report(records, summary)

    # 落盘
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = RESULT_DIR / f"agent_eval_{ts}.json"
    md_path = RESULT_DIR / f"agent_eval_{ts}.md"
    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "weights": WEIGHTS,
        "summary": summary,
        "records": records,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n{'='*60}")
    print(f"评估完成")
    print(f"总分 Overall Score: {summary['overall_score']} / 100")
    print(f"{'='*60}")
    print(f"  检索 MRR={summary['mrr']:.3f}  nDCG={summary['ndcg_at_k']:.3f}  "
          f"Recall={summary['recall_at_k']:.3f}")
    print(f"  答案 忠实度={summary['faithfulness']:.3f}  相关性={summary['relevance']:.3f}")
    print(f"  效率 延迟={summary['avg_latency']:.2f}s  迭代={summary['avg_iterations']:.1f}轮")
    print(f"  鲁棒性 工具成功率={summary['tool_success_rate']:.3f}")
    print(f"\nJSON: {json_path}")
    print(f"报告: {md_path}")


if __name__ == "__main__":
    main()
