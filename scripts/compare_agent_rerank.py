"""独立问题的 Agent 重排对照；每个模式独立进程，禁用跨题记忆。"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent.react_agent import ReActAgent
from agent.tool_executor import ToolExecutor
from core.config_manager import get_config
from core.evaluator.judge import faithfulness, relevance
from core.llm_client import create_llm_client
from core.query_processor import QueryProcessor
from tools.rag_tool import RAGTool, normalize_results
from core.evaluator.metrics import recall_at_k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['hybrid', 'rerank'], required=True)
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--output', required=True)
    parser.add_argument('--test-set', default='data/eval/technical_agent_pilot.json')
    args = parser.parse_args()
    cfg = get_config()
    llm = create_llm_client(provider=cfg.llm.provider, model=cfg.llm.model,
                            api_key=cfg.llm.api_key, base_url=cfg.llm.base_url)
    rag = RAGTool(storage_path=str(ROOT / cfg.rag.storage_path),
                  collection_name=cfg.rag.collection_name,
                  hybrid_enabled=True, rerank_enabled=args.mode == 'rerank')
    items = json.loads((ROOT / args.test_set).read_text(encoding='utf-8'))[:args.limit]
    records = []
    try:
        for item in items:
            seen = []
            def search(query):
                results = rag.query(query, top_k=cfg.rag.top_k)
                seen.extend(results)
                return rag.format_results(results)
            tools = ToolExecutor()
            tools.register('knowledge_base', search, '从本地知识库中检索信息', {'query': '查询问题（字符串）'})
            processor = QueryProcessor(llm, max_sub_questions=cfg.query.max_sub_questions,
                                       intent_enabled=cfg.query.intent_enabled,
                                       decomposition_enabled=cfg.query.decomposition_enabled,
                                       rewrite_enabled=cfg.query.rewrite_enabled)
            agent = ReActAgent(llm, tools, max_iterations=cfg.agent.max_iterations,
                               query_processor=processor, context_manager=None, long_term_memory=None)
            started = time.perf_counter()
            try:
                answer = agent.run(item['question'])
                error = None
            except Exception as exc:
                answer, error = '', str(exc)
            elapsed = time.perf_counter() - started
            retrieved = normalize_results(seen)
            records.append({'question': item['question'], 'reference_answer': item.get('reference_answer'),
                            'answer': answer, 'error': error, 'category': item.get('category'), 'latency_seconds': elapsed,
                            'retrieved': retrieved, 'evidence': [r['content'] for r in seen],
                            'evidence_recall': recall_at_k(retrieved, item['relevant_docs'], max(len(retrieved), 1)),
                            'faithfulness': faithfulness(item['question'], answer, [r['content'] for r in seen], llm) if seen and answer else None,
                            'relevance': relevance(item['question'], answer, llm) if answer else None})
            Path(args.output).write_text(json.dumps({'mode': args.mode, 'records': records}, ensure_ascii=False, indent=2), encoding='utf-8')
    finally:
        rag.client.close()


if __name__ == '__main__':
    main()
