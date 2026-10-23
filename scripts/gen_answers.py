"""
最小化答案生成脚本（用于回退版本评估）
对测试集逐题调用 Agent 生成答案，保存为 JSON，供后续统一评分。
兼容 V1/V2/V3 各版本的模块差异。
"""
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# 所有版本统一用 Ollama 本地模型，保证对比公平
LLM_PROVIDER = "ollama"
LLM_MODEL = "qwen2.5:7b"

# 共享向量库（绝对路径，不依赖 worktree 位置）
SHARED_QDRANT = "/home/duan/workspace/Agentstudy/agent_rag/qdrant_storage"

# 测试集（从当前项目读取，各版本共用同一份）
TEST_SET_PATH = "/home/duan/workspace/Agentstudy/agent_rag/data/eval/test_set.json"

# 输出路径
VERSION_TAG = os.environ.get("VERSION_TAG", "v1")
OUTPUT_PATH = f"/home/duan/workspace/Agentstudy/agent_rag/data/eval/reports/answers_{VERSION_TAG}.json"


def main():
    from core.config_manager import get_config
    from core.llm_client import create_llm_client
    from agent.tool_executor import ToolExecutor
    from agent.react_agent import ReActAgent
    from tools.rag_tool import RAGTool

    config = get_config()
    rag_cfg = config.rag

    # 强制使用 Ollama（忽略旧版 config 里的硬编码 API 配置）
    llm = create_llm_client(provider=LLM_PROVIDER, model=LLM_MODEL)

    # RAGTool 用共享向量库，但 collection_name 跟随该版本 config
    collection_name = getattr(rag_cfg, "collection_name", "rag_collection")
    rag_tool = RAGTool(storage_path=SHARED_QDRANT, collection_name=collection_name)

    # 注册 knowledge_base 工具，同时捕获检索结果供 faithfulness 评分
    executor = ToolExecutor()
    retrieved_store = []

    def rag_tool_wrapper(query: str) -> str:
        results = rag_tool.query(query, top_k=rag_cfg.top_k)
        formatted = rag_tool.format_results(results)
        # 保存检索到的文档片段文本
        docs = []
        for r in results:
            text = r.get("text") or r.get("content") or r.get("chunk") or ""
            if text:
                docs.append(text)
        retrieved_store.append(docs)
        return formatted

    executor.register(
        name="knowledge_base",
        func=rag_tool_wrapper,
        description="从本地知识库中检索信息",
        parameters={"query": "查询问题（字符串）"}
    )

    # 可选模块：V1 没有，V2/V3 有
    context_manager = None
    try:
        from core.context_manager import SlidingWindowContext
        context_manager = SlidingWindowContext(window_size=5)
    except ImportError:
        pass

    query_processor = None
    try:
        from core.query_processor import QueryProcessor
        query_processor = QueryProcessor(llm)
    except ImportError:
        pass

    # 构造 Agent（V1 只接受前两个参数，V2/V3 接受可选参数）
    try:
        agent = ReActAgent(
            llm_client=llm,
            tool_executor=executor,
            context_manager=context_manager,
            query_processor=query_processor,
        )
    except TypeError:
        # V1 没有 context_manager / query_processor 参数
        agent = ReActAgent(llm_client=llm, tool_executor=executor)

    # 加载测试集
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        test_set = json.load(f)

    answers = []
    total = len(test_set)
    for idx, item in enumerate(test_set, 1):
        question = item["question"]
        print(f"\n[{idx}/{total}] {question}")
        retrieved_before = len(retrieved_store)
        try:
            start = time.perf_counter()
            answer = agent.run(question)
            latency = time.perf_counter() - start
            # 收集本题检索到的所有文档片段
            docs = []
            for d_list in retrieved_store[retrieved_before:]:
                docs.extend(d_list)
            answers.append({
                "question": question,
                "answer": answer,
                "retrieved_docs": docs,
                "latency": round(latency, 2),
                "error": None,
            })
        except Exception as e:
            docs = []
            for d_list in retrieved_store[retrieved_before:]:
                docs.extend(d_list)
            answers.append({
                "question": question,
                "answer": "",
                "retrieved_docs": docs,
                "latency": 0,
                "error": str(e),
            })
            print(f"  ERROR: {e}")

    # 保存结果
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"version": VERSION_TAG, "answers": answers}, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 完成 {VERSION_TAG}，共 {len(answers)} 题")
    print(f"结果已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
