#!/usr/bin/env bash
# 一键运行评估
# 用法：
#   ./run_eval.sh                  # 跑 Agent 端到端评估（默认 38 题）
#   ./run_eval.sh --limit 1        # 端到端评估只跑 1 题（冒烟测试）
#   ./run_eval.sh --crud           # 跑 CRUD-RAG 中文基准检索评估（200 题）
#   ./run_eval.sh --crud --mode vector   # CRUD-RAG 指定检索模式（vector/hybrid/rerank）
#   ./run_eval.sh --full           # 跑统一评估（检索+端到端+长期记忆，708题）
#   ./run_eval.sh --full --limit-e2e 5 --limit-memory 50  # 统一评估，限制各子集题数
set -e

# 切到项目根目录（脚本所在目录）
cd "$(dirname "$0")"

# 临时取消代理（避免 DeepSeek API 走代理连不上）
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

# 解析参数
MODE="agent"
CRUD_MODE="rerank"
EXTRA_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --crud)
            MODE="crud"
            ;;
        --full)
            MODE="full"
            ;;
        --mode)
            # 下一个参数是模式值，由下面处理
            ;;
        vector|hybrid|rerank)
            # 如果上一个参数是 --mode，则更新 CRUD 模式
            CRUD_MODE="$arg"
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

if [ "$MODE" = "crud" ]; then
    echo ">>> 运行 CRUD-RAG 检索评估（模式=$CRUD_MODE，集合=crud_rag_bench，200 题）"
    .venv/bin/python scripts/run_retrieval_comparison.py \
        --mode "$CRUD_MODE" \
        --collection crud_rag_bench \
        --test-set data/eval/crud_rag_test_set.json \
        --tag crud
elif [ "$MODE" = "full" ]; then
    echo ">>> 运行统一评估（检索+端到端+长期记忆，共 708 题）"
    .venv/bin/python scripts/run_full_evaluation.py "${EXTRA_ARGS[@]}"
else
    echo ">>> 运行 Agent 端到端评估"
    .venv/bin/python scripts/run_agent_evaluation.py "${EXTRA_ARGS[@]}"
fi
