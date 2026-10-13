#!/usr/bin/env bash
# 评估数据一键准备脚本
#
# 用途：把项目自带的 benchmark 数据导入向量库，并生成统一测试集。
#      别人拿到项目后，只需运行这一个脚本，即可开始评估。
#
# 数据来源：项目自带（data/eval/benchmarks/），不需要联网下载。
# 如需重新下载原始数据，加 --download 参数。
#
# 用法：
#   ./setup_eval.sh                    # 用项目自带数据，一键准备（推荐）
#   ./setup_eval.sh --download         # 先从网上下载数据，再准备
set -e

# 切到项目根目录（脚本所在目录）
cd "$(dirname "$0")"

# 临时取消代理
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

DOWNLOAD_FLAG=""
for arg in "$@"; do
    case "$arg" in
        --download) DOWNLOAD_FLAG="--download" ;;
    esac
done

echo "============================================================"
echo "  评估数据一键准备"
echo "============================================================"
echo ""

# 1. CRUD-RAG：索引 2397 篇新闻到 crud_rag_bench 集合 + 生成 200 题测试集
echo ">>> [1/3] CRUD-RAG 数据准备"
.venv/bin/python scripts/load_crud_rag.py $DOWNLOAD_FLAG
echo ""

# 2. LongMemEval：索引 ~24000 个 session 到 longmemeval_bench 集合 + 生成 470 题测试集
echo ">>> [2/3] LongMemEval 数据准备"
.venv/bin/python scripts/load_longmemeval.py $DOWNLOAD_FLAG
echo ""

# 3. 合并三个测试集为 full_eval_set.json（708 题）
echo ">>> [3/3] 合并测试集"
.venv/bin/python scripts/merge_eval_sets.py
echo ""

echo "============================================================"
echo "  数据准备完成！"
echo "============================================================"
echo ""
echo "向量库集合："
echo "  - crud_rag_bench（CRUD-RAG 新闻文档）"
echo "  - longmemeval_bench（LongMemEval 对话历史）"
echo ""
echo "测试集："
echo "  - data/eval/test_set.json（自建 38 题）"
echo "  - data/eval/crud_rag_test_set.json（200 题）"
echo "  - data/eval/longmemeval_test_set.json（470 题）"
echo "  - data/eval/full_eval_set.json（合并 708 题）"
echo ""
echo "运行评估："
echo "  ./run_eval.sh --full"
echo "============================================================"
