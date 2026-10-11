#!/usr/bin/env bash
# 一键运行 Agent 端到端评估
# 用法：
#   ./run_eval.sh              # 跑完整 20 题
#   ./run_eval.sh --limit 1    # 只跑 1 题（冒烟测试）
set -e

# 切到项目根目录（脚本所在目录）
cd "$(dirname "$0")"

# 临时取消代理（避免 DeepSeek API 走代理连不上）
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

# 用项目虚拟环境跑评估，透传所有命令行参数
.venv/bin/python scripts/run_agent_evaluation.py "$@"
