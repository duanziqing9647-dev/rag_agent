"""
评估报告生成（Markdown）

把 run_evaluation 采集的结果渲染成一份可读报告，分三部分：
1. 逐条明细（每条问题各指标分数）
2. 汇总均值（全样本各指标平均）
3. 失败案例分析（检索未命中 / 内容不相关的问题）

本模块只负责"格式化"：不采集数据、不调用 LLM、不写文件。
"""
from datetime import datetime
from typing import Sequence

# 指标展示顺序与列名（record 与 summary 中的字段名一致）
_METRIC_FIELDS = [
    ("precision_at_k", "P@K"),
    ("recall_at_k", "R@K"),
    ("mrr", "MRR"),
    ("ndcg_at_k", "nDCG@K"),
    ("content_at_k", "Content@K"),
    ("faithfulness", "Faithfulness"),
    ("relevance", "Relevance"),
]


def _fmt(value: float) -> str:
    """统一格式化为三位小数"""
    return f"{value:.3f}"


def _render_detail(records: Sequence[dict]) -> str:
    """渲染逐条明细表格"""
    lines = ["## 1. 逐条明细", ""]
    header = "| # | 问题 | " + " | ".join(label for _, label in _METRIC_FIELDS) + " |"
    separator = "|---|" + "---|" * len(_METRIC_FIELDS) + "---|"
    lines.append(header)
    lines.append(separator)
    for idx, rec in enumerate(records, 1):
        values = " | ".join(_fmt(rec[field]) for field, _ in _METRIC_FIELDS)
        lines.append(f"| {idx} | {rec['question']} | {values} |")
    lines.append("")
    return "\n".join(lines)


def _render_summary(summary: dict) -> str:
    """渲染汇总均值表格"""
    lines = ["## 2. 汇总（全样本均值）", ""]
    lines.append("| 指标 | 均值 |")
    lines.append("|------|------|")
    for field, label in _METRIC_FIELDS:
        lines.append(f"| {label} | {_fmt(summary[field])} |")
    lines.append("")
    return "\n".join(lines)


def _render_failures(failures: Sequence[dict]) -> str:
    """渲染失败案例分析表格（无失败时给出提示行）"""
    lines = ["## 3. 失败案例分析", ""]
    if not failures:
        lines.append("_无失败案例，所有样本均命中且内容相关。_")
        lines.append("")
        return "\n".join(lines)
    lines.append("| 问题 | 原因 |")
    lines.append("|------|------|")
    for fail in failures:
        lines.append(f"| {fail['question']} | {fail['reason']} |")
    lines.append("")
    return "\n".join(lines)


def render_report(records: Sequence[dict], summary: dict,
                  failures: Sequence[dict]) -> str:
    """渲染完整评估报告

    :param records: 逐条结果列表，每条含 question 及全部指标字段
    :param summary: 各指标均值（字段与 records 一致）
    :param failures: 失败案例列表，每项含 question 与 reason
    :return: Markdown 报告字符串
    """
    parts = [
        "# RAG 评估报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 测试样本数：{len(records)}",
        "",
        _render_detail(records),
        _render_summary(summary),
        _render_failures(failures),
    ]
    return "\n".join(parts)
