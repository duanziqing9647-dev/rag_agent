"""
检索内容精确性评估（LLM-as-Judge）

对每条 (问题, 检索片段) 打相关度分 0/1/2，回答"检索到的片段内容是否真的有用"：
- 2：片段内容直接包含或完整支撑问题答案
- 1：片段内容与问题相关，但只有部分/间接信息
- 0：片段内容与问题无关

并基于该分数提供聚合指标 content_precision_at_k（内容级命中率）：
top_k 中相关度 >= 1 的片段占比。不改变现有四个检索指标（二值命中）。
"""
import re
from typing import Optional, Sequence

from core.llm_client import BaseLLMClient
from core.evaluator.judge import _get_client
from utils.logger import get_logger

logger = get_logger(__name__)

# 合法档位及其数值
_VALID_SCORES = {"0": 0, "1": 1, "2": 2}


def content_relevance(question: str, chunk_text: str, client: Optional[BaseLLMClient] = None) -> int:
    """单个检索片段与问题的相关度评分（0/1/2）

    :param question: 用户问题
    :param chunk_text: 检索片段的文本内容
    :param client: 可注入的 LLM 客户端（测试用），默认复用 judge 的客户端创建逻辑
    """
    prompt = f"""你是检索质量评估员。请判断"检索片段"是否包含回答"用户问题"所需的信息。

    用户问题：{question}

    检索片段：
    {chunk_text}

    评分规则（只输出一个数字，不要输出任何其他内容）：
    - 2：片段直接包含或完整支撑问题的答案
    - 1：片段与问题相关，但只提供部分或间接信息
    - 0：片段与问题无关
    """
    llm = _get_client(client)
    try:
        raw = llm.generate(prompt, temperature=0).strip()
    except Exception as e:
        logger.error(f"LLM 打分调用失败: {e}")
        return 0
    match = re.search(r"\b(2|1|0)\b", raw)
    if match is None:
        logger.warning(f"无法从 LLM 输出中解析分数: {raw!r}，按 0 处理")
        return 0
    return _VALID_SCORES[match.group(1)]


def content_precision_at_k(question: str, retrieved: Sequence[dict], k: int,
                           client: Optional[BaseLLMClient] = None) -> float:
    """内容级命中率@K：top_k 中相关度 >= 1 的片段占比

    :param question: 用户问题
    :param retrieved: 检索片段列表，每项需含 "content" 字段
    :param k: 取前 k 个片段
    :param client: 可注入的 LLM 客户端（测试用）
    """
    if k <= 0:
        return 0.0
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if content_relevance(question, item.get("content", ""), client) >= 1)
    return hits / k
