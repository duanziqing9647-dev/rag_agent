"""
生成质量评估（LLM-as-Judge）

不依赖参考答案，直接用 LLM 从两个维度评判生成的答案：
- faithfulness（忠实度）：答案中的关键陈述能否在检索文档中找到依据（抓"臆造/幻觉"）
- relevance（相关性）：答案是否正面回答了用户问题（抓"答非所问"）

评分规则：三档 0 / 0.5 / 1.0，temperature=0 保证结果可复现；
解析失败按 0 处理，保证评估流程不中断。
"""
import re
from typing import Optional, Sequence

from core.config_manager import get_config
from core.llm_client import create_llm_client, BaseLLMClient
from utils.logger import get_logger

logger = get_logger(__name__)

# 合法档位及其数值（LLM 可能输出 "1" 或 "1.0"）
_VALID_SCORES = {"0": 0.0, "0.5": 0.5, "1": 1.0, "1.0": 1.0}


def _get_client(client: Optional[BaseLLMClient]) -> BaseLLMClient:
    """优先使用外部注入的客户端，否则按配置创建"""
    if client is not None:
        return client
    llm_config = get_config().llm
    return create_llm_client(
        provider=llm_config.provider,
        model=llm_config.model,
        api_key=llm_config.api_key,
        base_url=llm_config.base_url,
    )


def _ask_score(prompt: str, client: BaseLLMClient) -> float:
    """调用 LLM 打分，并把输出容错解析为 0 / 0.5 / 1.0"""
    try:
        raw = client.generate(prompt, temperature=0).strip()
    except Exception as e:
        logger.error(f"LLM 打分调用失败: {e}")
        return 0.0
    match = re.search(r"\b(1\.0|0\.5|1|0)\b", raw)
    if match is None:
        logger.warning(f"无法从 LLM 输出中解析分数: {raw!r}，按 0 处理")
        return 0.0
    return _VALID_SCORES[match.group(1)]


def faithfulness(question: str, answer: str, retrieved_docs: Sequence[str],
                 client: Optional[BaseLLMClient] = None) -> float:
    """忠实度：答案关键陈述是否都有检索文档支撑

    :param question: 用户问题
    :param answer: 系统生成的答案
    :param retrieved_docs: 检索到的文档片段文本列表
    :param client: 可注入的 LLM 客户端（测试用），默认按配置创建
    """
    docs_text = "\n\n".join(f"[片段 {idx + 1}]\n{doc}" for idx, doc in enumerate(retrieved_docs))
    prompt = f"""你是答案质量评估员。请判断"答案"中的每个关键陈述是否都能在"检索片段"中找到支持。

用户问题：{question}

检索片段：
{docs_text}

答案：
{answer}

评分规则（只输出一个数字，不要输出任何其他内容）：
- 1：所有关键陈述都有检索片段支持，且无关键信息遗漏
- 0.5：部分陈述有支持，部分无法验证或存在轻微错误
- 0：答案完全不基于检索片段（臆造）或存在明显事实错误
"""
    return _ask_score(prompt, client)


def relevance(question: str, answer: str,
              client: Optional[BaseLLMClient] = None) -> float:
    """相关性：答案是否正面回答了用户问题

    :param question: 用户问题
    :param answer: 系统生成的答案
    :param client: 可注入的 LLM 客户端（测试用），默认按配置创建
    """
    prompt = f"""你是答案质量评估员。请判断"答案"是否正面回答了"用户问题"。

用户问题：{question}

答案：
{answer}

评分规则（只输出一个数字，不要输出任何其他内容）：
- 1：完整且直接地回答了问题
- 0.5：部分相关，但有偏离、答非所问或信息不完整
- 0：完全不相关，没有回答到问题
"""
    return _ask_score(prompt, client)
