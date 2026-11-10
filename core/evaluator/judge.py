"""
生成质量评估（LLM-as-Judge）

不依赖参考答案，直接用 LLM 从两个维度评判生成的答案：
- faithfulness（忠实度）：答案中的关键陈述能否在检索文档中找到依据（抓"臆造/幻觉"）
- relevance（相关性）：答案是否正面回答了用户问题（抓"答非所问"）

评分规则：三档 0 / 0.5 / 1.0，temperature=0 保证结果可复现；
解析失败按 0 处理，保证评估流程不中断。
"""
import math
import re
from collections import Counter
from typing import List, Optional, Sequence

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


# 引用编号：支持 [1] 与【1】；排除 Markdown 链接 [1](url) 这类非引用场景
_CITATION_RE = re.compile(r"\[(\d+)\](?!\()|【(\d+)】")
# 中英文句末标点/换行后切句，保留句末标点
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")
# 只由引用编号组成的片段（如 "。[3]" 切出来的 "[3]"）
_CITATION_ONLY_RE = re.compile(r"(?:\[\d+\]|【\d+】)+")
# 段首的引用编号（"…token。[1]不同模型…" 切出的 "[1]不同模型…"）
_LEADING_CITATION_RE = re.compile(r"^((?:\[\d+\]|【\d+】)+)")
# 代码块：整段跳过，不参与支撑度/归因判断
_FENCE_BLOCK_RE = re.compile(r"```.*?(?:```|$)", re.DOTALL)


def split_claim_sentences(answer: str) -> List[str]:
    """切句并把引用编号并回它真正归属的句子。

    - 跳过 ``` 代码块：代码行没有可溯源的语义句子。
    - 模型常写成"结论。[1]下一句"，按句末标点切开会得到 ["结论。", "[1]下一句"]：
      编号落在下一句开头，既让上一句失去引用，也让下一句被编号污染。
      这里把段首编号移回上一句；只剩编号的片段则直接并入上一句。
    """
    sentences: List[str] = []
    for segment in _SENTENCE_SPLIT_RE.split(_FENCE_BLOCK_RE.sub("", answer)):
        match = _LEADING_CITATION_RE.match(segment)
        if match and sentences:
            sentences[-1] += match.group(1)
            segment = segment[match.end():]
        if not segment.strip():
            continue
        if sentences and _CITATION_ONLY_RE.fullmatch(segment.strip()):
            sentences[-1] += segment
            continue
        sentences.append(segment)
    return sentences


def extract_citation_ids(text: str) -> List[int]:
    """提取文本中的引用编号"""
    return [int(a or b) for a, b in _CITATION_RE.findall(text)]


def citation_stats(answer: str, citations: Sequence[dict]) -> dict:
    """统计答案引用编号的有效性。

    valid_citation_rate = 有效编号数 / 答案中出现的去重编号数。
    无引用时记 0，避免"没标注引用"被当成满分。
    """
    cited = list(dict.fromkeys(extract_citation_ids(answer)))
    valid_ids = {c["index"] for c in citations}
    valid = [i for i in cited if i in valid_ids]
    invalid = [i for i in cited if i not in valid_ids]
    return {
        "cited_ids": cited,
        "valid_ids": valid,
        "invalid_ids": invalid,
        "valid_citation_rate": len(valid) / len(cited) if cited else 0.0,
    }


_EN_TERM_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_CJK_RUN_TERM_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def text_terms(text: str) -> set:
    """轻量词项：英文/数字词 + 中文连续片段的双字组合（评估侧不引入分词依赖）"""
    terms = {w.lower() for w in _EN_TERM_RE.findall(text)}
    for chunk in _CJK_RUN_TERM_RE.findall(text):
        terms.update(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return terms


def support_scores(answer: str, citations: Sequence[dict],
                   min_coverage: float = 0.6) -> dict:
    """确定性引用支撑度：句子词项被命中片段覆盖的比例（IDF 加权）。

    不调用 LLM，同一输入永远得到同一分数。它衡量的是"关键词/表述是否在片段中出现"，
    比 LLM judge 弱，但可复现，适合做回归与跨版本对比。

    :param min_coverage: 判为"被支撑"的覆盖率阈值
    :return: {"score", "supported_rate", "pairs", "invalid_pairs", "total"}
    """
    by_id = {c["index"]: c for c in citations}

    # 以本轮来源为语料统计 IDF：稀有词（如"幻觉"）比通用词（如"模型"）权重更高
    df = Counter()
    for citation in citations:
        df.update(text_terms(str(citation.get("content", ""))))
    n_sources = len(citations)
    idf = {term: math.log((n_sources + 1) / (freq + 1)) + 1.0
           for term, freq in df.items()}

    pairs = []
    invalid_pairs = 0
    for raw in split_claim_sentences(answer):
        sentence = raw.strip()
        if not sentence:
            continue
        # "具体来说，RAG 能够：" 这类引导句没有可溯源内容，不计入分母
        if sentence.endswith(("：", ":")):
            continue
        ids = list(dict.fromkeys(extract_citation_ids(sentence)))
        if not ids:
            continue
        terms = text_terms(sentence)
        total_weight = sum(idf.get(t, 1.0) for t in terms) or 1.0
        for cid in ids:
            source = by_id.get(cid)
            if source is None:
                invalid_pairs += 1
                continue
            shared = terms & text_terms(str(source.get("content", "")))
            coverage = sum(idf.get(t, 1.0) for t in shared) / total_weight
            pairs.append({"sentence": sentence, "citation": cid,
                          "coverage": round(coverage, 4)})

    if not pairs:
        return {"score": 0.0, "supported_rate": 0.0, "pairs": [],
                "invalid_pairs": invalid_pairs, "total": invalid_pairs}

    return {
        "score": sum(p["coverage"] for p in pairs) / len(pairs),
        "supported_rate": sum(1 for p in pairs if p["coverage"] >= min_coverage) / len(pairs),
        "pairs": pairs,
        "invalid_pairs": invalid_pairs,
        "total": len(pairs) + invalid_pairs,
    }


def _relevant_window(content: str, sentence: str, max_chars: int = 500) -> str:
    """从长片段中截取与句子最相关的一段。

    固定截前 500 字会让"被引片段"缺掉真正支撑句子的后半段，导致归因误判为不支持。
    这里按句切开片段，以词项重合度最高的句子为中心向两侧扩展，直到接近 max_chars。
    """
    if len(content) <= max_chars:
        return content
    parts = [p for p in _SENTENCE_SPLIT_RE.split(content) if p.strip()]
    if not parts:
        return content[:max_chars]

    sentence_terms = text_terms(sentence)
    scores = [len(text_terms(p) & sentence_terms) for p in parts]
    best = max(range(len(parts)), key=lambda i: scores[i])
    lo = hi = best
    length = len(parts[best])
    while True:
        left_len = len(parts[lo - 1]) if lo > 0 else None
        right_len = len(parts[hi + 1]) if hi + 1 < len(parts) else None
        if left_len is None and right_len is None:
            break
        take_left = right_len is None or (
            left_len is not None and scores[lo - 1] >= scores[hi + 1])
        if length + (left_len if take_left else right_len) > max_chars:
            break
        if take_left:
            lo -= 1
            length += left_len
        else:
            hi += 1
            length += right_len
    return "".join(parts[lo:hi + 1])


def attribution(question: str, answer: str, citations: Sequence[dict],
                client: Optional[BaseLLMClient] = None,
                max_source_chars: int = 500) -> dict:
    """判断答案里的每个 (句子, 引用编号) 是否真的被对应片段支撑。

    - 逐句拆出带引用的句子，再按引用编号展开成待判断项；
    - 无效编号（不在本轮来源清单里）直接记为不支持，不送 LLM；
    - attribution_accuracy = 被支撑的项数 / 全部项数；无引用时记 0。

    :return: {"accuracy", "total", "supported", "invalid_pairs", "unparsed"}
    """
    by_id = {c["index"]: c for c in citations}
    sentences = [s.strip() for s in split_claim_sentences(answer)
                 if s.strip() and extract_citation_ids(s)]

    all_pairs = []
    judge_pairs = []
    for sentence in sentences:
        for cid in dict.fromkeys(extract_citation_ids(sentence)):
            source = by_id.get(cid)
            all_pairs.append({"sentence": sentence, "citation": cid})
            if source is not None:
                judge_pairs.append({"sentence": sentence, "citation": cid,
                                    "source": source})

    total = len(all_pairs)
    invalid_pairs = total - len(judge_pairs)
    if total == 0:
        return {"accuracy": 0.0, "total": 0, "supported": 0,
                "invalid_pairs": 0, "unparsed": 0}
    if not judge_pairs:
        return {"accuracy": 0.0, "total": total, "supported": 0,
                "invalid_pairs": invalid_pairs, "unparsed": 0}

    blocks = []
    for item_id, pair in enumerate(judge_pairs, 1):
        source = pair["source"]
        excerpt = _relevant_window(str(source.get("content", "")),
                                   pair["sentence"], max_source_chars)
        blocks.append(
            f"[判断项 {item_id}]\n"
            f"答案句子：{pair['sentence']}\n"
            f"引用编号：[{pair['citation']}] 文档: {source.get('doc', '')} "
            f"| 章节: {source.get('section', '')}\n"
            f"引用片段：{excerpt}"
        )

    prompt = f"""你是引用归因评估员。请判断每个"判断项"中的引用片段是否直接支撑对应答案句子的关键结论。

规则：
1. 只依据给出的引用片段，不要使用外部知识；
2. 片段只是主题相关、但不足以支撑该结论 → 0；
3. 片段能直接支撑该结论（允许同义转述）→ 1；
4. 只输出结果，每行一个"判断项编号:分数"，不要输出其他内容，例如：
1:1
2:0

用户问题：{question}

{chr(10).join(blocks)}
"""
    client = _get_client(client)
    try:
        raw = client.generate(prompt, temperature=0)
    except Exception as e:
        logger.error(f"引用归因打分调用失败: {e}")
        raw = ""

    scores = {}
    for item_id, score in re.findall(r"(\d+)\s*[:：]\s*([01])", raw):
        scores[int(item_id)] = int(score)

    supported = sum(1 for i in range(1, len(judge_pairs) + 1) if scores.get(i) == 1)
    unparsed = len(judge_pairs) - len(scores)
    return {
        "accuracy": supported / total,
        "total": total,
        "supported": supported,
        "invalid_pairs": invalid_pairs,
        "unparsed": unparsed,
    }
