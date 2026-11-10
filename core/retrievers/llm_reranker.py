"""LLM 重排序召回器（装饰器式）

两阶段检索的第二阶段：内层召回器（向量 / 混合）先便宜地粗排出候选池，
本召回器再让 LLM 拿着原始问题读懂每个候选正文，做 Listwise 精排，只保留 top_n。

它与 Vector/BM25/Hybrid 一样实现 BaseRetriever，对外仍是 retrieve(query, top_n) -> [id]，
因此门面 RAGTool 无感知——这只是在任意召回器外面"套一层"。

非核心增强，处处可降级：取正文失败 / LLM 调用失败 / 返回无法解析，都退回内层召回原序，
绝不让重排拖垮整条检索。
"""
import json
import re
from typing import List, Tuple

from core.bm25_index import DocId
from utils.logger import get_logger

from .base import BaseRetriever

logger = get_logger(__name__)

# 强约束输出格式的 Listwise 提示词：只回一个 JSON，编号必须齐全且不重复。
# 2026-11-06 提示词 A/B：4 维并列标准（V2）与"答案优先 + 三条硬约束"（V3）在
# CRUD-200 与技术文档 38 题上均低于本版简明提示词，故保留原版；改动记录见 OPTIMIZATION_PLAN。
_PROMPT_TEMPLATE = """你是一个检索结果重排序专家。请根据"问题"判断下面每个候选片段的相关性，
按与问题的相关程度从高到低重新排序。判断标准：能直接回答问题的片段排最前，仅话题沾边但答非所问的靠后。

问题：{query}

候选片段：
{candidates}

输出要求（严格遵守）：
1. 只输出一个 JSON 对象，不要输出任何解释、前后缀或 markdown 代码块标记；
2. 格式为 {{"ranked": [编号, ...]}}；
3. 必须包含全部 {n} 个编号，每个编号恰好出现一次，按相关性从高到低排列。
"""


def _build_prompt(query: str, candidates: List[Tuple[int, DocId, str]],
                  max_chars: int) -> str:
    """把候选正文拼成带编号的提示词。

    :param candidates: [(1-based 编号, chunk id, 正文), ...]
    :param max_chars: 每段正文最多保留的字符数，超出截断（控制上下文与费用）
    """
    blocks = []
    for pos, _id, text in candidates:
        text = (text or "").replace("\n", " ").replace("\r", " ").strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        blocks.append(f"[{pos}] {text}")
    return _PROMPT_TEMPLATE.format(
        query=query, candidates="\n".join(blocks), n=len(candidates))


def _parse_ranking(text: str, n: int) -> List[int]:
    """健壮解析 LLM 返回的编号序列（1-based）。

    容错策略：容忍前后废话/markdown 代码块（抠最外层 {...}）；只接受 1..n 内、
    不重复的整数；LLM 漏掉的编号按原顺序补到尾部。任何无法恢复的情况都退回
    原顺序 [1..n]，本函数自身绝不抛错。
    """
    fallback = list(range(1, n + 1))
    try:
        start, end = text.index("{"), text.rindex("}")
        ranked = json.loads(text[start:end + 1])["ranked"]

        seen, order = set(), []
        for x in ranked:
            # bool 是 int 的子类，显式排除，避免 True 被当成 1
            if isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= n and x not in seen:
                seen.add(x)
                order.append(x)

        # 缺失编号按原顺序补齐，保证候选不丢、长度恒为 n
        for x in range(1, n + 1):
            if x not in seen:
                order.append(x)

        if len(order) != n:
            raise ValueError(f"重排编号数量异常: 期望 {n}，实际 {len(order)}")
        return order
    except Exception as e:
        logger.warning(f"LLM 重排结果解析失败，沿用召回原序: {e}")
        return fallback


def _is_footer(text: str) -> bool:
    """只排除独立新闻页脚，不按长度过滤正文。"""
    return bool(re.fullmatch(r"\s*[（(]完[）)]\s*[【\[]编辑[^】\]]{0,80}[】\]]\s*", text or ""))


class RerankingRetriever(BaseRetriever):
    """对内层召回器的候选做 LLM 精排。自身不连接向量库做粗排，只负责精排。"""

    def __init__(self, inner: BaseRetriever, client, collection_name: str, llm,
                 candidate_n: int = 10, max_chunk_chars: int = 300,
                 filter_footers: bool = False, top1_anchor: bool = False):
        """
        :param inner: 被包装的内层召回器（VectorRetriever 或 HybridRetriever）
        :param client: 已构造好的 QdrantClient（注入复用，回库取候选正文）
        :param collection_name: 集合名
        :param llm: 精排用 LLM 客户端（依赖注入，需实现 chat(messages, temperature) -> str）
        :param candidate_n: 送 LLM 前先召回多少候选
        :param max_chunk_chars: 每段候选正文送入 LLM 的最大字符数
        :param top1_anchor: 是否只采纳重排榜首，其余槽位按召回原序回填
                               （默认 False=完全采用重排顺序）
        """
        self._inner = inner
        self._client = client
        self._collection_name = collection_name
        self._llm = llm
        self._candidate_n = candidate_n
        self._max_chunk_chars = max_chunk_chars
        self._filter_footers = filter_footers
        self._top1_anchor = top1_anchor
        self.filtered_contents = []

    def retrieve(self, query: str, top_n: int) -> List[DocId]:
        # 1. 内层先粗排，多捞一些候选（不少于 top_n）
        # ids是装排完序的chunkid
        ids = self._inner.retrieve(query, max(top_n, self._candidate_n))

        # 候选本就不多（<=top_n），重排不会改变返回集合，没必要花钱调 LLM
        if not ids or (len(ids) <= top_n and not self._filter_footers):
            return ids[:top_n]

        # 2~4. 取正文 + LLM 精排；任何环节失败都退回内层原序（优雅降级）
        try:
            records = self._client.retrieve(
                collection_name=self._collection_name,
                ids=list(ids),
                with_payload=True,
                with_vectors=False,
            )
            by_id = {record.id: record for record in records}

            # enumerate(..., start=1)：对外给 LLM 的编号从 1 开始（符合人类习惯）
            candidates = []
            for pos, chunk_id in enumerate(ids, start=1):
                record = by_id.get(chunk_id)
                content = (record.payload or {}).get("content", "") if record is not None else ""
                candidates.append((pos, chunk_id, content))

            if self._filter_footers:
                kept = []
                for _, chunk_id, content in candidates:
                    if _is_footer(content):
                        self.filtered_contents.append(content)
                    else:
                        kept.append((len(kept) + 1, chunk_id, content))
                candidates = kept
                if len(candidates) <= top_n:
                    return [item[1] for item in candidates]

            # 回填用的召回原序（页脚过滤之后），供 top1_anchor 保护覆盖
            fallback_ids = [item[1] for item in candidates]

            ranked_ids = self._rank_with_llm(query, candidates)

            # 只采纳榜首：保留重排对第一名的高精度，其余槽位回填召回原序，避免覆盖被重排挤掉
            if self._top1_anchor:
                anchor = ranked_ids[0]
                rest = [cid for cid in fallback_ids if cid != anchor]
                return ([anchor] + rest)[:top_n]

            return ranked_ids[:top_n]
        except Exception as e:
            logger.warning(f"LLM 重排序失败，沿用召回原序: {e}")
            return ids[:top_n]

    def _rank_with_llm(self, query: str,
                       candidates: List[Tuple[int, DocId, str]]) -> List[DocId]:
        """跑一趟 LLM 精排，返回所有候选的 id 顺序（1-based 编号已映射回 id）。"""
        prompt = _build_prompt(query, candidates, self._max_chunk_chars)
        resp = self._llm.chat(
            [{"role": "user", "content": prompt}], temperature=0)
        order = _parse_ranking(resp, len(candidates))
        return [candidates[pos - 1][1] for pos in order]
