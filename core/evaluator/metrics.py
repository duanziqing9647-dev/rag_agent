"""
检索质量评估指标（纯函数，不依赖 LLM）

输入：检索结果序列 + 官方标注的相关集合（均为"文档+章节"两级结构）
输出：Precision@K / Recall@K / MRR / nDCG@K 四个 0-1 之间的分数

两级命中定义：一个片段必须"归属的文档命中"并且"章节命中标注的关键章节"，
才能真正算作一次命中——解决"找对文件但选错段落仍算满分"的盲区。
"""
from typing import List, Sequence
from math import log2


def _is_match(retrieved_doc, retrieved_section, relevant: dict) -> bool:
    """判定单个片段是否命中：

    - 文档名必须完全等于标注的 doc
    - key_sections 为空列表 → 只需文档对即可（兼容文件级标注）
    - key_sections 非空 → 任一标注关键章节，需包含在检索章节中（子串匹配）。

    跨文档合并块的 doc/section 可能同为列表且一一对应（按下标配对，不可跨配）；
    单文档块允许 doc 为标量、section 为列表（该 doc 对所有 section 广播）。
    """
    docs = retrieved_doc if isinstance(retrieved_doc, list) else [retrieved_doc]
    sections = retrieved_section if isinstance(retrieved_section, list) else [retrieved_section]

    # 对齐成 (doc, section) 候选对：单 doc 多 section 时广播 doc，否则按下标配对
    if len(docs) == 1:
        pairs = [(docs[0], sec) for sec in sections]
    else:
        pairs = list(zip(docs, sections))

    key_sections = relevant["key_sections"]
    for doc, section in pairs:
        if doc != relevant["doc"]:
            continue
        if not key_sections:
            return True
        # 任一标注关键章节被该文档下的检索章节包含，即命中
        if any(ks in section for ks in key_sections):
            return True
    return False


def _match_sequence(retrieved: Sequence[dict], relevant_docs: Sequence[dict]) -> List[bool]:
    """把每个返回片段折算成命中/未命中，供四个指标共用"""
    return [
        # any：这个片段是否命中任一相关标注
        any(_is_match(item["doc"], item["section"], rel) for rel in relevant_docs)
        # 遍历每个检索片段
        for item in retrieved
    ]


def precision_at_k(retrieved: Sequence[dict], relevant_docs: Sequence[dict], k: int) -> float:
    """Precision@K：返回的 top_k 中命中占比（关心"回来的是否都有用"）"""
    if k <= 0:
        return 0.0
    matched = _match_sequence(retrieved, relevant_docs)[:k]
    return sum(matched) / k


def recall_at_k(retrieved: Sequence[dict], relevant_docs: Sequence[dict],
                k: int) -> float:
    """Recall@K：官方标注中被 top_k 覆盖到的条数占比（关心"该找的找到几个"）

    以"标注条"为单位去重计数：每条标注最多贡献 1（top_k 中任一片段命中即算覆盖），
    因此多个片段命中同一条标注不会重复累加，值域恒为 [0,1]。
    """
    if not relevant_docs or k <= 0:
        return 0.0
    topk = list(retrieved)[:k]
    covered = sum(
        1 for rel in relevant_docs
        if any(_is_match(item["doc"], item["section"], rel) for item in topk)
    )
    return covered / len(relevant_docs)


def mrr(retrieved: Sequence[dict], relevant_docs: Sequence[dict]) -> float:
    """MRR：第一个命中片段位置的倒数（关心"第一个是否就对"）"""
    matched = _match_sequence(retrieved, relevant_docs)
    for idx, is_hit in enumerate(matched, start=1):
        if is_hit:
            return 1.0 / idx
    return 0.0


def dcg_at_k(ranked: Sequence[dict], relevant_docs: Sequence[dict],
             k: int) -> float:
    """DCG@K：带排位折损的累计增益（命中=1，越靠后除以 log2(位置+1) 折损越多）"""
    matched = _match_sequence(ranked, relevant_docs)[:k]
    total = 0.0
    for idx, is_hit in enumerate(matched, start=1):
        if is_hit:
            total += 1.0 / log2(idx + 1)
    return total


def ndcg_at_k(retrieved: Sequence[dict], relevant_docs: Sequence[dict],
              k: int) -> float:
    """nDCG@K：实际排序 DCG 归一化到理想排序 IDCG，值域 [0,1]，奖励好的结果排前面"""
    if not relevant_docs:
        return 0.0
    # 理想序列：把命中的片段排最前、未命中的排后面（基于检索片段自身重排）
    matched_flag = _match_sequence(retrieved, relevant_docs)
    hit_items = [it for it, h in zip(retrieved, matched_flag) if h]
    rest_items = [it for it, h in zip(retrieved, matched_flag) if not h]
    ideal = hit_items + rest_items
    idcg = dcg_at_k(ideal, relevant_docs, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(retrieved, relevant_docs, k) / idcg