"""
测试 core/evaluator/metrics.py - 检索质量四指标

纯函数测试：不连 Qdrant、不调 embedding / LLM。
重点：Recall@K 以"标注条"为单位去重（多片段命中同一标注不得重复累加、值域 [0,1]），
以及文档+章节两级命中、跨文档合并块的解析。
"""
import pytest
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from core.evaluator import metrics


def _item(doc, section):
    """构造一个归一化检索片段"""
    return {"doc": doc, "section": section}


# 常用标注
REL_A = {"doc": "A.md", "key_sections": ["章节1"]}
REL_B = {"doc": "B.md", "key_sections": ["章节2"]}


@pytest.mark.unit
class TestPrecisionAtK:
    def test_all_hit(self):
        retrieved = [_item("A.md", "章节1"), _item("A.md", "章节1")]
        assert metrics.precision_at_k(retrieved, [REL_A], 2) == 1.0

    def test_partial_hit(self):
        retrieved = [_item("A.md", "章节1"), _item("C.md", "无关")]
        assert metrics.precision_at_k(retrieved, [REL_A], 2) == 0.5

    def test_none_hit(self):
        retrieved = [_item("C.md", "x"), _item("D.md", "y")]
        assert metrics.precision_at_k(retrieved, [REL_A], 2) == 0.0

    def test_k_truncation(self):
        # 只看前 k 个：第 2 个命中但 k=1 时不计
        retrieved = [_item("C.md", "x"), _item("A.md", "章节1")]
        assert metrics.precision_at_k(retrieved, [REL_A], 1) == 0.0

    def test_non_positive_k(self):
        assert metrics.precision_at_k([_item("A.md", "章节1")], [REL_A], 0) == 0.0


@pytest.mark.unit
class TestRecallAtK:
    def test_single_relevant_hit(self):
        assert metrics.recall_at_k([_item("A.md", "章节1")], [REL_A], 3) == 1.0

    def test_single_relevant_miss(self):
        assert metrics.recall_at_k([_item("C.md", "x")], [REL_A], 3) == 0.0

    def test_duplicate_hits_to_same_relevant_count_once(self):
        """核心去重：3 个片段命中同一条标注，recall 必须是 1.0 而不是 3.0"""
        retrieved = [_item("A.md", "章节1") for _ in range(3)]
        assert metrics.recall_at_k(retrieved, [REL_A], 3) == 1.0

    def test_duplicate_hits_do_not_cover_second_relevant(self):
        """两个片段都只命中标注 A，标注 B 未覆盖 → 1/2=0.5（旧实现会错算成 1.0）"""
        retrieved = [_item("A.md", "章节1"), _item("A.md", "章节1-补充")]
        assert metrics.recall_at_k(retrieved, [REL_A, REL_B], 3) == 0.5

    def test_two_relevants_both_covered(self):
        retrieved = [_item("A.md", "章节1"), _item("B.md", "章节2")]
        assert metrics.recall_at_k(retrieved, [REL_A, REL_B], 3) == 1.0

    def test_partial_coverage(self):
        retrieved = [_item("A.md", "章节1"), _item("C.md", "无关")]
        assert metrics.recall_at_k(retrieved, [REL_A, REL_B], 3) == 0.5

    def test_value_never_exceeds_one(self):
        """任何情况下 recall 不得超过 1"""
        rels = [REL_A]
        retrieved = [_item("A.md", "章节1") for _ in range(5)]
        assert metrics.recall_at_k(retrieved, rels, 3) <= 1.0

    def test_empty_relevant(self):
        assert metrics.recall_at_k([_item("A.md", "x")], [], 3) == 0.0

    def test_non_positive_k(self):
        assert metrics.recall_at_k([_item("A.md", "章节1")], [REL_A], 0) == 0.0

    def test_doc_right_but_section_wrong_is_miss(self):
        """两级命中：文档对、章节错，不算覆盖"""
        assert metrics.recall_at_k([_item("A.md", "完全不同的章节")], [REL_A], 3) == 0.0

    def test_file_level_relevant_empty_sections(self):
        """标注 key_sections 为空时，文档对即算命中（兼容文件级标注）"""
        rel = {"doc": "A.md", "key_sections": []}
        assert metrics.recall_at_k([_item("A.md", "任意章节")], [rel], 3) == 1.0

    def test_cross_doc_chunk_pairing(self):
        """跨文档合并块：doc/section 同列表按下标配对，命中其中的 B 章节2"""
        item = {"doc": ["A.md", "B.md"], "section": ["章节1", "章节2"]}
        assert metrics.recall_at_k([item], [REL_B], 3) == 1.0


@pytest.mark.unit
class TestMRR:
    def test_first_rank(self):
        assert metrics.mrr([_item("A.md", "章节1")], [REL_A]) == 1.0

    def test_second_rank(self):
        retrieved = [_item("C.md", "x"), _item("A.md", "章节1")]
        assert metrics.mrr(retrieved, [REL_A]) == 0.5

    def test_no_hit(self):
        assert metrics.mrr([_item("C.md", "x")], [REL_A]) == 0.0


@pytest.mark.unit
class TestNDCG:
    def test_perfect_order(self):
        retrieved = [_item("A.md", "章节1"), _item("A.md", "章节1"), _item("C.md", "x")]
        assert metrics.ndcg_at_k(retrieved, [REL_A], 3) == 1.0

    def test_no_hit(self):
        assert metrics.ndcg_at_k([_item("C.md", "x")], [REL_A], 3) == 0.0

    def test_hit_later_less_than_one(self):
        # 唯一命中排在第 2 位，理想排序应把它放第 1 位 → nDCG < 1
        retrieved = [_item("C.md", "x"), _item("A.md", "章节1")]
        score = metrics.ndcg_at_k(retrieved, [REL_A], 2)
        assert 0.0 < score < 1.0
