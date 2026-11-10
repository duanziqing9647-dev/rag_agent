"""
测试 tools/rag_tool.py
使用 Mock 避免依赖真实数据库
"""
import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from tools.rag_tool import RAGTool
from utils.exceptions import InvalidQueryError, ValidationException


@pytest.mark.unit
class TestRAGToolInit:
    """测试 RAGTool 初始化"""
    
    def test_init_with_nonexistent_path(self):
        """不存在的存储路径应该抛出 FileNotFoundError"""
        with pytest.raises(FileNotFoundError) as exc_info:
            RAGTool(storage_path="/nonexistent/path/12345")
        
        assert "知识库存储路径不存在" in str(exc_info.value)
    # @patch 装饰器：替换真实函数为假函数（从下往上对应参数从左往右）
    # 替换 get_qdrant_client 避免连接真实数据库 → 对应参数 mock_get_client
    @patch('tools.rag_tool.get_qdrant_client')
    # 替换 os.path.exists 避免真实文件系统检查 → 对应参数 mock_exists
    @patch('os.path.exists')
    def test_init_success(self, mock_exists, mock_get_client, mock_qdrant_client):
        """正常初始化应该成功"""
        # 模拟路径存在
        mock_exists.return_value = True
        
        # 使用 conftest 中的 fixture
        mock_get_client.return_value = mock_qdrant_client
        
        # 创建实例（门面逻辑单测：显式关闭混合/重排，与检索模式解耦、不触网）
        rag = RAGTool(storage_path="./test_storage", collection_name="test_collection",
                      hybrid_enabled=False, rerank_enabled=False)
        
        # 验证属性
        assert rag.storage_path == "./test_storage"
        assert rag.collection_name == "test_collection"
        assert rag.client == mock_qdrant_client
        
        # 验证调用
        mock_get_client.assert_called_once_with("./test_storage")
        #确保 RAGTool.__init__ 内部只调用了一次 get_qdrant_client()
        # 并且传入的参数是 "./test_storage"


@pytest.mark.unit
class TestRAGToolQuery:
    """测试 RAGTool.query() 方法"""
    
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('tools.rag_tool.get_embedding')
    @patch('os.path.exists')
    def test_query_normal(self, mock_exists, mock_embedding, mock_get_client, mock_qdrant_client):
        """正常查询应该返回结果"""
        # 准备 mock
        mock_exists.return_value = True
        mock_embedding.return_value = [0.1] * 1536  # 假向量
        
        # 使用 conftest 中的 fixture（已配置好 mock_points）
        mock_get_client.return_value = mock_qdrant_client
        
        # 执行查询
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        results = rag.query("什么是Python?", top_k=2)
        
        # 验证结果
        assert len(results) == 2
        assert results[0]["content"] == "Python是一种编程语言"
        assert results[0]["heading_path"] == "第1章 > Python简介"
        assert results[1]["content"] == "Python语法简洁"
        
        # 验证 embedding 被调用
        mock_embedding.assert_called_once_with("什么是Python?")
        
        # 验证 query_points 被调用
        mock_qdrant_client.query_points.assert_called_once()
    
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_query_empty_input(self, mock_exists, mock_get_client, mock_qdrant_client):
        """空输入应该抛出 InvalidQueryError"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        
        with pytest.raises(InvalidQueryError):
            rag.query("")
    
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_query_invalid_top_k(self, mock_exists, mock_get_client, mock_qdrant_client):
        """无效的 top_k 应该抛出 ValidationException"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        
        # top_k < 1
        with pytest.raises(ValidationException) as exc_info:
            rag.query("测试", top_k=0)
        assert "top_k必须是1-100的整数" in str(exc_info.value)
        
        # top_k > 100
        with pytest.raises(ValidationException) as exc_info:
            rag.query("测试", top_k=101)
        assert "top_k必须是1-100的整数" in str(exc_info.value)
        
        # top_k 不是整数
        with pytest.raises(ValidationException):
            rag.query("测试", top_k=3.5)
    
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('tools.rag_tool.get_embedding')
    @patch('os.path.exists')
    def test_query_collection_not_found(self, mock_exists, mock_embedding, mock_get_client, mock_qdrant_client):
        """集合不存在应该抛出 RetrievalError"""
        from utils.exceptions import RetrievalError
        mock_exists.return_value = True
        mock_embedding.return_value = [0.1] * 1536
        
        # 覆盖 fixture 的默认行为，模拟集合不存在
        mock_qdrant_client.query_points.side_effect = ValueError("Collection not found")
        mock_get_client.return_value = mock_qdrant_client
        
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        
        with pytest.raises(RetrievalError) as exc_info:
            rag.query("测试查询")
        
        assert "知识库集合" in str(exc_info.value)
        assert "不存在" in str(exc_info.value)
    
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('tools.rag_tool.get_embedding')
    @patch('os.path.exists')
    def test_query_dimension_mismatch(self, mock_exists, mock_embedding, mock_get_client, mock_qdrant_client):
        """向量维度不匹配应该抛出 RetrievalError"""
        from utils.exceptions import RetrievalError
        mock_exists.return_value = True
        mock_embedding.return_value = [0.1] * 1536
        
        # 覆盖 fixture 的默认行为，模拟维度不匹配
        mock_qdrant_client.query_points.side_effect = ValueError("Vector dimension mismatch")
        mock_get_client.return_value = mock_qdrant_client
        
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        
        with pytest.raises(RetrievalError) as exc_info:
            rag.query("测试查询")
        
        assert "维度" in str(exc_info.value)


@pytest.mark.unit
class TestRAGToolFormatResults:
    """测试 RAGTool.format_results() 方法"""
    
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_format_empty_results(self, mock_exists, mock_get_client, mock_qdrant_client):
        """空结果应该返回友好提示"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        formatted = rag.format_results([])
        
        assert "没有找到" in formatted
    
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_format_normal_results(self, mock_exists, mock_get_client, mock_qdrant_client):
        """正常结果应该格式化"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        results = [
            {
                "content": "Python是编程语言",
                "heading_path": "第1章 > Python简介",
                "start": 0,
                "end": 10
            },
            {
                "content": "Python语法简洁",
                "heading_path": "第2章 > Python特点",
                "start": 10,
                "end": 20
            }
        ]
        
        formatted = rag.format_results(results)
        
        # 验证格式化内容：文档/章节 + 正文；编号只在内部登记，不发给 LLM
        assert "文档: 未知文档 | 章节: 第1章 > Python简介" in formatted
        assert "Python是编程语言" in formatted
        assert "文档: 未知文档 | 章节: 第2章 > Python特点" in formatted
        assert "Python语法简洁" in formatted
    
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_format_results_without_heading(self, mock_exists, mock_get_client, mock_qdrant_client):
        """缺少 heading_path 的结果应该使用默认值"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        results = [
            {
                "content": "测试内容",
                "start": 0,
                "end": 10
            }
        ]
        
        formatted = rag.format_results(results)
        
        assert "未知章节" in formatted
        assert "测试内容" in formatted

    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_citations_register_and_reuse_numbers(self, mock_exists, mock_get_client, mock_qdrant_client):
        """离线/动态文档都能解析来源；重复检索复用编号，重置后从 [1] 重新开始"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)

        results = [
            {"content": "离线内容", "heading_path": "文档来源: 离线.md > 第1章"},
            {"content": "动态内容", "heading_path": "第2节", "source_file": "/tmp/dynamic/动态.md"},
        ]

        formatted = rag.format_results(results)
        assert "文档: 离线.md | 章节: 第1章" in formatted
        assert "文档: 动态.md | 章节: 第2节" in formatted
        assert rag.get_citations() == [
            {"index": 1, "doc": "离线.md", "section": "第1章",
             "sections": ["第1章"], "content": "离线内容"},
            {"index": 2, "doc": "动态.md", "section": "第2节",
             "sections": ["第2节"], "content": "动态内容"},
        ]

        # 同一来源再次检索：复用编号，不新增条目
        rag.format_results(results)
        assert len(rag.get_citations()) == 2
        assert rag.get_citations()[0]["index"] == 1

        # 新一轮问答重置后从 [1] 重新编号
        rag.reset_citations()
        assert rag.get_citations() == []
        assert "文档: 离线.md | 章节: 第1章" in rag.format_results(results)

    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_format_results_registers_all_sections(self, mock_exists, mock_get_client, mock_qdrant_client):
        """一个 chunk 覆盖多个章节时只登记一条来源，但保留全部章节供逐句挑选"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)

        results = [{
            "content": "合并块内容",
            "heading_path": "文档来源: 合并.md > 第2章",
            "sections": ["文档来源: 合并.md > 第1章", "文档来源: 合并.md > 第2章"],
        }]

        formatted = rag.format_results(results)

        assert "文档: 合并.md | 章节: 第1章" in formatted
        assert "文档: 合并.md | 章节: 第2章" in formatted
        assert "以上来源同属下面这一段内容" in formatted
        assert rag.get_citations() == [
            {"index": 1, "doc": "合并.md", "section": "第1章",
             "sections": ["第1章", "第2章"], "content": "合并块内容"},
        ]


@pytest.mark.unit
class TestPosthocCitation:
    """测试后置溯源：按句子 embedding 匹配来源"""

    @patch('tools.rag_tool.get_embedding')
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_annotate_answer_assigns_sentences(self, mock_exists, mock_get_client,
                                               mock_embed, mock_qdrant_client):
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client

        def fake_embed(text, model=None):
            if "RAG" in text or "检索增强" in text:
                return [1.0, 0.0]
            if "向量库" in text or "相似度" in text:
                return [0.0, 1.0]
            return [0.707, 0.707]

        mock_embed.side_effect = fake_embed
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        results = [
            {"content": "RAG 是检索增强生成。", "heading_path": "文档来源: a.md > RAG"},
            {"content": "向量库用于相似度检索。", "heading_path": "文档来源: b.md > 向量库"},
        ]
        rag.format_results(results)

        annotated, mapping = rag.annotate_answer(
            "RAG 是检索增强生成 [1]。向量库用于相似度检索。今天的天气看起来非常不错。")

        assert "检索增强生成。[1]" in annotated
        assert "相似度检索。[2]" in annotated
        assert "今天的天气看起来非常不错。[1]" not in annotated
        assert mapping["total"] == 3
        assert mapping["matched"] == 2
        assert mapping["sentences"][0]["citation"] == 1
        assert mapping["sentences"][1]["citation"] == 2
        assert mapping["sentences"][2]["citation"] is None

    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_annotate_without_sources_keeps_answer(self, mock_exists, mock_get_client,
                                                   mock_qdrant_client):
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)

        annotated, mapping = rag.annotate_answer("原答案 [1]。")

        assert annotated == "原答案。"
        assert mapping == {"sentences": [], "total": 0, "matched": 0}

    @patch('tools.rag_tool.get_embedding')
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_annotate_skips_failure_answer(self, mock_exists, mock_get_client,
                                          mock_embed, mock_qdrant_client):
        """达到迭代上限的失败提示不能强行配来源"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        rag.format_results([{"content": "RAG 是检索增强生成。",
                             "heading_path": "文档来源: a.md > RAG"}])

        annotated, mapping = rag.annotate_answer("抱歉，我无法在限定步骤内完成任务。")

        assert annotated == "抱歉，我无法在限定步骤内完成任务。"
        assert mapping == {"sentences": [], "total": 0, "matched": 0}
        mock_embed.assert_not_called()

    @patch('tools.rag_tool.get_embedding')
    @patch('tools.rag_tool.get_qdrant_client')
    @patch('os.path.exists')
    def test_annotate_skips_code_fence_and_lead_in(self, mock_exists, mock_get_client,
                                                   mock_embed, mock_qdrant_client):
        """代码块和"……："引导句不计入句子总数，也不参与匹配"""
        mock_exists.return_value = True
        mock_get_client.return_value = mock_qdrant_client
        mock_embed.return_value = [1.0, 0.0]
        rag = RAGTool(hybrid_enabled=False, rerank_enabled=False)
        rag.format_results([{"content": "向量库用于相似度检索。",
                             "heading_path": "文档来源: a.md > 向量库"}])

        answer = ("优化方法包括：\n```python\nprint('hello')\n```\n"
                  "向量库用于相似度检索。")
        annotated, mapping = rag.annotate_answer(answer)

        assert "```python" in annotated
        assert mapping["total"] == 1
        assert mapping["matched"] == 1
        assert len(mapping["sentences"]) == 1
