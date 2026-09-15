"""
DocumentManager 单元测试

覆盖：哈希工具、注册表读写、add（增量/去重/脏数据防护）、list、remove
原则：只 mock 外部依赖（embedding/Qdrant/注册表路径），分块与业务逻辑真实执行
共享 fixture（doc_env / sample_doc / seed_registry）在 tests/conftest.py
"""
import os
import json
import pytest

from core import document_manager as dm
from utils.exceptions import DocumentManagerError


# ============ 哈希工具 ============

def test_hash_path_same_file_different_forms(tmp_path, monkeypatch):
    """相对路径 / 绝对路径归一化后应得到同一指纹（去重的基础）"""
    p = tmp_path / "a.md"
    monkeypatch.chdir(tmp_path)
    assert dm._hash_path("a.md") == dm._hash_path(str(p))


def test_hash_file_different_content_hashes(tmp_path):
    """内容不同，指纹必须不同（"内容变了"的判据）"""
    f1 = tmp_path / "a.md"
    f2 = tmp_path / "b.md"
    f1.write_text("内容A", encoding="utf-8")
    f2.write_text("内容B", encoding="utf-8")
    assert dm._hash_file(str(f1)) != dm._hash_file(str(f2))


# ============ 注册表读写 ============

def test_load_registry_missing_returns_empty(tmp_path, monkeypatch):
    """注册表不存在（首次使用）：返回空字典"""
    monkeypatch.setattr(dm, "_get_registry_path", lambda: tmp_path / "none.json")
    assert dm._load_registry() == {}


def test_load_registry_corrupted_raises(tmp_path, monkeypatch):
    """注册表文件损坏：抛明确错误，不静默清空"""
    bad = tmp_path / "reg.json"
    bad.write_text("{这不是合法JSON", encoding="utf-8")
    monkeypatch.setattr(dm, "_get_registry_path", lambda: bad)
    with pytest.raises(DocumentManagerError, match="损坏"):
        dm._load_registry()


def test_load_registry_wrong_type_raises(tmp_path, monkeypatch):
    """注册表格式非对象（如数组）：抛错"""
    bad = tmp_path / "reg.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    monkeypatch.setattr(dm, "_get_registry_path", lambda: bad)
    with pytest.raises(DocumentManagerError, match="对象"):
        dm._load_registry()


def test_save_load_roundtrip_and_autocreate_dir(tmp_path, monkeypatch):
    """保存后读取一致；目录不存在时自动创建"""
    registry_path = tmp_path / "sub" / "reg.json"  # sub/ 目录不存在，save 应自动创建
    monkeypatch.setattr(dm, "_get_registry_path", lambda: registry_path)
    dm._save_registry({"k": "v"})
    assert json.loads(registry_path.read_text(encoding="utf-8")) == {"k": "v"}
    assert dm._load_registry() == {"k": "v"}


# ============ add ============

def test_add_missing_file_raises_with_hint(doc_env, tmp_path):
    """文件不存在：报错并附路径输入提示"""
    manager, _, _ = doc_env
    with pytest.raises(DocumentManagerError, match="文件不存在"):
        manager.add(str(tmp_path / "nope.md"))


def test_add_empty_doc_raises(doc_env, sample_doc, monkeypatch):
    """空文档：拒绝添加"""
    manager, _, _ = doc_env
    monkeypatch.setattr(dm, "load_document", lambda p: "")
    with pytest.raises(DocumentManagerError, match="内容为空"):
        manager.add(sample_doc)


def test_add_success(doc_env, sample_doc):
    """成功添加：upsert 写入、payload 带 source_file、注册表落盘、锁文件存在"""
    manager, client, registry_path = doc_env

    result = manager.add(sample_doc)

    # ① 返回值与向量库写入
    assert result["status"] == "added" and result["chunk_count"] > 0
    upsert_kwargs = client.upsert.call_args.kwargs
    assert upsert_kwargs["collection_name"] == "test_col"
    points = upsert_kwargs["points"]
    assert len(points) == result["chunk_count"]
    # ② payload 带 source_file（remove 靠它过滤删除）
    assert points[0].payload["source_file"] == os.path.abspath(sample_doc)
    # ③ 注册表已落盘
    assert dm._hash_path(sample_doc) in dm._load_registry()
    # ④ 锁文件存在（加锁机制真实生效）
    assert registry_path.with_name(".doc_lock").exists()


def test_add_duplicate_raises(doc_env, sample_doc):
    """重复添加：报"已添加过"提示"""
    manager, _, _ = doc_env
    manager.add(sample_doc)
    with pytest.raises(DocumentManagerError, match="已添加过"):
        manager.add(sample_doc)


def test_add_updated_content_raises(doc_env, sample_doc, seed_registry):
    """内容已更新：提示先 remove 再 add"""
    manager, _, _ = doc_env
    seed_registry(sample_doc, content_hash="旧内容指纹")
    with pytest.raises(DocumentManagerError, match="已更新"):
        manager.add(sample_doc)


def test_add_upsert_failure_leaves_no_registry(doc_env, sample_doc):
    """脏数据防护：库没写进去，注册表就不能有记录"""
    manager, client, _ = doc_env
    client.upsert.side_effect = Exception("向量库故障")
    with pytest.raises(DocumentManagerError, match="写入失败"):
        manager.add(sample_doc)
    # 脏数据防护：库没写进去，注册表就不能有记录
    assert dm._load_registry() == {}


# ============ list ============

def test_list_empty_registry_returns_empty_list(doc_env):
    """空注册表：list 返回空列表"""
    manager, _, _ = doc_env
    assert manager.list() == []


def test_list_exposes_display_fields_only(doc_env, sample_doc, seed_registry):
    """只暴露展示字段：content_hash 等内部细节不外泄"""
    manager, _, _ = doc_env
    seed_registry(sample_doc)
    docs = manager.list()
    assert len(docs) == 1
    assert docs[0]["path"] == os.path.abspath(sample_doc)
    assert docs[0]["chunk_count"] == 3
    # content_hash 是内部实现细节，不外泄
    assert "content_hash" not in docs[0]


# ============ remove ============

def test_remove_never_added_raises(doc_env, tmp_path):
    """未添加过的文档：拒绝移除"""
    manager, _, _ = doc_env
    with pytest.raises(DocumentManagerError, match="未通过本工具添加"):
        manager.remove(str(tmp_path / "never_added.md"))


def test_remove_success_deletes_points_and_registry(doc_env, sample_doc, seed_registry):
    """成功移除：按 source_file 过滤删向量，注册表条目同步删除"""
    manager, client, _ = doc_env
    seed_registry(sample_doc)

    result = manager.remove(sample_doc)

    # ① 向量删除按 source_file 过滤（filter 结构验证）
    assert result["status"] == "removed" and result["chunk_count"] == 3
    selector = client.delete.call_args.kwargs["points_selector"]
    cond = selector.filter.must[0]
    assert cond.key == "source_file"
    assert cond.match.value == os.path.abspath(sample_doc)
    # ② 注册表条目已删除
    assert dm._load_registry() == {}


def test_remove_failure_keeps_registry(doc_env, sample_doc, seed_registry):
    """脏数据防护：库没删成，注册表记录必须还在（下次还能重试）"""
    manager, client, _ = doc_env
    seed_registry(sample_doc)
    client.delete.side_effect = Exception("向量库故障")
    with pytest.raises(DocumentManagerError, match="删除失败"):
        manager.remove(sample_doc)
    # 脏数据防护：库没删成，注册表记录必须还在（下次还能重试）
    assert dm._hash_path(sample_doc) in dm._load_registry()
