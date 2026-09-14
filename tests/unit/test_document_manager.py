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

def test_hash_path_同一文件不同写法指纹一致(tmp_path, monkeypatch):
    """相对路径 / 绝对路径归一化后应得到同一指纹（去重的基础）"""
    p = tmp_path / "a.md"
    monkeypatch.chdir(tmp_path)
    assert dm._hash_path("a.md") == dm._hash_path(str(p))


def test_hash_file_内容不同指纹不同(tmp_path):
    f1 = tmp_path / "a.md"
    f2 = tmp_path / "b.md"
    f1.write_text("内容A", encoding="utf-8")
    f2.write_text("内容B", encoding="utf-8")
    assert dm._hash_file(str(f1)) != dm._hash_file(str(f2))


# ============ 注册表读写 ============

def test_load_registry_不存在返回空(tmp_path, monkeypatch):
    monkeypatch.setattr(dm, "_get_registry_path", lambda: tmp_path / "none.json")
    assert dm._load_registry() == {}


def test_load_registry_文件损坏抛错(tmp_path, monkeypatch):
    bad = tmp_path / "reg.json"
    bad.write_text("{这不是合法JSON", encoding="utf-8")
    monkeypatch.setattr(dm, "_get_registry_path", lambda: bad)
    with pytest.raises(DocumentManagerError, match="损坏"):
        dm._load_registry()


def test_load_registry_格式非对象抛错(tmp_path, monkeypatch):
    bad = tmp_path / "reg.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    monkeypatch.setattr(dm, "_get_registry_path", lambda: bad)
    with pytest.raises(DocumentManagerError, match="对象"):
        dm._load_registry()


def test_save_load_往返一致且自动建目录(tmp_path, monkeypatch):
    registry_path = tmp_path / "sub" / "reg.json"  # sub/ 目录不存在，save 应自动创建
    monkeypatch.setattr(dm, "_get_registry_path", lambda: registry_path)
    dm._save_registry({"k": "v"})
    assert json.loads(registry_path.read_text(encoding="utf-8")) == {"k": "v"}
    assert dm._load_registry() == {"k": "v"}


# ============ add ============

def test_add_文件不存在报错并带路径提示(doc_env, tmp_path):
    manager, _, _ = doc_env
    with pytest.raises(DocumentManagerError, match="文件不存在"):
        manager.add(str(tmp_path / "nope.md"))


def test_add_空文档报错(doc_env, sample_doc, monkeypatch):
    manager, _, _ = doc_env
    monkeypatch.setattr(dm, "load_document", lambda p: "")
    with pytest.raises(DocumentManagerError, match="内容为空"):
        manager.add(sample_doc)


def test_add_成功(doc_env, sample_doc):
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


def test_add_重复添加提示(doc_env, sample_doc):
    manager, _, _ = doc_env
    manager.add(sample_doc)
    with pytest.raises(DocumentManagerError, match="已添加过"):
        manager.add(sample_doc)


def test_add_内容已更新提示(doc_env, sample_doc, seed_registry):
    manager, _, _ = doc_env
    seed_registry(sample_doc, content_hash="旧内容指纹")
    with pytest.raises(DocumentManagerError, match="已更新"):
        manager.add(sample_doc)


def test_add_向量库写入失败不留注册表(doc_env, sample_doc):
    manager, client, _ = doc_env
    client.upsert.side_effect = Exception("向量库故障")
    with pytest.raises(DocumentManagerError, match="写入失败"):
        manager.add(sample_doc)
    # 脏数据防护：库没写进去，注册表就不能有记录
    assert dm._load_registry() == {}


# ============ list ============

def test_list_空注册表返回空列表(doc_env):
    manager, _, _ = doc_env
    assert manager.list() == []


def test_list_只暴露展示字段(doc_env, sample_doc, seed_registry):
    manager, _, _ = doc_env
    seed_registry(sample_doc)
    docs = manager.list()
    assert len(docs) == 1
    assert docs[0]["path"] == os.path.abspath(sample_doc)
    assert docs[0]["chunk_count"] == 3
    # content_hash 是内部实现细节，不外泄
    assert "content_hash" not in docs[0]


# ============ remove ============

def test_remove_未添加过的文档报错(doc_env, tmp_path):
    manager, _, _ = doc_env
    with pytest.raises(DocumentManagerError, match="未通过本工具添加"):
        manager.remove(str(tmp_path / "never_added.md"))


def test_remove_成功删除向量和注册表(doc_env, sample_doc, seed_registry):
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


def test_remove_向量删除失败保留注册表(doc_env, sample_doc, seed_registry):
    manager, client, _ = doc_env
    seed_registry(sample_doc)
    client.delete.side_effect = Exception("向量库故障")
    with pytest.raises(DocumentManagerError, match="删除失败"):
        manager.remove(sample_doc)
    # 脏数据防护：库没删成，注册表记录必须还在（下次还能重试）
    assert dm._hash_path(sample_doc) in dm._load_registry()
