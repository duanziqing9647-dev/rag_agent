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
    # ② payload 带 source_file（remove 靠它过滤删除）、content_hash（update 靠它区分新旧版本）、
    #    sections（合并块的完整章节路径，供检索后逐章节溯源）
    assert points[0].payload["source_file"] == os.path.abspath(sample_doc)
    assert points[0].payload["content_hash"] == dm._hash_file(sample_doc)
    assert points[0].payload["sections"] == ["第一章 概述"]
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


def test_add_same_content_at_other_path_raises(doc_env, tmp_path):
    """同一篇文档换成另一个路径：按内容哈希识别，不重复入库"""
    manager, client, _ = doc_env
    a = tmp_path / "a.md"
    b = tmp_path / "b.md"
    a.write_text("同一份内容", encoding="utf-8")
    b.write_text("同一份内容", encoding="utf-8")
    manager.add(str(a))
    with pytest.raises(DocumentManagerError, match="相同内容"):
        manager.add(str(b))
    # 第二次没有写入向量库
    assert client.upsert.call_count == 1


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


# ============ update ============

def test_update_never_added_raises(doc_env, sample_doc):
    """未通过本工具添加的文档：不允许更新"""
    manager, _, _ = doc_env
    with pytest.raises(DocumentManagerError, match="未通过本工具添加"):
        manager.update(sample_doc)


def test_update_unchanged_content_raises(doc_env, sample_doc, seed_registry):
    """内容与已入库版本相同：拒绝更新"""
    manager, _, _ = doc_env
    seed_registry(sample_doc, content_hash=dm._hash_file(sample_doc))
    with pytest.raises(DocumentManagerError, match="无需更新"):
        manager.update(sample_doc)


def test_update_writes_new_version_then_removes_old(doc_env, sample_doc, seed_registry):
    """更新成功：先 upsert 新版本，再按 source_file + must_not 新哈希删除旧版本，最后更新注册表"""
    manager, client, _ = doc_env
    seed_registry(sample_doc, content_hash="old-hash")

    with open(sample_doc, "w", encoding="utf-8") as f:
        f.write("# 标题\n\n新版本内容")
    new_hash = dm._hash_file(sample_doc)

    result = manager.update(sample_doc)

    # ① 返回值
    assert result["status"] == "updated"
    assert result["previous_chunk_count"] == 3
    assert result["chunk_count"] > 0
    # ② 新版本先写入，payload 带新内容指纹
    points = client.upsert.call_args.kwargs["points"]
    assert len(points) == result["chunk_count"]
    assert all(p.payload["content_hash"] == new_hash for p in points)
    # ③ 删除条件不会误删刚写入的新点
    selector = client.delete.call_args.kwargs["points_selector"]
    assert selector.filter.must[0].key == "source_file"
    assert selector.filter.must_not[0].key == "content_hash"
    assert selector.filter.must_not[0].match.value == new_hash
    # ④ 注册表记录新指纹，保留 added_at 并写入 updated_at
    entry = dm._load_registry()[dm._hash_path(sample_doc)]
    assert entry["content_hash"] == new_hash
    assert entry["added_at"] == "2026-09-14T10:00:00"
    assert "updated_at" in entry


def test_update_upsert_failure_keeps_old_version(doc_env, sample_doc, seed_registry):
    """脏数据防护：新版本没写进去，旧版本不删、注册表不变（下次还能重试）"""
    manager, client, _ = doc_env
    seed_registry(sample_doc, content_hash="old-hash")

    with open(sample_doc, "w", encoding="utf-8") as f:
        f.write("新版本内容")
    client.upsert.side_effect = Exception("向量库故障")

    with pytest.raises(DocumentManagerError, match="写入失败"):
        manager.update(sample_doc)

    assert client.delete.call_count == 0
    assert dm._load_registry()[dm._hash_path(sample_doc)]["content_hash"] == "old-hash"


# ============ 注册表清空（离线重建联动） ============

def test_clear_registry_removes_all_entries(doc_env, sample_doc, seed_registry):
    """离线全量重建后清空注册表：返回条数，注册表变为空对象"""
    _, _, _ = doc_env
    seed_registry(sample_doc)
    assert dm.clear_registry() == 1
    assert dm._load_registry() == {}


def test_clear_registry_empty_is_noop(doc_env):
    """空注册表：清空返回 0，不报错"""
    _, _, _ = doc_env
    assert dm.clear_registry() == 0


# ============ sync_directory（离线文档增量同步） ============

def _make_docs_dir(tmp_path, files):
    """创建离线文档目录并写入指定 md 文件"""
    docs = tmp_path / "docs"
    docs.mkdir()
    for name, content in files.items():
        (docs / name).write_text(content, encoding="utf-8")
    return docs


def test_sync_adds_new_files_as_separate_upserts(doc_env, tmp_path):
    """新增文件：逐文件独立写入，登记为离线来源，并注入文档来源标题根"""
    manager, client, _ = doc_env
    docs = _make_docs_dir(tmp_path, {"a.md": "# 标题\n\n正文", "b.md": "# 另一篇\n\n内容"})

    stats = manager.sync_directory(str(docs))

    assert stats["added"] == 2 and stats["updated"] == 0
    # 每个文件独立 upsert，不再合并成一个文本
    assert client.upsert.call_count == 2
    points = client.upsert.call_args.kwargs["points"]
    assert all(p.payload["origin"] == "offline" for p in points)
    # 离线文档 header 根由文件名注入，供溯源使用（排序后最后一次 upsert 是 b.md）
    assert points[0].payload["heading_path"].startswith("文档来源: b.md")
    # sections 与 heading_path 一起入库，检索后可按块内所有章节逐条溯源
    assert points[0].payload["sections"] == ["文档来源: b.md > 第一章 概述"]
    for name in ("a.md", "b.md"):
        entry = dm._load_registry()[dm._hash_path(str(docs / name))]
        assert entry["origin"] == "offline"
        assert entry["chunk_size"] > 0 and entry["chunk_overlap"] >= 0


def test_sync_skips_unchanged_files(doc_env, tmp_path):
    """文件内容与分块配置都没变：第二次同步跳过，不重复写入"""
    manager, client, _ = doc_env
    docs = _make_docs_dir(tmp_path, {"a.md": "# 标题\n\n正文"})

    manager.sync_directory(str(docs))
    stats = manager.sync_directory(str(docs))

    assert stats["added"] == 0 and stats["updated"] == 0 and stats["skipped"] == 1
    assert client.upsert.call_count == 1


def test_sync_updates_only_changed_file(doc_env, tmp_path):
    """只有内容变化的文件被重算，未变化文件跳过"""
    manager, client, _ = doc_env
    docs = _make_docs_dir(tmp_path, {"a.md": "# 标题\n\n旧内容", "b.md": "# 另一篇\n\n内容"})

    manager.sync_directory(str(docs))
    (docs / "a.md").write_text("# 标题\n\n新内容", encoding="utf-8")
    stats = manager.sync_directory(str(docs))

    assert stats["updated"] == 1 and stats["skipped"] == 1
    assert client.upsert.call_count == 3  # 首次 2 次 + 更新 1 次
    # 更新时按 source_file + must_not 新哈希删除旧版本
    last_delete = client.delete.call_args_list[-1]
    selector = last_delete.kwargs["points_selector"]
    assert selector.filter.must[0].key == "source_file"
    assert selector.filter.must_not[0].match.value == dm._hash_file(str(docs / "a.md"))


def test_sync_removes_vectors_for_deleted_source_files(doc_env, tmp_path):
    """源文件从目录删除：对应离线条目和向量同步清理"""
    manager, client, _ = doc_env
    docs = _make_docs_dir(tmp_path, {"a.md": "内容A", "b.md": "内容B"})

    manager.sync_directory(str(docs))
    (docs / "a.md").unlink()
    stats = manager.sync_directory(str(docs))

    assert stats["removed"] == 1
    assert dm._hash_path(str(docs / "a.md")) not in dm._load_registry()
    last_delete = client.delete.call_args_list[-1]
    selector = last_delete.kwargs["points_selector"]
    assert selector.filter.must[0].key == "source_file"


def test_sync_removes_legacy_points_without_source_file(doc_env, tmp_path):
    """首次同步清理旧版合并构建遗留的无 source_file 点"""
    manager, client, _ = doc_env
    docs = _make_docs_dir(tmp_path, {"a.md": "# 标题\n\n正文"})

    manager.sync_directory(str(docs))

    # 集合存在时，第一次 delete 是迁移清理
    first_delete = client.delete.call_args_list[0]
    condition = first_delete.kwargs["points_selector"].filter.must[0]
    assert condition.is_empty.key == "source_file"


def test_sync_does_not_touch_dynamic_documents(doc_env, sample_doc, tmp_path, seed_registry):
    """动态文档不在离线目录里，也不会被当成"源文件已删除"清掉"""
    manager, _, _ = doc_env
    seed_registry(sample_doc, origin="dynamic")
    docs = _make_docs_dir(tmp_path, {"a.md": "# 标题\n\n正文"})

    manager.sync_directory(str(docs))

    entry = dm._load_registry()[dm._hash_path(sample_doc)]
    assert entry["origin"] == "dynamic"


def test_sync_skips_file_already_added_dynamically(doc_env, tmp_path):
    """同一文件已被菜单动态添加：离线同步跳过，不改来源标记"""
    manager, client, _ = doc_env
    docs = _make_docs_dir(tmp_path, {"a.md": "# 标题\n\n正文"})

    manager.add(str(docs / "a.md"))
    stats = manager.sync_directory(str(docs))

    assert stats["skipped"] == 1 and stats["added"] == 0
    assert client.upsert.call_count == 1  # 只有 add 的一次写入
    assert dm._load_registry()[dm._hash_path(str(docs / "a.md"))]["origin"] == "dynamic"
