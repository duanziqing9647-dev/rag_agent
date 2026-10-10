"""
文档管理模块（增量更新知识库）
负责文档的增量添加、去重、元数据管理，与离线全量构建（build_knowledge_base.py）互补
"""
import os
import json
import uuid
import fcntl
import hashlib
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from typing import Dict, List

from qdrant_client.models import Filter, FieldCondition, FilterSelector, MatchValue, PointStruct

from utils.logger import get_logger
from utils.exceptions import DocumentManagerError
from core.rag_engine import (load_document, split_by_headings, chunk_by_tokens,
                             prepare_for_embedding, get_embedding, get_qdrant_client)
from core.config_manager import get_config

# 获取日志记录器
logger = get_logger(__name__)


# ============ 哈希工具函数 ============

def _hash_path(file_path: str) -> str:
    """
    计算文件路径指纹（用于判断"这个位置的文档加过吗"）

    流程：路径 → 规范化（补全绝对路径 + 清理 ./ 和 ..）→ UTF-8 编码 → SHA256 → 前16位 hex

    :param file_path: 文件路径
    :return: 16 位十六进制路径指纹
    """
    # abspath: 相对路径补全为绝对路径；normpath: 清理 ./ 和 ..，保证同一文件永远归一成同一字符串再哈希
    normalized = os.path.normpath(os.path.abspath(file_path))
    # encode("utf-8"): str转bytes（hashlib只收bytes）；hexdigest(): 32字节二进制转64个可打印hex字符；[:16]: 截前16位，够用且省空间
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _hash_file(file_path: str) -> str:
    """
    计算文件内容指纹（用于判断"内容变了吗"）

    流程：二进制分块读文件 → SHA256 → 前16位 hex
    必须以 "rb" 模式读取原始字节，保证同一文件在任何平台哈希一致

    :param file_path: 文件路径
    :return: 16 位十六进制内容指纹
    """
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()[:16]


# ============ 注册表读写 ============

def _get_registry_path() -> Path:
    """获取注册表文件路径（固定存放在项目 data/ 目录下）"""
    # 从当前文件位置向上查找项目根目录（与 config_manager 的定位方式一致）
    project_root = Path(__file__).parent.parent
    return project_root / "data" / "doc_registry.json"


def _load_registry() -> Dict:
    """
    加载文档注册表

    注册表结构: { "<path_hash>": {"path": ..., "content_hash": ..., "chunk_count": ..., "added_at": ...} }

    边界处理:
    - 文件不存在（首次使用）→ 返回空字典
    - 文件损坏（JSON 解析失败 / 内容不是字典）→ 抛出明确错误，不静默清空

    :return: 注册表字典
    """
    registry_path = _get_registry_path()

    if not registry_path.exists():
        logger.debug(f"注册表不存在，返回空注册表: {registry_path}")
        return {}

    try:
        with open(registry_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise DocumentManagerError(
            f"注册表文件损坏，无法解析: {registry_path}\n"
            f"请检查该文件是否为合法 JSON，或备份后手动删除让系统重建",
            context={"registry_path": str(registry_path), "error": str(e)}
        )
    except OSError as e:
        raise DocumentManagerError(
            f"注册表读取失败: {registry_path}",
            context={"registry_path": str(registry_path), "error": str(e)}
        )

    if not isinstance(data, dict):
        raise DocumentManagerError(
            f"注册表格式错误（应为 JSON 对象）: {registry_path}",
            context={"registry_path": str(registry_path)}
        )

    return data


def _save_registry(registry: Dict) -> None:
    """
    保存文档注册表（写入前自动创建 data/ 目录）

    :param registry: 注册表字典
    """
    registry_path = _get_registry_path()

    try:
        # parent: 只取目录部分(data/)，丢掉文件名；parents=True: 中间缺的目录层层创建；exist_ok=True: 已存在不报错
        # 确保文件存在
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        # ensure_ascii=False: 中文路径以原样保存，注册表文件可读
        with open(registry_path, "w", encoding="utf-8") as f:
            # 写入 JSON，缩进 2 空格，便于人工查看
            json.dump(registry, f, ensure_ascii=False, indent=2)
    except OSError as e:
        raise DocumentManagerError(
            f"注册表写入失败: {registry_path}",
            context={"registry_path": str(registry_path), "error": str(e)}
        )

    logger.debug(f"注册表已保存: {registry_path}")


# ============ 文档管理器 ============

class DocumentManager:
    """文档增量管理：add / list / remove"""

    def __init__(self, storage_path: str = None, collection_name: str = None):
        """
        :param storage_path: Qdrant 存储路径（不传则从配置读取）
        :param collection_name: 集合名称（不传则从配置读取）
        """
        config = get_config()
        self.storage_path = storage_path or config.rag.storage_path
        self.collection_name = collection_name or config.rag.collection_name
        # 锁文件放在 data/ 下（向量库目录外），避免与 Qdrant 自己的目录锁互相干扰
        # with_name: 同目录换文件名，data/doc_registry.json → data/.doc_lock
        self._lock_path = _get_registry_path().with_name(".doc_lock")

    @contextmanager
    def _file_lock(self):
        """
        文件锁上下文管理器（保证同一时刻只有一个进程执行加/删操作）

        - open(..., "w"): 文件不存在会自动创建（锁文件永远是空的，锁状态由内核记录在文件描述符上）
        - LOCK_EX: 独占锁，别人持有时在此阻塞等待
        - yield 之后的 finally: 无论 with 块内成功还是异常，必释放锁（进程崩溃时内核也会自动释放）
        """
        f = open(self._lock_path, "w")
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield f
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
            f.close()

    def add(self, file_path: str) -> Dict:
        """添加文档到知识库（增量更新，不重建向量库）"""
        # 拿锁 → 干活 → 释放锁，锁内全程保证查重/写库/写注册表的原子性
        # with 的通用含义就是：进入时执行"进入动作"，离开时保证执行"离开动作"，异常也不例外
        with self._file_lock():
            return self._add_locked(file_path)

    def _add_locked(self, file_path: str) -> Dict:
        """
        加锁状态下的添加流程：存在性检查 → 查重 → 加载分块 → 向量化 → 增量 upsert → 写注册表
        """
        # ① 存在性检查
        if not os.path.exists(file_path):
            raise DocumentManagerError(
                f"文件不存在: {file_path}（提示: 路径必须能被运行程序的操作系统访问,"
                f"支持绝对路径或相对项目目录;Windows 文件在 WSL 下请用 /mnt/c/... 形式）")

        # ② 查重（路径指纹判"加过没"，内容哈希判"内容变了没"）
        registry = _load_registry()
        path_hash = _hash_path(file_path)
        content_hash = _hash_file(file_path)
        if path_hash in registry:
            old = registry[path_hash]
            if old.get("content_hash") == content_hash:
                raise DocumentManagerError(
                    f"该文档已添加过（{old.get('added_at')}），无需重复添加: {file_path}")
            raise DocumentManagerError(
                f"该路径的文档内容已更新，请先 remove 旧版再 add: {file_path}")

        # ③ 加载文档文本（load_document 支持 PDF/Markdown/TXT/Word）
        text = load_document(file_path)
        if not text.strip():
            raise DocumentManagerError(f"文档内容为空: {file_path}")

        # ④ 分块（参数从 config 读取，与 build_knowledge_base.py 共用同一配置，新旧 chunk 粒度统一）
        config = get_config()
        paragraphs = split_by_headings(text)
        chunks = chunk_by_tokens(paragraphs, config.rag.chunk_size, config.rag.chunk_overlap)
        prepared = prepare_for_embedding(chunks)

        # ⑤ 向量化：每个 chunk 一个 point
        # id 用 uuid4：增量插入不能再用 0,1,2 连续编号（会撞已有 ID 导致覆盖），
        # UUID 保证任何时刻生成的新 ID 都不可能与已有 ID 相同
        # payload 额外存 source_file：remove 时按它过滤批量删除该文档的所有 chunk
        points = []
        abs_path = os.path.abspath(file_path)
        for item in prepared:
            vec = get_embedding(item["text"])
            points.append(PointStruct(
                id=str(uuid.uuid4()), vector=vec,
                payload={"content": item["text"],
                         "heading_path": item["meta"]["heading_path"],
                         "start": item["meta"]["start"], 
                         "end": item["meta"]["end"],
                         "source_file": abs_path}))

        # ⑥ 增量 upsert：不删集合、不动旧数据，只插入新 points
        # 每次操作新开 client 并在 finally 关闭，不长期占用存储目录
        client = get_qdrant_client(self.storage_path)
        try:
            client.upsert(collection_name=self.collection_name, points=points)
        except Exception as e:
            raise DocumentManagerError(
                f"向量库写入失败（集合不存在请先运行 build_knowledge_base.py 构建知识库）: {e}",
                context={"collection_name": self.collection_name})
        finally:
            client.close()

        # ⑦ 写注册表（先写库成功才记录，失败则不留脏数据）
        registry[path_hash] = {"path": abs_path, "content_hash": content_hash,
                               "chunk_count": len(points),
                               "added_at": datetime.now().isoformat(timespec="seconds")}
        _save_registry(registry)

        logger.info(f"文档添加成功: {file_path}, chunks={len(points)}")
        return {"status": "added", "file": abs_path, "chunk_count": len(points)}

    def list(self) -> List[Dict]:
        """列出知识库中已动态添加的文档（只读操作，不需要加锁）"""
        registry = _load_registry()
        # 只对外暴露展示所需字段，content_hash 是内部实现细节不外泄
        return [{"path": entry["path"], "chunk_count": entry["chunk_count"],
                 "added_at": entry["added_at"]} for entry in registry.values()]

    def remove(self, file_path: str) -> Dict:
        """按文件路径移除文档（向量 + 注册表），不重建向量库"""
        with self._file_lock():
            return self._remove_locked(file_path)

    def _remove_locked(self, file_path: str) -> Dict:
        """加锁状态下的移除流程：查注册表 → 删向量 → 改注册表"""
        # ① 查注册表：只允许移除"通过本工具添加"的文档
        #   （离线构建的 chunk 没有 source_file 标记，删不了也不该删）
        registry = _load_registry()
        path_hash = _hash_path(file_path)
        if path_hash not in registry:
            raise DocumentManagerError(f"该文档未通过本工具添加，无法移除: {file_path}")
        entry = registry[path_hash]

        # ② 按 source_file 过滤批量删除该文档的全部 chunk
        #    FilterSelector：选点方式 = 按过滤条件
        #    Filter(must=...)：必须满足的条件组
        #    FieldCondition：具体条件 = source_file 字段 == 该文档绝对路径
        client = get_qdrant_client(self.storage_path)
        try:
            client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(filter=Filter(must=[
                    FieldCondition(key="source_file",
                                   match=MatchValue(value=entry["path"]))
                ])),
            )
        except Exception as e:
            raise DocumentManagerError(
                f"向量删除失败（集合不存在请先运行 build_knowledge_base.py 构建知识库）: {e}",
                context={"collection_name": self.collection_name})
        finally:
            client.close()

        # ③ 删库成功后才更新注册表，避免"库删了、注册表还在"的脏状态
        del registry[path_hash]
        _save_registry(registry)

        logger.info(f"文档移除成功: {file_path}, chunks={entry['chunk_count']}")
        return {"status": "removed", "file": entry["path"],
                "chunk_count": entry["chunk_count"]}
