"""
==============================================================================
RAG 知识库问答系统 - 增量更新模块 (Incremental Update)
==============================================================================

【核心知识点：增量更新 (Incremental Update / Indexing)】

为什么需要增量更新？
在生产环境中，知识库不是一次性构建就完事的：
1. 新文档不断加入（新法规颁布、新案例产生）
2. 旧文档修改（法律条文修订）
3. 过期文档需要删除（已废止的法规）

如果每次更新都全量重建索引：
- 大规模知识库重建耗时长（Embedding API 调用成本高）
- 服务需要停机或切换索引
- 浪费计算资源

增量更新策略：
1. 文件级变更检测：通过文件哈希判断文件是否有修改
2. 新增文件：解析 → 分块 → 向量化 → 插入
3. 修改文件：删除旧块 → 重新处理 → 插入新块
4. 删除文件：从向量数据库中移除对应记录

实现关键：
- 每个向量记录的 metadata 中保存 file_hash 和 file_path
- 维护一个本地索引状态文件，记录已索引文件的哈希
- 对比当前文件状态和索引状态，确定需要更新的文件列表
==============================================================================
"""

import os
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple

from langchain_core.documents import Document
from langchain_chroma import Chroma

from parse import load_documents, PARSER_REGISTRY
from chunking import chunk_documents


# ==============================================================================
# 【知识点：索引状态管理】
# 为了实现增量更新，需要记录"上次索引时每个文件的状态"：
# - file_path: 文件路径
# - file_hash: 文件内容的 MD5 哈希
# - indexed_at: 索引时间
# - chunk_count: 该文件产生的分块数
#
# 这个状态文件本身就是一个简单的 JSON，存储在向量数据库目录旁边。
# ==============================================================================

INDEX_STATE_FILE = "./vectorstore/index_state.json"


def load_index_state() -> Dict[str, dict]:
    """
    加载已有的索引状态。

    Returns:
        字典：{file_path: {"file_hash": ..., "indexed_at": ..., "chunk_count": ...}}
    """
    if not os.path.exists(INDEX_STATE_FILE):
        return {}

    with open(INDEX_STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_index_state(state: Dict[str, dict]):
    """保存索引状态到文件。"""
    os.makedirs(os.path.dirname(INDEX_STATE_FILE), exist_ok=True)
    with open(INDEX_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


# ==============================================================================
# 【知识点：变更检测 (Change Detection)】
# 通过对比"当前文件系统状态"和"已索引状态"来识别变更：
#
# 1. 新增文件：文件在目录中存在，但索引状态中没有记录
# 2. 修改文件：文件存在且有记录，但哈希值不同
# 3. 删除文件：索引状态中有记录，但文件已不存在
# 4. 未变化文件：哈希值相同，无需处理
#
# 使用文件内容的 MD5 哈希而非修改时间：
# - 修改时间不可靠（复制文件会改变 mtime）
# - 哈希可以精确判断内容是否真正变化
# ==============================================================================

def detect_changes(docs_dir: str) -> Tuple[List[str], List[str], List[str]]:
    """
    检测文档目录中的变更。

    Args:
        docs_dir: 文档目录路径

    Returns:
        (新增文件列表, 修改文件列表, 删除文件列表)
    """
    index_state = load_index_state()
    docs_path = Path(docs_dir)

    # 扫描当前目录中所有支持的文件
    current_files = {}
    for file_path in docs_path.iterdir():
        if file_path.is_dir():
            continue
        if file_path.suffix.lower() not in PARSER_REGISTRY:
            continue

        # 计算当前文件哈希
        content = file_path.read_bytes()
        file_hash = hashlib.md5(content).hexdigest()
        current_files[str(file_path.absolute())] = file_hash

    # 对比确定变更类型
    added = []    # 新增文件
    modified = [] # 修改文件
    deleted = []  # 删除文件

    # 检查新增和修改
    for file_path, file_hash in current_files.items():
        if file_path not in index_state:
            added.append(file_path)
        elif index_state[file_path]["file_hash"] != file_hash:
            modified.append(file_path)

    # 检查删除
    for file_path in index_state:
        if file_path not in current_files:
            deleted.append(file_path)

    print(f"变更检测结果:")
    print(f"  新增: {len(added)} 个文件")
    print(f"  修改: {len(modified)} 个文件")
    print(f"  删除: {len(deleted)} 个文件")
    print(f"  未变化: {len(current_files) - len(added) - len(modified)} 个文件")

    return added, modified, deleted


# ==============================================================================
# 【知识点：增量更新执行】
# 增量更新的核心流程：
#
# 1. 删除操作：
#    - 通过 metadata 过滤找到该文件对应的所有向量记录
#    - 使用 vectorstore.delete() 按 ID 删除
#    - Chroma 支持通过 metadata 过滤查询，如 where={"file_path": path}
#
# 2. 新增/修改操作：
#    - 修改的文件先删除旧记录（同上），再重新索引
#    - 解析文件 → 分块 → 向量化 → 插入
#    - 使用 vectorstore.add_documents() 增量添加
#
# 注意事项：
# - 删除时要确保删干净（一个文件可能对应多个分块）
# - 操作应当是原子的：先删后加，避免出现半更新状态
# - 大量更新时考虑批处理，避免频繁的小事务
# ==============================================================================

def incremental_update(
    docs_dir: str,
    vectorstore: Chroma,
    chunk_strategy: str = "qa_pair",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> Dict[str, int]:
    """
    执行增量更新：只处理有变化的文件。

    Args:
        docs_dir: 文档目录路径
        vectorstore: 向量数据库实例
        chunk_strategy: 分块策略
        chunk_size: 分块大小
        chunk_overlap: 分块重叠

    Returns:
        更新统计信息
    """
    from datetime import datetime

    added, modified, deleted = detect_changes(docs_dir)

    if not added and not modified and not deleted:
        print("无需更新，所有文档已是最新状态。")
        return {"added": 0, "modified": 0, "deleted": 0}

    index_state = load_index_state()
    stats = {"added": 0, "modified": 0, "deleted": 0}

    # ---- 处理删除的文件 ----
    for file_path in deleted:
        _delete_file_from_vectorstore(vectorstore, file_path)
        del index_state[file_path]
        stats["deleted"] += 1
        print(f"  [删除] {Path(file_path).name}")

    # ---- 处理修改的文件（先删除旧记录，再重新索引）----
    for file_path in modified:
        _delete_file_from_vectorstore(vectorstore, file_path)
        new_chunks = _index_single_file(
            file_path, vectorstore, chunk_strategy, chunk_size, chunk_overlap
        )
        # 更新索引状态
        content = Path(file_path).read_bytes()
        index_state[file_path] = {
            "file_hash": hashlib.md5(content).hexdigest(),
            "indexed_at": datetime.now().isoformat(),
            "chunk_count": len(new_chunks),
        }
        stats["modified"] += 1
        print(f"  [更新] {Path(file_path).name} → {len(new_chunks)} 个分块")

    # ---- 处理新增的文件 ----
    for file_path in added:
        new_chunks = _index_single_file(
            file_path, vectorstore, chunk_strategy, chunk_size, chunk_overlap
        )
        content = Path(file_path).read_bytes()
        index_state[file_path] = {
            "file_hash": hashlib.md5(content).hexdigest(),
            "indexed_at": datetime.now().isoformat(),
            "chunk_count": len(new_chunks),
        }
        stats["added"] += 1
        print(f"  [新增] {Path(file_path).name} → {len(new_chunks)} 个分块")

    # 保存更新后的索引状态
    save_index_state(index_state)
    print(f"\n增量更新完成: 新增{stats['added']}, 修改{stats['modified']}, 删除{stats['deleted']}")

    return stats


def _delete_file_from_vectorstore(vectorstore: Chroma, file_path: str):
    """
    从向量数据库中删除指定文件的所有记录。

    【知识点：基于 Metadata 的精确删除】
    Chroma 支持通过 where 条件过滤：
    - 先查询找到该文件所有记录的 ID
    - 再按 ID 批量删除
    这样确保只删除目标文件的记录，不影响其他文件。
    """
    # 查询该文件对应的所有记录
    results = vectorstore._collection.get(
        where={"file_path": file_path},
    )

    if results["ids"]:
        vectorstore._collection.delete(ids=results["ids"])


def _index_single_file(
    file_path: str,
    vectorstore: Chroma,
    chunk_strategy: str,
    chunk_size: int,
    chunk_overlap: int,
) -> List[Document]:
    """
    索引单个文件：解析 → 分块 → 添加到向量数据库。
    """
    suffix = Path(file_path).suffix.lower()
    parser = PARSER_REGISTRY.get(suffix)
    if not parser:
        return []

    # 解析文档
    docs = parser(file_path)

    # 分块
    chunks = chunk_documents(
        docs,
        strategy=chunk_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # 添加到向量数据库
    if chunks:
        vectorstore.add_documents(chunks)

    return chunks


# ==============================================================================
# 便捷命令行入口
# ==============================================================================

if __name__ == "__main__":
    from dotenv import load_dotenv
    from retrieval import load_vector_store

    load_dotenv()

    print("=" * 60)
    print("增量更新检测")
    print("=" * 60)

    # 检测变更
    added, modified, deleted = detect_changes("./docs")

    if added or modified or deleted:
        print("\n执行增量更新...")
        vectorstore = load_vector_store()
        stats = incremental_update("./docs", vectorstore)
    else:
        print("所有文档已是最新状态，无需更新。")
