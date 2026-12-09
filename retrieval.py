"""
==============================================================================
RAG 知识库问答系统 - 向量检索模块 (Vector Retrieval)
==============================================================================

【核心知识点：向量检索 (Vector Search / Semantic Search)】

原理：
1. 文本 → Embedding 模型 → 高维向量（如 1536 维）
2. 将所有文档块的向量存入向量数据库
3. 用户查询也转为向量，通过向量相似度（如余弦相似度）找到最相关的文档块

关键概念：
- Embedding: 将文本映射到连续向量空间，语义相近的文本在向量空间中距离近
- 余弦相似度: cos(θ) = (A·B) / (|A|×|B|)，值域 [-1, 1]，越大越相似
- ANN (Approximate Nearest Neighbor): 近似最近邻搜索，牺牲少量精度换取速度
- HNSW: Hierarchical Navigable Small World，主流 ANN 算法之一

向量数据库选型考量：
- Chroma: 轻量级，适合开发和小规模场景，支持本地持久化
- Milvus: 分布式，适合大规模生产环境
- Pinecone: 云服务，免运维
- FAISS: Meta 开源，纯向量计算库，无存储管理

本项目使用 Chroma，因为它：
- 支持本地持久化，零配置启动
- 内置 metadata 过滤能力
- 与 LangChain 集成度高
==============================================================================
"""

import os
from typing import List, Dict, Optional

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# ==============================================================================
# 【知识点：Embedding 模型初始化】
# OpenAI 提供的 Embedding 模型：
# - text-embedding-3-small: 性价比高，1536 维，适合大多数场景
# - text-embedding-3-large: 精度更高，3072 维，适合高精度需求
# - text-embedding-ada-002: 旧版模型，已被 3-small 取代
#
# 选择要点：
# 1. 维度：越高越精确，但存储成本和计算时间线性增长
# 2. text-embedding-3 系列支持自定义维度（如 256/512/1536）
# 3. 实际项目中要权衡精度 vs 成本 vs 延迟
# ==============================================================================

def get_embedding_model(
    model: str = "text-embedding-3-small",
    dimensions: int = 1536,
) -> OpenAIEmbeddings:
    """
    获取 Embedding 模型实例。

    【重要】Embedding 模型一旦选定并建立索引后不应更换，
    因为不同模型产生的向量不在同一空间，无法比较。
    如需更换模型，必须重新构建整个向量索引。
    """
    return OpenAIEmbeddings(
        model=model,
        dimensions=dimensions,
    )


# ==============================================================================
# 【知识点：向量索引构建 (Indexing)】
# 构建索引的过程：
# 1. 遍历所有文档块
# 2. 调用 Embedding 模型将每个块转为向量（API调用，有成本）
# 3. 将向量 + 原文 + 元数据一起存入向量数据库
# 4. 向量数据库在内部构建索引结构（如 HNSW 图）以支持高效检索
#
# 性能优化：
# - 批量调用 Embedding API（减少网络开销）
# - 增量更新（只处理新增/修改的文档，见 incremental.py）
# ==============================================================================

def build_vector_store(
    chunks: List[Document],
    persist_directory: str = "./vectorstore/chroma_db",
    collection_name: str = "legal_knowledge",
    embedding_model: str = "text-embedding-3-small",
    dimensions: int = 1536,
) -> Chroma:
    """
    将文档块构建为向量索引并持久化存储。

    Args:
        chunks: 分块后的文档列表
        persist_directory: Chroma 数据库持久化路径
        collection_name: 集合名称（类似数据库中的表）
        embedding_model: Embedding 模型名称
        dimensions: 向量维度

    Returns:
        Chroma 向量数据库实例

    【知识点：持久化存储】
    Chroma 支持将向量索引持久化到磁盘，下次启动时无需重新构建。
    persist_directory 指定存储路径，collection_name 区分不同知识库。
    """
    print(f"正在构建向量索引...")
    print(f"  文档块数量: {len(chunks)}")
    print(f"  Embedding 模型: {embedding_model}")
    print(f"  存储路径: {persist_directory}")

    embeddings = get_embedding_model(model=embedding_model, dimensions=dimensions)

    # 构建向量存储
    # Chroma.from_documents 会：
    # 1. 批量调用 embedding 模型将所有 chunk 转为向量
    # 2. 将向量、原文、metadata 一起存入数据库
    # 3. 自动持久化到指定目录
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    print(f"  向量索引构建完成！共 {vectorstore._collection.count()} 条记录")
    return vectorstore


def load_vector_store(
    persist_directory: str = "./vectorstore/chroma_db",
    collection_name: str = "legal_knowledge",
    embedding_model: str = "text-embedding-3-small",
    dimensions: int = 1536,
) -> Chroma:
    """
    加载已有的向量数据库（不重新构建）。

    用于服务启动时加载已有索引，避免重复调用 Embedding API。
    """
    embeddings = get_embedding_model(model=embedding_model, dimensions=dimensions)

    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name=collection_name,
    )

    count = vectorstore._collection.count()
    print(f"已加载向量数据库: {count} 条记录")
    return vectorstore


# ==============================================================================
# 【核心知识点：检索策略 (Retrieval Strategies)】
#
# 1. 基础相似度检索 (Similarity Search)
#    - 直接返回余弦相似度最高的 top_k 个结果
#    - 简单高效，但可能返回内容高度重复的结果
#
# 2. MMR 检索 (Maximal Marginal Relevance)
#    - 在相关性的基础上增加多样性约束
#    - 算法：依次选择与 query 相关但与已选结果不同的文档
#    - lambda_mult 控制相关性(1.0)和多样性(0.0)的平衡
#    - 适合"问题涉及多个方面"的场景
#
# 3. 带阈值过滤的检索
#    - 设置最低相似度阈值，过滤不相关的结果
#    - 避免在知识库没有相关信息时返回无关内容
# ==============================================================================

def retrieve_documents(
    vectorstore: Chroma,
    query: str,
    top_k: int = 4,
    search_type: str = "mmr",
    score_threshold: float = 0.3, 
    lambda_mult: float = 0.7,
) -> List[Document]:
    """
    从向量数据库中检索与 query 最相关的文档块。

    Args:
        vectorstore: 向量数据库实例
        query: 用户查询文本
        top_k: 返回结果数量
        search_type: 检索策略 ("similarity" | "mmr")
        score_threshold: 相似度阈值（仅 similarity 模式使用）
        lambda_mult: MMR 多样性参数

    Returns:
        检索到的文档列表

    【知识点：检索参数调优】
    - top_k: 通常 3-5 个，太多会引入噪音，太少可能遗漏信息
    - score_threshold: 根据实际数据分布调整，建议先不设阈值观察分数分布
    - lambda_mult: 0.7 是常用值，偏重相关性但保留一定多样性
    """
    if search_type == "mmr":
        # MMR 检索：兼顾相关性和多样性
        # fetch_k: 先召回更多候选（如 top_k*3），再从中用 MMR 选择最终结果
        results = vectorstore.max_marginal_relevance_search(
            query=query,
            k=top_k,
            fetch_k=top_k * 3,  # 先召回 3 倍候选，再 MMR 精选
            lambda_mult=lambda_mult,
        )
    elif search_type == "similarity":
        # 带分数的相似度检索
        results_with_scores = vectorstore.similarity_search_with_relevance_scores(
            query=query,
            k=top_k,
        )
        # 过滤低于阈值的结果
        results = [
            doc for doc, score in results_with_scores if score >= score_threshold
        ]
    else:
        raise ValueError(f"不支持的检索类型: {search_type}")

    return results


# ==============================================================================
# 【知识点：检索结果后处理 (Post-processing)】
# 检索到的原始结果可能需要进一步优化：
# 1. 去重：不同分块可能包含重复信息
# 2. 重排序 (Re-ranking)：用更精确的模型对结果重新排序
# 3. 上下文扩展：将检索到的块的相邻块也纳入，提供更完整的上下文
# ==============================================================================

def deduplicate_results(documents: List[Document]) -> List[Document]:
    """
    对检索结果去重。

    【知识点：去重策略】
    由于 chunk_overlap 的存在，相邻分块可能有大量重叠内容。
    这里用文本相似度（简单的字符串包含关系）做去重。
    生产环境可以用更精确的方法如 SimHash 或 MinHash。
    """
    seen_contents = []
    unique_docs = []

    for doc in documents:
        content = doc.page_content
        is_duplicate = False

        for seen in seen_contents:
            # 如果一个块的内容被另一个块完全包含，视为重复
            if content in seen or seen in content:
                is_duplicate = True
                break

        if not is_duplicate:
            seen_contents.append(content)
            unique_docs.append(doc)

    if len(unique_docs) < len(documents):
        print(f"  去重: {len(documents)} → {len(unique_docs)} 条结果")

    return unique_docs


if __name__ == "__main__":
    from parse import load_documents
    from chunking import chunk_documents

    # 构建测试索引
    docs = load_documents("./docs")
    chunks = chunk_documents(docs, strategy="qa_pair")
    vectorstore = build_vector_store(chunks)

    # 测试检索
    test_queries = [
        "试用期最长多久？",
        "加班费怎么算？",
        "什么情况下合同无效？",
    ]

    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"查询: {query}")
        print("=" * 50)
        results = retrieve_documents(vectorstore, query, top_k=3)
        results = deduplicate_results(results)
        for i, doc in enumerate(results, 1):
            print(f"\n  [{i}] 来源: {doc.metadata.get('source', 'N/A')}")
            print(f"      章节: {doc.metadata.get('chapter', 'N/A')}")
            print(f"      内容: {doc.page_content[:100]}...")
