"""
==============================================================================
RAG 知识库问答系统 - 召回优化模块 (Retrieval Optimization)
==============================================================================

【核心知识点：召回优化 (Retrieval Augmentation & Optimization)】

RAG 系统的效果瓶颈往往在检索环节。即使大模型能力再强，如果检索不到
正确的上下文，也无法给出正确答案。

常见的召回优化技术：
1. Query 改写 (Query Rewriting) - 优化用户原始查询
2. 多路召回 (Multi-Route Retrieval) - 用多种方式检索再融合
3. 重排序 (Re-ranking) - 用精排模型对粗排结果重新排序
4. HyDE (Hypothetical Document Embedding) - 先生成假设答案再检索
5. Query 分解 (Query Decomposition) - 将复杂问题拆成子问题
==============================================================================
"""

from typing import List

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI


# ==============================================================================
# 【知识点：Query 改写 (Query Rewriting / Query Expansion)】
#
# 用户的原始查询往往不是最优的检索 query：
# - 口语化表达："加班费咋算的" → 需要更正式的关键词
# - 信息不完整："合同" → 哪种合同？什么方面？
# - 术语不一致：用户说"辞退"，知识库用"解除劳动合同"
#
# Query 改写策略：
# 1. 同义词扩展：添加同义词/近义词
# 2. LLM 改写：利用大模型将口语化查询改写为更精确的检索表达
# 3. 关键词提取：从查询中提取核心概念词
# ==============================================================================

def rewrite_query(query: str, llm: ChatOpenAI) -> str:
    """
    使用 LLM 改写用户查询，使其更适合向量检索。

    【知识点：为什么 LLM 改写有效？】
    向量检索依赖语义相似度，而 LLM 可以：
    1. 将口语化表达转为书面正式表达（更接近知识库文档风格）
    2. 补充隐含的上下文信息
    3. 将模糊查询具体化

    示例：
    - 输入："公司不给交社保咋办" 
    - 改写："用人单位不缴纳社会保险的法律责任和劳动者维权途径"
    """
    prompt = f"""你是一个搜索查询优化专家。请将用户的口语化法律问题改写为更规范、
更适合在法律知识库中检索的查询语句。

要求：
1. 使用正式的法律术语
2. 明确问题的核心关注点
3. 保持原始意图不变
4. 只输出改写后的查询，不要解释

用户原始问题：{query}

改写后的检索查询："""

    response = llm.invoke(prompt)
    rewritten = response.content.strip()
    return rewritten


# ==============================================================================
# 【知识点：HyDE (Hypothetical Document Embedding)】
#
# 核心思想：先让 LLM 生成一个"假设性答案"，再用这个答案去检索。
#
# 为什么这样做有效？
# - 用户的 query 通常很短（"试用期多久"），向量表征信息量有限
# - 假设答案更长、包含更多相关术语，向量更接近知识库中的实际文档
# - 本质上是用 LLM 的先验知识来"扩展"查询向量
#
# 风险：LLM 生成的假设答案可能包含错误信息
# 但没关系！我们只用它的向量去检索，最终答案还是基于真实文档生成
#
# 论文：Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels" (2022)
# ==============================================================================

def generate_hypothetical_answer(query: str, llm: ChatOpenAI) -> str:
    """
    HyDE: 生成假设性文档用于增强检索。

    流程：
    1. 让 LLM 基于自身知识生成一个可能的答案
    2. 用这个假设答案的向量（而非原始query向量）去检索
    3. 检索到的真实文档再送给 LLM 生成最终答案

    注意：假设答案可能不准确，但它的向量表征更接近实际文档
    """
    prompt = f"""请基于你的法律知识，回答以下问题。尽可能包含相关的法律条文和术语。
如果不确定，可以给出合理的推测。

问题：{query}

回答："""

    response = llm.invoke(prompt)
    return response.content.strip()


# ==============================================================================
# 【知识点：多路召回 (Multi-Route Retrieval)】
#
# 单一检索方式可能遗漏相关文档。多路召回的思想是：
# 用多种不同的方式检索，然后合并去重。
#
# 常见多路策略：
# 1. 原始 query 检索 + 改写 query 检索
# 2. 语义检索 + 关键词检索 (BM25) → 即"混合检索"
# 3. 不同 embedding 模型的结果融合
# 4. query 分解后的子问题分别检索再合并
#
# 融合策略：
# - 简单去重合并
# - RRF (Reciprocal Rank Fusion): 基于排名的融合
# - 加权融合
# ==============================================================================

def multi_route_retrieve(
    vectorstore,
    query: str,
    llm: ChatOpenAI,
    top_k: int = 4,
) -> List[Document]:
    """
    多路召回：同时用原始query和改写query检索，合并结果。

    【知识点：RRF (Reciprocal Rank Fusion)】
    RRF 是一种简单有效的多路结果融合算法：
    score(d) = Σ 1/(k + rank_i(d))
    其中 k 是常数（通常为 60），rank_i(d) 是文档 d 在第 i 路结果中的排名。
    RRF 不依赖原始分数的尺度，只使用排名信息，天然适合融合不同来源的结果。
    """
    from retrieval import retrieve_documents

    # 路由1：原始 query 直接检索
    results_original = retrieve_documents(
        vectorstore, query, top_k=top_k, search_type="similarity"
    )

    # 路由2：改写后的 query 检索
    rewritten_query = rewrite_query(query, llm)
    results_rewritten = retrieve_documents(
        vectorstore, rewritten_query, top_k=top_k, search_type="similarity"
    )

    # RRF 融合
    fused = rrf_fusion(
        [results_original, results_rewritten],
        k=60,
        top_k=top_k,
    )

    return fused


def rrf_fusion(
    result_lists: List[List[Document]],
    k: int = 60,
    top_k: int = 4,
) -> List[Document]:
    """
    RRF (Reciprocal Rank Fusion) 多路结果融合。

    Args:
        result_lists: 多路检索结果列表
        k: RRF 常数，控制排名靠后的文档的权重衰减速度
        top_k: 最终返回的文档数量

    【算法说明】
    对每个文档，累加它在各路结果中的 RRF 分数：
    score(d) = Σ 1/(k + rank(d))

    k=60 是论文推荐值：
    - k 越小，排名第1的优势越大
    - k 越大，各排名之间差异越小
    """
    # 用 page_content 作为文档唯一标识
    doc_scores: dict = {}  # content → total_score
    doc_map: dict = {}     # content → Document

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            content = doc.page_content
            rrf_score = 1.0 / (k + rank)

            if content not in doc_scores:
                doc_scores[content] = 0.0
                doc_map[content] = doc
            doc_scores[content] += rrf_score

    # 按融合分数降序排列，取 top_k
    sorted_contents = sorted(doc_scores.keys(), key=lambda c: doc_scores[c], reverse=True)
    fused_results = [doc_map[c] for c in sorted_contents[:top_k]]

    return fused_results


# ==============================================================================
# 【知识点：Query 分解 (Query Decomposition)】
#
# 复杂问题可能涉及多个子话题，单次检索难以覆盖所有相关信息。
# 例如："劳动合同到期后不续签，公司需要给经济补偿吗？补偿怎么算？"
# 实际包含两个子问题：
# 1. 合同到期不续签是否需要经济补偿
# 2. 经济补偿金的计算方式
#
# 策略：将复杂问题分解为子问题，分别检索，合并结果
# ==============================================================================

def decompose_query(query: str, llm: ChatOpenAI) -> List[str]:
    """
    将复杂查询分解为多个子查询。

    如果问题本身较简单，直接返回原始问题。
    """
    prompt = f"""分析以下法律问题，如果它包含多个子问题，请拆分为独立的子问题。
如果问题本身就是一个简单问题，直接返回原问题即可。

要求：
- 每个子问题一行
- 最多拆分3个子问题
- 只输出子问题，不要编号和其他说明

问题：{query}

子问题："""

    response = llm.invoke(prompt)
    sub_queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
    # 如果没拆分出多个，返回原始 query
    return sub_queries if len(sub_queries) > 1 else [query]


if __name__ == "__main__":
    from langchain_openai import ChatOpenAI
    from dotenv import load_dotenv

    load_dotenv()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # 测试 Query 改写
    test_queries = [
        "公司不给交社保咋办",
        "加班不给钱怎么处理",
        "离婚后孩子归谁",
    ]
    print("=" * 50)
    print("Query 改写测试")
    print("=" * 50)
    for q in test_queries:
        rewritten = rewrite_query(q, llm)
        print(f"  原始: {q}")
        print(f"  改写: {rewritten}\n")

    # 测试 Query 分解
    complex_query = "劳动合同到期后公司不续签需要给补偿吗？补偿金怎么算？仲裁时效多久？"
    print("=" * 50)
    print("Query 分解测试")
    print("=" * 50)
    sub_queries = decompose_query(complex_query, llm)
    print(f"  原始: {complex_query}")
    for i, sq in enumerate(sub_queries, 1):
        print(f"  子问题{i}: {sq}")
