"""
==============================================================================
RAG 知识库问答系统 - 主流水线 (Main Pipeline)
==============================================================================

【核心知识点：RAG 完整流水线 (RAG Pipeline)】

RAG (Retrieval-Augmented Generation) 的完整流程：

离线阶段 (Indexing)：
  文档 → 解析 → 分块 → Embedding → 向量数据库

在线阶段 (Query)：
  用户查询 → Query优化 → 向量检索 → 召回优化 → Prompt组装 → LLM生成 → 返回答案

本模块将各子模块串联成完整的 RAG 流水线，提供：
1. build() - 离线构建知识库索引
2. query() - 在线问答
3. update() - 增量更新知识库
==============================================================================
"""

import os
import configparser
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from parse import load_documents
from chunking import chunk_documents
from retrieval import (
    build_vector_store,
    load_vector_store,
    retrieve_documents,
    deduplicate_results,
)
from optimization import rewrite_query, multi_route_retrieve, decompose_query
from incremental import incremental_update


# 加载环境变量（优先从当前目录 .env，回退到父目录）
load_dotenv()
load_dotenv(dotenv_path="../.env")


def load_config(config_path: str = "./configs/config.ini") -> configparser.ConfigParser:
    """加载配置文件。"""
    config = configparser.ConfigParser()
    config.read(config_path, encoding="utf-8")
    return config


# ==============================================================================
# 【知识点：离线索引构建 (Offline Indexing)】
# 这是 RAG 系统的"准备阶段"，将原始文档转化为可检索的向量索引。
# 通常在以下时机执行：
# 1. 系统首次部署时
# 2. 知识库大规模更新时
# 3. 更换 Embedding 模型时（必须全量重建）
# ==============================================================================

def build_knowledge_base(
    docs_dir: str = "./docs",
    config_path: str = "./configs/config.ini",
):
    """
    构建知识库：解析文档 → 分块 → 构建向量索引。

    这是一次性操作，后续只需增量更新。
    """
    config = load_config(config_path)

    print("=" * 60)
    print("开始构建法律知识库")
    print("=" * 60)

    # Step 1: 文档解析
    print("\n[1/3] 解析文档...")
    documents = load_documents(docs_dir)

    # Step 2: 文档分块
    print("\n[2/3] 文档分块...")
    chunks = chunk_documents(
        documents,
        strategy=config.get("chunking", "strategy", fallback="qa_pair"),
        chunk_size=config.getint("chunking", "chunk_size", fallback=500),
        chunk_overlap=config.getint("chunking", "chunk_overlap", fallback=100),
    )

    # Step 3: 构建向量索引
    print("\n[3/3] 构建向量索引...")
    vectorstore = build_vector_store(
        chunks,
        persist_directory=config.get("vectorstore", "persist_directory",
                                     fallback="./vectorstore/chroma_db"),
        collection_name=config.get("vectorstore", "collection_name",
                                   fallback="legal_knowledge"),
        embedding_model=config.get("embedding", "model",
                                   fallback="text-embedding-3-small"),
        dimensions=config.getint("embedding", "dimensions", fallback=1536),
    )

    print("\n" + "=" * 60)
    print("知识库构建完成！")
    print("=" * 60)
    return vectorstore


# ==============================================================================
# 【核心知识点：RAG 问答流程 (RAG Query Pipeline)】
#
# 在线问答的关键步骤：
# 1. Query 预处理：改写、分解
# 2. 向量检索：从知识库中召回相关文档
# 3. 召回后处理：去重、重排序
# 4. Prompt 构造：将检索结果注入到 Prompt 模板中
# 5. LLM 生成：基于上下文生成最终答案
# 6. 答案后处理：引用标注、置信度判断
#
# Prompt Engineering 对 RAG 效果影响巨大：
# - 明确指示模型只基于给定上下文回答
# - 要求模型在无法回答时诚实说明
# - 引导模型标注引用来源
# ==============================================================================

# RAG 系统 Prompt 模板
RAG_SYSTEM_PROMPT = """你是一个专业的法律知识问答助手。请严格基于以下提供的参考资料回答用户问题。

重要规则：
1. 只使用参考资料中的信息回答，不要编造或推测
2. 如果参考资料中没有相关信息，请明确告知用户"根据当前知识库，暂未找到相关信息"
3. 引用具体法律条文时，注明出处
4. 回答要结构清晰，重点突出
5. 如有多个相关条款，按重要性排列说明

参考资料：
{context}
"""


def format_context(documents: List[Document]) -> str:
    """
    将检索到的文档格式化为 Prompt 中的上下文。

    【知识点：上下文格式化】
    格式化策略会影响 LLM 的理解效果：
    - 添加来源标注，便于模型引用
    - 用分隔符清晰划分不同文档块
    - 保持适当的长度（避免超出 context window）
    """
    context_parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("source", "未知来源")
        chapter = doc.metadata.get("chapter", "")
        source_info = f"[来源: {source}"
        if chapter:
            source_info += f" - {chapter}"
        source_info += "]"

        context_parts.append(f"--- 参考{i} {source_info} ---\n{doc.page_content}")

    return "\n\n".join(context_parts)


def query(
    question: str,
    vectorstore=None,
    config_path: str = "./configs/config.ini",
    enable_optimization: bool = True,
    verbose: bool = False,
) -> str:
    """
    RAG 问答入口：接收用户问题，返回答案。

    Args:
        question: 用户问题
        vectorstore: 向量数据库实例（可选，会自动加载）
        config_path: 配置文件路径
        enable_optimization: 是否启用召回优化（Query改写等）
        verbose: 是否打印中间过程

    Returns:
        生成的答案文本

    【知识点：RAG 链路中的关键决策点】
    1. 是否改写 query：简单查询无需改写，复杂/口语化查询建议改写
    2. 检索策略选择：MMR vs similarity，取决于问题特征
    3. 上下文窗口管理：检索结果太多时需要截断
    """
    config = load_config(config_path)

    # 初始化 LLM
    llm = ChatOpenAI(
        model=config.get("llm", "model", fallback="gpt-4o-mini"),
        temperature=config.getfloat("llm", "temperature", fallback=0.1),
        max_tokens=config.getint("llm", "max_tokens", fallback=2000),
    )

    # 加载向量数据库
    if vectorstore is None:
        vectorstore = load_vector_store(
            persist_directory=config.get("vectorstore", "persist_directory",
                                         fallback="./vectorstore/chroma_db"),
            collection_name=config.get("vectorstore", "collection_name",
                                       fallback="legal_knowledge"),
            embedding_model=config.get("embedding", "model",
                                       fallback="text-embedding-3-small"),
            dimensions=config.getint("embedding", "dimensions", fallback=1536),
        )

    # Step 1: Query 优化
    if enable_optimization:
        if verbose:
            print(f"[优化] 原始查询: {question}")

        # 尝试 query 分解
        sub_queries = decompose_query(question, llm)
        if verbose and len(sub_queries) > 1:
            print(f"[优化] 分解为 {len(sub_queries)} 个子查询")

        # 对每个子查询执行多路召回
        all_results = []
        for sq in sub_queries:
            results = multi_route_retrieve(
                vectorstore, sq, llm,
                top_k=config.getint("retrieval", "top_k", fallback=4),
            )
            all_results.extend(results)
    else:
        # 不启用优化，直接检索
        all_results = retrieve_documents(
            vectorstore,
            question,
            top_k=config.getint("retrieval", "top_k", fallback=4),
            search_type=config.get("retrieval", "search_type", fallback="mmr"),
            score_threshold=config.getfloat("retrieval", "score_threshold", fallback=0.3),
            lambda_mult=config.getfloat("retrieval", "lambda_mult", fallback=0.7),
        )

    # Step 2: 后处理（去重）
    results = deduplicate_results(all_results)

    if verbose:
        print(f"[检索] 召回 {len(results)} 条相关文档")

    # Step 3: 构造 Prompt
    context = format_context(results)
    system_prompt = RAG_SYSTEM_PROMPT.format(context=context)

    # Step 4: LLM 生成答案
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    response = llm.invoke(messages)

    return response.content


# ==============================================================================
# 交互式问答入口
# ==============================================================================

def interactive_qa():
    """
    交互式问答模式：循环接收用户输入并回答。

    输入 'quit' 退出，输入 'rebuild' 重建索引，输入 'update' 增量更新。
    """
    config = load_config()

    print("=" * 60)
    print("  法律知识库 RAG 问答系统")
    print("=" * 60)
    print("命令: quit(退出) | rebuild(重建索引) | update(增量更新)")
    print("-" * 60)

    # 尝试加载已有向量数据库
    try:
        vectorstore = load_vector_store(
            persist_directory=config.get("vectorstore", "persist_directory",
                                         fallback="./vectorstore/chroma_db"),
            collection_name=config.get("vectorstore", "collection_name",
                                       fallback="legal_knowledge"),
            embedding_model=config.get("embedding", "model",
                                       fallback="text-embedding-3-small"),
            dimensions=config.getint("embedding", "dimensions", fallback=1536),
        )
    except Exception:
        print("未找到已有索引，正在构建...")
        vectorstore = build_knowledge_base()

    while True:
        print()
        question = input("🙋 请输入问题: ").strip()

        if not question:
            continue
        if question.lower() == "quit":
            print("再见！")
            break
        if question.lower() == "rebuild":
            vectorstore = build_knowledge_base()
            continue
        if question.lower() == "update":
            incremental_update("./docs", vectorstore)
            continue

        print("\n🤖 正在思考...\n")
        try:
            answer = query(question, vectorstore=vectorstore, verbose=True)
            print(f"\n📋 回答:\n{answer}")
        except Exception as e:
            print(f"\n❌ 出错: {e}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        command = sys.argv[1]
        if command == "build":
            build_knowledge_base()
        elif command == "update":
            from retrieval import load_vector_store as _load_vs
            vs = _load_vs()
            incremental_update("./docs", vs)
        elif command == "query" and len(sys.argv) > 2:
            answer = query(" ".join(sys.argv[2:]), verbose=True)
            print(f"\n答案: {answer}")
        else:
            print("用法:")
            print("  python main.py build    - 构建知识库")
            print("  python main.py update   - 增量更新")
            print("  python main.py query <问题> - 单次查询")
            print("  python main.py          - 交互式问答")
    else:
        interactive_qa()
