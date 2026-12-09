"""
==============================================================================
RAG 知识库问答系统 - 文本分块模块 (Text Chunking)
==============================================================================

【核心知识点：分块策略 (Chunking Strategy)】

为什么需要分块？
1. 大模型 context window 有限，不可能把整个文档塞进去
2. 向量检索的精度与文本粒度相关：太长的文本向量会被"稀释"
3. 合适的分块粒度能让检索结果恰好包含回答所需的信息

分块的核心挑战——"语义完整性 vs 粒度精细"的权衡：
- 分块太大：包含过多无关信息，检索精度下降，大模型容易忽略关键细节
- 分块太小：语义不完整，丢失上下文，可能无法独立回答问题
- 理想状态：每个分块恰好是一个"完整的知识单元"

本模块实现三种分块策略：
1. 递归字符分割 (Recursive Character Splitting)
2. 基于问答对的结构化分块 (QA-Pair Chunking)
3. 基于语义的分块 (Semantic Chunking) - 高级策略
==============================================================================
"""

import re
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==============================================================================
# 策略一：递归字符分割 (Recursive Character Text Splitter)
# ==============================================================================
# 【知识点：递归字符分割】
# 这是最通用的分块方法，核心思想：
# 1. 定义一组分隔符，按优先级排列：["\n\n", "\n", "。", ".", " ", ""]
# 2. 优先用高级分隔符（段落）切分
# 3. 如果切出的块仍然太大，递归地用下一级分隔符继续切分
# 4. 通过 chunk_overlap 让相邻块有重叠，避免边界处信息丢失
#
# 优点：通用性强，适合大多数文档
# 缺点：不感知语义边界，可能把一个问答对切成两半
# ==============================================================================

def split_by_recursive(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Document]:
    """
    递归字符分割策略。

    Args:
        documents: 原始文档列表
        chunk_size: 每个分块的最大字符数
        chunk_overlap: 相邻分块的重叠字符数

    Returns:
        分块后的 Document 列表

    【关键参数说明】
    - separators: 中文文档建议加入中文标点作为分隔符
      分隔符按优先级排列，优先在段落/句子边界切分
    - length_function: 使用 len() 按字符计数
      也可以用 tiktoken 按 token 计数（更精确但更慢）
    - is_separator_regex: 是否将分隔符作为正则表达式
    """
    # 针对中文文档优化的分隔符列表
    # 优先级从高到低：双换行 > 单换行 > 句号 > 分号 > 逗号 > 空格
    chinese_separators = [
        "\n\n",  # 段落分隔（最优先）
        "\n",    # 行分隔
        "。",    # 中文句号
        "；",    # 中文分号
        ".",     # 英文句号
        ";",     # 英文分号
        " ",     # 空格
        "",      # 最终回退：逐字符切分
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=chinese_separators,
        length_function=len,  # 按字符计数
        is_separator_regex=False,
    )

    chunks = splitter.split_documents(documents)

    # 为每个分块添加 chunk_index 元数据
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_strategy"] = "recursive"

    return chunks


# ==============================================================================
# 策略二：问答对结构化分块 (QA-Pair Chunking)
# ==============================================================================
# 【知识点：结构化分块】
# 当文档有明确的结构模式（如 FAQ 格式），可以利用结构特征进行分块：
# 1. 识别文档中的问答对模式（问：... 答：...）
# 2. 每个问答对作为一个独立分块
# 3. 优点：语义完整性最好，每个块就是一个自包含的知识单元
# 4. 缺点：仅适用于特定格式文档，通用性差
#
# 这种方法在法律FAQ、客服知识库等场景效果最好，因为：
# - 用户提问方式通常接近知识库中的"问"
# - 每个问答对天然就是一个完整的检索单元
# ==============================================================================

def split_by_qa_pairs(documents: List[Document]) -> List[Document]:
    """
    按问答对结构分块。

    适用于格式为 "问：... 答：..." 的FAQ文档。
    每个问答对被提取为一个独立的 Document。
    如果文档中没有问答对模式，回退到递归分割。

    【实现思路】
    1. 使用正则表达式识别"问："开头的行作为分割点
    2. 将"问"和其后的"答"合并为一个完整的分块
    3. 章节标题作为上下文信息附加到 metadata 中
    """
    all_chunks = []

    for doc in documents:
        content = doc.page_content

        # 正则匹配问答对模式
        # 匹配 "问：" 或 "问:" 开头，直到下一个"问："或文档结尾
        qa_pattern = r"(问[：:].+?)(?=问[：:]|\Z)"
        qa_matches = re.findall(qa_pattern, content, re.DOTALL)

        if not qa_matches:
            # 没有匹配到问答对模式，回退到递归分割
            fallback = split_by_recursive([doc])
            all_chunks.extend(fallback)
            continue

        # 提取章节标题作为上下文（如 "第一章 劳动合同"）
        chapter_pattern = r"(第.+?章\s+.+?)[\n]"
        chapters = re.findall(chapter_pattern, content)

        for i, qa_text in enumerate(qa_matches):
            qa_text = qa_text.strip()
            if not qa_text:
                continue

            # 确定当前问答对所属章节
            # 找到 qa_text 在原文中的位置，然后找它前面最近的章节标题
            qa_pos = content.find(qa_text)
            current_chapter = ""
            for chapter in chapters:
                chapter_pos = content.find(chapter)
                if chapter_pos < qa_pos:
                    current_chapter = chapter
                else:
                    break

            chunk = Document(
                page_content=qa_text,
                metadata={
                    **doc.metadata,
                    "chunk_index": i,
                    "chunk_strategy": "qa_pair",
                    "chapter": current_chapter,  # 章节上下文
                },
            )
            all_chunks.append(chunk)

    return all_chunks


# ==============================================================================
# 策略三：滑动窗口分块 + 上下文增强 (Sliding Window with Context)
# ==============================================================================
# 【知识点：上下文增强分块】
# 纯粹的固定大小分块有一个问题：每个块是孤立的，缺少上下文。
# 改进方案：
# 1. 用滑动窗口切分出基础块
# 2. 为每个块添加"上下文前缀"：包含所属章节标题、前一个块的摘要
# 3. 存储时用增强后的文本生成向量，检索后返回原始文本
#
# 这样做的好处：
# - 向量包含了上下文信息，检索更准确
# - 返回给用户的文本仍然是精确片段
# ==============================================================================

def split_with_context_enhancement(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Document]:
    """
    带上下文增强的分块策略。

    每个分块的实际存储内容 = 章节标题 + 原始分块内容
    这样即使分块较小，向量中也包含了章节级别的语义信息。
    """
    # 先用递归分割得到基础块
    base_chunks = split_by_recursive(documents, chunk_size, chunk_overlap)

    enhanced_chunks = []
    for chunk in base_chunks:
        # 从原始内容中提取可能的章节标题
        source_content = chunk.page_content
        chapter = chunk.metadata.get("chapter", "")

        # 构造增强后的内容：添加章节上下文作为前缀
        if chapter:
            enhanced_content = f"[章节: {chapter}]\n{source_content}"
        else:
            enhanced_content = source_content

        enhanced_chunk = Document(
            page_content=enhanced_content,
            metadata={
                **chunk.metadata,
                "chunk_strategy": "context_enhanced",
                "original_content": source_content,  # 保留原始内容
            },
        )
        enhanced_chunks.append(enhanced_chunk)

    return enhanced_chunks


# ==============================================================================
# 分块策略调度器
# ==============================================================================

def chunk_documents(
    documents: List[Document],
    strategy: str = "qa_pair",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Document]:
    """
    根据指定策略对文档进行分块。

    Args:
        documents: 解析后的文档列表
        strategy: 分块策略名称
        chunk_size: 分块大小
        chunk_overlap: 重叠大小

    Returns:
        分块后的 Document 列表

    【设计说明】
    统一入口便于在配置文件中切换策略，方便实验对比不同策略的效果。
    """
    strategy_map = {
        "recursive": lambda: split_by_recursive(documents, chunk_size, chunk_overlap),
        "qa_pair": lambda: split_by_qa_pairs(documents),
        "context_enhanced": lambda: split_with_context_enhancement(
            documents, chunk_size, chunk_overlap
        ),
    }

    if strategy not in strategy_map:
        raise ValueError(
            f"不支持的分块策略: {strategy}，可选: {list(strategy_map.keys())}"
        )

    chunks = strategy_map[strategy]()
    print(f"分块策略: {strategy} | 共生成 {len(chunks)} 个分块")

    # 打印分块统计信息
    lengths = [len(c.page_content) for c in chunks]
    if lengths:
        print(f"  分块长度统计: 最短={min(lengths)}, 最长={max(lengths)}, "
              f"平均={sum(lengths)//len(lengths)}")

    return chunks


if __name__ == "__main__":
    from parse import load_documents

    docs = load_documents("./docs")
    print("\n" + "=" * 60)
    print("测试递归分割策略:")
    print("=" * 60)
    chunks = chunk_documents(docs, strategy="recursive", chunk_size=300, chunk_overlap=50)
    for c in chunks[:3]:
        print(f"\n[Chunk {c.metadata['chunk_index']}] ({len(c.page_content)} chars)")
        print(c.page_content[:150] + "...")

    print("\n" + "=" * 60)
    print("测试问答对分块策略:")
    print("=" * 60)
    chunks = chunk_documents(docs, strategy="qa_pair")
    for c in chunks[:3]:
        print(f"\n[Chunk {c.metadata['chunk_index']}] 章节: {c.metadata.get('chapter', 'N/A')}")
        print(c.page_content[:150] + "...")
