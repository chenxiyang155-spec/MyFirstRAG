"""
==============================================================================
RAG 知识库问答系统 - 文档解析模块 (Document Parser)
==============================================================================

【核心知识点：文档解析】
文档解析是 RAG 流水线的第一步，目标是将各种格式的非结构化文档转换为
统一的纯文本格式，供后续分块和向量化处理。

关键挑战：
1. 格式多样性：PDF、Word、TXT、Markdown、HTML 等格式各有特点
2. 结构信息保留：标题层级、段落分割、表格结构等元信息对检索很重要
3. 噪音过滤：页眉页脚、水印、页码等无关信息需要过滤
4. 元数据提取：文件名、页码、章节标题等元数据有助于后续检索和引用定位

设计原则：
- 每种格式对应一个解析器，职责单一
- 解析结果统一为 langchain Document 对象（text + metadata）
- metadata 中保存来源信息，便于回答时标注引用出处
==============================================================================
"""

import os
import hashlib
from pathlib import Path
from typing import List

from langchain_core.documents import Document


# ==============================================================================
# 【知识点：TXT 文档解析】
# 纯文本文件解析最简单，但仍需注意：
# 1. 编码问题：中文文档可能是 GBK/GB2312 编码
# 2. 空行处理：连续空行通常表示段落分割
# 3. 元数据附加：记录来源文件名和修改时间
# ==============================================================================

def parse_txt(file_path: str) -> List[Document]:
    """
    解析 TXT 文件。

    策略：
    - 尝试 UTF-8 编码，失败则回退到 GBK
    - 保留原始段落结构（以空行分隔的段落）
    - 附加元数据：文件名、文件路径、文件哈希（用于增量更新判断）
    """
    path = Path(file_path)

    # 尝试多种编码读取（中文环境常见问题）
    content = None
    for encoding in ["utf-8", "gbk", "gb2312", "latin-1"]:
        try:
            content = path.read_text(encoding=encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue

    if content is None:
        raise ValueError(f"无法解码文件: {file_path}")

    # 计算文件内容哈希，用于增量更新时判断文件是否变化
    file_hash = hashlib.md5(content.encode("utf-8")).hexdigest()

    # 构建 Document 对象，metadata 包含溯源信息
    doc = Document(
        page_content=content,
        metadata={
            "source": str(path.name),
            "file_path": str(path.absolute()),
            "file_hash": file_hash,  # 增量更新的核心判据
            "file_type": "txt",
        },
    )
    return [doc]


# ==============================================================================
# 【知识点：PDF 文档解析】
# PDF 是最常见但也最复杂的文档格式：
# 1. 文本提取：PDF 中文字可能是矢量文本或扫描图片（OCR 场景）
# 2. 页面结构：每页独立，需要按页拆分以记录页码信息
# 3. 布局问题：多列排版、页眉页脚会干扰文本连续性
# 4. 表格处理：简单解析器通常无法正确处理表格
#
# 这里使用 pypdf 库，适用于矢量文本 PDF（非扫描件）
# 如需 OCR 功能，可扩展使用 pytesseract 或 surya-ocr
# ==============================================================================

def parse_pdf(file_path: str) -> List[Document]:
    """
    解析 PDF 文件，按页拆分为多个 Document。

    为什么按页拆分？
    - 页码是重要的引用定位信息
    - 每页内容量适中，便于后续分块处理
    - 用户可以根据页码快速找到原文
    """
    from pypdf import PdfReader

    path = Path(file_path)
    reader = PdfReader(str(path))

    # 计算文件哈希
    file_bytes = path.read_bytes()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    documents = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text or not text.strip():
            continue  # 跳过空白页

        doc = Document(
            page_content=text.strip(),
            metadata={
                "source": str(path.name),
                "file_path": str(path.absolute()),
                "file_hash": file_hash,
                "file_type": "pdf",
                "page": page_num,  # 页码信息用于引用定位
                "total_pages": len(reader.pages),
            },
        )
        documents.append(doc)

    return documents


# ==============================================================================
# 【知识点：Word 文档解析】
# .docx 文件是 XML 压缩包，python-docx 可以提取：
# 1. 段落文本和段落样式（标题级别）
# 2. 表格内容
# 3. 列表项
#
# 利用段落样式（Heading 1/2/3）可以识别文档结构层级，
# 这对于按章节分块非常有价值。
# ==============================================================================

def parse_docx(file_path: str) -> List[Document]:
    """
    解析 Word (.docx) 文件。

    策略：提取所有段落，利用段落样式识别标题层级，
    将标题信息记录到 metadata 中。
    """
    from docx import Document as DocxDocument

    path = Path(file_path)
    docx_doc = DocxDocument(str(path))

    file_bytes = path.read_bytes()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    # 提取全文内容，保留段落换行
    paragraphs = []
    current_heading = ""
    for para in docx_doc.paragraphs:
        if para.style.name.startswith("Heading"):
            current_heading = para.text
        if para.text.strip():
            paragraphs.append(para.text)

    content = "\n".join(paragraphs)

    doc = Document(
        page_content=content,
        metadata={
            "source": str(path.name),
            "file_path": str(path.absolute()),
            "file_hash": file_hash,
            "file_type": "docx",
        },
    )
    return [doc]


# ==============================================================================
# 【知识点：统一文档加载器】
# 设计模式：工厂模式 + 策略模式
# 根据文件后缀自动选择对应的解析器，对外提供统一接口。
# 这样新增格式只需添加一个解析函数和注册映射即可。
# ==============================================================================

# 解析器注册表：后缀 → 解析函数
PARSER_REGISTRY = {
    ".txt": parse_txt,
    ".pdf": parse_pdf,
    ".docx": parse_docx,
}


def load_documents(docs_dir: str) -> List[Document]:
    """
    加载指定目录下所有支持格式的文档。

    Args:
        docs_dir: 文档目录路径

    Returns:
        解析后的 Document 列表

    【知识点：批量文档加载】
    遍历目录中所有文件，根据扩展名选择合适的解析器。
    跳过不支持的格式并打印警告，保证流水线不中断。
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"文档目录不存在: {docs_dir}")

    all_documents = []

    for file_path in sorted(docs_path.iterdir()):
        if file_path.is_dir():
            continue

        suffix = file_path.suffix.lower()
        parser = PARSER_REGISTRY.get(suffix)

        if parser is None:
            print(f"  [跳过] 不支持的格式: {file_path.name}")
            continue

        try:
            docs = parser(str(file_path))
            all_documents.extend(docs)
            print(f"  [完成] {file_path.name} → {len(docs)} 个文档片段")
        except Exception as e:
            print(f"  [错误] {file_path.name}: {e}")

    print(f"\n共加载 {len(all_documents)} 个文档片段")
    return all_documents


if __name__ == "__main__":
    # 测试文档解析
    docs = load_documents("./docs")
    for doc in docs[:2]:
        print(f"\n--- {doc.metadata['source']} ---")
        print(doc.page_content[:200] + "...")
