# RAG 法律知识库问答系统

一个完整的 RAG (Retrieval-Augmented Generation) 知识库问答系统，
以法律常识问答为场景，涵盖 RAG 系统的核心知识点。

## 项目结构

```
RAG/
├── docs/                   # 原始知识文档目录
│   ├── labor_law.txt       # 劳动法FAQ
│   └── civil_law.txt       # 民法典FAQ
├── vectorstore/            # 向量数据库持久化目录
├── configs/
│   └── config.ini          # 系统配置文件
├── parse.py                # 文档解析模块（知识点：多格式文档解析）
├── chunking.py             # 文本分块模块（知识点：分块策略）
├── retrieval.py            # 向量检索模块（知识点：向量检索）
├── optimization.py         # 召回优化模块（知识点：召回优化）
├── incremental.py          # 增量更新模块（知识点：增量更新）
├── main.py                 # 主流水线（串联所有模块）
├── requirements.txt        # 项目依赖
└── README.md               # 本文件
```

## 核心知识点

| 模块 | 知识点 | 说明 |
|------|--------|------|
| parse.py | 文档解析 | TXT/PDF/Word 多格式解析，编码处理，元数据提取 |
| chunking.py | 分块策略 | 递归分割、QA对分块、上下文增强分块 |
| retrieval.py | 向量检索 | Embedding原理、Chroma使用、MMR检索、相似度阈值 |
| optimization.py | 召回优化 | Query改写、HyDE、多路召回、RRF融合、Query分解 |
| incremental.py | 增量更新 | 文件哈希检测、索引状态管理、精确删除与添加 |

## 快速开始

### 1. 安装依赖
```bash
cd RAG
pip install -r requirements.txt
```

### 2. 配置环境变量
在项目根目录创建 `.env` 文件：
```
OPENAI_API_KEY=sk-your-key-here
```

### 3. 构建知识库
```bash
python main.py build
```

### 4. 交互式问答
```bash
python main.py
```

### 5. 增量更新（添加新文档后执行）
```bash
python main.py update
```

## 学习路线

建议按以下顺序阅读代码：
1. `parse.py` - 理解文档如何被加载和解析
2. `chunking.py` - 理解分块策略的选择和权衡
3. `retrieval.py` - 理解向量化和检索的原理
4. `optimization.py` - 学习高级召回优化技术
5. `incremental.py` - 理解生产环境中的增量更新需求
6. `main.py` - 看各模块如何串联成完整系统

## 配置说明

所有可调参数集中在 `configs/config.ini`，可以通过修改配置
体验不同策略的效果差异。
