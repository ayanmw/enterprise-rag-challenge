# RAG 系统设计文档

## Why — 为什么构建这个 RAG

**Enterprise RAG Challenge** 是一个竞赛：给定 100 份年度财报 PDF，回答 100 道结构化问题（数字、名称、布尔值），并引用来源页码。评分 = 答案准确度 + 引用准确度。约 45% 的问题答案为 "N/A"（信息不存在），这是检测幻觉的关键。

传统 RAG 直接用向量检索，存在两个问题：
1. **关键词不匹配** — 查询 "Cash flow from operations" 与文档中 "Operating Cash Flows" 语义相同但词不同，纯向量可能漏检
2. **召回过多噪声** — 初始召回 10-20 个 chunk，但只有 1-2 个真正相关，LLM 被噪声干扰

本系统通过 **多查询扩展 + 混合检索 + 重排序 + 缓存** 四层优化，在保证准确度的同时减少 API 调用成本。

## What — 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        构建索引阶段 (index)                        │
│                                                                 │
│  100 PDFs ─→ PyPDF2/Docling ─→ 分块 ─→ DashScope 嵌入 ─→ FAISS   │
│                          │                              │       │
│                          ▼                              ▼       │
│              chunk_cache/{sha1}.json             artifacts/      │
│              (JSON 缓存，避免重复解析和 API 调用)   faiss_index     │
│                                                   bm25_index.json│
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                      问答阶段 (answer / pipeline)                 │
│                                                                 │
│  问题 ─→ [1] 多查询扩展 ─→ [2] 混合检索 ─→ [3] 重排序 ─→ [4] LLM   │
│         ↑ deepseek-v3         ↑ BM25+FAISS     ↑ BGE-reranker   │
│         (API)                 (本地+API)       (本地)          │
│                                                                  │
│  输出: {value, references: [{pdf_sha1, page_index}]}              │
│                                                                  │
│  ─→ 提交 JSON ─→ 自评估 (对比 answers.json)                       │
└─────────────────────────────────────────────────────────────────┘
```

## How — 技术细节

### 1. PDF 解析 + 缓存

| 解析器 | 安装 | 优点 | 缺点 |
|--------|------|------|------|
| PyPDF2 | `pip install PyPDF2` | 轻量，纯 Python | 不处理表格布局 |
| Docling | `pip install docling` | 保留表格结构，布局分析 | 较重，启动慢 |

**缓存策略：** 每份 PDF 解析后的 chunk 保存到 `rag/artifacts/chunk_cache/{sha1}.json`。重建索引时自动读取缓存，不再重新解析和调用嵌入 API，避免浪费 token。

### 2. 文本分块

- 算法：`RecursiveCharacterTextSplitter`
- 块大小：1000 字符，重叠 200 字符
- 分隔符优先级：`\n\n` → `\n` → `. ` → ` ` → 逐字
- 每块保留：`pdf_sha1`（来源文件）、`page_index`（0-based 页码）、`chunk_index`

### Token 消耗详解

系统运行涉及外部 API 调用的步骤，都会消耗 DashScope 的 token。控制台输出会用标签标注：

| 步骤 | 标签 | 消耗 API token？ | 调用什么 | 说明 |
|------|------|:-:|------|------|
| PDF 解析 | `【本地】` | ❌ | 无 | PyPDF2/Docling 纯本地运行，首次解析后缓存到 `chunk_cache/`，重建索引时直接读缓存 |
| 文本分块 | `【本地】` | ❌ | 无 | RecursiveCharacterTextSplitter 本地运行 |
| 向量嵌入（构建索引） | `【调用 API】` | ✅ | DashScope `text-embedding-v1` | 将每个 chunk 转为 1536 维向量。**embedding 结果缓存到 `embedding_cache/`**，相同文本不会重复请求 API。约 150,000 个 chunk / 500 条每批 ≈ 300 次 API 调用（首次），重建索引时缓存命中后 ≈ 0 次 |
| BM25 索引构建 | `【本地】` | ❌ | 无 | Python 本地分词，构建倒排索引 |
| 多查询扩展 | `【调用 LLM】` | ✅ | deepseek-v3 | 每个问题生成 3 个查询变体，约 100 次 LLM 调用 |
| 查询嵌入（检索时） | `【API: 查询嵌入】` | ✅ | DashScope `text-embedding-v1` | 每个查询变体需嵌入，100 题 × 4 变体 ≈ 400 次 |
| 重排序 | `【本地】` | ❌ | 无 | BGE-reranker-base 本地推理（需 GPU 加速，无 GPU 则 CPU） |
| 答案生成 | `【调用 LLM】` | ✅ | deepseek-v3 | 每个问题 1 次 LLM 调用，约 100 次 |
| 自评估 | `【本地】` | ❌ | 无 | 本地对比 `answers.json` 计算评分 |

**合计 token 消耗（100 PDF, 100 题）：**
- **Embedding token**：~150,000 chunks（构建索引，约 300 次调用）+ ~400 查询（回答问题，约 400 次调用）
- **LLM token**：~100 次查询扩展 + ~100 次答案生成 = ~200 次 deepseek-v3 调用

**节省 token 的方法：**
1. `--limit N` — 先用少量 PDF 验证 pipeline，缓存已建立后再扩展到全量
2. Chunk 缓存 — 已解析的 PDF 不会重新解析（`chunk_cache/`）
3. Embedding 缓存 — 相同文本的 embedding 向量缓存到 `embedding_cache/`，重建索引时如果 PDF 未变化则缓存全命中（`embedding_cache/`）
4. `--num-query-variations 0` — 关闭查询扩展可减少 100 次 LLM + ~300 次嵌入调用（但可能降低准确度）

## 使用指南

```
最终分数 = α × BM25_归一化 + (1-α) × 向量_归一化
```

- BM25：关键词精确匹配，用 `re.findall(r'[a-z0-9]+', text.lower())` 英文分词
- 向量：语义匹配，FAISS 索引
- α 默认 0.5（各占一半），可通过 `--hybrid-alpha` 调整

### 5. 多查询扩展（调用 LLM）

每个问题通过 deepseek-v3 生成 3 个语义等价的查询变体，扩大召回范围。

### 6. 重排序（本地）

- 模型：`BAAI/bge-reranker-base`（交叉编码器）
- 输入：(query, chunk) 对，输出相关性分数
- 初始召回 ~10-20 个 → 重排后保留 top-4

### 7. 答案生成（调用 LLM）

- 模型：deepseek-v3，temperature=0.0（确定性输出）
- 输出格式：JSON `{"value": ..., "references": [...]}`
- N/A 检测：如果上下文不相关，强制输出 "N/A"

### 8. 评分

复刻 `rank.py` 的评分逻辑：
- **val_score**: number 在 1% 内匹配，name/boolean 完全匹配，names 用 Jaccard
- **ref_score**: 从 1.0 开始，错引用 -0.1，缺引用池 -0.25
- **总分** = val_score + ref_score / 2.0

## 使用指南

### 环境准备

```bash
# 1. 激活虚拟环境
source "D:/aaaaaaaaaaaa-ai/11-项目实战：企业知识库/Scripts/activate"

# 2. 安装依赖
pip install -r requirements.txt

# 3. 设置环境变量
export DASHSCOPE_API_KEY="sk-xxxxxxxxxxxxxxxxxxxxxxxx"
# Windows PowerShell:
# $env:DASHSCOPE_API_KEY="sk-xxxxxxxxxxxxxxxxxxxxxxxx"
```

### 分步使用

#### Step 1: 构建索引

```bash
# 先用 3 个 PDF 验证 pipeline
python -m rag.cli index --limit 3

# 扩展到 10 个
python -m rag.cli index --limit 10

# 全量构建（之前解析过的 PDF 从缓存读取，不消耗 API token）
python -m rag.cli index

# 强制重新解析所有 PDF（会重新消耗 token）
python -m rag.cli index --force

# 使用 Docling 解析器
python -m rag.cli index --parser docling
```

**各步骤说明：**
- PDF 解析 → 【本地】不消耗 token
- 向量嵌入 → 【调用 API】消耗 DashScope embedding token
- BM25 构建 → 【本地】不消耗 token

#### Step 2: 回答问题

```bash
python -m rag.cli answer --output rag/artifacts/submission.json
```

**每道题经过 4 步：**
1. 查询扩展 → 【调用 LLM】消耗 deepseek-v3 token
2. 混合检索 → 【API: 查询嵌入】消耗 embedding token
3. 重排序 → 【本地】BGE 模型本地推理
4. 生成答案 → 【调用 LLM】消耗 deepseek-v3 token

#### Step 3: 自评估

```bash
python -m rag.cli evaluate --submission rag/artifacts/submission.json
```

### 一键运行

```bash
# 用 3 个 PDF 跑通全流程
python -m rag.cli pipeline --limit 3

# 全量运行
python -m rag.cli pipeline

# 强制重建索引 + 全量问答
python -m rag.cli pipeline --force
```

### 参数调优

```bash
# 调整混合检索权重（alpha=0.7 偏向 BM25 关键词匹配）
python -m rag.cli answer --hybrid-alpha 0.7

# 增加初始召回数量
python -m rag.cli answer --retrieval-top-k 20

# 增加查询变体数量
python -m rag.cli answer --num-query-variations 5

# 调整重排后保留数量
python -m rag.cli answer --reranker-top-k 6
```

### 日志

程序运行时会自动生成 `rag.debug.log`，包含：
- 时间戳、日志级别、模块名、文件名:行号
- 所有 API 调用、本地计算、错误堆栈
- 控制台只显示简洁的 [INFO] 级别输出

```bash
# 查看完整日志
tail -f rag.debug.log

# 只看错误
grep ERROR rag.debug.log
```

## 成本估算（100 份 PDF, 100 个问题）

| 操作 | 调用次数 | 说明 |
|------|---------|------|
| PDF 解析 | 1 次/PDF（首次） | 之后从缓存读取 |
| 向量嵌入 | ~150,000 chunks / 500 = ~300 批 | 约 300 次 API 调用 |
| 查询扩展 | 100 个问题 × 1 次 LLM | ~100 次 |
| 查询嵌入 | 100 个问题 × 4 查询 × 1 | ~400 次 |
| 答案生成 | 100 次 LLM | ~100 次 |

## 文件结构

```
rag/
  __init__.py
  cli.py              # Click CLI：index, answer, evaluate, preview, pipeline
  config.py           # RagConfig 配置（API Key, 模型, 参数）
  logging.py          # 双输出日志（控制台简洁 + 文件详细）
  models.py           # Pydantic 数据模型
  util.py             # 工具函数（计时器）
  pdf_parser/         # PDF 解析（PyPDF2 / Docling）
  embedding/          # DashScope 嵌入 + FAISS 索引
  retrieval/          # BM25 + 混合检索 + BGE 重排序
  query_expansion/    # LLM 多查询扩展
  answering/          # LLM 答案生成
  evaluation/         # 自评估（复刻 rank.py）
  submission/         # 提交文件生成
  index/              # 索引构建流水线
  artifacts/          # 运行时输出（索引、缓存、提交文件）
```
