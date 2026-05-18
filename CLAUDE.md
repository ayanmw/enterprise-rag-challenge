# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the **Enterprise RAG Challenge** repository — a competition framework for benchmarking RAG systems' accuracy in answering business questions over annual report PDFs. Licensed Apache 2.0 by TIMETOACT Austria.

The competition runs in rounds (Round 1: Sept 2024, Round 2: Feb 2025). Each round:
1. A verifiable random seed is generated via the Drand decentralized randomness API (`gen_seed.py`)
2. A subset of annual report PDFs is selected from `round2/dataset.json` using that seed
3. Questions are deterministically generated from the selected subset
4. Participants submit answers, which are scored against manually curated ground truth

## Repository Structure

- **`main.py`** — Question generator CLI (Click-based). Two commands:
  - `step1` — Samples N PDFs from `round2/dataset.json` using a deterministic RNG (LCG), outputs `subset.csv` and `subset.json`
  - `step2` — Generates N questions from a subset CSV, outputs `questions.json`
  - Uses a custom `DeterministicRNG` class (not Python's `random`) for reproducibility
  - Question generators: `ask_fin_metric`, `ask_industry_metric`, `ask_about_leadership_changes`, `ask_metadata_boolean`, `ask_layoffs`, `ask_about_product_launches`, `ask_about_compensation`, `ask_latest_merger_entity`, `ask_indicator_compare`
  - Question types: `number`, `name`, `names`, `boolean`. Answers allow `"N/A"` for missing info.

- **`gen_seed.py`** — Polls `https://api.drand.sh/public/latest` for a new randomness round, converts hex randomness to a decimal seed string.

- **`rank.py`** — Loads all submissions from `round2/submissions/*.json`, scores each against `round2/answers.json`, renders a ranking table via Rich, and saves `round2/ranking.csv`.
  - Scoring: `score = val_score + ref_score / 2.0`
  - Value scoring: exact match for name/boolean, within 1% for numbers, Jaccard for names
  - Reference scoring: starts at 1.0, penalized -0.1 per wrong ref, -0.25 per missing proof pool

- **`round2/dataset.json`** — Full catalog of annual reports with metadata (company name, industry, boolean feature flags like `has_layoffs`, `has_esg_initiatives`, currency distribution, SHA1 hashes)

- **`round2/answers.json`** — Manually curated ground truth in `CanonicFile` format: each question maps to possible answers and reference pools (SHA1:page pairs)

- **`round2/submissions/`** — JSON submissions from competition teams

- **`round1/`** — Previous round with its own `rank.py`, `gen_seed.py`, PDFs, questions, and submissions

## RAG System (`rag/` package)

Complete RAG pipeline implemented as a Python package with CLI (`python -m rag.cli`).

**Pipeline:** PDF → 解析(PyPDF2/Docling) → 分块 → 向量化(DashScope) → FAISS+BM25 → 混合检索 → Rerank(BGE) → LLM回答

**Module layout:**
- `rag/models.py` — Shared Pydantic models (Chunk, StructuredAnswer, RetrievalResult, etc.)
- `rag/config.py` — RagConfig via pydantic-settings (API key, models, chunk params, retrieval params)
- `rag/cli.py` — Click CLI: `index`, `answer`, `evaluate`, `preview`, `pipeline`
- `rag/pdf_parser/` — PDF parsing: base.py (abstract), pypdf2_parser.py, docling_parser.py
- `rag/embedding/` — embedder.py (DashScope), vector_store.py (FAISS + chunk metadata)
- `rag/retrieval/` — bm25.py (regex English tokenizer), hybrid.py (BM25+Vector fusion), reranker.py (BGE)
- `rag/query_expansion/` — expander.py (LLM-based multi-query)
- `rag/answering/` — answerer.py (LLM answer generation with N/A detection)
- `rag/evaluation/` — evaluator.py (replicates `rank.py` scoring logic)
- `rag/submission/` — generator.py (outputs AnswerSubmission JSON)
- `rag/index/` — indexer.py (orchestrates: PDF → chunks → FAISS + BM25)

**Key commands:**
```bash
python -m rag.cli index --parser pypdf2    # 构建索引
python -m rag.cli answer --output sub.json  # 回答问题
python -m rag.cli evaluate --submission sub.json  # 自评估
python -m rag.cli pipeline                  # 一键运行
```

**Design decisions:**
- PDF SHA1 derived from filename (PDFs are SHA1-named)
- `page_index` is 0-based to match `rank.py`'s SourceReference
- BM25 uses `re.findall(r'[a-z0-9]+', text.lower())` for English (not jieba)
- N/A detection is critical — 45% of ground truth answers are "N/A"
- TSP signature skipped for dev; uses `sha256(answers_json)[:8]`

## Dependencies

Challenge framework (root): `click`, `pydantic`, `pandas`, `rich`, `requests`
RAG system (`requirements.txt`): `click`, `pydantic`, `pydantic-settings`, `PyPDF2`, `docling`, `faiss-cpu`, `rank_bm25`, `transformers`, `torch`, `sentence-transformers`, `dashscope`, `pandas`

**Required env var:** `DASHSCOPE_API_KEY` — Alibaba DashScope API key for LLM and embeddings
