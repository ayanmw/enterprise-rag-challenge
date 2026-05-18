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

Complete RAG pipeline implemented as a Python package with CLI (`python -m rag.cli`). Chunk caching saves parsed chunks to `rag/artifacts/chunk_cache/{sha1}.json` to avoid re-parsing and wasting API tokens.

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
python -m rag.cli index --limit 3           # 用 3 个 PDF 快速验证
python -m rag.cli index                      # 构建全量索引（自动读取缓存）
python -m rag.cli answer --output sub.json   # 回答问题
python -m rag.cli evaluate --submission sub.json  # 自评估
python -m rag.cli pipeline --limit 3         # 一键运行（少量 PDF）
python -m rag.cli pipeline                   # 一键运行（全量）
```

**RAG Design decisions:**
- PDF SHA1 derived from filename (PDFs are SHA1-named)
- `page_index` is 0-based to match `rank.py`'s SourceReference
- BM25 uses `re.findall(r'[a-z0-9]+', text.lower())` for English (not jieba)
- N/A detection is critical — 45% of ground truth answers are "N/A"
- TSP signature skipped for dev; uses `sha256(answers_json)[:8]`

## Pydantic Models

Key schemas (defined in both `main.py` and `rank.py`):

- `Question(text, kind)` — generated question
- `Answer(question_text, kind, value, references)` — submission answer
- `SourceReference(pdf_sha1, page_index)` — citation to source PDF
- `AnswerSubmission(answers, team_email, submission_name, signature, file_name, time)` — full team submission
- `ReportEntry(letters, pages, meta, currency, sha1)` — dataset entry for one annual report
- `AnnualReportInfo` — metadata flags (industry, has_layoffs, has_esg_initiatives, etc.)

## Dependencies

Challenge framework (root): `click`, `pydantic`, `pandas`, `rich`, `requests`
RAG system (`requirements.txt`): `click`, `pydantic`, `pydantic-settings`, `PyPDF2`, `docling`, `faiss-cpu`, `rank_bm25`, `transformers`, `torch`, `sentence-transformers`, `dashscope`, `pandas`, `langchain-community`, `langchain-text-splitters`, `langchain-core`

**Required env var:** `DASHSCOPE_API_KEY` — Alibaba DashScope API key for LLM and embeddings

## Challenge Key Commands

```bash
# Generate a verifiable random seed from Drand
python gen_seed.py

# Step 1: Sample 20 PDFs from the dataset
python main.py step1 --seed=1836201229 --count=20

# Step 2: Generate 40 questions from the subset
python main.py step2 --seed=3031428637 --count=40 --subset=subset.csv

# Run the ranking against ground truth
python rank.py

# Test the deterministic RNG distribution
python main.py test_rng --limit=100 --count=100 --seed=42
```

## Important Design Details

- The `DeterministicRNG` uses LCG parameters `(a=1664525, c=1013904223, m=2^32)`. It is NOT cryptographically secure; it exists solely for cross-machine reproducibility.
- Questions intentionally include companies not in the PDF subset to detect hallucination. Correct answer is `"N/A"`.
- The `round2/dataset.json` entries have boolean feature flags that gate which question generators can target a given company (e.g., `ask_layoffs` only picks companies where `has_layoffs=True`).
- `rank.py` and `main.py` each define their own copy of `Answer`, `SourceReference`, `AnswerSubmission` — they are not shared modules.
