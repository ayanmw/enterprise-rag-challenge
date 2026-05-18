import json
import os
import time
from pathlib import Path
from typing import List

from rag.config import RagConfig
from rag.embedding.embedder import EmbeddingService
from rag.embedding.vector_store import FaissVectorStore
from rag.logging import get_logger
from rag.models import Chunk
from rag.pdf_parser.base import PdfParser
from rag.pdf_parser.pypdf2_parser import PyPDF2Parser
from rag.pdf_parser.docling_parser import DoclingParser
from rag.retrieval.bm25 import BM25Retriever


log = get_logger("indexer")


def _chunk_cache_dir(config: RagConfig) -> Path:
    d = config.artifacts_dir / "chunk_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_chunk_cache(sha1: str, chunks: list[Chunk], cache_dir: Path) -> None:
    path = cache_dir / f"{sha1}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in chunks], f, ensure_ascii=False)
    log.debug("保存 chunk 缓存: %s (%d chunks)", path.name, len(chunks))


def _load_chunk_cache(sha1: str, cache_dir: Path) -> list[Chunk] | None:
    path = cache_dir / f"{sha1}.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return [Chunk.model_validate(c) for c in json.load(f)]
    return None


def _indexed_sha1s(cache_dir: Path) -> set[str]:
    return {p.stem for p in cache_dir.glob("*.json")}


class IndexBuilder:
    """索引构建器：PDF → 解析 → 分块 → 嵌入 → FAISS + BM25 索引

    缓存策略：
    - 每份 PDF 的 chunk 缓存到 artifacts/chunk_cache/{sha1}.json
    - 重建索引时直接读缓存，不重新解析和调用嵌入 API
    - --force 强制重新解析
    """

    def __init__(self, config: RagConfig, parser: PdfParser):
        self.config = config
        self.parser = parser
        self.vector_store = FaissVectorStore(config)
        self.bm25 = BM25Retriever()

    def build(self, limit: int = 0, force: bool = False) -> tuple[FaissVectorStore, BM25Retriever]:
        t0 = time.time()
        cache_dir = _chunk_cache_dir(self.config)
        pdf_paths = sorted(self.config.pdfs_dir.glob("*.pdf"))
        if limit > 0:
            pdf_paths = pdf_paths[:limit]

        log.info("开始构建索引: pdf_count=%d, limit=%d, force=%d", len(pdf_paths), limit, force)
        print(f"找到 {len(pdf_paths)} 个 PDF 文件" + (f" (limit={limit})" if limit > 0 else ""))

        new_count = 0
        cached_count = 0
        fail_count = 0
        all_chunks: list[Chunk] = []

        for i, pdf_path in enumerate(pdf_paths):
            sha1 = pdf_path.stem
            t_pdf = time.time()
            print(f"\n[{i + 1}/{len(pdf_paths)}] {pdf_path.name}")
            log.info("处理 PDF %d/%d: %s", i + 1, len(pdf_paths), pdf_path.name)

            chunks: list[Chunk] | None = None

            if not force:
                cached = _load_chunk_cache(sha1, cache_dir)
                if cached:
                    chunks = cached
                    cached_count += 1
                    print(f"  从缓存加载 {len(cached)} 个 chunk")
                    log.debug("缓存命中: %s (%d chunks)", sha1[:8], len(cached))

            if chunks is None:
                try:
                    log.info("[本地] 正在解析 PDF: %s (不消耗 API token)", pdf_path.name)
                    chunks = self.parser.parse(pdf_path)
                    _save_chunk_cache(sha1, chunks, cache_dir)
                    new_count += 1
                    elapsed = time.time() - t_pdf
                    print(f"  解析并缓存 {len(chunks)} 个 chunk ({elapsed:.1f}s)")
                except Exception as e:
                    print(f"  警告: 解析失败 {pdf_path.name}: {e}")
                    log.error("PDF 解析失败: %s - %s", pdf_path.name, e, exc_info=True)
                    fail_count += 1
                    continue

            all_chunks.extend(chunks)

        print(f"\n共 {len(all_chunks)} 个文本块 (新解析 {new_count} 份, 缓存命中 {cached_count} 份, 失败 {fail_count} 份)")
        log.info("解析完成: total=%d, new=%d, cached=%d, failed=%d", len(all_chunks), new_count, cached_count, fail_count)

        # 嵌入 — 调用 API，消耗 token（有 embedding 缓存，缓存命中时为【本地】）
        print("【调用 API / 本地缓存】正在生成向量嵌入...")
        log.info("[API] 正在调用 DashScope embedding (消耗 token)...")
        t_embed = time.time()
        embedder = EmbeddingService(self.config)
        batch_size = 500
        total_batches = (len(all_chunks) + batch_size - 1) // batch_size
        for i in range(0, len(all_chunks), batch_size):
            batch_num = i // batch_size + 1
            batch = all_chunks[i : i + batch_size]
            t0_b = time.time()
            self.vector_store.add_chunks(batch, embedder)
            elapsed_b = time.time() - t0_b
            done = min(batch_num * batch_size, len(all_chunks))
            hits = embedder._cache_hits
            misses = embedder._cache_misses
            print(f"  嵌入进度: [{batch_num}/{total_batches}] "
                  f"已处理 {done}/{len(all_chunks)} chunks "
                  f"(缓存命中 {hits}, 未命中 {misses}, {elapsed_b:.1f}s)")
            log.debug("嵌入批次 %d/%d: %d chunks, 命中 %d, 未命中 %d, %.1fs",
                      batch_num, total_batches, len(batch), hits, misses, elapsed_b)
        t_embed_total = time.time() - t_embed
        total_cached = embedder._cache_hits
        total_missed = embedder._cache_misses
        saved = total_cached * 100  # 估算节省的 token
        print(f"  嵌入完成 ({t_embed_total:.1f}s) — "
              f"缓存命中 {total_cached}, API 调用 {total_missed}, "
              f"节省约 {saved:,} token")
        log.info("[API] 嵌入完成, 总耗时 %.1fs, 缓存命中 %d, 未命中 %d",
                 t_embed_total, total_cached, total_missed)

        # BM25 — 本地
        print("【本地】正在构建 BM25 索引...")
        log.info("[本地] 构建 BM25 索引...")
        t_bm25 = time.time()
        self.bm25.index_chunks(all_chunks)
        log.info("[本地] BM25 完成, %.1fs", time.time() - t_bm25)

        # 持久化
        print("正在保存索引...")
        log.info("[本地] 保存索引到磁盘...")
        t_save = time.time()
        self.vector_store.save()
        self.bm25.save(self.config)
        log.info("[本地] 索引已保存, %.1fs", time.time() - t_save)

        total = time.time() - t0
        print(f"索引构建完成: FAISS({self.vector_store.chunk_count} chunks), BM25({len(all_chunks)} chunks), 总耗时 {total:.1f}s")
        log.info("构建完成: faiss=%d, bm25=%d, 总耗时 %.1fs", self.vector_store.chunk_count, len(all_chunks), total)
        return self.vector_store, self.bm25

    def load(self) -> tuple[FaissVectorStore, BM25Retriever]:
        t0 = time.time()
        log.info("从磁盘加载索引...")
        embedder = EmbeddingService(self.config)
        self.vector_store.load(embedder)
        self.bm25.load(self.config)
        log.info("索引已加载: FAISS(%d), BM25(%d), %.1fs", self.vector_store.chunk_count, len(self.bm25._chunks), time.time() - t0)
        print(f"已加载索引: FAISS({self.vector_store.chunk_count}), BM25({len(self.bm25._chunks)}), 耗时 {time.time() - t0:.1f}s")
        return self.vector_store, self.bm25


def get_parser(config: RagConfig) -> PdfParser:
    if config.pdf_parser == "docling":
        return DoclingParser(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    return PyPDF2Parser(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
