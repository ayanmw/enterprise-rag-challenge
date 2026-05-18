import json
import os
from pathlib import Path

from rag.config import RagConfig
from rag.embedding.embedder import EmbeddingService
from rag.embedding.vector_store import FaissVectorStore
from rag.models import Chunk
from rag.pdf_parser.base import PdfParser
from rag.pdf_parser.pypdf2_parser import PyPDF2Parser
from rag.pdf_parser.docling_parser import DoclingParser
from rag.retrieval.bm25 import BM25Retriever


# 每份 PDF 的 chunk 缓存目录
def _chunk_cache_dir(config: RagConfig) -> Path:
    d = config.artifacts_dir / "chunk_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_chunk_cache(sha1: str, chunks: list[Chunk], cache_dir: Path) -> None:
    path = cache_dir / f"{sha1}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in chunks], f, ensure_ascii=False)


def _load_chunk_cache(sha1: str, cache_dir: Path) -> list[Chunk] | None:
    path = cache_dir / f"{sha1}.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return [Chunk.model_validate(c) for c in json.load(f)]
    return None


def _indexed_sha1s(cache_dir: Path) -> set[str]:
    """返回已缓存的 PDF SHA1 集合"""
    return {p.stem for p in cache_dir.glob("*.json")}


class IndexBuilder:
    """索引构建器：PDF → 解析 → 分块 → 嵌入 → FAISS + BM25 索引

    缓存策略：
    - 每份 PDF 解析后的 chunk 独立缓存到 artifacts/chunk_cache/{sha1}.json
    - 重新构建索引时，直接从缓存读取 chunk，不再调用 PDF 解析和嵌入 API
    - 新增 --force 参数可强制重新解析
    """

    def __init__(self, config: RagConfig, parser: PdfParser):
        self.config = config
        self.parser = parser
        self.vector_store = FaissVectorStore(config)
        self.bm25 = BM25Retriever()

    def build(self, limit: int = 0, force: bool = False) -> tuple[FaissVectorStore, BM25Retriever]:
        """构建完整索引

        Args:
            limit: 限制处理的 PDF 数量（0=全部），用于快速调试
            force: 强制重新解析已有缓存的 PDF（跳过缓存）
        """
        cache_dir = _chunk_cache_dir(self.config)
        pdf_paths = sorted(self.config.pdfs_dir.glob("*.pdf"))
        if limit > 0:
            pdf_paths = pdf_paths[:limit]
        print(f"找到 {len(pdf_paths)} 个 PDF 文件" + (f" (limit={limit})" if limit > 0 else ""))

        already_indexed = _indexed_sha1s(cache_dir)
        new_count = 0
        cached_count = 0

        # 先解析/缓存所有 PDF 的 chunk
        all_chunks: list[Chunk] = []
        for i, pdf_path in enumerate(pdf_paths):
            sha1 = pdf_path.stem
            print(f"\n[{i + 1}/{len(pdf_paths)}] {pdf_path.name}")

            chunks: list[Chunk] | None = None

            # 优先从缓存加载
            if not force:
                cached = _load_chunk_cache(sha1, cache_dir)
                if cached:
                    chunks = cached
                    cached_count += 1
                    print(f"  从缓存加载 {len(cached)} 个 chunk")

            # 没有缓存则解析
            if chunks is None:
                try:
                    chunks = self.parser.parse(pdf_path)
                    _save_chunk_cache(sha1, chunks, cache_dir)
                    new_count += 1
                    print(f"  解析并缓存 {len(chunks)} 个 chunk")
                except Exception as e:
                    print(f"  警告: 解析失败 {pdf_path.name}: {e}")
                    continue

            all_chunks.extend(chunks)

        print(f"\n共 {len(all_chunks)} 个文本块 (新解析 {new_count} 份, 缓存命中 {cached_count} 份)")

        # 嵌入并构建 FAISS
        print("正在生成向量嵌入...")
        embedder = EmbeddingService(self.config)
        batch_size = 500
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i : i + batch_size]
            print(f"  嵌入批次 {i // batch_size + 1}/{(len(all_chunks) + batch_size - 1) // batch_size}")
            self.vector_store.add_chunks(batch, embedder)

        # 构建 BM25
        print("正在构建 BM25 索引...")
        self.bm25.index_chunks(all_chunks)

        # 持久化
        print("正在保存索引...")
        self.vector_store.save()
        self.bm25.save(self.config)

        print(f"索引构建完成: FAISS({self.vector_store.chunk_count} chunks), BM25({len(all_chunks)} chunks)")
        return self.vector_store, self.bm25

    def load(self) -> tuple[FaissVectorStore, BM25Retriever]:
        """从磁盘加载已有索引"""
        embedder = EmbeddingService(self.config)
        self.vector_store.load(embedder)
        self.bm25.load(self.config)
        print(f"已加载索引: FAISS({self.vector_store.chunk_count}), BM25({len(self.bm25._chunks)})")
        return self.vector_store, self.bm25


def get_parser(config: RagConfig) -> PdfParser:
    """根据配置创建 PDF 解析器"""
    if config.pdf_parser == "docling":
        return DoclingParser(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    return PyPDF2Parser(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
