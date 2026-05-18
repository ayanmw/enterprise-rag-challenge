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


class IndexBuilder:
    """索引构建器：PDF → 解析 → 分块 → 嵌入 → FAISS + BM25 索引"""

    def __init__(self, config: RagConfig, parser: PdfParser):
        self.config = config
        self.parser = parser
        self.vector_store = FaissVectorStore(config)
        self.bm25 = BM25Retriever()

    def build(self) -> tuple[FaissVectorStore, BM25Retriever]:
        """构建完整索引"""
        pdf_paths = sorted(self.config.pdfs_dir.glob("*.pdf"))
        print(f"找到 {len(pdf_paths)} 个 PDF 文件")

        all_chunks: list[Chunk] = []
        for i, pdf_path in enumerate(pdf_paths):
            print(f"[{i + 1}/{len(pdf_paths)}] 解析: {pdf_path.name}")
            try:
                chunks = self.parser.parse(pdf_path)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"  警告: 解析失败 {pdf_path.name}: {e}")

        print(f"共提取 {len(all_chunks)} 个文本块")

        # 嵌入并构建 FAISS
        print("正在生成向量嵌入...")
        embedder = EmbeddingService(self.config)
        # 分批嵌入，避免内存溢出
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
