import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
from langchain_community.vectorstores import FAISS

from rag.config import RagConfig
from rag.embedding.embedder import EmbeddingService
from rag.models import Chunk


class FaissVectorStore:
    """FAISS 向量存储，附带 chunk 元数据管理"""

    def __init__(self, config: RagConfig):
        self.config = config
        self._index: Optional[FAISS] = None
        # id → Chunk 的映射
        self._chunk_meta: Dict[int, Chunk] = {}
        self._next_id: int = 0

    def add_chunks(self, chunks: List[Chunk], embedder: EmbeddingService) -> None:
        """将 Chunk 列表嵌入并加入 FAISS 索引"""
        texts = [c.text for c in chunks]
        metadatas = [
            {
                "pdf_sha1": c.pdf_sha1,
                "page_index": c.page_index,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]

        if self._index is None:
            self._index = FAISS.from_texts(
                texts, embedder._embed, metadatas=metadatas, ids=list(range(self._next_id, self._next_id + len(chunks)))
            )
        else:
            ids = list(range(self._next_id, self._next_id + len(chunks)))
            self._index.add_texts(texts, metadatas, ids=ids)

        # 保存元数据映射
        for i, c in enumerate(chunks):
            self._chunk_meta[self._next_id + i] = c

        self._next_id += len(chunks)

    def search(self, query: str, embedder: EmbeddingService, top_k: int) -> List[Tuple[Chunk, float]]:
        """按向量相似度搜索，返回 (Chunk, 距离) 列表"""
        if self._index is None:
            return []
        results = self._index.similarity_search_with_score(query, k=top_k)
        return [(self._find_chunk(doc), distance) for doc, distance in results]

    def search_with_score_raw(self, query: str, embedder: EmbeddingService, top_k: int) -> List[Tuple[Chunk, float]]:
        """搜索并返回原始距离（用于混合检索）"""
        return self.search(query, embedder, top_k)

    def save(self) -> None:
        """持久化 FAISS 索引和 chunk 元数据"""
        if self._index is None:
            return
        os.makedirs(str(self.config.faiss_index_path.parent), exist_ok=True)
        self._index.save_local(str(self.config.faiss_index_path))
        # 保存 chunk 元数据
        meta_dict = {
            str(k): v.model_dump() for k, v in self._chunk_meta.items()
        }
        with open(self.config.chunks_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_dict, f, ensure_ascii=False)

    def load(self, embedder: EmbeddingService) -> None:
        """从磁盘加载索引"""
        if not self.config.faiss_index_path.exists():
            raise FileNotFoundError(f"FAISS 索引不存在: {self.config.faiss_index_path}")
        self._index = FAISS.load_local(
            str(self.config.faiss_index_path),
            embedder._embed,
            allow_dangerous_deserialization=True,
        )
        # 加载 chunk 元数据
        if self.config.chunks_meta_path.exists():
            with open(self.config.chunks_meta_path, "r", encoding="utf-8") as f:
                meta_dict = json.load(f)
            self._chunk_meta = {
                int(k): Chunk.model_validate(v) for k, v in meta_dict.items()
            }
            self._next_id = max(self._chunk_meta.keys(), default=0) + 1

    @property
    def chunk_count(self) -> int:
        return len(self._chunk_meta)

    def _find_chunk(self, doc) -> Chunk:
        """从 langchain Document 中提取 Chunk"""
        meta = doc.metadata
        # 尝试从 _chunk_meta 中找完整对象
        for c in self._chunk_meta.values():
            if (
                c.pdf_sha1 == meta.get("pdf_sha1", "")
                and c.page_index == meta.get("page_index", -1)
                and c.chunk_index == meta.get("chunk_index", -1)
            ):
                return c
        # 降级：直接构建
        return Chunk(
            text=doc.page_content,
            pdf_sha1=meta.get("pdf_sha1", ""),
            page_index=meta.get("page_index", 0),
            chunk_index=meta.get("chunk_index", 0),
        )

    @property
    def all_chunks(self) -> List[Chunk]:
        """返回所有 chunk（用于 BM25 索引构建）"""
        return list(self._chunk_meta.values())
