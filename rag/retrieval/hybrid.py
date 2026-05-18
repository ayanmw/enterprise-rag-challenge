from typing import List

from langchain_core.documents import Document

from rag.config import RagConfig
from rag.embedding.embedder import EmbeddingService
from rag.embedding.vector_store import FaissVectorStore
from rag.models import Chunk, RetrievalResult
from rag.retrieval.bm25 import BM25Retriever


class HybridRetriever:
    """混合检索器：BM25 (关键词匹配) + 向量搜索 (语义匹配)"""

    def __init__(
        self,
        vector_store: FaissVectorStore,
        bm25: BM25Retriever,
        alpha: float = 0.5,
    ):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.alpha = alpha  # BM25 权重，向量权重为 1-alpha

    def search(
        self, query: str, embedder: EmbeddingService, top_k: int
    ) -> List[RetrievalResult]:
        """执行混合检索，返回融合排序后的结果"""
        chunk_list = self.vector_store.all_chunks
        n = len(chunk_list)
        if n == 0:
            return []

        # BM25 分数（归一化到 [0, 1]）
        bm25_scores = self.bm25.get_all_scores(query)
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
        bm25_norm = [s / max_bm25 for s in bm25_scores]

        # 向量分数（获取更多结果用于融合）
        vector_results = self.vector_store.search_with_score_raw(query, embedder, top_k=n)
        vector_scores_map: dict[int, float] = {}
        # 距离 → 分数转换
        distances = [d for _, d in vector_results]
        max_dist = max(distances) if distances else 1.0
        for chunk, dist in vector_results:
            idx = self._find_index(chunk, chunk_list)
            if idx is not None:
                vector_scores_map[idx] = 1 - (dist / max_dist) if max_dist > 0 else 0.0

        # 融合分数
        hybrid_scores: list[tuple[int, float]] = []
        for i in range(n):
            vs = vector_scores_map.get(i, 0.0)
            bs = bm25_norm[i]
            combined = self.alpha * bs + (1 - self.alpha) * vs
            hybrid_scores.append((i, combined))

        # 按分数降序取 top_k
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in hybrid_scores[:top_k]:
            results.append(
                RetrievalResult(
                    chunk=chunk_list[idx],
                    score=score,
                )
            )
        return results

    @staticmethod
    def _find_index(target: Chunk, chunk_list: List[Chunk]) -> int | None:
        """找到 Chunk 在列表中的索引"""
        for i, c in enumerate(chunk_list):
            if (
                c.pdf_sha1 == target.pdf_sha1
                and c.page_index == target.page_index
                and c.chunk_index == target.chunk_index
            ):
                return i
        return None
