import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi

from rag.config import RagConfig
from rag.models import Chunk


class BM25Retriever:
    """BM25 检索器（英文分词，适用于英文年度财报）"""

    def __init__(self):
        self._bm25: Any = None
        self._chunks: List[Chunk] = []
        self._chunk_map: Dict[int, Chunk] = {}

    def index_chunks(self, chunks: List[Chunk]) -> None:
        """为所有 chunk 构建 BM25 索引"""
        self._chunks = chunks
        tokenized = [self._tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._chunk_map = {i: c for i, c in enumerate(chunks)}

    def search(self, query: str, top_k: int) -> List[Tuple[Chunk, float]]:
        """BM25 搜索，返回 (Chunk, 分数) 列表"""
        if self._bm25 is None:
            return []
        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self._chunk_map[i], scores[i]) for i in top_indices if scores[i] > 0]

    def get_all_scores(self, query: str) -> List[float]:
        """返回所有 chunk 的 BM25 分数"""
        if self._bm25 is None:
            return []
        query_tokens = self._tokenize(query)
        return list(self._bm25.get_scores(query_tokens))

    def save(self, config: RagConfig) -> None:
        """保存 BM25 索引（保存分词后的 chunk 列表）"""
        tokenized = [self._tokenize(c.text) for c in self._chunks]
        data = {
            "chunks": [c.model_dump() for c in self._chunks],
            "tokenized": tokenized,
        }
        with open(config.bm25_index_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, config: RagConfig) -> None:
        """从磁盘加载 BM25 索引"""
        if not config.bm25_index_path.exists():
            raise FileNotFoundError(f"BM25 索引不存在: {config.bm25_index_path}")
        with open(config.bm25_index_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._chunks = [Chunk.model_validate(c) for c in data["chunks"]]
        self._chunk_map = {i: c for i, c in enumerate(self._chunks)}
        self._bm25 = BM25Okapi(data["tokenized"])

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """英文分词：小写 + 提取单词"""
        return re.findall(r"[a-z0-9]+", text.lower())
