import os
from typing import List

from langchain_community.embeddings import DashScopeEmbeddings

from rag.config import RagConfig


class EmbeddingService:
    """封装 DashScope 嵌入模型"""

    def __init__(self, config: RagConfig):
        self._embeddings = DashScopeEmbeddings(
            model=config.embedding_model,
            dashscope_api_key=config.dashscope_api_key,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文本"""
        # DashScope 有单次请求限制，分批发送
        batch_size = 256
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embs = self._embeddings.embed_documents(batch)
            all_embeddings.extend(embs)
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """嵌入单个查询"""
        return self._embeddings.embed_query(text)

    @property
    def dimension(self) -> int:
        """返回嵌入维度（text-embedding-v1 为 1536）"""
        # 用空字符串探测维度
        sample = self.embed_query("test")
        return len(sample)

    @property
    def _embed(self):
        """原始 DashScopeEmbeddings 对象（用于 FAISS.from_texts）"""
        return self._embeddings
