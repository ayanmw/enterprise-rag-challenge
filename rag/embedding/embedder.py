import hashlib
import json
from pathlib import Path
from typing import List

from langchain_community.embeddings import DashScopeEmbeddings

from rag.config import RagConfig
from rag.logging import get_logger


log = get_logger("embedder")


class EmbeddingService:
    """封装 DashScope 嵌入模型，支持 embedding 结果缓存

    缓存策略：
    - 每个 chunk 的 embedding 向量缓存到 artifacts/embedding_cache/{text_sha1}.json
    - 缓存键 = chunk 文本的 SHA1 哈希，相同文本不会重复请求 API
    - 重建索引时如果 chunk 文本未变化，直接读取缓存跳过 API 调用
    """

    def __init__(self, config: RagConfig, use_cache: bool = True):
        self.config = config
        self._embeddings = DashScopeEmbeddings(
            model=config.embedding_model,
            dashscope_api_key=config.dashscope_api_key,
        )
        self._use_cache = use_cache
        self._cache_dir = config.artifacts_dir / "embedding_cache"
        if use_cache:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_hits = 0
        self._cache_misses = 0

    def _text_hash(self, text: str) -> str:
        """文本内容的 SHA1 哈希，作为缓存文件名"""
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _load_cached(self, text: str) -> List[float] | None:
        """从缓存加载 embedding 向量"""
        path = self._cache_dir / f"{self._text_hash(text)}.json"
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
        return None

    def _save_cached(self, text: str, embedding: List[float]) -> None:
        """保存 embedding 向量到缓存"""
        path = self._cache_dir / f"{self._text_hash(text)}.json"
        with open(path, "w") as f:
            json.dump(embedding, f)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文本（带缓存）"""
        if not self._use_cache:
            batch_size = 256
            all_embeddings: List[List[float]] = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                embs = self._embeddings.embed_documents(batch)
                all_embeddings.extend(embs)
            return all_embeddings

        all_embeddings: List[List[float]] = []
        miss_indices: List[tuple] = []

        # 先检查缓存，收集未命中的文本
        for i, text in enumerate(texts):
            cached = self._load_cached(text)
            if cached is not None:
                all_embeddings.append(cached)
                self._cache_hits += 1
            else:
                all_embeddings.append(None)  # 占位
                miss_indices.append((i, text))

        # 批量请求未命中的文本（分批 256）
        if miss_indices:
            batch_size = 256
            for start in range(0, len(miss_indices), batch_size):
                batch = [text for _, text in miss_indices[start : start + batch_size]]
                embs = self._embeddings.embed_documents(batch)
                for j, (orig_idx, text) in enumerate(miss_indices[start : start + batch_size]):
                    all_embeddings[orig_idx] = embs[j]
                    self._save_cached(text, embs[j])
                    self._cache_misses += 1

        log.info("Embedding 缓存: 命中 %d, 未命中 %d (总计 %d)",
                 self._cache_hits, self._cache_misses, len(texts))
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """嵌入单个查询（带缓存）"""
        if self._use_cache:
            cached = self._load_cached(text)
            if cached is not None:
                return cached
        emb = self._embeddings.embed_query(text)
        if self._use_cache:
            self._save_cached(text, emb)
        return emb

    @property
    def dimension(self) -> int:
        """返回嵌入维度（text-embedding-v1 为 1536）"""
        sample = self.embed_query("test")
        return len(sample)

    @property
    def _embed(self):
        """原始 DashScopeEmbeddings 对象（用于 FAISS.from_texts）"""
        return self._embeddings
