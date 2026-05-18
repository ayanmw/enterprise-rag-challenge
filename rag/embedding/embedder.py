import hashlib
import json
from pathlib import Path
from typing import List

from langchain_community.embeddings import DashScopeEmbeddings

from rag.config import RagConfig
from rag.logging import get_logger


log = get_logger("embedder")


class EmbeddingService:
    """封装 DashScope 嵌入模型，支持 embedding 结果缓存和模型降级

    缓存策略：
    - 每个 chunk 的 embedding 向量缓存到 artifacts/embedding_cache/{text_sha1}.json
    - 缓存键 = chunk 文本的 SHA1 哈希，相同文本不会重复请求 API
    - 重建索引时如果 chunk 文本未变化，直接读取缓存跳过 API 调用

    模型降级：
    - 如果当前 embedding_model API 调用失败，自动尝试 fallback 模型
    - fallback 顺序: text-embedding-v1 → text-embedding-v2 → text-embedding-v3
    """

    _fallback_models = ["text-embedding-v2", "text-embedding-v3"]

    def __init__(self, config: RagConfig, use_cache: bool = True):
        self.config = config
        self._current_model = config.embedding_model
        self._embeddings = DashScopeEmbeddings(
            model=self._current_model,
            dashscope_api_key=config.dashscope_api_key,
        )
        self._fallback_queue = list(self._fallback_models)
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
        """批量嵌入文本（带缓存和模型降级）"""
        if not self._use_cache:
            batch_size = 256
            all_embeddings: List[List[float]] = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                embs = self._try_embed_documents(batch)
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
                embs = self._try_embed_documents(batch)
                for j, (orig_idx, text) in enumerate(miss_indices[start : start + batch_size]):
                    all_embeddings[orig_idx] = embs[j]
                    self._save_cached(text, embs[j])
                    self._cache_misses += 1

        log.info("Embedding 缓存: 命中 %d, 未命中 %d (总计 %d)",
                 self._cache_hits, self._cache_misses, len(texts))
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """嵌入单个查询（带缓存和模型降级）"""
        if self._use_cache:
            cached = self._load_cached(text)
            if cached is not None:
                return cached
        emb = self._try_embed_query(text)
        if self._use_cache:
            self._save_cached(text, emb)
        return emb

    def _try_embed_documents(self, batch: List[str]) -> List[List[float]]:
        """带模型降级的批量嵌入"""
        last_error = None
        models_to_try = [self._current_model] + [m for m in self._fallback_queue if m != self._current_model]
        for model in models_to_try:
            if model == self._current_model:
                try:
                    return self._embeddings.embed_documents(batch)
                except Exception as e:
                    last_error = e
                    continue
            try:
                log.warning("当前模型 %s 失败 (%s)，尝试降级到 %s",
                            self._current_model, last_error, model)
                self._current_model = model
                self._embeddings = DashScopeEmbeddings(
                    model=model,
                    dashscope_api_key=self.config.dashscope_api_key,
                )
                log.info("已切换到 embedding 模型: %s", model)
                return self._embeddings.embed_documents(batch)
            except Exception as e:
                last_error = e
                log.warning("模型 %s 也失败: %s", model, e)
                continue
        raise RuntimeError(f"所有 embedding 模型均失败，最后错误: {last_error}")

    def _try_embed_query(self, text: str) -> List[float]:
        """带模型降级的单个查询嵌入"""
        last_error = None
        models_to_try = [self._current_model] + [m for m in self._fallback_queue if m != self._current_model]
        for model in models_to_try:
            if model == self._current_model:
                try:
                    return self._embeddings.embed_query(text)
                except Exception as e:
                    last_error = e
                    continue
            try:
                log.warning("当前模型 %s 失败，尝试降级到 %s", self._current_model, model)
                self._current_model = model
                self._embeddings = DashScopeEmbeddings(
                    model=model,
                    dashscope_api_key=self.config.dashscope_api_key,
                )
                log.info("已切换到 embedding 模型: %s", model)
                return self._embeddings.embed_query(text)
            except Exception as e:
                last_error = e
                log.warning("模型 %s 也失败: %s", model, e)
                continue
        raise RuntimeError(f"所有 embedding 模型均失败，最后错误: {last_error}")

    @property
    def dimension(self) -> int:
        """返回嵌入维度（text-embedding-v1 为 1536）"""
        sample = self.embed_query("test")
        return len(sample)

    @property
    def _embed(self):
        """原始 DashScopeEmbeddings 对象（用于 FAISS.from_texts）"""
        return self._embeddings
