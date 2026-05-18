import os
from pathlib import Path
from typing import Any, List, Optional

import torch
from langchain_core.documents import Document
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rag.models import Chunk


class BGEReranker:
    """BGE 重排序模型，对召回的文档进行精排"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        cache_dir: str = "./models",
    ):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"正在加载 Rerank 模型: {model_name} (设备: {self.device})")

        os.makedirs(cache_dir, exist_ok=True)

        # 尝试从 ModelScope 下载，若没有则直接用 HuggingFace
        model_dir = self._download_model(model_name, cache_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def _download_model(self, model_name: str, cache_dir: str) -> str:
        """下载模型到本地"""
        local_path = os.path.join(cache_dir, model_name.replace("/", os.sep))
        if os.path.isdir(local_path):
            return local_path

        try:
            from modelscope import snapshot_download

            return snapshot_download(model_name, cache_dir=cache_dir)
        except ImportError:
            # 没有 modelscope，直接用 transformers 下载
            return model_name

    def rerank(
        self,
        query: str,
        chunks: List[Chunk],
        top_k: Optional[int] = None,
        batch_size: int = 64,
    ) -> List[Chunk]:
        """对文档进行重排序，返回 top_k 个结果"""
        if not chunks:
            return []

        pairs = [[query, c.text] for c in chunks]
        all_scores: List[float] = []

        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                batch_pairs = pairs[i : i + batch_size]
                inputs = self.tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                scores = self.model(**inputs).logits.squeeze(-1).cpu().tolist()
                if isinstance(scores, float):
                    scores = [scores]
                all_scores.extend(scores)

        # 按分数降序
        scored = list(zip(chunks, all_scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        results = [c for c, _ in scored]
        if top_k:
            results = results[:top_k]
        return results
