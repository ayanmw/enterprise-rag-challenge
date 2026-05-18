from pathlib import Path
from typing import Optional, Literal

from pydantic_settings import BaseSettings


def _get_default_paths(round_name: str = "round2") -> dict:
    """根据数据集 round 返回默认路径"""
    return {
        "pdfs_dir": Path(f"{round_name}/pdfs"),
        "questions_path": Path(f"{round_name}/questions.json"),
        "answers_path": Path(f"{round_name}/answers.json"),
        "artifacts_dir": Path(f"rag/artifacts/{round_name}"),
        "faiss_index_path": Path(f"rag/artifacts/{round_name}/faiss_index"),
        "bm25_index_path": Path(f"rag/artifacts/{round_name}/bm25_index.json"),
        "chunks_meta_path": Path(f"rag/artifacts/{round_name}/chunks_meta.json"),
    }


class RagConfig(BaseSettings):
    # API
    dashscope_api_key: str = ""
    llm_model: str = "deepseek-v3"
    embedding_model: str = "text-embedding-v1"

    # Dataset round
    dataset_round: Literal["round1", "round2"] = "round2"

    # PDF parsing
    pdf_parser: Literal["pypdf2", "docling"] = "pypdf2"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval
    hybrid_alpha: float = 0.5
    retrieval_top_k: int = 10
    reranker_top_k: int = 4
    reranker_model: str = "BAAI/bge-reranker-base"

    # Query expansion
    num_query_variations: int = 3

    # Submission
    team_email: str = ""
    submission_name: str = "rag-v1"

    class Config:
        env_prefix = "RAG_"
        env_file = ".env"

    @property
    def pdfs_dir(self) -> Path:
        return _get_default_paths(self.dataset_round)["pdfs_dir"]

    @property
    def questions_path(self) -> Path:
        return _get_default_paths(self.dataset_round)["questions_path"]

    @property
    def answers_path(self) -> Path:
        return _get_default_paths(self.dataset_round)["answers_path"]

    @property
    def artifacts_dir(self) -> Path:
        p = _get_default_paths(self.dataset_round)["artifacts_dir"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def faiss_index_path(self) -> Path:
        return _get_default_paths(self.dataset_round)["faiss_index_path"]

    @property
    def bm25_index_path(self) -> Path:
        return _get_default_paths(self.dataset_round)["bm25_index_path"]

    @property
    def chunks_meta_path(self) -> Path:
        return _get_default_paths(self.dataset_round)["chunks_meta_path"]


def load_config(config_file: Optional[str] = None) -> RagConfig:
    if config_file:
        return RagConfig(_env_file=config_file)
    return RagConfig()
