from pathlib import Path
from typing import Optional, Literal

from pydantic_settings import BaseSettings


class RagConfig(BaseSettings):
    # API
    dashscope_api_key: str = ""
    llm_model: str = "deepseek-v3"
    embedding_model: str = "text-embedding-v1"

    # PDF parsing
    pdf_parser: Literal["pypdf2", "docling"] = "pypdf2"
    pdfs_dir: Path = Path("round2/pdfs")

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

    # Paths
    artifacts_dir: Path = Path("rag/artifacts")
    faiss_index_path: Path = Path("rag/artifacts/faiss_index")
    bm25_index_path: Path = Path("rag/artifacts/bm25_index.json")
    chunks_meta_path: Path = Path("rag/artifacts/chunks_meta.json")

    # Questions / answers
    questions_path: Path = Path("round2/questions.json")
    answers_path: Path = Path("round2/answers.json")

    # Submission
    team_email: str = ""
    submission_name: str = "rag-v1"

    class Config:
        env_prefix = "RAG_"
        env_file = ".env"


def load_config(config_file: Optional[str] = None) -> RagConfig:
    if config_file:
        return RagConfig(_env_file=config_file)
    return RagConfig()
