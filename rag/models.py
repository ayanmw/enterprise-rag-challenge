from pathlib import Path
from typing import List, Dict, Any, Optional, Literal, Union

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    text: str
    pdf_sha1: str
    page_index: int  # 0-based physical page number
    chunk_index: int
    metadata: Dict[str, Any] = {}


class RetrievalResult(BaseModel):
    chunk: Chunk
    score: float
    query: str = ""


class QueryExpansion(BaseModel):
    original: str
    variations: List[str]


class SourceReference(BaseModel):
    pdf_sha1: str
    page_index: int  # 0-based physical page number


class StructuredAnswer(BaseModel):
    question_text: str
    kind: Literal["number", "name", "boolean", "names"]
    value: Union[float, str, bool, List[str], Literal["N/A"]]
    references: List[SourceReference] = []
    reasoning: str = ""


class Question(BaseModel):
    text: str
    kind: Literal["number", "name", "boolean", "names"]


class Answer(BaseModel):
    question_text: Optional[str] = None
    kind: Optional[Literal["number", "name", "boolean", "names"]] = None
    value: Union[float, str, bool, List[str], Literal["N/A"]]
    references: List[SourceReference] = []


class AnswerSubmission(BaseModel):
    answers: List[Answer]
    team_email: str
    submission_name: str
    signature: str = ""
    time: str = ""
    tsp_signature: str = ""
    submission_digest: str = ""


class CanonicData(BaseModel):
    kind: Literal["number", "name", "boolean", "names"]
    answers: List[str]
    reference_pools: List[List[str]]


class PerQuestionResult(BaseModel):
    question: str
    kind: str
    predicted: Any
    gt_answers: List[str]
    val_score: float
    ref_score: float
    debug: List[str] = []
