from pydantic import BaseModel
from typing import Any, Dict, List, Optional

class IngestRequest(BaseModel):
    chunks_dir: Optional[str] = None
    collection: Optional[str] = None
    embedding_model: Optional[str] = None
    batch_size: int = 128

class RetrieveRequest(BaseModel):
    question: str
    k: int = 8
    candidate_pool: int = 40
    where: Optional[Dict[str, Any]] = None
    use_mmr: bool = True

class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]

class RetrieveResponse(BaseModel):
    chunks: List[RetrievedChunk]

class AnswerRequest(RetrieveRequest):
    provider: Optional[str] = None
    model: Optional[str] = None
    temperature: float = 0.1

class AnswerResponse(BaseModel):
    answer: str
    confidence: float
    sources: List[Dict[str, Any]]
