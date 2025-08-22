from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, validator

from app.services.retriever import retrieve_advanced

router = APIRouter(prefix="", tags=["rag"])


class RetrieveRequest(BaseModel):
    question: str = Field(..., description="Natural language question, e.g., 'Which parties are involved?'")
    k: int = Field(8, ge=1, le=50)
    candidate_pool: int = Field(40, ge=1, le=200)
    where: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Chroma metadata filter (JSON)")
    use_mmr: bool = True

    @validator("where", pre=True)
    def _ensure_dict(cls, v):
        if v is None:
            return {}
        if isinstance(v, dict) and set(v.keys()) == {"additionalProp1"} and isinstance(v["additionalProp1"], dict):
            return {}
        if not isinstance(v, dict):
            return {}
        return v


class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]


class RetrieveResponse(BaseModel):
    chunks: list[RetrievedChunk]


@router.post("/retrieve", response_model=RetrieveResponse, summary="Retrieve Endpoint")
def retrieve(payload: RetrieveRequest) -> RetrieveResponse:
    try:
        chunks, _, _ = retrieve_advanced(
            question=payload.question,
            k=payload.k,
            candidate_pool=payload.candidate_pool,
            where=payload.where or {},
            use_mmr=payload.use_mmr,
        )
        return RetrieveResponse(chunks=[RetrievedChunk(**c) for c in chunks])
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"retrieve failed: {e}")
