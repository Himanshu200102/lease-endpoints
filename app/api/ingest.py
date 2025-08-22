# app/api/ingest.py
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.embeddings import ChromaService, DEFAULT_DB_DIR, DEFAULT_COLLECTION, DEFAULT_EMBED_MODEL

router = APIRouter(tags=["ingest"])

class IngestRequest(BaseModel):
    chunks_dir: str = Field(..., description="Directory with *.jsonl chunk files")
    collection: str = Field(DEFAULT_COLLECTION, description="Chroma collection name")
    embedding_model: str = Field(DEFAULT_EMBED_MODEL, description="Sentence-Transformers model name")
    batch_size: int = Field(128, description="Upsert batch size")
    db_dir: str = Field(DEFAULT_DB_DIR, description="Chroma persistence directory")

@router.post("/ingest", response_model=str, summary="Ingest Chunks")
def ingest(req: IngestRequest):
    """
    Read JSONL chunk files from `chunks_dir`, embed with the requested model,
    and upsert into the specified Chroma collection.
    """
    try:
        svc = ChromaService(
            db_dir=req.db_dir,
            collection=req.collection,
            embedding_model=req.embedding_model,
        )
        msg = svc.ingest_dir(chunks_dir=req.chunks_dir, batch_size=req.batch_size)
        return msg
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e}")
