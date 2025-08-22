from fastapi import APIRouter, HTTPException
from app.schemas.query import RetrieveRequest, RetrieveResponse
from app.services.retriever import retrieve_advanced

router = APIRouter(prefix="", tags=["query"])


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
    try:
        where = req.where
        if not where or (isinstance(where, dict) and len(where) == 0):
            where = None

        chunks, context, sources = retrieve_advanced(
            question=req.question,
            k=req.k,
            candidate_pool=req.candidate_pool,
            where=where,
            use_mmr=req.use_mmr,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2"  # ✅ fixed
        )
        return {"chunks": chunks}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
