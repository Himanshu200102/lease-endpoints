# app/api/ask.py
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import requests
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.retriever import retrieve_advanced
from app.core.config import settings

router = APIRouter(tags=["rag"])

class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]

class AskRequest(BaseModel):
    question: str = Field(..., description="User question")
    k: int = Field(6, description="How many chunks to keep")
    candidate_pool: int = Field(40, description="Initial pool size before MMR")
    where: Optional[Dict[str, Any]] = Field(None, description="Chroma where filter (metadata)")
    use_mmr: bool = Field(True, description="Diversify with MMR")

    max_new_tokens: int = Field(300, ge=1, le=1024)
    temperature: float = Field(0.2, ge=0.0, le=1.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)

class AskResponse(BaseModel):
    answer: str
    used_model: str
    chunks: List[RetrievedChunk]

HF_API_URL_TMPL = "https://api-inference.huggingface.co/models/{model_id}"

def _hf_generate(
    prompt: str,
    model_id: str,
    api_key: str,
    max_new_tokens: int = 300,
    temperature: float = 0.2,
    top_p: float = 0.95,
    retries: int = 3,
    timeout: int = 60,
) -> str:
    """
    Call HF Inference API (text-generation) with raw prompt.
    Works with gated model: meta-llama/Meta-Llama-3-8B-Instruct (set via HF_SUMMARY_MODEL).
    """
    url = HF_API_URL_TMPL.format(model_id=model_id)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "return_full_text": False,
        }
    }

    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and data and isinstance(data[0], dict):
                    if "generated_text" in data[0]:
                        return str(data[0]["generated_text"]).strip()
                if isinstance(data, dict) and "generated_text" in data:
                    return str(data["generated_text"]).strip()
                return str(data)

            if resp.status_code == 404:
                raise HTTPException(
                    status_code=502,
                    detail=f"HF error 404: Not Found (model '{model_id}' not available to this token)"
                )

            if resp.status_code in (401, 403):
                raise HTTPException(
                    status_code=502,
                    detail=f"HF auth error {resp.status_code}: check HF_API_KEY permissions for '{model_id}'"
                )

            if resp.status_code in (503, 524, 529):
                last_err = f"{resp.status_code}: {resp.text[:200]}"
                time.sleep(1.5 * (attempt + 1))
                continue

            raise HTTPException(status_code=502, detail=f"HF error {resp.status_code}: {resp.text}")

        except requests.RequestException as e:
            last_err = str(e)
            time.sleep(1.0 * (attempt + 1))

    raise HTTPException(status_code=502, detail=f"HF call failed after retries: {last_err}")

def build_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """
    Simple instruction + inline 'citations' using the stamped metadata.
    This is a plain-string prompt suitable for text-generation endpoints.
    """
    context_blocks: List[str] = []
    for c in chunks:
        md = c.metadata or {}
        header = (md.get("header") or "").strip()
        pstart = md.get("page_start")
        pend = md.get("page_end", pstart)

        stamp_parts = [md.get("doc_id", c.id)]
        if header:
            stamp_parts.append(header)
        if pstart:
            stamp_parts.append(f"p.{pstart}" + (f"-{pend}" if pend and pend != pstart else ""))
        stamp = f"[{' :: '.join(stamp_parts)}]"

        context_blocks.append(f"{stamp}\n{c.text}")

    context_text = "\n\n---\n\n".join(context_blocks)[:16000]

    system = (
        "You are an expert lease analyst. "
        "Answer ONLY using the provided context. "
        "Cite the relevant snippets using the bracketed source stamps (e.g., [doc :: p.3]). "
        "If the answer is not in the context, say so briefly."
    )

    prompt = (
        f"{system}\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Answer:"
    )
    return prompt

# --------- Route ---------
@router.post("/ask", response_model=AskResponse, summary="Ask (retrieve + Llama answer)")
def ask(req: AskRequest) -> AskResponse:
    # 1) Retrieve relevant chunks
    try:
        raw_chunks, _ctx, _sources = retrieve_advanced(
            question=req.question,
            k=req.k,
            candidate_pool=req.candidate_pool,
            where=req.where,
            use_mmr=req.use_mmr,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"retrieve failed: {e}")

    chunks = [RetrievedChunk(**c) for c in raw_chunks]

    if not chunks:
        return AskResponse(
            answer="Not found in the provided documents.",
            used_model=(os.getenv("HF_SUMMARY_MODEL") or settings.HF_SUMMARY_MODEL),
            chunks=[],
        )

    # 2) Build prompt
    prompt = build_prompt(req.question, chunks)

    # 3) HF call
    api_key = os.getenv("HF_API_KEY") or settings.HF_API_KEY
    model_id = os.getenv("HF_SUMMARY_MODEL") or settings.HF_SUMMARY_MODEL
    if not api_key:
        raise HTTPException(status_code=500, detail="HF_API_KEY missing. Set env var or config.")
    if not model_id:
        raise HTTPException(status_code=500, detail="HF_SUMMARY_MODEL missing. Set env var or config.")

    try:
        answer = _hf_generate(
            prompt=prompt,
            model_id=model_id,
            api_key=api_key,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"HF generation failed: {e}")

    return AskResponse(answer=answer, used_model=model_id, chunks=chunks)
