"""
rag_pipeline.py — Orchestrates the full Retrieval-Augmented Generation pipeline.

Pipeline flow:
  1. Receive job description text from recruiter.
  2. Embed the job description using the Sentence Transformer.
  3. Search the FAISS index for the top-K most similar resume chunks.
  4. Group retrieved chunks by candidate, keeping at most top_per_candidate
     chunks per candidate to avoid one candidate dominating.
  5. For each candidate that has retrieved chunks, call the Groq LLM to
     generate a structured evaluation using only those chunks as evidence.
  6. Return structured evaluation results sorted by similarity score.

This module does NOT handle database persistence of results — that is
done in the Django view layer.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def get_vector_store():
    """Return a VectorStore instance using the configured index directory."""
    from django.conf import settings
    from screening.services.vector_store import VectorStore

    index_dir = getattr(settings, "FAISS_INDEX_DIR", Path("faiss_index"))
    return VectorStore(index_dir=index_dir)


def run_screening(
    job_description: str,
    top_k_global: int = 30,
    top_per_candidate: int = 5,
    min_score_threshold: float = 0.1,
) -> dict:
    """
    Execute the full RAG screening pipeline for a given job description.

    Parameters
    ----------
    job_description    : Free-text job description entered by the recruiter.
    top_k_global       : Total number of chunks to retrieve from FAISS.
    top_per_candidate  : Maximum chunks kept per candidate before LLM call.
    min_score_threshold: Minimum cosine similarity score to include a chunk.

    Returns
    -------
    dict with keys:
        success (bool)
        candidates (List[dict])   : One dict per evaluated candidate (sorted by score).
        total_indexed (int)       : Number of vectors in the FAISS index.
        error (str | None)
    """
    from screening.services.embedder import embed_query
    from screening.services.llm_service import evaluate_candidate

    # ── Step 1: Embed the job description ──────────────────────────────────
    try:
        query_embedding = embed_query(job_description)
    except Exception as exc:
        logger.error("Embedding failed: %s", exc)
        return {"success": False, "candidates": [], "total_indexed": 0,
                "error": f"Embedding error: {exc}"}

    # ── Step 2: Load vector store and search ────────────────────────────────
    try:
        store = get_vector_store()
    except Exception as exc:
        logger.error("Failed to load vector store: %s", exc)
        return {"success": False, "candidates": [], "total_indexed": 0,
                "error": f"Vector store error: {exc}"}

    if store.is_empty():
        return {
            "success": True,
            "candidates": [],
            "total_indexed": 0,
            "error": (
                "The resume index is empty. "
                "Please upload and index at least one resume before screening."
            ),
        }

    try:
        raw_results = store.search(query_embedding, top_k=top_k_global)
    except Exception as exc:
        logger.error("FAISS search failed: %s", exc)
        return {"success": False, "candidates": [], "total_indexed": store.total_vectors,
                "error": f"Search error: {exc}"}

    # ── Step 3: Filter by minimum score ────────────────────────────────────
    filtered = [r for r in raw_results if r.get("similarity_score", 0) >= min_score_threshold]

    if not filtered:
        return {
            "success": True,
            "candidates": [],
            "total_indexed": store.total_vectors,
            "error": None,
        }

    # ── Step 4: Group by candidate, capping chunks per candidate ───────────
    candidate_chunks: dict[int, list] = defaultdict(list)
    for chunk in filtered:
        cid = chunk["candidate_id"]
        if len(candidate_chunks[cid]) < top_per_candidate:
            candidate_chunks[cid].append(chunk)

    # Compute per-candidate aggregate score (mean of top-chunk scores)
    candidate_scores: dict[int, float] = {
        cid: float(np.mean([c["similarity_score"] for c in chunks]))
        for cid, chunks in candidate_chunks.items()
    }

    # ── Step 5: Load candidate records from DB ─────────────────────────────
    try:
        from screening.models import Candidate
        candidate_ids = list(candidate_chunks.keys())
        candidates_qs = {c.pk: c for c in Candidate.objects.filter(pk__in=candidate_ids)}
    except Exception as exc:
        logger.error("DB query failed: %s", exc)
        return {"success": False, "candidates": [], "total_indexed": store.total_vectors,
                "error": f"Database error: {exc}"}

    # ── Step 6: Evaluate each candidate with the LLM ───────────────────────
    results: List[dict] = []

    for cid, chunks in candidate_chunks.items():
        candidate = candidates_qs.get(cid)
        if not candidate:
            logger.warning("Candidate id=%d not found in DB; skipping.", cid)
            continue

        chunk_texts = [c["text"] for c in chunks]
        resume_filename = chunks[0].get("resume_filename", "unknown.pdf")
        resume_file_id = chunks[0].get("resume_file_id", 0)
        similarity_score = round(candidate_scores[cid] * 100, 1)  # 0-100

        llm_result = evaluate_candidate(
            candidate_name=candidate.name,
            resume_filename=resume_filename,
            job_description=job_description,
            retrieved_chunks=chunk_texts,
        )

        results.append({
            "candidate_id": cid,
            "candidate_name": candidate.name,
            "candidate_email": candidate.email or "",
            "candidate_phone": candidate.phone or "",
            "resume_filename": resume_filename,
            "resume_file_id": resume_file_id,
            "retrieved_chunks": chunk_texts,
            "similarity_score": similarity_score,
            "llm_success": llm_result["success"],
            "llm_response": llm_result["response"],
            "llm_error": llm_result.get("error"),
        })

    # Sort by similarity score descending
    results.sort(key=lambda x: x["similarity_score"], reverse=True)

    return {
        "success": True,
        "candidates": results,
        "total_indexed": store.total_vectors,
        "error": None,
    }


def index_resume_file(resume_file_id: int) -> dict:
    """
    Extract text, chunk, embed, and index a single ResumeFile record.

    Returns a dict:
        success (bool)
        chunk_count (int)
        status (str)   : extraction status
        message (str)
    """
    from screening.models import ResumeFile
    from screening.services.pdf_extractor import extract_pdf_text
    from screening.services.chunker import chunk_text
    from screening.services.embedder import embed_texts
    from django.conf import settings
    from django.utils import timezone

    try:
        rf = ResumeFile.objects.get(pk=resume_file_id)
    except ResumeFile.DoesNotExist:
        return {"success": False, "chunk_count": 0, "status": "failed",
                "message": f"ResumeFile id={resume_file_id} not found."}

    media_root = Path(settings.MEDIA_ROOT)
    file_path = media_root / rf.stored_filename

    if not file_path.exists():
        rf.text_extraction_status = "failed"
        rf.save(update_fields=["text_extraction_status"])
        return {"success": False, "chunk_count": 0, "status": "failed",
                "message": f"File not found on disk: {file_path}"}

    # --- Extract text ---
    extraction = extract_pdf_text(str(file_path))
    rf.text_extraction_status = extraction["status"]
    rf.extracted_text = extraction["text"]
    rf.save(update_fields=["text_extraction_status", "extracted_text"])

    if extraction["status"] != "success" or not extraction["text"]:
        return {"success": False, "chunk_count": 0,
                "status": extraction["status"],
                "message": extraction["message"]}

    # --- Remove stale index entries for this file (handles re-upload) ---
    store = get_vector_store()
    store.remove_by_resume_file_id(resume_file_id)

    # --- Chunk ---
    chunks = chunk_text(
        text=extraction["text"],
        chunk_size=200,
        overlap=40,
        candidate_id=rf.candidate_id,
        resume_filename=rf.original_filename,
        resume_file_id=rf.pk,
    )

    if not chunks:
        return {"success": False, "chunk_count": 0, "status": "empty",
                "message": "Chunking produced no usable text blocks."}

    # --- Embed ---
    try:
        texts = [c["text"] for c in chunks]
        embeddings = embed_texts(texts)
    except Exception as exc:
        logger.error("Embedding failed for resume_file_id=%d: %s", resume_file_id, exc)
        return {"success": False, "chunk_count": 0, "status": "failed",
                "message": f"Embedding error: {exc}"}

    # --- Index ---
    store.add_chunks(embeddings, chunks)

    rf.is_indexed = True
    rf.indexed_at = timezone.now()
    rf.save(update_fields=["is_indexed", "indexed_at"])

    return {
        "success": True,
        "chunk_count": len(chunks),
        "status": "success",
        "message": f"Indexed {len(chunks)} chunks for {rf.original_filename}.",
    }
