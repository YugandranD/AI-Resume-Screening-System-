"""
embedder.py — Sentence Transformer embedding service.

Design decisions:
- The SentenceTransformer model is loaded once at module level (module-level
  singleton) so it is shared across all requests and not reloaded for each call.
- Embeddings are L2-normalised so they can be used directly with FAISS's
  Inner Product index to compute cosine similarity.
- All embedding logic is centralised here so the model name can be changed
  via the EMBEDDING_MODEL environment variable without touching other modules.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

# ── Module-level singleton ──────────────────────────────────────────────────
_model = None


def _get_model():
    """Lazy-load the SentenceTransformer model (cached after first call)."""
    global _model
    if _model is None:
        from django.conf import settings
        from sentence_transformers import SentenceTransformer

        model_name = getattr(settings, "EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        logger.info("Loading SentenceTransformer model: %s", model_name)
        _model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded successfully.")
    return _model


# ── Public API ──────────────────────────────────────────────────────────────

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Generate L2-normalised embeddings for a list of text strings.

    Parameters
    ----------
    texts : List of strings to embed.

    Returns
    -------
    float32 ndarray of shape (len(texts), embedding_dim), L2-normalised.
    """
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    model = _get_model()
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalise for cosine similarity
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    """
    Embed a single query text and return a 1-D float32 array.
    """
    result = embed_texts([text])
    return result[0] if len(result) > 0 else np.zeros(384, dtype=np.float32)
