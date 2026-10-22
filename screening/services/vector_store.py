"""
vector_store.py — FAISS-based vector index with persistent disk storage.

Architecture:
- Uses a flat Inner Product (IP) index over L2-normalised embeddings,
  which is mathematically equivalent to cosine similarity.
- Persists the FAISS index to disk as 'resume_index.faiss'.
- Persists chunk metadata (candidate_id, resume_filename, text, etc.) as
  'chunk_metadata.pkl' so that vector IDs can be mapped back to candidates.
- The metadata list index position equals the FAISS vector ID, keeping the
  two files always in sync.
- On rebuild, both files are written atomically to avoid corruption.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

logger = logging.getLogger(__name__)

# ── File names inside the FAISS index directory ────────────────────────────
FAISS_INDEX_FILE = "resume_index.faiss"
METADATA_FILE = "chunk_metadata.pkl"


class VectorStore:
    """
    Wrapper around a FAISS flat-IP index and its companion metadata list.

    The metadata list has one entry per FAISS vector.  Entry i corresponds to
    FAISS vector ID i and contains a dict with at minimum:
        text            (str)
        candidate_id    (int)
        resume_filename (str)
        resume_file_id  (int)
        chunk_index     (int)
    """

    def __init__(self, index_dir: str | Path, embedding_dim: int = 384):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim

        self._index: Optional[faiss.IndexFlatIP] = None
        self._metadata: List[dict] = []

        self._load_or_create()

    # ── Internal helpers ────────────────────────────────────────────────────

    @property
    def _index_path(self) -> Path:
        return self.index_dir / FAISS_INDEX_FILE

    @property
    def _meta_path(self) -> Path:
        return self.index_dir / METADATA_FILE

    def _create_empty_index(self) -> faiss.IndexFlatIP:
        return faiss.IndexFlatIP(self.embedding_dim)

    def _load_or_create(self):
        """Load an existing index+metadata pair or create empty ones."""
        idx_exists = self._index_path.exists()
        meta_exists = self._meta_path.exists()

        if idx_exists and meta_exists:
            try:
                self._index = faiss.read_index(str(self._index_path))
                with open(self._meta_path, "rb") as f:
                    self._metadata = pickle.load(f)

                # Sanity check: vector count must match metadata length
                if self._index.ntotal != len(self._metadata):
                    logger.warning(
                        "FAISS index has %d vectors but metadata has %d entries. "
                        "Rebuilding empty index.",
                        self._index.ntotal,
                        len(self._metadata),
                    )
                    self._reset()
                else:
                    logger.info(
                        "FAISS index loaded: %d vectors from %s",
                        self._index.ntotal,
                        self._index_path,
                    )
                    return
            except Exception as exc:
                logger.error("Failed to load FAISS index: %s. Creating fresh index.", exc)
                self._reset()
        else:
            logger.info("No existing FAISS index found. Creating empty index.")
            self._reset()

    def _reset(self):
        """Create a brand-new empty index and clear metadata."""
        self._index = self._create_empty_index()
        self._metadata = []

    def _save(self):
        """Persist the index and metadata to disk atomically (write-then-rename)."""
        tmp_idx = self._index_path.with_suffix(".faiss.tmp")
        tmp_meta = self._meta_path.with_suffix(".pkl.tmp")

        faiss.write_index(self._index, str(tmp_idx))
        with open(tmp_meta, "wb") as f:
            pickle.dump(self._metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

        tmp_idx.replace(self._index_path)
        tmp_meta.replace(self._meta_path)
        logger.debug("FAISS index saved: %d vectors", self._index.ntotal)

    # ── Public API ──────────────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal if self._index else 0

    def is_empty(self) -> bool:
        return self.total_vectors == 0

    def get_indexed_resume_file_ids(self) -> set:
        """Return the set of resume_file_id values already in the index."""
        return {m["resume_file_id"] for m in self._metadata}

    def add_chunks(self, embeddings: np.ndarray, chunk_metas: List[dict]):
        """
        Add a batch of embeddings and their metadata to the index.

        Parameters
        ----------
        embeddings   : float32 ndarray of shape (N, embedding_dim), L2-normalised.
        chunk_metas  : List of N metadata dicts (same order as embeddings).
        """
        if embeddings.shape[0] == 0:
            return

        # Ensure float32 and contiguous memory layout required by FAISS
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self._index.add(embeddings)
        self._metadata.extend(chunk_metas)
        self._save()

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> List[dict]:
        """
        Find the top_k most similar chunks to the query embedding.

        Returns a list of dicts, each chunk's metadata dict enriched with:
            similarity_score (float) : cosine similarity ∈ [0, 1].
        """
        if self.is_empty():
            return []

        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1), dtype=np.float32
        )

        effective_k = min(top_k, self.total_vectors)
        distances, indices = self._index.search(query, effective_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue  # FAISS may return -1 for padded results
            meta = dict(self._metadata[idx])
            # Inner-product of L2-normalised vectors equals cosine similarity
            meta["similarity_score"] = float(dist)
            results.append(meta)

        return results

    def remove_by_resume_file_id(self, resume_file_id: int):
        """
        Remove all chunks that belong to a given resume_file_id.

        Because FAISS FlatIP does not support in-place deletion, this rebuilds
        the entire index while omitting the unwanted entries.
        """
        keep_indices = [
            i
            for i, m in enumerate(self._metadata)
            if m.get("resume_file_id") != resume_file_id
        ]

        if len(keep_indices) == len(self._metadata):
            # Nothing to remove
            return

        logger.info(
            "Removing %d chunks for resume_file_id=%d",
            len(self._metadata) - len(keep_indices),
            resume_file_id,
        )

        if keep_indices:
            # Reconstruct embeddings for retained vectors
            all_vecs = faiss.rev_swig_ptr(
                self._index.get_xb(),
                self._index.ntotal * self.embedding_dim,
            ).reshape(self._index.ntotal, self.embedding_dim)

            kept_vecs = np.array(
                [all_vecs[i] for i in keep_indices], dtype=np.float32
            )
            kept_meta = [self._metadata[i] for i in keep_indices]
        else:
            kept_vecs = np.empty((0, self.embedding_dim), dtype=np.float32)
            kept_meta = []

        self._reset()
        if len(kept_vecs) > 0:
            self._index.add(np.ascontiguousarray(kept_vecs))
            self._metadata = kept_meta

        self._save()

    def rebuild_from_chunks(
        self, embeddings: np.ndarray, chunk_metas: List[dict]
    ):
        """
        Completely replace the index with a new set of embeddings.
        Used by the management command to rebuild from scratch.
        """
        self._reset()
        if len(embeddings) > 0:
            self.add_chunks(embeddings, chunk_metas)
        else:
            self._save()
        logger.info("FAISS index rebuilt with %d vectors.", self.total_vectors)
