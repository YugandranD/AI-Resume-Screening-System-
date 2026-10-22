"""
chunker.py — Simple overlapping text chunker for resume content.

Design decisions:
- Splits text by word count rather than character count for more predictable
  chunk sizes in embedding models.
- Uses overlapping windows so that sentences spanning chunk boundaries are
  represented in both adjacent chunks, preserving context.
- Attaches candidate and source metadata to every chunk so retrieved passages
  can always be traced back to the correct candidate and file.
"""

from __future__ import annotations
from typing import List


def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 40,
    candidate_id: int = 0,
    resume_filename: str = "",
    resume_file_id: int = 0,
) -> List[dict]:
    """
    Split *text* into overlapping word-based chunks.

    Parameters
    ----------
    text            : The plain text to chunk.
    chunk_size      : Number of words per chunk.
    overlap         : Number of words that adjacent chunks share.
    candidate_id    : Database ID of the owning Candidate.
    resume_filename : Original filename of the source PDF.
    resume_file_id  : Database ID of the owning ResumeFile record.

    Returns
    -------
    A list of chunk dicts, each containing:
        text (str)             : The chunk's plain text.
        chunk_index (int)      : Zero-based index of this chunk.
        candidate_id (int)     : Owner candidate's DB id.
        resume_filename (str)  : Source PDF filename.
        resume_file_id (int)   : Source ResumeFile DB id.
    """
    if not text or not text.strip():
        return []

    words = text.split()

    if not words:
        return []

    step = max(1, chunk_size - overlap)
    chunks: List[dict] = []
    chunk_index = 0

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text_str = " ".join(chunk_words).strip()

        # Skip chunks that are only whitespace or very short (< 5 words)
        if len(chunk_words) < 5:
            break

        chunks.append(
            {
                "text": chunk_text_str,
                "chunk_index": chunk_index,
                "candidate_id": candidate_id,
                "resume_filename": resume_filename,
                "resume_file_id": resume_file_id,
            }
        )
        chunk_index += 1

        # Stop if we've covered all words
        if end >= len(words):
            break

    return chunks
