"""
pdf_extractor.py — PDF text extraction using PyMuPDF.

Design decisions:
- Uses pymupdf (fitz) for reliable text extraction from digital PDFs.
- Detects scanned PDFs (pages with images but no text) and reports them
  explicitly rather than returning empty text silently.
- Returns a structured result dict so callers can inspect the status and
  surface meaningful error messages to the user.
"""

import logging

logger = logging.getLogger(__name__)


def extract_pdf_text(file_path: str) -> dict:
    """
    Extract text from a PDF file using PyMuPDF.

    Returns a dict with keys:
        text (str)      : Extracted plain text (may be empty on failure)
        status (str)    : 'success' | 'empty' | 'scanned' | 'failed'
        page_count (int): Number of pages in the document
        message (str)   : Human-readable status message
    """
    result = {
        "text": "",
        "status": "failed",
        "page_count": 0,
        "message": "Extraction not attempted.",
    }

    try:
        import pymupdf  # PyMuPDF ≥ 1.24 uses 'pymupdf' import name
    except ImportError:
        try:
            import fitz as pymupdf  # Older PyMuPDF uses 'fitz'
        except ImportError:
            result["message"] = "PyMuPDF is not installed. Cannot extract PDF text."
            return result

    try:
        doc = pymupdf.open(file_path)
    except Exception as exc:
        result["message"] = f"Could not open PDF file: {exc}"
        logger.error("PDF open error for %s: %s", file_path, exc)
        return result

    result["page_count"] = len(doc)
    all_text_parts = []
    image_only_pages = 0

    for page_num, page in enumerate(doc):
        try:
            page_text = page.get_text("text")
        except Exception as exc:
            logger.warning("Could not extract text from page %d: %s", page_num + 1, exc)
            page_text = ""

        if page_text.strip():
            all_text_parts.append(page_text)
        else:
            # Page has no extractable text — check if it contains images
            image_list = page.get_images(full=False)
            if image_list:
                image_only_pages += 1

    doc.close()

    full_text = "\n".join(all_text_parts).strip()

    if full_text:
        result["text"] = full_text
        result["status"] = "success"
        result["message"] = (
            f"Text extracted successfully from {result['page_count']} page(s). "
            f"{image_only_pages} image-only page(s) skipped."
            if image_only_pages
            else f"Text extracted successfully from {result['page_count']} page(s)."
        )
    elif image_only_pages > 0:
        # All pages are scanned images — OCR is required
        result["status"] = "scanned"
        result["message"] = (
            f"This PDF appears to be a scanned document ({image_only_pages} image-only "
            "page(s) detected). Ordinary text extraction could not retrieve any text. "
            "OCR (Optical Character Recognition) is required to process this file."
        )
    else:
        result["status"] = "empty"
        result["message"] = (
            "The PDF was opened successfully but contained no extractable text. "
            "The file may be empty or contain only non-text elements."
        )

    return result
