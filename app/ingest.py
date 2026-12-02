"""STEP 2 — Document parsing & chunking.

extract_pages():  file bytes -> list of {"page": int|None, "text": str}
smart_split():    long text -> overlapping, sentence-boundary-respecting chunks
chunk_document(): whole file -> list of chunks ready for embedding
"""
import io
import re

import fitz  # PyMuPDF

try:
    from docx import Document as DocxDocument
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

from .config import CHUNK_OVERLAP, CHUNK_SIZE

# Characters per page below which we consider a PDF "scanned" (needs OCR).
# Real text PDFs usually have hundreds+ chars per page.
MIN_CHARS_PER_PAGE = 50


def extract_pages(filename: str, data: bytes) -> list[dict]:
    """Extract text from a file, returning a list of pages:
    [{"page": int|None, "text": str}, ...]

    Falls back to OCR for PDFs that contain no extractable text
    (i.e. scanned/image-only PDFs).
    """
    ext = ("." + filename.rsplit(".", 1)[-1]).lower() if "." in filename else ""
    if ext == ".pdf":
        pages = _extract_pdf(data)
        total_chars = sum(len(p["text"]) for p in pages)
        num_pages = max(len(pages), 1)
        if total_chars / num_pages < MIN_CHARS_PER_PAGE:
            # Probably a scanned PDF -> try OCR fallback
            ocr_pages = _ocr_pdf(data)
            if ocr_pages:
                return ocr_pages
        return pages
    if ext == ".docx" and HAS_DOCX:
        return [_extract_docx(data)]
    # txt / md -> decode as utf-8 with fallback
    return [_extract_text(data)]


def _extract_pdf(data: bytes) -> list[dict]:
    """PyMuPDF: fast, layout-aware text extraction with page numbers."""
    pages = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            if text.strip():
                pages.append({"page": i, "text": text})
    return pages


def _ocr_pdf(data: bytes) -> list[dict]:
    """OCR fallback: render each PDF page to an image, then Tesseract it.

    Requires: `sudo apt install tesseract-ocr poppler-utils`
    and the Python packages pytesseract + pdf2image. If anything is
    missing we fail soft and return [] so the caller keeps pypdf output.
    """
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
        from PIL import Image
    except ImportError:
        return []

    try:
        images = convert_from_bytes(data, dpi=200)
    except Exception:
        return []

    pages = []
    for i, img in enumerate(images, start=1):
        text = pytesseract.image_to_string(img) or ""
        if text.strip():
            pages.append({"page": i, "text": text})
    return pages


def _extract_docx(data: bytes) -> dict:
    doc = DocxDocument(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    return {"page": None, "text": "\n\n".join(parts)}


def _extract_text(data: bytes) -> dict:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return {"page": None, "text": text}


def smart_split(text: str) -> list[str]:
    """Split long text into chunks of <= CHUNK_SIZE characters.

    - Prefers breaking at sentence boundaries (cleaner semantic units)
    - Keeps CHUNK_OVERLAP characters from the previous chunk so
      definitions/ideas that span a boundary stay complete somewhere.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        # Single monster sentence longer than a chunk: hard-split it
        while len(sentence) > CHUNK_SIZE:
            if current:
                chunks.append(current)
                current = ""
            pieces = _hard_split(sentence, CHUNK_SIZE)
            for p in pieces[:-1]:
                chunks.append(p)
            sentence = pieces[-1]
        if len(current) + len(sentence) + 1 <= CHUNK_SIZE:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            tail = chunks[-1][-CHUNK_OVERLAP:] if chunks and CHUNK_OVERLAP else ""
            current = f"{tail} {sentence}".strip() if tail else sentence

    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def _hard_split(text: str, size: int) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)]


def chunk_document(filename: str, pages: list[dict]) -> list[dict]:
    """Whole file -> list of chunks:
    [{"chunk_id": int, "text": str, "page": int|None}, ...]
    """
    chunks = []
    idx = 0
    for pg in pages:
        for piece in smart_split(pg["text"]):
            chunks.append({"chunk_id": idx, "text": piece, "page": pg["page"]})
            idx += 1
    return chunks
