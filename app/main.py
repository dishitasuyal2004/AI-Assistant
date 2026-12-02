"""STEP 5 — FastAPI server.

Endpoints:
  GET  /                     -> web UI
  POST /upload               -> upload up to MAX_DOCS files at once
  GET  /documents            -> list indexed documents
  DELETE /documents/{id}     -> remove one document (and its chunks)
  POST /chat                 -> ask a question; streams SSE events
"""
import json
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import (
    ALLOWED_EXTENSIONS,
    MAX_DOCS,
    MAX_FILE_SIZE_MB,
    UPLOAD_DIR,
)
from . import rag

app = FastAPI(title="AI Research Assistant")

MAX_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


@app.get("/")
def home():
    return FileResponse(Path(__file__).resolve().parent / "static" / "index.html")


# ----------------------------------------------------------------------
# Upload
# ----------------------------------------------------------------------
@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "No files received.")
    if len(files) > MAX_DOCS:
        raise HTTPException(400, f"Too many files. Max {MAX_DOCS} per upload.")

    results = []
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            results.append({"filename": f.filename, "status": "rejected",
                            "detail": f"Type {ext or 'unknown'} not allowed"})
            continue

        data = await f.read()
        if len(data) > MAX_BYTES:
            results.append({"filename": f.filename, "status": "rejected",
                            "detail": f"Larger than {MAX_FILE_SIZE_MB} MB"})
            continue

        doc_id = uuid.uuid4().hex[:12]
        dest = UPLOAD_DIR / f"{doc_id}_{f.filename}"
        with dest.open("wb") as out:
            out.write(data)

        try:
            n_chunks = rag.index_file(doc_id, f.filename, data)
            results.append({"filename": f.filename, "doc_id": doc_id,
                            "status": "indexed", "chunks": n_chunks})
        except Exception as exc:            # noqa: BLE001 — report per-file failures gracefully
            dest.unlink(missing_ok=True)
            results.append({"filename": f.filename, "status": "failed",
                            "detail": str(exc)[:200]})

    ok = sum(1 for r in results if r["status"] == "indexed")
    return {"uploaded": ok, "results": results}


# ----------------------------------------------------------------------
# Document library
# ----------------------------------------------------------------------
@app.get("/documents")
def documents():
    return {"documents": rag.list_documents()}


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    # Remove raw file(s) belonging to this doc_id
    for p in UPLOAD_DIR.glob(f"{doc_id}_*"):
        p.unlink(missing_ok=True)
    rag.delete_document(doc_id)
    return {"deleted": doc_id}


# ----------------------------------------------------------------------
# Chat (Server-Sent Events stream)
# ----------------------------------------------------------------------
@app.post("/chat")
async def chat(payload: dict):
    question = (payload.get("question") or "").strip()
    history = payload.get("history") or []
    if not question:
        raise HTTPException(400, "Empty question.")

    def sse():
        for event in rag.stream_answer(question, history):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


# ----------------------------------------------------------------------
# FEATURES: paper summary & comparison
# ----------------------------------------------------------------------
@app.get("/summary/{doc_id}")
def summary(doc_id: str):
    docs = {d["doc_id"]: d for d in rag.list_documents()}
    if doc_id not in docs:
        raise HTTPException(404, "Unknown document.")
    d = docs[doc_id]
    try:
        text = rag.summarize_paper(doc_id, d["filename"])
    except Exception as exc:            # noqa: BLE001
        raise HTTPException(500, f"Summarization failed: {exc}")
    return {"doc_id": doc_id, "filename": d["filename"], "summary": text}


@app.post("/compare")
def compare(payload: dict):
    papers = payload.get("papers") or []
    if len(papers) < 2:
        raise HTTPException(400, "Select at least 2 papers to compare.")
    try:
        text = rag.compare_papers(papers)
    except Exception as exc:            # noqa: BLE001
        raise HTTPException(500, f"Comparison failed: {exc}")
    return {"comparison": text}


# ----------------------------------------------------------------------
# Static assets
# ----------------------------------------------------------------------
static_dir = Path(__file__).resolve().parent / "static"
if (static_dir / "index.html").exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
