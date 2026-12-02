"""Steps 3+4 + features — RAG engine.

Embeddings ..... local sentence-transformers (all-MiniLM-L6-v2), offline & free
Vector store ... ChromaDB (persistent, cosine space)
Chat ........... Gemini via its OpenAI-compatible endpoint (streaming)

Features:
  stream_answer()    cited Q&A over the whole library
  summarize_paper()  structured Objective/Methodology/Findings/Limitations (cached)
  compare_papers()   multi-paper synthesis on 5 dimensions
"""
import threading
import uuid
from typing import Iterator

from openai import OpenAI

from .config import (
    COMPARE_PROMPT,
    GEMINI_API_KEY,
    GEMINI_BASE_URL,
    GEMINI_CHAT_MODEL,
    LOCAL_EMBEDDING_MODEL,
    MAX_HISTORY_TURNS,
    OPENAI_API_KEY,
    OPENAI_CHAT_MODEL,
    PROVIDER,
    SUMMARY_PROMPT,
    SYSTEM_PROMPT,
    TOP_K,
)

# ----------------------------------------------------------------------
# Clients / models
# ----------------------------------------------------------------------
def _make_client() -> OpenAI:
    if PROVIDER == "gemini":
        return OpenAI(api_key=GEMINI_API_KEY, base_url=GEMINI_BASE_URL)
    return OpenAI(api_key=OPENAI_API_KEY)


client = _make_client()

_embedder = None          # lazy singleton — loads the model once
_embed_lock = threading.Lock()


def _get_embedder():
    global _embedder
    if _embedder is None:                    # load only on first use
        with _embed_lock:
            if _embedder is None:
                from sentence_transformers import SentenceTransformer
                _embedder = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
    return _embedder


def _embed(texts: list[str]) -> list[list[float]]:
    model = _get_embedder()
    vecs = model.encode(texts, normalize_embeddings=True)  # unit vectors -> inner product == cosine
    return [v.tolist() for v in vecs]


def get_collection():
    """Connect (or create) the persistent Chroma collection."""
    import chromadb

    from .config import CHROMA_DIR

    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return db.get_or_create_collection("documents")


# ----------------------------------------------------------------------
# Indexing / library management
# ----------------------------------------------------------------------
def index_file(doc_id: str, filename: str, data: bytes) -> int:
    """Parse -> chunk -> embed -> store one document. Returns chunk count."""
    from .config import CHUNK_SIZE
    from .ingest import chunk_document, extract_pages

    pages = extract_pages(filename, data)
    chunks = chunk_document(filename, pages)
    if not chunks:
        raise ValueError(f"No extractable text found in {filename}")

    texts = [c["text"][:CHUNK_SIZE] for c in chunks]
    embeddings = _embed(texts)

    col = get_collection()
    col.add(
        ids=[f"{doc_id}_{c['chunk_id']}" for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {"doc_id": doc_id, "filename": filename,
             "page": c["page"] if c["page"] is not None else -1}
            for c in chunks
        ],
    )
    return len(chunks)


def delete_document(doc_id: str) -> None:
    get_collection().delete(where={"doc_id": doc_id})
    with _summary_cache_lock:
        _summary_cache.pop(doc_id, None)   # invalidate cached summary


def list_documents() -> list[dict]:
    col = get_collection()
    if col.count() == 0:
        return []
    got = col.get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for meta in got["metadatas"]:
        d = docs.setdefault(meta["doc_id"], {
            "doc_id": meta["doc_id"],
            "filename": meta["filename"],
            "chunks": 0,
        })
        d["chunks"] += 1
    return sorted(docs.values(), key=lambda d: d["filename"])


# ----------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------
def retrieve(question: str) -> list[dict]:
    col = get_collection()
    if col.count() == 0:
        return []
    embedding = _embed([question])[0]
    res = col.query(query_embeddings=[embedding], n_results=min(TOP_K, col.count()))
    hits = [
        {"text": doc, "meta": meta, "score": 1.0 - dist}
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
    hits.sort(key=lambda h: -h["score"])
    return hits


def build_context(hits: list[dict]) -> tuple[str, list[dict]]:
    blocks, sources = [], []
    for hit in hits:
        fname = hit["meta"]["filename"]
        page = hit["meta"].get("page", -1)
        loc = f"{fname} (page {page})" if page != -1 else fname
        blocks.append(f"[source: {loc}]\n{hit['text']}")
        src = {"filename": fname, "page": page if page != -1 else None,
               "score": round(hit["score"], 3)}
        if src not in sources:
            sources.append(src)
    return "\n\n---\n\n".join(blocks), sources


# ----------------------------------------------------------------------
# Cited Q&A (streaming)
# ----------------------------------------------------------------------
def stream_answer(question: str, history: list[dict]) -> Iterator[dict]:
    hits = retrieve(question)
    if not hits:
        yield {"type": "error",
               "content": "No documents indexed yet — please upload some first."}
        return

    context, sources = build_context(hits)
    yield {"type": "sources", "sources": sources}

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-MAX_HISTORY_TURNS:])
    messages.append({
        "role": "user",
        "content": f"Document excerpts:\n\n{context}\n\n---\n\nQuestion: {question}",
    })

    stream = client.chat.completions.create(
        model=GEMINI_CHAT_MODEL if PROVIDER == "gemini" else OPENAI_CHAT_MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=1500,
        stream=True,
    )
    for event in stream:
        delta = event.choices[0].delta.content
        if delta:
            yield {"type": "token", "content": delta}
    yield {"type": "done"}


# ----------------------------------------------------------------------
# FEATURE: structured per-paper summary (map-reduce, cached)
# ----------------------------------------------------------------------
_summary_cache: dict[str, str] = {}
_summary_cache_lock = threading.Lock()


def _complete(prompt_body: str, max_tokens: int = 1500) -> str:
    resp = client.chat.completions.create(
        model=GEMINI_CHAT_MODEL if PROVIDER == "gemini" else OPENAI_CHAT_MODEL,
        messages=[{"role": "user", "content": prompt_body}],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def _doc_chunks(doc_id: str) -> list[dict]:
    col = get_collection()
    got = col.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    items = sorted(zip(got["documents"], got["metadatas"]),
                   key=lambda dm: dm[1].get("page", -1))
    return [{"text": t, "meta": m} for t, m in items]


def summarize_paper(doc_id: str, filename: str) -> str:
    """MAP: one mini-summary per chunk-group; REDUCE: merge into final."""
    with _summary_cache_lock:
        if doc_id in _summary_cache:
            return _summary_cache[doc_id]

    chunks = _doc_chunks(doc_id)
    if not chunks:
        raise ValueError(f"No indexed content for {filename}")

    # MAP — group chunks into batches (~9000 chars) to bound prompt size
    groups, buf, size = [], [], 0
    for c in chunks:
        buf.append(c["text"]); size += len(c["text"])
        if size > 9000:
            groups.append("\n\n".join(buf)); buf, size = [], 0
    if buf:
        groups.append("\n\n".join(buf))

    mini_summaries = [
        _complete(f"{SUMMARY_PROMPT}\n\nPaper: {filename}\n\nExcerpts:\n{g}",
                  max_tokens=800)
        for g in groups
    ]

    # REDUCE
    merged = "\n\n".join(f"Part {i+1}:\n{s}" for i, s in enumerate(mini_summaries))
    final = _complete(
        f"{SUMMARY_PROMPT}\n\nPaper: {filename}\n\n"
        f"Below are partial summaries of successive parts of the paper. "
        f"Merge them into ONE definitive summary:\n\n{merged}",
        max_tokens=1500,
    )

    with _summary_cache_lock:
        _summary_cache[doc_id] = final
    return final


# ----------------------------------------------------------------------
# FEATURE: multi-document comparison
# ----------------------------------------------------------------------
def compare_papers(papers: list[dict]) -> str:
    """papers: [{"doc_id":..., "filename":...}, ...] (>=2)."""
    if len(papers) < 2:
        raise ValueError("Need at least 2 papers to compare.")

    sections = []
    for p in papers:
        summary = summarize_paper(p["doc_id"], p["filename"])
        sections.append(f"### {p['filename']}\n{summary}")

    joined = "\n\n".join(sections)
    return _complete(f"{COMPARE_PROMPT}\n\n{joined}", max_tokens=2000)


def new_id() -> str:
    return uuid.uuid4().hex[:12]
