"""Research Assistant — central configuration.

Every tunable setting lives here. Other modules import from this file,
so changing a value here changes it everywhere.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from the .env file into the environment
load_dotenv()

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"    # raw uploaded files kept on disk
CHROMA_DIR = DATA_DIR / "chroma"     # vector database persistence

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# API keys & LLM provider
# ------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

PROVIDER = os.getenv("PROVIDER", "gemini").lower()  # "gemini" | "openai"

# Gemini (free tier friendly) — exposed through Google's OpenAI-compatible endpoint
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_CHAT_MODEL = "gemini-3.1-flash-lite"   # tested working with new AQ. keys

# Local embeddings — free, offline, private (sentence-transformers)
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # 384-dim, fast on CPU
_EMBED_BACKEND = "local"                     # "local" | "api"

# OpenAI (fallback option)
OPENAI_CHAT_MODEL = "gpt-4o-mini"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"

# ------------------------------------------------------------------
# Upload limits  (the 50-document requirement lives here)
# ------------------------------------------------------------------
MAX_DOCS = 50                 # max files accepted in ONE upload batch
MAX_FILE_SIZE_MB = 50         # per-file size cap
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# ------------------------------------------------------------------
# Chunking — THE key RAG tuning knob
#
# CHUNK_SIZE: characters per chunk (~4 chars ~= 1 token).
#   Too big   -> chunk discusses many topics -> retrieval gets vague
#   Too small -> fragment loses context -> weak answers
#   800-1500 chars is the sweet spot for research papers.
#
# CHUNK_OVERLAP: repeated tail between consecutive chunks so ideas
# spanning a boundary survive intact in BOTH chunks.
# ------------------------------------------------------------------
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# Number of chunks retrieved per question (fed to the LLM as context)
TOP_K = 6

# Number of past chat turns reused as conversation context
MAX_HISTORY_TURNS = 8

# ------------------------------------------------------------------
# Feature prompts
# ------------------------------------------------------------------
SUMMARY_PROMPT = (
    "You are a research analyst. Using ONLY the provided excerpts from one "
    "paper, produce a structured summary with exactly these sections:\n"
    "## Objective\n## Methodology\n## Findings\n## Limitations\n"
    "Be factual and specific. If a section cannot be filled from the "
    "excerpts, state 'Not specified in the provided excerpts.'"
)

COMPARE_PROMPT = (
    "You are a research analyst. Compare the following paper summaries "
    "across exactly five dimensions:\n"
    "1. Objectives  2. Methodologies  3. Algorithms/Techniques  "
    "4. Findings  5. Limitations\n"
    "Present the comparison as a clear markdown table with one column per "
    "paper, followed by a short 'Key Takeaways' section noting overlaps, "
    "complements and contradictions. Use only the information provided."
)

# ------------------------------------------------------------------
# System prompt — the "hallucination guard"
# ------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a precise research assistant. Answer the researcher's question "
    "strictly based on the provided document excerpts.\n"
    "Rules:\n"
    "1. Cite sources inline using the [source: filename] tag that accompanies "
    "each excerpt.\n"
    "2. If the excerpts do not contain enough information, say so clearly and "
    "state what information would be needed.\n"
    "3. Be concise but complete. Use bullet points and structure when helpful.\n"
    "4. Do not invent facts, numbers, or citations."
)
