# rag_core.py
from __future__ import annotations
import os
import pickle
import shutil
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Union

from dotenv import load_dotenv
import numpy as np

# FAISS
import faiss  # type: ignore

# Chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Embeddings
from langchain_core.embeddings import Embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

# Optional OpenAI (used only if key present and provider=openai)
from openai import OpenAI

load_dotenv()

# ---------------- Config ----------------
INDEX_DIR = os.getenv("INDEX_DIR", "data")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # for answering
EMBEDDINGS_PROVIDER = os.getenv("EMBEDDINGS_PROVIDER", "openai").lower()  # "openai" | "hf"
HF_MODEL = os.getenv("HF_EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

TOP_K = int(os.getenv("TOP_K", 6))
MAX_TOK = int(os.getenv("MAX_CHUNK_TOKENS", 800))          # char-based split size
OVL_TOK = int(os.getenv("CHUNK_OVERLAP_TOKENS", 120))       # char-based overlap

os.makedirs(INDEX_DIR, exist_ok=True)


# ---------------- Embeddings ----------------
class OpenAIEmbeddings(Embeddings):
    """Tiny wrapper to match LangChain Embeddings interface."""
    def __init__(self, model: str = "text-embedding-3-small"):
        self.client = OpenAI()
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]

    def embed_query(self, text: str) -> List[float]:
        resp = self.client.embeddings.create(model=self.model, input=[text])
        return resp.data[0].embedding


def get_embeddings() -> Embeddings:
    """Select OpenAI or local HF embeddings based on env; HF is the safe default if no OpenAI key."""
    if EMBEDDINGS_PROVIDER == "openai" and os.getenv("OPENAI_API_KEY"):
        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"))
    # fallback/local
    return HuggingFaceEmbeddings(model_name=HF_MODEL)


# ---------------- Chunking ----------------
def chunk_docs(docs: List[Document]) -> List[Document]:
    """Character-based recursive splitter; robust for PDFs/Word dumps."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_TOK,
        chunk_overlap=OVL_TOK,
        separators=["\n\n", "\n", ". ", ".", " "],
    )
    return splitter.split_documents(docs)


# ---------------- Vector index ----------------
@dataclass
class VectorIndex:
    index: Any
    embeddings: Embeddings
    metadatas: List[Dict[str, Any]]

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "meta.pkl"), "wb") as f:
            pickle.dump({"metadatas": self.metadatas}, f)

    @staticmethod
    def load(path: str, embeddings: Embeddings) -> "VectorIndex":
        idx_path = os.path.join(path, "index.faiss")
        meta_path = os.path.join(path, "meta.pkl")
        if not (os.path.exists(idx_path) and os.path.exists(meta_path)):
            raise FileNotFoundError("No saved FAISS index in directory.")
        index = faiss.read_index(idx_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        return VectorIndex(index=index, embeddings=embeddings, metadatas=meta["metadatas"])


def _to_documents(raw_docs: Union[List[Dict[str, str]], List[Document]]) -> List[Document]:
    """Accepts either [{'text','source','path'}, ...] or already-built Documents."""
    if not raw_docs:
        return []
    if isinstance(raw_docs[0], Document):
        return raw_docs  # type: ignore
    docs = []
    for d in raw_docs:  # type: ignore
        text = (d.get("text") or "").replace("\x00", " ").strip()
        if not text:
            continue
        md = {"source": d.get("source") or "file", "path": d.get("path") or "", "text": text}
        docs.append(Document(page_content=text, metadata=md))
    return docs


def build_or_update_index(chunks: List[Document], index_dir: str = INDEX_DIR) -> VectorIndex:
    """Add chunks to an existing index, or create a new one."""
    embs = get_embeddings()
    if not chunks:
        # If nothing to index but an index exists, load and return it
        try:
            return VectorIndex.load(index_dir, embeddings=embs)
        except Exception:
            raise ValueError("No chunks to index and no existing index on disk.")

    texts = [d.page_content for d in chunks]
    metas = [d.metadata for d in chunks]

    X = np.array(embs.embed_documents(texts), dtype=np.float32)
    if X.size == 0:
        raise ValueError("Embeddings returned empty array.")
    faiss.normalize_L2(X)  # cosine via Inner Product

    faiss_path = os.path.join(index_dir, "index.faiss")
    if os.path.exists(faiss_path):
        index = faiss.read_index(faiss_path)
        if index.d != X.shape[1]:
            # dimension mismatch (e.g., provider/model changed) → rebuild
            shutil.rmtree(index_dir, ignore_errors=True)
            os.makedirs(index_dir, exist_ok=True)
            index = faiss.IndexFlatIP(X.shape[1])
            index.add(X)
            metadatas = metas
        else:
            index.add(X)
            with open(os.path.join(index_dir, "meta.pkl"), "rb") as f:
                meta0 = pickle.load(f)
            metadatas = meta0["metadatas"] + metas
    else:
        index = faiss.IndexFlatIP(X.shape[1])
        index.add(X)
        metadatas = metas

    vi = VectorIndex(index=index, embeddings=embs, metadatas=metadatas)
    vi.save(index_dir)
    return vi


def reset_index(index_dir: str = INDEX_DIR) -> None:
    """Delete any on-disk FAISS index + metadata."""
    shutil.rmtree(index_dir, ignore_errors=True)
    os.makedirs(index_dir, exist_ok=True)


def load_index_if_any(index_dir: str = INDEX_DIR) -> Optional[VectorIndex]:
    try:
        return VectorIndex.load(index_dir, embeddings=get_embeddings())
    except Exception:
        return None


# ---------------- Public API ----------------
def index_documents(raw_docs: Union[List[Dict[str, str]], List[Document]], index_dir: str = INDEX_DIR) -> VectorIndex:
    """
    raw_docs: [{"text": str, "source": str, "path": str}, ...]  OR List[Document]
    """
    docs = _to_documents(raw_docs)
    chunks = chunk_docs(docs)
    return build_or_update_index(chunks, index_dir=index_dir)


def search(index: VectorIndex, query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
    if not query.strip():
        return []
    q = np.array([index.embeddings.embed_query(query)], dtype=np.float32)
    faiss.normalize_L2(q)
    D, I = index.index.search(q, max(1, k))
    hits: List[Dict[str, Any]] = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue
        md = index.metadatas[idx]
        hits.append({"score": float(score), **md})
    return hits


# ---------------- Optional LLM answer ----------------
def answer_with_context(query: str, hits: List[Dict[str, Any]]) -> str:
    """
    Uses OpenAI chat if OPENAI_API_KEY is set. Otherwise returns a stitched summary.
    Adds inline citations [1], [2] tied to the blocks we include.
    """
    blocks = []
    for i, h in enumerate(hits, 1):
        text = (h.get("text", "") or "")[:1500]
        blocks.append(f"[{i}] ({h.get('source','?')})\n{text}")
    context = "\n\n".join(blocks) if blocks else "(no context)"

    if os.getenv("OPENAI_API_KEY"):
        client = OpenAI()
        sys = (
            "You are a precise assistant. Use ONLY the provided context to answer. "
            "If unsure, say you don't know. Add citations like [1], [2] tied to the blocks."
        )
        user = f"Question: {query}\n\nContext:\n{context}"
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
            temperature=0.2,
        )
        return resp.choices[0].message.content

    # Fallback (no API key): simple stitched answer
    if not hits:
        return "I couldn't find relevant passages in the indexed documents."
    pieces = []
    for i, h in enumerate(hits[:3], 1):
        snippet = (h.get("text", "") or "")
        if len(snippet) > 450:
            snippet = snippet[:450] + "…"
        pieces.append(f"[{i}] {h.get('source','?')}: {snippet}")
    return "Here’s what I found:\n\n" + "\n\n".join(pieces)
