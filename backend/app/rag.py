"""RAG over the game bible: Markdown -> chunks (one per '### ' entry) -> BGE-small embeddings -> Chroma.
Embeddings run on the CPU (the GPU is busy with SDXL and the LLM); 30 chunks index in about a second."""
import hashlib
import re
import threading

import chromadb
from chromadb.config import Settings

from .config import DATA, MODELS

BIBLE_DIR = DATA / "bible"
CHROMA_DIR = DATA / "chroma"
EMBED_DIR = MODELS / "embed" / "bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # BGE retrieval instruction

_lock = threading.Lock()
_model = None
_coll = None


def _embedder():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(str(EMBED_DIR), device="cpu")
    return _model


def _collection():
    global _coll
    if _coll is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
        _coll = client.get_or_create_collection("game_bible", metadata={"hnsw:space": "cosine"})
    return _coll


def chunk_markdown(text: str, source: str) -> list[dict]:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    chunks, section, title, buf = [], "", "", []

    def flush():
        body = "\n".join(buf).strip()
        if title and body:
            chunks.append({"id": hashlib.sha1(f"{source}|{section}|{title}".encode()).hexdigest()[:16],
                           "text": f"{section} > {title}\n{body}", "section": section, "title": title,
                           "source": source})

    for line in text.splitlines():
        if line.startswith("## "):
            flush(); buf = []; section = line[3:].strip(); title = ""
        elif line.startswith("### "):
            flush(); buf = []; title = line[4:].strip()
        elif not line.startswith("# "):
            buf.append(line)
    flush()
    return chunks


def reindex() -> dict:
    with _lock:
        chunks = []
        for f in sorted(BIBLE_DIR.glob("*.md")):
            chunks += chunk_markdown(f.read_text(encoding="utf-8"), f.name)
        coll = _collection()
        existing = coll.get()["ids"]
        if existing:
            coll.delete(ids=existing)
        if chunks:
            emb = _embedder().encode([c["text"] for c in chunks], normalize_embeddings=True).tolist()
            coll.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks], embeddings=emb,
                     metadatas=[{k: c[k] for k in ("section", "title", "source")} for c in chunks])
        return {"chunks": len(chunks), "files": [f.name for f in BIBLE_DIR.glob("*.md")]}


def retrieve(query: str, k: int = 4) -> list[dict]:
    coll = _collection()
    if coll.count() == 0:
        reindex()
    q = _embedder().encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
    r = coll.query(query_embeddings=q, n_results=min(k, coll.count()))
    return [{"text": d, "title": m["title"], "section": m["section"], "score": round(1 - dist, 3)}
            for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def section_text(section_prefix: str) -> str:
    """All chunks of a section (e.g. 'Items'), for rules the output rail checks against."""
    coll = _collection()
    if coll.count() == 0:
        reindex()
    got = coll.get()
    return "\n\n".join(d for d, m in zip(got["documents"], got["metadatas"]) if m["section"].startswith(section_prefix))
