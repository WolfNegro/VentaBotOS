# -*- coding: utf-8 -*-
import os, io, re, json, pickle, math
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss

# Embeddings
from sentence_transformers import SentenceTransformer

# Lectura de archivos
from pypdf import PdfReader
from docx import Document as DocxDocument

DATA_DIR   = Path("data/rag")
DOCS_DIR   = DATA_DIR / "docs"
INDEX_DIR  = DATA_DIR / "index"
INDEX_FILE = INDEX_DIR / "faiss.index"
META_FILE  = INDEX_DIR / "meta.pkl"

EMB_MODEL_NAME = os.getenv("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

def _clean_text(t: str) -> str:
    t = t.replace("\x00", " ").strip()
    t = re.sub(r"\s+\n", "\n", t)
    t = re.sub(r"\n\s+", "\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()

def _read_txt(path: Path) -> str:
    try_enc = ["utf-8", "latin-1", "cp1252"]
    for enc in try_enc:
        try:
            return path.read_text(encoding=enc, errors="ignore")
        except Exception:
            continue
    return path.read_text(errors="ignore")

def _read_pdf(path: Path) -> str:
    out = []
    with path.open("rb") as f:
        pdf = PdfReader(f)
        for p in pdf.pages:
            try:
                out.append(p.extract_text() or "")
            except Exception:
                pass
    return "\n".join(out)

def _read_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    return "\n".join([p.text for p in doc.paragraphs])

def load_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in [".txt", ".md"]:
        return _read_txt(path)
    if ext == ".pdf":
        return _read_pdf(path)
    if ext in [".docx", ".doc"]:
        return _read_docx(path)
    return ""

def chunk_text(text: str, max_chars: int = 800, overlap: int = 150) -> List[str]:
    text = _clean_text(text)
    if len(text) <= max_chars:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
        if start < 0: start = 0
    return [c for c in chunks if c]

class RAGStore:
    def __init__(self,
                 docs_dir: Path = DOCS_DIR,
                 index_file: Path = INDEX_FILE,
                 meta_file: Path = META_FILE,
                 emb_model: str = EMB_MODEL_NAME):
        self.docs_dir   = Path(docs_dir)
        self.index_file = Path(index_file)
        self.meta_file  = Path(meta_file)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.index_file.parent.mkdir(parents=True, exist_ok=True)

        self.model = SentenceTransformer(emb_model)
        self.dim   = self.model.get_sentence_embedding_dimension()
        self.index = None
        self.meta: List[Dict[str, Any]] = []

        if self.index_file.exists() and self.meta_file.exists():
            self._load()
        else:
            self.index = faiss.IndexFlatIP(self.dim)  # cosine via normalized vectors

    def _save(self):
        faiss.write_index(self.index, str(self.index_file))
        with self.meta_file.open("wb") as f:
            pickle.dump(self.meta, f)

    def _load(self):
        self.index = faiss.read_index(str(self.index_file))
        with self.meta_file.open("rb") as f:
            self.meta = pickle.load(f)

    @staticmethod
    def _embed_preproc(vecs: np.ndarray) -> np.ndarray:
        # normalize to unit length (cosine)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        return vecs / norms

    def _embed(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
        return self._embed_preproc(embs.astype("float32"))

    def add_files(self, filepaths: List[str]) -> Dict[str, Any]:
        added, skipped = 0, 0
        new_texts, new_meta = [], []

        for fp in filepaths:
            p = Path(fp)
            if not p.exists():
                skipped += 1
                continue
            raw = load_file(p)
            if not raw:
                skipped += 1
                continue
            chunks = chunk_text(raw, max_chars=800, overlap=150)
            for i, ch in enumerate(chunks):
                new_texts.append(ch)
                new_meta.append({
                    "source": str(p.name),
                    "path": str(p.resolve()),
                    "chunk_id": i,
                    "n_chunks": len(chunks),
                })
            added += 1

        if new_texts:
            embs = self._embed(new_texts)
            self.index.add(embs)
            self.meta.extend([{"text": t, **m} for t, m in zip(new_texts, new_meta)])
            self._save()

        return {"files_added": added, "files_skipped": skipped, "chunks": len(new_texts)}

    def rebuild_from_docs_dir(self) -> Dict[str, Any]:
        texts, metas = [], []
        for p in self.docs_dir.rglob("*"):
            if p.is_dir(): continue
            raw = load_file(p)
            if not raw: continue
            chunks = chunk_text(raw, max_chars=800, overlap=150)
            for i, ch in enumerate(chunks):
                texts.append(ch)
                metas.append({
                    "source": p.name,
                    "path": str(p.resolve()),
                    "chunk_id": i,
                    "n_chunks": len(chunks),
                })
        self.index = faiss.IndexFlatIP(self.dim)
        if texts:
            embs = self._embed(texts)
            self.index.add(embs)
            self.meta = [{"text": t, **m} for t, m in zip(texts, metas)]
        else:
            self.meta = []
        self._save()
        return {"docs_indexed": len(texts), "files_found": len(set([m["path"] for m in metas]))}

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = self._embed([query])
        scores, idxs = self.index.search(q, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1: continue
            m = self.meta[idx]
            results.append({
                "score": float(score),
                "text": m["text"],
                "source": m["source"],
                "path": m["path"],
                "chunk_id": m["chunk_id"],
                "n_chunks": m["n_chunks"],
            })
        return results

# Utilidad para formatear contexto para el prompt
def build_context_snippets(hits: List[Dict[str, Any]]) -> str:
    parts = []
    for h in hits:
        header = f"[{h['source']} · chunk {h['chunk_id']+1}/{h['n_chunks']}]"
        parts.append(header + "\n" + h["text"])
    return "\n\n---\n\n".join(parts)
