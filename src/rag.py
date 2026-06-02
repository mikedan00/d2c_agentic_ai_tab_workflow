from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import DATA_DIR


@dataclass
class RetrievedChunk:
    source: str
    text: str
    score: float


class SimpleRAG:
    """Lightweight local RAG. Replace this with Chroma/Qdrant in production."""

    def __init__(self, paths: list[Path] | None = None):
        self.paths = paths or [DATA_DIR / "knowledge_base.md"]
        self.chunks: List[RetrievedChunk] = []
        texts: list[str] = []
        for path in self.paths:
            if path.exists():
                raw = path.read_text(encoding="utf-8")
                for i, chunk in enumerate(self._split(raw)):
                    texts.append(chunk)
                    self.chunks.append(RetrievedChunk(f"{path.name}#{i}", chunk, 0.0))
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(texts) if texts else None

    @staticmethod
    def _split(text: str, max_chars: int = 800) -> list[str]:
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks: list[str] = []
        buf = ""
        for p in paras:
            if len(buf) + len(p) > max_chars and buf:
                chunks.append(buf)
                buf = p
            else:
                buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            chunks.append(buf)
        return chunks

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        if self.matrix is None or not self.chunks:
            return []
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self.matrix)[0]
        idxs = sims.argsort()[::-1][:k]
        return [RetrievedChunk(self.chunks[i].source, self.chunks[i].text, float(sims[i])) for i in idxs]
