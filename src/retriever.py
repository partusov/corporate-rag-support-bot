"""BM25 retriever with relevance thresholding and vector-store extension hook."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from src.chunker import DocumentChunk

STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "ли", "если",
    "уже", "или", "ни", "быть", "был", "него", "до", "вас", "для", "при",
    "это", "где", "сколько", "какой", "какие", "можно", "нужно", "the", "is",
    "in", "to", "of", "and", "for", "on", "with", "how", "what", "when",
}


def tokenize(text: str) -> list[str]:
    """Tokenize Russian/English text with lightweight suffix trimming for inflection matching."""
    raw_tokens = re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9]+", text.lower().replace("ё", "е"))
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 or tok in STOPWORDS:
            continue
        # Lightweight stemming for Russian/English word forms
        stem = tok[:6] if len(tok) >= 6 else (tok[:4] if len(tok) == 5 else tok)
        tokens.append(stem)
    return tokens


@dataclass(frozen=True)
class RetrievalHit:
    chunk: DocumentChunk
    score: float
    matched_terms: int


class RetrieverProtocol(Protocol):
    """Extension interface for plugging in vector embeddings (e.g., Qdrant, pgvector)."""

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]: ...


class BM25Retriever:
    """Zero-dependency BM25 retriever for local execution and deterministic CI evals."""

    def __init__(self, chunks: list[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = [
            tokenize(f"{c.section} {c.text}") for c in chunks
        ]
        self.doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens: list[int] = [len(toks) for toks in self.doc_tokens]
        self.avgdl: float = sum(self.doc_lens) / max(1, len(self.doc_lens))

        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            for term in freqs:
                df[term] += 1
        self.idf: dict[str, float] = {}
        n_docs = len(chunks)
        for term, freq in df.items():
            self.idf[term] = math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        q_terms = tokenize(query)
        if not q_terms or not self.chunks:
            return []

        unique_q = set(q_terms)
        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(self.chunks):
            freqs = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            matched = 0
            for term in unique_q:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                matched += 1
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / max(1.0, self.avgdl)))
                score += idf * (tf * (self.k1 + 1)) / denom
            if score > 0:
                hits.append(RetrievalHit(chunk=chunk, score=round(score, 4), matched_terms=matched))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
