"""BM25 retrieval with optional embedding re-ranking."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from app.loader import entry_text


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalize_bm25(raw_score: float, k: float = 5.0) -> float:
    if raw_score <= 0:
        return 0.0
    return float(raw_score / (raw_score + k))


@dataclass
class RetrievedDoc:
    id: str
    title: str
    text: str
    score: float
    snippet: str


class Retriever:
    """Index KB documents and retrieve top-k passages for a question."""

    def __init__(self, documents: Sequence[dict], use_embeddings: bool | None = None) -> None:
        self.documents = list(documents)
        self.use_embeddings = (
            use_embeddings
            if use_embeddings is not None
            else os.getenv("USE_EMBEDDINGS", "false").lower() == "true"
        )
        self._bm25_k = float(os.getenv("BM25_NORM_K", "5.0"))
        self._corpus_tokens = [_tokenize(entry_text(doc)) for doc in self.documents]
        self._bm25 = BM25Okapi(self._corpus_tokens)
        self._embedding_model = None
        self._doc_embeddings = None

        if self.use_embeddings:
            self._init_embeddings()

    def _init_embeddings(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        texts = [entry_text(doc) for doc in self.documents]
        self._doc_embeddings = self._embedding_model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def _rerank_with_embeddings(
        self, question: str, candidates: List[RetrievedDoc]
    ) -> List[RetrievedDoc]:
        if not candidates or self._embedding_model is None or self._doc_embeddings is None:
            return candidates

        query_embedding = self._embedding_model.encode(
            [question], normalize_embeddings=True, show_progress_bar=False
        )[0]

        id_to_index = {doc["id"]: idx for idx, doc in enumerate(self.documents)}
        scored: List[RetrievedDoc] = []
        for candidate in candidates:
            doc_index = id_to_index[candidate.id]
            score = self._cosine_similarity(query_embedding, self._doc_embeddings[doc_index])
            scored.append(
                RetrievedDoc(
                    id=candidate.id,
                    title=candidate.title,
                    text=candidate.text,
                    score=float(max(0.0, min(1.0, score))),
                    snippet=candidate.snippet,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored

    def retrieve(self, question: str, top_k: int = 3) -> List[RetrievedDoc]:
        query_tokens = _tokenize(question)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(raw_scores)), key=lambda idx: raw_scores[idx], reverse=True
        )[:top_k]

        results: List[RetrievedDoc] = []
        for idx in ranked_indices:
            doc = self.documents[idx]
            raw_score = float(raw_scores[idx])
            normalized = _normalize_bm25(raw_score, self._bm25_k)
            results.append(
                RetrievedDoc(
                    id=doc["id"],
                    title=doc["title"],
                    text=doc["text"],
                    score=normalized,
                    snippet=doc["text"][:200],
                )
            )

        if self.use_embeddings:
            results = self._rerank_with_embeddings(question, results)

        return results
