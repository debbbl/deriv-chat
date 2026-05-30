"""Rule-based answer composition from retrieved passages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from app.retriever import RetrievedDoc
from app.support_check import SupportResult, _content_tokens, _tokenize


ABSTAIN_MESSAGE = (
    "I don't have enough information in the knowledge base to answer this question. "
    "Please contact human support for assistance."
)


@dataclass
class ComposedAnswer:
    decision: str
    answer: str
    citations: List[dict]


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _sentence_relevance(sentence: str, question: str) -> int:
    sentence_tokens = _tokenize(sentence)
    question_tokens = _content_tokens(question)
    if not question_tokens:
        return 0
    return sum(1 for token in question_tokens if token in sentence_tokens)


def _extract_relevant_sentences(text: str, question: str, max_sentences: int = 3) -> List[str]:
    sentences = _split_sentences(text)
    ranked = sorted(
        sentences,
        key=lambda sentence: (_sentence_relevance(sentence, question), len(sentence)),
        reverse=True,
    )
    selected: List[str] = []
    for sentence in ranked:
        if _sentence_relevance(sentence, question) > 0 or not selected:
            selected.append(sentence)
        if len(selected) >= max_sentences:
            break
    return selected or sentences[:1]


def compose(
    question: str,
    retrieved: List[RetrievedDoc],
    support: SupportResult,
) -> ComposedAnswer:
    if not support.supported:
        return ComposedAnswer(
            decision="abstain",
            answer=ABSTAIN_MESSAGE,
            citations=[],
        )

    answer_parts: List[str] = []
    citations: List[dict] = []
    seen_ids: set[str] = set()

    for index, doc in enumerate(retrieved):
        if doc.id in seen_ids:
            continue
        seen_ids.add(doc.id)
        sentences = _split_sentences(doc.text)
        ranked = sorted(
            sentences,
            key=lambda sentence: (_sentence_relevance(sentence, question), len(sentence)),
            reverse=True,
        )
        relevant = [sentence for sentence in ranked if _sentence_relevance(sentence, question) > 0]
        if not relevant and index == 0:
            relevant = ranked[:1]
        if not relevant:
            continue
        answer_parts.extend(relevant[:3])
        citations.append(
            {
                "id": doc.id,
                "title": doc.title,
                "snippet": doc.snippet,
            }
        )

    answer_text = " ".join(answer_parts).strip()
    if not answer_text and retrieved:
        answer_text = retrieved[0].text

    return ComposedAnswer(
        decision="answer",
        answer=answer_text,
        citations=citations,
    )
