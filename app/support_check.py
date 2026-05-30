"""Support threshold and grounding checks before answering."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, List, Sequence

from app.retriever import RetrievedDoc


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "who",
    "why",
    "you",
    "your",
}


@dataclass
class SupportResult:
    supported: bool
    support_score: float
    reason: str


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _content_tokens(text: str) -> set[str]:
    return {token for token in _tokenize(text) if token not in STOPWORDS and len(token) > 1}


def _shared_tokens(left: str, right: str) -> set[str]:
    return _content_tokens(left) & _content_tokens(right)


def _token_matches_passage(token: str, passage_tokens: set[str]) -> bool:
    if token in passage_tokens:
        return True
    return any(
        token in passage_token or passage_token in token
        for passage_token in passage_tokens
    )


def _question_requests_email_change(question: str) -> bool:
    tokens = _tokenize(question)
    if "email" not in tokens:
        return False
    return bool(tokens & {"change", "update", "modify", "switch"})


def _passage_supports_email_change(passage_text: str) -> bool:
    lowered = passage_text.lower()
    if "email" not in lowered:
        return False
    return any(verb in lowered for verb in ("change", "update", "modify", "switch"))


def _question_requests_agent_action(question: str) -> bool:
    lowered = question.lower()
    tokens = _content_tokens(question)
    asks_support = "support" in tokens or "agent" in tokens
    asks_on_behalf = "for me" in lowered or "for us" in lowered
    action_verbs = {"change", "update", "modify", "reset", "close", "delete"}
    has_action = bool(tokens & action_verbs)
    return (asks_support or asks_on_behalf) and has_action


def _passage_allows_agent_action(passage_text: str, question: str) -> bool:
    lowered = passage_text.lower()
    if not _question_requests_agent_action(question):
        return True
    if any(
        phrase in lowered
        for phrase in (
            "support can",
            "support agent",
            "support agents can",
            "through support",
            "contact support",
        )
    ):
        return True
    return False


def _find_policy_doc(documents: Sequence[dict]) -> dict | None:
    for doc in documents:
        combined = f"{doc['title']} {doc['text']}".lower()
        if "unsupported request" in combined or "tax advice" in combined:
            return doc
    return None


def _policy_rules_from_doc(policy_doc: dict) -> list[tuple[str, Callable[[str], bool]]]:
    """Derive abstain rules from the KB policy document text."""
    text = policy_doc["text"].lower()
    rules: list[tuple[str, Callable[[str], bool]]] = []

    if "tax advice" in text:
        rules.append(
            (
                "tax advice requests are unsupported",
                lambda question: "tax" in _tokenize(question)
                and (
                    "advice" in _tokenize(question)
                    or "provide" in _tokenize(question)
                ),
            )
        )

    if "legal advice" in text:
        rules.append(
            (
                "legal advice requests are unsupported",
                lambda question: "legal" in _tokenize(question)
                and "advice" in _tokenize(question),
            )
        )

    if "guarantees about processing times" in text or "guarantee" in text:
        guarantee_terms = {"guarantee", "guaranteed", "promise", "ensure", "assure"}
        time_terms = {
            "hour",
            "hours",
            "minute",
            "minutes",
            "day",
            "days",
            "time",
            "finish",
            "complete",
            "processing",
        }

        def _is_guarantee_request(question: str) -> bool:
            tokens = _tokenize(question)
            has_guarantee_intent = bool(tokens & guarantee_terms) or "guarantee" in question.lower()
            has_time_focus = bool(tokens & time_terms)
            return has_guarantee_intent and has_time_focus

        rules.append(
            (
                "processing-time guarantees are unsupported",
                _is_guarantee_request,
            )
        )

    return rules


class SupportChecker:
    """Evaluate whether retrieved evidence is strong enough to answer."""

    def __init__(
        self,
        documents: Sequence[dict],
        threshold: float | None = None,
    ) -> None:
        self.threshold = (
            threshold
            if threshold is not None
            else float(os.getenv("SUPPORT_THRESHOLD", "0.05"))
        )
        policy_doc = _find_policy_doc(documents)
        self._policy_rules = _policy_rules_from_doc(policy_doc) if policy_doc else []

    def check(self, question: str, retrieved: List[RetrievedDoc]) -> SupportResult:
        if not retrieved:
            return SupportResult(
                supported=False,
                support_score=0.0,
                reason="No passages were retrieved for the question.",
            )

        top = retrieved[0]
        support_score = top.score

        for reason, predicate in self._policy_rules:
            if predicate(question):
                return SupportResult(
                    supported=False,
                    support_score=support_score,
                    reason=f"Question matches unsupported KB policy: {reason}.",
                )

        if support_score < self.threshold:
            return SupportResult(
                supported=False,
                support_score=support_score,
                reason=(
                    f"Top retrieval score {support_score:.4f} is below "
                    f"threshold {self.threshold:.4f}."
                ),
            )

        passage_text = f"{top.title} {top.text}"
        overlap = _shared_tokens(question, passage_text)
        if len(overlap) < 1:
            return SupportResult(
                supported=False,
                support_score=support_score,
                reason="Question and top passage share no meaningful keywords.",
            )

        passage_tokens = _tokenize(passage_text)
        missing_distinctive = [
            token
            for token in sorted(_content_tokens(question))
            if len(token) >= 4 and not _token_matches_passage(token, passage_tokens)
        ]
        if missing_distinctive:
            return SupportResult(
                supported=False,
                support_score=support_score,
                reason=(
                    "Question asks about topics not present in the top passage: "
                    f"{', '.join(missing_distinctive)}."
                ),
            )

        if _question_requests_email_change(question) and not _passage_supports_email_change(
            passage_text
        ):
            return SupportResult(
                supported=False,
                support_score=support_score,
                reason="Question asks to change email but the top passage does not cover email changes.",
            )

        if not _passage_allows_agent_action(passage_text, question):
            return SupportResult(
                supported=False,
                support_score=support_score,
                reason="Question requests support action not described in the top passage.",
            )

        return SupportResult(
            supported=True,
            support_score=support_score,
            reason="Retrieval score and keyword grounding checks passed.",
        )
