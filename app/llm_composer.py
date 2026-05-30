"""Optional Gemini-based answer composition."""

from __future__ import annotations

import logging
import os
from typing import List

from app.composer import ComposedAnswer, compose
from app.retriever import RetrievedDoc
from app.support_check import SupportResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a support assistant. Answer ONLY using the provided context passages. "
    "If the context does not contain the answer, say you don't know. "
    "Never invent policies, timings, or steps not present in the context."
)


def _format_passages(retrieved: List[RetrievedDoc]) -> str:
    blocks = []
    for doc in retrieved:
        blocks.append(f"[{doc.id}] {doc.title}\n{doc.text}")
    return "\n\n".join(blocks)


def compose_with_llm(
    question: str,
    retrieved: List[RetrievedDoc],
    support: SupportResult,
) -> ComposedAnswer:
    """Generate an answer with Gemini when configured, else rule-based fallback."""
    if not support.supported:
        return compose(question, retrieved, support)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        logger.warning("GEMINI_API_KEY is missing; falling back to rule-based composer.")
        return compose(question, retrieved, support)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        passages = _format_passages(retrieved)
        user_message = f"Context:\n{passages}\n\nQuestion: {question}"

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                max_output_tokens=300,
            ),
        )

        answer_text = (response.text or "").strip()
        if not answer_text:
            raise ValueError("Gemini returned an empty response.")

        citations = [
            {"id": doc.id, "title": doc.title, "snippet": doc.snippet}
            for doc in retrieved
        ]
        return ComposedAnswer(
            decision="answer",
            answer=answer_text,
            citations=citations,
        )
    except Exception as exc:  # noqa: BLE001 - fallback must never crash pipeline
        logger.warning("LLM composition failed (%s); falling back to rule-based composer.", exc)
        return compose(question, retrieved, support)
