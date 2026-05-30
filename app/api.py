"""FastAPI application and shared ask pipeline."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from app.composer import compose
from app.llm_composer import compose_with_llm
from app.loader import load_kb
from app.retriever import Retriever
from app.support_check import SupportChecker

load_dotenv()


class AskRequest(BaseModel):
    question: str


class Citation(BaseModel):
    id: str
    title: str
    snippet: str


class DebugInfo(BaseModel):
    retrieved_ids: list[str]
    support_score: float


class AskResponse(BaseModel):
    question: str
    decision: Literal["answer", "abstain"]
    answer: str
    citations: list[Citation]
    debug: DebugInfo


class HealthResponse(BaseModel):
    status: str
    kb_docs: int


class SupportService:
    """End-to-end LOAD_KB -> RETRIEVE -> CHECK_SUPPORT -> ANSWER | ABSTAIN pipeline."""

    def __init__(self) -> None:
        self.documents = load_kb()
        self.retriever = Retriever(self.documents)
        self.support_checker = SupportChecker(self.documents)
        self.use_llm = os.getenv("USE_LLM", "false").lower() == "true"

    def ask(self, question: str) -> AskResponse:
        retrieved = self.retriever.retrieve(question, top_k=3)
        support = self.support_checker.check(question, retrieved)

        if self.use_llm:
            composed = compose_with_llm(question, retrieved, support)
        else:
            composed = compose(question, retrieved, support)

        return AskResponse(
            question=question,
            decision=composed.decision,  # type: ignore[arg-type]
            answer=composed.answer,
            citations=[Citation(**item) for item in composed.citations],
            debug=DebugInfo(
                retrieved_ids=[doc.id for doc in retrieved],
                support_score=support.support_score,
            ),
        )


@lru_cache(maxsize=1)
def get_service() -> SupportService:
    return SupportService()


app = FastAPI(title="RAG Support Answer Service")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = get_service()
    return HealthResponse(status="ok", kb_docs=len(service.documents))


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    service = get_service()
    return service.ask(request.question.strip())
