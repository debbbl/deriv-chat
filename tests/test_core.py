"""Core tests for the RAG support-answer service."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest

from app.api import SupportService
from app.composer import compose
from app.loader import load_kb
from app.retriever import Retriever
from app.support_check import SupportChecker


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "kb_test.json"


@pytest.fixture
def test_documents() -> list[dict]:
    with FIXTURE_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def test_service(test_documents: list[dict]) -> SupportService:
    service = SupportService.__new__(SupportService)
    service.documents = test_documents
    service.retriever = Retriever(test_documents, use_embeddings=False)
    service.support_checker = SupportChecker(test_documents)
    service.use_llm = False
    return service


def test_1_answerable_question_returns_answer(test_service: SupportService) -> None:
    response = test_service.ask("How do I reset my password?")
    assert response.decision == "answer"


def test_2_unanswerable_question_returns_abstain(test_service: SupportService) -> None:
    response = test_service.ask("What tax advice do you provide?")
    assert response.decision == "abstain"


def test_3_answered_question_has_citations(test_service: SupportService) -> None:
    response = test_service.ask("How do I reset my password?")
    assert response.decision == "answer"
    assert len(response.citations) >= 1


def test_4_loader_reads_from_disk(test_documents: list[dict]) -> None:
    payload = json.dumps(test_documents)
    with patch("pathlib.Path.exists", return_value=True):
        with patch("pathlib.Path.open", mock_open(read_data=payload)):
            loaded = load_kb("fake-path.json")
    assert loaded == test_documents
    assert loaded[0]["title"] == "Password reset"


def test_5_abstain_contains_fallback_fragment(test_service: SupportService) -> None:
    response = test_service.ask("What tax advice do you provide?")
    assert response.decision == "abstain"
    assert "knowledge base" in response.answer.lower()


def test_compose_abstain_message() -> None:
    from app.support_check import SupportResult

    result = compose(
        "unknown topic",
        [],
        SupportResult(supported=False, support_score=0.0, reason="none"),
    )
    assert result.decision == "abstain"
    assert "knowledge base" in result.answer
