"""Robustness and edge-case tests for the support-answer service."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest
from fastapi.testclient import TestClient

from app.api import SupportService, app, get_service
from app.loader import KBValidationError, load_kb
from app.llm_composer import compose_with_llm
from app.support_check import SupportResult


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "kb_test.json"


@pytest.fixture(autouse=True)
def offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_LLM", "false")
    monkeypatch.setenv("USE_EMBEDDINGS", "false")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    get_service.cache_clear()


@pytest.fixture
def test_documents() -> list[dict]:
    with FIXTURE_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def test_service(test_documents: list[dict]) -> SupportService:
    service = SupportService.__new__(SupportService)
    service.documents = test_documents
    from app.retriever import Retriever
    from app.support_check import SupportChecker

    service.retriever = Retriever(test_documents, use_embeddings=False)
    service.support_checker = SupportChecker(test_documents)
    service.use_llm = False
    return service


def test_empty_question_abstains(test_service: SupportService) -> None:
    response = test_service.ask("")
    assert response.decision == "abstain"
    assert "knowledge base" in response.answer.lower()


def test_whitespace_question_abstains(test_service: SupportService) -> None:
    response = test_service.ask("   ")
    assert response.decision == "abstain"


def test_off_topic_question_abstains(test_service: SupportService) -> None:
    response = test_service.ask("What is the weather in Tokyo?")
    assert response.decision == "abstain"


def test_invalid_kb_schema_raises() -> None:
    bad_payload = json.dumps([{"id": "x", "title": "Missing text field"}])
    with patch("pathlib.Path.exists", return_value=True):
        with patch("pathlib.Path.open", mock_open(read_data=bad_payload)):
            with pytest.raises(KBValidationError):
                load_kb("fake.json")


def test_missing_kb_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_kb(str(tmp_path / "missing.json"))


def test_llm_fallback_without_api_key(test_documents: list[dict]) -> None:
    from app.retriever import Retriever

    retrieved = Retriever(test_documents, use_embeddings=False).retrieve(
        "How do I reset my password?"
    )
    support = SupportResult(supported=True, support_score=0.5, reason="ok")
    with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
        result = compose_with_llm("How do I reset my password?", retrieved, support)
    assert result.decision == "answer"
    assert result.answer


def test_api_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["kb_docs"] >= 1


def test_api_ask_response_schema() -> None:
    client = TestClient(app)
    response = client.post("/ask", json={"question": "How do I reset my password?"})
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"question", "decision", "answer", "citations", "debug"}
    assert set(body["debug"].keys()) == {"retrieved_ids", "support_score"}
    assert body["decision"] in {"answer", "abstain"}


def test_api_bm25_latency_under_500ms() -> None:
    import time

    client = TestClient(app)
    start = time.perf_counter()
    response = client.post("/ask", json={"question": "How do I reset my password?"})
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert response.status_code == 200
    assert elapsed_ms < 500, f"Expected <500ms, got {elapsed_ms:.1f}ms"


def test_startup_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USE_LLM", raising=False)
    monkeypatch.delenv("USE_EMBEDDINGS", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("KB_PATH", raising=False)
    service = SupportService()
    assert service.use_llm is False
    assert len(service.documents) >= 1
