"""Evaluation script for answer/abstain decisions and citation coverage."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api import SupportService  # noqa: E402


@dataclass
class EvalCase:
    question: str
    expected_decision: str


EVAL_CASES = [
    EvalCase("How do I reset my password?", "answer"),
    EvalCase("How do I enable 2FA?", "answer"),
    EvalCase(
        "Can you guarantee my withdrawal finishes in 2 hours?",
        "abstain",
    ),
    EvalCase("What tax advice do you provide?", "abstain"),
    EvalCase("Can support change my email address for me?", "abstain"),
    EvalCase("How do I close my account?", "answer"),
    EvalCase("How do I update my residential address?", "answer"),
    EvalCase("What is the weather in Tokyo?", "abstain"),
]


def main() -> None:
    load_dotenv()
    os.environ.setdefault("USE_LLM", "false")
    os.environ.setdefault("USE_EMBEDDINGS", "false")

    service = SupportService()
    correct = 0
    answered = 0
    cited = 0

    print("Evaluation Results")
    print("=" * 72)
    for case in EVAL_CASES:
        response = service.ask(case.question)
        is_correct = response.decision == case.expected_decision
        correct += int(is_correct)

        citation_note = ""
        if response.decision == "answer":
            answered += 1
            if len(response.citations) >= 1:
                cited += 1
                citation_note = "citations=yes"
            else:
                citation_note = "citations=no"

        status = "PASS" if is_correct else "FAIL"
        print(
            f"[{status}] expected={case.expected_decision:<7} "
            f"actual={response.decision:<7} {citation_note}"
        )
        print(f"  Q: {case.question}")

    total = len(EVAL_CASES)
    accuracy = (correct / total) * 100 if total else 0.0
    citation_rate = (cited / answered * 100) if answered else 0.0

    print("=" * 72)
    print(f"Answer/Abstain Accuracy: {correct}/{total} correct ({accuracy:.1f}%)")
    print(
        "Citation Present Rate  : "
        f"{citation_rate:.0f}% of answered questions had >= 1 citation"
    )


if __name__ == "__main__":
    main()
