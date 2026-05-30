"""Load and validate the knowledge base from disk."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, List


REQUIRED_FIELDS = ("id", "title", "text")


class KBValidationError(ValueError):
    """Raised when a knowledge base entry fails schema validation."""


def load_kb(kb_path: str | None = None) -> List[dict]:
    """Read kb.json, validate schema, and return a list of document dicts."""
    path = Path(kb_path or os.getenv("KB_PATH", "./kb.json"))
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {path}")

    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise KBValidationError("Knowledge base must be a JSON array of documents.")

    validated: List[dict] = []
    for index, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise KBValidationError(
                f"Entry at index {index} is not an object: {entry!r}"
            )
        missing = [field for field in REQUIRED_FIELDS if field not in entry]
        if missing:
            raise KBValidationError(
                f"Entry at index {index} missing required fields {missing}: {entry!r}"
            )
        invalid_types = [
            field
            for field in REQUIRED_FIELDS
            if not isinstance(entry[field], str)
        ]
        if invalid_types:
            raise KBValidationError(
                f"Entry at index {index} has non-string fields {invalid_types}: {entry!r}"
            )
        validated.append(
            {
                "id": entry["id"],
                "title": entry["title"],
                "text": entry["text"],
            }
        )

    return validated


def entry_text(entry: dict[str, Any]) -> str:
    """Combine title and body for indexing."""
    return f"{entry['title']} {entry['text']}"
