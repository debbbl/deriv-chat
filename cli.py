"""CLI entrypoint for the support-answer service."""

from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

from app.api import SupportService


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ask the support-answer service a question.")
    parser.add_argument("question", help="Question to ask the knowledge base.")
    args = parser.parse_args()

    try:
        service = SupportService()
        response = service.ask(args.question)
    except Exception as exc:  # noqa: BLE001 - CLI reports load errors with exit code 1
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1

    print(json.dumps(response.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
