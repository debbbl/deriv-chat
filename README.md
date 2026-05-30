# RAG Support-Answer Service

Production-grade, offline-first support Q&A over a local JSON knowledge base. The pipeline is strictly:

`LOAD_KB -> RETRIEVE -> CHECK_SUPPORT -> ANSWER | ABSTAIN`

Answers are never generated before retrieval completes, and the service abstains when evidence is insufficient.

## Setup

Requirements: Python 3.11+

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
cp .env.example .env          # optional; defaults work offline
```

Environment variables (all optional for offline BM25 mode):

| Variable | Default | Description |
|---|---|---|
| `KB_PATH` | `./kb.json` | Path to knowledge base JSON |
| `SUPPORT_THRESHOLD` | `0.05` | Minimum normalized top-1 retrieval score |
| `USE_EMBEDDINGS` | `false` | Re-rank BM25 hits with `all-MiniLM-L6-v2` |
| `USE_LLM` | `false` | Use Gemini for answer composition |
| `GEMINI_API_KEY` | _(empty)_ | Google AI Studio API key for LLM mode |

## Run (API + CLI)

**Quick start (CLI):**
```bash
python cli.py "How do I reset my password?"
```

### API

```bash
uvicorn app.api:app --reload
```

- `GET /health` → `{"status": "ok", "kb_docs": 6}`
- `POST /ask` with body `{"question": "How do I reset my password?"}`

Example response:

```json
{
  "question": "How do I reset my password?",
  "decision": "answer",
  "answer": "...",
  "citations": [{"id": "doc_1", "title": "Password reset", "snippet": "..."}],
  "debug": {"retrieved_ids": ["doc_1"], "support_score": 0.42}
}
```

### CLI

```bash
python cli.py "How do I reset my password?"
python cli.py "What tax advice do you provide?"
```

Prints formatted JSON to stdout. Exit code `0` for answer or abstain; exit code `1` on KB load errors.

## Support Check Logic

Before composing an answer, the service checks whether retrieved evidence is strong enough:

1. **Retrieval score threshold** — abstain if the top passage normalized BM25 score is below `SUPPORT_THRESHOLD` (default `0.05`). Scores are normalized via `score / (score + K)` so they fall in `[0, 1]`.
2. **Keyword overlap** — abstain if the question and top passage share fewer than one non-stopword token (e.g. off-topic queries with no lexical overlap).
3. **KB policy guard** — the "Unsupported request types" document is parsed at startup to derive abstain rules for tax advice, legal advice, and processing-time guarantees. These rules are data-driven from the KB, not hardcoded answers.
4. **Content-token grounding** — abstain if the question contains distinctive tokens (length ≥ 4) that do not appear in the top passage (e.g. "email" when the matched doc only covers residential address changes).
5. **Email-change intent** — abstain if the question asks to change/update an email address but the top passage does not describe email changes (avoids false positives from unrelated "email address" mentions).
6. **Agent-action requests** — abstain if the user asks support to perform an action on their behalf unless the top passage explicitly states support can perform that action.

If any check fails, the service returns the standard abstain message and empty citations.

## Chunking Decision

Documents in `kb.json` are short, single-topic articles (typically one paragraph). Chunking is **not** applied because:

- Each article covers one support topic end-to-end.
- Splitting would fragment context and increase false abstains.
- BM25 over full documents is fast enough for this corpus size.

## Modes (rule-based / LLM)

### Rule-based (default)

Always available, no API keys required. When supported, relevant sentences are extracted from retrieved passages and returned with citations.

### Embeddings mode (`USE_EMBEDDINGS=true`)

BM25 retrieves candidates, then `sentence-transformers/all-MiniLM-L6-v2` re-ranks them by cosine similarity. Scores become cosine values in `[0, 1]`.

### LLM mode (`USE_LLM=true`)

Uses **Gemini 3.5 Flash** (`gemini-3.5-flash`) via the `google-genai` SDK per [`gemini_doc/llm_setup_guide.md`](gemini_doc/llm_setup_guide.md):

```python
client.models.generate_content(
    model="gemini-3.5-flash",
    contents=f"Context:\n{passages}\n\nQuestion: {question}",
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=300,
    ),
)
```

Temperature is left at the default `1.0` per the Gemini 3 guide. If `GEMINI_API_KEY` is missing or the call fails, the service silently falls back to the rule-based composer.

## Tests

```bash
pytest tests/ -v
```

Tests use `tests/fixtures/kb_test.json` (not the production `kb.json`) for hermetic coverage of answer, abstain, citations, loader disk reads, and fallback messaging.

## Eval

```bash
python eval/eval.py
```

Runs 8 labeled questions and reports:

- Answer/Abstain accuracy
- Citation present rate for answered questions

Target: ≥ 80% decision accuracy in BM25 offline mode.

## Validation

From a clean checkout (after `pip install -r requirements.txt`):

```bash
# 1. Unit + integration tests (KB load, answer, abstain, schema, latency)
pytest tests/ -v

# 2. Labeled eval set with accuracy + citation metrics
python eval/eval.py

# 3. Smoke: answerable question returns citations
python cli.py "How do I reset my password?"

# 4. Smoke: unsupported question abstains
python cli.py "What tax advice do you provide?"
```

Expected: all tests pass, eval ≥ 80% accuracy, password question → `decision: answer` with ≥ 1 citation, tax question → `decision: abstain`.

## Repository contents

| Path | Purpose |
|------|---------|
| `app/` | Source code (loader, retriever, support check, composer, API) |
| `cli.py` | CLI run command |
| `kb.json` | Sample knowledge base |
| `tests/` | Pytest suite + fixtures |
| `eval/eval.py` | Evaluation script |
| `requirements.txt` | Dependencies |
| `.env.example` | Optional env vars (no secrets) |
| `README.md` | Setup, run, validation instructions |
