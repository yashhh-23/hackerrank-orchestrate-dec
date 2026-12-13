# Marketing Campaign Budget Allocation Agent & Evaluator

## Architecture

- **Deterministic Baseline & `as_of`-Gated Data Layer** (`agent/tools/data_layer.py`, `performance.py`, `calc.py`, `creative.py`): Filters every record by `reported_on <= as_of` (and `effective_on <= as_of` for `ad_limits`) with deterministic latest-snapshot tie-breaking.
- **Rate-Limited Multi-Provider Client** (`agent/llm.py`, `agent/rate_limiter.py`): Token-bucket throttling per provider, `Retry-After` + exponential backoff with jitter, input-hash disk caching (`.cache/llm/`), `temperature=0`, and per-call token/cost logging (`traces/usage_log.jsonl`). Supports local **Ollama** (`OLLAMA_BASE_URL`, e.g., Kaggle 2x T4 with `qwen3.8:27b` planner + `gemma4:26b-a4b`/`gpt-oss:20b` critic/judge) as well as cloud free-tier routing (**Groq** → **OpenRouter** → **Google AI Studio** for planner/repair; **OpenRouter** → **NVIDIA NIM** → **Groq** for 2nd-family critic/judge; **Google Flash-Lite** + Groq `whisper-large-v3-turbo` for creative cards).
- **Precomputed Briefs & Creative Cards** (`creative_cards/precompute_briefs.py`, `precompute_cards.py`): Parses campaign briefs with verbatim number/date cross-checking and builds multimodal Creative Cards (native Gemini video+audio, with Groq `whisper-large-v3-turbo` fallback).
- **Agent Loop, Ledger, Conditional Critic & Validator** (`agent/planner.py`, `ledger.py`, `critic.py`, `validator.py`, `writer.py`):
  - Evidence Ledger verifies every number and cited `source_id`.
  - Conditional Critic (2nd model family) triggers only on risk flags (A/B test, peer benchmark, pending/partial outcomes, unallocated budget / proposed test, creative/timestamp/non-English scope, validator warning/repair), up to 2 loops.
  - Deterministic Validator enforces eligibility, scope/ad caps, budget reconciliation, and schema, with up to 2 targeted repair turns.
  - Per-case traces & checkpoints saved in `traces/{case_id}.json`.
- **Independent Evaluator** (`evaluation/main.py`): Rebuilds ground truth directly from raw SQLite/CSV files without importing `agent/tools/`, runs hard checks, negative-evidence & retrieval audits, anti-hardcoding lint, 2nd-family LLM Judge, scoped VLM re-check, and generates `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup

```bash
pip install -r code/requirements.txt
cp code/.env.example code/.env
# Fill in GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, NVIDIA_API_KEY
```

Ensure `ffmpeg` is installed on `PATH` for video audio fallback and keyframe extraction.

## Precompute (Run Once)

```bash
python code/creative_cards/precompute_briefs.py
python code/creative_cards/precompute_cards.py
```

## Run Agent & Evaluator

```bash
# Reproduce output.csv at repository root
python code/main.py

# Run independent evaluator & generate evaluation/evaluation.md + evaluation/usage_report.md
python code/evaluation/main.py

# Run calibration & mutation checks on the 37 worked samples
python code/evaluation/mutations/calibrate.py

# Run unit tests
pytest code/tests -v
```

## Reproducibility & Nondeterminism

- All LLM/VLM/Whisper requests use `temperature=0` and are cached by input hash under `code/.cache/llm/`, so reruns reproduce `output.csv` deterministically from cache.
- Fresh uncached API runs may vary slightly due to provider-side floating-point nondeterminism or fallback routing under rate limits; deterministic validator & repair loops enforce hard budget, cap, and citation invariants on every case.
