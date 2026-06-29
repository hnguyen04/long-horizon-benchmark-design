# Evaluation Harness

A reproducible, free-tier-friendly harness that compares four **memory strategies** for LLM agents on the long-horizon benchmark, under a single unified protocol. Each test case is an *event stream* overlaid with *stage* probes; every strategy receives the identical stream, answers the identical probes, and is scored with the identical metric (step → stage → trajectory).

## Architecture

The system is decomposed into single-responsibility modules connected as a pipeline:

| Module | Responsibility |
|--|--|
| `core/` | Config loading (`config.py`) and shared data types (`Case`, `Event`, `Stage`, `RunRecord`) in `types.py`. |
| `data/loader.py` | Load cases, validate against the JSON schema, attach image assets. |
| `memory/` | The four strategies — `no_memory`, `retrieval`, `summary`, `state_update` — over a common `base` interface (`reset`, `ingest`, `answer`). |
| `models/llm.py` | Unified LLM client (Gemini-native + OpenAI-compatible) with per-run token/latency counters and a shared, per-provider `RateLimiter`. |
| `models/judge.py` | Fixed LLM judge for the semantic match types. |
| `scoring/` | `match` (six match types), `score` (step/stage/trajectory), `failure` (horizon depth + failure-mode attribution). |
| `runner/` | `orchestrate` (the full matrix: threads, checkpoint/resume) and `run_case` (one trajectory). |
| `observability/trace.py` | Console (rich) + optional Langfuse cloud tracing. |
| `metrics/`, `analysis/` | Aggregation, multi-model reports, offline re-scoring (`rescore.py`), and figure generation (`figures.py`). |
| `run.py` / `ui.py` | CLI entry point / optional Streamlit UI. |

## Setup

```bash
# 1. Python 3.10+ ; install dependencies (from the repo root)
pip install -r requirements.txt

# 2. API keys — copy the template and fill in your keys
cp .env.example .env
```

`.env` keys (only those for the providers you actually use are required):

| Key | Used for |
|--|--|
| `GEMINI_API_KEY` | Gemini subject model, the judge, and embeddings |
| `OPENAI_API_KEY` | GPT-4o-mini subject |
| `OPENROUTER_API_KEY` | Qwen subjects (via OpenRouter) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | *(optional)* cloud tracing; the harness silently no-ops if absent |

> **Benchmark data.** The test cases (`benchmark/cases/`) and image assets are not committed to Git; obtain them from the [Hugging Face dataset](https://huggingface.co/datasets/HieuNguyenDang/long-horizon-agent-memory).

## Configuration

All experiment parameters live in [`config.yaml`](config.yaml): the model list (subject / judge / embed roles), the four strategies and their hyper-parameters — `no_memory` window `K=12`; `retrieval` top-`k`=clamp(round(0.2·H), 4, 10); `summary` fold every 6 events; `update` structured JSON state — the run settings (`cases`, `models`, `throttle_rpm`, `workers`, `max_retries`, `run_label`), the scoring threshold (`fail_threshold=0.5`), and the paths.

## Running

```bash
# Full matrix (cases × strategies × models) — multi-threaded, checkpoint/resume
python experiment/run.py

# Debug a single case across all strategies
python experiment/run.py --case case-001 --strategy all

# Aggregate metrics + generate tables/figures from the saved runs
python experiment/run.py --report

# Optional: interactive UI
streamlit run experiment/ui.py
```

> On Windows, `set PYTHONIOENCODING=utf-8` before running so Vietnamese console output renders correctly.

The orchestrator writes each completed run immediately to `experiment/results/runs.jsonl`, keyed by a deterministic `run_id` (`case|strategy|model|run_label`); re-running skips finished runs, so an interrupted sweep resumes where it stopped. A failed run is logged to `failed.log` and skipped without aborting the batch. Rate limiting is applied **per provider**, so subject calls and judge/embed calls on different providers do not throttle one another.

## Outputs & offline re-scoring

Results land in `experiment/results/` (`runs.jsonl`, plus `combined/` metrics, tables, and figures after `--report`). Because each run persists the model's **raw answer** per stage, `analysis/rescore.py` re-grades the deterministic match types locally and instantly (reusing the cached judge verdicts), so a benchmark fix propagates to every run with no new API calls.

## Notes

- Each cell is run once; agreement across the four backbone models is used as a robustness signal in place of formal error bars (multi-seed estimation is future work).
- A single judge model is held fixed across all subjects, so the only varying factor in a comparison is the memory strategy.
