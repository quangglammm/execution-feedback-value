# execution-feedback-value

Experiments for Paper A, "When is early execution feedback worth acting on?". For every query we
run one shared first step, snapshot the state, and branch eight candidate team continuations from
it. Any policy can then be scored offline on the same runs, at the same total-token budget. The
headline number, information value, is how much better a controller does by looking at step 1
than a router that sees only the query.

## Layout

| Path | What |
|---|---|
| `feedback_value/records.py` | The record types shared by both halves (`Step1Record`, `EpisodeRecord`) and JSONL I/O |
| `feedback_value/runtime/` | Runs agents and candidates against benchmarks, with a token ledger |
| `feedback_value/analysis/` | Offline analysis: outcome table, features, policies, matched budget, CV, bootstrap, decision rule |
| `feedback_value/h1/` | `run.py` runs H1; `control.py` is its positive control; `analyze.py` analyses it |
| `feedback_value/whether_which/` | Tests on the H1 runs whether step 1 predicts failure but not the best candidate ([how to run it](docs/whether-or-which.md)) |
| `feedback_value/new_templates/` | H1 again with whole task templates held out ([reading rules](docs/h1-new-templates.md)) |
| `feedback_value/llm_router/` | Does step 1 help when a language model reads it? Asks a model about the saved first steps, with its own control ([rules](docs/llm-router.md)) |
| `scripts/` | Smoke test, pilot report, run check, freeze check, H1 sensitivity, MuSiQue check and download, the GPU-box script |
| `scripts/gpu/` | Set up a rented GPU pod; run a command there, upload the results and stop the pod |
| `configs/` | One YAML per run (`h1_*`, `pilot_*`, `smoke_*`, `llm_router_*`) |
| `docs/PLAN.md` | Plan for the whole paper (H1 to H4), milestones and done-criteria |
| `docs/preregistration.md` | What is frozen before the evaluation queries are run |
| `docs/pilots.md`, `docs/control.md` | What the pilots and the positive control showed |
| `tests/` | Offline tests (fake LLM, synthetic runs with known answers) |

## Setup and tests

    uv sync
    uv run pytest
    uv run ruff check . && uv run ruff format .

## Running H1

    # 1. the injected-error run on the 100 control queries, and the positive control built on it
    uv run python -m feedback_value.h1.run --config configs/h1_workbench_control.yaml
    uv run python -m feedback_value.h1.control --step1 results/h1/workbench_control.step1.jsonl \
        --episodes results/h1/workbench_control.episodes.jsonl --out results/h1/control.json

    # 2. the evaluation queries, once docs/preregistration.md is frozen
    uv run python scripts/frozen_items.py --check docs/preregistration.md
    uv run python -m feedback_value.h1.run --config configs/h1_workbench.yaml
    uv run python scripts/check_run.py --config configs/h1_workbench.yaml

    # 3. the analysis
    uv run python -m feedback_value.h1.analyze \
        --step1 results/h1/workbench.step1.jsonl --episodes results/h1/workbench.episodes.jsonl \
        --control results/h1/control.json --out results/h1_workbench.json

The control injects a recoverable error into step 1 for half of its queries and then plants a signal of known size
on it; [docs/control.md](docs/control.md) says why and what it found. The queries come from the frozen
splits in `configs/splits/` (dev, control and eval share no query; `scripts/make_splits.py` wrote them). Analyse one benchmark at a time; budgets are matched within a benchmark only. Options: `--learner logistic|gbdt`, `--embedder hashing|sentence`
(the latter needs `uv sync --group embed`), `--splits`, `--boot`, `--seed`.

## Data

See [docs/data.md](docs/data.md) for sources and pinned versions.

    git clone https://github.com/olly-styles/WorkBench data/workbench && uv sync --group workbench
    uv run --group data python scripts/download_musique.py
    uv run python scripts/musique_check.py            # schema, BM25 recall@3, hash and cache checks
    FV_WORKBENCH=data/workbench uv run --group workbench pytest tests/test_workbench_real.py

## Smoke test and M0 pilot (needs a model endpoint)

To rent a GPU for this, follow [docs/gpu-walkthrough.md](docs/gpu-walkthrough.md) step by step;
[docs/gpu.md](docs/gpu.md) says which GPU, what it costs, and how the pod stops itself.

    bash scripts/serve_and_smoke.sh smoke 10   # on the GPU box: serve vLLM, smoke test both benchmarks and arms
    bash scripts/serve_and_smoke.sh pilot      # M0 pilot on both benchmarks + pilot report (Qwen3.5-9B)
    bash scripts/serve_and_smoke.sh pilot 4b   # the same with Qwen3.5-4B, into results/pilot_4b/
    bash scripts/serve_and_smoke.sh control    # fault-injection run + the positive control built on it
    bash scripts/serve_and_smoke.sh h1         # the full H1 run on WorkBench (h1 musique for the other), not analysed
    uv run python scripts/smoke.py --config configs/smoke_workbench.yaml -n 10    # if a server is already up

    uv run python -m feedback_value.h1.run --config configs/pilot_workbench.yaml
    uv run python -m feedback_value.h1.run --config configs/pilot_musique.yaml
    uv run python scripts/pilot_report.py --step1 results/pilot/workbench.step1.jsonl \
        --episodes results/pilot/workbench.episodes.jsonl --out results/pilot/workbench.report.json

Smoke and pilot runs also write `*.transcripts.jsonl`: every agent's full chat per episode, for reading what
went wrong. The analysis never uses it; set `output.transcripts` in a config to turn it on.

The report gives single-agent accuracy against the 40-60% band, tokens per arm, a suggested `max_tokens`
guard, truncation, and sigma-hat with the implied N.

H2 to H4 are planned, not implemented; see [docs/PLAN.md](docs/PLAN.md).
