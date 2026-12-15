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
| `feedback_value/h1/` | `run.py` runs H1; `analyze.py` analyses it |
| `configs/` | One YAML per run |
| `docs/PLAN.md` | Plan for the whole paper (H1 to H4), milestones and done-criteria |
| `tests/` | Offline tests (fake LLM, synthetic runs with known answers) |

## Setup and tests

    uv sync
    uv run pytest
    uv run ruff check . && uv run ruff format .

## Running H1

    uv run python -m feedback_value.h1.run --config configs/h1_workbench.yaml
    uv run python -m feedback_value.h1.run --config configs/h1_workbench_control.yaml

    uv run python -m feedback_value.h1.analyze \
        --step1 results/h1/workbench.step1.jsonl --episodes results/h1/workbench.episodes.jsonl \
        --control-step1 results/h1/workbench_control.step1.jsonl \
        --control-episodes results/h1/workbench_control.episodes.jsonl \
        --out results/h1_workbench.json

The positive control has its own config, `configs/h1_workbench_control.yaml` (100 queries, a
recoverable error injected into step 1 for half of them, separate output files). Analyse one benchmark at a time; budgets are matched within a benchmark only. Options: `--learner logistic|gbdt`, `--embedder hashing|sentence`
(the latter needs `uv sync --group embed`), `--boot`, `--seed`.

H2 to H4 are planned, not implemented; see [docs/PLAN.md](docs/PLAN.md).
