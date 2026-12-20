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
| `scripts/` | Smoke test, pilot report, MuSiQue check and download, the GPU-box script |
| `scripts/gpu/` | Set up a rented GPU pod; run a command there, upload the results and stop the pod |
| `configs/` | One YAML per run (`h1_*`, `pilot_*`, `smoke_*`) |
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
recoverable error injected into step 1 for half of them, separate output files). The queries come from the frozen
splits in `configs/splits/` (dev, control and eval share no query; `scripts/make_splits.py` wrote them). Analyse one benchmark at a time; budgets are matched within a benchmark only. Options: `--learner logistic|gbdt`, `--embedder hashing|sentence`
(the latter needs `uv sync --group embed`), `--boot`, `--seed`.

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
    bash scripts/serve_and_smoke.sh control    # fault-injection positive control + its analysis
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
