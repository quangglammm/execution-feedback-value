# execution-feedback-value

Paper A experiments (H1-H4). Plan: `docs/PLAN.md`. Research rationale: the Paper A overview files (00-04).

## Commands

- `uv sync`, `uv run pytest`, `uv run ruff check . && uv run ruff format .`
- H1: `uv run python -m feedback_value.h1.run --config configs/h1_<benchmark>.yaml`, then `python -m feedback_value.h1.analyze ...` (see README)

## Rules

- `runtime/` and `analysis/` talk only through `feedback_value/records.py`; neither imports the other. Changing record fields means bumping `SCHEMA`.
- Every model call goes through the runtime `Ledger`. Cost = total tokens per episode (input incl. cached + output incl. thinking). `max_tokens` is only a runaway guard.
- Budgets are matched within one benchmark, never across.
- Tests run offline: `FakeLLM` for the runtime, synthetic records with known answers for the analysis.
- Write code a person can read top to bottom like the experiment's reasoning; add structure only where it clearly helps.
- Commits: one line, conventional style (e.g. `feat(h1): add router baseline`).
