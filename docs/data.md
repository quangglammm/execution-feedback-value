# Data

Everything lives under `data/` (git-ignored). Nothing here is committed.

| Benchmark | Path | Source | Pinned to |
|---|---|---|---|
| WorkBench | `data/workbench/` (a git checkout) | https://github.com/olly-styles/WorkBench (MIT) | commit `49c7dfd00c03d384ec59ea57374f50b766aa5613` (2026-08-18) |
| MuSiQue answerable v1.0 dev | `data/musique/musique_ans_v1.0_dev.jsonl` | Hugging Face mirror `dgslibisey/MuSiQue` (the official file under its official name) | revision `c8f4f8c9465fb69d31a8eae894c3fd509c4ca321` |

## WorkBench

    git clone https://github.com/olly-styles/WorkBench data/workbench
    git -C data/workbench checkout 49c7dfd00c03d384ec59ea57374f50b766aa5613
    uv sync --group workbench
    FV_WORKBENCH=data/workbench uv run --group workbench pytest tests/test_workbench_real.py

The tools and the grader are imported from the checkout, so the commit is part of the experiment: record it
in the pre-registration. The adapter was checked against this commit (the older midflight-mas adapter was
checked against the same one): all 690 gold outcomes replay to "correct" through `runtime/envs/workbench.py`,
copies are isolated, and `fingerprint` changes on a write and not on a read.

Findings on real tool outputs (fixed in `looks_like_error`): WorkBench reports many failures as plain sentences
that the first heuristic missed: "Missing task details.", "Status not valid. Please choose from: ...",
"No search parameters provided.", "Value to plot must be one of ...", "Please provide all required fields ...".
Several are longer than the old 120-character limit. Data results are JSON (start with `[` or `{`) or a bare id,
so the rule is now "not JSON, at most 300 characters, matches the error pattern". `looks_empty` was right:
searches return `[]` or `{}`, and the directory returns "No employee found with that name.".
A Python exception inside a tool (e.g. a malformed date) becomes an error observation, not a crash.

## MuSiQue

    uv run --group data python scripts/download_musique.py
    uv run python scripts/musique_check.py

`download_musique.py` fetches the pinned revision with `huggingface_hub` (the file is served from the Hub's CDN,
so `huggingface.co` alone is not enough: the CDN hosts must be reachable too). `musique_check.py` checks the
official schema (2,417 rows; `id, question, answer, answer_aliases, paragraphs[idx, title, paragraph_text,
is_supporting], question_decomposition, answerable`; 20 paragraphs each), reports BM25 recall@3 with the full
question and with the gold first-hop sub-question, and checks that the index hash is stable across two loads
and that the retrieval cache replays. Its numbers go to `results/musique_check.json`.

Both have been run on the real file: 2,417 questions, recall@3 of 0.44 with the full question, first-hop paragraph found for
0.65 of the questions. The index hash is in `docs/preregistration.md`, and `scripts/frozen_items.py` checks it.
