"""Print what the pre-registration freezes, or check that nothing has moved since.

    uv run python scripts/frozen_items.py                                  # the table for the document
    uv run python scripts/frozen_items.py --check docs/preregistration.md  # exit 1 if a row differs or DRAFT

A hash covers the file's bytes (for a folder: every .py file in it, names included), so a changed comment
shows up too. That is on purpose: after the freeze, any change is written down as a dated deviation.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

import yaml

from feedback_value.analysis.decision import MARGIN
from feedback_value.analysis.info_value import Settings
from feedback_value.h1 import control
from feedback_value.runtime.envs import musique

DRAFT = "**DRAFT, not frozen.**"  # the status line of a document nobody has signed off yet
ROOT = Path(__file__).resolve().parent.parent
HASHED = {
    "Candidates, prompts and runtime": "feedback_value/runtime",
    "Analysis": "feedback_value/analysis",
    "H1 run, control and report": "feedback_value/h1",
    "Record format": "feedback_value/records.py",
    "Package versions": "uv.lock",
    "WorkBench config": "configs/h1_workbench.yaml",
    "WorkBench evaluation queries": "configs/splits/workbench_eval.json",
    "MuSiQue config": "configs/h1_musique.yaml",
    "MuSiQue evaluation queries": "configs/splits/musique_eval.json",
}


def digest(path: Path) -> str:
    """First 16 hex digits of the SHA-256 of a file, or of all .py files in a folder."""
    h = hashlib.sha256()
    for f in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
        h.update(f.relative_to(path.parent).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def workbench_commit(folder: Path) -> str:
    """The commit of the WorkBench checkout: its tools and grader are part of the experiment."""
    if not (folder / ".git").exists():
        return "not downloaded"
    git = ["git", "-C", str(folder)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
    changed = [*git, "status", "--porcelain", "--untracked-files=no"]
    edited = subprocess.run(changed, capture_output=True, text=True, check=True).stdout.strip()
    return commit.strip() + (" with local edits" if edited else "")


def musique_index(path: Path) -> str:
    """The hash the MuSiQue run pins beside its retrieval cache: paragraphs, tokenizer, BM25 and top-k."""
    return musique.index_hash(musique.load_pools(path)[1]) if path.exists() else "not downloaded"


def frozen_rows() -> list[str]:
    """One markdown table row per frozen item."""
    s = Settings()
    cfg = yaml.safe_load((ROOT / "configs/h1_workbench.yaml").read_text())
    seeds = range(s.seed, s.seed + s.n_splits)
    rows = {
        "Candidates": ", ".join(cfg["candidates"]),
        "Learner": s.learner,
        "Cross-validation": f"{s.n_folds} outer and {s.n_inner} inner folds, "
        f"averaged over split seeds {seeds[0]} to {seeds[-1]}",
        "Bootstrap": f"{s.n_boot} draws, seed {s.seed}",
        "pi_CL tuned to": f"{1 - s.headroom:.2f} B*",
        "Margin": f"{100 * MARGIN:.0f} points",
        "Positive control": f"loss {control.LOSS}, {control.N_DRAWS} draws, "
        f"at least {control.MIN_FOUND} found, at most {control.MAX_FALSE} false alarms",
    }
    rows |= {f"{name} (`{path}`)": f"`{digest(ROOT / path)}`" for name, path in HASHED.items()}
    rows["WorkBench checkout"] = f"`{workbench_commit(ROOT / 'data/workbench')}`"
    rows["MuSiQue index"] = f"`{musique_index(ROOT / 'data/musique/musique_ans_v1.0_dev.jsonl')}`"
    return [f"| {name} | {value} |" for name, value in rows.items()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", metavar="DOC", help="compare with the rows in this document")
    args = ap.parse_args(argv)
    rows = frozen_rows()
    if not args.check:
        print("\n".join(["| Item | Frozen value |", "|---|---|", *rows]))
        return
    text = Path(args.check).read_text()
    written = set(text.splitlines())
    moved = [row for row in rows if row not in written]
    if moved:
        print(f"these differ from {args.check}:", *moved, sep="\n")
        raise SystemExit(1)
    print(f"all {len(rows)} frozen items match {args.check}")
    if DRAFT in text:
        print(f"but {args.check} is still a draft: freeze it before any evaluation query is run")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
