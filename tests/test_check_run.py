"""The run check and the freeze check: both must fail when something is off."""

from __future__ import annotations

from dataclasses import replace

import pytest

from scripts import frozen_items
from scripts.check_run import check
from tests.synthetic import CANDIDATES, make_runs

CFG = {"arms": ["branch", "native"], "seeds": 2, "native_seeds": 2, "candidates": list(CANDIDATES)}


def run_of(n_queries: int = 5):
    step1, episodes = make_runs(n_queries=n_queries, n_seeds=2, native=True)
    return [r.query_id for r in step1], step1, [replace(e, n_calls=100) for e in episodes]


def test_a_complete_run_passes():
    ids, step1, episodes = run_of()
    lines, ok = check(CFG, ids, step1, episodes)
    assert ok and lines[0].startswith("60 episodes of 60")


@pytest.mark.parametrize(
    "spoil",
    [
        lambda eps: eps[1:],  # one failed
        lambda eps: [*eps, eps[0]],  # one written twice
        lambda eps: [*eps, replace(eps[0], query_id="other")],  # one from another run
        lambda eps: [replace(eps[0], truncated_calls=100), *eps[1:]],  # over 0.5% cut off in its arm
    ],
)
def test_an_incomplete_or_cut_off_run_fails(spoil):
    ids, step1, episodes = run_of()
    assert not check(CFG, ids, step1, spoil(episodes))[1]


def test_freeze_check_notices_a_change(tmp_path, monkeypatch, capsys):
    doc = tmp_path / "prereg.md"
    frozen_items.main([])
    doc.write_text("# Frozen\n\n" + capsys.readouterr().out)
    frozen_items.main(["--check", str(doc)])

    doc.write_text(f"Status: {frozen_items.DRAFT}\n" + doc.read_text())
    with pytest.raises(SystemExit):
        frozen_items.main(["--check", str(doc)])
    assert "still a draft" in capsys.readouterr().out

    monkeypatch.setattr(frozen_items.control, "MIN_FOUND", 1)
    with pytest.raises(SystemExit):
        frozen_items.main(["--check", str(doc)])
    assert "Positive control" in capsys.readouterr().out
