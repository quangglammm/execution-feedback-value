"""The frozen query splits: dev, control and eval never share a query, and the configs use them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from feedback_value.h1.run import select_queries
from feedback_value.runtime.envs.base import Query
from scripts.make_splits import make_splits

SIZES = {"workbench": {"dev": 60, "control": 100, "eval": 530}, "musique": {"dev": 100, "eval": 850}}
USED_BY = {
    "pilot_workbench": "workbench_dev",
    "pilot_4b_workbench": "workbench_dev",
    "pilot_gemma_workbench": "workbench_dev",
    "pilot_ministral_workbench": "workbench_dev",
    "h1_workbench_control": "workbench_control",
    "h1_workbench": "workbench_eval",
    "pilot_musique": "musique_dev",
    "pilot_4b_musique": "musique_dev",
    "pilot_gemma_musique": "musique_dev",
    "pilot_ministral_musique": "musique_dev",
    "h1_musique": "musique_eval",
}


def split(name: str) -> list[str]:
    return json.loads(Path(f"configs/splits/{name}.json").read_text())


@pytest.mark.parametrize("benchmark", SIZES)
def test_frozen_splits_share_no_query(benchmark):
    splits = {name: split(f"{benchmark}_{name}") for name in SIZES[benchmark]}
    assert {name: len(ids) for name, ids in splits.items()} == SIZES[benchmark]
    everything = [i for ids in splits.values() for i in ids]
    assert len(everything) == len(set(everything))


@pytest.mark.parametrize("config, name", USED_BY.items())
def test_each_config_runs_exactly_its_split(config, name):
    cfg = yaml.safe_load(Path(f"configs/{config}.yaml").read_text())
    ids = split(name)
    data = [Query(i, "", "") for i in sorted([*ids, "some-other-query"])]
    assert [q.id for q in select_queries(data, cfg)] == ids


@pytest.mark.parametrize("benchmark", SIZES)
def test_the_4b_pilot_differs_only_in_the_model_and_where_it_writes(benchmark):
    big = yaml.safe_load(Path(f"configs/pilot_{benchmark}.yaml").read_text())
    small = yaml.safe_load(Path(f"configs/pilot_4b_{benchmark}.yaml").read_text())
    assert (big["model"].pop("name"), small["model"].pop("name")) == ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B")
    # A shared file would make the 4B run skip every episode the 9B already finished.
    files_big, files_small = ({path for path in cfg.pop("output").values() if path} for cfg in (big, small))
    assert len(files_big) == len(files_small) and not files_big & files_small
    assert big == small


REPLICATION = {  # what each replication model may set for itself; everything else is the 4B pilot's
    "gemma": {
        "name": "google/gemma-4-E4B-it",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "presence_penalty": 0.0,
    },
    "ministral": {
        "name": "mistralai/Ministral-3-8B-Instruct-2512",
        "temperature": 0.15,
        "top_p": 1.0,
        "presence_penalty": 0.0,
    },
}


@pytest.mark.parametrize("benchmark", SIZES)
@pytest.mark.parametrize("model", REPLICATION)
def test_a_replication_pilot_differs_only_in_the_model_its_sampling_and_where_it_writes(model, benchmark):
    qwen = yaml.safe_load(Path(f"configs/pilot_4b_{benchmark}.yaml").read_text())
    ours = yaml.safe_load(Path(f"configs/pilot_{model}_{benchmark}.yaml").read_text())
    own = {key: ours["model"].pop(key) for key in REPLICATION["gemma"] if key in ours["model"]}
    assert own == REPLICATION[model]
    for key in REPLICATION["gemma"]:
        qwen["model"].pop(key)
    files_qwen, files_ours = ({p for p in cfg.pop("output").values() if p} for cfg in (qwen, ours))
    assert len(files_qwen) == len(files_ours) and not files_qwen & files_ours
    assert qwen == ours


@pytest.mark.parametrize(
    "config, pilot",
    {
        "h1_workbench": "pilot_4b_workbench",
        "h1_workbench_control": "pilot_4b_workbench",
        "smoke_workbench": "pilot_4b_workbench",
        "h1_musique": "pilot_4b_musique",
        "smoke_musique": "pilot_4b_musique",
        "smoke_gemma_workbench": "pilot_gemma_workbench",
        "smoke_gemma_musique": "pilot_gemma_musique",
        "smoke_ministral_workbench": "pilot_ministral_workbench",
        "smoke_ministral_musique": "pilot_ministral_musique",
    }.items(),
)
def test_every_run_uses_the_model_and_settings_that_were_piloted(config, pilot):
    ours, piloted = (yaml.safe_load(Path(f"configs/{name}.yaml").read_text()) for name in (config, pilot))
    for key in ("model", "candidate_params", "max_turns", "max_tool_chars"):
        assert ours[key] == piloted[key], key


def test_make_splits_keeps_the_smoke_queries_in_dev():
    queries = [Query(f"q{i}", "", "") for i in range(50)]
    splits = make_splits(queries, {"dev": 10, "control": 5, "eval": None})
    assert [len(splits[s]) for s in ("dev", "control", "eval")] == [10, 5, 35]
    assert len({i for ids in splits.values() for i in ids}) == 50
    smoke = select_queries(queries, {"query_seed": 7, "limit": 4})  # what the smoke configs ask for
    assert [q.id for q in smoke] == splits["dev"][:4]
