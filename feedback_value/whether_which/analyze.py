"""Does step 1 say WHETHER the agent will fail, or WHICH candidate would do better? (docs/whether-or-which.md)

    python -m feedback_value.whether_which.analyze \
        --step1 results/h1-workbench-1/h1/workbench.step1.jsonl \
        --episodes results/h1-workbench-1/h1/workbench.episodes.jsonl \
        --out results/whether_which_workbench.json

Take one query and the accuracy of its eight candidates. It splits into two parts:

    whether   the mean over the candidates: is this query going well, whoever continues?
    which     what is left: how far each candidate is above or below that mean

Only the second part can help a router. We predict each part out of fold, once from the query and once from
the query plus step 1, and ask how much step 1 lowers the squared error.

The two parts differ in size and in noise, so raw errors cannot be compared. Two facts fix that:
  * the noise from having few seeds adds the same amount to both errors, so it cancels in the difference;
  * the real (seed-free) variance of a part is the covariance between two halves of the seeds.
Dividing the first by the second gives the share of the predictable differences that step 1 adds: 0% is
nothing. The query and step 1 together can reach 100%, so step 1 can add at most what the query left open.

Same records, features, folds and bootstrap groups as H1. Costs play no role:
this measures information, not a policy.

H1's folds keep a query together but not its task template, so a template is usually in both the training and
the test part. `--templates` checks how much of the result is only step 1 giving the template away:

    shared     H1's folds; the analysis fixed in the document
    known      the same folds, but every feature set is also told the template
    held_out   whole templates are left out, also when the ridge penalty is chosen
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from feedback_value.analysis.cv import assign_folds, group_per_query, per_query_mean
from feedback_value.analysis.features import get_embedder
from feedback_value.analysis.info_value import Settings, split_settings
from feedback_value.analysis.outcomes import Outcomes, build_outcomes
from feedback_value.analysis.policies import fit_models
from feedback_value.h1.analyze import load
from feedback_value.h3.analyze import default_specs

PARTS = ("whether", "which")
TEMPLATES = ("shared", "known", "held_out")
STEP1_VIEWS = ("full", "no_obs", "uncertainty", "query_plus_flags")  # H3's names; "full" is H1's and decides
ALPHAS = np.logspace(-1, 5, 13)  # up to "ignore the features", so a part with no signal costs nothing


def split_parts(acc: np.ndarray) -> dict[str, np.ndarray]:
    """(n, K) accuracies -> the mean of every row (n, 1), and the deviations from it (n, K)."""
    mean = acc.mean(axis=1, keepdims=True)
    return {"whether": mean, "which": acc - mean}


# ---------------------------------------------------------------- predictions

Predictor = Callable[[Outcomes, np.ndarray, np.ndarray, np.ndarray, int], dict[str, np.ndarray]]


def ridge_predict(
    outcomes: Outcomes, x: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int, new_templates=False
):
    """One ridge regression per part, each with its own penalty, so neither is held back by the other.

    `new_templates` picks the penalty on templates the fit has not seen, to match a test on new templates.
    """
    targets = split_parts(outcomes.acc)
    choose = {}
    if new_templates:
        inner = GroupKFold(4).split(train, groups=outcomes.groups[train])
        choose = {"cv": list(inner), "scoring": "neg_mean_squared_error"}
    predictions = {}
    for part in PARTS:
        model = RidgeCV(alphas=ALPHAS, **choose).fit(x[train], targets[part][train])
        predictions[part] = model.predict(x[test]).reshape(len(test), -1)
    return predictions


def router_predict(outcomes: Outcomes, x: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int):
    """What H1's own router believes: its eight success probabilities, split the same way."""
    success, _ = fit_models(outcomes, x, train, "logistic", seed).predict(x[test])
    return split_parts(success)


PREDICTORS: dict[str, Predictor] = {"ridge": ridge_predict, "router": router_predict}


def out_of_fold(
    outcomes: Outcomes, x: np.ndarray, predict: Predictor, s: Settings, keep_together: np.ndarray
) -> list[dict]:
    """Predictions of both parts for every instance, one dict per cross-validation split.

    Instances with the same `keep_together` label are never split between training and test.
    """
    n, k = outcomes.acc.shape
    runs = []
    for split in split_settings(s):
        folds = assign_folds(keep_together, split.n_folds, split.seed)
        run = {"whether": np.zeros((n, 1)), "which": np.zeros((n, k))}
        for f in np.unique(folds):
            test = np.flatnonzero(folds == f)
            for part, values in predict(outcomes, x, np.flatnonzero(folds != f), test, split.seed).items():
                run[part][test] = values
        runs.append(run)
    return runs


# ---------------------------------------------------------------- the two ingredients, one value per query


def squared_error(outcomes: Outcomes, runs: list[dict], part: str) -> np.ndarray:
    truth = split_parts(outcomes.acc)[part]
    error = np.mean([((truth - run[part]) ** 2).mean(axis=1) for run in runs], axis=0)
    return per_query_mean(error, outcomes.query_ids)[1]


def real_variance(outcomes: Outcomes, part: str) -> np.ndarray:
    """Each query's contribution to the variance that both halves of the seeds agree on.

    Every candidate's own mean is taken out first: that one team is better overall needs no prediction.
    """
    first, second = (split_parts(outcomes.acc_halves[:, :, half])[part] for half in (0, 1))
    agreed = ((first - first.mean(axis=0)) * (second - second.mean(axis=0))).mean(axis=1)
    return per_query_mean(agreed, outcomes.query_ids)[1]


@dataclass
class GroupBootstrap:
    """Resamples groups of related queries. Every number uses the same draws, so differences are paired."""

    groups: np.ndarray
    n_boot: int
    seed: int

    def __post_init__(self):
        _, self.group_of = np.unique(self.groups, return_inverse=True)
        n = self.group_of.max() + 1
        self.draws = np.random.default_rng(self.seed).integers(0, n, size=(self.n_boot, n))
        self.sizes = np.bincount(self.group_of)[self.draws].sum(axis=1)

    def means(self, values: np.ndarray) -> np.ndarray:
        """The sample mean first, then the mean of every draw."""
        sums = np.bincount(self.group_of, weights=values)
        return np.r_[values.mean(), sums[self.draws].sum(axis=1) / self.sizes]


def interval(values: np.ndarray) -> dict:
    lo, hi = np.percentile(values[1:], [5, 95])
    return {"point": float(values[0]), "ci90": [float(lo), float(hi)]}


# ---------------------------------------------------------------- the analysis


def read(variance_which: dict, whether: dict, which: dict, difference: dict) -> str:
    """The reading fixed in docs/whether-or-which.md before the first run."""
    if whether["ci90"][0] <= 0:
        return "which, not whether" if which["ci90"][0] > 0 else "neither is clearly predicted"
    if variance_which["ci90"][0] <= 0:
        return "nothing to know: no clear real differences between candidates"
    if difference["ci90"][0] <= 0:
        return "unclear: whether is predicted, but not clearly better than which"
    if which["ci90"][0] > 0:
        return "both, but whether more than which"
    return "whether, not which"


def success_auc(outcomes: Outcomes, runs: list[dict]) -> float:
    """Chance that a run that succeeded was given a higher predicted 'whether' than a run that failed."""
    success = (outcomes.acc * outcomes.n_seeds).sum(axis=1)
    failure = outcomes.n_seeds.sum(axis=1) - success
    labels = np.r_[np.ones(len(success)), np.zeros(len(failure))]
    weights = np.r_[success, failure]
    scores = [np.tile(run["whether"][:, 0], 2) for run in runs]
    return float(np.mean([roc_auc_score(labels, score, sample_weight=weights) for score in scores]))


def analyze(
    outcomes: Outcomes,
    s: Settings,
    embedder: str = "hashing",
    predictor: str = "ridge",
    templates: str = "shared",
) -> dict:
    if np.isnan(outcomes.acc_halves).any():
        raise ValueError("needs at least two seeds for every query and candidate")
    if templates not in TEMPLATES:
        raise ValueError(f"unknown templates setting {templates!r}; use one of {TEMPLATES}")
    predict = PREDICTORS[predictor]
    if templates == "held_out" and predictor == "ridge":
        predict = partial(ridge_predict, new_templates=True)
    keep_together = outcomes.groups if templates == "held_out" else outcomes.query_ids
    boot = GroupBootstrap(group_per_query(outcomes.query_ids, outcomes.groups), s.n_boot, s.seed)
    features = {spec.name: spec.features for spec in default_specs(get_embedder(embedder))}
    names, template_of = np.unique(outcomes.groups, return_inverse=True)

    def runs_from(view: str) -> list[dict]:
        x = features[view](outcomes.step1)
        if templates == "known":
            x = np.hstack([x, np.eye(len(names))[template_of]])
        return out_of_fold(outcomes, x, predict, s, keep_together)

    def errors_of(runs: list[dict]) -> dict[str, np.ndarray]:
        return {part: boot.means(squared_error(outcomes, runs, part)) for part in PARTS}

    variance = {part: boot.means(real_variance(outcomes, part)) for part in PARTS}
    # A constant feature leaves only the intercept: every candidate's training mean.
    baseline = errors_of(out_of_fold(outcomes, np.zeros((len(outcomes), 1)), predict, s, keep_together))
    query_runs = runs_from("pi_ol")
    query = errors_of(query_runs)

    result = {
        "benchmark": outcomes.benchmark,
        "n_queries": int(len(boot.groups)),
        "n_groups": int(boot.draws.shape[1]),
        "settings": vars(s) | {"embedder": embedder, "predictor": predictor, "templates": templates},
        "real_variance": {part: interval(variance[part]) for part in PARTS},
        "query_explains": {p: interval((baseline[p] - query[p]) / variance[p]) for p in PARTS},
        "auc_query": success_auc(outcomes, query_runs),
        "step1_adds": {},
    }
    for view in STEP1_VIEWS:
        runs = runs_from(view)
        error = errors_of(runs)
        share = {part: (query[part] - error[part]) / variance[part] for part in PARTS}
        adds = {part: interval(share[part]) for part in PARTS}
        adds["whether_minus_which"] = interval(share["whether"] - share["which"])
        adds["auc"] = success_auc(outcomes, runs)
        adds["reading"] = read(
            result["real_variance"]["which"], adds["whether"], adds["which"], adds["whether_minus_which"]
        )
        result["step1_adds"][view] = adds
    result["reading"] = result["step1_adds"]["full"]["reading"]
    return result


# ---------------------------------------------------------------- report


def format_report(r: dict) -> str:
    def show(d: dict) -> str:
        lo, hi = (100 * x for x in d["ci90"])
        return f"{100 * d['point']:+6.1f}% [{lo:+6.1f}, {hi:+6.1f}]"

    spread = {p: 100 * max(r["real_variance"][p]["point"], 0.0) ** 0.5 for p in PARTS}
    low = 100 * max(r["real_variance"]["which"]["ci90"][0], 0.0) ** 0.5
    lines = [
        f"Whether or which, on {r['benchmark']}: {r['n_queries']} queries in {r['n_groups']} groups "
        f"(predictor={r['settings']['predictor']}, embedder={r['settings']['embedder']}, "
        f"templates={r['settings']['templates']})",
        f"Real spread between queries: whether {spread['whether']:.1f} points, "
        f"which {spread['which']:.1f} points (lower bound {low:.1f})",
        "",
        "Share of the predictable differences, 90% CI:",
        f"{'':<24}{'whether':>27}{'which':>27}{'whether - which':>27}{'AUC':>8}",
        f"{'query alone explains':<24}{show(r['query_explains']['whether']):>27}"
        f"{show(r['query_explains']['which']):>27}{'':>27}{r['auc_query']:>8.3f}",
    ]
    for view, a in r["step1_adds"].items():
        lines.append(
            f"{'+ ' + view + ' adds':<24}{show(a['whether']):>27}{show(a['which']):>27}"
            f"{show(a['whether_minus_which']):>27}{a['auc']:>8.3f}"
        )
    return "\n".join([*lines, "", f"Reading (from 'full'): {r['reading']}"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", nargs="+", required=True, help="Step1Record JSONL file(s)")
    ap.add_argument("--episodes", nargs="+", required=True, help="EpisodeRecord JSONL file(s)")
    ap.add_argument("--benchmark", help="needed only if the files hold several benchmarks")
    ap.add_argument("--predictor", choices=sorted(PREDICTORS), default="ridge")
    ap.add_argument("--embedder", choices=["hashing", "sentence"], default="hashing")
    ap.add_argument("--templates", choices=TEMPLATES, default="shared", help="see the top of this file")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    s = Settings(n_boot=args.boot, seed=args.seed, n_splits=args.splits)
    _, step1, episodes, _ = load(args.step1, args.episodes, args.benchmark)
    result = analyze(
        build_outcomes(step1, episodes, arm="branch"), s, args.embedder, args.predictor, args.templates
    )
    print(format_report(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
