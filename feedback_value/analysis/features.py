"""Step 2 of the analysis: what a policy gets to look at.

A feature function maps a list of Step1Records to a matrix with one row per record.
Policies take any such function, so H2 and H3 can swap in other feature sets
(for example without the observation) without touching the policy code.

The default embedder is a hashing vectorizer: it has no vocabulary to fit, so it cannot
leak information from test folds, and it needs no download. Sentence embeddings are
optional (`uv sync --group embed`); they are also fit-free, so the same holds.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from feedback_value.records import Step1Record

Embedder = Callable[[list[str]], np.ndarray]
FeatureSet = Callable[[Sequence[Step1Record]], np.ndarray]

# The optional sentence embedder, pinned so that a registered analysis gives the same numbers later. It reads
# the first 256 tokens of a text; a tool result can be longer (2000 characters), and the rest is ignored.
SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SENTENCE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

FLAGS = ("tool_error", "state_changed", "empty_result")


def hashing_embed(texts: list[str], n_features: int = 256) -> np.ndarray:
    """Bag of words hashed into n_features columns, L2-normalised per text."""
    vectorizer = HashingVectorizer(n_features=n_features, alternate_sign=False, norm="l2")
    return vectorizer.transform(texts).toarray()


@lru_cache(maxsize=1)
def _sentence_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(SENTENCE_MODEL, revision=SENTENCE_REVISION)


def sentence_embed(texts: list[str]) -> np.ndarray:
    """Optional dense embedder. Needs the `embed` dependency group and a model download."""
    try:
        model = _sentence_model()
    except ImportError as err:
        raise SystemExit("sentence-transformers is not installed: run `uv sync --group embed`") from err
    return np.asarray(model.encode(texts, normalize_embeddings=True))


def get_embedder(name: str) -> Embedder:
    if name == "hashing":
        return hashing_embed
    if name == "sentence":
        return sentence_embed
    raise ValueError(f"unknown embedder {name!r}; use 'hashing' or 'sentence'")


# ---------------------------------------------------------------- blocks


def query_features(records: Sequence[Step1Record], embed: Embedder = hashing_embed) -> np.ndarray:
    """What a query-only router sees: the query text."""
    return embed([r.query for r in records])


def agent_features(records: Sequence[Step1Record], embed: Embedder = hashing_embed) -> np.ndarray:
    """What the agent said and did at step 1: its thought and its tool call."""
    return embed([f"{r.thought}\n{r.tool_name or 'no_tool'} {r.tool_args or ''}" for r in records])


def observation_features(records: Sequence[Step1Record], embed: Embedder = hashing_embed) -> np.ndarray:
    """What the environment returned at step 1: observation text plus programmatic flags."""
    text = embed([r.observation or "" for r in records])
    flags = np.array([[float(r.flags.get(name, False)) for name in FLAGS] for r in records])
    return np.hstack([text, flags])


def token_stats(token_logprobs: list[list] | None) -> tuple[float | None, float | None, float | None]:
    """Sequence logprob, lowest token logprob and highest token entropy of one generated reply.

    `token_logprobs` is one [token, logprob, [[alternative, logprob], ...]] per generated token.
    The sequence logprob is the sum over the sampled tokens (the log of the maximum-sequence-probability
    estimator). The entropy of a token is taken over its alternatives renormalised to sum to 1, in nats:
    the same definition as `logprob_stats` in runtime/llm.py (which stores the mean as `entropy_mean`),
    written again here because analysis may not import runtime. Tokens without alternatives are skipped
    for the entropy. None or an empty list gives all three as None.
    """
    if not token_logprobs:
        return None, None, None
    logprobs = [tok[1] for tok in token_logprobs]
    entropies = []
    for _, _, alternatives in token_logprobs:
        alts = [alt[1] for alt in alternatives or []]
        if alts:
            top = max(alts)
            weights = [math.exp(a - top) for a in alts]
            total = sum(weights)
            # w == 0 (a hugely unlikely alternative) adds nothing; skipping it avoids log(0)
            entropies.append(-sum((w / total) * math.log(w / total) for w in weights if w > 0))
    return sum(logprobs), min(logprobs), max(entropies) if entropies else None


def uncertainty_features(records: Sequence[Step1Record], with_probe: bool = False) -> np.ndarray:
    """The agent's own uncertainty at step 1, and nothing from the environment.

    Seven values, then seven 0/1 missing indicators in the same order:
    token logprob mean, token entropy mean, hedge rate, sequence logprob, lowest token logprob,
    highest token entropy, p_true.

    All but p_true come from the step-1 call itself (its logprobs and its text) and cost nothing extra.
    A policy that uses p_true must be charged `p_true_tokens`. The charging happens where budgets are
    matched, not here.

    `with_probe` adds verbalized confidence and entity-in-context (0/1) after p_true, for a side analysis
    only. The probe is asked AFTER the tool has answered, so these two carry information from the
    environment, which H3's uncertainty-only selector must not have. They also cost `probe_tokens`.

    entity-in-context is treated as missing on WorkBench: there the "entity" is a value the probe
    paraphrases ("20.86" for 20.857142857142858, or a whole sentence), so it measures the probe's
    wording rather than the agent's grounding. It stays a feature on MuSiQue.

    A missing value (no logprobs served, no side call run, no entity or no observation, or a record
    from before schema 4) becomes 0 with its indicator set. We do not impute the training mean: that would
    need fitting on the training fold, while this stays stateless, so it cannot leak across folds and
    the indicator lets the learner treat "missing" as its own level. A real 0 (p_true of 0.0) is not missing.

    The sequence logprob enters as -log(1 + |x|). Raw, it can be around -50 while the rest sit near 0-2, and
    the logistic and ridge learners do not standardise their inputs. A fixed transform keeps the order and
    needs no fitting, so it cannot leak across folds.
    """
    rows = []
    for r in records:
        sequence_logprob, lowest_logprob, highest_entropy = token_stats(r.token_logprobs)
        row = [
            r.logprob_mean,
            r.entropy_mean,
            r.hedge_rate,
            None if sequence_logprob is None else -math.log1p(-sequence_logprob),
            lowest_logprob,
            highest_entropy,
            r.p_true,
        ]
        if with_probe:
            row += [r.verbalized_confidence, r.entity_in_context if r.benchmark != "workbench" else None]
        rows.append([np.nan if x is None else float(x) for x in row])
    values = np.array(rows).reshape(len(records), 9 if with_probe else 7)
    missing = np.isnan(values).astype(float)
    return np.hstack([np.nan_to_num(values), missing])


# ---------------------------------------------------------------- feature sets


def step1_features(
    records: Sequence[Step1Record], embed: Embedder = hashing_embed, with_observation: bool = True
) -> np.ndarray:
    """What a closed-loop policy sees: query + step 1 (H3 turns the observation off)."""
    blocks = [query_features(records, embed), agent_features(records, embed)]
    if with_observation:
        blocks.append(observation_features(records, embed))
    return np.hstack(blocks)


def query_plus_uncertainty(records: Sequence[Step1Record], embed: Embedder = hashing_embed) -> np.ndarray:
    """Query + the model's own uncertainty only (H3's competitor)."""
    return np.hstack([query_features(records, embed), uncertainty_features(records)])
