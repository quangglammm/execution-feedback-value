"""One record per call to the reading model (separate from the frozen H1 records)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from feedback_value.records import Tokens

SCHEMA = 1


@dataclass
class ReadRecord:
    benchmark: str
    query_id: str
    step1_seed: int
    model: str
    prompt_hash: str
    ask: str  # "score" or "write"
    sees_step1: bool
    fault_injected: bool  # the control: step 1's result was replaced by an error message before it was shown
    text: str
    # The first token's most likely alternatives as the server gave them: [[token, logprob], ...]. The scores
    # are computed from these in routers.py, so a change there needs no new calls. None for "write".
    first_token: list[list] | None
    tokens: Tokens
    cut_off: bool  # reached max_tokens; always so for a one-token reply
    schema: int = SCHEMA

    @property
    def key(self) -> tuple:
        """Which call this is. A resumed run skips the calls it already has."""
        return (self.benchmark, self.query_id, self.step1_seed, self.model, self.prompt_hash, self.ask,
                self.sees_step1, self.fault_injected)  # fmt: skip


def append(path: str | Path, record: ReadRecord) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(asdict(record) | {"tokens": record.tokens.to_dict()}, sort_keys=True) + "\n")


def read(path: str | Path) -> Iterator[ReadRecord]:
    path = Path(path)
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                yield ReadRecord(**d | {"tokens": Tokens.from_dict(d["tokens"])})


def select(records: Iterable[ReadRecord], query_ids: Iterable[str], **wanted) -> list[ReadRecord]:
    """The one record of each query, in the order of `query_ids`, among those whose fields equal `wanted`.

    Stops if a query has none or several, or if the records mix models or prompts: nothing is dropped in
    silence.
    """
    found: dict[str, ReadRecord] = {}
    for r in records:
        if all(getattr(r, name) == value for name, value in wanted.items()):
            if r.query_id in found:
                raise ValueError(f"several records for {r.query_id} with {wanted}")
            found[r.query_id] = r
    query_ids = list(query_ids)
    missing = [q for q in query_ids if q not in found]
    if missing:
        raise ValueError(f"{len(missing)} of {len(query_ids)} queries have no record with {wanted}")
    chosen = [found[q] for q in query_ids]
    if len({(r.model, r.prompt_hash) for r in chosen}) > 1:
        raise ValueError("the records mix several models or prompts")
    return chosen
