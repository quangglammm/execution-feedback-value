# The M0 pilots (2026-12-20)

Dev split only: 60 WorkBench and 100 MuSiQue queries, candidates alone / sc / verifier, R = 2, branch arm.
Same GPU (L40S, driver 595.112.07), vLLM 0.35.0, FP8, thinking off, sampling from the model card. No retried
calls in either run, and the token ledger matches the server's counters to about 0.2% or better.

| Pilot | Model | Commit | Configs | Raw records |
|---|---|---|---|---|
| pilot-1 | Qwen3.5-9B | `650555b` | `configs/pilot_*.yaml` | `gdrive:efv/pilot-1`, `results/pilot-1` |
| pilot-4b-1 | Qwen3.5-4B | `6872fc0` | `configs/pilot_4b_*.yaml` | `gdrive:efv/pilot-4b-1`, `results/pilot-4b-1` |

`results/` is not in git. Both copies of both pilots were compared by checksum on 2026-12-20: no differences.

## Results

Accuracy in %, with the 95% interval over queries for the single agent; mean total tokens per episode.

| | WorkBench 9B | WorkBench 4B | MuSiQue 9B | MuSiQue 4B |
|---|---|---|---|---|
| alone | 71.7 (60.9-82.4) | 55.0 (43.0-67.0) | 47.0 (38.1-55.9) | 43.0 (34.1-51.9) |
| sc | 73.3 | 55.8 | 50.5 | 47.0 |
| verifier | 69.2 | 43.3 | 41.5 | 42.5 |
| tokens: alone / sc / verifier | 35k / 87k / 58k | 38k / 98k / 82k | 6.6k / 18.5k / 19.1k | 6.7k / 19.3k / 20.0k |
| cut-off calls (`max_tokens`) | 1 of 2576 (4096) | 0 of 3084 (4096) | 20 of 4561 (8192) | 14 of 4696 (8192) |
| sigma-hat: alone-sc / alone-verifier / sc-verifier | .13 / .33 / .34 | .11 / .41 / .42 | .23 / .33 / .29 | .28 / .37 / .36 |

MuSiQue index hash: `32d08d9ac35d6bedfc10f78102daf54e664fd113db34f28cd38782f53bc0dc19`.

## Against the M0 criteria

- **40-60% band:** the 9B is above it on WorkBench, so the plan's rule points to the 4B, which is inside it on both.
- **Cut-off calls under 0.5%:** met everywhere. The cut-off MuSiQue replies are repetition loops, so a larger
  guard would not help. The report's smaller suggestions ignore the five candidates the pilots did not run.
- **Sigma at most 0.25 on WorkBench:** missed by both verifier pairs, for both models.

## What each of the verifier's checks did

`scripts/pilot_checks.py` replays the transcripts (every replayed score matches its record). Effects in points,
+- one standard error over queries.

| | WorkBench 9B | WorkBench 4B | MuSiQue 9B | MuSiQue 4B |
|---|---|---|---|---|
| check 1, after step 1 | +0.8 +- 3.5 | +3.3 +- 3.9 | -2.5 +- 3.0 | +2.5 +- 4.0 |
| check 2, after the attempt | -3.3 +- 2.6 | **-15.0 +- 4.3** | -3.0 +- 2.5 | -3.0 +- 3.1 |
| right before check 2: rejected, then broken | 20 of 87, 5 | 43 of 70, 23 | 39 of 89, 16 | 72 of 91, 18 |
| wrong before check 2: rejected, then fixed | 19 of 33, 1 | 44 of 50, 5 | 78 of 111, 10 | 97 of 109, 12 |

Wrong WorkBench attempts that ended right, both models: 0 of 44 with a wrong delete, send or chart (no tool
takes these back), 3 of 28 with a wrong create or update, 3 of 11 where an action was only missing. The zero is
partly built in: the grader compares databases, so a wrong change that cannot be taken back cannot end right.

## The same replay on new queries

The positive control ran the 4B on 100 other WorkBench queries (R = 4). On the 50 without an injected error:

| WorkBench, 4B | Pilot, 60 queries | Control, 50 queries |
|---|---|---|
| check 1, after step 1 | +3.3 +- 3.9 | +6.0 +- 3.2 |
| check 2, after the attempt | -15.0 +- 4.3 | **-3.0 +- 3.8** |
| right before check 2: rejected, then broken | 43 of 70, 23 | 62 of 88, 18 |
| wrong before check 2: rejected, then fixed | 44 of 50, 5 | 101 of 112, 12 |
| wrong delete, send or chart that ended right | 0 of 32 | 0 of 52 |

The false rejections repeat. The 15-point loss does not, so it should not be quoted alone. The replay command for
this table is the one above with `results/control-1/h1` as the folder.

## Limits

Two seeds, three of the eight candidates, dev queries only. The native arm and fault injection have not run on
either model. These numbers may guide the design but are never evaluated as results.
