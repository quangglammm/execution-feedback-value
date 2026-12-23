# Spec: is a check worth more before a change than after it?

Status: **draft for review, nothing built.** A dev-split test that decides whether this becomes the paper's main
question. It changes neither `docs/PLAN.md` nor H1.

**Question.** When an agent is about to change something, is the same review worth more just before the change
than just after it, and is that because the change is hard to take back?

**Why ask.** In the pilots (`docs/pilots.md`), reviewing the finished attempt cost the 4B 15 points and the 9B 3
(within noise). On 50 new queries the 4B lost only 3 (+- 3.8), so the 15 is probably too high. That review came after the whole attempt, so it only suggests the effect tested here.

## Design

Run the single agent until its first reply that contains a write. Hold that reply: this is the **pause**. All
branches start from a copy of the same state with the same planned change (every write in that reply). Runs that
never write are counted and left out; in the pilots 105-107 of 120 runs, on 54 of 60 queries, reached a write.

| Branch | What happens at the pause |
|---|---|
| A. Alone | Make the change, carry on |
| B. Check before | A reviewer sees the planned change. Pass: make it, carry on. Fail: it is not made; the solver gets the review |
| C. Check after | Make the change; the reviewer sees it and its result. Pass: carry on. Fail: the solver gets the review |
| D. More compute, no reviewer | Drop the planned change; three members continue from just before it and vote (`sc` as it is now) |

- B and C use the pilot's read-only Verifier, one review, and the same wording except for one sentence: the
  change "has not been made yet" or "has been made". An unreadable verdict counts as a pass, as now.
- After a pass, B and C are in the same state as A, so they reuse A's run. Only failed reviews can separate them.
- A gain of B over D counts only if B used no more tokens than D.

**The undo test.** A, B and C run twice from each pause: with the normal tools, and with one extra tool,
`undo_last_change`, which takes back the latest write completely, sent emails included. It appears only after the
pause, so the planned change and the review are identical in both halves. If being unable to take changes back is
the cause, undo should rescue C and leave B about the same.

**Size.** WorkBench dev, 60 queries, 4B and 9B; two pauses per query and two continuations per pause; 7 cells
(A, B, C with and without undo, D without). At most 1,680 episodes per model, about 1,500 expected. At the
pilots' pace that is roughly half an hour of GPU time per model plus start-up, so a few dollars in all.

## What we read

1. **Main:** accuracy of B minus C, without undo. Seeds are averaged within a query; 90% interval from a
   bootstrap over task templates.
2. **Cause:** C with undo minus C without, and the same for B. Also how often undo is used after a failed review;
   if under 20% of the time, the test says nothing about the cause.
3. **Parts,** for B and C: how often the planned change was wrong, how often it was rejected when wrong and when
   right, and how often the run then ended right.
4. B minus A and B minus D, with tokens.

## Stopping rule, fixed before the run

| B minus C without undo | Decision |
|---|---|
| 9B at 0 or below | Drop this as the main claim; go on with H1 as planned |
| 9B above 0 but under 2 points, or the 4B at 0 or below | Keep H1 as the main test; this becomes a secondary analysis |
| 9B at 2 points or more, and the 4B above 0 | Propose it as the main question, write the full design on the 530 eval queries, then add the 35B |

This is a direction, not proof. If the standard error is about 3 points (the pilots' checks had 2.6 to 4.3), a
true gap of 4 on the 9B reaches 2 about 75% of the time and falls to 0 or below about 9% of the time. With no
true gap, the 9B still reaches 2 about 25% of the time; the 4B condition lowers that.

## Limits

- The grader compares databases, so a wrong change that cannot be taken back always fails. Part of B's advantage
  is therefore built in; the parts in item 3 show how much comes from that and how much from false alarms.
- A perfect check before the first write could rescue at most the runs whose first write is wrong and that end
  wrong: 21 of 105 for the 9B, 38 of 107 for the 4B. Later writes are not checked.
- The undo tool is ours, not WorkBench's, and it is stronger than anything real for a sent email.
- MuSiQue has nothing to commit, so it is left out.

## What has to be built

Pause and hold in the agent loop; the two check branches; undo in the WorkBench environment, which must also
remove the action from the list the grader replays; new candidate names and a pause record (a `SCHEMA` bump); a
dev config per model; offline tests with `FakeLLM`; a short analysis script.

## To decide before building

1. **The 2-point threshold.** Proposed because a smaller gap would be hard to confirm even on 530 queries.
2. **Undo covering sent emails.** Proposed yes: deletes and sends are where taking back matters most.
3. **One review, with no second look at the revised change.** Proposed yes, to keep B and C comparable.

## Dev-v1 findings and v2 protocol fixes (2026-12-23)

The initial dev run (`results/commit-check-dev-1`, schema 1, L40S, commit `6bbd25a`) passed the stopping rule
on paper (`9B: B - C = +4.7 pts [+1.4, +9.0]`, `4B: +17.0 pts [+10.5, +23.9]`), but transcript inspection
exposed two dev-probe confounds that must be removed before deciding whether to run on the 530 eval queries:

1. **Read-only Verifier schema blindness:** Because `read_only=True` omits write tools from the Verifier's
   callable `tools` list (listing only names in the system prompt), 39.7% (23/58) of 9B Branch B rejections
   complained that valid write tools (`analytics.create_plot`) did not exist or had invalid parameter values.
   That inflated B's false-alarm rate (42 vs 18 on 9B) and generated 6 of 9B's 10 net `B - C` episode wins
   via `create_plot` false alarms. **Fix (schema 2):** include read-only reference documentation for the write
   tool(s) called in the held reply identically in B's and C's review prompts (keeping `read_only=True`).
2. **Unprompted `undo_last_change`:** Undo usage after C rejection was 13.1% (4B) and 15.6% (9B), below the
   20% informativeness threshold, because the revision prompt never mentioned `undo_last_change`. **Fix
   (schema 2):** add a neutral note in the `undo=True` revision prompt (in both B and C, after the identical
   review) stating that `undo_last_change` is available to completely reverse the most recent write.

Re-run on the same 60 dev queries (`gdrive:efv/commit-check-dev-2`) before committing any eval GPU budget.
