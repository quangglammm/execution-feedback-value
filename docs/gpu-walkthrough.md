# One GPU run, from new pod to deleted pod

Follow this top to bottom. It uses the next run as its example: the smoke test, then the full H1 run on
WorkBench with Qwen3.5-4B. For another run, change only the two lines marked **(run)**. The reasons behind the choices, and the
one-time rclone and Runpod setup, are in [gpu.md](gpu.md).

**Time and cost for this example:** about 10 to 11 hours, $11 to $12. The control's speed (3,200 episodes in about 75
minutes) gives the estimate. Your own work is the first 20 minutes and the last 5. `Mac` and `Pod` say where each block is typed.

## 1. Check before you rent (Mac, 1 min)

    cd ~/Projects/execution-feedback-value
    git status -sb                                  # must not say "ahead": the pod only gets what is on GitHub
    ls ~/.config/rclone/efv.conf                    # the Google Drive login for the pod
    runpodctl pod list --all                        # [] means nothing is running or billing
    uv run python scripts/frozen_items.py --check docs/preregistration.md     # must say "all ... match"

For the full H1 run, also check that `docs/preregistration.md` no longer says DRAFT and is pushed, and that your
Runpod balance is above $20: at $0 Runpod deletes the pod, results included.

## 2. Create the pod (Mac, 2-10 min). Billing starts here

    runpodctl pod create --name efv --gpu-id "NVIDIA L40S" --cloud-type SECURE --min-cuda-version 13.0 \
      --image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404 \
      --container-disk-in-gb 50 --volume-in-gb 80 --ports 22/tcp --wait

Copy the pod's `id` from the output, then ask for its address:

    POD=paste_the_id_here
    runpodctl pod get $POD                          # look for "ip" and "port" inside "ssh"

No `ip` yet? Wait a minute and ask again. Use `pod get`, not `ssh info`: the second one can keep saying "not
ready" on a pod that works.

    IP=paste_the_ip_here
    PORT=paste_the_port_here

## 3. Copy the Drive login and log in (Mac, 1 min)

    KEY=~/.runpod/ssh/runpodctl-ssh-key
    scp -i $KEY -P $PORT ~/.config/rclone/efv.conf root@$IP:/workspace/rclone.conf
    ssh -i $KEY -p $PORT root@$IP

Answer `yes` to the fingerprint question. Capital `-P` for `scp`, small `-p` for `ssh`.

## 4. Install everything (Pod, about 10 min)

    cd /workspace && git clone -b conf/gpu-server https://github.com/quangglammm/execution-feedback-value
    cd execution-feedback-value
    nohup bash scripts/gpu/setup.sh >/workspace/setup.log 2>&1 &
    tail -f /workspace/setup.log

Wait for `ready, at commit ...`, then press Ctrl-C (this only closes the log). Check two things:

- the commit is the one you expect (`git log -1 --oneline` on your Mac);
- there is no `still missing: /workspace/rclone.conf`. If there is, repeat the `scp` line of step 3.

**If you stop here for a break, stop the pod yourself** (`runpodctl pod stop $POD` on your Mac). Until step 5
nothing stops it for you.

## 5. Start the run (Pod, 1 min)

    FV_MAX_HOURS=16 FV_REMOTE=gdrive:efv/h1-workbench-1 bash scripts/gpu/run.sh \
      bash -c "bash scripts/serve_and_smoke.sh smoke 10 && bash scripts/serve_and_smoke.sh h1 workbench"

- **(run)** `FV_REMOTE` is the Drive folder for the results. Use a new one whenever the model, prompts or sampling
  change: a run skips every episode it already finds there.
- **(run)** The last line is what to run. Here the H1 run starts only if the smoke test passes.
- `FV_MAX_HOURS=16` is needed for this run only. The default is 6 hours, which would end it early.

It must answer `running in the background, at most 16 h, then: stop`. Two lines about `unknown command "pod"` and a
`WARNING: runpodctl cannot see this pod` come before it. They are expected: the pod's own `runpodctl` is older,
and the script stops the pod through Runpod's web API instead.

From now on the pod stops itself, whether the run succeeds or fails. You can close the SSH window.

## 6. See that it really started (Pod, 5-15 min)

    tail -f results/box.log

| You see | It means |
|---|---|
| `waiting for the server` | vLLM is loading. On a new pod this can take 12 minutes, with an empty GPU for the first 8 |
| `smoke test: workbench, 10 queries` | The server is up and the smoke test is running |
| `PASS` lines, then `smoke status: PASSED` | The smoke test is done, and the H1 run comes next. The server starts again first |
| `all ... frozen items match` | The code is what the pre-registration describes |
| `these differ from docs/preregistration.md` | It is not, so the run did not start. Find out what changed |
| `workbench: 530 queries -> results/h1/...` | The H1 run has started |
| `smoke status: FAILED` | The H1 run will not start and the pod will stop. Read the `FAIL` line above it |
| `vLLM exited` | The server could not start. The lines after it say why |

To check that the GPU is busy: `nvidia-smi`. About 43 of 46 GB in use is normal.

## 7. While it runs (Mac, optional)

    export RCLONE_CONFIG=~/.config/rclone/efv.conf
    rclone cat gdrive:efv/h1-workbench-1/box.log         # refreshed every 10 minutes

The run prints nothing while its 25,440 episodes run, so a quiet log for ten hours is normal.

## 8. When it has finished (Mac, 5 min)

The end of `box.log` should have these three lines:

    finished with exit status 0
    upload confirmed: every file in results/ matches gdrive:efv/h1-workbench-1
    pod: stop

Download the results and compare them with Drive:

    cd ~/Projects/execution-feedback-value
    export RCLONE_CONFIG=~/.config/rclone/efv.conf
    rclone copy gdrive:efv/h1-workbench-1 results/h1-workbench-1
    rclone check gdrive:efv/h1-workbench-1 results/h1-workbench-1 --one-way     # must say "0 differences found"

## 9. Delete the pod (Mac, 1 min)

A stopped pod still costs about $0.53 a day. Deleting it erases its disk for good, so do this only after step 8
said `0 differences found`:

    runpodctl pod delete $POD
    runpodctl pod list --all                        # must be [] again

In a new terminal `$POD` is empty; take the id from `runpodctl pod list --all`.

## 10. Check the run, then analyse it once (Mac)

    r=results/h1-workbench-1/h1/workbench
    uv run python scripts/check_run.py --config configs/h1_workbench.yaml --step1 $r.step1.jsonl --episodes $r.episodes.jsonl

It must say `25440 episodes of 25440` and `run check: PASSED`. It shows no accuracy on purpose. If episodes are
missing, do steps 2 to 5 again with the same `FV_REMOTE`.

Only then run the analysis, once, as the pre-registration says:

    uv run python scripts/frozen_items.py --check docs/preregistration.md
    uv run python -m feedback_value.h1.analyze --step1 $r.step1.jsonl --episodes $r.episodes.jsonl \
      --control results/h1/control.json --out results/h1_workbench.json

## If something goes wrong

| Problem | What to do |
|---|---|
| No L40S is free | Try again later, or use `--gpu-id "NVIDIA RTX 6000 Ada Generation"` (same price and memory). Keep one GPU type for all of H1 |
| A stopped pod says `not enough free GPUs` | Its GPU was rented to someone else. Check step 8 for its results, delete it, start at step 2 |
| `Permission denied (publickey)` | Use the key in step 3. If it still fails, run `runpodctl doctor`, then create a new pod |
| `the server on :8000 does not serve ...` | An old server is still running: `pkill -f "vllm serve"`, then step 5 again |
| The run ended before it was finished | Do steps 2 to 5 again with the **same** `FV_REMOTE`. Finished episodes are fetched from Drive and skipped |
| `UPLOAD NOT CONFIRMED` | Do not delete the pod: the results are only on its disk. Start it and upload by hand with `rclone copy results gdrive:efv/h1-workbench-1` (after `source scripts/gpu/env.sh`) |
| The pod is still running long after the end | `runpodctl pod stop $POD`, or https://console.runpod.io/pods |
