# Running on a rented GPU

To do a run step by step, follow [gpu-walkthrough.md](gpu-walkthrough.md). This page holds the choices and reasons.

One pod, one command, then the pod stops itself. Results are copied to your own storage while the command
runs, so losing the pod loses at most the last few minutes, and a new pod resumes from that copy.

| Script (run on the pod) | What it does |
|---|---|
| `scripts/gpu/setup.sh` | Installs uv, rclone, the project and vLLM; fetches the data and the model |
| `scripts/gpu/run.sh <command>` | Runs the command in the background, uploads `results/` every 10 minutes, checks the final upload by checksum, then stops (or deletes) the pod |

## Which GPU

Runpod, Secure Cloud, on demand, **one L40S (48 GB)**. Prices seen on 2026-12-20; check them before renting.

| GPU | Memory | $/hour | Verdict |
|---|---|---|---|
| **L40S** (or RTX 6000 Ada, same price) | 48 GB | 1.09 | The choice: FP8 in hardware, and room for 64 requests at once |
| RTX 4090 | 24 GB | 0.89 | The fallback. The model fits, but there is less room for concurrent requests |
| H100 PCIe | 80 GB | 2.89 | Only worth it if it runs more than 2.7 times as fast as the L40S |
| A40, A6000, A100, RTX 3090 | 24-80 GB | 0.50-2.19 | Avoid: these have no FP8 hardware, and the plan serves FP8 |

Use one GPU type and one vLLM version for a whole experiment. The same seed can give different text on
different hardware. `results/box.txt` records the GPU, vLLM version and commit of every run.

## Once: storage and accounts

1. On your machine: `brew install rclone runpod/runpodctl/runpodctl`, then `runpodctl doctor` (API key, SSH key).
2. Make an rclone remote named `gdrive` with `rclone config`, saved to a file used only for this:
   `rclone config --config ~/.config/rclone/efv.conf`. Two answers matter:
   - **client_id**: make your own (https://rclone.org/drive/#making-your-own-client-id). rclone's shared one
     stops working during 2026.
   - **scope**: `drive.file`. The pod can then only touch files rclone made, not the rest of your Drive.
     It also means rclone cannot see results that Colab saved.

Any other rclone remote works too, for example an S3 or Cloudflare R2 bucket with a key for that bucket only.

## Every run

On your machine. Push first: the pod runs what is on GitHub, not your local files.

    git status -sb        # must not say "ahead"
    runpodctl pod create --name efv --gpu-id "NVIDIA L40S" --cloud-type SECURE --min-cuda-version 13.0 \
      --image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404 \
      --container-disk-in-gb 50 --volume-in-gb 80 --ports 22/tcp --wait
    scp -P PORT ~/.config/rclone/efv.conf root@IP:/workspace/rclone.conf
    ssh -p PORT root@IP

CUDA 13.0 is the minimum because the vLLM release that `setup.sh` pins is built for it. On the pod:

    cd /workspace && git clone -b BRANCH https://github.com/quangglammm/execution-feedback-value && cd execution-feedback-value
    nohup bash scripts/gpu/setup.sh >/workspace/setup.log 2>&1 &
    tail -f /workspace/setup.log     # done at "ready, at commit ..."; closing the session does not stop it

First time only, a one-minute test that the upload arrives and the pod really stops:

    FV_REMOTE=gdrive:efv/test bash scripts/gpu/run.sh echo hello

Then start the pod again (`runpodctl pod start POD_ID`; its port may change) and run the real thing:

    FV_REMOTE=gdrive:efv/smoke-5 FV_AFTER=keep bash scripts/gpu/run.sh bash scripts/serve_and_smoke.sh smoke 10
    FV_REMOTE=gdrive:efv/pilot-1 FV_AFTER=delete bash scripts/gpu/run.sh bash scripts/serve_and_smoke.sh pilot
    FV_REMOTE=gdrive:efv/pilot-4b-1 FV_AFTER=delete bash scripts/gpu/run.sh bash scripts/serve_and_smoke.sh pilot 4b
    FV_REMOTE=gdrive:efv/pilot-ministral-1 FV_AFTER=delete bash scripts/gpu/run.sh bash scripts/serve_and_smoke.sh pilot ministral   # see ministral-pilot.md
    FV_REMOTE=gdrive:efv/control-1 bash scripts/gpu/run.sh \
      bash -c "bash scripts/serve_and_smoke.sh smoke 10 && bash scripts/serve_and_smoke.sh control"

    FV_MAX_HOURS=16 FV_REMOTE=gdrive:efv/h1-workbench-1 bash scripts/gpu/run.sh \
      bash -c "bash scripts/serve_and_smoke.sh smoke 10 && bash scripts/serve_and_smoke.sh h1 workbench"

The last two go on only if the smoke test passes. The full H1 run needs `FV_MAX_HOURS`, because the default of 6
hours would end it early, and it refuses to start if anything differs from `docs/preregistration.md`. `FV_AFTER=keep` leaves the pod running and billing, for reading the smoke before starting the pilot.
Use a new `FV_REMOTE` folder whenever prompts, sampling or the model change, and a fresh `results/` with it:
a run skips every episode it finds already recorded. The settings are listed at the top of `run.sh`.

The LLM router has a launcher that does all of the above from your machine: `scripts/gpu/launch_llm_router.sh`, see
[llm-router.md](llm-router.md).

From your machine, while it runs and afterwards:

    rclone --config ~/.config/rclone/efv.conf cat gdrive:efv/pilot-1/box.log      # progress, refreshed at each upload
    rclone --config ~/.config/rclone/efv.conf copy gdrive:efv/pilot-1 results/pilot-1
    runpodctl pod list --all                                                      # nothing left that bills?

## What a pod costs after the run

| State | GPU | 80 GB volume |
|---|---|---|
| Running, idle | $1.09/hour | $0.10/GB/month |
| Stopped | nothing | $0.20/GB/month, about $0.53/day |
| Deleted | nothing | nothing; the data on it is gone |

Stop between sessions on the same day, delete otherwise: `setup.sh` rebuilds a pod. A stopped pod can also
fail to restart if its GPU was rented to someone else; then delete it and start a new one.

## If something goes wrong

- **The upload could not be confirmed:** the pod is stopped, never deleted, even with `FV_AFTER=delete`.
  Start it again; `results/` is still on its volume.
- **`run.sh` itself died:** a separate timer stops the pod 30 minutes after `FV_MAX_HOURS`.
- **Your Runpod balance reaches $0:** Runpod deletes pods like this one, volume included. Keep enough credit.
- **A resumed run fails with `JSONDecodeError`:** the last line of a `.jsonl` file was cut off. Delete that line.
