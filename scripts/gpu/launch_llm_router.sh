#!/usr/bin/env bash
# From your Mac: run the LLM router's calls on a Runpod L40S. The rules are in docs/llm-router.md.
#
#   bash scripts/gpu/launch_llm_router.sh dev --dry-run   # checks only: nothing is uploaded, no pod is created
#   bash scripts/gpu/launch_llm_router.sh dev             # new pod, the 4B on the dev queries; the pod stops at the end
#   bash scripts/gpu/launch_llm_router.sh eval --pod ID   # after the prompt's hash is committed and pushed: the 4B on the
#                                                         # evaluation queries, then the 9B; the pod is deleted at the end
#   bash scripts/gpu/launch_llm_router.sh eval            # the same on a new pod, if the first one is gone
#
# Two stages on purpose: the evaluation queries may only be sent once the dev checks pass and the prompt is committed.
# The pod runs the current branch as it is on GitHub. A stopped pod given with --pod is started again.
# Settings: FV_REMOTE, FV_AFTER (stop | delete | keep), FV_MAX_HOURS, FV_GPU_ID, FV_IMAGE.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,13p' "$0"; }

SERVE="bash scripts/serve_and_smoke.sh llm_router"
STAGE="${1:-}"
case "$STAGE" in
  dev)
    STAGE_CMD="$SERVE 4b dev"
    MODELS="Qwen/Qwen3.5-4B"
    AFTER="${FV_AFTER:-stop}"
    MAX_HOURS="${FV_MAX_HOURS:-1}" ;;
  eval)
    # The 9B gets its dev check here, with the final prompt, and is left out if it fails. The 4B does not depend on it.
    STAGE_CMD="s=0; $SERVE 4b eval || s=1; $SERVE 9b dev && $SERVE 9b eval || s=1; exit \$s"
    MODELS="Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B"
    AFTER="${FV_AFTER:-delete}"
    MAX_HOURS="${FV_MAX_HOURS:-3}" ;;
  -h | --help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
shift

DRY_RUN=false
POD_ID=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --pod) POD_ID="${2:?--pod needs a pod id}"; shift 2 ;;
    *) die "unknown option: $1" ;;
  esac
done

REPO_URL="https://github.com/quangglammm/execution-feedback-value"
BRANCH="$(git branch --show-current)"
GPU_ID="${FV_GPU_ID:-NVIDIA L40S}" # as in the H1 runs
IMAGE="${FV_IMAGE:-runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404}"
REMOTE="${FV_REMOTE:-gdrive:efv/llm-router-1}" # the same for both stages: eval resumes from what dev left
RCLONE_CONF="${FV_RCLONE_CONF:-$HOME/.config/rclone/efv.conf}"
SSH_KEY="${FV_SSH_KEY:-$HOME/.runpod/ssh/runpodctl-ssh-key}"

# ------------------------------------------------------------------ 1. checks, before anything is billed

not_ready() { # stops a real launch; a dry run goes on, to show everything that is missing at once
  echo "NOT READY: $*" >&2
  $DRY_RUN || exit 1
}

echo "== 1. Checks"
for tool in runpodctl rclone uv python3; do command -v "$tool" >/dev/null || die "$tool is not installed"; done
[ -f "$RCLONE_CONF" ] || die "missing $RCLONE_CONF (see docs/gpu.md)"
[ -f "$SSH_KEY" ] || die "missing $SSH_KEY (run: runpodctl doctor)"
case "$AFTER" in stop | delete | keep) ;; *) die "FV_AFTER must be stop, delete or keep" ;; esac

# The pod clones from GitHub, so what is here must be committed and pushed.
[ -n "$BRANCH" ] || die "not on a branch"
COMMIT="$(git rev-parse HEAD)"
PUSHED="$(git ls-remote "$REPO_URL" "refs/heads/$BRANCH" | cut -f1)"
[ "$COMMIT" = "$PUSHED" ] ||
  not_ready "$BRANCH is ${COMMIT:0:7} here and ${PUSHED:-missing} on GitHub. Run: git push -u origin $BRANCH"
[ -z "$(git status --porcelain -- configs feedback_value scripts)" ] ||
  not_ready "commit the changes in configs/, feedback_value/ and scripts/ first (see git status)"
uv run python scripts/frozen_items.py --check docs/preregistration.md

# The saved first steps hold exactly the split's queries, as the pod will check again. Prints the hash of the
# prompt, the hash in each config, and the files.
INPUTS="$(uv run python - <<'EOF'
from pathlib import Path

import yaml

from feedback_value.llm_router.prompt import prompt_hash
from feedback_value.llm_router.run import load_step1

cfgs = [yaml.safe_load(Path(f"configs/llm_router_{m}.yaml").read_text()) for m in ("4b", "9b")]
hashes = {prompt_hash(c["preambles"]) for c in cfgs}
if len(hashes) != 1 or cfgs[0]["inputs"] != cfgs[1]["inputs"]:
    raise SystemExit("the 4B's and the 9B's configs have different prompts or inputs")
print(*hashes, *(c["prompt_hash"] for c in cfgs))
for stage, files in cfgs[0]["inputs"].items():
    for benchmark, path in files.items():
        load_step1(cfgs[0], stage, benchmark)
        print(path)
EOF
)"
read -r HASH HASH_4B HASH_9B <<<"$INPUTS"
STEP1_FILES="$(tail -n +2 <<<"$INPUTS")"
if [ "$STAGE" = eval ] && { [ "$HASH_4B" != "$HASH" ] || [ "$HASH_9B" != "$HASH" ]; }; then
  not_ready "this prompt's hash is $HASH, but the configs have $HASH_4B (4b) and $HASH_9B (9b)." \
    "Once the dev checks pass, put it in both, commit and push"
fi

rclone --config "$RCLONE_CONF" lsd gdrive:efv >/dev/null || die "cannot read gdrive:efv with $RCLONE_CONF"
PODS="$(runpodctl pod list --all)"
if [ "$PODS" != "[]" ] && [ -z "$POD_ID" ]; then
  echo "$PODS"
  echo "NOTE: the pods above already exist and may be billing. To use one of them, add --pod ID"
fi

echo
echo "Plan: $STAGE, with $MODELS"
echo "  code     $BRANCH at ${COMMIT:0:7}, prompt $HASH"
echo "  pod      ${POD_ID:-new, $GPU_ID}"
echo "  results  $REMOTE"
echo "  at most  $MAX_HOURS h, then: $AFTER the pod"
if $DRY_RUN; then echo; echo "Dry run finished: nothing was uploaded and no pod was created."; exit 0; fi

echo
echo "== 2. Uploading the saved first steps, which run.sh fetches on the pod"
while read -r file; do
  rclone --config "$RCLONE_CONF" copyto "$file" "$REMOTE/${file#results/}"
done <<<"$STEP1_FILES"

# ------------------------------------------------------------------ 3. the pod

# Until run.sh has taken over on the pod, nothing there stops it, so say so however this script ends.
BILLING=""
on_exit() {
  local status=$?
  [ $status -ne 0 ] && [ -n "$BILLING" ] || return 0
  echo >&2
  echo "STOPPED EARLY, and $BILLING may STILL BE BILLING. Look, then stop or delete it:" >&2
  echo "  runpodctl pod list --all" >&2
  echo "  runpodctl pod stop ${POD_ID:-ID}      # keeps its disk" >&2
  echo "  runpodctl pod delete ${POD_ID:-ID}    # erases it" >&2
}
trap on_exit EXIT

pod_fields() { # the JSON of `pod create` or `pod get` -> id, ip, port, status
  python3 -c '
import json, sys
pod = json.load(sys.stdin)
ssh = pod.get("ssh") or {}
print(pod.get("id") or "-", ssh.get("ip") or "-", ssh.get("port") or "-", pod.get("runtimeStatus") or "-")'
}

echo
if [ -z "$POD_ID" ]; then
  echo "== 3. Creating the pod. Billing starts now"
  BILLING="a new pod"
  CREATED="$(runpodctl pod create --name efv-llm-router --gpu-id "$GPU_ID" --cloud-type SECURE --min-cuda-version 13.0 \
    --image "$IMAGE" --container-disk-in-gb 50 --volume-in-gb 80 --ports 22/tcp --wait)"
  read -r POD_ID _ <<<"$(printf '%s' "$CREATED" | pod_fields)"
  [ -n "$POD_ID" ] && [ "$POD_ID" != "-" ] || { POD_ID=""; die "no pod id in: $CREATED"; }
else
  echo "== 3. Using pod $POD_ID"
  FOUND="$(runpodctl pod get "$POD_ID")" || die "cannot find pod $POD_ID"
  read -r _ _ _ POD_STATUS <<<"$(printf '%s' "$FOUND" | pod_fields)"
  BILLING="pod $POD_ID"
  if [ "$POD_STATUS" = stopped ]; then
    echo "it is stopped, so starting it. Billing starts now"
    runpodctl pod start "$POD_ID" >/dev/null ||
      die "cannot start it. If its GPU was rented to someone else, delete it and run this again without --pod"
  fi
fi
BILLING="pod $POD_ID"

SSH_OPTS=(-i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15)
on_pod() { ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$IP" "$@"; }

echo "waiting until $POD_ID accepts a login"
IP="-"
PORT="-"
LOGGED_IN=false
for _ in $(seq 1 60); do # ask for the address each time, because a restarted pod gets a new port
  read -r _ IP PORT _ <<<"$( (runpodctl pod get "$POD_ID" | pod_fields) || echo "- - - -")"
  if [ "$IP" != "-" ] && [ "$PORT" != "-" ] && on_pod true </dev/null 2>/dev/null; then LOGGED_IN=true; break; fi
  sleep 10
done
if ! $LOGGED_IN; then
  [ "$IP" = "-" ] || on_pod true </dev/null || true # once more, to show ssh's own message
  die "cannot log in to pod $POD_ID at $IP:$PORT"
fi

# ------------------------------------------------------------------ 4. code and models

echo
echo "== 4. Installing (about 10 minutes on a new pod)"
scp "${SSH_OPTS[@]}" -P "$PORT" "$RCLONE_CONF" "root@$IP:/workspace/rclone.conf"
on_pod bash -s -- "$REPO_URL" "$BRANCH" "$COMMIT" "$MODELS" <<'EOF'
set -euo pipefail
cd /workspace
flock -n fv-run.lock true || { echo "ERROR: a run is still active on this pod; wait for it to end" >&2; exit 1; }
[ -d execution-feedback-value/.git ] || git clone -b "$2" "$1" execution-feedback-value
cd execution-feedback-value
git fetch --quiet origin "$2"
git checkout --quiet "$2"
git merge --quiet --ff-only "origin/$2"
[ "$(git rev-parse HEAD)" = "$3" ] || { echo "ERROR: the pod has $(git rev-parse HEAD), not $3" >&2; exit 1; }
bash scripts/gpu/setup.sh </dev/null 2>&1 | tee /workspace/setup.log
source scripts/gpu/env.sh
shift 3 # the rest are the models: ssh joins its arguments with spaces, so each arrives as one of its own
for model in "$@"; do "$WORK/vllm-env/bin/hf" download "$model" </dev/null; done
EOF

# ------------------------------------------------------------------ 5. the run, in the background on the pod

echo
echo "== 5. Starting the $STAGE queries"
on_pod "cd /workspace/execution-feedback-value && FV_REMOTE='$REMOTE' FV_AFTER=$AFTER FV_MAX_HOURS=$MAX_HOURS \
  bash scripts/gpu/run.sh bash -c '$STAGE_CMD'" </dev/null
BILLING=""

RCLONE="rclone --config $RCLONE_CONF"
cat <<EOF

The $STAGE queries are running on pod $POD_ID. You can close this terminal.

Follow it live:
  ssh -i $SSH_KEY -p $PORT root@$IP tail -f /workspace/execution-feedback-value/results/box.log

It has finished when the log ends with "upload confirmed" and "pod: $AFTER". Then read the checks and get the results:
  $RCLONE cat $REMOTE/box.log | grep -E 'PASS|FAIL|prompt_hash|failed calls|upload'
  $RCLONE copy $REMOTE results --include '/llm_router_*/**'

EOF
if [ "$STAGE" = dev ]; then
  cat <<EOF
If every check says PASS, put the hash into both configs, commit and push, and start the evaluation queries:
  sed -i '' 's/^prompt_hash: .*/prompt_hash: "$HASH"/' configs/llm_router_4b.yaml configs/llm_router_9b.yaml
  git commit -m "feat(llm-router): fix the prompt after the dev checks" configs/llm_router_4b.yaml configs/llm_router_9b.yaml
  git push
  bash scripts/gpu/launch_llm_router.sh eval --pod $POD_ID
If one says FAIL, the wording may change at most twice (docs/llm-router.md). Then run dev again with --pod $POD_ID
EOF
else
  cat <<EOF
Both models must say "llm_router status: PASSED". If only the 9B failed its dev checks, it is left out and the 4B counts.
Then, on this Mac, the control before the analysis: see "Run it" in docs/llm-router.md
EOF
fi
echo
case "$AFTER" in
  keep) echo "THE POD STAYS ON AND BILLING until you run: runpodctl pod delete $POD_ID" ;;
  stop) echo "The pod stops itself, but its disk still costs. When you no longer need it: runpodctl pod delete $POD_ID" ;;
  delete) echo "The pod deletes itself once the upload is confirmed. Check that it is gone: runpodctl pod list --all" ;;
esac
