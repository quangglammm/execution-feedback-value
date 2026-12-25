#!/usr/bin/env bash
# From your Mac: run the replication model's smoke test or pilot on a Runpod L40S. MODEL is ministral or gemma;
# the rules are in docs/MODEL-pilot.md.
#
#   bash scripts/gpu/launch_replication.sh ministral smoke --dry-run  # checks only, no pod is created
#   bash scripts/gpu/launch_replication.sh ministral smoke            # new pod, smoke test; the pod STAYS ON (and billing)
#   bash scripts/gpu/launch_replication.sh ministral pilot --pod ID   # the pilot on that pod, which is deleted at the end
#   bash scripts/gpu/launch_replication.sh ministral pilot            # the pilot on a new pod, if the first one is gone
#
# Two stages on purpose: read the smoke test's transcripts before you start the pilot.
# Settings: FV_BRANCH (default: the current branch), FV_REMOTE, FV_AFTER (stop | delete | keep), FV_MAX_HOURS.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,11p' "$0"; }

# LEAKS: this model's special tokens, which must not show up in any transcript.
NAME="${1:-}"
case "$NAME" in
  ministral) MODEL="mistralai/Ministral-3-8B-Instruct-2512"; LEAKS='\[/?(TOOL_CALLS|ARGS|THINK|INST|TOOL_RESULTS)\]' ;;
  gemma) MODEL="google/gemma-4-E4B-it"; LEAKS='<\|?(tool_call|channel)\|?>' ;;
  -h | --help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
STAGE="${2:-}"
case "$STAGE" in
  smoke) STAGE_CMD="bash scripts/serve_and_smoke.sh smoke 10 $NAME"; AFTER="${FV_AFTER:-keep}" ;;
  pilot) STAGE_CMD="bash scripts/serve_and_smoke.sh pilot $NAME"; AFTER="${FV_AFTER:-delete}" ;;
  *) usage >&2; exit 2 ;;
esac
shift 2

DRY_RUN=false
POD_ID=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --pod) POD_ID="${2:?--pod needs a pod id}"; shift 2 ;;
    *) die "unknown option: $1" ;;
  esac
done

REPO_URL="${FV_REPO_URL:-https://github.com/quangglammm/execution-feedback-value}"
BRANCH="${FV_BRANCH:-$(git branch --show-current)}"
GPU_ID="${FV_GPU_ID:-NVIDIA L40S}" # as in the H1 runs
IMAGE="${FV_IMAGE:-runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404}"
REMOTE="${FV_REMOTE:-gdrive:efv/$STAGE-$NAME-1}"
MAX_HOURS="${FV_MAX_HOURS:-6}"
RCLONE_CONF="${FV_RCLONE_CONF:-$HOME/.config/rclone/efv.conf}"
SSH_KEY="${FV_SSH_KEY:-$HOME/.runpod/ssh/runpodctl-ssh-key}"

# ------------------------------------------------------------------ 1. checks, before anything is billed

echo "== 1. Checks"
for tool in runpodctl rclone uv python3; do command -v "$tool" >/dev/null || die "$tool is not installed"; done
[ -f "$RCLONE_CONF" ] || die "missing $RCLONE_CONF (see docs/gpu.md)"
[ -f "$SSH_KEY" ] || die "missing $SSH_KEY (run: runpodctl doctor)"
case "$AFTER" in stop | delete | keep) ;; *) die "FV_AFTER must be stop, delete or keep" ;; esac

# The pod clones from GitHub, so the commit here must be the one there. Comparing the two also catches a
# branch that was never pushed, which `git status` does not call "ahead".
[ -n "$BRANCH" ] || die "not on a branch; set FV_BRANCH"
COMMIT="$(git rev-parse "$BRANCH")"
PUSHED="$(git ls-remote "$REPO_URL" "refs/heads/$BRANCH" | cut -f1)"
if [ "$COMMIT" != "$PUSHED" ]; then
  echo "NOT PUSHED: $BRANCH is ${COMMIT:0:7} here and ${PUSHED:-missing} on GitHub. Run: git push -u origin $BRANCH"
  $DRY_RUN || exit 1
fi
[ -z "$(git status --porcelain)" ] || echo "NOTE: uncommitted changes here will not be on the pod"
uv run python scripts/frozen_items.py --check docs/preregistration.md

rclone --config "$RCLONE_CONF" lsd gdrive:efv >/dev/null || die "cannot read gdrive:efv with $RCLONE_CONF"
if [ -n "$(rclone --config "$RCLONE_CONF" lsf "$REMOTE" 2>/dev/null || true)" ]; then
  echo "NOTE: $REMOTE already has results. Finished episodes are skipped; after a change of settings, set a new FV_REMOTE"
fi
PODS="$(runpodctl pod list --all)"
if [ "$PODS" != "[]" ] && [ -z "$POD_ID" ]; then
  echo "$PODS"
  echo "NOTE: the pods above already exist and may be billing. To use one of them, add --pod ID"
fi

echo
echo "Plan: $STAGE with $MODEL"
echo "  code     $BRANCH at ${COMMIT:0:7}"
echo "  pod      ${POD_ID:-new, $GPU_ID}"
echo "  results  $REMOTE"
echo "  at most  $MAX_HOURS h, then: $AFTER the pod"
if $DRY_RUN; then echo; echo "Dry run finished: no pod was created."; exit 0; fi

# ------------------------------------------------------------------ 2. the pod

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

pod_fields() { # the JSON of `pod create` or `pod get` -> id, ip, port
  python3 -c '
import json, sys
pod = json.load(sys.stdin)
ssh = pod.get("ssh") or {}
print(pod.get("id") or "-", ssh.get("ip") or "-", ssh.get("port") or "-")'
}

echo
if [ -z "$POD_ID" ]; then
  echo "== 2. Creating the pod. Billing starts now"
  BILLING="a new pod"
  CREATED="$(runpodctl pod create --name "efv-$NAME" --gpu-id "$GPU_ID" --cloud-type SECURE --min-cuda-version 13.0 \
    --image "$IMAGE" --container-disk-in-gb 50 --volume-in-gb 80 --ports 22/tcp --wait)"
  read -r POD_ID _ <<<"$(printf '%s' "$CREATED" | pod_fields)"
  [ -n "$POD_ID" ] && [ "$POD_ID" != "-" ] || { POD_ID=""; die "no pod id in: $CREATED"; }
else
  echo "== 2. Using pod $POD_ID"
fi
BILLING="pod $POD_ID"

echo "waiting for the address of $POD_ID"
IP="-"
PORT="-"
for _ in $(seq 1 60); do
  read -r _ IP PORT <<<"$( (runpodctl pod get "$POD_ID" | pod_fields) || echo "- - -")"
  [ "$IP" != "-" ] && [ "$PORT" != "-" ] && break
  sleep 10
done
[ "$IP" != "-" ] && [ "$PORT" != "-" ] || die "no SSH address. If the pod is stopped: runpodctl pod start $POD_ID"

SSH_OPTS=(-i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15)
on_pod() { ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$IP" "$@"; }
for _ in $(seq 1 30); do
  on_pod true </dev/null 2>/dev/null && break
  sleep 5
done
on_pod true </dev/null || die "cannot log in to root@$IP:$PORT"

# ------------------------------------------------------------------ 3. code, data and model

echo
echo "== 3. Installing (about 10 minutes on a new pod)"
scp "${SSH_OPTS[@]}" -P "$PORT" "$RCLONE_CONF" "root@$IP:/workspace/rclone.conf"
on_pod bash -s -- "$REPO_URL" "$BRANCH" "$COMMIT" "$MODEL" <<'EOF'
set -euo pipefail
cd /workspace
flock -n fv-run.lock true || { echo "ERROR: a run is still active on this pod; wait for it to end" >&2; exit 1; }
[ -d execution-feedback-value/.git ] || git clone -b "$2" "$1" execution-feedback-value
cd execution-feedback-value
git fetch --quiet origin "$2"
git checkout --quiet "$2"
git merge --quiet --ff-only "origin/$2"
[ "$(git rev-parse HEAD)" = "$3" ] || { echo "ERROR: the pod has $(git rev-parse HEAD), not $3" >&2; exit 1; }
FV_MODEL="$4" bash scripts/gpu/setup.sh </dev/null 2>&1 | tee /workspace/setup.log
EOF

# ------------------------------------------------------------------ 4. the run, in the background on the pod

echo
echo "== 4. Starting the $STAGE"
on_pod "cd /workspace/execution-feedback-value && FV_REMOTE='$REMOTE' FV_AFTER=$AFTER FV_MAX_HOURS=$MAX_HOURS \
  bash scripts/gpu/run.sh $STAGE_CMD" </dev/null
BILLING=""

LOCAL="results/${REMOTE##*/}"
RCLONE="rclone --config $RCLONE_CONF"
cat <<EOF

The $STAGE is running on pod $POD_ID. You can close this terminal.

Follow it live:
  ssh -i $SSH_KEY -p $PORT root@$IP tail -f /workspace/execution-feedback-value/results/box.log

It has finished when the log ends with "upload confirmed" and "pod: $AFTER". Then get the results:
  $RCLONE copy $REMOTE $LOCAL
  $RCLONE check $REMOTE $LOCAL --one-way
EOF
if [ "$STAGE" = smoke ]; then
  cat <<EOF

Read the transcripts before the pilot (docs/$NAME-pilot.md). This must count 0 in every file:
  grep -cE '$LEAKS' $LOCAL/smoke/*/*.transcripts.jsonl
Then, if they look right:
  bash scripts/gpu/launch_replication.sh $NAME pilot --pod $POD_ID
EOF
else
  echo "Reports: $LOCAL/pilot_$NAME/{workbench,musique}.report.json"
fi
echo
case "$AFTER" in
  keep) echo "THE POD STAYS ON AND BILLING until you run: runpodctl pod delete $POD_ID" ;;
  stop) echo "The pod stops itself, but its disk still costs. When you have the results: runpodctl pod delete $POD_ID" ;;
  delete) echo "The pod deletes itself once the upload is confirmed. Check that it is gone: runpodctl pod list --all" ;;
esac
