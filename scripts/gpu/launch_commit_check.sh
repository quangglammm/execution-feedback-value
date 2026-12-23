#!/usr/bin/env bash
# From your Mac: create a fresh RunPod L40S pod, set it up, and run the dev-split commit-check test.
#
#   bash scripts/gpu/launch_commit_check.sh --dry-run            # pre-flight checks only (no pod created)
#   bash scripts/gpu/launch_commit_check.sh                      # create pod, run 4B + 9B dev commit-check
#   bash scripts/gpu/launch_commit_check.sh --model 4b           # run 4B only
#   bash scripts/gpu/launch_commit_check.sh --model 9b           # run 9B only
#   bash scripts/gpu/launch_commit_check.sh --pod ID             # reuse an existing running pod
#
# Defaults match h1-workbench-1 / h1-musique-1 (NVIDIA L40S, same image) for hardware consistency.
# Expected runtime: ~1-1.5 h total for both 4B + 9B (60 dev queries each, <= 1,680 ep/model) -> ~$2 on L40S.
set -euo pipefail
cd "$(dirname "$0")/../.."

REPO_URL="${FV_REPO_URL:-https://github.com/quangglammm/execution-feedback-value}"
BRANCH="${FV_BRANCH:-main}"
POD_NAME="${FV_POD_NAME:-efv-commit-check}"
GPU_ID="${FV_GPU_ID:-NVIDIA L40S}"
IMAGE="${FV_IMAGE:-runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404}"
REMOTE="${FV_REMOTE:-gdrive:efv/commit-check-dev-2}"
MAX_HOURS="${FV_MAX_HOURS:-6}"
AFTER="${FV_AFTER:-stop}"
RCLONE_CONF="${FV_RCLONE_CONF:-$HOME/.config/rclone/efv.conf}"
SSH_KEY="${FV_SSH_KEY:-$HOME/.runpod/ssh/runpodctl-ssh-key}"

DRY_RUN=false
POD_ID=""
MODEL_SET="both"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --pod) POD_ID="${2:?--pod requires a pod id}"; shift 2 ;;
    --model) MODEL_SET="${2:?--model requires 4b | 9b | both}"; shift 2 ;;
    -h | --help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

case "$MODEL_SET" in
  4b)
    STAGE_CMD="bash scripts/serve_and_smoke.sh commit_check 4b"
    EXTRA_MODELS="" ;;
  9b)
    STAGE_CMD="bash scripts/serve_and_smoke.sh commit_check 9b"
    EXTRA_MODELS="Qwen/Qwen3.5-9B" ;;
  both)
    STAGE_CMD="bash scripts/serve_and_smoke.sh commit_check 4b && bash scripts/serve_and_smoke.sh commit_check 9b"
    EXTRA_MODELS="Qwen/Qwen3.5-9B" ;;
  *) die "unknown --model $MODEL_SET (expected: 4b | 9b | both)" ;;
esac

# ------------------------------------------------------------------ 1. pre-flight checks (no billing yet)

echo "== 1. Pre-flight checks"
command -v runpodctl >/dev/null || die "runpodctl not installed (brew install runpod/runpodctl/runpodctl)"
command -v rclone >/dev/null || die "rclone not installed (brew install rclone)"
command -v uv >/dev/null || die "uv not installed"
[ -f "$RCLONE_CONF" ] || die "missing rclone config: $RCLONE_CONF"
[ -f "$SSH_KEY" ] || die "missing RunPod SSH key: $SSH_KEY (run: runpodctl doctor)"

# Make sure the branch being cloned by the pod is pushed to origin
if git status -sb | grep -q "ahead"; then
  echo "WARNING: local branch '$BRANCH' is ahead of origin. Push first so the pod gets your commits!"
  $DRY_RUN || die "push '$BRANCH' before launching (git push origin $BRANCH)"
fi

uv run python scripts/frozen_items.py --check docs/preregistration.md

echo "Checking Google Drive access..."
rclone --config "$RCLONE_CONF" lsd gdrive:efv >/dev/null || die "cannot list gdrive:efv with $RCLONE_CONF"

echo "Checking existing RunPod pods..."
EXISTING_PODS="$(runpodctl pod list --all)"
echo "$EXISTING_PODS"
if [ "$EXISTING_PODS" != "[]" ] && [ -z "$POD_ID" ]; then
  echo "NOTE: there are existing pod(s) above. Make sure none are forgotten and billing."
fi

REMOTE_CMD="FV_MAX_HOURS=$MAX_HOURS FV_REMOTE=$REMOTE FV_AFTER=$AFTER bash scripts/gpu/run.sh bash -c '$STAGE_CMD'"

echo ""
echo "Plan:"
echo "  repo / branch : $REPO_URL ($BRANCH)"
echo "  models        : $MODEL_SET"
echo "  gpu / image   : $GPU_ID / $IMAGE"
echo "  drive remote  : $REMOTE"
echo "  max hours     : ${MAX_HOURS}h (then: $AFTER)"
echo "  remote cmd    : $REMOTE_CMD"

if $DRY_RUN; then
  echo ""
  echo "Dry run passed. Re-run without --dry-run to create the pod and launch."
  exit 0
fi

# ------------------------------------------------------------------ 2. create (or look up) pod

CREATED_POD=""
on_error() {
  if [ -n "$CREATED_POD" ]; then
    echo "" >&2
    echo "FAILED after pod $CREATED_POD was created! It is STILL BILLING." >&2
    echo "Stop or delete it right away:" >&2
    echo "  runpodctl pod stop $CREATED_POD" >&2
    echo "  runpodctl pod delete $CREATED_POD" >&2
  fi
}
trap on_error ERR

parse_pod_json() {
  python3 -c '
import json, sys
d = json.load(sys.stdin)
pid = d.get("id", "")
ssh = d.get("ssh") or {}
ip = ssh.get("ip") or d.get("publicIp") or ""
port = ssh.get("port") or (d.get("portMappings") or {}).get("22") or ""
print(f"{pid}\t{ip}\t{port}")
'
}

if [ -z "$POD_ID" ]; then
  echo ""
  echo "== 2. Creating pod ($POD_NAME on $GPU_ID; billing starts now)"
  CREATE_JSON="$(runpodctl pod create \
    --name "$POD_NAME" \
    --gpu-id "$GPU_ID" \
    --cloud-type SECURE \
    --min-cuda-version 13.0 \
    --image "$IMAGE" \
    --container-disk-in-gb 50 \
    --volume-in-gb 80 \
    --ports 22/tcp \
    --wait)"
  IFS=$'\t' read -r POD_ID IP PORT <<<"$(printf '%s' "$CREATE_JSON" | parse_pod_json)"
  [ -n "$POD_ID" ] || die "could not parse pod id from: $CREATE_JSON"
  CREATED_POD="$POD_ID"
  echo "Created pod: $POD_ID"
else
  echo ""
  echo "== 2. Reusing existing pod $POD_ID"
  IP=""
  PORT=""
fi

if [ -z "${IP:-}" ] || [ -z "${PORT:-}" ]; then
  echo "Waiting for SSH address via runpodctl pod get $POD_ID..."
  for _ in $(seq 1 60); do
    GET_JSON="$(runpodctl pod get "$POD_ID")"
    IFS=$'\t' read -r _ IP PORT <<<"$(printf '%s' "$GET_JSON" | parse_pod_json)"
    [ -n "$IP" ] && [ -n "$PORT" ] && break
    sleep 10
  done
fi
[ -n "${IP:-}" ] && [ -n "${PORT:-}" ] || die "pod $POD_ID never reported an SSH ip/port"
echo "SSH target: root@$IP:$PORT"

SSH_OPTS=(-i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15)

echo "Waiting for sshd to accept logins..."
for _ in $(seq 1 30); do
  ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$IP" true 2>/dev/null && break
  sleep 5
done
ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$IP" true || die "SSH login failed for root@$IP:$PORT"

# ------------------------------------------------------------------ 3. upload rclone.conf & set up pod

echo ""
echo "== 3. Copying rclone config to /workspace/rclone.conf"
scp "${SSH_OPTS[@]}" -P "$PORT" "$RCLONE_CONF" "root@$IP:/workspace/rclone.conf"

echo ""
echo "== 4. Cloning repo ($BRANCH) and running scripts/gpu/setup.sh (~10 min)"
ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$IP" bash -s -- "$REPO_URL" "$BRANCH" "$EXTRA_MODELS" <<'EOF'
set -euo pipefail
REPO_URL="$1"
BRANCH="$2"
EXTRA_MODELS="$3"
mkdir -p /workspace
cd /workspace
if [ ! -d execution-feedback-value/.git ]; then
  git clone -b "$BRANCH" "$REPO_URL" execution-feedback-value
else
  git -C execution-feedback-value fetch origin "$BRANCH"
  git -C execution-feedback-value checkout "$BRANCH"
  git -C execution-feedback-value pull --ff-only origin "$BRANCH"
fi
cd execution-feedback-value
bash scripts/gpu/setup.sh 2>&1 | tee /workspace/setup.log
if [ -n "$EXTRA_MODELS" ]; then
  source scripts/gpu/env.sh
  for m in $EXTRA_MODELS; do
    echo "== pre-downloading $m"
    "$WORK/vllm-env/bin/hf" download "$m"
  done
fi
EOF

# ------------------------------------------------------------------ 4. launch background run

echo ""
echo "== 5. Starting commit-check ($MODEL_SET) in the background"
ssh "${SSH_OPTS[@]}" -p "$PORT" "root@$IP" "cd /workspace/execution-feedback-value && $REMOTE_CMD"

# Run is now owned by run.sh (which will stop the pod on exit or FV_MAX_HOURS).
CREATED_POD=""

cat <<EOF

== Launched successfully!
Pod ID : $POD_ID (will auto-$AFTER when finished or at ${MAX_HOURS}h)
SSH    : ssh -i $SSH_KEY -p $PORT root@$IP
Remote : $REMOTE

Watch progress (refreshed every 10 min on Drive):
  rclone --config $RCLONE_CONF cat $REMOTE/box.log

Or live on the pod:
  ssh -i $SSH_KEY -p $PORT root@$IP 'tail -f /workspace/execution-feedback-value/results/box.log'

When finished ("upload confirmed" and "pod: $AFTER" at the end of box.log):
  rclone --config $RCLONE_CONF copy $REMOTE results/commit-check-dev-2
  rclone --config $RCLONE_CONF check $REMOTE results/commit-check-dev-2 --one-way
  runpodctl pod delete $POD_ID
  runpodctl pod list --all

Then inspect the summaries and stopping rule:
  uv run python -m feedback_value.commit_check.analyze \\
    --pauses results/commit-check-dev-2/commit_check_4b/workbench.pauses.jsonl \\
    --episodes results/commit-check-dev-2/commit_check_4b/workbench.episodes.jsonl \\
    --out results/commit_check_4b_v2.json
  uv run python -m feedback_value.commit_check.analyze \\
    --pauses results/commit-check-dev-2/commit_check_9b/workbench.pauses.jsonl \\
    --episodes results/commit-check-dev-2/commit_check_9b/workbench.episodes.jsonl \\
    --out results/commit_check_9b_v2.json
EOF
