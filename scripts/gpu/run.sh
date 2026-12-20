#!/usr/bin/env bash
# On the GPU pod: run one command, keep its results uploaded, then stop the pod so it costs nothing more.
#
#   FV_REMOTE=gdrive:efv/pilot-1 bash scripts/gpu/run.sh bash scripts/serve_and_smoke.sh pilot
#
#   FV_REMOTE        where results/ is copied: an rclone remote and folder (required)
#   FV_AFTER         stop (default) | delete | keep: what happens to the pod at the end
#   FV_MAX_HOURS     the command is ended after this long (default 6)
#   FV_SYNC_MINUTES  minutes between uploads while it runs (default 10)
#
# The order of things:
#   1. Check, while you watch, that the upload works and that the pod can be stopped from here.
#   2. Fetch earlier results from FV_REMOTE, so that a new pod resumes where the last one ended.
#   3. Carry on in the background (closing SSH is fine): run the command, uploading as it goes.
#   4. Upload everything and compare checksums. Then stop or delete the pod, whether or not the command
#      succeeded. If the upload could not be confirmed, the pod is only ever stopped, never deleted.
# A separate timer stops the pod 30 minutes after FV_MAX_HOURS, in case this script itself dies.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu/env.sh

REMOTE="${FV_REMOTE:-}"
AFTER="${FV_AFTER:-stop}"
MAX_HOURS="${FV_MAX_HOURS:-6}"
SYNC_MINUTES="${FV_SYNC_MINUTES:-10}"
SNAPSHOT="${TMPDIR:-/tmp}/fv-snapshot"
LOCK="$WORK/fv-run.lock"
LOG=results/box.log # this run's own log; it still grows during the final check, so it is uploaded separately

die() { echo "ERROR: $*" >&2; exit 1; }

upload() { rclone copy "$1" "$REMOTE" --exclude "/$(basename "$LOG")"; }

upload_confirmed() {
  for attempt in 1 2 3 4 5; do
    upload results && rclone check results "$REMOTE" --one-way --exclude "/$(basename "$LOG")" && return 0
    echo "upload attempt $attempt failed"
    sleep "${FV_RETRY_SECONDS:-60}"
  done
  return 1
}

pod() { # pod stop | pod delete
  runpodctl pod "$1" "$RUNPOD_POD_ID" && return 0
  local url="https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" auth="Authorization: Bearer ${RUNPOD_API_KEY:-}"
  if [ "$1" = delete ]; then
    curl -fsS -X DELETE "$url" -H "$auth"
  else
    curl -fsS -X POST "$url/action" -H "$auth" -H "Content-Type: application/json" -d '{"action":"stop"}'
  fi
}

end_pod() { # end_pod stop | end_pod delete: keep trying, because a pod that stays up costs money
  for _ in $(seq 1 10); do
    pod "$1" && return 0
    [ "$1" = delete ] && pod stop && return 0
    sleep "${FV_RETRY_SECONDS:-60}"
  done
  echo "COULD NOT $1 THE POD. Do it by hand: https://console.runpod.io/pods"
  return 1
}

# ------------------------------------------------------------------ 1-2. in the foreground

if [ "${FV_PHASE:-check}" = check ]; then
  [ $# -gt 0 ] || die "no command given; see the top of this file"
  [ -n "$REMOTE" ] || die "set FV_REMOTE, e.g. gdrive:efv/pilot-1"
  case "$AFTER" in stop | delete | keep) ;; *) die "FV_AFTER must be stop, delete or keep" ;; esac
  [[ "$MAX_HOURS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "FV_MAX_HOURS must be a number of hours"
  [[ "$SYNC_MINUTES" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "FV_SYNC_MINUTES must be a number of minutes"
  flock -n "$LOCK" true || die "another run is active; when it ends it would stop the pod under this one"
  if [ "$AFTER" != keep ]; then
    [ -n "${RUNPOD_POD_ID:-}" ] || die "RUNPOD_POD_ID is not set, so the pod cannot be stopped from here"
    command -v runpodctl >/dev/null || die "runpodctl is missing"
    mountpoint -q "$WORK" || die "$WORK is not a volume, so stopping the pod would erase results/"
    case "$PWD/" in "$WORK"/*) ;; *) die "the repo must be inside $WORK, or stopping the pod erases it" ;; esac
    runpodctl pod get "$RUNPOD_POD_ID" >/dev/null ||
      echo "WARNING: runpodctl cannot see this pod. Try the one-minute test in docs/gpu.md before a long run."
  fi

  mkdir -p results
  rclone mkdir "$REMOTE" || die "cannot write to $REMOTE"
  rclone copy "$REMOTE" results --ignore-existing --exclude "/$(basename "$LOG")" || die "cannot read $REMOTE"
  { # what produced these results: one entry per run
    echo "== $(date -u +%FT%TZ) $*"
    echo "commit $(git rev-parse HEAD)"
    git status --short
    echo "vllm $("$WORK/vllm-env/bin/python" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
  } >>results/box.txt
  upload results || die "cannot upload to $REMOTE"

  FV_PHASE=run nohup setsid bash "$0" "$@" >"$LOG" 2>&1 </dev/null &
  echo "running in the background, at most $MAX_HOURS h, then: $AFTER. You can close this session."
  echo "  follow it here:      tail -f $PWD/$LOG"
  echo "  from your own machine: rclone cat $REMOTE/$(basename "$LOG")"
  exit 0
fi

# ------------------------------------------------------------------ 3-4. in the background

exec 9>"$LOCK"
flock -n 9 || die "another run is active"

timer=""
if [ "$AFTER" != keep ]; then
  (sleep "${MAX_HOURS}h" 30m && end_pod stop) 9>&- &
  timer=$!
  disown "$timer"
fi

(
  while sleep "${SYNC_MINUTES}m"; do
    # Upload a copy, because rclone refuses files that grow while it reads them.
    rm -rf "$SNAPSHOT" && cp -a results "$SNAPSHOT" && upload "$SNAPSHOT" || echo "upload failed, will try again"
    rclone copyto "$SNAPSHOT/$(basename "$LOG")" "$REMOTE/$(basename "$LOG")" || true
  done
) 9>&- &
syncer=$!

echo "$(date -u +%FT%TZ) start: $*"
timeout --kill-after=2m "${MAX_HOURS}h" "$@" 9>&-
status=$?
[ $status -eq 124 ] && echo "ended: it reached FV_MAX_HOURS=$MAX_HOURS"
echo "$(date -u +%FT%TZ) finished with exit status $status"

# Its children too: an upload still in flight could overwrite the final one with older files.
kill "$syncer" $(pgrep -P "$syncer") 2>/dev/null
wait "$syncer" 2>/dev/null

if upload_confirmed; then
  echo "upload confirmed: every file in results/ matches $REMOTE"
else
  echo "UPLOAD NOT CONFIRMED: results/ is only on this pod's volume"
  [ "$AFTER" = delete ] && AFTER=stop
fi
echo "pod: $AFTER"
rclone copyto "$LOG" "$REMOTE/$(basename "$LOG")"

if [ "$AFTER" = keep ]; then exit $status; fi
end_pod "$AFTER"
