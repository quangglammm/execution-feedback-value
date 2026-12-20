# Sourced by setup.sh and run.sh. Everything that must survive a pod stop lives under /workspace, the
# volume disk: Runpod erases the rest of the disk when a pod stops.
WORK="${FV_WORK:-/workspace}"
export HF_HOME="$WORK/hf"
export UV_PYTHON_INSTALL_DIR="$WORK/uv-python"
export UV_LINK_MODE=copy # the uv cache is on the other disk, so it cannot hard-link
export RCLONE_CONFIG="${RCLONE_CONFIG:-$WORK/rclone.conf}"
export PATH="$WORK/bin:$PATH:$WORK/vllm-env/bin" # vllm-env last: its python must not shadow others

# SSH sessions do not always get the variables Runpod gives the container, so read them from process 1.
# Only when unset: the tests set one to empty to mean "not on a pod", also when they run on a real pod.
for name in RUNPOD_POD_ID RUNPOD_API_KEY; do
  if [ -z "${!name+set}" ] && [ -r /proc/1/environ ]; then
    value="$(tr '\0' '\n' </proc/1/environ | sed -n "s/^$name=//p")"
    if [ -n "$value" ]; then export "$name=$value"; fi
  fi
done
