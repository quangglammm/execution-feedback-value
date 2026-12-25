#!/usr/bin/env bash
# On a fresh GPU pod, from the repo in /workspace: install everything, fetch the data and the model.
#
#   bash scripts/gpu/setup.sh
#
# Safe to run again: each step is skipped or is quick when it is already done. See docs/gpu.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/gpu/env.sh

VLLM_VERSION="${FV_VLLM_VERSION:-0.35.0}" # pinned, so that every box of one experiment serves the same way
MODEL="${FV_MODEL:-Qwen/Qwen3.5-4B}" # the H1 model; FV_MODEL=mistralai/Ministral-3-8B-Instruct-2512 for the replication
WORKBENCH_COMMIT=49c7dfd00c03d384ec59ea57374f50b766aa5613 # docs/data.md

mkdir -p "$WORK/bin"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/bin" UV_NO_MODIFY_PATH=1 sh
fi
if ! command -v rclone >/dev/null; then
  curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip
  python3 -c "import zipfile; zipfile.ZipFile('/tmp/rclone.zip').extractall('/tmp/rclone')"
  install -m 755 /tmp/rclone/*/rclone "$WORK/bin/rclone"
fi

echo "== project environment"
uv sync --group workbench --group data

echo "== vLLM $VLLM_VERSION, in its own environment (it pins its own torch)"
[ -d "$WORK/vllm-env" ] || uv venv --python 3.12 "$WORK/vllm-env"
uv pip install --python "$WORK/vllm-env/bin/python" "vllm==$VLLM_VERSION" --torch-backend=auto

echo "== data"
[ -d data/workbench ] || git clone https://github.com/olly-styles/WorkBench data/workbench
git -C data/workbench checkout --quiet "$WORKBENCH_COMMIT"
uv run --group data python scripts/download_musique.py

echo "== model"
"$WORK/vllm-env/bin/hf" download "$MODEL"

echo "== checks"
"$WORK/vllm-env/bin/python" -c "import torch; assert torch.cuda.is_available(), 'torch cannot use the GPU (driver too old for this vLLM?)'"
uv run pytest -q
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "ready, at commit $(git log -1 --format='%h %s')"
[ -f "$RCLONE_CONFIG" ] || echo "still missing: $RCLONE_CONFIG (see docs/gpu.md)"
