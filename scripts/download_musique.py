"""Download MuSiQue answerable v1.0 dev (2,417 questions) to data/musique/.

The official release (StonyBrookNLP/musique) is distributed through Google Drive. We use the Hugging
Face mirror `dgslibisey/MuSiQue`, which holds the official files byte for byte under their official
names; `scripts/musique_check.py` checks the schema and row count after download. The revision is
pinned so everyone gets the same file.

    uv run --group data python scripts/download_musique.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

REPO = "dgslibisey/MuSiQue"
REVISION = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"  # 2023-06-16, the mirror's only commit of this file
FILENAME = "musique_ans_v1.0_dev.jsonl"
TARGET = Path("data/musique") / FILENAME


def main() -> None:
    from huggingface_hub import hf_hub_download

    if TARGET.exists():
        print(f"{TARGET} already exists; delete it to download again")
        return
    cached = hf_hub_download(REPO, FILENAME, repo_type="dataset", revision=REVISION)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, TARGET)
    print(f"saved {TARGET} (mirror {REPO} @ {REVISION})")
    print("next: uv run python scripts/musique_check.py")


if __name__ == "__main__":
    main()
