"""scripts/gpu/run.sh against stand-ins for rclone, runpodctl and the Linux tools: no pod, no network.

What matters is what happens to the pod, because a mistake either loses results or keeps costing money.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]

# "fake:<path>" is a remote whose files are in <path>. UPLOAD_BROKEN exists = every upload and check fails.
RCLONE = r"""#!/usr/bin/env bash
cmd=$1; shift
args=(); ignore_existing=""
while [ $# -gt 0 ]; do
  case "$1" in
    --exclude) shift ;;
    --ignore-existing) ignore_existing=1 ;;
    --*) ;;
    *) args+=("${1#fake:}") ;;
  esac
  shift
done
from=${args[0]}; to=${args[1]:-}
if [ -e "$FAKE/UPLOAD_BROKEN" ] && [ "$cmd" != mkdir ] && [ "$from" = results ]; then exit 1; fi
case "$cmd" in
  mkdir) mkdir -p "$from" ;;
  copyto) cp "$from" "$to" ;;
  copy | check)
    (cd "$from" && find . -type f ! -path ./box.log) | while read -r f; do
      if [ "$cmd" = check ]; then cmp -s "$from/$f" "$to/$f" || exit 1; continue; fi
      [ -n "$ignore_existing" ] && [ -e "$to/$f" ] && continue
      mkdir -p "$(dirname "$to/$f")" && cp "$from/$f" "$to/$f"
    done ;;
esac
"""
STAND_INS = {
    "rclone": RCLONE,
    "runpodctl": '#!/usr/bin/env bash\necho "$2" >>"$FAKE/pod_calls"\n[ ! -e "$FAKE/$2_FAILS" ]\n',
    "setsid": '#!/usr/bin/env bash\nexec "$@"\n',
    "flock": "#!/usr/bin/env bash\nexit 0\n",
    "mountpoint": "#!/usr/bin/env bash\nexit 0\n",
    # The safety timer is the only `sleep <hours> 30m`; here it takes a second when SHORT_TIMER exists.
    "sleep": '#!/usr/bin/env bash\n[ "${2:-}" = 30m ] && [ -e "$FAKE/SHORT_TIMER" ] && exec /bin/sleep 1\n'
    'exec /bin/sleep "$@"\n',
}


class Box:
    def __init__(self, tmp: Path) -> None:
        self.tmp, self.work, self.remote = tmp, tmp / "workspace", tmp / "remote"
        self.repo = self.work / "repo"
        shutil.copytree(REPO / "scripts/gpu", self.repo / "scripts/gpu")
        subprocess.run(["git", "init", "-q", self.repo], check=True)
        (self.work / "bin").mkdir()
        for name, text in STAND_INS.items():
            path = self.work / "bin" / name
            path.write_text(text)
            path.chmod(0o755)

    def run(self, *command: str, **settings: str) -> subprocess.CompletedProcess:
        env = os.environ | {
            "FV_WORK": str(self.work),
            "FAKE": str(self.tmp),
            "TMPDIR": str(self.tmp),
            "FV_REMOTE": f"fake:{self.remote}",
            "FV_RETRY_SECONDS": "0",
            "RUNPOD_POD_ID": "pod1",
        }
        script = ["bash", str(self.repo / "scripts/gpu/run.sh"), *command]
        return subprocess.run(script, env=env | settings, capture_output=True, text=True, timeout=60)

    def pod_calls(self) -> list[str]:
        path = self.tmp / "pod_calls"
        return [c for c in path.read_text().split() if c != "get"] if path.exists() else []

    def wait_for(self, condition) -> None:
        deadline = time.time() + 20
        while not condition():
            assert time.time() < deadline, (self.repo / "results/box.log").read_text()
            time.sleep(0.05)

    def log(self) -> str:
        return (self.remote / "box.log").read_text()


@pytest.fixture
def box(tmp_path):
    box = Box(tmp_path)
    yield box
    # The safety timer outlives run.sh here (on a real pod it ends with the pod).
    subprocess.run(["pkill", "-f", str(tmp_path)], check=False)


WRITE = ("bash", "-c", "mkdir -p results/pilot && echo new >results/pilot/a.jsonl")


def test_uploads_then_stops(box):
    assert box.run(*WRITE).returncode == 0
    box.wait_for(box.pod_calls)
    assert box.pod_calls() == ["stop"]
    assert (box.remote / "pilot/a.jsonl").read_text() == "new\n"
    assert "upload confirmed" in box.log()


def test_failed_command_is_uploaded_and_the_pod_still_stops(box):
    box.run("bash", "-c", "echo partial >results/a.jsonl; exit 3")
    box.wait_for(box.pod_calls)
    assert (box.remote / "a.jsonl").read_text() == "partial\n"
    assert "exit status 3" in box.log()


def test_delete_happens_only_after_a_confirmed_upload(box):
    box.run(*WRITE, FV_AFTER="delete")
    box.wait_for(box.pod_calls)
    assert box.pod_calls() == ["delete"]


def test_unconfirmed_upload_stops_instead_of_deleting(box):
    box.run("bash", "-c", 'echo x >results/a.jsonl; touch "$FAKE/UPLOAD_BROKEN"', FV_AFTER="delete")
    box.wait_for(box.pod_calls)
    assert box.pod_calls() == ["stop"]
    assert "UPLOAD NOT CONFIRMED" in box.log()


def test_failed_delete_falls_back_to_stop(box):
    (box.tmp / "delete_FAILS").touch()
    box.run(*WRITE, FV_AFTER="delete", RUNPOD_API_KEY="", https_proxy="http://127.0.0.1:1")
    box.wait_for(lambda: "stop" in box.pod_calls())
    assert box.pod_calls() == ["delete", "stop"]


def test_time_limit_ends_the_command(box):
    box.run("sleep", "60", FV_MAX_HOURS="0.0003")
    box.wait_for(box.pod_calls)
    assert "reached FV_MAX_HOURS" in box.log()


def test_safety_timer_stops_the_pod_when_the_script_dies(box):
    (box.tmp / "SHORT_TIMER").touch()
    box.run("bash", "-c", "kill -9 $(ps -o ppid= -p $PPID)")  # the command's grandparent: run.sh itself
    box.wait_for(box.pod_calls)
    assert box.pod_calls() == ["stop"]
    assert "finished with" not in (box.repo / "results/box.log").read_text()


def test_uploads_while_the_command_runs(box):
    box.run("bash", "-c", "echo early >results/a.jsonl; sleep 60", FV_SYNC_MINUTES="0.003")
    box.wait_for((box.remote / "a.jsonl").exists)
    assert box.pod_calls() == []


def test_new_pod_gets_earlier_results_but_keeps_its_own_newer_files(box):
    box.remote.mkdir()
    (box.remote / "old.jsonl").write_text("from the last pod\n")
    (box.remote / "both.jsonl").write_text("older\n")
    (box.repo / "results").mkdir()
    (box.repo / "results/both.jsonl").write_text("older\nnewer\n")
    box.run("cp", "results/old.jsonl", "results/seen.jsonl")
    box.wait_for(box.pod_calls)
    assert (box.remote / "seen.jsonl").read_text() == "from the last pod\n"
    assert (box.remote / "both.jsonl").read_text() == "older\nnewer\n"


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"FV_REMOTE": ""}, "set FV_REMOTE"),
        ({"FV_AFTER": "destroy"}, "FV_AFTER must be"),
        ({"RUNPOD_POD_ID": ""}, "RUNPOD_POD_ID is not set"),
    ],
)
def test_refuses_to_start_when_it_could_not_finish(box, settings, message):
    result = box.run(*WRITE, **settings)
    assert result.returncode != 0 and message in result.stderr
    assert box.pod_calls() == []


def test_refuses_to_start_when_the_upload_fails(box):
    (box.tmp / "UPLOAD_BROKEN").touch()
    result = box.run(*WRITE)
    assert result.returncode != 0 and "cannot upload" in result.stderr
    assert not (box.repo / "results/pilot").exists()
