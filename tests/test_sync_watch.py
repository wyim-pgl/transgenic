"""Exercise the sync watcher's exit status with local rsync and sleep stubs."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "deltaai" / "sync_watch.sh"


def _watch(tmp_path, *, oneshot=False, training_done=False, fail_on=()):
    run = tmp_path / "run"
    (run / "epoch_01").mkdir(parents=True)
    if training_done:
        (run / "TRAINING_DONE").touch()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    calls.touch()
    rsync = bin_dir / "rsync"
    rsync.write_text(
        '#!/bin/bash\n'
        'case "${@: -1}" in\n'
        '  */epoch_01/) echo epoch_01 ;;\n'
        '  *) echo logs ;;\n'
        'esac >> "$CALLS"\n'
        'case " $FAIL_ON " in\n'
        '  *" $(wc -l < "$CALLS") "*) exit 23 ;;\n'
        'esac\n'
    )
    rsync.chmod(0o755)
    sleep = bin_dir / "sleep"
    sleep.write_text('#!/bin/bash\necho sleep >> "$CALLS"\ntouch "$DONE_MARKER"\n')
    sleep.chmod(0o755)

    result = subprocess.run(
        ["bash", str(SCRIPT), str(run), str(tmp_path / "dest")],
        env={
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "ONESHOT": str(int(oneshot)),
            "CALLS": str(calls),
            "FAIL_ON": " ".join(map(str, fail_on)),
            "DONE_MARKER": str(run / "TRAINING_DONE"),
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result, calls.read_text().splitlines(), (run / ".synced" / "epoch_01").exists()


@pytest.mark.parametrize(
    ("failing_call", "message", "marked"),
    [(1, "FAILED epoch_01", False), (2, "log sync failed", True)],
)
def test_oneshot_fails_when_a_transfer_fails(tmp_path, failing_call, message, marked):
    result, calls, was_marked = _watch(tmp_path, oneshot=True, fail_on=(failing_call,))

    assert calls == ["epoch_01", "logs"]
    assert message in result.stdout
    assert was_marked == marked
    assert result.returncode != 0


def test_successful_oneshot_exits_zero_after_copying_an_epoch(tmp_path):
    result, calls, was_marked = _watch(tmp_path, oneshot=True)

    assert calls == ["epoch_01", "logs"]
    assert was_marked
    assert result.returncode == 0


@pytest.mark.parametrize(
    ("fail_on", "calls_expected"),
    [((1, 3), ["epoch_01", "logs", "epoch_01", "logs"]), ((3,), ["epoch_01", "logs", "logs"])],
)
def test_final_sync_fails_when_a_transfer_fails(tmp_path, fail_on, calls_expected):
    result, calls, _ = _watch(tmp_path, training_done=True, fail_on=fail_on)

    assert calls == calls_expected
    assert result.returncode != 0
    assert "final sync failed" in result.stdout
    assert "final sync done" not in result.stdout


def test_periodic_sync_retries_a_failed_epoch(tmp_path):
    result, calls, was_marked = _watch(tmp_path, fail_on=(1,))

    assert calls == ["epoch_01", "logs", "sleep", "epoch_01", "logs", "logs"]
    assert "FAILED epoch_01" in result.stdout
    assert "final sync done" in result.stdout
    assert was_marked
    assert result.returncode == 0


@pytest.mark.parametrize("ssh_status", [0, 255])
def test_pull_distinguishes_empty_epoch_list_from_failed_listing(tmp_path, ssh_status):
    ssh = tmp_path / "ssh"
    ssh.write_text(f"#!/bin/bash\nexit {ssh_status}\n")
    ssh.chmod(0o755)
    rsync = tmp_path / "rsync"
    rsync.write_text("#!/bin/bash\nexit 0\n")
    rsync.chmod(0o755)

    result = subprocess.run(
        ["bash", str(SCRIPT), "pull", str(tmp_path / "destination")],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin", "ONESHOT": "1", "SRC": "host:/source"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    if ssh_status:
        assert result.returncode != 0 and "epoch listing failed" in result.stdout
    else:
        assert result.returncode == 0
