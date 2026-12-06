"""The LOG lock (M9-1): parallel runs never lose a LOG row.

`append_log_row` reads and rewrites `experiments/LOG.md`; a lock file next to it, created with
O_CREAT | O_EXCL, serialises the appends. Hand-built LOG files in tmp_path only.
"""

import threading
import time
from pathlib import Path

import pytest

from sepsis.eval.run_experiment import append_log_row, log_lock_path, logged_ids

HEADER = "| id | x |\n|---|---|\n"


def _slow_writes(monkeypatch) -> None:
    """Widen the read-to-write gap so two unlocked appends would overwrite each other."""
    real = Path.write_text

    def slow(self, *args, **kwargs):
        time.sleep(0.2)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", slow)


def test_two_concurrent_appends_both_land(tmp_path, monkeypatch) -> None:
    log = tmp_path / "LOG.md"
    log.write_text(HEADER, encoding="utf-8")
    _slow_writes(monkeypatch)
    threads = [
        threading.Thread(target=append_log_row, args=(log, f"| r-{i} | x |")) for i in (1, 2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert {"r-1", "r-2"} <= logged_ids(log)
    assert log.read_text(encoding="utf-8").startswith(HEADER)
    assert not log_lock_path(log).exists()


def test_the_lock_is_removed_when_the_append_fails(tmp_path, monkeypatch) -> None:
    log = tmp_path / "LOG.md"
    log.write_text(HEADER, encoding="utf-8")

    def fail(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", fail)
    with pytest.raises(OSError, match="disk full"):
        append_log_row(log, "| r-1 | x |")
    assert not log_lock_path(log).exists()


def test_a_held_lock_times_out_and_is_left_to_its_owner(tmp_path) -> None:
    log = tmp_path / "LOG.md"
    log.write_text(HEADER, encoding="utf-8")
    log_lock_path(log).write_text("other run", encoding="utf-8")
    with pytest.raises(TimeoutError, match="lock"):
        append_log_row(log, "| r-1 | x |", timeout_s=0.3, poll_s=0.05)
    assert log_lock_path(log).read_text(encoding="utf-8") == "other run"
    assert "r-1" not in logged_ids(log)


def test_the_lock_waits_for_a_release(tmp_path) -> None:
    log = tmp_path / "LOG.md"
    log.write_text(HEADER, encoding="utf-8")
    lock = log_lock_path(log)
    lock.write_text("other run", encoding="utf-8")
    threading.Timer(0.3, lock.unlink).start()
    append_log_row(log, "| r-1 | x |", timeout_s=5.0, poll_s=0.05)
    assert "r-1" in logged_ids(log) and not lock.exists()


def test_a_lock_replaced_by_another_holder_is_not_removed(tmp_path, monkeypatch) -> None:
    # someone removes our lock by hand and another run takes it while we write: we must not
    # delete their lock when we finish
    log = tmp_path / "LOG.md"
    log.write_text(HEADER, encoding="utf-8")
    lock = log_lock_path(log)
    real_write = Path.write_text

    def write_and_lose_the_lock(self, text, *args, **kwargs):
        if self == log:
            lock.unlink()
            lock.write_text("pid other\n", encoding="utf-8")
        return real_write(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_and_lose_the_lock)
    append_log_row(log, "| r-x |")
    assert lock.read_text(encoding="utf-8") == "pid other\n"
