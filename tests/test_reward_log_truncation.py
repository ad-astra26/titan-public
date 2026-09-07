"""The reward-log audit trail must not rewrite itself on every single event."""
import json
import os
import threading

import pytest

from titan_hcl.logic.neural_nervous_system import NeuralNervousSystem


def _nns(tmp_path, max_lines=10):
    nns = NeuralNervousSystem(config={}, data_dir=str(tmp_path))
    nns._reward_log_max_lines = max_lines
    return nns


def _append(nns, n):
    for i in range(n):
        nns._log_reward_event("prog", 0.5 + i * 0.001, 0.1, "test", k_applied=1, fired=True)


def test_the_log_is_not_rewritten_on_every_event_once_it_is_full(tmp_path, monkeypatch):
    """THE CLAIM. Past the cap, appends must stay cheap."""
    nns = _nns(tmp_path, max_lines=100)
    _append(nns, 250)         # drive it well past the cap

    calls = {"n": 0}
    real_replace = os.replace

    def counting_replace(src, dst, *a, **k):
        calls["n"] += 1
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", counting_replace)
    _append(nns, 10)          # ten more events

    assert calls["n"] <= 1, (
        f"the whole audit log was rewritten {calls['n']}x for 10 events — the truncation "
        f"counter never resets below the cap, so every append re-reads and rewrites the file"
    )


def test_the_line_counter_tracks_reality_after_truncation(tmp_path):
    """The drifting counter IS the hot loop's cause; pin it directly."""
    nns = _nns(tmp_path, max_lines=10)
    _append(nns, 30)
    with open(nns._reward_log_path) as f:
        actual = sum(1 for _ in f)
    assert nns._reward_log_lines == actual, (
        f"counter={nns._reward_log_lines} but the file holds {actual} lines — a counter that "
        f"drifts above the cap re-triggers truncation forever"
    )


def test_concurrent_truncation_does_not_lose_the_temp_file(tmp_path, caplog):
    """The FileNotFoundError's shape: a FIXED tmp name shared by racing writers."""
    nns = _nns(tmp_path, max_lines=10)
    _append(nns, 50)

    errors = []

    def hammer():
        try:
            for _ in range(20):
                nns._truncate_reward_log()
        except Exception as e:            # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=hammer) for _ in range(4)]
    with caplog.at_level("WARNING"):
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

    assert not errors, f"concurrent truncation raised: {errors}"
    assert not any("truncate failed" in r.getMessage() for r in caplog.records), (
        "concurrent truncation hit the swallowed-error path — this is the live "
        "`reward_log.jsonl.tmp -> reward_log.jsonl` FileNotFoundError, count=1300"
    )


def test_the_log_stays_valid_jsonl_and_bounded(tmp_path):
    """Truncation must not corrupt the audit trail it is trimming."""
    nns = _nns(tmp_path, max_lines=10)
    _append(nns, 40)
    if nns._reward_log_fh is not None:
        nns._reward_log_fh.flush()
    with open(nns._reward_log_path) as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    assert lines, "the audit log was emptied"
    assert len(lines) <= 10 + 2, f"cap not enforced: {len(lines)} lines"
    for l in lines:
        json.loads(l)


def test_no_stray_tmp_files_are_left_behind(tmp_path):
    """An atomic write that leaks its temp file is a slow disk leak."""
    nns = _nns(tmp_path, max_lines=10)
    _append(nns, 40)
    strays = [p for p in os.listdir(tmp_path) if ".tmp" in p or p.endswith("~")]
    assert not strays, f"temp files left behind: {strays}"


def test_a_fixed_temp_name_collides_under_forced_interleaving(tmp_path):
    """Demonstrate the HAZARD the unique temp name removes."""
    import time as _time

    path = tmp_path / "log.jsonl"
    path.write_text("".join(f'{{"i":{i}}}\n' for i in range(50)))
    fixed_tmp = str(path) + ".tmp"
    errors = []

    def old_shape_truncate():
        try:
            lines = path.read_text().splitlines(keepends=True)
            with open(fixed_tmp, "w") as f:
                f.writelines(lines[-10:])
            _time.sleep(0.05)          # the window that exists in any read-modify-replace
            os.replace(fixed_tmp, str(path))
        except Exception as e:         # noqa: BLE001
            errors.append(type(e).__name__)

    ts = [threading.Thread(target=old_shape_truncate) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10)

    assert "FileNotFoundError" in errors, (
        "the shared-temp shape did not collide even with a forced window — if this ever "
        "stops holding, re-examine whether the unique temp name is still load-bearing"
    )


def test_the_counter_re_anchors_when_the_file_shrank_underneath_it(tmp_path):
    """Pins the counter re-anchor specifically — hysteresis alone does NOT cover this."""
    nns = _nns(tmp_path, max_lines=100)
    _append(nns, 5)
    if nns._reward_log_fh is not None:
        nns._reward_log_fh.flush()

    nns._reward_log_lines = 9999            # drifted far above reality
    nns._truncate_reward_log()

    with open(nns._reward_log_path) as f:
        actual = sum(1 for _ in f)
    assert nns._reward_log_lines == actual, (
        f"counter stayed at {nns._reward_log_lines} while the file holds {actual} — every "
        f"future append will re-enter truncation and re-read the whole log"
    )


def test_two_instances_sharing_a_data_dir_do_not_collide(tmp_path, monkeypatch, caplog):
    """The product-level falsifier for the UNIQUE temp name."""
    import time as _time

    a = _nns(tmp_path, max_lines=10)
    b = _nns(tmp_path, max_lines=10)        # same data_dir, independent lock — i.e. a peer process

    with open(a._reward_log_path, "w") as f:
        f.writelines(f'{{"i":{i}}}\n' for i in range(60))
    a._reward_log_lines = b._reward_log_lines = 60

    real_replace = os.replace

    def slow_replace(src, dst, *ar, **kw):
        _time.sleep(0.05)
        return real_replace(src, dst, *ar, **kw)

    monkeypatch.setattr(os, "replace", slow_replace)

    errors = []

    def run(inst):
        try:
            inst._truncate_reward_log()
        except Exception as e:              # noqa: BLE001
            errors.append(type(e).__name__)

    with caplog.at_level("WARNING"):
        ts = [threading.Thread(target=run, args=(i,)) for i in (a, b)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=15)

    assert not errors, f"two peers collided on the temp file: {errors}"
    assert not any("truncate failed" in r.getMessage() for r in caplog.records), (
        "a shared temp filename let one peer's os.replace consume the other's temp — "
        "this is the live `reward_log.jsonl.tmp -> reward_log.jsonl` FileNotFoundError"
    )
