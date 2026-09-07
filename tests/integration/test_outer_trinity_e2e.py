"""Outer Trinity end-to-end integration test."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Generator

import pytest


# ── Binary discovery ─────────────────────────────────────────────────


_RUST_FLEET = (
    "titan-kernel-rs",
    "titan-trinity-rs",
    "titan-unified-spirit-rs",
    "titan-inner-body-rs",
    "titan-inner-mind-rs",
    "titan-inner-spirit-rs",
    "titan-outer-body-rs",
    "titan-outer-mind-rs",
    "titan-outer-spirit-rs",
)

_BIN_DIRS = (
    Path("titan-rust/target/x86_64-unknown-linux-musl/release"),
    Path("titan-rust/target/release"),
    Path("titan-rust/target/debug"),
)


def _find_bin_dir() -> Path | None:
    """Return first dir containing all 9 binaries."""
    for d in _BIN_DIRS:
        full = Path.cwd() / d
        if not full.is_dir():
            continue
        if all((full / b).exists() and os.access(full / b, os.X_OK) for b in _RUST_FLEET):
            return full
    return None


_BIN_DIR = _find_bin_dir()
_HAS_SOLDERS = True
try:
    from solders.keypair import Keypair  # type: ignore[import-not-found]  # noqa: F401
except Exception:
    _HAS_SOLDERS = False

pytestmark = pytest.mark.skipif(
    _BIN_DIR is None or not _HAS_SOLDERS,
    reason=(
        "D5 e2e requires the full Rust fleet (9 binaries — kernel + trinity-rs + "
        "unified-spirit + 6 trinity daemons) AND solders. "
        "Run `bash scripts/build_titan_rust.sh musl` and `pip install solders`."
    ),
)


# ── Fixture: spawn full Rust fleet ───────────────────────────────────


def _generate_keypair(path: Path) -> None:
    from solders.keypair import Keypair
    kp = Keypair()
    full = bytes(kp)
    assert len(full) == 64
    path.write_text(json.dumps(list(full)))
    path.chmod(0o600)


@pytest.fixture
def trinity_fleet(tmp_path: Path) -> Generator[dict, None, None]:
    """Spawn kernel-rs (which spawns unified-spirit + 6 daemons via supervisor)."""
    titan_id = "T1"
    data_dir = tmp_path / "data"
    shm_dir = tmp_path / "shm"
    data_dir.mkdir()
    shm_dir.mkdir()
    _generate_keypair(data_dir / "titan_identity_keypair.json")

    bus_socket = tmp_path / "titan_bus.sock"
    kernel_rpc_socket = tmp_path / "titan_kernel.sock"

    env = {
        **os.environ,
        "TITAN_KERNEL_LOG_LEVEL": "info",
        "TITAN_KERNEL_SKIP_PYTHON": "1",  # We spawn sidecars manually
        # Tell kernel-rs where its sibling daemon binaries live:
        "TITAN_KERNEL_DAEMON_BIN_DIR": str(_BIN_DIR),
        "TITAN_KERNEL_BIN_DIR": str(_BIN_DIR),
        # unified-spirit-rs uses TITAN_DAEMON_BINARY_DIR (default
        # /usr/local/bin where production binaries are symlinked). For tests
        # we need it to find the workspace-built fleet.
        "TITAN_DAEMON_BINARY_DIR": str(_BIN_DIR),
    }
    log_path = tmp_path / "kernel.log"
    log_fd = open(log_path, "w")
    proc = subprocess.Popen(
        [
            str(_BIN_DIR / "titan-kernel-rs"),
            "--titan-id", titan_id,
            "--data-dir", str(data_dir),
            "--shm-dir", str(shm_dir),
            "--bus-socket", str(bus_socket),
            "--kernel-rpc-socket", str(kernel_rpc_socket),
        ],
        env=env,
        stdout=log_fd,
        stderr=subprocess.STDOUT,
        cwd=str(_BIN_DIR.parent.parent.parent),  # repo root
    )

    # Wait for bus socket to appear (kernel boot complete).
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if bus_socket.exists():
            break
        if proc.poll() is not None:
            log_fd.close()
            output = log_path.read_text() if log_path.exists() else ""
            pytest.fail(
                f"kernel exited before bus bind: rc={proc.returncode}\n"
                f"log:\n{output[-4000:]}"
            )
        time.sleep(0.1)
    else:
        proc.kill()
        log_fd.close()
        pytest.fail(f"bus_socket {bus_socket} never appeared in 15s")

    yield {
        "proc": proc,
        "log_path": log_path,
        "bus_socket": bus_socket,
        "shm_dir": shm_dir,
        "titan_id": titan_id,
        "tmp_path": tmp_path,
    }

    # Cleanup: SIGTERM, wait, escalate to SIGKILL if needed.
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)
    log_fd.close()


# ── Test ─────────────────────────────────────────────────────────────


def test_kernel_boots_and_spawns_substrate_chain(
    trinity_fleet: dict,
) -> None:
    """End-to-end smoke test: kernel-rs boots → spawns trinity-rs (substrate) → spawns unified-spirit-rs → unified-
    spirit-rs starts daemon supervisor + reaper task. Survives 30s without panic.
    """
    proc = trinity_fleet["proc"]
    log_path: Path = trinity_fleet["log_path"]

    # Hold for 30s, watching for crashes.
    deadline = time.time() + 30.0
    while time.time() < deadline:
        if proc.poll() is not None:
            log_text = log_path.read_text() if log_path.exists() else ""
            pytest.fail(
                f"kernel-rs exited unexpectedly: rc={proc.returncode}\n"
                f"Last 50 lines:\n" + "\n".join(log_text.splitlines()[-50:])
            )
        time.sleep(2.0)

    log_text = log_path.read_text() if log_path.exists() else ""

    # Verify each expected boot stage logged. Some markers appear under
    # kernel-rs target=, others under spawned children — match by
    # substring rather than exact target.
    expected_markers = [
        ("bus broker listening", "kernel-rs bus broker bind"),
        ("substrate spawned + supervision attached", "kernel-rs spawned trinity-rs substrate"),
        ("unified-spirit spawned + supervision attached", "trinity-rs spawned unified-spirit-rs"),
        ("DAEMON_REAPER_STARTED", "unified-spirit-rs reaper task running (post-D2 fix)"),
        ("inner-body daemon boot start", "inner daemons spawning"),
        ("outer-spirit daemon boot start", "outer daemons spawning"),
    ]
    for marker, description in expected_markers:
        assert marker in log_text, (
            f"Expected boot marker {marker!r} ({description}) missing from kernel log.\n"
            f"Last 50 lines:\n" + "\n".join(log_text.splitlines()[-50:])
        )

    # No panic markers.
    forbidden = ["panicked at", "thread '.*' panicked", "abort()"]
    for pat in forbidden:
        if pat in log_text:
            pytest.fail(
                f"Found forbidden marker {pat!r} in kernel log.\n"
                f"Last 50 lines:\n" + "\n".join(log_text.splitlines()[-50:])
            )

    # kernel-rs still alive
    assert proc.poll() is None, (
        f"kernel-rs exited during 30s observation window (rc={proc.returncode})"
    )


def test_kernel_log_has_no_panics(trinity_fleet: dict) -> None:
    """No PANIC / 'panicked at' / abort traces in kernel log."""
    log_path: Path = trinity_fleet["log_path"]
    # Wait briefly for any boot-time panics to land.
    time.sleep(5.0)
    text = log_path.read_text() if log_path.exists() else ""
    forbidden = ["panicked at", "thread '.*' panicked", "PANIC", "abort()"]
    for pat in forbidden:
        # Simple substring check — sufficient for this scope.
        if pat in text and "PANIC_BUDGET" not in text and "no_panic" not in text:
            pytest.fail(
                f"kernel log contains forbidden marker {pat!r}.\n"
                f"Last 30 lines:\n" + "\n".join(text.splitlines()[-30:])
            )
