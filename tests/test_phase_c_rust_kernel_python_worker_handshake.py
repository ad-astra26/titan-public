"""Cross-language regression test — Rust kernel ↔ Python worker handshake."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Generator

import pytest

# Skip the entire module if the Rust kernel binary isn't available
# (e.g. local dev without `cargo build` run yet, or wrong working dir).
KERNEL_BIN_CANDIDATES = [
    Path("titan-rust/target/debug/titan-kernel-rs"),
    Path("titan-rust/target/release/titan-kernel-rs"),
    Path("bin/titan-kernel-rs"),
]


def _find_kernel_bin() -> Path | None:
    """Locate kernel binary. Test also requires `titan-trinity-rs` to be in the SAME directory (kernel boots and
    spawns substrate from sibling binary). Returns the kernel path only if its sibling substrate exists. Test
    skips otherwise (run `cargo build` to populate).
    """
    for cand in KERNEL_BIN_CANDIDATES:
        full = Path.cwd() / cand
        substrate = full.parent / "titan-trinity-rs"
        if (full.exists() and os.access(full, os.X_OK)
                and substrate.exists() and os.access(substrate, os.X_OK)):
            return full
    return None


KERNEL_BIN = _find_kernel_bin()
pytestmark = pytest.mark.skipif(
    KERNEL_BIN is None,
    reason="titan-kernel-rs binary not found (run `cargo build` in titan-rust/)",
)


def _generate_solana_byte_array_identity(path: Path, titan_id: str) -> bytes:
    """Generate a real Solana CLI byte-array-format identity keypair."""
    from solders.keypair import Keypair
    kp = Keypair()
    full = bytes(kp)  # 64 bytes: [seed:32] + [pub:32]
    assert len(full) == 64
    secret_seed = full[:32]
    path.write_text(json.dumps(list(full)))
    path.chmod(0o600)
    return secret_seed


@pytest.fixture
def kernel_subprocess(tmp_path: Path) -> Generator[dict, None, None]:
    """Boot a real titan-kernel-rs subprocess in an isolated tmp directory."""
    titan_id = "kernelprobe"
    data_dir = tmp_path / "data"
    shm_dir = tmp_path / "shm"
    data_dir.mkdir()
    shm_dir.mkdir()

    keypair_path = data_dir / "titan_identity_keypair.json"
    secret_seed = _generate_solana_byte_array_identity(keypair_path, titan_id)

    bus_socket = tmp_path / "titan_bus.sock"
    kernel_rpc_socket = tmp_path / "titan_kernel.sock"

    env = {
        **os.environ,
        "TITAN_KERNEL_LOG_LEVEL": "warn",
        "TITAN_KERNEL_SKIP_PYTHON": "1",
    }
    log_path = tmp_path / "kernel.log"
    log_fd = open(log_path, "w")
    proc = subprocess.Popen(
        [
            str(KERNEL_BIN),
            "--titan-id", titan_id,
            "--data-dir", str(data_dir),
            "--shm-dir", str(shm_dir),
            "--bus-socket", str(bus_socket),
            "--kernel-rpc-socket", str(kernel_rpc_socket),
        ],
        env=env,
        stdout=log_fd,
        stderr=subprocess.STDOUT,
    )

    # Wait for bus socket to bind (kernel B4 step)
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if bus_socket.exists():
            break
        if proc.poll() is not None:
            log_fd.close()
            output = log_path.read_text() if log_path.exists() else ""
            pytest.fail(
                f"kernel exited before bus bind: rc={proc.returncode}\nlog:\n{output}"
            )
        time.sleep(0.1)
    else:
        proc.kill()
        log_fd.close()
        pytest.fail(f"bus_socket {bus_socket} never appeared in 10s")

    yield {
        "bus_socket": bus_socket,
        "keypair_path": keypair_path,
        "titan_id": titan_id,
        "secret_seed": secret_seed,
        "proc": proc,
        "log_path": log_path,
    }

    # Teardown
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)
    log_fd.close()


def test_python_worker_handshake_with_rust_kernel(kernel_subprocess: dict) -> None:
    """"""
    from queue import Queue

    from titan_hcl.core.worker_bus_bootstrap import (
        ENV_BUS_KEYPAIR_PATH,
        ENV_BUS_SOCKET_PATH,
        ENV_BUS_TITAN_ID,
        setup_worker_bus,
    )

    # Mimic the env vars Rust kernel sets when spawning Python children
    # (titan-rust/crates/titan-kernel-rs/src/spawn.rs:build_child_env).
    env = {
        ENV_BUS_SOCKET_PATH: str(kernel_subprocess["bus_socket"]),
        ENV_BUS_TITAN_ID: kernel_subprocess["titan_id"],  # the bare id — no prefix
        ENV_BUS_KEYPAIR_PATH: str(kernel_subprocess["keypair_path"]),
    }

    recv_q: Queue = Queue()
    send_q: Queue = Queue()
    sq_recv, sq_send, client = setup_worker_bus(
        "test-worker", recv_q, send_q, env=env,
    )

    assert client is not None, (
        "setup_worker_bus returned None client → fell back to mp.Queue "
        "legacy mode. Env vars set, keypair readable — should be socket mode. "
        "If pre-fix, the BusSocketClient would have been constructed but "
        "the handshake would fail. Check setup_worker_bus implementation."
    )

    try:

        connected = client.wait_until_connected(timeout=5.0)
        assert connected, (
            "Python BusSocketClient never reached _connected_event in 5s. This means it couldn't even complete the "
            "optimistic handshake (could be a socket bind issue, not the authkey drift bug).."
        )

        time.sleep(4.0)

        # Post-fix: connection still alive, no reconnects.
        # Pre-fix: broker would have closed → reconnect happened → counter > 0.
        assert client.reconnect_count == 0, (
            f"Client reconnected {client.reconnect_count} times in 4s — broker is closing the connection post-handshake. This is the exact "
            f"symptom of: Rust kernel and Python worker derive different HKDF authkeys, broker emits HandshakeMismatch and "
            f"drops the connection, worker retries forever. Verify both sides use info=b'titan-bus' as HKDF info constant.."
        )

        assert client.is_connected, (
            "is_connected=False after 4s wait — connection dropped. "
            "Broker is rejecting the worker (likely HandshakeMismatch)."
        )

        # Sanity: verify broker subprocess still running (didn't crash mid-test)
        assert kernel_subprocess["proc"].poll() is None, (
            "Rust kernel subprocess exited during the test."
        )
    finally:
        client.stop(timeout=2.0)
