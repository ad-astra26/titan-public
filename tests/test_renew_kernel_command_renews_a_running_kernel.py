"""`renew-kernel` replaces the program of a running kernel and tells how it went."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _kernel_that_can_renew():
    for place in ("titan-rust/target/debug", "titan-rust/target/release", "bin"):
        program = REPO / place / "titan-kernel-rs"
        if program.exists():
            said = subprocess.run([program, "--help"], capture_output=True, text=True, timeout=10)
            if "--check-handover" in said.stdout:
                return program
    return None


KERNEL = _kernel_that_can_renew()
pytestmark = pytest.mark.skipif(KERNEL is None, reason="no built kernel that can renew itself")


def _place(program: Path, content: bytes):
    """A new file, as a deploy leaves it."""
    new = program.with_name("new")
    new.write_bytes(content)
    new.chmod(0o755)
    new.replace(program)


@pytest.fixture
def kernel(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    titan_id = f"renew{os.getpid()}"
    sock = Path(f"/tmp/titan_bus_{titan_id}.sock")
    for d in ("bin", "data", "shm"):
        (tmp_path / d).mkdir()
    public = Ed25519PrivateKey.from_private_bytes(b"\x05" * 32).public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    identity = tmp_path / "data" / "titan_identity_keypair.json"
    identity.write_text(json.dumps(list(b"\x05" * 32 + public)))
    identity.chmod(0o600)
    program = tmp_path / "bin" / "titan-kernel-rs"
    shutil.copy(KERNEL, program)
    _place(tmp_path / "bin" / "titan-trinity-rs", b"#!/bin/sh\nexec sleep 300\n")
    with (tmp_path / "log").open("wb") as log:
        process = subprocess.Popen(
            [program, "--titan-id", titan_id, "--data-dir", "data", "--shm-dir", str(tmp_path / "shm"),
             "--bus-socket", str(sock)],
            cwd=tmp_path, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            env={**os.environ, "TITAN_KERNEL_SKIP_PYTHON": "1"})
    try:
        deadline = time.monotonic() + 20
        while "KERNEL_API_RELOAD_SUBSCRIBER_READY" not in (tmp_path / "log").read_text():
            assert process.poll() is None and time.monotonic() < deadline, (tmp_path / "log").read_text()[-2000:]
            time.sleep(0.05)
        yield titan_id, process, program, tmp_path
    finally:
        process.terminate()
        try:
            process.wait(20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        sock.unlink(missing_ok=True)


def _renew(titan_id, folder):
    return subprocess.run(
        [sys.executable, REPO / "scripts" / "renew_kernel.py", "--titan-id", titan_id,
         "--data-dir", folder / "data", "--timeout", "20"],
        # As in Titan's own service: `scripts/titan_hcl.py` must not hide the package `titan_hcl`.
        env={**os.environ, "PYTHONPATH": f"{REPO}/scripts:{REPO}"},
        cwd=REPO, capture_output=True, text=True, timeout=60)


def _runs(process):
    return os.stat(f"/proc/{process.pid}/exe").st_ino


def test_the_command_renews_the_kernel_and_reports_a_refusal(kernel):
    titan_id, process, program, folder = kernel
    _place(program, KERNEL.read_bytes())
    assert _runs(process) != program.stat().st_ino

    said = _renew(titan_id, folder)
    assert said.returncode == 0, said.stdout + said.stderr
    assert "complete" in said.stdout
    assert process.poll() is None and _runs(process) == program.stat().st_ino, "same process, new program"

    before = _runs(process)
    _place(program, Path("/bin/false").read_bytes())
    said = _renew(titan_id, folder)
    assert said.returncode == 2, said.stdout + said.stderr
    assert "because: the new program refuses" in said.stdout
    assert process.poll() is None and _runs(process) == before


def test_every_titan_has_the_command():
    for box in ("t1", "t2", "t3"):
        said = subprocess.run(["bash", REPO / "scripts" / f"{box}_manage.sh", "help"],
                              capture_output=True, text=True, timeout=20)
        assert "renew-kernel" in said.stdout, box
    source = (REPO / "scripts" / "lib" / "titan_common.sh").read_text()
    assert 'renew-kernel) cmd_renew_kernel "$@"' in source and "scripts/renew_kernel.py" in source
