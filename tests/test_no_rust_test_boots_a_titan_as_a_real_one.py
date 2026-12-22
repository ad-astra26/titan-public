"""A Rust test that starts a real Titan binary uses an id of its own, and its kernel starts no Python and opens
no API port.
"""
from __future__ import annotations

import pathlib
import re

CRATES = pathlib.Path(__file__).resolve().parents[1] / "titan-rust" / "crates"
LIVE_ID = re.compile(r'"--titan-id"\s*,\s*"T[123]"|"TITAN_KERNEL_TITAN_ID"\s*,\s*"T[123]"')
NO_PYTHON = ('.env("TITAN_KERNEL_SKIP_PYTHON", "1")',)
STAND_INS = ('.env("PYTHON", "/bin/sh")', ".current_dir(dir.path())",
             '.env("TITAN_API_HOST", "127.0.0.1")', '.env("TITAN_API_PORT", "0")')
BOOTS_KERNEL = "CARGO_BIN_EXE_titan-kernel-rs"


def _sources():
    files = sorted(CRATES.glob("*/tests/*.rs"))
    assert len(files) >= 5, f"the Rust tests are not where this check looks: {CRATES}"
    return {f.relative_to(CRATES).as_posix(): f.read_text() for f in files}


def test_no_rust_test_starts_a_binary_under_a_live_titans_id():
    assert [n for n, s in _sources().items() if LIVE_ID.search(s)] == []


def test_every_rust_test_that_boots_the_kernel_keeps_it_off_a_live_titans_port_and_python():
    kernels = {n: s for n, s in _sources().items() if BOOTS_KERNEL in s}
    assert kernels, "no test boots the kernel: this check looks at nothing"
    for name, src in kernels.items():
        assert any(all(part in src for part in way) for way in (NO_PYTHON, STAND_INS)), name
