"""Tests for Microkernel part 2 (S4) — CGN format alignment."""
from __future__ import annotations

import os
import struct
from collections import OrderedDict

import numpy as np
import pytest

from titan_hcl.logic.cgn_shm_protocol import (
    DEFAULT_SHM_PATH,
    HEADER_SIZE,
    ShmWeightReader,
    ShmWeightWriter,
    _resolve_cgn_mode,
)


@pytest.fixture
def shm_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_SHM_ROOT", str(tmp_path))
    return tmp_path


def _torch_state_dict():
    """Build a small torch state_dict for testing."""
    import torch

    return OrderedDict([
        ("w", torch.tensor([[1.0, 2.0], [3.0, 4.0]])),
        ("b", torch.tensor([0.5, 0.5])),
    ])


def _consumer_nets():
    import torch

    return {
        "language": OrderedDict([("w", torch.tensor([1.0, 2.0, 3.0]))]),
        "social": OrderedDict([("w", torch.tensor([4.0, 5.0]))]),
    }


# ── Resolver ───────────────────────────────────────────────────────




def test_resolve_cgn_mode_shipped_default_is_the_per_titan_stateregistry_path(shm_root):
    """What every install runs: the flag is on by default, and the weights live under the Titan's own SHM root."""
    p, sr = _resolve_cgn_mode(None, "TEST", None)
    assert sr is True
    assert p == str(shm_root / "cgn_live_weights.bin")


def test_resolve_cgn_mode_flag_off_is_the_legacy_shared_path(config_served_from_file):
    """The kill-switch: with the flag off, the one machine-wide legacy file."""
    config_served_from_file({"microkernel": {"shm_cgn_format_alignment_enabled": False}})
    p, sr = _resolve_cgn_mode(None, "T1", None)
    assert p == DEFAULT_SHM_PATH
    assert sr is False


def test_resolve_cgn_mode_flag_on(shm_root, config_served_from_file):
    config_served_from_file({"microkernel": {"shm_cgn_format_alignment_enabled": True}})
    p, sr = _resolve_cgn_mode(None, "TEST", None)
    assert sr is True
    assert p == str(shm_root / "cgn_live_weights.bin")


def test_resolve_cgn_mode_explicit_literal_escape_hatch(tmp_path):
    """Non-default explicit shm_path overrides flag (test escape hatch)."""
    custom = str(tmp_path / "custom.bin")
    p, sr = _resolve_cgn_mode(custom, "T1",
                              {"microkernel": {"shm_cgn_format_alignment_enabled": True}})
    assert p == custom
    assert sr is False  # legacy mode at custom path


# ── Legacy mode: byte-identical regression ─────────────────────────


def test_legacy_mode_byte_identical_to_pre_s4(tmp_path):
    """Legacy mode (flag off) MUST produce byte-identical output to pre-S4 ShmWeightWriter behavior. Any divergence
    breaks downstream consumers reading the global file.
    """
    legacy_path = str(tmp_path / "cgn_legacy.bin")

    # Reproduce pre-S4 format manually using same internal helpers
    def _state_dict_to_bytes_old(state_dict):
        parts = []
        params = list(state_dict.items())
        parts.append(struct.pack("<I", len(params)))
        for name, tensor in params:
            name_bytes = name.encode("utf-8")
            shape = list(tensor.shape)
            shape_bytes = struct.pack(f"<{len(shape)}i", *shape)
            flat = tensor.detach().cpu().float().numpy().tobytes()
            parts.append(struct.pack("<I", len(name_bytes)))
            parts.append(name_bytes)
            parts.append(struct.pack("<I", len(shape)))
            parts.append(shape_bytes)
            parts.append(struct.pack("<I", len(flat)))
            parts.append(flat)
        return b"".join(parts)

    vnet = _torch_state_dict()
    consumer_nets = _consumer_nets()
    extra = b"hello"

    v_bytes = _state_dict_to_bytes_old(vnet)
    consumer_entries = []
    for name, sd in sorted(consumer_nets.items()):
        nb = name.encode("utf-8")
        wb = _state_dict_to_bytes_old(sd)
        consumer_entries.append(struct.pack("<I", len(nb)) + nb +
                                struct.pack("<I", len(wb)) + wb)
    consumers_blob = b"".join(consumer_entries)
    total_payload = len(v_bytes) + len(consumers_blob) + len(extra)
    expected_header = struct.pack("<IIII", 1, len(consumer_nets),
                                  len(v_bytes), total_payload)
    expected = expected_header + v_bytes + consumers_blob + extra

    # Run dual-mode writer in legacy mode (explicit literal escape hatch)
    w = ShmWeightWriter(shm_path=legacy_path)
    assert w._use_stateregistry is False
    w.write_full(vnet, consumer_nets, extra=extra)

    with open(legacy_path, "rb") as f:
        actual = f.read()

    assert actual == expected, f"BYTE MISMATCH: {len(actual)}B vs {len(expected)}B"


# ── Legacy mode: roundtrip ─────────────────────────────────────────


def test_legacy_writer_reader_roundtrip(tmp_path):
    legacy_path = str(tmp_path / "cgn.bin")
    w = ShmWeightWriter(shm_path=legacy_path)
    r = ShmWeightReader(shm_path=legacy_path)
    assert w._use_stateregistry is False
    assert r._use_stateregistry is False

    w.write_full(_torch_state_dict(), _consumer_nets(), extra=b"hello")
    out = r.read_numpy(consumer_name="language")
    assert out is not None
    assert out["version"] == 1
    assert "w" in out["value_net"]
    assert "w" in out["consumer_net"]
    assert out["extra"] == b"hello"


def test_legacy_version_increment(tmp_path):
    legacy_path = str(tmp_path / "cgn.bin")
    w = ShmWeightWriter(shm_path=legacy_path)
    r = ShmWeightReader(shm_path=legacy_path)
    w.write_full(_torch_state_dict(), _consumer_nets())
    assert r.read_numpy()["version"] == 1
    w.write_full(_torch_state_dict(), _consumer_nets())
    assert r.read_numpy()["version"] == 2
    w.write_full(_torch_state_dict(), _consumer_nets())
    assert r.read_numpy()["version"] == 3


# ── StateRegistry mode: roundtrip ──────────────────────────────────


def test_stateregistry_writer_reader_roundtrip(shm_root):
    cfg = {"microkernel": {"shm_cgn_format_alignment_enabled": True}}
    w = ShmWeightWriter(titan_id="T1", config=cfg)
    r = ShmWeightReader(titan_id="T1", config=cfg)
    assert w._use_stateregistry is True
    assert r._use_stateregistry is True

    w.write_full(_torch_state_dict(), _consumer_nets(), extra=b"world")
    out = r.read_numpy(consumer_name="social")
    assert out is not None
    assert out["version"] == 1
    assert "w" in out["value_net"]
    assert "w" in out["consumer_net"]
    assert out["extra"] == b"world"


def test_stateregistry_version_increment(shm_root):
    cfg = {"microkernel": {"shm_cgn_format_alignment_enabled": True}}
    w = ShmWeightWriter(titan_id="T1", config=cfg)
    r = ShmWeightReader(titan_id="T1", config=cfg)
    for v in (1, 2, 3):
        w.write_full(_torch_state_dict(), _consumer_nets())
        out = r.read_numpy()
        assert out is not None
        assert out["version"] == v




def test_per_titan_path_isolation(shm_root):
    """No collisions."""
    cfg = {"microkernel": {"shm_cgn_format_alignment_enabled": True}}

    monkeypatch_dir = shm_root  # already set via TITAN_SHM_ROOT env
    for tid in ("T1", "T2", "T3"):
        sub = shm_root / f"titan_{tid}"
        sub.mkdir(parents=True, exist_ok=True)
        os.environ["TITAN_SHM_ROOT"] = str(sub)
        w = ShmWeightWriter(titan_id=tid, config=cfg)
        # Distinguishable extra payload per Titan
        w.write_full(_torch_state_dict(), _consumer_nets(),
                     extra=tid.encode())
        del w  # close mmap

    # Read back each — they must have their own distinct values
    for tid in ("T1", "T2", "T3"):
        sub = shm_root / f"titan_{tid}"
        os.environ["TITAN_SHM_ROOT"] = str(sub)
        r = ShmWeightReader(titan_id=tid, config=cfg)
        out = r.read_numpy()
        assert out is not None, f"Titan {tid}: read returned None"
        assert out["extra"] == tid.encode(), \
            f"Titan {tid}: cross-titan contamination — extra is {out['extra']!r}"


# ── Mode mismatch fallback ─────────────────────────────────────────


def test_stateregistry_reader_on_legacy_file_returns_none(tmp_path, shm_root):
    """If a stateregistry-mode reader is pointed at a legacy 16B-header file that doesn't exist at the per-titan
    path, read returns None (graceful — caller retries on next iteration).
    """
    cfg = {"microkernel": {"shm_cgn_format_alignment_enabled": True}}
    # Set TITAN_SHM_ROOT to an empty dir — no per-titan file exists
    sub = tmp_path / "empty_titan"
    sub.mkdir(parents=True, exist_ok=True)
    os.environ["TITAN_SHM_ROOT"] = str(sub)

    r = ShmWeightReader(titan_id="EMPTY", config=cfg)
    assert r._use_stateregistry is True
    out = r.read_numpy()
    assert out is None  # nothing to read; graceful


# ── check_version under both modes ─────────────────────────────────


def test_check_version_legacy(tmp_path):
    legacy_path = str(tmp_path / "cgn.bin")
    w = ShmWeightWriter(shm_path=legacy_path)
    r = ShmWeightReader(shm_path=legacy_path)
    assert r.check_version() == -1  # nothing written yet
    w.write_full(_torch_state_dict(), _consumer_nets())
    assert r.check_version() == 1
    w.write_full(_torch_state_dict(), _consumer_nets())
    assert r.check_version() == 2


def test_check_version_stateregistry(shm_root):
    cfg = {"microkernel": {"shm_cgn_format_alignment_enabled": True}}
    w = ShmWeightWriter(titan_id="T1", config=cfg)
    r = ShmWeightReader(titan_id="T1", config=cfg)
    assert r.check_version() == -1
    w.write_full(_torch_state_dict(), _consumer_nets())
    assert r.check_version() == 1
    w.write_full(_torch_state_dict(), _consumer_nets())
    assert r.check_version() == 2
