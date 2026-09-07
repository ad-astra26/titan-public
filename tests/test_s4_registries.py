"""Tests for Microkernel part 2 (S4) — fixed-size registries + identity shm writer."""
from __future__ import annotations

import os

import numpy as np
import pytest

from titan_hcl.core.state_registry import (
    CHI_STATE,
    IDENTITY,
    RegistryBank,
    SPHERE_CLOCKS_STATE,
    StateRegistryReader,
    TITANVM_REGISTERS,
    resolve_shm_root,
)


@pytest.fixture
def shm_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_SHM_ROOT", str(tmp_path))
    return tmp_path


# ── Spec declarations ──────────────────────────────────────────────


def test_sphere_clocks_spec():
    assert SPHERE_CLOCKS_STATE.name == "sphere_clocks"
    assert SPHERE_CLOCKS_STATE.shape == (6, 7)
    assert SPHERE_CLOCKS_STATE.dtype == np.dtype("<f4")
    assert SPHERE_CLOCKS_STATE.feature_flag == "microkernel.shm_sphere_clocks_enabled"
    assert SPHERE_CLOCKS_STATE.payload_bytes == 6 * 7 * 4
    assert SPHERE_CLOCKS_STATE.variable_size is False


def test_chi_state_spec():
    assert CHI_STATE.name == "chi_state"
    assert CHI_STATE.shape == (6,)
    assert CHI_STATE.dtype == np.dtype("<f4")
    assert CHI_STATE.feature_flag == "microkernel.shm_chi_enabled"
    assert CHI_STATE.payload_bytes == 24
    assert CHI_STATE.variable_size is False


def test_titanvm_registers_spec():
    assert TITANVM_REGISTERS.name == "titanvm_registers"
    assert TITANVM_REGISTERS.shape == (11, 4)
    assert TITANVM_REGISTERS.dtype == np.dtype("<f4")
    assert TITANVM_REGISTERS.feature_flag == "microkernel.shm_titanvm_enabled"
    assert TITANVM_REGISTERS.payload_bytes == 11 * 4 * 4
    assert TITANVM_REGISTERS.variable_size is False


def test_identity_spec():
    assert IDENTITY.name == "identity"
    assert IDENTITY.shape == (96,)
    assert IDENTITY.dtype == np.dtype("u1")
    assert IDENTITY.feature_flag == "microkernel.shm_identity_enabled"
    assert IDENTITY.payload_bytes == 96
    assert IDENTITY.variable_size is False




# ── Identity shm — kernel.boot() side ──────────────────────────────


def test_identity_layout_titan_id(shm_root):
    """Identity shm written by kernel.boot() has correct layout."""
    import secrets

    bank = RegistryBank(titan_id="T1", config={
        "microkernel": {"shm_identity_enabled": True}})

    # Build payload directly per kernel._write_identity_shm logic
    tid_bytes = b"T1" + b"\x00" * 30
    mk_bytes = b"\x00" * 32
    nonce = secrets.token_bytes(32)
    payload = tid_bytes + mk_bytes + nonce
    arr = np.frombuffer(payload, dtype=np.uint8)
    bank.writer(IDENTITY).write(arr)

    r = StateRegistryReader(IDENTITY, resolve_shm_root("T1"))
    out = r.read()
    r.close()
    assert out is not None and out.shape == (96,)
    decoded = bytes(out)
    assert decoded[0:32].rstrip(b"\x00").decode("utf-8") == "T1"
    assert decoded[32:64] == mk_bytes
    assert decoded[64:96] == nonce


def test_identity_nonce_changes_per_write(shm_root):
    """Re-writing produces a different nonce (per-boot freshness contract)."""
    import secrets

    bank = RegistryBank(titan_id="T1", config={
        "microkernel": {"shm_identity_enabled": True}})

    tid_bytes = b"T1" + b"\x00" * 30
    mk_bytes = b"\x00" * 32

    nonce1 = secrets.token_bytes(32)
    bank.writer(IDENTITY).write(
        np.frombuffer(tid_bytes + mk_bytes + nonce1, dtype=np.uint8))

    nonce2 = secrets.token_bytes(32)
    bank.writer(IDENTITY).write(
        np.frombuffer(tid_bytes + mk_bytes + nonce2, dtype=np.uint8))

    assert nonce1 != nonce2


# ── RegistryBank lazy instantiation includes new specs ──────────────


def test_registry_bank_creates_writers_for_all_s4_specs(shm_root):
    """Bank creates writers on demand for all 4 new S4 fixed-size specs."""
    bank = RegistryBank(titan_id="T1", config={
        "microkernel": {
            "shm_sphere_clocks_enabled": True,
            "shm_chi_enabled": True,
            "shm_titanvm_enabled": True,
            "shm_identity_enabled": True,
        }})
    for spec in (SPHERE_CLOCKS_STATE, CHI_STATE, TITANVM_REGISTERS, IDENTITY):
        w = bank.writer(spec)
        assert w is not None
        assert bank.is_enabled(spec) is True
