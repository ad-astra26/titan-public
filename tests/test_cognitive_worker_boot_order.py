"""Boot order tests — ModuleSpec registration order."""
from __future__ import annotations

import pytest

from titan_hcl.orchestrator import Orchestrator


@pytest.fixture
def sequence(tmp_path, monkeypatch):
    """The registration order, captured off the product's own catalog call."""
    monkeypatch.setenv("TITAN_SHM_ROOT", str(tmp_path))
    from titan_hcl.bus import DivineBus
    from titan_hcl.module_catalog import build_catalog

    bus = DivineBus()
    orch = Orchestrator(bus, config={}, subscribe_guardian=False)
    build_catalog(bus, orch, titan_id="T_TEST")
    seq = list(orch._modules.keys())
    assert len(seq) > 20, (
        f"the catalog built only {len(seq)} modules — an ordering assertion over "
        f"a near-empty sequence proves nothing")
    yield seq


def test_cognitive_worker_is_registered_under_l0_rust_true(sequence):
    """Per chunk 8E + Maker (b): cognitive_worker registers when microkernel.l0_rust_enabled=true. Verify it appears
    in the sequence.
    """
    assert "cognitive_worker" in sequence, (
        f"cognitive_worker should register under l0_rust=true. "
        f"Sequence was: {sequence}"
    )


def test_cognitive_worker_registered_after_body_mind_spirit(sequence):
    """Boot ordering invariant — guardian autostart processes registrations in order, so cognitive_worker (reads
    body/mind tensors) must register AFTER body, mind. (spirit_worker retired — its tensors are Rust-owned + read
    SHM-direct, so it's no longer in the registration sequence.)
    """

    assert "cognitive_worker" in sequence, (
        f"cognitive_worker not registered. Sequence was: {sequence}"
    )

    cog_idx = sequence.index("cognitive_worker")
    for required_dep in ("body", "mind"):
        assert required_dep in sequence, (
            f"Required dep '{required_dep}' missing from sequence: {sequence}"
        )
        dep_idx = sequence.index(required_dep)
        assert dep_idx < cog_idx, (
            f"cognitive_worker (idx={cog_idx}) must register AFTER "
            f"'{required_dep}' (idx={dep_idx}) — boot ordering violation."
        )
