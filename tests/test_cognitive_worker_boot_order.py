"""Boot order tests — ModuleSpec registration order (SPEC §10.A).

PLAN §11 acceptance criterion #1:
  - cognitive_worker registers AFTER body, mind so guardian's autostart
    sequence boots them first (cognitive_worker reads the trinity tensors
    body/mind publish).

⚠️ **Phase 6 / D-SPEC-135 moved the catalog out of the plugin.** These tests
used to call `TitanHCL._register_modules()`; that method no longer exists —
`core/plugin.py` states in-comment that the catalog "lives in
titan_hcl/module_catalog.py and is invoked exclusively by scripts/guardian_hcl.py
inside the guardian_hcl process", and the plugin registers nothing. The tests
were therefore asserting a boot-order invariant against a boot path the product
had stopped taking, and failed with AttributeError rather than a wrong order.

They now drive `build_catalog(bus, orchestrator, titan_id=...)` — the exact call
`scripts/guardian_hcl.py:291` makes — and read `orchestrator._modules`, whose
insertion order IS the registration order.

⚠️ **The old `l0_rust_enabled` fixture flag is gone too, and deliberately.** The
previous version forced `microkernel.l0_rust_enabled = True` because
cognitive_worker registration used to be gated on it. `module_catalog.py` now
states in-comment that "l0_rust is permanently true (Phase C canonical) → the L2
cognitive/expression/outer_interface/self_reflection engine-host workers are
ALWAYS registered ... the gate was removed (config-shm Phase D)", and `[V]`
2026-09-06: forcing the flag to False changes nothing in the sequence. Setting it
here would be config that configures nothing — the exact defect this session has
been closing elsewhere.
"""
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
    """Per chunk 8E + Maker D3 (b): cognitive_worker registers when
    microkernel.l0_rust_enabled=true. Verify it appears in the sequence."""
    assert "cognitive_worker" in sequence, (
        f"cognitive_worker should register under l0_rust=true. "
        f"Sequence was: {sequence}"
    )


def test_cognitive_worker_registered_after_body_mind_spirit(sequence):
    """Boot ordering invariant — guardian autostart processes
    registrations in order, so cognitive_worker (reads body/mind tensors)
    must register AFTER body, mind. (D-SPEC-116: spirit_worker retired — its
    tensors are Rust-owned + read SHM-direct, so it's no longer in the
    registration sequence.)"""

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
