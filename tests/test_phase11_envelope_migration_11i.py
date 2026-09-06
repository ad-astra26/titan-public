"""
Phase 11 §11.I.4 / D-SPEC-141 — @with_error_envelope migration (Chunk 11I).

Verifies that every worker entry function under titan_hcl/modules/ +
titan_hcl/persistence_entry.py has been decorated with
`@with_error_envelope(module_name=..., subsystem="entry", ...)` per
RFP §3H.2 11I and §3H.3 adoption pattern.

The decorator:
  - Catches every Exception escaping the entry-fn
  - Publishes a typed `ModuleError(severity=FATAL, ...)` envelope on the
    bus (MODULE_ERROR topic) BEFORE re-raising
  - Preserves the original traceback via bare `raise`

A regression that drops the decorator (e.g. a developer adding a new
worker without it, or a refactor that strips it) surfaces as a hard
test failure here so the §11.I.4 contract stays load-bearing.
"""
from __future__ import annotations

import importlib
import inspect

import pytest

# Canonical roster — must match scripts/_phase11_11i_apply_error_envelope.py:ENTRY_MAP.
# Each entry: (importable module path, entry_fn name, module_catalog name).
ENTRY_ROSTER: list[tuple[str, str, str]] = [
    ("titan_hcl.modules.agency_worker",                  "agency_worker_main", "agency_worker"),
    ("titan_hcl.modules.agno_worker",                    "agno_worker_main", "agno_worker"),
    ("titan_hcl.modules.backup_orchestrator",            "backup_orchestrator_main", "backup"),
    ("titan_hcl.modules.body_worker",                    "body_worker_main", "body"),
    ("titan_hcl.modules.cgn_worker",                     "cgn_worker_main", "cgn"),
    ("titan_hcl.modules.cognitive_worker",               "cognitive_worker_main", "cognitive_worker"),
    ("titan_hcl.modules.corrective_events_persistence_worker",
        "corrective_events_persistence_worker_main", "corrective_events_persistence"),
    ("titan_hcl.modules.dream_state_worker",             "dream_state_worker_main", "dream_state"),
    ("titan_hcl.modules.emot_cgn_worker",                "emot_cgn_worker_main", "emot_cgn"),
    ("titan_hcl.modules.expression_worker",              "expression_worker_main", "expression_worker"),
    ("titan_hcl.modules.health_monitor_worker",          "health_monitor_worker_main", "health_monitor"),
    ("titan_hcl.modules.hormonal_worker",                "hormonal_worker_main", "hormonal_module"),
    ("titan_hcl.modules.interface_advisor_worker",       "interface_advisor_worker_main", "interface_advisor"),
    ("titan_hcl.modules.journey_persistence_worker",     "journey_persistence_worker_main", "journey_persistence"),
    ("titan_hcl.modules.knowledge_worker",               "knowledge_worker_main", "knowledge"),
    ("titan_hcl.modules.language_worker",                "language_worker_main", "language"),
    ("titan_hcl.modules.life_force_worker",              "life_force_worker_main", "life_force"),
    ("titan_hcl.modules.llm_worker",                     "llm_worker_main", "llm"),
    ("titan_hcl.modules.media_worker",                   "media_worker_main", "media"),
    ("titan_hcl.modules.meditation_worker",              "meditation_worker_main", "meditation"),
    ("titan_hcl.modules.memory_worker",                  "memory_worker_main", "memory"),
    ("titan_hcl.modules.meta_teacher_worker",            "meta_teacher_worker_main", "meta_teacher"),
    ("titan_hcl.modules.metabolism_worker",              "metabolism_worker_main", "metabolism"),
    ("titan_hcl.modules.mind_worker",                    "mind_worker_main", "mind"),
    ("titan_hcl.modules.neuromod_worker",                "neuromod_worker_main", "neuromod_module"),
    ("titan_hcl.modules.ns_worker",                      "ns_worker_main", "ns_module"),
    ("titan_hcl.modules.observatory_worker",             "observatory_worker_main", "observatory"),
    ("titan_hcl.modules.outer_interface_worker",         "outer_interface_worker_main", "outer_interface_worker"),
    ("titan_hcl.modules.output_verifier_worker",         "output_verifier_worker_main", "output_verifier"),
    ("titan_hcl.modules.reflex_worker",                  "reflex_worker_main", "reflex"),
    ("titan_hcl.modules.self_reflection_worker",         "self_reflection_worker_main", "self_reflection_worker"),
    ("titan_hcl.modules.social_graph_worker",            "social_graph_worker_main", "social_graph"),
    ("titan_hcl.modules.social_worker",                  "social_worker_main", "social_worker"),
    ("titan_hcl.modules.sovereignty_worker",             "sovereignty_worker_main", "sovereignty"),
    ("titan_hcl.modules.studio_worker",                  "studio_worker_main", "studio"),
    ("titan_hcl.modules.synthesis_worker",               "synthesis_worker_main", "synthesis"),
    ("titan_hcl.modules.timechain_worker",               "timechain_worker_main", "timechain"),
    ("titan_hcl.modules.warning_monitor_worker",         "warning_monitor_worker_main", "warning_monitor"),
    # Added 2026-09-06 — these four shipped without roster rows, so §11.I.4
    # coverage was never asserted for them. pattern_logic_worker_main was in
    # fact UNDECORATED: an exception escaping it surfaced no typed ModuleError
    # on the bus at all. The drift check below is what surfaced them.
    ("titan_hcl.modules.felt_teaching_worker",           "felt_teaching_worker_main", "felt_teaching"),
    ("titan_hcl.modules.pattern_logic_worker",           "pattern_logic_worker_main", "pattern_logic"),
    ("titan_hcl.modules.self_learning_worker",           "self_learning_worker_main", "self_learning"),
    ("titan_hcl.modules.soul_diary_worker",              "soul_diary_worker_main", "soul_diary"),
    ("titan_hcl.persistence_entry",                      "imw_main", "imw"),
]


@pytest.mark.parametrize("mod_path,fn_name,catalog_name", ENTRY_ROSTER)
def test_entry_function_is_decorated_with_error_envelope(
        mod_path: str, fn_name: str, catalog_name: str):
    """Every worker entry function must be wrapped by
    `with_error_envelope` so escaping exceptions surface a typed
    ModuleError on the bus per §11.I.4."""
    mod = importlib.import_module(mod_path)
    fn = getattr(mod, fn_name, None)
    assert fn is not None, f"{mod_path}: missing entry fn '{fn_name}'"
    # The decorator preserves __wrapped__ via functools.wraps. Presence of
    # __wrapped__ on a callable that came from titan_hcl.modules.* is a
    # reliable load-bearing signal.
    assert hasattr(fn, "__wrapped__"), (
        f"{mod_path}.{fn_name} is not wrapped — Phase 11 §11.I.4 requires "
        f"`@with_error_envelope(module_name={catalog_name!r}, ...)` on every "
        f"worker entry function")


def test_envelope_publishes_module_error_on_uncaught_exception():
    """End-to-end: when a wrapped entry raises, a ModuleError envelope
    is dispatched via `_publish_envelope_safely` BEFORE the raise."""
    import queue as _queue_mod

    from titan_hcl.bus import MODULE_ERROR
    from titan_hcl.core.module_error_handler import with_error_envelope
    from titan_hcl.errors import Severity

    send_queue = _queue_mod.Queue()

    @with_error_envelope(
        module_name="test_worker",
        subsystem="entry",
        severity=Severity.FATAL,
    )
    def my_entry(recv_queue, send_queue, name, config):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        my_entry(None, send_queue, "test_worker", {})

    # The envelope went to send_queue (the decorator's
    # `_publish_envelope_safely` routes to whatever `sender_arg` resolves
    # to — by default that's the `send_queue` positional arg).
    assert not send_queue.empty()
    msg = send_queue.get_nowait()
    assert msg["type"] == MODULE_ERROR
    payload = msg["payload"]
    assert payload["module_name"] == "test_worker"
    assert payload["subsystem"] == "entry"
    assert payload["severity"].lower() == "fatal"
    assert "boom" in payload["message"]


def test_roster_size_matches_catalog_worker_count():
    """Sanity: ENTRY_ROSTER must enumerate every worker that
    titan_hcl/modules/*.py exposes (plus persistence_entry). Drift
    surfaces here so adding a new worker without decorating it is loud.
    """
    import glob
    import os
    import re
    from pathlib import Path

    # ⚠️ This compared COUNTS, against `*_worker.py` files + 1. Two things were
    # wrong with that. It missed `backup_orchestrator.py` — a real entry module
    # whose filename does not end in `_worker`, so the expected count was one low
    # and the roster read as over-full while four workers were genuinely absent.
    # And a count can balance while the MEMBERS are wrong: add one worker, drop
    # another, and the drift check that exists to be loud says nothing.
    #
    # Define the population the way the product does — a module that exports an
    # entry function `<something>_main` — and compare SETS.
    repo = Path(__file__).parent.parent
    entry_def = re.compile(r"^(?:async +)?def (\w+_main)\(", re.MULTILINE)
    on_disk: dict[str, str] = {}
    for f in glob.glob(str(repo / "titan_hcl" / "modules" / "*.py")):
        base = os.path.basename(f)
        if base.startswith("__"):
            continue
        m = entry_def.search(Path(f).read_text(encoding="utf-8"))
        if m:
            on_disk[f"titan_hcl.modules.{base[:-3]}"] = m.group(1)
    on_disk["titan_hcl.persistence_entry"] = "imw_main"

    rostered = {row[0] for row in ENTRY_ROSTER}
    missing = sorted(set(on_disk) - rostered)
    stale = sorted(rostered - set(on_disk))
    assert not missing and not stale, (
        f"ENTRY_ROSTER drift.\n"
        f"  entry modules with NO roster row (§11.I.4 coverage unasserted): {missing}\n"
        f"  roster rows with no entry module on disk: {stale}\n"
        f"Run scripts/_phase11_11i_apply_error_envelope.py + update ENTRY_ROSTER.")
