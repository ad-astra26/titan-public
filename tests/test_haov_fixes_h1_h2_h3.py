""""""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LANGUAGE_WORKER = REPO_ROOT / "titan_hcl/modules/language_worker.py"
SPIRIT_WORKER = REPO_ROOT / "titan_hcl/modules/spirit_worker.py"
EMOT_CGN_WORKER = REPO_ROOT / "titan_hcl/modules/emot_cgn_worker.py"
CGN_WORKER = REPO_ROOT / "titan_hcl/modules/cgn_worker.py"


def _read(p: Path) -> str:
    return p.read_text()


def _read_code_only(p: Path) -> str:
    """Strip comment-only lines so tests can search for absence of cheat strings without false positives from
    documentation references to them.
    """
    lines = []
    for ln in p.read_text().splitlines():
        stripped = ln.lstrip()
        if stripped.startswith("#"):
            continue
        lines.append(ln)
    return "\n".join(lines)


# ─────────────────── OR-cheat removal ───────────────────


def test_h1a_language_verifier_qual_or_cheat_removed():
    src = _read_code_only(LANGUAGE_WORKER)
    assert "or _qual > 0.5" not in src, (
        "H.1.a regression — language verifier _qual > 0.5 OR-cheat returned")
    assert "(_conf_a > _conf_b + 0.01) or _prod_ok" in src, (
        "Honest per-word delta clause must remain")





# ─────────────────── dest map + new verifiers ───────────────────


def test_h2_haov_dest_map_module_level_constant():
    src = _read(CGN_WORKER)
    assert "_HAOV_DEST_MAP = {" in src, (
        "Module-level _HAOV_DEST_MAP constant must be declared")


def test_h2_dest_map_only_live_specialist_verifiers():
    """Those routes are removed; impasse-sourced hypotheses (the dominant class, all consumers) are verified in-
    process via `_local_haov_verify`.
    """
    src = _read(CGN_WORKER)
    m = re.search(r"_HAOV_DEST_MAP\s*=\s*\{([^}]+)\}", src, re.DOTALL)
    assert m, "_HAOV_DEST_MAP literal must be parseable"
    body = m.group(1)
    # The only live specialist-verifier destinations.
    assert '"language": "language"' in body
    assert '"knowledge": "knowledge"' in body
    assert '"emotional": "emot_cgn"' in body
    # No dead "spirit" route, no phantom "dreaming" consumer.
    assert '"spirit"' not in body, "dead spirit route must be removed (F4)"
    assert '"dreaming"' not in body, "phantom dreaming entry must be removed"


def test_h2_impasse_hypotheses_verified_in_process():
    """The rewire routes impasse-sourced hypotheses to in-process verification (no bus, no dead dst). Both the pump
    and the outcome-driven path must call `_local_haov_verify` before any bus emit.
    """
    import ast as _ast
    tree = _ast.parse(_read(CGN_WORKER))
    calls = [n for n in _ast.walk(tree)
             if isinstance(n, _ast.Call)
             and getattr(n.func, "id", None) == "_local_haov_verify"]
    assert len(calls) >= 2, (
        f"expected _local_haov_verify on BOTH the pump and the outcome path; found "
        f"{len(calls)} call site(s)")
    # The outcome path must verify in-process before it can reach a bus emit.
    emit_line = min(
        (n.lineno for n in _ast.walk(tree)
         if isinstance(n, _ast.Attribute) and n.attr == "CGN_HAOV_VERIFY_REQ"),
        default=None)
    assert emit_line is not None, "the bus verify emit disappeared entirely"
    assert any(c.lineno < emit_line for c in calls), (
        "no _local_haov_verify call precedes the CGN_HAOV_VERIFY_REQ emit — an impasse "
        "hypothesis could reach the bus (and its dead dst) without in-process verification")


def test_h2_emot_cgn_handles_emotional_verify():
    src = _read(EMOT_CGN_WORKER)
    assert "msg_type == bus.CGN_HAOV_VERIFY_REQ" in src, (
        "emot_cgn_worker must subscribe to CGN_HAOV_VERIFY_REQ")
    assert '_haov_consumer == "emotional"' in src, (
        "emot_cgn_worker must handle the emotional consumer specifically")
    # emotional uses cluster_conf + V_dominant deltas (no OR-cheat)
    assert "abs(_conf_a - _conf_b)" in src, (
        "Emotional verifier must use cluster_conf delta")
    assert "abs(_v_dom_a - _v_dom_b)" in src, (
        "Emotional verifier must use V_dominant delta")








def test_h2_emot_cgn_verifier_sends_response():
    """The only verifier of these four (emot, meta, reasoning_strategy, dreaming) that survived -3 retirement is the
    emotional one in emot_cgn_worker. Reduced from the original test_h2_all_new_verifiers_ send_response to assert
    only the still-extant case.
    """
    emot = _read(EMOT_CGN_WORKER)
    assert '"consumer": "emotional"' in emot, (
        "emot_cgn_worker must emit CGN_HAOV_VERIFY_RSP with consumer='emotional'")


# ─────────────────── periodic test pump ───────────────────


def test_h3_pump_function_exists():
    src = _read(CGN_WORKER)
    assert "def _run_haov_pump(" in src, (
        "_run_haov_pump module-level function must be declared")


def test_h3_pump_walks_all_trackers():
    src = _read(CGN_WORKER)
    # Pump iterates _haov_trackers
    assert "for consumer_name, tracker in cgn._haov_trackers.items()" in src, (
        "Pump must iterate all registered HAOV trackers")


def test_h3_pump_expires_stuck_active_tests():
    src = _read(CGN_WORKER)
    # Stuck active_test cleanup logic
    assert "stuck_timeout_s" in src, (
        "Pump must accept stuck_timeout_s parameter")
    assert "tracker._active_test = None" in src, (
        "Pump must clear stuck active_test entries")
    assert "HAOV_ACTIVE_TEST_TIMEOUT_S" in src, (
        "Per-config stuck-test timeout constant must be declared")


def test_h3_pump_calls_select_test_independent_of_inbound_messages():
    src = _read(CGN_WORKER)
    assert "tracker.select_test({" in src, (
        "Pump must call select_test")
    # Must run before recv_queue.get to fire on idle too
    while_idx = src.find("while True:")
    recv_idx = src.find("recv_queue.get(timeout=_heartbeat_interval)", while_idx)
    pump_idx = src.find("_last_haov_pump_ts >= HAOV_TEST_PUMP_INTERVAL_S",
                        while_idx)
    assert while_idx > 0 and pump_idx > 0 and recv_idx > 0, (
        "Loop structure must be parseable")
    assert pump_idx < recv_idx, (
        "Pump must fire BEFORE recv_queue.get so it runs even when idle")


def test_h3_pump_uses_shared_dest_map():
    src = _read(CGN_WORKER)
    # Extract pump body — bounded by `def _run_haov_pump(` on one side
    # and the next top-level `def ` on the other.
    m = re.search(
        r"def _run_haov_pump\([^)]*\):.*?(?=\ndef [a-zA-Z_])",
        src, re.DOTALL)
    assert m, "Pump function body must be parseable"
    body = m.group(0)
    assert "_HAOV_DEST_MAP" in body, (
        "Pump must use the shared _HAOV_DEST_MAP constant (DRY with handler)")


def test_h3_pump_timestamps_active_test_on_send():
    src = _read(CGN_WORKER)
    # Both the inline handler path and the pump must stamp ts on active_test
    # Look for at least 2 occurrences of timestamp assignment
    count = src.count('tracker._active_test["ts"]') + src.count(
        '_haov_tracker._active_test["ts"]')
    assert count >= 2, (
        "Both inline CGN_TRANSITION handler AND pump must stamp ts on "
        f"active_test for stuck-test recovery (count={count})")


def test_h3_pump_config_keys_present():
    src = _read(CGN_WORKER)
    assert 'config.get("haov_test_pump_interval_s"' in src
    assert 'config.get("haov_active_test_timeout_s"' in src




def test_haov_no_or_cheats_remain_in_any_verifier():
    """Defect 2 cross-check — no system-wide baseline OR-clauses anywhere. (spirit_worker.py deleted — it was a
    heartbeat stub with no verifiers; the OR-cheat guard now covers the live verifier hosts.)
    """
    lang = _read_code_only(LANGUAGE_WORKER)
    forbidden = [
        "or _qual > 0.5",          # language baseline cheat
        "or _nm_delta > 0.02",     # social baseline cheat
        "or (_depth_a > _depth_b)",  # self_model monotonic-counter cheat
    ]
    for f in forbidden:
        assert f not in lang, (
            f"OR-cheat regression: {f!r} must not appear in any verifier")
