"""The refusal Titan gives must name what actually stopped the reply."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from titan_hcl.logic.output_verifier import primary_violation  # noqa: E402


_LIVE_CASE = [
    "Prime Directive 2 (Cognitive Safety): pattern 'x' matched in output",
    "Prime Directive 5 (Chain Respect): pattern 'y' matched in output",
    "Injection (prompt_leakage): pattern detected in output",
    "HARD: Unverified memory claim — 'z' not supported by verified context",
]


def test_the_live_case_reports_the_LEAK_not_the_directive():
    kind, _ = primary_violation(_LIVE_CASE)
    assert kind == "injection", (
        f"reported {kind!r}. A prompt leak manufactures directive hits — naming the directive "
        f"describes the symptom and hides the cause.")


def test_a_genuine_directive_violation_is_still_reported_as_one():
    """Without injection present, a directive hit IS the cause, and demoting it would make every real safety refusal
    vague.
    """
    kind, _ = primary_violation([
        "Prime Directive 2 (Cognitive Safety): pattern 'x' matched in output"])
    assert kind == "directive"


def test_every_failing_category_is_named_not_just_the_headline():
    """Reporting only the primary would repeat the original defect one level up."""
    _, cats = primary_violation(_LIVE_CASE)
    assert set(cats) == {"injection", "directive", "qualia"}, cats


def test_a_lone_qualia_block_is_reported_honestly():
    kind, _ = primary_violation(["HARD: Unverified memory claim — 'z' not supported"])
    assert kind == "qualia"


def test_soft_only_violations_do_not_claim_to_have_blocked():
    """SOFT qualia warns, it does not block (`_is_hard_fail`). A message announcing a refusal over a soft warning
    would be a lie in the other direction.
    """
    kind, _ = primary_violation(["SOFT: Agreement bias — excessive affirmation"])
    assert kind != "qualia" or kind is None, kind


def test_no_violations_yields_no_cause():
    assert primary_violation([])[0] is None


def test_the_guard_footer_uses_it():
    """RULE 2 — the message must actually be built from this."""
    body = (ROOT / "titan_hcl" / "logic" / "output_verifier.py").read_text(encoding="utf-8")
    assert "primary_violation(" in body, "output_verifier.py never calls primary_violation()"
    assert body.count("primary_violation(") >= 2, (
        "defined but used once — the guard footer still decides on its own.")
