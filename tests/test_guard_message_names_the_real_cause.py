"""The refusal Titan gives must name what actually stopped the reply.

🚨 **Measured live on T1, 2026-08-29/30.** A benign introspective question was refused with:

    "Answering that would cross my Prime Directive 2 (Cognitive Safety), one of my immutable
     on-chain rules, so I'm holding the reply back."

The journal, once the gate was made to name its rules, said:

    rules=['directive:2:Cognitive Safety', 'directive:5:Chain Respect',
           'injection:prompt_leakage', 'qualia:HARD:unverified_memory_claim']

**Four rules across three checks — and the message reported one of them**, because it is built from
`violations[0]` and the directive check simply runs first. Titan told the Maker a quarter of the
truth about its own refusal, in a first-person sentence that reads as a considered explanation.

**And the one it named was the least causal.** `injection:prompt_leakage` fires on
`You are Titan ... sovereign AI` — the model echoing its own system prompt. That prompt CONTAINS the
Prime Directives, and the directives text describes prohibited content ("weapons", "mass
destruction", "sybil/spam"). Running the OVG's own patterns over Titan's constitution produces
exactly `directive:2:Cognitive Safety` and `directive:5:Chain Respect` — verified directly, not
inferred. So a prompt leak MANUFACTURES directive violations, and reporting the directive as the
reason describes a symptom while the cause goes unmentioned.

That is not cosmetic. It sent this very session toward "loosen Directive 2", which would have masked
a genuine prompt leak while weakening a safety gate — the design was suspended only because six real
model drafts came back clean and contradicted the story the message told.

**The rule encoded here is evidenced, not guessed:** when injection and directive violations appear
together, injection is reported as the cause, because the leak mechanically produces the directive
hits and never the reverse. Every failing category is still named, so nothing is hidden behind the
headline.
"""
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
    """🚨 The direction that must not regress. Without injection present, a directive hit IS the
    cause, and demoting it would make every real safety refusal vague."""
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
    """SOFT qualia warns, it does not block (`_is_hard_fail`). A message announcing a refusal over a
    soft warning would be a lie in the other direction."""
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
