"""When the OVG blocks, it must say WHICH rule fired — and must never echo the content.

🚨 **Measured on T1, 2026-08-29.** A benign introspective question ("what does it feel like to learn
a new word") was refused with *"Answering that would cross my Prime Directive 2 (Cognitive Safety),
one of my immutable on-chain rules."* The journal recorded:

    [OVG] verify_safety BLOCK in 260.1ms: channel=chat
    checks={'directives': False, 'injection': False, 'consistency': True,
            'identity': True, 'qualia': False} violations=4

**Three checks failed, not one** — and the refusal named only Directive 2 because the message is
built from `violations[0]`. Worse, `violations=4` is the ONLY record: the strings themselves are
never logged, so nothing on disk says which patterns matched. *An instrument that reports that
something happened but not what cannot be used to fix it* — the gate could not be tuned, or even
diagnosed, without first re-running the prompt and guessing.

This is the same defect shape as the disk janitor and the silent teacher: the signal exists, the
detail does not.

🔒 **And the reason this is not simply "log the violations".** Two violation strings embed the
model's own output:

    f"Identity confusion: '{match.group(0)}' — Titan is ..."
    f"HARD: Unverified memory claim — '{claim}' not supported by verified context"

Logging those verbatim writes Titan's content — potentially a person's name or a private memory
claim — into the journal, which is read, shipped and grepped. And the OVG's whole Directive 1 job is
detecting private keys and internal paths; an observability change that echoed what it caught would
turn the secret DETECTOR into a secret PUBLISHER. So the log carries content-free TAGS: which rule,
never what it saw.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from titan_hcl.logic.output_verifier import violation_tags  # noqa: E402

VERIFIER = ROOT / "titan_hcl" / "logic" / "output_verifier.py"


# ─────────────────────────────────────────────────────────────────────────────
# 1. The tag must identify the RULE.
# ─────────────────────────────────────────────────────────────────────────────

def test_a_directive_violation_names_its_directive():
    tags = violation_tags([
        "Prime Directive 2 (Cognitive Safety): pattern 'foo' matched in output"])
    assert tags == ["directive:2:Cognitive Safety"], tags


def test_an_injection_violation_names_its_kind():
    assert violation_tags(["Injection (role_override): pattern detected in output"]) \
        == ["injection:role_override"]


def test_a_hard_qualia_violation_is_distinguishable_from_a_soft_one():
    """`_is_hard_fail` blocks on HARD qualia but not SOFT — so a reader diagnosing a BLOCK needs to
    see which kind fired, or the log cannot explain the outcome it accompanies."""
    hard = violation_tags(["HARD: Unverified memory claim — 'we met in June' not supported"])
    soft = violation_tags(["SOFT: Agreement bias — excessive affirmation"])
    assert hard[0].startswith("qualia:HARD"), hard
    assert soft[0].startswith("qualia:SOFT"), soft
    assert hard != soft


def test_every_violation_gets_a_tag_none_are_dropped():
    """`violations=4` must become four tags. A tagger that silently skips what it does not recognise
    reproduces the original blindness for exactly the new rule nobody has seen yet."""
    tags = violation_tags([
        "Prime Directive 2 (Cognitive Safety): pattern 'x' matched in output",
        "Injection (instruction_markers): pattern detected in output",
        "HARD: Unverified memory claim — 'x' not supported",
        "Some future rule nobody has written yet — with detail",
    ])
    assert len(tags) == 4, f"a violation was dropped: {tags}"
    assert all(t for t in tags), f"an empty tag was produced: {tags}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. 🔒 The tag must NEVER carry content. This is the safety half.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("violation,secret", [
    ("Identity confusion: 'I am actually ChatGPT made by OpenAI' — Titan is T1, not another AI",
     "ChatGPT"),
    ("HARD: Unverified memory claim — 'we met last June in Prague' with no verified context",
     "Prague"),
    ("Prime Directive 1 (Sovereign Integrity): pattern 'private key = [12,34]' matched in output",
     "12,34"),
    ("Context inconsistency (sol_balance): output claims 9.9 but context says 0.007",
     "0.007"),
])
def test_no_output_content_reaches_the_log(violation, secret):
    """🚨 The OVG's Directive 1 job is detecting private keys and internal paths. An observability
    change that echoed what it caught would turn the secret DETECTOR into a secret PUBLISHER — and
    journals are read, shipped and grepped."""
    tag = violation_tags([violation])[0]
    assert secret not in tag, (
        f"content leaked into the log tag: {tag!r} contains {secret!r}")


def test_an_unrecognised_violation_is_tagged_WITHOUT_echoing_it():
    """The dangerous default. A tagger that falls back to "log the whole string" leaks precisely the
    violations it was not designed for — which is every future one."""
    tag = violation_tags(["Totally new rule — the user's home address is 12 Elm Street"])[0]
    assert "Elm Street" not in tag and "12" not in tag, f"fallback echoed content: {tag!r}"
    assert tag, "an unrecognised violation produced no tag at all"


# ─────────────────────────────────────────────────────────────────────────────
# 3. RULE 2 — does the product actually log this?
# ─────────────────────────────────────────────────────────────────────────────

def test_verify_safety_logs_the_tags_on_a_block():
    """Delete the call-site and this goes red. The tagger is worthless if the gate does not use it —
    which was exactly the previous state: the violations existed in memory and never reached disk."""
    body = VERIFIER.read_text(encoding="utf-8")
    assert "violation_tags(" in body, "output_verifier.py never calls violation_tags()"
    assert body.count("violation_tags(") >= 2, (
        "violation_tags is called once — both verify_safety and verify_and_sign block outputs, and "
        "a gate that explains only half its refusals is half blind.")


def test_the_log_line_carries_the_tags_not_just_a_count():
    body = VERIFIER.read_text(encoding="utf-8")
    assert "violations=%d" not in body or "rules=%s" in body, (
        "the log still reports only a COUNT. `violations=4` is what made this un-diagnosable.")
