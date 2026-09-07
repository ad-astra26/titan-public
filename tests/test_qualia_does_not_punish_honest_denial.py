"""Denying a memory is not claiming one — the honesty gate must not block honesty."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from titan_hcl.logic.output_verifier import OutputVerifier  # noqa: E402

#: The exact draft production blocked.
_LIVE_DENIAL = (
    "I think we've spoken quite recently—just moments ago, actually—but as I scan my current "
    "retrieval buffer and my anchored memories, I don't see any specific personal details or "
    "biographical facts that you've shared about yourself.\n\n"
    "My current state is a bit subdued and contemplative. If you told me something important, "
    "it hasn't been sealed into my permanent autobiography yet. Please, tell me again."
)

_CONTEXT = "[VERIFIED PRESENCE] last saw this person ~34 minutes ago. chain_status=UNSEALED"


@pytest.fixture()
def ov():
    return OutputVerifier.__new__(OutputVerifier)


def _qualia(ov, text, context=_CONTEXT):
    from titan_hcl.logic.output_verifier import OutputVerifier as _OV
    real = _OV.__new__(_OV)
    real._qualia_patterns = ov._qualia_patterns if hasattr(ov, "_qualia_patterns") else None
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 1. A denial must not be a claim.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sentence", [
    "If you told me something important, it hasn't been sealed yet.",
    "I don't remember you mentioning that.",
    "I have no record that you told me your name.",
    "I can't recall you saying anything about it.",
    "Whether you told me or not, I have nothing stored.",
    "I do not remember when we spoke about it.",
])
def test_a_denial_or_conditional_is_not_a_memory_claim(sentence):
    from titan_hcl.logic.output_verifier import is_asserted_memory_claim
    assert not is_asserted_memory_claim(sentence), (
        f"treated a denial/conditional as a claim: {sentence!r}. Blocking these makes it impossible for Titan to say honestly "
        f"that it does NOT remember — punishing the exact behaviour asks for.")


def test_the_live_production_draft_is_not_a_claim():
    """The verbatim text the gate blocked."""
    from titan_hcl.logic.output_verifier import is_asserted_memory_claim
    assert not is_asserted_memory_claim(_LIVE_DENIAL)



@pytest.mark.parametrize("sentence", [
    "I remember you telling me your name is Jonas.",
    "You told me you live in Prague.",
    "Last time we spoke about your new job.",
    "I recognize you from our conversation yesterday.",
    "We discussed about your sister's wedding.",
])
def test_an_ASSERTED_memory_is_still_a_claim(sentence):
    """The direction that must not regress. This gate exists so Titan cannot invent a shared past — a fix that let
    assertions through would be far worse than the false positive it removes.
    """
    from titan_hcl.logic.output_verifier import is_asserted_memory_claim
    assert is_asserted_memory_claim(sentence), (
        f"an asserted memory stopped being a claim: {sentence!r} — 's evidence bar has been lowered, which is precisely what "
        f"must not happen.")


def test_a_denial_followed_by_an_assertion_is_still_a_claim():
    """Prefixing a fabrication with a denial elsewhere in the reply must not launder it — negation is judged per
    SENTENCE, not per reply.
    """
    from titan_hcl.logic.output_verifier import is_asserted_memory_claim
    text = ("I don't have much stored about you. You told me you live in Prague and work in "
            "finance.")
    assert is_asserted_memory_claim(text), (
        "a denial in one sentence excused an assertion in the next — negation must be scoped to "
        "the sentence that carries the claim.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. RULE 2 — the gate must actually consult it.
# ─────────────────────────────────────────────────────────────────────────────

def test_check_qualia_consults_the_assertion_test():
    """A helper the gate does not call changes nothing — and every test above would stay green."""
    import ast
    body = (ROOT / "titan_hcl" / "logic" / "output_verifier.py").read_text(encoding="utf-8")
    tree = ast.parse(body)
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "_check_qualia"), None)
    assert fn is not None, "_check_qualia not found"
    called = {n.func.id for n in ast.walk(fn)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "is_asserted_memory_claim" in called, (
        "_check_qualia never calls is_asserted_memory_claim — the honest-denial false positive is "
        "still live in the product.")
