"""A reasoning model must not be given a token budget too small to reason AND answer.

🚨 **The last link in the chain that blocked 16% of T1's chat replies**, and the only one that is
about behaviour rather than plumbing.

    [chat_tier] prompt='Good morning Titan. How are you feeling?' → tier=greeting
    [AdaptiveRouter] route → gpt-oss:20b (was gemma4:31b, in_flight=1 ...)

The `greeting` tier sets `max_tokens = 100` (config.toml:197). `gpt-oss:20b` is a REASONING model:
it spends output tokens on `reasoning_content` before emitting any `content`. The router chose it on
load, knowing nothing about the budget it would have to work in.

**Measured against Titan's real ~1800-char system prompt** (directives + inner state + presence +
guidance), two trials each:

    max_tokens=100  ->  content=0    reasoning=434    EMPTY
    max_tokens=100  ->  content=0    reasoning=461    EMPTY
    max_tokens=300  ->  content=0    reasoning=1147   EMPTY
    max_tokens=300  ->  content=124  reasoning=808    ok
    max_tokens=600  ->  content=12   reasoning=1831   ok
    max_tokens=600  ->  content=204  reasoning=457    ok

⚠️ The threshold comes from that table, not from taste — and the first version of this measurement
MISLED me. With a trivial one-line prompt, gpt-oss:20b at max_tokens=100 answered fine (81 chars),
and I nearly concluded the budget was innocent. A harder prompt drives longer reasoning; the failure
only appears at realistic complexity. Measuring the easy case and generalising is how the whole
"tight Directive 2" theory got started.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from titan_hcl.inference.adaptive_router import (  # noqa: E402
    REASONING_MODEL_MIN_TOKENS,
    is_reasoning_model,
    model_can_serve_budget,
)


def test_the_known_reasoning_model_is_recognised():
    assert is_reasoning_model("gpt-oss:20b")
    assert is_reasoning_model("gpt-oss:120b")


def test_a_non_reasoning_model_is_not():
    """gemma4:31b returned reasoning=0 chars at every budget — it must stay eligible everywhere,
    or the greeting tier loses its primary model."""
    assert not is_reasoning_model("gemma4:31b")
    assert not is_reasoning_model("qwen3.5:397b")


def test_the_greeting_budget_EXCLUDES_a_reasoning_model():
    """The live failure: tier=greeting, max_tokens=100, routed to gpt-oss:20b, 2/2 empty."""
    assert not model_can_serve_budget("gpt-oss:20b", 100)


def test_a_generous_budget_ALLOWS_it():
    """The router must keep its offload capability — that is the point of the bandit. Only the
    budgets the data says produce empty replies are excluded."""
    assert model_can_serve_budget("gpt-oss:20b", 600)


def test_the_threshold_matches_the_measurement():
    """600 succeeded 2/2; 300 failed 1/2; 100 failed 2/2. The cut must sit above the marginal case,
    not on it — a threshold at 300 would ship a coin-flip."""
    assert REASONING_MODEL_MIN_TOKENS > 300, REASONING_MODEL_MIN_TOKENS
    assert not model_can_serve_budget("gpt-oss:20b", 300)


def test_a_NON_reasoning_model_is_never_excluded_by_budget():
    """🚨 The direction that protects normal operation. gemma4 must serve a 100-token greeting —
    excluding it would break the tier this fix exists to repair."""
    for mt in (50, 100, 300, 2000):
        assert model_can_serve_budget("gemma4:31b", mt), mt


def test_an_unknown_budget_does_not_exclude_anything():
    """Callers that pass no budget must keep today's behaviour rather than silently losing the
    offload path."""
    assert model_can_serve_budget("gpt-oss:20b", None)
    assert model_can_serve_budget("gpt-oss:20b", 0)


def test_the_router_actually_applies_it():
    """RULE 2 — a helper the router does not consult changes nothing."""
    body = (ROOT / "titan_hcl" / "inference" / "adaptive_router.py").read_text(encoding="utf-8")
    import ast
    tree = ast.parse(body)
    called = {n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "model_can_serve_budget" in called, (
        "AdaptiveRouter never calls model_can_serve_budget — the offload can still pick a reasoning "
        "model for a 100-token tier.")


def test_the_caller_actually_PASSES_the_budget():
    """🚨 The guard is inert unless the tier's max_tokens reaches the router. `choose()` defaults it
    to None (which allows everything, to preserve behaviour for callers that do not know it) — so a
    call site that forgets the kwarg silently keeps the bug while every unit test above passes."""
    import ast
    body = (ROOT / "titan_hcl" / "modules" / "agno_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(body)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "choose"]
    assert calls, "router.choose is never called in agno_worker"
    for c in calls:
        kwargs = {k.arg for k in c.keywords}
        assert "max_tokens" in kwargs, (
            f"router.choose at line {c.lineno} does not pass max_tokens — the budget guard cannot "
            f"fire, and every test above would still be green.")
