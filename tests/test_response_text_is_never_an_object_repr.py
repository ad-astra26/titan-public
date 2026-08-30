"""The reply text must be the model's words — never a stringified agno RunOutput.

🚨 **THE ROOT CAUSE of 16% of T1's chat replies being blocked.** Found by reading a quarantined
draft, after eighteen offline model samples failed to reproduce it.

The captured "draft" the OVG was asked to verify began:

    RunOutput(run_id='fbe28b0a-...', agent_id='titan', session_id='...',
              content='', content_type='str',
              reasoning_content='We need to greet, respond in curious voice. ... last time was ',
              model='gpt-oss:20b',
              messages=[Message(role='system', content='You are Titan, a sovereign AI entity
                        with on-chain identity, ...

**That is the entire agno object rendered as text — including the system prompt.** So the OVG was
scanning Titan's own constitution and correctly reporting `injection:prompt_leakage`, plus
`directive:2` and `directive:5` (the directives text describes prohibited content, so it trips the
directive patterns by construction).

The model leaked nothing. The gate was right. The wrong OBJECT was handed to it.

**The three-link chain:**
  1. the tier resolved to `gpt-oss:20b`, a REASONING model;
  2. it spent its budget on `reasoning_content` — visibly truncated mid-sentence — leaving
     `content=''`;
  3. `if hasattr(run_output, 'content') and run_output.content:` is then FALSY, and the else branch
     is `response_text = str(run_output)`.

A catch-all `str(obj)` fallback can only ever produce an object repr, which is never a reply. It is
the kind of defensive line that looks harmless and turns a missing value into a prompt disclosure —
and this one reached the USER-FACING path, the TimeChain payload, and the vocabulary ingester (which
is how `<|im_start|>user` and `glow.<|im_end|>` became dictionary entries).

An empty reply is honest. An object repr is a leak.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from titan_hcl.modules.agno_hooks import extract_response_text  # noqa: E402

HOOKS = ROOT / "titan_hcl" / "modules" / "agno_hooks.py"


class _RunOutput:
    """Mimics the agno object closely enough for the failure to reproduce."""
    def __init__(self, content="", reasoning_content=""):
        self.content = content
        self.reasoning_content = reasoning_content
        self.messages = [{"role": "system",
                          "content": "You are Titan, a sovereign AI entity with on-chain identity"}]

    def __str__(self):
        return (f"RunOutput(content={self.content!r}, "
                f"reasoning_content={self.reasoning_content!r}, messages={self.messages!r})")


def test_a_normal_reply_is_returned_verbatim():
    assert extract_response_text(_RunOutput(content="Good morning.")) == "Good morning."


def test_a_plain_string_still_works():
    assert extract_response_text("hello") == "hello"


def test_EMPTY_content_never_yields_the_object_repr():
    """🚨 The live defect, exactly. `content=''` must not become the object's repr."""
    got = extract_response_text(_RunOutput(content="", reasoning_content=""))
    assert "RunOutput(" not in got, f"the object repr leaked into the reply: {got[:120]!r}"
    assert "You are Titan" not in got, "the SYSTEM PROMPT leaked into the reply"


def test_the_system_prompt_can_NEVER_appear_in_the_reply():
    """The security-shaped assertion. Whatever the fallback does, it must not disclose the prompt —
    that text reaches the user, the TimeChain payload and the vocabulary ingester."""
    for ro in (_RunOutput(content=""), _RunOutput(content="", reasoning_content="thinking...")):
        got = extract_response_text(ro)
        assert "sovereign AI entity" not in got and "messages=" not in got, got[:150]


def test_raw_REASONING_is_not_served_as_the_reply():
    """🚨 I got this wrong on the first attempt and production showed me. Preferring
    `reasoning_content` over an empty reply seemed generous; deployed, it served the user:

        "We need to respond in 1-2 short sentences (~40 words). Current tone: Curious (New User).
         According to instructions: ... We'll answer with that. No halluc"

    That is chain-of-thought — internal deliberation, cut off mid-word. The same principle that
    rejected the object repr applies: an empty reply is HONEST, a disclosure is not, and reasoning is
    a disclosure. It is also visibly not an answer, so serving it is worse than serving nothing:
    downstream cannot tell a failed generation from a real reply."""
    got = extract_response_text(
        _RunOutput(content="", reasoning_content="We need to respond in 1-2 short sentences."))
    assert got == "", f"raw reasoning was served as the reply: {got[:80]!r}"


def test_a_totally_empty_run_yields_EMPTY_not_junk():
    """An empty reply is honest and downstream can handle it. An object repr is a leak."""
    assert extract_response_text(_RunOutput(content="", reasoning_content="")) == ""


def test_None_is_survivable():
    assert extract_response_text(None) == ""


# ─────────────────────────────────────────────────────────────────────────────
# RULE 2 — the product path must use it, and the old fallback must be GONE.
# ─────────────────────────────────────────────────────────────────────────────

def test_the_hook_uses_the_extractor_and_the_str_fallback_is_deleted():
    import ast
    body = HOOKS.read_text(encoding="utf-8")
    assert "extract_response_text(" in body, "agno_hooks never calls the extractor"

    # Assert on the AST, not on a substring. The phrase `response_text = str(run_output)` also
    # appears in the fix's own DOCSTRING explaining what it replaced — the fifth time this session a
    # test of mine would have failed on a string coincidence rather than the property. An Assign
    # node cannot be a comment.
    tree = ast.parse(body)
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "response_text" not in targets:
            continue
        v = node.value
        if (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "str"
                and v.args and isinstance(v.args[0], ast.Name) and v.args[0].id == "run_output"):
            offenders.append(node.lineno)
    assert not offenders, (
        f"`response_text = str(run_output)` is still live code at line(s) {offenders} — the line "
        f"that disclosed the system prompt. Leaving it beside the fix is a second opinion.")
