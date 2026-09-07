"""titan_hcl.synthesis.recipe_template — (E1.1/E1.3) safe templated recipe replay."""
from __future__ import annotations

import re
from typing import Optional

# A numeric literal/param: optional sign, digits, optional single decimal part.
# Deliberately NOT scientific/hex — a param we substitute into code must be a
# plain, obviously-safe number. Anything richer ⇒ not a templatizable param.
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

# A value matched as a STANDALONE token in code: not flanked by word chars or a
# dot (so "8" in "math.factorial(8)" matches, but the "8" inside "v8" or "1.85"
# does not → no accidental partial-token substitution).
def _standalone(value: str) -> re.Pattern:
    return re.compile(r"(?<![\w.])" + re.escape(value) + r"(?![\w.])")


def extract_numeric_params(text: str) -> list[str]:
    """Ordered numeric tokens in a prompt — the compute params for."""
    return _NUM_RE.findall(text or "")


def templatize(code: str, param_values: list[str]) -> Optional[dict]:
    """Build `{code_template, param_kinds, captured_params}` from the executed `code` + the numeric `param_values`
    known for THIS turn.
    """
    if not code or not param_values:
        return None
    template = code
    kinds: list[str] = []
    captured: list[str] = []
    slot = 0
    for val in param_values:
        if not _NUM_RE.fullmatch(val.strip()):
            continue
        pat = _standalone(val.strip())
        if len(pat.findall(template)) != 1:
            continue  # absent or ambiguous → leave literal (safe)
        template = pat.sub("{p%d}" % slot, template, count=1)
        kinds.append("number")
        captured.append(val.strip())
        slot += 1
    if slot == 0:
        return None
    return {"code_template": template, "param_kinds": kinds,
            "captured_params": captured}


def bind(template: Optional[dict], new_param_values: list[str]) -> Optional[str]:
    """Fill `template` with NEW numeric params → runnable code, or None."""
    if not template:
        return None
    code_template = template.get("code_template", "")
    kinds = list(template.get("param_kinds", []))
    if not code_template or not kinds:
        return None
    if len(new_param_values) != len(kinds):
        return None  # arity must match exactly → else fall through
    code = code_template
    for i, (val, kind) in enumerate(zip(new_param_values, kinds)):
        if kind != "number":
            return None  # only numeric slots are supported (safe)
        v = str(val).strip()
        if not _NUM_RE.fullmatch(v):
            return None  # STRICT injection guard — must be a clean number
        code = code.replace("{p%d}" % i, v)
    if "{p" in code:
        return None  # any slot left unfilled → reject (never run a half-bound recipe)
    return code


def params_identical(captured_params: list[str], new_param_values: list[str]) -> bool:
    """True when the new prompt's numeric params equal the captured ones (a re-ask of the same computation). A
    templated recipe with identical params is a verbatim replay; this lets the caller skip even the bind step when
    nothing changed.
    """
    return [str(p).strip() for p in (captured_params or [])] == \
           [str(p).strip() for p in (new_param_values or [])]
