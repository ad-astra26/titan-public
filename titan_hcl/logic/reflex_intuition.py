"""titan_hcl/logic/reflex_intuition.py — pure-compute reflex intuition signals."""
from __future__ import annotations

from titan_hcl.logic.body_helpers import _compute_body_reflex_intuition
from titan_hcl.logic.mind_helpers import _compute_mind_reflex_intuition
from titan_hcl.logic.spirit_helpers import _compute_spirit_reflex_intuition

# Public-by-convention re-exports.
compute_body_reflex_intuition = _compute_body_reflex_intuition
compute_mind_reflex_intuition = _compute_mind_reflex_intuition
compute_spirit_reflex_intuition = _compute_spirit_reflex_intuition


__all__ = [
    "compute_body_reflex_intuition",
    "compute_mind_reflex_intuition",
    "compute_spirit_reflex_intuition",
    # Back-compat aliases — same objects, underscore names.
    "_compute_body_reflex_intuition",
    "_compute_mind_reflex_intuition",
    "_compute_spirit_reflex_intuition",
]
