"""TaskCompletionJudge —."""
from __future__ import annotations

import json
import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S: float = 30.0

JUDGE_PROMPT_TEMPLATE = (
    "You are a strict CORRECTNESS judge for a sovereign AI agent's OWN autonomous "
    "work (no human is watching). The agent set itself a task and took the action "
    "'{action}' (tool=ran code; research=looked it up). Judge ONLY whether the real "
    "EVIDENCE below actually SOLVES the concrete TASK — not whether it reads well, "
    "not whether it ran without error. Code that executes cleanly but does NOT solve "
    "the task is NOT solved. If it is not solved, say concretely WHAT is wrong and HOW "
    "to fix it (this correction will guide a retry). ALSO judge whether the TASK is "
    "even VERIFIABLE: verifiable=true ONLY if it has an objective, checkable success "
    "criterion (a definite right/wrong answer or a concrete deliverable); "
    "verifiable=false if it is OPEN-ENDED or exploratory with no definite solved state "
    "(e.g. 'explore X', 'reflect on Y', 'understand Z better'). Output STRICT JSON with "
    "four fields: solved (true/false), correction (one concrete sentence; empty if "
    "solved), confidence (float 0.0..1.0), verifiable (true/false). No prose outside "
    "JSON.\n\n"
    "TASK:\n{problem}\n\nEVIDENCE (real execution/retrieval output):\n{evidence}\n"
)


def _parse(raw: str) -> Optional[dict]:
    if not raw:
        return None
    try:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            return None
        obj = json.loads(raw[start:end + 1])
    except (ValueError, TypeError):
        return None
    solved = obj.get("solved")
    if not isinstance(solved, bool):
        # tolerate string "true"/"false"
        if isinstance(solved, str) and solved.strip().lower() in ("true", "false"):
            solved = solved.strip().lower() == "true"
        else:
            return None
    conf = obj.get("confidence")
    try:
        conf_val = max(0.0, min(1.0, float(conf))) if conf is not None else 1.0
    except (TypeError, ValueError):
        conf_val = 1.0
    correction = str(obj.get("correction") or "")[:512]
    verifiable = obj.get("verifiable")
    if not isinstance(verifiable, bool):
        if isinstance(verifiable, str) and verifiable.strip().lower() in ("true", "false"):
            verifiable = verifiable.strip().lower() == "true"
        else:
            verifiable = True
    return {"solved": bool(solved), "correction": correction,
            "confidence": conf_val, "verifiable": bool(verifiable)}


class TaskCompletionJudge:
    """Score one autonomous task outcome → `{solved, correction, confidence, verifiable}` or None on LLM failure /
    unparseable response. A DISTINCT module + prompt from `TurnJudge`: completion against real evidence, never
    response quality.
    """

    def __init__(
        self,
        *,
        llm_provider: Callable[[str, float], str],
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ):
        self._llm = llm_provider
        self._timeout_s = float(timeout_s)

    def judge(self, *, problem: str, action: str, evidence: str) -> Optional[dict]:
        """Return `{solved, correction, confidence, verifiable}` or None (LLM miss → the caller treats it as not-yet-
        solved without a correction → no false positive reward).
        """
        if not (problem or "").strip() or not (evidence or "").strip():
            return None
        full = JUDGE_PROMPT_TEMPLATE.format(
            action=str(action or "tool"),
            problem=str(problem)[:1500], evidence=str(evidence)[:1500])
        try:
            raw = self._llm(full, self._timeout_s)
        except Exception as e:  # noqa: BLE001
            logger.warning("[TaskCompletionJudge] provider raised: %s", e)
            return None
        return _parse(raw)
