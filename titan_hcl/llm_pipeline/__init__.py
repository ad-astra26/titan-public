"""titan_hcl.llm_pipeline — shared pre/post wrappers for any LLM-touching context."""
from __future__ import annotations

import logging
from typing import Any, Optional

from . import state_gather
from .composer import ComposeResult, compose_pre, reset_singletons
from .verifier import VerifiedResult, verify_post

__all__ = [
    "ComposeResult",
    "VerifiedResult",
    "compose_pre",
    "verify_post",
    "wrap_llm_call",
    "state_gather",
    "reset_singletons",  # test helper
]

logger = logging.getLogger(__name__)


async def wrap_llm_call(
    provider: Any,
    message: str,
    *,
    channel: str,
    user_id: str = "",
    output_verifier: Any = None,
    bus: Any = None,
    system: str = "",
    coordinator_snapshot: Optional[dict] = None,
    injected_context: str = "",
    chain_state: Optional[dict] = None,
    min_confidence: float = 0.3,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> VerifiedResult:
    """Convenience: compose_pre + provider.chat + verify_post in one call."""
    # 1. Pre-LLM composition
    pre = await compose_pre(
        message,
        user_id=user_id,
        channel=channel,
        min_confidence=min_confidence,
    )

    effective = message
    if pre.composed and pre.pre_text:
        effective = pre.pre_text + "\n\n" + message

    # 2. LLM call
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": effective})

    try:
        raw_response = await provider.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as e:
        logger.error("[llm_pipeline.wrap_llm_call] provider.chat raised: %s", e)
        raw_response = ""

    # 3. Post-LLM verification + TimeChain commit
    verified = verify_post(
        raw_response,
        channel=channel,
        prompt=message,
        injected_context=injected_context,
        chain_state=chain_state,
        coordinator_snapshot=coordinator_snapshot,
        output_verifier=output_verifier,
        bus=bus,
    )

    # 4. If pre-LLM composition produced a sentence, prepend italic-marked
    #    to the verified output. Matches the existing /chat behavior at
    #    api/chat.py:300 ("*{_self_composed}*\\n\\n{response_text}").
    if pre.composed and pre.pre_text and verified.text:
        verified.text = f"*{pre.pre_text}*\n\n{verified.text}"

    return verified
