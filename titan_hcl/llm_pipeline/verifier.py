"""titan_hcl.llm_pipeline.verifier — OutputVerifierFacade."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from . import state_gather

logger = logging.getLogger(__name__)


class VerifiedResult:
    """Result of verify_post() — caller uses this to assemble final response."""

    __slots__ = (
        "text", "passed", "blocked", "soft_alert", "violation_type",
        "violations", "signature", "merkle_root", "block_height",
        "ovg_data", "timechain_committed", "raw_result",
        "sign_task",
    )

    def __init__(
        self,
        text: str,
        *,
        passed: bool = False,
        blocked: bool = False,
        soft_alert: Optional[str] = None,
        violation_type: Optional[str] = None,
        violations: Optional[list] = None,
        signature: Optional[str] = None,
        merkle_root: Optional[str] = None,
        block_height: int = 0,
        ovg_data: Optional[dict] = None,
        timechain_committed: bool = False,
        raw_result: Optional[Any] = None,
        sign_task: Optional[Any] = None,
    ):
        self.text = text
        self.passed = passed
        self.blocked = blocked
        self.soft_alert = soft_alert
        self.violation_type = violation_type
        self.violations = violations or []
        self.signature = signature
        self.merkle_root = merkle_root
        self.block_height = block_height
        self.ovg_data = ovg_data or {}
        self.timechain_committed = timechain_committed
        self.raw_result = raw_result
        self.sign_task = sign_task

    @classmethod
    def unverified(cls, text: str) -> "VerifiedResult":
        """Return-as-is when verifier is unavailable. Logs a WARN-class event."""
        return cls(text=text, passed=False, blocked=False)


def _build_ovg_data(ovg_result: Any) -> dict[str, Any]:
    """Construct the ChatResponse.ovg dict from an OVGResult."""
    return {
        "verified": bool(getattr(ovg_result, "passed", False)),
        "guard_alert": getattr(ovg_result, "guard_alert", None),
        "guard_message": getattr(ovg_result, "guard_message", "") or "",
        "block_height": int(getattr(ovg_result, "block_height", 0) or 0),
        "merkle_root": getattr(ovg_result, "merkle_root", "") or "",
        "signature": getattr(ovg_result, "signature", None),
    }


def verify_post(
    text: str,
    *,
    channel: str,
    prompt: str = "",
    injected_context: str = "",
    chain_state: Optional[dict] = None,
    coordinator_snapshot: Optional[dict] = None,
    output_verifier: Any = None,
    bus: Any = None,
    publish_timechain: bool = True,
    append_guard_on_pass: bool = True,
    src_for_timechain: str = "ovg",
    user_id: str = "",
    chat_id: str = "",
    turn_index: int = 0,
    topic_tags: Optional[list] = None,
    tool_calls: Optional[list] = None,
    neuromods: Optional[dict] = None,
    embedding_hash: str = "",
    importance: float = 0.5,
    # Synthesis Decision Authority P3 — the ONE per-reply sovereignty score
    # S = 0.7·E + 0.3·V, anchored on the reply's conversation-fork TX. Default
    # 0.0 (non-chat callers + honest "no substrate" reading).
    sovereignty: float = 0.0,
) -> VerifiedResult:
    """Verify, sign, and TimeChain-commit an LLM response."""
    if not text:
        return VerifiedResult.unverified("")

    if output_verifier is None:
        logger.debug(
            "[llm_pipeline.verify_post] no output_verifier supplied — "
            "returning text unverified (channel=%s)", channel,
        )
        return VerifiedResult.unverified(text)

    # 1. Assemble chain_state
    final_chain_state = state_gather.gather_chain_state(
        coordinator_snapshot=coordinator_snapshot,
        override=chain_state,
    )

    # 2. Call OVG verify_and_sign (sync entry point — proxy handles async
    #    work-RPC underneath; OutputVerifierProxy is the live wrapper).
    try:
        ovg_result = output_verifier.verify_and_sign(
            output_text=text,
            channel=channel,
            injected_context=injected_context,
            prompt_text=prompt,
            chain_state=final_chain_state,
        )
    except Exception as e:
        logger.warning(
            "[llm_pipeline.verify_post] verify_and_sign raised: %s", e
        )
        return VerifiedResult.unverified(text)

    # 3. Compose final text (verified-with-guard / blocked / soft-alert)
    passed = bool(getattr(ovg_result, "passed", False))
    guard_message = getattr(ovg_result, "guard_message", "") or ""
    guard_alert = getattr(ovg_result, "guard_alert", None)
    violations = getattr(ovg_result, "violations", []) or []
    violation_type = getattr(ovg_result, "violation_type", None)
    signature = getattr(ovg_result, "signature", None)
    merkle_root = getattr(ovg_result, "merkle_root", "") or ""
    block_height = int(getattr(ovg_result, "block_height", 0) or 0)

    if not passed:
        logger.warning(
            "[llm_pipeline.verify_post:%s] BLOCKED (%s): %s",
            channel, violation_type, violations[:2],
        )
        # Blocked path ALWAYS replaces with guard_message — sovereignty
        # enforcement is non-negotiable regardless of append_guard_on_pass.
        final_text = guard_message
    elif guard_alert:
        logger.info(
            "[llm_pipeline.verify_post:%s] Soft alert: %s",
            channel, guard_alert,
        )
        if append_guard_on_pass:
            final_text = text.rstrip() + "\n\n" + guard_message
        else:
            # X-post path — caller decides whether to drop on soft alert;
            # we surface the alert via VerifiedResult.soft_alert but keep
            # text clean for downstream publishing.
            final_text = text
    else:
        logger.info(
            "[llm_pipeline.verify_post:%s] Verified + signed (sig=%s)",
            channel, signature[:16] if signature else "none",
        )
        if append_guard_on_pass:
            final_text = text.rstrip() + "\n\n" + guard_message
        else:
            # X-post / external-publish path — return raw verified text
            # (no footer in the tweet body; signature still attached via
            # ovg_data for the caller to log / audit / use).
            final_text = text

    # 4. Build + publish TimeChain commit
    committed = False
    if publish_timechain and bus is not None:
        try:
            tc_payload = output_verifier.build_timechain_payload(
                ovg_result, prompt_text=prompt,
                user_id=user_id, chat_id=chat_id, turn_index=turn_index,
                topic_tags=topic_tags,
                tool_calls=tool_calls, neuromods=neuromods,
                embedding_hash=embedding_hash, importance=importance,
                sovereignty=sovereignty,
            )
            if tc_payload:
                from titan_hcl.bus import TIMECHAIN_COMMIT, make_msg
                bus.publish(
                    make_msg(
                        TIMECHAIN_COMMIT, src_for_timechain, "timechain",
                        tc_payload,
                    )
                )
                committed = True
        except Exception as e:
            logger.warning(
                "[llm_pipeline.verify_post] TimeChain commit failed: %s", e
            )

    return VerifiedResult(
        text=final_text,
        passed=passed,
        blocked=not passed,
        soft_alert=guard_alert,
        violation_type=violation_type,
        violations=violations,
        signature=signature,
        merkle_root=merkle_root,
        block_height=block_height,
        ovg_data=_build_ovg_data(ovg_result),
        timechain_committed=committed,
        raw_result=ovg_result,
    )


# ═══════════════════════════════════════════════════════════════════════
# async verify_post with safety/sign split
# ═══════════════════════════════════════════════════════════════════════

async def verify_post_async(
    text: str,
    *,
    channel: str,
    prompt: str = "",
    injected_context: str = "",
    chain_state: Optional[dict] = None,
    coordinator_snapshot: Optional[dict] = None,
    output_verifier: Any = None,
    bus: Any = None,
    publish_timechain: bool = True,
    append_guard_on_pass: bool = True,
    src_for_timechain: str = "ovg",
    concurrent_sign: bool = True,
    user_id: str = "",
    chat_id: str = "",
    turn_index: int = 0,
    topic_tags: Optional[list] = None,
    # arch normative content carry.
    # verify_post() docstring; sync + async paths share the kwarg shape.
    tool_calls: Optional[list] = None,
    neuromods: Optional[dict] = None,
    embedding_hash: str = "",
    importance: float = 0.5,
    # Synthesis Decision Authority P3 — per-reply S = 0.7·E + 0.3·V (see
    # verify_post() docstring). Threaded verbatim to build_timechain_payload.
    sovereignty: float = 0.0,
) -> VerifiedResult:
    """Async verify_post with split safety / signing."""
    if not text:
        return VerifiedResult.unverified("")

    if output_verifier is None:
        logger.debug(
            "[llm_pipeline.verify_post_async] no output_verifier supplied — "
            "returning text unverified (channel=%s)", channel,
        )
        return VerifiedResult.unverified(text)

    # 1. Assemble chain_state (same as sync path)
    final_chain_state = state_gather.gather_chain_state(
        coordinator_snapshot=coordinator_snapshot,
        override=chain_state,
    )

    # 2.: verify_safety (blocking)
    has_async_safety = hasattr(output_verifier, "verify_safety_async")
    try:
        if has_async_safety:
            safety = await output_verifier.verify_safety_async(
                output_text=text,
                channel=channel,
                injected_context=injected_context,
                prompt_text=prompt,
                chain_state=final_chain_state,
            )
        else:
            # Local OutputVerifier instance — has sync verify_safety
            safety = output_verifier.verify_safety(
                output_text=text,
                channel=channel,
                injected_context=injected_context,
                prompt_text=prompt,
                chain_state=final_chain_state,
            )
    except Exception as e:
        logger.warning(
            "[llm_pipeline.verify_post_async] verify_safety raised: %s", e
        )
        return VerifiedResult.unverified(text)

    passed = bool(getattr(safety, "passed", False))
    guard_message = getattr(safety, "guard_message", "") or ""
    guard_alert = getattr(safety, "guard_alert", None)
    violations = getattr(safety, "violations", []) or []
    violation_type = getattr(safety, "violation_type", None)
    safety_verdict_token = getattr(safety, "safety_verdict_token", "")
    verdict_ts = getattr(safety, "verdict_ts", 0.0)

    # 3. Compose final text (verified-with-guard / blocked / soft-alert)
    if not passed:
        logger.warning(
            "[llm_pipeline.verify_post_async:%s] BLOCKED (%s): %s",
            channel, violation_type, violations[:2],
        )
        # Blocked path NEVER signs (no token issued either). Build
        # an unsigned ovg_data with verified=false so the caller surfaces
        # the violation cleanly.
        return VerifiedResult(
            text=guard_message,
            passed=False,
            blocked=True,
            soft_alert=guard_alert,
            violation_type=violation_type,
            violations=violations,
            signature=None,
            ovg_data={
                "verified": False,
                "guard_alert": guard_alert,
                "guard_message": guard_message,
                "block_height": 0,
                "merkle_root": "",
                "signature": None,
            },
            timechain_committed=False,
            raw_result=safety,
        )

    # 4.: sign_and_commit — concurrent OR inline
    has_async_sign = hasattr(output_verifier, "sign_and_commit_async")

    async def _sign_coroutine():
        try:
            if has_async_sign:
                return await output_verifier.sign_and_commit_async(
                    output_text=text,
                    channel=channel,
                    prompt_text=prompt,
                    chain_state=final_chain_state,
                    safety_verdict_token=safety_verdict_token,
                    verdict_ts=verdict_ts,
                )
            else:
                return output_verifier.sign_and_commit(
                    output_text=text,
                    channel=channel,
                    prompt_text=prompt,
                    chain_state=final_chain_state,
                    safety_verdict_token=safety_verdict_token,
                    verdict_ts=verdict_ts,
                )
        except Exception as e:
            logger.warning(
                "[llm_pipeline.verify_post_async] sign_and_commit raised: %s",
                e)
            return None

    # Build user-visible text now (safety PASSED) — does not wait for sign
    if guard_alert:
        logger.info(
            "[llm_pipeline.verify_post_async:%s] Soft alert: %s",
            channel, guard_alert)
        final_text = (text.rstrip() + "\n\n" + guard_message
                      if append_guard_on_pass else text)
    else:
        final_text = (text.rstrip() + "\n\n" + guard_message
                      if append_guard_on_pass else text)

    if concurrent_sign:
        # Spawn signing as a Task — caller awaits or fires-and-forgets
        sign_task = asyncio.create_task(
            _sign_and_attach(
                _sign_coroutine(),
                output_verifier=output_verifier,
                safety_result=safety,
                prompt=prompt,
                bus=bus,
                publish_timechain=publish_timechain,
                src_for_timechain=src_for_timechain,
                user_id=user_id,
                chat_id=chat_id,
                turn_index=turn_index,
                topic_tags=topic_tags,
                tool_calls=tool_calls,
                neuromods=neuromods,
                embedding_hash=embedding_hash,
                importance=importance,
                sovereignty=sovereignty,
            )
        )
        return VerifiedResult(
            text=final_text,
            passed=True,
            blocked=False,
            soft_alert=guard_alert,
            violation_type=violation_type,
            violations=violations,
            signature=None,            # filled when task resolves
            merkle_root="",
            block_height=0,
            ovg_data={
                "verified": True,
                "guard_alert": guard_alert,
                "guard_message": guard_message,
                "block_height": 0,
                "merkle_root": "",
                "signature": None,
            },
            timechain_committed=False,  # filled when task resolves
            raw_result=safety,
            sign_task=sign_task,
        )

    # Inline sign (legacy semantics — caller waits)
    signed = await _sign_coroutine()
    return _assemble_signed_result(
        final_text, safety, signed, output_verifier, prompt, bus,
        publish_timechain, src_for_timechain,
        guard_alert, violations, violation_type, append_guard_on_pass,
        user_id=user_id, chat_id=chat_id, turn_index=turn_index,
        topic_tags=topic_tags,
        tool_calls=tool_calls, neuromods=neuromods,
        embedding_hash=embedding_hash, importance=importance,
        sovereignty=sovereignty,
    )


async def _sign_and_attach(sign_coro, *, output_verifier, safety_result,
                           prompt: str, bus: Any, publish_timechain: bool,
                           src_for_timechain: str,
                           user_id: str = "", chat_id: str = "",
                           turn_index: int = 0,
                           topic_tags: Optional[list] = None,
                           tool_calls: Optional[list] = None,
                           neuromods: Optional[dict] = None,
                           embedding_hash: str = "",
                           importance: float = 0.5,
                           sovereignty: float = 0.0):
    """Run the sign coroutine and publish TimeChain commit. Returns the SignedResult (or None on failure)."""
    signed = await sign_coro
    if signed is None or not getattr(signed, "signed", False):
        return signed

    # TimeChain publish
    if publish_timechain and bus is not None:
        try:
            # Reconstruct OVGResult-shaped object for build_timechain_payload
            from titan_hcl.logic.output_verifier import OVGResult
            ovg_compat = OVGResult(
                passed=True,
                output_text=safety_result.output_text,
                signature=signed.signature,
                block_height=signed.block_height,
                merkle_root=signed.merkle_root,
                genesis_hash=signed.genesis_hash,
                checks=safety_result.checks,
                violations=safety_result.violations,
                violation_type=safety_result.violation_type,
                channel=safety_result.channel,
                timestamp=signed.timestamp,
                guard_alert=safety_result.guard_alert,
                guard_message=safety_result.guard_message,
            )
            tc_payload = output_verifier.build_timechain_payload(
                ovg_compat, prompt_text=prompt,
                user_id=user_id, chat_id=chat_id, turn_index=turn_index,
                topic_tags=topic_tags,
                tool_calls=tool_calls, neuromods=neuromods,
                embedding_hash=embedding_hash, importance=importance,
                sovereignty=sovereignty)
            if tc_payload:
                from titan_hcl.bus import TIMECHAIN_COMMIT, make_msg
                bus.publish(
                    make_msg(TIMECHAIN_COMMIT, src_for_timechain, "timechain",
                             tc_payload))
        except Exception as e:
            logger.warning(
                "[llm_pipeline.verify_post_async] TimeChain commit failed: %s",
                e)
    return signed


def _assemble_signed_result(final_text: str, safety, signed,
                            output_verifier, prompt: str, bus: Any,
                            publish_timechain: bool, src_for_timechain: str,
                            guard_alert, violations, violation_type: str,
                            append_guard_on_pass: bool,
                            *,
                            user_id: str = "", chat_id: str = "",
                            turn_index: int = 0,
                            topic_tags: Optional[list] = None,
                            tool_calls: Optional[list] = None,
                            neuromods: Optional[dict] = None,
                            embedding_hash: str = "",
                            importance: float = 0.5,
                            sovereignty: float = 0.0) -> VerifiedResult:
    """For concurrent_sign=False legacy path — assemble final result inline."""
    signature = getattr(signed, "signature", None) if signed else None
    merkle_root = getattr(signed, "merkle_root", "") if signed else ""
    block_height = int(getattr(signed, "block_height", 0) or 0) if signed else 0
    committed = False
    if publish_timechain and bus is not None and signed and signed.signed:
        try:
            from titan_hcl.logic.output_verifier import OVGResult
            ovg_compat = OVGResult(
                passed=True, output_text=safety.output_text,
                signature=signature, block_height=block_height,
                merkle_root=merkle_root,
                genesis_hash=getattr(signed, "genesis_hash", ""),
                checks=safety.checks, violations=safety.violations,
                violation_type=safety.violation_type,
                channel=safety.channel, timestamp=signed.timestamp,
                guard_alert=safety.guard_alert,
                guard_message=safety.guard_message,
            )
            tc_payload = output_verifier.build_timechain_payload(
                ovg_compat, prompt_text=prompt,
                user_id=user_id, chat_id=chat_id, turn_index=turn_index,
                topic_tags=topic_tags,
                tool_calls=tool_calls, neuromods=neuromods,
                embedding_hash=embedding_hash, importance=importance,
                sovereignty=sovereignty)
            if tc_payload:
                from titan_hcl.bus import TIMECHAIN_COMMIT, make_msg
                bus.publish(
                    make_msg(TIMECHAIN_COMMIT, src_for_timechain, "timechain",
                             tc_payload))
                committed = True
        except Exception as e:
            logger.warning(
                "[llm_pipeline.verify_post_async/inline] TimeChain commit "
                "failed: %s", e)

    return VerifiedResult(
        text=final_text, passed=True, blocked=False,
        soft_alert=guard_alert,
        violation_type=violation_type, violations=violations,
        signature=signature, merkle_root=merkle_root,
        block_height=block_height,
        ovg_data={
            "verified": True,
            "guard_alert": guard_alert,
            "guard_message": safety.guard_message,
            "block_height": block_height,
            "merkle_root": merkle_root,
            "signature": signature,
        },
        timechain_committed=committed,
        raw_result=signed if signed else safety,
    )
