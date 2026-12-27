"""api/chat.py — Chat endpoint for the Titan Sovereign Agent."""
from __future__ import annotations

import logging
import os
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from titan_hcl.api import visitors
from titan_hcl.api.auth import verify_privy_token, resolve_maker_pubkey
from titan_hcl.api.maker_presence_session import (
    session_key_from_claims, emit_maker_presence)
from titan_hcl.bus import CHAT_MODE_OWN_WORDS
from titan_hcl.logic.maker_engine import resolve_maker_presence, MakerPresence

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


# ─────────────────────────────────────────────────────────────────────
# verified-Maker presence
# ─────────────────────────────────────────────────────────────────────

def _resolve_chat_user_id(privy_user_id: str, req) -> str:
    """Resolve the turn's user_id, and SAY SO when the body is discarded."""
    resolved = privy_user_id or req.user_id or "anonymous"
    # Conditional on the two ACTUALLY differing, so ordinary traffic stays quiet:
    # a warning on every request becomes noise, and noise gets tuned out — which
    # is how the original silence became invisible.
    if req.user_id and privy_user_id and req.user_id != privy_user_id:
        logger.warning(
            "[chat] request body user_id=%r DISCARDED — the authenticated claim "
            "privy_user_id=%r wins. If this is an internal-key test that depends "
            "on identity, send -H 'X-Titan-User-Id: %s'.",
            req.user_id, privy_user_id, req.user_id)
    return resolved


def _resolve_chat_presence(request: Request, claims: Optional[dict],
                           user_id: str, channel: str) -> MakerPresence:
    """Resolve verified-Maker presence for a chat turn."""
    ch = (channel or "web").strip().lower()
    claimed = (user_id == "maker")
    crypto_verified = False
    if ch in ("web", "chat", "observatory"):
        store = getattr(request.app.state, "maker_presence_sessions", None)
        if store is not None:
            crypto_verified = store.is_verified(session_key_from_claims(claims))
    elif ch == "app":
        is_internal = bool(claims and claims.get("iss") == "titan-internal")
        relayed = request.headers.get("X-Titan-Maker-Verified", "") == "1"
        crypto_verified = is_internal and relayed
    return resolve_maker_presence(ch, claimed_maker=claimed,
                                  crypto_verified=crypto_verified)


def _emit_maker_presence(request: Request, presence: MakerPresence) -> None:
    """Fire the cross-platform maker_bond tap on a cryptographically-verified Maker chat turn. Only verified presence
    emits.
    """
    if not presence.verified:
        return
    emit_maker_presence(request, presence.channel)


# ─────────────────────────────────────────────────────────────────────
# Pydantic models (API contract — unchanged)
# ─────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None


class OVGData(BaseModel):
    """Output Verification Gate result — cryptographic proof of verified output."""
    verified: bool = False
    guard_alert: Optional[str] = None
    guard_message: str = ""
    block_height: int = 0
    merkle_root: str = ""
    signature: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    mode: str
    mood: str
    state_narration: Optional[str] = None
    state_snapshot: Optional[dict] = None
    ovg: Optional[OVGData] = None
    tool_activity: Optional[dict] = None
    # non-null on a NON-verifiable turn (direct/research/IDK). The UI
    # returns it to POST /v6/synthesis/turn_feedback so a user/Maker rating attaches
    # to this turn's stashed decision (the teaching loop). None otherwise.
    reasoning_id: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────
# AgnoProxy resolver
# ─────────────────────────────────────────────────────────────────────

def _voice_must_be_there() -> None:
    """The API is up long before the part of him that talks, and stays when that part is restarted. A question sent
    then is heard by nobody, and whoever asked would wait until the time is up. Busy or unwell is not away: such a
    question is answered later.
    """
    from titan_hcl.core.kernel_rpc import CoreIsNotThere
    from titan_hcl.core.module_state import ModuleStateReaderBank
    from titan_hcl.core.state_registry import resolve_shm_root
    root = resolve_shm_root()
    if not any(root.glob("module_*_state.bin")):
        return                                    # no Titan lives here: this API stands alone
    states = ModuleStateReaderBank()
    now = states.read("agno_worker")
    states.close()
    if now is None or now.state in ("starting", "crashed", "disabled", "stopped") or not _lives(now.pid):
        raise CoreIsNotThere(f"the part that talks is {now.state if now else 'not started'}")


def _lives(pid: int) -> bool:
    return pid <= 0 or os.path.exists(f"/proc/{pid}")


def _get_agno_proxy(request: Request):
    """Resolve the AgnoProxy instance for this request."""
    _voice_must_be_there()
    cached = getattr(request.app.state, "agno_proxy", None)
    if cached is not None:
        return cached

    bridge = getattr(request.app.state, "agno_bridge", None)
    if bridge is not None:
        from titan_hcl.proxies.agno_proxy import AgnoProxy
        proxy = AgnoProxy(bridge=bridge)
        request.app.state.agno_proxy = proxy
        return proxy

    plugin = getattr(request.app.state, "titan_hcl", None)
    if plugin is not None:
        proxies = getattr(plugin, "_proxies", None)
        if isinstance(proxies, dict):
            from_dict = proxies.get("agno")
            if from_dict is not None:
                request.app.state.agno_proxy = from_dict
                return from_dict

    return None


def _counts_as_an_answer(result: dict) -> bool:
    """Whether it uses up one of a visitor's messages of the day: not when it failed, nor when he spoke without his
    language model.
    """
    return int(result.get("status_code", 500)) == 200 and (result.get("body") or {}).get("mode") != CHAT_MODE_OWN_WORDS


def _result_to_response(result: dict) -> JSONResponse:
    """Map AgnoProxy.chat result dict → FastAPI JSONResponse with OVG headers."""
    return JSONResponse(
        status_code=int(result.get("status_code", 500)),
        content=result.get("body") or {"error": "empty body"},
        headers=result.get("extra_headers") or {},
    )


# ─────────────────────────────────────────────────────────────────────
# POST /chat — synchronous chat
# ─────────────────────────────────────────────────────────────────────


def _compute_ip_hash(request: Request) -> str:
    """Presence Memory — hash the client IP at the edge so the RAW IP never leaves this process (never onto the bus,
    never into a store). Titan is behind its OWN nginx → the left-most X-Forwarded-For hop is the real client.
    Same per-Titan salt (api.internal_key) as the agno subprocess → consistent with the did_hash computed there.
    Soft: any failure → '' (no signal).
    """
    try:
        from titan_hcl.params import get_params
        from titan_hcl.utils.identity_hash import (
            client_ip_from_xff, derive_salt, identity_hash,
        )
        salt = derive_salt((get_params("api") or {}).get("internal_key", "") or "")
        ip = client_ip_from_xff(
            request.headers.get("X-Forwarded-For", ""),
            request.client.host if request.client else "")
        return identity_hash(ip, salt)
    except Exception:
        return ""


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request,
               claims: dict = Depends(verify_privy_token)):
    """Send a message to the Titan agent and receive a response."""
    if not req.message or not req.message.strip():
        return JSONResponse(
            status_code=400,
            content={"error": "Message cannot be empty."},
        )

    agno_proxy = _get_agno_proxy(request)
    if agno_proxy is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Chat service unavailable (agno_proxy not installed)."},
        )

    # Resolve user_id from Privy claims, fall back to request body
    privy_user_id = claims.get("sub", "") if claims else ""
    user_id = _resolve_chat_user_id(privy_user_id, req)
    # is_maker is now "verified-Maker present OR asserted"
    # closing the plaintext gap: a real Privy-logged-in Maker (DID ≠ "maker") is
    # recognized via his nonce-signed session marker, not just claims.sub=="maker".
    channel = request.headers.get("X-Titan-Channel", "web")
    presence = _resolve_chat_presence(request, claims, user_id, channel)
    is_maker = presence.is_maker
    visitor = visitors.is_visitor(claims, is_maker)
    if visitor and (refusal := visitors.admit(claims, req.message)):
        return JSONResponse(status_code=refusal[0], content={"error": refusal[1]})
    _emit_maker_presence(request, presence)   # verified turn → maker_bond

    answered = False
    try:
        result = await agno_proxy.chat(
            message=req.message,
            user_id=user_id,
            session_id=visitors.conversation_of(claims, req.session_id or "default"),
            channel=channel,
            is_maker=is_maker,
            claims_sub=privy_user_id,
            ip_hash=_compute_ip_hash(request),
        )
        answered = _counts_as_an_answer(result)
    except Exception as e:
        logger.error("[Chat] agno_proxy.chat raised: %s", e, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": f"Chat pipeline error: {e}"},
        )
    finally:
        if visitor:
            visitors.done(claims, answered)

    if isinstance(result.get("body"), dict) and "session_id" in result["body"]:
        result["body"]["session_id"] = req.session_id or "default"      # the caller's own number, not the one it stands for
    return _result_to_response(result)


# ─────────────────────────────────────────────────────────────────────
# POST /chat/stream — SSE streaming chat
# ─────────────────────────────────────────────────────────────────────

@router.post("/stream")
async def chat_stream(req: ChatRequest, request: Request,
                      claims: dict = Depends(verify_privy_token)):
    """Stream the Titan agent's response via Server-Sent Events."""
    agno_proxy = _get_agno_proxy(request)
    if agno_proxy is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Chat stream service unavailable (agno_proxy not installed)."},
        )

    privy_user_id = claims.get("sub", "") if claims else ""
    user_id = _resolve_chat_user_id(privy_user_id, req)
    session_id = visitors.conversation_of(claims, req.session_id or "default")
    channel = request.headers.get("X-Titan-Channel", "web")
    # verified-Maker presence (see /chat).
    presence = _resolve_chat_presence(request, claims, user_id, channel)
    is_maker = presence.is_maker
    visitor = visitors.is_visitor(claims, is_maker)
    if visitor and (refusal := visitors.admit(claims, req.message)):
        return JSONResponse(status_code=refusal[0], content={"error": refusal[1]})
    _emit_maker_presence(request, presence)

    async def _sse_relay():
        """SSE relay over CHAT_STREAM_CHUNK payloads."""
        import json as _json
        answered = False
        try:
            async for payload in agno_proxy.chat_stream(
                message=req.message,
                user_id=user_id,
                session_id=session_id,
                channel=channel,
                is_maker=is_maker,
                claims_sub=privy_user_id,
                ip_hash=_compute_ip_hash(request),
            ):
                if not isinstance(payload, dict):
                    continue
                err = payload.get("error")
                if err:
                    yield f"event: error\ndata: {_json.dumps({'error': err, 'detail': payload.get('detail', '')})}\n\n"
                    break
                phase = payload.get("phase")
                if phase:
                    yield (f"event: progress\ndata: "
                           f"{_json.dumps({'phase': phase, 'detail': payload.get('detail', '')})}\n\n")
                    continue
                chunk_text = payload.get("chunk", "")
                if chunk_text:
                    answered = True
                    yield f"data: {_json.dumps({'chunk': chunk_text})}\n\n"
                ovg_headers = payload.get("ovg_headers") or {}
                if ovg_headers:
                    yield f"event: ovg-headers\ndata: {_json.dumps(ovg_headers)}\n\n"
                if payload.get("done"):
                    meta = {}
                    _rid = payload.get("reasoning_id")
                    if _rid:
                        meta["reasoning_id"] = _rid
                    _mode = payload.get("mode")
                    if _mode:
                        meta["mode"] = _mode
                    answered = answered and _mode != CHAT_MODE_OWN_WORDS
                    if meta:
                        yield f"event: meta\ndata: {_json.dumps(meta)}\n\n"
                    break
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error("[ChatStream] relay error: %s", e, exc_info=True)
            yield f"event: error\ndata: {{\"error\": \"relay\", \"detail\": {repr(str(e))}}}\n\n"
        finally:
            if visitor:
                visitors.done(claims, answered)

    return StreamingResponse(
        _sse_relay(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}      # no-transform: the site would compress, and hold back, the stream,
    )


@router.get("/limit")
async def chat_limit(request: Request):
    """How many messages a visitor has a day, and how many this one has left. Without a login: only the rule."""
    claims, is_maker = None, False
    if request.headers.get("Authorization"):
        claims = await verify_privy_token(request)
        is_maker = _resolve_chat_presence(request, claims, claims.get("sub", ""), "web").is_maker
    return visitors.limit(claims, is_maker)



class VerifyPresenceRequest(BaseModel):
    nonce: str
    signature: str   # Base58 Ed25519 signature of the nonce by the Maker wallet


@router.post("/maker/presence-nonce")
async def maker_presence_nonce(request: Request,
                               claims: dict = Depends(verify_privy_token)):
    """Issue a single-use, short-lived signing challenge bound to this Privy session. The MakerPanel signs the
    returned `nonce` verbatim and POSTs it to /chat/maker/verify-presence. Any logged-in user may request a nonce;
    only a signature from the real maker_pubkey mints a marker (the proof, not the ask, is what gates the bond).
    """
    store = getattr(request.app.state, "maker_presence_sessions", None)
    if store is None:
        return JSONResponse(status_code=503,
                            content={"error": "presence store unavailable"})
    session_key = session_key_from_claims(claims)
    if not session_key:
        return JSONResponse(status_code=401,
                            content={"error": "unauthenticated"})
    nonce = store.issue_nonce(session_key)
    return JSONResponse(status_code=200, content={"nonce": nonce})


@router.post("/maker/verify-presence")
async def maker_verify_presence(req: VerifyPresenceRequest, request: Request,
                                claims: dict = Depends(verify_privy_token)):
    """Verify the Maker's wallet signature over the issued nonce and, on success, mint a verified-Maker session
    marker. Returns {verified: bool}. Honest-fail (verified=False) on any bad nonce/signature — no marker, no
    bond.
    """
    store = getattr(request.app.state, "maker_presence_sessions", None)
    if store is None:
        return JSONResponse(status_code=503,
                            content={"error": "presence store unavailable"})
    session_key = session_key_from_claims(claims)
    if not session_key:
        return JSONResponse(status_code=401,
                            content={"error": "unauthenticated"})
    maker_pubkey = resolve_maker_pubkey(request)
    if not maker_pubkey:
        return JSONResponse(status_code=503,
                            content={"error": "maker_pubkey unavailable"})
    verified = store.verify_and_mint(
        session_key, req.nonce, req.signature, maker_pubkey)
    return JSONResponse(status_code=200, content={"verified": bool(verified)})
