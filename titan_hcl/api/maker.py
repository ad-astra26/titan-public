"""api/maker.py Authenticated Maker Console — secured by Ed25519 signature verification."""
import asyncio
import base64
import logging
import time

from fastapi import APIRouter, Request, Depends

from .auth import verify_maker_auth
from titan_hcl import bus
from titan_hcl.core.kernel_rpc import ask
from titan_hcl.logic.what_came import keep, kind_of
from titan_hcl.params import load_titan_params

logger = logging.getLogger(__name__)

MOST_CODED = 28_000_000        # 20 MB as base64

router = APIRouter(prefix="/maker", tags=["Maker Console"], dependencies=[Depends(verify_maker_auth)])


def _get_plugin(request: Request):
    return request.app.state.titan_hcl


def _ok(data: dict):
    return {"status": "ok", "data": data}


# ---------------------------------------------------------------------------
# POST /maker/directive — Submit New Prime Directive
# ---------------------------------------------------------------------------
@router.post("/directive")
async def submit_directive(request: Request):
    """Submit a new Prime Directive update. Requires Ed25519 signature. Calls soul.evolve_soul() with the payload."""
    titan_state = _get_plugin(request)
    plugin = titan_state  # backward-compat alias for Category C callsites
    body = await request.json()

    memo_data = body.get("memo_data", "")
    memo_signature = body.get("memo_signature", "")

    if not memo_data:
        return {"status": "error", "detail": "memo_data is required."}

    try:
        result = await ask(titan_state.commands.evolve_soul, memo_data, memo_signature)

        # Emit event for WebSocket subscribers
        if hasattr(plugin, "event_bus"):
            await ask(plugin.event_bus.emit, "directive_update", {
                "memo_data": memo_data[:200],
                "result": result,
                "new_gen": titan_state.soul.current_gen,
            })

        logger.info("[Maker] Directive submitted: %s → %s", memo_data[:50], result)
        return _ok({"result": result, "soul_gen": titan_state.soul.current_gen})

    except Exception as e:
        logger.error("[Maker] Directive submission failed: %s", e)
        return {"status": "error", "detail": str(e)}


# ---------------------------------------------------------------------------
# POST /maker/divine-inspiration — Manual DI Trigger
# ---------------------------------------------------------------------------
@router.post("/divine-inspiration")
async def trigger_divine_inspiration(request: Request):
    """Manually trigger Divine Inspiration via API (bypasses on-chain memo). Forces the MoodEngine into ZEN state
    (1.0).
    """
    titan_state = _get_plugin(request)
    plugin = titan_state  # backward-compat alias for Category C callsites
    try:
        titan_state.mood_engine.force_zen()

        if hasattr(plugin, "event_bus"):
            await ask(plugin.event_bus.emit, "divine_inspiration", {
                "source": "maker_api",
                "mood_before": titan_state.mood_engine.previous_mood,
            })

        logger.info("[Maker] Divine Inspiration triggered via API.")
        return _ok({"result": "ZEN state activated.", "mood": 1.0})

    except Exception as e:
        return {"status": "error", "detail": str(e)}


# ---------------------------------------------------------------------------
# POST /maker/world-answered — somebody brings him a picture or a sound
# ---------------------------------------------------------------------------
@router.post("/world-answered")
async def world_answered(request: Request):
    """A work of somebody else for his eye or ear."""
    body = await request.json()
    who, ending, coded = str(body.get("who") or "").strip()[:80], f".{str(body.get('ending') or '').lower()}", str(body.get("file") or "")
    if not who or kind_of(ending) is None:
        return {"status": "error", "detail": "who and the ending of a picture or a sound are required."}
    try:
        work = base64.b64decode(coded, validate=True) if len(coded) <= MOST_CODED else b""
    except ValueError:
        work = b""
    if not work:
        return {"status": "error", "detail": "file must be base64, not empty, and 20 MB at most."}
    at = time.time()
    file = await asyncio.to_thread(keep, work, ending, who, at)
    answers = {k: body[k] for k in ("drive", "wish", "to_work") if body.get(k)}
    if not request.app.state.titan_state.commands.publish(bus.WORLD_ANSWERED, "outer_interface_worker", {"who": who, "file": file, "ts": at, **answers}):
        return {"status": "error", "detail": "It is kept, but he could not be told."}
    return _ok({"file": file})


# ---------------------------------------------------------------------------
# POST /maker/ask-for-work — somebody asks him for a picture or a sound
# ---------------------------------------------------------------------------
@router.post("/ask-for-work")
async def ask_for_work(request: Request):
    """He makes it the way he makes his own: from what he feels now, in the style he chooses. Nobody pays him for it,
    and nobody gives it a mark.
    """
    body = await request.json()
    who, helper = str(body.get("who") or "").strip()[:80], {"picture": "art_generate", "sound": "audio_generate"}.get(body.get("kind"))
    if not who or helper is None:
        return {"status": "error", "detail": "who, and picture or sound as the kind, are required."}
    wish = time.time()
    if not request.app.state.titan_state.commands.publish(bus.OUTER_DISPATCH, "all", {
            "signals": [{"system": "ART" if helper == "art_generate" else "MUSIC", "urgency": 0.0, "helpers": [helper], "wish": wish, "asked_by": who}],
            "ts": wish, "source": "somebody_asked"}):
        return {"status": "error", "detail": "He could not be asked."}
    return _ok({"wish": wish})


# ---------------------------------------------------------------------------
# POST /maker/inject-memory — Direct Memory Injection
# ---------------------------------------------------------------------------
@router.post("/inject-memory")
async def inject_memory(request: Request):
    """Direct Memory Injection — bypass the research/mempool pipeline and place a high-weight memory directly into
    the Titan's persistent Cognee graph.
    """
    titan_state = _get_plugin(request)
    plugin = titan_state  # backward-compat alias for Category C callsites
    body = await request.json()

    text = body.get("text", "").strip()
    weight = float(body.get("weight", 5.0))
    source = str(body.get("source") or "maker").strip()

    if not text:
        return {"status": "error", "detail": "text is required."}

    if weight < 1.0 or weight > 10.0:
        return {"status": "error", "detail": "weight must be between 1.0 and 10.0."}

    try:
        result = await ask(titan_state.memory.inject_memory, text, source=source, weight=weight)

        # Emit event for WebSocket subscribers
        if hasattr(plugin, "event_bus"):
            await ask(plugin.event_bus.emit, "memory_injection", {
                "source": "maker_api",
                "text_preview": text[:100],
                "node_id": result["node_id"],
                "weight": result["weight"],
            })

        logger.info("[Maker] Memory injected: '%s' (weight=%.1f)", text[:50], weight)
        return _ok(result)

    except Exception as e:
        logger.error("[Maker] Memory injection failed: %s", e)
        return {"status": "error", "detail": str(e)}


# ---------------------------------------------------------------------------
# POST /maker/x-force-post — Force an X post even on ungrounded topics
# ---------------------------------------------------------------------------
@router.post("/x-force-post")
async def x_force_post(request: Request):
    """Maker override for the grounded-only X gate (Q4)."""
    titan_state = _get_plugin(request)
    plugin = titan_state  # backward-compat alias for Category C callsites
    body = await request.json()

    topic = str(body.get("topic", "")).strip()
    text_hint = str(body.get("text_hint", "")).strip()
    catalyst_type = str(body.get("catalyst_type", "maker_force")).strip() \
                    or "maker_force"

    if not topic:
        return {"status": "error", "detail": "topic is required."}

    bus = getattr(plugin, "bus", None)
    if bus is None:
        return {"status": "error", "detail": "plugin bus unavailable"}

    try:
        from titan_hcl.bus import make_msg, X_FORCE_POST
        bus.publish(make_msg(
            X_FORCE_POST, "maker_api", "social_worker", {
                "topic": topic,
                "text_hint": text_hint,
                "catalyst_type": catalyst_type,
            }))
        logger.info("[Maker] X_FORCE_POST queued: topic=%r type=%s "
                    "text_hint=%d chars", topic, catalyst_type, len(text_hint))
        return _ok({"queued": True, "topic": topic,
                    "catalyst_type": catalyst_type})
    except Exception as e:
        logger.error("[Maker] X force-post queue failed: %s", e)
        return {"status": "error", "detail": str(e)}


# ---------------------------------------------------------------------------
# POST /maker/resurrect — Trigger Resurrection from Limbo State
# ---------------------------------------------------------------------------
@router.post("/resurrect")
async def trigger_resurrection(request: Request):
    """Accepts a Maker Shard 1 envelope and triggers the full Resurrection Protocol. Only functional when the Titan
    is in Limbo State (no keypair available).
    """
    titan_state = _get_plugin(request)
    plugin = titan_state  # backward-compat alias for Category C callsites

    if not bool(getattr(plugin, "_limbo_mode", False)):
        return {"status": "error", "detail": "Titan is not in Limbo State. Resurrection not needed."}
    body = await request.json()

    shard1_envelope = body.get("shard1_envelope", "").strip()
    skip_onchain = body.get("skip_onchain", False)

    if not shard1_envelope:
        return {"status": "error", "detail": "shard1_envelope is required."}

    try:
        import subprocess
        import sys
        import os

        # Build resurrection command
        script_path = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "resurrection.py")
        script_path = os.path.normpath(script_path)

        cmd = [
            sys.executable, script_path,
            "--shard1", shard1_envelope,
        ]
        if skip_onchain:
            cmd.append("--skip-onchain")

        logger.info("[Maker] Launching Resurrection Protocol...")

        import asyncio
        result = await asyncio.to_thread(
            subprocess.run,
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode == 0:
            logger.info("[Maker] Resurrection Protocol completed successfully.")

            try:
                import time as _time
                bus_inst = getattr(plugin, "bus", None)
                if bus_inst is not None:
                    from titan_hcl.bus import (
                        SOVEREIGNTY_INCREMENT_GREAT_CYCLE,
                        make_msg,
                    )
                    bus_inst.publish(make_msg(
                        SOVEREIGNTY_INCREMENT_GREAT_CYCLE, "maker_api",
                        "sovereignty",
                        {"ts": _time.time(), "source": "resurrection"},
                    ))
                    logger.info(
                        "[Maker] SOVEREIGNTY_INCREMENT_GREAT_CYCLE emitted "
                        "(sovereignty_worker increments + persists JSON)")
                else:
                    logger.warning(
                        "[Maker] plugin.bus unavailable — "
                        "SOVEREIGNTY_INCREMENT_GREAT_CYCLE not emitted")
            except Exception as _sgce:
                logger.warning(
                    "[Maker] SOVEREIGNTY_INCREMENT_GREAT_CYCLE emit failed: %s",
                    _sgce)

            # Emit event
            if hasattr(plugin, "event_bus"):
                await ask(plugin.event_bus.emit, "resurrection", {
                    "status": "complete",
                    "output": result.stdout[-500:] if result.stdout else "",
                })

            return _ok({
                "result": "Resurrection complete. Restart the Titan to boot with restored identity.",
                "output": result.stdout[-1000:] if result.stdout else "",
            })
        else:
            logger.error("[Maker] Resurrection failed: %s", result.stderr)
            return {
                "status": "error",
                "detail": "Resurrection failed.",
                "stderr": result.stderr[-1000:] if result.stderr else "",
            }

    except subprocess.TimeoutExpired:
        return {"status": "error", "detail": "Resurrection timed out after 120 seconds."}
    except Exception as e:
        logger.error("[Maker] Resurrection error: %s", e)
        return {"status": "error", "detail": str(e)}


# ---------------------------------------------------------------------------
# POST /maker/verify-cluster — Knowledge Cluster Priority Boost
# ---------------------------------------------------------------------------
@router.post("/verify-cluster")
async def verify_cluster(request: Request):
    """The Maker "gardens" the Titan's mind by verifying a knowledge cluster. Sends a priority boost signal to the
    gatekeeper — memories in the verified cluster get a weight boost during the next meditation epoch.
    """
    titan_state = _get_plugin(request)
    plugin = titan_state  # backward-compat alias for Category C callsites
    body = await request.json()

    cluster_name = body.get("cluster_name", "").strip()
    priority_boost = float(body.get("priority_boost", 1.5))

    if not cluster_name:
        return {"status": "error", "detail": "cluster_name is required."}

    if priority_boost < 1.0 or priority_boost > 3.0:
        return {"status": "error", "detail": "priority_boost must be between 1.0 and 3.0."}

    try:
        # Apply boost to memories matching the cluster
        boosted_count = 0
        if titan_state.memory:
            from ..api.dashboard import _TOPIC_KEYWORDS
            keywords = _TOPIC_KEYWORDS.get(cluster_name)
            if keywords is None:
                return {"status": "error", "detail": f"Unknown cluster: {cluster_name}"}

            for node_id, v in titan_state.memory._node_store.items():
                if v.get("type") != "MemoryNode" or v.get("status") != "persistent":
                    continue
                content = f"{v.get('user_prompt', '')} {v.get('agent_response', '')}".lower()
                words = set(content.split())
                if len(words & keywords) > 0:
                    current_weight = v.get("effective_weight", 1.0)
                    v["effective_weight"] = min(current_weight * priority_boost, 10.0)
                    boosted_count += 1

        # Emit event for WebSocket subscribers
        if hasattr(plugin, "event_bus"):
            await ask(plugin.event_bus.emit, "cluster_verified", {
                "cluster": cluster_name,
                "priority_boost": priority_boost,
                "memories_boosted": boosted_count,
                "source": "maker_api",
            })

        # Log to observatory DB
        obs_db = getattr(plugin, "_observatory_db", None)
        if obs_db:
            obs_db.record_event("cluster_verified", f"Maker verified: {cluster_name}", {
                "cluster": cluster_name,
                "boost": priority_boost,
                "count": boosted_count,
            })

        logger.info(
            "[Maker] Cluster verified: %s (boost=%.1fx, %d memories)",
            cluster_name, priority_boost, boosted_count,
        )
        return _ok({
            "cluster": cluster_name,
            "priority_boost": priority_boost,
            "memories_boosted": boosted_count,
        })

    except Exception as e:
        logger.error("[Maker] Cluster verification failed: %s", e)
        return {"status": "error", "detail": str(e)}


# ---------------------------------------------------------------------------
# GET /maker/audit — Full Sovereignty Audit
# ---------------------------------------------------------------------------
@router.get("/audit")
async def get_audit(request: Request):
    """Full sovereignty audit: gatekeeper stats, research usage, guardian blocks, RL buffer size, memory health."""
    titan_state = _get_plugin(request)
    plugin = titan_state  # backward-compat alias for Category C callsites
    try:
        # RL buffer stats
        buffer_size = 0
        try:
            buffer_size = len([]) if [] else 0
        except Exception:
            pass

        # Memory health
        persistent = titan_state.memory.get_persistent_count()
        mempool = await ask(titan_state.memory.fetch_mempool)
        metrics = await ask(titan_state.memory.fetch_social_metrics)

        # Growth metrics
        learning = await ask(titan_state.metabolism.get_learning_velocity)
        social = await ask(titan_state.metabolism.get_social_density)
        health = await ask(titan_state.metabolism.get_metabolic_health)
        alignment = await ask(titan_state.metabolism.get_directive_alignment)

        # Soul state
        directives = await ask(titan_state.soul.get_active_directives)

        return _ok({
            "soul": {
                "generation": titan_state.soul.current_gen,
                "directives": directives,
                "nft_address": titan_state.soul.nft_address,
            },
            "memory": {
                "persistent_nodes": persistent,
                "mempool_pending": len(mempool),
                "cognee_ready": titan_state.memory._cognee_ready,
            },
            "rl_buffer": {
                "transitions": buffer_size,
            },
            "growth_metrics": {
                "learning_velocity": round(learning, 4),
                "social_density": round(social, 4),
                "metabolic_health": round(health, 4),
                "directive_alignment": round(alignment, 4),
            },
            "social_metrics": metrics,
            "execution_mode": "",
            "research_sources": [],
        })

    except Exception as e:
        return {"status": "error", "detail": str(e)}


# ---------------------------------------------------------------------------
# POST /maker/shadow-swap — Shadow Core Swap (state-preserving restart)
# ---------------------------------------------------------------------------
@router.post("/shadow-swap")
async def trigger_shadow_swap(request: Request):
    """Microkernel — trigger a state-preserving atomic kernel restart via the shadow-swap orchestrator."""
    titan_state = _get_plugin(request)
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    reason = body.get("reason", "manual")
    grace = float(body.get("grace", 120.0))
    b2_1_forced = bool(body.get("b2_1_forced", False))

    full_stop = True
    try:
        # Config-as-SHM-state: whole config via params.load_titan_params
        # (the retired config_loader.load_titan_config is gone).
        from titan_hcl.params import load_titan_params
        cfg = load_titan_params() or {}
        full_stop = bool(cfg.get("microkernel", {})
                         .get("shadow_swap", {})
                         .get("maker_full_stop", True))
    except Exception as cfg_err:
        logger.warning("[Maker] config load failed reading maker_full_stop: %s "
                       "— defaulting full_stop=True (safe).", cfg_err)
    if full_stop:
        logger.warning(
            "[Maker] shadow-swap REFUSED — maker_full_stop=true (reason=%r). Set "
            "[microkernel.shadow_swap].maker_full_stop=false in titan_params.toml to re-enable..", reason)
        return {
            "status": "error",
            "outcome": "refused",
            "phase": "preflight",
            "detail": (
                "shadow_swap is currently disabled "
                "(maker_full_stop=true). An early swap corrupted "
                "inner_memory.db + observatory.db; the defense-in-depth fix "
                "for hardlink-break has shipped but full-stop remains until "
                "Maker explicitly re-enables. Edit "
                "[microkernel.shadow_swap].maker_full_stop in "
                "titan_params.toml to allow swap."
            ),
            "blocked_at": "maker_full_stop_2026_04_28",
        }

    try:
        kernel_ref = getattr(titan_state, "kernel", None)
        if kernel_ref is None:
            # Legacy mode (TitanCore) — call directly on titan_state
            kernel_ref = titan_state
        if not hasattr(kernel_ref, "shadow_swap_orchestrate"):
            return {"status": "error",
                    "detail": "shadow_swap_orchestrate unavailable "
                              "(microkernel.kernel_plugin_split_enabled=false?)"}
        result = kernel_ref.shadow_swap_orchestrate(
            reason=reason, grace=grace, b2_1_forced=b2_1_forced,
        )
        logger.info("[Maker] shadow-swap result: outcome=%s phase=%s event_id=%s",
                    result.get("outcome"), result.get("phase"),
                    (result.get("event_id") or "")[:8])
        return result
    except Exception as e:
        logger.exception("[Maker] shadow-swap failed: %s", e)
        return {"status": "error", "detail": str(e)}


# ---------------------------------------------------------------------------
# GET /maker/upgrade-status — live + historical shadow-swap state
# ---------------------------------------------------------------------------
@router.get("/upgrade-status", dependencies=[])
async def upgrade_status(request: Request, event_id: str = ""):
    """live + historical shadow swap state for the polling CLI."""
    titan_state = _get_plugin(request)

    # 1. Live + in-memory state via kernel
    live = None
    try:
        kernel_ref = getattr(titan_state, "kernel", None) or titan_state
        if hasattr(kernel_ref, "shadow_swap_status"):
            live = kernel_ref.shadow_swap_status(event_id)
    except Exception as e:
        logger.warning("[upgrade-status] kernel.shadow_swap_status failed: %s", e)

    # 2. Audit log tail (persistent history across restarts)
    from pathlib import Path
    log = Path("data/shadow_swap_history.jsonl")
    history = []
    if log.exists():
        import json as _json
        lines = log.read_text().splitlines()[-5:]
        for line in lines:
            try:
                history.append(_json.loads(line))
            except Exception:
                continue

    return _ok({"live": live, "latest": history[-1] if history else None,
                "history": history})
