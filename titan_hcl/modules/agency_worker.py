"""Agency Worker — L3 Subprocess."""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from queue import Empty
from typing import Any, Optional
from titan_hcl import bus
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger("agency_worker")

_HEARTBEAT_INTERVAL_S = 30.0
_STATS_PUBLISH_INTERVAL_S = 60.0


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)
from titan_hcl.params import get_params

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


def _build_llm_fn(inference_cfg: dict, *, api_base: str = "http://127.0.0.1:7777",
                  internal_key: str = ""):
    """Build async agency LLM function routing through /v4/llm-distill."""
    async def agency_llm(prompt: str, task: str = "agency_select") -> str:
        try:
            from titan_hcl.inference import get_model_for_task
            from titan_hcl.logic.llm_distill_client import (
                distill_via_http_async)
            model = get_model_for_task(task)
            max_tok = 800 if task == "agency_code_gen" else 200
            result = await distill_via_http_async(
                text=prompt,
                instruction="",
                api_base=api_base,
                internal_key=internal_key,
                model=model,
                max_tokens=max_tok,
                consumer=f"agency.{task}",
                timeout_s=30.0,
            )
            if result:
                return result
        except Exception as e:
            logger.warning("[Agency LLM] /v4/llm-distill failed: %s", e)

        raise RuntimeError("No LLM available for agency")

    return agency_llm


def _register_helpers(registry, full_config: dict) -> int:
    """Register the same 8 helpers parent/legacy registers in _register_helpers. Returns the count of successfully
    registered helpers.
    """
    n = 0
    try:
        from titan_hcl.logic.agency.helpers.infra_inspect import InfraInspectHelper
        registry.register(InfraInspectHelper(log_path="/tmp/titan_v3.log"))
        n += 1
    except Exception as e:
        logger.warning("[AgencyWorker] InfraInspect helper failed: %s", e)

    try:
        from titan_hcl.logic.agency.helpers.web_search import WebSearchHelper
        sage_cfg = get_params("stealth_sage") or {}
        searxng_host = sage_cfg.get("searxng_host", "http://localhost:8080")
        firecrawl_key = sage_cfg.get("firecrawl_api_key", "")
        kp_cfg = get_params("knowledge_pipeline") or {}
        kp_budgets_mb = kp_cfg.get("budgets", {}) or {}
        kp_budgets_bytes = {
            k: int(v) * 1024 * 1024
            for k, v in kp_budgets_mb.items()
            if isinstance(v, (int, float))
        }
        registry.register(WebSearchHelper(
            searxng_url=searxng_host,
            firecrawl_api_key=firecrawl_key,
            budgets=kp_budgets_bytes,
        ))
        n += 1
    except Exception as e:
        logger.warning("[AgencyWorker] WebSearch helper failed: %s", e)

    # SocialPostHelper intentionally NOT registered (parent's
    # _register_helpers has the same exclusion — all posting routes
    # through SocialPressureMeter narrator instead).

    try:
        from titan_hcl.logic.agency.helpers.art_generate import ArtGenerateHelper
        exp_cfg = get_params("expressive") or {}
        output_dir = exp_cfg.get("output_path", "./data/studio_exports")
        registry.register(ArtGenerateHelper(output_dir=output_dir))
        n += 1
    except Exception as e:
        logger.warning("[AgencyWorker] ArtGenerate helper failed: %s", e)

    try:
        from titan_hcl.logic.agency.helpers.audio_generate import AudioGenerateHelper
        exp_cfg = get_params("expressive") or {}
        audio_cfg = get_params("audio") or {}
        output_dir = exp_cfg.get("output_path", "./data/studio_exports")
        max_duration = int(audio_cfg.get("max_duration_seconds", 120))
        sample_rate = int(audio_cfg.get("sample_rate", 44100))
        registry.register(AudioGenerateHelper(
            output_dir=output_dir,
            max_duration=max_duration,
            sample_rate=sample_rate,
        ))
        n += 1
    except Exception as e:
        logger.warning("[AgencyWorker] AudioGenerate helper failed: %s", e)

    try:
        from titan_hcl.logic.agency.helpers.coding_sandbox import CodingSandboxHelper
        registry.register(CodingSandboxHelper())
        n += 1
    except Exception as e:
        logger.warning("[AgencyWorker] CodingSandbox helper failed: %s", e)

    try:
        from titan_hcl.logic.agency.helpers.code_knowledge import CodeKnowledgeHelper
        registry.register(CodeKnowledgeHelper())
        n += 1
    except Exception as e:
        logger.warning("[AgencyWorker] CodeKnowledge helper failed: %s", e)

    try:
        from titan_hcl.logic.agency.helpers.memo_inscribe import MemoInscribeHelper
        try:
            from titan_hcl.proxies.metabolism_proxy import MetabolismShmReader
            metabolism_reader = MetabolismShmReader()
        except Exception as _mb_err:
            logger.warning(
                "[AgencyWorker] MetabolismShmReader init failed (memo "
                "gate degrades to fail-open per legacy behavior): %s",
                _mb_err)
            metabolism_reader = None
        registry.register(MemoInscribeHelper(metabolism=metabolism_reader))
        n += 1
    except Exception as e:
        logger.warning("[AgencyWorker] MemoInscribe helper failed: %s", e)

    try:
        # introspection: grep own telemetry (lock-safe, via the synthesis read
        # endpoints) → ground a SELF:<aspect> concept. agency-only action.
        from titan_hcl.logic.agency.helpers.introspect import IntrospectHelper
        _api = get_params("api") or {}
        _ib = f"http://127.0.0.1:{int(_api.get('port', 7777))}"
        registry.register(IntrospectHelper(
            api_base=_ib, internal_key=str(_api.get("internal_key", "") or "")))
        n += 1
    except Exception as e:
        logger.warning("[AgencyWorker] Introspect helper failed: %s", e)

    try:
        from titan_hcl.logic.agency.helpers.kin_sense import KinSenseHelper
        try:
            import tomllib as _tomllib_kin
        except ImportError:
            import tomli as _tomllib_kin
        kin_params: dict = {}
        kin_params_path = os.path.join(
            os.path.dirname(__file__), "..", "titan_params.toml")
        if os.path.exists(kin_params_path):
            with open(kin_params_path, "rb") as kf:
                kin_params = _tomllib_kin.load(kf)
        kin_cfg = kin_params.get("kin", {}) or {}
        if kin_cfg.get("enabled", False):
            kin_addrs = kin_cfg.get("addresses", []) or []
            env_addrs = os.environ.get("TITAN_KIN_ADDRESSES", "")
            if env_addrs:
                kin_addrs = [a.strip() for a in env_addrs.split(",") if a.strip()]
            registry.register(KinSenseHelper(
                kin_addresses=kin_addrs,
                exchange_strength=float(kin_cfg.get("exchange_strength", 0.03)),
            ))
            n += 1
            logger.info("[AgencyWorker] KinSense registered: addresses=%s", kin_addrs)
    except Exception as e:
        logger.warning("[AgencyWorker] KinSense helper failed: %s", e)

    return n


def _run_async(coro):
    """Run an async coroutine to completion in the worker's main thread."""
    global _LOOP
    try:
        loop = _LOOP  # type: ignore[name-defined]
    except NameError:
        loop = None
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        globals()["_LOOP"] = loop
    return loop.run_until_complete(coro)


def _neutral_assessment(action_result: dict, error: str) -> dict:
    """Used when assess() raises — returns a benign neutral assessment so the parent's _handle_impulse can still
    publish ACTION_RESULT without stalling on an exception. score=0.5 = "hold" threshold direction.
    """
    return {
        "action_id": int(action_result.get("action_id", 0) or 0),
        "impulse_id": int(action_result.get("impulse_id", 0) or 0),
        "score": 0.5,
        "reflection": f"assessment_error: {error}",
        "enrichment": {},
        "mood_delta": 0.0,
        "threshold_direction": "hold",
        "ts": time.time(),
    }


def _action_result_dict(result: Any) -> Optional[dict]:
    """Coerce handle_intent return to a JSON-safe dict (or None when Agency skipped). action_result is already a flat
    dict per AgencyModule._build_result, but we belt-and-suspenders via dict().
    """
    if result is None:
        return None
    try:
        return dict(result)
    except Exception:
        return None


def _maybe_emit_onchain_anchor_catalyst(
        send_queue, name: str, action_result: Optional[dict]) -> None:
    """PLAN — -3 catalyst-producer site #1 closure (onchain_anchor)."""
    if not isinstance(action_result, dict):
        return
    if action_result.get("helper") != "memo_inscribe":
        return
    if not action_result.get("success"):
        return
    try:
        _enr = action_result.get("enrichment_data") or {}
        _balance = float(_enr.get("balance", 0.0) or 0.0)
        _result_text = str(action_result.get("result", ""))[:200]
        send_queue.put({
            "type": bus.SOCIAL_CATALYST,
            "src": name,
            "dst": "social_worker",
            "payload": {
                "type": "onchain_anchor",
                "significance": 0.4,
                "content": (
                    f"State anchored: {_result_text}"
                    if _result_text else "State anchored on Solana"),
                "data": {
                    "balance": _balance,
                    "action_id": action_result.get("action_id"),
                    "impulse_id": action_result.get("impulse_id"),
                },
            },
        })
    except Exception as _err:
        logger.warning(
            "[AgencyWorker] onchain_anchor catalyst emit failed: %s",
            _err)


def _make_research_gap_provider(snapshot_path: str, ttl_s: float = 120.0):
    """step 2b — a throttled ` -> list[dict]` over the `research_gaps` synthesis_worker exports in
    `spine_snapshot.json` (pure: a file read, no cross-process call). Re-reads at most every `ttl_s`, and only
    when the file mtime changed; keeps last-good on any error. Returned to AgencyModule so a `research` posture
    can target the least-grounded concept Z.
    """
    import json
    cache = {"gaps": [], "mtime": -1.0, "checked": 0.0}

    def _provider() -> list:
        now = time.time()
        if now - cache["checked"] < ttl_s and cache["checked"] > 0.0:
            return cache["gaps"]
        cache["checked"] = now
        try:
            mt = os.path.getmtime(snapshot_path)
            if mt != cache["mtime"]:
                with open(snapshot_path, "r", encoding="utf-8") as f:
                    snap = json.load(f)
                cache["gaps"] = snap.get("research_gaps", []) or []
                cache["mtime"] = mt
        except (OSError, ValueError) as e:  # missing/locked/corrupt → keep last-good
            logger.debug("[AgencyWorker] research-gap snapshot read failed: %s", e)
        return cache["gaps"]

    return _provider


def _wire_research_curiosity(agency, synth_cfg: dict, snapshot_path: str) -> bool:
    """Wire/unwire `agency._research_gap_provider` from the live `synthesis.self_learning.research_curiosity_enabled`
    flag. Idempotent: only (re)creates the provider on an OFF→ON transition and clears it on ON→OFF — so it is
    safe to call at boot AND from the config-reload heartbeat. The attribute swap is a single GIL-atomic
    assignment → safe against the dispatch thread reading it. Returns the resulting ON/OFF state.
    """
    on = bool((synth_cfg.get("self_learning", {}) or {}).get(
        "research_curiosity_enabled", False))
    cur = getattr(agency, "_research_gap_provider", None)
    if on and cur is None:
        agency._research_gap_provider = _make_research_gap_provider(snapshot_path)
    elif not on and cur is not None:
        agency._research_gap_provider = None
        agency._last_research_gap = None
    return on


def _p8_problem_text(intent: dict, action_result: dict) -> str:
    """The TASK the judge scores against — the self-intent's posture + selection reasoning (what Titan was TRYING to
    do), not the output.
    """
    posture = str(intent.get("posture", "") or "")
    reason = str(action_result.get("reasoning", "") or "")
    txt = f"{posture}: {reason}".strip(": ").strip()
    return txt or posture or "autonomous self-directed task"


def _maybe_emit_autonomous_experience(
        send_queue, name: str, titan_id: str, intent: dict,
        action_result: Optional[dict], agency, judge) -> None:
    """wire an AUTONOMOUS (no-chat) routing-helper outcome into the OUTER routing IQL as correctness-grounded
    experience. Builds φ, runs the TaskCompletionJudge, drives solve-until-correct retries (bounded + budget-
    gated), and emits ONE SELF_LEARN_REWARD on the v1.1 DIRECT path (mirrors the verifiable tool lane — features
    present, no stash/join). The kill-switch + retry-bound are read FRESH (hot-reloadable cost control). Never
    raises (must not break the agency loop).
    """
    revisit = intent.get("_revisit") if isinstance(intent, dict) else None
    is_revisit = isinstance(revisit, dict)
    _result_sent = False

    def _send_revisit_result(*, solved, oracle_id="task_completion", goal_class="",
                             task_shape="", evidence="", correction=""):
        nonlocal _result_sent
        try:
            send_queue.put({
                "type": bus.FAILED_ATTEMPT_REVISIT_RESULT, "src": name,
                "dst": "synthesis",
                "payload": {
                    "problem_id": revisit.get("problem_id"),
                    "solved": bool(solved), "oracle_id": oracle_id,
                    "goal_class": goal_class, "task_shape": task_shape,
                    "evidence": str(evidence)[:2000], "correction": str(correction),
                },
                "ts": time.time(),
            })
            _result_sent = True
        except Exception as _rr:  # noqa: BLE001
            logger.debug("[AgencyWorker][P8/revisit] result emit failed: %s", _rr)

    try:
        if not isinstance(action_result, dict):
            return
        sl = get_params("synthesis").get("self_learning", {}) or {}
        if not bool(sl.get("oml_autonomous_experience_enabled", True)):
            return  # master kill-switch (off ⇒ zero extra LLM cost)
        max_attempts = max(1, int(sl.get("p8_max_attempts", 3)))
        helper = action_result.get("helper")
        from titan_hcl.core.state_registry import ensure_shm_root
        from titan_hcl.synthesis.outer_meta_policy import (
            autonomous_features_for_helper, read_msl_context)
        feats, action_idx = autonomous_features_for_helper(
            helper, msl_context=read_msl_context(ensure_shm_root(titan_id)))
        if feats is None:
            return  # non-routing helper (memo_inscribe, art_generate, …) — not scored
        problem = _p8_problem_text(intent, action_result)
        action_name = str(action_result.get("action_type") or helper)
        gc = f"autonomous:{action_name}"
        evidence = str(action_result.get("result") or "")

        _rt = (action_result.get("helper_params") or {}).get("_research_target")
        if _rt and not is_revisit and feats is not None:
            _min_chars = int(sl.get("curiosity_min_evidence_chars", 80))
            _substantive = len(evidence.strip()) >= _min_chars
            _gc = f"ground-concept:{_rt.get('domain_hint', 'general') or 'general'}"
            _rew = (float(sl.get("curiosity_research_reward_weight", 0.5))
                    if _substantive else 0.0)
            send_queue.put({
                "type": bus.SELF_LEARN_REWARD, "src": name, "dst": "self_learning",
                "payload": {
                    "features": list(feats.to_vector().tolist()),
                    "action": int(action_idx),
                    "reward": _rew,
                    "goal_class": _gc,
                    # source-aware: introspection (research pointed inward) rides this
                    # same path with source="introspection"; external curiosity stays
                    # "curiosity". Both rank-3.
                    "source": str(_rt.get("source") or "curiosity"),
                },
                "ts": time.time(),
            })
            if _substantive:
                send_queue.put({
                    "type": bus.RESEARCH_CURIOSITY_GROUNDED, "src": name, "dst": "memory",
                    "payload": {
                        "query": str((action_result.get("helper_params") or {}).get(
                            "query", "")),
                        "content": evidence,
                        "_research_target": _rt,
                    },
                    "ts": time.time(),
                })
            logger.info(
                "[AgencyWorker][P3/curiosity] ground-concept '%s' substantive=%s "
                "reward=%+.2f → memory anchor%s (judge bypassed)",
                _rt.get("concept_id", "?"), _substantive, _rew,
                "" if _substantive else " SKIPPED (thin evidence)")
            return

        verdict = judge.judge(problem=problem, action=action_name, evidence=evidence)
        attempts = 1
        # solve-until-correct: retry (regen code / refine query) while unsolved.
        while (verdict is not None and not verdict.get("solved")
               and attempts < max_attempts and verdict.get("correction")):
            new_res = _run_async(
                agency.p8_rerun(helper, intent, verdict["correction"]))
            attempts += 1
            if not isinstance(new_res, dict):
                break  # budget exhausted / regen failed → stop retrying
            evidence = str(new_res.get("result") or "")
            verdict = judge.judge(problem=problem, action=action_name, evidence=evidence)

        if verdict is None:
            logger.warning(
                "[AgencyWorker][P8] judge returned None for action=%s "
                "(unparseable/empty verdict) — autonomous outcome left unscored",
                action_name)
            return  # judge LLM miss → stays untrained (no false-positive reward)
        solved = bool(verdict.get("solved"))
        verifiable = bool(verdict.get("verifiable", True))
        # Unified failure-replay (EEL-B2 / P9): a solved revisit is the highest-signal
        # experience → BOOSTED reward; a known_target verdict is a deterministic oracle
        # (rank-3 `autonomous_oracle`). `revisit`/`is_revisit` are read at the top.
        known_target = (revisit or {}).get("known_target")
        gc = (revisit or {}).get("goal_class") or gc
        task_shape = action_name  # the means signature for the corrected skill cell
        # Source + magnitude. (The v1.1 direct path applies `*_reward_weight` HERE —
        # the join path does it instead; so weighting stays a live trust dial.)
        if not verifiable:
            # Open-ended exploration → NEUTRAL (never poison the policy with a structural
            # failure). No verifiable success criterion ⇒ neither +reward nor -penalty.
            source = "task_completion"
            reward = 0.0
        elif is_revisit and solved:
            source = "autonomous_oracle" if known_target else "task_completion"
            wkey = ("autonomous_oracle_reward_weight" if known_target
                    else "task_completion_reward_weight")
            reward = float(sl.get("failure_replay_solved_reward", 1.0)) * float(
                sl.get(wkey, 1.0))
        else:
            source = "task_completion"
            weight = float(sl.get("task_completion_reward_weight", 1.0))
            reward = (float(verdict.get("confidence", 1.0)) if solved else -0.5) * weight
        send_queue.put({
            "type": bus.SELF_LEARN_REWARD, "src": name, "dst": "self_learning",
            "payload": {
                "features": list(feats.to_vector().tolist()),
                "action": int(action_idx),
                "reward": float(reward),
                "goal_class": gc,
                "source": source,
            },
            "ts": time.time(),
        })
        logger.info("[AgencyWorker][P8%s] autonomous %s → solved=%s verifiable=%s "
                    "reward=%+.2f attempts=%d (engagement-independent IQL experience)",
                    "/revisit" if is_revisit else "", action_name, solved, verifiable,
                    reward, attempts)
        if not is_revisit and verifiable:
            send_queue.put({
                "type": bus.AUTONOMOUS_SKILL_SCORE, "src": name, "dst": "synthesis",
                "payload": {
                    "oracle_id": "task_completion",
                    "goal_class": gc,
                    "task_shape": task_shape,
                    "success": solved,
                },
                "ts": time.time(),
            })
        if is_revisit:
            # Report the revisit outcome → synthesis (Sink 1: anchor the corrected
            # skill cell + mark resolved; or bump/abandon). The boosted IQL reward
            # (Sink 2) already rode the SELF_LEARN_REWARD emit above.
            _send_revisit_result(
                solved=solved, oracle_id=source, goal_class=gc,
                task_shape=task_shape, evidence=evidence,
                correction=str(verdict.get("correction") or ""))
        elif not solved and verifiable:
            intent_seed = {k: intent.get(k) for k in (
                "posture", "source_layer", "source_dims", "deficit_values")
                if isinstance(intent, dict) and intent.get(k) is not None}
            _hp = action_result.get("helper_params") if isinstance(action_result, dict) else None
            if _hp:
                intent_seed["helper_params"] = _hp
            send_queue.put({
                "type": bus.FAILED_ATTEMPT_ENQUEUE, "src": name, "dst": "synthesis",
                "payload": {
                    "problem": problem,
                    "goal_class": gc,
                    "action": action_name,
                    "helper": str(helper or ""),
                    "intent_seed": intent_seed,
                    "features": list(feats.to_vector().tolist()),
                    "attempt_history": [{"evidence": evidence[:2000],
                                         "correction": str(verdict.get("correction") or "")}],
                    "why_failed": str(verdict.get("correction") or "unsolved after retries"),
                },
                "ts": time.time(),
            })
    except Exception as e:  # noqa: BLE001 — never break the agency loop
        logger.warning("[AgencyWorker][P8] autonomous experience skipped: %s",
                       e, exc_info=True)
    finally:
        if is_revisit and not _result_sent:
            _send_revisit_result(
                solved=False, goal_class=str((revisit or {}).get("goal_class") or ""),
                correction="revisit-unscoreable")


@with_error_envelope(module_name="agency_worker", subsystem="entry", severity=_phase11_sev.FATAL)
def agency_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the Agency worker subprocess."""
    # reset module-level readiness flag.
    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority, ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name=name, layer="L3",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[AgencyWorker] Phase 11 ModuleStateWriter init failed "
            "(continuing — SHM slot will be absent): %s", _sw_err)

    full_config = config or {}
    from titan_hcl.core.state_registry import resolve_titan_id
    titan_id = (
        (get_params("info_banner") or {}).get("titan_id")
        or resolve_titan_id()
    )
    inference_cfg = get_params("inference") or {}
    agency_cfg = get_params("agency") or {}
    budget_per_hour = int(agency_cfg.get("llm_budget_per_hour", 10))
    _api_port = int((get_params("api") or {}).get("port", 7777))
    _api_base = f"http://127.0.0.1:{_api_port}"
    _internal_key = (get_params("api") or {}).get("internal_key", "") or ""

    logger.info("[AgencyWorker] Booting — titan_id=%s, budget_per_hour=%d",
                titan_id, budget_per_hour)

    try:
        from titan_hcl.logic.agency.registry import HelperRegistry
        from titan_hcl.logic.agency.module import AgencyModule
        from titan_hcl.logic.agency.assessment import SelfAssessment
    except Exception as e:
        logger.error("[AgencyWorker] Core module import failed: %s — exiting", e)
        return

    registry = HelperRegistry()
    helper_count = _register_helpers(registry, full_config)
    if helper_count == 0:
        logger.warning("[AgencyWorker] Zero helpers registered — proxy will return "
                       "no_suitable_helper for every intent. Boot continues.")

    llm_fn = _build_llm_fn(inference_cfg, api_base=_api_base,
                           internal_key=_internal_key)
    _snapshot_path = os.path.join("data", "spine_snapshot.json")
    _research_gap_provider = None
    if bool(get_params("synthesis").get("self_learning", {}).get(
            "research_curiosity_enabled", False)):
        _research_gap_provider = _make_research_gap_provider(_snapshot_path)
        logger.info("[AgencyWorker] research-curiosity ON — research postures will "
                    "target knowledge-graph gaps")
    agency = AgencyModule(registry=registry, llm_fn=llm_fn,
                          budget_per_hour=budget_per_hour,
                          research_gap_provider=_research_gap_provider)

    def _apply_research_curiosity(_synth_cfg: dict) -> None:
        try:
            _was_on = getattr(agency, "_research_gap_provider", None) is not None
            _on = _wire_research_curiosity(agency, _synth_cfg, _snapshot_path)
            if _on != _was_on:
                logger.info("[AgencyWorker] research-curiosity %s (hot-applied via "
                            "config-reload)", "ON" if _on else "OFF")
        except Exception as _rc_err:  # noqa: BLE001 — never break the watch thread
            logger.warning(
                "[AgencyWorker] research-curiosity hot-apply failed: %s", _rc_err)

    try:
        from titan_hcl.params import register_config_reload
        register_config_reload("synthesis", _apply_research_curiosity)
    except Exception as _reg_err:  # noqa: BLE001
        logger.debug(
            "[AgencyWorker] research-curiosity config-reload registration "
            "failed (flag will require a restart to apply): %s", _reg_err)

    assessment = SelfAssessment(llm_fn=llm_fn)

    _p8_judge = None
    try:
        from titan_hcl.synthesis.task_completion_judge import TaskCompletionJudge

        def _p8_judge_llm(prompt, timeout_s, _fn=llm_fn):
            try:
                return _run_async(_fn(prompt, task="p8_task_judge")) or ""
            except Exception:  # noqa: BLE001
                return ""
        _p8_judge = TaskCompletionJudge(llm_provider=_p8_judge_llm)
        logger.info("[AgencyWorker] TaskCompletionJudge wired (autonomous-experience scoring)")
    except Exception as _p8_err:  # noqa: BLE001
        logger.warning("[AgencyWorker] P8 judge wiring failed (autonomous "
                       "experience off): %s", _p8_err)

    logger.info("[AgencyWorker] Booted: %d helpers (%s)",
                helper_count, registry.list_all_names())

    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[AgencyWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[AgencyWorker] Phase 11 write_state(booted) failed: %s",
                _swb_err)
    try:
        send_queue.put({
            "type": bus.AGENCY_READY, "src": name, "dst": "all",
            "payload": {"titan_id": titan_id, "helper_count": helper_count,
                        "helpers": registry.list_all_names(),
                        "ts": time.time()},
            "ts": time.time(),
        })
    except Exception:
        pass

    last_heartbeat = 0.0
    last_stats_publish = 0.0
    poll_interval_s = 0.2

    # autonomous introspection: rotate aspects across successive
    # INTROSPECT_REQUESTs so each grep covers a different facet of himself (and
    # so the per-aspect novelty gate doesn't refuse back-to-back identical reads).
    try:
        from titan_hcl.logic.agency.helpers.introspect import _ASPECTS as _INTRO_ASPECTS_MAP
        _introspect_aspects = tuple(_INTRO_ASPECTS_MAP.keys())
    except Exception:  # noqa: BLE001
        _introspect_aspects = ("skills",)
    _introspect_rr = 0

    try:
        from titan_hcl.core.state_registry import resolve_titan_id
        from titan_hcl.logic.agency_state_publisher import (
            AgencyStatePublisher)
        from titan_hcl.logic.assessment_state_publisher import (
            AssessmentStatePublisher)
        from titan_hcl.logic.worker_publisher_runner import (
            run_multi_slot_worker_publisher)
        _titan_id_resolved = resolve_titan_id()
        _agency_state_publisher = AgencyStatePublisher(
            titan_id=_titan_id_resolved)
        _assessment_state_publisher = AssessmentStatePublisher(
            titan_id=_titan_id_resolved)
        from titan_hcl.logic.worker_publisher_runner import (
            run_worker_publisher)
        run_worker_publisher(
            publisher=_agency_state_publisher,
            state_fetcher=lambda: agency,
            worker_name="agency_worker",
            cadence_s=1.0,
        )
        run_worker_publisher(
            publisher=_assessment_state_publisher,
            state_fetcher=lambda: assessment,
            worker_name="agency_worker",
            cadence_s=1.0,
        )
    except Exception as _pub_init_err:
        logger.error(
            "[AgencyWorker] SHM publisher BOOT FAILED — "
            "consumers fall back to sync bus.request path (deadlock "
            "surface remains until publisher recovers): %s",
            _pub_init_err, exc_info=True)

    # Whatever ends this process, the common wrapper runs this (core/worker_shutdown.py); the shutdown message only leaves.
    from titan_hcl.core.worker_shutdown import register_shutdown_save
    register_shutdown_save(name, agency.flush)  # up to four actions wait in memory for the next batch

    while True:
        now = time.time()

        # Periodic heartbeat (Guardian liveness)
        if now - last_heartbeat >= _HEARTBEAT_INTERVAL_S:
            try:
                send_queue.put({
                    "type": bus.MODULE_HEARTBEAT, "src": name, "dst": "guardian",
                    "payload": {"alive": True, "ts": now},
                    "ts": now,
                })
            except Exception:
                pass
            # SHM slot heartbeat sidecar (same cadence
            # as the legacy bus path so guardian_hcl's SHM-staleness
            # detector + observatory /v6/readiness see fresh data).
            if _state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
                try:
                    _state_writer.heartbeat()
                except Exception:  # noqa: BLE001 — never crash heartbeat
                    pass
            last_heartbeat = now

        # Periodic stats publish — refreshes proxy cached attrs in parent
        if now - last_stats_publish >= _STATS_PUBLISH_INTERVAL_S:
            try:
                send_queue.put({
                    "type": bus.AGENCY_STATS, "src": name, "dst": "all",
                    "payload": agency.get_stats(),
                    "ts": now,
                })
                send_queue.put({
                    "type": bus.ASSESSMENT_STATS, "src": name, "dst": "all",
                    "payload": assessment.get_stats(),
                    "ts": now,
                })
            except Exception:
                pass
            last_stats_publish = now

        # Drain bus messages
        try:
            msg = recv_queue.get(timeout=poll_interval_s)
        except Empty:
            continue
        except Exception:
            continue

        msg_type = msg.get("type")

        from titan_hcl.core import worker_swap_handler as _swap
        if _swap.maybe_dispatch_swap_msg(msg):
            continue

        # ── — MODULE_PROBE_REQUEST handler ─────────────
        if msg_type == "MODULE_PROBE_REQUEST":
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg, send_queue=send_queue, module_name=name,
                    state_writer=_state_writer, probe_fn=None,
                )
            except Exception as _probe_err:  # noqa: BLE001
                logger.warning(
                    "[AgencyWorker] MODULE_PROBE_REQUEST handler "
                    "failed: %s", _probe_err)
            continue

        # A checkpoint while it runs, or the first call of a full stop. Its end saves by itself.
        if msg_type == bus.SAVE_NOW:
            _save_rid = (msg.get("payload") or {}).get("request_id")
            _save_t0 = time.time()
            _save_ok, _save_errs = True, 0
            try:
                agency.flush()
            except Exception as _save_err:  # noqa: BLE001
                _save_ok, _save_errs = False, 1
                logger.warning("[AgencyWorker] SAVE_NOW flush failed: %s", _save_err)
            try:
                send_queue.put({
                    "type": bus.SAVE_DONE, "src": name, "dst": "guardian",
                    "payload": {"module": name, "request_id": _save_rid,
                                "saved": _save_ok, "errors": _save_errs,
                                "duration_ms": int((time.time() - _save_t0) * 1000)},
                    "ts": time.time(),
                })
            except Exception:  # noqa: BLE001
                pass
            continue

        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[AgencyWorker] Shutdown received — exiting")
            return
        if msg_type != bus.QUERY:
            continue

        rid = msg.get("rid")
        src = msg.get("src", "unknown")
        payload = msg.get("payload") or {}
        action = payload.get("action")

        try:
            if action == "handle_intent":
                intent = payload.get("intent") or {}
                result = _run_async(agency.handle_intent(intent))
                _ar_single = _action_result_dict(result)
                response_payload = {"action_result": _ar_single}
                # PLAN site #1 closure.
                _maybe_emit_onchain_anchor_catalyst(
                    send_queue, name, _ar_single)
                # P8 — wire the autonomous routing-helper outcome into the
                # OUTER routing IQL (engagement-independent experience). Gated +
                # bounded by the hot-reloadable cost levers; never breaks the loop.
                if _p8_judge is not None:
                    _maybe_emit_autonomous_experience(
                        send_queue, name, titan_id, intent, _ar_single,
                        agency, _p8_judge)

            elif action == "dispatch_from_nervous_signals":
                outer_signals = payload.get("outer_signals") or []
                trinity_snapshot = payload.get("trinity_snapshot") or {}
                results = _run_async(
                    agency.dispatch_from_nervous_signals(
                        outer_signals=outer_signals,
                        trinity_snapshot=trinity_snapshot,
                    ))
                # results is list[dict] from AgencyModule._build_result
                _ar_list = [
                    _action_result_dict(r) for r in (results or [])
                    if r is not None
                ]
                response_payload = {"action_results": _ar_list}
                # PLAN site #1 closure (one
                # catalyst per memo_inscribe success in batch).
                for _ar in _ar_list:
                    _maybe_emit_onchain_anchor_catalyst(
                        send_queue, name, _ar)
                    if _p8_judge is not None and isinstance(_ar, dict):
                        _intent_for_ar = {
                            "posture": _ar.get("posture", "meditate"),
                            "source_layer": "nervous",
                            "source_dims": [],
                            "deficit_values": [],
                            "helper_params": _ar.get("helper_params") or {},
                        }
                        _maybe_emit_autonomous_experience(
                            send_queue, name, titan_id, _intent_for_ar, _ar,
                            agency, _p8_judge)

            elif action == "introspect":
                try:
                    _ih = registry.get_helper("introspect")
                    if _ih is not None:
                        _aspect = str(payload.get("aspect") or "").strip()
                        if not _aspect and _introspect_aspects:
                            _aspect = _introspect_aspects[
                                _introspect_rr % len(_introspect_aspects)]
                            _introspect_rr += 1
                        _ires = _run_async(_ih.execute({"aspect": _aspect}))
                        if isinstance(_ires, dict) and _ires.get(
                                "introspection_grounded"):
                            _hp = _ires.get("helper_params") or {}
                            _rt = _hp.get("_research_target")
                            if _rt:
                                send_queue.put({
                                    "type": bus.RESEARCH_CURIOSITY_GROUNDED,
                                    "src": name, "dst": "memory",
                                    "payload": {
                                        "query": str(_hp.get("query", "")),
                                        "content": str(_ires.get("result", "")),
                                        "_research_target": _rt,
                                    },
                                    "ts": time.time(),
                                })
                                logger.info(
                                    "[AgencyWorker][P-B/introspect] grounded SELF:%s "
                                    "→ memory anchor (autonomous introspection)",
                                    _aspect)
                        elif isinstance(_ires, dict):
                            logger.debug(
                                "[AgencyWorker][P-B/introspect] aspect=%s not "
                                "grounded: %s", _aspect,
                                _ires.get("introspection_reason"))
                except Exception as _intro_err:  # noqa: BLE001
                    logger.warning("[AgencyWorker] introspect action failed: %s",
                                   _intro_err)
                continue  # fire-and-forget — no RESPONSE for an introspect request

            elif action == "assess":
                action_result = payload.get("action_result") or {}
                try:
                    assessment_dict = _run_async(assessment.assess(action_result))
                except Exception as ae:
                    logger.warning("[AgencyWorker] assess failed: %s — neutral", ae)
                    assessment_dict = _neutral_assessment(action_result, str(ae))
                response_payload = {"assessment": assessment_dict}
                try:
                    from titan_hcl.logic.experience_orchestrator import (
                        infer_domain)
                    _exp_helper = str(
                        action_result.get("helper")
                        or action_result.get("action") or "agency_action")
                    bus.emit_experience_record(
                        send_queue, name,
                        domain=infer_domain(_exp_helper),
                        action_taken=_exp_helper,
                        outcome_score=float(assessment_dict.get("score", 0.5)),
                        context={
                            "helper": _exp_helper,
                            "success": bool(action_result.get("success")),
                            "reflection": str(
                                assessment_dict.get("reflection", ""))[:160],
                        },
                        epoch_id=int(action_result.get("epoch_id", 0) or 0),
                    )
                except Exception as _exp_err:
                    logger.debug(
                        "[AgencyWorker] EXPERIENCE_RECORD emit raised: %s",
                        _exp_err)


            else:
                response_payload = {"error": f"unknown action: {action}"}

        except Exception as e:
            logger.warning("[AgencyWorker] action=%s failed: %s", action, e)
            response_payload = {"error": str(e)}

        try:
            send_queue.put({
                "type": bus.RESPONSE, "src": name, "dst": src, "rid": rid,
                "payload": response_payload, "ts": time.time(),
            })
        except Exception as e:
            logger.warning("[AgencyWorker] response send failed: %s", e)
