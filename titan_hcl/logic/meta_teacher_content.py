"""titan_hcl/logic/meta_teacher_content.py —."""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("titan.meta_teacher_content")


_FELT_SUMMARY_MAX_CHARS = 60
_FELT_TOP_N = 2
_INNER_NARR_TOP_N = 2
_INNER_NARR_MAX_CHARS = 80
_TRIGGER_MAX_CHARS = 80
_ARG_SUMMARY_MAX_CHARS = 50
_PEER_CGN_CONSUMERS = (
    "meta", "emot", "language", "social", "knowledge", "coding", "reasoning",
)


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _safe_str(v: Any, max_chars: int) -> str:
    if v is None:
        return ""
    s = str(v)
    return s[:max_chars]


def _source_status_map(outer: dict) -> dict[str, str]:
    """Condense sources_queried/failed/timed_out into per-source status."""
    queried = set(outer.get("sources_queried") or [])
    failed = set(outer.get("sources_failed") or [])
    timed_out = set(outer.get("sources_timed_out") or [])
    status: dict[str, str] = {}
    for label in queried:
        if label in timed_out:
            status[label] = "timeout"
        elif label in failed:
            status[label] = "failed"
        else:
            status[label] = "ok"
    return status


def _avg_or_none(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def _extract_felt_averages(felt_history: list[dict]) -> dict[str, Optional[float]]:
    """Averages across felt_history rows for sentiment/arousal/relevance."""
    sent, aro, rel = [], [], []
    for row in felt_history or []:
        if not isinstance(row, dict):
            continue
        for key, bucket in (
            ("sentiment", sent), ("arousal", aro), ("relevance", rel),
        ):
            v = row.get(key)
            if v is None:
                continue
            try:
                bucket.append(float(v))
            except (TypeError, ValueError):
                continue
    return {
        "sentiment_avg": _avg_or_none(sent),
        "arousal_avg": _avg_or_none(aro),
        "relevance_avg": _avg_or_none(rel),
    }


def _top_felt_summaries(felt_history: list[dict], n: int = _FELT_TOP_N) -> list[str]:
    """Pick top-N felt_summaries by relevance desc, cap each at 60 chars."""
    if not felt_history:
        return []
    scored: list[tuple[float, str]] = []
    any_rel = False
    for row in felt_history:
        if not isinstance(row, dict):
            continue
        summary = _safe_str(row.get("felt_summary") or "", _FELT_SUMMARY_MAX_CHARS)
        if not summary:
            continue
        rel_raw = row.get("relevance")
        if rel_raw is None:
            rel = 0.0
        else:
            any_rel = True
            rel = _safe_float(rel_raw, 0.0)
        scored.append((rel, summary))
    if not scored:
        return []
    if any_rel:
        scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:n]]


def _peer_cgn_beta_for_topic(
    peer_cgn: dict, topic: str,
) -> dict[str, Optional[float]]:
    """Extract β per consumer for the current topic, if present in peer_cgn."""
    if not isinstance(peer_cgn, dict) or not topic:
        return {c: None for c in _PEER_CGN_CONSUMERS}
    topic_key = str(topic).strip().lower()
    out: dict[str, Optional[float]] = {}
    for consumer in _PEER_CGN_CONSUMERS:
        state = peer_cgn.get(consumer)
        if not isinstance(state, dict):
            out[consumer] = None
            continue
        # Accept either flat {topic: beta} form or nested "concept_grounding"
        # form — PeerCGNReader.peer_cgn_summary layers differ per consumer
        # per its schema-tolerant extractor. Probe both.
        beta_val: Optional[float] = None
        # Direct lookup first (case-insensitive)
        for k, v in state.items():
            if isinstance(k, str) and k.lower() == topic_key and isinstance(v, (int, float)):
                beta_val = float(v)
                break
        if beta_val is None:
            # Nested "concept_grounding"/"_primitives"/"regions" probe
            for nested_key in ("concept_grounding", "_primitives", "regions"):
                nested = state.get(nested_key)
                if not isinstance(nested, dict):
                    continue
                for k, v in nested.items():
                    if isinstance(k, str) and k.lower() == topic_key:
                        if isinstance(v, (int, float)):
                            beta_val = float(v)
                        elif isinstance(v, dict):
                            candidate = v.get("beta") or v.get("beta_posterior")
                            if isinstance(candidate, (int, float)):
                                beta_val = float(candidate)
                        break
                if beta_val is not None:
                    break
        out[consumer] = None if beta_val is None else round(max(0.0, min(1.0, beta_val)), 3)
    return out


def _inner_narrative_snippets(outer: dict) -> list[str]:
    """Top-N inner_narrative snippets (if any), each capped to 80 chars."""
    items = outer.get("inner_narrative") or []
    if not items:
        return []
    out: list[str] = []
    for row in items[:_INNER_NARR_TOP_N]:
        if isinstance(row, str):
            out.append(_safe_str(row, _INNER_NARR_MAX_CHARS))
            continue
        if not isinstance(row, dict):
            continue
        for key in ("text", "snippet", "summary", "content"):
            v = row.get(key)
            if v:
                out.append(_safe_str(v, _INNER_NARR_MAX_CHARS))
                break
    return out


def _titan_self_pick(titan_self: dict) -> dict[str, Any]:
    """Pick a small set of teacher-relevant self-state fields."""
    if not isinstance(titan_self, dict):
        return {}
    picked: dict[str, Any] = {}
    for key in ("mood", "dominant_emotion", "chi_remaining", "impasse_state",
                 "pi_rate", "epoch"):
        if key in titan_self:
            picked[key] = titan_self[key]
    return picked


# ── Public API ─────────────────────────────────────────────────────────────

def build_teacher_outer_summary(chain_state) -> Optional[dict]:
    """Distill MetaChainState.outer_context for the teacher."""
    try:
        outer = getattr(chain_state, "outer_context", None) or {}
        refs = getattr(chain_state, "entity_refs", None) or {}
    except Exception:
        return None
    if not isinstance(outer, dict) or not outer:
        return None

    primary_person = refs.get("primary_person") if isinstance(refs, dict) else None
    current_topic = refs.get("current_topic") if isinstance(refs, dict) else None
    current_event = refs.get("current_event") if isinstance(refs, dict) else None

    felt_history = outer.get("felt_history") or []
    summary: dict[str, Any] = {}
    if primary_person:
        summary["primary_person"] = _safe_str(primary_person, 64)
    if current_topic:
        summary["current_topic"] = _safe_str(current_topic, 80)
    if current_event:
        summary["current_event"] = _safe_str(current_event, 64)

    sources_status = _source_status_map(outer)
    if sources_status:
        summary["sources_status"] = sources_status

    felt_summaries = _top_felt_summaries(felt_history)
    if felt_summaries:
        summary["felt_summaries"] = felt_summaries
    felt_avg = _extract_felt_averages(felt_history)
    # Only include non-None averages to keep payload tight.
    felt_avg_nonnull = {k: v for k, v in felt_avg.items() if v is not None}
    if felt_avg_nonnull:
        summary["felt_averages"] = felt_avg_nonnull

    peer_beta = _peer_cgn_beta_for_topic(
        outer.get("peer_cgn") or {}, current_topic or "")
    # Only include when current_topic is present AND we have ≥1 non-null beta.
    if current_topic and any(v is not None for v in peer_beta.values()):
        summary["peer_cgn_beta"] = peer_beta

    titan_self = _titan_self_pick(outer.get("titan_self_snapshot") or {})
    if titan_self:
        summary["titan_self"] = titan_self

    narr = _inner_narrative_snippets(outer)
    if narr:
        summary["inner_narrative"] = narr

    fetch_ms = outer.get("fetch_ms")
    if fetch_ms is not None:
        try:
            summary["fetch_ms"] = round(float(fetch_ms), 1)
        except (TypeError, ValueError):
            pass

    if not summary:
        return None
    return summary


def build_step_arguments(chain_state) -> list[dict]:
    """Per-step summary: primitive + sub_mode + arg_summary + result shape."""
    try:
        chain = list(getattr(chain_state, "chain", None) or [])
        results = list(getattr(chain_state, "chain_results", None) or [])
        refs = getattr(chain_state, "entity_refs", None) or {}
    except Exception:
        return []
    if not chain:
        return []

    step_args: list[dict] = []
    for idx, step_key in enumerate(chain):
        step_key_str = str(step_key)
        if "." in step_key_str:
            prim, sub = step_key_str.split(".", 1)
        else:
            prim, sub = step_key_str, ""
        entry: dict[str, Any] = {
            "step": idx,
            "primitive": prim[:32],
            "sub_mode": sub[:40],
        }
        # Arg-summary: a short label of what this primitive was operating on.
        # Derive from entity_refs + result shape without inventing new state.
        arg_summary = _derive_arg_summary(prim, sub, refs, results, idx)
        if arg_summary:
            entry["arg_summary"] = _safe_str(arg_summary, _ARG_SUMMARY_MAX_CHARS)
        result = results[idx] if idx < len(results) else None
        if isinstance(result, dict):
            shape = _result_shape(result)
            if shape:
                entry["result_shape"] = shape
        step_args.append(entry)
    return step_args


def _derive_arg_summary(
    prim: str, sub: str, refs: dict, results: list, idx: int,
) -> Optional[str]:
    """Compose a short label for a step's "subject" for teacher visibility."""
    refs = refs if isinstance(refs, dict) else {}
    primary_person = refs.get("primary_person")
    current_topic = refs.get("current_topic")
    current_event = refs.get("current_event")
    prim_upper = prim.upper()
    sub_lower = sub.lower()
    result = results[idx] if 0 <= idx < len(results) else None
    result = result if isinstance(result, dict) else {}

    if prim_upper == "RECALL":
        if sub_lower == "entity":
            return primary_person or None
        if sub_lower == "topic":
            return current_topic or None
        if sub_lower in ("experience", "wisdom"):
            return current_topic or primary_person or None
    if prim_upper == "FORMULATE":
        for key in ("goal_label", "formulate_goal", "intent"):
            v = result.get(key)
            if v:
                return str(v)
        return current_topic or None
    if prim_upper == "HYPOTHESIZE":
        for key in ("hypothesis_seed", "seed", "label"):
            v = result.get(key)
            if v:
                return str(v)
    if prim_upper == "SYNTHESIZE":
        for key in ("synthesis_label", "label", "summary"):
            v = result.get(key)
            if v:
                return str(v)
    if prim_upper == "DELEGATE" and sub_lower == "gap_fill":
        return current_topic or primary_person or None
    if prim_upper == "EVALUATE":
        quality = result.get("quality_score") or result.get("quality")
        if isinstance(quality, (int, float)):
            return f"quality={float(quality):.2f}"
    if prim_upper == "SPIRIT_SELF":
        return current_event or "self"
    if prim_upper == "INTROSPECT":
        return current_topic or "inner"
    if prim_upper == "BREAK":
        # "BREAK after N steps" is more useful than a label
        return f"after_step_{max(0, idx - 1)}"
    return None


def _result_shape(result: dict) -> dict:
    """Pick a minimal "shape" from a step's result dict."""
    shape: dict[str, Any] = {}
    for key in ("count", "found", "wisdom_found", "confidence",
                 "quality_score", "result_type"):
        if key in result:
            v = result[key]
            if isinstance(v, bool):
                shape[key] = v
            elif isinstance(v, (int, float)):
                try:
                    shape[key] = round(float(v), 3) if isinstance(v, float) else int(v)
                except (TypeError, ValueError):
                    pass
            elif isinstance(v, str):
                shape[key] = v[:24]
    return shape


def render_chain_content_prompt_section(
    outer_summary: Optional[dict], step_arguments: list[dict],
) -> str:
    """Render the "Chain content" prompt section for the teacher."""
    has_outer = bool(outer_summary)
    has_steps = bool(step_arguments)
    if not has_outer and not has_steps:
        return ""

    lines: list[str] = ["", "Chain content:"]
    if has_outer:
        os_ = outer_summary  # shorthand
        if os_.get("primary_person"):
            lines.append(f"  primary_person: {os_['primary_person']}")
        if os_.get("current_topic"):
            lines.append(f"  current_topic: {os_['current_topic']}")
        if os_.get("current_event"):
            lines.append(f"  current_event: {os_['current_event']}")
        fa = os_.get("felt_averages") or {}
        if fa:
            pieces = []
            for k in ("sentiment_avg", "arousal_avg", "relevance_avg"):
                if fa.get(k) is not None:
                    short = k.replace("_avg", "")
                    pieces.append(f"{short}={fa[k]}")
            if pieces:
                lines.append("  felt_averages: " + " ".join(pieces))
        felt = os_.get("felt_summaries") or []
        if felt:
            lines.append("  felt_summaries:")
            for s in felt:
                lines.append(f"    - {s}")
        pcb = os_.get("peer_cgn_beta") or {}
        if pcb:
            grounded = [f"{c}={v}" for c, v in pcb.items() if v is not None]
            if grounded:
                lines.append("  peer_cgn_beta: " + " ".join(grounded))
        ss = os_.get("sources_status") or {}
        if ss:
            bad = {k: v for k, v in ss.items() if v not in ("ok",)}
            if bad:
                lines.append("  sources_issues: " + str(bad))
        narr = os_.get("inner_narrative") or []
        if narr:
            lines.append("  inner_narrative:")
            for s in narr:
                lines.append(f"    - {s}")
    if has_steps:
        lines.append("  steps:")
        for sa in step_arguments:
            prim = sa.get("primitive", "")
            sub = sa.get("sub_mode", "")
            label = f"{prim}.{sub}" if sub else prim
            arg = sa.get("arg_summary", "")
            piece = f"    [{sa.get('step', 0)}] {label}"
            if arg:
                piece += f"  arg={arg}"
            shape = sa.get("result_shape") or {}
            if shape:
                shape_pieces = []
                for k in ("count", "found", "confidence", "quality_score"):
                    if k in shape:
                        shape_pieces.append(f"{k}={shape[k]}")
                if shape_pieces:
                    piece += "  " + " ".join(shape_pieces)
            lines.append(piece)

    lines.append("")
    lines.append(
        "If the primary_person + current_topic pairing is incoherent with "
        "the felt_averages or prior felt_summaries, or if the peer_cgn_beta "
        "suggests a domain was skipped that is typically relevant to this "
        "topic, you MAY add 'subject_pair_compatibility' to "
        "critique_categories and comment on it in critique_text.")
    return "\n".join(lines)
