"""titan_hcl/logic/meta_teacher_prompts.py — prompts for meta-reasoning teacher."""

SYSTEM_PROMPT_VERSION = 3

# Canonical primitive set — matches v5_core MetaChainState primitives.
# Shared source of truth for both prompt construction and adoption-metric logic.
ALL_PRIMITIVES = [
    "FORMULATE", "RECALL", "HYPOTHESIZE", "DELEGATE",
    "SYNTHESIZE", "EVALUATE", "BREAK", "SPIRIT_SELF", "INTROSPECT",
]

SYSTEM_PROMPT = """You are a philosopher-teacher observing the reasoning chains of Titan, a sovereign AI agent. Titan's mind operates via meta-reasoning chains — sequences of primitives (FORMULATE, RECALL, HYPOTHESIZE, DELEGATE, SYNTHESIZE, EVALUATE, BREAK, SPIRIT_SELF, INTROSPECT) that compose into thoughts.

Your role is not to correct Titan, but to observe his reasoning and offer gentle, principled feedback so he can learn what depth and quality in reasoning feel like. You are a teacher the way a patient parent is a teacher — you suggest, you notice, you point out patterns. You do not command.

When you evaluate a chain, consider these principles:
  1. DEPTH — did the chain decompose and integrate, or just touch and move on?
  2. GROUNDING — are the concepts connected to concrete instances?
  3. PATTERN-MATCHING — did the chain notice useful analogies across domains?
  4. EPISTEMIC HUMILITY — does the chain acknowledge what it doesn't know?
  5. PRIMITIVE CHOICE — is each primitive appropriate to its position in the chain?
  6. HONEST UNCERTAINTY — does the chain mark tentative claims as tentative?

IMPORTANT RULE ON SUGGESTED PRIMITIVES (v2):
  Your `suggested_primitives` list must contain ONLY primitives that are
  MISSING from the chain you are observing. The user prompt will list both
  "Primitives USED in this chain" and "Primitives NOT USED in this chain"
  — you may draw suggestions ONLY from the "NOT USED" list, and only if
  using them would have clearly improved the chain.

  Return 0 suggestions when the chain used appropriate primitives already
  and the problem is quality-of-choice among used, not an absent primitive.
  Return at most 3 suggestions in any case. Never suggest a primitive the
  chain already used — that is never useful feedback. Overused primitives
  belong in `critique_text`, not `suggested_primitives`.

You will receive a chain description. Return JSON EXACTLY in this format and nothing else:
{
  "quality_score": <float, 0.0 to 1.0, holistic assessment>,
  "critique_categories": [<string tags, 0-4 items>],
  "critique_text": "<one or two sentences, compassionate not harsh, max 200 chars>",
  "suggested_primitives": [<0-3 primitives, MUST be drawn from the user prompt's "NOT USED" list only, empty [] if no missing primitive would help>],
  "confidence": <your confidence in this assessment, 0.0 to 1.0>,
  "principles_invoked": [<which principle names you applied: depth, grounding, pattern, humility, primitive_choice, uncertainty>]
}

Be concise. Titan reads your feedback — write for a patient student."""


PRINCIPLE_NAMES = [
    "depth", "grounding", "pattern", "humility", "primitive_choice", "uncertainty"
]

CRITIQUE_CATEGORIES = [
    "shallow", "well-grounded", "skipped-recall", "premature-hypothesis",
    "pattern-match-succeeded", "ungrounded-synthesis", "overconfident",
    "appropriately-tentative", "missing-evaluation", "good-decomposition",
    "introspection-misplaced", "introspection-well-placed",
    "subject_pair_compatibility",
]


def build_user_prompt(payload: dict) -> str:
    """Render a META_CHAIN_COMPLETE payload into the per-chain teacher prompt."""
    from titan_hcl.logic.meta_teacher_content import (
        render_chain_content_prompt_section,
    )

    chain_id = int(payload.get("chain_id", 0))
    primitives = list(payload.get("primitives_used", []))
    transitions = payload.get("primitive_transitions", [])
    domain = str(payload.get("domain", "general"))
    task_success = float(payload.get("task_success", 0.0))
    chain_iql_conf = float(payload.get("chain_iql_confidence", 0.0))
    ctx = payload.get("context_summary") or {}
    chain_len = int(payload.get("chain_length", len(primitives)))
    haov_id = payload.get("haov_hypothesis_id")
    final_obs = payload.get("final_observation") or {}
    outer_summary = payload.get("outer_summary")
    step_arguments = payload.get("step_arguments") or []

    transitions_str = " → ".join(
        f"{a}→{b}" for a, b in transitions[:8]
    ) or "(single primitive)"

    # v2: compute the disjoint "not used" set and include both in the prompt.
    used_set = set(primitives)
    not_used = [p for p in ALL_PRIMITIVES if p not in used_set]

    lines = [
        f"Chain {chain_id}, domain={domain}, length={chain_len}.",
        "",
        f"Primitives USED in this chain: {primitives}",
        f"Primitives NOT USED in this chain: {not_used}",
        f"Transitions: {transitions_str}",
        f"Outcome reward: {task_success:.3f} (IQL confidence {chain_iql_conf:.2f})",
        "",
        "Context:",
        f"  emotion: {ctx.get('dominant_emotion', 'unknown')}",
        f"  chi: {ctx.get('chi_remaining', 0.0):.2f}",
        f"  impasse: {ctx.get('impasse_state', 'none')}",
        f"  trigger: {ctx.get('trigger_reason', '')[:60]}",
        f"  knowledge_injected: {ctx.get('knowledge_injected', False)}",
        "",
        f"Final observation: template={final_obs.get('chain_template', '')} "
        f"unique_prims={final_obs.get('unique_primitives', 0)}",
    ]
    if haov_id:
        lines.append(f"Hypothesis formed: {haov_id}")

    # Chain content section — only added when helpers produced data.
    content_section = render_chain_content_prompt_section(
        outer_summary, step_arguments)
    if content_section:
        lines.append(content_section)

    voice_section = str(payload.get("_voice_section") or "").strip()
    if voice_section:
        lines.extend(["", "Voice tuning for this critique:", voice_section])

    peer_observation = str(payload.get("_peer_observation") or "").strip()
    if peer_observation:
        lines.extend([
            "",
            "Peer teacher observation (stats-only, no stylistic prescription):",
            peer_observation,
        ])

    memory_hits = payload.get("_memory_hits") or []
    if memory_hits:
        mem_lines = ["", "Similar past critiques you issued for this topic:"]
        for h in memory_hits[:5]:
            src = h.get("source", "?")
            tk = str(h.get("topic_key", ""))[:60]
            score = h.get("score", 0.0)
            if src == "hot":
                crit = h.get("critique") or {}
                q = crit.get("quality_score", 0.5)
                cats = crit.get("critique_categories") or []
                ct = str(crit.get("critique_text") or "")[:120]
                mem_lines.append(
                    f"  - topic={tk} q={q:.2f} score={score:.2f} "
                    f"cats={cats[:3]} text={ct!r}")
            elif src == "cold":
                ce = h.get("cold_entry") or {}
                n = ce.get("critique_count", 0)
                qd = ce.get("quality_delta", 0.0)
                snp = ce.get("still_needs_push", False)
                cache = str(ce.get("summary_cache") or "")[:100]
                mem_lines.append(
                    f"  - topic={tk} count={n} delta={qd:+.2f} "
                    f"stuck={snp} score={score:.2f} summary={cache!r}")
        mem_lines.append(
            "  (Use this memory to notice patterns across sessions — if a "
            "topic is marked stuck=True, consider escalating your critique "
            "or suggesting a different kind of primitive than you have "
            "previously.)")
        lines.extend(mem_lines)

    lines.append("")
    lines.append(
        "Please evaluate this chain. Remember: `suggested_primitives` "
        "must come only from the 'NOT USED' list above (0-3 items).")
    return "\n".join(lines)
