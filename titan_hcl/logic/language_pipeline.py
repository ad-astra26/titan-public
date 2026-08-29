"""
titan_hcl/logic/language_pipeline.py — Pure Language Logic Functions.

Extracted from spirit_worker.py inline code. These functions have ZERO
dependencies on bus, queues, or process infrastructure. They operate on
data passed in and return results — no side effects beyond DB writes.

Used by:
  - spirit_worker.py (Phase 0 — calls these instead of inline code)
  - language_worker.py (Phase 1+ — owns these directly)

EXTRACTION SOURCE LINES refer to spirit_worker.py as of commit 22d57d0.
"""
import json
import logging
import math
import re
import sqlite3
import time
from typing import Optional
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger(__name__)


# ── Word Type Classification ─────────────────────────────────────────
# Moved from spirit_worker.py lines 59-81. Checked BEFORE suffix heuristics.

KNOWN_ADJECTIVES = {
    "good", "bad", "big", "small", "happy", "sad", "warm", "cold", "fast",
    "slow", "strong", "weak", "bright", "dark", "soft", "hard", "new", "old",
    "wise", "clear", "dear", "full", "strange", "peaceful", "important",
    "joyful", "thankful", "beautiful", "alive", "safe", "sure", "free",
    "gentle", "quiet", "deep", "high", "low", "sharp", "sweet", "wild",
}
KNOWN_INTERJECTIONS = {
    "hello", "yes", "no", "okay", "oh", "wow", "hey", "please", "thanks",
    "sorry", "hmm", "ah", "well",
}
KNOWN_ADVERBS = {
    "here", "there", "now", "then", "very", "always", "never", "often",
    "still", "also", "maybe", "perhaps", "together", "inside", "outside",
    "forward", "gently", "slowly", "quickly", "deeply",
}
KNOWN_PRONOUNS = {
    "i", "you", "we", "they", "he", "she", "it", "me", "us", "them",
    "my", "your", "our", "their", "this", "that", "something", "nothing",
    "everything", "myself", "yourself",
}


def classify_word_type(word: str) -> str:
    """Classify a word into its type using known-word sets + suffix heuristics.

    Source: spirit_worker.py lines 6258-6279.
    """
    w_lower = word.lower().strip()
    if w_lower in KNOWN_ADJECTIVES:
        return "adjective"
    if w_lower in KNOWN_INTERJECTIONS:
        return "interjection"
    if w_lower in KNOWN_ADVERBS:
        return "adverb"
    if w_lower in KNOWN_PRONOUNS:
        return "pronoun"
    # Suffix heuristics (fallback)
    if w_lower.endswith(("ful", "ous", "ive", "ish", "ent", "ant", "tic", "al", "ic")):
        return "adjective"
    if w_lower.endswith(("ness", "ment", "tion", "sion", "ity", "ance", "ence")):
        return "noun"
    if w_lower.endswith("ly") and len(w_lower) > 3:
        return "adverb"
    return "verb"  # Default fallback


# ── Vocabulary Loading ───────────────────────────────────────────────

def load_vocabulary(
    db_path: str = "./data/inner_memory.db",
    top_k: int = 100,
    explore_k: int = 28,
) -> list[dict]:
    """Load vocabulary from DB: top_k by confidence + explore_k random exploration words.

    Returns:
        List of {word, word_type, confidence, felt_tensor, cross_modal_conf} dicts.
    """
    vocab = []
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")

        # Top words by confidence
        rows_top = conn.execute(
            "SELECT word, word_type, confidence, felt_tensor, "
            "COALESCE(cross_modal_conf, 0.0), "
            "COALESCE(meaning_contexts, '[]') FROM vocabulary "
            "WHERE confidence >= 0.0 ORDER BY confidence DESC LIMIT ?",
            (top_k,)
        ).fetchall()

        # Exploration pool — random low-confidence words
        rows_explore = conn.execute(
            "SELECT word, word_type, confidence, felt_tensor, "
            "COALESCE(cross_modal_conf, 0.0), "
            "COALESCE(meaning_contexts, '[]') FROM vocabulary "
            "WHERE confidence > 0.0 AND confidence < 0.2 "
            "ORDER BY RANDOM() LIMIT ?",
            (explore_k,)
        ).fetchall()

        conn.close()

        seen = set()
        for row in list(rows_top) + list(rows_explore):
            if row[0] in seen:
                continue
            seen.add(row[0])
            ft = None
            if row[3]:
                try:
                    ft = json.loads(row[3]) if isinstance(row[3], str) else row[3]
                except Exception:
                    pass
            mc = row[5] if len(row) > 5 else "[]"
            vocab.append({
                "word": row[0], "word_type": row[1],
                "confidence": row[2], "felt_tensor": ft,
                "cross_modal_conf": row[4],
                "meaning_contexts": mc,
            })
    except Exception as e:
        logger.debug("[LanguagePipeline] load_vocabulary error: %s", e)

    return vocab


# ── DA-Gated Exploration ─────────────────────────────────────────────

def apply_da_exploration(
    selector,
    da_level: float,
    da_setpoint: float,
) -> None:
    """Set min_confidence_override on WordSelector based on DA level.

    Source: spirit_worker.py lines 4090-4103.

    When DA > setpoint, lower min_confidence to let exploration words in.
    """
    if da_level > da_setpoint and da_setpoint > 0:
        explore_ratio = min(1.0, (da_level - da_setpoint) / da_setpoint)
        selector.min_confidence_override = 0.1 * (1.0 - explore_ratio * 0.9)
    else:
        selector.min_confidence_override = None


# ── Sentence Composition ─────────────────────────────────────────────


def _reorder_vocab_by_perturbations(
    vocabulary: list,
    word_perturbations: dict,
) -> list:
    """Reorder vocabulary so words with non-zero perturbation weights come
    first (descending by abs weight); unperturbed words follow in original
    order. Preserves the full vocabulary — biases selection priority without
    excluding any candidates.

    Vocabulary entries can be plain strings OR tuples/dicts with a 'word' field
    (the legacy load_vocabulary format). We probe both shapes defensively.

    Per rFP §2.A.7 + D3 closure: composition_engine.selector picks earlier
    candidates with higher probability, so reordering = selection bias.
    """
    if not isinstance(vocabulary, list) or not vocabulary:
        return vocabulary

    def _extract_word(entry) -> str:
        if isinstance(entry, str):
            return entry.lower()
        if isinstance(entry, (tuple, list)) and entry:
            first = entry[0]
            if isinstance(first, str):
                return first.lower()
        if isinstance(entry, dict):
            w = entry.get("word") or entry.get("w")
            if isinstance(w, str):
                return w.lower()
        return ""

    # Split into (perturbed, unperturbed) preserving original order within each.
    perturbed: list[tuple[float, int, object]] = []
    unperturbed: list[tuple[int, object]] = []
    for idx, entry in enumerate(vocabulary):
        word = _extract_word(entry)
        weight = word_perturbations.get(word) if word else None
        if isinstance(weight, (int, float)) and weight != 0.0:
            perturbed.append((abs(float(weight)), idx, entry))
        else:
            unperturbed.append((idx, entry))

    if not perturbed:
        return vocabulary

    # Sort perturbed: descending by weight, ascending by original index on tie.
    perturbed.sort(key=lambda t: (-t[0], t[1]))
    return [e for _, _, e in perturbed] + [e for _, e in unperturbed]


def compose_sentence(
    composition_engine,
    state_vector: list,
    vocabulary: list,
    da_level: float = 0.5,
    da_setpoint: float = 0.5,
    grammar_validator=None,
    experience_bias=None,
    visual_context: list | None = None,
    concept_confidences: dict | None = None,
    max_level: int = 8,
    word_perturbations: dict | None = None,
) -> dict:
    """Compose a sentence from felt-state with DA-gated exploration + grammar.

    Source: spirit_worker.py lines 4090-4122.

    Track 2 D3 (v1.2.1): `word_perturbations` (dict[str, float]) — when
    provided by language_worker via WORD_PERTURBATION_HINT correlation
    (per SPEC §8.5 D-SPEC-38), the vocabulary is reordered so high-
    perturbation words appear first. This biases the composition engine's
    selector toward outer_interface_worker's narrator-recommended words
    WITHOUT excluding the full vocabulary (out-of-cache words still
    selectable, just lower priority). Closes deferral D3 from the
    Phase A+B audit — the actual SPEAK quality improvement is now
    applied, not just logged.

    Returns:
        Composition result dict {sentence, level, confidence, words_used, template, ...}
        or empty dict on failure.
    """
    # DA-gated exploration
    apply_da_exploration(composition_engine.selector, da_level, da_setpoint)

    # Track 2 D3 — vocabulary reorder by word_perturbations bias.
    if isinstance(word_perturbations, dict) and word_perturbations:
        vocabulary = _reorder_vocab_by_perturbations(vocabulary, word_perturbations)

    try:
        result = composition_engine.compose(
            state_vector, vocabulary,
            intent=None, max_level=max_level,
            experience_bias=experience_bias,
            visual_context=visual_context,
            concept_confidences=concept_confidences,
        )
    except Exception as e:
        logger.warning("[LanguagePipeline] Composition error: %s", e)
        return {}

    # Grammar validation (Broca's area)
    if grammar_validator and result.get("sentence"):
        corrected = grammar_validator.validate(result["sentence"])
        if corrected != result["sentence"]:
            logger.info("[GRAMMAR] Corrected: '%s' -> '%s'",
                        result["sentence"], corrected)
            result["sentence"] = corrected

    return result


# ── Self-Hearing Perturbation ────────────────────────────────────────

# ── Word normalisation at ingestion (2026-08-29) ────────────────────
# 🚨 23 of 640 live vocabulary entries were malformed, and not randomly: they are the exact residue
# of unfiltered model output — `let’s` (produced 1,898 times), `maybe…`, `let’s**`, `<think>`,
# `bright.er`, `adversary_adversary_social_contagion`.
#
# The guard this replaces was a character set handed to `str.strip()`, and it failed twice over:
#   1. `strip()` only removes LEADING/TRAILING characters, so the apostrophe in `let’s` and the dot
#      in `bright.er` were unreachable no matter what the set contained;
#   2. the set omits `…`, `*`, `<`, `>`, `_` — precisely what a modern model emits.
# Both failures are silent: the token is stored, counted, ranked by confidence, and eventually handed
# to the teacher to drill. The being learns its own corruption.
#
# The close inverts the guard. A blocklist of characters can only ever catch YESTERDAY's punctuation
# — the next model's formatting is by definition not on it. A word IS letters, with internal
# apostrophes and hyphens allowed; everything else is normalised into that form or rejected. Unknown
# future artefacts fail by construction rather than by being remembered.

#: Typographic characters that map onto real ASCII word characters. Repair, not rejection: `let’s`
#: is a REAL word carrying 1,898 productions, and dropping it would split one word's learning
#: history across two keys.
_PUNCT_FOLD = {
    "\u2019": "'", "\u2018": "'", "\u02bc": "'",     # curly / modifier apostrophes
    "\u2010": "-", "\u2011": "-", "\u2012": "-",
    "\u2013": "-", "\u2014": "-", "\u2015": "-",     # dashes
}

#: 🚨 Characters that mean "this token is not natural language AT ALL". Their presence REJECTS the
#: token; they are never stripped. The distinction is load-bearing: stripping `<` and `>` from
#: `<think>` yields `think`, a perfectly ordinary English word — so a lenient repair would launder an
#: LLM control token into the lexicon looking entirely legitimate. That is worse than storing
#: `<think>` verbatim, because the corruption becomes invisible.
_REJECT_CHARS = frozenset("<>{}|\\/_`~^$%&@#+=\u27e6\u27e7")

#: Stripped from the EDGES after folding — ordinary sentence punctuation and markdown emphasis,
#: which DO legitimately wrap real words (`**bright**`, `(word)`, `maybe…`).
_EDGE_JUNK = ".,!?\"'()[]:;*\u2026\u201c\u201d"


def normalize_word(raw: str) -> str | None:
    """Fold a raw token into a canonical vocabulary key, or reject it.

    Returns the lowercase canonical form, or `None` if the token is not a word.

    The acceptance test is a WHITELIST — letters, with internal `'` or `-` — so a shape nobody has
    seen yet is rejected without anyone having to add it to a list. That is the property
    the old strip()-based guard never had, and the reason `<think>` and `⟦tool_call⟧`-style tokens could
    walk into the lexicon.

    Idempotent by construction: normalising an already-normal word returns it unchanged, so a word
    cannot acquire two keys depending on how many times it passed through.
    """
    if not raw:
        return None
    word = str(raw).strip()
    if not word:
        return None
    # Reject before repairing: a token carrying structural characters is not a word wearing
    # punctuation, and "repairing" it invents a word that was never said.
    if _REJECT_CHARS.intersection(word):
        return None
    for bad, good in _PUNCT_FOLD.items():
        word = word.replace(bad, good)
    word = word.strip(_EDGE_JUNK).lower()
    if not word:
        return None
    # Whitelist: letters, optionally joined by single internal ' or -.
    if not _TEACHABLE_RE.match(word):
        return None
    return word


def compute_perturbation_deltas(
    narrator,
    sentence: str,
) -> list[dict]:
    """Compute bone-conduction perturbation deltas for each word in sentence.

    Source: spirit_worker.py lines 4272-4298.

    Does NOT apply them — caller applies to body_state/mind_state.

    Returns:
        List of {word, inner_body: [5D], inner_mind: [15D]} dicts.
    """
    deltas = []
    if not sentence or not narrator:
        return deltas

    for raw_word in sentence.split():
        # normalize_word replaces the strip()-based guard: strip() could not reach INTERNAL
        # characters (`let’s`, `bright.er`) and its character set omitted …, *, < and >.
        word = normalize_word(raw_word)
        if word is None:
            continue
        if not word or len(word) < 3:
            continue
        perturb = narrator.get_word_perturbation(word)
        if perturb:
            deltas.append({
                "word": word,
                "inner_body": perturb.get("inner_body", []),
                "inner_mind": perturb.get("inner_mind", []),
            })

    return deltas


def apply_perturbation_deltas(
    deltas: list[dict],
    body_values: list,
    mind_values: list,
    strength: float = 0.5,
) -> int:
    """Apply pre-computed perturbation deltas to body/mind state.

    Source: spirit_worker.py lines 4284-4296.

    Args:
        deltas: From compute_perturbation_deltas()
        body_values: body_state["values"] (5D) — modified in place
        mind_values: mind_state["values_15d"] (15D) — modified in place
        strength: Perturbation strength (0.5 = bone conduction, 0.4 = teacher)

    Returns:
        Number of words that had perturbations applied.
    """
    reinforced = 0
    for delta in deltas:
        ib = delta.get("inner_body", [])
        im = delta.get("inner_mind", [])
        applied = False
        for i, v in enumerate(ib):
            if v != 0 and i < len(body_values):
                body_values[i] = max(0.0, min(1.0, body_values[i] + v * strength))
                applied = True
        for i, v in enumerate(im):
            if v != 0 and i < len(mind_values):
                mind_values[i] = max(0.0, min(1.0, mind_values[i] + v * strength))
                applied = True
        if applied:
            reinforced += 1
    return reinforced


# ── Vocabulary Update After SPEAK ────────────────────────────────────

def update_vocabulary_after_speak(
    db_path: str,
    narrator,
    sentence: str,
    neuromods: dict | None = None,
    emotion: str = "",
    *,
    msl_attention: dict | None = None,
    msl_concept_confidences: dict | None = None,
) -> tuple[int, list[str]]:
    """Update vocabulary for words Titan just spoke (advance to producible).

    Source: spirit_worker.py lines 4305-4347.

    When a word's `learning_phase` transitions from non-producible to
    'producible' for the first time, capture the felt-state at that moment
    via `grounded_at` + `grounded_felt_summary` (rFP_x_voice_enrichment §4.5,
    Phase 1 GROUNDED_TODAY Pool A source).

    L6 housekeeping (2026-05-26): when ``msl_attention`` and/or
    ``msl_concept_confidences`` are supplied, brand-new words (the
    INSERT branch below) get their ``felt_tensor`` column seeded from
    current MSL state via ``vocabulary_grounding.seed_new_word_felt_tensor``
    instead of left NULL. Existing words are not touched (the UPDATE
    branch is reinforcement-only).

    Returns:
        (words_updated, list_of_words_reinforced)
    """
    updated = 0
    words_reinforced = []

    if not sentence:
        return updated, words_reinforced

    grounded_summary = ""
    if neuromods or emotion:
        try:
            from titan_hcl.logic.social_x.felt_state import compact_felt_summary
            grounded_summary = compact_felt_summary(neuromods, emotion)
        except Exception:
            grounded_summary = ""

    # L6: precompute MSL-seeded felt_tensor once per call (same for every
    # new word in this sentence — they all share the Titan's current
    # state at acquisition time). None if no MSL state supplied.
    seed_felt_tensor_json: str | None = None
    if msl_attention or msl_concept_confidences:
        try:
            from titan_hcl.logic.vocabulary_grounding import (
                seed_new_word_felt_tensor,
            )
            seed_felt_tensor_json = seed_new_word_felt_tensor(
                msl_attention, msl_concept_confidences)
        except Exception as e:
            logger.debug("[LanguagePipeline] MSL seed failed: %s", e)
            seed_felt_tensor_json = None

    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")

        for raw_word in sentence.split():
            # normalize_word replaces the strip()-based guard: strip() could not reach INTERNAL
            # characters (`let’s`, `bright.er`) and its set omitted …, *, < and >. It also
            # subsumes the markdown strip that used to follow this line.
            word = normalize_word(raw_word)
            if word is None or len(word) < 2:
                continue
            # Reject leaked slot tags (adj4, verb2, noun3 etc.)
            if re.match(r'^(adj|verb|noun|adv)\d*$', word, re.IGNORECASE):
                continue
            # Reject single-char words except "i" and "a"
            if len(word) < 2 and word not in ("i", "a"):
                continue

            # Check if word exists
            row = conn.execute(
                "SELECT word, confidence, learning_phase FROM vocabulary WHERE word=?",
                (word,)
            ).fetchone()

            if row:
                # Advance to producible + increment times_produced.
                # Capture felt-state at the producible-transition moment if
                # this is the first time crossing into 'producible'.
                first_producible = (row[2] != "producible")
                from titan_hcl.persistence import get_client
                # Backfill-forward (rFP §4.5: "existing rows degrade
                # gracefully until backfilled forward"). Cover BOTH the
                # first-transition case AND retroactive backfill of words
                # that were already 'producible' before Phase 1 deploy and
                # have grounded_at=0. COALESCE/NULLIF guards keep an
                # already-set grounded_at intact (felt-state at the FIRST
                # capture wins, not re-overwritten on every speak).
                # last_encountered marks the SPEAK event itself (every
                # touch advances watermark — Bug A closure 2026-05-13:
                # was missing here while update_word_learning at
                # inner_memory.py:577 sets it correctly, but SPEAK is
                # by far the most-frequent vocabulary touch path).
                now_ts = time.time()
                if grounded_summary:
                    get_client(caller_name="language_pipeline").write(
                        "UPDATE vocabulary SET learning_phase='producible', "
                        "times_produced = times_produced + 1, "
                        "confidence = MIN(1.0, confidence + 0.02), "
                        "last_encountered = ?, "
                        "grounded_at = COALESCE(NULLIF(grounded_at, 0), ?), "
                        "grounded_felt_summary = "
                        "  COALESCE(NULLIF(grounded_felt_summary, ''), ?) "
                        "WHERE word=?",
                        (now_ts, now_ts, grounded_summary, word),
                        table="vocabulary",
                    )
                else:
                    get_client(caller_name="language_pipeline").write(
                        "UPDATE vocabulary SET learning_phase='producible', "
                        "times_produced = times_produced + 1, "
                        "confidence = MIN(1.0, confidence + 0.02), "
                        "last_encountered = ? "
                        "WHERE word=?",
                        (now_ts, word),
                        table="vocabulary",
                    )
                updated += 1
                words_reinforced.append(word)
            else:
                # Auto-create word not in vocabulary
                w_type = classify_word_type(word)
                now_ts = time.time()
                if seed_felt_tensor_json is not None:
                    # L6 housekeeping closure: seed felt_tensor from current
                    # MSL state at acquisition time (instead of NULL).
                    conn.execute(
                        "INSERT OR IGNORE INTO vocabulary "
                        "(word, word_type, confidence, learning_phase, "
                        "times_encountered, times_produced, created_at, "
                        "last_encountered, "
                        "grounded_at, grounded_felt_summary, felt_tensor) "
                        "VALUES (?, ?, 0.05, 'producible', 1, 1, ?, ?, ?, ?, ?)",
                        (word, w_type, now_ts, now_ts,
                         now_ts if grounded_summary else 0,
                         grounded_summary, seed_felt_tensor_json)
                    )
                else:
                    conn.execute(
                        "INSERT OR IGNORE INTO vocabulary "
                        "(word, word_type, confidence, learning_phase, "
                        "times_encountered, times_produced, created_at, "
                        "last_encountered, "
                        "grounded_at, grounded_felt_summary) "
                        "VALUES (?, ?, 0.05, 'producible', 1, 1, ?, ?, ?, ?)",
                        (word, w_type, now_ts, now_ts,
                         now_ts if grounded_summary else 0,
                         grounded_summary)
                    )
                updated += 1
                words_reinforced.append(word)
                # Register dynamic recipe if narrator available
                if narrator and hasattr(narrator, "register_dynamic_recipe"):
                    narrator.register_dynamic_recipe(word, None, word_type=w_type)

        conn.commit()
        conn.close()
    except Exception as e:
        logger.debug("[LanguagePipeline] update_vocabulary error: %s", e)

    return updated, words_reinforced


# ── Vocabulary DB Operations (extracted from CGN for consumer client migration) ──

def load_concept_from_db(db_path: str, word: str):
    """Load a word from vocabulary DB as a dict compatible with CGNConsumerClient.ground().

    Returns dict with ConceptFeatures-compatible fields, or None.
    Extracted from ConceptGroundingNetwork.load_concept() for use without
    a local CGN instance.
    """
    import numpy as np

    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        row = conn.execute(
            "SELECT word, felt_tensor, confidence, times_encountered, "
            "times_produced, learning_phase, created_at, "
            "COALESCE(sensory_context, '[]'), "
            "COALESCE(meaning_contexts, '[]'), "
            "COALESCE(cross_modal_conf, 0.0) "
            "FROM vocabulary WHERE word=?", (word,)).fetchone()
        conn.close()

        if not row:
            return None

        # Defensive parsing
        try:
            ft_raw = row[1]
            if isinstance(ft_raw, bytes):
                ft = [0.5] * 130
            elif ft_raw:
                ft = json.loads(ft_raw)
            else:
                ft = [0.5] * 130
        except (json.JSONDecodeError, TypeError):
            ft = [0.5] * 130

        try:
            contexts = json.loads(row[7]) if row[7] and isinstance(row[7], str) else []
        except (json.JSONDecodeError, TypeError):
            contexts = []

        try:
            meanings = json.loads(row[8]) if row[8] and isinstance(row[8], str) else []
        except (json.JSONDecodeError, TypeError):
            meanings = []

        associations = {}
        for m in meanings:
            for a in m.get("associations", []):
                if isinstance(a, (list, tuple)) and len(a) >= 2:
                    associations[a[0]] = associations.get(a[0], 0) + 0.1

        age = int((time.time() - (row[6] or time.time())) / 1.15)

        return {
            "concept_id": word,
            "embedding": np.array(ft, dtype=np.float32),
            "confidence": row[2],
            "encounter_count": row[3],
            "production_count": row[4],
            "context_history": [{"ctx": c} for c in contexts[-10:]],
            "associations": associations,
            "age_epochs": max(0, age),
            "cross_modal_conf": row[9],
            "meaning_contexts": meanings,
            "extra": {"learning_phase": row[5]},
        }
    except Exception as e:
        logger.debug("[VocabDB] load_concept('%s') failed: %s", word, e)
        return None


def apply_grounding_action_to_db(db_path: str, word: str, action,
                                  state_132d=None) -> bool:
    """Apply a grounding action to a word in the vocabulary DB.

    Args:
        db_path: path to inner_memory.db
        word: vocabulary word
        action: GroundingAction or LocalGroundingResult (same field names)
        state_132d: optional 132D state vector for tensor plasticity blending

    Extracted from ConceptGroundingNetwork.apply_grounding_action().
    """
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        row = conn.execute(
            "SELECT confidence, felt_tensor, "
            "COALESCE(cross_modal_conf, 0.0), "
            "COALESCE(sensory_context, '[]') "
            "FROM vocabulary WHERE word=?", (word,)).fetchone()

        if not row:
            conn.close()
            return False

        def _db_float(v, default=0.0):
            if isinstance(v, dict):
                return float(v.get("confidence", v.get("level", default)))
            if isinstance(v, bytes):
                import struct as _st
                try: return _st.unpack('<f', v)[0]
                except Exception: return default
            try: return float(v) if v is not None else default
            except (TypeError, ValueError): return default

        old_conf = _db_float(row[0])
        try:
            ft = json.loads(row[1]) if row[1] and isinstance(row[1], str) else [0.5] * 130
        except (json.JSONDecodeError, TypeError):
            ft = [0.5] * 130
        old_xm = _db_float(row[2])

        # Apply confidence delta
        new_conf = max(0.0, min(1.0, old_conf + float(action.confidence_delta)))

        # Apply tensor plasticity
        if action.tensor_plasticity > 0.01 and state_132d is not None:
            p = action.tensor_plasticity
            for i in range(min(len(ft), len(state_132d), 130)):
                ft[i] = ft[i] * (1 - p) + float(state_132d[i]) * p

        # Update cross_modal_conf
        xm_boost = 0.0
        action_name = getattr(action, "action_name", "reinforce")
        if action_name in ("reinforce", "deepen", "consolidate"):
            xm_boost = 0.01
        elif action_name == "differentiate":
            xm_boost = 0.02
        new_xm = min(1.0, old_xm + xm_boost)

        conn.close()
        from titan_hcl.persistence import get_client
        # apply_grounding_action is also a vocabulary touch — advance
        # last_encountered (Bug A closure 2026-05-13).
        get_client(caller_name="language_pipeline").write(
            "UPDATE vocabulary SET confidence=?, felt_tensor=?, "
            "cross_modal_conf=?, last_encountered=? WHERE word=?",
            (new_conf, json.dumps(ft), new_xm, time.time(), word),
            table="vocabulary",
        )
        return True

    except Exception as e:
        logger.debug("[VocabDB] apply_grounding_action('%s') failed: %s", word, e)
        return False


# ── Language Stats ───────────────────────────────────────────────────

def update_language_stats(
    db_path: str = "./data/inner_memory.db",
    cached_vocab: list | None = None,
) -> dict:
    """Query DB for language proficiency statistics.

    Source: spirit_worker.py lines 3165-3194.

    Returns:
        Dict with vocab_total, vocab_producible, avg_confidence, etc.
    """
    now = time.time()
    stats = {
        "vocab_total": 0,
        "vocab_producible": 0,
        "vocab_contextual": 0,
        "avg_confidence": 0.0,
        "max_confidence": 0.0,
        "recent_words": [],
        "teacher_sessions_last_hour": 0,
        "teacher_sessions_last_day": 0,
        "composition_level": "L1",
        "_last_update": now,
    }

    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        conn.execute("PRAGMA journal_mode=WAL")

        total = conn.execute("SELECT COUNT(*) FROM vocabulary").fetchone()[0]
        prod = conn.execute(
            "SELECT COUNT(*) FROM vocabulary WHERE learning_phase='producible'"
        ).fetchone()[0]
        avg = conn.execute(
            "SELECT AVG(confidence) FROM vocabulary WHERE confidence > 0"
        ).fetchone()[0] or 0
        max_conf = conn.execute(
            "SELECT MAX(confidence) FROM vocabulary"
        ).fetchone()[0] or 0
        recent = conn.execute(
            "SELECT word, confidence FROM vocabulary ORDER BY created_at DESC LIMIT 5"
        ).fetchall()

        # Teacher sessions in last hour (per_hour) + last day (per_day —
        # SPEC §23.8 D-SPEC-87 Phase 3.F 24h smoothing for outer_mind
        # willing[14] exploration_drive).
        sessions = 0
        sessions_day = 0
        try:
            sessions = conn.execute(
                "SELECT COUNT(*) FROM teacher_sessions WHERE created_at > ?",
                (now - 3600,)
            ).fetchone()[0]
            sessions_day = conn.execute(
                "SELECT COUNT(*) FROM teacher_sessions WHERE created_at > ?",
                (now - 86400,)
            ).fetchone()[0]
        except Exception:
            pass  # Table may not exist yet

        # Composition level from actual recent compositions (before closing conn)
        _comp_max_level = 8
        try:
            _comp_row = conn.execute(
                "SELECT MAX(level) FROM (SELECT level FROM composition_history "
                "ORDER BY rowid DESC LIMIT 50)"
            ).fetchone()
            if _comp_row and _comp_row[0]:
                _comp_max_level = _comp_row[0]
        except Exception:
            pass

        conn.close()

        stats["vocab_total"] = total
        stats["vocab_producible"] = prod
        stats["vocab_contextual"] = total - prod
        stats["avg_confidence"] = round(avg, 3)
        stats["max_confidence"] = round(max_conf, 3)
        stats["recent_words"] = [
            {"word": r[0], "confidence": round(r[1], 3)} for r in recent
        ]
        stats["teacher_sessions_last_hour"] = sessions
        stats["teacher_sessions_last_day"] = sessions_day

        # Composition level from actual recent data
        vocab_size = len(cached_vocab) if cached_vocab else total
        if vocab_size >= 50:
            stats["composition_level"] = f"L{min(9, max(1, _comp_max_level))}"
        else:
            stats["composition_level"] = f"L{min(8, max(1, vocab_size // 5))}"

    except Exception as e:
        logger.debug("[LanguagePipeline] update_language_stats error: %s", e)

    return stats


# ── Bootstrap Logic ──────────────────────────────────────────────────

def should_bootstrap(
    vocab_size: int,
    bootstrap_speak_attempts: int,
    compositions_since_teach: int,
    teacher_queue_empty: bool,
    teacher_pending: bool,
    last_bootstrap_trigger: float,
    threshold: int = 50,
    cooldown_s: float = 60,
) -> bool:
    """Determine if bootstrap (first_words) teaching should trigger.

    Source: spirit_worker.py lines 3201-3213.

    Returns True when vocabulary is small and SPEAK keeps failing.
    """
    now = time.time()

    # Not enough time since last bootstrap
    if now - last_bootstrap_trigger < cooldown_s:
        return False

    # Don't bootstrap while teacher is pending or queue has items
    if teacher_pending or not teacher_queue_empty:
        return False

    # Vocabulary above threshold — no bootstrap needed
    if vocab_size >= threshold:
        return False

    # Bootstrap conditions:
    # 1. SPEAK attempted 3+ times with no vocab
    # 2. OR: 0 compositions in 5+ min and low vocab
    speak_stuck = bootstrap_speak_attempts >= 3
    idle_stuck = (
        compositions_since_teach == 0
        and now - last_bootstrap_trigger > 300
    )

    return speak_stuck or idle_stuck


# ── Teacher Request Building ─────────────────────────────────────────

# ── Teaching liveness (2026-08-29) ──────────────────────────────────
# 🚨 These four helpers exist because the teacher went SILENT FOR 54 HOURS on T1 and nothing
# noticed. The trigger, the time fallback, the bootstrap and the silence ALARM were four separate
# expressions that all happened to be gated on `teacher_queue` being non-empty, so a single empty
# list closed every exit at once — including the alarm, whose own message is "Investigate why
# trigger conditions never met" and which could not fire in the state where they are never met.
#
# The close is deliberately a guaranteed-progress INVARIANT rather than a fifth gate: a fifth gate
# can close too. Past `starvation_ceiling` the teacher teaches unconditionally, and the alarm is
# decoupled from the queue entirely so it reports on TIME ALONE.
#
# They live here, next to `should_bootstrap`, and NOT inline in the worker, because the whole defect
# was four inline copies of one decision drifting into agreeing by accident. One decision, one home,
# testable without a running bus.

# ASCII apostrophe and hyphen only. The typographic apostrophe U+2019 is deliberately NOT allowed:
# `don't` is a word, `let’sing` is unnormalised model output, and the curly quote is the tell that
# separates them. Both were in the live vocabulary.
_TEACHABLE_RE = re.compile(r"^[A-Za-z]+(?:['-][A-Za-z]+)*$")


def is_teachable_word(word: str) -> bool:
    """Is this a word we should drill, or vocabulary corruption?

    The live T1 vocabulary's LOWEST-confidence rows — exactly the ones the refill reaches first —
    were `feeldeas`, `let'sing`, `feel...`, `feelt`. Teaching those trains the being on its own
    corruption.

    ⚠️ **Scope, stated because it is easy to over-trust:** this is a CHARACTER check. It rejects
    ellipses, typographic quotes, digits, whitespace and empties. It CANNOT reject `feeldeas` or
    `feelt` — those are character-legal and only a lexicon could catch them. They come from a broken
    word-CREATION path, which is a separate defect with its own fix. A filter quietly widened into
    guessing at semantics would start eating real words, and starving the teacher through a new door
    while looking like hygiene is worse than not filtering at all.
    """
    if not word or not word.strip():
        return False
    return bool(_TEACHABLE_RE.match(word.strip()))


def should_teach(
    queue_len: int,
    pending: bool,
    compositions_since: int,
    interval: int,
    time_since_last_teach: float,
    fallback_timeout: float,
    starvation_ceiling: float,
) -> tuple[bool, str]:
    """Decide whether to fire a teaching session, and say WHY (the reason goes in the log).

    Three ways to teach, in ascending order of desperation:

    1. **compositions** — the healthy path: enough new compositions have accumulated.
    2. **fallback** — the deadline: nothing has been taught in `fallback_timeout`. Note this is
       evaluated on TIME, independently of the queue. The old code wrote
       `teacher_queue and (comp >= interval or since >= fallback)`, and Python short-circuits, so an
       empty queue meant the deadline was never even read. Measured consequence: 195,060 s of
       silence against an 1,800 s guarantee.
    3. **starvation** — the invariant: past `starvation_ceiling` we teach no matter what. An empty
       queue is a reason to go FIND something to teach, never a reason to stop teaching.

    `pending` still blocks all three, and that guard is load-bearing: it means a request is already
    in flight, and firing again stacks duplicate LLM calls. The same worker's WORD_ASSOCIATION loop
    issued 9,042 requests in six hours once its cadence guard failed — an ungated loop compounds fast.
    """
    if pending:
        return False, "pending"
    if time_since_last_teach >= starvation_ceiling:
        return True, f"starvation({time_since_last_teach:.0f}s>={starvation_ceiling:.0f}s)"
    if queue_len and compositions_since >= interval:
        return True, f"compositions({compositions_since}>={interval})"
    if time_since_last_teach >= fallback_timeout:
        return True, f"fallback({time_since_last_teach:.0f}s>={fallback_timeout:.0f}s)"
    return False, "quiet"


def should_alert_teacher_silence(
    time_since_last_teach: float,
    threshold: float,
    already_alerted: bool,
) -> bool:
    """Should we raise the TEACHER SILENCE alarm?

    🚨 **On TIME ALONE.** The previous version was `teacher_queue and since >= threshold`, which
    shares the disqualifying condition of the trigger it watches — so it was structurally incapable
    of firing in the one state it exists to report. Silence became indistinguishable from health,
    which is the whole reason 54 hours passed without anyone knowing.

    `already_alerted` is edge-triggering, not a second gate: an alarm that repeats every second is
    an alarm that gets muted, and a muted alarm is worse than none because it still looks like
    protection.
    """
    return (not already_alerted) and time_since_last_teach >= threshold


def select_words_to_teach(
    candidates: list,
    recently_consolidated: set,
    starving: bool,
    limit: int = 3,
) -> list:
    """Pick words to queue, filtering corruption — and never returning empty while starving.

    `recently_consolidated` stops the teacher re-drilling one word forever (the failure mode
    WORD_ASSOCIATION demonstrated 9,042 times on a single pair). But it has no expiry despite its
    name, and the candidate ordering (`ORDER BY confidence ASC`) is STABLE, so the words that most
    need teaching are the first ones added and then excluded permanently: 0 refill events in 48 h
    against 194 eligible words.

    So the exclusion is advisory, not absolute. While starving it is ignored outright — better to
    re-teach a word than to teach nothing, and "nothing" is the state that actually occurred.
    """
    picked = []
    for c in candidates:
        word = c.get("word") if isinstance(c, dict) else None
        if not word or not is_teachable_word(word):
            continue
        if not starving and word in recently_consolidated:
            continue
        picked.append(c)
        if len(picked) >= limit:
            break
    return picked


def build_teacher_request(
    teacher,
    teacher_queue: list,
    cached_vocab: list,
    neuromod_state: dict,
    concept_confidences: dict | None = None,
    recent_questions: list | None = None,
    patterns_to_avoid: list | None = None,
) -> dict | None:
    """Build a teacher request payload (mode selection + prompt).

    Source: spirit_worker.py lines 3248-3305.

    Returns:
        Dict with {prompt, system, mode, max_tokens, original, sentences, neuromod_gate}
        or None if teacher shouldn't fire.
    """
    if not teacher_queue:
        return None

    # Select teaching mode
    mode = teacher.select_mode(teacher_queue, cached_vocab, neuromod_state)
    if not mode:
        return None

    # Build prompt with concept confidences
    prompt_data = teacher.build_prompt(
        mode, teacher_queue, cached_vocab,
        patterns_to_avoid=patterns_to_avoid or [],
        concept_confidences=concept_confidences or {},
        recent_questions=recent_questions or [],
    )

    if not prompt_data or not prompt_data.get("prompt"):
        return None

    # Build sentences list for response handler
    sentences = [q.get("sentence", "") for q in teacher_queue]

    return {
        "prompt": prompt_data["prompt"],
        "system": prompt_data.get("system", ""),
        "mode": mode,
        "max_tokens": prompt_data.get("max_tokens", 100),
        "temperature": prompt_data.get("temperature", 0.4),
        "original": sentences[0] if sentences else "",
        "sentences": sentences,
        "neuromod_gate": prompt_data.get("neuromod_gate", ""),
    }


# ── Composition History Persistence ──────────────────────────────────

def persist_composition(
    db_path: str,
    sentence: str,
    level: int,
    template: str,
    words_used: list,
    confidence: float,
    slots_filled: int,
    slots_total: int,
    epoch_id: int,
    state_resonance: float = 0.0,
) -> bool:
    """Save composition to composition_history table.

    Source: spirit_worker.py lines 4142-4169.
    """
    try:
        from titan_hcl.persistence import get_client
        res = get_client(caller_name="language_pipeline").write(
            "INSERT INTO composition_history "
            "(timestamp, epoch_id, level, template, sentence, words_used, "
            "confidence, slots_filled, slots_total, intent, stage, state_resonance) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), epoch_id, level, template, sentence,
             json.dumps(words_used), confidence, slots_filled, slots_total,
             "", "", state_resonance),
            table="composition_history",
        )
        return res.ok
    except Exception as e:
        swallow_warn('[LanguagePipeline] persist_composition error', e,
                     key="logic.language_pipeline.persist_composition_error", throttle=100)
        return False


# ── Teacher Session Persistence ──────────────────────────────────────

def persist_teacher_session(
    db_path: str,
    mode: str,
    original: str,
    teacher_response: str,
    words_recognized: int,
    correction: str | None = None,
    pattern_hash: str | None = None,
    neuromod_gate: str = "",
    epoch_id: int = 0,
) -> bool:
    """Save teacher session record to teacher_sessions table.

    Source: spirit_worker.py lines 6368-6410.
    """
    try:
        # Ensure table exists (DDL via direct, one-time)
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS teacher_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL, mode TEXT, original_sentence TEXT,
                teacher_response TEXT, words_recognized INTEGER,
                correction TEXT, pattern_hash TEXT, neuromod_gate TEXT,
                epoch_id INTEGER
            )
        """)
        conn.commit()
        conn.close()
        from titan_hcl.persistence import get_client
        res = get_client(caller_name="language_pipeline").write(
            "INSERT INTO teacher_sessions "
            "(timestamp, mode, original_sentence, teacher_response, "
            "words_recognized, correction, pattern_hash, neuromod_gate, "
            "epoch_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), mode, original, teacher_response,
             words_recognized, correction, pattern_hash, neuromod_gate,
             epoch_id),
            table="teacher_sessions",
        )
        return res.ok
    except Exception as e:
        swallow_warn('[LanguagePipeline] persist_teacher_session error', e,
                     key="logic.language_pipeline.persist_teacher_session_error", throttle=100)
        return False
