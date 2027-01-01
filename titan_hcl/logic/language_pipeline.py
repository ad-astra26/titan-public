"""titan_hcl/logic/language_pipeline.py — Pure Language Logic Functions."""
import json
import logging
import math
import random
import re
import sqlite3
import time
from typing import Optional
from titan_hcl.logic import felt_words, lexicon, what_a_picture_says
from titan_hcl.logic.fresh_against_usual import USUAL_GAP_FROM_S, FreshAgainstUsual
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger(__name__)


# Using a word shows that he can say it, not that he knows what it means: use moves its confidence only below this. Above it only the
# checks of the lesson book do.
BY_USE_AT_MOST = 0.5
MEANING_SHARE = 0.45        # of all lessons, how many are about what a word means


def _by_use(delta: str) -> str:
    """The SQL for a word's confidence after it was used."""
    return (f"CASE WHEN confidence >= {BY_USE_AT_MOST} THEN confidence "
            f"ELSE MAX(0.0, MIN({BY_USE_AT_MOST}, confidence + {delta})) END")


# ── Vocabulary Loading ───────────────────────────────────────────────

def load_vocabulary(db_path: "str | None" = None) -> list[dict]:
    """All his words, the surest first. `feeling` is what a word feels like to him (`felt_words`), None until it was
    described.
    """
    if db_path is None:
        from titan_hcl.core.shadow_data_dir import resolve_data_path
        db_path = resolve_data_path("data/inner_memory.db")
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)        # reading never makes a file
        try:
            has = {r[1] for r in conn.execute("PRAGMA table_info(vocabulary)")}         # the language worker adds the later columns
            rows = conn.execute(
                "SELECT word, word_type, confidence, felt_tensor, "
                + ", ".join(c if c in has else "NULL" for c in ("cross_modal_conf", "meaning_contexts", "feeling"))
                + " FROM vocabulary ORDER BY confidence DESC").fetchall()
        finally:
            conn.close()
    except sqlite3.Error as e:
        logger.warning("[LanguagePipeline] his words cannot be read: %s", e)
        return []
    vocab = []
    for word, kind, confidence, tensor, grounded, meaning, feeling in rows:
        try:
            tensor = json.loads(tensor) if isinstance(tensor, str) else tensor
        except ValueError:
            tensor = None
        vocab.append({"word": word, "word_type": kind, "confidence": confidence, "felt_tensor": tensor or None,
                      "cross_modal_conf": grounded or 0.0, "meaning_contexts": meaning or "[]", "feeling": felt_words.feeling(feeling)})
    return vocab


# ── DA-Gated Exploration ─────────────────────────────────────────────

def apply_da_exploration(
    selector,
    da_level: float,
    da_setpoint: float,
) -> None:
    """Set min_confidence_override on WordSelector based on DA level."""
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
    """Reorder vocabulary so words with non-zero perturbation weights come first (descending by abs weight);
    unperturbed words follow in original order. Preserves the full vocabulary — biases selection priority without
    excluding any candidates.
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
    experience_bias=None,
    visual_context: list | None = None,
    concept_confidences: dict | None = None,
    max_level: int = 8,
    word_perturbations: dict | None = None,
) -> dict:
    """Compose a sentence from felt-state with DA-gated exploration."""
    # DA-gated exploration
    apply_da_exploration(composition_engine.selector, da_level, da_setpoint)

    # vocabulary reorder by word_perturbations bias.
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

    return result


# ── Self-Hearing Perturbation ────────────────────────────────────────


#: Typographic characters that map onto real ASCII word characters. Repair, not rejection: `let’s`
#: is a REAL word carrying 1,898 productions, and dropping it would split one word's learning
#: history across two keys.
_PUNCT_FOLD = {
    "\u2019": "'", "\u2018": "'", "\u02bc": "'",     # curly / modifier apostrophes
    "\u2010": "-", "\u2011": "-", "\u2012": "-",
    "\u2013": "-", "\u2014": "-", "\u2015": "-",     # dashes
}

_REJECT_CHARS = frozenset("<>{}|\\/_`~^$%&@#+=\u27e6\u27e7")

#: Stripped from the EDGES after folding — ordinary sentence punctuation and markdown emphasis,
#: which DO legitimately wrap real words (`**bright**`, `(word)`, `maybe…`).
_EDGE_JUNK = ".,!?\"'()[]:;*\u2026\u201c\u201d"


def normalize_word(raw: str) -> str | None:
    """Fold a raw token into a canonical vocabulary key, or reject it."""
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
    """Compute bone-conduction perturbation deltas for each word in sentence."""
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
    """Apply pre-computed perturbation deltas to body/mind state."""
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
    """Update vocabulary for words Titan just spoke (advance to producible)."""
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

    from titan_hcl.persistence import get_client
    try:
        # This connection only reads: a transaction of its own would lock out the writer it waits for.
        conn = sqlite3.connect(db_path, timeout=5.0)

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
                now_ts = time.time()
                if grounded_summary:
                    get_client(caller_name="language_pipeline").write(
                        "UPDATE vocabulary SET learning_phase='producible', "
                        "times_produced = times_produced + 1, "
                        f"confidence = {_by_use('0.02')}, "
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
                        f"confidence = {_by_use('0.02')}, "
                        "last_encountered = ? "
                        "WHERE word=?",
                        (now_ts, word),
                        table="vocabulary",
                    )
                updated += 1
                words_reinforced.append(word)
            else:
                # Auto-create word not in vocabulary
                w_type = lexicon.kind_of(word)
                if w_type is None:
                    logger.info("[LanguagePipeline] '%s' is no word — not kept", word)
                    continue
                now_ts = time.time()
                if seed_felt_tensor_json is not None:
                    # L6 housekeeping closure: seed felt_tensor from current
                    # MSL state at acquisition time (instead of NULL).
                    get_client(caller_name="language_pipeline").write(
                        "INSERT OR IGNORE INTO vocabulary "
                        "(word, word_type, confidence, learning_phase, "
                        "times_encountered, times_produced, created_at, "
                        "last_encountered, "
                        "grounded_at, grounded_felt_summary, felt_tensor) "
                        "VALUES (?, ?, 0.05, 'producible', 1, 1, ?, ?, ?, ?, ?)",
                        (word, w_type, now_ts, now_ts,
                         now_ts if grounded_summary else 0,
                         grounded_summary, seed_felt_tensor_json),
                        table="vocabulary",
                    )
                else:
                    get_client(caller_name="language_pipeline").write(
                        "INSERT OR IGNORE INTO vocabulary "
                        "(word, word_type, confidence, learning_phase, "
                        "times_encountered, times_produced, created_at, "
                        "last_encountered, "
                        "grounded_at, grounded_felt_summary) "
                        "VALUES (?, ?, 0.05, 'producible', 1, 1, ?, ?, ?, ?)",
                        (word, w_type, now_ts, now_ts,
                         now_ts if grounded_summary else 0,
                         grounded_summary),
                        table="vocabulary",
                    )
                updated += 1
                words_reinforced.append(word)
                # Register dynamic recipe if narrator available
                if narrator and hasattr(narrator, "register_dynamic_recipe"):
                    narrator.register_dynamic_recipe(word, None, word_type=w_type)

        conn.close()
    except Exception as e:
        logger.debug("[LanguagePipeline] update_vocabulary error: %s", e)

    return updated, words_reinforced


# ── Vocabulary DB Operations (extracted from CGN for consumer client migration) ──

def load_concept_from_db(db_path: str, word: str):
    """Load a word from vocabulary DB as a dict compatible with CGNConsumerClient.ground()."""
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
    """Apply a grounding action to a word in the vocabulary DB."""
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

        try:
            ft = json.loads(row[1]) if row[1] and isinstance(row[1], str) else [0.5] * 130
        except (json.JSONDecodeError, TypeError):
            ft = [0.5] * 130
        old_xm = _db_float(row[2])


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
        get_client(caller_name="language_pipeline").write(
            f"UPDATE vocabulary SET confidence={_by_use('?')}, felt_tensor=?, "
            "cross_modal_conf=?, last_encountered=? WHERE word=?",
            (float(action.confidence_delta), json.dumps(ft), new_xm, time.time(), word),
            table="vocabulary",
        )
        return True

    except Exception as e:
        logger.debug("[VocabDB] apply_grounding_action('%s') failed: %s", word, e)
        return False


# ── Language Stats ───────────────────────────────────────────────────

_WAYS_HE_GROWS = (
    "SELECT created_at FROM vocabulary WHERE created_at > ?",                                              # a new word is his
    "SELECT grounded_at FROM vocabulary WHERE grounded_at > ?",                                            # he has understood a word
    "SELECT asked_at FROM lesson_checks WHERE asked_at > ? AND is_right = 1 AND lesson_id IS NOT NULL",    # right about what he was taught
)


def _joy_of_growing(conn, now: float) -> float:
    """0 to 1: how much he has grown lately against what is usual for him, the mean over three ways he grows, and a
    fourth on top.
    """
    felt = []
    for moments in _WAYS_HE_GROWS:
        try:
            rows = conn.execute(moments, (now - USUAL_GAP_FROM_S,)).fetchall()
        except sqlite3.OperationalError as e:      # a Titan without a teacher has no table of lessons
            logger.debug("[LanguagePipeline] a way of growing cannot be read: %s", e)
            rows = []
        felt.append(FreshAgainstUsual(row[0] for row in rows).felt_share(now))
    three, since = sum(felt) / len(felt), now - USUAL_GAP_FROM_S
    fourth = FreshAgainstUsual(what_a_picture_says.when_he_grew(since)).felt_share(now)
    return three + (1.0 - three) * fourth / (len(felt) + 1)


def update_language_stats(
    db_path: "str | None" = None,  # None → data/inner_memory.db through TITAN_DATA_DIR
    cached_vocab: list | None = None,
) -> dict:
    """Query DB for language proficiency statistics."""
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
        "growth_share": 0.0,
        "_last_update": now,
    }

    if db_path is None:
        from titan_hcl.core.shadow_data_dir import resolve_data_path
        db_path = resolve_data_path("data/inner_memory.db")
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
        # 24h smoothing for outer_mind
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

        stats["growth_share"] = _joy_of_growing(conn, now)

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
    """Determine if bootstrap (first_words) teaching should trigger."""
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


# ASCII apostrophe and hyphen only. The typographic apostrophe U+2019 is deliberately NOT allowed:
# `don't` is a word, `let’sing` is unnormalised model output, and the curly quote is the tell that
# separates them. Both were in the live vocabulary.
_TEACHABLE_RE = re.compile(r"^[A-Za-z]+(?:['-][A-Za-z]+)*$")


def is_teachable_word(word: str) -> bool:
    """Is this a word we should drill? It has the shape of one and the lexicon knows it."""
    if not word or not word.strip():
        return False
    return bool(_TEACHABLE_RE.match(word.strip())) and lexicon.is_word(word)


def should_teach(
    queue_len: int,
    pending: bool,
    compositions_since: int,
    interval: int,
    time_since_last_teach: float,
    fallback_timeout: float,
    starvation_ceiling: float,
    min_interval: float = 0.0,
) -> tuple[bool, str]:
    """Decide whether to fire a teaching session, and say WHY (the reason goes in the log)."""
    if pending:
        return False, "pending"
    if time_since_last_teach >= starvation_ceiling:
        return True, f"starvation({time_since_last_teach:.0f}s>={starvation_ceiling:.0f}s)"
    if queue_len and compositions_since >= interval and time_since_last_teach >= min_interval:
        return True, f"compositions({compositions_since}>={interval})"
    if time_since_last_teach >= fallback_timeout:
        return True, f"fallback({time_since_last_teach:.0f}s>={fallback_timeout:.0f}s)"
    return False, "quiet"


def should_alert_teacher_silence(
    time_since_last_teach: float,
    threshold: float,
    already_alerted: bool,
) -> bool:
    """Should we raise the TEACHER SILENCE alarm?"""
    return (not already_alerted) and time_since_last_teach >= threshold


def select_words_to_teach(
    candidates: list,
    recently_consolidated: set,
    starving: bool,
    limit: int = 3,
) -> list:
    """Pick words to queue, filtering corruption — and never returning empty while starving."""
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
    book=None,
    again: bool = False,
) -> dict | None:
    """Build a teacher request payload (mode selection + prompt). `book`: the LessonBook that knows which word needs
    a meaning. `again`: he missed a word and gets its lesson once more, whatever else is waiting.
    """
    if not teacher_queue and not again:
        return None

    # Select teaching mode
    mode = ("meaning" if book and (again or random.random() < MEANING_SHARE)
            else teacher.select_mode(teacher_queue, cached_vocab, neuromod_state))
    if mode == "meaning":
        lesson = book.next_lesson() if book else None
        if lesson:
            asked = teacher.build_prompt(mode, [lesson], [{"word": w} for w in book.known_words()])
            return {**{k: asked[k] for k in ("prompt", "system", "mode", "max_tokens", "temperature", "original")},
                    "sentences": [], "neuromod_gate": ""}
        mode = "context"            # every word that can be asked about has its meaning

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
    """Save composition to composition_history table."""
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
    """Save teacher session record to teacher_sessions table."""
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
