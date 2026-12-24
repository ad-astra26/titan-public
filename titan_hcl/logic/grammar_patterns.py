"""titan_hcl/logic/grammar_patterns.py — Learned Grammar Pattern Library (L8)."""
import json
import logging
import re
import sqlite3
import time
from typing import Optional
from titan_hcl.logic import lexicon
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger(__name__)

# Words that carry the sentence and never become a slot (the closed classes are known to the lexicon).
FUNCTION_WORDS = {
    "feel", "want", "need", "like", "know", "think", "see", "hear", "make", "makes", "try", "let",
}
MIN_WORDS, MAX_WORDS = 3, 12
# A sentence that speaks TO him is the teacher's own voice, not one for him to say.
TO_SOMEONE = {"you", "your", "you're", "yours", "yourself", "let's", "okay"}
FEELING_VERBS = {"feel", "am", "is", "are", "be"}
BEFORE_A_NOUN = {"a", "an", "the", "my", "this"}
# After one of these a new thought begins, so the word before it ends its own.
CLAUSE_GOES_ON = {"and", "but", "because", "so", "when", "if", "while"}

# Slot type tags
SLOT_TAG = {
    "adjective": "ADJ",
    "verb": "VERB",
    "noun": "NOUN",
    "adverb": "ADV",
}


class GrammarPatternLibrary:
    """Stores and retrieves learned grammar patterns for L8 composition."""

    def __init__(self, db_path: str = None):
        if db_path is None:  # through TITAN_DATA_DIR (kernel's per-worker data dir; tests redirect it)
            from titan_hcl.core.shadow_data_dir import resolve_data_path as _rdp  # TITAN_DATA_DIR-aware default
            db_path = _rdp("data/inner_memory.db")
        self._db_path = db_path
        self._ensure_table()
        self._cache: list[dict] = []
        self._cache_ts: float = 0

    def _connect(self):
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _ensure_table(self):
        try:
            conn = self._connect()
            conn.execute("""
                CREATE TABLE IF NOT EXISTS grammar_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    template TEXT NOT NULL UNIQUE,
                    abstract_sequence TEXT NOT NULL,
                    slot_types TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'teacher',
                    source_sentence TEXT,
                    usage_count INTEGER DEFAULT 0,
                    success_count INTEGER DEFAULT 0,
                    first_seen REAL NOT NULL,
                    last_used REAL DEFAULT 0,
                    slot_count INTEGER DEFAULT 0,
                    word_count INTEGER DEFAULT 0
                )
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug("[GrammarPatterns] Table init error: %s", e)

    def read_patterns(self, text: str) -> list[dict]:
        """One pattern per sentence of the teacher's text: words that may be swapped become slots, all others stay."""
        found = []
        for sentence in re.split(r"[.!?;\n]+", text.replace("\u2019", "'").replace("*", "")):
            words = [w.strip(",:\"'()[]{}-\u2026\u201c\u201d").lower() for w in sentence.split()]
            words = [w for w in words if w]
            if not MIN_WORDS <= len(words) <= MAX_WORDS or not set(words).isdisjoint(TO_SOMEONE):
                continue
            if words[0] != "i" and self._get_non_i_ratio() >= 0.4:
                continue  # his own voice stays the main one
            if not all(lexicon.is_word(w) for w in words):
                continue
            parts, kinds, count = [], [], {}
            for at, word in enumerate(words):
                kind = self._slot_here(words, at)
                if kind and count.get(kind, 0) < 3:
                    count[kind] = count.get(kind, 0) + 1
                    parts.append("{" + SLOT_TAG[kind] + (str(count[kind]) if count[kind] > 1 else "") + "}")
                    kinds.append(kind)
                else:
                    parts.append("I" if word == "i" else word)
            if kinds:
                template = " ".join(parts)
                found.append({"template": template, "abstract": re.sub(r"[{}\d]", "", template).upper().replace(" ", "_"),
                              "slots": kinds, "slot_count": len(kinds), "word_count": len(words), "sentence": " ".join(words)})
        return found

    @staticmethod
    def _slot_here(words: list, at: int) -> Optional[str]:
        """The kind that may stand here instead, or None when this word belongs to the sentence."""
        word = words[at]
        before = words[at - 1] if at else ""
        after = words[at + 1] if at + 1 < len(words) else ""
        if word in FUNCTION_WORDS or lexicon.is_closed(word):
            return None
        # "bright and warm": the second word has the place of the first.
        if before == "and" and at >= 2:
            before = words[at - 3] if at >= 3 and not lexicon.is_closed(words[at - 2]) else before
        clause_ends = after == "" or after in CLAUSE_GOES_ON
        if before in FEELING_VERBS and clause_ends and lexicon.can_be(word, "adjective"):
            return "adjective"
        if before in BEFORE_A_NOUN and after and not lexicon.is_closed(after) and lexicon.can_be(word, "adjective") \
                and lexicon.can_be(after, "noun"):
            return "adjective"
        if clause_ends and lexicon.can_be(word, "noun") and (
                before in ("the", "my", "this", "own") or (at >= 2 and words[at - 2] in ("the", "my", "this")
                                                    and lexicon.can_be(before, "adjective"))):
            return "noun"
        if clause_ends and before == "to" and lexicon.can_be(word, "verb") and lexicon.fits(word, "verb"):
            return "verb"
        return None

    def add_patterns(
        self,
        sentence: str,
        source: str = "teacher",
    ) -> list[str]:
        """Read the patterns out of a text and store the new ones. Returns the templates that were stored."""
        return [t for t in (self._store(p, source) for p in self.read_patterns(sentence)) if t]

    def _store(self, extracted: dict, source: str) -> Optional[str]:
        template = extracted["template"]

        # Skip patterns that match existing hardcoded L1-L7 templates
        # Normalize: lowercase, strip punctuation, collapse spaces
        from titan_hcl.logic.composition_engine import TEMPLATES
        _norm = lambda s: re.sub(r'\s+', ' ', re.sub(r'[,;.!?]', '', s.lower())).strip()
        template_norm = _norm(template)
        for level_templates in TEMPLATES.values():
            for lt in level_templates:
                if template_norm == _norm(lt):
                    return None

        try:
            conn = self._connect()
            conn.execute("""
                INSERT OR IGNORE INTO grammar_patterns
                    (template, abstract_sequence, slot_types, source,
                     source_sentence, first_seen, slot_count, word_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                template,
                extracted["abstract"],
                json.dumps(extracted["slots"]),
                source,
                extracted["sentence"][:200],
                time.time(),
                extracted["slot_count"],
                extracted["word_count"],
            ))
            conn.commit()
            inserted = conn.total_changes > 0
            conn.close()
            self._cache_ts = 0  # Invalidate cache
            if inserted:
                logger.info("[GrammarPatterns] Learned L8 pattern: '%s' (from %s)",
                            template, source)
                return template
            return None  # Already exists
        except Exception as e:
            swallow_warn('[GrammarPatterns] Store error', e,
                         key="logic.grammar_patterns.store_error", throttle=100)
            return None

    def record_usage(self, template: str, success: bool = True,
                     sentence: str = "", slots_filled: int = 0,
                     slots_total: int = 0):
        """Record that a pattern was used in composition."""
        # Quality gate: validate actual success
        if success and sentence:
            # Reject if unfilled slot markers leaked into output
            if re.search(r'\{[A-Z]+\d*\}', sentence):
                success = False
            # Reject if less than 50% of slots were filled
            elif slots_total > 0 and slots_filled < slots_total * 0.5:
                success = False

        try:
            conn = self._connect()
            if success:
                conn.execute("""
                    UPDATE grammar_patterns
                    SET usage_count = usage_count + 1,
                        success_count = success_count + 1,
                        last_used = ?
                    WHERE template = ?
                """, (time.time(), template))
            else:
                conn.execute("""
                    UPDATE grammar_patterns
                    SET usage_count = usage_count + 1,
                        last_used = ?
                    WHERE template = ?
                """, (time.time(), template))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug("[GrammarPatterns] Usage update error: %s", e)

    def get_patterns(self, min_slots: int = 1, limit: int = 50) -> list[dict]:
        """Get all stored patterns, sorted by success rate then recency."""
        # Use cache if fresh (< 60s)
        if self._cache and (time.time() - self._cache_ts) < 60:
            return [p for p in self._cache if p["slot_count"] >= min_slots]

        try:
            conn = self._connect()
            cur = conn.cursor()
            cur.execute("""
                SELECT template, source, usage_count, success_count,
                       slot_count, word_count, slot_types, first_seen
                FROM grammar_patterns
                WHERE slot_count >= ?
                ORDER BY
                    CASE WHEN usage_count > 0
                         THEN CAST(success_count AS REAL) / usage_count
                         ELSE 0.5 END DESC,
                    first_seen DESC
                LIMIT ?
            """, (min_slots, limit))
            rows = cur.fetchall()
            conn.close()
        except Exception as e:
            logger.debug("[GrammarPatterns] Fetch error: %s", e)
            return []

        patterns = []
        for template, source, usage, success, slots, words, slot_types_json, first_seen in rows:
            rate = success / max(1, usage) if usage > 0 else 0.5
            patterns.append({
                "template": template,
                "source": source,
                "usage_count": usage,
                "success_count": success,
                "success_rate": round(rate, 3),
                "slot_count": slots,
                "word_count": words,
                "slot_types": json.loads(slot_types_json) if slot_types_json else [],
            })

        self._cache = patterns
        self._cache_ts = time.time()
        return patterns

    # ── Session-level diversity tracking ──────────────────
    _session_usage: dict = {}  # template -> count this session
    _session_compositions: int = 0

    def select_template(self, vocabulary: list) -> Optional[str]:
        """Select a pattern template for L8 composition."""
        patterns = self.get_patterns(min_slots=1, limit=200)
        if not patterns:
            return None

        # Filter to patterns we can actually fill (check vocab has required types)
        vocab_types = set()
        for v in vocabulary:
            wt = v.get("word_type", "").lower()
            if wt:
                vocab_types.add(wt)

        fillable = []
        for p in patterns:
            required_types = set(p.get("slot_types", []))
            if required_types.issubset(vocab_types):
                fillable.append(p)

        if not fillable:
            return None

        import random as _rng

        weights = []
        for p in fillable:
            usage = p["usage_count"]
            rate = p["success_rate"]
            slots = p["slot_count"]
            template = p["template"]
            slot_types = p.get("slot_types", [])

            # Base weight from success rate
            base = rate + 0.1

            # Usage decay: 50 uses → weight halved, 100 uses → weight quartered
            decay = 1.0 / (1.0 + usage * 0.05)

            # Novelty bonus: never-used patterns get 50% boost
            novelty = 1.5 if usage == 0 else 1.0

            # Complexity bonus: more distinct slot types = higher weight
            unique_types = len(set(slot_types))
            complexity = 1.0 + 0.1 * unique_types

            # Retirement: 75+ uses → minimal weight (mastered)
            if usage >= 75:
                decay = 0.05

            # Session diversity: suppress if used 3+ times recently
            session_count = self._session_usage.get(template, 0)
            if session_count >= 3 and self._session_compositions < 15:
                decay *= 0.1  # Heavy suppression within session

            weight = max(0.01, base * decay * novelty * complexity)
            weights.append(weight)

        # Weighted random selection
        total = sum(weights)
        r = _rng.random() * total
        cumulative = 0.0
        for p, w in zip(fillable, weights):
            cumulative += w
            if r <= cumulative:
                selected = p["template"]
                # Track session usage
                self._session_usage[selected] = self._session_usage.get(selected, 0) + 1
                self._session_compositions += 1
                # Reset session tracking every 15 compositions
                if self._session_compositions >= 15:
                    self._session_usage.clear()
                    self._session_compositions = 0
                return selected

        return fillable[-1]["template"]

    def count(self) -> int:
        """Count total stored patterns."""
        try:
            conn = self._connect()
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM grammar_patterns")
            n = cur.fetchone()[0]
            conn.close()
            return n
        except Exception:
            return 0

    def _get_non_i_ratio(self) -> float:
        """Get ratio of non-I-starting patterns in the library."""
        try:
            conn = self._connect()
            total = conn.execute(
                "SELECT COUNT(*) FROM grammar_patterns"
            ).fetchone()[0]
            non_i = conn.execute(
                "SELECT COUNT(*) FROM grammar_patterns "
                "WHERE template NOT LIKE 'i %'"
            ).fetchone()[0]
            conn.close()
            return non_i / max(1, total)
        except Exception:
            return 0.0

    def cleanup_patterns(self) -> dict:
        """One-time template sanitization."""
        stats = {"deleted_slots": 0, "deleted_markdown": 0, "reset_rates": 0}
        try:
            conn = self._connect()

            # Delete patterns with leaked unfilled slots like {ADJ4} in the template
            # (These are corrupted — the template itself contains unfilled markers)
            cur = conn.execute(
                "SELECT id, template FROM grammar_patterns "
                "WHERE template LIKE '%{ADJ%' OR template LIKE '%{VERB%' "
                "OR template LIKE '%{NOUN%' OR template LIKE '%{ADV%'"
            )
            for row_id, template in cur.fetchall():
                if re.search(r'\{(ADJ|VERB|NOUN|ADV)[4-9]\d*\}', template):
                    from titan_hcl.persistence import get_client
                    get_client(caller_name="grammar_patterns").write(
                        "DELETE FROM grammar_patterns WHERE id = ?", (row_id,),
                        table="grammar_patterns")
                    stats["deleted_slots"] += 1

            # Delete patterns with markdown artifacts
            cur2 = conn.execute(
                "SELECT id, template FROM grammar_patterns "
                "WHERE template LIKE '%**%'"
            )
            for row_id, template in cur2.fetchall():
                from titan_hcl.persistence import get_client
                get_client(caller_name="grammar_patterns").write(
                    "DELETE FROM grammar_patterns WHERE id = ?", (row_id,),
                    table="grammar_patterns")
                stats["deleted_markdown"] += 1

            # Reset success_rate for patterns with < 3 uses (fresh exploration)
            conn.execute(
                "UPDATE grammar_patterns "
                "SET success_count = 0, usage_count = 0 "
                "WHERE usage_count > 0 AND usage_count < 3"
            )
            stats["reset_rates"] = conn.total_changes

            conn.commit()
            conn.close()
            self._cache_ts = 0  # Invalidate cache

            logger.info("[GrammarPatterns] Cleanup: deleted_slots=%d, "
                        "deleted_markdown=%d, reset_rates=%d",
                        stats["deleted_slots"], stats["deleted_markdown"],
                        stats["reset_rates"])
        except Exception as e:
            logger.warning("[GrammarPatterns] Cleanup error: %s", e)

        return stats
