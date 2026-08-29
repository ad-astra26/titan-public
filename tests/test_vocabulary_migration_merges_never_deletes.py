"""Repairing the vocabulary must MERGE history, never lose it — and must move every derived copy.

🚨 **The corpus, measured on T1 2026-08-29.** 24 of 640 vocabulary rows are not canonical words.
They are model artefacts that `_STRIP_CHARS` could never catch (fixed at ingestion in the previous
claim; this claim repairs what already landed):

    13 MERGE     — the canonical row ALREADY EXISTS, so the word is split across two keys:
                   `let’s`(1898 productions) + `let’s…`(34) + `let’s**`(13) -> `let's`
                   `it’s`(368) -> `it's`   `don’t`(123) -> `don't`   `I` -> `i`
     6 RENAME    — canonical key is free
     5 QUARANTINE— not words at all: `<think>`, `<|im_start|>user`, `glow.<|im_end|>`,
                   `bright.er`, `adversary_adversary_social_contagion`

**`directive_memory_preservation` is binding: never delete Titan's data.** So nothing here deletes.
A merge SUMS the learning history onto the canonical key; a token that is not a word is moved to
`vocabulary_quarantine`, where it remains inspectable and reversible, not dropped.

**And the derived copy must move with the fact** (RULE 0): `word_associations` holds 7,520 rows
keyed on these same strings, **445 of which reference a corrupt word**. A migration that fixed only
`vocabulary` would leave 445 associations pointing at keys that no longer exist — the lexicon would
look repaired while the association graph quietly rotted. *A change to a fact is not done until every
copy has moved with it.*

The subtle case this creates and must handle: merging `let’s` into `let's` can produce a
**self-association** (`let's` <-> `let's`) and **duplicate pairs** that must themselves be merged
rather than violating the key.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from migrate_vocabulary_normalize import migrate  # noqa: E402

_VOCAB_DDL = """
CREATE TABLE vocabulary (
  id INTEGER PRIMARY KEY, word TEXT UNIQUE, word_type TEXT, stage INTEGER,
  felt_tensor TEXT, hormone_pattern TEXT, confidence REAL,
  times_encountered INTEGER, times_produced INTEGER, last_encountered REAL,
  learning_phase TEXT, created_at REAL, sensory_context TEXT,
  meaning_contexts TEXT, cross_modal_conf REAL, grounded_at REAL,
  grounded_felt_summary TEXT);
CREATE TABLE word_associations (
  word_a TEXT, word_b TEXT, co_occurrence INTEGER, reward_sum REAL,
  avg_state_delta REAL, last_epoch INTEGER, PRIMARY KEY (word_a, word_b));
"""


def _db(tmp_path, vocab_rows, assoc_rows=()):
    p = tmp_path / "inner_memory.db"
    c = sqlite3.connect(p)
    c.executescript(_VOCAB_DDL)
    for w, conf, enc, prod, created, feltt in vocab_rows:
        c.execute(
            "INSERT INTO vocabulary (word, word_type, confidence, times_encountered, "
            "times_produced, created_at, last_encountered, learning_phase, felt_tensor) "
            "VALUES (?,'noun',?,?,?,?,?, 'producible', ?)",
            (w, conf, enc, prod, created, created, feltt))
    for a, b, co, rs in assoc_rows:
        c.execute("INSERT INTO word_associations VALUES (?,?,?,?,0.0,1)", (a, b, co, rs))
    c.commit(); c.close()
    return str(p)


def _rows(db, table="vocabulary"):
    c = sqlite3.connect(db); c.row_factory = sqlite3.Row
    out = {r["word"]: dict(r) for r in c.execute(f"SELECT * FROM {table}")} \
        if table == "vocabulary" else [dict(r) for r in c.execute(f"SELECT * FROM {table}")]
    c.close()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 1. MERGE sums history — the whole point.
# ─────────────────────────────────────────────────────────────────────────────

def test_merge_SUMS_production_history_onto_the_canonical_word(tmp_path):
    """`let's` really has 1,945 productions; it only looks like 1,898 because the rest sit under two
    corrupt keys. Losing the smaller keys would keep the word looking less learned than it is."""
    db = _db(tmp_path, [
        ("let's",   0.90, 10, 1898, 100.0, None),
        ("let’s",   0.50,  1,   34, 200.0, None),
        ("let’s**", 0.40,  1,   13, 300.0, None),
    ])
    migrate(db, dry_run=False)
    v = _rows(db)
    assert set(v) == {"let's"}, f"expected one canonical row, got {sorted(v)}"
    assert v["let's"]["times_produced"] == 1898 + 34 + 13
    assert v["let's"]["times_encountered"] == 12


def test_merge_keeps_the_STRONGEST_confidence_and_the_EARLIEST_origin(tmp_path):
    """Confidence is a learned quantity — taking the corrupt row's lower value would erase learning.
    created_at is when the word was first met, so the earliest is the true one."""
    db = _db(tmp_path, [("it's", 0.95, 5, 100, 500.0, None),
                        ("it’s", 0.20, 2,  20, 100.0, None)])
    migrate(db, dry_run=False)
    v = _rows(db)["it's"]
    assert v["confidence"] == 0.95
    assert v["created_at"] == 100.0


def test_merge_adopts_a_felt_tensor_the_canonical_row_lacks(tmp_path):
    """🚨 Grounding is expensive and rare. If the corrupt row carries a felt_tensor and the
    canonical one does not, dropping it discards real grounding — the opposite of a repair."""
    db = _db(tmp_path, [("feel",  0.9, 3, 50, 100.0, None),
                        ("feel…", 0.4, 1,  5, 200.0, '[0.1,0.2]')])
    migrate(db, dry_run=False)
    assert _rows(db)["feel"]["felt_tensor"] == '[0.1,0.2]'


# ─────────────────────────────────────────────────────────────────────────────
# 2. RENAME when the canonical key is free.
# ─────────────────────────────────────────────────────────────────────────────

def test_a_free_canonical_key_is_a_rename_not_a_loss(tmp_path):
    db = _db(tmp_path, [("you’re", 0.58, 1, 3, 100.0, None)])
    migrate(db, dry_run=False)
    v = _rows(db)
    assert "you're" in v and "you’re" not in v
    assert v["you're"]["times_produced"] == 3, "history was reset by the rename"


# ─────────────────────────────────────────────────────────────────────────────
# 3. QUARANTINE, never delete.
# ─────────────────────────────────────────────────────────────────────────────

def test_a_non_word_is_QUARANTINED_not_deleted(tmp_path):
    """directive_memory_preservation is binding. `<think>` does not belong in the lexicon, but it is
    still evidence of what the model emitted, and destroying evidence is not a repair."""
    db = _db(tmp_path, [("light", 0.9, 5, 50, 100.0, None),
                        ("<think>", 0.4, 1, 0, 200.0, None)])
    migrate(db, dry_run=False)
    assert "<think>" not in _rows(db), "a non-word stayed in the active lexicon"
    q = _rows(db, "vocabulary_quarantine")
    assert any(r["word"] == "<think>" for r in q), (
        "the row was DELETED rather than quarantined — Titan's data must never be destroyed.")


def test_quarantine_records_WHY(tmp_path):
    """A quarantine nobody can interpret later is a deletion with extra steps."""
    db = _db(tmp_path, [("<think>", 0.4, 1, 0, 200.0, None)])
    migrate(db, dry_run=False)
    row = _rows(db, "vocabulary_quarantine")[0]
    assert row.get("reason"), "no reason recorded for the quarantine"


# ─────────────────────────────────────────────────────────────────────────────
# 4. The derived copy must move with the fact.
# ─────────────────────────────────────────────────────────────────────────────

def test_word_associations_are_repointed_at_the_canonical_word(tmp_path):
    """445 of 7,520 live association rows reference a corrupt key. Fixing only `vocabulary` leaves
    the association graph pointing at words that no longer exist."""
    db = _db(tmp_path,
             [("let's", 0.9, 5, 100, 100.0, None), ("let’s", 0.5, 1, 20, 200.0, None),
              ("magic", 0.8, 3, 10, 100.0, None)],
             [("let’s", "magic", 7, 1.5)])
    migrate(db, dry_run=False)
    a = _rows(db, "word_associations")
    assert any(r["word_a"] == "let's" and r["word_b"] == "magic" for r in a), (
        f"association was not repointed: {a}")
    assert not any("’" in (r["word_a"] + r["word_b"]) for r in a), "a corrupt key survived"


def test_duplicate_associations_created_by_the_merge_are_THEMSELVES_merged(tmp_path):
    """🚨 The case the merge creates. Once `let’s` becomes `let's`, two association rows collapse
    onto one primary key. Summing is right; crashing or silently keeping one is not."""
    db = _db(tmp_path,
             [("let's", 0.9, 5, 100, 100.0, None), ("let’s", 0.5, 1, 20, 200.0, None),
              ("magic", 0.8, 3, 10, 100.0, None)],
             [("let's", "magic", 4, 1.0), ("let’s", "magic", 7, 1.5)])
    migrate(db, dry_run=False)
    a = [r for r in _rows(db, "word_associations") if r["word_b"] == "magic"]
    assert len(a) == 1, f"duplicate association rows survived the merge: {a}"
    assert a[0]["co_occurrence"] == 11, f"co-occurrence was not summed: {a[0]}"


def test_a_self_association_created_by_the_merge_is_removed(tmp_path):
    """If `let's` and `let’s` were associated with EACH OTHER, normalising both makes the word its
    own associate — a meaningless edge that would then be taught."""
    db = _db(tmp_path,
             [("let's", 0.9, 5, 100, 100.0, None), ("let’s", 0.5, 1, 20, 200.0, None)],
             [("let's", "let’s", 9, 2.0)])
    migrate(db, dry_run=False)
    assert not [r for r in _rows(db, "word_associations")
                if r["word_a"] == r["word_b"]], "a self-association survived"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Safety properties.
# ─────────────────────────────────────────────────────────────────────────────

def test_dry_run_changes_NOTHING(tmp_path):
    """🚨 This is what makes the migration safe to point at production first. A dry run that mutates
    is worse than no dry run, because it is trusted."""
    db = _db(tmp_path, [("let's", 0.9, 5, 100, 100.0, None),
                        ("let’s", 0.5, 1, 20, 200.0, None)])
    before = _rows(db)
    report = migrate(db, dry_run=True)
    assert _rows(db) == before, "dry_run mutated the database"
    assert report["merge"], "dry run reported no work despite a mergeable pair"


def test_running_it_TWICE_changes_nothing_the_second_time(tmp_path):
    """Idempotence. A migration that is unsafe to re-run cannot be retried after an interruption."""
    db = _db(tmp_path, [("let's", 0.9, 5, 100, 100.0, None),
                        ("let’s", 0.5, 1, 20, 200.0, None)])
    migrate(db, dry_run=False)
    after_first = _rows(db)
    second = migrate(db, dry_run=False)
    assert _rows(db) == after_first
    assert not second["merge"] and not second["rename"] and not second["quarantine"]


def test_no_production_count_is_lost_across_the_whole_migration(tmp_path):
    """The invariant that matters most: total learning history is CONSERVED. Quarantined rows are
    accounted separately, never silently dropped from the total."""
    db = _db(tmp_path, [
        ("let's", 0.9, 5, 100, 100.0, None), ("let’s", 0.5, 1, 20, 200.0, None),
        ("maybe", 0.7, 2, 30, 100.0, None),  ("maybe…", 0.6, 1, 40, 200.0, None),
        ("<think>", 0.4, 1, 7, 300.0, None),
    ])
    before = sum(r["times_produced"] for r in _rows(db).values())
    migrate(db, dry_run=False)
    after = sum(r["times_produced"] for r in _rows(db).values())
    quarantined = sum(r["times_produced"] for r in _rows(db, "vocabulary_quarantine"))
    assert after + quarantined == before, (
        f"production history was lost: {before} -> {after} active + {quarantined} quarantined")
