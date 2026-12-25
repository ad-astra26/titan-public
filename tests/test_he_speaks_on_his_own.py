"""The urge to speak becomes one sentence, and then he is quiet until it has grown again."""
from __future__ import annotations

import json
import queue
import sqlite3
import time

import pytest

from titan_hcl import bus
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.modules import cognitive_worker, expression_worker, language_worker

FULL = {"CREATIVITY": 0.52, "REFLECTION": 0.52, "EMPATHY": 0.52}
FELT = [0.5 + 0.003 * i for i in range(132)]


def _sent(q, msg_type):
    out = [m for m in list(q.queue) if m["type"] == msg_type]
    return out


# ── the urge ──────────────────────────────────────────────────────────────────────────────────────

def _tick(manager, q, overlay, dreaming=False, levels=FULL):
    expression_worker._drive_evaluate_all(
        manager, dict(levels), expression_worker._CompositeMetaCgnEdgeHolder(), q, "expression_worker",
        dream_state_gates_fire=dreaming, consume_overlay=overlay)


def test_one_urge_asks_once_and_uses_up_what_drove_it():
    manager, q, overlay = expression_worker._init_expression_manager(), queue.Queue(), {}
    _tick(manager, q, overlay)
    _tick(manager, q, overlay)                       # the same levels, a moment later
    asked = _sent(q, bus.SPEAK_REQUEST_PENDING)
    assert [m["dst"] for m in asked] == ["cognitive_worker"] and asked[0]["payload"]["urge"] >= 0.5
    used = [m["payload"]["consumption"] for m in _sent(q, bus.HORMONE_CONSUME) if m["payload"]["composite"] == "SPEAK"]
    assert len(used) == 1 and all(used[0][h] > 0 for h in FULL)
    assert manager.composites["SPEAK"]._fire_count == 1


def test_he_does_not_speak_in_a_dream():
    q = queue.Queue()
    _tick(expression_worker._init_expression_manager(), q, {}, dreaming=True)
    assert not _sent(q, bus.SPEAK_REQUEST_PENDING)


# ── the asking ────────────────────────────────────────────────────────────────────────────────────

def _epoch(state_refs, q):
    cognitive_worker._drive_one_epoch(
        state_refs, {}, consciousness={"latest_epoch": {"state_vector": list(FELT), "epoch_id": 7}}, coordinator=None,
        pi_monitor=None, reasoning_engine=None, meta_engine=None, neuromod_reader=None, send_queue=q, name="cognitive_worker")


def _urge(age=0.0):
    return {"_speak_pending_from_bus": {"urge": 0.51, "hormones": dict(FULL), "ts": time.time() - age}}


def test_the_next_epoch_asks_for_one_sentence(titan_data_dir):
    q, refs = queue.Queue(), _urge(age=12.0)         # an epoch lasts about 11 s: the urge must live until the next one
    _epoch(refs, q)
    _epoch(refs, q)
    asked = _sent(q, bus.SPEAK_REQUEST)
    assert len(asked) == 1 and asked[0]["dst"] == "language"
    assert asked[0]["payload"]["state_132d"] == FELT


def test_an_old_urge_has_passed(titan_data_dir):
    q = queue.Queue()
    _epoch(_urge(age=120.0), q)
    assert not _sent(q, bus.SPEAK_REQUEST)


# ── the sentence ──────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def his_db(titan_data_dir):
    path = str(titan_data_dir / "inner_memory.db")
    store = InnerMemoryStore(db_path=path)
    for kind, words in {"adjective": "warm calm happy", "verb": "glow sing dream rest", "noun": "sky"}.items():
        for w in words.split():
            store.store_word(w, kind, felt_tensor=[0.5] * 130)
    with sqlite3.connect(path) as c:
        for column, kind in (("cross_modal_conf", "REAL"), ("meaning_contexts", "TEXT")):      # the worker adds them when it starts
            c.execute(f"ALTER TABLE vocabulary ADD COLUMN {column} {kind}")
        c.execute("UPDATE vocabulary SET confidence = 0.9")
    return path


def _speak(his_db, q, waiting, stats):
    from titan_hcl.logic.composition_engine import CompositionEngine
    language_worker._handle_speak_request(
        {"state_132d": list(FELT), "epoch_id": 7}, q, "language", CompositionEngine(), None, None, {"composition_max_level": 8},
        his_db, [], [], conversation_pending=waiting, conversation_stats=stats)
    with sqlite3.connect(his_db) as c:
        return [s for s, in c.execute("SELECT sentence FROM composition_history ORDER BY id")]


def test_the_teachers_question_gets_his_next_sentence(his_db):
    from titan_hcl.logic.language_teacher import LanguageTeacher
    q, waiting, stats = queue.Queue(), {}, {"asked": 0, "answered": 0}
    language_worker._handle_teacher_response(
        {"response": "Do you feel warm?", "mode": "conversation", "original": ""}, q, "language", LanguageTeacher(), None, None,
        {}, his_db, [], [], waiting, stats, [], narrator=object())
    assert waiting["question"] == "Do you feel warm?"
    said = _speak(his_db, q, waiting, stats) and _speak(his_db, q, waiting, stats)
    assert len(said) == 2
    judged = [m["payload"] for m in _sent(q, bus.LLM_TEACHER_REQUEST)]
    assert [(j["mode"], j["original"], j["conversation_response"]) for j in judged] == [
        ("conversation_eval", "Do you feel warm?", said[0])]                      # one answer per question
    assert stats["answered"] == 1 and not waiting
    assert said[0] in judged[0]["prompt"] and judged[0]["system"]


def test_nothing_is_sent_to_nobody(his_db):
    q = queue.Queue()
    _speak(his_db, q, {}, {})
    assert {m["dst"] for m in q.queue} <= {"cognitive_worker", "timechain", "llm"}      # the old result went to "spirit"


# ── who hears it ──────────────────────────────────────────────────────────────────────────────────

def test_new_sentences_stay_with_him_until_they_are_good(his_db):
    """"""
    from titan_hcl.logic.social_narrator import build_own_language_context
    from titan_hcl.logic.verified_context_builder import StoreRouter
    with sqlite3.connect(his_db) as c:
        for said, at in (("an old one", 1778000000.0), ("a new one", time.time())):
            c.execute("INSERT INTO composition_history (timestamp, epoch_id, level, template, sentence, words_used, confidence) "
                      "VALUES (?,1,8,'t',?,'[]',0.9)", (at, said))
    told = build_own_language_context(his_db)
    assert "an old one" in told and "a new one" not in told
    import inspect

    from titan_hcl.logic import dream_bridge
    from titan_hcl.modules import agno_hooks
    for reader in (agno_hooks, dream_bridge, StoreRouter._query_composition_history):
        text = inspect.getsource(reader)
        assert text.count("FROM composition_history") == text.count("{sentences_for_others()}") == 1, reader


# ── what it costs ─────────────────────────────────────────────────────────────────────────────────

def test_speaking_more_does_not_mean_a_lesson_every_minute():
    from titan_hcl.logic.language_pipeline import should_teach
    now = dict(queue_len=3, pending=False, compositions_since=9, interval=3, fallback_timeout=1800, starvation_ceiling=14400,
               min_interval=1200)
    assert not should_teach(time_since_last_teach=300, **now)[0]
    assert should_teach(time_since_last_teach=1200, **now)[0]
    import inspect
    source = inspect.getsource(language_worker)
    assert source.count("_check_teacher_trigger(") == 3              # the definition, the one place that decides, and a missed word
    assert source.count("book=lesson_book, again=True)") == 1        # which has its own pace and the day's ceiling


def test_the_question_is_json_the_model_worker_can_read(his_db):
    q, waiting = queue.Queue(), {"question": "Do you feel warm?", "timestamp": time.time()}
    _speak(his_db, q, waiting, {})
    json.dumps([m["payload"] for m in _sent(q, bus.LLM_TEACHER_REQUEST)])
