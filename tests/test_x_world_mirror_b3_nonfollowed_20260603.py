""""""
from __future__ import annotations

import sqlite3
import time

import pytest


def _gateway(fleet=("T1",)):
    """The gateway as the archetypes use it here: the source of `[social_x]` config."""
    from unittest.mock import MagicMock
    gateway = MagicMock()
    gateway._load_config.return_value = {"engagement_fleet": list(fleet)}
    return gateway


def _build(tmp_path, *, author, relevance, is_following, fleet=("T1",)):
    sx = str(tmp_path / "sx.db")
    et = str(tmp_path / "et.db")
    sg = str(tmp_path / "sg.db")
    now = time.time()
    # actions table (cited_set + authors_on_cooldown read it; empty here)
    c = sqlite3.connect(sx)
    c.execute("CREATE TABLE actions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
              "action_type TEXT, status TEXT, tweet_id TEXT, titan_id TEXT, "
              "post_type TEXT, text TEXT, consumer TEXT, created_at REAL, "
              "posted_at REAL, metadata TEXT)")
    c.commit(); c.close()
    ce = sqlite3.connect(et)
    ce.execute("CREATE TABLE felt_experiences (id INTEGER PRIMARY KEY AUTOINCREMENT, "
               "titan_id TEXT, author TEXT, topic TEXT, relevance REAL, "
               "felt_summary TEXT, created_at REAL)")
    ce.execute("INSERT INTO felt_experiences (titan_id, author, topic, relevance, "
               "felt_summary, created_at) VALUES ('T1', ?, 'ai sovereignty', ?, "
               "'a sharp take on self-custody', ?)", (author, relevance, now - 3600))
    ce.commit(); ce.close()
    cg = sqlite3.connect(sg)
    cg.execute("CREATE TABLE community_registry (user_name TEXT PRIMARY KEY, "
               "bio TEXT, is_following INTEGER, last_tweet_text TEXT, last_tweet_id TEXT)")
    if is_following:
        cg.execute("INSERT INTO community_registry (user_name, bio, is_following, "
                   "last_tweet_text, last_tweet_id) VALUES (?, 'crypto OG', 1, "
                   "'their actual tweet', 'TW999')", (author,))
    cg.commit(); cg.close()
    from titan_hcl.logic.social_x.archetypes.world_mirror import WorldMirrorArchetype
    return WorldMirrorArchetype(gateway=_gateway(fleet), social_x_db_path=sx,
                                events_teacher_db=et, social_graph_db=sg)


def test_b3_engages_nonfollowed_high_relevance(tmp_path):
    """Non-followed author at relevance 0.9 (≥0.8) → engaged via standalone @mention."""
    wm = _build(tmp_path, author="kirkworkssllc", relevance=0.9, is_following=0)
    cand = wm._fetch_candidate(titan_id="T1", now=time.time())
    assert cand is not None
    assert cand["author"] == "kirkworkssllc"
    assert cand["tweet_id"] == ""                       # standalone, no quote
    assert cand["follow_reason"]                        # honest, not "curated following"
    assert "curated following" not in cand["follow_reason"]
    assert cand["content_excerpt"]                      # from felt_summary


def test_b3_excludes_nonfollowed_low_relevance(tmp_path):
    """Non-followed author below 0.8 (but above the 0.55 floor) → NOT engaged."""
    wm = _build(tmp_path, author="randomguy", relevance=0.6, is_following=0)
    assert wm._fetch_candidate(titan_id="T1", now=time.time()) is None


def test_b3_followed_author_still_quote_tweets(tmp_path):
    """Followed author keeps the full path: bio + quote-tweet (tweet_id present)."""
    wm = _build(tmp_path, author="lopp", relevance=0.7, is_following=1)
    cand = wm._fetch_candidate(titan_id="T1", now=time.time())
    assert cand is not None
    assert cand["author"] == "lopp"
    assert cand["tweet_id"] == "TW999"                  # quote-tweet preserved
    assert cand["content_excerpt"] == "their actual tweet"


def test_an_author_owned_by_ANOTHER_titan_is_left_alone(tmp_path):
    """"""
    wm = _build(tmp_path, author="lopp", relevance=0.7, is_following=1, fleet=("T2",))
    assert wm._fetch_candidate(titan_id="T1", now=time.time()) is None


# ── B3 sibling: outer_inner_bridge ───────────────────────────────────────

def _build_oinb(tmp_path, *, author, relevance, is_following, fleet=("T1",)):
    sx = str(tmp_path / "sx.db"); et = str(tmp_path / "et.db"); sg = str(tmp_path / "sg.db")
    now = time.time()
    c = sqlite3.connect(sx)
    c.execute("CREATE TABLE actions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
              "action_type TEXT, status TEXT, tweet_id TEXT, titan_id TEXT, "
              "post_type TEXT, text TEXT, consumer TEXT, created_at REAL, "
              "posted_at REAL, metadata TEXT)")
    c.commit(); c.close()
    ce = sqlite3.connect(et)
    ce.execute("CREATE TABLE felt_experiences (id INTEGER PRIMARY KEY AUTOINCREMENT, "
               "titan_id TEXT, author TEXT, topic TEXT, relevance REAL, felt_summary TEXT, "
               "concept_signals TEXT, semantic_concepts TEXT, created_at REAL)")
    ce.execute("INSERT INTO felt_experiences (titan_id, author, topic, relevance, "
               "felt_summary, concept_signals, semantic_concepts, created_at) "
               "VALUES ('T1', ?, 'sovereignty', ?, 'a sharp take on custody', '[]', '[]', ?)",
               (author, relevance, now - 3600))
    ce.commit(); ce.close()
    cg = sqlite3.connect(sg)
    cg.execute("CREATE TABLE community_registry (user_name TEXT PRIMARY KEY, bio TEXT, "
               "is_following INTEGER, last_tweet_text TEXT, last_tweet_id TEXT)")
    if is_following:
        cg.execute("INSERT INTO community_registry (user_name, bio, is_following, "
                   "last_tweet_text, last_tweet_id) VALUES (?, 'og', 1, 'their tweet', 'TW42')",
                   (author,))
    cg.commit(); cg.close()
    from titan_hcl.logic.social_x.archetypes.outer_inner_bridge import OuterInnerBridgeArchetype
    return OuterInnerBridgeArchetype(gateway=_gateway(fleet), social_x_db_path=sx,
                                     events_teacher_db=et, social_graph_db=sg,
                                     inner_memory_db=str(tmp_path / "im.db"))


def test_b3_oinb_engages_nonfollowed_high_relevance(tmp_path):
    oinb = _build_oinb(tmp_path, author="nightskynow", relevance=0.9, is_following=0)
    rows = oinb._fetch_fresh_outer(titan_id="T1", now=time.time(), cited=set())
    assert any(r["author"] == "nightskynow" and r["tweet_id"] == "" for r in rows)


def test_b3_oinb_excludes_nonfollowed_low_relevance(tmp_path):
    oinb = _build_oinb(tmp_path, author="randomguy", relevance=0.6, is_following=0)
    rows = oinb._fetch_fresh_outer(titan_id="T1", now=time.time(), cited=set())
    assert not any(r["author"] == "randomguy" for r in rows)


def test_b3_oinb_followed_quote_tweets(tmp_path):
    oinb = _build_oinb(tmp_path, author="lopp", relevance=0.6, is_following=1)
    rows = oinb._fetch_fresh_outer(titan_id="T1", now=time.time(), cited=set())
    match = [r for r in rows if r["author"] == "lopp"]
    assert match and match[0]["tweet_id"] == "TW42"


def test_oinb_an_author_owned_by_ANOTHER_titan_is_left_alone(tmp_path):
    oinb = _build_oinb(tmp_path, author="lopp", relevance=0.6, is_following=1, fleet=("T2",))
    rows = oinb._fetch_fresh_outer(titan_id="T1", now=time.time(), cited=set())
    assert not any(r["author"] == "lopp" for r in rows)
