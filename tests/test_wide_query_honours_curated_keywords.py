"""Maker-curated topic keywords must actually reach X, and the caller's config must govern."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from titan_hcl.logic.events_teacher import EventsTeacher  # noqa: E402

#: The live curated set, verbatim from config.toml:1093.
_LIVE_8 = "#AI,#consciousness,#spiritual,#blockchain,#solana,#emergence,#cognition,#sentience"


@pytest.fixture()
def teacher(tmp_path):
    # from_state's injected paths: its defaults are the repo's data/ (the LIVE Titan's state in the
    # shared checkout) — the DB is created on construction.
    return EventsTeacher.from_state(state_path=str(tmp_path / "events_teacher_state.json"),
                                    db_path=str(tmp_path / "events_teacher.db"))


def _cfg(value):
    return {"events_teacher": {"wide_topic_keywords": value}}


# ─────────────────────────────────────────────────────────────────────────────
# 1. The caller's config must govern.
# ─────────────────────────────────────────────────────────────────────────────

def test_a_list_from_the_callers_config_is_honoured(teacher):
    """The original failing assertion. `#emergence` must appear because the CALLER asked for it, not because it
    happens to sit in some default.
    """
    q = teacher._compose_wide_query(_cfg(["#AI", "#emergence"]))
    assert "#emergence" in q, (
        f"the caller's keywords were ignored in favour of ambient global config. Query: {q!r}")


def test_a_comma_string_from_the_callers_config_is_honoured(teacher):
    q = teacher._compose_wide_query(_cfg("#alpha,#beta"))
    assert "#alpha" in q and "#beta" in q, f"comma-string form ignored. Query: {q!r}"


def test_the_callers_config_REPLACES_the_defaults_rather_than_merging(teacher):
    """`#AI` appearing proves nothing — it is the first default. What proves the config was read is that a default
    the caller did NOT ask for is ABSENT.
    """
    q = teacher._compose_wide_query(_cfg(["#emergence"]))
    assert "#consciousness" not in q, (
        f"a default the caller never requested leaked into the query: {q!r}. The caller's config is "
        f"not governing; it is at best being merged with ambient state.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Curated keywords must not be silently discarded.
# ─────────────────────────────────────────────────────────────────────────────

def test_all_eight_live_curated_keywords_reach_the_query(teacher):
    """The live impact: two of the Maker's eight topics have never been searched."""
    q = teacher._compose_wide_query(_cfg(_LIVE_8))
    missing = [k for k in _LIVE_8.split(",") if k not in q]
    assert not missing, (
        f"curated topics dropped from the query: {missing}. The query is only {len(q)} chars "
        f"against a 512-char API limit — nothing forced this discard.")


def test_a_genuinely_oversized_list_is_trimmed_BY_LENGTH_and_still_valid(teacher):
    """The opposite direction — the budget must be real, not decorative. 200 keywords cannot fit, and the query that
    goes out must still be under the limit.
    """
    from titan_hcl.logic.events_teacher import WIDE_QUERY_MAX_CHARS
    q = teacher._compose_wide_query(_cfg([f"#topic{i}" for i in range(200)]))
    assert q, "an oversized list produced no query at all — the fetch would be skipped entirely."
    assert len(q) <= WIDE_QUERY_MAX_CHARS, (
        f"query is {len(q)} chars, over the {WIDE_QUERY_MAX_CHARS} budget — this is rejected by the "
        f"API, so the wide source silently fetches nothing.")


def test_trimming_is_reported_not_silent(teacher, caplog):
    """Dropping curated configuration is a decision the Maker must be able to see; six keywords vanished for months
    because nothing said so.
    """
    import logging
    with caplog.at_level(logging.WARNING):
        teacher._compose_wide_query(_cfg([f"#topic{i}" for i in range(200)]))
    assert any("trim" in r.message.lower() or "drop" in r.message.lower()
               for r in caplog.records), (
        "keywords were discarded with no log line. Silent discard of curated config is the exact "
        "defect being closed.")


def test_an_empty_config_still_yields_a_usable_query(teacher):
    """Falling back to defaults is correct when nothing is configured — the fix must not turn a missing key into a
    dead fetch source.
    """
    q = teacher._compose_wide_query({"events_teacher": {}})
    assert q and "lang:en" in q
