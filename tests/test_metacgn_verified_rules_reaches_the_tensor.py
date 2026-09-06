"""`haov.verified_rules` is computed, is read by four dims, and reaches neither.

**The producer computes it.** ``MetaCGNConsumer.get_haov_stats`` returns
``verified_rules`` (confirmed hypotheses) and ``verified_rules_high_conf``
(confirmed with ``confidence_multiplier >= 1.2``), with an in-place comment citing
SPEC §23.9 and noting that both *"previously defaulted to 0 because the producer
published only the by_status nested dict."*

**The consumers read it.** Four outer-spirit dims weight it:
CHIT[5] situation_recognition (0.2) · CHIT[13] causal_attribution (**0.4**) ·
ANANDA[5] information_accuracy (0.3) · ANANDA[9] discovery_value. The live
formula is the Rust port (``titan-outer-spirit-rs/src/tick_loop.rs``); the Python
``outer_spirit_tensor.py:372,479`` is the reference implementation of the same read.

**Nothing in between carries it.** Two independent projections drop it:

  1. ``MetaReasoningStatePublisher`` builds ``meta_cgn.haov`` as *only*
     ``{"by_status": {"confirmed": N}}`` — the SHM slot never learns the
     SPEC-named field.
  2. ``outer_source_assembly`` projects ``meta_cgn_stats`` onto an 8-key
     allowlist that does not contain ``haov`` at all — so even a fixed
     publisher would be cut here, before the sensor cache.

Fixing either alone leaves the dims reading 0. This is the same
producer-writes-one-key / reader-wants-another family as the HAOV reward key,
the failsafe telemetry and the knowledge miss counters — the fifth in this arc,
and the first with **two** cuts on one path.

⚠️ Bounded on purpose: ``get_haov_stats()["details"]`` carries one entry per
hypothesis and must NOT be forwarded — the spirit sensor cache budget is 64 KiB (measured payload 10,952 B on 2026-09-06).
"""
import types

from titan_hcl.logic.meta_cgn import MetaCGNConsumer
from titan_hcl.logic.meta_reasoning_state_publisher import MetaReasoningStatePublisher
from titan_hcl.logic.outer_source_assembly import (
    OuterSourceContext,
    assemble_outer_sources,
)


# ── the real producer, driven with only what it touches (self._hypotheses) ──

def _hypothesis(status: str, conf_mult: float):
    return types.SimpleNamespace(
        status=status, observations=(), test_count=1, effect_size=0.2,
        confidence_multiplier=conf_mult, hypothesis_id=f"h_{status}_{conf_mult}")


def _real_haov_stats():
    """Five hypotheses: 3 confirmed (2 of them high-confidence), 1 testing, 1 falsified."""
    hyps = {
        "h1": _hypothesis("confirmed", 1.35),
        "h2": _hypothesis("confirmed", 1.20),
        "h3": _hypothesis("confirmed", 1.05),
        "h4": _hypothesis("testing", 1.0),
        "h5": _hypothesis("falsified", 1.0),
    }
    stub = types.SimpleNamespace(_hypotheses=hyps)
    return MetaCGNConsumer.get_haov_stats(stub)


def test_the_producer_emits_the_spec_named_keys():
    """Anchor: if the producer ever renames these, every assertion below is testing a ghost."""
    stats = _real_haov_stats()
    assert stats["verified_rules"] == 3
    assert stats["verified_rules_high_conf"] == 2


# ── cut 1: the publisher → meta_reasoning_state.bin ──────────────────

class _Engine:
    def __init__(self, haov):
        self._haov = haov
        self._meta_cgn = None

    def get_audit_stats(self):
        return {"meta_cgn": {"status": "active", "haov": self._haov}}


def _published_haov(haov=None):
    pub = MetaReasoningStatePublisher.__new__(MetaReasoningStatePublisher)
    payload = pub._compute_payload(_Engine(haov if haov is not None else _real_haov_stats()))
    return payload["meta_cgn"]["haov"]


def test_the_slot_carries_verified_rules():
    """THE CLAIM (cut 1): the SHM slot publishes the field the dims are named after."""
    haov = _published_haov()
    assert haov.get("verified_rules") == 3, (
        "meta_reasoning_state.bin publishes only by_status.confirmed, so every reader of "
        "haov.verified_rules gets its default 0 — CHIT[5], CHIT[13], ANANDA[5], ANANDA[9]")
    assert haov.get("verified_rules_high_conf") == 2


def test_the_slot_still_carries_by_status_confirmed():
    """The negative: the existing dashboard drill path must not be displaced."""
    assert _published_haov()["by_status"]["confirmed"] == 3


def test_the_per_hypothesis_details_are_not_forwarded():
    """Bound: `details` grows with the hypothesis pool; the slot must stay slim."""
    assert "details" not in _published_haov()


# ── cut 2: the slot → the outer-spirit sensor cache ──────────────────

class _Bank:
    def __init__(self, meta_cgn):
        self._meta_cgn = meta_cgn

    def read_meta_reasoning_state(self):
        return {"meta_cgn": self._meta_cgn}


def _assembled_meta_cgn_stats():
    meta_cgn = {
        "status": "active",
        "knowledge_helpful_ratio": 0.5,
        "usage_gini": 0.3,
        "haov": {"by_status": {"confirmed": 3},
                 "verified_rules": 3, "verified_rules_high_conf": 2},
    }
    ctx = OuterSourceContext(shm_bank=_Bank(meta_cgn), titan_id="T1",
                             data_dir="/nonexistent", start_time=0.0)
    return assemble_outer_sources({"meta_cgn_stats"}, ctx).get("meta_cgn_stats", {})


def test_verified_rules_survives_the_sensor_cache_projection():
    """THE CLAIM (cut 2): the 8-key allowlist drops `haov` wholesale.

    titan-outer-spirit-rs reads `meta_cgn.haov.verified_rules` out of
    sensor_cache_outer_spirit.bin. A publisher fix alone dies right here.
    """
    haov = _assembled_meta_cgn_stats().get("haov")
    assert isinstance(haov, dict), (
        "outer_source_assembly projects meta_cgn onto 8 keys, none of them `haov` — "
        "the sensor cache the Rust 45D tensor reads has never contained verified_rules")
    assert haov.get("verified_rules") == 3
    assert haov.get("verified_rules_high_conf") == 2


def test_the_projection_stays_bounded():
    """The negative: the spirit sensor cache budget is 64 KiB — forward two ints, not the pool."""
    haov = _assembled_meta_cgn_stats().get("haov") or {}
    assert "details" not in haov
    stats = _assembled_meta_cgn_stats()
    assert "knowledge_helpful_ratio" in stats, "an existing dim input stopped being projected"
