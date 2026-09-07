"""The knowledge-aggregator miss counters must reach an operator surface."""
from titan_hcl.logic.meta_reasoning_state_publisher import MetaReasoningStatePublisher

_DIAGNOSTICS = (
    "kr_resp_seen_by_handler",
    "kr_aggregator_miss_no_rid",
    "kr_aggregator_miss_rid_unknown",
    "kr_aggregator_miss_finalized",
)


class _MetaCGN:
    def get_stats(self):
        return {
            "knowledge_responses_received": 0,
            "knowledge_helpful_ratio": 0.0,
            "kr_resp_seen_by_handler": 15,      # responses DID reach the handler
            "kr_aggregator_miss_no_rid": 11,    # ← and this is why they were dropped
            "kr_aggregator_miss_rid_unknown": 3,
            "kr_aggregator_miss_finalized": 1,
        }


class _Engine:
    def __init__(self):
        self._meta_cgn = _MetaCGN()

    def get_audit_stats(self):
        return {}


def _meta_cgn_payload():
    pub = MetaReasoningStatePublisher.__new__(MetaReasoningStatePublisher)
    return pub._compute_payload(_Engine()).get("meta_cgn", {})


def test_all_three_miss_paths_reach_the_payload():
    """THE CLAIM: one read answers 'which of the three miss paths is taken'."""
    payload = _meta_cgn_payload()
    missing = [k for k in _DIAGNOSTICS if k not in payload]
    assert not missing, (
        f"{missing} never reach /v4/meta-cgn — the counters exist and the decision procedure "
        f"is documented in the producer, but the publisher's 8-key allowlist drops them, so "
        f"'why is knowledge_responses_received 0' stays an investigation instead of a read")


def test_the_counters_carry_their_real_values():
    payload = _meta_cgn_payload()
    assert payload["kr_resp_seen_by_handler"] == 15
    assert payload["kr_aggregator_miss_no_rid"] == 11, (
        "the miss counter is forwarded but not with the producer's value")


def test_the_existing_dim_inputs_are_still_forwarded():
    """The negative: adding diagnostics must not displace the 130D dim inputs."""
    payload = _meta_cgn_payload()
    for k in ("knowledge_responses_received", "knowledge_helpful_ratio"):
        assert k in payload, f"dim input {k} stopped being forwarded"
