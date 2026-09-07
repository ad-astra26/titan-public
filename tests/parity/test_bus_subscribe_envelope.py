"""BUS_SUBSCRIBE envelope byte-wire parity test against Python ground truth."""

import json
from pathlib import Path

import msgpack
import pytest


VECTORS_PATH = Path(__file__).parent / "vectors.json"


@pytest.fixture(scope="module")
def vectors():
    return json.loads(VECTORS_PATH.read_text())


def _encode_subscribe_envelope(name: str, topics: list[str], reply_only: bool) -> bytes:
    """Mirror `bus_socket.py::_send_subscribe_frame` (lines 1391-1396)."""
    msg = {
        "type": "BUS_SUBSCRIBE",
        "src": name,
        "dst": "broker",
        "payload": {
            "name": name,
            "topics": topics,
            "reply_only": reply_only,
        },
    }
    return msgpack.packb(msg, use_bin_type=True)


def test_broadcast_consumer_inner_body_matches_locked_vector(vectors):
    vec_root = vectors["bus_subscribe_envelope"]["canonical_v1"]["broadcast_consumer_inner_body"]
    expected_hex = vec_root["msgpack_hex"]
    expected_bytes = bytes.fromhex(expected_hex)

    name = vec_root["input"]["payload"]["name"]
    topics = vec_root["input"]["payload"]["topics"]
    reply_only = vec_root["input"]["payload"]["reply_only"]

    actual = _encode_subscribe_envelope(name, topics, reply_only)

    assert len(actual) == vec_root["msgpack_bytes"], (
        f"Python BUS_SUBSCRIBE envelope length {len(actual)} differs from "
        f"locked vector {vec_root['msgpack_bytes']}"
    )
    assert actual == expected_bytes, (
        f"Python BUS_SUBSCRIBE envelope bytes differ from locked vector — byte-identical guarantee violated. Got hex={actual.hex()}"
    )


def test_reply_only_titan_hcl_matches_locked_vector(vectors):
    vec_root = vectors["bus_subscribe_envelope"]["canonical_v1"]["reply_only_titan_HCL"]
    expected_hex = vec_root["msgpack_hex"]
    expected_bytes = bytes.fromhex(expected_hex)

    name = vec_root["input"]["payload"]["name"]
    topics = vec_root["input"]["payload"]["topics"]
    reply_only = vec_root["input"]["payload"]["reply_only"]

    actual = _encode_subscribe_envelope(name, topics, reply_only)

    assert actual == expected_bytes, (
        f"Python BUS_SUBSCRIBE (reply_only=true) bytes differ from locked vector — byte-identical violated. Got hex={actual.hex()}"
    )


def test_payload_field_order_locked_by_spec(vectors):
    """The msgpack wire bytes depend on dict insertion order (msgpack-python preserves it; Rust rmpv preserves Map
    Vec order). The locked vector encodes a specific field order — if production code reorders the dict keys
    (e.g., topics before name), the bytes change. This test asserts the expected order is what's in the vector.
    """
    vec_root = vectors["bus_subscribe_envelope"]["canonical_v1"]["broadcast_consumer_inner_body"]
    assert vec_root["envelope_field_order"] == ["type", "src", "dst", "payload"]
    assert vec_root["payload_field_order"] == ["name", "topics", "reply_only"]


def test_three_d_spec_42_intents_present_in_vector_set(vectors):
    """defines three legal intents (line 803). Vector set MUST cover the two non-forbidden ones: broadcast_consumer
    (topics non-empty, reply_only=false) AND reply_only (topics empty, reply_only=true). The forbidden regression
    state (topics empty, reply_only=false) is NOT vectored — it must fail at -enforcement time, not at encode-
    decode parity.
    """
    canonical = vectors["bus_subscribe_envelope"]["canonical_v1"]
    assert "broadcast_consumer_inner_body" in canonical, (
        "Missing row 1 (broadcast consumer) vector"
    )
    assert "reply_only_titan_HCL" in canonical, (
        "Missing row 2 (reply_only) vector"
    )
    # Verify the data shape matches the intent labels
    bc = canonical["broadcast_consumer_inner_body"]["input"]["payload"]
    assert bc["topics"] and bc["reply_only"] is False
    ro = canonical["reply_only_titan_HCL"]["input"]["payload"]
    assert ro["topics"] == [] and ro["reply_only"] is True
