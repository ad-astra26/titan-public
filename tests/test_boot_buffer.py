"""boot-window buffer — Python↔Rust constant-parity guard."""
from __future__ import annotations

from titan_hcl.core.bus_socket import (
    BOOT_BUFFER_MAX_FRAMES_PER_DST,
    BOOT_BUFFER_TTL_S,
    BOOT_BUFFERED_TYPES,
)


def test_boot_buffered_types_constant_matches_spec():
    """Cross-language parity: BOOT_BUFFERED_TYPES + caps must match Rust
    `boot_buffer::{BOOT_BUFFERED_TYPES,BOOT_BUFFER_MAX_FRAMES_PER_DST, BOOT_BUFFER_TTL_S}`.
    """
    expected = {
        "MODULE_READY",
        "MODULE_HEARTBEAT",
        "MODULE_SHUTDOWN",
        "MODULE_CRASHED",
        "SUPERVISION_CHILD_DOWN",
        "SUPERVISION_CHILD_RESTARTED",
        "AGENCY_READY",
        "NS_READY",
        "MEMORY_READY",
        "MODULE_RELOAD_ACK",
    }
    assert BOOT_BUFFERED_TYPES == expected
    assert BOOT_BUFFER_MAX_FRAMES_PER_DST == 32
    assert BOOT_BUFFER_TTL_S == 60.0
