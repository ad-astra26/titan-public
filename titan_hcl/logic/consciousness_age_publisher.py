"""consciousness_age_publisher — ConsciousnessAgePublisher writes consciousness_age.bin SHM slot."""
from __future__ import annotations

import time
from typing import Any

from titan_hcl.logic.base_state_publisher import BaseStatePublisher
from titan_hcl.logic.consciousness_age_state_specs import (
    CONSCIOUSNESS_AGE_SLOT,
    CONSCIOUSNESS_AGE_SPEC,
)
from titan_hcl._phase_c_constants import CONSCIOUSNESS_AGE_SCHEMA_VERSION


class ConsciousnessAgePublisher(BaseStatePublisher):
    slot_name = CONSCIOUSNESS_AGE_SLOT
    slot_spec = CONSCIOUSNESS_AGE_SPEC

    def _compute_payload(self, consciousness: Any) -> dict[str, Any]:
        """Read lifetime epoch count from the consciousness DB."""
        if consciousness is None:
            return self._stub()
        age_epochs = 0
        try:
            # Canonical dict-shape from _init_consciousness.
            if isinstance(consciousness, dict):
                db = consciousness.get("db")
                if db is not None:
                    getter = getattr(db, "get_epoch_count", None)
                    if callable(getter):
                        age_epochs = int(getter() or 0)
            else:
                # Defensive fallback: object that itself exposes get_epoch_count.
                getter = getattr(consciousness, "get_epoch_count", None)
                if callable(getter):
                    age_epochs = int(getter() or 0)
        except Exception:
            age_epochs = 0
        return {
            "age_epochs": age_epochs,
            "schema_version": CONSCIOUSNESS_AGE_SCHEMA_VERSION,
            "ts": time.time(),
        }

    def _stub(self) -> dict[str, Any]:
        return {
            "age_epochs": 0,
            "schema_version": CONSCIOUSNESS_AGE_SCHEMA_VERSION,
            "ts": time.time(),
        }
