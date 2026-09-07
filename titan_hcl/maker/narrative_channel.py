"""NarrativeChannel — Tier 3 dispatch layer for Maker-Titan narrative understanding."""
import logging
from typing import Optional

logger = logging.getLogger("NarrativeChannel")


class NarrativeChannel:
    """Dispatches MAKER_NARRATION_REQUEST for language worker processing."""

    def __init__(self, bus, src_module: str = "titan_maker"):
        self._bus = bus
        self._src = src_module

    def queue_narration(
        self,
        *,
        proposal_id: str,
        proposal_type,
        title: str,
        response: str,
        reason: str,
    ) -> None:
        """Emit MAKER_NARRATION_REQUEST. Non-blocking fire-and-forget."""
        try:
            from titan_hcl.bus import make_msg
            ptype = (proposal_type.value
                     if hasattr(proposal_type, "value")
                     else str(proposal_type))
            self._bus.publish(make_msg(
                msg_type="MAKER_NARRATION_REQUEST",
                src=self._src,
                dst="language",
                payload={
                    "proposal_id": proposal_id,
                    "proposal_type": ptype,
                    "title": title,
                    "response": response,
                    "reason": reason,
                },
            ))
            logger.info(
                "[NarrativeChannel] Narration queued: proposal=%s response=%s",
                proposal_id[:8], response)
        except Exception as e:
            logger.warning(
                "[NarrativeChannel] Failed to queue narration: %s", e)
