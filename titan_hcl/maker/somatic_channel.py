"""SomaticChannel — Tier 2 bus dispatch for Maker response somatic processing."""
import logging

from .schemas import ProposalRecord, ProposalType
from titan_hcl import bus

logger = logging.getLogger("SomaticChannel")


class SomaticChannel:
    """Bus dispatcher for MAKER_PROPOSAL_CREATED + MAKER_RESPONSE_RECEIVED."""

    def __init__(self, bus, src_module: str = "titan_maker"):
        """Args: bus: a DivineBus instance with .publish() and a make_msg helper. src_module: the source name for emitted
        messages (default 'titan_maker')
        """
        self._bus = bus
        self._src = src_module

    def emit_proposal_created(self, record: ProposalRecord) -> None:
        """Notify the bus that a new pending proposal exists."""
        try:
            from titan_hcl.bus import make_msg
            self._bus.publish(make_msg(
                bus.MAKER_PROPOSAL_CREATED, self._src, "all",
                {
                    "proposal_id": record.proposal_id,
                    "proposal_type": record.proposal_type.value,
                    "title": record.title,
                    "requires_signature": record.requires_signature,
                },
            ))
        except Exception as e:
            logger.warning("[SomaticChannel] proposal_created emit failed: %s", e)

    def emit_response_received(
        self, *, proposal_id: str, proposal_type: ProposalType,
        response: str, reason: str
    ) -> None:
        """Emit a MAKER_RESPONSE_RECEIVED for somatic processing."""
        try:
            from titan_hcl.bus import make_msg
            self._bus.publish(make_msg(
                bus.MAKER_RESPONSE_RECEIVED, self._src, "all",
                {
                    "proposal_id": proposal_id,
                    "proposal_type": proposal_type.value,
                    "response": response,           # "approve" | "decline"
                    "reason": reason,
                },
            ))
        except Exception as e:
            logger.warning("[SomaticChannel] response_received emit failed: %s", e)
