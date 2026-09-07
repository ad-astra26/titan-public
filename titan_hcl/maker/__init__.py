"""TitanMaker substrate — the Maker-Titan bond layer."""
from typing import Optional

from .schemas import (
    MakerResponse, ProposalRecord, ProposalStatus, ProposalType,
)
from .proposal_store import ProposalStore
from .titan_maker import TitanMaker

__all__ = [
    "TitanMaker", "ProposalStore", "ProposalType", "ProposalStatus",
    "ProposalRecord", "MakerResponse", "get_titan_maker", "set_titan_maker",
]

_singleton: Optional[TitanMaker] = None


def get_titan_maker() -> Optional[TitanMaker]:
    """Singleton accessor — returns None if not yet initialized."""
    return _singleton


def set_titan_maker(tm: TitanMaker) -> None:
    """Singleton setter — called by titan_hcl at boot."""
    global _singleton
    _singleton = tm
