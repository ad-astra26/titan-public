"""`ProofStrategyRegistry` (enforcement)."""
from __future__ import annotations

import logging
from typing import Optional

from titan_hcl.synthesis.plugs import Proof
from titan_hcl.synthesis.proofs.merkle_proof import MerkleProofStrategy
from titan_hcl.synthesis.proofs.zk_proof import ZKProofStrategy

logger = logging.getLogger(__name__)


class ProofStrategyRegistry:
    """enforcement layer over the two concrete strategies."""

    def __init__(
        self,
        *,
        merkle: MerkleProofStrategy,
        zk: ZKProofStrategy,
        privacy_domains: frozenset[str] = frozenset(),
    ):
        self._merkle = merkle
        self._zk = zk
        self._privacy_domains = frozenset(privacy_domains)

    @property
    def privacy_domains(self) -> frozenset[str]:
        return self._privacy_domains

    @property
    def merkle(self) -> MerkleProofStrategy:
        return self._merkle

    @property
    def zk(self) -> ZKProofStrategy:
        return self._zk

    def select(
        self,
        *,
        claim_domain: Optional[str] = None,
        fork_proof_strategy: Optional[str] = None,
    ) -> MerkleProofStrategy | ZKProofStrategy:
        """Pure selection."""
        # (i) Claim-domain whitelist
        if claim_domain is not None and claim_domain in self._privacy_domains:
            logger.debug(
                "[ProofStrategyRegistry] → ZK by privacy-domain whitelist (claim_domain=%s)", claim_domain,
            )
            return self._zk
        # (ii) Caller-explicit per-fork flag
        if fork_proof_strategy == "zk":
            logger.debug(
                "[ProofStrategyRegistry] → ZK by explicit per-fork flag"
            )
            return self._zk
        # Default Merkle everywhere else.
        return self._merkle

    def commit(
        self,
        payload,
        *,
        claim_domain: Optional[str] = None,
        fork_proof_strategy: Optional[str] = None,
    ) -> Proof:
        """Select strategy + commit in one call. Convenience helper for call sites that don't need to introspect the
        chosen strategy.
        """
        strategy = self.select(
            claim_domain=claim_domain,
            fork_proof_strategy=fork_proof_strategy,
        )
        return strategy.commit(payload)


__all__ = ("ProofStrategyRegistry",)
