"""`ZKProofStrategy` (targeted, trigger)."""
from __future__ import annotations

import hashlib
import logging
from typing import Callable, Optional, Union

from titan_hcl.synthesis.plugs import Proof

logger = logging.getLogger(__name__)


ZKCommitFn = Callable[[bytes], tuple[bytes, str, float]]

# ``verify_fn(commitment_bytes, payload_ref) -> bool``
# - Verifies a previously-issued proof. Returns True iff the on-chain
#   commit at payload_ref matches the supplied commitment.
ZKVerifyFn = Callable[[bytes, str], bool]

DEFAULT_PER_CALL_COST_SOL: float = 5e-6


def _default_commit_fn(payload: bytes) -> tuple[bytes, str, float]:
    """Default no-op commit_fn — raises so a misconfigured worker surfaces the problem instead of silently using a
    stub commit. The real wiring lives in / synthesis_worker boot.
    """
    raise NotImplementedError(
        "ZKProofStrategy.commit() requires commit_fn to be injected at "
        "construction — see synthesis_worker boot path (P6.I)"
    )


def _default_verify_fn(commitment: bytes, payload_ref: str) -> bool:
    raise NotImplementedError(
        "ZKProofStrategy.verify() requires verify_fn to be injected at "
        "construction — see synthesis_worker boot path (P6.I)"
    )


class ZKProofStrategy:
    """ProofStrategyPlug — ZK Vault on-chain commit."""

    strategy: str = "zk"

    def __init__(
        self,
        *,
        commit_fn: ZKCommitFn = _default_commit_fn,
        verify_fn: ZKVerifyFn = _default_verify_fn,
        nominal_per_call_cost_sol: float = DEFAULT_PER_CALL_COST_SOL,
    ):
        self._commit_fn = commit_fn
        self._verify_fn = verify_fn
        self._nominal_cost = float(nominal_per_call_cost_sol)

    def commit(self, payload: Union[bytes, bytearray, str]) -> Proof:
        """Submit a commitment to the ZK Vault."""
        if isinstance(payload, str):
            payload_bytes = payload.encode("utf-8")
        elif isinstance(payload, (bytes, bytearray)):
            payload_bytes = bytes(payload)
        else:
            raise TypeError(f"Unsupported payload type {type(payload).__name__}")

        # Pre-hash to keep the on-chain memo bounded + leak-resistant —
        # only the digest goes on-chain, not the full payload.
        digest = hashlib.sha256(payload_bytes).digest()

        try:
            commitment, payload_ref, actual_cost = self._commit_fn(digest)
        except NotImplementedError:
            # Surface clearly — the synthesis_worker forgot to inject
            # commit_fn. Returning a degraded proof would lie about the
            # ZK guarantee.
            raise
        except Exception:
            logger.exception("[zk_proof] commit_fn raised; returning failed proof")
            return Proof(
                strategy="zk",
                commitment=b"",
                payload_ref="commit_failed",
                cost=0.0,
            )
        return Proof(
            strategy="zk",
            commitment=commitment,
            payload_ref=payload_ref,
            cost=float(actual_cost) if actual_cost is not None else self._nominal_cost,
        )

    def verify(self, proof: Proof, payload: Optional[Union[bytes, str]] = None) -> bool:
        """Verify by re-fetching the on-chain commit at payload_ref."""
        if proof.strategy != "zk":
            return False
        if not proof.payload_ref or proof.payload_ref == "commit_failed":
            return False
        try:
            return bool(self._verify_fn(proof.commitment, proof.payload_ref))
        except NotImplementedError:
            raise
        except Exception:
            logger.exception("[zk_proof] verify_fn raised")
            return False


__all__ = ("ZKProofStrategy", "DEFAULT_PER_CALL_COST_SOL", "ZKCommitFn", "ZKVerifyFn")
