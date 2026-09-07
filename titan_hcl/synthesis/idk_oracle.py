"""IDK-oracle — P6."""
from __future__ import annotations


def idk_verdict(*, recall_top: float, know_threshold: float,
                verified_reward: float, unverified_penalty: float) -> dict:
    """Return `{verified: bool, reward: float}` for an `IDK` turn."""
    verified = float(recall_top) < float(know_threshold)
    reward = float(verified_reward) if verified else float(unverified_penalty)
    return {"verified": verified, "reward": reward}
