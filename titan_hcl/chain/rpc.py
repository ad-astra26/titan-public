"""The one place that chooses which server of the Solana network he talks to."""
from __future__ import annotations

from typing import Any, Optional

PUBLIC = {"mainnet": "https://api.mainnet-beta.solana.com", "devnet": "https://api.devnet.solana.com"}

ARCHIVES = {"mainnet": ("https://solana-mainnet.gateway.tatum.io", PUBLIC["mainnet"]), "devnet": (PUBLIC["devnet"],)}


def solana_address(net: Optional[dict[str, Any]]) -> str:
    """`net` is the `[network]` section: his maker's own server if one is named, else the first public one. An empty
    value counts as none.
    """
    net = net or {}
    public = [u for u in (net.get("public_rpc_urls") or []) if u]
    return net.get("premium_rpc_url") or (public[0] if public else PUBLIC["devnet" if net.get("solana_network") == "devnet" else "mainnet"])


class HisServers:
    """The servers his settings name now, for one that runs for days: a changed server counts from the next question.
    Not another network: that belongs to his birth, like his wallet, and waits for a restart. Until then the
    servers of the network he lives on stay.
    """

    def __init__(self) -> None:
        self._last = self._settings()

    @staticmethod
    def _settings() -> dict[str, Any]:
        from titan_hcl.params import get_params
        return get_params("network") or {}

    def _now(self) -> dict[str, Any]:
        now = self._settings()
        if now.get("solana_network") == self._last.get("solana_network"):
            self._last = now
        return self._last

    def address(self) -> str:
        return solana_address(self._now())

    def all(self) -> list[str]:
        """The one he asks first, then those he asks when it does not answer."""
        first = self.address()
        return [first, *(u for u in (self._last.get("public_rpc_urls") or []) if u and u != first)]
