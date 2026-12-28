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
