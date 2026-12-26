"""The one rule for every door of his API: from outside nothing changes him without the Maker's signature."""
from __future__ import annotations

import ipaddress

from fastapi import HTTPException
from starlette.requests import HTTPConnection

from titan_hcl.api.auth import verify_maker_auth, verify_privy_token

LOOKING = {"GET", "HEAD", "OPTIONS"}
#: These ask by themselves who is calling: a login, the pitch token, or the Maker's signature in the transaction.
ASKS_ITSELF = frozenset({"/chat", "/chat/stream", "/chat/maker/presence-nonce", "/chat/maker/verify-presence", "/v6/pitch/chat", "/v6/pitch/rate",
                         "/webhook/helius"})
#: Reading these needs the Maker too: they show what people said to him.
PRIVATE_TO_READ = ("/v6/synthesis/buffers/",)
#: Whoever has logged in may rate his answers. Who that is, the login says (`request.state.logged_in_as`), never a header.
A_LOGIN_IS_ENOUGH = frozenset({"/v6/synthesis/turn_feedback"})


def _is_here(caller: HTTPConnection) -> bool:
    try:
        address = ipaddress.ip_address(caller.client.host)
    except (AttributeError, ValueError):
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


async def closed_from_outside(caller: HTTPConnection) -> None:
    if caller.scope["type"] != "http" or _is_here(caller):
        return
    if "X-Titan-Internal-Key" in caller.headers:
        raise HTTPException(status_code=401, detail="Invalid internal key.")
    path = getattr(caller.scope.get("route"), "path", "")
    if path in ASKS_ITSELF or caller.scope["method"] in LOOKING and "/admin/" not in path and not path.startswith(PRIVATE_TO_READ):
        return
    if path in A_LOGIN_IS_ENOUGH:
        caller.state.logged_in_as = (await verify_privy_token(caller)).get("sub") or "anonymous"
        return
    try:
        await verify_maker_auth(caller)
    except HTTPException as refused:
        raise HTTPException(status_code=401, detail="From outside only the Maker can do this.") from refused
