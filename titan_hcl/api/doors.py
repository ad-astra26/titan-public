"""Which addresses his API answers, whatever way this FastAPI keeps them."""
from __future__ import annotations

from typing import Any, Iterator

from fastapi import routing


def every_door(app: Any) -> Iterator[Any]:
    """Each route with its full `path` and its `methods` (none for a websocket)."""
    one_by_one = getattr(routing, "iter_route_contexts", None)
    return one_by_one(app.routes) if one_by_one else iter(app.routes)
