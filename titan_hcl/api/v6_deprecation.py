"""api/v6 deprecation layer — hard-deprecate /v3 + /v4 → /v6."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

from . import v6_manifest as _m

logger = logging.getLogger(__name__)

router = APIRouter(tags=["v6-deprecated"])


def _make_redirect(v6_template: str, status_code: int):
    """Build a redirect handler for one legacy path → its v6 template."""
    async def _redirect(request: Request) -> RedirectResponse:
        target = v6_template
        # Substitute path params ({name}, {height}, {proposal_id}, {module_name}).
        if request.path_params:
            try:
                target = v6_template.format(**request.path_params)
            except (KeyError, IndexError):
                target = v6_template  # defensive — template/params mismatch
        if request.url.query:
            target = f"{target}?{request.url.query}"
        return RedirectResponse(url=target, status_code=status_code)

    return _redirect


def build() -> int:
    """Register a redirect for every legacy /v3,/v4 path in the manifest."""
    count = 0
    for spec in _m.REGISTRY:
        for legacy in spec.replaces:
            status = 301 if spec.method.upper() == "GET" else 308
            router.add_api_route(
                legacy,
                _make_redirect(spec.path, status),
                methods=[spec.method],
                include_in_schema=False,
            )
            count += 1
    logger.info("[v6-deprecation] registered %d legacy /v3,/v4 → /v6 redirects", count)
    return count


build()
