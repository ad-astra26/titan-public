"""titan_hcl.logic.social_x_composer — LLM composition for X posts."""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from titan_hcl.logic.social_x_gateway import PostDescriptor
    from titan_hcl.proxies.llm_proxy import LLMProxy

logger = logging.getLogger(__name__)


async def compose_post_text(descriptor: "PostDescriptor",
                            llm_proxy: "LLMProxy",
                            *,
                            timeout_s: float = 45.0) -> Optional[str]:
    """Run the LLM round-trip for an X post and return the raw text."""
    if llm_proxy is None:
        logger.warning("[social_x_composer] llm_proxy is None — cannot compose")
        return None
    try:
        result = await llm_proxy.distill(
            text=descriptor.user_prompt,
            instruction=descriptor.system_prompt,
            max_tokens=descriptor.max_tokens,
            temperature=descriptor.temperature,
            pre_hook=False,
            post_hook=False,   # OVG post-hook still runs INSIDE
                               # gateway.post() at step 8b for X-post
                               # security gate (publish_timechain=False)
            timeout=timeout_s,
        )
    except Exception as exc:
        logger.warning("[social_x_composer] distill raised: %s", exc)
        return None

    if not result:
        logger.warning("[social_x_composer] distill returned empty result "
                       "(timeout or worker down)")
        return None

    text = result.strip()
    # Strip wrapping quotes (matches the old _generate_text behavior).
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return text
