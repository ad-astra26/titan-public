"""The model behind Titan's voice: what it returns is a whole answer, or it says that there is none."""
import asyncio
import copy
import logging
import re
import time
from dataclasses import dataclass
from typing import Optional

from agno.exceptions import ModelProviderError
from agno.models.openai.like import OpenAILike

from titan_hcl.inference.adaptive_router import is_reasoning_model

logger = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r"[.!?…][\"'”’»)\]*_]*(?=\s|$)")


def _whole_sentences(text: str) -> str:
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    return text[:ends[-1]] if ends else ""


def _is_whole(response) -> bool:
    if response.tool_calls:
        return True  # no answer yet: he wants to use a tool first
    return bool(str(response.content or "").strip()) and (response.provider_data or {}).get("finish_reason") != "length"


@dataclass
class WholeAnswerModel(OpenAILike):
    """`main_model` is asked once more, with twice the room, when an answer is empty or was cut."""

    main_model: Optional[str] = None
    answer_within_s: float = 15.0

    def get_request_params(self, *args, **kwargs):
        params = super().get_request_params(*args, **kwargs)
        if is_reasoning_model(self.id):
            params.setdefault("reasoning_effort", "low")
        return params

    def _parse_provider_response(self, response, *args, **kwargs):
        parsed = super()._parse_provider_response(response, *args, **kwargs)
        parsed.provider_data = {**(parsed.provider_data or {}), "finish_reason": response.choices[0].finish_reason}
        return parsed

    async def ainvoke(self, *args, **kwargs):
        deadline = time.monotonic() + self.answer_within_s
        first = await self._in_time(deadline, *args, **kwargs)
        if _is_whole(first):
            return first
        self._say(first, "asking once more")
        again = copy.copy(self)
        again.id = self.main_model or self.id
        again.max_tokens = self.max_tokens and 2 * self.max_tokens
        second = None
        try:
            second = await again._in_time(deadline, *args, **kwargs)
            if _is_whole(second):
                return second
            again._say(second, "keeping its whole sentences")
        except ModelProviderError as e:
            logger.warning("[WholeAnswer] %s failed on the second try: %s", again.id, e)
        for response in (second, first):
            if response is not None and (text := _whole_sentences(str(response.content or ""))):
                response.content = text
                return response
        raise ModelProviderError(message="no answer: empty or without one whole sentence, twice", model_name=self.name, model_id=again.id)

    async def _in_time(self, deadline: float, *args, **kwargs):
        try:
            return await asyncio.wait_for(super().ainvoke(*args, **kwargs), max(0.0, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            raise ModelProviderError(message=f"no answer within {self.answer_within_s:.0f} s", model_name=self.name, model_id=self.id) from None

    def _say(self, response, what_now: str) -> None:
        logger.warning("[WholeAnswer] %s gave %d characters after %d of thinking (finish_reason=%s, max_tokens=%s): %s", self.id,
                       len(str(response.content or "")), len(response.reasoning_content or ""),
                       (response.provider_data or {}).get("finish_reason"), self.max_tokens, what_now)
