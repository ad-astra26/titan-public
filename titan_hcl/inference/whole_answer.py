"""The model behind Titan's voice: what it returns is a whole answer, or it says that there is none."""
import asyncio
import copy
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from agno.exceptions import ModelProviderError
from agno.models.openai.like import OpenAILike

from titan_hcl.inference import lines as _lines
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
    """`main_model` is asked once more, with twice the room, when an answer is empty or was cut. With `lines` the
    first one has the first part of that time and the one behind it the rest (`lines.py`).
    """

    main_model: Optional[str] = None
    answer_within_s: float = 15.0
    max_tokens: Optional[int] = 1300        # the largest size class; a class may only change it. Never none: a model that does not stop costs dollars
    lines: list = field(default_factory=list)
    line: Optional[_lines.Line] = None

    def get_request_params(self, *args, **kwargs):
        params = super().get_request_params(*args, **kwargs)
        if self.line and (more := self.line.body(self.id)):
            params["extra_body"] = {**(params.get("extra_body") or {}), **more}
        elif is_reasoning_model(self.id):
            params.setdefault("reasoning_effort", "low")
        return params

    def _parse_provider_response(self, response, *args, **kwargs):
        parsed = super()._parse_provider_response(response, *args, **kwargs)
        parsed.provider_data = {**(parsed.provider_data or {}), "finish_reason": response.choices[0].finish_reason}
        parsed.used = response.usage           # not in provider_data: agno stores that with the conversation, and cannot store this
        return parsed

    async def ainvoke(self, *args, **kwargs):
        asked = _lines.in_order(self.lines, True) or self.lines[:1]
        deadline = time.monotonic() + (asked[0].patience(self.answer_within_s) if asked else self.answer_within_s)
        if not asked:
            return await self._whole_answer(deadline, *args, **kwargs)
        for line in asked:
            last = line is asked[-1]
            left = deadline - time.monotonic()
            _lines.asks(self.lines, line)
            try:
                return await self._on(line, last)._whole_answer(deadline if last else time.monotonic() + left * _lines.FIRST_SHARE, *args, **kwargs)
            except ModelProviderError as e:
                line.failed(e)
                logger.warning("[Lines] %s did not answer a person (%s)%s", line.name, e.message, "" if last else f"; {asked[-1].name} is asked")
                if last:
                    raise

    def _on(self, line: _lines.Line, last: bool):
        """This model as that line has it."""
        there = copy.copy(self)
        there.line, there.id, there.main_model = line, line.model(self.id), line.model(self.main_model or self.id)
        there.api_key, there.base_url, there.async_client = line.key, line.url, None
        there.default_headers = {**(self.default_headers or {}), **line.called}
        if not last:
            there.max_retries = 0           # the other line is the second try
        return there

    async def _whole_answer(self, deadline: float, *args, **kwargs):
        first = await self._in_time(deadline, *args, **kwargs)
        if _is_whole(first):
            return first
        self._say(first, "asking once more")
        again = copy.copy(self)
        again.id = self.main_model or self.id
        again.max_tokens = 2 * self.max_tokens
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
        start = time.monotonic()
        within = max(0.0, deadline - start)
        try:
            if self.line is None:
                return await asyncio.wait_for(super().ainvoke(*args, **kwargs), within)
            words = sum(len(str(getattr(m, "content", ""))) for m in (kwargs.get("messages") or (args[0] if args else [])))
            with _lines.counted(self.line, self.id, words // 3, self.max_tokens or 1300, True) as used:
                response = await asyncio.wait_for(super().ainvoke(*args, **kwargs), within)
                usage = getattr(response, "used", None)
                used(getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0)
            self.line.answered()
            _lines.say(self.line, self.id, usage, time.monotonic() - start, True)
            return response
        except asyncio.TimeoutError:
            raise ModelProviderError(message=f"no answer within {within:.0f} s", model_name=self.name, model_id=self.id) from None

    def _say(self, response, what_now: str) -> None:
        logger.warning("[WholeAnswer] %s gave %d characters after %d of thinking (finish_reason=%s, max_tokens=%s): %s", self.id,
                       len(str(response.content or "")), len(response.reasoning_content or ""),
                       (response.provider_data or {}).get("finish_reason"), self.max_tokens, what_now)
