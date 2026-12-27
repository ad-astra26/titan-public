"""The lines to a language model: the first one in use, and a second one behind it for when it is down."""
from __future__ import annotations

import contextlib
import ipaddress
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

#: Set by whoever asks a model while a person waits.
A_PERSON_WAITS: ContextVar[bool] = ContextVar("a_person_waits", default=False)

#: Until when (`time.monotonic()`) somebody waits for what is being asked. Later nobody hears the answer, however patient a line may be.
NEEDED_BY: ContextVar[Optional[float]] = ContextVar("needed_by", default=None)


@contextlib.contextmanager
def needed_within(seconds: float):
    """What is asked in here is of no use after `seconds`."""
    before = NEEDED_BY.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        NEEDED_BY.reset(before)


#: What a model is called at OpenRouter. A name with a "/" is one of theirs already, so any other model of theirs can stand in the config as it is.
_AT_OPENROUTER = {
    "gemma4:31b": "google/gemma-4-31b-it",
    "gemma4": "google/gemma-4-31b-it",
    "gpt-oss:20b": "openai/gpt-oss-20b",
    "gpt-oss:120b": "openai/gpt-oss-120b",
    "qwen3.5:397b": "qwen/qwen3.5-397b-a17b",
    "deepseek-v4-flash:0731": "deepseek/deepseek-v4-flash-0731",
    "ministral-3:8b": "mistralai/ministral-8b-2512",
}
#: Among the houses that serve a model: the fastest, none that keeps what he says for training, none that serves it cut down to 4 bits.
_ROUTING = {"sort": "throughput", "data_collection": "deny", "quantizations": ["fp8", "fp16", "bf16", "unknown"]}
_AT_MOST = {"google/gemma-4-31b-it": {"prompt": 0.20, "completion": 0.60}}

#: How much of the time somebody waits belongs to the first line when there is one behind it: of 15 s, 9 and 6.
FIRST_SHARE = 0.6

#: How long a model on the user's own machine may take for one answer, whoever asks. An ordinary processor reads some 50 to 100 tokens a second, and what
#: he brings to a conversation is a few thousand. Never longer than somebody waits for it (`NEEDED_BY`).
AT_HOME_S = 80.0

#: When the first line says that its key's limit or its credit is used up (402, 403), something may be running away. The second line then answers
#: this many times a day in one process and no more: a chat turn costs about 0.001 USD there, so about 0.10 USD of a credit others need too.
ANSWERS_WHEN_SPENT = 100

_CALLED = {"HTTP-Referer": "http://titan.localhost", "X-OpenRouter-Title": "titan", "X-OpenRouter-App-Visibility": "hidden"}

_REST_BASE_S, _REST_MAX_S = 2.0, 30.0


@dataclass
class Line:
    name: str
    url: str
    key: str
    main_model: str                                   # what it serves when it has not got the model asked for
    names: Optional[dict[str, str]] = None            # None: our names are its own
    failures: int = 0
    rests_until: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    called: dict[str, str] = field(default_factory=dict)
    spent: bool = False                               # its last word was that the limit or the credit is used up
    stood_in: tuple[int, int] = (0, 0)                # day, how often it answered for a line that is spent
    has: frozenset[str] = frozenset()                 # at home: the models his settings name; no other is there

    @property
    def at_home(self) -> bool:
        """Its model runs on this machine or in the house."""
        if self.names is not None:
            return False
        host = urlsplit(self.url).hostname or ""
        try:
            return host == "localhost" or ipaddress.ip_address(host).is_private
        except ValueError:
            return False

    def patience(self, seconds: float) -> float:
        """How long to wait for it, where a cloud would get `seconds`."""
        return max(seconds, AT_HOME_S) if self.at_home else seconds

    def model(self, ours: str) -> str:
        """Its name for one of our models."""
        if self.at_home:
            return ours if ours in self.has else self.main_model
        if self.names is None:
            return ours if "/" not in ours else self.main_model
        if "/" in ours:
            return ours
        if ours not in self.names:
            logger.warning("[Lines] %s has no name for %r, %r answers. Its name belongs into `_AT_OPENROUTER`", self.name, ours, self.main_model)
        return self.names.get(ours) or self.names.get(self.main_model) or self.main_model

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}", **self.called}

    def body(self, model: str) -> dict[str, Any]:
        """What this line wants beside the common fields. `model` is its own name for it."""
        gpt_oss = model.rsplit("/", 1)[-1].startswith("gpt-oss")          # it cannot do without thinking
        if self.at_home:
            return {"reasoning_effort": "low" if gpt_oss else "none"}
        if not self.extra:
            return {}
        routing = {**self.extra["provider"], **({"max_price": _AT_MOST[model]} if model in _AT_MOST else {})}
        return {**self.extra, "provider": routing, "reasoning": {"effort": "low"} if gpt_oss else {"enabled": False}}

    @property
    def resting(self) -> bool:
        return time.time() < self.rests_until

    def failed(self, error: BaseException) -> None:
        status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
        self.spent = status in (402, 403)
        self.failures += 1
        self.rests_until = time.time() + min(_REST_BASE_S ** min(self.failures, 8), _REST_MAX_S)

    def answered(self) -> None:
        if self.failures:
            logger.info("[Lines] %s is back after %d failures", self.name, self.failures)
        self.failures, self.rests_until, self.spent = 0, 0.0, False

    def stood_in_today(self) -> int:
        day, n = self.stood_in
        return n if day == int(time.time() // 86400) else 0


def lines(cfg: dict[str, Any], first: str, main_model: str) -> list[Line]:
    """The first line, whatever its state, and the one behind it when it has a key."""
    ollama = str(cfg.get("ollama_cloud_base_url") or "https://ollama.com/v1").rstrip("/").replace("://api.ollama.com", "://ollama.com")
    named = frozenset(filter(None, (cfg.get("ollama_cloud_light_model"), cfg.get("ollama_cloud_heavy_model"))))
    known = {
        "ollama_cloud": lambda: Line("ollama_cloud", ollama, cfg.get("ollama_cloud_api_key") or needs_none(ollama), main_model, has=named),
        "openrouter": lambda: Line("openrouter", str(cfg.get("openrouter_base_url") or "https://openrouter.ai/api/v1").rstrip("/"),
                                   cfg.get("openrouter_api_key") or "", main_model, _AT_OPENROUTER,
                                   extra={"provider": _ROUTING, "usage": {"include": True}}, called=_CALLED),
    }
    front = known[first]()
    front.key = front.key or cfg.get("api_key", "")
    behind = cfg.get("inference_backup") or ""
    if behind and behind not in known:
        logger.warning("[Lines] inference_backup = %r is not known; there are: %s", behind, ", ".join(known))
        behind = ""
    second = known[behind]() if behind and behind != first else None
    return [front] + ([second] if second and second.key else [])


def needs_none(url: str) -> str:
    """What to send as the key when there is none: a server of one's own does not look at it, but the client refuses
    an empty one. "" for a cloud, where a missing key must be seen as missing.
    """
    host = urlsplit(url).hostname or ""
    return "" if host == "ollama.com" or host.endswith(".ollama.com") or host == "api.openai.com" else "none"


def in_order(lines_: list[Line], a_person_waits: bool) -> list[Line]:
    """Whom to ask now, one after the other. A line that has just failed is left alone for a moment."""
    first, *behind = lines_
    if not a_person_waits:
        behind = []
    elif first.spent and any(ln.stood_in_today() >= ANSWERS_WHEN_SPENT for ln in behind):
        logger.warning("[Lines] %s is spent and the line behind it has stood in %d times today: no more", first.name, ANSWERS_WHEN_SPENT)
        behind = []
    return [ln for ln in [first, *behind] if not ln.resting]


def give_up_at(line: Optional[Line], seconds: float) -> float:
    """When to stop waiting for `line`, where a cloud would get `seconds`."""
    needed = NEEDED_BY.get()
    at = time.monotonic() + (line.patience(seconds) if line else seconds)
    return at if needed is None else min(at, needed)


def asks(lines_: list[Line], line: Line) -> None:
    """Said before a line is asked, so that standing in for a spent one is counted."""
    if line is not lines_[0] and lines_[0].spent:
        line.stood_in = (int(time.time() // 86400), line.stood_in_today() + 1)


@contextlib.contextmanager
def counted(line: Line, model: str, tokens_in: int, tokens_out: int, a_person_waits: bool):
    """Our projects share the Ollama credit and count together what they spend (infra INFRA.md). Where nobody counts,
    this does nothing.
    """
    try:
        from scripts.shared_call import call
    except ImportError:
        call = None
    if call is None or line.name != "ollama_cloud":
        yield lambda used_in, used_out: None
        return
    with call("ollama", "titan", "person" if a_person_waits else "background", model=model, tokens_in=tokens_in, tokens_out=tokens_out) as c:
        yield c.done


def say(line: Line, model: str, usage: Any, seconds: float, a_person_waits: bool) -> None:
    """One line per call: what it was for, how much, how dear (`scripts/model_costs.py` adds them up)."""
    get = usage.get if isinstance(usage, dict) else lambda k: getattr(usage, k, None)
    logger.info("[Model] line=%s model=%s for=%s in=%d out=%d usd=%.6f s=%.1f", line.name, model, "person" if a_person_waits else "background",
                get("prompt_tokens") or 0, get("completion_tokens") or 0, float(get("cost") or 0.0), seconds)
