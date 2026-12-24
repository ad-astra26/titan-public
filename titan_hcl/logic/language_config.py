"""titan_hcl/logic/language_config.py — Per-Titan Language Configuration."""
import json
import logging
import os

logger = logging.getLogger(__name__)

_PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Defaults — used if titan_params.toml section is missing
DEFAULTS = {
    "enabled": True,
    "teacher_interval_compositions": 5,
    "bootstrap_vocab_threshold": 50,
    "exploration_da_threshold": "setpoint",
    "conversation_temperature": 0.7,
    "max_acquisition_per_session": 3,
    "composition_max_level": 8,
    "teaching_timeout_s": 90,
    "conversation_timeout_s": 600,
    "teacher_queue_max": 10,
    "teacher_min_interval_s": 1200,
    "bootstrap_cooldown_s": 60,
    "bootstrap_retry_threshold": 3,
}


_LAST_OLD_SENTENCE = 1778835646.0


def sentences_for_others() -> str:
    """The SQL condition on `composition_history` for every reader that carries his sentences out of him: chat,
    posts, dreams.
    """
    from titan_hcl.params import get_params
    return "1" if get_params("language").get("share_new_sentences") else f"timestamp < {_LAST_OLD_SENTENCE}"


def _get_titan_id() -> str:
    """Read titan_id from data/titan_identity.json."""
    try:
        path = os.path.join(_PROJECT_ROOT, "data", "titan_identity.json")
        with open(path) as f:
            return json.load(f).get("titan_id", "T1")
    except Exception:
        return "T1"


def load_config(titan_id: str | None = None) -> dict:
    """Load language config with per-Titan overrides."""
    if titan_id is None:
        titan_id = _get_titan_id()

    base = dict(DEFAULTS)

    try:
        from titan_hcl.params import get_params
        lang_section = get_params("language")

        # Merge [language] base section
        for k, v in lang_section.items():
            if not isinstance(v, dict):
                base[k] = v

        # Merge per-Titan overrides
        titan_overrides = lang_section.get(titan_id, {})
        for k, v in titan_overrides.items():
            base[k] = v

    except Exception as e:
        logger.warning("[LanguageConfig] Failed to load [language] config: %s", e)

    base["titan_id"] = titan_id
    return base
