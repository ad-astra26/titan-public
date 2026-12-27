"""inference provider selection."""
from __future__ import annotations

import tomllib
import urllib.error
import urllib.request
from pathlib import Path

from .preflight import Result
from .prompts import Prompter, StdinPrompter
from .ui import cprint

OLLAMA_DEFAULT_HOST = "http://localhost:11434"
OPENROUTER_KEY_PREFIX = "sk-or-"
SECRETS_PATH = Path.home() / ".titan" / "secrets.toml"

# Headless supply (sibling to --directives-file): a scripted / CI / non-TTY
# install can pick the provider + key without the interactive prompt.
ENV_INFERENCE_PROVIDER = "TITAN_INFERENCE_PROVIDER"   # ollama_local|ollama_cloud|openrouter
ENV_INFERENCE_KEY = "TITAN_INFERENCE_KEY"             # the hosted-provider API key
HOSTED_PROVIDERS = ("ollama_cloud", "openrouter")
INFERENCE_PROVIDERS = ("ollama_local",) + HOSTED_PROVIDERS


# ── Ollama liveness / model probe ───────────────────────────────────────────


def ollama_alive(host: str = OLLAMA_DEFAULT_HOST, timeout_s: float = 2.0) -> bool:
    """True iff `host/api/tags` responds with HTTP 200 within timeout_s."""
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout_s) as r:
            return r.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def ollama_models(host: str = OLLAMA_DEFAULT_HOST, timeout_s: float = 2.0) -> list[str]:
    """Model names a local Ollama has pulled (GET /api/tags → models[].name)."""
    return [m["name"] for m in _ollama_tags(host, timeout_s) if "tools" in m.get("capabilities", ["tools"])]


def _ollama_tags(host: str = OLLAMA_DEFAULT_HOST, timeout_s: float = 2.0) -> list[dict]:
    import json
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout_s) as r:
            return [m for m in json.loads(r.read().decode()).get("models") or [] if m.get("name")]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return []


def _room_for_both(model: str) -> list[Result]:
    """Titan and a model that does not fit beside him: both then read from the disk without end and the whole machine
    stands still. On a graphics card it takes nothing of this.
    """
    if any(Path(d).exists() for d in ("/dev/nvidia0", "/dev/kfd")):
        return []
    size = next((m.get("size") or 0 for m in _ollama_tags() if m["name"] == model), 0) / 1024 ** 3
    try:
        has = int(next(ln for ln in Path("/proc/meminfo").read_text().splitlines() if ln.startswith("MemTotal")).split()[1]) / 1024 ** 2
    except (OSError, StopIteration, ValueError):
        return []
    needs = 5 + 1.4 * size
    if not size or has >= needs:
        return []
    return [Result("ollama_memory", "warn", f"Titan and {model} together need about {needs:.0f} GB of memory; this machine has {has:.0f}. It would become very slow.",
                   "Use a smaller model, a machine with more memory, or a provider: python3 -m scripts.setup_titan config")]


# ── secrets.toml: section-aware upsert + read ───────────────────────────────


def _toml_quote(value: str) -> str:
    """Render a string as a TOML basic string (escape backslash + double-quote)."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def upsert_secret(section: str, key: str, value: str, path: Path = SECRETS_PATH) -> None:
    """Idempotent set of `key = "value"` UNDER `[section]` in a TOML file."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not path.exists():
        path.touch(mode=0o600)
    lines = path.read_text().splitlines()
    new_line = f"{key} = {_toml_quote(value)}"
    header = f"[{section}]"

    def _is_header(ln: str) -> bool:
        s = ln.strip()
        return s.startswith("[") and s.endswith("]")

    # Locate the [section] header.
    sec_idx = next((i for i, ln in enumerate(lines) if ln.strip() == header), None)

    if sec_idx is None:                       # section absent → append a new block
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend([header, new_line])
        path.write_text("\n".join(lines) + "\n")
        path.chmod(0o600)
        return

    # Scan the section body (until the next header or EOF).
    end = next((i for i in range(sec_idx + 1, len(lines)) if _is_header(lines[i])), len(lines))
    last_content = sec_idx                     # insertion point (after last non-blank line)
    for i in range(sec_idx + 1, end):
        stripped = lines[i].lstrip()
        if stripped.startswith(f"{key} =") or stripped.startswith(f"{key}="):
            lines[i] = new_line               # replace in place
            path.write_text("\n".join(lines) + "\n")
            path.chmod(0o600)
            return
        if lines[i].strip():
            last_content = i
    lines.insert(last_content + 1, new_line)   # key absent in existing section
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o600)


def read_secret(section: str, key: str, path: Path = SECRETS_PATH) -> str | None:
    """Return the value of `[section].key` in the secrets file, or None."""
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        val = data.get(section, {}).get(key)
        return str(val) if val not in (None, "") else None
    except (OSError, tomllib.TOMLDecodeError):
        return None


# ── key validators (shared by the standalone prompts + the Prompter seam) ────


def is_openrouter_key(s: str) -> bool:
    """Heuristic: starts with 'sk-or-' and has ≥8 more chars."""
    return s.startswith(OPENROUTER_KEY_PREFIX) and len(s) >= len(OPENROUTER_KEY_PREFIX) + 8


def is_ollama_cloud_key(s: str) -> bool:
    """Ollama Cloud keys are opaque tokens — long, space-free, no fixed prefix."""
    return len(s) >= 20 and " " not in s


# ── OpenRouter / Ollama-Cloud key prompts (standalone — kept for direct tests) ─


def prompt_openrouter_key(prompt_fn=input) -> str:
    """Prompt for an OpenRouter key; loop until it has the right shape."""
    while True:
        try:
            ans = prompt_fn(f"  OpenRouter API key (starts with '{OPENROUTER_KEY_PREFIX}'): ").strip()
        except EOFError:
            raise SystemExit("setup_titan: stdin closed during OpenRouter key prompt")
        if is_openrouter_key(ans):
            return ans
        print(f"    that doesn't look like an OpenRouter key (expected '{OPENROUTER_KEY_PREFIX}…' with ≥8 more chars)")


def prompt_ollama_cloud_key(prompt_fn=input) -> str:
    """Prompt for an Ollama Cloud API key (https://ollama.com → API keys)."""
    while True:
        try:
            ans = prompt_fn("  Ollama Cloud API key (from https://ollama.com → API keys): ").strip()
        except EOFError:
            raise SystemExit("setup_titan: stdin closed during Ollama Cloud key prompt")
        if is_ollama_cloud_key(ans):
            return ans
        print("    that doesn't look like an Ollama Cloud key (expected a long token, no spaces)")




def _config_path(install_root: Path) -> Path:
    return install_root / "titan_hcl" / "config.toml"


def _set_inference_config(install_root: Path, **kv: str) -> list[str]:
    """Set [inference] keys in config.toml (provider/base_url/model — NOT secret)."""
    from . import config_model as cm
    cfg = _config_path(install_root)
    misses: list[str] = []
    if not cfg.exists():
        return [f"inference.{k}" for k in kv]   # seed phase should have created it
    for k, v in kv.items():
        if not cm.set_by_dotted(cfg, f"inference.{k}", v):
            misses.append(f"inference.{k}")
    return misses


def _wire_local_ollama(install_root: Path) -> list[Result]:
    """Point the ollama_cloud provider at a local Ollama (base_url + real model)."""
    base_url = f"{OLLAMA_DEFAULT_HOST}/v1"
    models = ollama_models()
    settings = {"inference_provider": "ollama_cloud", "ollama_cloud_base_url": base_url}
    if models:
        settings["ollama_cloud_light_model"] = models[0]
        settings["ollama_cloud_heavy_model"] = models[0]
    misses = _set_inference_config(install_root, **settings)
    detail = (f"local Ollama at {OLLAMA_DEFAULT_HOST} (model: {models[0]})" if models
              else f"local Ollama at {OLLAMA_DEFAULT_HOST}")
    res = [Result("inference", "ok", detail)]
    if not models:
        res.append(Result("ollama_model", "warn",
                          "Ollama has no model that he can talk with: it must be able to use tools.",
                          "Pull one first, e.g. `ollama pull qwen3:8b`, then re-run "
                          "`setup_titan config --set inference.ollama_cloud_light_model=<model>`."))
    else:
        res += _room_for_both(models[0])
    if misses:
        res.append(Result("inference_cfg", "warn", f"could not set in config.toml: {', '.join(misses)}",
                          "These keys may be absent in this config version; set them via `setup_titan config`."))
    return res


def _wire_cloud_key(install_root: Path, provider: str, key: str,
                    secrets_path: Path) -> list[Result]:
    """Persist a hosted-provider key (secrets.toml [inference]) + set the provider (config.toml [inference]).
    `provider` ∈ {'ollama_cloud','openrouter'}.
    """
    secret_key = "ollama_cloud_api_key" if provider == "ollama_cloud" else "openrouter_api_key"
    label = "Ollama Cloud" if provider == "ollama_cloud" else "OpenRouter"
    upsert_secret("inference", secret_key, key, path=secrets_path)
    misses = _set_inference_config(install_root, inference_provider=provider)
    res = [Result("inference", "ok",
                  f"{label} key → {secrets_path} [inference] (0600); provider → config.toml")]
    if misses:
        res.append(Result("inference_cfg", "warn", f"could not set in config.toml: {', '.join(misses)}",
                          f"Set via `setup_titan config --set inference.inference_provider={provider}`."))
    return res


def _resolve_inference_source(provider: str | None,
                              key: str | None) -> tuple[str | None, str | None, str]:
    """Resolve an explicitly-supplied (headless) inference provider + key."""
    import os
    prov = (provider or os.environ.get(ENV_INFERENCE_PROVIDER) or "").strip().lower()
    k = key if key is not None else os.environ.get(ENV_INFERENCE_KEY)
    if not prov:
        return None, None, ""
    if prov not in INFERENCE_PROVIDERS:
        return None, None, (f"unknown inference provider {prov!r} "
                            f"(expected one of {', '.join(INFERENCE_PROVIDERS)})")
    if prov in HOSTED_PROVIDERS and not (k and k.strip()):
        return None, None, (f"inference provider {prov!r} needs a key — pass "
                            f"--inference-key or ${ENV_INFERENCE_KEY}.")
    return prov, (k.strip() if k else None), ""


def _wire_inference_noninteractive(install_root: Path, provider: str,
                                   key: str | None, secrets_path: Path) -> list[Result]:
    """Wire a headlessly-supplied provider (no prompt). ``ollama_local`` needs no key; the hosted providers persist
    ``key`` to secrets.toml [inference].
    """
    if provider == "ollama_local":
        res = _wire_local_ollama(install_root)
        if not ollama_alive():
            res.append(Result("inference_local", "warn",
                              f"--inference-provider ollama_local set but no Ollama answered at "
                              f"{OLLAMA_DEFAULT_HOST} — start it before the Titan needs to chat."))
        return res
    return _wire_cloud_key(install_root, provider, key, secrets_path)


def run_inference_phase(*, default: bool, install_root: Path,
                        secrets_path: Path = SECRETS_PATH,
                        prompter: Prompter | None = None,
                        provider: str | None = None,
                        key: str | None = None) -> list[Result]:
    """pick provider; secret keys → secrets.toml [inference], the (non-secret) provider/base_url/model selection →
    config.toml [inference].
    """
    prompter = prompter or StdinPrompter()

    # ── headless supply: --inference-provider/--inference-key | env (authoritative) ──
    prov, k, src_err = _resolve_inference_source(provider, key)
    if src_err:
        return [Result("inference", "fail", src_err)]
    if prov:
        return _wire_inference_noninteractive(install_root, prov, k, secrets_path)

    alive = ollama_alive()
    if alive:
        use_local = default or prompter.confirm(
            "use_local_ollama", f"Local Ollama detected at {OLLAMA_DEFAULT_HOST}. Use it?",
            default_yes=True)
        if use_local:
            cprint(f"  Using local Ollama at {OLLAMA_DEFAULT_HOST} (most sovereign — no key).",
                   role="success")
            return _wire_local_ollama(install_root)

    # No usable local Ollama → choose a hosted provider (both need the user's key).
    cprint("  No local Ollama in use — choose a hosted inference provider:", role="text_strong")
    cprint("    [1] Ollama Cloud  (ollama.com — hosted, OpenAI-compatible; the fleet default)",
           role="text_muted")
    cprint("    [2] OpenRouter    (openrouter.ai — many models incl. a rate-limited free tier)",
           role="text_muted")
    choice = prompter.choice("inference_provider_choice", "Provider [1/2, default 1]",
                             options=["1", "2"], default="1")
    if choice == "2":
        key = prompter.until("openrouter_key",
                             f"OpenRouter API key (starts with '{OPENROUTER_KEY_PREFIX}')",
                             validate=is_openrouter_key,
                             hint=f"expected '{OPENROUTER_KEY_PREFIX}…' with ≥8 more chars",
                             secret=True)
        return _wire_cloud_key(install_root, "openrouter", key, secrets_path)
    key = prompter.until("ollama_cloud_key",
                         "Ollama Cloud API key (from https://ollama.com → API keys)",
                         validate=is_ollama_cloud_key,
                         hint="expected a long token, no spaces", secret=True)
    return _wire_cloud_key(install_root, "ollama_cloud", key, secrets_path)
