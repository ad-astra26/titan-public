"""The steps of an installation after the first look at the machine (`preflight.run_preflight`), in order."""
from __future__ import annotations

import getpass
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import state as install_state
from . import toolchain
from .backup_config import run_backup_config_phase
from .binaries import run_binaries_phase
from .channels import run_channels_phase
from .comms import run_comms_phase
from .console import run_console_phase
from .config_seed import run_config_seed_phase
from .inference import run_inference_phase
from .genesis_inputs import run_genesis_inputs_phase
from .genesis_runner import run_genesis_phase
from .provision import run_provision_phase
from .resurrect import run_resurrect_phase
from .services import run_services_phase
from .systemd_runner import run_systemd_phase
from .modes import Mode, spec_for
from .preflight import Result, summarize
from .prompts import Prompter, StdinPrompter
from .ui import HAZE, ANSI, PULSE, GROWTH, METAL, DANGER, cprint, section


# ── helpers ────────────────────────────────────────────────────────────────


def render(results: list[Result]) -> int:
    """Render a phase's results in the brand palette. Returns fail count."""
    sev_color = {"ok": GROWTH, "warn": HAZE, "fail": DANGER}
    sev_glyph = {"ok": "✓", "warn": "⚠", "fail": "✗"}
    for r in results:
        col = sev_color[r.severity]
        gly = sev_glyph[r.severity]
        print(f"  {col}{gly}{ANSI.RESET} {ANSI.BOLD}{r.name:<10}{ANSI.RESET} {r.detail}")
        if r.remediation and r.severity != "ok":
            print(f"      {METAL}→ {r.remediation}{ANSI.RESET}")
    ok, warn, fail = summarize(results)
    summary_role = "error" if fail else "warning" if warn else "success"
    cprint(f"  {ok} ok · {warn} warn · {fail} fail", role=summary_role, bold=True)
    return fail


def prompt_line(question: str, *, default: str | None = None) -> str:
    """Single-line stdin prompt; raises SystemExit if stdin is closed."""
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"  {question}{suffix}: ").strip()
    except EOFError:
        raise SystemExit(f"setup_titan: stdin closed during prompt: {question!r}")
    return ans or (default or "")


def looks_like_solana_pubkey(s: str) -> bool:
    """Heuristic base58 32-byte check (32 bytes encodes to ~32-44 base58 chars)."""
    if not (32 <= len(s) <= 44):
        return False
    alphabet = set("123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz")
    return all(c in alphabet for c in s)


def venv_python(install_root: Path) -> Path:
    return install_root / "test_env" / "bin" / "python"


def venv_pip(install_root: Path) -> Path:
    return install_root / "test_env" / "bin" / "pip"


# ── — Mode confirm + Maker wallet + Solana RPC ─────────────────────


def run_mode_phase(state: dict, mode: Mode, *, default: bool,
                   prompter: Prompter) -> list[Result]:
    """Confirm mode + capture Maker wallet + Solana RPC (modes 1/2 only)."""
    results: list[Result] = []
    spec = spec_for(mode)
    state["mode"] = mode.value

    # Modes 1/2 need a Maker wallet + Solana RPC URL.
    if spec.genesis_on_chain:
        wallet = state.setdefault("maker_wallet", "")
        if not wallet:
            if default:
                results.append(Result("wallet", "fail",
                                      "he needs your wallet's address for this birth, and --default asks nothing",
                                      "Leave out --default, or take --mode local: that needs no wallet."))
                return results
            wallet = prompter.until(
                "maker_wallet", "Maker wallet (Solana pubkey, base58)",
                validate=looks_like_solana_pubkey,
                hint="that doesn't look like a Solana pubkey (32–44 base58 chars)")
            state["maker_wallet"] = wallet
        results.append(Result("wallet", "ok", wallet))

        rpc = state.setdefault("solana_rpc", "")
        if not rpc:
            default_rpc = ("https://api.mainnet-beta.solana.com" if mode == Mode.MAINNET
                           else "https://api.devnet.solana.com")
            rpc = (default_rpc if default
                   else prompter.line("solana_rpc", "Solana RPC URL", default=default_rpc))
            if not rpc.startswith(("http://", "https://")):
                results.append(Result("rpc", "fail", f"invalid URL: {rpc!r}",
                                      "Must start with http:// or https://"))
                return results
            state["solana_rpc"] = rpc
        results.append(Result("rpc", "ok", rpc))

    install_state.save(state)
    return results


# ── — Venv + Python deps ───────────────────────────────────────────


GGUF_REPO = "CompendiumLabs/bge-small-en-v1.5-gguf"
GGUF_FILENAME = "bge-small-en-v1.5-f16.gguf"
GGUF_SHA256 = "f0b2fef971e8366438bfd2d9aefea1b0115919389448806d290237f638bae999"
GGUF_URL = f"https://huggingface.co/{GGUF_REPO}/resolve/main/{GGUF_FILENAME}"

TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_embedding_gguf(install_root: Path, py: Path) -> list[Result]:
    """Vendor the bge-small f16 GGUF into <install_root>/data/.gguf_cache and confirm the llama.cpp embedder embeds.
    Idempotent: skips the download when a sha-matching GGUF is already present (existing boxes seeded at P1).
    """
    import urllib.request

    results: list[Result] = []
    cache_dir = install_root / "data" / ".gguf_cache"
    target = cache_dir / GGUF_FILENAME

    if target.exists() and _sha256(target) == GGUF_SHA256:
        results.append(Result("embed_gguf", "ok",
                              f"GGUF already vendored ({GGUF_FILENAME}, sha verified)"))
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cprint(f"  Vendoring embedding model {GGUF_FILENAME} (~65 MB) — offline-first…",
               role="text_strong")
        tmp = target.with_suffix(".gguf.partial")
        try:
            urllib.request.urlretrieve(GGUF_URL, tmp)  # noqa: S310 (pinned HF URL)
        except Exception as e:  # noqa: BLE001
            return [Result("embed_gguf", "fail", f"GGUF download failed: {e}",
                           f"Manually place {GGUF_FILENAME} into {cache_dir} "
                           f"(source: {GGUF_URL}).")]
        got = _sha256(tmp)
        if got != GGUF_SHA256:
            tmp.unlink(missing_ok=True)
            return [Result("embed_gguf", "fail",
                           f"GGUF sha256 mismatch (got {got[:12]}…, want {GGUF_SHA256[:12]}…)",
                           "Refusing to install an unverified embedding model.")]
        tmp.rename(target)
        results.append(Result("embed_gguf", "ok",
                              f"vendored {GGUF_FILENAME} (sha verified)"))

    # Strongest check: the boot self-test (constructs the singleton, embeds
    # a probe, asserts non-zero + semantically ordered) — fails LOUD, never silent.
    check = "from titan_hcl.utils.text_embedder import self_test; raise SystemExit(0 if self_test() else 1)"
    r = subprocess.run([str(py), "-c", check], capture_output=True, text=True,
                       cwd=str(install_root))
    if r.returncode != 0:
        results.append(Result("embed_selftest", "fail",
                              "llama.cpp embedder self-test failed",
                              (r.stderr.strip().splitlines()[-1] if r.stderr else "see log")))
    else:
        results.append(Result("embed_selftest", "ok",
                              "llama.cpp embedder self-test passed (non-zero, ordered)"))
    return results


def compile_jobs(meminfo: Path = Path("/proc/meminfo"), cores: int | None = None) -> int:
    """How many compilers may run at once: one per core, but no more than one per free GB of memory."""
    cores = cores or len(os.sched_getaffinity(0))
    try:
        free_kb = next(int(ln.split()[1]) for ln in meminfo.read_text().splitlines() if ln.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return 1
    return max(1, min(cores, free_kb // (1024 * 1024)))


def pip_install_titan(pip: Path, install_root: Path, *, extra: str = "", look_only: bool = False) -> int:
    """The one way Titan's packages are installed (first time, upgrade, research): exactly the tested ones, each with
    its checksum, then he himself.
    """
    lock = install_root / "requirements" / ("research.lock" if extra else "base.lock")
    packages = [str(pip), "install", "--extra-index-url", TORCH_CPU_INDEX, "--require-hashes", "-r", str(lock)]
    if look_only:                                       # can they be had? What is missing is downloaded, nothing is installed
        return subprocess.run([*packages, "--dry-run"]).returncode
    himself = [str(pip), "install", "--no-deps", "-e", str(install_root)]
    env = {**os.environ, "CMAKE_BUILD_PARALLEL_LEVEL": str(compile_jobs())}
    return subprocess.run(packages, env=env).returncode or subprocess.run(himself, env=env).returncode


def _pip_install_research(pip: Path, install_root: Path, *, minimal: bool) -> list[Result]:
    """Install the `[research]` extra (Crawl4AI · unstructured · OCR libs) into the venv with the CPU torch index
    (never CUDA). Skipped under `--minimal`. `knowledge_worker` + `SageRecorder` depend on this.
    """
    if minimal:
        return [Result("research", "warn",
                       "--minimal: research pipeline ([research] extra) skipped.",
                       "Re-run without --minimal for Crawl4AI + unstructured (knowledge/Sage).")]
    cprint("  Installing the research pipeline ([research] — Crawl4AI · unstructured · OCR libs), "
           "CPU wheels only…", role="text_strong")
    if rc := pip_install_titan(pip, install_root, extra="[research]"):
        return [Result("research", "fail", f"[research] install exited {rc}",
                       "Inspect the pip output above; re-run (or use --minimal to skip the research stack).")]
    return [Result("research", "ok",
                   "research pipeline installed (Crawl4AI · unstructured · html2text · CPU-only)")]


def run_venv_phase(install_root: Path, *, minimal: bool = False) -> list[Result]:
    """Create venv at install_root/test_env; pip install -e . + import check."""
    venv_dir = install_root / "test_env"
    results: list[Result] = []

    if not venv_dir.exists():
        cprint(f"  Creating virtualenv at {venv_dir}…", role="text_strong")
        try:
            subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])
        except subprocess.CalledProcessError as e:
            return [Result("venv", "fail", f"venv create exited {e.returncode}",
                           "Ensure python3-venv is installed: sudo apt install python3-venv")]
        results.append(Result("venv", "ok", f"created at {venv_dir}"))
    else:
        results.append(Result("venv", "ok", f"already present at {venv_dir}"))

    pip = venv_pip(install_root)
    if not pip.exists():
        return [Result("pip", "fail", f"pip missing at {pip}",
                       "venv creation appears incomplete; delete test_env/ and re-run.")]

    cprint("  Upgrading pip…", role="text_strong")
    subprocess.check_call([str(pip), "install", "--upgrade", "pip"])

    cprint("  Installing Titan's core packages — this can take several minutes…",
           role="text_strong")
    if rc := pip_install_titan(pip, install_root):
        return [Result("pip", "fail", f"pip install exited {rc}",
                       "Inspect the pip output above; common causes: network, missing build tools (gcc).")]
    results.append(Result("pip", "ok", "core dependencies installed (CPU torch wheel)"))

    py = venv_python(install_root)
    check_src = "import titan_hcl; import duckdb; import faiss; import torch; import llama_cpp; print('OK')"
    r = subprocess.run([str(py), "-c", check_src], capture_output=True, text=True)
    if r.returncode != 0:
        return results + [Result("imports", "fail",
                                  f"core imports failed: {r.stderr.strip().splitlines()[-1] if r.stderr else 'unknown'}",
                                  "Re-run pip install; check that titan-hcl is in pyproject.toml.")]
    results.append(Result("imports", "ok", "titan_hcl + duckdb + faiss + torch + llama_cpp importable"))

    # Research pipeline ([research] extra — Crawl4AI/unstructured/html2text), CPU-only,
    # gated by --minimal. knowledge_worker + SageRecorder depend on it (9).
    results.extend(_pip_install_research(pip, install_root, minimal=minimal))

    # Seed the sovereign embedding GGUF + run the self-test (a halting
    # 'fail' Result if the embedder can't produce non-zero vectors).
    results.extend(_seed_embedding_gguf(install_root, py))

    return results


# ── Phase walker ───────────────────────────────────────────────────────────


@dataclass
class PhaseDef:
    id: str           # "phase_2", "phase_3", … (used as install_state key)
    title: str
    runner: Callable  # takes (ctx) -> list[Result]


def run_phases(*, state: dict, mode: Mode, install_root: Path, default: bool,
               minimal: bool, skip_genesis: bool, tag: str | None = None,
               build_rust: bool = False, prompter: Prompter | None = None,
               resurrect: bool = False, rpc_url: str | None = None,
               das_rpc_url: str | None = None,
               verify_only: bool = False, config_src: str | None = None,
               titan_pubkey: str | None = None,
               toolchain_pins: dict[str, str] | None = None,
               directives_file: str | None = None,
               inference_provider: str | None = None,
               inference_key: str | None = None,
               simulate: bool = False,
               best_effort: bool = False) -> int:
    """Walk the install phases ( already ran in preflight). Returns exit code."""
    prompter = prompter or StdinPrompter()
    pins = toolchain_pins or toolchain.resolve_versions(None)

    if resurrect:
        phases: list[tuple[PhaseDef, Callable[[], list[Result]]]] = [
            (PhaseDef("phase_provision", "Tools for Solana", None),
             lambda: run_provision_phase(install_root, mode, pins, resurrect=True,
                                         prompter=prompter, default=default)),
            (PhaseDef("phase_3", "His Python packages (this takes the longest)", None),
             lambda: run_venv_phase(install_root, minimal=minimal)),
            (PhaseDef("phase_services", "Search service and reading of documents", None),
             lambda: run_services_phase(install_root, minimal=minimal)),
            (PhaseDef("phase_bin", "His Rust programs", None),
             lambda: run_binaries_phase(install_root, tag=tag or "main", build_rust=build_rust, renew=True)),
            (PhaseDef("phase_resurrect", "Bringing him back", None),
             lambda: run_resurrect_phase(install_root, venv_python=venv_python(install_root),
                                         titan_id=state.get("titan_id"), rpc_url=rpc_url,
                                         das_rpc_url=das_rpc_url,
                                         verify_only=verify_only, config_src=config_src,
                                         titan_pubkey=titan_pubkey, best_effort=best_effort)),
            (PhaseDef("phase_7", "Service, first start, health", None),
             lambda: run_systemd_phase(state, install_root, mode, default=default, prompter=prompter)),
            (PhaseDef("phase_console", "His console", None),
             lambda: run_console_phase(state, install_root, user=getpass.getuser())),
            (PhaseDef("phase_channels", "Channels (Telegram and others)", None),
             lambda: run_channels_phase(install_root, user=getpass.getuser())),
        ]
        return _walk(phases, state, install_root, rehearsal=verify_only)

    phases: list[tuple[PhaseDef, Callable[[], list[Result]]]] = [
        (PhaseDef("phase_2", "Way of birth and your wallet", None),
         lambda: run_mode_phase(state, mode, default=default, prompter=prompter)),
        # Provision the toolchain right after the quick mode/wallet capture and
        # BEFORE venv/binaries/genesis — so a bad wallet fails fast
        # instead of after a multi-minute toolchain install.
        (PhaseDef("phase_provision", "Tools for Solana", None),
         lambda: run_provision_phase(install_root, mode, pins, resurrect=False,
                                     prompter=prompter, default=default)),
        (PhaseDef("phase_3", "His Python packages (this takes the longest)", None),
         lambda: run_venv_phase(install_root, minimal=minimal)),
        (PhaseDef("phase_services", "Search service and reading of documents", None),
         lambda: run_services_phase(install_root, minimal=minimal)),
        (PhaseDef("phase_bin", "His Rust programs", None),
         lambda: run_binaries_phase(install_root, tag=tag or "main", build_rust=build_rust, renew=True)),
        (PhaseDef("phase_cfg", "His settings", None),
         lambda: run_config_seed_phase(install_root, mode, state)),
        (PhaseDef("phase_backup", "Permanent backups and their encryption", None),
         lambda: run_backup_config_phase(install_root, mode, prompter=prompter, default=default)),
        (PhaseDef("phase_4", "Language model", None),
         lambda: run_inference_phase(default=default, install_root=install_root, prompter=prompter,
                                     provider=inference_provider, key=inference_key)),
        (PhaseDef("phase_5", "Telegram", None),
         lambda: run_comms_phase(install_root=install_root, default=default, prompter=prompter)),
        (PhaseDef("phase_identity", "His name, his maker, his directives", None),
         lambda: run_genesis_inputs_phase(install_root, mode, state,
                                          prompter=prompter, default=default,
                                          directives_file=directives_file)),
        (PhaseDef("phase_6", "Birth", None),
         lambda: ([Result("genesis", "warn", "--skip-genesis requested.")] if skip_genesis
                  else run_genesis_phase(install_root, mode, venv_python=venv_python(install_root),
                                         simulate=simulate))),
        (PhaseDef("phase_7", "Service, first start, health", None),
         lambda: run_systemd_phase(state, install_root, mode, default=default, prompter=prompter)),
        (PhaseDef("phase_console", "His console", None),
         lambda: run_console_phase(state, install_root, user=getpass.getuser())),
        (PhaseDef("phase_channels", "Channels (Telegram and others)", None),
         lambda: run_channels_phase(install_root, user=getpass.getuser())),
    ]
    if simulate:
        phases = [p for p in phases if p[0].id not in ("phase_7", "phase_console", "phase_channels")]
        phases.append(
            (PhaseDef("phase_simready", "Rehearsal: result", None),
             lambda: [Result("readiness", "ok",
                             "Mainnet-readiness SIMULATION complete — toolchain, venv, binaries, "
                             "config + the full genesis ceremony all exercised; 0 SOL spent, "
                             "nothing minted. Re-run without --simulate to perform the real birth.")]))
    return _walk(phases, state, install_root, rehearsal=simulate)


def _still_there(install_root: Path) -> dict[str, bool]:
    """The steps that are done once, because they ask the owner or bring him to life, and whether what they left is
    still there. All other steps look for themselves what is missing, so they run every time: packages, programs
    and services can be gone, or belong to an older version.
    """
    settings = (install_root / "titan_hcl" / "config.toml").exists()
    alive = (install_root / "data" / "titan_identity_keypair.json").exists()
    return {"phase_2": settings, "phase_cfg": settings, "phase_backup": settings, "phase_4": settings, "phase_5": settings, "phase_identity": settings,
            "phase_6": alive, "phase_resurrect": alive}


def _walk(phases: list[tuple[PhaseDef, Callable[[], list[Result]]]], state: dict, install_root: Path, *, rehearsal: bool = False) -> int:
    """Render + persist each phase in order; halt on the first 'fail'. Returns exit code."""
    there = _still_there(install_root)
    a_birth = any(phase.id == "phase_6" for phase, _ in phases)
    if a_birth and any(install_state.phase_done(state, p) and not there[p] for p in ("phase_6", "phase_resurrect")):
        cprint(f"A Titan was born on this machine, but his data is not in {install_root}. Nothing was changed.", role="error", bold=True)
        cprint("  You have a copy of it: put it back, or use `restore` (docs/operating/backup-recovery.md).\n"
               f"  You want a new Titan instead: rm {install_state.STATE_PATH}, then run this again.", role="text_strong")
        return 1
    for phase, run in phases:
        if there.get(phase.id) and install_state.phase_done(state, phase.id):
            cprint(f"  ✓ {phase.title} (done before)", role="success")
            continue
        section(phase.title)
        results = run()
        fails = render(results)
        if fails:
            install_state.mark_phase(state, phase.id, "failed", action=phase.title)
            cprint(f"\nPhase '{phase.title}' FAILED — fix the issues above and re-run.",
                   role="error", bold=True)
            return 1
        install_state.mark_phase(state, phase.id, "rehearsed" if rehearsal and phase.id in ("phase_6", "phase_resurrect") else "done", action=phase.title)
        cprint(f"  ✓ {phase.title} complete.", role="success")

    cprint("\nAll phases complete. Titan is installed, enabled, and (if genesis ran) running.",
           role="success", bold=True)
    return 0
