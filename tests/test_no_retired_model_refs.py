"""Guard: no references to provider-retired LLM models on any guarded surface.

A stale retired-model reference deceives a future reader (it looks current) and
can 410 at runtime as a fallback default. See scripts/check_retired_models.py for
the registry and the guarded-surface list.

WIDENED 2026-08-25. The guard previously scanned `titan_hcl/**.py` ONLY, and was
GREEN while ten stale refs sat just outside that window — including two LIVE API
payloads in scripts/persona_endurance.py and `ollama_model = "deepseek-v3.1:671b"`
in the tracked config.toml.example (inherited by every fresh install). A guard
whose window is narrower than the defect's reach is a false green.

FALSIFIERS (each asserted below — a guard that survives its own sabotage is a stub):
  · a retired id in scripts/**.py            -> RED
  · a retired id in titan_hcl/*.toml*        -> RED
  · a bare `# retired-ok` with NO reason      -> still RED (no silent suppression)
  · `# retired-ok: <reason>`                  -> suppressed (reviewed history)
  · a missing scan surface                    -> RED, never a silent pass

Run: python -m pytest tests/test_no_retired_model_refs.py -q -p no:anchorpy
"""
import importlib.util
import pathlib

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Load the guard script by path — do NOT insert scripts/ onto sys.path (that
# shadows same-named modules other conftest imports pull in → ModuleNotFoundError).
_spec = importlib.util.spec_from_file_location(
    "check_retired_models", _ROOT / "scripts" / "check_retired_models.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
scan, RETIRED_MODELS, guarded_paths = _mod.scan, _mod.RETIRED_MODELS, _mod.guarded_paths


def test_no_retired_model_references():
    """The real assertion: the repo is clean across every guarded surface."""
    hits = scan(_ROOT)
    detail = "\n".join(f"  {p}:{ln} [{m}] {t}" for p, ln, m, t in hits)
    assert not hits, (
        f"{len(hits)} reference(s) to provider-retired models "
        f"({', '.join(RETIRED_MODELS)}) found — purge them, or mark a deliberate "
        f"historical note with `# retired-ok: <reason>`:\n{detail}"
    )


def test_guarded_surface_covers_scripts_and_toml():
    """The widening itself is load-bearing — assert the surface, not just the result.

    Without this, someone narrowing the glob back to `titan_hcl/**.py` would still
    see a green suite: the repo is clean, so a narrower scan also passes.
    """
    names = {p.name for p in guarded_paths(_ROOT)}
    rels = {str(p.relative_to(_ROOT)) for p in guarded_paths(_ROOT)}
    assert any(r.startswith("scripts/") for r in rels), \
        "scripts/**.py is not on the guarded surface — live API payloads live there"
    assert "config.toml.example" in names, (
        "config.toml.example is not scanned — note its suffix is `.example`, so a "
        "plain `*.toml` glob misses it (this exact bug was caught on 2026-08-25)")
    assert any(r.startswith("titan_hcl/") and r.endswith(".py") for r in rels), \
        "titan_hcl/**.py fell off the guarded surface"


def test_bak_snapshots_are_not_scanned():
    """Frozen `.bak*` history must not red the gate — an ignored gate is worse than none."""
    assert not [p for p in guarded_paths(_ROOT) if ".bak" in p.name], \
        "`.bak*` snapshots are frozen history and must stay off the guarded surface"


def test_sabotage_in_scripts_is_caught(tmp_path):
    """FALSIFIER: plant a retired id under scripts/ — the guard must die."""
    sab = _ROOT / "scripts" / "_falsifier_tmp.py"
    sab.write_text('MODEL = "deepseek-v3.1:671b"\n')
    try:
        hits = scan(_ROOT)
        assert any("_falsifier_tmp.py" in h[0] for h in hits), \
            "guard did NOT catch a retired id planted in scripts/ — it is a stub"
    finally:
        sab.unlink(missing_ok=True)
    assert not scan(_ROOT), "sabotage not fully cleaned up"


@pytest.mark.parametrize("line,should_be_caught", [
    ('X = "gemma3:12b"', True),                                 # bare reference
    ('X = "gemma3:12b"  # retired-ok', True),                   # pragma with NO reason
    ('X = "gemma3:12b"  # retired-ok: kept as history', False),  # reviewed opt-out
])
def test_pragma_requires_a_reason(line, should_be_caught):
    """An opt-out must be arguable: `# retired-ok` alone may not suppress."""
    sab = _ROOT / "scripts" / "_falsifier_pragma_tmp.py"
    sab.write_text(line + "\n")
    try:
        caught = any("_falsifier_pragma_tmp.py" in h[0] for h in scan(_ROOT))
        assert caught is should_be_caught, (
            f"line {line!r}: expected caught={should_be_caught}, got {caught}")
    finally:
        sab.unlink(missing_ok=True)


def test_missing_surface_fails_closed(tmp_path):
    """A scan root without the guarded dirs must RAISE, never quietly pass."""
    with pytest.raises(FileNotFoundError):
        scan(tmp_path)
