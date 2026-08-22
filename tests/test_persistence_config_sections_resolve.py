"""Falsifier: every persistence section a caller asks for must actually exist.

`IMWConfig.from_titan_config_section(name)` returns a DISABLED default when
`name` matches no section in `config.toml` — it does not raise. Callers then do:

    cfg = IMWConfig.from_titan_config_section("persistence_meta_teacher")
    if cfg.enabled and cfg.mode != "disabled":
        self._writer = get_client(...)          # never taken

…so a stale name is not an error, a warning, or even a caught exception. The
branch is simply never taken and the code silently falls back. There is nothing
to see in a log.

THE LIVE INSTANCE (found 2026-08-22): the config format moved from
`[persistence_observatory]` to dotted `[persistence.observatory]`. Four callers
were migrated; `reasoning_binding.py` was not, and still asks for
`"persistence_meta_teacher"`. No section by that name exists, so the
IMW-writer opt-in there can never engage — not today, and not even if someone
later adds `[persistence.meta_teacher]`, because the lookup spells it the old
way. A dormant feature that cannot be switched on.

The same rename also left `tests/test_sqlite_writer_aliases.py` asking for
`"persistence_observatory"`, which is why it had two failing tests: they were
loading the disabled default and asserting on it.

This test pins the convention: a section name that is asked for must resolve,
or be explicitly declared optional here with a reason.
"""
from __future__ import annotations

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "titan_hcl" / "config.toml"

#: Names a caller may request that intentionally have no section. Each needs a
#: reason — an entry here is a claim that the absence is BY DESIGN.
OPTIONAL_SECTIONS: dict[str, str] = {
    "persistence.meta_teacher":
        "BY DESIGN, verified 2026-08-22. `ReasoningBindingStore._attach_writer` is an "
        "opt-in: `if cfg.enabled and cfg.mode != 'disabled'` — attach an IMW writer IF "
        "one is configured for this db, else direct writes. Its db "
        "(`data/meta_teacher/reasoning_bindings.db`) has no dedicated writer today, and "
        "single-writer discipline is held instead by the read_only=True flag on the "
        "meta_reasoning reader. Adding the section would ENABLE a writer — a design "
        "decision, not a naming fix, so it is declared optional rather than invented here. "
        "Delete this entry if the section is ever added.",
}


def _declared_sections() -> set[str]:
    return set(re.findall(r"^\[([^\]]+)\]", CONFIG.read_text(), re.M))


def _requested_sections() -> list[tuple[str, str, int]]:
    out = []
    for path in sorted((ROOT / "titan_hcl").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if getattr(fn, "attr", None) != "from_titan_config_section":
                continue
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue          # computed name — out of scope for a static check
            name = node.args[0].value
            if isinstance(name, str):
                out.append((name, path.relative_to(ROOT).as_posix(), node.lineno))
    return out


def test_config_file_is_readable():
    assert CONFIG.is_file(), f"{CONFIG} missing"
    assert _declared_sections(), "no [sections] parsed — the check would pass vacuously"


def test_every_requested_persistence_section_resolves():
    """THE FALSIFIER. A name that resolves to nothing yields a DISABLED config
    and silently disables whatever it gates."""
    declared = _declared_sections()
    requested = _requested_sections()
    assert requested, "no from_titan_config_section calls found — check is vacuous"

    missing = [
        (name, path, line) for name, path, line in requested
        if name not in declared and name not in OPTIONAL_SECTIONS
    ]
    assert not missing, (
        "persistence section(s) requested but not declared in config.toml:\n  "
        + "\n  ".join(f"{p}:{l} asks for [{n}]" for n, p, l in missing)
        + "\n\nfrom_titan_config_section() returns a DISABLED default for an unknown "
          "name — it does not raise — so whatever this gates is silently off. Either "
          "fix the name, add the section, or declare it in OPTIONAL_SECTIONS with a reason."
    )


def test_the_dotted_convention_is_used():
    """The rename that caused this: `persistence_x` → `persistence.x`."""
    offenders = [
        (name, path, line) for name, path, line in _requested_sections()
        if re.fullmatch(r"persistence_[a-z_]+", name)
    ]
    assert not offenders, (
        "underscore-style persistence section name(s) — the config uses dotted "
        "sub-sections (`[persistence.observatory]`), so these can never match:\n  "
        + "\n  ".join(f"{p}:{l} → {n!r}" for n, p, l in offenders)
    )


def test_the_known_sections_are_still_dotted():
    """Counterweight: if the config ever moves BACK to underscores, this test
    tells us to update the convention rather than silently drift again."""
    declared = _declared_sections()
    for expected in ("persistence", "persistence.observatory",
                     "persistence.social_graph", "persistence.events_teacher",
                     "persistence.consciousness"):
        assert expected in declared, f"[{expected}] is gone — convention changed?"
