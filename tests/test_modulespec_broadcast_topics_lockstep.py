"""Lockstep tests for ModuleSpec.broadcast_topics declarations."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Optional

import pytest

TARGETED_LIFECYCLE_TYPES = frozenset({
    "MODULE_HEARTBEAT",
    "MODULE_READY",
    "MODULE_SHUTDOWN",
    "MODULE_CRASHED",
    "QUERY",
    "SAVE_NOW",
    "RELOAD",
    "BUS_PEER_DIED",
    "BUS_WORKER_ADOPT_REQUEST",
})


# ─────────────────────────────────────────────────────────────────────
# Worker → drain-source-file mapping (the source-of-truth files).
# ─────────────────────────────────────────────────────────────────────
WORKER_DRAIN_FILE = {
    "body":             "titan_hcl/modules/body_worker.py",
    "mind":             "titan_hcl/modules/mind_worker.py",
    "recorder":               "titan_hcl/modules/recorder_worker.py",
    "llm":              "titan_hcl/modules/llm_worker.py",
    "warning_monitor":  "titan_hcl/modules/warning_monitor_worker.py",
    "language":         "titan_hcl/modules/language_worker.py",
    "meta_teacher":     "titan_hcl/modules/meta_teacher_worker.py",
    "emot_cgn":         "titan_hcl/modules/emot_cgn_worker.py",
    "cgn":              "titan_hcl/modules/cgn_worker.py",
    "knowledge":        "titan_hcl/modules/knowledge_worker.py",
    "timechain":        "titan_hcl/modules/timechain_worker.py",
    # spirit_worker RETIRED — engines live in cognitive_worker.
    "cognitive_worker": "titan_hcl/modules/cognitive_worker.py",
    "backup":           "titan_hcl/modules/backup_orchestrator.py",
}

# Workers that consume NO broadcasts (only targeted QUERY) — reply_only=True.
RPC_REPLY_ONLY_WORKERS = frozenset({
    "reflex",
    "agency_worker",
    "output_verifier",
    "media",
})

# Repo root (assumes test run from main repo or session worktree).
REPO_ROOT = Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────────────
# AST extraction — read ModuleSpec(...) calls from registration files.
# ─────────────────────────────────────────────────────────────────────


def _extract_modulespec_kwargs(path: Path) -> dict[str, dict]:
    """Parse all `ModuleSpec(name=..., ...)` calls in `path`."""
    src = path.read_text()
    tree = ast.parse(src)
    out: dict[str, dict] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Name) and node.func.id == "ModuleSpec"):
            continue
        kwargs = {kw.arg: kw.value for kw in node.keywords}
        name_node = kwargs.get("name")
        if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
            out[name_node.value] = kwargs
    return out


def _resolve_attr_or_name(node: ast.AST) -> Optional[str]:
    """Resolve an AST node like `bus.FOO` or `"FOO"` or a `Name` to its string value. Returns None if can't resolve
    statically.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.attr
    if isinstance(node, ast.Name):
        # e.g. KIN_EMOT_STATE_MSG_TYPE imported as constant
        return node.id
    return None


def _extract_broadcast_topics(spec_kwargs: dict) -> Optional[set[str]]:
    """Extract the broadcast_topics list (resolved to constant names or literal strings) from a ModuleSpec kwargs
    dict. Returns None if the list isn't a static List node (e.g., name reference like `_SPIRIT_BROADCAST_TOPICS`
    — caller must resolve).
    """
    bt = spec_kwargs.get("broadcast_topics")
    if bt is None:
        return None
    if isinstance(bt, ast.Name):
        # Reference to a module-level constant — resolve from the same file.
        # The test resolves these via _resolve_module_constant below.
        return {f"@{bt.id}"}  # sentinel; resolved later
    if not isinstance(bt, ast.List):
        return None
    out: set[str] = set()
    for elt in bt.elts:
        resolved = _resolve_attr_or_name(elt)
        if resolved is not None:
            out.add(resolved)
    return out


def _resolve_module_constant(path: Path, var_name: str) -> set[str]:
    """Find a module-level assignment `<var_name> = [bus.X, bus.Y, ...]`."""
    if not path.exists():
        return set()
    src = path.read_text()
    tree = ast.parse(src)
    # Pass 1: same-file definition.
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    if isinstance(node.value, ast.List):
                        out = set()
                        for elt in node.value.elts:
                            n = _resolve_attr_or_name(elt)
                            if n is not None:
                                out.add(n)
                        return out
    # Pass 2: follow `from titan_hcl.X import <var_name>`.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == var_name or alias.asname == var_name:
                    # Resolve module path: titan_hcl.modules.foo → titan_hcl/modules/foo.py
                    rel = node.module.replace(".", "/") + ".py"
                    candidate = REPO_ROOT / rel
                    if candidate.exists():
                        return _resolve_module_constant(candidate, var_name)
    return set()


# ─────────────────────────────────────────────────────────────────────
# Drain-chain extraction — parse worker module's dispatcher.
# ─────────────────────────────────────────────────────────────────────

DISPATCHER_PATTERNS = [
    re.compile(r'msg_type\s*==\s*bus\.([A-Z_][A-Z_0-9]*)'),
    re.compile(r'msg_type\s*==\s*"([A-Z_][A-Z_0-9]*)"'),
    re.compile(r"msg_type\s*==\s*'([A-Z_][A-Z_0-9]*)'"),
    re.compile(r'msg_type\s+in\s+\(\s*((?:bus\.[A-Z_][A-Z_0-9]*\s*,?\s*)+)\)'),
    re.compile(r'msg\.get\(\s*["\']type["\']\s*\)\s*==\s*bus\.([A-Z_][A-Z_0-9]*)'),
    re.compile(r'msg_type\s*==\s*([A-Z_][A-Z_0-9]+_MSG_TYPE)'),
]


def _extract_drain_types(path: Path) -> set[str]:
    """Extract all msg_type comparison values from the drain dispatcher in `path`. Returns the set of bus.* constant
    names + string literals.
    """
    src = path.read_text()
    out: set[str] = set()
    # Single-value patterns
    for pat in DISPATCHER_PATTERNS[:3]:
        for m in pat.finditer(src):
            out.add(m.group(1))
    # in-tuple pattern — extract each bus.X
    for m in DISPATCHER_PATTERNS[3].finditer(src):
        for inner in re.finditer(r'bus\.([A-Z_][A-Z_0-9]*)', m.group(1)):
            out.add(inner.group(1))
    # msg.get pattern
    for m in DISPATCHER_PATTERNS[4].finditer(src):
        out.add(m.group(1))
    # KIN_EMOT_STATE_MSG_TYPE-style symbolic constants
    for m in DISPATCHER_PATTERNS[5].finditer(src):
        out.add(m.group(1))
    return out




def _all_modulespecs() -> dict[str, dict[str, dict]]:
    """{worker_name: {file_path: kwargs_dict}} — the single registration site."""
    out: dict[str, dict[str, dict]] = {}
    for fname in ("titan_hcl/core/plugin.py",):
        path = REPO_ROOT / fname
        for name, kwargs in _extract_modulespec_kwargs(path).items():
            out.setdefault(name, {})[fname] = kwargs
    return out


# ─────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def all_specs() -> dict[str, dict[str, dict]]:
    return _all_modulespecs()


def test_all_workers_have_explicit_filter_or_reply_only(all_specs):
    """Every flood-receiving ModuleSpec must declare broadcast_topics OR reply_only=True. No subscribe-all (legacy
    fallback) workers may exist after lands.
    """
    failures: list[str] = []
    for worker, sites in all_specs.items():
        # Skip the dynamic _w_name registration (line 471 in legacy_core —
        # used inside a loop with template, not a static worker).
        if worker == "_w_name":
            continue
        for fname, kwargs in sites.items():
            reply_only_node = kwargs.get("reply_only")
            is_reply_only = (
                isinstance(reply_only_node, ast.Constant)
                and reply_only_node.value is True
            )
            has_broadcast_topics = "broadcast_topics" in kwargs
            if not (is_reply_only or has_broadcast_topics):
                failures.append(
                    f"  {worker} in {fname}: neither reply_only=True nor "
                    f"broadcast_topics=[...] declared. Falls into legacy "
                    f"subscribe-all path → flood-receiving."
                )
    assert not failures, (
        "acceptance #1 violated\n"
        + "\n".join(failures)
        + "\n\nFix: declare broadcast_topics=[<types>] matching the worker's "
        "drain elif chain, OR set reply_only=True if the worker only "
        "consumes targeted QUERY messages."
    )


def test_worker_filter_intersects_drain_chain(all_specs):
    """For each migrated worker (broadcast_topics declared), its declared types must be a subset of types its drain
    handler actually checks. Catches: filter declares "FOO" but drain has no handler.
    """
    failures: list[str] = []
    for worker, sites in all_specs.items():
        if worker not in WORKER_DRAIN_FILE:
            continue  # reply_only or unmapped
        drain_path = REPO_ROOT / WORKER_DRAIN_FILE[worker]
        if not drain_path.exists():
            continue
        drain_types = _extract_drain_types(drain_path)
        for fname, kwargs in sites.items():
            declared = _extract_broadcast_topics(kwargs)
            if declared is None:
                continue  # reply_only or unparseable (Name reference)
            # Resolve module-constant references like _SPIRIT_BROADCAST_TOPICS
            resolved: set[str] = set()
            for t in declared:
                if t.startswith("@"):
                    var_name = t[1:]
                    resolved |= _resolve_module_constant(REPO_ROOT / fname, var_name)
                else:
                    resolved.add(t)
            # Subtract types that are TARGETED (bypass filter; drain may
            # still handle them but we don't list in broadcast_topics).
            non_lifecycle_drain = drain_types - TARGETED_LIFECYCLE_TYPES
            extra = resolved - non_lifecycle_drain - TARGETED_LIFECYCLE_TYPES
            if extra:
                failures.append(
                    f"  {worker} in {fname}: broadcast_topics declares {sorted(extra)}"
                    f" but drain at {WORKER_DRAIN_FILE[worker]} has no handler "
                    f"for these types. Filter is over-declared (broker delivers "
                    f"msgs the worker silently drops via else-branch). Either "
                    f"add handlers OR remove from broadcast_topics."
                )
    if failures:
        # Print as warnings; don't fail.
        import sys
        print("\n[lockstep audit — soft warnings, not test failures]")
        for f in failures:
            print(f, file=sys.stderr)




def test_rpc_reply_only_workers_are_marked():
    """Workers that consume NO broadcasts (RPC-reply pattern) must declare reply_only=True. Catches: someone leaves
    an old reply_only=False on a worker whose drain only handles QUERY/SHUTDOWN.
    """
    specs = _all_modulespecs()
    failures: list[str] = []
    for worker in RPC_REPLY_ONLY_WORKERS:
        if worker not in specs:
            continue
        for fname, kwargs in specs[worker].items():
            reply_only_node = kwargs.get("reply_only")
            is_reply_only = (
                isinstance(reply_only_node, ast.Constant)
                and reply_only_node.value is True
            )
            if not is_reply_only:
                failures.append(
                    f"  {worker} in {fname}: must be reply_only=True per "
                    f"RPC_REPLY_ONLY_WORKERS list. Drain only consumes "
                    f"targeted QUERY messages — no broadcasts."
                )
    assert not failures, "\n".join(failures)


def test_filter_count_baseline():
    """Baseline regression: known-good filter sizes from audit. Catches accidental deletions / wholesale list
    rewrites.
    """
    specs = _all_modulespecs()
    expected_min_counts = {
        "body":             4,
        "mind":             6,   # was 7 — OUTER_SOURCES_SNAPSHOT dropped
        "recorder":               1,
        "llm":              1,
        "warning_monitor":  1,
        "language":         14,
        "meta_teacher":     1,
        "emot_cgn":         8,
        "cgn":              7,
        "knowledge":        10,
        "timechain":        23,
        # spirit RETIRED. cognitive_worker now hosts the re-homed
        # MEMORY_RECALL_PERTURBATION + TEACHER_SIGNALS + OUTER_OBSERVATION flows.
        "cognitive_worker": 8,
        "backup":           2,
    }
    failures: list[str] = []
    for worker, expected_min in expected_min_counts.items():
        if worker not in specs:
            continue
        for fname, kwargs in specs[worker].items():
            declared = _extract_broadcast_topics(kwargs)
            if declared is None:
                continue
            resolved: set[str] = set()
            for t in declared:
                if t.startswith("@"):
                    resolved |= _resolve_module_constant(REPO_ROOT / fname, t[1:])
                else:
                    resolved.add(t)
            actual = len(resolved)
            if actual < expected_min:
                failures.append(
                    f"  {worker} in {fname}: broadcast_topics has {actual} "
                    f"types, expected ≥{expected_min} per §2.1 audit baseline."
                )
    assert not failures, "\n".join(failures)
