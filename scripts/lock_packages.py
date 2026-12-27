#!/usr/bin/env python3
"""The exact packages a Titan is installed with: `requirements/base.lock` and `requirements/research.lock`, each
version with its checksums.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCKS = {"base": (), "research": ("research",)}
PYTHON, PLATFORM = "3.12", "x86_64-manylinux_2_28"
TORCH = "https://download.pytorch.org/whl/cpu"           # without the 5 GB for graphics cards


def name(raw: str) -> str:
    return re.sub(r"[-_.]+", "-", raw).lower()


def versions(text: str) -> dict[str, str]:
    return {name(m[1]): m[2] for m in re.finditer(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)", text, re.M)}


def _order(version: str) -> list[int]:
    return [int(x) if x.isdigit() else -1 for x in re.split(r"[.+]|(?<=\d)(?=[a-z])", version)]


def resolve(extras: tuple[str, ...], limits: dict[str, str], hashes: bool = False) -> tuple[str, str]:
    """(the lock's text, the reason why there is none)."""
    with tempfile.TemporaryDirectory() as tmp:
        given = Path(tmp, "limits.txt")
        given.write_text("".join(f"{n}{v}\n" for n, v in sorted(limits.items())))
        cmd = ["uv", "pip", "compile", str(ROOT / "pyproject.toml"), "-c", str(given), "--python-version", PYTHON, "--python-platform", PLATFORM,
               "--extra-index-url", TORCH, "--index-strategy", "unsafe-best-match", "--no-annotate", "--no-header", "-q", "-o", str(Path(tmp, "out"))]
        cmd += [f"--extra={e}" for e in extras] + (["--generate-hashes"] if hashes else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (Path(tmp, "out").read_text(), "") if r.returncode == 0 else ("", " ".join(r.stderr.split()))


def flaws(lock: str) -> list[tuple[str, str, str | None]]:
    """(package, flaw, the smallest version that repairs it)."""
    scanner = shutil.which("osv-scanner") or max(map(str, Path.home().glob(".cache/*/osv-scanner-*")), default=None)
    if not scanner:
        sys.exit("osv-scanner is not installed")
    with tempfile.TemporaryDirectory() as tmp:
        given = Path(tmp, "requirements.txt")
        given.write_text("".join(f"{n}=={v}\n" for n, v in versions(lock).items()))
        r = subprocess.run([scanner, "scan", "source", "--format", "json", "--lockfile", str(given)], capture_output=True, text=True)
    if r.returncode not in (0, 1):
        sys.exit(f"the scanner could not look: {r.stderr[-300:]}")
    found = []
    for p in (p for res in json.loads(r.stdout).get("results") or [] for p in res["packages"]):
        n, v = name(p["package"]["name"]), p["package"]["version"].split("+")[0]
        for flaw in p["vulnerabilities"]:
            fixed = [e["fixed"] for a in flaw.get("affected", []) if name(a["package"]["name"]) == n for span in a.get("ranges", [])
                     if span["type"] == "ECOSYSTEM" for e in span["events"] if "fixed" in e]
            found.append((n, flaw["id"], min((f for f in fixed if _order(f) > _order(v)), key=_order, default=None)))
    return found


def raise_what_is_flawed(keep: dict[str, str]) -> str:
    """The research lock: the versions we have, except those with a flaw, and what these need."""
    at_least: dict[str, str] = {}
    stays: set[str] = set()
    for _ in range(60):
        lock, why = resolve(LOCKS["research"], {**{n: f"=={v}" for n, v in keep.items() if n not in at_least}, **{n: f">={v}" for n, v in at_least.items()}})
        if why:
            named = [name(m) for m in re.findall(r"([A-Za-z0-9_.-]+)==\d", why)]
            loose = next((n for n in named if n in keep and n not in at_least), None)
            wanted = next((n for n, v in at_least.items() if f"{n}>={v}" in why.replace("_", "-").lower()), None)
            if loose:
                keep.pop(loose)
            elif wanted:                              # another package we need does not go with the repaired one
                stays.add(wanted)
                at_least.pop(wanted)
            else:
                sys.exit(f"no solution: {why[:900]}")
            continue
        more = {}
        for n, _, repaired in flaws(lock):
            if repaired and n not in stays and _order(repaired) > _order(more.get(n, at_least.get(n, "0"))):
                more[n] = repaired
        if not more:
            return lock
        at_least.update(more)
    sys.exit("no end after 60 rounds")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--newest", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--start-from", type=Path, help="a `pip freeze` whose versions are kept, for the first lock")
    a = ap.parse_args()
    full = ROOT / "requirements" / "research.lock"
    before = versions((a.start_from or full).read_text()) if (a.start_from or full).exists() else {}
    if a.check:
        lock, why = resolve(LOCKS["research"], {n: f"=={v}" for n, v in before.items()})
        open_ = sorted({f"{n} {f} → {r}" for n, f, r in flaws(full.read_text()) if r})
        print(why[:600] or "\n".join(open_) or "the lock fits pyproject.toml; no known flaw that can be repaired")
        return 1 if why or open_ else 0
    after = versions(resolve(LOCKS["research"], {})[0] if a.newest else raise_what_is_flawed(dict(before)))
    full.parent.mkdir(exist_ok=True)
    for lock, extras in LOCKS.items():
        text, why = resolve(extras, {n: f"=={v}" for n, v in after.items()}, hashes=True)
        if why:
            sys.exit(f"{lock}: {why[:900]}")
        full.with_name(f"{lock}.lock").write_text(f"# Exact, tested packages for Python {PYTHON} on x86-64 Linux. Made by scripts/lock_packages.py; do not edit.\n{text}")
    print(f"{len(after)} packages; changed: " + (", ".join(f"{n} {before.get(n, 'new')} → {v}" for n, v in after.items() if before.get(n) != v) or "none"))
    print("known flaws that stay: " + (", ".join(sorted({f"{n} ({f})" for n, f, _ in flaws(full.read_text()) if f.startswith("GHSA")})) or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
