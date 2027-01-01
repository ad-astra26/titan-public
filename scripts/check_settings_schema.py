#!/usr/bin/env python3
"""Every setting a tracked file ships stands in `titan_hcl/config_schema.toml`: the kernel does not start with
one that is missing there.
"""
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = {"params": "titan_hcl/titan_params.toml", "config": "titan_hcl/config.toml.example"}
SCHEMA = "titan_hcl/config_schema.toml"


def names(settings: dict, before: str = "") -> set[str]:
    found: set[str] = set()
    for key, value in settings.items():
        if isinstance(value, dict):
            found |= names(value, f"{before}{key}.")
        elif isinstance(value, list) and value and all(isinstance(one, dict) for one in value):
            found |= set().union(*(names(one, f"{before}{key}[].") for one in value))
        else:
            found.add(before + key)
    return found


def read(path: str, staged: bool = False) -> dict:
    return tomllib.loads(subprocess.run(["git", "show", f":{path}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout if staged
                         else (ROOT / path).read_text(encoding="utf-8"))


def main() -> int:
    staged, missing = "--staged" in sys.argv[1:], 0
    schema = read(SCHEMA, staged)
    for space, path in SHIPPED.items():
        for name in sorted(names(read(path, staged)) - set(schema[space])):
            missing += 1
            print(f"{path}: the setting {name} is missing in {SCHEMA} [{space}]; the kernel would not start")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
