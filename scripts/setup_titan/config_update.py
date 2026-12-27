"""Bring an existing `config.toml` up to date with the version that is about to start."""
from __future__ import annotations

import re
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .config_model import _KEY_RE, _SECTION_RE, _is_unclosed_array, _split_inline_comment, set_by_dotted
from .preflight import Result

GONE = "# no longer a setting of Titan:"


@dataclass
class _Block:
    """One `[section]` (or `[[list]]` element): its header with the comment above, and its settings in order."""
    name: str
    is_list: bool
    header: list[str] = field(default_factory=list)
    settings: list[tuple[str, list[str]]] = field(default_factory=list)     # (key, comment lines + the setting's lines)


def _blocks(text: str) -> list[_Block]:
    out = [_Block("", False)]
    above: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        head, key = _SECTION_RE.match(line), _KEY_RE.match(line)
        if not line.strip():
            above = []
        elif line.lstrip().startswith("#"):
            above.append(line)
        elif head:
            out.append(_Block(head[1].strip(), line.lstrip().startswith("[["), [*above, line]))
            above = []
        elif key:
            end = _end_of_value(lines, i)
            out[-1].settings.append((key[2], [*above, *lines[i:end]]))
            above, i = [], end - 1
        i += 1
    return out


def _end_of_value(lines: list[str], start: int) -> int:
    """The line after the setting that begins at `start` (a list may go over several lines)."""
    value = _split_inline_comment(_KEY_RE.match(lines[start])[3])[0]
    end = start + 1
    while _is_unclosed_array(value) and end < len(lines):
        value += _split_inline_comment(lines[end])[0]
        end += 1
    return end


def _flat(d: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in d.items():
        name = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flat(v, name))
        else:
            out[name] = v
    return out


def _comment_out_what_is_gone(text: str, known: set[str]) -> tuple[str, list[str]]:
    lines, out, gone = text.splitlines(), [], []
    section, i = "", 0
    while i < len(lines):
        head, key = _SECTION_RE.match(lines[i]), _KEY_RE.match(lines[i])
        end = i + 1
        if head:
            section = head[1].strip() + ("[]" if lines[i].lstrip().startswith("[[") else "")
        elif key and not lines[i].lstrip().startswith("#"):
            end = _end_of_value(lines, i)
            name = f"{section}.{key[2]}" if section else key[2]
            if name not in known:
                gone.append(name)
                out += [GONE, *("# " + x for x in lines[i:end])]
                i = end
                continue
        out += lines[i:end]
        i = end
    return "\n".join(out) + "\n", gone


def _add_what_is_new(text: str, example: str) -> tuple[str, list[str]]:
    have_tables = tomllib.loads(text)
    have = _flat(have_tables)
    lines, added, new_blocks = text.splitlines(), [], []

    def table(name: str):
        node = have_tables
        for part in name.split("."):
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node

    for block in _blocks(example):
        if block.is_list:
            if table(block.name) is None:                       # a list is one choice: all of it, or his own
                new_blocks.append(block.header + [x for _k, s in block.settings for x in s])
                if block.name not in added:
                    added.append(block.name)
            continue
        missing = [(k, s) for k, s in block.settings if f"{block.name}.{k}" not in have]
        if not missing:
            continue
        added += [f"{block.name}.{k}" for k, _s in missing]
        body = [x for _k, s in missing for x in s]
        at = next((n for n, x in enumerate(lines) if (m := _SECTION_RE.match(x)) and m[1].strip() == block.name
                   and not x.lstrip().startswith("[[")), None)
        if at is None:
            new_blocks.append(block.header + body)
            continue
        end = next((n for n in range(at + 1, len(lines)) if _SECTION_RE.match(lines[n])), len(lines))
        while end > at + 1 and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")):
            end -= 1                                            # the comment of the next section stays with it
        lines[end:end] = body
    out = "\n".join(lines).rstrip("\n") + "\n"
    for b in new_blocks:
        out += "\n" + "\n".join(b) + "\n"
    return out, added


def bring_up_to_date(install_root: Path) -> Result:
    folder = install_root / "titan_hcl"
    cfg = folder / "config.toml"
    try:
        before = cfg.read_text(encoding="utf-8")
        old = _flat(tomllib.loads(before))
        known = set(tomllib.loads((folder / "config_schema.toml").read_text(encoding="utf-8"))["config"])
        example = (folder / "config.toml.example").read_text(encoding="utf-8")
        text, gone = _comment_out_what_is_gone(before, known)
        text, added = _add_what_is_new(text, example)
        now = _flat(tomllib.loads(text))
    except (OSError, KeyError, tomllib.TOMLDecodeError) as e:
        return Result("settings", "fail", f"{cfg} could not be brought up to date: {e}",
                      "Correct the line named above; your file was not changed.")
    changed = [k for k, v in old.items() if k not in gone and now.get(k) != v]
    if changed:
        return Result("settings", "fail", f"bringing {cfg} up to date would have changed {', '.join(changed[:5])}",
                      "Your file was not changed. Please report this.")
    turn_on = now.get("microkernel.l0_rust_enabled") is not True
    if text == before and not turn_on:
        return Result("settings", "ok", f"{cfg} is up to date")
    kept = cfg.with_name(f"config.toml.before-{time.strftime('%Y%m%d-%H%M%S')}")
    kept.write_text(before, encoding="utf-8")
    kept.chmod(0o600)
    cfg.write_text(text, encoding="utf-8")
    if turn_on:
        set_by_dotted(cfg, "microkernel.l0_rust_enabled", "true")
    return Result("settings", "ok", f"{cfg}: {len(added)} new, {len(gone)} no longer used"
                                    f"{' (' + ', '.join(gone[:4]) + ' …)' if gone else ''}; before: {kept.name}")
