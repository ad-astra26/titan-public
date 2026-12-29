"""README and docs/: every file, command, address, setting and link they name exists."""
from __future__ import annotations

import re
import shlex
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan.__main__ import build_parser  # noqa: E402

PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
MADE_AT_RUNTIME = ("data/", "titan_hcl/config.toml", "test_env/", "bin/", "titan_constitution.md", "titan.md")
OF_THE_REPOSITORY = re.compile(r"^(scripts|docs|titan_hcl|titan_console|titan-console|titan-rust|tests|brand|programs|sdk|\.github)/")


def _page(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _code(text: str) -> list[str]:
    """What stands in `code` in a sentence, and every line of a fenced block that is not TOML."""
    out = []
    for lang, block in re.findall(r"^```(\w*)\n(.*?)^```", text, re.S | re.M):
        if lang != "toml":
            out += block.replace("\\\n", " ").splitlines()
    return out + re.findall(r"`([^`\n]+)`", re.sub(r"^```.*?^```", "", text, flags=re.S | re.M))


def _published() -> set[str] | None:
    """The scripts that are published, where the list of them is here (it is not in the public copy: there a missing
    file is missing).
    """
    lib = ROOT / "scripts" / "public_sync" / "filter_lib.sh"
    if not lib.exists():
        return None
    block = re.search(r"^SCRIPTS_INCLUDE=\((.*?)^\)", lib.read_text(), re.S | re.M)[1]
    return set(re.findall(r'"([^"]+)"', re.sub(r"#.*", "", block)))


def _addresses() -> set[str]:
    from titan_hcl.api import chat, dashboard, v6
    from titan_hcl.channels.commands import CommandRegistry
    out = {r.path for m in (chat, dashboard, v6) for r in m.router.routes}
    out |= {f"/{name}" for name, _ in CommandRegistry().get_all_commands()}          # what one can write to him in a channel
    return out | set(re.findall(r"/console/[a-z/_-]+", (ROOT / "titan_console" / "agent.py").read_text()))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_file_it_names_exists(page):
    published, wrong = _published(), []
    for piece in _code(_page(page)):
        for word in re.findall(r"[\w.@/-]+", piece):
            if not OF_THE_REPOSITORY.match(word) or word.startswith(MADE_AT_RUNTIME):
                continue
            word = word.rstrip("./")
            if not (ROOT / word).exists():
                wrong.append(word)
            elif published is not None and word.startswith("scripts/") and (ROOT / word).is_file() \
                    and word.removeprefix("scripts/") not in published:
                wrong.append(f"{word} (not published)")
    assert not wrong, wrong


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_command_of_the_installer_is_understood(page, capsys):
    wrong = []
    for piece in _code(_page(page)):
        piece = re.sub(r"<[^>]*>", "x", piece)
        if re.search(r"(^|\s)setup_titan --", piece):
            wrong.append(piece)
        m = re.search(r"python3? -m scripts\.setup_titan ?([^#|>&;]*)", piece)
        args = m and m[1]
        if not m and (m := re.search(r"setup_titan\.sh(?: \| bash -s --| \| bash)? ?([^#|>&;]*)", piece)):
            args = "install " + re.sub(r"--(tag|dir) \S+", "", m[1])
        if m and "--help" not in args:
            try:
                build_parser().parse_args(shlex.split(args))
            except SystemExit:
                wrong.append(piece)
    assert not wrong, wrong


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_address_it_names_is_served(page):
    known, wrong = _addresses(), []
    for piece in _code(_page(page)):
        # After his address every path counts, whatever it begins with; standing alone, only what looks like a path of his or a command.
        urls = re.findall(r"(?:localhost|127\.0\.0\.1):\d+(/[\w/{}-]+)", piece)
        urls += re.findall(r"(?:^|(?<=\s))(/(?:v\d|chat|health|status|console|maker)[\w/{}-]*)", piece)
        wrong += [u for u in urls if u.rstrip("/") not in known]
    assert not wrong, wrong


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_setting_it_names_exists(page):
    schema = tomllib.loads((ROOT / "titan_hcl" / "config_schema.toml").read_text())
    known = set(schema["config"]) | set(schema["params"])
    sections = {k.rsplit(".", i)[0] for k in known for i in range(1, k.count(".") + 1)}
    text, wrong = _page(page), []

    def walk(table, path=""):
        for k, v in table.items():
            name = f"{path}{k}"
            if isinstance(v, dict) and name not in known:
                walk(v, name + ".")
            elif name not in known:
                wrong.append(name)
    for block in re.findall(r"^```toml\n(.*?)^```", text, re.S | re.M):
        walk(tomllib.loads(block))
    for section, key in re.findall(r"`\[([a-z_.]+)\](?: ([a-z_0-9]+))?", text):
        if section not in sections or (key and f"{section}.{key}" not in known):
            wrong.append(f"[{section}] {key}")
    for name in re.findall(r"--(?:set|get) ([a-z_.0-9]+)", text):
        if name not in known:
            wrong.append(name)
    assert not wrong, wrong


def _anchor(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", re.sub(r"[`*]", "", heading).strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_link_leads_somewhere(page):
    text = re.sub(r"^```.*?^```", "", _page(page), flags=re.S | re.M)
    wrong = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text):
        if target.startswith(("http", "mailto:")):
            continue
        file, _, anchor = target.partition("#")
        there = (page.parent / file).resolve() if file else page
        if not there.exists():
            wrong.append(target)
        elif anchor and anchor not in {_anchor(h) for h in re.findall(r"^#+ (.+)$", there.read_text(), re.M)}:
            wrong.append(target)
    assert not wrong, wrong


OURS = re.compile(r"\bT[123]\b|twitterapi|webshare|helius|deepseek|digitalocean|hetzner|titan-docs/|\bSPEC\b|\brFP\b|\bRFP\b|D-SPEC|the Observatory", re.I)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_it_tells_the_reader_about_his_titan_not_about_ours(page):
    assert not OURS.findall(_page(page))


def test_the_first_command_is_the_one_that_works():
    command = "curl -fsSL https://raw.githubusercontent.com/ad-astra26/titan-public/main/setup_titan.sh | bash"
    assert (ROOT / "setup_titan.sh").exists()
    for page in (ROOT / "README.md", ROOT / "docs" / "getting-started.md"):
        assert command in _page(page)
    for page in PAGES:
        assert "titan-public/main/scripts/setup_titan.sh" not in _page(page)


def test_the_menu_of_the_website_has_every_page_once():
    import yaml
    menu = [p["file"] + ".md" for part in yaml.safe_load((ROOT / "docs/_data/pages.yml").read_text()) for p in part["pages"]]
    assert sorted(menu) == sorted(str(p.relative_to(ROOT / "docs")) for p in (ROOT / "docs").rglob("*.md") if p.name != "index.md")


@pytest.mark.parametrize("page", [p for p in PAGES if p.name != "README.md"], ids=lambda p: str(p.relative_to(ROOT)))
def test_no_link_leaves_the_folder_that_is_the_website(page):
    """On GitHub `../../CHANGELOG.md` works, on the website it is a dead link: what stands outside docs/ is linked by
    its full address.
    """
    links = [m for m in re.findall(r"\]\(([^)\s#]+)", _page(page)) if "://" not in m]
    assert [m for m in links if not (page.parent / m).resolve().is_relative_to(ROOT / "docs")] == []
