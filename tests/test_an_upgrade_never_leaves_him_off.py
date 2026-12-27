"""An upgrade stopped him first and looked afterwards whether it could go on: without `--tag` it always failed
there, and a download that broke left him switched off. Now everything that can fail happens while he lives.
Real git, a real folder, a `pip` and a `systemctl` that write down what they are asked.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan import manage  # noqa: E402
from setup_titan.preflight import PYTHON, Result  # noqa: E402


def git(where: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def titan(tmp_path, monkeypatch):
    """He lives at v1; v2 is published. `did` is what happened, in order."""
    origin, root, did = tmp_path / "origin", tmp_path / "titan", tmp_path / "did"
    did.write_text("")
    (origin / "scripts" / "setup_titan").mkdir(parents=True)
    for package in ("scripts", "scripts/setup_titan"):           # as his are: without it Python looks on, and finds the real installer
        (origin / package / "__init__.py").write_text("")
    (origin / "requirements").mkdir()
    (origin / ".gitignore").write_text("test_env/\nbin/\n__pycache__/\n")
    git(tmp_path, "init", "-q", str(origin))
    for v in ("v1", "v2"):
        (origin / "version").write_text(v)
        (origin / "requirements" / "base.lock").write_text(f"# packages of {v}\n")
        (origin / "scripts" / "setup_titan" / "__main__.py").write_text(
            f"import sys\nopen({str(did)!r}, 'a').write('{v} runs ' + ' '.join(sys.argv[1:]) + '\\n')\n")
        git(origin, "add", "-A")
        git(origin, "commit", "-qm", v)
        git(origin, "tag", v)
    git(tmp_path, "clone", "-q", "--branch", "v1", str(origin), str(root))
    (root / "bin").mkdir()
    (root / "bin" / "titan-kernel-rs").write_text("program of v1")
    pip = root / "test_env" / "bin" / "pip"
    pip.parent.mkdir(parents=True)
    (root / "test_env" / "lib" / "python{}.{}".format(*PYTHON)).mkdir(parents=True)
    pip.write_text(f"""#!/bin/bash
case "$*" in *--dry-run*) w=looks ;; *) w=installs ;; esac
for a in "$@"; do case "$a" in *.lock) echo "pip $w: $(cat "$a")" >> {did} ;; esac; done
[ ! -e {tmp_path}/pip-$w-fails ]
""")
    pip.chmod(0o755)

    def sudo(cmd, *, explain):
        with did.open("a") as f:
            f.write(" ".join(cmd) + "\n")
        return subprocess.CompletedProcess(cmd, 0)

    def fetch(where, tag):
        if (tmp_path / "download-fails").exists():
            return [Result("binaries", "fail", "download failed")]
        (where / "bin").mkdir(parents=True, exist_ok=True)
        (where / "bin" / "titan-kernel-rs").write_text(f"program of {tag}")
        return [Result("binaries", "ok", "")]

    monkeypatch.setattr(manage, "_sudo", sudo)
    monkeypatch.setattr(manage, "fetch_release_binaries", fetch)
    monkeypatch.setattr(manage, "resolve_install_root", lambda: root)
    monkeypatch.setattr(manage.install_state, "load", lambda: {"mode": "local", "tag": "v1"})
    monkeypatch.setattr(manage.install_state, "save", lambda st: did.open("a").write(f"remembers {st['tag']}\n"))
    monkeypatch.setattr(manage, "newest_release", lambda: "v2", raising=False)
    return tmp_path, root, lambda: did.read_text().splitlines()


def lives_in(root: Path) -> tuple[str, str]:
    return (root / "version").read_text(), (root / "bin" / "titan-kernel-rs").read_text()


@pytest.mark.parametrize("tag", ["v2", None], ids=["named", "the newest by itself"])
def test_all_is_fetched_before_he_is_stopped_and_the_new_version_starts_him(titan, tag):
    _tmp, root, did = titan
    assert manage.run_upgrade(tag=tag, build_rust=False) == 0
    assert lives_in(root) == ("v2", "program of v2")
    assert did() == ["pip looks: # packages of v2", "systemctl stop titan.service", "pip installs: # packages of v2", "remembers v2", "v2 runs repair"]
    assert git(root, "status", "--porcelain") == ""


def spoil(what: str, tmp: Path, root: Path, monkeypatch) -> str | None:
    if what == "no such version":
        return "v3"
    if what == "nobody knows the newest":
        monkeypatch.setattr(manage, "newest_release", lambda: None)
        return None
    if what == "own changes in the code":
        (root / "version").write_text("mine")
    elif what == "not made by git":
        (root / ".git").rename(tmp / "git-away")
    else:
        (tmp / what).write_text("")
    return "v2"


@pytest.mark.parametrize("what", ["no such version", "nobody knows the newest", "own changes in the code", "not made by git", "download-fails", "pip-looks-fails"])
def test_what_cannot_work_leaves_him_running(titan, monkeypatch, capsys, what):
    tmp, root, did = titan
    tag = spoil(what, tmp, root, monkeypatch)
    before = lives_in(root)
    assert manage.run_upgrade(tag=tag, build_rust=False) == 1
    assert lives_in(root) == before
    assert not [d for d in did() if "systemctl" in d or "installs" in d]
    assert "he runs on" in capsys.readouterr().out


def test_packages_that_break_bring_the_old_version_back(titan):
    tmp, root, did = titan
    (tmp / "pip-installs-fails").write_text("")
    assert manage.run_upgrade(tag="v2", build_rust=False) == 1
    assert lives_in(root) == ("v1", "program of v1")
    assert did()[-1] == "systemctl start titan.service" and "remembers v2" not in did()


def test_a_new_version_that_does_not_start_is_said(titan):
    _tmp, root, did = titan
    main = root.parent / "origin" / "scripts" / "setup_titan" / "__main__.py"
    main.write_text("raise SystemExit(1)\n")
    git(root.parent / "origin", "commit", "-qam", "v4")
    git(root.parent / "origin", "tag", "v4")
    assert manage.run_upgrade(tag="v4", build_rust=False) == 1
