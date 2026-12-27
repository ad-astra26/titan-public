"""The installer keeps a notebook of finished steps in `~/.titan` and believed it. In the trial, uninstall and
install again said "installed and running" after 6 seconds, and nothing ran. The same notebook misled whoever
deleted the folder to try again, whoever ran the script with a newer version (new code, old packages and
programs), and whoever rehearsed a birth and then wanted the real one. The real walk, with its steps written
down.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan import binaries, phases, state as notebook  # noqa: E402
from setup_titan.modes import Mode  # noqa: E402
from setup_titan.preflight import Result  # noqa: E402

LOOKS = ["provision", "venv", "services", "binaries", "systemd", "console", "channels"]
ASKS = ["mode", "config_seed", "backup_config", "inference", "comms", "genesis_inputs"]


@pytest.fixture
def install(tmp_path, monkeypatch):
    """install() → (exit code, the steps that were really done)"""
    monkeypatch.setattr(notebook, "STATE_DIR", tmp_path / ".titan")
    monkeypatch.setattr(notebook, "STATE_PATH", tmp_path / ".titan" / "install_state.json")
    root = tmp_path / "titan"
    root.mkdir()
    done: list[str] = []

    def step(name):
        def run(*_a, **k):
            done.append(name)
            if name == "config_seed":
                (root / "titan_hcl").mkdir(exist_ok=True)
                (root / "titan_hcl" / "config.toml").write_text("")
            if name == "genesis" and not k.get("simulate"):
                (root / "data").mkdir(exist_ok=True)
                (root / "data" / "titan_identity_keypair.json").write_text("[]")
            return [Result(name, "fail" if name == install.breaks_at else "ok", "")]
        return run
    for name in [*LOOKS, *ASKS, "genesis", "resurrect"]:
        monkeypatch.setattr(phases, f"run_{name}_phase", step(name))

    def install(mode=Mode.LOCAL, breaks_at=None, **how):
        done.clear()
        install.breaks_at = breaks_at
        return phases.run_phases(state=notebook.load(), mode=mode, install_root=root, default=True, minimal=False, skip_genesis=False, **how), list(done)
    install.breaks_at, install.root = None, root
    return install


def test_the_first_time_everything_is_done(install):
    code, done = install()
    assert code == 0 and sorted(done) == sorted([*LOOKS, *ASKS, "genesis"])


def test_the_second_time_nothing_is_asked_again_and_everything_is_looked_at(install):
    install()
    assert install() == (0, LOOKS)


def test_after_a_failure_it_goes_on_with_what_was_already_answered(install):
    assert install(breaks_at="genesis")[0] == 1
    code, done = install()
    assert code == 0 and not set(done) & set(ASKS) and "genesis" in done


def test_whoever_deletes_the_folder_before_a_birth_begins_anew(install):
    import shutil
    install(breaks_at="genesis")
    shutil.rmtree(install.root)
    install.root.mkdir()
    code, done = install()
    assert code == 0 and sorted(done) == sorted([*LOOKS, *ASKS, "genesis"])


def test_a_titan_whose_data_is_gone_is_not_replaced_by_another_one(install, capsys):
    """A birth can cost money, and his owner may have a copy: two ways are named, none is taken."""
    import shutil
    install()
    shutil.rmtree(install.root)
    install.root.mkdir()
    assert install() == (1, [])
    said = capsys.readouterr().out
    assert "restore" in said and "install_state.json" in said


def test_a_titan_whose_data_is_gone_can_be_brought_back(install):
    """The way the message above names must be open."""
    import shutil
    install()
    shutil.rmtree(install.root)
    install.root.mkdir()
    code, done = install(resurrect=True)
    assert code == 0 and "resurrect" in done


def test_a_rehearsal_is_not_the_real_thing(install):
    assert install(mode=Mode.MAINNET, simulate=True)[0] == 0
    code, done = install(mode=Mode.MAINNET)
    assert code == 0 and "genesis" in done and not set(done) & set(ASKS)


def test_a_rehearsed_return_is_not_a_return(install):
    assert install(resurrect=True, verify_only=True)[0] == 0
    code, done = install(resurrect=True)
    assert code == 0 and "resurrect" in done


# ── the programs of the version that is being installed ──

@pytest.fixture
def release(tmp_path, monkeypatch):
    """A release on disk; `fetched` = what was downloaded from it."""
    hub = tmp_path / "hub"
    fetched: list[str] = []
    for tag in ("v1", "v2"):
        (hub / tag).mkdir(parents=True)
        for d in binaries.DAEMONS:
            (hub / tag / d).write_text(f"{d} of {tag if d == binaries.DAEMONS[0] else 'both'}")
        (hub / tag / "SHA256SUMS").write_text("".join(f"{binaries._sha256(hub / tag / d)}  {d}\n" for d in binaries.DAEMONS))
    monkeypatch.setattr(binaries, "RELEASE_BASE", hub.as_uri())
    real = binaries._download
    monkeypatch.setattr(binaries, "_download", lambda url, dest, *a: fetched.append(url.rsplit("/", 1)[1]) or real(url, dest))
    return tmp_path / "titan", fetched


def test_a_newer_version_gets_its_own_programs_and_only_those_that_differ(release):
    root, fetched = release
    assert binaries.run_binaries_phase(root, tag="v1", build_rust=False, renew=True)[0].severity == "ok" and len(fetched) == 9
    fetched.clear()
    assert binaries.run_binaries_phase(root, tag="v2", build_rust=False, renew=True)[0].severity == "ok"
    assert fetched == [binaries.DAEMONS[0]] and (root / "bin" / binaries.DAEMONS[0]).read_text().endswith("v2")


def test_without_the_internet_the_programs_that_are_there_stay(release):
    root, _ = release
    binaries.run_binaries_phase(root, tag="v1", build_rust=False, renew=True)
    assert binaries.run_binaries_phase(root, tag="v3", build_rust=False, renew=True)[0].severity == "warn"
    assert (root / "bin" / binaries.DAEMONS[0]).read_text().endswith("v1")


def test_a_repair_does_not_replace_programs_somebody_built_himself(release):
    root, fetched = release
    binaries.run_binaries_phase(root, tag="v1", build_rust=False, renew=True)
    (root / "bin" / binaries.DAEMONS[1]).write_text("my own")
    fetched.clear()
    assert binaries.run_binaries_phase(root, tag="v1", build_rust=False)[0].severity == "ok" and fetched == []


# ── `install --resume`, the command the docs name after a failure ──

@pytest.fixture
def command(tmp_path, monkeypatch):
    """command(*words) → (exit code, what the walk was asked for)"""
    from setup_titan import __main__ as cli
    monkeypatch.setattr(notebook, "STATE_DIR", tmp_path / ".titan")
    monkeypatch.setattr(notebook, "STATE_PATH", tmp_path / ".titan" / "install_state.json")
    monkeypatch.setattr(cli, "run_preflight", lambda *_a, **_k: [])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    asked = {}
    monkeypatch.setattr(cli, "run_phases", lambda **how: asked.update(how) or 0)

    def command(*words):
        asked.clear()
        return cli.main(["install", *words]), dict(asked)
    return command


def test_resume_goes_on_the_way_it_began(command):
    command("--default", "--minimal", "--tag", "v0.1.0")
    code, how = command("--resume")
    assert code == 0
    assert (how["mode"], how["default"], how["minimal"], how["tag"]) == (Mode.LOCAL, True, True, "v0.1.0")


def test_resume_without_a_beginning_says_how_to_begin(command, capsys):
    assert command("--resume") == (2, {}) and "--mode" in capsys.readouterr().out


def test_whoever_begins_again_with_other_words_gets_those(command):
    command("--default", "--minimal")
    assert command("--mode", "devnet")[1]["minimal"] is False
