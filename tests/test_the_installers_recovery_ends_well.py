"""The recovery the installer runs, from its command line to the last line: he is back, he has his key, and his
settings are where he reads them.
"""
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import scripts.backup_restore_sovereign as installers
from tests.test_a_recovery_follows_the_certificates import World
from titan_hcl.logic import backup_upload_pipeline as pipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def world(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    os.makedirs("titan_hcl")
    (tmp_path / "titan_hcl/config.toml").write_text("his = 'settings'\n")
    (tmp_path / "titan_chronicles.md").write_text("what he wrote\n")
    ship = pipeline.run_unified_event

    async def with_his_settings(**k):
        k["personality_specs"] = k["personality_specs"] + [pipeline.TierFileSpec("titan_hcl/config.toml", "config.toml"), pipeline.TierFileSpec("titan_chronicles.md", "titan_chronicles.md")]
        return await ship(**k)
    monkeypatch.setattr(pipeline, "run_unified_event", with_his_settings)
    world.backup(b"what he lived through " * 50)
    return world


def recovery(world, monkeypatch, root, *more):
    monkeypatch.setattr("sys.stdin", io.StringIO(world.part + "\n"))
    return installers.main(["--titan", "luna", "--titan-pubkey", str(world.key.pubkey()), "--shard1-stdin", "--install-root", str(root), *more])


def test_he_is_back_with_his_key(world, monkeypatch, tmp_path, capsys):
    root = tmp_path / "new machine"
    root.mkdir()
    assert recovery(world, monkeypatch, root, "--commit") == 0, capsys.readouterr().out
    assert json.loads((root / "data/titan_identity_keypair.json").read_text()) == list(bytes(world.key))
    assert (root / "data/soul_keypair.enc").exists() and (root / "data/timechain/chain_main.bin").read_bytes() == b"what he lived through " * 50
    assert "Resurrected 1 events" in capsys.readouterr().out


def test_when_it_cannot_go_on_it_says_why(world, monkeypatch, tmp_path, capsys):
    root = tmp_path / "new machine"
    root.mkdir()
    world.store._store.clear()
    assert recovery(world, monkeypatch, root, "--commit") == 1
    said = capsys.readouterr().out
    assert "arweave_fetch_failed" in said and "try again" in said and not (root / "data").exists()


def test_what_was_outside_data_goes_to_its_place(world, monkeypatch, tmp_path, capsys):
    root = tmp_path / "new machine"
    (root / "titan_hcl").mkdir(parents=True)
    (root / "titan_hcl/config.toml").write_text("the installer's = 'example'\n")
    (root / "titan_hcl/brain.py").write_text("code\n")
    assert recovery(world, monkeypatch, root, "--commit") == 0
    assert (root / "titan_hcl/config.toml").read_text() == "his = 'settings'\n" and (root / "titan_chronicles.md").read_text() == "what he wrote\n"
    kept = list((root / "titan_hcl").glob("config.toml.before_recovery.*"))
    assert len(kept) == 1 and "example" in kept[0].read_text(), "what was there is kept beside it"
    assert (root / "titan_hcl/brain.py").read_text() == "code\n" and not (root / "data.resurrect").exists()
    assert "titan_hcl/config.toml" in capsys.readouterr().out


def test_a_folder_of_the_owner_keeps_what_is_in_it(world, monkeypatch, tmp_path):
    root, mine = tmp_path / "new machine", tmp_path / "my folder"
    root.mkdir()
    (mine / "letters").mkdir(parents=True)
    (mine / "letters/one.txt").write_text("dear")
    assert recovery(world, monkeypatch, root, "--commit", "--scratch-dir", str(mine)) == 0
    assert (mine / "letters/one.txt").read_text() == "dear" and sorted(os.listdir(mine)) == ["letters"] and not (root / "letters").exists()
    assert (root / "titan_hcl/config.toml").read_text() == "his = 'settings'\n"


@pytest.mark.parametrize("already_there", [True, False])
@pytest.mark.parametrize("command", ["scripts/backup_restore_sovereign.py", "scripts/resurrection.py"])
def test_both_commands_start_as_programs(command, already_there, tmp_path):
    """Started as a program, scripts/ comes first in the search path, and scripts/titan_hcl.py hides the package. An
    installed Titan has his folder in the path already (`pip install -e`), but behind it.
    """
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    if already_there:
        env["PYTHONPATH"] = str(ROOT)
    given = ["--titan", "luna", "--shard1-stdin"] if "sovereign" in command else ["--titan-id", "luna"]
    r = subprocess.run([sys.executable, str(ROOT / command), *given, "--install-root", str(tmp_path)], input="\n", text=True, capture_output=True, env=env, cwd=tmp_path, timeout=120)
    assert "Traceback" not in r.stderr, r.stderr[-600:]
    assert "No Shard-1 provided" in r.stdout or "Provide --shard1" in r.stdout
