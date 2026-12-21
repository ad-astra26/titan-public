"""No test may change the checkout's `titan_hcl/config.toml` — the test that does fails, by name."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

WRITES = ("from pathlib import Path\n\ndef test_rewrites_the_operators_config():\n"
          "    cfg = Path(__file__).resolve().parents[1] / 'titan_hcl' / 'config.toml'\n"
          "    cfg.write_text(cfg.read_text().replace('OPERATOR', 'A_TEST'))\n\n"
          "def test_an_innocent_test_after_it():\n    assert True\n")
READS = ("from pathlib import Path\n\ndef test_only_reads_the_operators_config():\n"
         "    assert 'OPERATOR' in (Path(__file__).resolve().parents[1] / 'titan_hcl' / 'config.toml').read_text()\n")


def _run(tmp: Path, probe: str) -> subprocess.CompletedProcess:
    """A checkout-shaped directory using OUR conftest, with a config file of its own and one probe test file."""
    proj = tmp / "proj"
    (proj / "tests").mkdir(parents=True)
    (proj / "titan_hcl").mkdir()
    (proj / "data").mkdir()
    (proj / "titan_hcl" / "config.toml").write_text('[twitter_social]\nauth_session = "OPERATOR"\n')
    shutil.copy(ROOT / "tests" / "conftest.py", proj / "tests" / "conftest.py")
    shutil.copy(ROOT / "pyproject.toml", proj / "pyproject.toml")
    (proj / "tests" / "test_probe.py").write_text(probe)
    env = {**os.environ, "PYTHONPATH": str(ROOT)}          # the conftest imports the titan_hcl package
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly", "tests/test_probe.py"],
                          cwd=proj, capture_output=True, text=True, timeout=300, env=env)


def test_a_test_that_rewrites_the_checkouts_config_FAILS_and_is_named(tmp_path):
    r = _run(tmp_path, WRITES)
    out = r.stdout + r.stderr
    assert r.returncode == 1, f"a test rewrote titan_hcl/config.toml and the run passed:\n{out[-1500:]}"
    blamed = [ln for ln in out.splitlines() if ln.startswith("ERROR ")]          # the detector fails the writer at its teardown
    assert len(blamed) == 1 and "::test_rewrites_the_operators_config" in blamed[0], \
        f"the blame must land on the writer, by name, and on nothing else:\n{out[-1500:]}"
    assert "this test changed titan_hcl/config.toml" in out, out[-1500:]


def test_a_test_that_only_reads_the_config_passes(tmp_path):
    r = _run(tmp_path, READS)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]


def test_social_manager_persists_its_session_to_the_path_it_was_given(tmp_path, monkeypatch):
    """The product side of the same fact: the file `SocialManager` rewrites is an ATTRIBUTE, so nothing has to patch
    `open` to keep a test out of the operator's config — and by default it is still the package's own config.toml.
    The class default is swapped for a DECOY first, so a product that ignores the instance's path writes the decoy
    and fails here — it never reaches the checkout's file, not even when this proof is being sabotaged.
    """
    from unittest.mock import AsyncMock

    from titan_hcl.expressive import social
    assert os.path.realpath(social.SocialManager._config_path) == os.path.realpath(ROOT / "titan_hcl" / "config.toml")
    decoy = tmp_path / "class_default.toml"
    decoy.write_text('auth_session = "DECOY"\n')
    monkeypatch.setattr(social.SocialManager, "_config_path", str(decoy))
    manager = social.SocialManager(AsyncMock(), memory=AsyncMock())
    mine = tmp_path / "config.toml"
    mine.write_text('[twitter_social]\nuser_name = "t"\nauth_session = "OLD"\n')
    manager._config_path = str(mine)
    manager._update_config_session("FRESH")
    assert decoy.read_text() == 'auth_session = "DECOY"\n', "the session went to the class default, not to the path this instance was given"
    assert mine.read_text() == '[twitter_social]\nuser_name = "t"\nauth_session = "FRESH"\n'
    assert manager.config["auth_session"] == "FRESH"
