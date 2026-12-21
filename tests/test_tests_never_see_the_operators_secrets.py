"""A test process never reads or writes the operator's `~/.titan/secrets.toml`."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROBE = '''
from titan_hcl import params


def test_the_bootstrap_config_carries_nothing_from_the_operators_secrets():
    assert params.get_params("stealth_sage").get("twitterapi_io_key") != "OPERATOR-KEY"
    assert "OPERATOR-KEY" not in repr(params.load_titan_params())


def test_a_secret_a_test_writes_does_not_land_in_the_operators_file():
    assert params.update_secret("twitter_social", "auth_session", "WRITTEN-BY-A-TEST") is True
    assert params.get_params("twitter_social").get("auth_session") == "WRITTEN-BY-A-TEST"     # its own file, round trip


def test_the_next_test_does_not_inherit_that_secret():
    assert params.get_params("twitter_social").get("auth_session") != "WRITTEN-BY-A-TEST"
'''
OPERATOR = '[stealth_sage]\ntwitterapi_io_key = "OPERATOR-KEY"\n\n[twitter_social]\nauth_session = "OPERATOR-SESSION"\n'


def test_a_test_run_neither_reads_nor_writes_the_operators_secrets_file(tmp_path):
    """Driven for real: a checkout-shaped directory with OUR conftest, and a HOME whose `.titan/secrets.toml` plays
    the operator's. The probes must see none of it, and the file must be byte-identical afterwards.
    """
    home = tmp_path / "home"
    (home / ".titan").mkdir(parents=True)
    operators = home / ".titan" / "secrets.toml"
    operators.write_text(OPERATOR)
    proj = tmp_path / "proj"
    (proj / "tests").mkdir(parents=True)
    (proj / "data").mkdir()
    shutil.copy(ROOT / "tests" / "conftest.py", proj / "tests" / "conftest.py")
    shutil.copy(ROOT / "pyproject.toml", proj / "pyproject.toml")
    (proj / "tests" / "test_probe.py").write_text(PROBE)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "HOME": str(home)}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly", "tests/test_probe.py"],
                       cwd=proj, capture_output=True, text=True, timeout=300, env=env)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "3 passed" in out, f"a test saw or kept the operator's secrets:\n{out[-2500:]}"
    assert operators.read_text() == OPERATOR, "a test WROTE into the operator's secrets file"


def test_in_this_very_run_the_secrets_path_is_not_the_operators():
    from titan_hcl import params
    real = os.path.realpath(os.path.join(os.path.expanduser("~/.titan"), "secrets.toml"))
    assert os.path.realpath(params._SECRETS_PATH) != real
    assert not os.path.exists(params._SECRETS_PATH), "the run's own secrets file exists before any test wrote one"
