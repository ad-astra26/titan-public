"""No test may publish into the LIVE Titan's shared memory."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OPTS_OUT = ("from titan_hcl.core import state_registry as sr\n\n"
            "def test_points_itself_back_at_the_live_root(monkeypatch):\n"
            "    monkeypatch.delenv('TITAN_SHM_ROOT')\n"
            "    monkeypatch.delenv('TITAN_ID', raising=False)\n"
            "    spec = sr.RegistrySpec(name='probe_never_written', dtype='uint8', shape=(8,))\n"
            "    try:\n"
            "        sr.StateRegistryWriter(spec, sr.resolve_shm_root())   # product code swallows this refusal too\n"
            "    except Exception:\n"
            "        pass\n\n"
            "def test_an_innocent_test_after_it():\n    assert True\n")


def test_a_test_with_no_setup_of_its_own_publishes_into_a_root_of_its_own():
    from titan_hcl.core import state_registry as sr
    from titan_hcl.core.module_state import ModuleStateReader, ModuleStateWriter, make_module_state_registry_spec

    name = "probe_own_root"
    slot = f"{make_module_state_registry_spec(name).name}.bin"
    live = Path("/dev/shm") / f"titan_{sr.resolve_titan_id(None)}" / slot
    assert not live.exists(), f"{live} is a leftover of an earlier run of this very test — remove it and run again"
    writer = ModuleStateWriter(module_name=name)
    try:
        writer.write_state("starting")
        mine = sr.resolve_shm_root() / slot
        wrote_live = live.exists()
        if wrote_live:
            live.unlink()                                  # a file THIS test just created, by its own unique name
        assert not wrote_live, f"the test published {slot} into the live root {live.parent}"
        assert mine.is_file() and Path("/dev/shm") not in mine.parents, mine
        assert ModuleStateReader(module_name=name).read().state == "starting"
    finally:
        writer.close()


def test_a_test_that_opens_a_writer_on_the_live_root_FAILS_and_is_named(tmp_path):
    proj = tmp_path / "proj"
    (proj / "tests").mkdir(parents=True)
    (proj / "titan_hcl").mkdir()
    (proj / "data").mkdir()
    (proj / "titan_hcl" / "config.toml").write_text("")
    shutil.copy(ROOT / "tests" / "conftest.py", proj / "tests" / "conftest.py")
    shutil.copy(ROOT / "pyproject.toml", proj / "pyproject.toml")
    (proj / "tests" / "test_probe.py").write_text(OPTS_OUT)
    env = {k: v for k, v in os.environ.items() if k not in ("TITAN_SHM_ROOT", "TITAN_ID")}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly", "tests/test_probe.py"],
                       cwd=proj, capture_output=True, text=True, timeout=300, env={**env, "PYTHONPATH": str(ROOT)})
    out = r.stdout + r.stderr
    blamed = [ln for ln in out.splitlines() if ln.startswith(("ERROR ", "FAILED "))]
    assert len(blamed) == 1 and "::test_points_itself_back_at_the_live_root" in blamed[0], out[-2500:]
    assert "the LIVE Titan's shared memory" in out and "probe_never_written" in out, out[-2500:]
    assert "1 passed" in out or "2 passed" in out, out[-1500:]          # the innocent test after it is not blamed
    assert not (Path("/dev/shm") / "titan_T1" / "probe_never_written.bin").exists()
