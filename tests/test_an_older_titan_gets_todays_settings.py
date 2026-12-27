"""`config.toml` is copied once, at the installation. Before every start by the installer it is brought up to
date.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from scripts.setup_titan import systemd_runner
from scripts.setup_titan.config_update import bring_up_to_date
from tests.settings_not_in_the_example import NOT_IN_THE_EXAMPLE
from tests.test_a_new_titan_starts_with_every_setting import _flatten

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "tests" / "fixtures" / "config_of_release_0_0_9.toml"


@pytest.fixture
def install(tmp_path) -> Path:
    """An installation upgraded in place: today's files, the settings of with two choices of its owner."""
    home = tmp_path / "titan"
    (home / "titan_hcl").mkdir(parents=True)
    for name in ("config.toml.example", "config_schema.toml", "titan_params.toml"):
        shutil.copyfile(ROOT / "titan_hcl" / name, home / "titan_hcl" / name)
    text = OLD.read_text(encoding="utf-8")
    text = text.replace('titan_name = "YOUR_TITAN_NAME"', 'titan_name = "Aurora"').replace(
        "llm_budget_per_hour = 20", "llm_budget_per_hour = 7   # my own choice")
    assert "Aurora" in text and "= 7 " in text
    (home / "titan_hcl" / "config.toml").write_text(text, encoding="utf-8")
    return home


def _config(home: Path) -> dict:
    return _flatten(tomllib.loads((home / "titan_hcl" / "config.toml").read_text(encoding="utf-8")))


def test_he_gets_what_is_new_and_loses_what_is_gone(install):
    declared = set(tomllib.loads((install / "titan_hcl" / "config_schema.toml").read_text(encoding="utf-8"))["config"])
    before = _config(install)
    assert set(before) - declared, "the old file holds nothing unknown — this test would prove nothing"
    result = bring_up_to_date(install)
    after = _config(install)
    assert result.severity == "ok", result
    assert not set(after) - declared
    assert not declared - set(after) - set(NOT_IN_THE_EXAMPLE)


def test_no_choice_of_his_owner_is_changed(install):
    before = _config(install)
    bring_up_to_date(install)
    after = _config(install)
    assert after["genesis.titan_name"] == "Aurora" and after["agency.llm_budget_per_hour"] == 7
    assert {k: v for k, v in before.items() if k in after} == {k: after[k] for k in before if k in after}
    text = (install / "titan_hcl" / "config.toml").read_text(encoding="utf-8")
    assert "# my own choice" in text
    assert "# tick_interval" in text, "a setting that is gone stays readable in the file"
    kept = list((install / "titan_hcl").glob("config.toml.before-*"))
    assert len(kept) == 1 and "Aurora" in kept[0].read_text(encoding="utf-8")


def test_a_second_time_changes_nothing(install):
    cfg = install / "titan_hcl" / "config.toml"
    bring_up_to_date(install)
    once = cfg.read_text(encoding="utf-8")
    bring_up_to_date(install)
    assert cfg.read_text(encoding="utf-8") == once
    assert len(list(cfg.parent.glob("config.toml.before-*"))) == 1


def test_a_file_that_cannot_be_read_is_left_alone_and_named(install):
    cfg = install / "titan_hcl" / "config.toml"
    cfg.write_text("[api\nport = 7777\n", encoding="utf-8")
    result = bring_up_to_date(install)
    assert result.severity == "fail" and cfg.read_text(encoding="utf-8") == "[api\nport = 7777\n"


def test_the_rust_core_is_on_in_his_settings_and_no_second_file_says_so(install, monkeypatch, tmp_path):
    cfg = install / "titan_hcl" / "config.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8") + "\n[microkernel]\nl0_rust_enabled = false\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    bring_up_to_date(install)
    assert _config(install)["microkernel.l0_rust_enabled"] is True
    assert not list((tmp_path / "home").rglob("microkernel_*"))


def test_install_upgrade_and_repair_do_it_before_the_start(install, monkeypatch):
    """All three start him through `run_systemd_phase`; the settings are ready before anything is installed there."""
    (install / "scripts").mkdir()
    (install / "scripts" / "titan_phase_c_cleanup.sh").write_text("#!/bin/bash\n")
    (install / "bin").mkdir()
    (install / "bin" / "titan-kernel-rs").write_text("")
    (install / "data").mkdir()
    (install / "data" / "titan_identity_keypair.json").write_text("[]")

    class Reached(Exception):
        pass

    def stop_here(**_kw):
        raise Reached

    monkeypatch.setattr(systemd_runner, "render_unit", stop_here)
    monkeypatch.setattr(systemd_runner, "resolve_install_titan_id", lambda *_a, **_k: "LAB", raising=False)
    from scripts.setup_titan.modes import Mode
    with pytest.raises(Reached):
        systemd_runner.run_systemd_phase({}, install, Mode.LOCAL, default=True)
    assert _config(install)["persistence.enabled"] is True


@pytest.mark.skipif(not (ROOT / "bin" / "titan-kernel-rs").exists(), reason="no kernel binary in this checkout")
def test_the_kernel_starts_on_it(install, tmp_path):
    def check() -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(ROOT / "bin" / "titan-kernel-rs"), "--titan-id", "LAB", "--config",
             str(install / "titan_hcl" / "config.toml"), "--check-config"],
            capture_output=True, text=True, timeout=30, env={**os.environ, "HOME": str(tmp_path / "nobody")})
    assert "CONFIG_CHECK_OK" not in check().stdout, "the kernel accepts the old file — this test would prove nothing"
    bring_up_to_date(install)
    done = check()
    assert "CONFIG_CHECK_OK" in done.stdout + done.stderr, done.stderr[-600:]
