"""Permanent backups of a mainnet Titan: off, and he is told so."""
from __future__ import annotations

from pathlib import Path

from .config_model import set_by_dotted
from .config_seed import config_path
from .modes import Mode
from .preflight import Result
from .prompts import Prompter
from .ui import section

SAFE = {"mainnet_budget.backup_arweave_enabled": "false", "backup.fund.enabled": "false", "backup.encryption_enabled": "true"}


def run_backup_config_phase(install_root: Path, mode: Mode, *, prompter: Prompter, default: bool = False) -> list[Result]:
    if mode != Mode.MAINNET:
        return [Result("backup_config", "ok", f"{mode.value}: permanent backups are mainnet-only, nothing to set")]
    cfg = config_path(install_root)
    if not cfg.exists():
        return [Result("backup_config", "fail", f"config.toml missing at {cfg}", "The config-seed phase must run before this one.")]
    section("Permanent backups")
    for setting, value in SAFE.items():
        if not set_by_dotted(cfg, setting, value):
            return [Result("backup_config", "fail", f"could not set {setting} in config.toml",
                           "config.toml may predate this setting: python3 -m scripts.setup_titan repair")]
    return [Result("permanent_backups", "warn", "not ready for a new Titan in this version, so they are off and cost nothing",
                   "If this machine is lost, his memory is lost too. Make copies: docs/operating/backup-recovery.md")]
