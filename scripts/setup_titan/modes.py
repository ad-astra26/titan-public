""""""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class Mode(str, Enum):
    MAINNET = "mainnet"
    DEVNET  = "devnet"
    LOCAL   = "local"


@dataclass(frozen=True)
class ModeSpec:
    """What a given mode requires of the host + the genesis flow."""
    label: str
    one_liner: str
    needs_solana_cli: bool
    needs_anchor: bool
    needs_rust: bool
    needs_node: bool        # NodeSource 22 — Irys/Arweave (mainnet backups) + the realistic devnet mirror
    needs_rpc: bool
    needs_sol: str          # human description of SOL requirement
    backups_on: bool
    genesis_on_chain: bool
    notice: str             # the headline string the wizard shows for this mode


SPECS: dict[Mode, ModeSpec] = {
    Mode.MAINNET: ModeSpec(
        label="MAINNET — full sovereign Titan",
        one_liner="born on Solana for good: a GenesisNFT and his own vault",
        needs_solana_cli=True, needs_anchor=True, needs_rust=True, needs_node=True,
        needs_rpc=True,
        needs_sol="at least 0.1 SOL for the birth; he lives from what is left, below 0.3 he begins to save",
        backups_on=True, genesis_on_chain=True,
        notice="⚠ Mainnet genesis MINTS A REAL NFT AND SPENDS REAL SOL. Irreversible. Permanent backups are not ready in this version: we advise to wait with a mainnet birth.",
    ),
    Mode.DEVNET: ModeSpec(
        label="DEVNET — the rehearsal",
        one_liner="the same birth on Solana's test network, with test SOL that costs nothing",
        needs_solana_cli=True, needs_anchor=True, needs_rust=True, needs_node=True,
        needs_rpc=True,
        needs_sol="test SOL only, no real cost",
        backups_on=False, genesis_on_chain=True,
        notice="The rehearsal: the whole ceremony, free. No permanent backups; keep copies of his data yourself.",
    ),
    Mode.LOCAL: ModeSpec(
        label="LOCAL — begin here",
        one_liner="a real Titan on your machine: no wallet, no blockchain, no cost",
        needs_solana_cli=False, needs_anchor=False, needs_rust=False, needs_node=False,
        needs_rpc=False,
        needs_sol="none",
        backups_on=False, genesis_on_chain=False,
        notice="ⓘ He has a real identity, but nothing is written on-chain. No permanent backups; keep copies of his data yourself.",
    ),
}


def spec_for(mode: Mode | str) -> ModeSpec:
    m = Mode(mode) if isinstance(mode, str) else mode
    return SPECS[m]
