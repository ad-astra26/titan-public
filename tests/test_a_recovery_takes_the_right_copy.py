"""A difference belongs to one copy of a file, and it names that copy by its fingerprint. Until June 2026 every
backup held the differences to the first full one, since then to the previous one. A recovery must bring both
kinds back, exactly.
"""
import shutil

import pytest

import scripts.backup_restore_sovereign as sov
from test_backup_restore_sovereign import SEED, ModeAArweave, ModeASolana, _ship, _write
from titan_hcl.logic.backup_memo_v3 import derive_backup_url_key
from titan_hcl.logic.backup_restore import restore_full, restore_single_file
from titan_hcl.logic.backup_unified_manifest import UnifiedManifest


def words(day: int) -> bytes:
    return b"".join(b"word %d of day %d\n" % (n, day if n % 50 == 0 else 0) for n in range(1500))      # large enough to be saved as a difference


async def three_days(tmp_path, to_the_first: bool):
    """(chain, arweave, manifest, the last day). `back.json` changes on day 2 and is on day 3 again what it was on
    day 1.
    """
    arweave, solana, manifest = ModeAArweave(), ModeASolana(derive_backup_url_key(SEED)), UnifiedManifest("T1", base_dir=str(tmp_path))
    days = [{"words.json": words(1), "back.json": b"A" * 12000, "timechain/chain.bin": b"BLOCK0" * 16},
            {"words.json": words(2), "back.json": b"B" * 12000, "timechain/chain.bin": b"BLOCK0" * 16 + b"BLOCK1" * 16},
            {"words.json": words(3), "back.json": b"A" * 12000, "timechain/chain.bin": b"BLOCK0" * 16 + b"BLOCK1" * 16 + b"BLOCK2" * 16}]
    for n, day in enumerate(days):
        src, base = tmp_path / f"day{n}", tmp_path / f"day{0 if to_the_first else n - 1}"
        _write(src, day)
        await _ship(solana, arweave, manifest, src=src, p_files={k: v for k, v in day.items() if "/" not in k}, t_files={"timechain/chain.bin": b""},
                    event_type="incremental" if n else "baseline", baseline_resolver=(lambda c, a, base=base: str(base / a)) if n else None, scratch=tmp_path / f"s{n}")
    return solana, arweave, manifest, days[-1]


def is_day_three(root, last):
    assert {a: (root / ("timechain" if "/" in a else "personality") / a).read_bytes() == b for a, b in last.items()} == dict.fromkeys(last, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("to_the_first", [True, False])
async def test_a_recovery_from_the_chain_takes_the_copy_a_difference_was_made_to(tmp_path, to_the_first):
    solana, arweave, _, last = await three_days(tmp_path, to_the_first)
    back = tmp_path / "back" / "data"

    async def newest_first():
        return list(reversed(solana.sigs))
    got = await sov.resurrect_from_chain(titan_id="T1", keypair_bytes=SEED, titan_pubkey="TestPubkey1111", sig_lister=newest_first, memo_fetcher=solana.fetch,
                                         arweave_fetch=arweave.download, arc_to_target=lambda c, a: str(back / c / a), scratch_dir=str(back), verbose=False)
    assert (got.status, got.events_applied, got.errors) == ("resurrected", 3, [])
    is_day_three(back, last)
    assert [p.name for p in (tmp_path / "back").iterdir()] == ["data"], "the copies it kept meanwhile are gone"


@pytest.mark.asyncio
@pytest.mark.parametrize("to_the_first", [True, False])
async def test_the_weekly_test_and_a_single_file_take_it_too(tmp_path, to_the_first):
    _, arweave, manifest, last = await three_days(tmp_path, to_the_first)
    back = tmp_path / "back" / "data"
    got = await restore_full(manifest, str(back), arweave.download, None, lambda c, a: str(back / c / a), verify_zk_chain=False)
    assert (got.status, got.errors) == ("success", [])
    is_day_three(back, last)
    for name in ("words.json", "back.json"):
        one = await restore_single_file(manifest, "personality", name, str(back / "one"), arweave.download, verify_zk_chain=False)
        assert (one.status, (back / "one").read_bytes() == last[name]) == ("success", True), one.errors
    shutil.rmtree(back)
    assert not list((tmp_path / "back").iterdir()), "the copies it kept meanwhile are gone"
