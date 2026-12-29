"""Something in his backups is damaged for ever. He comes back with everything that is proven whole, nothing
unproven is used, and the owner reads what is missing. What cannot be reached is another matter: it is there,
so the recovery waits instead of bringing back an older day.
"""
import asyncio

import scripts.backup_restore_sovereign as sov
from test_a_recovery_takes_the_right_copy import words
from test_backup_restore_sovereign import SEED, ModeAArweave, ModeASolana, _ship, _write
from tests.test_a_recovery_follows_the_certificates import World
from titan_hcl.logic.backup_memo_v3 import derive_backup_url_key
from titan_hcl.logic.backup_unified_manifest import UnifiedManifest

BLOCK = [b"BLOCK%d" % n * 16 for n in range(5)]


class Life:
    """Days of a Titan and their backups: B = everything, I = what changed since the day before."""

    def __init__(self, tmp_path, kinds):
        self.tmp, self.arweave, self.solana, self.tx, self.days = tmp_path, ModeAArweave(), ModeASolana(derive_backup_url_key(SEED)), [], []
        manifest = UnifiedManifest("T1", base_dir=str(tmp_path))
        for n, kind in enumerate(kinds):
            day = {"words.json": words(n), "quiet.json": b"Q" * 12000 + (b"2" if n else b"1"), "small.txt": b"day %d" % n, "timechain/chain.bin": b"".join(BLOCK[:n + 1])}
            _write(tmp_path / f"day{n}", day)
            if kind == "B":
                manifest.should_rebase = lambda n=n, **k: (True, "week_boundary" if n else "first_event")
            else:
                manifest.should_rebase = lambda **k: (False, None)
            asyncio.run(_ship(self.solana, self.arweave, manifest, src=tmp_path / f"day{n}", p_files={k: v for k, v in day.items() if "/" not in k}, t_files={"timechain/chain.bin": b""},
                              event_type="baseline" if kind == "B" else "incremental",
                              baseline_resolver=(lambda c, a, n=n: str(tmp_path / f"day{n - 1}" / a)) if kind == "I" else None, scratch=tmp_path / f"s{n}"))
            self.tx.append({c: manifest.events[-1][c]["tx_id"] for c in ("personality", "timechain")})
            self.days.append(day)

    def comes_back(self, **k):
        async def newest_first():
            return list(reversed(self.solana.sigs))
        back = self.tmp / "back" / "data"
        got = asyncio.run(sov.resurrect_from_chain(titan_id="T1", keypair_bytes=SEED, titan_pubkey="TestPubkey1111", sig_lister=newest_first, memo_fetcher=self.solana.fetch,
                                                   arweave_fetch=self.arweave.download, arc_to_target=lambda c, a: str(back / a), scratch_dir=str(back), verbose=False, **k))
        return got, {a: (back / a).read_bytes() for a in self.days[-1] if (back / a).exists()}

    def damage(self, day, component):
        self.arweave._store[self.tx[day][component]] += b"!"


def test_what_a_damaged_day_held_is_named_and_the_rest_is_of_today(tmp_path):
    life = Life(tmp_path, "BIII")
    life.damage(1, "personality")
    got, files = life.comes_back()
    assert got.status == "resurrected_partial" and got.events_applied == 4
    assert files["small.txt"] == b"day 3" and files["timechain/chain.bin"] == b"".join(BLOCK[:4])
    assert files["words.json"] == words(0) and files["quiet.json"].endswith(b"1"), "as they really were on the first day, never a mixture"
    said = "\n".join(got.missing)
    assert "his memories and settings: the backup of 20" in said and "personality/words.json: as it was on 20" in said and "personality/quiet.json" in said and "small.txt" not in said


def test_a_later_full_backup_makes_it_good(tmp_path):
    life = Life(tmp_path, "BIBI")
    life.damage(1, "personality")
    got, files = life.comes_back()
    assert (got.status, got.missing) == ("resurrected", []) and files == life.days[-1]


def test_a_damaged_full_backup_is_replaced_by_the_one_before(tmp_path):
    life = Life(tmp_path, "BIBI")
    life.damage(2, "personality")
    got, files = life.comes_back()
    assert got.status == "resurrected_partial"
    assert files["small.txt"] == b"day 3" and files["timechain/chain.bin"] == b"".join(BLOCK[:4]) and files["words.json"] == words(1) and files["quiet.json"].endswith(b"2")
    assert any("words.json: as it was on 20" in m for m in got.missing) and not any("quiet" in m for m in got.missing), got.missing


def test_the_end_of_his_chain_is_not_put_behind_a_gap(tmp_path):
    life = Life(tmp_path, "BIII")
    life.damage(2, "timechain")
    got, files = life.comes_back()
    assert files["timechain/chain.bin"] == b"".join(BLOCK[:2]) and files["words.json"] == words(3)
    assert any("chain.bin: as it was on 20" in m for m in got.missing), got.missing


def test_what_cannot_be_reached_stops_it_until_somebody_says_go_on(tmp_path):
    life = Life(tmp_path, "BII")
    del life.arweave._store[life.tx[2]["personality"]]
    got, _ = life.comes_back()
    assert (got.status, got.halt_reason) == ("halted", "arweave_fetch_failed") and "try again" in " ".join(got.errors)
    got, files = life.comes_back(best_effort=True)
    assert got.status == "resurrected_partial" and files["words.json"] == words(1) and got.missing


def test_wrong_bytes_are_asked_for_once_more(tmp_path):
    life = Life(tmp_path, "BI")
    right, asked = life.arweave.download, []

    async def once_wrong(tx):
        asked.append(tx)
        return await right(tx) + (b"!" if asked.count(tx) == 1 else b"")
    life.arweave.download = once_wrong
    got, files = life.comes_back()
    assert (got.status, got.missing) == ("resurrected", []) and files == life.days[-1]


def test_the_owner_reads_what_is_missing(tmp_path, monkeypatch, capsys):
    from scripts import resurrection
    world = World(tmp_path, monkeypatch)
    (tmp_path / "data/words.json").write_text('{"day": 1}')
    world.backup(b"what he lived through " * 50)
    (tmp_path / "data/words.json").write_text('{"day": 2}')
    world.backup(b"what he lived through " * 60, daily=True)
    last = list(world.store._store)[-1]
    world.store._store[last] = world.store._store[last][:-1] + b"!"
    root = tmp_path / "new machine"
    root.mkdir()
    resurrection.phase_2_3_restore(bytes(world.key), str(world.key.pubkey()), "luna", install_root=str(root), manifest_path=None, network="mainnet", verify_zk=False, force=False)
    said = capsys.readouterr().out
    report = (root / "data/recovery_report.txt").read_text()
    assert "Not everything could be brought back" in said and "could not be used" in said and "could not be used" in report and "Everything that is proven whole is back" in report
