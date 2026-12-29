"""RestoreWorker — the ONE cold+warm restore pipeline."""
from __future__ import annotations

import asyncio
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from titan_hcl.logic.backup_memo_v3 import (
    derive_backup_url_key,
    parse_v3_memo,
    read_url,
)
from titan_hcl.logic.backup_crypto import BackupLock
from titan_hcl.logic.backup_restore import FirstCopies, _sha256_file, apply_event_components
from titan_hcl.logic.backup_zk_commit import compute_event_merkle_root


PROTOCOL_BANNER = "🜂  SOVEREIGN TITAN RESURRECTION PROTOCOL v1"

# Injectable seams (production wires Solana RPC + ArweaveStore; tests stub).
SigLister = Callable[[], Awaitable[list]]            # () -> [solana_sig] newest→oldest
MemoFetcher = Callable[[str], Awaitable[Optional[str]]]   # sig -> memo text or None
ArweaveFetch = Callable[[str], Awaitable[bytes]]     # tx_id -> tarball bytes
ArcToTarget = Callable[[str, str], str]              # (component, arc_name) -> abs path

HALT_NOTES_UNREAD = "notes_unread"
HALT_NO_CHAIN = "no_v3_chain_on_wallet"
HALT_NO_BASELINE = "no_baseline_in_chain"
HALT_BROKEN_CHAIN = "broken_prev_chain"
HALT_ARC_MISMATCH = "component_sha256_mismatch"
HALT_EVENT_MERKLE_MISMATCH = "event_merkle_mismatch"
HALT_MODE_B_UNSUPPORTED = "mode_b_sovereign_decrypt_unsupported"
HALT_MODE_B_DECRYPT_FAILED = "mode_b_decrypt_failed"
HALT_APPLY_FAILED = "apply_failed"
HALT_UNREACHABLE = "arweave_fetch_failed"

_TIER_COMPONENT = {"PT": "personality", "TC": "timechain", "SL": "soul"}


WAIT_S = 1.0        # unit of the pauses between tries to read a note


@dataclass
class ResurrectionResult:
    status: str = "pending"          # "resurrected" | "resurrected_partial" | "halted"
    titan_id: str = ""
    events_total: int = 0
    events_applied: int = 0
    components_applied: int = 0
    halt_reason: Optional[str] = None
    errors: list = field(default_factory=list)
    skipped_files: list = field(default_factory=list)  # event:component/file, a change that does not fit; the file is as it was before
    missing: list = field(default_factory=list)        # in words, for the owner: what is missing or older, and since when
    chain_head_sig: Optional[str] = None
    genesis_event_id: Optional[str] = None
    target_dir: Optional[str] = None


_IN_WORDS = {"personality": "his memories and settings", "timechain": "his chain", "soul": "his diary and learned rules"}


class _Damaged(Exception):
    """Proven to be not what he saved."""

    def __init__(self, reason: str, text: str):
        super().__init__(text)
        self.reason = reason


class _Unreachable(Exception):
    """Nobody could look; it says nothing about what is there."""


def _print(msg: str) -> None:
    print(f"  {msg}", flush=True)


async def resurrect_from_chain(
    *,
    titan_id: str,
    keypair_bytes: bytes,
    titan_pubkey: str,
    sig_lister: SigLister,
    memo_fetcher: MemoFetcher,
    arweave_fetch: ArweaveFetch,
    arc_to_target: ArcToTarget,
    scratch_dir: str,
    arweave_fetch_to_file: Optional[Callable[[str, str], Awaitable[bool]]] = None,
    best_effort: bool = False,
    verbose: bool = True,
) -> ResurrectionResult:
    """Reconstruct a Titan's data/ from the on-chain v=3 backup chain alone."""
    out = ResurrectionResult(titan_id=titan_id, target_dir=scratch_dir)
    log = _print if verbose else (lambda *_a, **_k: None)

    # Mode-A URL key (Mode-B raw URLs need no key).
    try:
        url_key = derive_backup_url_key(keypair_bytes)
    except Exception as e:
        out.status = "halted"
        out.halt_reason = "url_key_derivation_failed"
        out.errors.append(str(e))
        return out
    lock = None        # made at the first encrypted component

    # ── 1. walk the wallet's signature history, decode v=3 memos ──────────────
    log(f"Walking Solana signature history for {titan_id} ({titan_pubkey[:8]}…)")
    sigs = await sig_lister()
    unread: list[str] = []
    decoded: list[tuple] = []   # (sig, parsed_memo, tx_id)
    for sig in sigs:
        memo, why = None, None
        for pause in (0, 1, 4, 10):
            await asyncio.sleep(pause * WAIT_S)
            try:
                memo, why = await memo_fetcher(sig), None
                break
            except Exception as e:
                why = f"{type(e).__name__}: {e}"
        parsed = parse_v3_memo(memo) if memo else None
        if parsed is None:
            if why or (memo or "").startswith("v=3;"):
                unread.append(f"note {sig[:12]} on the chain: {why or 'is a backup note, but cannot be understood'}")
            continue  # no note, or one that is not about a backup
        try:
            tx_id = read_url(parsed, url_key)
        except Exception as e:
            out.errors.append(f"URL resolve failed (evt={parsed.get('event_id')}): {e}")
            if parsed.get("mode") == "B":
                # Mode B raw URL should never fail to read; a failure here is fatal.
                out.status = "halted"
                out.halt_reason = HALT_MODE_B_UNSUPPORTED
                return out
            continue
        decoded.append((sig, parsed, tx_id))

    out.errors += unread
    if unread and not best_effort:
        out.status = "halted"
        out.halt_reason = HALT_NOTES_UNREAD
        out.errors.append(
            f"{len(unread)} note(s) could not be read, and one of them may be the newest backup: the recovery would bring back an older day. "
            "Try again, best with a better RPC address (--rpc-url); --best-effort goes on without them.")
        return out

    if not decoded:
        out.status = "halted"
        out.halt_reason = HALT_NO_CHAIN
        out.errors.append(
            "no v=3 backup memos found on this wallet — has the chain been "
            "written/backfilled (5J-2 live + 5J-5)?")
        return out

    log(f"Found {len(decoded)} v=3 component memos on-chain.")

    # ── 2. group per-component memos by event ─────────────────────────────────
    events: dict = {}
    for sig, p, tx_id in decoded:
        evt = p["event_id"]
        ev = events.setdefault(evt, {
            "event_id": evt, "ts": p["ts"], "type": p.get("type"),
            "mrkl": p["mrkl"], "prev": p["prev"], "head_sig": None,
            "components": {},
        })
        comp = _TIER_COMPONENT.get(p["tier"])
        if comp is None:
            continue
        ev["components"][comp] = {
            "tx_id": tx_id, "arc": p["arc"], "mode": p["mode"], "sig": sig,
            "iv": p.get("iv"),
        }
        if p["tier"] == "PT":               # personality memo = the event head
            ev["head_sig"] = sig
            ev["prev"] = p["prev"]
            ev["mrkl"] = p["mrkl"]
            ev["type"] = p.get("type")      # authoritative event type (typ=B|I)

    next_by_parent: dict = {}
    for e in events.values():
        if e.get("prev") and e["prev"] != "genesis":
            next_by_parent[e["prev"]] = e
    genesis_list = [e for e in events.values() if e.get("prev") == "genesis"]
    ordered = None
    if len(genesis_list) == 1:
        walk, seen, cur = [], set(), genesis_list[0]
        while cur is not None and cur["event_id"] not in seen:
            walk.append(cur)
            seen.add(cur["event_id"])
            head = cur.get("head_sig")
            cur = next_by_parent.get(head[:16]) if head else None
        if len(walk) == len(events):
            ordered = walk
    if ordered is None:
        ordered = sorted(events.values(), key=lambda e: e["ts"])
        out.errors.append(
            "prev= chain incomplete or ambiguous — fell back to ts ordering")
    out.events_total = len(ordered)
    genesis = ordered[0]
    out.genesis_event_id = genesis["event_id"]
    out.chain_head_sig = ordered[-1].get("head_sig")
    if genesis.get("prev") not in (None, "genesis"):
        # Not fatal (we may be looking at a window), but surface it loudly.
        out.errors.append(
            f"earliest event {genesis['event_id'][:8]} prev={genesis.get('prev')!r} "
            f"≠ genesis — chain may be truncated above the earliest visible memo")

    baselines = [e for e in ordered if e.get("type") == "baseline"]
    if not baselines:
        out.status = "halted"
        out.halt_reason = HALT_NO_BASELINE
        out.errors.append(
            "no baseline (typ=B) event in the v=3 chain — cannot anchor the "
            "restore (every chain must carry at least the genesis baseline)")
        return out
    async def bring(meta: dict, name: str, dest: str) -> str:
        """One component from Arweave onto the disk, opened, and proven to be what his signed note names. Returns its
        fingerprint.
        """
        for once_more in (True, False):         # wrong bytes can be the server's fault: they are asked for a second time
            try:
                if arweave_fetch_to_file is not None:       # in pieces: a component has hundreds of MB
                    got = await arweave_fetch_to_file(meta["tx_id"], dest)
                else:
                    data = await arweave_fetch(meta["tx_id"])
                    got = bool(data)
                    with open(dest, "wb") as fh:
                        fh.write(data or b"")
                    del data
            except Exception as e:
                raise _Unreachable(f"{type(e).__name__} {e}") from e
            if not got:
                raise _Unreachable(f"Arweave tx {str(meta['tx_id'])[:16]}… returned no data (all gateways non-200)")
            try:
                if meta["mode"] == "B":
                    await _open(meta, name, dest)
                sha = _sha256_file(dest)
                if sha[:32] != meta["arc"]:
                    raise _Damaged(HALT_ARC_MISMATCH, f"sha256[:32]={sha[:32]} ≠ memo arc={meta['arc']} (tamper / wrong tarball)")
                return sha
            except _Damaged as e:
                if not once_more or e.reason == HALT_MODE_B_UNSUPPORTED:
                    raise
        raise AssertionError("not reached")

    async def _open(meta: dict, name: str, path: str) -> None:
        nonlocal lock
        if not meta.get("iv"):
            raise _Damaged(HALT_MODE_B_UNSUPPORTED, "Mode-B memo has no iv — cannot derive the decryption key.")
        try:
            if lock is None:
                lock = BackupLock(keypair_bytes, titan_pubkey)
            locked = path + ".locked"
            os.replace(path, locked)
            await asyncio.to_thread(lock.open_file, locked, path, name, meta["arc"], meta["iv"])
            os.unlink(locked)
        except Exception as e:
            raise _Damaged(HALT_MODE_B_DECRYPT_FAILED, f"cannot be opened ({type(e).__name__} {e}): another key, or the file was changed.") from e

    # ── 4-6. fetch + prove + apply, baseline → latest ─────────────────────────
    # What is damaged is left out and named; it never stops the rest, and nothing unproven is used. When the newest full backup itself is damaged, the walk
    # begins at the one before. What cannot be REACHED stops the recovery: it is there, and going on would bring back an older day than there is.
    starts = [ordered.index(b) for b in reversed(baselines)]
    for n, start in enumerate(starts):
        first, trouble, of_day, lost = FirstCopies(scratch_dir), {}, {}, {}
        out.events_applied = out.components_applied = 0
        if n:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        os.makedirs(scratch_dir, exist_ok=True)
        log(f"Anchoring at chain baseline {ordered[start]['event_id'][:8]} (applying {len(ordered) - start} of {len(ordered)} on-chain events).")
        for idx, ev in enumerate(ordered[start:]):
            evt_short, day = ev["event_id"][:8], time.strftime("%Y-%m-%d", time.gmtime(ev["ts"]))
            bad: dict = {name: (HALT_BROKEN_CHAIN, "no note on the chain names it") for name in ("personality", "timechain") if name not in ev["components"]}
            fetch_tmp = os.path.join(scratch_dir, ".fetch_tmp")
            os.makedirs(fetch_tmp, exist_ok=True)
            try:
                here, shas = {}, {}
                for name, meta in ev["components"].items():
                    dest = os.path.join(fetch_tmp, f"{evt_short}_{name}.tar")
                    try:
                        shas[name] = await bring(meta, name, dest)
                        here[name] = dest
                    except _Unreachable as e:
                        if not best_effort:
                            out.status, out.halt_reason = "halted", HALT_UNREACHABLE
                            out.errors.append(f"event {evt_short} {name}: {e}. It stands on Arweave; try again. --best-effort goes on without it.")
                            return out
                        bad[name] = (HALT_UNREACHABLE, str(e))
                    except _Damaged as e:
                        bad[name] = (e.reason, str(e))
                if not bad:
                    whole = compute_event_merkle_root(personality_merkle_root=shas["personality"], timechain_merkle_root=shas["timechain"], soul_merkle_root=shas.get("soul"))
                    if whole[:32] != ev["mrkl"]:
                        here, bad = {}, dict.fromkeys(ev["components"], (HALT_EVENT_MERKLE_MISMATCH, f"recomposed event_merkle_root[:32]={whole[:32]} ≠ memo mrkl={ev['mrkl']}"))
                for name, (reason, why) in bad.items():
                    trouble[name] = (day, reason)
                    out.errors.append(f"event {evt_short} {name}: {why}")
                    log(f"⚠ event {evt_short} {name} is left out: {why}")
                if idx == 0 and bad and n + 1 < len(starts):
                    break                                       # this full backup is damaged, and there is an older one to begin with
                if idx == 0 and not here:
                    out.status, out.halt_reason = "halted", next(iter(bad.values()))[0]
                    return out
                for name, path in here.items():
                    try:
                        got = apply_event_components({name: path}, scratch_dir, arc_to_target, first, verify_patch_hash=False, best_effort=True, prove_unchanged=name in trouble)
                    except Exception as e:                      # proven, yet it cannot even be unpacked
                        trouble[name] = (day, HALT_APPLY_FAILED)
                        out.errors.append(f"event {evt_short} {name}: {HALT_APPLY_FAILED}: {type(e).__name__} {e}")
                        continue
                    for f in got["applied"]:
                        of_day[f] = day
                        lost.pop(f, None)
                    for f in got["skipped"]:
                        lost[f] = (day, evt_short)
                    out.errors += [f"event {evt_short}: {e}" for e in got["errors"]]
                    if not got["skipped"]:
                        trouble.pop(name, None)                 # everything in it fits again: what was left out before is made good
                    out.components_applied += 1
            finally:
                shutil.rmtree(fetch_tmp, ignore_errors=True)
            out.events_applied += 1
            log(f"[{idx + 1}/{len(ordered) - start}] event {evt_short} ({ev.get('type')}) applied ({', '.join(sorted(here))})")
        else:
            break

    out.skipped_files = sorted(f"{evt}:{f}" for f, (_, evt) in lost.items())
    out.missing = [f"{_IN_WORDS.get(name, name)}: the backup of {day} could not be used ({reason})" for name, (day, reason) in sorted(trouble.items())]
    out.missing += [f"{f}: as it was on {of_day[f]}; the change of {day} does not fit" if f in of_day else f"{f}: not there; only a change of {day} was saved, and it does not fit"
                    for f, (day, _) in sorted(lost.items())]
    out.missing += [f"a backup may be newer: {u}" for u in unread]
    out.status = "resurrected_partial" if out.missing else "resurrected"
    log(f"{'✓ Resurrection complete' if not out.missing else '⚠ Resurrection PARTIAL'} — {out.events_applied} events, {out.components_applied} components"
        f"{f'; {len(out.missing)} thing(s) missing or older' if out.missing else ''} → {scratch_dir}")
    return out


# ── CLI (production seams: Solana RPC + ArweaveStore + SSS keypair recovery) ──


def _atomic_swap_into_data(scratch_dir: str, install_root: str) -> None:
    """Move scratch_dir/* into install_root/data/, backing up any existing data/."""
    data_dir = os.path.join(install_root, "data")
    if os.path.isdir(data_dir) and os.listdir(data_dir):
        backup = data_dir + f".pre_resurrect.{int(time.time())}"
        shutil.move(data_dir, backup)
        _print(f"existing data/ moved aside → {backup}")
    shutil.move(scratch_dir, data_dir)
    _print(f"resurrected state swapped into {data_dir}")


def _rest_into_place(container: str, install_root: str) -> list:
    """What a backup holds outside data/ (his settings, his chronicles) goes where he reads it. A file that is there
    already is kept beside it. Only the places a backup names are touched: the container can be a folder its owner
    chose, with other things in it.
    """
    from titan_hcl.logic.backup import RebirthBackup
    named = [p for tier in (RebirthBackup.PERSONALITY_PATHS, RebirthBackup.TIMECHAIN_PATHS, RebirthBackup.WEEKLY_EXTRA_PATHS) for p, _ in tier if not p.startswith("data/")]
    placed = []
    for rel in named:
        src, dest = os.path.join(container, rel), os.path.join(install_root, rel)
        if not os.path.exists(src):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest):
            os.replace(dest, f"{dest}.before_recovery.{int(time.time())}")
        shutil.move(src, dest)
        placed.append(rel)
    for folder in sorted({os.path.dirname(os.path.join(container, rel)) for rel in named} | {container}, key=len, reverse=True):
        if os.path.isdir(folder) and not os.listdir(folder):
            os.rmdir(folder)
    return placed


def restore_body_from_chain(
    *,
    key_bytes: bytes,
    titan_pubkey: str,
    titan_id: str,
    install_root: str,
    scratch_dir: Optional[str] = None,
    rpc_url: Optional[str] = None,
    network: str = "mainnet",
    commit: bool = False,
    best_effort: bool = False,
    verbose: bool = True,
) -> ResurrectionResult:
    """Canonical sovereign body-restore: rebuild `data/` from the on-chain v=3 backup chain — NO manifest, NO local
    files.
    """
    scratch_container = scratch_dir or os.path.join(install_root, "data.resurrect")
    scratch_data = os.path.join(scratch_container, "data")
    os.makedirs(scratch_data, exist_ok=True)
    from titan_hcl.chain import ArweaveChainProvider
    from titan_hcl.logic.backup_restore import build_arc_to_target

    provider = ArweaveChainProvider(keypair_path="", network=network,
                                    rpc_url=rpc_url or "")
    arc_to_target = build_arc_to_target(scratch_container)

    # Who he is, over every change of his key. A note counts only when his own address signed it: anybody can write one that names him.
    from titan_hcl.chain.continuation import SolanaReader, Unprovable, bring_record_up_to_date, his_part_on_the_chain, line_of, open_old_key, signed_notes
    from titan_hcl.chain.his_birth import birth_of, write_back
    from titan_hcl.utils.solana_client import DEFAULT_MAINNET_RPC
    reader = SolanaReader(rpc_url or DEFAULT_MAINNET_RPC, network)

    async def _arweave_fetch(tx_id: str) -> bytes:
        data = await provider.get_bytes(tx_id)
        if data is None:
            raise RuntimeError(f"Arweave fetch returned no bytes for {tx_id[:16]}")
        return data

    async def _arweave_fetch_to_file(tx_id: str, dest_path: str) -> bool:
        return await provider.get_to_file(tx_id, dest_path)

    async def _from(address: str, key: bytes, until: Optional[str]) -> ResurrectionResult:
        async def _sig_lister() -> list:
            notes = await reader.history(address)       # newest first
            sigs = [s for s, _ in notes]
            if until and until not in sigs:
                raise Unprovable(f"the certificate says his own history ends with {until}, and this RPC server does not list it")
            his = notes[sigs.index(until):] if until else notes      # what was written after `until` is not his any more
            return [s for s, text in his if "v=3;" in text]          # the list shows what each note says: only those about a backup are fetched and checked

        async def _memo_fetcher(sig: str) -> Optional[str]:
            signers, notes = signed_notes(await reader.transaction(sig))
            return next((n for n in notes if n.startswith("v=3;")), None) if address in signers else None

        return await resurrect_from_chain(
            titan_id=titan_id, keypair_bytes=key, titan_pubkey=address,
            sig_lister=_sig_lister, memo_fetcher=_memo_fetcher,
            arweave_fetch=_arweave_fetch, arc_to_target=arc_to_target,
            scratch_dir=scratch_data,
            # Streaming fetch-to-disk — constant memory for multi-hundred-MB tarballs
            # (the bytes seam above is the test/fallback path).
            arweave_fetch_to_file=_arweave_fetch_to_file,
            best_effort=best_effort,
            verbose=verbose)

    async def _newest_backup():
        line, key = await line_of(titan_pubkey, reader), key_bytes
        got = await _from(line.newest, key, None)
        for chapter in reversed(line.chapters[:-1]):
            if got.status != "halted" or got.halt_reason in (HALT_NOTES_UNREAD, HALT_UNREACHABLE):
                break
            _print(f"No {'backup' if got.halt_reason == HALT_NO_CHAIN else 'usable backup'} from {chapter.document['new_address'][:8]}… yet; the newest one from before the change of his key is used.")
            newer = [] if got.halt_reason == HALT_NO_CHAIN else [f"the backups since the change of his key on {chapter.document['date']} cannot be used ({got.halt_reason})"]
            key = open_old_key(key, chapter.document)
            got = await _from(chapter.address, key, chapter.document["history_until"])
            if newer:
                got.missing = newer + got.missing
                got.status = "resurrected_partial" if got.status == "resurrected" else got.status
        return line, got, await his_part_on_the_chain(line.newest, reader), await _birth(line)

    async def _birth(line):
        """A text that cannot be read or proven does not cost him his memory: it is said, and he comes back without it."""
        try:
            return await birth_of(line, reader)
        except Unprovable as e:
            return str(e)

    line, result, key_part, birth = asyncio.run(_newest_backup())

    if result.status in ("resurrected", "resurrected_partial") and commit:
        chain_dir = os.path.join(scratch_data, "timechain")
        if os.path.isdir(chain_dir):
            from titan_hcl.logic.timechain import make_index_whole
            done = make_index_whole(chain_dir, titan_id)
            if done:
                _print(f"The index of his chain: {done}")
        _atomic_swap_into_data(scratch_data, install_root)
        placed = _rest_into_place(scratch_container, install_root)
        if placed:
            _print(f"Put in their place: {', '.join(placed)}")
        if isinstance(birth, str):
            result.errors.append(f"what he was born with was NOT written: {birth}")
            _print(result.errors[-1])
        elif birth:
            _print(f"What he was born with, from the chain: {', '.join(write_back(birth, os.path.join(install_root, 'data'), key_bytes))}")
        else:
            _print("The text of his birth DNA and constitution stands nowhere on the chain: his birth note names no place, and no certificate carries it.")
        if result.missing:
            report = os.path.join(install_root, "data", "recovery_report.txt")
            with open(report, "w", encoding="utf-8") as fh:
                fh.write("\n".join([f"Recovered on {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. Everything that is proven whole is back. Missing or older:", *result.missing, ""]))
            _print(f"Not everything could be brought back. What is missing or older ({len(result.missing)}), also in {report}:")
            for one in result.missing[:12]:
                _print(f"  · {one}")
            if len(result.missing) > 12:
                _print(f"  … and {len(result.missing) - 12} more")
        bring_record_up_to_date(os.path.join(install_root, "data"), line, titan_id=titan_id, network=network, key_part=key_part)
        # tidy the now-empty scratch container
        try:
            if os.path.isdir(scratch_container) and not os.listdir(scratch_container):
                os.rmdir(scratch_container)
        except OSError:
            pass
    return result


class RestoreWorker:
    """Unified cold+warm restore pipeline. Wraps the proven sovereign engine (restore_body_from_chain) byte-
    identical; adds a process-wide single-flight guard + an explicit mode. The engine is sync (asyncio.run
    internally), so restore() is sync — the cold scripts + the warm stager thread are both sync contexts.
    """
    _restore_lock = threading.Lock()

    def __init__(self, *, titan_id: str, network: str = "mainnet",
                 rpc_url: Optional[str] = None) -> None:
        self.titan_id = titan_id
        self.network = network
        self.rpc_url = rpc_url

    def restore(self, *, key_bytes: bytes, titan_pubkey: str, install_root: str,
                mode: str = "full", scratch_dir: Optional[str] = None,
                best_effort: bool = False, verbose: bool = True) -> ResurrectionResult:
        if mode not in ("full", "verify_test"):
            raise ValueError(f"mode must be 'full' or 'verify_test', got {mode!r}")
        commit = (mode == "full")
        if not RestoreWorker._restore_lock.acquire(blocking=False):
            out = ResurrectionResult(titan_id=self.titan_id)
            out.status = "halted"
            out.halt_reason = "restore_already_in_flight"
            out.errors.append(
                "another restore is in flight (one at a time)")
            return out
        try:
            return restore_body_from_chain(
                key_bytes=key_bytes, titan_pubkey=titan_pubkey,
                titan_id=self.titan_id, install_root=install_root,
                scratch_dir=scratch_dir, rpc_url=self.rpc_url,
                network=self.network, commit=commit,
                best_effort=best_effort, verbose=verbose)
        finally:
            RestoreWorker._restore_lock.release()
