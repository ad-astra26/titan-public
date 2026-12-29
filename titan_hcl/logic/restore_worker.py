"""RestoreWorker — the ONE cold+warm restore pipeline."""
from __future__ import annotations

import asyncio
import hashlib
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
from titan_hcl.logic.backup_restore import FirstCopies, apply_event_components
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
    skipped_files: list = field(default_factory=list)  # best-effort: unreplayable diffs kept at last-good
    chain_head_sig: Optional[str] = None
    genesis_event_id: Optional[str] = None
    target_dir: Optional[str] = None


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
    start_baseline = baselines[-1]               # last baseline in chain order
    start_idx = ordered.index(start_baseline)
    apply_list = ordered[start_idx:]             # baseline → latest, in chain order
    log(f"Anchoring at latest chain baseline {start_baseline['event_id'][:8]} "
        f"(applying {len(apply_list)} of {len(ordered)} on-chain events).")

    os.makedirs(scratch_dir, exist_ok=True)

    net_skipped: dict = {}
    first = FirstCopies(scratch_dir)

    # ── 4-6. fetch + verify + apply baseline → latest in chronological order ──
    for idx, ev in enumerate(apply_list):
        evt_short = ev["event_id"][:8]
        comps = ev["components"]
        if "personality" not in comps or "timechain" not in comps:
            out.status = "halted"
            out.halt_reason = HALT_BROKEN_CHAIN
            out.errors.append(
                f"event {evt_short} missing required component(s): "
                f"have {sorted(comps)}")
            return out

        component_paths: dict = {}
        component_sha: dict = {}
        fetch_tmp = os.path.join(scratch_dir, ".fetch_tmp")
        os.makedirs(fetch_tmp, exist_ok=True)
        try:
            for comp_name, meta in comps.items():
                comp_file = os.path.join(fetch_tmp, f"{evt_short}_{comp_name}.tar")
                # ── fetch to DISK (constant memory if the streaming seam is wired) ──
                if arweave_fetch_to_file is not None:
                    try:
                        ok = await arweave_fetch_to_file(meta["tx_id"], comp_file)
                    except Exception as e:
                        out.status = "halted"
                        out.halt_reason = "arweave_fetch_failed"
                        out.errors.append(f"event {evt_short} {comp_name}: {e}")
                        return out
                    if not ok:
                        out.status = "halted"
                        out.halt_reason = "arweave_fetch_failed"
                        out.errors.append(
                            f"event {evt_short} {comp_name}: Arweave tx "
                            f"{str(meta['tx_id'])[:16]}… returned no data (all gateways non-200)")
                        return out
                else:
                    # bytes seam (tests / no streaming fetcher) — persist to disk and
                    # drop the in-memory copy immediately (one component, not the event).
                    try:
                        data = await arweave_fetch(meta["tx_id"])
                    except Exception as e:
                        out.status = "halted"
                        out.halt_reason = "arweave_fetch_failed"
                        out.errors.append(f"event {evt_short} {comp_name}: {e}")
                        return out
                    if not data:
                        out.status = "halted"
                        out.halt_reason = "arweave_fetch_failed"
                        out.errors.append(
                            f"event {evt_short} {comp_name}: Arweave tx "
                            f"{str(meta['tx_id'])[:16]}… returned no data (all gateways non-200)")
                        return out
                    with open(comp_file, "wb") as _fh:
                        _fh.write(data)
                    del data
                # ── Encrypted (Mode B): open it, file to file. An old open one (Mode A) is ready as it is.
                if meta["mode"] == "B":
                    if not meta.get("iv"):
                        out.status = "halted"
                        out.halt_reason = HALT_MODE_B_UNSUPPORTED
                        out.errors.append(
                            f"event {evt_short} {comp_name}: Mode-B memo has no iv — "
                            "cannot derive the decryption key (pre-G2 memo?).")
                        return out
                    try:
                        if lock is None:
                            lock = BackupLock(keypair_bytes, titan_pubkey)
                        locked = comp_file + ".locked"
                        os.replace(comp_file, locked)
                        await asyncio.to_thread(lock.open_file, locked, comp_file, comp_name, meta["arc"], meta["iv"])
                        os.unlink(locked)
                    except Exception as e:
                        out.status = "halted"
                        out.halt_reason = HALT_MODE_B_DECRYPT_FAILED
                        out.errors.append(
                            f"event {evt_short} {comp_name}: cannot be opened "
                            f"({type(e).__name__} {e}): another key, or the file was changed.")
                        return out
                # ── sha256 over the on-disk tarball (streaming, constant memory) ──
                _h = hashlib.sha256()
                with open(comp_file, "rb") as _fh:
                    for _chunk in iter(lambda: _fh.read(1 << 20), b""):
                        _h.update(_chunk)
                sha = _h.hexdigest()
                if sha[:32] != meta["arc"]:
                    out.status = "halted"
                    out.halt_reason = HALT_ARC_MISMATCH
                    out.errors.append(
                        f"event {evt_short} {comp_name}: sha256[:32]={sha[:32]} "
                        f"≠ memo arc={meta['arc']} (tamper / wrong tarball)")
                    return out
                component_paths[comp_name] = comp_file
                component_sha[comp_name] = sha

            # Event-level Merkle integrity: recompose root from component sha256s.
            recomposed = compute_event_merkle_root(
                personality_merkle_root=component_sha["personality"],
                timechain_merkle_root=component_sha["timechain"],
                soul_merkle_root=component_sha.get("soul"),
            )
            if recomposed[:32] != ev["mrkl"]:
                out.status = "halted"
                out.halt_reason = HALT_EVENT_MERKLE_MISMATCH
                out.errors.append(
                    f"event {evt_short}: recomposed event_merkle_root[:32]="
                    f"{recomposed[:32]} ≠ memo mrkl={ev['mrkl']}")
                return out

            try:
                _ares = apply_event_components(
                    component_paths, scratch_dir, arc_to_target, first,
                    verify_patch_hash=False, best_effort=best_effort)
                # A later FULL-SHIP overwrites an earlier skip → net it out.
                for a in (_ares.get("applied") or []):
                    net_skipped.pop(a, None)
                _sk = _ares.get("skipped") or []
                for s in _sk:
                    net_skipped[s] = evt_short
                if _sk:
                    log(f"  ⚠ best-effort: skipped {len(_sk)} unreplayable file(s) "
                        f"in event {evt_short} (kept last-good; may be overwritten "
                        f"by a later full-ship)")
            except Exception as e:
                out.status = "halted"
                out.halt_reason = HALT_APPLY_FAILED
                out.errors.append(f"event {evt_short} apply failed: {e}")
                return out
        finally:
            import shutil
            shutil.rmtree(fetch_tmp, ignore_errors=True)

        out.events_applied += 1
        out.components_applied += len(component_paths)
        log(f"[{idx + 1}/{len(apply_list)}] event {evt_short} ({ev.get('type')}) "
            f"applied ({', '.join(sorted(component_paths))})")

    # NET skips: only files never overwritten by a later full-ship remain.
    out.skipped_files = sorted(f"{ev}:{path}" for path, ev in net_skipped.items())

    if unread and not out.skipped_files:
        out.status = "resurrected_partial"
        log(f"✓ Resurrection PARTIAL — {len(unread)} note(s) on the chain could not be read; a newer day may be missing → {scratch_dir}")
    elif out.skipped_files:
        out.status = "resurrected_partial"
        log(f"✓ Resurrection PARTIAL — {out.events_applied} events, "
            f"{out.components_applied} components; {len(out.skipped_files)} file(s) "
            f"genuinely unrecoverable (kept at last-good, never overwritten) → "
            f"{scratch_dir}")
    else:
        out.status = "resurrected"
        log(f"✓ Resurrection complete — {out.events_applied} events, "
            f"{out.components_applied} components → {scratch_dir} "
            f"(every skipped diff was overwritten by a later full-ship)")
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
            if got.halt_reason != HALT_NO_CHAIN:
                break
            _print(f"No backup from {chapter.document['new_address'][:8]}… yet; the newest one from before the change of his key is used.")
            key = open_old_key(key, chapter.document)
            got = await _from(chapter.address, key, chapter.document["history_until"])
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
        if isinstance(birth, str):
            result.errors.append(f"what he was born with was NOT written: {birth}")
            _print(result.errors[-1])
        elif birth:
            _print(f"What he was born with, from the chain: {', '.join(write_back(birth, os.path.join(install_root, 'data'), key_bytes))}")
        else:
            _print("The text of his birth DNA and constitution stands nowhere on the chain: his birth note names no place, and no certificate carries it.")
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
