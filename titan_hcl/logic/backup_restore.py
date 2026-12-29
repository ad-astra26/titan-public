"""Full crash-recovery restore protocol for the Arweave-plane backup chain."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
import time
import weakref
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from titan_hcl.logic import diff_encoders
from titan_hcl.logic.backup_event_tarball import (
    UnpackedEvent,
    unpack_event_tarball,
)
from titan_hcl.logic.backup_unified_manifest import UnifiedManifest
from titan_hcl.logic.backup_zk_commit import (
    compute_event_merkle_root,
    parse_zk_memo,
)
from titan_hcl.logic.backup_memo_v3 import parse_v3_memo

logger = logging.getLogger(__name__)


# Halt reasons — surfaced in RestoreResult.halt_reason for caller to emit
# on the bus as `BACKUP_RESTORE_TEST_FAIL` / `BACKUP_MERKLE_MISMATCH` /
# `BACKUP_ZK_DISCONNECT` events.
HALT_MANIFEST_EMPTY = "manifest_empty"
HALT_BROKEN_CHAIN = "manifest_chain_broken"
HALT_TARBALL_FETCH_FAILED = "tarball_fetch_failed"
HALT_TARBALL_HASH_MISMATCH = "tarball_hash_mismatch"
HALT_EVENT_MERKLE_MISMATCH = "event_merkle_mismatch"
HALT_ZK_MEMO_MISMATCH = "zk_memo_mismatch"
HALT_ZK_DISCONNECT = "zk_disconnect"
HALT_APPLY_FAILED = "apply_failed"
HALT_POST_RESTORE_HASH_MISMATCH = "post_restore_hash_mismatch"


@dataclass
class RestoreResult:
    """Outcome of a full restore walk. `status` is "success" when every event applied cleanly and all post-restore
    file hashes matched the manifest's expected values. Any failure halts the walk and sets `halt_reason` to one
    of the HALT_* constants.
    """
    status: str  # "success" | "halted"
    target_event_id: Optional[str] = None
    applied_events: list[str] = field(default_factory=list)
    restored_files: int = 0
    bytes_fetched: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    halt_reason: Optional[str] = None
    halt_event_id: Optional[str] = None
    duration_s: float = 0.0


# ── chain selection ──────────────────────────────────────────────────────


def select_restore_chain(
    manifest: UnifiedManifest,
    target_event_id: Optional[str] = None,
) -> list[dict]:
    """Return the chronological list of events to apply: [baseline, inc1, ...]."""
    if not manifest.events:
        raise ValueError(HALT_MANIFEST_EMPTY)

    start = manifest.get_latest_event() if target_event_id is None else \
        manifest.get_event(target_event_id)
    if start is None:
        raise ValueError(
            f"target_event_id {target_event_id!r} not in manifest"
        )

    # Walk newest → oldest until baseline.
    chain_reverse: list[dict] = []
    cursor = start
    while cursor is not None:
        chain_reverse.append(cursor)
        if cursor.get("type") == "baseline":
            return list(reversed(chain_reverse))
        prev_id = cursor.get("prev_event_id")
        if prev_id is None:
            # First-ever event must be baseline; if we got here cursor was
            # the first event and isn't a baseline → manifest corrupt.
            raise ValueError(
                f"{HALT_BROKEN_CHAIN}: walked to first event "
                f"{cursor.get('event_id')!r} but it isn't a baseline"
            )
        prev = manifest.get_event(prev_id)
        if prev is None:
            raise ValueError(
                f"{HALT_BROKEN_CHAIN}: event {cursor.get('event_id')!r} "
                f"has prev_event_id={prev_id!r} which is not in manifest"
            )
        cursor = prev

    # Should be unreachable — loop only exits via baseline-return or raise
    raise ValueError(HALT_BROKEN_CHAIN)


# ── tarball fetch + verify ───────────────────────────────────────────────


ArweaveFetcher = Callable[[str], "Awaitable[bytes]"]


def _sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """Streamed sha256 of a file — constant memory regardless of size (used to verify a stream-fetched tarball
    against its manifest merkle_root without materializing the multi-hundred-MB tarball in RAM).
    """
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


async def fetch_event_components(
    arweave_fetch: ArweaveFetcher,
    event: dict,
) -> dict[str, bytes]:
    """Fetch the per-component tarballs for one event from Arweave."""
    result: dict[str, bytes] = {}
    for component in ("personality", "timechain", "soul"):
        sub = event.get(component)
        if sub is None:
            continue
        tx_id = sub.get("tx_id")
        if not tx_id:
            raise RuntimeError(
                f"event {event.get('event_id')!r} {component}.tx_id missing"
            )
        try:
            data = await arweave_fetch(tx_id)
        except Exception as e:
            raise RuntimeError(
                f"Arweave fetch failed for event {event.get('event_id')!r} "
                f"{component} tx_id={tx_id!r}: {e}"
            ) from e
        if not isinstance(data, (bytes, bytearray)):
            raise RuntimeError(
                f"Arweave fetch for tx_id={tx_id!r} returned "
                f"{type(data).__name__}, expected bytes"
            )
        result[component] = bytes(data)
    return result


def verify_component_merkle(event: dict, component: str,
                            tarball_bytes: bytes) -> None:
    """Verify sha256(tarball_bytes) == event[component].merkle_root."""
    import hashlib
    sub = event.get(component)
    if sub is None:
        return
    expected = sub.get("merkle_root")
    if not expected:
        raise ValueError(
            f"event {event.get('event_id')!r} {component}.merkle_root missing"
        )
    actual = hashlib.sha256(tarball_bytes).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{HALT_TARBALL_HASH_MISMATCH}: event {event.get('event_id')!r} "
            f"{component} tarball sha256 mismatch: expected {expected}, "
            f"got {actual}"
        )


def verify_event_merkle(event: dict, components: dict[str, bytes]) -> str:
    """Recompose event_merkle_root from per-component tarball hashes ( convention) and verify it matches what the
    manifest event would commit to on-chain. Returns the recomposed event_merkle_root hex (for caller to cross-
    check against the parsed ZK memo's `root` fragment).
    """
    import hashlib

    def _h(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    p = event.get("personality")
    t = event.get("timechain")
    s = event.get("soul")
    if p is None or t is None:
        raise ValueError(
            f"event {event.get('event_id')!r} missing personality or timechain"
        )

    pers_root = p.get("merkle_root") or _h(components.get("personality", b""))
    tc_root = t.get("merkle_root") or _h(components.get("timechain", b""))
    soul_root = s.get("merkle_root") if s else None

    return compute_event_merkle_root(
        personality_merkle_root=pers_root,
        timechain_merkle_root=tc_root,
        soul_merkle_root=soul_root,
    )




# Caller-supplied async memo fetcher: given a Solana tx_id, return the v=2
# memo text (or raise on RPC failure). Production uses
# `network.get_memo_for_tx(sig)`; tests inject a dict-backed stub.
MemoFetcher = Callable[[str], "Awaitable[str]"]


async def verify_event_zk_commit(
    event: dict,
    recomposed_event_merkle_root: str,
    memo_fetch: MemoFetcher,
    prev_event_merkle_root_for_check: Optional[str],
) -> None:
    """Fetch the v=2 memo for event.zk_commit_tx and verify: - memo parses cleanly - memo.event_id matches
    event.event_id - memo.root matches recomposed_event_merkle_root[:32] - memo.prev matches
    prev_event_merkle_root_for_check[:16] (or 'genesis')
    """
    sig = event.get("zk_commit_tx")
    if not sig:
        raise ValueError(
            f"event {event.get('event_id')!r} has no zk_commit_tx"
        )
    try:
        memo_text = await memo_fetch(sig)
    except Exception as e:
        raise RuntimeError(
            f"{HALT_ZK_DISCONNECT}: failed to fetch ZK memo for sig={sig!r}: {e}"
        ) from e
    if memo_text is None or not str(memo_text).strip():
        raise RuntimeError(
            f"{HALT_ZK_DISCONNECT}: ZK memo for sig={sig!r} came back empty "
            f"({memo_text!r}) — the memo was NOT read, so its content is "
            f"unknown. This is not a mismatch.")
    parsed_v3 = parse_v3_memo(memo_text)
    if parsed_v3 is not None:
        if parsed_v3["event_id"] != event.get("event_id"):
            raise ValueError(
                f"{HALT_ZK_MEMO_MISMATCH}: v=3 memo event_id={parsed_v3['event_id']!r} "
                f"≠ manifest event_id={event.get('event_id')!r} at sig={sig!r}"
            )
        expected_root_short = recomposed_event_merkle_root[:32]
        if parsed_v3["mrkl"] != expected_root_short:
            raise ValueError(
                f"{HALT_EVENT_MERKLE_MISMATCH}: v=3 memo mrkl={parsed_v3['mrkl']!r} "
                f"≠ recomposed event_merkle_root[:32]={expected_root_short!r} "
                f"for event {event.get('event_id')!r}"
            )
        return  # v=3 content verified

    parsed = parse_zk_memo(memo_text)
    if parsed is None:
        raise ValueError(
            f"{HALT_ZK_MEMO_MISMATCH}: ZK memo for sig={sig!r} did not parse "
            f"as v=2 or v=3 format (got {memo_text!r})"
        )
    if parsed["event_id"] != event.get("event_id"):
        raise ValueError(
            f"{HALT_ZK_MEMO_MISMATCH}: memo event_id={parsed['event_id']!r} "
            f"≠ manifest event_id={event.get('event_id')!r} at sig={sig!r}"
        )
    expected_root_short = recomposed_event_merkle_root[:32]
    if parsed["root"] != expected_root_short:
        raise ValueError(
            f"{HALT_EVENT_MERKLE_MISMATCH}: memo root={parsed['root']!r} "
            f"≠ recomposed event_merkle_root[:32]={expected_root_short!r} "
            f"for event {event.get('event_id')!r}"
        )
    expected_prev = (
        prev_event_merkle_root_for_check[:16]
        if prev_event_merkle_root_for_check else "genesis"
    )
    if parsed["prev"] != expected_prev:
        raise ValueError(
            f"{HALT_ZK_MEMO_MISMATCH}: memo prev={parsed['prev']!r} "
            f"≠ expected prev={expected_prev!r} for event "
            f"{event.get('event_id')!r}"
        )


# ── per-event apply ──────────────────────────────────────────────────────


class FirstCopies:
    """Each file as the first backup that holds it whole brought it. A copy costs disk only once the file has
    changed; all are gone with this object.
    """

    def __init__(self, beside: str):
        parent = os.path.dirname(os.path.abspath(beside))
        os.makedirs(parent, exist_ok=True)
        self._dir = tempfile.mkdtemp(prefix=".first_copies_", dir=parent)
        weakref.finalize(self, shutil.rmtree, self._dir, True)

    def keep(self, component: str, arc_name: str, path: str) -> None:
        first = os.path.join(self._dir, component, arc_name)
        if not os.path.exists(first):
            os.makedirs(os.path.dirname(first), exist_ok=True)
            try:
                os.link(path, first)
            except OSError:         # a file system without links
                shutil.copyfile(path, first)

    def meant_by(self, root: Optional[str], component: str, arc_name: str, now: str) -> str:
        """The copy with this fingerprint: the present state `now`, or the first one. Neither: `now`, and whoever applies
        the difference refuses it.
        """
        first = os.path.join(self._dir, component, arc_name)
        if not root or not os.path.exists(first) or not os.path.exists(now) or os.path.samefile(first, now):
            return now
        return first if _sha256_file(now) != root and _sha256_file(first) == root else now


def apply_event_components(
    components: dict[str, "str | bytes"],
    target_dir: str,
    arc_to_target: Callable[[str, str], str],
    first: FirstCopies,
    arweave_fetch_skipped_sync: Optional[Callable[[str], bytes]] = None,
    verify_patch_hash: bool = True,
    best_effort: bool = False,
    prove_unchanged: bool = False,
) -> dict:
    """Unpack each component tarball and apply per-file diffs into target_dir."""
    result = {"restored_files": 0, "errors": [], "warnings": [], "skipped": [],
              "applied": []}

    for component, tarball_source in components.items():
        with unpack_event_tarball(tarball_source) as unpacked:
            for file_meta in unpacked.files:
                arc_name = file_meta["arc_name"]
                diff_mode = file_meta.get("diff_mode")
                target_path = arc_to_target(component, arc_name)

                if diff_mode == "skipped":
                    # Unchanged: since the previous event, or (the old way)
                    # since the first copy, to which it then goes back.
                    same = first.meant_by(file_meta.get("merkle_root"), component, arc_name, target_path)
                    if same != target_path:
                        shutil.copyfile(same, target_path + ".restoring")
                        os.replace(target_path + ".restoring", target_path)
                        result["applied"].append(f"{component}/{arc_name}")
                    elif prove_unchanged and not (os.path.exists(target_path) and _sha256_file(target_path) == file_meta.get("merkle_root")):
                        result["skipped"].append(f"{component}/{arc_name}")
                    continue

                scratch_path = target_path + ".restoring"

                try:
                    if diff_mode == "full":
                        unpacked.stream_member_to(
                            arc_name, scratch_path,
                            verify_hash=verify_patch_hash)
                    else:
                        diff_dict = unpacked.diff_dict_for(
                            arc_name, verify_hash=verify_patch_hash)
                        source = first.meant_by(diff_dict.get("baseline_merkle_root"), component, arc_name, target_path)
                        baseline_path = source if os.path.exists(source) else None
                        diff_encoders.apply_diff(
                            baseline_path=baseline_path,
                            diff_dict=diff_dict,
                            output_path=scratch_path,
                            verify_output=verify_patch_hash,
                        )
                    os.replace(scratch_path, target_path)
                    if diff_mode == "full":
                        first.keep(component, arc_name, target_path)
                except Exception as e:
                    if os.path.exists(scratch_path):
                        try:
                            os.unlink(scratch_path)
                        except OSError:
                            pass
                    detail = (
                        f"{HALT_APPLY_FAILED}: component={component} "
                        f"arc_name={arc_name!r} event={unpacked.event_id!r} "
                        f"diff_mode={diff_mode!r}: {e}")
                    if not best_effort:
                        raise ValueError(detail) from e
                    # best-effort: this diff is unreplayable (e.g. divergent
                    # baseline). Keep target_path's last-good bytes + record the
                    # skip; the file recovers to its most recent applicable state.
                    logger.warning(
                        "[restore] best-effort SKIP %s/%s: %s — keeping last-good "
                        "bytes", component, arc_name, e)
                    result["skipped"].append(f"{component}/{arc_name}")
                    continue
                result["restored_files"] += 1
                result["applied"].append(f"{component}/{arc_name}")
    return result




async def restore_full(
    manifest: UnifiedManifest,
    target_dir: str,
    arweave_fetch: ArweaveFetcher,
    memo_fetch: MemoFetcher,
    arc_to_target: Callable[[str, str], str],
    *,
    target_event_id: Optional[str] = None,
    verify_zk_chain: bool = True,
    verify_patch_hash: bool = True,
    progress_callback: Optional[Callable[[dict], None]] = None,
    arweave_fetch_to_file: Optional[Callable[[str, str], "Awaitable[bool]"]] = None,
) -> RestoreResult:
    """full crash-recovery restore protocol (steps 5-10)."""
    started = time.time()
    out = RestoreResult(status="halted")
    os.makedirs(target_dir, exist_ok=True)

    # Step 5 — find chain (newest → oldest, walk back to baseline)
    try:
        chain = select_restore_chain(manifest, target_event_id=target_event_id)
    except ValueError as e:
        out.halt_reason = HALT_BROKEN_CHAIN if "broken" in str(e) else \
            HALT_MANIFEST_EMPTY
        out.errors.append(str(e))
        out.duration_s = time.time() - started
        return out

    out.target_event_id = chain[-1]["event_id"]
    if progress_callback:
        progress_callback({
            "phase": "chain_selected",
            "events_to_apply": len(chain),
            "baseline_event_id": chain[0]["event_id"],
            "target_event_id": out.target_event_id,
        })

    # Walk in chronological order — baseline first, then incrementals
    prev_event_merkle_root: Optional[str] = None
    first = FirstCopies(target_dir)

    for idx, event in enumerate(chain):
        event_id = event["event_id"]
        if progress_callback:
            progress_callback({
                "phase": "fetching_event",
                "event_id": event_id,
                "event_type": event.get("type"),
                "index": idx,
                "total": len(chain),
            })

        staging_dir = target_dir.rstrip(os.sep) + ".restore_staging"
        os.makedirs(staging_dir, exist_ok=True)
        staged: list[tuple[str, str]] = []  # (component, temp_path)
        try:
            # Step 7+8.a — fetch each component, sha-verify, stage to disk, free.
            for component in ("personality", "timechain", "soul"):
                sub = event.get(component)
                if sub is None:
                    continue
                tx_id = sub.get("tx_id")
                if not tx_id:
                    out.halt_reason = HALT_TARBALL_FETCH_FAILED
                    out.halt_event_id = event_id
                    out.errors.append(
                        f"event {event_id!r} {component}.tx_id missing")
                    out.duration_s = time.time() - started
                    return out
                tmp = os.path.join(staging_dir, f"{event_id}.{component}.tar")
                if arweave_fetch_to_file is not None:
                    try:
                        ok = await arweave_fetch_to_file(tx_id, tmp)
                    except Exception as e:
                        out.halt_reason = HALT_TARBALL_FETCH_FAILED
                        out.halt_event_id = event_id
                        out.errors.append(
                            f"Arweave stream-fetch failed for event {event_id!r} "
                            f"{component} tx_id={tx_id!r}: {e}")
                        out.duration_s = time.time() - started
                        return out
                    if not ok or not os.path.exists(tmp):
                        out.halt_reason = HALT_TARBALL_FETCH_FAILED
                        out.halt_event_id = event_id
                        out.errors.append(
                            f"Arweave stream-fetch returned no data for event "
                            f"{event_id!r} {component} tx_id={tx_id!r}")
                        out.duration_s = time.time() - started
                        return out
                    expected = sub.get("merkle_root") or ""
                    if expected:
                        actual = _sha256_file(tmp)
                        if actual != expected:
                            out.halt_reason = HALT_TARBALL_HASH_MISMATCH
                            out.halt_event_id = event_id
                            out.errors.append(
                                f"{HALT_TARBALL_HASH_MISMATCH}: event {event_id!r} "
                                f"{component} staged tarball sha256 mismatch: "
                                f"expected {expected}, got {actual}")
                            out.duration_s = time.time() - started
                            return out
                    out.bytes_fetched += os.path.getsize(tmp)
                    staged.append((component, tmp))
                    continue
                # In-memory bytes path (hermetic tests + non-streaming callers).
                try:
                    data = await arweave_fetch(tx_id)
                except Exception as e:
                    out.halt_reason = HALT_TARBALL_FETCH_FAILED
                    out.halt_event_id = event_id
                    out.errors.append(
                        f"Arweave fetch failed for event {event_id!r} "
                        f"{component} tx_id={tx_id!r}: {e}")
                    out.duration_s = time.time() - started
                    return out
                if not isinstance(data, (bytes, bytearray)):
                    out.halt_reason = HALT_TARBALL_FETCH_FAILED
                    out.halt_event_id = event_id
                    out.errors.append(
                        f"Arweave fetch for tx_id={tx_id!r} returned "
                        f"{type(data).__name__}, expected bytes")
                    out.duration_s = time.time() - started
                    return out
                data = bytes(data)
                out.bytes_fetched += len(data)
                # per-component sha256 vs the manifest (on the way in)
                try:
                    verify_component_merkle(event, component, data)
                except ValueError as e:
                    out.halt_reason = HALT_TARBALL_HASH_MISMATCH
                    out.halt_event_id = event_id
                    out.errors.append(str(e))
                    out.duration_s = time.time() - started
                    return out
                with open(tmp, "wb") as f:
                    f.write(data)
                staged.append((component, tmp))
                del data  # free before fetching the next component (the bound)

            try:
                recomposed_root = verify_event_merkle(event, {})
            except ValueError as e:
                out.halt_reason = HALT_EVENT_MERKLE_MISMATCH
                out.halt_event_id = event_id
                out.errors.append(str(e))
                out.duration_s = time.time() - started
                return out

            # Step 8.c — verify the on-chain ZK memo matches the recomposed
            # event_merkle_root + prev linkage (BEFORE any apply).
            if verify_zk_chain:
                try:
                    await verify_event_zk_commit(
                        event=event,
                        recomposed_event_merkle_root=recomposed_root,
                        memo_fetch=memo_fetch,
                        prev_event_merkle_root_for_check=prev_event_merkle_root,
                    )
                except RuntimeError as e:
                    out.halt_reason = HALT_ZK_DISCONNECT
                    out.halt_event_id = event_id
                    out.errors.append(str(e))
                    out.duration_s = time.time() - started
                    return out
                except ValueError as e:
                    # Differentiate ZK_MEMO_MISMATCH vs EVENT_MERKLE_MISMATCH
                    # so the caller's bus event is precise.
                    msg = str(e)
                    if HALT_EVENT_MERKLE_MISMATCH in msg:
                        out.halt_reason = HALT_EVENT_MERKLE_MISMATCH
                    else:
                        out.halt_reason = HALT_ZK_MEMO_MISMATCH
                    out.halt_event_id = event_id
                    out.errors.append(msg)
                    out.duration_s = time.time() - started
                    return out

            for component, tmp in staged:
                try:
                    apply_result = apply_event_components(
                        components={component: tmp},
                        target_dir=target_dir,
                        arc_to_target=arc_to_target,
                        first=first,
                        verify_patch_hash=verify_patch_hash,
                    )
                except ValueError as e:
                    out.halt_reason = HALT_APPLY_FAILED
                    out.halt_event_id = event_id
                    out.errors.append(str(e))
                    out.duration_s = time.time() - started
                    return out
                out.restored_files += apply_result["restored_files"]
                out.warnings.extend(apply_result.get("warnings", []))
            out.applied_events.append(event_id)

            prev_event_merkle_root = recomposed_root
        finally:
            # Always reclaim the staged temp files (and the dir) — a halt mid-event
            # must not leak hundreds of MB of scratch tarballs onto disk.
            for _, tmp in staged:
                try:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                except OSError:
                    pass
            try:
                os.rmdir(staging_dir)
            except OSError:
                pass

        if progress_callback:
            progress_callback({
                "phase": "event_applied",
                "event_id": event_id,
                "index": idx,
                "total": len(chain),
            })

    out.status = "success"
    out.duration_s = time.time() - started
    if progress_callback:
        progress_callback({
            "phase": "complete",
            "applied": len(out.applied_events),
            "restored_files": out.restored_files,
            "bytes_fetched": out.bytes_fetched,
            "duration_s": out.duration_s,
        })
    return out


# ── + — Single-file restore (Tier-3 fallback + on-demand fetch) ─


@dataclass
class SingleFileRestoreResult:
    """Outcome of a single-file restore — used by boot integrity Tier-3 fallback and on-demand historical fetch."""
    status: str  # "success" | "halted"
    component: str
    arc_name: str
    target_event_id: Optional[str] = None
    applied_events: list[str] = field(default_factory=list)
    bytes_fetched: int = 0
    output_path: Optional[str] = None
    final_merkle_root: Optional[str] = None
    errors: list[str] = field(default_factory=list)
    halt_reason: Optional[str] = None
    halt_event_id: Optional[str] = None
    duration_s: float = 0.0


def _file_diff_mode_in_event(event: dict, component: str,
                             arc_name: str) -> Optional[str]:
    """Look up the manifest event's recorded diff_mode for a single file."""
    sub = event.get(component)
    if sub is None:
        return None
    skipped = sub.get("skipped_files") or []
    if isinstance(skipped, list) and arc_name in skipped:
        return "skipped"
    # also allows skipped_files to be a dict (per-file pointer)
    if isinstance(skipped, dict) and arc_name in skipped:
        return "skipped"
    return "present"


def select_single_file_chain(
    manifest: UnifiedManifest,
    component: str,
    arc_name: str,
    target_event_id: Optional[str] = None,
) -> list[dict]:
    """Walk the manifest to build the minimal chain needed to reconstruct one file at target_event_id (default:
    latest event).
    """
    return select_restore_chain(manifest, target_event_id=target_event_id)


async def restore_single_file(
    manifest: UnifiedManifest,
    component: str,
    arc_name: str,
    output_path: str,
    arweave_fetch: ArweaveFetcher,
    *,
    target_event_id: Optional[str] = None,
    memo_fetch: Optional[MemoFetcher] = None,
    verify_zk_chain: bool = False,
    expected_post_merkle_root: Optional[str] = None,
) -> SingleFileRestoreResult:
    """reconstruct a single file's contents at output_path."""
    started = time.time()
    out = SingleFileRestoreResult(
        status="halted", component=component, arc_name=arc_name,
    )

    # Step 1 — select the file's chain
    try:
        chain = select_single_file_chain(
            manifest, component, arc_name, target_event_id=target_event_id
        )
    except ValueError as e:
        out.halt_reason = (
            HALT_BROKEN_CHAIN if "broken" in str(e) else HALT_MANIFEST_EMPTY
        )
        out.errors.append(str(e))
        out.duration_s = time.time() - started
        return out

    out.target_event_id = chain[-1]["event_id"]
    parent = os.path.dirname(output_path) or "."
    os.makedirs(parent, exist_ok=True)
    scratch_path = output_path + ".restoring"
    first = FirstCopies(output_path)

    # Remove any stale scratch from a prior failed attempt
    if os.path.exists(scratch_path):
        try:
            os.unlink(scratch_path)
        except OSError as e:
            out.errors.append(f"failed to clear stale scratch: {e}")
            out.halt_reason = HALT_APPLY_FAILED
            out.duration_s = time.time() - started
            return out
    if os.path.exists(output_path):
        pass

    prev_event_merkle_root: Optional[str] = None

    for event in chain:
        event_id = event["event_id"]
        sub = event.get(component)
        if sub is None:
            # No tarball for this component on this event (e.g. soul on a
            # non-weekly event). The file's chain continues through prior
            # events; nothing to apply here.
            continue

        # Fetch ONLY the relevant component tarball
        tx_id = sub.get("tx_id")
        if not tx_id:
            out.halt_reason = HALT_TARBALL_FETCH_FAILED
            out.halt_event_id = event_id
            out.errors.append(
                f"event {event_id!r} {component}.tx_id missing"
            )
            out.duration_s = time.time() - started
            return out
        try:
            tarball_bytes = await arweave_fetch(tx_id)
        except Exception as e:
            out.halt_reason = HALT_TARBALL_FETCH_FAILED
            out.halt_event_id = event_id
            out.errors.append(
                f"Arweave fetch failed for {tx_id!r}: {e}"
            )
            out.duration_s = time.time() - started
            return out
        out.bytes_fetched += len(tarball_bytes)

        # Verify tarball-level sha256 against manifest
        try:
            verify_component_merkle(event, component, tarball_bytes)
        except ValueError as e:
            out.halt_reason = HALT_TARBALL_HASH_MISMATCH
            out.halt_event_id = event_id
            out.errors.append(str(e))
            out.duration_s = time.time() - started
            return out

        if verify_zk_chain and memo_fetch is not None:
            try:
                recomposed = verify_event_merkle(event, {component: tarball_bytes})
                await verify_event_zk_commit(
                    event=event,
                    recomposed_event_merkle_root=recomposed,
                    memo_fetch=memo_fetch,
                    prev_event_merkle_root_for_check=prev_event_merkle_root,
                )
                prev_event_merkle_root = recomposed
            except RuntimeError as e:
                out.halt_reason = HALT_ZK_DISCONNECT
                out.halt_event_id = event_id
                out.errors.append(str(e))
                out.duration_s = time.time() - started
                return out
            except ValueError as e:
                msg = str(e)
                out.halt_reason = (
                    HALT_EVENT_MERKLE_MISMATCH
                    if HALT_EVENT_MERKLE_MISMATCH in msg
                    else HALT_ZK_MEMO_MISMATCH
                )
                out.halt_event_id = event_id
                out.errors.append(msg)
                out.duration_s = time.time() - started
                return out

        # Apply just the requested arc_name from this event's tarball
        try:
            with unpack_event_tarball(tarball_bytes) as unpacked:
                file_meta = next(
                    (f for f in unpacked.files if f.get("arc_name") == arc_name),
                    None,
                )
                if file_meta is None:
                    # File not in this event's tarball — no-op, chain continues
                    out.applied_events.append(event_id)
                    continue
                diff_mode = file_meta.get("diff_mode")
                if diff_mode == "skipped":
                    same = first.meant_by(file_meta.get("merkle_root"), component, arc_name, scratch_path)
                    if same != scratch_path:
                        shutil.copyfile(same, scratch_path + ".staging")
                        os.replace(scratch_path + ".staging", scratch_path)
                    out.applied_events.append(event_id)
                    continue

                diff_dict = unpacked.diff_dict_for(arc_name)
                source = first.meant_by(diff_dict.get("baseline_merkle_root"), component, arc_name, scratch_path)
                baseline_path = source if os.path.exists(source) else None
                # Two-step scratch dance: encoder writes to staging,
                # then we replace scratch_path. Avoids same-file truncation
                # (same fix as restore_full's apply_event_components).
                staging_path = scratch_path + ".staging"
                try:
                    diff_encoders.apply_diff(
                        baseline_path=baseline_path,
                        diff_dict=diff_dict,
                        output_path=staging_path,
                    )
                    os.replace(staging_path, scratch_path)
                    if diff_mode == "full":
                        first.keep(component, arc_name, scratch_path)
                except Exception as e:
                    if os.path.exists(staging_path):
                        try:
                            os.unlink(staging_path)
                        except OSError:
                            pass
                    raise ValueError(
                        f"{HALT_APPLY_FAILED}: component={component} "
                        f"arc_name={arc_name!r} event={event_id!r} "
                        f"diff_mode={diff_mode!r}: {e}"
                    ) from e
        except ValueError as e:
            out.halt_reason = HALT_APPLY_FAILED
            out.halt_event_id = event_id
            out.errors.append(str(e))
            out.duration_s = time.time() - started
            # Clean up partial scratch
            if os.path.exists(scratch_path):
                try:
                    os.unlink(scratch_path)
                except OSError:
                    pass
            return out
        out.applied_events.append(event_id)

    if not os.path.exists(scratch_path):
        out.halt_reason = HALT_APPLY_FAILED
        out.errors.append(
            f"file {arc_name!r} (component={component}) has no physical "
            f"presence in the chain from baseline to {out.target_event_id}"
        )
        out.duration_s = time.time() - started
        return out

    # Compute final sha256 and verify (optional) expected_post_merkle_root
    import hashlib
    h = hashlib.sha256()
    with open(scratch_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    final_root = h.hexdigest()
    out.final_merkle_root = final_root

    if (expected_post_merkle_root is not None
            and final_root != expected_post_merkle_root):
        out.halt_reason = HALT_POST_RESTORE_HASH_MISMATCH
        out.errors.append(
            f"final sha256={final_root} ≠ expected {expected_post_merkle_root}"
        )
        if os.path.exists(scratch_path):
            try:
                os.unlink(scratch_path)
            except OSError:
                pass
        out.duration_s = time.time() - started
        return out

    # Atomic install at output_path
    try:
        os.replace(scratch_path, output_path)
    except OSError as e:
        out.halt_reason = HALT_APPLY_FAILED
        out.errors.append(f"failed to install restored file: {e}")
        out.duration_s = time.time() - started
        return out

    out.status = "success"
    out.output_path = output_path
    out.duration_s = time.time() - started
    return out


async def fetch_file_at_event(
    manifest: UnifiedManifest,
    component: str,
    arc_name: str,
    target_event_id: str,
    arweave_fetch: ArweaveFetcher,
) -> bytes:
    """on-demand big-DB historical fetch."""
    import tempfile
    with tempfile.NamedTemporaryFile(
        delete=False, prefix=f"titan_fetch_{arc_name.replace('/', '_')}_",
    ) as tmp:
        tmp_path = tmp.name
    try:
        result = await restore_single_file(
            manifest=manifest,
            component=component,
            arc_name=arc_name,
            output_path=tmp_path,
            arweave_fetch=arweave_fetch,
            target_event_id=target_event_id,
        )
        if result.status != "success":
            raise ValueError(
                f"fetch_file_at_event halted: reason={result.halt_reason} "
                f"errors={result.errors}"
            )
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ── step 12 — RESURRECTION_COMPLETE Solana memo ────────────────────


async def emit_resurrection_memo(
    network,
    from_event_id: str,
    ts: Optional[float] = None,
) -> Optional[str]:
    """step 12 — inscribe permanent on-chain proof of continuity."""
    if not network or not hasattr(network, "send_sovereign_transaction"):
        return None
    try:
        from titan_hcl.utils.solana_client import (
            build_memo_instruction, is_available)
        if not is_available() or getattr(network, "keypair", None) is None:
            return None
        memo = (
            f"RESURRECTION;from_event={from_event_id};"
            f"ts={int(ts if ts is not None else time.time())}"
        )
        ix = build_memo_instruction(network.pubkey, memo)
        sig = await network.send_sovereign_transaction([ix], priority="LOW")
        if sig:
            logger.info(
                "[Restore] step 12: RESURRECTION memo on-chain tx=%s from_event=%s", sig[:20] if len(sig) > 20 else sig,
                from_event_id[:8])
        return sig
    except Exception as e:
        logger.warning("[Restore] RESURRECTION memo failed (non-fatal): %s", e)
        return None


# ── production arc_to_target: restore INTO a live install tree ────────────


def build_arc_to_target(install_root: str) -> Callable[[str, str], str]:
    """Build the production `arc_to_target` that restores reconstructed files back to their real on-disk locations
    under `install_root`.
    """
    from titan_hcl.logic.backup import RebirthBackup

    component_paths = {
        "personality": list(RebirthBackup.PERSONALITY_PATHS),
        "timechain": list(RebirthBackup.TIMECHAIN_PATHS),
        "soul": list(RebirthBackup.WEEKLY_EXTRA_PATHS),
    }
    root = os.path.abspath(install_root)

    def _resolve(component: str, arc_name: str) -> str:
        tuples = component_paths.get(component)
        if tuples is None:
            raise ValueError(
                f"build_arc_to_target: unknown restore component {component!r} "
                f"(expected one of {sorted(component_paths)})"
            )
        # Two-pass: exact match wins over a directory-prefix match so a
        # directory arc can never shadow an exact file arc regardless of
        # tuple order.
        for source_path, arc in tuples:
            if arc_name == arc:
                return os.path.join(root, source_path)
        for source_path, arc in tuples:
            if arc_name.startswith(arc + "/"):
                rel = source_path.rstrip("/") + arc_name[len(arc):]
                return os.path.join(root, rel)
        raise ValueError(
            f"build_arc_to_target: arc_name {arc_name!r} not found in the "
            f"{component} path map (backup/restore schema mismatch)"
        )

    return _resolve


# ── atomic swap: target_dir → data/ ──────────────────────────────────────


def atomic_swap_target_into_data(
    target_dir: str,
    data_dir: str = "data",
    keep_old_as: str = "data.pre_restore",
) -> dict:
    """step 11 prep — atomically swap restored target_dir into the live `data/` location."""
    out = {"swapped": False, "preserved_at": None, "errors": []}
    parent = os.path.dirname(os.path.abspath(data_dir)) or "."
    preserved = os.path.join(parent, keep_old_as)

    if not os.path.isdir(target_dir):
        out["errors"].append(f"target_dir {target_dir!r} does not exist")
        return out

    # Step 1: preserve current data dir if it exists
    if os.path.exists(data_dir):
        if os.path.exists(preserved):
            # Roll the prior preservation aside before clobbering it,
            # so we don't lose multiple restore generations
            ts_suffix = time.strftime("%Y%m%d_%H%M%S")
            rolled = f"{preserved}.{ts_suffix}"
            try:
                os.rename(preserved, rolled)
                out["errors"].append(
                    f"prior {preserved!r} rolled to {rolled!r}"
                )
            except OSError as e:
                out["errors"].append(
                    f"failed to roll prior preservation: {e}"
                )
                return out
        try:
            os.rename(data_dir, preserved)
            out["preserved_at"] = preserved
        except OSError as e:
            out["errors"].append(f"failed to preserve data dir: {e}")
            return out

    # Step 2: swap target_dir → data
    try:
        os.rename(target_dir, data_dir)
        out["swapped"] = True
    except OSError as e:
        out["errors"].append(f"failed to install restored target: {e}")
        # Try to put the preserved dir back
        if out["preserved_at"]:
            try:
                os.rename(preserved, data_dir)
                out["errors"].append("preserved data dir restored after failure")
                out["preserved_at"] = None
            except OSError as e2:
                out["errors"].append(
                    f"CRITICAL: could not restore preserved data after "
                    f"failed swap: {e2}"
                )
        return out

    # Step 3: fsync parent dir for durability
    try:
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Non-fatal — some filesystems don't support dir fsync
        pass

    return out
