"""Arweave-plane backup event tarball schema."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tarfile
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

import zstandard

logger = logging.getLogger(__name__)


# Schema version for the embedded __event_metadata.json. Bump only when
# the per-file entry shape changes incompatibly (older readers can't
# decode). Additive fields are fine without bumping.
EVENT_TARBALL_SCHEMA_VERSION = 1

# Reserved member name for the inner metadata index. Must NOT collide
# with any arc_name in the files/ tree.
EVENT_METADATA_MEMBER = "__event_metadata.json"

# All per-file payloads live under this prefix inside the tarball, so the
# metadata member sits alongside cleanly and the file tree is easy to
# inspect with `tar tzf`.
FILES_PREFIX = "files/"

EVENT_TARBALL_ZSTD_LEVEL = 3
EVENT_TARBALL_EXT = ".tar.zst"
GZIP_MAGIC = b"\x1f\x8b"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _detect_compression(head: bytes) -> str:
    """Return 'zstd' | 'gzip' from the first few bytes of a tarball."""
    if len(head) >= 4 and head[:4] == ZSTD_MAGIC:
        return "zstd"
    if len(head) >= 2 and head[:2] == GZIP_MAGIC:
        return "gzip"
    raise ValueError(
        f"unknown tarball magic bytes {head[:4].hex()!r} — expected zstd "
        f"({ZSTD_MAGIC.hex()}) or gzip ({GZIP_MAGIC.hex()})"
    )


@dataclass(frozen=True)
class FileDiffSpec:
    """One file's pack-time specification."""
    arc_name: str
    diff_dict: dict


def _file_meta_from_diff(diff_dict: dict) -> dict:
    """Extract the metadata subset needed at restore time."""
    _SKIP = {"patch_bytes", "patch_path", "patch_owned", "patch_size_bytes"}
    meta = {k: v for k, v in diff_dict.items() if k not in _SKIP}
    # Required fields per all encoders
    for k in ("diff_mode", "merkle_root", "size_bytes", "encoder"):
        if k not in meta:
            raise ValueError(
                f"diff_dict missing required field {k!r} (encoder must populate)"
            )
    return meta


def pack_event_tarball(
    event_id: str,
    event_type: str,
    component: str,
    file_specs: Iterable[FileDiffSpec],
    output_path: str,
    *,
    ts_unix: Optional[float] = None,
    extra_metadata: Optional[dict] = None,
) -> dict:
    """Pack one event's per-file diffs into a gzipped tarball at output_path."""
    if event_type not in ("baseline", "incremental"):
        raise ValueError(
            f"event_type must be 'baseline' or 'incremental', got {event_type!r}"
        )
    if component not in ("personality", "timechain", "soul"):
        raise ValueError(
            f"component must be 'personality', 'timechain', or 'soul', "
            f"got {component!r}"
        )

    parent = os.path.dirname(output_path) or "."
    os.makedirs(parent, exist_ok=True)

    file_specs = list(file_specs)
    # Validate arc_name uniqueness — duplicates would silently overwrite
    # tarball members and corrupt the index.
    seen: set[str] = set()
    for spec in file_specs:
        if not isinstance(spec.arc_name, str) or not spec.arc_name:
            raise ValueError("FileDiffSpec.arc_name must be a non-empty string")
        if spec.arc_name in seen:
            raise ValueError(f"duplicate arc_name {spec.arc_name!r}")
        seen.add(spec.arc_name)

    files_meta = []
    ts = ts_unix if ts_unix is not None else time.time()
    owned_paths_to_cleanup: list[str] = []
    size_race_skips = 0   # files skipped by the encode→pack size-race guard

    def _sha256_path(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    tmp_path = output_path + ".tmp"
    try:
        cctx = zstandard.ZstdCompressor(level=EVENT_TARBALL_ZSTD_LEVEL)
        with open(tmp_path, "wb") as f_out, \
                cctx.stream_writer(f_out, closefd=False) as zst_writer, \
                tarfile.open(fileobj=zst_writer, mode="w|") as tar:  # noqa: async-block — backup cascade runs via loop.run_until_complete on a dedicated sequential worker loop — no concurrent coroutines to starve, not the FastAPI loop
            for spec in file_specs:
                patch_path = spec.diff_dict.get("patch_path")
                if patch_path is not None:
                    if not os.path.exists(patch_path):
                        logger.warning(
                            "[pack_event_tarball] SKIP %s — patch_path "
                            "vanished between encode and pack: %s (rolling-"
                            "retention source not snapshotted by encoder?)",
                            spec.arc_name, patch_path)
                        continue
                    patch_size = spec.diff_dict.get(
                        "patch_size_bytes", os.path.getsize(patch_path)
                    )
                    actual_size = os.path.getsize(patch_path)
                    if actual_size != patch_size:
                        logger.warning(
                            "[pack_event_tarball] SIZE-RACE %s — patch_path=%s "
                            "recorded=%d actual=%d delta=%d owned=%s — SKIPPING "
                            "(re-captured next event)",
                            spec.arc_name, patch_path, patch_size, actual_size,
                            actual_size - patch_size,
                            spec.diff_dict.get("patch_owned"))
                        size_race_skips += 1
                        continue
                    member_name = FILES_PREFIX + spec.arc_name
                    info = tarfile.TarInfo(name=member_name)
                    info.size = patch_size
                    info.mtime = int(ts)
                    info.mode = 0o644
                    with open(patch_path, "rb") as fh:
                        tar.addfile(info, fh)
                    # Compute restore-time verify hash via streaming
                    patch_sha = _sha256_path(patch_path)
                    if spec.diff_dict.get("patch_owned"):
                        owned_paths_to_cleanup.append(patch_path)
                else:
                    # LEGACY PATH (pre-Phase-5 callers / tests): in-memory bytes.
                    patch_bytes = spec.diff_dict.get("patch_bytes", b"")
                    if not isinstance(patch_bytes, (bytes, bytearray)):
                        raise ValueError(
                            f"diff_dict[{spec.arc_name!r}] must have either "
                            f"'patch_path' (Phase 5 streaming) or 'patch_bytes' "
                            f"(legacy); got neither valid"
                        )
                    member_name = FILES_PREFIX + spec.arc_name
                    info = tarfile.TarInfo(name=member_name)
                    info.size = len(patch_bytes)
                    info.mtime = int(ts)
                    info.mode = 0o644
                    tar.addfile(info, io.BytesIO(bytes(patch_bytes)))
                    patch_sha = hashlib.sha256(bytes(patch_bytes)).hexdigest()

                file_meta = _file_meta_from_diff(spec.diff_dict)
                file_meta["arc_name"] = spec.arc_name
                file_meta["member"] = member_name
                file_meta["patch_bytes_sha256"] = patch_sha
                files_meta.append(file_meta)

            # Embedded metadata member — placed LAST so streaming readers
            # see all file members first (helps progress reporting at restore).
            metadata = {
                "schema_version": EVENT_TARBALL_SCHEMA_VERSION,
                "event_id": event_id,
                "event_type": event_type,
                "component": component,
                "ts_unix": ts,
                "files": files_meta,
            }
            if extra_metadata:
                # Merge under a separate key so it can't shadow the
                # canonical fields above.
                metadata["extra"] = dict(extra_metadata)

            metadata_bytes = json.dumps(
                metadata, indent=2, sort_keys=False
            ).encode("utf-8")
            info = tarfile.TarInfo(name=EVENT_METADATA_MEMBER)
            info.size = len(metadata_bytes)
            info.mtime = int(ts)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(metadata_bytes))

        # Compute final hash (post-zstd-compress; this is what Arweave will
        # receive and what the event Merkle commits to).
        h = hashlib.sha256()
        size = 0
        with open(tmp_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
                size += len(chunk)
        tarball_sha256 = h.hexdigest()

        os.replace(tmp_path, output_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        # On failure, still clean up encoder-owned temp paths so we don't
        # leak vcdiff / tail tempfiles. The encoders rely on us doing this
        # because they pass ownership to the caller (patch_owned=True).
        for _p in owned_paths_to_cleanup:
            try:
                os.unlink(_p)
            except OSError:
                pass
        raise

    for _p in owned_paths_to_cleanup:
        try:
            os.unlink(_p)
        except OSError:
            pass

    return {
        "path": output_path,
        "size_bytes": size,
        "tarball_sha256": tarball_sha256,
        "file_count": len(files_meta),                # actually packed
        "files_requested": len(file_specs),           # what caller asked for
        "files_skipped_vanished": (
            len(file_specs) - len(files_meta) - size_race_skips
        ),
        "files_skipped_size_race": size_race_skips,  # SKIP'd by the encode→pack size-race guard
        "packed_arc_names": [m["arc_name"] for m in files_meta],
    }


@dataclass
class UnpackedEvent:
    """Parsed event metadata + a streaming accessor for per-file patch bytes."""
    event_id: str
    event_type: str
    component: str
    ts_unix: float
    files: list[dict]
    extra: dict
    schema_version: int
    _tar: tarfile.TarFile
    _temp_decompressed_path: Optional[str] = field(default=None)

    def __enter__(self) -> "UnpackedEvent":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._tar.close()
        except Exception:
            pass
        if self._temp_decompressed_path:
            try:
                os.unlink(self._temp_decompressed_path)
            except OSError:
                pass
            self._temp_decompressed_path = None

    def get_patch_bytes(self, arc_name: str, verify_hash: bool = True) -> bytes:
        """Return the raw patch_bytes for one file in this event tarball."""
        meta = next(
            (f for f in self.files if f.get("arc_name") == arc_name), None
        )
        if meta is None:
            raise KeyError(
                f"arc_name {arc_name!r} not in event {self.event_id} files index"
            )
        member_name = meta["member"]
        try:
            member = self._tar.getmember(member_name)
        except KeyError:
            raise KeyError(
                f"tarball member {member_name!r} missing for arc_name "
                f"{arc_name!r} in event {self.event_id}"
            )
        f = self._tar.extractfile(member)
        if f is None:
            raise ValueError(
                f"tarball member {member_name!r} is not a regular file "
                f"(corrupt tarball?)"
            )
        data = f.read()
        expected_hash = meta.get("patch_bytes_sha256")
        if expected_hash:
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected_hash:
                msg = (
                    f"patch_bytes sha256 mismatch for {arc_name!r}: "
                    f"expected {expected_hash}, got {actual} (tarball corruption)"
                )
                if verify_hash:
                    raise ValueError(msg)
                # arc-verified caller (sovereign restore): the on-chain arc has
                # already authenticated every byte of this tarball, so the bytes
                # are genuine; the per-file hash is stale (pre-ed5f4d0c pack race).
                logger.warning(
                    "[event_tarball] %s — proceeding: tarball already "
                    "on-chain-arc-verified; per-file hash is advisory.", msg)
        return data

    def stream_member_to(self, arc_name: str, output_path: str,
                         verify_hash: bool = True,
                         chunk_size: int = 1 << 20) -> int:
        """Stream a tarball member's bytes directly to `output_path` in chunks, hashing on the fly — NEVER materializing
        the (possibly multi-GB) member in a Python `bytes` object. Returns bytes written.
        """
        meta = next(
            (f for f in self.files if f.get("arc_name") == arc_name), None
        )
        if meta is None:
            raise KeyError(
                f"arc_name {arc_name!r} not in event {self.event_id} files index"
            )
        member_name = meta["member"]
        try:
            member = self._tar.getmember(member_name)
        except KeyError:
            raise KeyError(
                f"tarball member {member_name!r} missing for arc_name "
                f"{arc_name!r} in event {self.event_id}"
            )
        f = self._tar.extractfile(member)
        if f is None:
            raise ValueError(
                f"tarball member {member_name!r} is not a regular file "
                f"(corrupt tarball?)"
            )
        h = hashlib.sha256()
        written = 0
        parent = os.path.dirname(output_path) or "."
        os.makedirs(parent, exist_ok=True)
        with open(output_path, "wb") as dst:
            while True:
                buf = f.read(chunk_size)
                if not buf:
                    break
                dst.write(buf)
                h.update(buf)
                written += len(buf)
        expected_hash = meta.get("patch_bytes_sha256")
        if expected_hash:
            actual = h.hexdigest()
            if actual != expected_hash:
                msg = (
                    f"patch_bytes sha256 mismatch for {arc_name!r}: "
                    f"expected {expected_hash}, got {actual} (tarball corruption)"
                )
                if verify_hash:
                    try:
                        os.unlink(output_path)
                    except OSError:
                        pass
                    raise ValueError(msg)
                logger.warning(
                    "[event_tarball] %s — proceeding: tarball already "
                    "on-chain-arc-verified; per-file hash is advisory.", msg)
        return written

    def diff_dict_for(self, arc_name: str, verify_hash: bool = True) -> dict:
        """Reconstruct the diff_dict for `arc_name` (metadata + patch_bytes)."""
        meta = next(
            (f for f in self.files if f.get("arc_name") == arc_name), None
        )
        if meta is None:
            raise KeyError(
                f"arc_name {arc_name!r} not in event {self.event_id} files index"
            )
        d = {k: v for k, v in meta.items()
             if k not in ("arc_name", "member", "patch_bytes_sha256")}
        d["patch_bytes"] = self.get_patch_bytes(arc_name, verify_hash=verify_hash)
        return d


def unpack_event_tarball(source: str | bytes) -> UnpackedEvent:
    """Open a packed event tarball for streaming access."""
    temp_decompressed_path: Optional[str] = None
    if isinstance(source, (bytes, bytearray)):
        head = bytes(source[:4])
        comp = _detect_compression(head)
        if comp == "zstd":
            # Streaming writer doesn't embed content-size in the frame
            # header, so dctx.decompress(blob) raises "could not determine
            # content size". Use stream_reader to decode without that hint.
            dctx = zstandard.ZstdDecompressor()
            decomp_buf = io.BytesIO()
            with dctx.stream_reader(io.BytesIO(bytes(source))) as reader:
                while True:
                    chunk = reader.read(1 << 20)
                    if not chunk:
                        break
                    decomp_buf.write(chunk)
            decomp_buf.seek(0)
            tar = tarfile.open(fileobj=decomp_buf, mode="r:")
        else:  # gzip
            tar = tarfile.open(fileobj=io.BytesIO(bytes(source)), mode="r:gz")
    elif isinstance(source, str):
        with open(source, "rb") as f_head:
            head = f_head.read(4)
        comp = _detect_compression(head)
        if comp == "zstd":
            temp_decompressed_path = source + ".decomp.tmp"
            dctx = zstandard.ZstdDecompressor()
            with open(source, "rb") as f_in, open(
                    temp_decompressed_path, "wb") as f_out:
                dctx.copy_stream(f_in, f_out)
            tar = tarfile.open(temp_decompressed_path, mode="r:")
        else:  # gzip — native tarfile seek support
            tar = tarfile.open(source, mode="r:gz")
    else:
        raise TypeError(
            f"source must be str (path) or bytes, got {type(source).__name__}"
        )

    def _cleanup_on_error() -> None:
        try:
            tar.close()
        except Exception:
            pass
        if temp_decompressed_path:
            try:
                os.unlink(temp_decompressed_path)
            except OSError:
                pass

    try:
        try:
            member = tar.getmember(EVENT_METADATA_MEMBER)
        except KeyError:
            raise ValueError(
                f"event tarball missing {EVENT_METADATA_MEMBER!r} — not a "
                f"valid backup_event_tarball"
            )
        f = tar.extractfile(member)
        if f is None:
            raise ValueError(
                f"event tarball {EVENT_METADATA_MEMBER!r} is not a regular file"
            )
        try:
            metadata = json.loads(f.read().decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ValueError(
                f"event tarball {EVENT_METADATA_MEMBER!r} is not valid JSON: {e}"
            ) from None
    except Exception:
        _cleanup_on_error()
        raise

    schema = metadata.get("schema_version")
    if schema != EVENT_TARBALL_SCHEMA_VERSION:
        _cleanup_on_error()
        raise ValueError(
            f"event tarball schema_version {schema!r} unknown "
            f"(supported: {EVENT_TARBALL_SCHEMA_VERSION})"
        )
    for k in ("event_id", "event_type", "component", "files"):
        if k not in metadata:
            _cleanup_on_error()
            raise ValueError(
                f"event tarball metadata missing required field {k!r}"
            )
    if not isinstance(metadata["files"], list):
        _cleanup_on_error()
        raise ValueError("event tarball metadata.files must be a list")

    return UnpackedEvent(
        event_id=metadata["event_id"],
        event_type=metadata["event_type"],
        component=metadata["component"],
        ts_unix=float(metadata.get("ts_unix", 0.0)),
        files=list(metadata["files"]),
        extra=dict(metadata.get("extra", {})),
        schema_version=schema,
        _tar=tar,
        _temp_decompressed_path=temp_decompressed_path,
    )
