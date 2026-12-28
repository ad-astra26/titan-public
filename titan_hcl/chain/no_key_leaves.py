"""Nothing with a key or a part of a key in it goes to Arweave: what is there stays there for ever, and everybody
can read it.
"""
from __future__ import annotations

import base64
import gzip
import io
import json
import logging
import os
import re
from pathlib import Path
from typing import BinaryIO, Iterator, Optional, Union

logger = logging.getLogger(__name__)

CHUNK, OVERLAP = 4 << 20, 4096
KEY_FILES = ("titan_identity_keypair.json", "runtime_keypair.json")
_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

_NUMBERS = re.compile(rb"(?<![\d.])\d{1,3}+(?:[\s,]++\d{1,3}+(?![\d.])){31,}+")
_HEX = re.compile(rb"(?<![0-9A-Fa-f])(?:[0-9a-f]{128}|[0-9A-F]{128})(?![0-9A-Fa-f])")
_BASE58 = re.compile(rb"(?<![1-9A-HJ-NP-Za-km-z])[1-9A-HJ-NP-Za-km-z]{85,88}(?![1-9A-HJ-NP-Za-km-z])")
# A pattern tried at every byte reads 6 MB a second. A long run of the right letters is found a hundred times faster, and only there the patterns look.
_IS_WORD = bytes(1 if chr(c).isalnum() and c < 128 else 0 for c in range(256))
_IS_NUMBERS = bytes(1 if c in b"0123456789, \t\r\n" else 0 for c in range(256))
_NAMED_PART = re.compile(rb"(?i)shard[_-]?[12][a-z_]*[\"']?\s*[:=]\s*[\"']?[0-9a-z+/=_-]{80}")
_LETTER = (b'"maker_shard"', b'"maker_shard"'.hex().encode(), b'"maker_shard"'.hex().upper().encode())


class KeyMaterialRefused(RuntimeError):
    """A key, or a part of one, was about to become public for ever."""


def base58(data: bytes) -> str:
    n, out = int.from_bytes(data, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = _B58[r] + out
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + out


def _from_base58(text: bytes) -> bytes:
    n = 0
    for c in text.decode():
        n = n * 58 + _B58.index(c)
    return n.to_bytes(66, "big").lstrip(b"\0").rjust(64, b"\0")


def _is_a_key(b: bytes) -> bool:
    if len(b) != 64:
        return False
    from solders.keypair import Keypair
    return bytes(Keypair.from_seed(b[:32]).pubkey()) == b[32:]


def _spellings(secret: bytes) -> set[bytes]:
    out = {secret, secret.hex().encode(), secret.hex().upper().encode(), base58(secret).encode()}
    for before, skip in ((0, 0), (1, 2), (2, 3)):       # where a group of three bytes begins, seen from the secret
        whole = (before + len(secret)) * 8 // 6
        for encode in (base64.b64encode, base64.urlsafe_b64encode):
            out.add(encode(b"\0" * before + secret)[skip:whole])
    return out


def _own_secrets(keypair_path: Optional[str]) -> dict[str, bytes]:
    """name → secret, from the files that exist here. A key file that cannot be read stops the upload: then nobody
    knows what to look for.
    """
    from titan_hcl.params import get_params
    from titan_hcl.utils.own_key_part import OLD_FIELD, RECORD, load_part
    paths = {Path(os.path.expanduser(p)) for p in (keypair_path, (get_params("network") or {}).get("wallet_keypair_path")) if p}
    folders = {Path("data"), *(p.parent for p in paths)}
    found: dict[str, bytes] = {}
    for path in sorted(paths | {f / name for f in folders for name in KEY_FILES}):
        if path.is_file():
            try:
                key = bytes(json.loads(path.read_text()))
            except (OSError, ValueError, TypeError) as e:
                raise KeyMaterialRefused(f"{path} cannot be read ({type(e).__name__}), so nothing can be checked against it") from None
            found[f"the key in {path.name}"] = key[:32]
    for folder in folders:
        part = load_part(folder)
        record = folder / RECORD
        if part is None and record.is_file():
            part = bytes.fromhex(json.loads(record.read_text()).get(OLD_FIELD) or "")
        if part:
            found["his part of the key"] = part[1:]
    return found


def _open(src: Union[bytes, str]) -> BinaryIO:
    f = open(src, "rb") if isinstance(src, str) else io.BytesIO(src)
    magic = f.read(4)
    f.seek(0)
    if magic == b"\x28\xb5\x2f\xfd":
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True, closefd=True)
    return gzip.GzipFile(fileobj=f) if magic[:2] == b"\x1f\x8b" else f


def _pieces(f: BinaryIO) -> Iterator[bytes]:
    """The content in pieces that overlap, so nothing is cut in two unseen."""
    tail = b""
    while piece := f.read(CHUNK):
        yield tail + piece
        tail = (tail + piece)[-OVERLAP:]


def _runs(piece: bytes, kind: bytes, at_least: int) -> Iterator[bytes]:
    """The stretches of at least so many bytes of one kind, with one byte before and after for the patterns."""
    marks, end = piece.translate(kind), 0
    while (start := marks.find(b"\1" * at_least, end)) >= 0:
        end = marks.find(b"\0", start)
        end = len(piece) if end < 0 else end
        yield piece[max(0, start - 1):end + 1]


def _found_in(piece: bytes, own: dict[str, bytes], spelled: list[tuple[str, bytes]]) -> Optional[str]:
    for name, needle in spelled:
        if needle in piece:
            return name
    for run in (m for r in _runs(piece, _IS_NUMBERS, 63) for m in _NUMBERS.finditer(r)):
        numbers = [int(n) for n in re.findall(rb"\d+", run[0])]
        if max(numbers) < 256:
            b = bytes(numbers)
            for name, secret in own.items():
                if secret in b:
                    return name
            if _is_a_key(b):
                return "a whole key"
    for word in _runs(piece, _IS_WORD, 85):
        if any(_is_a_key(bytes.fromhex(m[0].decode())) for m in _HEX.finditer(word)) or any(_is_a_key(_from_base58(m[0])) for m in _BASE58.finditer(word)):
            return "a whole key"
    if any(x in piece for x in _LETTER) or b"shard" in piece.lower() and _NAMED_PART.search(piece):
        return "something that is called a part of a key"
    return None


def refuse_key_material(src: Union[bytes, str], *, keypair_path: Optional[str] = None) -> None:
    """Raise `KeyMaterialRefused` when `src` (bytes, or the path of a file) must not become public. The message never
    shows what was found.
    """
    own = _own_secrets(keypair_path)
    spelled = [(name, s) for name, secret in own.items() for s in _spellings(secret)]
    # base58 is a number, so a longer secret is spelled differently as a whole: with the public half, or with the part's own number
    for name, secret in own.items():
        whole = b"\x02" + secret if name == "his part of the key" else secret + _public_half(secret)
        spelled.append((name, base58(whole).encode()))
    with _open(src) as f:
        for piece in _pieces(f):
            what = _found_in(piece, own, spelled)
            if what:
                where = os.path.basename(src) if isinstance(src, str) else f"{len(src)} bytes"
                logger.critical("[NoKeyLeaves] upload REFUSED: %s contains %s. Nothing was sent.", where, what)
                raise KeyMaterialRefused(f"{where} contains {what}; nothing was sent")


def _public_half(seed: bytes) -> bytes:
    from solders.keypair import Keypair
    return bytes(Keypair.from_seed(seed).pubkey())
