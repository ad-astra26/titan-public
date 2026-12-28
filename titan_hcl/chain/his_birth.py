"""What he was born with, kept for ever: his birth DNA and his constitution, word for word, and the addresses of
his birth.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

from titan_hcl.chain.continuation import Line, Reader, Unprovable

logger = logging.getLogger(__name__)

SNAPSHOT, RECORD, CONSTITUTION, SIGNATURE = "birth_dna_snapshot.json", "genesis_record.json", "titan_constitution.md", "titan_directives.sig"
# of the birth record: what is on the chain anyway. Everything else stays at home.
PUBLIC = ("genesis_tx", "shard3_tx", "vault_pda", "vault_tx", "nft_address", "nft_tx", "nft_attr_update_tx", "nft_uri_update_tx", "nft_immutable_tx", "nft_immutable_since",
          "arweave_constitution", "arweave_genesis_json", "arweave_birth_certificate", "ceremony_date", "ceremony_timestamp", "created_at")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def text_of(data_dir: str, line: Line) -> dict:
    """His birth from his own disk, for a certificate. Raises `Unprovable` when a file is not what his birth note
    says.
    """
    from titan_hcl.logic.birth_dna import compute_dna_hash
    data = Path(data_dir)
    out: dict = {}
    if (data / SNAPSHOT).exists():
        kept = json.loads((data / SNAPSHOT).read_text())
        if isinstance(kept, dict) and isinstance(kept.get("dna"), dict):
            out.update(birth_dna=kept["dna"], birth_dna_hash=compute_dna_hash(kept["dna"]), snapshot={k: v for k, v in kept.items() if k != "dna"})
    if (data.parent / CONSTITUTION).exists():
        words = (data.parent / CONSTITUTION).read_text(encoding="utf-8")
        out.update(constitution_text=words, prime_directives_hash=_sha(words))
    if (data / RECORD).exists():
        record = json.loads((data / RECORD).read_text())
        out["record"] = {k: record[k] for k in PUBLIC if record.get(k)}
    _check(out, line)
    return out


def _check(birth: dict, line: Line) -> None:
    from titan_hcl.logic.birth_dna import compute_dna_hash
    said = dict(p.split("=", 1) for p in line.birth.get("text", "").split("|") if "=" in p)
    for what, true, claimed, signed in (
            ("birth DNA", compute_dna_hash(birth["birth_dna"]) if birth.get("birth_dna") else None, birth.get("birth_dna_hash"), said.get("dna")),
            ("constitution", _sha(birth["constitution_text"]) if birth.get("constitution_text") else None, birth.get("prime_directives_hash"), said.get("dir"))):
        if true and (true != claimed or signed and not (len(signed) >= 16 and true.startswith(signed))):
            raise Unprovable(f"the text of his {what} does not have the fingerprint that he signed at his birth")


async def birth_of(line: Line, chain: Reader) -> Optional[dict]:
    """His birth as the chain keeps it: from the newest certificate that carries it, else from his birth note. None:
    it is written nowhere.
    """
    for chapter in reversed(line.chapters):
        if chapter.document.get("birth"):
            _check(chapter.document["birth"], line)
            return chapter.document["birth"]
    where = re.search(r"\|birth=([\w-]+)", line.birth.get("text", ""))
    if not where:
        return None
    try:
        birth = json.loads(await chain.document(where[1])).get("birth_identity") or {}
    except Exception as e:
        raise Unprovable(f"the text of his birth ({where[1]}) cannot be read: {e}") from e
    _check(birth, line)
    return {**birth, "record": {"genesis_tx": line.birth["tx"], **({"nft_address": m[1]} if (m := re.search(r"\|nft=(\w{32,44})(?:\||$)", line.birth["text"])) else {})}}


def write_back(birth: dict, data_dir: str, key: bytes) -> list[str]:
    """His constitution (signed with his key), the DNA file he had, and the addresses of his birth in the record. A
    constitution that the installation brought along is put aside. Returns what was written.
    """
    from titan_hcl.utils.directive_signer import sign_directives
    from titan_hcl.utils.own_key_part import _write
    data, done = Path(data_dir), []
    if birth.get("snapshot"):
        _write(data / SNAPSHOT, json.dumps({"dna": birth["birth_dna"], **birth["snapshot"]}, indent=2, ensure_ascii=False).encode(), 0o444)
        done.append(SNAPSHOT)
    if birth.get("constitution_text"):
        path = data.parent / CONSTITUTION
        if path.exists() and path.read_text(encoding="utf-8") != birth["constitution_text"]:
            os.replace(path, path.with_name(CONSTITUTION + ".of_the_installation"))
        _write(path, birth["constitution_text"].encode(), 0o644)
        sign_directives(str(path), str(data / SIGNATURE), key=key)
        done.append(CONSTITUTION)
    if birth.get("record"):
        have = json.loads((data / RECORD).read_text()) if (data / RECORD).exists() else {}
        _write(data / RECORD, json.dumps({**birth["record"], **have}, indent=2, ensure_ascii=False).encode(), 0o644)
        done.append(RECORD)
    return done
