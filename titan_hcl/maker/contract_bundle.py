"""contract_bundle — disk-only helpers for the contract bundle."""
import hashlib
import json
import os
from typing import Optional


def _default_contracts_dir() -> str:
    """Resolve the canonical contracts directory inside the package."""
    here = os.path.dirname(os.path.abspath(__file__))
    # titan_hcl/maker/contract_bundle.py → titan_hcl/contracts/meta_cognitive/
    return os.path.normpath(
        os.path.join(here, "..", "contracts", "meta_cognitive"))


def compute_bundle_hash_and_names(
    contracts_dir: Optional[str] = None,
) -> tuple[str, list[str]]:
    """Compute the deterministic SHA-256 bundle hash + contract id list."""
    if contracts_dir is None:
        contracts_dir = _default_contracts_dir()
    if not os.path.isdir(contracts_dir):
        return "", []
    json_files = sorted(
        f for f in os.listdir(contracts_dir)
        if f.endswith(".json") and not f.startswith(".")
    )
    if not json_files:
        return "", []
    bundle_hasher = hashlib.sha256()
    names: list[str] = []
    for fname in json_files:
        fpath = os.path.join(contracts_dir, fname)
        try:
            with open(fpath, "rb") as f:
                raw = f.read()
            bundle_hasher.update(fname.encode())
            bundle_hasher.update(b"\x00")
            bundle_hasher.update(raw)
            bundle_hasher.update(b"\x00")
            d = json.loads(raw.decode())
            cname = d.get("contract_id", fname.replace(".json", ""))
            names.append(cname)
        except Exception:
            names.append(fname.replace(".json", ""))
    return bundle_hasher.hexdigest(), names


def is_bundle_verified_on_disk(
    contracts_dir: Optional[str] = None,
) -> bool:
    """Check if .bundle_signature.json exists AND its hash matches the live bundle."""
    if contracts_dir is None:
        contracts_dir = _default_contracts_dir()
    sig_path = os.path.join(contracts_dir, ".bundle_signature.json")
    if not os.path.exists(sig_path):
        return False
    try:
        with open(sig_path) as f:
            sig_meta = json.load(f)
        live_hash, _ = compute_bundle_hash_and_names(contracts_dir)
        return sig_meta.get("bundle_hash") == live_hash
    except Exception:
        return False
