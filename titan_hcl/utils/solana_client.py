"""utils/solana_client.py Solana Primitive Facade for the Titan V2.0 Sovereign Stack."""
import hashlib
import json
import logging
import struct
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SDK Availability Gate
# ---------------------------------------------------------------------------
_SOLANA_AVAILABLE = False

try:
    from solders.pubkey import Pubkey
    from solders.keypair import Keypair
    from solders.instruction import Instruction, AccountMeta
    from solders.transaction import Transaction
    from solders.message import Message

    _SOLANA_AVAILABLE = True
except ImportError:
    Pubkey = None
    Keypair = None
    Instruction = None
    AccountMeta = None
    Transaction = None
    Message = None


def is_available() -> bool:
    """Check if the Solana SDK (solders + solana-py) is installed."""
    return _SOLANA_AVAILABLE


MEMO_PROGRAM_ID = "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr"
# Metaplex Core Program
MPL_CORE_PROGRAM_ID = "CoREENxT6tW1HoK8ypY1SxRMZTcVPm7R94rH4PZNhX7d"
# Solana Compute Budget Program (for priority fees)
COMPUTE_BUDGET_PROGRAM_ID = "ComputeBudget111111111111111111111111111111"
# Solana System Program
SYSTEM_PROGRAM_ID = "11111111111111111111111111111111"

# Titan ZK-Vault Program (deployed on devnet)
# Loaded from config.toml [network].vault_program_id at runtime; this is the fallback.
VAULT_PROGRAM_ID = "52an8WjtfxpkCqZZ1AYFkaDTGb4RyNFFD9VQRVdxcpJw"

# PDA seed for Titan vault accounts — MUST match b"titan_vault" in lib.rs
VAULT_PDA_SEED = b"titan_vault"

LIGHT_SYSTEM_PROGRAM_ID = "SySTEM1eSU2p4BGQfQpimFEWWSC1XDFeun3Nqzz3rT7"
LIGHT_ACCOUNT_COMPRESSION_PROGRAM_ID = "compr6CUsB5m2jS4Y3831ztGSTnDpnKJTKS95d64XVq"
LIGHT_ACCOUNT_COMPRESSION_AUTHORITY = "HwXnGK3tPkkVY6P439H2p68AxpeuWXd5PcrAxFpbmfbA"
LIGHT_REGISTERED_PROGRAM_PDA = "35hkDgaAKwMCaxRz2ocSZ6NaUrtKkyNqU6c4RV3tYJRh"
LIGHT_NOOP_PROGRAM_ID = "noopb9bkMVfRPU8AsbpTUg8AQkHtKwMYZiFUjNRtMmV"
LIGHT_V1_STATE_TREE = "smt2rJAFdyJJupwMKAqTNAJwvjhmiZ4JYGZmbVRw1Ho"
LIGHT_V1_NULLIFIER_QUEUE = "nfq2hgS7NYemXsFaFUCe3EMXSDSfnZnAe27jC6aPP1X"
# CPI-signer PDA seed — MUST match derive_light_cpi_signer!(..) in lib.rs.
LIGHT_CPI_AUTHORITY_SEED = b"cpi_authority"


def derive_light_cpi_authority(program_id_str: str = None) -> Optional["Pubkey"]:
    """Derive the program's Light CPI-authority PDA = PDA([b"cpi_authority"], program_id)."""
    if not _SOLANA_AVAILABLE:
        return None
    try:
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda, _bump = Pubkey.find_program_address([LIGHT_CPI_AUTHORITY_SEED], program_id)
        return pda
    except Exception as e:  # noqa: BLE001
        logger.error("[SolanaClient] Failed to derive Light CPI authority: %s", e)
        return None


def build_light_v1_remaining_accounts(
    program_id_str: str = None,
    state_tree_str: str = None,
) -> Optional[list]:
    """Build the Light Protocol v1 CPI `remaining_accounts` for an OUTPUT-ONLY, addressless compressed-account create
    (compress_memory_batch / append_epoch_snapshot).
    """
    if not _SOLANA_AVAILABLE:
        return None
    try:
        cpi_authority = derive_light_cpi_authority(program_id_str)
        if cpi_authority is None:
            return None
        invoking_program = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        state_tree = Pubkey.from_string(state_tree_str or LIGHT_V1_STATE_TREE)

        def ro(pubkey_str):
            return AccountMeta(
                pubkey=Pubkey.from_string(pubkey_str),
                is_signer=False, is_writable=False,
            )

        return [
            ro(LIGHT_SYSTEM_PROGRAM_ID),                       # 0
            AccountMeta(pubkey=cpi_authority,                  # 1
                        is_signer=False, is_writable=False),
            ro(LIGHT_REGISTERED_PROGRAM_PDA),                  # 2
            ro(LIGHT_NOOP_PROGRAM_ID),                         # 3
            ro(LIGHT_ACCOUNT_COMPRESSION_AUTHORITY),           # 4
            ro(LIGHT_ACCOUNT_COMPRESSION_PROGRAM_ID),          # 5
            AccountMeta(pubkey=invoking_program,               # 6
                        is_signer=False, is_writable=False),
            ro(SYSTEM_PROGRAM_ID),                             # 7
            AccountMeta(pubkey=state_tree,                     # 8 (output_tree_index=0)
                        is_signer=False, is_writable=True),
        ]
    except Exception as e:  # noqa: BLE001
        logger.error("[SolanaClient] Failed to build Light v1 remaining accounts: %s", e)
        return None

# Anchor instruction discriminators (from IDL — SHA256("global:<instruction_name>")[:8])
_VAULT_IX_INITIALIZE = bytes([48, 191, 163, 44, 71, 129, 63, 164])
_VAULT_IX_COMMIT_STATE = bytes([201, 80, 148, 145, 9, 196, 225, 56])
_VAULT_IX_UPDATE_SHADOW = bytes([1, 128, 107, 123, 91, 92, 122, 203])
_VAULT_IX_CLOSE = bytes([141, 103, 17, 126, 72, 75, 29, 29])


# ---------------------------------------------------------------------------
# Primitive Parsers
# ---------------------------------------------------------------------------
def parse_pubkey(pubkey_str: str) -> Optional["Pubkey"]:
    """Parse a Base58 public key string into a Pubkey object."""
    if not _SOLANA_AVAILABLE:
        logger.debug("[SolanaClient] SDK not available — cannot parse pubkey.")
        return None

    try:
        return Pubkey.from_string(pubkey_str)
    except Exception as e:
        logger.error("[SolanaClient] Invalid pubkey '%s': %s", pubkey_str[:20], e)
        return None


_keypair_missing_warned: set = set()


def load_keypair_from_json(path: str) -> Optional["Keypair"]:
    """Load a Solana keypair from a standard [u8; 64] JSON file."""
    if not _SOLANA_AVAILABLE:
        logger.debug("[SolanaClient] SDK not available — cannot load keypair.")
        return None

    resolved = Path(path).resolve()
    if not resolved.exists():
        path_key = str(resolved)
        if path_key not in _keypair_missing_warned:
            logger.warning("[SolanaClient] Keypair file not found: %s "
                           "(further occurrences will be at DEBUG level)", resolved)
            _keypair_missing_warned.add(path_key)
        else:
            logger.debug("[SolanaClient] Keypair file not found: %s", resolved)
        return None

    try:
        with open(resolved, "r") as f:
            key_bytes = json.load(f)
        kp = Keypair.from_bytes(bytes(key_bytes))
        logger.info("[SolanaClient] Loaded keypair: %s", kp.pubkey())
        return kp
    except Exception as e:
        logger.error("[SolanaClient] Failed to load keypair from %s: %s", resolved, e)
        return None


# ---------------------------------------------------------------------------
# Memo Instruction Builder — Single Source of Truth for on-chain inscriptions
# ---------------------------------------------------------------------------
def build_memo_instruction(
    signer_pubkey, memo_text: str,
) -> Optional["Instruction"]:
    """Build a Solana Memo Program V2 instruction."""
    if not _SOLANA_AVAILABLE:
        logger.debug("[SolanaClient] SDK not available — skipping memo instruction.")
        return None

    if signer_pubkey is None:
        logger.error("[SolanaClient] Cannot build memo — no signer pubkey.")
        return None

    try:
        memo_program = Pubkey.from_string(MEMO_PROGRAM_ID)
        return Instruction(
            program_id=memo_program,
            accounts=[
                AccountMeta(
                    pubkey=signer_pubkey,
                    is_signer=True,
                    is_writable=False,
                ),
            ],
            data=memo_text.encode("utf-8"),
        )
    except Exception as e:
        logger.error("[SolanaClient] Failed to build memo instruction: %s", e)
        return None


# ---------------------------------------------------------------------------
# Compute Budget Instruction — Priority Fee Control
# ---------------------------------------------------------------------------
def build_compute_budget_instruction(
    microlamports: int,
) -> Optional["Instruction"]:
    """Build a ComputeBudget SetComputeUnitPrice instruction for priority fees."""
    if not _SOLANA_AVAILABLE:
        return None

    try:
        program_id = Pubkey.from_string(COMPUTE_BUDGET_PROGRAM_ID)
        # SetComputeUnitPrice instruction: discriminator byte 3 + u64 LE price
        data = bytes([3]) + microlamports.to_bytes(8, byteorder="little")
        return Instruction(
            program_id=program_id,
            accounts=[],
            data=data,
        )
    except Exception as e:
        logger.error("[SolanaClient] Failed to build compute budget instruction: %s", e)
        return None


def build_compute_unit_limit_instruction(units: int) -> Optional["Instruction"]:
    """Build a ComputeBudget **SetComputeUnitLimit** instruction (raises the 200k-CU default cap). Discriminator byte
    2 + u32 LE units (max 1,400,000).
    """
    if not _SOLANA_AVAILABLE:
        return None
    try:
        program_id = Pubkey.from_string(COMPUTE_BUDGET_PROGRAM_ID)
        data = bytes([2]) + int(units).to_bytes(4, byteorder="little")
        return Instruction(program_id=program_id, accounts=[], data=data)
    except Exception as e:  # noqa: BLE001
        logger.error("[SolanaClient] Failed to build compute unit limit instruction: %s", e)
        return None


# ---------------------------------------------------------------------------
# Vault Program — PDA Derivation & Instruction Builders
# ---------------------------------------------------------------------------

def derive_vault_pda(
    authority_pubkey, program_id_str: str = None,
) -> Optional[tuple]:
    """Derive the Titan vault PDA address from the authority pubkey."""
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None

    try:
        if isinstance(authority_pubkey, str):
            if not authority_pubkey:
                return None
            authority_pubkey = Pubkey.from_string(authority_pubkey)
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda, bump = Pubkey.find_program_address(
            [VAULT_PDA_SEED, bytes(authority_pubkey)],
            program_id,
        )
        return (pda, bump)
    except Exception as e:
        logger.error("[SolanaClient] Failed to derive vault PDA: %s", e)
        return None


def build_vault_initialize_instruction(
    authority_pubkey, program_id_str: str = None,
) -> Optional["Instruction"]:
    """Build the initialize_vault instruction to create the Titan's vault PDA. Called once after Genesis Ceremony."""
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None

    try:
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda_result = derive_vault_pda(authority_pubkey, program_id_str)
        if pda_result is None:
            return None
        vault_pda, _ = pda_result

        system_program = Pubkey.from_string(SYSTEM_PROGRAM_ID)

        return Instruction(
            program_id=program_id,
            accounts=[
                AccountMeta(pubkey=vault_pda, is_signer=False, is_writable=True),
                AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
                AccountMeta(pubkey=system_program, is_signer=False, is_writable=False),
            ],
            data=_VAULT_IX_INITIALIZE,
        )
    except Exception as e:
        logger.error("[SolanaClient] Failed to build initialize_vault instruction: %s", e)
        return None


def build_vault_commit_instruction(
    authority_pubkey,
    state_root: bytes,
    sovereignty_index: int = 0,
    program_id_str: str = None,
) -> Optional["Instruction"]:
    """Build the commit_state instruction to commit a Merkle state root."""
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None

    if len(state_root) != 32:
        logger.error("[SolanaClient] State root must be exactly 32 bytes, got %d", len(state_root))
        return None

    try:
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda_result = derive_vault_pda(authority_pubkey, program_id_str)
        if pda_result is None:
            return None
        vault_pda, _ = pda_result

        system_program = Pubkey.from_string(SYSTEM_PROGRAM_ID)

        # Instruction data: 8-byte discriminator + 32-byte state_root + 2-byte u16 LE
        data = _VAULT_IX_COMMIT_STATE + state_root + sovereignty_index.to_bytes(2, "little")

        return Instruction(
            program_id=program_id,
            accounts=[
                AccountMeta(pubkey=vault_pda, is_signer=False, is_writable=True),
                AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
                AccountMeta(pubkey=system_program, is_signer=False, is_writable=False),
            ],
            data=data,
        )
    except Exception as e:
        logger.error("[SolanaClient] Failed to build commit_state instruction: %s", e)
        return None


def build_vault_update_shadow_instruction(
    authority_pubkey,
    shadow_url_hash: bytes,
    program_id_str: str = None,
) -> Optional["Instruction"]:
    """Build the update_shadow_hash instruction after a Greater Epoch rebirth."""
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None

    if len(shadow_url_hash) != 32:
        logger.error("[SolanaClient] Shadow URL hash must be 32 bytes, got %d", len(shadow_url_hash))
        return None

    try:
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda_result = derive_vault_pda(authority_pubkey, program_id_str)
        if pda_result is None:
            return None
        vault_pda, _ = pda_result

        system_program = Pubkey.from_string(SYSTEM_PROGRAM_ID)

        data = _VAULT_IX_UPDATE_SHADOW + shadow_url_hash

        return Instruction(
            program_id=program_id,
            accounts=[
                AccountMeta(pubkey=vault_pda, is_signer=False, is_writable=True),
                AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
                AccountMeta(pubkey=system_program, is_signer=False, is_writable=False),
            ],
            data=data,
        )
    except Exception as e:
        logger.error("[SolanaClient] Failed to build update_shadow_hash instruction: %s", e)
        return None


def decode_vault_state(account_data: bytes) -> Optional[dict]:
    """Decode raw on-chain VaultState account data into a dict."""
    if not account_data or len(account_data) < 123:
        return None

    try:
        offset = 8  # Skip Anchor discriminator
        authority = account_data[offset:offset + 32]
        offset += 32
        latest_root = account_data[offset:offset + 32]
        offset += 32
        commit_count = struct.unpack_from("<Q", account_data, offset)[0]
        offset += 8
        last_commit_ts = struct.unpack_from("<q", account_data, offset)[0]
        offset += 8
        sovereignty_index = struct.unpack_from("<H", account_data, offset)[0]
        offset += 2
        shadow_url_hash = account_data[offset:offset + 32]
        offset += 32
        bump = account_data[offset]

        return {
            "authority": authority.hex() if _SOLANA_AVAILABLE else authority.hex(),
            "latest_root": latest_root.hex(),
            "commit_count": commit_count,
            "last_commit_ts": last_commit_ts,
            "sovereignty_index": sovereignty_index,
            "sovereignty_percent": round(sovereignty_index / 100, 2),
            "shadow_url_hash": shadow_url_hash.hex(),
            "bump": bump,
        }
    except Exception as e:
        logger.error("[SolanaClient] Failed to decode VaultState: %s", e)
        return None


# ---------------------------------------------------------------------------
# ZK-State Decoding — Light Protocol Account Data Parser
# ---------------------------------------------------------------------------


def decode_zk_account_data(account_data: bytes) -> dict:
    """Decode raw Light Protocol ZK-compressed account data into the Titan's standardized ZK-Omni-Schema JSON."""
    if not account_data:
        logger.warning("[SolanaClient] Empty account data — nothing to decode.")
        return {}

    try:
        # Skip 8-byte Anchor discriminator
        json_bytes = account_data[8:] if len(account_data) > 8 else account_data

        # Strip trailing null bytes (common in on-chain fixed-size buffers)
        json_bytes = json_bytes.rstrip(b"\x00")

        if not json_bytes:
            logger.warning("[SolanaClient] Account data contains only discriminator/nulls.")
            return {}

        decoded = json.loads(json_bytes.decode("utf-8"))

        # Validate schema version
        schema = decoded.get("schema", "")
        if not schema.startswith("v2.0"):
            logger.warning(
                "[SolanaClient] Unexpected schema version: '%s'. "
                "Expected v2.0-*. Returning raw decoded data.",
                schema,
            )

        return decoded

    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        logger.error("[SolanaClient] Failed to decode ZK account data: %s", e)
        return {}
    except Exception as e:
        logger.error("[SolanaClient] Unexpected error decoding ZK data: %s", e)
        return {}


def encode_zk_account_data(state: dict) -> bytes:
    """Encode a ZK-Omni-Schema dict into bytes for on-chain storage."""
    # Anchor discriminator for TitanState account (first 8 bytes of SHA256("account:TitanState"))
    discriminator = hashlib.sha256(b"account:TitanState").digest()[:8]
    payload = json.dumps(state, sort_keys=True, default=str).encode("utf-8")
    return discriminator + payload


# ---------------------------------------------------------------------------
# Light Protocol — ZK Compression Constants & Builders
# ---------------------------------------------------------------------------

# Light Protocol program IDs (mainnet + devnet)
LIGHT_SYSTEM_PROGRAM_ID = "SySTEM1eSU2p4BGQfQpimFEWWSC1XDFeun3Nqzz3rT7"
LIGHT_REGISTRY_PROGRAM_ID = "Lighton6oQpVkeewmo2mcPTQQp7kYHr4fWpAgJyEmDX"
LIGHT_COMPRESSION_PROGRAM_ID = "compr6CUsB5m2jS4Y3831ztGSTnDpnKJTKS95d64XVq"

# Anchor discriminators for ZK compression instructions (from IDL build)
_VAULT_IX_COMPRESS_MEMORY_BATCH = bytes([105, 76, 210, 140, 189, 129, 57, 135])
_VAULT_IX_APPEND_EPOCH_SNAPSHOT = bytes([213, 217, 65, 120, 202, 70, 5, 131])
# E2 — the running canonical sovereign-state account (SNARK-per-write).
# anchor global discriminators = sha256("global:<name>")[:8] (pattern verified
# vs _VAULT_IX_APPEND_EPOCH_SNAPSHOT).
_VAULT_IX_CREATE_SOVEREIGN_STATE = bytes([223, 34, 252, 254, 61, 152, 166, 36])
_VAULT_IX_UPDATE_SOVEREIGN_STATE = bytes([86, 247, 246, 161, 125, 6, 201, 176])

LIGHT_V1_ADDRESS_TREE = "amt1Ayt45jfbdw5YSo7iz6WZxUmnZsQTYXy82hVwyC2"
LIGHT_V1_ADDRESS_QUEUE = "aq1S9z4reTSQAdgWHGD2zDaS39sjGrAxbR31vxJ2F4F"
# SovereignState canonical address seed prefix — MUST match lib.rs
# create_sovereign_state derive_address seeds.
_SOVEREIGN_STATE_SEED = b"sovereign_state"


def compute_batch_root(memory_hashes: List[bytes]) -> bytes:
    """Compute the Merkle root of a list of memory hashes. Used client-side before building the compress instruction."""
    if not memory_hashes:
        return b"\x00" * 32

    # Start with leaf level
    level = list(memory_hashes)

    while len(level) > 1:
        next_level = []
        for i in range(0, len(level), 2):
            left = level[i]
            if i + 1 < len(level):
                right = level[i + 1]
                combined = hashlib.sha256(left + right).digest()
            else:
                # Odd node promoted without hashing
                combined = left
            next_level.append(combined)
        level = next_level

    return level[0]


def build_compress_memory_batch_instruction(
    authority_pubkey,
    batch_root: bytes,
    node_count: int,
    epoch_id: int,
    sovereignty_score: int,
    proof_bytes: bytes = None,
    merkle_context: dict = None,
    program_id_str: str = None,
    state_tree_str: str = None,
) -> Optional["Instruction"]:
    """Build the complete compress_memory_batch instruction (ZK-compressed write)."""
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None

    if len(batch_root) != 32:
        logger.error("[SolanaClient] batch_root must be 32 bytes, got %d", len(batch_root))
        return None

    try:
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda_result = derive_vault_pda(authority_pubkey, program_id_str)
        if pda_result is None:
            return None
        vault_pda, _ = pda_result

        # Serialize proof: Option<CompressedProof> where CompressedProof = {a:[u8;32], b:[u8;64], c:[u8;32]}
        # Borsh Option: 1 byte (0=None, 1=Some) + data
        if proof_bytes and len(proof_bytes) == 128:
            proof_data = bytes([1]) + proof_bytes
        else:
            proof_data = bytes([0])

        data = (
            _VAULT_IX_COMPRESS_MEMORY_BATCH
            + proof_data
            + batch_root
            + struct.pack("<H", node_count)
            + struct.pack("<Q", epoch_id)
            + struct.pack("<H", sovereignty_score)
            + bytes([0])  # output_tree_index = 0 → the state tree at tree-slot 0
        )

        remaining = build_light_v1_remaining_accounts(program_id_str, state_tree_str)
        if remaining is None:
            logger.error("[SolanaClient] compress_memory_batch: Light remaining accounts unavailable")
            return None

        accounts = [
            AccountMeta(pubkey=vault_pda, is_signer=False, is_writable=False),
            AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
        ] + remaining

        return Instruction(
            program_id=program_id,
            accounts=accounts,
            data=data,
        )
    except Exception as e:
        logger.error("[SolanaClient] Failed to build compress_memory_batch: %s", e)
        return None


def build_append_epoch_snapshot_instruction(
    authority_pubkey,
    state_root: bytes,
    memory_count: int,
    sovereignty_score: int,
    shadow_url_hash: bytes,
    proof_bytes: bytes = None,
    merkle_context: dict = None,
    program_id_str: str = None,
    state_tree_str: str = None,
) -> Optional["Instruction"]:
    """Build the complete append_epoch_snapshot instruction (ZK-compressed write)."""
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None

    if len(state_root) != 32 or len(shadow_url_hash) != 32:
        logger.error("[SolanaClient] state_root and shadow_url_hash must be 32 bytes each.")
        return None

    try:
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda_result = derive_vault_pda(authority_pubkey, program_id_str)
        if pda_result is None:
            return None
        vault_pda, _ = pda_result

        # Serialize proof
        if proof_bytes and len(proof_bytes) == 128:
            proof_data = bytes([1]) + proof_bytes
        else:
            proof_data = bytes([0])

        data = (
            _VAULT_IX_APPEND_EPOCH_SNAPSHOT
            + proof_data
            + state_root
            + struct.pack("<Q", memory_count)
            + struct.pack("<H", sovereignty_score)
            + shadow_url_hash
            + bytes([0])  # output_tree_index = 0 → the state tree at tree-slot 0
        )

        remaining = build_light_v1_remaining_accounts(program_id_str, state_tree_str)
        if remaining is None:
            logger.error("[SolanaClient] append_epoch_snapshot: Light remaining accounts unavailable")
            return None

        accounts = [
            AccountMeta(pubkey=vault_pda, is_signer=False, is_writable=False),
            AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
        ] + remaining

        return Instruction(
            program_id=program_id,
            accounts=accounts,
            data=data,
        )
    except Exception as e:
        logger.error("[SolanaClient] Failed to build append_epoch_snapshot: %s", e)
        return None



def derive_light_v1_address(
    authority_pubkey,
    address_tree_str: str = None,
    program_id_str: str = None,
) -> Optional[bytes]:
    """Compute the Titan's canonical SovereignState compressed-account address — the SAME 32-byte address the program
    derives on-chain via light-sdk v1 `derive_address([b"sovereign_state", authority], address_tree, program_id)`
    (Keccak-based, NOT Poseidon; `light-sdk-types-0.23/address.rs:38-55`).
    """
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None
    try:
        from titan_hcl.utils._keccak import keccak256
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        address_tree = Pubkey.from_string(address_tree_str or LIGHT_V1_ADDRESS_TREE)
        prog_b = bytes(program_id)
        auth_b = bytes(authority_pubkey)
        tree_b = bytes(address_tree)
        # address_seed = keccak(program_id ‖ seed ‖ authority)[0:=0]  (legacy variant, no bump)
        seed = bytearray(keccak256(prog_b + _SOVEREIGN_STATE_SEED + auth_b))
        seed[0] = 0
        # address = keccak(address_tree ‖ address_seed ‖ 0xFF)[0:=0]  (const_array variant w/ bump)
        addr = bytearray(keccak256(tree_b + bytes(seed) + bytes([0xFF])))
        addr[0] = 0
        return bytes(addr)
    except Exception as e:  # noqa: BLE001
        logger.error("[SolanaClient] derive_light_v1_address failed: %s", e)
        return None


def _light_v1_system_accounts(program_id_str: str = None) -> Optional[list]:
    """The 8 canonical Light v1 system accounts (get_light_system_account_metas order) — the shared prefix of every
    v1 CPI remaining-accounts list. Packed (tree/queue/address) accounts are appended by the caller at offset 8.
    """
    if not _SOLANA_AVAILABLE:
        return None
    cpi_authority = derive_light_cpi_authority(program_id_str)
    if cpi_authority is None:
        return None
    invoking_program = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)

    def ro(pubkey_str):
        return AccountMeta(pubkey=Pubkey.from_string(pubkey_str),
                           is_signer=False, is_writable=False)

    return [
        ro(LIGHT_SYSTEM_PROGRAM_ID),                  # 0
        AccountMeta(pubkey=cpi_authority, is_signer=False, is_writable=False),  # 1
        ro(LIGHT_REGISTERED_PROGRAM_PDA),             # 2
        ro(LIGHT_NOOP_PROGRAM_ID),                    # 3
        ro(LIGHT_ACCOUNT_COMPRESSION_AUTHORITY),      # 4
        ro(LIGHT_ACCOUNT_COMPRESSION_PROGRAM_ID),     # 5
        AccountMeta(pubkey=invoking_program, is_signer=False, is_writable=False),  # 6
        ro(SYSTEM_PROGRAM_ID),                        # 7
    ]


def _writable(pubkey_str):
    return AccountMeta(pubkey=Pubkey.from_string(pubkey_str),
                       is_signer=False, is_writable=True)


def build_create_sovereign_state_instruction(
    authority_pubkey,
    *,
    proof_bytes: bytes,
    address_merkle_tree_index: int,
    address_queue_index: int,
    address_root_index: int,
    state_root: bytes,
    memory_count: int,
    sovereignty_score: int,
    shadow_url_hash: bytes,
    output_tree_index: int = 0,
    output_state_tree_str: str = None,
    address_tree_str: str = None,
    address_queue_str: str = None,
    program_id_str: str = None,
) -> Optional["Instruction"]:
    """GENESIS: addressed create with a REQUIRED non-inclusion proof."""
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None
    if not proof_bytes or len(proof_bytes) != 128:
        logger.error("[SolanaClient] create_sovereign_state requires a 128-byte proof")
        return None
    if len(state_root) != 32 or len(shadow_url_hash) != 32:
        logger.error("[SolanaClient] state_root and shadow_url_hash must be 32 bytes each.")
        return None
    try:
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda_result = derive_vault_pda(authority_pubkey, program_id_str)
        if pda_result is None:
            return None
        vault_pda, _ = pda_result

        data = (
            _VAULT_IX_CREATE_SOVEREIGN_STATE
            + bytes([1]) + proof_bytes                       # Option::Some(proof)
            + bytes([address_merkle_tree_index & 0xFF])      # PackedAddressTreeInfo.address_merkle_tree_pubkey_index
            + bytes([address_queue_index & 0xFF])            # .address_queue_pubkey_index
            + struct.pack("<H", address_root_index)          # .root_index
            + bytes([output_tree_index & 0xFF])
            + state_root
            + struct.pack("<Q", memory_count)
            + struct.pack("<H", sovereignty_score)
            + shadow_url_hash
        )

        system = _light_v1_system_accounts(program_id_str)
        if system is None:
            logger.error("[SolanaClient] create_sovereign_state: system accounts unavailable")
            return None
        packed = [
            _writable(output_state_tree_str or LIGHT_V1_STATE_TREE),     # packed idx 0 → remaining[8]
            _writable(address_tree_str or LIGHT_V1_ADDRESS_TREE),        # packed idx 1 → remaining[9]
            _writable(address_queue_str or LIGHT_V1_ADDRESS_QUEUE),      # packed idx 2 → remaining[10]
        ]
        accounts = [
            AccountMeta(pubkey=vault_pda, is_signer=False, is_writable=False),
            AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
        ] + system + packed

        return Instruction(program_id=program_id, accounts=accounts, data=data)
    except Exception as e:  # noqa: BLE001
        logger.error("[SolanaClient] Failed to build create_sovereign_state: %s", e)
        return None


def build_update_sovereign_state_instruction(
    authority_pubkey,
    *,
    proof_bytes: bytes,
    old_state: dict,
    address: bytes,
    leaf_index: int,
    root_index: int,
    prove_by_index: bool = False,
    merkle_tree_index: int = 0,
    queue_index: int = 1,
    output_state_tree_index: int = 0,
    state_root: bytes,
    memory_count: int,
    sovereignty_score: int,
    shadow_url_hash: bytes,
    state_tree_str: str = None,
    nullifier_queue_str: str = None,
    program_id_str: str = None,
) -> Optional["Instruction"]:
    """UPDATE: new_mut consume+recreate with a REQUIRED inclusion proof."""
    if not _SOLANA_AVAILABLE or authority_pubkey is None:
        return None
    if not proof_bytes or len(proof_bytes) != 128:
        logger.error("[SolanaClient] update_sovereign_state requires a 128-byte proof")
        return None
    if len(state_root) != 32 or len(shadow_url_hash) != 32 or len(address) != 32:
        logger.error("[SolanaClient] state_root/shadow_url_hash/address must be 32 bytes each.")
        return None
    try:
        program_id = Pubkey.from_string(program_id_str or VAULT_PROGRAM_ID)
        pda_result = derive_vault_pda(authority_pubkey, program_id_str)
        if pda_result is None:
            return None
        vault_pda, _ = pda_result

        old_blob = _serialize_sovereign_state(old_state)
        if old_blob is None:
            return None

        # CompressedAccountMeta.tree_info = PackedStateTreeInfo (field order!)
        tree_info = (
            struct.pack("<H", root_index)                # root_index: u16
            + bytes([1 if prove_by_index else 0])        # prove_by_index: bool
            + bytes([merkle_tree_index & 0xFF])          # merkle_tree_pubkey_index: u8
            + bytes([queue_index & 0xFF])                # queue_pubkey_index: u8
            + struct.pack("<I", leaf_index)              # leaf_index: u32
        )
        account_meta = tree_info + address + bytes([output_state_tree_index & 0xFF])

        data = (
            _VAULT_IX_UPDATE_SOVEREIGN_STATE
            + bytes([1]) + proof_bytes                   # Option::Some(proof)
            + account_meta
            + old_blob                                   # old_state: SovereignState (122B)
            + state_root
            + struct.pack("<Q", memory_count)
            + struct.pack("<H", sovereignty_score)
            + shadow_url_hash
        )

        system = _light_v1_system_accounts(program_id_str)
        if system is None:
            logger.error("[SolanaClient] update_sovereign_state: system accounts unavailable")
            return None
        packed = [
            _writable(state_tree_str or LIGHT_V1_STATE_TREE),          # packed idx 0 → remaining[8]
            _writable(nullifier_queue_str or LIGHT_V1_NULLIFIER_QUEUE),  # packed idx 1 → remaining[9]
        ]
        accounts = [
            AccountMeta(pubkey=vault_pda, is_signer=False, is_writable=False),
            AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
        ] + system + packed

        return Instruction(program_id=program_id, accounts=accounts, data=data)
    except Exception as e:  # noqa: BLE001
        logger.error("[SolanaClient] Failed to build update_sovereign_state: %s", e)
        return None


def _serialize_sovereign_state(s: dict) -> Optional[bytes]:
    """Borsh-serialize a SovereignState (122B) from a decoded dict (hex strings for the 32-byte fields). Field order
    MUST match lib.rs `SovereignState`.
    """
    try:
        authority = bytes.fromhex(s["authority"]) if isinstance(s["authority"], str) else bytes(s["authority"])
        state_root = bytes.fromhex(s["state_root"]) if isinstance(s["state_root"], str) else bytes(s["state_root"])
        shadow = bytes.fromhex(s["shadow_url_hash"]) if isinstance(s["shadow_url_hash"], str) else bytes(s["shadow_url_hash"])
        if len(authority) != 32 or len(state_root) != 32 or len(shadow) != 32:
            logger.error("[SolanaClient] _serialize_sovereign_state: 32-byte field wrong length")
            return None
        return (
            authority
            + struct.pack("<Q", int(s["epoch_number"]))
            + state_root
            + struct.pack("<Q", int(s["memory_count"]))
            + struct.pack("<H", int(s["sovereignty_score"]))
            + shadow
            + struct.pack("<q", int(s["timestamp"]))
        )
    except Exception as e:  # noqa: BLE001
        logger.error("[SolanaClient] _serialize_sovereign_state failed: %s", e)
        return None


def decode_sovereign_state(data: bytes) -> Optional[dict]:
    """Decode raw SovereignState data from a Photon response (same 122-byte Borsh layout as CompressedEpochSnapshot;
    distinguished on-chain by its own LightDiscriminator). Robust to an 8-byte discriminator prefix is handled by
    the caller trying both offsets.
    """
    if not data or len(data) < 122:
        return None
    try:
        offset = 0
        authority = data[offset:offset + 32]; offset += 32
        epoch_number = struct.unpack_from("<Q", data, offset)[0]; offset += 8
        state_root = data[offset:offset + 32]; offset += 32
        memory_count = struct.unpack_from("<Q", data, offset)[0]; offset += 8
        sovereignty_score = struct.unpack_from("<H", data, offset)[0]; offset += 2
        shadow_url_hash = data[offset:offset + 32]; offset += 32
        timestamp = struct.unpack_from("<q", data, offset)[0]
        return {
            "type": "SovereignState",
            "authority": authority.hex(),
            "epoch_number": epoch_number,
            "state_root": state_root.hex(),
            "memory_count": memory_count,
            "sovereignty_score": sovereignty_score,
            "sovereignty_percent": round(sovereignty_score / 100, 2),
            "shadow_url_hash": shadow_url_hash.hex(),
            "timestamp": timestamp,
        }
    except Exception as e:  # noqa: BLE001
        logger.error("[SolanaClient] Failed to decode SovereignState: %s", e)
        return None


def decode_compressed_memory_batch(data: bytes) -> Optional[dict]:
    """Decode raw CompressedMemoryBatch data from Photon response."""
    if not data or len(data) < 84:
        return None

    try:
        offset = 0
        authority = data[offset:offset + 32]
        offset += 32
        epoch_id = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        timestamp = struct.unpack_from("<q", data, offset)[0]
        offset += 8
        sovereignty_score = struct.unpack_from("<H", data, offset)[0]
        offset += 2
        batch_root = data[offset:offset + 32]
        offset += 32
        node_count = struct.unpack_from("<H", data, offset)[0]

        return {
            "type": "CompressedMemoryBatch",
            "authority": authority.hex(),
            "epoch_id": epoch_id,
            "timestamp": timestamp,
            "sovereignty_score": sovereignty_score,
            "sovereignty_percent": round(sovereignty_score / 100, 2),
            "batch_root": batch_root.hex(),
            "node_count": node_count,
        }
    except Exception as e:
        logger.error("[SolanaClient] Failed to decode CompressedMemoryBatch: %s", e)
        return None


def decode_compressed_epoch_snapshot(data: bytes) -> Optional[dict]:
    """Decode raw CompressedEpochSnapshot data from Photon response."""
    if not data or len(data) < 122:
        return None

    try:
        offset = 0
        authority = data[offset:offset + 32]
        offset += 32
        epoch_number = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        state_root = data[offset:offset + 32]
        offset += 32
        memory_count = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        sovereignty_score = struct.unpack_from("<H", data, offset)[0]
        offset += 2
        shadow_url_hash = data[offset:offset + 32]
        offset += 32
        timestamp = struct.unpack_from("<q", data, offset)[0]

        return {
            "type": "CompressedEpochSnapshot",
            "authority": authority.hex(),
            "epoch_number": epoch_number,
            "state_root": state_root.hex(),
            "memory_count": memory_count,
            "sovereignty_score": sovereignty_score,
            "sovereignty_percent": round(sovereignty_score / 100, 2),
            "shadow_url_hash": shadow_url_hash.hex(),
            "timestamp": timestamp,
        }
    except Exception as e:
        logger.error("[SolanaClient] Failed to decode CompressedEpochSnapshot: %s", e)
        return None



# MPL Core instruction discriminators (enum variant indices)
_MPL_IX_CREATE_V1 = bytes([0])
_MPL_IX_ADD_PLUGIN_V1 = bytes([2])
_MPL_IX_REMOVE_PLUGIN_V1 = bytes([4])
_MPL_IX_UPDATE_PLUGIN_V1 = bytes([6])
_MPL_IX_UPDATE_V1 = bytes([15])

_MPL_PLUGIN_ATTRIBUTES = 6

# SPL Noop Program (optional log wrapper)
SPL_NOOP_PROGRAM_ID = "noopb9bkMVfRPU8AsbpTUg8AQkHtKwMYZiFUjNRtMmV"


def _borsh_string(s: str) -> bytes:
    """Encode a string as Borsh: 4-byte LE length + UTF-8 bytes."""
    encoded = s.encode("utf-8")
    return len(encoded).to_bytes(4, "little") + encoded


def _borsh_option_none() -> bytes:
    """Encode Borsh Option::None."""
    return bytes([0])


def _borsh_option_some(data: bytes) -> bytes:
    """Encode Borsh Option::Some(data)."""
    return bytes([1]) + data


def _borsh_attributes_plugin(attributes: dict) -> bytes:
    """Serialize an Attributes plugin as a PluginAuthorityPair for CreateV1."""
    data = b""

    # Plugin enum variant index (u8): Attributes = 6
    data += bytes([_MPL_PLUGIN_ATTRIBUTES])

    # Attributes data: Vec<Attribute>
    items = list(attributes.items())
    data += len(items).to_bytes(4, "little")
    for key, value in items:
        data += _borsh_string(str(key))
        data += _borsh_string(str(value))

    # Authority: Option<PluginAuthority> — None (defaults to update authority)
    data += _borsh_option_none()

    return data


def build_mpl_core_create_v1(
    asset_pubkey,
    payer_pubkey,
    name: str,
    uri: str,
    owner_pubkey=None,
    collection_pubkey=None,
    attributes: dict = None,
) -> Optional["Instruction"]:
    """Build a Metaplex Core CreateV1 instruction to mint a new NFT asset."""
    if not _SOLANA_AVAILABLE:
        return None

    try:
        program_id = Pubkey.from_string(MPL_CORE_PROGRAM_ID)
        system_program = Pubkey.from_string(SYSTEM_PROGRAM_ID)

        # Build accounts list
        accounts = [
            # 0: asset (signer, writable) — new NFT account
            AccountMeta(pubkey=asset_pubkey, is_signer=True, is_writable=True),
        ]

        # 1: collection (optional, writable if present)
        if collection_pubkey:
            accounts.append(AccountMeta(pubkey=collection_pubkey, is_signer=False, is_writable=True))
        else:
            accounts.append(AccountMeta(pubkey=program_id, is_signer=False, is_writable=False))

        # 2: authority (optional signer) — same as payer for our use case
        accounts.append(AccountMeta(pubkey=payer_pubkey, is_signer=True, is_writable=False))

        # 3: payer (signer, writable)
        accounts.append(AccountMeta(pubkey=payer_pubkey, is_signer=True, is_writable=True))

        # 4: owner (optional) — defaults to payer
        if owner_pubkey and owner_pubkey != payer_pubkey:
            accounts.append(AccountMeta(pubkey=owner_pubkey, is_signer=False, is_writable=False))
        else:
            accounts.append(AccountMeta(pubkey=payer_pubkey, is_signer=False, is_writable=False))

        # 5: updateAuthority (optional) — same as payer
        accounts.append(AccountMeta(pubkey=payer_pubkey, is_signer=False, is_writable=False))

        # 6: systemProgram
        accounts.append(AccountMeta(pubkey=system_program, is_signer=False, is_writable=False))

        # 7: logWrapper (optional — use program ID as sentinel when not using SPL Noop)
        accounts.append(AccountMeta(pubkey=program_id, is_signer=False, is_writable=False))

        # Build instruction data
        data = _MPL_IX_CREATE_V1

        # DataState enum: 0 = AccountState (stored on the asset account itself)
        data += bytes([0])

        # name (Borsh string)
        data += _borsh_string(name)

        # uri (Borsh string)
        data += _borsh_string(uri)

        # plugins: Option<Vec<PluginAuthorityPair>>
        if attributes:
            plugin_data = _borsh_attributes_plugin(attributes)
            # Option::Some + Vec length (1 plugin)
            data += bytes([1])  # Option::Some
            data += (1).to_bytes(4, "little")  # Vec length = 1
            data += plugin_data
        else:
            data += _borsh_option_none()

        return Instruction(
            program_id=program_id,
            accounts=accounts,
            data=data,
        )

    except Exception as e:
        logger.error("[SolanaClient] Failed to build MPL Core CreateV1: %s", e)
        return None


def build_mpl_core_update_v1(
    asset_pubkey,
    authority_pubkey,
    new_name: str = None,
    new_uri: str = None,
    collection_pubkey=None,
    revoke_authority: bool = False,
) -> Optional["Instruction"]:
    """Build a Metaplex Core UpdateV1 instruction to update NFT metadata."""
    if not _SOLANA_AVAILABLE:
        return None

    try:
        program_id = Pubkey.from_string(MPL_CORE_PROGRAM_ID)
        system_program = Pubkey.from_string(SYSTEM_PROGRAM_ID)

        # Account layout matches Metaplex Core UpdateV1:
        #   0: asset, 1: collection?, 2: payer, 3: authority?, 4: systemProgram, 5: logWrapper?
        accounts = [
            # 0: asset (writable)
            AccountMeta(pubkey=asset_pubkey, is_signer=False, is_writable=True),
            # 1: collection (optional — program_id placeholder when absent)
            AccountMeta(
                pubkey=collection_pubkey if collection_pubkey else program_id,
                is_signer=False,
                is_writable=bool(collection_pubkey),
            ),
            # 2: payer (signer, writable)
            AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
            # 3: authority (signer — update authority)
            AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=False),
            # 4: systemProgram
            AccountMeta(pubkey=system_program, is_signer=False, is_writable=False),
            # 5: logWrapper (optional — program_id placeholder)
            AccountMeta(pubkey=program_id, is_signer=False, is_writable=False),
        ]

        # Build instruction data
        data = _MPL_IX_UPDATE_V1

        # new_name: Option<String>
        if new_name is not None:
            data += _borsh_option_some(_borsh_string(new_name))
        else:
            data += _borsh_option_none()

        # new_uri: Option<String>
        if new_uri is not None:
            data += _borsh_option_some(_borsh_string(new_uri))
        else:
            data += _borsh_option_none()

        # new_update_authority: Option<UpdateAuthority>
        # UpdateAuthority enum: 0=None, 1=Address(Pubkey), 2=Collection(Pubkey)
        if revoke_authority:
            # Option::Some(UpdateAuthority::None) — permanently immutable
            data += _borsh_option_some(bytes([0]))
        else:
            data += _borsh_option_none()

        return Instruction(
            program_id=program_id,
            accounts=accounts,
            data=data,
        )

    except Exception as e:
        logger.error("[SolanaClient] Failed to build MPL Core UpdateV1: %s", e)
        return None


def build_mpl_core_update_plugin_v1(
    asset_pubkey,
    authority_pubkey,
    attributes: dict,
    collection_pubkey=None,
) -> Optional["Instruction"]:
    """Build a Metaplex Core UpdatePluginV1 instruction to update on-chain attributes."""
    if not _SOLANA_AVAILABLE:
        return None

    try:
        program_id = Pubkey.from_string(MPL_CORE_PROGRAM_ID)
        system_program = Pubkey.from_string(SYSTEM_PROGRAM_ID)

        # Account layout matches Metaplex Core UpdatePluginV1:
        #   0: asset, 1: collection?, 2: payer, 3: authority?, 4: systemProgram, 5: logWrapper?
        accounts = [
            # 0: asset (writable)
            AccountMeta(pubkey=asset_pubkey, is_signer=False, is_writable=True),
            # 1: collection (optional — program_id placeholder when absent)
            AccountMeta(
                pubkey=collection_pubkey if collection_pubkey else program_id,
                is_signer=False,
                is_writable=bool(collection_pubkey),
            ),
            # 2: payer (signer, writable)
            AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=True),
            # 3: authority (signer — update authority)
            AccountMeta(pubkey=authority_pubkey, is_signer=True, is_writable=False),
            # 4: systemProgram
            AccountMeta(pubkey=system_program, is_signer=False, is_writable=False),
            # 5: logWrapper (optional — program_id placeholder)
            AccountMeta(pubkey=program_id, is_signer=False, is_writable=False),
        ]

        # Build instruction data: discriminator + Plugin (Attributes variant)
        # UpdatePluginV1Args { plugin: Plugin }
        data = _MPL_IX_UPDATE_PLUGIN_V1

        # Plugin enum: Attributes (variant 6) + attribute_list: Vec<Attribute>
        data += bytes([_MPL_PLUGIN_ATTRIBUTES])
        items = list(attributes.items())
        data += len(items).to_bytes(4, "little")
        for key, value in items:
            data += _borsh_string(str(key))
            data += _borsh_string(str(value))

        return Instruction(
            program_id=program_id,
            accounts=accounts,
            data=data,
        )

    except Exception as e:
        logger.error("[SolanaClient] Failed to build MPL Core UpdatePluginV1: %s", e)
        return None


def decode_mpl_core_asset(account_data: bytes) -> Optional[dict]:
    """Decode a Metaplex Core Asset account."""
    if not account_data or len(account_data) < 70:
        return None

    try:
        offset = 0

        # Key (1 byte — should be 1 for AssetV1)
        key = account_data[offset]
        offset += 1
        if key != 1:
            logger.debug("[SolanaClient] Not an AssetV1 account (key=%d)", key)
            return None

        # Owner (32 bytes)
        owner = account_data[offset:offset + 32]
        offset += 32

        # Update Authority (Borsh enum: 0=None, 1=Address(Pubkey), 2=Collection(Pubkey))
        ua_type = account_data[offset]
        offset += 1
        ua_pubkey = None
        if ua_type in (1, 2):
            ua_pubkey = account_data[offset:offset + 32]
            offset += 32

        # Name (Borsh string)
        name_len = struct.unpack_from("<I", account_data, offset)[0]
        offset += 4
        name = account_data[offset:offset + name_len].decode("utf-8")
        offset += name_len

        # URI (Borsh string)
        uri_len = struct.unpack_from("<I", account_data, offset)[0]
        offset += 4
        uri = account_data[offset:offset + uri_len].decode("utf-8")
        offset += uri_len

        from solders.pubkey import Pubkey as _Pk
        result = {
            "key": "AssetV1",
            "owner": str(_Pk.from_bytes(owner)),
            "update_authority_type": ua_type,
            "name": name,
            "uri": uri,
        }
        if ua_pubkey is not None:
            result["update_authority"] = str(_Pk.from_bytes(ua_pubkey))
        return result

    except Exception as e:
        logger.error("[SolanaClient] Failed to decode MPL Core asset: %s", e)
        return None


async def fetch_mpl_core_asset(network_client, asset_pubkey_str: str) -> Optional[dict]:
    """Fetch and decode a Metaplex Core NFT asset from chain."""
    try:
        import httpx

        rpc_urls = getattr(network_client, "rpc_urls", None) or getattr(network_client, "_rpc_urls", None) or []
        rpc_url = rpc_urls[0] if rpc_urls else "https://api.mainnet-beta.solana.com"

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(rpc_url, json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getAccountInfo",
                "params": [asset_pubkey_str, {"encoding": "base64"}],
            })
            result = resp.json().get("result", {})
            value = result.get("value")
            if not value:
                return None

            import base64
            data = base64.b64decode(value["data"][0])

            decoded = decode_mpl_core_asset(data)
            if decoded:
                decoded["address"] = asset_pubkey_str
                decoded["program_owner"] = value.get("owner", "")
            return decoded

    except Exception as e:
        logger.error("[SolanaClient] Failed to fetch MPL Core asset: %s", e)
        return None



# Default public mainnet RPC (read-only, rate-limited). Production callers pass an
# explicit rpc_url (premium endpoint from config) for the full historical walk.
DEFAULT_MAINNET_RPC = "https://api.mainnet-beta.solana.com"

# getSignaturesForAddress hard cap per call (Solana RPC limit).
_SIG_PAGE_LIMIT = 1000


async def _rpc_post(rpc_url: str, method: str, params: list, *, timeout: float = 20.0) -> dict:
    """POST a single JSON-RPC call; return the parsed JSON body."""
    import asyncio
    import httpx

    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    async with httpx.AsyncClient(timeout=timeout) as client:
        # Retry-with-backoff on 429/5xx — a full-history resurrection walk fetches
        # one memo per backup-event signature and free-tier RPCs rate-limit it.
        last = None
        for attempt in range(6):
            resp = await client.post(rpc_url, json=payload)
            if resp.status_code == 429 or resp.status_code >= 500:
                last = resp
                await asyncio.sleep(min(10.0, 0.5 * (2 ** attempt)))  # 0.5,1,2,4,8,10
                continue
            last = resp
            break
    if last.is_error:                    # the host only: the address of a private server holds a credential
        raise RuntimeError(f"{httpx.URL(rpc_url).host} answered {method} with HTTP {last.status_code}")
    body = last.json()
    if isinstance(body, dict) and body.get("error"):
        raise RuntimeError(f"RPC {method} error: {body['error']}")
    return body


def is_confirmed(confirmation_status) -> bool:
    """Is a transaction with this status in the chain for good (confirmed or final)? The status comes in two forms:
    as a value of the `solders` library, or as the word in the server's own answer (`confirmationStatus`).
    Anything else is an error, not a "no".
    """
    from solders.transaction_status import TransactionConfirmationStatus as Status
    if confirmation_status is None:
        return False
    if isinstance(confirmation_status, str):
        confirmation_status = {"processed": Status.Processed, "confirmed": Status.Confirmed, "finalized": Status.Finalized}[confirmation_status]
    if not isinstance(confirmation_status, Status):
        raise TypeError(f"not a confirmation status: {confirmation_status!r}")
    return confirmation_status in (Status.Confirmed, Status.Finalized)


async def get_signatures_for_address(
    pubkey: str,
    *,
    rpc_url: Optional[str] = None,
    limit: Optional[int] = None,
    commitment: str = "confirmed",
) -> List[str]:
    """Return ALL transaction signatures for ``pubkey``, newest → oldest."""
    url = rpc_url or DEFAULT_MAINNET_RPC
    out: List[str] = []
    before: Optional[str] = None
    while True:
        opts: dict = {"limit": _SIG_PAGE_LIMIT, "commitment": commitment}
        if before:
            opts["before"] = before
        body = await _rpc_post(url, "getSignaturesForAddress", [pubkey, opts])
        page = body.get("result") or []
        if not page:
            break
        for entry in page:
            sig = entry.get("signature") if isinstance(entry, dict) else None
            if sig:
                out.append(sig)
                if limit is not None and len(out) >= limit:
                    return out[:limit]
        if len(page) < _SIG_PAGE_LIMIT:
            break  # last page
        before = page[-1].get("signature") if isinstance(page[-1], dict) else None
        if not before:
            break
    return out


def _extract_memo_from_tx(tx: dict) -> Optional[str]:
    """Pull the SPL-Memo text out of a jsonParsed transaction, or None."""
    if not tx:
        return None
    # 1. Parsed instruction stream (top-level + inner).
    msg = (tx.get("transaction") or {}).get("message") or {}
    inst_groups = [msg.get("instructions") or []]
    for inner in (tx.get("meta") or {}).get("innerInstructions") or []:
        inst_groups.append(inner.get("instructions") or [])
    for group in inst_groups:
        for ix in group:
            if not isinstance(ix, dict):
                continue
            prog = ix.get("program")
            prog_id = ix.get("programId")
            if prog == "spl-memo" or prog_id == MEMO_PROGRAM_ID:
                parsed = ix.get("parsed")
                if isinstance(parsed, str):
                    return parsed
                if isinstance(parsed, dict):
                    # some encoders wrap it: {"info": {"memo": "..."}} or similar
                    info = parsed.get("info")
                    if isinstance(info, dict) and isinstance(info.get("memo"), str):
                        return info["memo"]
    # 2. Log-message fallback ("Program log: Memo (len N): <text>").
    for log in (tx.get("meta") or {}).get("logMessages") or []:
        if "Memo (len" in log and "): " in log:
            return log[log.index("): ") + 3:]
    return None


async def get_memo_for_tx(
    sig: str,
    *,
    rpc_url: Optional[str] = None,
) -> Optional[str]:
    """Return the SPL-Memo text of transaction ``sig``, or None if it carries none."""
    url = rpc_url or DEFAULT_MAINNET_RPC
    body = await _rpc_post(
        url, "getTransaction",
        [sig, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0,
               "commitment": "confirmed"}],
    )
    if "result" not in body or body.get("result") is None:
        raise RuntimeError(
            f"getTransaction returned no result for sig={sig!r} — the "
            f"transaction is not available from this RPC node. This is a "
            f"transport failure, NOT a transaction without a memo.")
    return _extract_memo_from_tx(body["result"])
