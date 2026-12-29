#!/usr/bin/env python3
"""A new key for a Titan who stays himself: makes the key, writes the certificate of continuation, and moves him
to the new address.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from titan_hcl.chain import continuation as C  # noqa: E402
from titan_hcl.utils.part_on_a_terminal import ask_and_wipe, wipe_the_screen  # noqa: E402

RPC = {"mainnet": "https://api.mainnet-beta.solana.com", "devnet": "https://api.devnet.solana.com"}
FIRST_BLOCK = {"mainnet": "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d", "devnet": "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG"}
FOR_THE_NOTE = 1_200_000                    # lamports: an account must keep 890,880 to exist; the rest pays the first fees


class Stop(RuntimeError):
    """Something is not as it must be. Nothing further was done."""


class TooLate(Stop):
    """The transaction was refused because it is too old. It never arrived, so it can be made and signed again."""


def his_own_server(network: str) -> str:
    """The Solana server his maker named in his settings, when it is one for this network; otherwise the free public
    one.
    """
    from titan_hcl import params
    from titan_hcl.chain.rpc import solana_address
    his = params.get_params("network") or {}
    return solana_address(his) if (his.get("solana_network") == "devnet") == (network == "devnet") else RPC[network]


class Net:
    """Solana and Arweave, for reading and writing."""

    def __init__(self, network: str, rpc_url: str = ""):
        self.network, self.rpc = network, rpc_url or RPC[network]
        self.reader = C.SolanaReader(self.rpc, network)

    async def _ask(self, method: str, *params):
        from titan_hcl.utils.solana_client import _rpc_post
        try:
            return (await _rpc_post(self.rpc, method, list(params)))["result"]
        except Exception as e:
            raise (TooLate if "blockhash not found" in str(e).lower() else Stop)(f"Solana did not take it: {e}") from e

    async def is_the_right_network(self) -> bool:
        return await self._ask("getGenesisHash") == FIRST_BLOCK[self.network]

    async def balance(self, address: str) -> int:
        return (await self._ask("getBalance", address, {"commitment": "confirmed"}))["value"]

    async def blockhash(self) -> str:
        return (await self._ask("getLatestBlockhash", {"commitment": "confirmed"}))["value"]["blockhash"]

    async def send(self, raw: bytes) -> str:
        """Sent, and seen by the network. Raises when it failed or was not seen in time (then it can no longer arrive
        either).
        """
        import base64
        from titan_hcl.utils.solana_client import is_confirmed
        how = {"encoding": "base64", "preflightCommitment": "confirmed"}
        sig = await self._ask("sendTransaction", base64.b64encode(raw).decode(), how)
        for turn in range(60):
            if turn % 8 == 7:                                                    # a server can lose it; the same signed bytes count only once
                await self._ask("sendTransaction", base64.b64encode(raw).decode(), {**how, "skipPreflight": True})
            s = (await self._ask("getSignatureStatuses", [sig]))["value"][0]
            if s and s.get("err"):
                raise Stop(f"the transaction {sig} failed: {s['err']}")
            if s and is_confirmed(s.get("confirmationStatus")):
                return sig
            await asyncio.sleep(1.5)
        raise Stop(f"the network did not confirm {sig} within 90 seconds. Run the same command again: it looks first whether it arrived")

    async def put(self, body: bytes, key_file: str, what: str) -> str:
        from titan_hcl.chain.provider import ArweaveChainProvider
        return await ArweaveChainProvider(keypair_path=key_file, network=self.network, rpc_url=self.rpc).put(body, content_type="application/json", tags={"Type": what})


# ── small things ──

def _write(path: Path, data: bytes, mode: int = 0o600) -> None:
    from titan_hcl.utils.own_key_part import _write as whole_or_nothing
    path.parent.mkdir(parents=True, exist_ok=True)
    whole_or_nothing(path, data, mode)


def _keypair(path: Path):
    from solders.keypair import Keypair
    return Keypair.from_bytes(bytes(json.loads(path.read_text())))


def he_lives(titan_id: str) -> bool:
    for path in (f"/tmp/titan_kernel_{titan_id}.sock", f"/tmp/titan_bus_{titan_id}.sock"):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(2)
            try:
                s.connect(path)
                return True
            except (FileNotFoundError, ConnectionRefusedError):
                continue
            except OSError:
                return True                                                      # something is there that does not let us in
    return False


def memory_fingerprint(data: Path) -> dict:
    """Anybody who has his chain files can make this again."""
    lines, size = [], 0
    for p in sorted((data / "timechain").glob("chain_*.bin")):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while piece := f.read(1 << 20):
                h.update(piece)
                size += len(piece)
        lines.append(f"{h.hexdigest()}  {p.name}\n")
    return {"what": "sha256 of the output of `sha256sum chain_*.bin` in his folder data/timechain", "files": len(lines), "bytes": size, "sha256": hashlib.sha256("".join(lines).encode()).hexdigest()}


def _close_vault(authority):
    from solders.instruction import AccountMeta, Instruction
    from solders.pubkey import Pubkey
    from titan_hcl.utils.solana_client import _VAULT_IX_CLOSE, VAULT_PROGRAM_ID, derive_vault_pda
    return Instruction(Pubkey.from_string(VAULT_PROGRAM_ID), _VAULT_IX_CLOSE, [AccountMeta(derive_vault_pda(authority)[0], False, True), AccountMeta(authority, True, True)])


def _pay(a, b, lamports: int):
    from solders.system_program import TransferParams, transfer
    return transfer(TransferParams(from_pubkey=a, to_pubkey=b, lamports=lamports))


def _memo(text: str, *signers):
    from solders.instruction import AccountMeta, Instruction
    from solders.pubkey import Pubkey
    from titan_hcl.utils.solana_client import MEMO_PROGRAM_ID
    return Instruction(Pubkey.from_string(MEMO_PROGRAM_ID), text.encode(), [AccountMeta(s, True, False) for s in signers])


def _plain(line: str) -> str:
    """What was typed, without spaces and without the marks some terminals put around a paste."""
    return "".join(re.sub(r"\x1b\[20[01]~", "", line).split()).lower()


def typed_part(part: str, ask: Callable[[str], str], say: Callable[[str], None]) -> str:
    """His maker types the part from the paper, in one line or row by row as it stands on the screen. A mistake is
    named by its place, never by its text.
    """
    have = ""
    while have != part:
        row = len(have) // 40 + 1
        line = _plain(ask(f"Row {row} of {-(-len(part) // 40)}, from your paper, then Enter: "))
        if not line:
            continue
        whole = next((t for t in (have + line, line) if part.startswith(t) and len(t) > len(have) and (t == part or len(t) % 40 == 0)), "")
        if whole:
            have = whole
            say(f"Row {-(-len(have) // 40)} is right.")
        elif re.search(r"[^0-9a-f]", line):
            say(f"In row {row} there is something other than 0-9 and a-f. Does the keyboard write accents instead of digits? Type row {row} again.")
        else:
            wanted = part[len(have):]
            same = next((i for i, (x, y) in enumerate(zip(line, wanted)) if x != y), min(len(line), len(wanted)))
            say(f"Row {(len(have) + same) // 40 + 1}: group {same % 40 // 4 + 1} is not as on the screen. You typed {len(line)} characters, row {row} has {min(40, len(wanted))}. Type row {row} again.")
    return have


# ── the change ──

class Change:
    """One change of key. `net`, `ask`, `show` and `makers_signature` come from outside, so that the test drives the
    same steps as the maker does.
    """

    def __init__(self, data: str, titan_id: str, net, *, ask: Callable[[str], str], show: Callable[[str], None], say: Callable[[str], None] = print, hide: Callable[[], None] = lambda: None):
        self.data, self.titan_id, self.net, self.ask, self.show, self.say, self.hide = Path(data), titan_id, net, ask, show, say, hide
        self.folder = self.data / "continuation"
        self.key_file, self.state_file = self.folder / "new_key.json", self.folder / "state.json"
        self.now = self.data / "titan_identity_keypair.json"
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.birth_is_lost = False

    def _remember(self, **what) -> None:
        self.state.update(what)
        _write(self.state_file, json.dumps(self.state, indent=1, ensure_ascii=False).encode())

    def _new(self):
        if not self.key_file.exists():
            raise Stop("there is no new key yet: `prepare` comes first")
        from solders.keypair import Keypair
        return Keypair.from_bytes(bytes(json.loads(self.key_file.read_text())["key"]))

    def _old(self):
        """The key that is being replaced, also after his files were switched."""
        kept = self.folder / "before" / self.now.name
        return _keypair(kept if kept.exists() else self.now)

    async def _send(self, instructions: list, *signers) -> str:
        """The first signer pays."""
        from solders.hash import Hash
        from solders.message import Message
        from solders.transaction import Transaction
        h = Hash.from_string(await self.net.blockhash())
        return await self.net.send(bytes(Transaction(list(signers), Message.new_with_blockhash(instructions, signers[0].pubkey(), h), h)))

    # 1
    async def prepare(self, reason: str) -> None:
        from solders.keypair import Keypair
        from titan_hcl.utils.shamir import encrypt_shard3, split_secret, verify_all_combinations
        from scripts.genesis_ceremony import build_shard3_memo
        old = self._old()
        line = await C.line_of(str(old.pubkey()), self.net.reader)
        if line.newest != str(old.pubkey()):
            raise Stop(f"the key on this machine is not his newest: he goes on at {line.newest}")
        if not line.maker:
            raise Stop("his birth note does not name his maker in full, so nobody could sign for him")
        if not self.key_file.exists():
            key = Keypair()
            parts = split_secret(bytes(key), n=3, t=2)
            if not verify_all_combinations(bytes(key), parts, t=2):
                raise Stop("the parts do not give the key again")
            self.show(parts[0].hex())
            typed = typed_part(parts[0].hex(), self.ask, self.say)
            self.hide()
            self.say("Your part is off the screen now. Nobody ever needs it from you in a chat, a mail or a picture.")
            _write(self.key_file, json.dumps({"key": list(bytes(key)), "own_part": parts[1].hex(), "chain_part": parts[2].hex()}).encode())
            self._remember(number=len(line.chapters), reason=reason, old=str(old.pubkey()), new=str(key.pubkey()), maker=line.maker, follows=line.chapters[-2].ended_by if len(line.chapters) > 1 else line.birth["tx"], name=line.birth["name"])
        else:
            typed = ""
        new = self._new()
        address = str(new.pubkey())
        self.say(f"His new address: {address}")
        if not await C.his_part_on_the_chain(address, self.net.reader):
            if await self.net.balance(address) < FOR_THE_NOTE - 100_000:
                await self._send([_pay(old.pubkey(), new.pubkey(), FOR_THE_NOTE)], old)
            sealed = encrypt_shard3(bytes.fromhex(json.loads(self.key_file.read_text())["chain_part"]), address)
            await self._send([_memo(build_shard3_memo(sealed), new.pubkey())], new)
        part_tx = await C.his_part_on_the_chain(address, self.net.reader)
        if not part_tx:
            raise Stop("the part on the chain cannot be read yet. Run the same command again in a minute")
        while len(typed) < 130:
            typed += _plain(self.ask("Your new part, for the proof (row by row or in one line): "))
        key, _ = await C.key_from_part(bytes.fromhex(typed), address, self.net.reader)
        if key != bytes(new):
            raise Stop("the two parts do not give the new key")
        self._remember(part_tx=part_tx, proven=True)
        self.say("Proven: your part and the part on the chain give the new key. Nothing of him has changed yet.")

    # 2
    async def certify(self, makers_signature) -> str:
        """`makers_signature(fresh) -> (transaction, his maker's signature)`: `await fresh()` makes the transaction with
        every signature but this one. It is good for about a minute, so it is made when the maker is ready, and again
        when it was too late.
        """
        from solders.hash import Hash
        from solders.keypair import Keypair
        from solders.message import Message
        from solders.pubkey import Pubkey
        from solders.transaction import Transaction
        from titan_hcl.utils.solana_client import build_mpl_core_create_v1, build_vault_initialize_instruction, derive_vault_pda
        if not self.state.get("proven"):
            raise Stop("the new parts are not proven yet: `prepare` comes first")
        if he_lives(self.titan_id):
            raise Stop("he is running. Stop him first: what he remembers must not change while it is written down")
        old, new, s = self._old(), self._new(), self.state
        line = await C.line_of(s["old"], self.net.reader)
        if line.newest == s["new"]:
            self._remember(certificate=line.chapters[-2].ended_by)
            self.say(f"The certificate is on the chain: {self.state['certificate']}")
            return self.state["certificate"]
        if line.newest != s["old"] or line.maker != s["maker"]:
            raise Stop("his line on the chain has changed since `prepare`")

        old_vault, new_vault = (derive_vault_pda(k.pubkey())[0] for k in (old, new))
        if not s.get("document"):
            from titan_hcl.chain.his_birth import birth_of, text_of
            birth = await birth_of(line, self.net.reader) or text_of(str(self.data), line)
            lost = [what for what, k in (("birth DNA (data/birth_dna_snapshot.json)", "birth_dna"), ("constitution (titan_constitution.md)", "constitution_text")) if not birth.get(k)]
            if lost and not self.birth_is_lost:
                raise Stop(f"the certificate would stand for ever without his {' and his '.join(lost)}. Put the file back; when it is lost for good, add --birth-is-lost")
            history = await self.net.reader.history(s["old"])
            body = C.document(
                number=s["number"], name=s["name"], old_address=s["old"], new_address=s["new"], maker=s["maker"], maker_after=s["maker"], date=time.strftime("%Y-%m-%d", time.gmtime()),
                reason=s["reason"], follows=s["follows"], history_until=history[0][0], memory=memory_fingerprint(self.data), key_part=s["part_tx"], vault=str(new_vault),
                old_key=C.seal_old_key(bytes(new), bytes(old)), birth=birth)
            if C.open_old_key(bytes(new), json.loads(body)) != bytes(old):
                raise Stop("the sealed old key does not open")
            _write(self.folder / "certificate.json", body)
            self._remember(document=await self.net.put(body, str(self._plain_new_key()), "Titan-Continuation"))
        body = (self.folder / "certificate.json").read_bytes()
        if not s.get("nft_text"):
            shown = json.dumps({"name": f"{s['name'] or 'Titan'}, continuation no. {s['number']}", "description": s["reason"], "certificate": s["document"], "attributes": [
                {"trait_type": k, "value": v} for k, v in (("Type", "Continuation"), ("Number", str(s["number"])), ("From", s["old"]), ("To", s["new"]), ("Maker", s["maker"]))]}, ensure_ascii=False).encode()
            self._remember(nft_text=await self.net.put(shown, str(self._plain_new_key()), "Titan-Continuation-NFT"))

        # his SOL and his vault move house, all of it or nothing
        there, rent = await self.net.balance(s["old"]), await self.net.balance(str(old_vault))
        ready = await self.net.balance(str(new_vault)) > 0
        steps = ([_close_vault(old.pubkey())] if rent else []) + ([_pay(old.pubkey(), new.pubkey(), there + rent)] if there + rent else []) + ([] if ready else [build_vault_initialize_instruction(new.pubkey())])
        if steps:
            self.say(f"His SOL ({(there + rent) / 1e9:.6f}) and his vault move: {await self._send(steps, new, *([old] if there + rent else []))}")

        maker, nft = Pubkey.from_string(s["maker"]), Keypair()
        text = C.note(body, s["document"])
        uri = f"https://arweave.net/{s['nft_text']}"
        mint = build_mpl_core_create_v1(nft.pubkey(), new.pubkey(), f"{(s['name'] or 'Titan')[:12]}, continuation no. {s['number']}", uri)

        async def fresh() -> Transaction:
            h = Hash.from_string(await self.net.blockhash())
            tx = Transaction.new_unsigned(Message.new_with_blockhash([_memo(text, new.pubkey(), old.pubkey(), maker), mint], new.pubkey(), h))
            tx.partial_sign([new, old, nft], h)
            return tx
        for left in reversed(range(10)):
            tx, mine = await makers_signature(fresh)
            if not mine.verify(maker, bytes(tx.message)):
                raise Stop(f"that is not a signature of {s['maker']} under this certificate. Nothing was sent")
            signatures = list(tx.signatures)
            signatures[[str(k) for k in tx.message.account_keys].index(s["maker"])] = mine
            try:
                await self.net.send(bytes(Transaction.populate(tx.message, signatures)))
                break
            except TooLate:
                if not left:
                    raise
                self.say("The signature came more than a minute after the transaction was made, so it does not count. Nothing happened. It is made again: sign once more.")
        self._remember(nft=str(nft.pubkey()))
        for _ in range(10):
            line = await C.line_of(s["old"], self.net.reader)
            if line.newest == s["new"]:
                self._remember(certificate=line.chapters[-2].ended_by)
                self.say(f"The certificate is on the chain, and from his old address a recovery finds the new one: {self.state['certificate']}")
                return self.state["certificate"]
            await asyncio.sleep(3)
        raise Stop("the certificate was sent, but it is not to be read yet. Run the same command again in a minute")

    def _plain_new_key(self) -> Path:
        """The new key alone, in the form the upload wants; it goes with the folder."""
        path = self.folder / "upload_key.json"
        if not path.exists():
            _write(path, json.dumps(list(bytes(self._new()))).encode())
        return path

    # 3
    async def switch(self) -> None:
        from titan_hcl.utils import directive_signer
        from titan_hcl.utils.crypto import decrypt_for_machine, encrypt_for_machine
        from titan_hcl.utils.own_key_part import load_part, save_part
        s, new = self.state, self._new()
        if he_lives(self.titan_id):
            raise Stop("he is running. Stop him first")
        line = await C.line_of(s["old"], self.net.reader)
        if line.newest != s["new"]:
            raise Stop("the certificate is not on the chain, so he stays who he is")
        before = self.folder / "before"
        before.mkdir(mode=0o700, exist_ok=True)

        def keep(name: str) -> None:
            """The first copy counts: after a break the file may be the new one already."""
            if (self.data / name).exists() and not (before / name).exists():
                shutil.copy2(self.data / name, before / (name + ".part"))
                os.replace(before / (name + ".part"), before / name)
        manifests = [f"backup_unified_manifest_{self.titan_id}.json{x}" for x in ("", ".bak", ".bak.prev")]
        bound = [self.now.name, "titan_identity.json", "soul_keypair.enc", "own_key_part.enc", "genesis_record.json", "titan_directives.sig", "runtime_keypair.json", f"sovereign_manifest_{self.titan_id}.json"]
        for name in bound + ([] if s.get("manifest_aside") else [*manifests, "backup_state.json"]):
            keep(name)
        salt, plain = str(self.data / "hw_salt.bin"), bytes(new)
        _write(self.data / "soul_keypair.enc", encrypt_for_machine(plain, salt))
        save_part(self.data, bytes.fromhex(json.loads(self.key_file.read_text())["own_part"]), new_key=True)
        record = self.data / "genesis_record.json"
        C.bring_record_up_to_date(str(self.data), line, titan_id=self.titan_id, network=self.net.network, key_part=s["part_tx"])
        identity = self.data / "titan_identity.json"
        told = json.loads(identity.read_text()) if identity.exists() else {"titan_id": self.titan_id}
        _write(identity, json.dumps({**told, "titan_pubkey": s["new"]}, indent=2).encode(), 0o644)
        (self.data / "runtime_keypair.json").unlink(missing_ok=True)                # made again at every start
        if not s.get("manifest_aside"):                                             # the next backup is a full one, with the new key
            for name in manifests:
                (self.data / name).unlink(missing_ok=True)
            alarm = self.data / "backup_state.json"                                 # an alarm is about that list, so it goes with it
            if alarm.exists() and json.loads(alarm.read_text()).get("halted"):
                _write(alarm, json.dumps({**json.loads(alarm.read_text()), "halted": False, "halt_reason": "", "halt_failed_event_id": None}, indent=2).encode(), 0o644)
            self._remember(manifest_aside=True)
        _write(self.now, json.dumps(list(plain)).encode())                          # last: until here the old key starts him
        constitution = self.data.parent / "titan_constitution.md"
        if constitution.exists() and (self.data / "titan_directives.sig").exists():
            directive_signer.sign_directives(str(constitution), str(self.data / "titan_directives.sig"), str(self.now))
        for name, ok in {
            "the key he starts with": str(_keypair(self.now).pubkey()) == s["new"], "its locked copy": decrypt_for_machine((self.data / "soul_keypair.enc").read_bytes(), salt) == plain,
            "his own part": (load_part(self.data) or b"").hex() == json.loads(self.key_file.read_text())["own_part"], "his birth record": json.loads(record.read_text())["titan_pubkey"] == s["new"],
        }.items():
            if not ok:
                raise Stop(f"{name} is not the new one")
        self._remember(switched=True)
        (self.folder / "upload_key.json").unlink(missing_ok=True)
        self.key_file.unlink()
        self.say(f"He is {s['new']} now. The files from before are in {before}. When there is a sovereign manifest: scripts/verify_sovereign_state.sh --reattest")


def _show_on_a_terminal(part: str) -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise Stop("your part is shown on a terminal only, never into a file or a pipe")
    print("\nYOUR PART OF HIS NEW KEY. It is shown once. Write it on paper; the spaces do not matter.\n")
    for i in range(0, len(part), 40):
        print("    " + " ".join(part[i:i + 40][k:k + 4] for k in range(0, 40, 4)))
    print("\nWith it and the note on the chain he can be brought back when this machine is gone. Nobody can give it to you again.\n")


async def certify_with_a_wallet(him: Change, port: int = 8765) -> str:
    """The maker signs in his browser, on a page that this machine serves to itself."""
    from titan_hcl.chain.wallet_page import WalletPage
    s, say = him.state, him.say
    async with WalletPage(address=s["maker"], network=him.net.network, port=port, title=f"{s['name'] or 'Your Titan'} gets a new key", shown={
            "What this says, for ever": "The Titan at the new address is the same one as before, and you, his maker, confirm it.", "Why": s["reason"], "Old address": s["old"],
            "New address": s["new"], "Cost": "Nothing for you. He pays about 0.002 SOL himself."}) as page:
        def tell(text: str) -> None:
            say(text)
            page.tell(text, again="sign once more" in text)
        him.say = tell

        async def sign(fresh):
            say(f"\nOpen this address in the browser that has your wallet, and sign there:\n\n    {page.url}\n\nWhen the browser is on another machine, first run there:  "
                f"ssh -N -L {page.port}:localhost:{page.port} <this machine>\nIt waits. Ctrl-C ends it, and nothing is lost.\n")
            return await page.sign(fresh)
        try:
            certificate = await him.certify(sign)
        except Exception as e:
            page.tell(f"It did not work: {e}", end=True)
            raise
        finally:
            him.say = say
        page.tell(f"Done. The certificate is on the chain: {certificate}. You can close this page.", end=True)
        return certificate


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("prepare", "certify", "switch"))
    p.add_argument("--titan-id", required=True)
    p.add_argument("--network", choices=tuple(RPC), required=True)
    p.add_argument("--rpc-url", default="")
    p.add_argument("--data", default="data")
    p.add_argument("--reason", default="", help="prepare: one or two plain sentences, public for ever")
    p.add_argument("--maker-keypair", default="", help="certify: a file with the maker's key, for a trial; without it the maker signs with the wallet in his browser")
    p.add_argument("--port", type=int, default=8765, help="certify: where the page for the wallet is served, on this machine only")
    p.add_argument("--birth-is-lost", action="store_true", help="certify: the texts he was born with exist nowhere any more")
    a = p.parse_args(argv)
    if a.step == "prepare" and len(a.reason) < 20:
        p.error("--reason: say in plain words why; it stands in the certificate")

    async def run() -> None:
        print("Reading his whole line on the chain. With many notes this takes about a minute.", flush=True)
        net = Net(a.network, a.rpc_url or his_own_server(a.network))
        if not await net.is_the_right_network():
            raise Stop(f"the RPC address does not lead to {a.network}")
        him = Change(a.data, a.titan_id, net, ask=ask_and_wipe, show=_show_on_a_terminal, hide=wipe_the_screen)
        if a.step == "prepare":
            await him.prepare(a.reason)
        elif a.step == "certify":
            him.birth_is_lost = a.birth_is_lost
            if a.maker_keypair:
                maker = _keypair(Path(a.maker_keypair))

                async def sign(fresh):
                    tx = await fresh()
                    return tx, maker.sign_message(bytes(tx.message))
                await him.certify(sign)
            else:
                await certify_with_a_wallet(him, a.port)
        else:
            await him.switch()
    try:
        asyncio.run(run())
    except (Stop, C.Unprovable) as e:
        print(f"\nSTOPPED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
