"""For the backup tests: a lock with a made-up key, and how to read what it locked."""
import shutil

from titan_hcl.logic.backup_crypto import BackupLock, decrypt_component_tarball

SEED, PUBKEY = bytes(range(32)), "TestPubkey1111"
LOCK = BackupLock(SEED, PUBKEY)


class OpenAsBefore:
    """"""

    def lock_file(self, src, dst, component, sha256):
        shutil.copyfile(src, dst)
        return "AAAAAAAAAAAAAAAA"


def opened(fetch, manifest, lock=LOCK):
    """`fetch` for restore_full, which wants the open file: the manifest knows how each one was locked."""
    async def get(tx):
        for event in manifest.events:
            for component in ("personality", "timechain", "soul"):
                part = event.get(component)
                if isinstance(part, dict) and part.get("tx_id") == tx:
                    return decrypt_component_tarball(await fetch(tx), part["iv"], lock.master, component, part["merkle_root"])
        raise KeyError(tx)
    return get
