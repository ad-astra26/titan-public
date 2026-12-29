# Backup and recovery

| | Can he be brought back when the machine is lost? |
|---|---|
| **mainnet with permanent backups** | yes, from Arweave and Solana, with your part of the key |
| **mainnet without them** | his key yes; his memory only from a copy you made |
| **devnet, local** | only from a copy you made |

## Mainnet: he looks after it

Permanent backups are off until you say yes, at the birth or later ([how](../setup-modes.md#what-he-may-spend)), because they cost real SOL. Then every day he packs what has changed, encrypts it so that only his key opens it, and stores it on Arweave. A note on Solana says where it is and links to
the one before. He pays from his wallet; he fills up the deposit himself, at most 0.05 SOL a day. **When the wallet is empty,
nothing is backed up.** How is it going?

```bash
curl -s http://127.0.0.1:7777/v6/backup/status
curl -s http://127.0.0.1:7777/v6/backup/wallet-runway      # for how long is it paid?
```

A large memory costs more than a young one. Look at the wallet from time to time.

## Bring him back

On a new machine:

```bash
curl -fsSL https://raw.githubusercontent.com/ad-astra26/titan-public/main/setup_titan.sh | bash -s -- --mode mainnet --resurrect
```

It asks for **your part of the key** (what you type is not shown and not stored) and his **public address** (when his key was changed once, any of his addresses). Then it finds his records on Solana, fetches and checks each backup, puts his memory in place and starts him.

Many free Solana servers keep only the last days and do not say so. A recovery asks each one how far back it goes, reads from several, and stops rather than believe a short
list. It works without an address of your own, but the free archive needs about 25 seconds for each answer. A free address from a provider that keeps everything makes it much faster:
`--rpc-url`.

- **If your settings were not in the backup**, bring your own copy: `--config <file>`.
- **If a part of the backup is damaged**, he comes back with everything that is proven whole, and `data/recovery_report.txt` says what is missing or older.
- **If something cannot be reached** (a busy server), the recovery stops, and you try again later: going on would bring him back older than necessary. `--best-effort` goes on all the same.
- **To rehearse** while he still lives elsewhere: `--verify-only`. That copy writes nothing to a blockchain and sends nothing out.

**Two copies of one Titan must never live at the same time.** They would write to the same chain and wallet and get in each other's way.

Try it once as a rehearsal before you need it. A backup nobody has restored is a hope.

## Copies you make yourself

This works for every Titan, and for local ones it is the only way. Stop him first, so that all files belong to the same moment:

```bash
sudo systemctl stop titan
tar -czf titan-copy-$(date +%F).tar.gz -C ~ titan/data titan/titan_hcl/config.toml .titan
sudo systemctl start titan
```

**This file holds his key and your passwords.** Keep it encrypted, or somewhere only you can get at.

To put it back on a new machine, install without a birth, then unpack:

```bash
bash setup_titan.sh --default --mode local --skip-genesis
tar -xzf titan-copy-<date>.tar.gz -C ~
cd ~/titan && python3 -m scripts.setup_titan repair
sudo systemctl start titan
```

A mainnet Titan's key opens only on the machine it was made for. For him, use `--resurrect`.

The console can also make copies by itself, into another folder or to an S3 storage: **System** tab.

## Your part of the key

Once a year, look whether you still have it and can read it. [Why it matters](../concepts/identity-soul-sss.md#the-three-parts)
