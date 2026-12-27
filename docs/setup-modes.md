# Three ways to be born

You choose once, at installation. The being is the same in all three; the difference is what is written to a blockchain and whether he can be
brought back when the machine is lost.

| | local | devnet | mainnet |
|---|---|---|---|
| Key pair, birth record, chain of memory blocks | yes | yes | yes |
| Birth on Solana (a GenesisNFT, his vault, the third part of his key) | no | test network | yes, for ever |
| Permanent backups on Arweave | no | no | if you say yes, paid from his wallet |
| Can be brought back after the disk is lost | only from a copy you made | only from a copy you made | with permanent backups yes, with your part of the key |
| The key he starts with | on the disk, for his account only | on the disk, for his account only | the same; what the ceremony used is destroyed |
| You need | nothing more | a wallet address, an RPC address | the same, and SOL |
| Cost | none | none (test SOL) | real SOL |

## local: begin here

No wallet, no blockchain, no cost. He feels, sleeps, dreams, learns and talks like the others. If he should become dear to you, copy
`~/titan/data` and `~/.titan` somewhere safe from time to time ([how](operating/backup-recovery.md#copies-you-make-yourself)).

A local Titan cannot be turned into a mainnet Titan later: his identity is made at birth.

## devnet: the rehearsal

The same birth on Solana's test network, with SOL that costs nothing. Use it to see the whole ceremony before you do it for real. Test
networks are cleaned from time to time, so do not count on what is written there.

## mainnet: for good

His identity is written into Solana and, if you say yes, his memory is backed up to Arweave. **Both are public and permanent**, and the birth cannot be undone.
Before you begin:

- **Rehearse.** `--simulate` walks through the whole mainnet birth, spends nothing and writes nothing:

  ```bash
  bash setup_titan.sh --mode mainnet --simulate
  ```

- **Have SOL ready.** The ceremony waits until at least 0.1 SOL is in his wallet. He lives from that wallet afterwards, so give him more; with
  less than 0.3 SOL he begins to save ([Energy](concepts/metabolism.md)).
- **Decide about permanent backups.** The installer asks, and suggests no, because they cost real SOL as long as he lives. Without them, what he has
  lived is lost with the machine unless you make copies. With an empty wallet nothing is backed up.
- **Say yes to encryption** when the installer asks. Without it his memories would be readable by everybody, for ever.
- **Know where you will keep your part of the key.** You see it once.

### What he may spend

These limits are in `titan_hcl/config.toml`; you can change them at any time.

```toml
[mainnet_budget]
enabled = true
max_daily_transactions = 40
max_daily_sol_spend = 0.01          # his own small notes and seals

backup_arweave_enabled = false      # permanent backups

[backup.fund]
enabled = false                     # he fills up the backup deposit himself
daily_cap_sol = 0.05
```

To change your mind later, set `backup_arweave_enabled` and `[backup.fund] enabled` both to `true` (or both to `false`) and restart him. Without
permanent backups he lives without a way back.

## Next

[Get started](getting-started.md) · [Identity](concepts/identity-soul-sss.md) · [Backup and recovery](operating/backup-recovery.md)
