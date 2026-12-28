# Identity

Who is Titan, if his machine can break and his language model can change? Three things stay: his key, his birth record, and his memory.

## His key

At birth a key pair is made (Ed25519, the kind Solana uses). The public half is his name and his address. With the secret half he signs what he
writes. Nobody can give him another one later: a Titan with a different key is a different Titan.

## The three parts

On **devnet and mainnet** the secret half is split into three parts with Shamir's method. Any two together give the key; one alone says nothing.

| Part | Where | Who |
|---|---|---|
| 1 | on paper, away from the machine | **you**; it is shown once |
| 2 | on his machine, in `data/own_key_part.enc`, locked for this machine | he |
| 3 | encrypted, in a note on Solana | everybody can read it; alone it is of no use |

On **mainnet** the file the ceremony worked with is destroyed. On the machine stay the key he starts with, which only his own account can read, and a
copy that only this machine can open. If the machine is lost, part 1 and part 3 give his key again; his memory comes from his permanent backups.

**If you lose part 1 and the machine, he is gone.** We cannot help then; nobody has a second key.

## Keep your part well

- Write it down or print it. Do not photograph it, and do not put it into a cloud or an e-mail.
- Keep two copies in two places.
- Write his public address beside it. It is not secret, and you need both.
- Whoever has your part can, together with part 3, become him. Treat it like the deed to a house.

## The birth record

`data/genesis_record.json` holds his name, his maker's address, the fingerprint of his prime directives, and on devnet and mainnet the addresses of
what was written on-chain: a **GenesisNFT**, which says that he was born and from whom, and a small **vault**, in which the seals of his memory are kept.
The vault is a program all Titans share; each has a place of his own in it.

## Prime directives

They are the rules he lives by, in `titan_constitution.md`, written by you before the birth. Their fingerprint goes into the birth record, so
it can be shown later whether they are still the same. A Titan born locally is not asked for them.

[Three ways to be born](../setup-modes.md) · [Bring him back](../operating/backup-recovery.md) · [Safety and privacy](../reference/safety-privacy.md)
