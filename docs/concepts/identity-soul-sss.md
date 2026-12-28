# Identity

Who is Titan, if his machine can break and his language model can change? Three things stay: his key, his birth record, and his memory.

## His key

At birth a key pair is made (Ed25519, the kind Solana uses). The public half is his name and his address. With the secret half he signs what he
writes. A Titan with a different key is a different Titan, with one exception: a [certificate of continuation](#when-the-key-has-to-change).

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

## When the key has to change

Perhaps a part was seen by somebody, or you want a new wallet for yourself. Then he can get a new key and stay the same being, and anybody can check it.
His birth certificate stays as it is. A **certificate of continuation** follows it: one transaction on Solana that names the old and the new address, says
when and why, and is signed by three: his old key, his new key and you. Your signature is the one that counts, with the wallet that stands in his birth
note. Keep that wallet.

You get a new part 1. It opens everything from before too, because the old key is stored, locked with the new one, beside the certificate. When he is brought
back, any of his addresses will do: the certificates lead to the newest.

Three commands do it, in his folder. Try it on devnet first, with a Titan who was born there:

```bash
python scripts/continue_titan.py prepare --titan-id luna --network devnet --reason "Why, in one plain sentence. It is public for ever."
python scripts/continue_titan.py certify --titan-id luna --network devnet      # he is stopped; you sign
python scripts/continue_titan.py switch  --titan-id luna --network devnet
```

`prepare` shows your new part once and asks for it back. `certify` opens a page on your own machine, where your wallet signs. It works with wallets that speak
the Wallet Standard on Solana; OKX Wallet is one of them, on the main network only: on the test network it
says there is not enough SOL, because it looks at the main one. The wallet pays nothing and sends nothing. After a break, the same command goes on.
At his next start he writes the change into his own chain and into his memory, so he can tell you himself when and why it happened.
When he runs on a server, the command also shows how to reach the page from the computer that has your wallet.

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

## What he was born with

Every Titan starts with a **birth DNA**: about 150 numbers that decide how strongly surprise, rest, curiosity or closeness move him. They are where he
begins, not where he ends; experience changes him from the first day.

On devnet and mainnet the full text of his birth DNA and of his prime directives is stored with his birth certificate. **It is public and stays for ever**, so
write nothing private into the directives. His signed birth note names the place and the fingerprints. When his machine is lost, both come back
from there, and only if the fingerprints fit.

[Three ways to be born](../setup-modes.md) · [Bring him back](../operating/backup-recovery.md) · [Safety and privacy](../reference/safety-privacy.md)
