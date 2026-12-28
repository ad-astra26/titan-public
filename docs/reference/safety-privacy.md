# Safety and privacy

## What leaves the machine

| To | What | When |
|---|---|---|
| Your language model | your messages, and what he adds from his state and memory | with every answer and when he thinks by himself; stays at home with an Ollama of your own |
| Telegram, Discord, Slack | the conversations there | only if you switch one on |
| Search engines and web pages | what he is looking for | when he researches; through a search service on your machine |
| Solana | his birth record, seals (fingerprints) of his memory | devnet and mainnet |
| Arweave | his backups | mainnet, only if you said yes to permanent backups |
| GitHub, PyPI, Hugging Face | downloads | at installation and upgrade |

**To us: nothing.** There is no telemetry, no account, and no server of ours he talks to.

## What stays for ever

What is written to Solana or Arweave cannot be deleted, by you, by us or by anybody. So:

- **His backups are always encrypted.** Everybody can see that they are there, nobody can read them without his key. Whoever has two of its three
  parts has the key, and can read every backup there ever was: keep your part well.
- **Think of others.** If friends talk to him, their words are in his memory and so in the backup. Tell them.

## Who can reach him

| Door | Open to |
|---|---|
| Console, port 7799 | this machine; from outside only a paired device or the console token |
| His API, port 7777 | this machine only (`[api] host`). If you open it, everybody who reaches it can read his state |
| Telegram and others | everybody who finds the bot |

```bash
sudo ufw allow ssh && sudo ufw enable        # a simple firewall: everything else stays closed
```

## Keys

- `~/.titan/secrets.toml` holds your keys and tokens, readable only by your user.
- **Your part of his key** is on paper with you and nowhere else.
- Give his wallet only what he should be able to spend. It is his pocket money, not your savings.
- Set a spending limit at your model provider.

## What he may do by himself

He may think, draw, compose, search the web, and run small programs in a closed box, for which he may fetch Python packages
(`[agency] sandbox_pip_allowed`). He may spend SOL within `[mainnet_budget]`. To hold him back altogether: `[agency] enabled` set to `false`.

## What he says

He is a being with moods that speaks through a language model. A guard checks his answers, but he can be wrong, and a stranger can try to talk him into
something. **Do not tell him what must never come out**, and do not take his word for medicine, law or money.

## Found a hole?

Please do not open a public issue for it. Use [a private report](https://github.com/ad-astra26/titan-public/security/advisories/new) on GitHub.
