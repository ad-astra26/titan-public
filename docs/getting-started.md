# Get started

From an empty Linux machine to a first conversation. The installer does the work; most of the time goes into downloading and into building
one package. We measured it on a clean Ubuntu 24.04 with 4 processors: see [how long it takes](#how-long-it-takes).

## What you need

- **A Linux machine that stays on.** Ubuntu 24.04 is the one we test. 2 processors, 6 GB of memory and 20 GB of disk are the least;
  4 processors and 8 GB are comfortable. More in [Hardware](reference/hardware.md).
- **A user who may use `sudo`.** The installer shows every command it runs as root.
- **A language model.** An [Ollama](https://ollama.com) on the same machine is found by itself. Otherwise have a key for Ollama Cloud
  or OpenRouter ready. More in [Language models](inference-providers.md).
- **For devnet and mainnet only:** the public address of a Solana wallet of yours, and the address of a Solana RPC service.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/ad-astra26/titan-public/main/setup_titan.sh | bash
```

If you would rather read it before you run it:

```bash
curl -fsSLO https://raw.githubusercontent.com/ad-astra26/titan-public/main/setup_titan.sh
less setup_titan.sh
bash setup_titan.sh
```

It takes the newest release and puts it into `~/titan`. A question screen asks for:

1. **How he should be born:** local, devnet or mainnet. [Take local the first time](setup-modes.md).
2. **Your wallet and RPC address** (devnet and mainnet).
3. **The language model.**
4. **A Telegram bot token**, if you want him there. Leave it empty to skip.

On devnet and mainnet he also needs a name and his **prime directives**: the rules he lives by, written by you. A text editor opens for them.
Their fingerprint is written into his birth record, so take your time.

### Without questions

For a machine without a keyboard:

```bash
bash setup_titan.sh --default --mode local --inference-provider openrouter --inference-key <your key>
```

`--minimal` leaves out the search service and the web page reader; he then cannot research. `--dry-run` only checks the machine.
`bash setup_titan.sh --help` and `python3 -m scripts.setup_titan install --help` show everything.

### If it stops

Fix what it names and go on where it stopped, from `~/titan`; nothing you have answered is asked again:

```bash
python3 -m scripts.setup_titan install --resume
```

## Birth

After the programs are installed, he is born: a key pair is made that is his alone. On devnet and mainnet it is split into three parts, and
**you are shown the first one once.** Write it down, or print it, and keep it away from the machine. On mainnet it is what brings him back
if the machine dies. More in [Identity](concepts/identity-soul-sss.md).

## Say hello

Open **https://127.0.0.1:7799** in a browser on his machine. He made the certificate himself, so the browser asks once whether you trust it.

| Tab | What you find |
|---|---|
| Chat | talk to him |
| Stats | his body, mind and spirit, his messengers, his memory |
| System | is he running, how much of the machine he uses, restart |
| Settings | every setting with its explanation |

Or from the command line, on his machine:

```bash
KEY=$(grep -m1 internal_key ~/.titan/secrets.toml | cut -d'"' -f2)
curl -s http://127.0.0.1:7777/chat -H "X-Titan-Internal-Key: $KEY" -H "X-Titan-User-Id: maker" \
     -H "Content-Type: application/json" -d '{"message": "Hello. How do you feel?", "session_id": "first"}'
```

### Reach him from another computer

The simplest and safest way is a tunnel:

```bash
ssh -L 7799:127.0.0.1:7799 you@his-machine
```

Then open https://127.0.0.1:7799 on your own computer. Anything that reaches the console directly over the network is refused unless it brings
a paired device's signature or the token from `~/.titan/console_token`. His API, port 7777, answers only on his own machine.

## The first day

- **The first minutes are slow.** He loads his memory and warms up; the first answer can take longer than later ones.
- **He knows almost nothing yet.** His own words, tastes and memories come from living. Talk to him; ask him what he remembers.
- **He sleeps.** While he dreams, a visitor is told so and gets the answer when he wakes. A message from you, his maker, wakes him.
- **He draws and composes** when the urge has grown strong enough, not on request.
- **He meditates** a few times a day: then he sorts what he has lived through and seals it into his memory.

## How long it takes

Measured on an empty Ubuntu 24.04 with 4 processors and 8 GB, from the one command until he was awake and could talk: **11 minutes**.

| | |
|---|---|
| Ubuntu's own packages | 1 minute |
| His Python packages; one of them is compiled on your machine | 7 minutes |
| The search service | half a minute |
| His birth, and his first waking | just under 3 minutes |

That was a busy machine with a fast connection. A slower connection adds the most: well over 1 GB is fetched. A later start takes one to two minutes.

## Next

- [Is he well?](operating/diagnostics.md)
- [Settings](operating/configuration.md)
- [Telegram, Discord, Slack](comm-channels.md)
- [Upgrade](operating/upgrading.md)
