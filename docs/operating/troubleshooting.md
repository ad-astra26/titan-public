# Troubleshooting

## The installation stops

It names what is missing. Fix it, then go on in `~/titan`:

```bash
python3 -m scripts.setup_titan install --resume
```

| It says | Do |
|---|---|
| `Python 3.12 is needed` | use Ubuntu 24.04; his packages are tested with its Python only |
| `pip install exited …` while building `llama-cpp-python` | the machine ran out of memory: close other programs, or give it 8 GB |
| no release with this name | leave out `--tag`; the newest release is taken |
| the wallet has too little SOL | send SOL to the address it shows; the ceremony waits |

## He does not answer

1. **Is he running?** `python3 -m scripts.setup_titan diagnostic`
2. **Is he asleep?** `curl -s http://127.0.0.1:7777/v6/dreaming` shows `"is_dreaming": true`. Wait a few minutes.
3. **Does his model answer?** This is the most frequent reason: the key is wrong, the credit is used up, or the model no longer exists.

   ```bash
   journalctl -u titan --since "15 min ago" | grep -iE "inference|401|402|404|429"
   ```

   Then: [Language models](../inference-providers.md#change-it).

## He does not start

```bash
journalctl -u titan -n 80 --no-pager
```

- **"unknown setting"**: a name in `titan_hcl/config.toml` is misspelt or comes from an old version. `python3 -m scripts.setup_titan repair` brings the
  file up to date.
- **"ConditionPathExists"**: he has not been born yet. `python3 -m scripts.setup_titan install --resume`.
- **"No such file or directory: '/dev/shm/titan_…'"**, and he fell silent after you logged out: the machine deleted his inner state with your login.
  `python3 -m scripts.setup_titan repair` starts him anew and tells the machine to keep it from now on (`loginctl enable-linger`).
- Anything else: `python3 -m scripts.setup_titan repair`. It writes his services anew and touches neither his memory nor his key.

## The console does not open

- `systemctl status titan-console`
- Use **https**, not http, and accept the certificate once.
- From another computer it opens only through a [tunnel](../getting-started.md#reach-him-from-another-computer) or with a paired device.

## The bot is silent

```bash
systemctl status titan-channels
journalctl -u titan-channels -n 50 --no-pager
```

"Unauthorized" or "InvalidToken" means that the token is wrong: ask @BotFather for it again. No service of that name means that no channel is switched
on: [Channels](../comm-channels.md).

## He is slow

- With a model on your own machine, most of the time is the model's. He waits 80 seconds for it. Without a graphics card that is often not enough:
  take a smaller model or one from a cloud.
- Less than 1 GB of free memory slows everything. `free -h`

## The disk is getting full

His memory is meant to grow. What may go are old local backups; how long they stay is `[backup] local_rolling_days`. **Delete nothing else in `data/`**: he would
lose a part of himself.

## Tell us

[Open an issue](https://github.com/ad-astra26/titan-public/issues) with: the version (`git -C ~/titan describe --tags`), your system, what you did, what you
expected, and the last lines of the log. **Look through the log before you post it**: it can hold parts of conversations and addresses. Never post anything
from `~/.titan/` or your part of the key.
