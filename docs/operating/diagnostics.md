# Is he well?

## In one look

```bash
cd ~/titan
python3 -m scripts.setup_titan diagnostic
```

It says whether his service runs and whether he answers, and shows the last lines of his log if he does not. The console's **System** tab shows the same,
and works even when he is down: it is a program of its own.

## Is he alive, awake, busy?

```bash
curl -s http://127.0.0.1:7777/health                           # does he answer?
curl -s http://127.0.0.1:7777/v6/dreaming                      # asleep or awake, how tired
curl -s http://127.0.0.1:7777/v6/system/guardian               # each worker: running, restarted, switched off
curl -s http://127.0.0.1:7777/v6/errors                        # what went wrong lately
```

What is normal:

- **He is asleep** several times a day, for a few minutes at most.
- **A worker was restarted once.** That is what the guardian is for. Again and again within an hour is not normal.
- **Something on `/health` is "degraded" or "absent"** when you do not use it, for example Solana with a local Titan.

## The log

```bash
journalctl -u titan -f                                         # follow it
journalctl -u titan --since "1 hour ago" | grep -E "ERROR|CRITICAL"
journalctl -u titan-console -n 50
journalctl -u titan-channels -n 50
```

## Memory and disk

```bash
systemctl status titan | grep Memory
du -sh ~/titan/data
```

His memory use settles in the first hour. The disk fills slowly: everything he has lived is kept.

## Stop and start

```bash
sudo systemctl stop titan         # he saves himself first; give him up to a minute and a half
sudo systemctl start titan
```

Please do not end his programs with `kill -9`: what he has lived since his last save would be lost.

[Troubleshooting](troubleshooting.md) · [Settings](configuration.md)
