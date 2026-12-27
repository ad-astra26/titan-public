# Settings

## Three files

| File | Holds | Change it? |
|---|---|---|
| `titan_hcl/config.toml` | your settings: model, limits, channels, backups | yes; every line has its explanation |
| `~/.titan/secrets.toml` | keys and tokens | yes; readable only by you |
| `titan_hcl/titan_params.toml` | his nature: how fast moods fade, when he gets tired | only if you know what you are doing |

Where the same setting stands in the secrets file, that one counts. No setting may stand in both of the other two.

## Look and change

The console has a **Settings** tab. On the command line, in `~/titan`:

```bash
python3 -m scripts.setup_titan config                                        # browse
python3 -m scripts.setup_titan config --list
python3 -m scripts.setup_titan config --get agency.llm_budget_per_hour
python3 -m scripts.setup_titan config --set agency.llm_budget_per_hour=10
```

**Many changes work at once.** Others he reads only at his start: everything about his language model, for example, and his API's port. The command says so
when you change one. If you do not see the effect of a change, restart him: `sudo systemctl restart titan.service`.

**He refuses a setting he does not know.** A misspelt name would otherwise be ignored in silence. If he does not start after a change, ask:

```bash
bin/titan-kernel-rs --titan-id check --config titan_hcl/config.toml --check-config
```

## The ones you are likely to want

```toml
[inference]
inference_provider = "openrouter"       # which model service; see "Language models"

[agency]
enabled = true                          # may he act on his own?
llm_budget_per_hour = 20                # model calls for what he does on his own

[mainnet_budget]
max_daily_sol_spend = 0.01              # what he may spend a day

[backup]
local_rolling_days = 30                 # how long daily backups stay on the disk

[channels]
telegram_enabled = false                # see "Telegram, Discord, Slack"
```

## After an upgrade

New settings are added to your file with their explanation, and ones that no longer exist are turned into comments. Your own values stay as they
are, and a copy of the old file is kept beside it.

[Language models](../inference-providers.md) · [Channels](../comm-channels.md) · [Troubleshooting](troubleshooting.md)
