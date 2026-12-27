# Telegram, Discord, Slack, WhatsApp

You can always talk to him in his [console](getting-started.md#say-hello). He can also answer where you already are. One small service,
`titan-channels`, carries the messages; he recognises each person by their account there and remembers them apart.

> **Whoever finds the bot can write to it.** Every answer uses your model account. Do not publish the bot's name unless you want visitors.

## Telegram

1. In Telegram, open [@BotFather](https://t.me/BotFather), send `/newbot`, and follow the questions. You get a token.
2. Put the token into `~/.titan/secrets.toml`:

   ```toml
   [channels]
   telegram_bot_token = "123456789:AA…"
   ```

3. Switch it on and start the service:

   ```bash
   cd ~/titan
   python3 -m scripts.setup_titan config --set channels.telegram_enabled=true
   python3 -m scripts.setup_titan repair
   ```

4. Write to your bot.

If you gave the token during the installation, all this is done.

## Discord

Create a bot at [discord.com/developers](https://discord.com/developers/applications), then the same steps with:

```toml
[channels]
discord_enabled = true          # in titan_hcl/config.toml
discord_bot_token = "…"         # in ~/.titan/secrets.toml
```

## Slack

Create an app at [api.slack.com](https://api.slack.com/apps) with Socket Mode:

```toml
[channels]
slack_enabled = true            # in titan_hcl/config.toml
slack_bot_token = "xoxb-…"      # in ~/.titan/secrets.toml
slack_app_token = "xapp-…"      # in ~/.titan/secrets.toml
```

## WhatsApp

Through Meta's WhatsApp Business API. Meta must be able to reach your machine from the internet, so this needs the most work:

```toml
[channels]
whatsapp_enabled = true         # in titan_hcl/config.toml
whatsapp_phone_id = "…"
whatsapp_token = "…"            # in ~/.titan/secrets.toml
whatsapp_verify_token = "…"     # in ~/.titan/secrets.toml
```

## Commands

`/status`, `/health`, `/mood`, `/trinity`, `/wallet`, `/birth`, `/maker`, `/soul` and `/commands` work in every channel. `/settings`, `/install`,
`/uninstall` and `/restart` only for you. Tell him who you are there:

```toml
[channels]
maker_platform_ids = "tg_123456789"
```

`tg_` followed by the number of your Telegram account.

## X

Not at the moment. He used to post there through a service that has ended; the official way is not built yet.

## It does not work

```bash
systemctl status titan-channels
journalctl -u titan-channels -n 50 --no-pager
```

More in [Troubleshooting](operating/troubleshooting.md#the-bot-is-silent).
