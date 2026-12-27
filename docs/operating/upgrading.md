# Upgrade

```bash
cd ~/titan
python3 -m scripts.setup_titan upgrade --tag v0.1.0
```

Which version is the newest is on the [releases page](https://github.com/ad-astra26/titan-public/releases). Read its notes first.

## What happens

1. He is stopped and saves himself.
2. The code of that version is fetched, then its Python packages and Rust programs. Each program is checked against its published checksum.
3. Your settings are brought up to date: new ones are added, your values stay, the old file is kept beside it.
4. He is started, and the command waits until he answers.

He is away for a few minutes. His memory, his key and his secrets are not touched.

## Before

- **Copy what cannot be replaced**, at least the first times: [how](backup-recovery.md#copies-you-make-yourself).
- **Own changes in the code** stop the upgrade. Put them into a branch of their own.
- **Coming from v0.0.x?** Those versions started from settings that are no longer valid. The upgrade repairs your file; no need to do it by hand. The
  command in the old version does not do this yet, so run it once more after the upgrade:

  ```bash
  python3 -m scripts.setup_titan repair
  ```

## Back to the version before

```bash
python3 -m scripts.setup_titan upgrade --tag <the version you had>
```

This brings back the old programs, not the old memory. If a release changed how something is stored, its notes say so; then you need your copy as well.

## Build the programs yourself

Instead of downloading them:

```bash
python3 -m scripts.setup_titan upgrade --tag v0.1.0 --build-rust
```

You need [Rust](https://rustup.rs) with the target `x86_64-unknown-linux-musl`.

[Releases](../reference/release-notes.md) · [Backup and recovery](backup-recovery.md) · [Troubleshooting](troubleshooting.md)
