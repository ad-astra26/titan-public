# Upgrade

```bash
cd ~/titan
python3 -m scripts.setup_titan upgrade
```

This takes the newest version; `--tag v0.1.0` takes that one. What is new stands on the [releases page](https://github.com/ad-astra26/titan-public/releases).
Read it first.

## What happens

1. While he runs on, the code of that version and its Rust programs are fetched into a folder beside him. Each program is checked against its published
   checksum, and the command looks whether all Python packages can be had. If anything is missing, it says so and changes nothing.
2. He is stopped and saves himself. Code, packages and programs are swapped. If that fails, the version before comes back and he is started again.
3. Your settings are brought up to date: new ones are added, your values stay, the old file is kept beside it.
4. He is started, and the command waits until he answers.

He is away for a few minutes. His memory, his key and his secrets are not touched.

## Before

- **Copy what cannot be replaced**, at least the first times: [how](backup-recovery.md#copies-you-make-yourself).
- **Own changes in the code** stop the upgrade. Put them into a branch of their own.
- **Coming from v0.0.x?** Run the upgrade twice. The first time it is still the old command, which does not know the new settings and may end with an
  error; the second time it is the new one and brings everything in order.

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

## Take him off the machine

```bash
python3 -m scripts.setup_titan uninstall
```

His services and his search service go; his memory, his key and your settings stay. The command you installed him with brings the same Titan back in
about two minutes. `uninstall --purge` deletes him for good and asks for his name first.

[Releases](../reference/release-notes.md) · [Backup and recovery](backup-recovery.md) · [Troubleshooting](troubleshooting.md)
