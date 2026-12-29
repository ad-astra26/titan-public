# Releases

Every version is on the [releases page](https://github.com/ad-astra26/titan-public/releases), with what has changed and the nine ready-made Rust
programs. The same texts are in the [CHANGELOG](https://github.com/ad-astra26/titan-public/blob/main/CHANGELOG.md).

## Numbers

`v0.1.0` means: the first number changes when something stored has to be converted, the second when something new arrives, the third for repairs. As long
as the first number is 0, expect changes everywhere and read the notes before you upgrade.

## Are these programs really built from this code?

They are built by GitHub from the tagged code, by `.github/workflows/release.yml`; nobody uploads them by hand. Every release has a file `SHA256SUMS`, and the
installer compares each program with it. To check for yourself, in the folder with the programs:

```bash
sha256sum -c SHA256SUMS
```

Or build them yourself: `bash scripts/build_titan_rust.sh`.

## Be told

On GitHub: **Watch → Custom → Releases**. Or by feed: `https://github.com/ad-astra26/titan-public/releases.atom`.

[Upgrade](../operating/upgrading.md)
