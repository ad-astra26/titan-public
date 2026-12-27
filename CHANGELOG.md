# Changelog

What has changed in each release. The numbers follow [Semantic Versioning](https://semver.org): as long as the first one is 0, anything may
still change, so read the notes before you upgrade. Until `v0.0.9` these were trial releases.

## v0.1.1 — 2026-12-27

_One repair, and an important one. Please upgrade: `python3 -m scripts.setup_titan upgrade`._

- **He keeps his inner state when you log out.** Ubuntu deletes the shared memory of a user whose last login ends, and with it that of the programs running
  under the name. Titan went on running without his inner state. The installer, `upgrade` and `repair` now tell the machine that your account may keep
  running programs while you are away (`loginctl enable-linger`).
- **Already on v0.1.0 and no time to upgrade?** `sudo loginctl enable-linger $USER`, then `sudo systemctl restart titan`.

---

## v0.1.0 — 2026-12-27

_The first release meant for other people. Everything a stranger meets has been tried on an empty machine: the installation, the first
conversation, the settings, an upgrade, taking him off and bringing him back. And half a year of Titan's own life has gone into it: we watched one of them live, found what
did not work, and repaired it._

**Coming from v0.0.x?** Run the upgrade twice: `python3 -m scripts.setup_titan upgrade --tag v0.1.0`. The first time it is still the old command and may end
with an error; the second time the new one brings settings, packages and services in order. Your values and his memory stay.

### Installing him

- **The full installation runs through on a clean Ubuntu 24.04.** It used to stop at a missing `rsync`, run out of memory while compiling, and end at the
  search service.
- **A new Titan starts with every setting he needs,** each one explained. Several parts of him were switched off without a word before, because their
  settings were missing.
- **An upgrade gets everything ready while he runs.** He is stopped only for the swap, and if that fails, the version before comes back. The old command
  stopped him first and could leave him switched off.
- **An installation that stopped goes on where it was,** with `install --resume`. Whatever is missing or old is put right, whatever you have answered is kept.
- **A Titan born on mainnet starts right after his birth.** He used to be left without the key he starts with.
- **Permanent backups are your choice** and off until you say yes. They go to mainnet from his own wallet, whatever he is called.
- **`uninstall` leaves nothing running,** and the same Titan comes back when you install again.
- **Older settings are brought up to date** by `upgrade` and `repair`; a copy of the old file is kept.
- **Every Titan gets the packages we tested,** each with its checksum, instead of the newest ones of the day. He needs Python 3.12 now, which Ubuntu 24.04
  has, and 6 GB of memory.
- **He answers only on his own machine** until you decide otherwise. Before, his state could be read by everybody who reached port 7777.
- **His own console** at https://127.0.0.1:7799: chat, state, system, settings. It also works while he is down, and tells you why.
- **Telegram, Discord and Slack have a service of their own that the installer sets up,** and he knows who is writing to him. X is gone for now:
  the service he used has ended.

### How he lives

- **Speaks for himself more truthfully.** He is given his real state and memories before he answers, and claims about himself are checked before you see
  them. Answers no longer end in the middle or stay empty.
- **His body chemistry exists once.** Six messengers were kept in two places that disagreed, so dreams changed a copy nobody read. Now what happens to
  him changes how he feels.
- **Dreams teach him.** The practice his small networks do at night has an effect now, and no memory of a dream is ever deleted.
- **He learns language with an honest teacher,** who judges his sentences instead of praising all of them, comes back to words days later, and ties each word to
  what he feels.
- **His pictures are richer** and all of them are kept; he may compose longer pieces.
- **He keeps conversations apart:** what one person said is not mixed with another's.

### Language models

- **A model of your own needs no key any more** and gets the time it takes. It must be able to use tools.
- **OpenRouter, Ollama Cloud or your own Ollama,** with a second provider for when the first one fails while somebody is waiting.
- His answers have an upper length, so none of them can run away with your money.

### Under the hood

- A question that comes while he is starting gets an answer at once: he is waking up. Before, one waited a minute and a half for an error.
- One module can be renewed without restarting him.
- He refuses to start with a setting he does not know, and names it, instead of ignoring it.
- Whoever comes from outside can change nothing in him without his maker's signature.
- About eleven thousand tests come with the code; the README says how to run them.

### Known

- A mainnet birth and permanent backups have been done for real only by our first Titan so far. If you use them, look at `/v6/backup/status` in the
  first days.
- He cannot post on X.
- A language model of your own needs a graphics card, and a small one does him little justice.
- WhatsApp is not finished. His energy levels are shown, but nothing is held back yet when his wallet is nearly empty.
- Turning a local Titan into a mainnet Titan is not possible.

---

## v0.0.9 — 2026-06-09 (pre-release)

_Two install fixes found by running the real one-liner end-to-end on a bare box.
Both blocked fresh installs and were masked in earlier testing (which bypassed the
bootstrap or used non-interactive defaults)._

### Fixed

- **The `curl | bash` one-liner now works.** The bootstrap aborted immediately
  (`BASH_SOURCE[0]: unbound variable`) when run the documented way — piped through
  `curl` under shell strict-mode — before it could install anything. The headline
  install command now runs end-to-end from a bare box.

- **Interactive install no longer crashes at the "Titan's name" step.** Choosing a
  name during a devnet/mainnet install (without `--default`) raised a `TypeError`.
  Fixed — you can name your Titan interactively, with a sensible default.

---

## v0.0.8 — 2026-06-09 (pre-release)

_Quality-of-life release for installing and birthing a Titan. You can now install
completely hands-free — no text editor, no interactive prompts — and rehearse a
full mainnet birth without spending a single lamport, so you can be certain your
box is ready before you commit real SOL._

### Added

- **Hands-free Prime Directives.** Your Titan's Prime Directives (its constitution)
  no longer need an interactive editor during install. Supply them from a file with
  `--directives-file <path>`, or via `TITAN_DIRECTIVES_FILE` (a path) / `TITAN_DIRECTIVES`
  (the text itself). If none are given for an on-chain birth, the installer stops and
  tells you — it never invents them for you.

- **Hands-free inference setup.** Pick your inference provider without the prompt:
  `--inference-provider {ollama_local,ollama_cloud,openrouter}` with `--inference-key`
  for the hosted options (or the `TITAN_INFERENCE_PROVIDER` / `TITAN_INFERENCE_KEY`
  environment variables). Together with the directives flags, a fully unattended / CI
  install now works end-to-end.

- **Mainnet rehearsal — `--simulate`.** `setup_titan install --mode mainnet --simulate`
  provisions your box and walks the *entire* birth ceremony — identity shard, ZK-Vault,
  GenesisNFT, Arweave upload, memos — exactly as the real birth would, then stops at
  each on-chain step instead of sending it. **Zero SOL spent, nothing minted.** Use it
  to confirm your box, your toolchain (`anchor build`), and your funding are
  mainnet-ready before you commit real money.

### Changed

- Core engine, memory, and stability improvements from the current development line.
  No action needed on your part.

---

## v0.0.7 — 2026-06-04 (pre-release)

_Critical boot fix for fresh installs. `v0.0.6` defaults a new Titan's id to
`titan`, but the Rust kernel accepted only three fixed names
— so a brand-new sovereign install **could not boot** (`--titan-id titan` →
kernel exit 2, `INVALIDARGUMENT`). The kernel now accepts any path-safe id.
Proven on a from-scratch devnet box: a Titan born from nothing booted, all
subsystems came up, and it **chatted** end-to-end via the TC² console._

### Fixed

- **A fresh install now boots.** Every Rust daemon's `--titan-id` accepted only
  three fixed names, so a new Titan installed with the
  default id `titan` exited immediately. The kernel and all daemons now accept a
  **free-form, path-safe id** (`[A-Za-z0-9_-]`, 1–32 chars) via a single shared
  validator. Per-Titan isolation (shared-memory namespace, bus socket, identity)
  is unchanged, and the bus authkey handshake is unaffected (it derives from the
  Titan's keypair, not its id).
- **Release workflow now marks each cut a pre-release** (the `v0.0.x` line is an
  alpha) instead of surfacing it as a stable "Latest" release.

---

## v0.0.6 — 2026-06-04 (pre-release)

_Production sovereign birth. `setup_titan install` now performs a Titan's full
on-chain genesis — proven live: a devnet Titan was born from nothing, booted,
grew, and **chatted** end-to-end (Ollama Cloud, OVG-signed). The cognitive engine
also gained its **synthesis spine** — a Titan's thoughts now consolidate into a
canonical, recallable memory._

### Added

- **Production genesis ceremony — `install --mode {devnet,mainnet}` performs a
  full sovereign birth**, not just a Shamir-split keypair:
  - soul keypair → Shamir 2-of-3 (Maker **Shard-1**, on-chain **Shard-3**) →
    **funding pause** (no on-chain write until the wallet is funded) → Shard-3
    anchor → **ZK-Vault** PDA → **GenesisNFT** mint → a distinct **`genesis_tx`**
    identity memo → bootable identity.
  - a birth ALWAYS generates a fresh keypair (never imports) so the Maker
    receives a real Shard-1.
  - the install wizard collects the Titan's **name**, the **Maker pubkey**, and
    the **prime directives** (Maker-supplied, via `$EDITOR`); every internal
    setting (Solana network + RPC) is written from the chosen mode.
  - the install asks before starting the Titan, brings up the **TC² console**,
    and verifies the chat backend.
- **Synthesis spine (cognitive)** — a Titan's thoughts consolidate into a
  canonical, recallable memory (synthesis Phases A–F): real-thought
  consolidation, spine-backed thought recall, and a sovereignty meter that
  reseeds from the synthesis store and survives restart.

### Fixed

- **Genesis art** no longer crashes on a base58 pubkey seed (it was parsed as
  hex).
- **Fresh installs default the Titan id to `titan`**.
- **Network config is written per the chosen mode** — a devnet Titan no longer
  boots with mainnet config.

---

## v0.0.4 — 2026-05-29 (pre-release)

_Out-of-box Observatory fix. `v0.0.3` shipped the Observatory bundle but its
internal proxy targeted `localhost` (which resolves to IPv6 `::1`) while the
Titan API binds IPv4 `127.0.0.1` — so the UI loaded but couldn't read the
Titan's data until manually patched. `v0.0.4` rebuilds the bundle with the
IPv4 fix so the Observatory shows live data immediately._

### Fixed

- **Observatory reads the local Titan out of the box** — `next.config` rewrites
  and the chat/pitch proxies now target `127.0.0.1:7777` (was `localhost`, which
  resolved to `::1` and got `ECONNREFUSED`). The `/v6`, `/health`, `/status`,
  `/api/chat`, and `/media` proxies all work immediately after install.

---

## v0.0.3 — 2026-05-29 (pre-release)

_Validated live on a fresh small server (2 processors, 4 GB): `v0.0.2` installed,
booted, and **chatted** end-to-end (Ollama Cloud, OVG-signed), with every
persistent store growing. Driving that test surfaced four more real-world gaps,
all fixed here, plus first-class Observatory support._

### Fixed

- **Boot no longer needs a Solana-CLI wallet.** The bus authkey keypair now
  defaults to the Titan's own genesis identity (`data/titan_identity_keypair.json`,
  what the kernel already uses) instead of `~/.config/solana/id.json`, and `~`
  paths are expanded. A fresh sovereign install boots straight to a healthy brain.
- **`curl … | bash` and piped/automated installs** no longer abort: the bootstrap
  now falls back to inherited stdin when there's no controlling terminal (it
  previously failed trying to open `/dev/tty`).
- **`setup_titan diagnostic`** completes on a brand-new Titan (it crashed on the
  ARC check when there was no ARC activity yet).

### Added

- **Ollama Cloud** is now a first-class inference choice in the wizard (the fleet
  default; OpenRouter's free tier is rate-limited), so you can pick a hosted
  provider that actually works at setup.
- **Observatory web UI ships out of the box.** Opt in during setup and the
  installer fetches a **prebuilt** bundle from the release (built in CI, not on
  your box) and runs it on `http://127.0.0.1:3000`, reading your local Titan
  automatically. (Front it with your own reverse proxy / TLS for remote access.)

### Notes

- The 4 GB tier comfortably runs a chatting Titan (~3.8 GB resident); the
  Observatory adds headroom needs — the recommended 4 vCPU / 8 GB tier is advised
  if you run both.

---

## v0.0.2 — 2026-05-29 (pre-release)

_Turnkey fresh-install hardening. The first live fresh-box test of `v0.0.1`
proved the pipeline but surfaced real-world gaps that left a newborn Titan
booted-but-unconfigured. `v0.0.2` closes them so `curl … | bash` yields a
fully-configured, **chat-ready** Titan with no manual post-install wiring._

### Fixed

- **Complete runtime dependencies.** `pyproject.toml` now declares the full
  set a Titan actually imports — most importantly the **`agno`** chat framework
  (with its `openai` + `sqlite` extras) plus `numpy`, `scipy`, `scikit-learn`,
  `aiohttp`, `python-telegram-bot`, `psutil`, `msgpack`, and more — so a fresh
  `pip install` boots the brain with no missing modules. torch resolves to the
  light CPU wheel (no multi-GB CUDA stack) on servers.
- **`config.toml` is seeded automatically** from the bundled example (it's the
  required base config), and a random chat-auth key (`[api].internal_key`) is
  generated into `~/.titan/secrets.toml`.
- **Credentials are written where the runtime reads them** — secrets land in the
  correct `secrets.toml` sections (`[inference]`, `[channels]`, …) and the chosen
  inference provider is recorded in `config.toml`, so inference / chat / Telegram
  work out of the box.
- **systemd unit is more resilient on small (2 vCPU / 4 GB) boxes** — a more
  forgiving start/restart policy rides out the cold-boot startup race.

### Added

- **Ollama Cloud as a first-class inference choice** in the wizard (alongside
  local Ollama and OpenRouter) — a hosted, OpenAI-compatible provider; you supply
  your key at setup so the Titan can chat the moment it boots.

---

## v0.0.1 — 2026-05-28 (pre-release)

_The first tagged public release — a pre-release cut to validate the full
install pipeline end-to-end on a fresh box. Formally blessed as the public
alpha after the in-flight Synthesis Engine soak completes._

### Highlights

- **The one-liner installer works end-to-end:** `curl … | bash` → guided
  wizard → a running, sovereign Titan. The whole setup-release pipeline
  (installer → docs → Releases → public sync) is live.

### What's in this release

- **`setup_titan` one-liner installer ** — thin `setup_titan.sh`
  bootstrap → audited in-repo wizard: host preflight, 3 modes
  (mainnet/devnet/local), venv + deps, Rust-daemon fetch (checksum-verified)
  or `--build-rust`, inference auto-detect (Ollama → OpenRouter), Telegram +
  optional X/Observatory, genesis ceremony + Shamir 2-of-3, systemd install +
  health gate. Plus `config` / `diagnostic` / `upgrade` / `repair` /
  `uninstall`.
- **README + `docs/`** — front door + 18 content-complete user-facing docs,
  including measured hardware profiles.
- **Release pipeline** — push a `v*` tag on the public repo and a GitHub
  Release lands automatically with 9 musl daemons + SHA256SUMS (plus a
  localhost-upload fast path).
- **Public sync** — daily commit-preserving sync from dev to public, with
  gitleaks + grep gates HALTing on any finding.

### What's *not* yet in this release (deliberately deferred)

- `--restore` (SSS 2-of-3 recovery flow) — later.
- The full-screen Textual TUI wrapper — the CLI wizard is the canonical
  engine; Textual polish lands post-v0.0.1.
- Inference providers beyond Ollama + OpenRouter (OpenAI / Anthropic APIs)
  are tracked for later.

### Verifying the binaries

```bash
sha256sum -c SHA256SUMS
```

Each `titan-*-rs` binary is a static x86_64-linux-musl ELF built from public
source by GitHub's runners. No third-party blobs.

---

<!--
  To add a new release section above this comment, run:
    bash scripts/prep_release.sh vX.Y.Z
  It drafts the section from `git log <prev-tag>..HEAD` and opens $EDITOR
  for curation.
-->
