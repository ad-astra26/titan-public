"""2 — branded Textual front-end for the install wizard."""
from __future__ import annotations

from typing import Optional

from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import (Button, Footer, Header, Input, Label, RadioButton,
                             RadioSet, Static)

from .comms import TELEGRAM_TOKEN_RE
from .inference import is_ollama_cloud_key, is_openrouter_key, ollama_alive, OLLAMA_DEFAULT_HOST
from .modes import Mode, spec_for
from .phases import looks_like_solana_pubkey
from .ui import TITAN_CSS

# Result type: (mode, scripted-answers, state-seed) | None
TuiResult = Optional[tuple[Mode, dict, dict]]

_BANNER = """\
████████╗██╗████████╗ █████╗ ███╗   ██╗
╚══██╔══╝██║╚══██╔══╝██╔══██╗████╗  ██║
   ██║   ██║   ██║   ███████║██╔██╗ ██║
   ██║   ██║   ██║   ██║  ██║██║ ╚████║
   ╚═╝   ╚═╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═══╝"""


class _Field(VerticalScroll):
    """A labelled card grouping one question's widgets (visibility-toggleable)."""


class InstallWizard(App):
    """Single-screen branded install form. Validates on Begin; returns answers."""

    CSS = TITAN_CSS + """
    #banner { color: $text; text-style: bold; content-align: center middle; height: auto; }
    .qcard { background: #1A1D23; border: solid #9945FF; padding: 1 2; margin: 1 2; height: auto; }
    .qtitle { color: #E5C79E; text-style: bold; }
    .qhelp { color: #8E9AAF; }
    .qerror { color: #ff6b6b; text-style: bold; height: auto; }
    Input { margin: 1 0; }
    RadioSet { height: auto; }
    #actions { height: auto; align: center middle; padding: 1; }
    Button { margin: 0 2; }
    """
    BINDINGS = [("ctrl+q", "quit", "Quit"), ("escape", "quit", "Quit")]
    TITLE = "Titan — Sovereign Agent Setup"

    def __init__(self) -> None:
        super().__init__()
        self._result: TuiResult = None
        self._ollama_alive = ollama_alive()

    # ── layout ────────────────────────────────────────────────────────────
    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Static(_BANNER, id="banner")
            yield Static("Stand up your sovereign Titan — answer a few questions, then we install.",
                         classes="qhelp")

            # 1 — Mode
            with _Field(classes="qcard"):
                yield Label("1 · Setup mode", classes="qtitle")
                with RadioSet(id="mode"):
                    for m in Mode:
                        spec = spec_for(m)
                        yield RadioButton(f"{spec.label} — {spec.one_liner}",
                                          value=(m == Mode.DEVNET), id=f"mode_{m.value}")

            # 2 — Wallet + RPC (modes 1/2)
            with _Field(classes="qcard", id="onchain"):
                yield Label("2 · On-chain identity", classes="qtitle")
                yield Static("Mainnet/devnet mint a real on-chain identity — they need your "
                             "wallet + a Solana RPC URL.", classes="qhelp")
                yield Input(placeholder="Maker wallet (Solana pubkey, base58)", id="wallet")
                yield Input(placeholder="Solana RPC URL", id="rpc")

            # 3 — Inference
            with _Field(classes="qcard"):
                yield Label("3 · Inference provider", classes="qtitle")
                with RadioSet(id="inference"):
                    if self._ollama_alive:
                        yield RadioButton(f"Local Ollama (detected at {OLLAMA_DEFAULT_HOST}) — most sovereign, no key",
                                          value=True, id="inf_local")
                    yield RadioButton("Ollama Cloud (ollama.com — hosted, the fleet default)",
                                      value=not self._ollama_alive, id="inf_ollama_cloud")
                    yield RadioButton("OpenRouter (openrouter.ai — many models)", id="inf_openrouter")
                yield Input(placeholder="API key (for the hosted provider)", password=True, id="inf_key")

            # 4 — Telegram (a choice)
            with _Field(classes="qcard"):
                yield Label("4 · Telegram bot token (leave empty to skip)", classes="qtitle")
                yield Static("You can always talk to him in his console. To let him answer on Telegram too, get a token "
                             "from @BotFather → /newbot. Whoever finds the bot can write to it.", classes="qhelp")
                yield Input(placeholder="<numeric_id>:<alphanumeric secret>", password=True, id="telegram")

            yield Static("", id="error", classes="qerror")
            with Horizontal(id="actions"):
                yield Button("Begin install", variant="success", id="begin")
                yield Button("Quit", variant="error", id="quit")
        yield Footer()

    def on_mount(self) -> None:
        self._sync_visibility()

    # ── reactivity ──────────────────────────────────────────────────────────
    def on_radio_set_changed(self, event: RadioSet.Changed) -> None:
        self._sync_visibility()

    def _selected_mode(self) -> Mode:
        rs = self.query_one("#mode", RadioSet)
        idx = rs.pressed_index if rs.pressed_index >= 0 else 0
        return list(Mode)[idx]

    def _inference_choice(self) -> str:
        """'local' | 'ollama_cloud' | 'openrouter'."""
        rs = self.query_one("#inference", RadioSet)
        btn = rs.pressed_button
        if btn is None:
            return "local" if self._ollama_alive else "ollama_cloud"
        return {"inf_local": "local", "inf_ollama_cloud": "ollama_cloud",
                "inf_openrouter": "openrouter"}[btn.id]

    def _sync_visibility(self) -> None:
        on_chain = spec_for(self._selected_mode()).genesis_on_chain
        self.query_one("#onchain").display = on_chain
        # API key only for hosted providers
        self.query_one("#inf_key").display = self._inference_choice() != "local"

    # ── submit ────────────────────────────────────────────────────────────
    def _fail(self, msg: str) -> None:
        self.query_one("#error", Static).update(f"✗ {msg}")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "quit":
            self.exit(None)
            return
        if event.button.id != "begin":
            return

        mode = self._selected_mode()
        answers: dict = {}
        state_seed: dict = {}

        # On-chain creds
        if spec_for(mode).genesis_on_chain:
            wallet = self.query_one("#wallet", Input).value.strip()
            rpc = self.query_one("#rpc", Input).value.strip()
            if not looks_like_solana_pubkey(wallet):
                return self._fail("Maker wallet must be a Solana pubkey (32–44 base58 chars).")
            if not rpc.startswith(("http://", "https://")):
                return self._fail("Solana RPC URL must start with http:// or https://.")
            state_seed["maker_wallet"] = wallet
            state_seed["solana_rpc"] = rpc

        # Inference
        choice = self._inference_choice()
        key = self.query_one("#inf_key", Input).value.strip()
        if choice == "local":
            if self._ollama_alive:
                answers["use_local_ollama"] = True
        else:
            if self._ollama_alive:
                answers["use_local_ollama"] = False
            if choice == "openrouter":
                if not is_openrouter_key(key):
                    return self._fail("OpenRouter key should start with 'sk-or-' (+≥8 more chars).")
                answers["inference_provider_choice"] = "2"
                answers["openrouter_key"] = key
            else:
                if not is_ollama_cloud_key(key):
                    return self._fail("Ollama Cloud key should be a long token (≥20 chars, no spaces).")
                answers["inference_provider_choice"] = "1"
                answers["ollama_cloud_key"] = key

        # Telegram (a choice)
        token = self.query_one("#telegram", Input).value.strip()
        if token and not TELEGRAM_TOKEN_RE.match(token):
            return self._fail("Telegram token format: '<numeric_id>:<alphanumeric>' (≥30-char secret).")
        answers["enable_telegram"] = bool(token)
        if token:
            answers["telegram_bot_token"] = token

        self._result = (mode, answers, state_seed)
        self.exit(self._result)


def run_install_tui() -> TuiResult:
    """Run the branded wizard; return (mode, answers, state_seed) or None if quit."""
    return InstallWizard().run()
