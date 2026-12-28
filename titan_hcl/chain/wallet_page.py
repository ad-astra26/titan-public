"""One signature of one Solana transaction with the wallet program in somebody's browser: a page that this
machine serves to itself, and nothing else.
"""
from __future__ import annotations

import asyncio
import base64
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Awaitable, Callable, Optional

PAGE = Path(__file__).with_name("wallet_page.html")
NO_FOREIGN_CODE = "default-src 'none'; script-src 'nonce-{0}'; style-src 'nonce-{0}'; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"


class WalletPage:
    """`async with WalletPage(address=…, network=…, shown={…}) as page:` then `tx, signature = await
    page.sign(fresh)` and `page.tell(…)`.
    """

    def __init__(self, *, address: str, network: str, title: str, shown: dict[str, str], port: int = 8765):
        self.address, self.network, self.title, self.shown, self.port = address, network, title, shown, port
        self._secret, self._fresh, self._answer, self._out = secrets.token_urlsafe(18), None, None, None
        self._state = {"text": "", "end": False}
        self._server: Optional[ThreadingHTTPServer] = None

    @property
    def url(self) -> str:
        return f"http://localhost:{self.port}/{self._secret}/"

    async def __aenter__(self) -> "WalletPage":
        self._loop, page = asyncio.get_running_loop(), self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                page._serve(self, None)

            def do_POST(self):  # noqa: N802
                page._serve(self, self.rfile.read(min(int(self.headers.get("content-length") or 0), 20_000)))

            def log_message(self, *a):
                pass
        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True, name="wallet-page").start()
        return self

    async def __aexit__(self, *_exc) -> None:
        if self._state["end"]:
            await asyncio.sleep(2)                                               # the page asks once a second; let it read the last word
        await asyncio.to_thread(self._server.shutdown)
        self._server.server_close()

    # from the program

    async def sign(self, fresh: Callable[[], Awaitable]):
        """Waits for the person. `fresh()` makes the transaction, with everybody's signature but this one. Returns
        (transaction, signature).
        """
        self._fresh, self._answer = fresh, self._loop.create_future()
        try:
            return await self._answer
        finally:
            self._fresh = None

    def tell(self, text: str, end: bool = False, again: bool = False) -> None:
        """`again`: the person has to press the button once more; `end`: that was all."""
        self._state = {"text": text, "end": end, "again": again}

    # from the page

    def _serve(self, h: BaseHTTPRequestHandler, body: Optional[bytes]) -> None:
        way = f"/{self._secret}/"
        # another website can make a browser call this port, under its own name; it does not know the secret, and its name is not ours
        if h.headers.get("host") not in (f"localhost:{self.port}", f"127.0.0.1:{self.port}") or not h.path.startswith(way):
            return self._reply(h, 404, b"", "text/plain")
        what = h.path[len(way):]
        try:
            if body is None and what == "":
                nonce = secrets.token_urlsafe(16)
                facts = {"address": self.address, "network": self.network, "title": self.title, "shown": self.shown}
                html = PAGE.read_text(encoding="utf-8").replace("{{nonce}}", nonce).replace("{{facts}}", json.dumps(facts, ensure_ascii=False).replace("<", "\\u003c"))
                return self._reply(h, 200, html.encode(), "text/html; charset=utf-8", nonce)
            if body is None and what == "state":
                return self._json(h, self._state)
            if body is not None and what in ("transaction", "signed"):
                work = self._make() if what == "transaction" else self._take(base64.b64decode(json.loads(body)["transaction"], validate=True))
                return self._json(h, asyncio.run_coroutine_threadsafe(work, self._loop).result(60))
            self._reply(h, 404, b"", "text/plain")
        except Exception as e:  # noqa: BLE001 — the person at the page has to read it
            self._json(h, {"error": str(e) or type(e).__name__})

    async def _make(self) -> dict:
        if self._fresh is None:
            raise RuntimeError("Nothing is waiting for a signature now.")
        self._out = await self._fresh()
        return {"transaction": base64.b64encode(bytes(self._out)).decode()}

    async def _take(self, raw: bytes) -> dict:
        from solders.pubkey import Pubkey
        from solders.transaction import Transaction
        if self._out is None or self._answer is None or self._answer.done():
            raise RuntimeError("Nothing is waiting for a signature now.")
        back = Transaction.from_bytes(raw)
        if bytes(back.message) != bytes(self._out.message):
            raise RuntimeError("The wallet changed the transaction before it signed it, so the other signatures do not fit any more. Nothing was sent.")
        mine = back.signatures[[str(k) for k in back.message.account_keys].index(self.address)]
        if not mine.verify(Pubkey.from_string(self.address), bytes(back.message)):
            raise RuntimeError(f"That is not a signature of {self.address}. Nothing was sent.")
        self.tell("Signed. It is being sent now…")
        self._answer.set_result((self._out, mine))
        return {"ok": True}

    def _json(self, h, what: dict) -> None:
        self._reply(h, 200, json.dumps(what, ensure_ascii=False).encode(), "application/json")

    @staticmethod
    def _reply(h, code: int, body: bytes, kind: str, nonce: str = "") -> None:
        h.send_response(code)
        for k, v in {"content-type": kind, "content-length": str(len(body)), "cache-control": "no-store", "x-content-type-options": "nosniff", "referrer-policy": "no-referrer",
                     "content-security-policy": NO_FOREIGN_CODE.format(nonce or "none")}.items():
            h.send_header(k, v)
        h.end_headers()
        h.wfile.write(body)
