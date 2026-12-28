"""The maker signs the certificate with the wallet in his browser. A real browser opens the page that the tool
serves; the wallet in it is ours, made as the Wallet Standard says, and holds the maker's key. What a real
wallet does wrong now and then, this one does on demand.
"""
import asyncio
import base64
import http.client
import re

import pytest
from solders.message import Message
from solders.transaction import Transaction

from scripts import continue_titan as T
from tests.test_he_goes_on_with_a_new_key import him  # noqa: F401
from titan_hcl.chain.continuation import line_of
from titan_hcl.chain.wallet_page import WalletPage

WALLET = """
(() => {
  const show = () => {
    const wallet = { version: "1.0.0", name: "Test Wallet", icon: "data:,", chains: ["solana:devnet"], accounts: [], features: {
      "standard:connect": { version: "1.0.0", connect: async () => ({ accounts: [{ address: await theAddress(), publicKey: new Uint8Array(32), chains: ["solana:devnet"], features: [] }] }) },
      "solana:signTransaction": { version: "1.0.0", supportedTransactionVersions: ["legacy", 0], signTransaction: async ({ account, transaction, chain }) => {
        const answer = await theSignature(btoa(String.fromCharCode(...transaction)), account.address, chain);
        if (answer === "no") { const e = new Error("User rejected the request."); e.code = 4001; throw e; }
        return [{ signedTransaction: Uint8Array.from(atob(answer), (c) => c.charCodeAt(0)) }];
      } } } };
    const tell = (api) => api.register(wallet);
    dispatchEvent(new CustomEvent("wallet-standard:register-wallet", { detail: tell }));
    addEventListener("wallet-standard:app-ready", (e) => tell(e.detail));
  };
  setTimeout(show, WAIT);
})()
"""


def through_the_browser(change, maker, *, answers=(), addresses=(), wait=0, watch=None):
    """The maker at his browser: opens the address the tool shows, connects, presses the button until it is done.
    Returns what the page said and the certificate.
    """
    from playwright.async_api import Error, async_playwright
    said, answers, addresses, asked = [], list(answers), list(addresses), []

    async def sign(raw, address, chain):
        asked.append(chain)
        tx = Transaction.from_bytes(base64.b64decode(raw))
        how = answers.pop(0) if answers else "sign"
        if how == "no":
            return "no"
        if how == "changed":                                                     # a wallet that adds its own instruction, as some do for the fee
            m = tx.message
            keys = list(m.account_keys)
            return base64.b64encode(bytes(Transaction.new_unsigned(Message.new_with_blockhash([T._memo("fee", maker.pubkey())], keys[0], m.recent_blockhash)))).decode()
        sigs = list(tx.signatures)
        sigs[[str(k) for k in tx.message.account_keys].index(address)] = maker.sign_message(bytes(tx.message))
        return base64.b64encode(bytes(Transaction.populate(tx.message, sigs))).decode()

    async def run():
        url = asyncio.get_running_loop().create_future()
        tool = change()
        tool.say = lambda t: url.set_result(m[0]) if (m := re.search(r"http://localhost:\d+/\S+", t)) and not url.done() else None
        async with async_playwright() as p:
            try:
                browser = await p.chromium.launch()
            except Error as e:
                pytest.skip(f"no browser here: {str(e).splitlines()[0]}")
            page = await browser.new_page()
            problems = []
            page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
            await page.expose_function("theSignature", sign)

            async def address():
                return addresses.pop(0) if addresses else str(maker.pubkey())
            await page.expose_function("theAddress", address)
            await page.add_init_script(WALLET.replace("WAIT", str(wait)))
            work = asyncio.create_task(T.certify_with_a_wallet(tool, port=0))
            await asyncio.wait({work, url}, return_when=asyncio.FIRST_COMPLETED)
            if not url.done():
                await work
            await page.expose_function("heard", lambda line: said.append(line) if line else None)
            await page.goto(await url)
            await page.evaluate("""() => { const p = document.getElementById("say"); heard(p.textContent);       // every word of the page, however short it stands
                new MutationObserver(() => heard(p.textContent)).observe(p, { childList: true, characterData: true, subtree: true }); }""")
            for _ in range(400):
                line = await page.inner_text("#say")
                if watch:
                    await watch(page, line)
                if line.startswith("Done.") or work.done():
                    break
                b = page.locator("#act button:enabled")
                if await b.count():
                    await b.first.click(timeout=1000)
                await asyncio.sleep(0.03)
            certificate = await asyncio.wait_for(work, 10)
            await browser.close()
            assert not problems, problems
            return certificate
    return said, asyncio.run(run()), asked


@pytest.fixture
def ready(him):  # noqa: F811
    change, net, chain, old, maker, _seen, _sign, _data = him
    asyncio.run(change().prepare("His maker wants <b>a new key</b> for him."))
    return change, net, chain, old, maker


def test_the_certificate_is_signed_in_the_browser(ready):
    change, _net, chain, old, maker = ready
    seen = {}

    async def watch(page, _line):
        seen.setdefault("text", await page.inner_text("main"))
    said, certificate, asked = through_the_browser(change, maker, wait=700, watch=watch)
    assert asyncio.run(line_of(str(old.pubkey()), chain)).chapters[0].ended_by == certificate and certificate in said[-1]
    assert asked == ["solana:devnet"] and "Looking for your wallet" in said[0], "it goes on listening for a wallet that starts late"
    assert "<b>a new key</b>" in seen["text"] and str(old.pubkey()) in seen["text"] and str(maker.pubkey()) in seen["text"]
    assert "OKX Wallet cannot sign here" in seen["text"], "on the test network some wallets speak of too little SOL, and nobody would know why"


def test_what_goes_wrong_is_said_and_can_be_tried_again(ready):
    change, net, chain, old, maker = ready
    real, late = net.send, [True]

    async def send(raw):
        if late and b"CONTINUATION" in raw:
            late.clear()
            raise T.TooLate("Solana did not take it: Blockhash not found")
        return await real(raw)
    net.send = send
    said, certificate, asked = through_the_browser(change, maker, addresses=[str(old.pubkey())], answers=["no", "changed", "sign", "sign"])
    text = "\n".join(said)
    for what in ("Choose the account " + str(maker.pubkey()), "You declined it in Test Wallet", "The wallet changed the transaction", "sign once more", "Done."):
        assert what in text, (what, said)
    assert len(asked) == 4 and sum(b"CONTINUATION" in raw for raw in chain.txs.values()) == 1
    assert asyncio.run(line_of(str(old.pubkey()), chain)).chapters[0].ended_by == certificate


def test_only_the_page_itself_is_let_in():
    """Another website open in the same browser can call this port; it must get nothing."""
    async def run():
        async with WalletPage(address="A", network="devnet", title="t", shown={}, port=0) as page:
            assert page._server.server_address[0] == "127.0.0.1"
            way = page.url.split(str(page.port), 1)[1]

            def ask(method, path, host):
                c = http.client.HTTPConnection("127.0.0.1", page.port, timeout=5)
                c.request(method, path, body=b"{}" if method == "POST" else None, headers={"host": host})
                r = c.getresponse()
                return r.status, r.read(), r.headers
            here = f"localhost:{page.port}"
            status, body, headers = await asyncio.to_thread(ask, "GET", way, here)
            assert status == 200 and "default-src 'none'" in headers["content-security-policy"]
            for method, path, host in (("GET", way, f"evil.example:{page.port}"), ("GET", "/", here), ("POST", "/transaction", here), ("POST", way + "transaction", "evil.example")):
                assert (await asyncio.to_thread(ask, method, path, host))[:2] == (404, b"")
            assert b"Nothing is waiting" in (await asyncio.to_thread(ask, "POST", way + "transaction", here))[1]
    asyncio.run(run())
