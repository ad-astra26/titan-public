"""A website sends its pages packed in a way the visitor says it can unpack. He said "Brotli" also where the
package for it is not installed, and would have read noise instead of the page, without a word in the log.
"""
import asyncio
import gzip
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from titan_hcl.logic.sage.researcher import StealthSageResearcher

pytestmark = pytest.mark.usefixtures("titan_data_dir")
TEXT = "The bridge over the river was finished in the year 1402 and carries thirty statues. " * 8


def test_he_asks_only_for_packings_he_can_open():
    asked = []

    class Site(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.headers.get("Accept-Encoding"))
            page = gzip.compress(f"<html><body><article><h1>A bridge</h1><p>{TEXT}</p></article></body></html>".encode())
            self.send_response(200)
            for name, value in (("Content-Type", "text/html; charset=utf-8"), ("Content-Encoding", "gzip"), ("Content-Length", str(len(page)))):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *_):
            pass

    site = HTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=site.serve_forever, daemon=True).start()
    try:
        read = asyncio.run(StealthSageResearcher({"searxng_host": "http://127.0.0.1:1"})._fast_scrape(f"http://127.0.0.1:{site.server_port}/bridge"))
    finally:
        site.shutdown()
        site.server_close()
    assert "thirty statues" in read
    with httpx.Client() as client:
        assert asked == [client.headers["accept-encoding"]], "he asked for more than the packages here can unpack"
