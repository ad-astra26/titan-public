"""In 20 minutes the machine read 333 GB from its disk and answered nobody. And a model that cannot use tools
refused every question of his: "does not support tools".
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan import inference  # noqa: E402

GB = 1024 ** 3


@pytest.mark.parametrize("memory_gb, card, warns", [(6, False, True), (8, False, False), (6, True, False)])
def test_the_installer_says_when_they_do_not_fit(monkeypatch, tmp_path, memory_gb, card, warns):
    class Ollama(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"models": [
                {"name": "cannot", "size": 1, "capabilities": ["completion"]}, {"name": "small", "size": int(1.4 * GB), "capabilities": ["completion", "tools"]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(inference, "OLLAMA_DEFAULT_HOST", url)
    for f in (inference.ollama_models, inference._ollama_tags):
        monkeypatch.setattr(f, "__defaults__", (url, 2.0))
    real_read, real_exists = Path.read_text, Path.exists
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: f"MemTotal: {memory_gb * 1024 * 1024} kB\n" if str(self) == "/proc/meminfo" else real_read(self, *a, **k))
    monkeypatch.setattr(Path, "exists", lambda self, *a, **k: card if str(self) in ("/dev/nvidia0", "/dev/kfd") else real_exists(self, *a, **k))
    (tmp_path / "titan_hcl").mkdir()
    (tmp_path / "titan_hcl" / "config.toml").write_text((ROOT / "titan_hcl" / "config.toml.example").read_text())
    said = inference._wire_local_ollama(tmp_path)
    server.shutdown()
    assert said[0].severity == "ok" and "small" in said[0].detail
    assert [r.name for r in said[1:]] == (["ollama_memory"] if warns else [])
