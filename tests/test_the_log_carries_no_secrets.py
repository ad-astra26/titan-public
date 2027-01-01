"""No line Titan writes to his log carries a key, a bot's token or a password, wherever the line comes from."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SAY = '''
import logging
def say(*_a, **_k):
    log = logging.getLogger("httpx")
    log.info("HTTP Request: %s %s", "POST", "https://rpc.example/?api-key=S3CRET-one&x=1")
    log.info("HTTP Request: POST https://api.telegram.org/bot123456:S3CRET_two/sendMessage")
    log.info("HTTP Request: POST https://a-new-provider.example/v2/S3CRET5-in-the-path-itself and a talk with S3CRET 6 in a form nobody knows")
    log.info("proxy http://someone:S3CRET3@proxy.example:80 answered; tokens=128 key=plain")
    try:
        raise RuntimeError("cannot reach https://rpc.example/?token=S3CRET-four")
    except RuntimeError:
        log.exception("search failed")
'''
AS_MAIN = SAY + '''
import importlib.util
spec = importlib.util.spec_from_file_location("titan_main", "scripts/titan_hcl.py")
main = importlib.util.module_from_spec(spec); spec.loader.exec_module(main)
main.setup_logging(); say()
'''
AS_WORKER = SAY + '''
import queue
from titan_hcl.orchestrator.core import _module_wrapper
_module_wrapper(say, "a_worker", queue.Queue(), queue.Queue(), {})
'''


@pytest.mark.parametrize("program", [AS_MAIN, AS_WORKER], ids=["the main program", "a worker"])
def test_what_is_secret_is_masked_and_the_line_stays(program, tmp_path):
    (tmp_path / ".titan").mkdir()
    (tmp_path / ".titan" / "secrets.toml").write_text('[network]\nrpc_url = "https://a-new-provider.example/v2/S3CRET5-in-the-path-itself"\n'
                                                      '[a]\nphrase = "S3CRET 6 in a form nobody knows"\nmodel = "plain"\n')
    out = subprocess.run([sys.executable, "-c", program], cwd=ROOT, capture_output=True, text=True, timeout=90, env={**os.environ, "HOME": str(tmp_path)})
    log = out.stdout + out.stderr
    assert "S3CRET" not in log
    assert "POST https://rpc.example/?api-key=***&x=1" in log, log[-2000:]
    assert "api.telegram.org/bot123456:***/sendMessage" in log
    assert "POST https://a-new-provider.example/v2/*** and a talk with ***" in log       # whatever stands in his file of secrets, in any form
    assert "http://***@proxy.example:80 answered; tokens=128 key=plain" in log       # a count and a plain word are no secrets
    assert "RuntimeError: cannot reach https://rpc.example/?token=***" in log        # also inside a traceback
