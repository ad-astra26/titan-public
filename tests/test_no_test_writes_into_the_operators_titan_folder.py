"""No test may write into the real `~/.titan`: a Titan's keys, his console's login, the messages waiting for his
maker's phone.
"""
import os

import pytest

from tests.test_no_test_reaches_a_live_titans_api_or_bus import _blamed, _run_probe

INNOCENT = "\ndef test_an_innocent_test_after_it():\n    assert True\n"
WRITES = {
    "a new file": '(T / "new").write_text("x")',
    "one more line": 'open(T / "there", "a").write("x")',
    "through os.open": 'os.close(os.open(T / "new", os.O_CREAT | os.O_WRONLY))',
    "a rename into it": '(tmp_path / "x").write_text(""); os.replace(tmp_path / "x", T / "there")',
    "a removal": 'os.remove(T / "there")',
    "a new folder": '(T / "devices" / "phone").mkdir(parents=True)',
    "a database": '__import__("sqlite3").connect(T / "new.db")',
}


@pytest.fixture
def probe(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".titan").mkdir(parents=True)
    (home / ".titan" / "there").write_text("old")
    monkeypatch.setenv("HOME", str(home))

    def run(line):
        source = f"import os\nfrom pathlib import Path\nT = Path(os.path.expanduser('~')) / '.titan'\n\ndef test_it(tmp_path):\n    try:\n        {line}\n    except Exception:\n        pass\n{INNOCENT}"
        return _run_probe(tmp_path, source), sorted(p.name for p in (home / ".titan").rglob("*")), (home / ".titan" / "there").read_text()
    return run


@pytest.mark.parametrize("how", WRITES)
def test_a_write_is_refused_and_the_test_is_named(probe, how):
    out, files, there = probe(WRITES[how])
    assert len(_blamed(out)) == 1 and "::test_it" in _blamed(out)[0], out[-2500:]
    assert files == ["there"] and there == "old"


@pytest.mark.parametrize("line", ['(T / "there").read_text()', 'T.mkdir(exist_ok=True)', 'os.environ["HOME"] = str(tmp_path); (tmp_path / ".titan").mkdir(); (tmp_path / ".titan" / "x").write_text("")'])
def test_reading_and_a_home_of_ones_own_are_fine(probe, line):
    out, _files, _there = probe(line)
    assert _blamed(out) == [], out[-2500:]
