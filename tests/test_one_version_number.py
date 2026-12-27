"""The newest section of the CHANGELOG is the version; the package, the installer and the console say the same
one.
"""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_everything_says_the_version_of_the_newest_release():
    newest = re.search(r"^## v(\S+)", (ROOT / "CHANGELOG.md").read_text(), re.M).group(1)
    said = {"pyproject.toml": tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]}
    for part in ("titan_console", "scripts/setup_titan"):
        said[part] = re.search(r'^__version__ = "(.+)"', (ROOT / part / "__init__.py").read_text(), re.M).group(1)
    assert set(said.values()) == {newest}, said


def test_the_changelog_speaks_to_its_readers():
    """Its section becomes the text of the release: no word only we understand."""
    text = (ROOT / "CHANGELOG.md").read_text()
    assert not re.findall(r"RFP_\w+|SPEC v?\d|D-SPEC-\d+|\bINV-[A-Z]+|titan-docs/|\bW\d:", text)
