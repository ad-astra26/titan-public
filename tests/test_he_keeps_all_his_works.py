""""""
import asyncio
import os
import shutil
import subprocess
import wave

import pytest

from titan_hcl.logic.agency.helpers import keep_works
from titan_hcl.logic.agency.helpers.art_generate import ArtGenerateHelper
from titan_hcl.logic.agency.helpers.audio_generate import AudioGenerateHelper

FEELS = {"body": [0.5] * 5, "mind": [0.6] * 5, "spirit": [0.4] * 5}


def _sound(path, day, seconds=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes(bytes(range(256)) * int(8000 * seconds / 128))
    os.utime(path, (day * 86400.0, day * 86400.0))


def _older(folder, count, seconds=1):
    for i in range(count):
        _sound(folder / f"trinity_{i:03}.wav", 20000 + i, seconds)


def _seconds(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout)


def _plays(tmp_path):
    helper = AudioGenerateHelper(output_dir=str(tmp_path), media_queue_dir=str(tmp_path / "queue"), max_duration=30, sample_rate=8000)
    made = asyncio.run(helper.execute({"mode": "trinity", "duration": 2, **FEELS}))
    assert made["success"], made
    return made


def test_the_first_picture_is_still_there_after_the_151st(tmp_path):
    folder = tmp_path / "expression_art"
    folder.mkdir(parents=True)
    for i in range(155):
        (folder / f"old_{i:03}.jpg").write_bytes(b"x")
        os.utime(folder / f"old_{i:03}.jpg", (1e9 + i, 1e9 + i))
    made = asyncio.run(ArtGenerateHelper(output_dir=str(tmp_path)).execute({"trinity_snapshot": FEELS}))
    assert made["success"], made
    assert len(list(folder.glob("old_*.jpg"))) == 155


def test_older_music_becomes_a_small_file_with_its_own_day(tmp_path):
    folder = tmp_path / "expression_audio"
    _older(folder, keep_works.LARGE_SOUNDS + 1)
    first = folder / "trinity_000"
    _plays(tmp_path)
    small = first.with_suffix(".mp3")
    assert not first.with_suffix(".wav").exists() and small.exists()
    assert small.stat().st_mtime == 20000 * 86400.0 and _seconds(small) == pytest.approx(1.0, abs=0.2)
    names = {p.stem for p in folder.iterdir()}
    assert {f"trinity_{i:03}" for i in range(keep_works.LARGE_SOUNDS + 1)} <= names, "one of his pieces is gone"
    assert len(list(folder.glob("*.wav"))) == keep_works.LARGE_SOUNDS
    assert not list(folder.glob("*.part"))


@pytest.mark.parametrize("ffmpeg", ["none", "fails", "half"])
def test_without_a_whole_small_file_the_large_one_stays(tmp_path, monkeypatch, ffmpeg):
    folder, tools = tmp_path / "expression_audio", tmp_path / "bin"
    _older(folder, keep_works.LARGE_SOUNDS + 2, seconds=2)
    tools.mkdir()
    if ffmpeg != "none":
        half = f'for last; do :; done; exec {shutil.which("ffmpeg")} -v error -y -f lavfi -i anullsrc=r=8000 -t 0.8 -f mp3 "$last"'
        (tools / "ffmpeg").write_text(f"#!/bin/bash\n{'exit 1' if ffmpeg == 'fails' else half}\n")
        (tools / "ffmpeg").chmod(0o755)
        for tool in ("ffprobe", "nice"):
            (tools / tool).symlink_to(shutil.which(tool))
    monkeypatch.setenv("PATH", str(tools))
    _plays(tmp_path)
    assert len(list(folder.glob("trinity_0*.wav")) + list(folder.glob("trinity_1??.wav"))) == keep_works.LARGE_SOUNDS + 2
    assert not list(folder.glob("*.mp3")) and not list(folder.glob("*.part"))


def test_his_small_files_are_shown_and_served(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from titan_hcl.api import dashboard
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "data/studio_exports/expression_audio"
    _sound(folder / "new.wav", day=20002)
    _sound(folder / "old.wav", day=20001)
    (folder / "old.wav").rename(folder / "old.mp3")
    app = FastAPI()
    app.include_router(dashboard.router)
    app.get("/works")(dashboard.creative_works)
    with TestClient(app) as web:
        got = web.get("/works", params={"work_type": "audio", "limit": 10}).json()["data"]
        assert [i["file_path"].rsplit("/", 1)[1] for i in got["items"]] == ["new.wav", "old.mp3"] and got["audio_total"] == 2
        assert all(web.get(i["media_url"]).status_code == 200 for i in got["items"])


def _studio(tmp_path):
    from titan_hcl.expressive.studio import StudioCoordinator
    # a settings file from before still names the old limits
    studio = StudioCoordinator({"output_path": str(tmp_path), "default_resolution": 64, "highres_resolution": 64, "max_particles": 50, "nft_composite_enabled": False,
                                "meditation_retention": 1, "epoch_retention": 1, "eureka_retention": 1})
    for d in ("meditation", "epoch", "eureka"):
        (tmp_path / d).mkdir(exist_ok=True)
        for i in range(60):
            work = tmp_path / d / f"older_{i:02}.jpg"
            work.write_bytes(b"a picture")
            (tmp_path / d / f"older_{i:02}.jpg.json").write_text(f'{{"n": {i}}}')
            for f in (work, tmp_path / d / f"older_{i:02}.jpg.json"):
                os.utime(f, (20000 * 86400.0 + i, 20000 * 86400.0 + i))
    return studio


@pytest.mark.parametrize("folder, make", [
    ("meditation", lambda s: s.generate_meditation_art("ab" * 32, 10, 5)),
    ("epoch", lambda s: s.generate_epoch_bundle("ab" * 32, 10, 5, 1.0)),
    ("eureka", lambda s: s.express_eureka("water remembers", "water", [], "ab" * 32, 10)),
])
def test_his_studio_keeps_everything_too(tmp_path, folder, make):
    studio = _studio(tmp_path)
    asyncio.run(make(studio))
    now = {f.name for f in (tmp_path / folder).iterdir()}
    assert {f"older_{i:02}.jpg{end}" for i in range(60) for end in ("", ".json")} <= now and len(now) > 120, "a new one, and every older one with what is written beside it"


def test_the_gallery_opens_only_what_it_shows(tmp_path):
    studio = _studio(tmp_path)
    (tmp_path / "epoch" / "older_10.jpg.json").write_text("{broken")
    shown = studio.get_gallery("meditation", limit=3)
    assert [(w["filename"], w["metadata"]["n"]) for w in shown] == [("older_59.jpg", 59), ("older_58.jpg", 58), ("older_57.jpg", 57)]
    assert len(studio.get_gallery("all", limit=500)) == 180
