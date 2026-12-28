"""After a full backup has been paid and sent, his copy of it (what the next one is compared with) is made from
the files on disk. In memory it was the whole backup, 7 GB for a grown Titan: the worker would be stopped
right after the payment, without the copy, and would have to pay for a full backup again.
"""
import os
import tracemalloc

from titan_hcl.logic.backup import RebirthBackup
from titan_hcl.logic.backup_upload_pipeline import TierFileSpec, build_tier


def test_the_copy_of_a_full_backup_is_made_in_pieces(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    with open("data/large.bin", "wb") as f:
        for _ in range(64):
            f.write(os.urandom(1 << 20))
    his = RebirthBackup(network_client=None, config={}, titan_id="luna", full_config={})
    r = build_tier(tier="personality", event_id="e", event_type="baseline", specs=[TierFileSpec(source_path="data/large.bin", arc_name="large.bin")],
                   baseline_resolver=None, scratch_dir=str(tmp_path / "s"), titan_id="luna")
    assert r.error is None
    tracemalloc.start()
    assert his._advance_mirror_from_tarballs([r.tarball_path], "e") == 1
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert open(os.path.join(his._baseline_working_dir(), "large.bin"), "rb").read() == open("data/large.bin", "rb").read()
    assert peak < 24 << 20, f"{peak >> 20} MB for a file of 64 MB"
    assert os.listdir(tmp_path / "s") == [os.path.basename(r.tarball_path)], "nothing unpacked stays behind"
