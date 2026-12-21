"""test_guardian_hcl_spawn_rs_phase6 — verify the kernel-rs spawn.rs change."""
import pathlib


SPAWN_RS = pathlib.Path(__file__).resolve().parent.parent / "titan-rust" / \
    "crates" / "titan-kernel-rs" / "src" / "spawn.rs"


def _body_of(src: str, fn_name: str) -> str:
    """The source of one top-level Rust fn: from its signature to the next top-level `fn`."""
    import re
    start = re.search(rf"^(pub )?fn {fn_name}\(", src, re.MULTILINE).start()
    following = re.search(r"^(pub )?fn \w+\(", src[start + 1:], re.MULTILINE)
    return src[start:start + 1 + following.start()] if following else src[start:]


def test_the_kernel_spawns_three_python_peers_each_from_its_own_script():
    """made `scripts/guardian_hcl.py` the supervisor child of kernel-rs. This test still said `scripts/titan_hcl.py`
    is never a spawn target. What holds today: three spawn functions, one script each, and none of them the
    retired `--server` form. The 's shutdown contract names the same three as the kernel's own children ("kernel
    EXPLICITLY SIGTERMs substrate + guardian_hcl + titan_hcl + titan_hcl_api", shutdown sequence).
    """
    assert SPAWN_RS.exists(), f"missing {SPAWN_RS}"
    src = SPAWN_RS.read_text()
    peers = {
        "spawn_guardian_hcl": "scripts/guardian_hcl.py",
        "spawn_titan_hcl": "scripts/titan_hcl.py",
        "spawn_titan_hcl_api_inner": "scripts/titan_hcl_api.py",
    }
    for fn_name, script in peers.items():
        body = _body_of(src, fn_name)
        scripts_spawned = [other for other in peers.values() if f'.arg("{other}")' in body]
        assert scripts_spawned == [script], f"{fn_name} spawns {scripts_spawned}, expected only {script}"
    # exactly these three Python entry points in the whole file — a fourth is a decision, not an edit
    import re
    assert sorted(re.findall(r'\.arg\("(scripts/[^"]+)"\)', src)) == sorted(peers.values())
    assert '.arg("--server")' not in src, (
        "the pre-Phase-6 `titan_hcl.py --server` entry is back")


def test_spawn_rs_renamed_function_and_field():
    src = SPAWN_RS.read_text()
    assert "pub fn spawn_guardian_hcl(" in src
    assert "pub spawn_guardian_hcl: bool" in src
    # Old names purged
    assert "pub fn spawn_python_main(" not in src
    assert "pub spawn_python_main: bool" not in src


def test_spawn_rs_daemon_name_is_guardian_hcl():
    """The build_child_env call passes 'guardian_hcl' as the daemon name so TITAN_DAEMON_NAME=guardian_hcl in the
    child environment.
    """
    src = SPAWN_RS.read_text()
    assert 'build_child_env("guardian_hcl")' in src
    assert 'build_child_env("titan_HCL")' not in src, (
        "Phase 6: the spawned child is guardian_hcl, not titan_HCL")
