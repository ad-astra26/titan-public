"""The reserve is useless unless the PRODUCT builds one. This is the call-site gate.

`test_disk_reserve_release_prevents_shutdown.py` proves the mechanism works when a reserve is
handed to the monitor. It cannot prove that anything ever hands one over — and an unwired
safety mechanism with a green suite is precisely the false green our rules name as the worst
failure a system can have: the disk fills, nothing is held back, and the tests still pass.

So this asserts on `kernel.py`'s construction site by parsing it, not by grepping strings:
delete `reserve=` from the `DiskHealthMonitor(...)` call and this goes red.

⚠️ Its limit, stated rather than papered over: this proves the ARGUMENT is passed, not that a
booting T1 arms a real file. That claim is only closeable against a live instance —
`GET /health` → `disk.reserve.armed is True` with `allocated_bytes` matching real blocks on
disk. Recorded in the ledger as the live gate this offline test cannot replace.
"""
import ast
import pathlib

KERNEL = pathlib.Path(__file__).resolve().parents[1] / "titan_hcl" / "core" / "kernel.py"


def _disk_health_calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            if name == "DiskHealthMonitor":
                yield node


def test_kernel_constructs_the_monitor_with_a_reserve():
    tree = ast.parse(KERNEL.read_text())
    calls = list(_disk_health_calls(tree))
    assert calls, "kernel.py no longer constructs a DiskHealthMonitor at all"
    for call in calls:
        kwargs = {k.arg for k in call.keywords}
        assert "reserve" in kwargs, (
            "kernel.py constructs DiskHealthMonitor WITHOUT reserve= — mainnet is running "
            "with no capacity held back for it, which is the 2026-09-05 incident restored."
        )


def test_kernel_arms_the_reserve_at_boot():
    """Passing a reserve that was never armed reserves nothing."""
    src = KERNEL.read_text()
    tree = ast.parse(src)
    armed = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and getattr(n.func, "attr", None) == "arm"
    ]
    assert armed, "kernel.py never calls .arm() — the reserve file is never allocated"


def test_the_reserve_is_not_written_inside_the_repo_or_data_dir():
    """A 5 GB file under data/ would be packed into every backup tarball and shipped to
    Arweave; inside the repo it would reach the whole fleet through git."""
    src = KERNEL.read_text()
    idx = src.find("DiskReserve(")
    assert idx != -1
    window = src[idx:idx + 400]
    assert "~/.titan" in window, "the reserve must live outside the repo and outside data/"
    assert "data/" not in window.split("path=")[1][:120]
