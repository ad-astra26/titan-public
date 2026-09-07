"""The reserve is useless unless the PRODUCT builds one. This is the call-site gate."""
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
            "kernel.py constructs DiskHealthMonitor WITHOUT reserve=."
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
    """A 5 GB file under data/ would be packed into every backup tarball and shipped to Arweave; inside the repo it
    would reach the whole fleet through git.
    """
    src = KERNEL.read_text()
    idx = src.find("DiskReserve(")
    assert idx != -1
    window = src[idx:idx + 400]
    assert "~/.titan" in window, "the reserve must live outside the repo and outside data/"
    assert "data/" not in window.split("path=")[1][:120]
