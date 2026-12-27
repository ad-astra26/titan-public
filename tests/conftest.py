"""Project-wide pytest configuration."""
from __future__ import annotations

import os

os.environ["INFRA_SHARED_SOCKET"] = "/nonexistent/no-counting-in-tests"      # no test's call is booked on our projects' shared credit (scripts/shared_call.py)
import sys

import pytest

import titan_hcl as _titan_hcl_pkg  # noqa: F401  (import for its side effect on sys.modules)


import atexit as _atexit  # noqa: E402
import shutil as _shutil  # noqa: E402
import tempfile as _tempfile  # noqa: E402

import titan_hcl.params as _titan_params  # noqa: E402

_NO_OPERATOR_SECRETS_DIR = _tempfile.mkdtemp(prefix="titan-tests-own-secrets-")
_atexit.register(_shutil.rmtree, _NO_OPERATOR_SECRETS_DIR, True)
_titan_params._SECRETS_PATH = os.path.join(_NO_OPERATOR_SECRETS_DIR, "secrets.toml")  # isolation-ok: the WHOLE run is cut off from the operator's secrets, on purpose
_remove = os.remove          # bound at import: tests patch `os` functions globally


def _missing_config_banner():
    """"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = os.path.join(root, "titan_hcl", "config.toml")
    if os.path.exists(cfg):
        return []
    src = os.path.join(root, "titan_hcl", "config.toml.example")
    have_src = os.path.exists(src)
    return [
        "",
        "\u26a0\ufe0f  titan_hcl/config.toml is ABSENT from this worktree (it is gitignored).",
        "   Config-dependent tests will fail here with misleading assertion errors",
        "   (measured: 4x `assert 0 == 1` that look like a broken daily-gate).",
        "   Fix:  cp %s %s" % (src, cfg) + ("" if have_src else "   [source NOT found]"),
        "",
    ]


def pytest_report_header(config):
    return _missing_config_banner()


def pytest_configure(config):
    """Also write the banner straight to stderr."""
    lines = _missing_config_banner()
    if lines:
        sys.stderr.write("\n".join(lines) + "\n")
        sys.stderr.flush()
    config.addinivalue_line(
        "markers",
        "live_titan: a check against a RUNNING Titan (its API port or sockets) — skipped unless TITAN_LIVE_CHECK=1")


@pytest.fixture(autouse=True)
def _disable_live_shm_config_reads(monkeypatch):
    """Force tests onto the config bootstrap path."""
    monkeypatch.setenv("TITAN_CONFIG_SHM_READ", "0")
    import titan_hcl.params as _params
    # Drop any SHM reader/root state a prior test may have cached. `monkeypatch.setattr` (not a bare
    # assignment) so whatever the test — or the product code it drives — caches into these two
    # module globals is undone at teardown instead of leaking into the next test's process state.
    _params._shm_readers.clear()
    monkeypatch.setattr(_params, "_shm_root", None)
    monkeypatch.setattr(_params, "_shm_unavailable", False)
    yield


@pytest.fixture(autouse=True)
def _disable_imw_for_tests(monkeypatch):
    from titan_hcl.persistence.config import IMWConfig
    from titan_hcl.persistence import writer_client as _wc

    def _disabled(cls):
        return cls.from_dict({"enabled": False, "mode": "disabled"})

    monkeypatch.setattr(
        IMWConfig, "from_titan_config", classmethod(_disabled)
    )
    _wc.reset_client()
    yield
    _wc.reset_client()


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_REPO_ROOT, "data")


def _data_is_repo_local() -> bool:
    real = os.path.realpath(_DATA_DIR)
    return os.path.isdir(real) and (real + os.sep).startswith(os.path.realpath(_REPO_ROOT) + os.sep)


# Bound at import: the detector runs in teardown while a test's monkeypatches can still be active (the shared
# `monkeypatch` fixture is torn down after this one), and tests DO patch `os.path.abspath` & co. globally.
_scandir = os.scandir


def _snapshot_data() -> dict:
    """{relpath: (mtime_ns, size)} for files, {relpath/: None} for dirs — symlinks inside not followed. Pure string
    paths (no os.path.* calls), so a test's patched os.path cannot break the snapshot.
    """
    snap: dict = {}
    stack = [_DATA_DIR]
    while stack:
        d = stack.pop()
        try:
            entries = list(_scandir(d))
        except (FileNotFoundError, NotADirectoryError):
            continue
        for e in entries:
            rel = "data" + e.path[len(_DATA_DIR):]
            if "__pycache__" in rel:
                continue
            try:
                if e.is_dir(follow_symlinks=False):
                    snap[rel + "/"] = None
                    stack.append(e.path)
                else:
                    st = e.stat(follow_symlinks=False)
                    snap[rel] = (st.st_mtime_ns, st.st_size)
            except FileNotFoundError:
                continue
    return snap


def _diff_data(before: dict, after: dict) -> list:
    out = [f"created  {p}" for p in sorted(after.keys() - before.keys())]
    out += [f"deleted  {p}" for p in sorted(before.keys() - after.keys())]
    out += [f"modified {p}" for p in sorted(before.keys() & after.keys()) if before[p] != after[p]]
    return out


_DATA_GUARD = {"on": None, "last": None}


def _data_guard_on() -> bool:
    if _DATA_GUARD["on"] is None:
        _DATA_GUARD["on"] = _data_is_repo_local()
        if not _DATA_GUARD["on"]:
            sys.stderr.write(
                "\n\u26a0\ufe0f  data/ resolves OUTSIDE this checkout (%s) — the LIVE runtime state.\n"
                "   Tests that write under data/ would corrupt it, and the per-test data/ write detector\n"
                "   cannot tell their writes from the running Titan's. Run the suite in a worktree.\n\n"
                % os.path.realpath(_DATA_DIR))
    return _DATA_GUARD["on"]


def _data_is_live_runtime_state() -> bool:
    """`data/` exists and resolves OUTSIDE this checkout — the shared checkout's symlink to the running Titan's
    state.
    """
    real = os.path.realpath(_DATA_DIR)
    return os.path.exists(real) and not (real + os.sep).startswith(os.path.realpath(_REPO_ROOT) + os.sep)


def pytest_sessionstart(session):
    if _data_is_live_runtime_state():
        import pytest as _pytest
        _pytest.exit(
            "REFUSED — this checkout's data/ resolves to %s, the LIVE Titan runtime state.\n"
            "Tests write under data/, and here that is the running Titan's memory. Nothing was run.\n"
            "Run the suite in a session worktree instead:\n"
            "    git -C %s worktree add ../titan-<slug> -b session/<date>_<slug> origin/titan-v6"
            % (os.path.realpath(_DATA_DIR), _REPO_ROOT),
            returncode=4)
    if _data_guard_on():
        _DATA_GUARD["last"] = _snapshot_data()


def pytest_sessionfinish(session, exitstatus):
    if _DATA_GUARD["on"] and _DATA_GUARD["last"] is not None:
        changed = _diff_data(_DATA_GUARD["last"], _snapshot_data())
        if changed:
            sys.stderr.write("\n\U0001F534 data/ changed AFTER the last test (a session-scoped fixture's teardown?):\n   "
                             + "\n   ".join(changed[:50]) + "\n")
            session.exitstatus = 1


@pytest.fixture(autouse=True)
def _no_writes_under_repo_data():
    if not _data_guard_on():
        yield
        return
    before = _snapshot_data()
    last = _DATA_GUARD["last"]
    _DATA_GUARD["last"] = before
    early = _diff_data(last, before) if last is not None else []
    yield
    after = _snapshot_data()
    _DATA_GUARD["last"] = after
    changed = _diff_data(before, after)
    msg = []
    if early:
        msg.append("data/ was changed BEFORE this test's function scope — by collection (a module-level write) or a "
                   "module/class/session fixture (under xdist possibly a concurrent worker):\n   " + "\n   ".join(early[:50]))
    if changed:
        msg.append("this test wrote under the repo's data/ (in the shared checkout that is the LIVE Titan's state) — "
                   "inject a tmp_path into the product object's persistence path:\n   " + "\n   ".join(changed[:50]))
    if msg:
        pytest.fail("\n".join(msg), pytrace=False)


@pytest.fixture(autouse=True)
def _each_test_starts_without_secrets():
    """Whatever a test wrote through `params.update_secret` into the run's own secrets file is gone before the next.
    🔒 Only the two fixed names inside THIS process's own temp directory are ever removed — never
    `params._SECRETS_PATH` as it stands at teardown: a test may have pointed that anywhere, the operator's real
    file included.
    """
    yield
    for leftover in (os.path.join(_NO_OPERATOR_SECRETS_DIR, "secrets.toml"), os.path.join(_NO_OPERATOR_SECRETS_DIR, "secrets.toml.tmp")):
        try:
            _remove(leftover)
        except OSError:
            pass


@pytest.fixture
def config_served_from_file(monkeypatch):
    """OPT-IN. Returns `use(path)`: from then on, in this test, the product's config (`titan_hcl.params.get_params`,
    on the bootstrap path every test runs on) is EXACTLY the TOML file at `path` (or the dict given) — nothing
    from the checkout's `titan_params.toml` / `config.toml`, nothing from any secrets file. A missing file is an
    empty config.
    """
    import copy
    import tomllib

    from titan_hcl import params
    served = {"path": None}

    def the_given_file_only(base_dir=None):
        path = served["path"]
        if isinstance(path, dict):          # a test that hands its object a config DICT is served a copy of that dict
            return copy.deepcopy(path)
        if not path or not os.path.isfile(path):
            return {}
        with open(path, "rb") as f:
            return tomllib.load(f)

    monkeypatch.setattr(params, "_bootstrap_merge", the_given_file_only)

    def use(path):
        served["path"] = path if isinstance(path, dict) or path is None else str(path)

    return use


@pytest.fixture
def gateway_configured_by_its_own_file(monkeypatch, config_served_from_file):
    """OPT-IN, for test files that build a `SocialXGateway`: the config served is the `config_path` the most recently
    constructed gateway was given (see `config_served_from_file`).
    """
    import inspect

    from titan_hcl.logic.social_x_gateway import SocialXGateway
    real_init = SocialXGateway.__init__
    signature = inspect.signature(real_init)

    def init(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        config_served_from_file(bound.arguments["config_path"])
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(SocialXGateway, "__init__", init)


@pytest.fixture
def mirror_configured_by_its_own_dict(monkeypatch, config_served_from_file):
    """OPT-IN, for test files that build an `OffhostMirror` (directly or through the backup worker):
    `OffhostMirror(config)` has not read its `config` argument since `2c43f78db` — it reads
    `get_params("backup")["mirror"]`. The dict the most recently constructed mirror was given is served through
    that path (see `config_served_from_file`).
    """
    from titan_hcl.logic.offhost_mirror import OffhostMirror
    real_init = OffhostMirror.__init__

    def init(self, config):
        config_served_from_file(config)
        real_init(self, config)

    monkeypatch.setattr(OffhostMirror, "__init__", init)


import itertools as _itertools  # noqa: E402

from titan_hcl.core import state_registry as _state_registry  # noqa: E402

_OWN_SHM_DIR = _tempfile.mkdtemp(prefix="titan-tests-own-shm-")
_atexit.register(_shutil.rmtree, _OWN_SHM_DIR, True)
_own_shm_counter = _itertools.count()


def _live_shm_roots() -> set:
    """"""
    env = {k: os.environ.pop(k) for k in ("TITAN_SHM_ROOT", "TITAN_ID") if k in os.environ}
    try:
        ambient = str(_state_registry.resolve_shm_root())
    finally:
        os.environ.update(env)
    return {os.path.realpath(ambient), os.path.realpath("/dev/shm/titan_T1")}


_LIVE_SHM_ROOTS = tuple(sorted(_live_shm_roots()))
_SHM_PATH_EVENTS = frozenset({"os.rename", "os.mkdir", "os.remove", "os.rmdir", "os.truncate", "os.symlink", "os.link",
                              "os.chmod", "os.utime", "os.listdir", "os.scandir",
                              "shutil.rmtree", "shutil.copyfile", "shutil.move"})
_SHM_WHOLE_DIRECTORY = frozenset({"os.mkdir", "os.rmdir", "os.listdir", "os.scandir", "shutil.rmtree"})
_shm_refusals = None            # the running test's refusals; None between tests
_isdir, _dirname, _fsdecode = os.path.isdir, os.path.dirname, os.fsdecode      # bound now: tests patch `os` globally


def _not_this_tests_to_touch(event: str, path: str):
    for root in _LIVE_SHM_ROOTS:
        if path == root or path.startswith(root + "/"):
            return "the LIVE Titan's shared memory"
    if _dirname(path) == "/dev/shm" and event not in _SHM_WHOLE_DIRECTORY and not _isdir(path):
        return "a /dev/shm file outside every Titan's root (every process on this box shares it)"
    return None


def _shm_audit(event, args):
    if event == "open":
        paths = args[:1]
    elif event in _SHM_PATH_EVENTS:
        paths = args
    else:
        return
    for path in paths:
        if not isinstance(path, (str, bytes)):
            continue
        path = _fsdecode(path)
        if not path.startswith("/dev/shm"):
            continue
        why = _not_this_tests_to_touch(event, path)
        if why:
            if _shm_refusals is not None:
                _shm_refusals.append(f"{event} {path} — {why}")
            raise RuntimeError(f"a test process touched {why}: {event} {path} (refused, nothing was read or written)")


sys.addaudithook(_shm_audit)


@pytest.fixture(autouse=True)
def _each_test_has_shared_memory_of_its_own(monkeypatch):
    global _shm_refusals
    own = os.path.join(_OWN_SHM_DIR, f"{os.getpid()}-{next(_own_shm_counter)}")
    monkeypatch.setenv("TITAN_SHM_ROOT", own)
    _shm_refusals = refused = []
    yield
    _shm_refusals = None
    _shutil.rmtree(own, True)
    if refused:
        pytest.fail("this test touched shared memory that is not its own (refused, nothing was read or written): "
                    + "; ".join(sorted(set(refused))[:6]) + ". Leave TITAN_SHM_ROOT as conftest set it, or use a "
                    "titan_id of your own.", pytrace=False)


_LIVE_API_PORTS = frozenset({7777, 7799})
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0", "::", "::ffff:127.0.0.1"})
_LIVE_SOCKETS = frozenset(
    f"/tmp/titan_{kind}_{tid}.sock"
    for kind in ("bus", "kernel")
    for tid in {"T1", _state_registry.resolve_titan_id(None)})
_dial_refusals = None            # the running test's refused connections; None between tests
_live_check_running = False      # True only while a `live_titan` test runs under TITAN_LIVE_CHECK=1


def _live_titan_endpoint(address):
    if isinstance(address, (str, bytes)):                    # AF_UNIX
        path = _fsdecode(address)
        return f"a LIVE Titan's bus or kernel socket ({path})" if path in _LIVE_SOCKETS else None
    if isinstance(address, tuple) and len(address) >= 2:     # AF_INET / AF_INET6
        host, port = address[0], address[1]
        if port in _LIVE_API_PORTS and str(host) in _LOOPBACK:
            return f"a LIVE Titan's API port ({host}:{port})"
    return None


def _dial_audit(event, args):
    if event != "socket.connect" or len(args) < 2:
        return
    what = _live_titan_endpoint(args[1])
    if what:
        if _dial_refusals is None and _live_check_running:
            return               # a `live_titan` test under TITAN_LIVE_CHECK=1
        if _dial_refusals is not None:
            _dial_refusals.append(what)
        raise ConnectionRefusedError(f"a test process dialed {what} — refused, nothing was sent")


sys.addaudithook(_dial_audit)


LIVE_CHECK_ENV = "TITAN_LIVE_CHECK"


def pytest_collection_modifyitems(config, items):
    if os.environ.get(LIVE_CHECK_ENV) == "1":
        return
    skip = pytest.mark.skip(reason=f"a check against a RUNNING Titan — run it on purpose with {LIVE_CHECK_ENV}=1")
    for item in items:
        if item.get_closest_marker("live_titan"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _no_test_dials_a_live_titan(request):
    global _dial_refusals
    if request.node.get_closest_marker("live_titan") and os.environ.get(LIVE_CHECK_ENV) == "1":
        global _live_check_running
        _live_check_running = True       # the operator asked for it
        try:
            yield
        finally:
            _live_check_running = False
        return
    _dial_refusals = refused = []
    yield
    _dial_refusals = None
    if refused:
        pytest.fail("this test dialed a running Titan (refused, nothing was sent): "
                    + "; ".join(sorted(set(refused))[:6]) + ". Start a server of your own on a free port or a "
                    "socket path under tmp_path; a check that is MEANT for a live Titan is not a suite test.",
                    pytrace=False)


_SUITE_PID = os.getpid()
_signal_refusals = None          # the running test's refused signals; None between tests


def _stat_of(pid: int):
    """(parent, group) of a process, or None when there is no such process."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            fields = f.read().rsplit(b")", 1)[1].split()
    except OSError:
        return None
    return int(fields[1]), int(fields[2])


def _is_ours(pid: int) -> bool:
    while pid > 1:
        if pid == _SUITE_PID:
            return True
        stat = _stat_of(pid)
        if stat is None:
            return False
        pid = stat[0]
    return False


def _whose_process(event: str, target: int):
    """Why this test may not signal it; None when it may (or when there is nobody to hear it)."""
    if event == "os.kill" and target > 0:
        return None if _stat_of(target) is None or _is_ours(target) else f"process {target}"
    if target in (-1, 1):
        return "every process of this user"
    group = abs(target) or os.getpgrp()
    members = [int(p) for p in os.listdir("/proc") if p.isdigit() and (_stat_of(int(p)) or (0, 0))[1] == group]
    if all(_is_ours(p) and p != _SUITE_PID for p in members):
        return None
    return f"process group {group}"


def _signal_audit(event, args):
    if event not in ("os.kill", "os.killpg") or args[1] == 0:
        return
    whose = _whose_process(event, args[0])
    if whose:
        if _signal_refusals is not None:
            _signal_refusals.append(f"{event} signal {int(args[1])} to {whose}")
        raise PermissionError(f"a test process signalled {whose}, which it did not start (refused, nothing was sent)")


sys.addaudithook(_signal_audit)


@pytest.fixture(autouse=True)
def _no_test_signals_a_stranger():
    global _signal_refusals
    _signal_refusals = refused = []
    yield
    _signal_refusals = None
    if refused:
        pytest.fail("this test signalled a process it did not start (refused, nothing was sent): "
                    + "; ".join(sorted(set(refused))[:6]) + ". Give the product a process the test started, or a "
                    "number above any pid_max.", pytrace=False)


_LOOKING = {"systemctl": {"is-active", "is-enabled", "is-failed", "is-system-running", "show", "status", "cat", "list-units", "list-unit-files", "list-timers", "--version"},
            "docker": {"ps", "inspect", "images", "info", "version", "logs", "--version"}}
_sudo_dir = _tempfile.mkdtemp(prefix="titan_tests_no_sudo_")
_sudo_asked = os.path.join(_sudo_dir, "asked")
with open(os.path.join(_sudo_dir, "sudo"), "w") as _f:
    _f.write(f'#!/bin/sh\n[ "$*" = "-n true" ] && exec /usr/bin/sudo -n true\necho "sudo $*" >> "{_sudo_asked}"\necho "a test may not change this machine" >&2\nexit 97\n')
os.chmod(os.path.join(_sudo_dir, "sudo"), 0o755)
os.environ["PATH"] = _sudo_dir + os.pathsep + os.environ.get("PATH", "")
_atexit.register(_shutil.rmtree, _sudo_dir, True)
_which, _exists, _open, _remove = _shutil.which, os.path.exists, open, os.remove     # bound now: tests patch these
_machine_refusals = None         # the running test's refused commands; None between tests


def _changes_the_machine(command) -> bool:
    words = [_fsdecode(w) for w in command] if isinstance(command, (list, tuple)) else []
    if not words:
        return False
    name = os.path.basename(words[0])
    if words[1:] == ["-n", "true"]:
        return False                                         # "may I, without a password?" changes nothing
    if name == "sudo":
        return _which(words[0]) in (None, "/usr/bin/sudo", os.path.join(_sudo_dir, "sudo"))       # not a stand-in of the test's own
    verb = next((w for w in words[1:] if not w.startswith("-") or w == "--version"), "")
    return name in _LOOKING and verb not in _LOOKING[name] and _which(words[0]) in (f"/usr/bin/{name}", f"/bin/{name}")


def _machine_audit(event, args):
    if event == "subprocess.Popen" and _changes_the_machine(args[1]):
        said = " ".join(_fsdecode(w) for w in args[1])
        if _machine_refusals is not None:
            _machine_refusals.append(said)
        raise PermissionError(f"a test process wanted to change this machine: {said} (refused)")


sys.addaudithook(_machine_audit)


@pytest.fixture(autouse=True)
def _no_test_changes_this_machine():
    global _machine_refusals
    _machine_refusals = refused = []
    yield
    _machine_refusals = None
    if _exists(_sudo_asked):
        with _open(_sudo_asked) as f:
            refused += f.read().splitlines()
        _remove(_sudo_asked)
    if refused:
        pytest.fail("this test would have changed this machine (refused): " + "; ".join(sorted(set(refused))[:6]) + ". Replace the function that gives the "
                    "command; for a child process put a stand-in for `sudo` first in its PATH.", pytrace=False)


_OPERATORS_FOLDER = os.path.join(os.path.realpath(os.path.expanduser("~")), ".titan")       # bound now: a test may give itself another home
_WRITING = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_FOLDER_WRITES = frozenset({"os.rename", "os.mkdir", "os.remove", "os.rmdir", "os.truncate", "os.symlink", "os.link", "os.chmod", "os.utime",
                            "shutil.rmtree", "shutil.copyfile", "shutil.move", "sqlite3.connect"})
_folder_refusals = None          # the running test's refused writes; None between tests


def _folder_audit(event, args):
    if event == "open":
        paths = args[:1] if isinstance(args[2], int) and args[2] & _WRITING else ()
    elif event == "shutil.copyfile":
        paths = args[1:]                                     # a copy OUT of it is a read
    elif event in _FOLDER_WRITES:
        paths = args
    else:
        return
    for path in paths:
        if not isinstance(path, (str, bytes, os.PathLike)):
            continue
        path = _fsdecode(path)
        if not (path == _OPERATORS_FOLDER or path.startswith(_OPERATORS_FOLDER + "/")) or (event == "os.mkdir" and _isdir(path)) \
                or (event == "sqlite3.connect" and "mode=ro" in path):
            continue
        if _folder_refusals is not None:
            _folder_refusals.append(f"{event} {path}")
        raise PermissionError(f"a test process wrote into the operator's own folder: {event} {path} (refused)")


sys.addaudithook(_folder_audit)


@pytest.fixture(autouse=True)
def _no_writes_into_the_operators_folder():
    global _folder_refusals
    _folder_refusals = refused = []
    yield
    _folder_refusals = None
    if refused:
        pytest.fail("this test wrote into the operator's own ~/.titan (refused): " + "; ".join(sorted(set(refused))[:6])
                    + ". Give the product a folder under tmp_path, or set HOME for the test.", pytrace=False)


_CONFIG_FILE = os.path.join(_REPO_ROOT, "titan_hcl", "config.toml")
_stat = os.stat          # bound at import, like `_scandir`: tests patch `os` functions globally


def _config_fingerprint():
    try:
        st = _stat(_CONFIG_FILE)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


@pytest.fixture(autouse=True)
def _no_writes_to_the_checkouts_config():
    before = _config_fingerprint()
    yield
    if _config_fingerprint() != before:
        pytest.fail("this test changed titan_hcl/config.toml — the OPERATOR's settings file (in the shared checkout, the "
                    "live Titan's). Give the product object a config path of its own (an attribute a test can point at "
                    "tmp_path); never let it write the checkout's file.", pytrace=False)


@pytest.fixture(autouse=True)
def _hermetic_titan_data_dir():
    """Every test starts with TITAN_DATA_DIR UNSET (production's default `data`), and whatever it leaves is
    discarded.
    """
    os.environ.pop("TITAN_DATA_DIR", None)
    yield
    os.environ.pop("TITAN_DATA_DIR", None)


@pytest.fixture
def setting(monkeypatch):
    """`setting("social_x", enabled=True)`: what this test needs of his settings, whatever stands in the config.toml
    beside it.
    """
    def set_(section, **values):
        import titan_hcl.params as params
        real = params.get_params

        def got(name, *args, **kwargs):
            found = real(name, *args, **kwargs)
            return {**(found or {}), **values} if name == section else found
        for module in list(sys.modules.values()):
            if getattr(module, "get_params", None) is real:
                monkeypatch.setattr(module, "get_params", got)
    return set_


@pytest.fixture
def a_cloud_on_this_machine(monkeypatch):
    """The test's own server stands in for a language model in a cloud: a model at home gets 80 s and answers to one
    name (`lines.py`).
    """
    monkeypatch.setattr("titan_hcl.inference.lines.Line.at_home", False)


@pytest.fixture
def x_is_on(setting):
    """X is off in a new Titan; these tests are about what happens when it is on."""
    import titan_hcl.logic.social_x_gateway  # noqa: F401  (its name for `get_params` must exist before it is changed)
    setting("social_x", enabled=True)


@pytest.fixture
def titan_data_dir(tmp_path, monkeypatch):
    """This test's own TITAN_DATA_DIR — the data dir the kernel hands every worker in production."""
    d = tmp_path / "titan_data"
    d.mkdir()
    monkeypatch.setenv("TITAN_DATA_DIR", str(d))
    return d


def pytest_runtest_setup(item):
    """Many test files and some tests put `scripts/` first in the search path. There `scripts/titan_hcl.py` hides the
    package `titan_hcl` from every child process a later test starts, so the repository itself comes first again
    before each test.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if sys.path[0] != root:
        sys.path[:] = [root] + [p for p in sys.path if os.path.abspath(p or ".") != root]
