"""Tests for the bounded asyncio default-executor pool sizing."""
import importlib.util
import pathlib
import sys

_SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "titan_hcl.py"
_spec = importlib.util.spec_from_file_location("titan_hcl_entry_script", _SCRIPT)
_entry = importlib.util.module_from_spec(_spec)
sys.modules["titan_hcl_entry_script"] = _entry
_spec.loader.exec_module(_entry)
_resolve_asyncio_pool_size = _entry._resolve_asyncio_pool_size


def test_default_returns_bounded_16_when_no_config():
    assert _resolve_asyncio_pool_size({}) == 16


def test_default_returns_bounded_16_when_no_microkernel_section():
    assert _resolve_asyncio_pool_size({"network": {}}) == 16


def test_explicit_max_workers_honored():
    cfg = {"microkernel": {"asyncio_pool_max_workers": 24}}
    assert _resolve_asyncio_pool_size(cfg) == 24


def test_bounded_disabled_returns_legacy_64():
    cfg = {"microkernel": {"asyncio_pool_bounded_enabled": False}}
    assert _resolve_asyncio_pool_size(cfg) == 64


def test_bounded_disabled_ignores_max_workers():
    cfg = {
        "microkernel": {
            "asyncio_pool_bounded_enabled": False,
            "asyncio_pool_max_workers": 8,
        }
    }
    assert _resolve_asyncio_pool_size(cfg) == 64


def test_bounded_enabled_explicit_true():
    cfg = {"microkernel": {"asyncio_pool_bounded_enabled": True}}
    assert _resolve_asyncio_pool_size(cfg) == 16


def test_bounded_with_explicit_size():
    cfg = {
        "microkernel": {
            "asyncio_pool_bounded_enabled": True,
            "asyncio_pool_max_workers": 12,
        }
    }
    assert _resolve_asyncio_pool_size(cfg) == 12


def test_malformed_max_workers_falls_back_to_16():
    cfg = {"microkernel": {"asyncio_pool_max_workers": "not-a-number"}}
    assert _resolve_asyncio_pool_size(cfg) == 16


def test_microkernel_not_a_dict_returns_default():
    cfg = {"microkernel": "broken"}
    assert _resolve_asyncio_pool_size(cfg) == 16


def test_no_arg_loads_runtime_config():
    """Calling with no arg → loads from titan_params.toml live."""
    size = _resolve_asyncio_pool_size()
    assert 1 <= size <= 128, f"unexpected pool size: {size}"


def test_string_int_max_workers_coerces():
    cfg = {"microkernel": {"asyncio_pool_max_workers": "20"}}
    assert _resolve_asyncio_pool_size(cfg) == 20
