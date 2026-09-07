""""""
from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace
from typing import Any

import pytest

from titan_hcl.logic import life_force_inputs_builder as builder
from titan_hcl.logic.life_force_inputs_builder import compute_life_force_inputs


@pytest.fixture
def cold_inputs() -> dict[str, Any]:
    """Every upstream source cold — isolates the input under test."""
    return dict(
        coordinator=None,
        pi_monitor=None,
        neural_nervous_system=None,
        latest_epoch={},
        consciousness=None,
        topology_snap=None,
        expression_state_reader=None,
        vocab_db_path="/nonexistent/path/that/will/fail.db",
    )


def test_infrastructure_health_is_not_an_unconditional_module_constant():
    """The structural half — and the one that cannot be argued with."""
    src = inspect.getsource(compute_life_force_inputs)
    tree = ast.parse(inspect.cleandoc(src))

    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "infrastructure_health" not in names:
            continue
        if isinstance(node.value, ast.Name):
            offenders.append(node.value.id)
        elif isinstance(node.value, ast.Constant):
            offenders.append(repr(node.value.value))

    assert not offenders, (
        f"infrastructure_health is assigned straight from {offenders} with no "
        "source and no conditional — it is a sensor wired to a constant. It "
        "carries 0.3 of the `willing` axis, so it governs metabolic behaviour "
        "while being unable to report that anything is wrong.")


def test_the_published_value_differs_between_a_saturated_and_an_idle_box(
        cold_inputs, monkeypatch):
    """The outcome half: the number must MOVE."""
    from titan_hcl.utils import system_sensor

    def _at(load: float):
        system_sensor._reset_for_testing()
        monkeypatch.setattr(system_sensor, "get_cpu_load", lambda: load)
        monkeypatch.setattr(system_sensor, "get_cpu_thermal", lambda: load)
        monkeypatch.setattr(system_sensor, "get_cpu_spike_rate", lambda: load)
        return compute_life_force_inputs(**cold_inputs)["infrastructure_health"]

    saturated = _at(1.0)     # every core pinned — the state the box was in today
    idle = _at(0.0)          # nothing running

    assert saturated != idle, (
        "infrastructure_health reported the same value for a fully saturated "
        f"box and an idle one ({saturated}) — it is not reading the machine")


def test_a_saturated_box_is_not_reported_as_healthier_than_an_idle_one(
        cold_inputs, monkeypatch):
    """Direction only."""
    from titan_hcl.utils import system_sensor

    def _at(load: float):
        system_sensor._reset_for_testing()
        monkeypatch.setattr(system_sensor, "get_cpu_load", lambda: load)
        monkeypatch.setattr(system_sensor, "get_cpu_thermal", lambda: load)
        monkeypatch.setattr(system_sensor, "get_cpu_spike_rate", lambda: load)
        return compute_life_force_inputs(**cold_inputs)["infrastructure_health"]

    assert _at(1.0) < _at(0.0), (
        "a saturated box reported health >= an idle box's")


def test_the_value_stays_inside_the_published_schema_range(
        cold_inputs, monkeypatch):
    """`life_force_inputs_specs.py:38` declares `infrastructure_health: float in [0,1]`, and the slot is msgpack-
    encoded against that schema. A source that can exceed it corrupts the contract rather than the reading.
    """
    from titan_hcl.utils import system_sensor

    for load in (0.0, 0.5, 1.0, 4.0):     # 4.0: load-average overshoot
        system_sensor._reset_for_testing()
        monkeypatch.setattr(system_sensor, "get_cpu_load", lambda v=load: v)
        monkeypatch.setattr(system_sensor, "get_cpu_thermal", lambda v=load: v)
        monkeypatch.setattr(system_sensor, "get_cpu_spike_rate", lambda v=load: v)
        v = compute_life_force_inputs(**cold_inputs)["infrastructure_health"]
        assert 0.0 <= v <= 1.0, f"out of schema range at load={load}: {v}"


def test_the_stub_constant_is_gone_from_the_module():
    """A retired fallback that stays importable gets re-used."""
    assert not hasattr(builder, "_STUB_INFRASTRUCTURE_HEALTH"), (
        "_STUB_INFRASTRUCTURE_HEALTH still exists — the next session will wire "
        "it back in as a 'safe default'")




def _sensor_at(monkeypatch, load: float):
    from titan_hcl.utils import system_sensor
    system_sensor._reset_for_testing()
    monkeypatch.setattr(system_sensor, "get_cpu_load", lambda: load)


def _disk_at(monkeypatch, value):
    monkeypatch.setattr(builder, "_disk_headroom", lambda: value)


def test_the_worst_subsystem_wins_in_both_directions(monkeypatch):
    _sensor_at(monkeypatch, 0.1)          # 0.9 CPU headroom
    _disk_at(monkeypatch, 0.2)
    assert builder.compute_infrastructure_health() == pytest.approx(0.2)

    _sensor_at(monkeypatch, 0.8)          # 0.2 CPU headroom
    _disk_at(monkeypatch, 0.9)
    assert builder.compute_infrastructure_health() == pytest.approx(0.2)


def test_a_filling_disk_pulls_health_down_on_a_completely_idle_box(monkeypatch):
    """The reason `min` was chosen over an average: an idle box that cannot write is not healthy, and averaging would
    report 0.55.
    """
    _sensor_at(monkeypatch, 0.0)
    _disk_at(monkeypatch, 0.1)
    assert builder.compute_infrastructure_health() == pytest.approx(0.1)


def test_an_unknown_disk_degrades_to_cpu_alone_not_to_a_guess(monkeypatch):
    _sensor_at(monkeypatch, 0.25)
    _disk_at(monkeypatch, None)
    assert builder.compute_infrastructure_health() == pytest.approx(0.75)


def test_a_stale_disk_slot_reads_as_unknown_never_as_its_last_value(monkeypatch):
    """🔒 The invariant the reserve work established: a stale slot is UNKNOWN."""
    import time as _t
    from titan_hcl.core.disk_health import STATE_STALE_AFTER_S

    class _Entry:
        free_bytes = 500 * 1024 ** 3          # a very healthy-looking disk
        written_at = _t.time() - (STATE_STALE_AFTER_S + 60)

    class _Reader:
        def read(self):
            return _Entry()

    monkeypatch.setattr(builder, "_DISK_READER", _Reader())
    monkeypatch.setattr(builder, "_DISK_READER_DEAD", False)
    assert builder._disk_headroom() is None, (
        "a stale disk slot was served as a current reading")


def test_a_fresh_disk_slot_is_scaled_by_the_monitors_own_warning_boundary(
        monkeypatch):
    """No invented constant: the scale IS `DEFAULT_THRESHOLDS['warning_enter']`."""
    import time as _t
    from titan_hcl.core.disk_health import DEFAULT_THRESHOLDS

    scale = DEFAULT_THRESHOLDS["warning_enter"]

    def _reader_with(free):
        class _E:
            free_bytes = free
            written_at = _t.time()

        class _R:
            def read(self):
                return _E()
        return _R()

    monkeypatch.setattr(builder, "_DISK_READER_DEAD", False)

    monkeypatch.setattr(builder, "_DISK_READER", _reader_with(scale // 2))
    assert builder._disk_headroom() == pytest.approx(0.5)

    monkeypatch.setattr(builder, "_DISK_READER", _reader_with(scale * 10))
    assert builder._disk_headroom() == pytest.approx(1.0), "not clamped above 1"

    monkeypatch.setattr(builder, "_DISK_READER", _reader_with(0))
    assert builder._disk_headroom() == pytest.approx(0.0)


def test_an_absent_slot_is_none_and_does_not_latch_the_reader_dead(monkeypatch):
    """Slot absent (cold boot) is NOT a reader failure — the next tick must try again rather than permanently falling
    back to CPU alone.
    """
    class _R:
        def read(self):
            return None

    monkeypatch.setattr(builder, "_DISK_READER", _R())
    monkeypatch.setattr(builder, "_DISK_READER_DEAD", False)
    assert builder._disk_headroom() is None
    assert builder._DISK_READER_DEAD is False, (
        "a missing slot latched the reader dead — a cold boot would disable "
        "the disk term for the life of the process")


def test_thermal_and_spike_are_not_used(monkeypatch):
    """Consuming them would look like three independent sensors agreeing."""
    from titan_hcl.utils import system_sensor

    called = []
    _sensor_at(monkeypatch, 0.4)
    _disk_at(monkeypatch, None)
    monkeypatch.setattr(system_sensor, "get_cpu_thermal",
                        lambda: called.append("thermal") or 0.0)
    monkeypatch.setattr(system_sensor, "get_cpu_spike_rate",
                        lambda: called.append("spike") or 0.0)
    builder.compute_infrastructure_health()
    assert called == [], f"consumed a derived duplicate of cpu_load: {called}"
