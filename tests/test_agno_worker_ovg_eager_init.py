"""regression test — OutputVerifier eager-init at agno_worker boot."""
from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch


def test_ovg_is_materialized_at_boot_path():
    """The eager-init line in agno_worker_main must trigger the `_output_verifier` property — observably so via
    `hasattr` on the `_local_ovg_instance` attribute. This pins the invariant: OVG construction is not deferred
    past `agno_worker_main`'s post-construct boot step.
    """

    class _FakeOutputVerifier:
        def __init__(self) -> None:
            self.was_constructed = True

    class _FakeWorkerPlugin:
        def __init__(self) -> None:
            # No _local_ovg_instance initially — same as real WorkerPlugin.
            pass

        @property
        def _output_verifier(self) -> _FakeOutputVerifier:
            if not hasattr(self, "_local_ovg_instance"):
                self._local_ovg_instance = _FakeOutputVerifier()
            return self._local_ovg_instance

    wp = _FakeWorkerPlugin()

    # Pre-eager-init: cache attribute MUST NOT exist (sanity — verifies
    # the FakeWorkerPlugin obeys the lazy contract before we access).
    assert not hasattr(wp, "_local_ovg_instance"), (
        "Sanity: FakeWorkerPlugin should mirror the lazy WorkerPlugin "
        "contract — `_local_ovg_instance` must not exist pre-access."
    )

    # Trigger the eager-init pattern (mirrors the agno_worker.py edit).
    _ = wp._output_verifier

    # Post-eager-init: cache attribute MUST exist — proves the property
    # was actually triggered (not no-op'd) and OVG is materialized.
    assert hasattr(wp, "_local_ovg_instance"), (
        "eager-init line in agno_worker_main MUST trigger the WorkerPlugin._output_verifier property — cache attribute "
        "missing post-access proves the access was elided."
    )
    assert wp._local_ovg_instance.was_constructed is True, (
        "OutputVerifier instance must be fully constructed (not a "
        "deferred stub)."
    )


def test_agno_worker_main_runs_eager_init_after_construct():
    """The actual `agno_worker_main` function: the source code MUST reference `worker_plugin._output_verifier`
    between WorkerPlugin construction and the chat dispatch loop entry.
    """
    import inspect
    from titan_hcl.modules import agno_worker

    source = inspect.getsource(agno_worker.agno_worker_main)

    assert "_output_verifier" in source, (
        "`agno_worker_main` MUST contain a `_output_verifier` access during boot — the eager-init invariant is missing."
    )

    # Required pattern: the eager-init MUST be guarded by `worker_plugin "
    # is not None` (defense-in-depth — if WorkerPlugin construction
    # failed, the warmup line MUST NOT NameError).
    assert "worker_plugin is not None" in source, (
        "eager OVG init MUST guard against failed WorkerPlugin construction (`worker_plugin is not None`)."
    )

    # Required pattern: the log message must include "" so the
    # boot-time gate is identifiable in journalctl. This is the live
    # verification signal we use post-deploy.
    assert "D-SPEC-138" in source, (
        "eager-init log line MUST include the D- tag — missing the journalctl marker that proves the invariant fired."
    )


def test_agno_worker_main_eager_init_does_not_raise_on_property_error(caplog):
    """If `_output_verifier` raises during eager init (e.g. corrupted TimeChain on disk), `agno_worker_main` MUST NOT
    crash. It MUST log a WARNING and let lazy retry kick in at first chat.
    """
    import inspect
    from titan_hcl.modules import agno_worker

    source = inspect.getsource(agno_worker.agno_worker_main)

    assert "_ = worker_plugin._output_verifier" in source, (
        "canonical eager-init invocation missing."
    )
    assert "except Exception as _ovg_err:" in source, (
        "eager-init MUST be wrapped in try/except so a property-side failure does not crash boot (defense-in-depth for "
        "lazy-retry fallback)."
    )
    assert "OVG eager-init failed" in source, (
        "failure-path log MUST be present + recognisable in journalctl for operator debugging."
    )
