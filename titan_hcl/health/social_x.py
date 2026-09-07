"""titan_hcl/health/social_x.py — MVP first plugin for the L3 health-monitor framework."""
from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path

from titan_hcl.health import (
    HealthCheckPlugin,
    HealthResult,
)
from titan_hcl.params import load_titan_params

logger = logging.getLogger("health.social_x")

_PIPELINE_PROBE_URL = "https://api.twitterapi.io/twitter/user/info"
_PIPELINE_PROBE_TIMEOUT_S = 10.0
_POSTING_WINDOW_HOURS = 6.0
_DEFAULT_BOT_USER_NAME = "your_x_handle"
_DEFAULT_SOCIAL_X_DB_PATH = "data/social_x.db"


class SocialXHealthCheck(HealthCheckPlugin):
    """X (Twitter via twitterapi.io) pipeline + posting health check."""

    name = "social_x"
    applies_on = "all"
    owning_worker = "social_worker"

    # 4h cadence — X-policy-friendly and matches the rhythm at which a
    # silent failure would meaningfully accumulate (a 6h dry-spell on the
    # posting layer is the soonest we'd want to alarm).
    cadence_s = 14400.0

    # Heal caps + cooldowns. refresh_session is cheap + idempotent but
    # we still gate it to avoid hammering the upstream session endpoint.
    max_heal_attempts_per_24h = 6
    heal_cooldown_after_success_s = 3600.0    # 1h after successful refresh
    heal_cooldown_after_failure_s = 1800.0    # 30min after a failed refresh

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        try:
            from titan_hcl.core.state_registry import resolve_titan_id
            self._titan_id = resolve_titan_id() or ""
        except Exception:
            # Test path — let ctor config override; falls back to empty.
            self._titan_id = ""
        if (config or {}).get("titan_id"):
            # Test fixture override.
            self._titan_id = str(config["titan_id"])
        try:
            full_cfg = load_titan_params(force_reload=True)
        except Exception:
            full_cfg = {}
        sx_secrets = (full_cfg.get("social_x") or {}) if full_cfg else {}
        sage_secrets = (full_cfg.get("stealth_sage") or {}
                         ) if full_cfg else {}
        # Allow ctor `config` to override secrets (test fixture path —
        # tests pass a synthetic config dict + don't want secrets-file IO).
        sx_passed = self.config or {}
        self._user_name = (
            sx_passed.get("user_name")
            or sx_secrets.get("user_name")
            or _DEFAULT_BOT_USER_NAME)
        self._api_key = (
            sx_passed.get("api_key")
            or sx_secrets.get("api_key")
            or sage_secrets.get("twitterapi_io_key")
            or "")
        self._db_path = (
            sx_passed.get("db_path")
            or sx_secrets.get("db_path")
            or _DEFAULT_SOCIAL_X_DB_PATH)
        # Resolve absolute path against project root for cross-cwd safety.
        if not Path(self._db_path).is_absolute():
            self._db_path = str(
                (Path(__file__).resolve().parents[2] / self._db_path))

    def check(self) -> list[HealthResult]:
        results: list[HealthResult] = []
        results.append(self._check_pipeline())
        results.append(self._check_posting())
        return results

    def heal(self, last_result: HealthResult
             ) -> tuple[str | None, dict]:
        # Only the posting layer recommends heal today. Pipeline DOWN is
        # a network/upstream issue — surfacing it on the bus is enough.
        if (last_result.layer == "posting"
                and last_result.heal_recommended):
            return "refresh_session", {
                "trigger": "verified_posts_6h_zero",
                "reason": last_result.reason,
            }
        return None, {}

    # ── Layer probes ────────────────────────────────────────────────

    def _check_pipeline(self) -> HealthResult:
        """Hit twitterapi.io with X-API-Key only — no session, no mutation."""
        try:
            from titan_hcl.params import get_params
            if not bool((get_params("social_x") or {}).get("enabled", True)):
                return HealthResult(
                    plugin=self.name, layer="pipeline", status="OK",
                    reason="disabled (social_x.enabled=false — probe skipped)",
                    details={"disabled": True}, heal_recommended=False)
        except Exception:
            pass
        if not self._api_key:
            return HealthResult(
                plugin=self.name, layer="pipeline", status="DOWN",
                reason="api_key_missing_in_config",
                details={},
                heal_recommended=False,
            )
        try:
            # Lazy import: keep health_monitor_worker cold-import cheap;
            # requests is already a project dep used everywhere in
            # SocialXGateway.
            import requests
            start = time.time()
            resp = requests.get(
                _PIPELINE_PROBE_URL,
                params={"userName": self._user_name},
                headers={"X-API-Key": self._api_key},
                timeout=_PIPELINE_PROBE_TIMEOUT_S,
            )
            latency_ms = (time.time() - start) * 1000.0
            ok = resp.status_code == 200
            return HealthResult(
                plugin=self.name, layer="pipeline",
                status="OK" if ok else "DOWN",
                reason=("ok" if ok
                        else f"twitterapi_io_http_{resp.status_code}"),
                details={
                    "latency_ms": round(latency_ms, 1),
                    "http_status": resp.status_code,
                    "user_name": self._user_name,
                },
                heal_recommended=False,
            )
        except Exception as e:
            return HealthResult(
                plugin=self.name, layer="pipeline", status="DOWN",
                reason=f"probe_exception:{type(e).__name__}",
                details={"exception": str(e)[:200]},
                heal_recommended=False,
            )

    def _check_posting(self) -> HealthResult:
        """Count verified posts in last 6h from local social_x.db."""
        cutoff = time.time() - (_POSTING_WINDOW_HOURS * 3600.0)
        try:
            if not Path(self._db_path).exists():
                # DB absent is a real DEGRADED — but not healable by
                # refresh_session; surface it for operator visibility.
                return HealthResult(
                    plugin=self.name, layer="posting", status="DEGRADED",
                    reason="social_x_db_missing",
                    details={"db_path": self._db_path},
                    heal_recommended=False,
                )
            conn = sqlite3.connect(self._db_path, timeout=5.0)
            try:
                if self._titan_id:
                    cur = conn.execute(
                        "SELECT COUNT(*) FROM actions "
                        "WHERE status = 'verified' "
                        "AND COALESCE(verified_at, posted_at, created_at) "
                        ">= ? AND titan_id = ?",
                        (cutoff, self._titan_id))
                else:
                    # No titan_id resolved (test path or boot race) —
                    # fall back to unfiltered count.
                    cur = conn.execute(
                        "SELECT COUNT(*) FROM actions "
                        "WHERE status = 'verified' "
                        "AND COALESCE(verified_at, posted_at, created_at) "
                        ">= ?",
                        (cutoff,))
                n_verified = int(cur.fetchone()[0] or 0)
            finally:
                conn.close()
            ok = n_verified >= 1
            return HealthResult(
                plugin=self.name, layer="posting",
                status="OK" if ok else "DEGRADED",
                reason=f"verified_posts_6h={n_verified}",
                details={
                    "verified_posts_6h": n_verified,
                    "window_hours": _POSTING_WINDOW_HOURS,
                    "titan_id": self._titan_id or "<unfiltered>",
                },
                heal_recommended=(not ok),
            )
        except Exception as e:
            return HealthResult(
                plugin=self.name, layer="posting", status="DEGRADED",
                reason=f"probe_exception:{type(e).__name__}",
                details={"exception": str(e)[:200]},
                heal_recommended=False,
            )


__all__ = ("SocialXHealthCheck",)
