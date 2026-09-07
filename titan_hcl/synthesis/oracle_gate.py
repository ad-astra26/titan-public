"""Metabolic gate for metered TruthOraclePlug invocations."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from titan_hcl.synthesis.plugs import OracleClaim, TruthOraclePlug



DEFAULT_BALANCE_SOL_BASELINE: float = 1.0
DEFAULT_ADMIT_THRESHOLD: float = 0.15
DEFAULT_PER_ORACLE_DAILY_BUDGET_SOL: float = 0.1

# Reason strings used in evidence_ref of gate-denied verdicts. Keep stable —
# downstream observability + analytics group by these literals.
DENY_REASON_THRESHOLD = "metabolic_gate_denied"
DENY_REASON_BUDGET = "daily_budget_exhausted"


# ─────────────────────────────────────────────────────────────────────────
# Decision record
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class GateDecision:
    """The gate's verdict on a single OracleClaim."""

    admit: bool
    reason: Literal["", "metabolic_gate_denied", "daily_budget_exhausted"]
    admit_score: float          # importance × (balance/baseline); always reported, even for free oracles (1.0)
    latency_ms: int             # wall-clock spent inside the gate (so anchored unknown verdicts carry real latency)


# ─────────────────────────────────────────────────────────────────────────
# Gate config snapshot
# ─────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class OracleGateConfig:
    """Frozen snapshot of [synthesis.oracle] params."""

    balance_sol_baseline: float = DEFAULT_BALANCE_SOL_BASELINE
    admit_threshold: float = DEFAULT_ADMIT_THRESHOLD
    default_daily_sol_budget: float = DEFAULT_PER_ORACLE_DAILY_BUDGET_SOL
    daily_sol_budget: dict[str, float] = None  # type: ignore[assignment]  # frozen + mutable default → built via factory

    def daily_budget_for(self, oracle_id: str) -> float:
        """Look up the per-oracle daily SOL cap; fall back to default."""
        if self.daily_sol_budget is None:
            return self.default_daily_sol_budget
        return float(self.daily_sol_budget.get(oracle_id, self.default_daily_sol_budget))


def build_gate_config(merged_config: dict | None) -> OracleGateConfig:
    """Construct an OracleGateConfig from the merged Titan config dict."""
    block: dict = ((merged_config or {}).get("synthesis", {}) or {}).get("oracle", {}) or {}
    daily: dict = block.get("daily_sol_budget", {}) or {}
    # Filter to numeric values so a typo'd string entry doesn't crash float() later.
    daily_clean = {
        str(k): float(v)
        for k, v in daily.items()
        if isinstance(v, (int, float))
    }
    return OracleGateConfig(
        balance_sol_baseline=float(block.get("balance_sol_baseline", DEFAULT_BALANCE_SOL_BASELINE)),
        admit_threshold=float(block.get("admit_threshold", DEFAULT_ADMIT_THRESHOLD)),
        default_daily_sol_budget=DEFAULT_PER_ORACLE_DAILY_BUDGET_SOL,
        daily_sol_budget=daily_clean,
    )


def zk_privacy_domains(merged_config: dict | None) -> frozenset[str]:
    """Return the privacy-domain whitelist from `[synthesis.oracle.zk]`."""
    block: dict = ((merged_config or {}).get("synthesis", {}) or {}).get("oracle", {}) or {}
    zk_block: dict = block.get("zk", {}) or {}
    domains = zk_block.get("privacy_domains", []) or []
    return frozenset(str(d) for d in domains)


# ─────────────────────────────────────────────────────────────────────────
# The gate
# ─────────────────────────────────────────────────────────────────────────

class OracleGate:
    """Pure functional gate."""

    def __init__(self, config: OracleGateConfig):
        self._config = config

    @property
    def config(self) -> OracleGateConfig:
        return self._config

    def admit(
        self,
        claim: "OracleClaim",
        oracle: "TruthOraclePlug",
        *,
        balance_sol: float,
        remaining_daily_sol: float,
    ) -> GateDecision:
        """Apply to a single (claim, oracle) pair."""
        t0 = time.perf_counter()

        # Free oracles bypass the gate entirely.
        if getattr(oracle, "cost_class", "metered") == "free":
            return GateDecision(
                admit=True,
                reason="",
                admit_score=1.0,
                latency_ms=int((time.perf_counter() - t0) * 1000.0),
            )

        importance = float(getattr(claim, "importance", 0.5))
        baseline = self._config.balance_sol_baseline
        # Guard against pathological baseline=0 (Maker typo): treat as 1.0
        # so the gate never divides by zero and never spuriously admits
        # everything because of a config bug.
        if baseline <= 0.0:
            baseline = DEFAULT_BALANCE_SOL_BASELINE
        admit_score = importance * (float(balance_sol) / baseline)

        if admit_score < self._config.admit_threshold:
            return GateDecision(
                admit=False,
                reason=DENY_REASON_THRESHOLD,
                admit_score=admit_score,
                latency_ms=int((time.perf_counter() - t0) * 1000.0),
            )

        payload = getattr(claim, "payload", {}) or {}
        cost_estimate = float(payload.get("cost_estimate_sol", 0.0))
        if remaining_daily_sol < cost_estimate or remaining_daily_sol <= 0.0:
            return GateDecision(
                admit=False,
                reason=DENY_REASON_BUDGET,
                admit_score=admit_score,
                latency_ms=int((time.perf_counter() - t0) * 1000.0),
            )

        return GateDecision(
            admit=True,
            reason="",
            admit_score=admit_score,
            latency_ms=int((time.perf_counter() - t0) * 1000.0),
        )


# ─────────────────────────────────────────────────────────────────────────
# DuckDB DDL helper for `oracle_daily_spend` (the spend ledger)
# ─────────────────────────────────────────────────────────────────────────

ORACLE_DAILY_SPEND_DDL = """
CREATE TABLE IF NOT EXISTS oracle_daily_spend (
    oracle_id   VARCHAR    NOT NULL,
    spend_date  DATE       NOT NULL,
    spent_sol   DOUBLE     NOT NULL DEFAULT 0.0,
    n_calls     INTEGER    NOT NULL DEFAULT 0,
    updated_at  TIMESTAMP  NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (oracle_id, spend_date)
);
"""


def ensure_oracle_daily_spend_table(conn) -> None:
    """Create `oracle_daily_spend` if missing."""
    conn.execute(ORACLE_DAILY_SPEND_DDL)


__all__ = (
    "OracleGate",
    "OracleGateConfig",
    "GateDecision",
    "build_gate_config",
    "zk_privacy_domains",
    "ensure_oracle_daily_spend_table",
    "ORACLE_DAILY_SPEND_DDL",
    "DENY_REASON_THRESHOLD",
    "DENY_REASON_BUDGET",
    "DEFAULT_BALANCE_SOL_BASELINE",
    "DEFAULT_ADMIT_THRESHOLD",
    "DEFAULT_PER_ORACLE_DAILY_BUDGET_SOL",
)
