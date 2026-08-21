//! `DriftAggregator` — rate-limited summary emitter for tick-drift warnings.
//!
//! Inner-trinity daemons (body 7.83 Hz, mind 23.49 Hz, spirit 70.47 Hz) check
//! per-tick drift against the SPEC §16 OBS gate (0.5%). On a multi-tenant
//! cloud VM the gate fires routinely on benign sub-10% jitter, producing
//! ~115 WARN/sec across the three crates and several GB/day of duplicated
//! syslog/journal noise (see SESSION_20260508 — 40 GB syslog rooted in this
//! emitter).
//!
//! This aggregator preserves the SPEC threshold (every drift event is still
//! counted) while bounding emission to ≤1 WARN/sec/role, with a summary
//! payload (`drifts_in_window`, `max_drift_pct`, `avg_drift_pct`,
//! `max_jitter_ns`, `last_epoch`, `window_s`) so the OBS signal is preserved
//! at orders-of-magnitude lower volume.

use std::time::{Duration, Instant};

use tracing::warn;

/// Minimum interval between `DAEMON_TICK_DRIFT_HIGH` emissions per daemon.
///
/// 1s -> 60s (2026-08-21). At 1s this single event was **41% of everything
/// Titan logged**: 63,733 of 154,630 journal lines in a 6h sample on T1
/// (~21k per role, 3 roles). That buries every other signal and is the same
/// unthrottled-warning class that produced the 4.3M-line broken-pipe flood.
///
/// Widening the window costs NO information: the emission is already a
/// SUMMARY carrying `drifts_in_window`, `max_drift_pct`, `avg_drift_pct`,
/// `max_jitter_ns` and `window_s`, and the aggregator keeps accumulating
/// between emissions. A 60s window reports the same facts about 60x more
/// ticks in one line — the peak is still visible via `max_drift_pct`.
///
/// This is a LOG-VOLUME fix, not a drift fix. Drift itself remains real:
/// the same 6h sample had 3,015 emissions above 50% drift, which is genuine
/// scheduling pressure on a 4-core box and is tracked separately.
pub const DRIFT_WARN_MIN_INTERVAL: Duration = Duration::from_secs(60);

/// Per-daemon drift accumulator. One instance per tick_loop.
#[derive(Debug)]
pub struct DriftAggregator {
    role: &'static str,
    threshold_pct: f64,
    last_emit: Instant,
    count: u64,
    max_drift_pct: f64,
    sum_drift_pct: f64,
    max_jitter_ns: u64,
    last_epoch: u64,
}

impl DriftAggregator {
    /// Create an aggregator for `role` (e.g. "body", "mind", "spirit") with
    /// the SPEC §16 OBS threshold in fractional form (0.005 = 0.5%).
    pub fn new(role: &'static str, threshold_pct: f64) -> Self {
        debug_assert!(
            threshold_pct > 0.0 && threshold_pct < 1.0,
            "DRIFT_THRESHOLD_PCT must be a fraction in (0,1), got {threshold_pct}"
        );
        Self {
            role,
            threshold_pct,
            last_emit: Instant::now(),
            count: 0,
            max_drift_pct: 0.0,
            sum_drift_pct: 0.0,
            max_jitter_ns: 0,
            last_epoch: 0,
        }
    }

    /// Record a tick's measured drift. If `drift_pct` exceeds the threshold
    /// the event is added to the window. When the window has been open for
    /// at least `DRIFT_WARN_MIN_INTERVAL` AND at least one over-threshold
    /// event has been observed, a single summary WARN is emitted and the
    /// window resets.
    pub fn observe(&mut self, drift_pct: f64, jitter_ns: u64, epoch: u64) {
        if drift_pct > self.threshold_pct {
            self.count += 1;
            if drift_pct > self.max_drift_pct {
                self.max_drift_pct = drift_pct;
            }
            self.sum_drift_pct += drift_pct;
            if jitter_ns > self.max_jitter_ns {
                self.max_jitter_ns = jitter_ns;
            }
            self.last_epoch = epoch;
        }

        let elapsed = self.last_emit.elapsed();
        if self.count > 0 && elapsed >= DRIFT_WARN_MIN_INTERVAL {
            let avg = self.sum_drift_pct / self.count as f64;
            warn!(
                event = "DAEMON_TICK_DRIFT_HIGH",
                role = self.role,
                drifts_in_window = self.count,
                max_drift_pct = self.max_drift_pct,
                avg_drift_pct = avg,
                max_jitter_ns = self.max_jitter_ns,
                last_epoch = self.last_epoch,
                window_s = elapsed.as_secs_f64(),
            );
            self.last_emit = Instant::now();
            self.count = 0;
            self.max_drift_pct = 0.0;
            self.sum_drift_pct = 0.0;
            self.max_jitter_ns = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // `sleep` no longer needed — the window is aged via `age_past_interval`.

    #[test]
    fn under_threshold_never_emits() {
        let mut agg = DriftAggregator::new("test", 0.005);
        for epoch in 0..1_000 {
            agg.observe(0.001, 10_000, epoch);
        }
        assert_eq!(agg.count, 0, "under-threshold ticks must not be counted");
    }

    #[test]
    fn over_threshold_within_window_aggregates_no_emit() {
        let mut agg = DriftAggregator::new("test", 0.005);
        for epoch in 0..50 {
            agg.observe(0.01, 100_000, epoch);
        }
        assert_eq!(
            agg.count, 50,
            "over-threshold within window must accumulate"
        );
        assert!(agg.max_drift_pct >= 0.01);
        assert_eq!(agg.last_epoch, 49);
    }

    /// Age the window past the emit interval WITHOUT sleeping.
    ///
    /// These two tests used to `sleep(1100ms)` against a hardcoded 1s
    /// interval. That coupled them to the constant's VALUE: raising it to 60s
    /// (2026-08-21) would have made them fail for a reason unrelated to the
    /// behaviour they check, and sleeping 60s in a unit test is not an option.
    /// Deriving the offset from DRIFT_WARN_MIN_INTERVAL keeps them correct at
    /// any interval and instant.
    fn age_past_interval(agg: &mut DriftAggregator) {
        agg.last_emit = Instant::now()
            .checked_sub(DRIFT_WARN_MIN_INTERVAL + Duration::from_millis(100))
            .expect("clock underflow");
    }

    #[test]
    fn emit_after_min_interval_resets_window() {
        let mut agg = DriftAggregator::new("test", 0.005);
        agg.observe(0.02, 100_000, 1);
        age_past_interval(&mut agg);
        agg.observe(0.03, 200_000, 2);
        // Second observe lands past the interval → window emitted + reset.
        assert_eq!(agg.count, 0, "emit must reset count");
        assert_eq!(agg.max_drift_pct, 0.0, "emit must reset max");
        assert_eq!(agg.sum_drift_pct, 0.0, "emit must reset sum");
    }

    #[test]
    fn no_over_threshold_no_emit_no_reset_state() {
        let mut agg = DriftAggregator::new("test", 0.005);
        age_past_interval(&mut agg);
        agg.observe(0.001, 1_000, 1);
        // Interval elapsed but no over-threshold events: nothing to emit.
        assert_eq!(agg.count, 0);
    }

    #[test]
    fn window_keeps_aggregating_across_many_ticks_before_emitting() {
        // The property that makes a 60s window safe: widening the interval
        // loses no information, because everything observed in between is
        // still summarised into the single emission.
        let mut agg = DriftAggregator::new("test", 0.005);
        for i in 1..=500u64 {
            agg.observe(0.01 + (i as f64) * 0.0001, 1_000 + i, i);
        }
        assert_eq!(agg.count, 500, "every over-threshold tick must be counted");
        assert!(
            agg.max_drift_pct >= 0.059,
            "peak must survive: {}",
            agg.max_drift_pct
        );
        assert_eq!(agg.last_epoch, 500);
    }

    #[test]
    fn interval_is_wide_enough_to_bound_log_volume() {
        // Guard the 2026-08-21 fix: at 1s this event was 41% of ALL Titan
        // logging (63,733 of 154,630 lines in 6h). Per role, 6h/interval is
        // the emission ceiling.
        assert!(
            DRIFT_WARN_MIN_INTERVAL >= Duration::from_secs(30),
            "DRIFT_WARN_MIN_INTERVAL={:?} floods the journal; the payload is a \
             summary, so a wider window costs nothing",
            DRIFT_WARN_MIN_INTERVAL
        );
    }
}
