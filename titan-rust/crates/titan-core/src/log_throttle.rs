//! Bounded logging for errors that can repeat at tick rate.
//!
//! Earned by `BUG-KERNEL-STATE-PUBLISH-BROKEN-PIPE-HOTLOOP-20260816`: a bus
//! publish failed ~105×/second for over two days and every occurrence was
//! `warn!`-logged. That produced **4.3 million identical lines** in the live
//! `/var/log/syslog` (plus 2.2M in the previous rotation), filled `/var/log`
//! to 1.2 GB on a root filesystem at 98%, and buried every other signal.
//!
//! The rule this encodes: **a persistent fault should be loud once and cheap
//! thereafter.** Silencing it entirely would be the opposite mistake — the
//! failure must stay visible, and the running total is what makes "still
//! broken, 400,000 times now" legible at a glance.

/// Emit-on-first, then every Nth occurrence, carrying the running total.
///
/// Not thread-safe by design: hold one per call site, on the loop that owns it.
#[derive(Debug)]
pub struct LogThrottle {
    count: u64,
    every: u64,
}

impl LogThrottle {
    /// `every` = emit one line per this many occurrences after the first.
    /// A value of 0 or 1 means "emit every time".
    pub const fn new(every: u64) -> Self {
        Self { count: 0, every }
    }

    /// Record an occurrence. Returns `Some(total_so_far)` when the caller
    /// should log, `None` when it should stay quiet.
    pub fn record(&mut self) -> Option<u64> {
        self.count = self.count.saturating_add(1);
        let every = self.every.max(1);
        if self.count == 1 || self.count.is_multiple_of(every) {
            Some(self.count)
        } else {
            None
        }
    }

    /// Occurrences seen so far.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Reset after a recovery, so the next fault is loud again.
    pub fn reset(&mut self) {
        self.count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_first_then_every_nth_and_reports_the_total() {
        let mut t = LogThrottle::new(100);
        assert_eq!(t.record(), Some(1), "first occurrence must always be loud");
        for _ in 2..100 {
            assert_eq!(t.record(), None, "must stay quiet between emissions");
        }
        assert_eq!(t.record(), Some(100), "100th must emit, carrying the total");
        for _ in 101..200 {
            assert_eq!(t.record(), None);
        }
        assert_eq!(t.record(), Some(200));
    }

    #[test]
    fn bounds_a_hot_loop_the_way_the_incident_needed() {
        // The live rate: ~105/s for 2 days produced 4.3M lines. At every=1000
        // the same fault produces ~4.3k — legible, and it never fills a disk.
        let mut t = LogThrottle::new(1000);
        let emitted = (0..4_300_000).filter(|_| t.record().is_some()).count();
        // 4300 multiples of 1000, PLUS the always-loud first occurrence.
        assert_eq!(emitted, 4301, "expected a ~1000x reduction, got {emitted}");
        assert_eq!(t.count(), 4_300_000, "the TOTAL must still be tracked");
    }

    #[test]
    fn reset_makes_the_next_fault_loud_again() {
        let mut t = LogThrottle::new(10);
        t.record();
        t.reset();
        assert_eq!(t.count(), 0);
        assert_eq!(t.record(), Some(1));
    }

    #[test]
    fn every_zero_or_one_emits_every_time() {
        for every in [0u64, 1] {
            let mut t = LogThrottle::new(every);
            assert_eq!(t.record(), Some(1));
            assert_eq!(t.record(), Some(2));
        }
    }
}
