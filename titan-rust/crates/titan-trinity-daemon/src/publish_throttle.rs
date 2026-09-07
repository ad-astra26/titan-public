//! `PublishThrottle` — time-based gate for outer-trinity bus publishes.

use std::time::{Duration, Instant};

/// Time-based throttle for outer-trinity bus publish rate-limiting.
#[derive(Debug)]
pub struct PublishThrottle {
    interval: Duration,
    last_publish: Option<Instant>,
}

impl PublishThrottle {
    /// Create a throttle with a fixed interval (in seconds, from TOML `OUTER_*_BUS_PUBLISH_INTERVAL_S` constant).
    pub fn new(interval_s: f64) -> Self {
        debug_assert!(
            interval_s > 0.0,
            "PublishThrottle interval must be positive, got {interval_s}"
        );
        Self {
            interval: Duration::from_secs_f64(interval_s),
            last_publish: None,
        }
    }

    /// Returns `true` if a publish should fire NOW. Consumes the slot — calling twice in a row without `interval`
    /// elapsing between calls will return `true, false`.
    pub fn should_publish(&mut self) -> bool {
        let now = Instant::now();
        match self.last_publish {
            None => {
                self.last_publish = Some(now);
                true
            }
            Some(prev) if now.duration_since(prev) >= self.interval => {
                self.last_publish = Some(now);
                true
            }
            _ => false,
        }
    }

    /// Configured interval (for diagnostics + tests).
    pub fn interval(&self) -> Duration {
        self.interval
    }

    /// Time since last publish (`None` if never published).
    pub fn since_last(&self) -> Option<Duration> {
        self.last_publish.map(|t| t.elapsed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_call_returns_true() {
        let mut t = PublishThrottle::new(5.0);
        assert!(t.should_publish());
    }

    #[test]
    fn second_immediate_call_returns_false() {
        let mut t = PublishThrottle::new(5.0);
        assert!(t.should_publish());
        assert!(!t.should_publish());
    }

    #[test]
    fn returns_true_after_interval() {
        let mut t = PublishThrottle::new(0.001); // 1ms for fast test
        assert!(t.should_publish());
        std::thread::sleep(Duration::from_millis(2));
        assert!(t.should_publish());
    }

    #[test]
    fn interval_accessor_matches_constructor() {
        let t = PublishThrottle::new(45.0);
        assert_eq!(t.interval(), Duration::from_secs(45));
    }

    #[test]
    fn since_last_is_none_before_first_publish() {
        let t = PublishThrottle::new(5.0);
        assert!(t.since_last().is_none());
    }

    #[test]
    fn since_last_is_some_after_publish() {
        let mut t = PublishThrottle::new(5.0);
        t.should_publish();
        let elapsed = t.since_last().expect("populated after publish");
        assert!(elapsed < Duration::from_millis(100));
    }

    #[test]
    fn body_slowest_invariant_holds_for_canonical_intervals() {
        use titan_core::constants::{
            OUTER_BODY_BUS_PUBLISH_INTERVAL_S, OUTER_MIND_BUS_PUBLISH_INTERVAL_S,
            OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S,
        };
        const _: () =
            assert!(OUTER_BODY_BUS_PUBLISH_INTERVAL_S > OUTER_MIND_BUS_PUBLISH_INTERVAL_S);
        const _: () =
            assert!(OUTER_MIND_BUS_PUBLISH_INTERVAL_S > OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S);
        // Locked values per TOML
        assert_eq!(OUTER_BODY_BUS_PUBLISH_INTERVAL_S, 45.0);
        assert_eq!(OUTER_MIND_BUS_PUBLISH_INTERVAL_S, 15.0);
        assert_eq!(OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S, 5.0);
    }
}
