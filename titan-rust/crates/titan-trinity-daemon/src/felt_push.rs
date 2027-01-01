//! `FELT_PUSH`: a push on what a part of body or mind senses, held and slowly let go ("He feels through the
//! door").

use std::time::Instant;

use rmpv::Value;

use crate::error::DaemonError;

/// Bus message type. Payload: `{part: str, values: [one float for each value of the part], half_s: float}`.
pub const FELT_PUSH_TOPIC: &str = "FELT_PUSH";

/// What a part with `N` values still holds of everything that pushed it.
#[derive(Debug)]
pub struct HeldPush<const N: usize> {
    values: [f32; N],
    half_s: f64,
    at: Option<Instant>,
}

impl<const N: usize> Default for HeldPush<N> {
    fn default() -> Self {
        Self {
            values: [0.0; N],
            half_s: 1.0,
            at: None,
        }
    }
}

impl<const N: usize> HeldPush<N> {
    /// Take in a push. One for another part is left alone.
    pub fn hear(&mut self, part: &str, payload: &Value, now: Instant) -> Result<(), DaemonError> {
        let broken = |what: &str| DaemonError::MsgpackDecode(format!("FELT_PUSH: {what}"));
        if payload["part"].as_str() != Some(part) {
            return Ok(());
        }
        let half_s = payload["half_s"]
            .as_f64()
            .filter(|s| s.is_finite() && *s > 0.0)
            .ok_or_else(|| broken("half_s"))?;
        let pushed: Vec<f32> = payload["values"]
            .as_array()
            .ok_or_else(|| broken("values"))?
            .iter()
            .filter_map(Value::as_f64)
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .collect();
        if pushed.len() != N {
            return Err(broken("one number for each value of the part is needed"));
        }
        self.fade(now);
        self.half_s = half_s;
        for (held, push) in self.values.iter_mut().zip(pushed) {
            *held += push;
        }
        Ok(())
    }

    /// What the part senses together with what it still holds.
    pub fn added_to(&mut self, sensed: &[f32; N], now: Instant) -> [f32; N] {
        self.fade(now);
        std::array::from_fn(|i| (sensed[i] + self.values[i]).clamp(0.0, 1.0))
    }

    fn fade(&mut self, now: Instant) {
        if let Some(before) = self.at.replace(now) {
            let left = 0.5_f64.powf(now.duration_since(before).as_secs_f64() / self.half_s) as f32;
            self.values.iter_mut().for_each(|v| *v *= left);
        }
    }
}
