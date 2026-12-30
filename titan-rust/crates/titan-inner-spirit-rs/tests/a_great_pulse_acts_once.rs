//! a great pulse acts once on the inner spirit, then it is over.

#[path = "../../titan-trinity-daemon/tests/shared/one_pulse.rs"]
mod one_pulse;

#[tokio::test(flavor = "multi_thread")]
async fn a_great_pulse_acts_once_on_the_inner_spirit() {
    one_pulse::acts_once(env!("CARGO_BIN_EXE_titan-inner-spirit-rs"), "inner").await;
}
