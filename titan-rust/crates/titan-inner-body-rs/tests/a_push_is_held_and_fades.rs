//! what somebody brings him moves his inner body for a while and is let go.

#[path = "../../titan-trinity-daemon/tests/shared/one_push.rs"]
mod one_push;

#[tokio::test(flavor = "multi_thread")]
async fn a_push_is_held_by_the_inner_body_and_fades() {
    one_push::is_held_and_fades::<5>(env!("CARGO_BIN_EXE_titan-inner-body-rs"), "inner_body").await;
}
