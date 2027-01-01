//! what somebody brings him moves his inner mind for a while and is let go.

#[path = "../../titan-trinity-daemon/tests/shared/one_push.rs"]
mod one_push;

#[tokio::test(flavor = "multi_thread")]
async fn a_push_is_held_by_the_inner_mind_and_fades() {
    one_push::is_held_and_fades::<15>(env!("CARGO_BIN_EXE_titan-inner-mind-rs"), "inner_mind")
        .await;
}
