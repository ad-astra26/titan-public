//! control_subscriber — the commands the kernel takes from the bus.

use std::path::PathBuf;
use std::time::Duration;

use tokio::time::Instant;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

use titan_bus::{BusClient, InboundEvent};

use crate::kernel_supervisor::ApiReloadCommand;
use crate::renewal::RenewRequest;

/// The bus topic the kernel subscribes.
const TOPIC: &str = "KERNEL_API_RELOAD_REQUEST";

/// The other one.
const RENEW_TOPIC: &str = "SWAP_SUBTREE_REQUEST";

/// Our subscriber identity on the bus. Distinct from the kernel-internal publisher labels (`kernel:clocks`,
/// `kernel:supervisor`) so the broker's echo-skip + audit logs disambiguate the inbound control channel.
const SUBSCRIBER_NAME: &str = "kernel";

/// Reconnect / retry backoff (the kernel's own broker is local + always up in steady state, so a short fixed
/// delay is ample — this only paces a boot-order race or a transient socket churn).
const RECONNECT_DELAY: Duration = Duration::from_secs(1);

/// Coalescing window for duplicate reload triggers. A single `reload-api` publish can reach this subscriber more
/// than once (a publish-path fan-out artifact), and a fat-fingered operator double-fire is never a distinct
/// operation — a swap takes seconds. We forward at most ONE reload command per window; later duplicates are
/// dropped here so they never produce a redundant swap attempt + a spurious `SUPERVISION_API_RELOAD_REJECTED`
/// (the concurrency guard in `run_api_swap` remains the deeper backstop for genuinely-distinct requests that
/// arrive after a swap is already in flight).
const RELOAD_DEDUP_WINDOW: Duration = Duration::from_secs(3);

/// Spawn the kernel's inbound bus subscriber. Returns the task handle (awaited at shutdown).
pub fn spawn_control_subscriber(
    bus_socket: PathBuf,
    authkey: Vec<u8>,
    reload_tx: mpsc::Sender<ApiReloadCommand>,
    renew_tx: mpsc::Sender<RenewRequest>,
    last_swap: Option<String>,
    shutdown: CancellationToken,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        run(
            bus_socket, authkey, reload_tx, renew_tx, last_swap, shutdown,
        )
        .await
    })
}

async fn run(
    bus_socket: PathBuf,
    authkey: Vec<u8>,
    reload_tx: mpsc::Sender<ApiReloadCommand>,
    renew_tx: mpsc::Sender<RenewRequest>,
    mut last_swap: Option<String>,
    shutdown: CancellationToken,
) {
    // Last reload command forwarded to the api watch loop — used to coalesce
    // duplicate triggers within RELOAD_DEDUP_WINDOW. Held across reconnects so
    // a duplicate that straddles a socket churn is still dropped.
    let mut last_forwarded: Option<Instant> = None;
    loop {
        // ── Connect ───────────────────────────────────────────────────────
        let client = match BusClient::connect(&bus_socket, &authkey, SUBSCRIBER_NAME).await {
            Ok(c) => c,
            Err(e) => {
                warn!(
                    err = ?e,
                    path = ?bus_socket,
                    "control subscriber: connect to own broker failed; retrying"
                );
                if sleep_or_shutdown(&shutdown).await {
                    return;
                }
                continue;
            }
        };

        // ── Subscribe ─────────────────────────────────────────────────────
        if let Err(e) = client.subscribe(&[TOPIC, RENEW_TOPIC]).await {
            warn!(err = ?e, "control subscriber: subscribe failed; reconnecting");
            client.shutdown().await;
            if sleep_or_shutdown(&shutdown).await {
                return;
            }
            continue;
        }
        info!(
            event = "KERNEL_API_RELOAD_SUBSCRIBER_READY",
            topic = TOPIC,
            "kernel inbound bus subscriber attached (first inbound subscriber)"
        );

        // ── Receive loop ──────────────────────────────────────────────────
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => {
                    info!("control subscriber: shutdown — closing");
                    client.shutdown().await;
                    return;
                }
                ev = client.recv() => {
                    match ev {
                        Some(InboundEvent::Message { msg_type, raw_bytes, .. })
                            if msg_type == TOPIC =>
                        {
                            let (reason, requested_by) = decode_reload_payload(&raw_bytes);
                            // Coalesce duplicate triggers (publish-path fan-out
                            // or operator double-fire) within the dedup window —
                            // forward at most one swap per window.
                            let now = Instant::now();
                            if let Some(prev) = last_forwarded {
                                if now.duration_since(prev) < RELOAD_DEDUP_WINDOW {
                                    info!(
                                        event = "KERNEL_API_RELOAD_REQUEST_COALESCED",
                                        reason = %reason,
                                        requested_by = %requested_by,
                                        "duplicate api reload request within dedup window; dropping (one swap already forwarded)"
                                    );
                                    continue;
                                }
                            }
                            last_forwarded = Some(now);
                            info!(
                                event = "KERNEL_API_RELOAD_REQUEST_RECV",
                                reason = %reason,
                                requested_by = %requested_by,
                                "received api reload request; forwarding to api watch loop"
                            );
                            if let Err(e) = reload_tx
                                .send(ApiReloadCommand { reason, requested_by })
                                .await
                            {
                                // Receiver gone = api watch task exited (kernel
                                // tearing down). Nothing actionable; log + keep
                                // serving the bus until shutdown fires.
                                error!(
                                    err = ?e,
                                    "control subscriber: api watch loop receiver closed; \
                                     reload not delivered"
                                );
                            }
                        }
                        Some(InboundEvent::Message { msg_type, raw_bytes, .. })
                            if msg_type == RENEW_TOPIC =>
                        {
                            let Some(swap_id) = kernel_swap_id(&raw_bytes) else {
                                warn!("swap request without a swap_id, or not for the kernel; ignored");
                                continue;
                            };
                            if last_swap.as_ref() == Some(&swap_id) {
                                continue; // the same request again
                            }
                            info!(event = "KERNEL_RENEWAL_REQUESTED", swap_id = %swap_id, "renewal requested");
                            last_swap = Some(swap_id.clone());
                            if renew_tx.try_send(RenewRequest { swap_id }).is_err() {
                                warn!("renewal request dropped: others are waiting already");
                            }
                        }
                        // Other topics shouldn't arrive (we only subscribed two);
                        // ignore defensively.
                        Some(InboundEvent::Message { .. }) => {}
                        Some(InboundEvent::Disconnected { reason }) => {
                            warn!(reason = %reason, "control subscriber disconnected; reconnecting");
                            break;
                        }
                        None => {
                            warn!("control subscriber: event channel closed; reconnecting");
                            break;
                        }
                    }
                }
            }
        }

        // Reconnect after a brief pause (unless shutting down).
        client.shutdown().await;
        if sleep_or_shutdown(&shutdown).await {
            return;
        }
    }
}

/// Sleep `RECONNECT_DELAY`, or return `true` immediately if shutdown fired.
async fn sleep_or_shutdown(shutdown: &CancellationToken) -> bool {
    tokio::select! {
        _ = tokio::time::sleep(RECONNECT_DELAY) => false,
        _ = shutdown.cancelled() => true,
    }
}

/// The `swap_id` of a `SWAP_SUBTREE_REQUEST` whose target is the kernel.
fn kernel_swap_id(envelope_bytes: &[u8]) -> Option<String> {
    let payload = titan_bus::client::extract_payload(envelope_bytes)?;
    let field = |name| {
        let (_, v) = payload
            .as_map()?
            .iter()
            .find(|(k, _)| k.as_str() == Some(name))?;
        v.as_str().filter(|s| !s.is_empty())
    };
    (field("target_root") == Some("kernel"))
        .then(|| field("swap_id").map(str::to_owned))
        .flatten()
}

/// Extract `{reason, requested_by}` from a `KERNEL_API_RELOAD_REQUEST` envelope ( payload `{ts, reason,
/// requested_by}`). Missing fields fall back to sane defaults so a malformed command still produces an auditable
/// reload.
fn decode_reload_payload(envelope_bytes: &[u8]) -> (String, String) {
    let mut reason = String::from("unspecified");
    let mut requested_by = String::from("unknown");
    if let Some(rmpv::Value::Map(entries)) = titan_bus::client::extract_payload(envelope_bytes) {
        for (k, v) in entries {
            if let rmpv::Value::String(ks) = &k {
                match ks.as_str() {
                    Some("reason") => {
                        if let Some(s) = v.as_str() {
                            reason = s.to_string();
                        }
                    }
                    Some("requested_by") => {
                        if let Some(s) = v.as_str() {
                            requested_by = s.to_string();
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (reason, requested_by)
}

#[cfg(test)]
mod tests {
    use super::*;
    use titan_bus::message::encode_simple;

    #[test]
    fn decode_reload_payload_extracts_fields() {
        let payload = rmpv::Value::Map(vec![
            (
                rmpv::Value::String("ts".into()),
                rmpv::Value::F64(1779000000.0),
            ),
            (
                rmpv::Value::String("reason".into()),
                rmpv::Value::String("deploy dashboard.py allowlist edit".into()),
            ),
            (
                rmpv::Value::String("requested_by".into()),
                rmpv::Value::String("operator@t1".into()),
            ),
        ]);
        let envelope =
            encode_simple(TOPIC, Some("operator"), Some("kernel"), Some(payload)).unwrap();
        let (reason, requested_by) = decode_reload_payload(&envelope);
        assert_eq!(reason, "deploy dashboard.py allowlist edit");
        assert_eq!(requested_by, "operator@t1");
    }

    #[test]
    fn decode_reload_payload_defaults_on_missing_fields() {
        let payload = rmpv::Value::Map(vec![(
            rmpv::Value::String("ts".into()),
            rmpv::Value::F64(1779000000.0),
        )]);
        let envelope =
            encode_simple(TOPIC, Some("operator"), Some("kernel"), Some(payload)).unwrap();
        let (reason, requested_by) = decode_reload_payload(&envelope);
        assert_eq!(reason, "unspecified");
        assert_eq!(requested_by, "unknown");
    }

    #[test]
    fn decode_reload_payload_handles_garbage() {
        let (reason, requested_by) = decode_reload_payload(b"not-msgpack");
        assert_eq!(reason, "unspecified");
        assert_eq!(requested_by, "unknown");
    }

    /// Full P2 path: a `KERNEL_API_RELOAD_REQUEST` published to a real broker is received by the kernel subscriber
    /// and forwarded as an `ApiReloadCommand` onto the api watch_loop's reload channel. This proves "the command
    /// reaches the loop" ( P2 acceptance).
    #[tokio::test]
    async fn reload_request_published_reaches_reload_channel() {
        use std::time::Duration;
        use titan_bus::{BusBroker, BusClient};
        use tokio::sync::mpsc;
        use tokio_util::sync::CancellationToken;

        const AUTHKEY: &[u8] = b"shared-secret-32-bytes-exactly!!";

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("titan_bus_TEST.sock");

        // Stand up a real broker (the kernel's own broker, in production).
        let mut broker = BusBroker::new("TEST", AUTHKEY.to_vec());
        broker.start(&sock).await.unwrap();

        // Spawn the kernel subscriber against it.
        let (tx, mut rx) = mpsc::channel::<ApiReloadCommand>(8);
        let shutdown = CancellationToken::new();
        let handle = spawn_control_subscriber(
            sock.clone(),
            AUTHKEY.to_vec(),
            tx,
            mpsc::channel(1).0,
            None,
            shutdown.clone(),
        );

        // Allow connect + BUS_SUBSCRIBE to land.
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(
            broker.subscriber_count().await >= 1,
            "kernel subscriber should be connected"
        );

        // Publish a reload request as the operator surface would.
        let publisher = BusClient::connect(&sock, AUTHKEY, "operator")
            .await
            .unwrap();
        let payload = rmpv::Value::Map(vec![
            (
                rmpv::Value::String("ts".into()),
                rmpv::Value::F64(1779000000.0),
            ),
            (
                rmpv::Value::String("reason".into()),
                rmpv::Value::String("deploy dashboard.py edit".into()),
            ),
            (
                rmpv::Value::String("requested_by".into()),
                rmpv::Value::String("operator@t1".into()),
            ),
        ]);
        publisher
            .publish("KERNEL_API_RELOAD_REQUEST", Some("all"), Some(payload))
            .await
            .unwrap();

        // The subscriber must forward an ApiReloadCommand onto the channel.
        let cmd = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("reload command should arrive within 3s")
            .expect("reload channel should be open");
        assert_eq!(cmd.reason, "deploy dashboard.py edit");
        assert_eq!(cmd.requested_by, "operator@t1");

        // Clean shutdown.
        publisher.shutdown().await;
        shutdown.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
        broker.stop().await;
    }
}
