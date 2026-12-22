//! bus_client — Connect to the kernel-owned main bus broker as a client.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch, Mutex};
use tokio::task::JoinHandle;
use tokio_util::sync::{CancellationToken, DropGuard};
use tracing::{debug, info, warn};

use crate::message::{decode_header, encode_simple, MsgHeader};
use titan_core::constants::{FRAME_AUTH_TAG_BYTES, FRAME_CHALLENGE_BYTES};
use titan_core::frame::{compute_hmac, decode_length_prefix, encode_frame, FRAME_MAX_FRAME_BYTES};

/// Errors during bus client connect / handshake / I/O.
#[derive(Debug, thiserror::Error)]
pub enum BusClientError {
    /// Could not connect to the broker socket. Likely the kernel hasn't bound yet (boot-order race) or path is wrong.
    #[error("connect to {path}: {source}")]
    Connect {
        /// Socket path attempted.
        path: String,
        /// Underlying io error.
        #[source]
        source: std::io::Error,
    },
    /// Any socket i/o error — handshake, publish, or subscribe.
    #[error("bus io: {0}")]
    Io(#[from] std::io::Error),
    /// Frame encoding (publish) errored — payload exceeds size cap.
    #[error("frame encode: {0}")]
    FrameEncode(#[from] titan_core::frame::FrameError),
    /// msgpack encoding errored (rare — only for malformed inputs).
    #[error("msgpack encode: {0}")]
    MsgEncode(#[from] crate::message::MsgError),
    /// Subscriber channel dropped — the recv task exited.
    #[error("event channel closed (recv task exited)")]
    EventChannelClosed,
}

/// One inbound event surfaced to the caller.
#[derive(Debug, Clone)]
pub enum InboundEvent {
    /// A bus message arrived. Caller filters on `msg_type`.
    Message {
        /// Message type (e.g. `"SPHERE_PULSE"`).
        msg_type: String,
        /// Source identifier (publisher name).
        src: Option<String>,
        /// Destination — usually `Some("all")` for fanout.
        dst: Option<String>,
        /// Original msgpack bytes — caller decodes per message type.
        raw_bytes: Vec<u8>,
    },
}

/// A client of the bus. It stays one: when its connection ends, for whatever reason, it connects again and
/// repeats its subscription.
pub struct BusClient {
    shared: Arc<Shared>,
    events_rx: Mutex<mpsc::UnboundedReceiver<InboundEvent>>,
    connection: Mutex<Option<JoinHandle<()>>>,
    _ends_with_this: DropGuard,
}

/// What the caller's side and the connection task share.
struct Shared {
    name: String,
    socket_path: PathBuf,
    authkey: Vec<u8>,
    write_half: Mutex<OwnedWriteHalf>,
    link: watch::Sender<Link>,
    /// Repeated on every new connection: the broker knows a subscription per connection.
    subscription: Mutex<Option<(Vec<String>, bool)>>,
    closed: CancellationToken,
}

/// The state of the connection.
#[derive(Clone, Copy, Debug, Default)]
struct Link {
    /// Which connection this is, counted from 0.
    number: u64,
    /// Set while there is none.
    lost_at: Option<Instant>,
}

/// A connection that lasted this long has worked, and is replaced at once.
const LASTED: Duration = Duration::from_secs(1);
/// How long the broker may take for the handshake. During a renewal of the kernel a client waits here for the
/// next one, which may take 10 s to give way to the old one.
const HANDSHAKE_LIMIT: Duration = Duration::from_secs(15);
/// How long a message waits for a new connection, counted from the loss of the old one: callers publish from
/// their tick loops, and those have to go on.
const PUBLISH_WAIT: Duration = Duration::from_millis(500);
/// First retry delay; doubles per consecutive failure up to `RECONNECT_MAX`.
const RECONNECT_BASE: Duration = Duration::from_millis(250);
/// Ceiling for the backoff.
const RECONNECT_MAX: Duration = Duration::from_secs(5);

/// Is this io error the socket telling us the peer is gone?
fn is_peer_gone(e: &std::io::Error) -> bool {
    use std::io::ErrorKind::*;
    matches!(
        e.kind(),
        BrokenPipe | ConnectionReset | ConnectionAborted | NotConnected | UnexpectedEof
    )
}

impl BusClient {
    /// Connect and authenticate. Only this first attempt can fail; later the client connects again by itself.
    /// Subscribe next: the subscription tells the broker who we are.
    pub async fn connect(
        socket_path: &Path,
        authkey: &[u8],
        client_name: &str,
    ) -> Result<Self, BusClientError> {
        let (read_half, write_half) = open(socket_path, authkey).await?;
        let closed = CancellationToken::new();
        let shared = Arc::new(Shared {
            name: client_name.to_string(),
            socket_path: socket_path.to_path_buf(),
            authkey: authkey.to_vec(),
            write_half: Mutex::new(write_half),
            link: watch::Sender::default(),
            subscription: Mutex::new(None),
            closed: closed.clone(),
        });
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let connection = tokio::spawn(keep_connected(shared.clone(), read_half, events_tx));
        Ok(BusClient {
            shared,
            events_rx: Mutex::new(events_rx),
            connection: Mutex::new(Some(connection)),
            _ends_with_this: closed.drop_guard(),
        })
    }

    /// Send `BUS_SUBSCRIBE` to the broker with our `src` name + topic list. `reply_only=false` is the broadcast-
    /// consumer default; pass `true` to declare the subscriber consumes only targeted `dst=<name>` messages.
    pub async fn subscribe(&self, topics: &[&str]) -> Result<(), BusClientError> {
        self.subscribe_with_intent(topics, false).await
    }

    /// Send `BUS_SUBSCRIBE` with explicit `reply_only` intent. `reply_only=true` ↔ subscriber receives ONLY targeted
    /// `dst=<name>` messages (never `dst="all"` broadcasts). The broker silently skips reply_only subscribers from
    /// broadcast fan-out.
    pub async fn subscribe_with_intent(
        &self,
        topics: &[&str],
        reply_only: bool,
    ) -> Result<(), BusClientError> {
        // Remember it BEFORE sending: a new connection repeats what is remembered.
        *self.shared.subscription.lock().await = Some((
            topics.iter().map(|t| (*t).to_string()).collect(),
            reply_only,
        ));
        let frame = subscribe_frame(&self.shared.name, topics, reply_only)?;
        self.shared.send(&frame).await
    }

    /// Publish a message. Caller passes the full msgpack envelope (already includes `type`, `src`, `dst`, `payload`
    /// keys per `encode_simple`).
    pub async fn publish_envelope(&self, envelope_bytes: &[u8]) -> Result<(), BusClientError> {
        self.shared.send(&encode_frame(envelope_bytes)?).await
    }

    /// Convenience: publish a message with type + dst + structured payload. `src` defaults to our client name.
    pub async fn publish(
        &self,
        msg_type: &str,
        dst: Option<&str>,
        payload: Option<rmpv::Value>,
    ) -> Result<(), BusClientError> {
        let envelope = encode_simple(msg_type, Some(self.shared.name.as_str()), dst, payload)?;
        self.publish_envelope(&envelope).await
    }

    /// Internal: respond `BUS_PONG` to broker `BUS_PING`. Called by the recv loop via the events channel — caller's
    /// poll loop pings us.
    pub async fn send_pong(&self) -> Result<(), BusClientError> {
        let envelope = encode_simple(
            "BUS_PONG",
            Some(self.shared.name.as_str()),
            Some("broker"),
            None,
        )?;
        self.publish_envelope(&envelope).await
    }

    /// The next message. `None` only after [`BusClient::shutdown`].
    pub async fn recv(&self) -> Option<InboundEvent> {
        let mut rx = self.events_rx.lock().await;
        rx.recv().await
    }

    /// End the connection for good. Idempotent.
    pub async fn shutdown(&self) {
        self.shared.closed.cancel();
        if let Some(task) = self.connection.lock().await.take() {
            let _ = task.await;
        }
        let _ = self.shared.write_half.lock().await.shutdown().await;
    }

    /// Client name (matches `src` on outbound envelopes).
    pub fn name(&self) -> &str {
        &self.shared.name
    }
}

/// Build `{name, topics, reply_only}` as a `rmpv::Value::Map` per line 789 payload schema. byte-identical
/// guarantee: matches Python ground truth at `bus_socket.py:1391-1396` shape.
fn build_subscribe_payload(name: &str, topics: &[&str], reply_only: bool) -> rmpv::Value {
    let topic_values: Vec<rmpv::Value> = topics
        .iter()
        .map(|t| rmpv::Value::String((*t).into()))
        .collect();
    rmpv::Value::Map(vec![
        (
            rmpv::Value::String("name".into()),
            rmpv::Value::String(name.into()),
        ),
        (
            rmpv::Value::String("topics".into()),
            rmpv::Value::Array(topic_values),
        ),
        (
            rmpv::Value::String("reply_only".into()),
            rmpv::Value::Boolean(reply_only),
        ),
    ])
}

/// The `BUS_SUBSCRIBE` frame.
fn subscribe_frame(
    name: &str,
    topics: &[&str],
    reply_only: bool,
) -> Result<Vec<u8>, BusClientError> {
    let payload = build_subscribe_payload(name, topics, reply_only);
    let envelope = encode_simple("BUS_SUBSCRIBE", Some(name), Some("broker"), Some(payload))?;
    Ok(encode_frame(&envelope)?)
}

/// Connect and authenticate (the other side is `titan_bus::server::perform_handshake`).
async fn open(
    socket_path: &Path,
    authkey: &[u8],
) -> Result<(OwnedReadHalf, OwnedWriteHalf), BusClientError> {
    let connected = UnixStream::connect(socket_path).await;
    let mut stream = connected.map_err(|source| BusClientError::Connect {
        path: socket_path.display().to_string(),
        source,
    })?;
    let handshake = async {
        let mut challenge = [0u8; FRAME_CHALLENGE_BYTES as usize];
        stream.read_exact(&mut challenge).await?;
        let response = compute_hmac(authkey, &challenge);
        debug_assert_eq!(response.len(), FRAME_AUTH_TAG_BYTES as usize);
        stream.write_all(&response).await
    };
    match tokio::time::timeout(HANDSHAKE_LIMIT, handshake).await {
        Ok(done) => done?,
        Err(_) => return Err(std::io::Error::from(std::io::ErrorKind::TimedOut).into()),
    }
    Ok(stream.into_split())
}

impl Shared {
    /// Write a frame, once more on the next connection if this one has ended.
    async fn send(&self, frame: &[u8]) -> Result<(), BusClientError> {
        let (link, error) = match self.write(frame).await {
            Ok(()) => return Ok(()),
            Err((_, e)) if !is_peer_gone(&e) => return Err(e.into()),
            Err(lost) => lost,
        };
        let deadline = link.lost_at.unwrap_or_else(Instant::now) + PUBLISH_WAIT;
        let mut links = self.link.subscribe();
        let next = links.wait_for(|l| l.number > link.number);
        let connected = tokio::time::timeout_at(deadline.into(), next).await.is_ok();
        if !connected {
            return Err(error.into());
        }
        self.write(frame).await.map_err(|(_, e)| e.into())
    }

    /// Write a frame to the connection there is, or say which one has ended.
    async fn write(&self, frame: &[u8]) -> Result<(), (Link, std::io::Error)> {
        let mut write_half = self.write_half.lock().await;
        let link = *self.link.borrow();
        if link.lost_at.is_some() {
            return Err((link, std::io::ErrorKind::NotConnected.into()));
        }
        write_half.write_all(frame).await.map_err(|e| (link, e))
    }

    /// Connect again and repeat the subscription.
    async fn connect_again(&self) -> Result<OwnedReadHalf, BusClientError> {
        let (read_half, mut new) = open(&self.socket_path, &self.authkey).await?;
        let mut write_half = self.write_half.lock().await;
        if let Some((topics, reply_only)) = &*self.subscription.lock().await {
            let topics: Vec<&str> = topics.iter().map(String::as_str).collect();
            new.write_all(&subscribe_frame(&self.name, &topics, *reply_only)?)
                .await?;
        }
        *write_half = new;
        self.link.send_modify(|link| {
            link.number += 1;
            link.lost_at = None;
        });
        Ok(read_half)
    }
}

/// Read what comes in, on one connection after the other, until the client is closed.
async fn keep_connected(
    shared: Arc<Shared>,
    mut read_half: OwnedReadHalf,
    events_tx: mpsc::UnboundedSender<InboundEvent>,
) {
    let name = &shared.name;
    let work = async {
        let mut failures = 0u32;
        loop {
            let since = Instant::now();
            let reason = read_messages(&mut read_half, &events_tx, &shared).await;
            shared
                .link
                .send_modify(|link| link.lost_at = Some(Instant::now()));
            warn!(name = %name, reason = %reason, "bus client: connection ended; connecting again");
            // A broker that does not accept our key closes right after the handshake.
            failures = if since.elapsed() >= LASTED {
                0
            } else {
                failures + 1
            };
            read_half = loop {
                if failures > 0 {
                    let wait = RECONNECT_BASE.saturating_mul(1 << (failures - 1).min(5));
                    tokio::time::sleep(wait.min(RECONNECT_MAX)).await;
                }
                match shared.connect_again().await {
                    Ok(read_half) => break read_half,
                    Err(e) => debug!(name = %name, err = %e, "bus client: not connected yet"),
                }
                failures += 1;
            };
            info!(name = %name, "bus client: connected again");
        }
    };
    tokio::select! {
        () = work => {}
        () = shared.closed.cancelled() => {}
    }
}

/// Pass on what one connection brings, until it ends; returns why. A `BUS_PING` is answered here and not passed
/// on (the broker drops a client that is silent for 15 s).
async fn read_messages(
    read_half: &mut OwnedReadHalf,
    events_tx: &mpsc::UnboundedSender<InboundEvent>,
    shared: &Shared,
) -> String {
    loop {
        let mut prefix = [0u8; 4];
        if let Err(e) = read_half.read_exact(&mut prefix).await {
            return format!("read length prefix: {e}");
        }
        let n = match decode_length_prefix(&prefix) {
            Ok(n) if n as u64 <= FRAME_MAX_FRAME_BYTES => n,
            Ok(n) => return format!("frame too large: {n} bytes"),
            Err(e) => return format!("frame too large: {e}"),
        };
        if n == 0 {
            // Empty frame — broker shouldn't send these but be lenient.
            continue;
        }
        let mut payload = vec![0_u8; n as usize];
        if let Err(e) = read_half.read_exact(&mut payload).await {
            return format!("read payload: {e}");
        }
        let header: MsgHeader = match decode_header(&payload) {
            Ok(h) => h,
            Err(e) => {
                warn!(err = ?e, "bus_client: malformed envelope; dropping");
                continue;
            }
        };
        let Some(msg_type) = header.msg_type else {
            debug!("bus_client: envelope missing 'type' field; dropping");
            continue;
        };
        if msg_type == "BUS_PING" {
            let pong = encode_simple("BUS_PONG", Some(&shared.name), Some("broker"), None)
                .map_err(BusClientError::from)
                .and_then(|envelope| Ok(encode_frame(&envelope)?));
            match pong {
                Ok(frame) => {
                    if let Err((_, e)) = shared.write(&frame).await {
                        return format!("BUS_PONG write failed: {e}");
                    }
                }
                Err(e) => warn!(err = %e, "bus_client: failed to encode BUS_PONG"),
            }
            continue;
        }
        // The other end is gone only when the client is, and then this task ends too.
        let _ = events_tx.send(InboundEvent::Message {
            msg_type,
            src: header.src,
            dst: header.dst,
            raw_bytes: payload,
        });
    }
}

/// Extract the structured payload from a msgpack envelope's `"payload"` field. Returns the payload as a
/// `rmpv::Value` (typically `Value::Map(...)` per the message-specific schema). Callers traverse the Value
/// directly per message-type schema — NO additional msgpack-decode step is needed.
pub fn extract_payload(envelope_bytes: &[u8]) -> Option<rmpv::Value> {
    let value: rmpv::Value =
        rmpv::decode::read_value(&mut std::io::Cursor::new(envelope_bytes)).ok()?;
    if let rmpv::Value::Map(entries) = value {
        for (k, v) in entries {
            if let rmpv::Value::String(s) = &k {
                if s.as_str() == Some("payload") {
                    return Some(v);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;
    use tempfile::tempdir;
    use titan_core::frame::compute_hmac;

    /// Helper: run a fake broker server that completes one handshake against the supplied authkey, then immediately
    /// closes the socket. Returns the socket path.
    async fn fake_broker_handshake_only(
        authkey: Vec<u8>,
    ) -> (tempfile::TempDir, std::path::PathBuf, JoinHandle<()>) {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bus.sock");
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        let task = tokio::spawn(async move {
            if let Ok((mut stream, _)) = listener.accept().await {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                let mut challenge = [0u8; FRAME_CHALLENGE_BYTES as usize];
                rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut challenge);
                stream.write_all(&challenge).await.unwrap();
                let mut response = [0u8; FRAME_AUTH_TAG_BYTES as usize];
                stream.read_exact(&mut response).await.unwrap();
                let expected = compute_hmac(&authkey, &challenge);
                assert_eq!(&response[..], &expected[..], "handshake mismatch");
                // Hold the connection briefly so the client can send
                // BUS_SUBSCRIBE if it wants. Then close.
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        });
        (dir, path, task)
    }

    /// Server side of the handshake, for fake brokers in these tests.
    async fn serve_handshake(stream: &mut tokio::net::UnixStream, authkey: &[u8]) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut challenge = [0u8; FRAME_CHALLENGE_BYTES as usize];
        rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut challenge);
        stream.write_all(&challenge).await.unwrap();
        let mut response = [0u8; FRAME_AUTH_TAG_BYTES as usize];
        stream.read_exact(&mut response).await.unwrap();
        let expected = compute_hmac(authkey, &challenge);
        assert_eq!(&response[..], &expected[..], "handshake mismatch");
    }

    /// FALSIFIER for.
    #[tokio::test]
    async fn publish_reconnects_and_delivers_after_peer_dies() {
        let authkey = b"shared-secret-32-bytes-exactly!!".to_vec();
        let dir = tempdir().unwrap();
        let path = dir.path().join("bus.sock");

        // ── broker #1: handshake, then die (the OOM kill) ──────────────
        let l1 = tokio::net::UnixListener::bind(&path).unwrap();
        let ak = authkey.clone();
        let b1 = tokio::spawn(async move {
            if let Ok((mut stream, _)) = l1.accept().await {
                serve_handshake(&mut stream, &ak).await;
            }
            // listener + stream dropped here => peer gone
        });

        let client = BusClient::connect(&path, &authkey, "inner-spirit")
            .await
            .expect("initial connect");
        client.subscribe(&["SPIRIT_STATE"]).await.ok();
        b1.await.unwrap();

        // ── broker #2 takes over the same path and records what it gets ──
        let _ = std::fs::remove_file(&path);
        let l2 = tokio::net::UnixListener::bind(&path).unwrap();
        let ak2 = authkey.clone();
        let (got_tx, got_rx) = tokio::sync::oneshot::channel::<usize>();
        let b2 = tokio::spawn(async move {
            if let Ok((mut stream, _)) = l2.accept().await {
                serve_handshake(&mut stream, &ak2).await;
                use tokio::io::AsyncReadExt;
                let mut buf = vec![0u8; 4096];
                // First read is the replayed BUS_SUBSCRIBE; keep reading until
                // we have seen more than that, i.e. the actual publish.
                let mut total = 0usize;
                for _ in 0..4 {
                    match stream.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            total += n;
                            if total > 0 {
                                break;
                            }
                        }
                    }
                }
                let _ = got_tx.send(total);
            }
        });

        // Publish until one succeeds. The first write after the peer dies can
        // still land in the socket buffer, so EPIPE may only surface on a
        // later write — exactly as on the live box.
        let payload = rmpv::Value::Map(vec![(
            rmpv::Value::String("v".into()),
            rmpv::Value::Integer(1.into()),
        )]);
        let mut published_ok = false;
        for _ in 0..40 {
            if client
                .publish("SPIRIT_STATE", Some("all"), Some(payload.clone()))
                .await
                .is_ok()
            {
                published_ok = true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            published_ok,
            "publish never succeeded after the peer died — the client did not \
             reconnect (this is the T1 hot loop: EPIPE forever)"
        );

        let delivered = tokio::time::timeout(Duration::from_secs(5), got_rx)
            .await
            .expect("broker #2 never accepted a reconnect")
            .expect("broker #2 task dropped");
        assert!(
            delivered > 0,
            "reconnect happened but the new broker received NOTHING — publish \
             must actually deliver, not merely stop erroring"
        );
        b2.abort();
    }

    #[tokio::test]
    async fn connect_completes_handshake_with_correct_authkey() {
        // C4-2b1 bus_client test 1: handshake succeeds end-to-end
        let authkey = b"shared-secret-32-bytes-exactly!!".to_vec();
        let (_dir, path, server_task) = fake_broker_handshake_only(authkey.clone()).await;

        let client = BusClient::connect(&path, &authkey, "unified-spirit").await;
        assert!(
            client.is_ok(),
            "handshake should succeed: {:?}",
            client.err()
        );
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn a_wrong_key_is_tried_less_and_less_often() {
        // The server finds out, after `connect()` has returned: the client is refused each time it
        // tries, and tries less and less often.
        let dir = tempdir().unwrap();
        let path = dir.path().join("bus.sock");
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        let client = BusClient::connect(&path, b"WRONG-side-authkey-32-bytes-xxx!", "test");
        let mut tries = 0;
        let refuse = async {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                tries += 1;
                stream.write_all(&[7; 32]).await.unwrap();
                let mut response = [0u8; FRAME_AUTH_TAG_BYTES as usize];
                stream.read_exact(&mut response).await.unwrap();
            }
        };
        let _ = tokio::time::timeout(Duration::from_secs(2), async {
            tokio::join!(refuse, async { client.await.unwrap().recv().await })
        })
        .await;
        assert_eq!(tries, 4, "at 0, 0.25, 0.75 and 1.75 s");
    }

    #[test]
    fn extract_payload_returns_nested_map() {
        // line 789 + line 900: envelope payload is a nested
        // structured Value (Map per per-message schema), NOT an opaque
        // Binary blob. Validates the wire-protocol parity closure.
        let inner = rmpv::Value::Map(vec![(
            rmpv::Value::String("phase".into()),
            rmpv::Value::F64(1.234),
        )]);
        let envelope = encode_simple(
            "SPHERE_PULSE",
            Some("titan-trinity-rs"),
            Some("all"),
            Some(inner.clone()),
        )
        .unwrap();
        let extracted = extract_payload(&envelope).unwrap();
        assert_eq!(extracted, inner, "payload roundtrips as nested Value");
    }

    #[test]
    fn extract_payload_returns_none_when_payload_field_missing() {
        // BUS_PING-style envelope with no payload field at all.
        let envelope = encode_simple("BUS_PING", Some("broker"), None, None).unwrap();
        assert!(extract_payload(&envelope).is_none());
    }

    #[test]
    fn build_subscribe_payload_produces_spec_schema() {
        // line 789 payload schema: {name, topics, reply_only}.
        // Verifies the wire-protocol shape matches Python ground
        // truth at bus_socket.py:1391-1396 (nested Map with three keys).
        let payload = build_subscribe_payload(
            "inner-body",
            &["SPHERE_PULSE", "KERNEL_SHUTDOWN_ANNOUNCE"],
            false,
        );
        let entries = match payload {
            rmpv::Value::Map(e) => e,
            other => panic!("expected Map; got {other:?}"),
        };
        let mut name_found = false;
        let mut topics_found = false;
        let mut reply_only_found = false;
        for (k, v) in entries {
            if let rmpv::Value::String(s) = &k {
                match s.as_str() {
                    Some("name") => {
                        assert_eq!(v, rmpv::Value::String("inner-body".into()));
                        name_found = true;
                    }
                    Some("topics") => {
                        if let rmpv::Value::Array(topics) = v {
                            assert_eq!(topics.len(), 2);
                            topics_found = true;
                        }
                    }
                    Some("reply_only") => {
                        assert_eq!(v, rmpv::Value::Boolean(false));
                        reply_only_found = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(name_found, "name field present");
        assert!(topics_found, "topics array present");
        assert!(
            reply_only_found,
            "reply_only present"
        );
    }

    #[test]
    fn build_subscribe_payload_reply_only_true() {
        // reply_only=true intent declaration.
        let payload = build_subscribe_payload("rpc_reply", &[], true);
        let entries = match payload {
            rmpv::Value::Map(e) => e,
            other => panic!("expected Map; got {other:?}"),
        };
        for (k, v) in entries {
            if let rmpv::Value::String(s) = &k {
                if s.as_str() == Some("reply_only") {
                    assert_eq!(v, rmpv::Value::Boolean(true));
                    return;
                }
            }
        }
        panic!("reply_only key missing");
    }

    #[test]
    fn subscribe_payload_round_trips_through_full_envelope_per_spec_8_10() {
        let payload = build_subscribe_payload(
            "inner-body",
            &["UNIFIED_SPIRIT_FILTER_DOWN", "INNER_SPIRIT_FILTER_DOWN"],
            false,
        );
        let envelope = encode_simple(
            "BUS_SUBSCRIBE",
            Some("inner-body"),
            Some("broker"),
            Some(payload.clone()),
        )
        .unwrap();
        // The broker's decode_bus_subscribe_payload expects a Map at "payload".
        let (name, topics, reply_only) =
            crate::message::decode_bus_subscribe_payload(&envelope).unwrap();
        assert_eq!(name.as_deref(), Some("inner-body"));
        assert_eq!(
            topics,
            vec![
                "UNIFIED_SPIRIT_FILTER_DOWN".to_string(),
                "INNER_SPIRIT_FILTER_DOWN".to_string()
            ]
        );
        assert!(!reply_only);
    }

    #[tokio::test]
    async fn subscribe_writes_a_frame_to_broker() {
        // C4-2b1 bus_client test 6: subscribe sends a length-prefixed
        // BUS_SUBSCRIBE envelope to the broker
        let authkey = b"shared-secret-32-bytes-exactly!!".to_vec();
        let dir = tempdir().unwrap();
        let path = dir.path().join("bus.sock");
        let listener = tokio::net::UnixListener::bind(&path).unwrap();

        let received = Arc::new(tokio::sync::Mutex::new(None));
        let received_clone = received.clone();
        let authkey_srv = authkey.clone();
        let server_task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            // Handshake
            let mut challenge = [0u8; FRAME_CHALLENGE_BYTES as usize];
            rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut challenge);
            stream.write_all(&challenge).await.unwrap();
            let mut response = [0u8; FRAME_AUTH_TAG_BYTES as usize];
            stream.read_exact(&mut response).await.unwrap();
            let expected = compute_hmac(&authkey_srv, &challenge);
            assert_eq!(&response[..], &expected[..]);

            // Read one length-prefixed frame
            let mut prefix = [0u8; 4];
            stream.read_exact(&mut prefix).await.unwrap();
            let n = u32::from_le_bytes(prefix) as usize;
            let mut payload = vec![0_u8; n];
            stream.read_exact(&mut payload).await.unwrap();
            let mut lock = received_clone.lock().await;
            *lock = Some(payload);
        });

        let client = BusClient::connect(&path, &authkey, "unified-spirit")
            .await
            .unwrap();
        client
            .subscribe(&["SPHERE_PULSE", "KERNEL_SHUTDOWN_ANNOUNCE"])
            .await
            .unwrap();
        // Give server time to read
        tokio::time::sleep(Duration::from_millis(100)).await;
        client.shutdown().await;

        let _ = server_task.await;
        let received = received.lock().await;
        assert!(
            received.is_some(),
            "broker received the BUS_SUBSCRIBE frame"
        );
        let bytes = received.as_ref().unwrap();
        let header = decode_header(bytes).unwrap();
        assert_eq!(header.msg_type.as_deref(), Some("BUS_SUBSCRIBE"));
        assert_eq!(header.src.as_deref(), Some("unified-spirit"));
    }
}
