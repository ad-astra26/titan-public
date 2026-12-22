//! broker — Top-level `BusBroker` that wires accept loop + per-connection tasks + heartbeat + slow-consumer +
//! fanout routing.

use std::collections::HashMap;
use std::net::Shutdown;
use std::os::fd::{AsFd, OwnedFd};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::net::UnixListener;
use tokio::sync::{mpsc, watch, Mutex, Notify};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

use crate::boot_buffer::{BootBuffer, BootBufferPushOutcome};
use crate::drift_bridge::bridge_emit_names;
use crate::heartbeat::run_heartbeat_loop;
use crate::message::{rewrite_msg_type, MsgHeader};
use crate::ring::Envelope;
use crate::server::{perform_handshake, run_recv_loop, InboundEvent};
use crate::slow_consumer::run_slow_consumer_loop;
use crate::subscriber::{AwaitedClient, BrokerSubscriber, SubscriberMap};
use titan_core::bus_specs::{get_spec, Priority};

/// Errors during broker lifecycle.
#[derive(Debug, thiserror::Error)]
pub enum BrokerError {
    /// Broker not in a state to perform the requested operation.
    #[error("broker not running (or already stopped)")]
    NotRunning,
    /// Failed to bind the Unix socket.
    #[error("failed to bind {path}: {source}")]
    BindFailed {
        /// Socket path attempted.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// I/O error during operation.
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
}

/// How long the messages of a client are kept that was connected to the broker before this one.
pub const RETURN_LIMIT: Duration = Duration::from_secs(10);

/// How long a hand-over waits for clients to take their messages.
const LAST_DELIVERIES: Duration = Duration::from_millis(100);

/// What a broker leaves for the next one ([`BusBroker::hand_over`]).
#[derive(Debug)]
pub struct HandedOver {
    /// The listening socket. Clients that connect meanwhile wait in its queue.
    pub listener: OwnedFd,
    /// The clients that were connected, with what they have not taken yet, for [`BusBroker::start_on`].
    pub clients: Vec<AwaitedClient>,
}

/// A way for messages to come in. The accept loop has one, and so has every connection that is read; a hand-over
/// waits until none is left.
struct Intake {
    tx: mpsc::UnboundedSender<(String, InboundEvent)>,
    /// Given once, at a hand-over: nothing more is accepted or read.
    draining: CancellationToken,
    open: Arc<watch::Sender<usize>>,
}

impl Intake {
    fn new(
        tx: mpsc::UnboundedSender<(String, InboundEvent)>,
        draining: CancellationToken,
        open: Arc<watch::Sender<usize>>,
    ) -> Self {
        open.send_modify(|n| *n += 1);
        Self { tx, draining, open }
    }
}

impl Clone for Intake {
    fn clone(&self) -> Self {
        Self::new(self.tx.clone(), self.draining.clone(), self.open.clone())
    }
}

impl Drop for Intake {
    fn drop(&mut self) {
        self.open.send_modify(|n| *n -= 1);
    }
}

/// What a started broker keeps running and open.
struct Serving {
    loops: [JoinHandle<()>; 4],
    sock_path: PathBuf,
    /// A second handle on the listening socket, for [`BusBroker::hand_over`].
    listener: OwnedFd,
}

/// Top-level broker handle. One per Titan kernel.
pub struct BusBroker {
    titan_id: String,
    authkey: Arc<Vec<u8>>,
    subs: Arc<Mutex<SubscriberMap>>,
    notify_per_sub: Arc<Mutex<HashMap<String, Arc<Notify>>>>,
    inbound_tx: parking_lot::Mutex<Option<mpsc::UnboundedSender<(String, InboundEvent)>>>,
    inbound_handle: parking_lot::Mutex<Option<JoinHandle<()>>>,
    /// What [`Self::stop`] ends. Behind a lock, so that whoever shares the broker can stop it.
    serving: parking_lot::Mutex<Option<Serving>>,
    shutdown: Arc<Notify>,
    /// Given once, at a hand-over: nothing more is accepted or read.
    draining: CancellationToken,
    /// How many [`Intake`]s there are.
    intakes: Arc<watch::Sender<usize>>,
    anon_counter: Arc<Mutex<u64>>,
    /// boot-window buffer — holds targeted P0 messages whose destination subscriber has not yet attached. Drained on
    /// BUS_SUBSCRIBE; TTL-evicted on lazy GC during fanout.
    boot_buffer: Arc<Mutex<BootBuffer>>,
}

impl BusBroker {
    /// Construct a new broker (does NOT bind the socket — call [`start`]).
    pub fn new(titan_id: impl Into<String>, authkey: Vec<u8>) -> Self {
        Self {
            titan_id: titan_id.into(),
            authkey: Arc::new(authkey),
            subs: Arc::new(Mutex::new(HashMap::new())),
            notify_per_sub: Arc::new(Mutex::new(HashMap::new())),
            inbound_tx: parking_lot::Mutex::new(None),
            inbound_handle: parking_lot::Mutex::new(None),
            serving: parking_lot::Mutex::new(None),
            shutdown: Arc::new(Notify::new()),
            draining: CancellationToken::new(),
            intakes: Arc::new(watch::Sender::new(0)),
            anon_counter: Arc::new(Mutex::new(0)),
            boot_buffer: Arc::new(Mutex::new(BootBuffer::new())),
        }
    }

    /// Bind the Unix socket + start accept + heartbeat + slow-consumer loops.
    pub async fn start(&mut self, sock_path: impl Into<PathBuf>) -> Result<(), BrokerError> {
        let sock_path = sock_path.into();

        // Idempotent-failsafe: unlink stale socket file
        if sock_path.exists() {
            let _ = std::fs::remove_file(&sock_path);
        }

        let listener = UnixListener::bind(&sock_path).map_err(|e| BrokerError::BindFailed {
            path: sock_path.clone(),
            source: e,
        })?;

        // Set socket file mode 0600 (owner-only) — same as Python broker
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
        }

        self.serve(listener, sock_path, Vec::new())
    }

    /// Start on a socket that is already listening: the one the broker before this one handed over. What is sent to
    /// its `clients` before they are back waits for them, for [`RETURN_LIMIT`].
    pub fn start_on(
        &mut self,
        listener: std::os::unix::net::UnixListener,
        sock_path: impl Into<PathBuf>,
        clients: Vec<AwaitedClient>,
    ) -> Result<(), BrokerError> {
        listener.set_nonblocking(true)?;
        self.serve(UnixListener::from_std(listener)?, sock_path.into(), clients)
    }

    fn serve(
        &mut self,
        listener: UnixListener,
        sock_path: PathBuf,
        clients: Vec<AwaitedClient>,
    ) -> Result<(), BrokerError> {
        let awaited = clients.into_iter().enumerate().map(|(i, client)| {
            let key = format!("awaited-{i}"); // never the key of a connection
            (key, BrokerSubscriber::awaited(client))
        });
        // Nobody else has this broker yet, so the lock is free.
        if let Ok(mut subs) = self.subs.try_lock() {
            subs.extend(awaited);
        }
        let forget = tokio::spawn(Self::forget_who_is_not_back(self.subs.clone()));
        let second = listener.as_fd().try_clone_to_owned()?;
        info!(titan_id = %self.titan_id, path = ?sock_path, "bus broker listening");

        // Inbound channel: recv tasks → broker dispatcher
        let (inbound_tx, inbound_rx) = mpsc::unbounded_channel();
        *self.inbound_tx.lock() = Some(inbound_tx.clone());

        // Spawn dispatcher task
        *self.inbound_handle.lock() = Some(tokio::spawn(Self::run_inbound_dispatcher(
            inbound_rx,
            self.subs.clone(),
            self.notify_per_sub.clone(),
            self.boot_buffer.clone(),
        )));

        // Spawn heartbeat loop
        let heartbeat = tokio::spawn(run_heartbeat_loop(
            self.subs.clone(),
            self.notify_per_sub.clone(),
            self.shutdown.clone(),
        ));

        // Spawn slow-consumer loop
        let slow_consumer = tokio::spawn(run_slow_consumer_loop(
            self.subs.clone(),
            self.shutdown.clone(),
        ));

        // Spawn accept loop
        let accept = tokio::spawn(Self::run_accept_loop(
            listener,
            self.authkey.clone(),
            self.subs.clone(),
            self.notify_per_sub.clone(),
            Intake::new(inbound_tx, self.draining.clone(), self.intakes.clone()),
            self.anon_counter.clone(),
            self.shutdown.clone(),
        ));

        *self.serving.lock() = Some(Serving {
            loops: [accept, heartbeat, slow_consumer, forget],
            sock_path,
            listener: second,
        });
        Ok(())
    }

    /// Graceful shutdown: signal all tasks, await joins, unlink socket. A second call does nothing.
    pub async fn stop(&self) {
        // Notify all background loops
        for _ in 0..4 {
            // Heartbeat + slow_consumer + accept loop both wait on the same
            // shutdown notify. notify_waiters() wakes ALL pending listeners.
            self.shutdown.notify_waiters();
        }

        {
            let mut subs = self.subs.lock().await;
            for sub in subs.values_mut() {
                sub.signal_close();
            }
        }
        for notify in self.notify_per_sub.lock().await.values() {
            notify.notify_waiters();
        }

        // Drop inbound channel — dispatcher exits when channel closes
        *self.inbound_tx.lock() = None;

        // Wait for tasks
        let serving = self.serving.lock().take();
        let inbound = self.inbound_handle.lock().take();
        if let Some(h) = inbound {
            h.abort();
            let _ = h.await;
        }
        if let Some(serving) = serving {
            for h in serving.loops {
                h.abort();
                let _ = h.await;
            }
            // Unlink socket file
            let _ = std::fs::remove_file(serving.sock_path);
        }

        info!(titan_id = %self.titan_id, "bus broker stopped");
    }

    /// Stop for a successor: deliver what clients have already sent, then close their connections and return the
    /// listening socket, still open. Never takes longer than `limit`.
    pub async fn hand_over(&self, limit: Duration) -> Result<HandedOver, BrokerError> {
        let listener = match self.serving.lock().as_ref() {
            Some(serving) => serving.listener.try_clone()?,
            None => return Err(BrokerError::NotRunning),
        };
        self.draining.cancel();
        let _ = tokio::time::timeout(limit, async {
            let _ = self.intakes.subscribe().wait_for(|n| *n == 0).await;
            // Nobody else can send in, so the dispatcher ends when it has routed the last message.
            *self.inbound_tx.lock() = None;
            let dispatcher = self.inbound_handle.lock().take();
            if let Some(h) = dispatcher {
                let _ = h.await;
            }
        })
        .await;
        // A client that reads gets the rest now; one that is busy gets it from the next broker.
        let _ = tokio::time::timeout(LAST_DELIVERIES, async {
            while self.undelivered().await > 0 {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await;
        let mut clients = Vec::new();
        for sub in self.subs.lock().await.values_mut() {
            if sub.has_subscribed && !sub.closed {
                clients.push(sub.to_await());
            }
            sub.signal_close();
        }
        let waiting: Vec<(&str, usize)> = clients
            .iter()
            .filter(|c| !c.messages.is_empty())
            .map(|c| (c.name.as_str(), c.messages.len()))
            .collect();
        info!(titan_id = %self.titan_id, ?waiting, "bus broker handed over");
        Ok(HandedOver { listener, clients })
    }

    async fn undelivered(&self) -> usize {
        let subs = self.subs.lock().await;
        subs.values()
            .filter(|s| !s.closed)
            .map(BrokerSubscriber::undelivered)
            .sum()
    }

    /// Returns the number of currently-connected subscribers (test helper).
    pub async fn subscriber_count(&self) -> usize {
        let subs = self.subs.lock().await;
        subs.values().filter(|s| !s.awaited).count()
    }

    /// The names of the clients whose messages wait for them.
    pub async fn awaited(&self) -> Vec<String> {
        let subs = self.subs.lock().await;
        let awaited = subs.values().filter(|s| s.awaited);
        awaited.map(|s| s.name.clone()).collect()
    }

    async fn forget_who_is_not_back(subs: Arc<Mutex<SubscriberMap>>) {
        tokio::time::sleep(RETURN_LIMIT).await;
        subs.lock().await.retain(|_, sub| {
            if sub.awaited {
                warn!(name = %sub.name, messages = sub.ring.len(), "bus client did not come back");
            }
            !sub.awaited
        });
    }

    /// The names of the connected clients that have subscribed.
    pub async fn clients(&self) -> Vec<String> {
        let subs = self.subs.lock().await;
        subs.values()
            .filter(|s| s.has_subscribed && !s.closed && !s.awaited)
            .map(|s| s.name.clone())
            .collect()
    }

    /// Publish a message from in-process (no Unix socket round-trip).
    pub async fn publish_local(&self, msg_type: &str, src: &str, raw_bytes: Vec<u8>) {
        let header = crate::message::MsgHeader {
            msg_type: Some(msg_type.to_string()),
            src: Some(src.to_string()),
            dst: None, // None = "all"
        };
        Self::fanout(
            &self.subs,
            &self.notify_per_sub,
            &self.boot_buffer,
            &format!("kernel:internal:{src}"),
            header,
            raw_bytes,
        )
        .await;
    }

    // ── Internal task loops ─────────────────────────────────────────────

    async fn next_anon_name(counter: &Arc<Mutex<u64>>) -> String {
        let mut c = counter.lock().await;
        *c += 1;
        format!("anon-{}", *c)
    }

    async fn run_accept_loop(
        listener: UnixListener,
        authkey: Arc<Vec<u8>>,
        subs: Arc<Mutex<SubscriberMap>>,
        notify_per_sub: Arc<Mutex<HashMap<String, Arc<Notify>>>>,
        intake: Intake,
        anon_counter: Arc<Mutex<u64>>,
        shutdown: Arc<Notify>,
    ) {
        loop {
            tokio::select! {
                accept = listener.accept() => {
                    match accept {
                        Ok((stream, _)) => {
                            let authkey = authkey.clone();
                            let subs = subs.clone();
                            let notify_per_sub = notify_per_sub.clone();
                            let intake = intake.clone();
                            let name = Self::next_anon_name(&anon_counter).await;
                            tokio::spawn(async move {
                                if let Err(e) = Self::handle_connection(
                                    stream, name.clone(), authkey, subs, notify_per_sub, intake,
                                ).await {
                                    debug!(name = %name, err = ?e, "connection ended");
                                }
                            });
                        }
                        Err(e) => {
                            error!(err = ?e, "accept failed");
                            return;
                        }
                    }
                }
                _ = intake.draining.cancelled() => {
                    debug!("accept loop: handing over");
                    return;
                }
                _ = shutdown.notified() => {
                    debug!("accept loop: shutdown received");
                    return;
                }
            }
        }
    }

    async fn handle_connection(
        mut stream: tokio::net::UnixStream,
        sub_name: String,
        authkey: Arc<Vec<u8>>,
        subs: Arc<Mutex<SubscriberMap>>,
        notify_per_sub: Arc<Mutex<HashMap<String, Arc<Notify>>>>,
        intake: Intake,
    ) -> Result<(), BrokerError> {
        // 1. Handshake — capture peer credentials BEFORE handshake for diagnostics
        // so we can identify the failing client process when HMAC mismatch occurs.
        let peer_pid: i64 = stream
            .peer_cred()
            .ok()
            .and_then(|c| c.pid())
            .map(|p| p as i64)
            .unwrap_or(-1);
        let shaken = tokio::select! {
            r = perform_handshake(&mut stream, &authkey) => r,
            _ = intake.draining.cancelled() => return Ok(()), // it connects again, to the next broker
        };
        if let Err(e) = shaken {
            warn!(name = %sub_name, peer_pid = peer_pid, err = ?e, "handshake failed; closing");
            return Err(BrokerError::Io(std::io::Error::other(format!("{e:?}"))));
        }

        let (notify, recv_close_rx, send_close_rx) = {
            let mut subs_guard = subs.lock().await;
            let sub = BrokerSubscriber::new(&sub_name);
            let notify = sub.notify.clone();
            let recv_close_rx = sub.subscribe_close();
            let send_close_rx = sub.subscribe_close();
            subs_guard.insert(sub_name.clone(), sub);
            notify_per_sub
                .lock()
                .await
                .insert(sub_name.clone(), notify.clone());
            (notify, recv_close_rx, send_close_rx)
        };

        // 3. Split stream + spawn recv + send tasks concurrently
        let socket = stream.as_fd().try_clone_to_owned()?;
        let (read_half, write_half) = stream.into_split();
        let sub_arc = {
            SubByName::new(subs.clone(), sub_name.clone())
        };

        let recv_loop = run_recv_loop(
            read_half,
            sub_name.clone(),
            intake.tx.clone(),
            // Authoritative close-state receiver (
            // invariant 2). recv_loop does NOT listen to the data-wake
            // notify — that distinction is the fix.
            recv_close_rx,
        );
        let draining = intake.draining.clone();
        let recv_task = tokio::spawn(async move {
            recv_loop.await;
            drop(intake);
        });
        let send_task = tokio::spawn(run_send_loop_via_map(
            write_half,
            sub_arc.subs,
            sub_arc.name,
            notify,
            // Same close-state subscription so send_loop wakes promptly
            // on close even if it's mid `notify.notified().await` and
            // no further data wakes are coming.
            send_close_rx,
        ));

        let ended = async { tokio::join!(recv_task, send_task) };
        tokio::pin!(ended);
        tokio::select! {
            _ = &mut ended => {}
            _ = draining.cancelled() => {
                // What the client has written is still read to its end; it can write no more.
                let _ = socket2::SockRef::from(&socket).shutdown(Shutdown::Read);
                let _ = ended.await;
            }
        }

        // 4. Connection over: purge subscriber + notify
        let mut subs_guard = subs.lock().await;
        subs_guard.remove(&sub_name);
        notify_per_sub.lock().await.remove(&sub_name);
        Ok(())
    }

    async fn run_inbound_dispatcher(
        mut inbound_rx: mpsc::UnboundedReceiver<(String, InboundEvent)>,
        subs: Arc<Mutex<SubscriberMap>>,
        notify_per_sub: Arc<Mutex<HashMap<String, Arc<Notify>>>>,
        boot_buffer: Arc<Mutex<BootBuffer>>,
    ) {
        while let Some((sub_name, event)) = inbound_rx.recv().await {
            match event {
                InboundEvent::Subscribe {
                    name,
                    topics,
                    reply_only,
                } => {
                    let mut drain_names: Vec<String> = Vec::new();
                    {
                        let mut subs_guard = subs.lock().await;
                        let key = subs_guard
                            .iter()
                            .find(|(_, s)| s.awaited && s.name == name)
                            .map(|(key, _)| key.clone());
                        let awaited = key.and_then(|key| subs_guard.remove(&key));
                        if let Some(sub) = subs_guard.get_mut(&sub_name) {
                            if !name.is_empty() {
                                let already_primary = sub.name == name;
                                if sub.name.starts_with("anon-") || already_primary {
                                    sub.name = name.clone();
                                } else {
                                    sub.aliases.insert(name.clone());
                                }
                                // Drain buffer for the registered identity.
                                // Re-sends of the same name are idempotent
                                // for the buffer too (drain of empty queue).
                                drain_names.push(name.clone());
                            }
                            sub.subscribed_topics.extend(topics);
                            sub.reply_only = reply_only;
                            sub.has_subscribed = true;
                            if let Some(awaited) = awaited {
                                sub.is_back_as(awaited);
                            }
                        }
                    }
                    // boot-buffer drain — outside subs lock.
                    // For each newly-registered name (primary or alias),
                    // deliver any buffered frames in arrival order.
                    if !drain_names.is_empty() {
                        let now = Instant::now();
                        for dst_name in &drain_names {
                            let drained = {
                                let mut bb = boot_buffer.lock().await;
                                bb.drain(dst_name, now)
                            };
                            if drained.is_empty() {
                                continue;
                            }
                            info!(
                                dst = %dst_name,
                                count = drained.len(),
                                "[boot_buffer] drained {} frames to subscriber {}",
                                drained.len(),
                                dst_name
                            );
                            for frame in drained {
                                // Synthesize a minimal MsgHeader from the
                                // buffered msg_type + targeted dst. The
                                // original raw_bytes are passed through.
                                let header = MsgHeader {
                                    msg_type: Some(frame.msg_type.clone()),
                                    src: None,
                                    dst: Some(dst_name.clone()),
                                };
                                Self::fanout(
                                    &subs,
                                    &notify_per_sub,
                                    &boot_buffer,
                                    "boot_buffer", // virtual src (no echo loop possible)
                                    header,
                                    frame.raw_bytes,
                                )
                                .await;
                            }
                        }
                    }
                }
                InboundEvent::Unsubscribe { topics } => {
                    let mut subs_guard = subs.lock().await;
                    if let Some(sub) = subs_guard.get_mut(&sub_name) {
                        for t in topics {
                            sub.subscribed_topics.remove(&t);
                        }
                    }
                }
                InboundEvent::Pong => {
                    let mut subs_guard = subs.lock().await;
                    if let Some(sub) = subs_guard.get_mut(&sub_name) {
                        sub.note_pong();
                    }
                }
                InboundEvent::Publish { header, raw_bytes } => {
                    Self::fanout(
                        &subs,
                        &notify_per_sub,
                        &boot_buffer,
                        &sub_name,
                        header,
                        raw_bytes,
                    )
                    .await;
                }
            }
        }
        debug!("inbound dispatcher: channel closed");
    }

    async fn fanout(
        subs: &Arc<Mutex<SubscriberMap>>,
        notify_per_sub: &Arc<Mutex<HashMap<String, Arc<Notify>>>>,
        boot_buffer: &Arc<Mutex<BootBuffer>>,
        from_name: &str,
        header: MsgHeader,
        raw_bytes: Vec<u8>,
    ) {
        let dst = header.dst.as_deref().unwrap_or("all");
        let msg_type = header.msg_type.clone().unwrap_or_default();
        let src = header.src.clone().unwrap_or_default();

        if dst != "all" {
            let now = Instant::now();
            let has_subscriber = {
                let subs_guard = subs.lock().await;
                subs_guard
                    .values()
                    .any(|sub| !sub.closed && (sub.name == dst || sub.aliases.contains(dst)))
            };
            if !has_subscriber {
                let outcome = {
                    let mut bb = boot_buffer.lock().await;
                    bb.gc(now); // lazy GC every fanout call
                    bb.push(dst, msg_type.clone(), raw_bytes.clone(), now)
                };
                match outcome {
                    BootBufferPushOutcome::Buffered => {
                        debug!(
                            dst = %dst,
                            msg_type = %msg_type,
                            "[boot_buffer] buffered targeted P0 frame for late-attach"
                        );
                        return;
                    }
                    BootBufferPushOutcome::BufferedOverflowLogged => {
                        warn!(
                            dst = %dst,
                            msg_type = %msg_type,
                            src = %src,
                            from_name = %from_name,
                            "[boot_buffer] overflow on dst={} src={} from_name={} msg_type={} — oldest frame evicted (rate-limited 1/60s per dst). Subscriber attach delayed > expected boot window.",
                            dst, src, from_name, msg_type
                        );
                        return;
                    }
                    BootBufferPushOutcome::BufferedOverflowSilent => {
                        // Suppressed by rate-limiter — buffered, no log
                        return;
                    }
                    BootBufferPushOutcome::TypeNotBuffered => {
                        // Fall through to existing fanout behavior
                        // (will result in no delivery since target_keys
                        // is empty; existing logs / metrics unchanged).
                    }
                }
            }
        }

        // Drift bridge: emit under both names if applicable
        let names: Vec<String> = {
            let bridged = bridge_emit_names(&msg_type);
            if bridged.is_empty() {
                vec![msg_type.clone()]
            } else {
                bridged.into_iter().map(|s| s.to_string()).collect()
            }
        };

        let target_keys: Vec<String> = {
            let subs_guard = subs.lock().await;
            subs_guard
                .iter()
                .filter(|(map_key, _)| dst != "all" || map_key.as_str() != from_name)
                .filter(|(_, sub)| dst == "all" || sub.name == dst || sub.aliases.contains(dst))
                .map(|(map_key, _)| map_key.clone())
                .collect()
        };
        let target_names = target_keys; // alias for downstream loop body

        for target in target_names {
            let mut delivered_any = false;
            for emit_name in &names {
                let priority = get_spec(emit_name).priority;
                // For drift-bridge alias names, re-encode the bytes with the
                // bridged `type` field. For the canonical/original name we
                // re-use the publisher's bytes byte-identically (cheap path).
                let payload_bytes = if emit_name == &msg_type {
                    raw_bytes.clone()
                } else {
                    match rewrite_msg_type(&raw_bytes, emit_name) {
                        Ok(b) => b,
                        Err(e) => {
                            warn!(
                                err = ?e,
                                emit_name = %emit_name,
                                "drift-bridge rewrite failed; skipping bridged copy"
                            );
                            continue;
                        }
                    }
                };
                let envelope = Envelope {
                    msg_type: emit_name.clone(),
                    src: src.clone(),
                    priority,
                    payload: payload_bytes,
                };
                let mut subs_guard = subs.lock().await;
                if let Some(sub) = subs_guard.get_mut(&target) {
                    if sub.closed {
                        continue;
                    }
                    if dst == "all" {
                        if sub.reply_only {
                            continue;
                        }
                        if !sub.has_subscribed {
                            continue;
                        }
                        if sub.subscribed_topics.is_empty() {
                            warn!(
                                subscriber = %sub.name,
                                msg_type = %emit_name,
                                "[divine_bus] subscriber has empty broadcast_topics AND reply_only=false — broadcast dropped. Declare ModuleSpec.broadcast_topics OR set reply_only=true.."
                            );
                            continue;
                        }
                        if !sub.subscribed_topics.contains(emit_name) {
                            continue;
                        }
                    }
                    let _ = sub.publish(envelope);
                    delivered_any = true;
                }
            }
            if delivered_any {
                if let Some(notify) = notify_per_sub.lock().await.get(&target) {
                    notify.notify_one();
                }
            }
        }
    }
}

// ── Send loop helper that reads via the shared subs map ────────────────────

struct SubByName {
    subs: Arc<Mutex<SubscriberMap>>,
    name: String,
}

impl SubByName {
    fn new(subs: Arc<Mutex<SubscriberMap>>, name: String) -> Self {
        Self { subs, name }
    }
}

async fn run_send_loop_via_map(
    mut write_half: tokio::net::unix::OwnedWriteHalf,
    subs: Arc<Mutex<SubscriberMap>>,
    sub_name: String,
    notify: Arc<Notify>,
    mut close_rx: watch::Receiver<bool>,
) {
    /// Mirrors Python `SEND_BATCH_THRESHOLD=5` from bus_socket.py:171.
    const SEND_BATCH_THRESHOLD: usize = 5;
    loop {
        tokio::select! {
            _ = notify.notified() => {}
            _ = async { let _ = close_rx.wait_for(|v| *v).await; } => {
                let sub_logical_name = {
                    let subs_guard = subs.lock().await;
                    subs_guard
                        .get(&sub_name)
                        .map(|s| s.name.clone())
                        .unwrap_or_default()
                };
                tracing::info!(
                    name = %sub_name,
                    sub_name = %sub_logical_name,
                    reason = "broker_close_signal",
                    "send loop: exiting on close-state signal from broker"
                );
                return;
            }
        }
        loop {
            let (popped, written) = {
                let mut subs_guard = subs.lock().await;
                let sub = match subs_guard.get_mut(&sub_name) {
                    Some(s) => s,
                    None => return,
                };
                if sub.closed {
                    return;
                }
                sub.pop_for_send(SEND_BATCH_THRESHOLD)
            };
            if popped.is_empty() {
                break;
            }
            for env in popped.iter() {
                let result = tokio::select! {
                    biased; // what can be written at once is written, also while closing
                    result = write_frame_to_half(&mut write_half, &env.payload) => result,
                    // A closed connection does not wait for its client to read.
                    _ = async { let _ = close_rx.wait_for(|v| *v).await; } => return,
                };
                if let Err(e) = result {
                    let sub_logical_name = {
                        let subs_guard = subs.lock().await;
                        subs_guard
                            .get(&sub_name)
                            .map(|s| s.name.clone())
                            .unwrap_or_default()
                    };
                    warn!(
                        name = %sub_name,
                        sub_name = %sub_logical_name,
                        err = ?e,
                        reason = "send_write_failed",
                        "send loop: write to peer failed; signaling close"
                    );
                    let mut subs_guard = subs.lock().await;
                    if let Some(sub) = subs_guard.get_mut(&sub_name) {
                        sub.signal_close();
                    }
                    return;
                }
                written.fetch_add(1, Ordering::Release);
            }
        }
    }
}

/// Write a length-prefixed frame to `OwnedWriteHalf`.
async fn write_frame_to_half(
    write_half: &mut tokio::net::unix::OwnedWriteHalf,
    payload: &[u8],
) -> std::io::Result<()> {
    use titan_core::frame::encode_frame;
    use tokio::io::AsyncWriteExt;
    let bytes = encode_frame(payload).map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    write_half.write_all(&bytes).await?;
    Ok(())
}

// Reserve types/functions that are only used by tests/integration but kept
// in the public API for downstream crates.
#[allow(dead_code)]
const _UNUSED_PRIORITY: Option<Priority> = None;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn broker_constructible() {
        let _broker = BusBroker::new("T1", b"authkey".to_vec());
    }

    #[tokio::test]
    async fn broker_start_stop_clean() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("titan_bus_T1.sock");
        let mut broker = BusBroker::new("T1", b"authkey-32-bytes-shared-XXXXX!!".to_vec());
        broker.start(&sock_path).await.unwrap();
        assert_eq!(broker.subscriber_count().await, 0);
        broker.stop().await;
        // Socket file should be unlinked
        assert!(!sock_path.exists());
    }

    #[tokio::test]
    async fn broker_start_unlinks_stale_socket() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("titan_bus_T1.sock");
        // Pre-create a stale socket file
        std::fs::File::create(&sock_path).unwrap();
        assert!(sock_path.exists());

        let mut broker = BusBroker::new("T1", b"authkey-32-bytes-shared-XXXXX!!".to_vec());
        broker.start(&sock_path).await.unwrap();
        broker.stop().await;
    }
}
