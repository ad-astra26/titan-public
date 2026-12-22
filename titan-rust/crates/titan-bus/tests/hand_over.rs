//! A broker hands its listening socket to the next one (the kernel renews itself in place): nothing a client has
//! sent is lost, and nobody who connects in between is refused.

use std::os::unix::net::UnixListener;
use std::path::Path;
use std::time::Duration;

use titan_bus::{BusBroker, BusClient, InboundEvent};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const AUTHKEY: &[u8] = b"shared-secret-32-bytes-exactly!!";
const LIMIT: Duration = Duration::from_secs(5);
const MESSAGES: u64 = 300;

async fn client(sock: &Path, name: &str, topics: &[&str]) -> BusClient {
    let c = BusClient::connect(sock, AUTHKEY, name).await.unwrap();
    c.subscribe(topics).await.unwrap();
    c
}

async fn until_connected(broker: &BusBroker, n: usize) {
    while broker.subscriber_count().await < n {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(100)).await; // their BUS_SUBSCRIBE
}

/// The numbers a client receives until it is silent.
async fn received(c: &BusClient) -> Vec<u64> {
    let mut got = Vec::new();
    while let Ok(Some(InboundEvent::Message { raw_bytes, .. })) =
        tokio::time::timeout(Duration::from_millis(150), c.recv()).await
    {
        let payload = titan_bus::client::extract_payload(&raw_bytes).unwrap();
        got.push(payload.as_u64().unwrap());
    }
    got
}

#[tokio::test(flavor = "multi_thread")]
async fn everything_sent_before_the_hand_over_arrives_and_the_next_broker_takes_the_same_socket() {
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("bus.sock");
    let mut first = BusBroker::new("TEST", AUTHKEY.to_vec());
    first.start(&sock).await.unwrap();
    let receiver = client(&sock, "receiver", &["NUMBER"]).await;
    let sender = client(&sock, "sender", &[]).await;
    until_connected(&first, 2).await;

    for n in 0..MESSAGES {
        sender
            .publish("NUMBER", Some("all"), Some(n.into()))
            .await
            .unwrap();
    }
    // At this moment most of them are still in the sockets and queues.
    let handed = first.hand_over(LIMIT).await.unwrap();
    assert!(handed.clients.iter().all(|c| c.messages.is_empty()));
    assert_eq!(
        received(&receiver).await,
        (0..MESSAGES).collect::<Vec<u64>>()
    );

    // Nobody listens right now, and still nobody is refused and no message is dropped: a client
    // that connects waits, and so does one whose write failed, with its message.
    let waiting = {
        let sock = sock.clone();
        tokio::spawn(async move { client(&sock, "receiver", &["NUMBER"]).await })
    };
    let sending = tokio::spawn(async move {
        let sent = sender.publish("NUMBER", Some("all"), Some(1.into())).await;
        (sender, sent)
    });
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mut second = BusBroker::new("TEST", AUTHKEY.to_vec());
    second
        .start_on(UnixListener::from(handed.listener), &sock, handed.clients)
        .unwrap();
    let back = tokio::time::timeout(LIMIT, waiting).await.unwrap().unwrap();
    let (sender, sent) = tokio::time::timeout(LIMIT, sending).await.unwrap().unwrap();
    sent.unwrap();
    until_connected(&second, 2).await;
    until_connected(&second, 1).await;
    sender
        .publish("NUMBER", Some("all"), Some(7.into()))
        .await
        .unwrap();
    let event = tokio::time::timeout(LIMIT, back.recv()).await.unwrap();
    assert!(matches!(event, Some(InboundEvent::Message { .. })));
    second.stop().await;
    assert!(!sock.exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_does_not_read_cannot_hold_the_hand_over_up() {
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("bus.sock");
    let mut broker = BusBroker::new("TEST", AUTHKEY.to_vec());
    broker.start(&sock).await.unwrap();
    // Half a handshake: connected, and then silence.
    let _silent = tokio::net::UnixStream::connect(&sock).await.unwrap();
    let _idle = client(&sock, "idle", &["NUMBER"]).await;
    until_connected(&broker, 1).await;

    let start = std::time::Instant::now();
    broker.hand_over(LIMIT).await.unwrap();
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "{:?}",
        start.elapsed()
    );
}

/// A client that is back later than the others gets what they have sent meanwhile, in order: to everybody, to it
/// by name, and to its other name.
#[tokio::test(flavor = "multi_thread")]
async fn messages_wait_for_a_client_that_is_not_back_yet() {
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("bus.sock");
    let mut first = BusBroker::new("TEST", AUTHKEY.to_vec());
    first.start(&sock).await.unwrap();
    let late = client(&sock, "late", &["NUMBER"]).await;
    let also = rmpv::Value::Map(vec![
        ("name".into(), "late_too".into()),
        ("topics".into(), rmpv::Value::Array(vec!["NUMBER".into()])),
        ("reply_only".into(), false.into()),
    ]);
    late.publish("BUS_SUBSCRIBE", Some("broker"), Some(also))
        .await
        .unwrap();
    let gone = client(&sock, "gone", &["NUMBER"]).await;
    until_connected(&first, 2).await;
    let handed = first.hand_over(LIMIT).await.unwrap();
    late.shutdown().await;
    gone.shutdown().await;

    let mut second = BusBroker::new("TEST", AUTHKEY.to_vec());
    second
        .start_on(UnixListener::from(handed.listener), &sock, handed.clients)
        .unwrap();
    assert_eq!(second.subscriber_count().await, 0, "nobody is back yet");
    let sender = client(&sock, "sender", &[]).await;
    for n in 0..MESSAGES {
        let to = ["all", "late", "late_too", "nobody"][n as usize % 4];
        sender
            .publish("NUMBER", Some(to), Some(n.into()))
            .await
            .unwrap();
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(second.clients().await, ["sender"]);

    let late = client(&sock, "late", &["NUMBER"]).await;
    let mut got = Vec::new();
    while let Ok(Some(InboundEvent::Message { raw_bytes, .. })) =
        tokio::time::timeout(Duration::from_millis(500), late.recv()).await
    {
        let payload = titan_bus::client::extract_payload(&raw_bytes).unwrap();
        got.push(payload.as_u64().unwrap());
    }
    let wanted: Vec<u64> = (0..MESSAGES).filter(|n| n % 4 != 3).collect();
    assert_eq!(got, wanted);

    // One that does not come back is forgotten, with its messages.
    assert_eq!(second.awaited().await, ["gone"]);
    tokio::time::sleep(titan_bus::broker::RETURN_LIMIT).await;
    assert!(second.awaited().await.is_empty());
}

/// A client too busy to read does not hold the hand-over up, and gets the rest from the next broker: every
/// message once and in order, also the one of which only a part was written.
#[tokio::test(flavor = "multi_thread")]
async fn a_busy_client_gets_the_rest_from_the_next_broker() {
    // Other sizes stop the writing at other places in a batch of five.
    for size in [3_000, 4_000, 5_000, 6_000] {
        the_rest_comes_from_the_next_broker(size).await;
    }
}

async fn the_rest_comes_from_the_next_broker(size: usize) {
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("bus.sock");
    let mut first = BusBroker::new("TEST", AUTHKEY.to_vec());
    first.start(&sock).await.unwrap();
    let mut busy = raw_client(&sock, "busy").await;
    let sender = client(&sock, "sender", &[]).await;
    until_connected(&first, 2).await;
    for n in 0..MESSAGES {
        let payload = rmpv::Value::Array(vec![n.into(), "x".repeat(size).into()]);
        sender
            .publish("NUMBER", Some("all"), Some(payload))
            .await
            .unwrap();
    }
    let start = std::time::Instant::now();
    let handed = first.hand_over(LIMIT).await.unwrap();
    assert!(start.elapsed() < Duration::from_millis(500));
    let waiting = handed.clients.iter().find(|c| c.name == "busy").unwrap();
    assert!(waiting.messages.len() > 50, "{}", waiting.messages.len());
    drop(first);
    // As the letter does it.
    let clients = serde_json::from_str(&serde_json::to_string(&handed.clients).unwrap()).unwrap();
    let mut second = BusBroker::new("TEST", AUTHKEY.to_vec());
    second
        .start_on(UnixListener::from(handed.listener), &sock, clients)
        .unwrap();

    let mut got = numbers(&mut busy).await;
    assert!(got.len() > 5 && got.len() < MESSAGES as usize);
    let mut busy = raw_client(&sock, "busy").await;
    got.extend(numbers(&mut busy).await);
    assert_eq!(got, (0..MESSAGES).collect::<Vec<_>>(), "{size}");
}

/// A client that reads only when it is told to.
async fn raw_client(sock: &Path, name: &str) -> tokio::net::UnixStream {
    let mut stream = tokio::net::UnixStream::connect(sock).await.unwrap();
    let mut challenge = [0u8; 32];
    stream.read_exact(&mut challenge).await.unwrap();
    let answer = titan_core::frame::compute_hmac(AUTHKEY, &challenge);
    stream.write_all(&answer).await.unwrap();
    let topics = rmpv::Value::Map(vec![
        ("name".into(), name.into()),
        ("topics".into(), rmpv::Value::Array(vec!["NUMBER".into()])),
    ]);
    let subscribe = titan_bus::message::encode_simple(
        "BUS_SUBSCRIBE",
        Some(name),
        Some("broker"),
        Some(topics),
    );
    let frame = titan_core::frame::encode_frame(&subscribe.unwrap()).unwrap();
    stream.write_all(&frame).await.unwrap();
    stream
}

/// The numbers in the whole messages that come until the connection ends or is silent.
async fn numbers(stream: &mut tokio::net::UnixStream) -> Vec<u64> {
    let mut bytes = Vec::new();
    let mut chunk = vec![0u8; 65_536];
    while let Ok(Ok(n @ 1..)) =
        tokio::time::timeout(Duration::from_millis(500), stream.read(&mut chunk)).await
    {
        bytes.extend_from_slice(&chunk[..n]);
    }
    let mut got = Vec::new();
    let mut rest = &bytes[..];
    while rest.len() > 4 {
        let size = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        let Some(message) = rest.get(4..4 + size) else {
            break; // a part of a message
        };
        if let Some(rmpv::Value::Array(p)) = titan_bus::client::extract_payload(message) {
            got.push(p[0].as_u64().unwrap());
        }
        rest = &rest[4 + size..];
    }
    got
}

/// A client that only listens notices by itself that its connection has ended, comes back, and goes on hearing:
/// its caller sees nothing but messages.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_only_listens_is_back_by_itself() {
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("bus.sock");
    let mut broker = BusBroker::new("TEST", AUTHKEY.to_vec());
    broker.start(&sock).await.unwrap();
    let listener = client(&sock, "listener", &["NUMBER"]).await;
    until_connected(&broker, 1).await;
    for n in 0..3u64 {
        tokio::time::sleep(Duration::from_secs(1)).await; // a connection that has worked
        let handed = broker.hand_over(LIMIT).await.unwrap();
        broker = BusBroker::new("TEST", AUTHKEY.to_vec());
        broker
            .start_on(UnixListener::from(handed.listener), &sock, Vec::new())
            .unwrap();
        tokio::time::timeout(Duration::from_millis(400), until_connected(&broker, 1))
            .await
            .expect("it is not back");
        let sender = client(&sock, "sender", &[]).await;
        sender
            .publish("NUMBER", Some("all"), Some(n.into()))
            .await
            .unwrap();
        let heard = tokio::time::timeout(Duration::from_secs(1), listener.recv()).await;
        assert!(
            matches!(&heard, Ok(Some(InboundEvent::Message { msg_type, .. })) if msg_type == "NUMBER"),
            "{n}: {heard:?}"
        );
    }
}
