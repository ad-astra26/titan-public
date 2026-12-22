//! A broker hands its listening socket to the next one (the kernel renews itself in place): nothing a client has
//! sent is lost, and nobody who connects in between is refused.

use std::os::unix::net::UnixListener;
use std::path::Path;
use std::time::Duration;

use titan_bus::{BusBroker, BusClient, InboundEvent};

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

/// The numbers a client received before its connection ended.
async fn received(c: &BusClient) -> Vec<u64> {
    let mut got = Vec::new();
    while let Ok(Some(event)) = tokio::time::timeout(LIMIT, c.recv()).await {
        match event {
            InboundEvent::Message { raw_bytes, .. } => {
                let payload = titan_bus::client::extract_payload(&raw_bytes).unwrap();
                got.push(payload.as_u64().unwrap());
            }
            InboundEvent::Disconnected { .. } => break,
        }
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
    assert_eq!(handed.undelivered, 0);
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
    let _gone = client(&sock, "gone", &["NUMBER"]).await;
    until_connected(&first, 2).await;
    let handed = first.hand_over(LIMIT).await.unwrap();
    late.shutdown().await;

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
