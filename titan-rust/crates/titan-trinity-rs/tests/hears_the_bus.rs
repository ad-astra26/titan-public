//! The substrate's real program on a real bus: what it subscribes to, it also reads.

use std::fs;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use titan_bus::client::BusClient;
use titan_bus::BusBroker;

const AUTHKEY: &[u8] = b"test-substrate-authkey-32-bytes!";
const ID: &str = "SUBTEST";

struct Substrate(Child);

impl Drop for Substrate {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Substrate {
    fn own_memory_kb(&self) -> u64 {
        let status = fs::read_to_string(format!("/proc/{}/status", self.0.id())).unwrap();
        let line = status.lines().find(|l| l.starts_with("RssAnon:")).unwrap();
        line.split_whitespace().nth(1).unwrap().parse().unwrap()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn what_the_substrate_hears_does_not_pile_up_and_it_stops_when_told() {
    let dir = tempfile::tempdir().unwrap();
    let (socket, fastbus) = (dir.path().join("bus.sock"), dir.path().join("fastbus.bin"));
    let _memory =
        titan_state::SlotRegistry::start(dir.path(), titan_state::ShmStart::Fresh).unwrap();
    if !fastbus.exists() {
        fs::write(&fastbus, vec![0; titan_fastbus::FASTBUS_FILE_TOTAL_BYTES]).unwrap();
    }
    let mut broker = BusBroker::new(ID, AUTHKEY.to_vec());
    broker.start(&socket).await.unwrap();
    let sender = BusClient::connect(&socket, AUTHKEY, "kernel-stand-in")
        .await
        .unwrap();

    let log = dir.path().join("log");
    let mut substrate = Substrate(
        Command::new(env!("CARGO_BIN_EXE_titan-trinity-rs"))
            .args(["--titan-id", ID, "--skip-unified-spirit-spawn"])
            .arg("--bus-socket")
            .arg(&socket)
            .arg("--fastbus-path")
            .arg(&fastbus)
            .arg("--shm-dir")
            .arg(dir.path())
            .arg("--data-dir")
            .arg(dir.path())
            .env("TITAN_AUTHKEY_HEX", hex::encode(AUTHKEY))
            .stdout(fs::File::create(&log).unwrap())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap(),
    );
    let end = Instant::now() + Duration::from_secs(20);
    while !fs::read_to_string(&log)
        .unwrap()
        .contains("BODY_CYCLE_SPAWNED")
    {
        assert!(
            Instant::now() < end,
            "{}",
            fs::read_to_string(&log).unwrap()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;

    // 32 MB in 500 messages, slowly enough for the bus to drop none.
    let before = substrate.own_memory_kb();
    let filler = || rmpv::Value::Binary(vec![7; 64 * 1024]);
    for _ in 0..500 {
        sender
            .publish("KERNEL_EPOCH_TICK", Some("all"), Some(filler()))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(3)).await;
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    let grown = substrate.own_memory_kb().saturating_sub(before);
    println!("own memory grew by {grown} kB");
    assert!(grown < 8 * 1024, "what it hears piles up: {grown} kB");

    sender
        .publish("KERNEL_SHUTDOWN_ANNOUNCE", Some("all"), None)
        .await
        .unwrap();
    let end = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(status) = substrate.0.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < end, "told to stop, it goes on");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(status.code(), Some(0), "a clean stop");
}
