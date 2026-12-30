// Shared by the tests of both spirit layers: the layer's real program on a real bus.

use std::process::{Child, Command};
use std::time::{Duration, Instant};

use titan_bus::{client::BusClient, BusBroker};
use titan_state::Slot;
use titan_trinity_daemon::{encode_filter_down_payload, slot_io};

const AUTHKEY: &[u8] = b"test-spirits-authkey-of-32-bytes";
const ID: &str = "PULSETEST";

struct Layer(Child);

impl Drop for Layer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// One great pulse with the factor 0.3: what the layer feels falls, and then it is over.
pub async fn acts_once(program: &str, side: &str) {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("bus.sock");
    let _memory =
        titan_state::SlotRegistry::start(dir.path(), titan_state::ShmStart::Fresh).unwrap();
    let slot = |part: &str| Slot::open(dir.path().join(format!("{side}_{part}.bin"))).unwrap();
    slot_io::write_dim_slice(&mut slot("body_5d"), &[0.5; 5]).unwrap();
    slot_io::write_dim_slice(&mut slot("mind_15d"), &[0.5; 15]).unwrap();
    let mut broker = BusBroker::new(ID, AUTHKEY.to_vec());
    broker.start(&socket).await.unwrap();
    let sender = BusClient::connect(&socket, AUTHKEY, "unified-spirit-stand-in")
        .await
        .unwrap();
    let _layer = Layer(
        Command::new(program)
            .args(["--titan-id", ID, "--log-level", "error"])
            .arg("--bus-socket")
            .arg(&socket)
            .arg("--shm-dir")
            .arg(dir.path())
            .arg("--data-dir")
            .arg(dir.path())
            .env("TITAN_AUTHKEY_HEX", hex::encode(AUTHKEY))
            .spawn()
            .unwrap(),
    );

    let spirit = slot("spirit_45d");
    let feels = || slot_io::read_dim_slice::<45>(&spirit).unwrap()[30];
    let end = Instant::now() + Duration::from_secs(20);
    while (feels() - 0.5).abs() > 0.01 {
        assert!(Instant::now() < end, "the layer never began");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tokio::time::sleep(Duration::from_millis(500)).await;

    let pulse = encode_filter_down_payload(
        &[0.3; 5], &[0.3; 15], &[0.3; 40], &[0.3; 5], &[0.3; 15], &[0.3; 40], 1, 1.0,
    );
    sender
        .publish("UNIFIED_SPIRIT_FILTER_DOWN", Some("all"), Some(pulse))
        .await
        .unwrap();
    let (sent, mut lowest) = (Instant::now(), 1.0_f32);
    while sent.elapsed() < Duration::from_secs(2) {
        lowest = lowest.min(feels());
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    println!("lowest {lowest:.3}, two seconds later {:.3}", feels());
    assert!(lowest < 0.35, "the pulse was not felt: {lowest}");
    assert!(
        (feels() - 0.5).abs() < 0.02,
        "one pulse still holds it down after 140 ticks: {}",
        feels()
    );
}
