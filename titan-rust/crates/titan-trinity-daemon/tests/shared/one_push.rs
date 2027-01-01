// Shared by the tests of the four programs of body and mind: the part's real program on a real bus.

use std::process::{Child, Command};
use std::time::{Duration, Instant};

use rmpv::Value;
use titan_bus::{client::BusClient, BusBroker};
use titan_state::Slot;
use titan_trinity_daemon::slot_io;

const AUTHKEY: &[u8] = b"test-pushes-authkey-of-32-bytes!";

struct Part(Child);

impl Drop for Part {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A push moves what the part feels, goes on moving it, and half of it is gone after its time. One for another
/// part, or a broken one, does nothing.
pub async fn is_held_and_fades<const N: usize>(program: &str, part: &str) {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("bus.sock");
    let _memory =
        titan_state::SlotRegistry::start(dir.path(), titan_state::ShmStart::Fresh).unwrap();
    let id = format!("PUSHTEST_{part}");
    let mut broker = BusBroker::new(&id, AUTHKEY.to_vec());
    broker.start(&socket).await.unwrap();
    let sender = BusClient::connect(&socket, AUTHKEY, "outer-interface-stand-in")
        .await
        .unwrap();
    let _part = Part(
        Command::new(program)
            .args(["--titan-id", &id, "--log-level", "error"])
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
    let push = |to: &str, by: f64, values: usize| {
        let payload = Value::Map(vec![
            ("part".into(), to.into()),
            ("values".into(), Value::Array(vec![by.into(); values])),
            ("half_s".into(), 2.0.into()),
        ]);
        sender.publish("FELT_PUSH", Some("all"), Some(payload))
    };

    let slot = Slot::open(dir.path().join(format!("{part}_{N}d.bin"))).unwrap();
    let feels = || slot_io::read_dim_slice::<N>(&slot).unwrap()[N - 1];
    let end = Instant::now() + Duration::from_secs(20);
    while feels() == 0.0 {
        assert!(Instant::now() < end, "{part} never began");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tokio::time::sleep(Duration::from_secs(3)).await;
    let rests = feels();

    push("somebody_else", 0.3, N).await.unwrap();
    push(part, 0.3, N + 1).await.unwrap();
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert!(
        (feels() - rests).abs() < 0.01,
        "{part} was moved by what was not for it, or broken: {rests} -> {}",
        feels()
    );

    push(part, 0.15, N).await.unwrap();
    push(part, 0.15, N).await.unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;
    let moved = feels() - rests;
    tokio::time::sleep(Duration::from_secs(2)).await;
    let later = feels() - rests;
    println!("{part}: rests at {rests:.3}, moved by {moved:.3}, two seconds later {later:.3}");
    // How far it moves him depends on his springs; here they stand at their own values, not at his settings.
    assert!(moved > 0.05, "{part} does not hold the push: {moved}");
    assert!(
        (0.35..0.65).contains(&(later / moved)),
        "{part}: half of it should be gone: {moved} -> {later}"
    );
    tokio::time::sleep(Duration::from_secs(8)).await;
    assert!(
        (feels() - rests).abs() < 0.02,
        "{part} does not come back: {rests} -> {}",
        feels()
    );
}
