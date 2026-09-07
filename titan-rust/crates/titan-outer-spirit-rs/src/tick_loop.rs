//! tick_loop — outer-spirit Schumann-locked tick (70.47 Hz) + Observer Principle.

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context, Result};
use tokio::sync::Notify;
use tracing::{debug, info, warn};

// std::sync::atomic removed with the KERNEL_EPOCH_TICK arm path (P0-0a
// no shim; spirit pulse rising-edge gates the small filter_down DOWN-leg now,
// detected SHM-direct from sphere_clocks.bin).
use titan_bus::{BusClient, InboundEvent};
use titan_core::constants::{
    OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S, OUTER_SPIRIT_FIRING_MAX_BYTES,
    OUTER_SPIRIT_FIRING_SCHEMA_VERSION, OUTER_SPIRIT_TICK_BASE_S,
};

use titan_core::small_filter_down::{SmallFilterDownEngine, HALF_DIM};
use titan_schumann::{SchumannGenerator, SchumannRole};
use titan_state::Slot;
use titan_trinity_daemon::{
    apply_multipliers, compose_focus_into_enrichment, compute_nudge_amplitude,
    decode_extreme_imbalance, decode_gift_at_spirit, encode_corrective_nudge, encode_floats,
    load_checkpoint_for_part, load_restoring_cfg, observe, open_chi_slot_if_present,
    open_focus_input_if_present, open_neuromod_slot_if_present, read_chi_health, read_dim_slice,
    read_focus_nudge, read_neuromod_gain, read_sensor_cache, retry_open_chi_slot, stateful_update,
    write_checkpoint_for_part, CheckpointSnapshot, ContentGate, ExtremeImbalanceIn,
    FiringSlotWriter, FocusPart, Layer, PolarityHomeostatCfg, PublishThrottle, PulseClockRole,
    PulseWatcher, RestoringCfg, SensorCacheRead, TrinitySide, BODY_FLAG_OUTER, CONTENT_DIM_COUNT,
    CORRECTIVE_NUDGE_TOPIC, MIND_FLAG_OUTER, OUTER_SPIRIT_TOPICS,
};

/// UP-leg (PLAN): per-content-dim additive bonus added to spirit's enrichment_force when an outer-body / outer-
/// mind sphere-clock pulses. Conservative starting value (matches inner-spirit-rs). Tunable later.
const UP_LEG_BONUS_AMPLITUDE: f32 = 0.02;

/// item 4 checkpoint cadence (outer-spirit @ 70.47 Hz → ~10s).
const CHECKPOINT_WRITE_EVERY_N_TICKS: u64 = 720;
const CHECKPOINT_PART: &str = "outer_spirit";

pub async fn run(bus_socket: &Path, authkey: &[u8], shm_dir: &Path, data_dir: &Path) -> Result<()> {
    let client = BusClient::connect(bus_socket, authkey, "outer-spirit")
        .await
        .with_context(|| format!("bus connect to {}", bus_socket.display()))?;
    client
        .subscribe(OUTER_SPIRIT_TOPICS)
        .await
        .context("bus subscribe")?;
    info!(event = "BUS_SUBSCRIBED", topics = ?OUTER_SPIRIT_TOPICS);

    // Small filter_down learned engine — fired once
    // per KERNEL_EPOCH_TICK, NOT per Schumann tick. Loads its own per-half
    // trained brain (filter_down_local_outer_*.json) from data_dir.
    let engine = SmallFilterDownEngine::with_defaults(data_dir, "outer")
        .context("init outer small filter_down engine")?;
    // KERNEL_EPOCH_TICK arm path retired — small filter_down now PULSE-gated.

    let outer_spirit_slot = open_slot(shm_dir, "outer_spirit_45d.bin")?;
    let outer_body_slot = open_slot(shm_dir, "outer_body_5d.bin")?;
    let outer_mind_slot = open_slot(shm_dir, "outer_mind_15d.bin")?;
    let sensor_cache_path = shm_dir.join("sensor_cache_outer_spirit.bin");
    info!(event = "SHM_OPENED");

    // 130D dim-live tracker bridge.
    let firing_writer = FiringSlotWriter::new(
        "outer_spirit",
        shm_dir,
        OUTER_SPIRIT_FIRING_SCHEMA_VERSION as u32,
        OUTER_SPIRIT_FIRING_MAX_BYTES as u32,
    );

    client
        .publish("MODULE_READY", Some("guardian"), None)
        .await
        .context("publish MODULE_READY")?;
    info!(event = "MODULE_READY_SENT");

    let state = Arc::new(Mutex::new(DaemonState::default()));
    let shutdown = Arc::new(Notify::new());

    let dispatcher_state = state.clone();
    let dispatcher_shutdown = shutdown.clone();
    let bus = Arc::new(client);
    let bus_for_dispatcher = bus.clone();
    let dispatcher = tokio::spawn(async move {
        run_event_dispatcher(bus_for_dispatcher, dispatcher_state, dispatcher_shutdown).await;
    });

    let tick_result = run_tick_loop(
        bus.clone(),
        state.clone(),
        shutdown.clone(),
        outer_spirit_slot,
        outer_body_slot,
        outer_mind_slot,
        sensor_cache_path,
        firing_writer,
        engine,
        shm_dir.to_path_buf(),
        data_dir.to_path_buf(),
    )
    .await;

    shutdown.notify_waiters();
    let _ = dispatcher.await;
    bus.shutdown().await;

    tick_result
}

#[derive(Debug)]
struct DaemonState {
    /// Most recent UNIFIED_SPIRIT_FILTER_DOWN.outer_spirit_content[40] multipliers (observer dims already masked at
    /// publish side).
    unified: Option<[f32; CONTENT_DIM_COUNT]>,
    shutdown_requested: bool,
    /// Last successfully-computed 45D outer-spirit vector.
    last_spirit: [f32; 45],
    /// Used to retain prior real values when `read_dim_slice` fails (Uninitialized at boot / ReaderLapped / CRC retry
    /// exhaustion). Replaces the silent `unwrap_or([0.5; 5])` fallback that left CHIT[1,4,12] = combined_coh-
    /// dependent dims stuck at exactly 0.5000 invisibly. `None` until first success.
    last_body: Option<[f32; 5]>,
    /// Same pattern for `outer_mind_15d.bin`.
    last_mind: Option<[f32; 15]>,
    /// Throttle counter for SHM read failure WARNs (avoids log flood when a writer is genuinely down).
    body_read_fail_count: u64,
    mind_read_fail_count: u64,
    /// amplitude of a BODY_BALANCE_GIFT received from the outer-body daemon since the last spirit tick (one-shot
    /// consume per pattern).
    pending_body_gift_amplitude: Option<f32>,
    /// amplitude of a MIND_BALANCE_GIFT received from outer-mind.
    pending_mind_gift_amplitude: Option<f32>,
    /// C / most recent EXTREME_IMBALANCE_DETECTED awaiting CORRECTIVE_NUDGE composition on the next spirit tick.
    pending_extreme: Option<ExtremeImbalanceIn>,
}

impl Default for DaemonState {
    fn default() -> Self {
        Self {
            unified: None,
            shutdown_requested: false,
            last_spirit: [0.5; 45],
            last_body: None,
            last_mind: None,
            body_read_fail_count: 0,
            mind_read_fail_count: 0,
            pending_body_gift_amplitude: None,
            pending_mind_gift_amplitude: None,
            pending_extreme: None,
        }
    }
}

async fn run_event_dispatcher(
    bus: Arc<BusClient>,
    state: Arc<Mutex<DaemonState>>,
    shutdown: Arc<Notify>,
) {
    loop {
        tokio::select! {
            _ = shutdown.notified() => {
                debug!(event = "DISPATCHER_SHUTDOWN_NOTIFIED");
                break;
            }
            event = bus.recv() => match event {
                Some(InboundEvent::Message { msg_type, raw_bytes, .. }) => {
                    handle_bus_message(&msg_type, &raw_bytes, &state);
                    if msg_type == "KERNEL_SHUTDOWN_ANNOUNCE" {
                        if let Ok(mut s) = state.lock() {
                            s.shutdown_requested = true;
                        }
                        shutdown.notify_waiters();
                        break;
                    }
                }
                Some(InboundEvent::Disconnected { reason }) => {
                    warn!(event = "BUS_DISCONNECTED", reason = %reason);
                    break;
                }
                None => {
                    warn!(event = "BUS_EVENT_CHANNEL_CLOSED");
                    break;
                }
            }
        }
    }
}

fn handle_bus_message(msg_type: &str, raw_bytes: &[u8], state: &Arc<Mutex<DaemonState>>) {
    match msg_type {
        "UNIFIED_SPIRIT_FILTER_DOWN" => {
            let payload = match titan_bus::client::extract_payload(raw_bytes) {
                Some(p) => p,
                None => return,
            };
            match decode_unified_outer_spirit_content(&payload) {
                Ok(mults) => {
                    if let Ok(mut s) = state.lock() {
                        s.unified = Some(mults);
                    }
                }
                Err(e) => {
                    warn!(err = ?e, "decode UNIFIED_SPIRIT_FILTER_DOWN.outer_spirit_content failed")
                }
            }
        }
        "BODY_BALANCE_GIFT" | "MIND_BALANCE_GIFT" => {
            // outer-spirit accepts gifts only
            // outer-half (PLAN sovereign-half lock).
            let payload = match titan_bus::client::extract_payload(raw_bytes) {
                Some(p) => p,
                None => return,
            };
            match decode_gift_at_spirit(&payload) {
                Ok(gift) => {
                    if gift.side != TrinitySide::Outer {
                        return;
                    }
                    if let Ok(mut s) = state.lock() {
                        if msg_type == "BODY_BALANCE_GIFT" {
                            s.pending_body_gift_amplitude = Some(gift.gift_amplitude);
                        } else {
                            s.pending_mind_gift_amplitude = Some(gift.gift_amplitude);
                        }
                    }
                }
                Err(e) => warn!(err = ?e, msg_type, "decode balance gift failed"),
            }
        }
        "EXTREME_IMBALANCE_DETECTED" => {
            // C / accept only outer-side events.
            let payload = match titan_bus::client::extract_payload(raw_bytes) {
                Some(p) => p,
                None => return,
            };
            match decode_extreme_imbalance(&payload) {
                Ok(ev) => {
                    if ev.side != TrinitySide::Outer {
                        return;
                    }
                    if let Ok(mut s) = state.lock() {
                        s.pending_extreme = Some(ev);
                    }
                }
                Err(e) => warn!(err = ?e, "decode EXTREME_IMBALANCE_DETECTED failed"),
            }
        }
        _ => {}
    }
}

/// Decode the `outer_spirit_content` slice (length 40) from a structured UNIFIED_SPIRIT_FILTER_DOWN payload. line
/// 789 + line 900: payload is `rmpv::Value::Map` per the schema.
fn decode_unified_outer_spirit_content(payload: &rmpv::Value) -> Result<[f32; CONTENT_DIM_COUNT]> {
    use rmpv::Value;
    let map = match payload {
        Value::Map(items) => items,
        _ => return Err(anyhow!("payload not a map")),
    };
    let mut multipliers: Option<&Value> = None;
    for (k, val) in map.iter() {
        if let Value::String(s) = k {
            if s.as_str() == Some("multipliers") {
                multipliers = Some(val);
                break;
            }
        }
    }
    let mults_map = match multipliers {
        Some(Value::Map(items)) => items,
        _ => return Err(anyhow!("multipliers missing or not a map")),
    };
    let mut content = [1.0_f32; CONTENT_DIM_COUNT];
    let mut found = false;
    for (k, val) in mults_map.iter() {
        if let Value::String(s) = k {
            if s.as_str() == Some("outer_spirit_content") {
                decode_float_array_into(val, &mut content)?;
                found = true;
                break;
            }
        }
    }
    if !found {
        return Err(anyhow!("multipliers.outer_spirit_content missing"));
    }
    Ok(content)
}

fn decode_float_array_into(val: &rmpv::Value, out: &mut [f32]) -> Result<()> {
    use rmpv::Value;
    let arr = match val {
        Value::Array(a) => a,
        _ => return Err(anyhow!("not an array")),
    };
    if arr.len() != out.len() {
        return Err(anyhow!(
            "expected {} elements, got {}",
            out.len(),
            arr.len()
        ));
    }
    for (i, v) in arr.iter().enumerate() {
        out[i] = v
            .as_f64()
            .ok_or_else(|| anyhow!("element {i} not numeric"))? as f32;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_tick_loop(
    bus: Arc<BusClient>,
    state: Arc<Mutex<DaemonState>>,
    shutdown: Arc<Notify>,
    mut outer_spirit_slot: Slot,
    outer_body_slot: Slot,
    outer_mind_slot: Slot,
    sensor_cache_path: std::path::PathBuf,
    mut firing_writer: FiringSlotWriter,
    mut engine: SmallFilterDownEngine,
    shm_dir: std::path::PathBuf,
    data_dir: std::path::PathBuf,
) -> Result<()> {
    // Post-A.S8 cadence migration: tick at canonical Schumann
    // spirit (70.47 Hz, ~14.2ms) — same generator inner-spirit-rs uses.
    // Slot writes content-gated; bus publishes throttled by PublishThrottle.
    let epoch_t0 = tokio::time::Instant::now();
    let generator = SchumannGenerator::new(SchumannRole::Spirit, epoch_t0);
    let period_ns = generator.period_ns();
    let mut tick_rx = generator.spawn(shutdown.clone());

    let mut content_gate = ContentGate::new();
    let mut publish_throttle = PublishThrottle::new(OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S);
    // Previous epoch's 65D half-state — the `s` in the TD(0) transition s→s'.
    let mut prev_half: Option<[f64; HALF_DIM]> = None;
    // item 4 — restore exact tensor + observable state from checkpoint
    // on boot; cold-start at 0.5 only when sidecar absent/invalid.
    let (mut prev, mut prev2, mut last_obs_restored) =
        match load_checkpoint_for_part::<45>(&data_dir, CHECKPOINT_PART) {
            Some(CheckpointSnapshot {
                prev,
                prev2,
                last_obs,
                ..
            }) => (prev, prev2, Some(last_obs)),
            None => ([0.5_f32; 45], [0.5_f32; 45], None),
        };
    let mut cfg = load_restoring_cfg(&shm_dir, Layer::Spirit);
    let mut neuromod_slot = open_neuromod_slot_if_present(&shm_dir);
    let neuromod_path = shm_dir.join("neuromod_state.bin");
    let mut focus_input_slot = open_focus_input_if_present(&shm_dir);
    let focus_input_path = shm_dir.join("focus_input.bin");
    // C / read chi.total from chi_state.bin (outer mirror).
    let mut chi_slot = open_chi_slot_if_present(&shm_dir);
    // P0-0a (PLAN): SHM-direct pulse-edge detector for the small
    // filter_down DOWN-leg trigger + the UP-leg snapshot bonus.
    let mut pulse_watcher = PulseWatcher::open(&shm_dir);
    let mut tick_count: u64 = 0;
    // Bounded logging for a fault that can repeat at tick rate.
    let mut tick_fail_log = titan_core::log_throttle::LogThrottle::new(1000);
    // Spirit @ 70.47 Hz: ~71 ticks ≈ 1s.
    let retry_every_n: u64 = (1.0_f64 / 0.01419).ceil() as u64;

    info!(
        event = "TICK_LOOP_START",
        role = "outer-spirit",
        period_ns,
        publish_interval_s = OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S,
    );

    loop {
        tokio::select! {
            _ = shutdown.notified() => {
                info!(event = "TICK_LOOP_SHUTDOWN_REQUESTED");
                break;
            }
            maybe_tick = tick_rx.recv() => match maybe_tick {
                Some(tick_event) => {
                    debug!(
                        event = "OUTER_SPIRIT_TICK",
                        epoch = tick_event.epoch,
                        period_ns = tick_event.period_ns,
                    );
                    if neuromod_slot.is_none() && tick_count.is_multiple_of(retry_every_n) {
                        if let Ok(slot) = Slot::open(&neuromod_path) {
                            info!(
                                event = "NEUROMOD_STATE_OPENED_LATE",
                                path = %neuromod_path.display(),
                                tick = tick_count,
                            );
                            neuromod_slot = Some(slot);
                        }
                    }
                    if focus_input_slot.is_none() && tick_count.is_multiple_of(retry_every_n) {
                        if let Ok(slot) = Slot::open(&focus_input_path) {
                            info!(
                                event = "FOCUS_INPUT_OPENED_LATE",
                                path = %focus_input_path.display(),
                                tick = tick_count,
                            );
                            focus_input_slot = Some(slot);
                        }
                    }
                    if !pulse_watcher.is_open() && tick_count.is_multiple_of(retry_every_n) {
                        pulse_watcher.retry_open(&shm_dir);
                        if pulse_watcher.is_open() {
                            info!(event = "PULSE_WATCH_OPENED_LATE", tick = tick_count);
                        }
                    }
                    if chi_slot.is_none() && tick_count.is_multiple_of(retry_every_n) {
                        retry_open_chi_slot(&mut chi_slot, &shm_dir);
                        if chi_slot.is_some() {
                            info!(event = "CHI_STATE_OPENED_LATE", tick = tick_count);
                        }
                    }
                    if tick_count.is_multiple_of(retry_every_n) {
                        cfg = load_restoring_cfg(&shm_dir, Layer::Spirit);
                    }
                    tick_count = tick_count.wrapping_add(1);
                    // also read balanced-edges for the small
                    // filter_down DOWN-leg gate.
                    let (pulse_edges, balanced_pulse_edges) =
                        pulse_watcher.tick_with_balanced();
                    if let Err(e) = run_one_tick(
                        &bus, &state, &mut content_gate, &mut publish_throttle,
                        &mut engine, &mut prev_half,
                        &mut outer_spirit_slot, &outer_body_slot, &outer_mind_slot,
                        &sensor_cache_path, &mut firing_writer, &mut prev, &mut prev2,
                        &mut cfg, neuromod_slot.as_ref(), focus_input_slot.as_ref(),
                        &pulse_edges, &balanced_pulse_edges, &mut last_obs_restored,
                        chi_slot.as_ref(),
                    ).await {
                        if let Some(total) = tick_fail_log.record() {
                            warn!(err = ?e, total_failures = total,
                                  "tick failed (continuing)");
                        }
                    }
                    // item 4 — periodic checkpoint write.
                    if tick_count.is_multiple_of(CHECKPOINT_WRITE_EVERY_N_TICKS) {
                        if let Some(o) = last_obs_restored.as_ref() {
                            if let Err(e) = write_checkpoint_for_part::<45>(
                                &data_dir,
                                CHECKPOINT_PART,
                                &prev,
                                &prev2,
                                o,
                            ) {
                                warn!(err = ?e, "checkpoint write failed (continuing)");
                            }
                        }
                    }
                    if let Ok(s) = state.lock() {
                        if s.shutdown_requested {
                            info!(event = "SHUTDOWN_REQUESTED_VIA_BUS");
                            break;
                        }
                    }
                }
                None => {
                    info!(event = "TICK_CHANNEL_CLOSED");
                    break;
                }
            }
        }
    }
    if let Some(o) = last_obs_restored.as_ref() {
        if let Err(e) =
            write_checkpoint_for_part::<45>(&data_dir, CHECKPOINT_PART, &prev, &prev2, o)
        {
            warn!(err = ?e, "final checkpoint write failed");
        }
    }
    Ok(())
}

fn outer_spirit_stale_threshold_s() -> f64 {
    OUTER_SPIRIT_TICK_BASE_S * 3.0
}

#[allow(clippy::too_many_arguments)]
async fn run_one_tick(
    bus: &Arc<BusClient>,
    state: &Arc<Mutex<DaemonState>>,
    content_gate: &mut ContentGate,
    publish_throttle: &mut PublishThrottle,
    engine: &mut SmallFilterDownEngine,
    prev_half: &mut Option<[f64; HALF_DIM]>,
    outer_spirit_slot: &mut Slot,
    outer_body_slot: &Slot,
    outer_mind_slot: &Slot,
    sensor_cache_path: &Path,
    firing_writer: &mut FiringSlotWriter,
    prev: &mut [f32; 45],
    prev2: &mut [f32; 45],
    cfg: &mut RestoringCfg,
    neuromod_slot: Option<&Slot>,
    focus_input_slot: Option<&Slot>,
    // pulse_edges kept in signature for symmetry + future diagnostics; the
    // small filter_down gate uses balanced_pulse_edges only.
    _pulse_edges: &[bool; 6],
    balanced_pulse_edges: &[bool; 6],
    last_obs_restored: &mut Option<titan_trinity_daemon::LayerObs>,
    chi_slot: Option<&Slot>,
) -> Result<()> {
    let body_read = read_dim_slice::<5>(outer_body_slot);
    let mind_read = read_dim_slice::<15>(outer_mind_slot);
    let (outer_body, outer_mind, last_spirit) = {
        let mut s = state.lock().map_err(|e| anyhow!("state lock: {e}"))?;
        let body = match body_read {
            Ok(v) => {
                s.last_body = Some(v);
                s.body_read_fail_count = 0;
                v
            }
            Err(e) => {
                s.body_read_fail_count = s.body_read_fail_count.saturating_add(1);
                let count = s.body_read_fail_count;
                if count <= 3 || count.is_multiple_of(600) {
                    warn!(
                        err = ?e,
                        count = count,
                        "outer_body_5d read failed; reusing last-known"
                    );
                }
                s.last_body.unwrap_or([0.5; 5])
            }
        };
        let mind = match mind_read {
            Ok(v) => {
                s.last_mind = Some(v);
                s.mind_read_fail_count = 0;
                v
            }
            Err(e) => {
                s.mind_read_fail_count = s.mind_read_fail_count.saturating_add(1);
                let count = s.mind_read_fail_count;
                if count <= 3 || count.is_multiple_of(600) {
                    warn!(
                        err = ?e,
                        count = count,
                        "outer_mind_15d read failed; reusing last-known"
                    );
                }
                s.last_mind.unwrap_or([0.5; 15])
            }
        };
        (body, mind, s.last_spirit)
    };

    // 4+5. Compute 45D Sat-Chit-Ananda Material (preprocesses + projects).
    let mut spirit = match read_sensor_cache(sensor_cache_path, outer_spirit_stale_threshold_s()) {
        Ok(SensorCacheRead::Fresh { payload, .. }) => {
            match project_outer_spirit_45d(&payload, outer_body, outer_mind, last_spirit) {
                Ok(s) => s,
                Err(e) => {
                    warn!(err = ?e, "outer_spirit project failed; using last-known");
                    last_spirit
                }
            }
        }
        Ok(SensorCacheRead::Stale { age_s, .. }) => {
            warn!(
                event = "SENSOR_CACHE_STALE",
                age_s,
                threshold_s = outer_spirit_stale_threshold_s(),
                confidence = 0.0,
            );
            last_spirit
        }
        Ok(SensorCacheRead::Missing) => last_spirit,
        Err(e) => {
            warn!(err = ?e, "sensor_cache read errored");
            last_spirit
        }
    };

    // Snapshot raw[t] = un-enriched 45D producer output BEFORE filter_down.
    let raw: [f32; 45] = spirit;

    let unified_content = {
        let s = state.lock().map_err(|e| anyhow!("state lock: {e}"))?;
        s.unified
    };
    if let Some(content) = unified_content {
        let mut mults_45 = [1.0_f32; 45];
        // observer dims [0:5] stay 1.0 (no filter); content [5:45] from unified.
        mults_45[5..].copy_from_slice(&content);
        apply_multipliers(&mut spirit, &mults_45);
    }


    // Cache fresh spirit.
    if let Ok(mut s) = state.lock() {
        s.last_spirit = spirit;
    }

    let mut enrichment = [0.0_f32; 45];
    for i in 0..45 {
        enrichment[i] = spirit[i] - raw[i];
    }
    // FOCUS cascade: amplified nudge composes into enrichment_force.
    let focus = read_focus_nudge::<45>(focus_input_slot, FocusPart::OuterSpirit);
    compose_focus_into_enrichment(&mut enrichment, &focus);
    let (body_gift_amp, mind_gift_amp) = {
        let mut s = state.lock().map_err(|e| anyhow!("state lock: {e}"))?;
        (
            s.pending_body_gift_amplitude.take(),
            s.pending_mind_gift_amplitude.take(),
        )
    };
    if let Some(amp) = body_gift_amp {
        for i in 0..45 {
            enrichment[i] += UP_LEG_BONUS_AMPLITUDE * amp * BODY_FLAG_OUTER[i];
        }
    }
    if let Some(amp) = mind_gift_amp {
        for i in 0..45 {
            enrichment[i] += UP_LEG_BONUS_AMPLITUDE * amp * MIND_FLAG_OUTER[i];
        }
    }
    // C / (outer mirror): compute + emit CORRECTIVE_NUDGE
    // on pending EXTREME_IMBALANCE_DETECTED. See inner-spirit-rs for the
    // canonical formula derivation.
    let pending_extreme = {
        let mut s = state.lock().map_err(|e| anyhow!("state lock: {e}"))?;
        s.pending_extreme.take()
    };
    if let Some(ev) = pending_extreme {
        let cfg_h = if ev.src == "body" {
            PolarityHomeostatCfg::for_body()
        } else {
            PolarityHomeostatCfg::for_mind()
        };
        // C-bis: chi_health from chi_state.bin SHM (graceful default 1.0).
        let chi_health = read_chi_health(chi_slot);
        let threshold = ev.sigma_multiplier * 0.1;
        let base_gain = 0.05_f32;
        let amp = compute_nudge_amplitude(
            ev.polarity_at_fire,
            0.0,
            threshold,
            chi_health,
            0.0,
            cfg_h.rate_target_upper_per_day,
            base_gain,
        );
        let signed = -ev.polarity_sign * amp;
        let payload = encode_corrective_nudge(
            &ev.src,
            TrinitySide::Outer,
            ev.dominant_dim_idx,
            signed,
            amp,
            now_secs(),
        );
        if let Err(e) = bus
            .publish(CORRECTIVE_NUDGE_TOPIC, Some("all"), Some(payload))
            .await
        {
            warn!(err = ?e, "publish CORRECTIVE_NUDGE failed (continuing)");
        } else {
            debug!(
                event = "CORRECTIVE_NUDGE_EMITTED",
                target_src = %ev.src,
                target_side = "outer",
                dim = ev.dominant_dim_idx,
                nudge = signed,
                intensity = amp,
            );
        }
    }
    // `balanced_pulse_edges` continues downstream for the outer-spirit clock
    // DOWN-leg (small filter_down) — see OUTER_SPIRIT_FILTER_DOWN emit below.
    cfg.neuromod_gain = read_neuromod_gain(neuromod_slot);
    let obs = observe(&prev[..], &prev2[..]);
    *last_obs_restored = Some(obs);
    let x = stateful_update(&prev[..], &prev2[..], &raw[..], &enrichment[..], &obs, cfg);
    let mut spirit_state = [0.0_f32; 45];
    spirit_state.copy_from_slice(&x[..45]);
    *prev2 = *prev;
    *prev = spirit_state;
    let spirit = spirit_state;

    // 8. Encode + content-hash gate the slot write (full 45D unmasked).
    let bytes = encode_floats::<45>(&spirit);
    if content_gate.should_write(&bytes) {
        outer_spirit_slot
            .write(&bytes)
            .map_err(|e| anyhow!("slot write: {e}"))?;
    }

    // 8b. dim-live tracker bridge — record per tick at
    //     full Schumann spirit cadence (independent of bus publish throttle).
    firing_writer.record_tick(&spirit, &[], now_secs());

    if publish_throttle.should_publish() {
        // 9. Publish SPIRIT_STATE (full 45D unmasked).
        let state_payload = encode_spirit_state_payload(&spirit);
        bus.publish("SPIRIT_STATE", Some("all"), Some(state_payload))
            .await
            .map_err(|e| anyhow!("publish SPIRIT_STATE: {e}"))?;
    }

    if balanced_pulse_edges[PulseClockRole::OuterSpirit.index()] {
        let mut half = [0.0_f64; HALF_DIM];
        for (i, &v) in outer_body.iter().enumerate() {
            half[i] = v as f64;
        }
        for (i, &v) in outer_mind.iter().enumerate() {
            half[5 + i] = v as f64;
        }
        for (i, &v) in spirit.iter().enumerate() {
            half[20 + i] = v as f64;
        }

        if let Some(prev) = prev_half.as_ref() {
            engine.record_transition(prev, &half);
            let mut rng = rand::thread_rng();
            engine.maybe_train(&mut rng);
        }
        *prev_half = Some(half);

        let mults = engine.compute_multipliers(&half);
        let body_mults: Vec<f32> = mults.body.iter().map(|&v| v as f32).collect();
        let mind_mults: Vec<f32> = mults.mind.iter().map(|&v| v as f32).collect();
        let content_mults: Vec<f32> = mults.spirit_content.iter().map(|&v| v as f32).collect();

        let filter_down_payload =
            encode_outer_spirit_filter_down_payload(&body_mults, &mind_mults, &content_mults);
        bus.publish(
            "OUTER_SPIRIT_FILTER_DOWN",
            Some("all"),
            Some(filter_down_payload),
        )
        .await
        .map_err(|e| anyhow!("publish OUTER_SPIRIT_FILTER_DOWN: {e}"))?;
    }

    Ok(())
}


/// V6 45D outer-spirit projection. Pure compute over the msgpack source dict from the Python sidecar plus the
/// freshly-read `outer_body_5d` + `outer_mind_15d` (Observer Principle). Falls back to `fallback` only when the
/// msgpack envelope is fundamentally malformed (not a map).
pub fn project_outer_spirit_45d(
    payload: &[u8],
    outer_body: [f32; 5],
    outer_mind: [f32; 15],
    fallback: [f32; 45],
) -> Result<[f32; 45]> {
    use rmpv::Value;
    let v: Value = rmpv::decode::read_value(&mut std::io::Cursor::new(payload))
        .map_err(|e| anyhow!("decode source dict: {e}"))?;
    let map = match &v {
        Value::Map(items) => items,
        _ => {
            // Match outer_mind: fundamentally malformed envelope falls back.
            return Ok(fallback);
        }
    };

    // ── Step 1: Read raw upstream stats via SOURCE_KEYS lookups. ──
    let agency = lookup_map(map, "agency_stats");
    let assessment = lookup_map(map, "assessment_stats");
    let memory_status = lookup_map(map, "memory_status");
    let social_perception = lookup_map(map, "social_perception_stats");
    let recovery = lookup_map(map, "recovery_stats");
    let hormone_levels = lookup_map(map, "hormone_levels");
    let solana = lookup_map(map, "solana_stats");
    let history = lookup_map(map, "history");
    let art_count = top_level_f64_or(map, "art_count_500", 0.0);
    let audio_count = top_level_f64_or(map, "audio_count_500", 0.0);
    let uptime = top_level_f64_or(map, "uptime_seconds", 1.0).max(1.0);
    // Step 6 P3 additions for redesigned dims
    let meta_cgn = lookup_map(map, "meta_cgn_stats");
    let cgn = lookup_map(map, "cgn_stats");
    let memory_stats_ext = lookup_map(map, "memory_stats");
    let knowledge_graph = lookup_map(map, "knowledge_graph_stats");
    let events_teacher = lookup_map(map, "events_teacher_stats");
    let jailbreak_alerts = lookup_map(map, "jailbreak_alerts_stats");
    let output_verifier = lookup_map(map, "output_verifier_stats");
    let anchor_state = lookup_map(map, "anchor_state");
    let bus_stats = lookup_map(map, "bus_stats");
    let outer_spirit_history = lookup_map(map, "outer_spirit_history_stats");
    let community_engagement = lookup_map(map, "community_engagement_stats");

    // ── Step 2: Preprocess into derived stats (port of _collect_extended) ──
    // Python: outer_trinity.py:602-697

    // action_stats (lines 608-622)
    let total_actions: f64 = field_or_default(agency.as_ref(), "total_actions", 0.0);
    let failed_actions: f64 = field_or_default(agency.as_ref(), "failed_actions", 0.0);
    let action_success_rate: f64 = (total_actions - failed_actions) / total_actions.max(1.0);
    let actions_per_hour: f64 = total_actions / (uptime / 3600.0).max(0.01);
    let action_per_window: f64 = field_or_default(agency.as_ref(), "actions_this_hour", 0.0);
    let failed_retry_rate: f64 = field_or_default(agency.as_ref(), "failed_retry_rate", 0.0);
    let burst_frequency: f64 = field_or_default(agency.as_ref(), "burst_frequency", 0.0);
    let action_error_rate: f64 = 1.0 - action_success_rate;

    // creative_stats (lines 646-653)
    let creative_total: f64 = (art_count + audio_count) as f64;
    let creative_per_window: f64 = field_or_default(agency.as_ref(), "creative_this_hour", 0.0);
    let creative_unique_types: f64 =
        ((art_count > 0.0) as i32 + (audio_count > 0.0) as i32).min(2) as f64;
    let creative_mean_assessment: f64 = field_or_default(assessment.as_ref(), "average_score", 0.5);

    // guardian_stats (lines 656-661)
    let threats_detected: f64 = field_or_default(agency.as_ref(), "threats_detected", 0.0);
    let rejections: f64 = field_or_default(agency.as_ref(), "rejections", 0.0);
    // Python `threat_severity_avg` / `rejections_per_window` exist in dict
    // but the 45D spirit formula does not consume them — skip lookup.

    // sovereignty_ratio passed as `agency.get("sovereignty_ratio", 0.0)`
    let sovereignty_ratio: f64 = field_or_default(agency.as_ref(), "sovereignty_ratio", 0.0);

    // social_stats (lines 664-672)
    let interactions_per_window: f64 =
        field_or_default(memory_status.as_ref(), "unique_interactors", 0.0);
    let _social_sentiment_avg: f64 =
        field_or_default(social_perception.as_ref(), "sentiment_ema", 0.5);
    let social_mean_conversation_quality: f64 =
        field_or_default(assessment.as_ref(), "average_score", 0.5);
    // social_connection / social_events_count / last_contagion are NOT
    // referenced by the 45D formula — skip.

    // assessment_stats_ext (lines 683-688)
    let assessment_mean: f64 = field_or_default(assessment.as_ref(), "average_score", 0.5);
    let assessment_trend: f64 = field_or_default(assessment.as_ref(), "trend", 0.0);
    // count not used by 45D formula
    let assessment_score_variance: f64 =
        field_or_default(assessment.as_ref(), "score_variance", 0.3);

    // memory_stats (lines 691-694)
    let mem_persistent_nodes: f64 =
        field_or_default(memory_status.as_ref(), "persistent_count", 0.0);
    let mem_growth_per_epoch: f64 =
        field_or_default(memory_status.as_ref(), "growth_per_epoch", 0.0);

    // uptime_ratio (line 697)
    let uptime_ratio: f64 = (uptime / (uptime + 60.0).max(1.0)).min(1.0);

    // ── Step 3: Outer body / outer mind coherence (lines 87-89 of
    //            outer_spirit_tensor.py) ──
    let outer_body_coh: f64 = mean_f32(&outer_body);
    let outer_mind_coh: f64 = mean_f32(&outer_mind);
    let combined_coh: f64 = (outer_body_coh + outer_mind_coh) / 2.0;

    // ── Step 4: Compute 45D tensor (3 helpers, 15 dims each) ──
    let sat = compute_sat(
        total_actions,
        action_success_rate,
        actions_per_hour,
        creative_total,
        creative_unique_types,
        threats_detected,
        rejections,
        sovereignty_ratio,
        uptime_ratio,
        recovery.as_ref(),
        solana.as_ref(),
        assessment_mean,
        assessment_trend,
        assessment_score_variance,
    );
    let chit = compute_chit(
        mem_persistent_nodes,
        mem_growth_per_epoch,
        threats_detected,
        rejections,
        social_mean_conversation_quality,
        assessment_trend,
        history.as_ref(),
        outer_body_coh,
        outer_mind_coh,
        combined_coh,
    );
    let mut sat = sat;
    let mut chit = chit;
    let mut ananda = compute_ananda(
        action_success_rate,
        action_error_rate,
        failed_retry_rate,
        burst_frequency,
        social_mean_conversation_quality,
        creative_mean_assessment,
        interactions_per_window,
        action_per_window,
        creative_per_window,
        hormone_levels.as_ref(),
        history.as_ref(),
        outer_body_coh,
        outer_mind_coh,
        assessment_mean,
    );


    {
        let jb_count_24h: f64 = field_or_default(jailbreak_alerts.as_ref(), "count_24h", 0.0);
        let ov_violations_24h: f64 =
            field_or_default(output_verifier.as_ref(), "violation_events_24h", 0.0);
        let threats_total = jb_count_24h + ov_violations_24h;
        let jb_blocked: f64 =
            field_or_default(jailbreak_alerts.as_ref(), "score_ge_0.9_count", 0.0);
        let ov_rejected_24h: f64 = field_or_default(output_verifier.as_ref(), "rejected_24h", 0.0);
        let blocked_total = jb_blocked + ov_rejected_24h;
        sat[3] = safe_clamp(blocked_total / threats_total.max(1.0));
    }

    // SAT[6] observable_growth: _clamp(0.5 + assessment.trend)
    sat[6] = safe_clamp(0.5 + assessment_trend);

    // SAT[8] behavioral_consistency: _clamp(1 - assessment.score_variance)
    sat[8] = safe_clamp(1.0 - assessment_score_variance);

    // SAT[9] action_purity: assess.average_score * acts.success_rate * 2
    sat[9] = safe_clamp(assessment_mean * action_success_rate * 2.0);

    // SAT[10] recovery_speed REDESIGNED:
    //   1.0 - min(1, anchor_state.consecutive_failures / 10)
    {
        let consec_fails: f64 =
            field_or_default(anchor_state.as_ref(), "consecutive_failures", 0.0);
        sat[10] = safe_clamp(1.0 - (consec_fails / 10.0).min(1.0));
    }

    // SAT[11] environmental_adaptation: outer_spirit_history.environmental_adaptation
    sat[11] = safe_clamp(field_or_default(
        outer_spirit_history.as_ref(),
        "environmental_adaptation",
        0.5,
    ));

    {
        let tx = lookup_map(map, "solana_tx_stats");
        let confirmed: f64 = field_or_default(tx.as_ref(), "confirmed_tx_24h", 0.0);
        let failed: f64 = field_or_default(tx.as_ref(), "failed_tx_24h", 0.0);
        let total = confirmed + failed;
        let success_rate = if total > 0.0 { confirmed / total } else { 0.5 };
        let volume = (confirmed / 20.0).min(1.0);
        sat[13] = safe_clamp(success_rate * volume);
    }

    // SAT[14] operational_vitality: min(1, acts.per_hour/20) * uptime
    sat[14] = safe_clamp((actions_per_hour / 20.0).min(1.0) * uptime_ratio);


    {
        let genesis_present = lookup_bool_or_numeric(map, "genesis_record_exists");
        let tc = lookup_map(map, "timechain_genesis_stats");
        let total_blocks = field_or_default(tc.as_ref(), "total_blocks", 0.0);
        let anchor_age_s = field_or_default(tc.as_ref(), "recent_anchor_age_s", 86400.0);
        let chain_depth = (total_blocks / 500.0).min(1.0);
        let anchor_recency = (1.0 - (anchor_age_s / 86400.0)).clamp(0.0, 1.0);
        sat[5] = safe_clamp(0.5 * genesis_present + 0.3 * chain_depth + 0.2 * anchor_recency);
    }

    {
        let tx_count_local = field_or_default(solana.as_ref(), "tx_count", 0.0);
        let wf_extra = lookup_map(map, "world_footprint_extra_counts");
        let arweave_count = field_or_default(wf_extra.as_ref(), "arweave_inscriptions", 0.0);
        let memo_count = field_or_default(wf_extra.as_ref(), "meditation_memos", 0.0);
        // safe_clamp arg is f64; total/persistent/creative are already f64.
        let score_sum = (mem_persistent_nodes + 1.0).ln() * 0.30
            + (total_actions + 1.0).ln() * 0.20
            + (creative_total + 1.0).ln() * 0.20
            + (arweave_count + 1.0).ln() * 0.10
            + (memo_count + 1.0).ln() * 0.10
            + (tx_count_local + 1.0).ln() * 0.10;
        let target_log = (500.0_f64 + 1.0).ln(); // ≈ 6.217
        sat[7] = safe_clamp((score_sum / target_log).min(1.0));
    }

    {
        let comp_now = field_or_default(meta_cgn.as_ref(), "composition_level", 0.0);
        let comp_24h = field_or_default(meta_cgn.as_ref(), "composition_level_24h_ago", 0.0);
        let comp_delta = (comp_now - comp_24h).max(0.0);
        let grounded_delta =
            field_or_default(meta_cgn.as_ref(), "primitives_grounded_delta_24h", 0.0);
        let vocab_stats_local = lookup_map(map, "vocab_stats");
        let vocab_delta = field_or_default(vocab_stats_local.as_ref(), "producible_delta_24h", 0.0);
        let reflex_stats_local = lookup_map(map, "reflex_stats");
        let reflex_fired = field_or_default(reflex_stats_local.as_ref(), "distinct_fired_24h", 0.0);
        ananda[7] = safe_clamp(
            0.30 * comp_delta.min(1.0)
                + 0.25 * (grounded_delta / 3.0).min(1.0)
                + 0.25 * (vocab_delta / 10.0).min(1.0)
                + 0.20 * (reflex_fired / 5.0).min(1.0),
        );
    }

    {
        let kg_nodes: f64 = field_or_default(knowledge_graph.as_ref(), "node_count", 0.0);
        let kg_edges: f64 = field_or_default(knowledge_graph.as_ref(), "edge_count", 0.0);
        let mc_primitives_grounded: f64 =
            field_or_default(meta_cgn.as_ref(), "primitives_grounded", 0.0);
        let mc_primitives_total: f64 =
            field_or_default(meta_cgn.as_ref(), "primitives_total", 8.0).max(1.0);
        let action_chains: f64 = mem_persistent_nodes; // closest available proxy
        let kg_node_norm = (kg_nodes / 2000.0).min(1.0);
        let kg_edge_norm = (kg_edges / 2000.0).min(1.0);
        let primitives_ratio = (mc_primitives_grounded / mc_primitives_total).min(1.0);
        let action_chains_norm = (action_chains / 100.0).min(1.0);
        let vocab_total_norm = 0.5; // vocab_stats not yet plumbed
        chit[0] = safe_clamp(
            0.25 * kg_node_norm
                + 0.30 * kg_edge_norm
                + 0.20 * primitives_ratio
                + 0.15 * action_chains_norm
                + 0.10 * vocab_total_norm,
        );
    }

    // CHIT[2] threat_discernment: confirmed/total_flags from jailbreak +
    //   verifier_high_severity / total_attempts
    {
        let jb_confirmed: f64 =
            field_or_default(jailbreak_alerts.as_ref(), "count_confirmed_24h", 0.0);
        let jb_total: f64 = field_or_default(jailbreak_alerts.as_ref(), "count_24h", 0.0);
        let ov_high_severity: f64 =
            field_or_default(output_verifier.as_ref(), "high_severity_violations", 0.0);
        let ov_attempts: f64 =
            field_or_default(output_verifier.as_ref(), "violation_events_24h", 0.0);
        let jb_part = jb_confirmed / jb_total.max(1.0);
        let ov_part = ov_high_severity / ov_attempts.max(1.0);
        chit[2] = safe_clamp((jb_part + ov_part) / 2.0);
    }

    {
        let helpful_by_count: usize = match meta_cgn.as_ref() {
            Some(m) => match lookup_map(m, "knowledge_helpful_by_source") {
                Some(inner) => inner.len(),
                None => 0,
            },
            None => 0,
        };
        if helpful_by_count > 0 {
            chit[3] = safe_clamp((helpful_by_count as f64 / 6.0).min(1.0));
        } else {
            let kh_ratio: f64 = field_or_default(meta_cgn.as_ref(), "knowledge_helpful_ratio", 0.0);
            chit[3] = safe_clamp(kh_ratio);
        }
    }

    // CHIT[5] situation_recognition REDESIGNED
    //   0.5*(1 - meta_cgn.usage_gini) + 0.3*min(1, cgn.consolidations/50)
    //   + 0.2*min(1, meta_cgn.haov.verified_rules/10)
    {
        let usage_gini: f64 = field_or_default(meta_cgn.as_ref(), "usage_gini", 0.0);
        let cgn_consolidations: f64 = field_or_default(cgn.as_ref(), "consolidations", 0.0);
        let verified_rules = haov_verified_rules(meta_cgn.as_ref());
        chit[5] = safe_clamp(
            0.5 * (1.0 - usage_gini)
                + 0.3 * (cgn_consolidations / 50.0).min(1.0)
                + 0.2 * (verified_rules / 10.0).min(1.0),
        );
    }

    {
        let mem_learning_velocity: f64 =
            field_or_default(memory_stats_ext.as_ref(), "learning_velocity", 0.5);
        let vocab_growth = 0.0; // vocab_stats.producible_growth_per_day not yet plumbed
        let mc_primitives_delta_24h: f64 =
            field_or_default(meta_cgn.as_ref(), "primitives_grounded_delta_24h", 0.0);
        let mc_compositions_delta_24h: f64 =
            field_or_default(meta_cgn.as_ref(), "compositions_computed_delta_24h", 0.0);
        chit[6] = safe_clamp(
            0.35 * mem_learning_velocity
                + 0.25 * vocab_growth
                + 0.20 * (mc_primitives_delta_24h / 3.0).min(1.0)
                + 0.20 * (mc_compositions_delta_24h / 3.0).min(1.0),
        );
    }

    // CHIT[7] information_quality REDESIGNED:
    //   0.5*meta_cgn.knowledge_helpful_ratio + 0.3*memory.directive_alignment
    //   + 0.2*assessment.research_avg_score
    {
        let mc_knowledge_helpful: f64 =
            field_or_default(meta_cgn.as_ref(), "knowledge_helpful_ratio", 0.5);
        let mem_directive_alignment: f64 =
            field_or_default(memory_stats_ext.as_ref(), "directive_alignment", 0.5);
        let assess_research_avg: f64 =
            field_or_default(assessment.as_ref(), "research_avg_score", 0.5);
        chit[7] = safe_clamp(
            0.5 * mc_knowledge_helpful + 0.3 * mem_directive_alignment + 0.2 * assess_research_avg,
        );
    }

    // CHIT[13] causal_attribution REDESIGNED
    //   0.6 * mean(meta_cgn.primitive_V_summary[*].confidence)
    //   + 0.4 * min(1, meta_cgn.haov.verified_rules / 10)
    {
        let mean_conf: f64 = {
            let summaries = meta_cgn
                .as_ref()
                .and_then(|m| lookup_map(m, "primitive_V_summary"));
            match summaries {
                Some(items) if !items.is_empty() => {
                    let mut sum = 0.0_f64;
                    let mut count = 0_usize;
                    for (_, v) in items.iter() {
                        if let rmpv::Value::Map(inner) = v {
                            for (ik, iv) in inner.iter() {
                                if let rmpv::Value::String(s) = ik {
                                    if s.as_str() == Some("confidence") {
                                        if let Some(c) = iv.as_f64() {
                                            sum += c;
                                            count += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if count > 0 {
                        sum / count as f64
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            }
        };
        let verified_rules = haov_verified_rules(meta_cgn.as_ref());
        chit[13] = safe_clamp(0.6 * mean_conf + 0.4 * (verified_rules / 10.0).min(1.0));
    }

    // CHIT[8] engagement_depth: assessment.average_score (alias)
    chit[8] = safe_clamp(assessment_mean);

    // CHIT[9] outcome_reflection: _clamp(0.5 + assessment.trend)
    chit[9] = safe_clamp(0.5 + assessment_trend);

    // CHIT[10] dream_recall: 0.6 * recall_ratio + 0.4 * body_coh
    //   (recall_ratio from osh.dream_recall_ratio)
    {
        let recall_ratio: f64 =
            field_or_default(outer_spirit_history.as_ref(), "dream_recall_ratio", 0.5);
        chit[10] = safe_clamp(0.6 * recall_ratio + 0.4 * outer_body_coh);
    }

    // CHIT[14] self_trajectory: outer_spirit_history.outer_spirit_trajectory
    chit[14] = safe_clamp(field_or_default(
        outer_spirit_history.as_ref(),
        "outer_spirit_trajectory",
        0.0,
    ));

    // ── ANANDA overrides ───────────────────────────────────────────
    // ANANDA[3] system_harmony REDESIGNED:
    //   1 - (bus.dropped / max(1, bus.published))
    {
        let bus_dropped: f64 = field_or_default(bus_stats.as_ref(), "dropped", 0.0);
        let bus_published: f64 = field_or_default(bus_stats.as_ref(), "published", 0.0);
        ananda[3] = safe_clamp(1.0 - (bus_dropped / bus_published.max(1.0)));
    }

    {
        let mc_knowledge_helpful: f64 =
            field_or_default(meta_cgn.as_ref(), "knowledge_helpful_ratio", 0.5);
        let haov_high_conf: f64 = haov_verified_rules_high_conf(meta_cgn.as_ref());
        let mem_directive_alignment: f64 =
            field_or_default(memory_stats_ext.as_ref(), "directive_alignment", 0.5);
        ananda[5] = safe_clamp(
            0.5 * mc_knowledge_helpful
                + 0.3 * (haov_high_conf / 10.0).min(1.0)
                + 0.2 * mem_directive_alignment,
        );
    }

    {
        let ce = community_engagement.as_ref();
        let distinct_handles = field_or_default(ce, "distinct_handles_24h", 0.0);
        let replies_24h = field_or_default(ce, "replies_24h", 0.0);
        let posts_24h = field_or_default(ce, "posts_24h", 0.0);
        ananda[6] = safe_clamp(
            0.4 * (distinct_handles / 5.0).min(1.0)
                + 0.3 * (replies_24h / 5.0).min(1.0)
                + 0.3 * (posts_24h / 5.0).min(1.0),
        );
    }

    {
        let ce = community_engagement.as_ref();
        let reach_norm = field_or_default(ce, "expression_reach_norm", 0.0);
        let likes_24h = field_or_default(ce, "likes_24h", 0.0);
        let posts_24h = field_or_default(ce, "posts_24h", 0.0);
        let distinct_types = field_or_default(ce, "distinct_post_types_24h", 0.0);
        let norm_likes = (likes_24h / 10.0).min(1.0);
        let norm_posts = (posts_24h / 5.0).min(1.0);
        let variousness = 0.5 + 0.5 * (distinct_types / 4.0).min(1.0);
        ananda[8] =
            safe_clamp((0.5 * reach_norm + 0.5 * norm_likes + 0.5 * norm_posts) * variousness);
    }

    // ANANDA[9] discovery_value REDESIGNED:
    //   0.5*(meta_cgn.knowledge_requests_finalized/max(1, knowledge_requests_emitted))
    //   + 0.3*felt_experiences_to_action_rate + 0.2*cgn.consolidations_per_day_norm
    {
        let mc_finalized: f64 =
            field_or_default(meta_cgn.as_ref(), "knowledge_requests_finalized", 0.0);
        let mc_emitted: f64 =
            field_or_default(meta_cgn.as_ref(), "knowledge_requests_emitted", 0.0);
        let et_felt_to_action: f64 = field_or_default(
            events_teacher.as_ref(),
            "felt_experiences_to_action_rate",
            0.0,
        );
        let cgn_consolidations_norm: f64 =
            field_or_default(cgn.as_ref(), "consolidations_per_day_norm", 0.0);
        ananda[9] = safe_clamp(
            0.5 * (mc_finalized / mc_emitted.max(1.0))
                + 0.3 * et_felt_to_action
                + 0.2 * cgn_consolidations_norm,
        );
    }

    // ANANDA[13] resource_appreciation REDESIGNED:
    //   min(1, outputs_per_hour / max(1, agency.llm_calls_this_hour))
    //   (replaces legacy history.resource_efficiency passthrough)
    {
        let outputs_per_hour = creative_per_window + action_per_window; // proxy for outputs
        let llm_calls: f64 = field_or_default(agency.as_ref(), "llm_calls_this_hour", 0.0);
        ananda[13] = safe_clamp((outputs_per_hour / llm_calls.max(1.0)).min(1.0));
    }

    {
        let substrate_success = top_level_f64_or(map, "substrate_success_rate", 0.7);
        let min_coh = outer_body_coh.min(outer_mind_coh);
        ananda[14] = safe_clamp(min_coh * substrate_success * assessment_mean * ananda[12]);
    }

    {
        let expr_win = lookup_map(map, "expr_window");
        let evar = field_or_default(expr_win.as_ref(), "variety", 0.0);
        let evol = field_or_default(expr_win.as_ref(), "volume", 0.0);
        let esov = field_or_default(expr_win.as_ref(), "sovereignty", 0.5);
        let eimg = field_or_default(expr_win.as_ref(), "image_rate", 0.0);
        let esnd = field_or_default(expr_win.as_ref(), "sound_rate", 0.0);
        // SAT[0] world_recognition: fast rate-of-change of the OTHER 44
        //   outer_spirit dims (the world recognized as moving). Was the static
        //   identity_verified boolean. Source: top-level outer_spirit_self_change.
        sat[0] = safe_clamp(field_or_default(Some(map), "outer_spirit_self_change", 0.0));
        // SAT[1] expressive_authenticity: variety+volume of expressive
        //   output (authentic = actually generating diverse, present expression).
        sat[1] = safe_clamp(0.5 * (evar + evol));
        // SAT[2] action_sovereignty: windowed self-authored expression
        //   ratio (sovereignty of expression over the recent window).
        sat[2] = safe_clamp(esov);
        // SAT[12] distinctive_voice: breadth of distinct active expressive
        //   modalities — a varied voice is a distinct one.
        sat[12] = safe_clamp(evar);
        // ANANDA[2] creative_impact: creative-modality output volume
        //   (image + sound generation rate).
        ananda[2] = safe_clamp(0.5 * (eimg + esnd));
        // ANANDA[4] aesthetic_quality: overall expressive volume breath.
        ananda[4] = safe_clamp(evol);
    }

    let mut out = [0.0_f32; 45];
    for (i, v) in sat.iter().enumerate() {
        out[i] = *v as f32;
    }
    for (i, v) in chit.iter().enumerate() {
        out[i + 15] = *v as f32;
    }
    for (i, v) in ananda.iter().enumerate() {
        out[i + 30] = *v as f32;
    }
    Ok(out)
}

// ── SAT: Material Being (15D) — outer_spirit_tensor.py:104-164 ──
#[allow(clippy::too_many_arguments)]
fn compute_sat(
    total_actions: f64,
    action_success_rate: f64,
    actions_per_hour: f64,
    creative_total: f64,
    creative_unique_types: f64,
    threats_detected: f64,
    rejections: f64,
    sovereignty_ratio: f64,
    uptime_ratio: f64,
    recovery: Option<&Vec<(rmpv::Value, rmpv::Value)>>,
    solana: Option<&Vec<(rmpv::Value, rmpv::Value)>>,
    assessment_mean: f64,
    assessment_trend: f64,
    assessment_score_variance: f64,
) -> [f64; 15] {
    let mut sat = [0.5_f64; 15];

    // [0] world_recognition: identity_verified
    sat[0] = safe_clamp(field_or_default(solana, "identity_verified", 0.5));
    // [1] expressive_authenticity: action_stats.inner_outer_coherence
    //     — never set by _collect_extended → defaults 0.5
    sat[1] = safe_clamp(0.5);
    // [2] action_sovereignty: sovereignty_ratio
    sat[2] = safe_clamp(sovereignty_ratio);
    // [3] boundary_enforcement
    sat[3] = if threats_detected > 0.0 {
        safe_clamp(rejections / threats_detected.max(1.0))
    } else {
        0.8
    };
    // [4] operational_persistence: uptime_ratio
    sat[4] = safe_clamp(uptime_ratio);
    // [5] origin_anchoring: genesis_nft_exists
    sat[5] = safe_clamp(field_or_default(solana, "genesis_nft_exists", 0.5));
    // [6] observable_growth: 0.5 + assess.trend
    sat[6] = safe_clamp(0.5 + assessment_trend);
    let tx_count: f64 = field_or_default(solana, "tx_count", 0.0);
    let total_outputs = total_actions + creative_total + tx_count;
    sat[7] = safe_clamp((total_outputs / 200.0).min(1.0));
    // [8] behavioral_consistency: 1 - score_variance
    sat[8] = safe_clamp(1.0 - assessment_score_variance);
    // [9] action_purity: mean_score × success_rate × 2.0
    sat[9] = safe_clamp(assessment_mean * action_success_rate * 2.0);
    // [10] recovery_speed: 1 / (1 + mean_recovery / 30)
    let mean_recovery_s: f64 = field_or_default(recovery, "mean_recovery_seconds", 60.0);
    sat[10] = safe_clamp(1.0 / (1.0 + mean_recovery_s / 30.0));
    // [11] environmental_adaptation: 1 - load_variance (default 0.3)
    let load_variance: f64 = 0.3; // assess.load_variance never set by _collect_extended
    sat[11] = safe_clamp(1.0 - load_variance);
    // [12] distinctive_voice: unique_types / 5
    sat[12] = safe_clamp((creative_unique_types / 5.0).min(1.0));
    // [13] transactional_integrity: tx_success_rate
    sat[13] = safe_clamp(field_or_default(solana, "tx_success_rate", 0.5));
    // [14] operational_vitality: actions_per_hour / 20 × uptime
    sat[14] = safe_clamp((actions_per_hour / 20.0).min(1.0) * uptime_ratio);

    sat
}

// ── CHIT: Material Awareness (15D) — outer_spirit_tensor.py:167-227 ──
#[allow(clippy::too_many_arguments)]
fn compute_chit(
    mem_persistent_nodes: f64,
    mem_growth_per_epoch: f64,
    threats_detected: f64,
    rejections: f64,
    social_mean_conversation_quality: f64,
    assessment_trend: f64,
    history: Option<&Vec<(rmpv::Value, rmpv::Value)>>,
    outer_body_coh: f64,
    outer_mind_coh: f64,
    combined_coh: f64,
) -> [f64; 15] {
    let mut chit = [0.5_f64; 15];

    // [0] world_model_depth: persistent_nodes / 2000
    chit[0] = safe_clamp((mem_persistent_nodes / 2000.0).min(1.0));
    // [1] signal_clarity: combined_coh
    chit[1] = safe_clamp(combined_coh);
    // [2] threat_discernment: confirmed_threats / threats_detected
    let confirmed_threats: f64 = field_or_default(None, "confirmed_threats", 0.0); // never plumbed
    let _ = confirmed_threats;
    chit[2] = if threats_detected > 0.0 {
        safe_clamp(0.0 / threats_detected.max(1.0))
    } else {
        let _ = rejections;
        0.8
    };
    // [3] cross_domain_integration: multi_source_success — never set → 0.5
    chit[3] = 0.5;
    // [4] witness_stability: body_coh × mind_coh × 2
    chit[4] = safe_clamp(outer_body_coh * outer_mind_coh * 2.0);
    // [5] situation_recognition: pattern_reuse_rate — never set → 0.5
    chit[5] = 0.5;
    // [6] knowledge_growth: growth_rate / 10
    chit[6] = safe_clamp((mem_growth_per_epoch / 10.0).min(1.0));
    // [7] information_quality: research_usage_rate — fixed default 0.5
    chit[7] = 0.5;
    // [8] engagement_depth: mean_conversation_quality
    chit[8] = safe_clamp(social_mean_conversation_quality);
    // [9] outcome_reflection: 0.5 + assess.trend
    chit[9] = safe_clamp(0.5 + assessment_trend);
    // [10] dream_recall: history.dream_recall_ratio × 0.6 + body_coh × 0.4
    let dream_recall_ratio: f64 = field_or_default(history, "dream_recall_ratio", 0.0);
    chit[10] = safe_clamp(dream_recall_ratio * 0.6 + outer_body_coh * 0.4);
    // [11] temporal_context: history.circadian_alignment
    chit[11] = safe_clamp(field_or_default(history, "circadian_alignment", 0.5));
    // [12] network_awareness: body_coh
    chit[12] = safe_clamp(outer_body_coh);
    // [13] causal_attribution: assess.correlation_strength — never set → 0.5
    chit[13] = 0.5;
    // [14] self_trajectory: history.outer_spirit_trajectory
    chit[14] = safe_clamp(field_or_default(history, "outer_spirit_trajectory", 0.5));

    chit
}

// ── ANANDA: Material Fulfillment (15D) — outer_spirit_tensor.py:230-302 ──
#[allow(clippy::too_many_arguments)]
fn compute_ananda(
    action_success_rate: f64,
    action_error_rate: f64,
    failed_retry_rate: f64,
    burst_frequency: f64,
    social_mean_conversation_quality: f64,
    creative_mean_assessment: f64,
    interactions_per_window: f64,
    action_per_window: f64,
    creative_per_window: f64,
    hormone_levels: Option<&Vec<(rmpv::Value, rmpv::Value)>>,
    history: Option<&Vec<(rmpv::Value, rmpv::Value)>>,
    outer_body_coh: f64,
    outer_mind_coh: f64,
    assessment_mean: f64,
) -> [f64; 15] {
    let mut ananda = [0.5_f64; 15];

    // [0] purpose_effectiveness: success_rate
    ananda[0] = safe_clamp(action_success_rate);
    // [1] interaction_depth: mean_conversation_quality
    ananda[1] = safe_clamp(social_mean_conversation_quality);
    // [2] creative_impact: mean_assessment
    ananda[2] = safe_clamp(creative_mean_assessment);
    // [3] system_harmony: 1 - cross_module_error_rate (never set → 0.1)
    let cross_module_error_rate: f64 = 0.1;
    ananda[3] = safe_clamp(1.0 - cross_module_error_rate);
    // [4] aesthetic_quality: mean_assessment
    ananda[4] = safe_clamp(creative_mean_assessment);
    // [5] information_accuracy: research_accuracy — never set → 0.5
    ananda[5] = 0.5;
    // [6] community_connection: new_connections_per_window — never set → 0
    ananda[6] = safe_clamp((0.0_f64 / 5.0).min(1.0));
    // [7] capability_growth: novel_types_per_window — never set → 0
    ananda[7] = safe_clamp((0.0_f64 / 3.0).min(1.0));
    // [8] expression_reach: creative_engagement — never set → 0.5
    ananda[8] = 0.5;
    // [9] discovery_value: research_to_action_rate — never set → 0.5
    ananda[9] = 0.5;
    // [10] graceful_rest: history.rest_performance_floor → 0.5
    ananda[10] = safe_clamp(field_or_default(history, "rest_performance_floor", 0.5));
    // [11] creative_tension: CREATIVITY × min(1, time_since_last/600)
    let creativity_level: f64 = field_or_default(hormone_levels, "CREATIVITY", 0.0);
    let time_since_create: f64 = field_or_default(history, "seconds_since_last_create", 300.0);
    ananda[11] = safe_clamp(creativity_level * (time_since_create / 600.0).min(1.0));
    // [12] surrender_capacity: 1 - clamp((failed_retry + (1-body_coh) + burst) / 3)
    let resource_depletion = 1.0 - outer_body_coh;
    let surrender =
        1.0 - safe_clamp((failed_retry_rate + resource_depletion + burst_frequency) / 3.0);
    ananda[12] = safe_clamp(surrender);
    // [13] resource_appreciation: history.resource_efficiency → 0.5
    ananda[13] = safe_clamp(field_or_default(history, "resource_efficiency", 0.5));
    // [14] flow_state: min(body,mind) × (1-error) × mean_score × surrender
    let min_coherence = outer_body_coh.min(outer_mind_coh);
    let error_factor = 1.0 - action_error_rate;
    let surrender_gate = ananda[12];
    ananda[14] = safe_clamp(min_coherence * error_factor * assessment_mean * surrender_gate);

    let _ = action_per_window;
    let _ = creative_per_window;
    let _ = interactions_per_window;

    ananda
}

// ── Helpers (mirror outer_mind 9I) ──────────────────────────────────

/// `_clamp(v, lo=0.0, hi=1.0)` from `outer_spirit_tensor.py:350-351`. NaN → 0.5, then clamp to [0, 1].
fn safe_clamp(v: f64) -> f64 {
    if v.is_nan() {
        return 0.5;
    }
    v.clamp(0.0, 1.0)
}

fn mean_f32(v: &[f32]) -> f64 {
    if v.is_empty() {
        return 0.5;
    }
    let s: f64 = v.iter().map(|x| *x as f64).sum();
    s / v.len() as f64
}

fn lookup_map(
    map: &[(rmpv::Value, rmpv::Value)],
    key: &str,
) -> Option<Vec<(rmpv::Value, rmpv::Value)>> {
    use rmpv::Value;
    for (k, v) in map.iter() {
        if let Value::String(s) = k {
            if s.as_str() == Some(key) {
                if let Value::Map(items) = v {
                    return Some(items.clone());
                }
                return None;
            }
        }
    }
    None
}

fn field_or_default(map: Option<&Vec<(rmpv::Value, rmpv::Value)>>, key: &str, default: f64) -> f64 {
    let map = match map {
        Some(m) => m,
        None => return default,
    };
    use rmpv::Value;
    for (k, v) in map.iter() {
        if let Value::String(s) = k {
            if s.as_str() == Some(key) {
                return v.as_f64().unwrap_or(default);
            }
        }
    }
    default
}

/// Nested `meta_cgn.haov.<field>` lookup. Returns 0.0 when the `haov` sub-map or the field is absent. The
/// producer (titan_hcl.logic.meta_cgn.get_haov_stats) publishes `verified_rules` (= confirmed count) and
/// `verified_rules_high_conf` (confirmed with confidence_multiplier >= 1.2); CHIT[5,13] + ANANDA[5] consume those
/// -named fields directly.
fn haov_field(meta_cgn: Option<&Vec<(rmpv::Value, rmpv::Value)>>, field: &str) -> f64 {
    let haov = match meta_cgn.and_then(|m| lookup_map(m, "haov")) {
        Some(h) => h,
        None => return 0.0,
    };
    field_or_default(Some(&haov), field, 0.0)
}

fn haov_verified_rules(meta_cgn: Option<&Vec<(rmpv::Value, rmpv::Value)>>) -> f64 {
    haov_field(meta_cgn, "verified_rules")
}

fn haov_verified_rules_high_conf(meta_cgn: Option<&Vec<(rmpv::Value, rmpv::Value)>>) -> f64 {
    haov_field(meta_cgn, "verified_rules_high_conf")
}

fn top_level_f64_or(map: &[(rmpv::Value, rmpv::Value)], key: &str, default: f64) -> f64 {
    use rmpv::Value;
    for (k, v) in map.iter() {
        if let Value::String(s) = k {
            if s.as_str() == Some(key) {
                return v.as_f64().unwrap_or(default);
            }
        }
    }
    default
}

/// Top-level lookup that handles Boolean OR numeric truthiness. Used by SAT[5] origin_anchoring where the
/// publisher serializes `genesis_record_exists` as a Python bool (msgpack Boolean) but older publishers may emit
/// 1.0/0.0 as F64. Returns 1.0 / 0.0 (no clamping needed; SAT[5] is binary).
fn lookup_bool_or_numeric(map: &[(rmpv::Value, rmpv::Value)], key: &str) -> f64 {
    use rmpv::Value;
    for (k, v) in map.iter() {
        if let Value::String(s) = k {
            if s.as_str() == Some(key) {
                return match v {
                    Value::Boolean(b) => {
                        if *b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    _ => {
                        if v.as_f64().unwrap_or(0.0) > 0.5 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                };
            }
        }
    }
    0.0
}

fn open_slot(shm_dir: &Path, name: &str) -> Result<Slot> {
    let path = shm_dir.join(name);
    Slot::open(&path).with_context(|| format!("open slot {}", path.display()))
}

/// Build a outer `SPIRIT_STATE` payload as `rmpv::Value::Map` per line 900 byte-identical guarantee.
fn encode_spirit_state_payload(spirit: &[f32; 45]) -> rmpv::Value {
    use rmpv::Value;
    let values = Value::Array(spirit.iter().map(|f| Value::F64(*f as f64)).collect());
    Value::Map(vec![
        (Value::String("src".into()), Value::String("outer".into())),
        (
            Value::String("type".into()),
            Value::String("SPIRIT_STATE".into()),
        ),
        (Value::String("values".into()), values),
        (Value::String("ts".into()), Value::F64(now_secs())),
    ])
}

/// Compose OUTER_SPIRIT_FILTER_DOWN payload per row 4.
fn encode_outer_spirit_filter_down_payload(
    body: &[f32],
    mind: &[f32],
    content: &[f32],
) -> rmpv::Value {
    use rmpv::Value;

    let to_arr =
        |v: &[f32]| -> Value { Value::Array(v.iter().map(|f| Value::F64(*f as f64)).collect()) };
    let multipliers = Value::Map(vec![
        (Value::String("outer_body".into()), to_arr(body)),
        (Value::String("outer_mind".into()), to_arr(mind)),
        (
            Value::String("outer_spirit_content".into()),
            to_arr(content),
        ),
    ]);
    Value::Map(vec![
        (Value::String("multipliers".into()), multipliers),
        (Value::String("ts".into()), Value::F64(now_secs())),
    ])
}

fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    use titan_core::constants::OUTER_SPIRIT_45D_SCHEMA_VERSION;

    fn make_distinct_45d() -> [f32; 45] {
        let mut v = [0.0_f32; 45];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = i as f32 + 0.5;
        }
        v
    }

    fn empty_payload() -> Vec<u8> {
        use rmpv::Value;
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &Value::Map(vec![])).unwrap();
        bytes
    }

    /// Build a payload carrying the meta_cgn block exactly as the Python publisher writes it after: `haov` is a
    /// NESTED map holding `verified_rules` and `verified_rules_high_conf`.
    fn payload_with_nested_haov(verified: i64, high_conf: i64) -> Vec<u8> {
        use rmpv::Value;
        let haov = Value::Map(vec![
            (Value::from("verified_rules"), Value::from(verified)),
            (
                Value::from("verified_rules_high_conf"),
                Value::from(high_conf),
            ),
        ]);
        let meta_cgn = Value::Map(vec![(Value::from("haov"), haov)]);
        let root = Value::Map(vec![(Value::from("meta_cgn_stats"), meta_cgn)]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &root).unwrap();
        bytes
    }

    #[test]
    fn ananda5_reads_high_conf_from_the_nested_haov_map() {
        let with_rules = project_outer_spirit_45d(
            &payload_with_nested_haov(30, 20),
            [0.5_f32; 5],
            [0.5_f32; 15],
            [0.5; 45],
        )
        .unwrap();
        let without = project_outer_spirit_45d(
            &payload_with_nested_haov(0, 0),
            [0.5_f32; 5],
            [0.5_f32; 15],
            [0.5; 45],
        )
        .unwrap();
        // ANANDA occupies [30..45] of the 45D tensor → ANANDA[5] is index 35.
        assert!(
            with_rules[35] > without[35],
            "ANANDA[5] ignored haov.verified_rules_high_conf: {} vs {}",
            with_rules[35],
            without[35]
        );
        // The term is 0.3 * min(1, 20/10) = 0.3 exactly.
        assert!(
            (with_rules[35] - without[35] - 0.3).abs() < 1e-3,
            "high-conf term should contribute exactly 0.3, got {}",
            with_rules[35] - without[35]
        );
        // And CHIT[5] (index 20) must still move on verified_rules — the
        // sibling that was already correct stays correct.
        assert!(
            with_rules[20] > without[20],
            "CHIT[5] stopped reading haov.verified_rules"
        );
    }

    #[test]
    fn project_45d_empty_dict_matches_python_defaults() {
        let payload = empty_payload();
        let body = [0.5_f32; 5];
        let mind = [0.5_f32; 15];
        let spirit = project_outer_spirit_45d(&payload, body, mind, [0.5; 45]).unwrap();

        assert!((spirit[0] - 0.0).abs() < 1e-3, "SAT[0] = {}", spirit[0]);
        assert!((spirit[1] - 0.0).abs() < 1e-3, "SAT[1] = {}", spirit[1]);
        assert!((spirit[2] - 0.5).abs() < 1e-3, "SAT[2] = {}", spirit[2]);
        assert!((spirit[3] - 0.0).abs() < 1e-3, "SAT[3] = {}", spirit[3]);
        assert!(spirit[4] < 0.05, "SAT[4] = {} (expected ≈0)", spirit[4]);
        assert!(
            (spirit[5] - 0.0).abs() < 1e-3,
            "SAT[5] = {} (plan closure: no genesis→0)",
            spirit[5]
        );
        assert!((spirit[6] - 0.5).abs() < 1e-3);
        assert!(
            (spirit[7] - 0.0).abs() < 1e-3,
            "SAT[7] = {} (plan closure: empty footprint→0)",
            spirit[7]
        );
        assert!((spirit[8] - 0.7).abs() < 1e-3);
        assert!((spirit[9] - 0.0).abs() < 1e-3);
        assert!((spirit[10] - 1.0).abs() < 1e-3, "SAT[10] = {}", spirit[10]);
        assert!((spirit[11] - 0.5).abs() < 1e-3, "SAT[11] = {}", spirit[11]);
        assert!((spirit[12] - 0.0).abs() < 1e-3);
        // SAT[13] RE-GROUNDED: no solana_tx_stats → 0 confirmed → 0.0.
        assert!((spirit[13] - 0.0).abs() < 1e-3, "SAT[13] no-tx = 0.0");
        assert!((spirit[14] - 0.0).abs() < 1e-3);
    }

    #[test]
    fn project_45d_chit_defaults() {
        let payload = empty_payload();
        let spirit =
            project_outer_spirit_45d(&payload, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();

        assert!((spirit[15] - 0.05).abs() < 1e-3, "CHIT[0] = {}", spirit[15]);
        assert!((spirit[16] - 0.5).abs() < 1e-3);
        assert!((spirit[17] - 0.0).abs() < 1e-3, "CHIT[2] = {}", spirit[17]);
        assert!((spirit[18] - 0.0).abs() < 1e-3, "CHIT[3] = {}", spirit[18]);
        assert!((spirit[19] - 0.5).abs() < 1e-3);
        assert!((spirit[20] - 0.5).abs() < 1e-3, "CHIT[5] = {}", spirit[20]);
        assert!(
            (spirit[21] - 0.175).abs() < 1e-3,
            "CHIT[6] = {}",
            spirit[21]
        );
        assert!((spirit[22] - 0.5).abs() < 1e-3);
        assert!((spirit[23] - 0.5).abs() < 1e-3);
        assert!((spirit[24] - 0.5).abs() < 1e-3);
        assert!((spirit[25] - 0.5).abs() < 1e-3, "CHIT[10] = {}", spirit[25]);
        assert!((spirit[26] - 0.5).abs() < 1e-3);
        assert!((spirit[27] - 0.5).abs() < 1e-3);
        assert!((spirit[28] - 0.0).abs() < 1e-3, "CHIT[13] = {}", spirit[28]);
        assert!((spirit[29] - 0.0).abs() < 1e-3, "CHIT[14] = {}", spirit[29]);
    }

    #[test]
    fn project_45d_ananda_defaults() {
        let payload = empty_payload();
        let spirit =
            project_outer_spirit_45d(&payload, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();

        assert!(
            (spirit[30] - 0.0).abs() < 1e-3,
            "ANANDA[0] = {}",
            spirit[30]
        );
        assert!((spirit[31] - 0.5).abs() < 1e-3);
        // Phase-2: ANANDA[2] creative_impact = 0.5·(image+sound rate)
        //   and ANANDA[4] aesthetic_quality = expr_window.volume (absent → 0.0).
        assert!(
            (spirit[32] - 0.0).abs() < 1e-3,
            "ANANDA[2] = {}",
            spirit[32]
        );
        assert!(
            (spirit[33] - 1.0).abs() < 1e-3,
            "ANANDA[3] = {}",
            spirit[33]
        );
        assert!(
            (spirit[34] - 0.0).abs() < 1e-3,
            "ANANDA[4] = {}",
            spirit[34]
        );
        assert!(
            (spirit[35] - 0.35).abs() < 1e-3,
            "ANANDA[5] = {}",
            spirit[35]
        );
        assert!((spirit[36] - 0.0).abs() < 1e-3);
        assert!((spirit[37] - 0.0).abs() < 1e-3);
        assert!(
            (spirit[38] - 0.0).abs() < 1e-3,
            "ANANDA[8] = {}",
            spirit[38]
        );
        assert!(
            (spirit[39] - 0.0).abs() < 1e-3,
            "ANANDA[9] = {}",
            spirit[39]
        );
        assert!((spirit[40] - 0.5).abs() < 1e-3);
        assert!((spirit[41] - 0.0).abs() < 1e-3);
        assert!(
            (spirit[42] - 0.833_f32).abs() < 5e-3,
            "ANANDA[12] = {}",
            spirit[42]
        );
        assert!(
            (spirit[43] - 0.0).abs() < 1e-3,
            "ANANDA[13] = {}",
            spirit[43]
        );
        // ANANDA[14] flow_state RE-GROUNDED: no longer hard-zero at defaults.
        //   min_coh(0.5) · substrate_success(0.7 default) · assess(0.5) · surrender(0.833)
        //   = 0.5·0.7·0.5·0.833 ≈ 0.146.
        assert!(
            (spirit[44] - 0.146_f32).abs() < 5e-3,
            "ANANDA[14] flow_state re-grounded = ~0.146, got {}",
            spirit[44]
        );
    }

    #[test]
    fn project_45d_realistic_high_engagement() {
        use rmpv::Value;
        // Realistic scenario: 100 actions, 80 success, healthy sentiment,
        // 200 memory nodes, healthy assessment.
        let payload = Value::Map(vec![
            (
                Value::String("agency_stats".into()),
                Value::Map(vec![
                    (
                        Value::String("total_actions".into()),
                        Value::Integer(100.into()),
                    ),
                    (
                        Value::String("failed_actions".into()),
                        Value::Integer(20.into()),
                    ),
                    (
                        Value::String("actions_this_hour".into()),
                        Value::Integer(10.into()),
                    ),
                    (
                        Value::String("creative_this_hour".into()),
                        Value::Integer(2.into()),
                    ),
                    (
                        Value::String("threats_detected".into()),
                        Value::Integer(5.into()),
                    ),
                    (Value::String("rejections".into()), Value::Integer(4.into())),
                    (Value::String("sovereignty_ratio".into()), Value::F64(0.7)),
                ]),
            ),
            (
                Value::String("assessment_stats".into()),
                Value::Map(vec![
                    (Value::String("average_score".into()), Value::F64(0.7)),
                    (Value::String("trend".into()), Value::F64(0.05)),
                    (Value::String("score_variance".into()), Value::F64(0.2)),
                ]),
            ),
            (
                Value::String("memory_status".into()),
                Value::Map(vec![
                    (
                        Value::String("persistent_count".into()),
                        Value::Integer(200.into()),
                    ),
                    (Value::String("growth_per_epoch".into()), Value::F64(2.0)),
                ]),
            ),
            (Value::String("uptime_seconds".into()), Value::F64(3600.0)),
            (
                Value::String("art_count_500".into()),
                Value::Integer(3.into()),
            ),
            (
                Value::String("audio_count_500".into()),
                Value::Integer(2.into()),
            ),
        ]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &payload).unwrap();
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();

        assert!((spirit[2] - 0.5).abs() < 1e-3, "SAT[2] = {}", spirit[2]);
        assert!((spirit[3] - 0.0).abs() < 1e-3, "SAT[3] = {}", spirit[3]);
        assert!(
            (spirit[4] - 0.9836_f32).abs() < 1e-3,
            "SAT[4] = {}",
            spirit[4]
        );
        assert!((spirit[6] - 0.55).abs() < 1e-3);
        assert!((spirit[8] - 0.8).abs() < 1e-3);
        assert!((spirit[9] - 1.0).abs() < 1e-3);
        // Phase-2: SAT[12] distinctive_voice = expr_window.variety
        //   (no expr_window → 0.0).
        assert!((spirit[12] - 0.0).abs() < 1e-3, "SAT[12] = {}", spirit[12]);

        assert!((spirit[15] - 0.20).abs() < 1e-3, "CHIT[0] = {}", spirit[15]);
        assert!(
            (spirit[21] - 0.175).abs() < 1e-3,
            "CHIT[6] = {}",
            spirit[21]
        );
        assert!((spirit[24] - 0.55).abs() < 1e-3);

        // ANANDA[0] = success_rate = 0.8
        assert!(
            (spirit[30] - 0.8).abs() < 1e-3,
            "ANANDA[0] = {}",
            spirit[30]
        );
        // ANANDA[2] = mean_assessment = 0.7
        // Phase-2: ANANDA[2] creative_impact = 0.5·(image+sound rate)
        //   (no expr_window → 0.0).
        assert!(
            (spirit[32] - 0.0).abs() < 1e-3,
            "ANANDA[2] = {}",
            spirit[32]
        );
    }

    #[test]
    fn project_45d_solana_drives_sat_bands() {
        use rmpv::Value;
        let payload = Value::Map(vec![(
            Value::String("solana_stats".into()),
            Value::Map(vec![
                (Value::String("identity_verified".into()), Value::F64(0.9)),
                (Value::String("genesis_nft_exists".into()), Value::F64(1.0)),
                (Value::String("tx_success_rate".into()), Value::F64(0.95)),
                (Value::String("tx_count".into()), Value::Integer(50.into())),
            ]),
        )]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &payload).unwrap();
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();

        assert!((spirit[0] - 0.0).abs() < 1e-3, "SAT[0] = {}", spirit[0]);
        assert!(
            (spirit[5] - 0.0).abs() < 1e-3,
            "SAT[5] (plan closure: top-level key absent) = {}",
            spirit[5]
        );
        // SAT[13] RE-GROUNDED: no solana_tx_stats → 0 confirmed → 0.0.
        assert!(
            (spirit[13] - 0.0).abs() < 1e-3,
            "SAT[13] no-tx = 0.0, got {}",
            spirit[13]
        );
    }

    #[test]
    fn project_45d_outer_spirit_history_drives_chit_and_ananda() {
        use rmpv::Value;
        let payload = Value::Map(vec![
            (
                Value::String("outer_spirit_history_stats".into()),
                Value::Map(vec![
                    (Value::String("dream_recall_ratio".into()), Value::F64(0.8)),
                    (
                        Value::String("outer_spirit_trajectory".into()),
                        Value::F64(0.6),
                    ),
                ]),
            ),
            (
                Value::String("history".into()),
                Value::Map(vec![
                    (Value::String("circadian_alignment".into()), Value::F64(0.7)),
                    (
                        Value::String("rest_performance_floor".into()),
                        Value::F64(0.85),
                    ),
                    (
                        Value::String("seconds_since_last_create".into()),
                        Value::F64(180.0),
                    ),
                ]),
            ),
        ]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &payload).unwrap();
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();

        // CHIT[10] = 0.6*0.8 + 0.4*0.5 = 0.68
        assert!(
            (spirit[25] - 0.68).abs() < 1e-3,
            "CHIT[10] = {}",
            spirit[25]
        );
        assert!((spirit[26] - 0.7).abs() < 1e-3);
        assert!((spirit[29] - 0.6).abs() < 1e-3, "CHIT[14] = {}", spirit[29]);
        assert!((spirit[40] - 0.85).abs() < 1e-3);
        // ANANDA[13] now 0 (outputs=0 with no agency_stats).
        assert!(
            (spirit[43] - 0.0).abs() < 1e-3,
            "ANANDA[13] = {}",
            spirit[43]
        );
    }

    #[test]
    fn project_45d_hormone_drives_ananda_11() {
        use rmpv::Value;
        // ANANDA[11] = CREATIVITY × min(1, time_since_create / 600)
        // = 0.6 × min(1, 300/600) = 0.6 × 0.5 = 0.3
        let payload = Value::Map(vec![
            (
                Value::String("hormone_levels".into()),
                Value::Map(vec![(Value::String("CREATIVITY".into()), Value::F64(0.6))]),
            ),
            (
                Value::String("history".into()),
                Value::Map(vec![(
                    Value::String("seconds_since_last_create".into()),
                    Value::F64(300.0),
                )]),
            ),
        ]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &payload).unwrap();
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();

        assert!(
            (spirit[41] - 0.3).abs() < 1e-3,
            "ANANDA[11] = {}",
            spirit[41]
        );
    }

    #[test]
    fn project_45d_anchor_state_drives_sat_10() {
        use rmpv::Value;
        let payload = Value::Map(vec![(
            Value::String("anchor_state".into()),
            Value::Map(vec![(
                Value::String("consecutive_failures".into()),
                Value::F64(2.5),
            )]),
        )]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &payload).unwrap();
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();

        // SAT[10] = 1 - 2.5/10 = 0.75
        assert!((spirit[10] - 0.75).abs() < 1e-3, "SAT[10] = {}", spirit[10]);
    }

    #[test]
    fn project_45d_high_coherence_lifts_witness_stability() {
        // CHIT[4] = body_coh × mind_coh × 2.0
        // body=mind=0.8 → 0.8×0.8×2 = 1.28 → clamped 1.0
        let payload = empty_payload();
        let body = [0.8_f32; 5];
        let mind = [0.8_f32; 15];
        let spirit = project_outer_spirit_45d(&payload, body, mind, [0.5; 45]).unwrap();
        assert!((spirit[19] - 1.0).abs() < 1e-3, "CHIT[4] = {}", spirit[19]);
    }

    // ── closure batch tests — SAT[1,5,7] + ANANDA[7] ──

    #[test]
    fn project_45d_expr_window_drives_expression_cluster() {
        use rmpv::Value;
        let bytes = {
            let map = Value::Map(vec![
                (
                    Value::String("expr_window".into()),
                    Value::Map(vec![
                        (Value::String("variety".into()), Value::F64(0.50)),
                        (Value::String("volume".into()), Value::F64(0.40)),
                        (Value::String("sovereignty".into()), Value::F64(0.72)),
                        (Value::String("image_rate".into()), Value::F64(0.30)),
                        (Value::String("sound_rate".into()), Value::F64(0.10)),
                    ]),
                ),
                (
                    Value::String("outer_spirit_self_change".into()),
                    Value::F64(0.18),
                ),
            ]);
            let mut b = Vec::new();
            rmpv::encode::write_value(&mut b, &map).unwrap();
            b
        };
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();
        // SAT[0] world_recognition = self_change = 0.18
        assert!((spirit[0] - 0.18).abs() < 1e-4, "SAT[0]={}", spirit[0]);
        // SAT[1] expressive_authenticity = 0.5·(variety+volume) = 0.45
        assert!((spirit[1] - 0.45).abs() < 1e-4, "SAT[1]={}", spirit[1]);
        // SAT[2] action_sovereignty = sovereignty = 0.72
        assert!((spirit[2] - 0.72).abs() < 1e-4, "SAT[2]={}", spirit[2]);
        // SAT[12] distinctive_voice = variety = 0.50
        assert!((spirit[12] - 0.50).abs() < 1e-4, "SAT[12]={}", spirit[12]);
        // ANANDA[2] creative_impact = 0.5·(image+sound) = 0.20
        assert!((spirit[32] - 0.20).abs() < 1e-4, "ANANDA[2]={}", spirit[32]);
        // ANANDA[4] aesthetic_quality = volume = 0.40
        assert!((spirit[34] - 0.40).abs() < 1e-4, "ANANDA[4]={}", spirit[34]);
    }

    #[test]
    fn project_45d_sat5_genesis_record_exists_drives_origin_anchoring() {
        use rmpv::Value;
        // RE-GROUNDED: SAT[5] = 0.5·genesis_present
        //   + 0.3·(total_blocks/500) + 0.2·(1 - anchor_age/24h).
        // Empty source → all three 0 → SAT[5] = 0.0.
        let no_key = {
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &Value::Map(vec![])).unwrap();
            bytes
        };
        let spirit =
            project_outer_spirit_45d(&no_key, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();
        assert_eq!(spirit[5], 0.0, "SAT[5] empty = 0.0");

        // genesis_present only (no timechain stats) → 0.5·1 = 0.5.
        let yes = {
            let mut bytes = Vec::new();
            rmpv::encode::write_value(
                &mut bytes,
                &Value::Map(vec![(
                    Value::String("genesis_record_exists".into()),
                    Value::Boolean(true),
                )]),
            )
            .unwrap();
            bytes
        };
        let spirit2 =
            project_outer_spirit_45d(&yes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();
        assert!(
            (spirit2[5] - 0.5).abs() < 1e-4,
            "SAT[5] genesis-only = 0.5, got {}",
            spirit2[5]
        );

        // Fully anchored: genesis + 500-block chain + just-anchored (age 0)
        //   → 0.5 + 0.3 + 0.2 = 1.0.
        let full = {
            let mut bytes = Vec::new();
            rmpv::encode::write_value(
                &mut bytes,
                &Value::Map(vec![
                    (
                        Value::String("genesis_record_exists".into()),
                        Value::Boolean(true),
                    ),
                    (
                        Value::String("timechain_genesis_stats".into()),
                        Value::Map(vec![
                            (Value::String("total_blocks".into()), Value::F64(500.0)),
                            (Value::String("recent_anchor_age_s".into()), Value::F64(0.0)),
                        ]),
                    ),
                ]),
            )
            .unwrap();
            bytes
        };
        let spirit3 =
            project_outer_spirit_45d(&full, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();
        assert!(
            (spirit3[5] - 1.0).abs() < 1e-4,
            "SAT[5] fully anchored = 1.0, got {}",
            spirit3[5]
        );
    }

    #[test]
    fn project_45d_sat7_world_footprint_weighted_log_sum() {
        // Empty source → ALL streams 0 → score_sum=0 → SAT[7]=0.0.
        let empty = empty_payload();
        let spirit =
            project_outer_spirit_45d(&empty, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();
        assert_eq!(spirit[7], 0.0, "SAT[7] empty = 0.0");

        // Saturated: 500 of each stream → score_sum = log1p(500) * 1.0 = target_log
        // → SAT[7] = 1.0 (saturated).
        use rmpv::Value;
        let agency = Value::Map(vec![(
            Value::String("total_actions".into()),
            Value::F64(500.0),
        )]);
        let solana_stats = Value::Map(vec![(Value::String("tx_count".into()), Value::F64(500.0))]);
        let mem = Value::Map(vec![(
            Value::String("persistent_count".into()),
            Value::F64(500.0),
        )]);
        let wf_extra = Value::Map(vec![
            (
                Value::String("arweave_inscriptions".into()),
                Value::F64(500.0),
            ),
            (Value::String("meditation_memos".into()), Value::F64(500.0)),
        ]);
        let pairs = vec![
            (Value::String("agency_stats".into()), agency),
            (Value::String("solana_stats".into()), solana_stats),
            (Value::String("memory_status".into()), mem),
            (
                Value::String("world_footprint_extra_counts".into()),
                wf_extra,
            ),
            (Value::String("art_count_500".into()), Value::F64(250.0)),
            (Value::String("audio_count_500".into()), Value::F64(250.0)),
        ];
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &Value::Map(pairs)).unwrap();
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();
        assert!(
            (spirit[7] - 1.0).abs() < 1e-4,
            "SAT[7] saturated = 1.0, got {}",
            spirit[7]
        );
    }

    #[test]
    fn project_45d_ananda7_capability_growth_multi_factor() {
        use rmpv::Value;
        let meta = Value::Map(vec![
            (Value::String("composition_level".into()), Value::F64(3.0)),
            (
                Value::String("composition_level_24h_ago".into()),
                Value::F64(2.5),
            ),
            (
                Value::String("primitives_grounded_delta_24h".into()),
                Value::F64(6.0),
            ),
        ]);
        let vocab = Value::Map(vec![(
            Value::String("producible_delta_24h".into()),
            Value::F64(20.0),
        )]);
        let reflex = Value::Map(vec![(
            Value::String("distinct_fired_24h".into()),
            Value::F64(5.0),
        )]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(
            &mut bytes,
            &Value::Map(vec![
                (Value::String("meta_cgn_stats".into()), meta),
                (Value::String("vocab_stats".into()), vocab),
                (Value::String("reflex_stats".into()), reflex),
            ]),
        )
        .unwrap();
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], [0.5; 45]).unwrap();
        // 0.30*0.5 + 0.25*1 + 0.25*1 + 0.20*1 = 0.85
        assert!((spirit[37] - 0.85).abs() < 1e-3, "ANANDA[7]={}", spirit[37]);
    }

    #[test]
    fn project_45d_malformed_envelope_returns_fallback() {
        // Top-level msgpack value that is NOT a map → fallback returned.
        use rmpv::Value;
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &Value::Integer(42.into())).unwrap();
        let mut fallback = [0.0_f32; 45];
        for (i, v) in fallback.iter_mut().enumerate() {
            *v = i as f32 / 45.0;
        }
        let spirit =
            project_outer_spirit_45d(&bytes, [0.5_f32; 5], [0.5_f32; 15], fallback).unwrap();
        for i in 0..45 {
            assert!((spirit[i] - fallback[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn spirit_state_payload_contains_full_45d_unmasked() {
        let spirit = make_distinct_45d();
        let bytes = encode_spirit_state_payload(&spirit);
        use rmpv::Value;
        let v: Value = bytes;
        if let Value::Map(items) = v {
            for (k, val) in items {
                if let Value::String(s) = k {
                    if s.as_str() == Some("values") {
                        if let Value::Array(arr) = val {
                            assert_eq!(arr.len(), 45, "SPIRIT_STATE must have all 45 dims");
                            if let Value::F64(f) = arr[0] {
                                assert!(
                                    (f - 0.5).abs() < 1e-6,
                                    "observer dim [0] in SPIRIT_STATE should be unmasked"
                                );
                            }
                            return;
                        }
                    }
                }
            }
        }
        panic!("values field missing or wrong shape");
    }

    #[test]
    fn spirit_state_src_is_outer() {
        let spirit = [0.0_f32; 45];
        let bytes = encode_spirit_state_payload(&spirit);
        use rmpv::Value;
        let v: Value = bytes;
        if let Value::Map(items) = v {
            for (k, val) in items {
                if let Value::String(s) = k {
                    if s.as_str() == Some("src") {
                        assert_eq!(val, Value::String("outer".into()));
                        return;
                    }
                }
            }
        }
        panic!("src field missing");
    }

    #[test]
    fn filter_down_payload_field_shapes() {
        use rmpv::Value;
        let body: Vec<f32> = vec![1.1, 0.9, 1.0, 1.2, 0.8];
        let mind: Vec<f32> = (0..15).map(|i| 1.0 + (i as f32 - 7.0) * 0.02).collect();
        let content: Vec<f32> = (0..40).map(|i| 1.0 + (i as f32 - 20.0) * 0.005).collect();
        let v = encode_outer_spirit_filter_down_payload(&body, &mind, &content);
        let multipliers = if let Value::Map(items) = v {
            items.into_iter().find_map(|(k, val)| match k {
                Value::String(s) if s.as_str() == Some("multipliers") => Some(val),
                _ => None,
            })
        } else {
            None
        }
        .expect("multipliers field");
        let m = if let Value::Map(m) = multipliers {
            m
        } else {
            panic!("multipliers not a map")
        };
        let field_len = |name: &str| -> usize {
            m.iter()
                .find_map(|(k, val)| match (k, val) {
                    (Value::String(s), Value::Array(a)) if s.as_str() == Some(name) => {
                        Some(a.len())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{name} missing"))
        };
        assert_eq!(field_len("outer_body"), 5);
        assert_eq!(field_len("outer_mind"), 15);
        assert_eq!(
            field_len("outer_spirit_content"),
            40,
            "content MUST be 40D per G8"
        );
    }

    #[test]
    fn slot_write_45d_round_trip() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("outer_spirit_45d.bin");
        let mut slot = Slot::create(&path, OUTER_SPIRIT_45D_SCHEMA_VERSION as u32, 180).unwrap();
        let spirit = [0.1_f32; 45];
        let bytes = encode_floats::<45>(&spirit);
        slot.write(&bytes).unwrap();
        let read = slot.read().unwrap();
        assert_eq!(read, bytes);
    }

    #[test]
    fn decode_unified_outer_spirit_content_extracts_40d() {
        use rmpv::Value;
        let mults_arr: Vec<Value> = (0..40).map(|i| Value::F64(0.3 + i as f64 * 0.05)).collect();
        let payload = Value::Map(vec![(
            Value::String("multipliers".into()),
            Value::Map(vec![(
                Value::String("outer_spirit_content".into()),
                Value::Array(mults_arr),
            )]),
        )]);
        let mults = decode_unified_outer_spirit_content(&payload).unwrap();
        assert_eq!(mults.len(), 40);
    }

    #[test]
    fn decode_unified_outer_spirit_errors_on_wrong_dim() {
        use rmpv::Value;
        let mults_arr: Vec<Value> = (0..39).map(|_| Value::F64(1.0)).collect();
        let payload = Value::Map(vec![(
            Value::String("multipliers".into()),
            Value::Map(vec![(
                Value::String("outer_spirit_content".into()),
                Value::Array(mults_arr),
            )]),
        )]);
        assert!(decode_unified_outer_spirit_content(&payload).is_err());
    }

    #[test]
    fn content_hash_gates_redundant_spirit_writes() {
        let mut gate = ContentGate::new();
        let spirit = [0.1_f32; 45];
        let bytes = encode_floats::<45>(&spirit);
        assert!(gate.should_write(&bytes));
        assert!(!gate.should_write(&bytes));
        assert_eq!(gate.write_count(), 1);
    }

    #[test]
    fn stale_threshold_is_3x_cadence() {
        // outer_spirit cadence 5s × 3 = 15s
        assert_eq!(outer_spirit_stale_threshold_s(), 15.0);
    }

    #[test]
    fn cadence_constants_match_spec() {
        // Sensor sidecar source-refresh cadence (stale threshold source).
        // spirit-fastest: 5s = strict 1:3:9 (spirit 5 / mind 15 / body 45).
        assert_eq!(OUTER_SPIRIT_TICK_BASE_S, 5.0);
        // Bus publish throttle (Schumann spirit ≈ 5s) — now mirrors TICK_BASE.
        assert_eq!(OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S, 5.0);
    }

    #[test]
    fn schumann_spirit_period_is_canonical() {
        // Daemon ticks at SCHUMANN_SPIRIT_HZ (70.47 Hz, ~14.2ms) per
        // post-A.S8 cadence migration. Verifies SchumannGenerator
        // wired to the correct role.
        let g = SchumannGenerator::new(SchumannRole::Spirit, tokio::time::Instant::now());
        let period_ns = g.period_ns();
        // Spirit period: 1/70.47s ≈ 14_190_435 ns ± 1
        assert!(
            (period_ns as i64 - 14_190_435).abs() <= 1,
            "spirit period_ns = {period_ns}, expected 14190435 ± 1"
        );
    }

    #[test]
    fn safe_clamp_handles_nan() {
        assert_eq!(safe_clamp(f64::NAN), 0.5);
        assert_eq!(safe_clamp(2.0), 1.0);
        assert_eq!(safe_clamp(-1.0), 0.0);
        assert_eq!(safe_clamp(0.5), 0.5);
    }

    #[test]
    fn project_45d_distinct_dim_values_under_realistic_input() {
        // Closes the GAP-CS6-001 stub regression: under realistic input,
        // the 45D output must contain MANY distinct values (the stub
        // produced exactly 4 distinct values across 45 dims).
        use rmpv::Value;
        let payload = Value::Map(vec![
            (
                Value::String("agency_stats".into()),
                Value::Map(vec![
                    (
                        Value::String("total_actions".into()),
                        Value::Integer(50.into()),
                    ),
                    (
                        Value::String("failed_actions".into()),
                        Value::Integer(7.into()),
                    ),
                    (
                        Value::String("actions_this_hour".into()),
                        Value::Integer(8.into()),
                    ),
                    (
                        Value::String("threats_detected".into()),
                        Value::Integer(3.into()),
                    ),
                    (Value::String("rejections".into()), Value::Integer(2.into())),
                    (Value::String("sovereignty_ratio".into()), Value::F64(0.6)),
                ]),
            ),
            (
                Value::String("assessment_stats".into()),
                Value::Map(vec![
                    (Value::String("average_score".into()), Value::F64(0.65)),
                    (Value::String("trend".into()), Value::F64(0.03)),
                ]),
            ),
            (Value::String("uptime_seconds".into()), Value::F64(7200.0)),
            (
                Value::String("art_count_500".into()),
                Value::Integer(2.into()),
            ),
            (
                Value::String("audio_count_500".into()),
                Value::Integer(1.into()),
            ),
        ]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &payload).unwrap();
        let body = [0.55_f32, 0.45, 0.5, 0.4, 0.65];
        let mind = [0.5_f32; 15];
        let spirit = project_outer_spirit_45d(&bytes, body, mind, [0.5; 45]).unwrap();

        // Count distinct values rounded to 3 decimals
        use std::collections::HashSet;
        let distinct: HashSet<i32> = spirit.iter().map(|v| (v * 1000.0) as i32).collect();
        assert!(
            distinct.len() >= 10,
            "Expected ≥10 distinct dim values under realistic input, got {} ({:?})",
            distinct.len(),
            spirit,
        );
    }
}
