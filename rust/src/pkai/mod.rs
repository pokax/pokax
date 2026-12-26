//! `pokax` glue over the standalone pure-Rust `pkai` protocol crate (`crates/pkai`).
//!
//! Re-exports all `pkai` types/codecs/adapters/I/O and provides `pokax`-specific
//! `Tracker` + `Dex` bridge helpers (`feed_showdown_to_tracker`, Rayon `ReplayLoader`).

pub mod replay_loader;

pub use pkai::codec::singles_63::{
    decode_preview_action as decode_singles_preview_action, is_canonical_preview_60,
    order_to_preview_index, preview_index_to_order, ACT_GIMMICK_MOVE_BASE as ACT_MEGA_MOVE_BASE,
    ACT_MOVE_BASE, ACT_NOOP, ACT_STRUGGLE, ACT_SWITCH_BASE, BATTLE_ACTION_DIM, PREVIEW_ACTION_DIM,
};
pub use pkai::*;
pub use replay_loader::{load_replay_files_parallel, replay_events_to_samples, ReplaySample};

use crate::dex::Dex;
use crate::tracker::Tracker;

/// Zero-JSON-roundtrip glue feeding `pkai::ShowdownAdapter` output directly into `pokax::tracker::Tracker`.
pub fn feed_showdown_to_tracker(
    adapter: &mut ShowdownAdapter,
    tracker: &mut Tracker,
    dex: &Dex,
    log_lines: &[String],
    request_json: Option<&str>,
) -> std::result::Result<ActionCandidate, String> {
    let events = adapter
        .parse_protocol(log_lines, request_json)
        .map_err(|e| e.to_string())?;
    let mut last_cand = tracker.action_candidate();
    for ev in &events {
        last_cand = tracker.update(ev, dex);
    }
    Ok(last_cand)
}
