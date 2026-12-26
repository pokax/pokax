//! `pokax` glue over the standalone pure-Rust `pkai` protocol crate (`crates/pkai`).
//!
//! Re-exports all `pkai` types/codecs/adapters/I/O and provides `pokax`-specific
//! `Tracker` + `Dex` bridge helpers (`feed_showdown_to_tracker`, Rayon `ReplayLoader`).

pub mod replay_loader;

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
) -> Result<ActionCandidate, String> {
    let events = adapter.parse_protocol(log_lines, request_json)?;
    let mut last_cand = tracker.action_candidate();
    for ev in &events {
        last_cand = tracker.update(ev, dex);
    }
    Ok(last_cand)
}
