//! Native Rust `.pkai.jsonl`, `.pkai.jsonl.zst`, and `.pkai.jsonl.gz` I/O +
//! Rayon-parallel `ReplayLoader` (modeled after Mortal's `libriichi/src/dataset/gameplay.rs`).

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use rayon::prelude::*;

use crate::dex::Dex;
use crate::encode::{encode_tracker, EncodedObs};
use crate::pkai::{EventExt, PkAIEvent};
use crate::tracker::Tracker;

/// Write typed `PkAIEvent`s to `.pkai.jsonl`, `.pkai.jsonl.zst`, or `.pkai.jsonl.gz` natively in Rust.
pub fn write_events_file(path: &Path, events: &[PkAIEvent]) -> Result<usize, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file =
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let write_all = |mut w: Box<dyn Write>| -> Result<usize, String> {
        for ev in events {
            serde_json::to_writer(&mut w, ev).map_err(|e| format!("serialize error: {e}"))?;
            w.write_all(b"\n").map_err(|e| format!("write error: {e}"))?;
        }
        w.flush().map_err(|e| format!("flush error: {e}"))?;
        Ok(events.len())
    };

    match ext {
        "zst" => {
            let enc = zstd::stream::write::Encoder::new(file, 3)
                .map_err(|e| format!("zstd encoder init failed: {e}"))?
                .auto_finish();
            write_all(Box::new(BufWriter::new(enc)))
        }
        "gz" => {
            let enc = GzEncoder::new(file, Compression::fast());
            write_all(Box::new(BufWriter::new(enc)))
        }
        _ => write_all(Box::new(BufWriter::new(file))),
    }
}

/// Read and strictly validate `PkAIEvent`s from `.pkai.jsonl`, `.pkai.jsonl.zst`, or `.pkai.jsonl.gz`.
pub fn read_events_file(path: &Path) -> Result<Vec<PkAIEvent>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let reader: Box<dyn BufRead> = match ext {
        "zst" => {
            let dec = zstd::stream::read::Decoder::new(file)
                .map_err(|e| format!("zstd decoder init failed: {e}"))?;
            Box::new(BufReader::new(dec))
        }
        "gz" => Box::new(BufReader::new(GzDecoder::new(file))),
        _ => Box::new(BufReader::new(file)),
    };

    let mut events = Vec::new();
    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("read error at line {}: {e}", line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ext_ev: EventExt = serde_json::from_str(trimmed)
            .map_err(|e| format!("PkAI parse error at {}:{}: {e}", path.display(), line_no + 1))?;
        events.push(ext_ev.event);
    }
    Ok(events)
}

/// Decoded single-viewer trajectory replayed purely in Rust from a `.pkai.jsonl(.zst|.gz)` file.
#[derive(Clone, Debug)]
pub struct ReplaySample {
    pub viewer_side: u8,
    pub winner: Option<u8>,
    pub total_events: usize,
    pub decision_obs: Vec<EncodedObs>,
}

/// Replay a sequence of `PkAIEvent`s for `viewer_side` purely in Rust and extract encoded observations
/// at every actionable decision point (cf. Mortal's `GameplayLoader::load_events`).
pub fn replay_events_to_samples(
    events: &[PkAIEvent],
    viewer_side: u8,
    dex: &Dex,
) -> ReplaySample {
    let mut tracker = Tracker::new(viewer_side as usize);
    let mut decision_obs = Vec::new();
    let mut winner = None;

    for ev in events {
        let cand = tracker.update(ev, dex);
        if let PkAIEvent::EndBattle { winner: w, .. } = ev {
            winner = *w;
        }
        if matches!(ev, PkAIEvent::Request { actor, .. } if *actor == viewer_side) && cand.can_act()
        {
            decision_obs.push(encode_tracker(&tracker, dex));
        }
    }

    ReplaySample {
        viewer_side,
        winner,
        total_events: events.len(),
        decision_obs,
    }
}

/// Rayon-parallel loader over many `.pkai.jsonl` / `.zst` / `.gz` archive files (no Python GIL!).
pub fn load_replay_files_parallel(
    paths: &[String],
    viewer_side: u8,
    dex: &Dex,
) -> Result<Vec<ReplaySample>, String> {
    paths
        .par_iter()
        .map(|p| {
            let events = read_events_file(Path::new(p))?;
            Ok(replay_events_to_samples(&events, viewer_side, dex))
        })
        .collect()
}
