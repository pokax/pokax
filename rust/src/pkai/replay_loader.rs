//! Rayon-parallel `.pkai.jsonl(.zst|.gz)` replay loader for `pokax`
//! (modeled after Mortal's `libriichi/src/dataset/gameplay.rs`).
//!
//! Consumes pure `pkai::read_events_file` and pairs each actionable `Request` with its
//! following private `Choice` event to produce exact `(decision_obs, chosen_action_index)`
//! trajectories for Behavioral Cloning & Offline RL.

use std::path::Path;

use rayon::prelude::*;

use crate::dex::Dex;
use crate::encode::{encode_tracker, EncodedObs};
use crate::tracker::Tracker;
use pkai::codec::singles_63;
use pkai::{read_events_file, GimmickRule, PkAIAction, PkAIEvent};

/// Decoded single-viewer trajectory replayed purely in Rust from a `.pkai.jsonl(.zst|.gz)` file.
#[derive(Clone, Debug)]
pub struct ReplaySample {
    pub viewer_side: u8,
    pub winner: Option<u8>,
    pub total_events: usize,
    pub decision_obs: Vec<EncodedObs>,
    /// Ground-truth quantized action index paired 1:1 with `decision_obs` (populated from `Choice` events).
    /// `-1` if no `Choice` event followed (e.g. truncated log).
    pub chosen_actions: Vec<i32>,
}

fn action_to_index(action: &PkAIAction, rule: GimmickRule) -> i32 {
    match action {
        PkAIAction::TeamSelect { order } => {
            let raw: Vec<u8> = order.iter().map(|m| m.as_u8()).collect();
            singles_63::order_to_preview_index(&raw)
                .map(|x| x as i32)
                .unwrap_or(-1)
        }
        other => singles_63::encode_battle_action(other, rule)
            .map(|x| x as i32)
            .unwrap_or(-1),
    }
}

/// Replay a sequence of `PkAIEvent`s for `viewer_side` purely in Rust and extract paired
/// `(decision_obs, chosen_actions)` samples (cf. Mortal's `GameplayLoader::load_events`).
pub fn replay_events_to_samples(events: &[PkAIEvent], viewer_side: u8, dex: &Dex) -> ReplaySample {
    let mut tracker = Tracker::new(viewer_side as usize);
    let mut decision_obs = Vec::new();
    let mut chosen_actions = Vec::new();
    let mut winner = None;
    let mut awaiting_choice = false;

    for ev in events {
        if let PkAIEvent::Choice { actor, action } = ev {
            if actor.as_u8() == viewer_side && awaiting_choice {
                if let Some(last) = chosen_actions.last_mut() {
                    *last = action_to_index(action, tracker.ruleset.gimmick);
                }
                awaiting_choice = false;
            }
            continue;
        }
        let cand = tracker.update(ev, dex);
        if let PkAIEvent::EndBattle { winner: w, .. } = ev {
            winner = w.map(|s| s.as_u8());
        }
        if matches!(ev, PkAIEvent::Request { actor, .. } if actor.as_u8() == viewer_side)
            && cand.can_act()
        {
            decision_obs.push(encode_tracker(&tracker, dex));
            chosen_actions.push(-1);
            awaiting_choice = true;
        }
    }

    ReplaySample {
        viewer_side,
        winner,
        total_events: events.len(),
        decision_obs,
        chosen_actions,
    }
}

/// Rayon-parallel loader over many `.pkai.jsonl` / `.zst` / `.gz` archive files (no Python GIL!).
pub fn load_replay_files_parallel(
    paths: &[String],
    viewer_side: u8,
    dex: &Dex,
) -> std::result::Result<Vec<ReplaySample>, String> {
    paths
        .par_iter()
        .map(|p| {
            let events = read_events_file(Path::new(p)).map_err(|e| e.to_string())?;
            Ok(replay_events_to_samples(&events, viewer_side, dex))
        })
        .collect()
}
