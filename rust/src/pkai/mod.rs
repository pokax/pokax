//! PkAI v1.0 Rust protocol subsystem (modeled after Equim-chan/Mortal's `libriichi/src/mjai`).
//!
//! Single source of truth for:
//! - Strongly-typed, deserialization-bound-checked `PkAIEvent` / `PkAIAction` / `EventExt`
//! - `ActionCandidate` legality bitmasks & strict validation
//! - Quantized `singles_63` codecs & Showdown choice formatting
//! - Native Rust `ShowdownAdapter` (zero Python JSON round-trips)
//! - Native Rust `.pkai.jsonl` / `.zst` / `.gz` I/O and Rayon parallel `ReplayLoader`

pub mod codec;
pub mod event;
pub mod io;
pub mod ps_adapter;

pub use codec::{
    decode_singles_battle_action, decode_singles_preview_action, encode_singles_battle_action,
    is_canonical_preview_60, order_to_preview_index, pkai_to_showdown_choice,
    preview_index_to_order,
};
pub use event::{
    filter_event_for_viewer, public_hp_fraction, validate_viewer_isolation, ActionCandidate,
    EventExt, EventWithCanAct, Metadata, Phase, PkAIAction, PkAIEvent, PreviewMon, TargetSlot,
    Viewer, ACT_MEGA_MOVE_BASE, ACT_MOVE_BASE, ACT_NOOP, ACT_STRUGGLE, ACT_SWITCH_BASE,
    BATTLE_ACTION_DIM, PKAI_VERSION, PREVIEW_ACTION_DIM,
};
pub use io::{
    load_replay_files_parallel, read_events_file, replay_events_to_samples, write_events_file,
    ReplaySample,
};
pub use ps_adapter::ShowdownAdapter;
