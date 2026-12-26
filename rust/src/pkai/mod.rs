//! PkAI v2.0 Rust multi-mode & multi-ruleset protocol subsystem
//! (modeled after Equim-chan/Mortal's `libriichi/src/mjai`).

pub mod codec;
pub mod event;
pub mod io;
pub mod ps_adapter;

pub use codec::{
    decode_singles_battle_action, decode_singles_battle_action_with_gimmick,
    decode_singles_preview_action, encode_singles_battle_action, is_canonical_preview_60,
    order_to_preview_index, pkai_to_showdown_choice, preview_index_to_order,
};
pub use event::{
    filter_event_for_viewer, filter_event_for_viewer_with_ruleset, public_hp_fraction,
    public_hp_fraction_for_ruleset, validate_viewer_isolation, ActionCandidate, EventExt,
    EventWithCanAct, GimmickChoice, ItemState, Metadata, Phase, PkAIAction, PkAIEvent, PreviewMon,
    SlotRequest, TargetRef, TargetSlot, Viewer, ACT_MEGA_MOVE_BASE, ACT_MOVE_BASE, ACT_NOOP,
    ACT_STRUGGLE, ACT_SWITCH_BASE, BATTLE_ACTION_DIM, PKAI_VERSION, PREVIEW_ACTION_DIM,
};
pub use io::{
    load_replay_files_parallel, read_events_file, replay_events_to_samples, write_events_file,
    ReplaySample,
};
pub use ps_adapter::ShowdownAdapter;
