//! Core 6-choose-3 Singles (and future 6-choose-4 Doubles-ready) battle engine.
//!
//! Cleanly layered into focused submodules:
//! - `turn`: phase resolution, turn queue, speed/priority sorting, event-loop updates
//! - `switch`: switching, entry hazards, switch-in/out abilities, Mega Evolution, weather/terrain
//! - `moves`: move execution pipeline, status checks, accuracy, immunities, hits, recoil, pivots
//! - `status_moves`: non-targeted and targeted status move handlers
//! - `damage`: damage calculation, type effectiveness, hit triggers, secondaries, boosts, status
//! - `items`: berries, herbs, terrain seeds, and reactive item triggers
//! - `residual`: end-of-turn residual phase in exact Pokémon Showdown priority order

pub(crate) mod damage;
mod items;
mod official;
pub use official::MatchClock;
mod moves;
mod residual;
mod status_moves;
mod switch;
mod turn;

use std::sync::Arc;

use crate::dex::{Dex, TeamSet, TypeId};
use crate::dispatch::{restrictions, AbilityRule, ItemRule};
use crate::pkai::{
    codec::singles_63, filter_event_for_viewer, pkai_to_showdown_choice, preview_index_to_order,
    BoostStage, MajorStatus, MonId, Phase, PkAIAction, PkAIEvent, PokeType, Side, Slot,
    SlotRequest, StatStage, Viewer, ACT_MEGA_MOVE_BASE, ACT_MOVE_BASE, ACT_NOOP, ACT_STRUGGLE,
    ACT_SWITCH_BASE, BATTLE_ACTION_DIM, PKAI_VERSION, PREVIEW_ACTION_DIM,
};
use crate::rng::Rng;
use crate::ruleset::RulesetConfig;
use crate::state::{BattleState, FieldState, PokemonState, SideState, Terrain, Weather};
use crate::tracker::Tracker;

/// Controls whether `BattleEngine` records full 4-viewer `PkAIEvent` buffers or runs
/// zero-buffer headless mode for high-throughput RL rollouts (`VecEngine`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmitMode {
    /// Emit viewer-filtered events to all 4 buffers (`p1, p2, spectator, omniscient`) and optional `full_log`.
    Full,
    /// Headless RL mode: directly update player `trackers[0..2]` with zero event buffering or spectator clones.
    Headless,
    /// Simulate mechanics only. Trackers and observations are stale in this mode.
    /// Set before reset and keep fixed for the whole battle. Use legal_*_mask for decisions.
    OutcomeOnly,
}

#[inline]
pub(super) fn pk_side(side: usize) -> Side {
    if side == 0 {
        Side::P1
    } else {
        Side::P2
    }
}

#[inline]
pub(super) fn pk_mon(mon_id: u8) -> MonId {
    MonId::new(mon_id.min(5)).unwrap_or_default()
}

#[inline]
pub(super) fn pk_boosts(arr: [i8; 7]) -> [BoostStage; 7] {
    [
        BoostStage::clamped(arr[0]),
        BoostStage::clamped(arr[1]),
        BoostStage::clamped(arr[2]),
        BoostStage::clamped(arr[3]),
        BoostStage::clamped(arr[4]),
        BoostStage::clamped(arr[5]),
        BoostStage::clamped(arr[6]),
    ]
}

#[inline]
pub(super) fn pk_status_opt(st: &str) -> Option<MajorStatus> {
    MajorStatus::parse_opt(st).ok().flatten()
}

#[inline]
pub(super) fn pk_status(st: &str) -> MajorStatus {
    pk_status_opt(st).unwrap_or(MajorStatus::Brn)
}

#[inline]
pub(super) fn pk_weather(w: Weather) -> crate::pkai::Weather {
    match w {
        Weather::None => crate::pkai::Weather::None,
        Weather::Sun => crate::pkai::Weather::Sun,
        Weather::Rain => crate::pkai::Weather::Rain,
        Weather::Sand => crate::pkai::Weather::Sand,
        Weather::Snow => crate::pkai::Weather::Snow,
    }
}

#[inline]
pub(super) fn pk_terrain(t: Terrain) -> crate::pkai::Terrain {
    match t {
        Terrain::None => crate::pkai::Terrain::None,
        Terrain::Electric => crate::pkai::Terrain::Electric,
        Terrain::Grassy => crate::pkai::Terrain::Grassy,
        Terrain::Misty => crate::pkai::Terrain::Misty,
        Terrain::Psychic => crate::pkai::Terrain::Psychic,
    }
}

#[inline]
pub(super) fn pk_stat(idx: usize) -> StatStage {
    match idx {
        0 => StatStage::Atk,
        1 => StatStage::Def,
        2 => StatStage::Spa,
        3 => StatStage::Spd,
        4 => StatStage::Spe,
        5 => StatStage::Acc,
        _ => StatStage::Eva,
    }
}

#[inline]
pub(super) fn pk_type(t: TypeId) -> PokeType {
    PokeType::from_showdown_id(t.as_str()).unwrap_or(PokeType::Normal)
}

/// Exact Showdown `Pokemon.getMoveTargets` `pressureTargets` rule:
/// `mustpressure` moves (`Spikes`, `Stealth Rock`, `Toxic Spikes`, `Imprison`, `Snatch`)
/// always trigger `Pressure` against opposing active Pokémon; other moves trigger `Pressure`
/// only when their target class includes opposing Pokémon (`all` / foe-targeting classes).
#[inline]
pub(crate) fn move_triggers_pressure(move_id: &str, target: &str) -> bool {
    matches!(
        move_id,
        "spikes" | "stealthrock" | "toxicspikes" | "imprison" | "snatch"
    ) || matches!(
        target,
        "normal" | "any" | "randomNormal" | "scripted" | "allAdjacent" | "allAdjacentFoes" | "all"
    )
}

/// Exact Showdown 4096-scale pokeround (`Battle.modify`).
#[inline]
pub fn poke_round_4096(value: u32, modifier_4096: u32) -> u32 {
    ((value as u64 * modifier_4096 as u64 + 2047) / 4096) as u32
}

/// Exact Showdown 4096-scale modifier chaining (`Battle.chain`).
#[inline]
pub fn chain_mod(prev: u32, next: u32) -> u32 {
    ((prev as u64 * next as u64 + 2048) >> 12) as u32
}

#[inline]
pub fn modify_frac(value: u32, num: u32, den: u32) -> u32 {
    let modifier = (num as u64 * 4096 / den as u64) as u32;
    poke_round_4096(value, modifier)
}

#[inline]
pub(super) fn apply_boost(stat: u32, stage: i8) -> u32 {
    let s = stage.clamp(-6, 6);
    if s >= 0 {
        stat * (2 + s as u32) / 2
    } else {
        stat * 2 / (2 + (-s) as u32)
    }
}

/// The regular engine supports both full logs and incremental player observations.
pub type BattleEngine = BattleCore<2>;
/// Small state-only engine for independent rollouts. No player tracker storage.
pub type OutcomeEngine = BattleCore<0>;

#[derive(Clone)]
pub struct BattleCore<const TRACKERS: usize> {
    pub dex: Arc<Dex>,
    pub config: RulesetConfig,
    clock: Option<Box<MatchClock>>,
    pub state: BattleState,
    pub rng: Rng,
    pub emit_mode: EmitMode,
    /// Per-viewer incremental `PkAIEvent` buffers (`[p1, p2, spectator, omniscient]`).
    pub event_bufs: [Vec<PkAIEvent>; 4],
    /// Built-in player trackers synchronized automatically with `event_bufs[0..2]` (or directly in `Headless`).
    pub trackers: [Tracker; TRACKERS],
    /// Full omniscient PkAI log for replay archiving (optional, enabled via `record_log`).
    pub record_log: bool,
    pub full_log: Vec<PkAIEvent>,
    /// Queued remaining turn actions suspended during a mid-turn pivot (`U-turn`, `Volt Switch`,
    /// `Flip Turn`, `Parting Shot`, `Eject Button`) until replacement switches in.
    pub(super) pending_queue: Vec<QueuedAction>,
    pub(super) mid_turn_pivot: bool,
    /// True while `execute_action_queue` still has unexecuted actions after the current one
    /// (mirrors Showdown `!!this.queue.peek()`, used by `Cud Chew`).
    pub(super) queue_has_more: bool,
    pub(super) pending_instruct_side: Option<usize>,
    /// Restore the next Move event's automatic PP deduction for a called or locked move.
    pub(super) pending_pp_refund: i8,
    /// A grounding hit can cancel an airborne opponent's scheduled attack.
    pub(super) cancel_queued_move: Option<(u8, u8)>,
    pub(super) round_used_this_turn: bool,
    /// Cached per-side action speed mirroring Showdown's `pokemon.speed` (updated only at
    /// `switchIn` pre-hazards, `commitChoices`, `battle.js:2444` before `move`, and `residual`).
    pub(super) cached_speed: [i32; 2],
    /// Currently queued move index per side for the active turn (used by `Encore` to check whether
    /// `queue.changeAction` must re-roll `Quick Draw` / `Quick Claw`).
    pub(super) queued_move_idx: [Option<usize>; 2],
}

/// Effective active ability ID, respecting `Gastro Acid` suppression and `Transform` `notransform` flag.
#[inline]
fn effective_ability<'a>(dex: &'a Dex, mon: &PokemonState) -> Option<&'a crate::dex::AbilityData> {
    let ab = &dex.abilities[mon.ability_idx?];
    if (mon.transformed && ab.no_transform) || (mon.gastro_acid && !ab.cant_suppress) {
        return None;
    }
    Some(ab)
}

#[inline]
pub(super) fn eff_ability_str<'a>(dex: &'a Dex, mon: &PokemonState) -> &'a str {
    effective_ability(dex, mon).map_or("", |a| a.id.as_str())
}

#[inline]
fn effective_item<'a>(
    dex: &'a Dex,
    magic_room: u8,
    mon: &PokemonState,
) -> Option<&'a crate::dex::ItemData> {
    if magic_room > 0 {
        return None;
    }
    let item = &dex.items[mon.active_item_idx()?];
    if !item.ignore_klutz
        && effective_ability(dex, mon).is_some_and(|a| a.rule == AbilityRule::Klutz)
    {
        return None;
    }
    Some(item)
}

#[inline]
pub(super) fn eff_item_str<'a>(dex: &'a Dex, magic_room: u8, mon: &PokemonState) -> &'a str {
    effective_item(dex, magic_room, mon).map_or("", |i| i.id.as_str())
}

#[derive(Clone, Copy, Debug)]
pub(super) struct QueuedAction {
    pub(super) side: usize,
    pub(super) order: u16,
    pub(super) priority: i16,
    pub(super) fractional_priority: i8,
    pub(super) speed: i32,
    pub(super) kind: QueuedKind,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum QueuedKind {
    BeforeTurnMove {
        mon_id: u8,
        /// 1 = Counter, 2 = Mirror Coat
        kind: u8,
    },
    Switch {
        to_mon: u8,
    },
    MegaEvo {
        mon_id: u8,
        target_species_idx: usize,
    },
    PriorityChargeMove {
        mon_id: u8,
        /// 1 = Focus Punch, 2 = Beak Blast, 3 = Chilly Reception
        kind: u8,
    },
    Move {
        mon_id: u8,
        move_slot: Option<u8>,
        is_struggle: bool,
    },
}

enum ActionMask<'a> {
    Preview(&'a [bool; PREVIEW_ACTION_DIM]),
    Battle(u16),
}

#[inline]
fn unpack_actions(bits: u16) -> [bool; BATTLE_ACTION_DIM] {
    std::array::from_fn(|i| bits & (1 << i) != 0)
}

/// Select a uniform legal action in codec order with exactly one policy RNG draw.
#[inline]
fn sample_action(bits: u16, rng: &mut Rng) -> usize {
    let rank = rng.random(bits.count_ones());
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // Deposit a single bit at the rank-th legal position. This build
        // already requires BMI2, so no per-action CPU detection is needed.
        // SAFETY: this branch is compiled only with the bmi2 target feature.
        unsafe { std::arch::x86_64::_pdep_u32(1 << rank, u32::from(bits)) }.trailing_zeros()
            as usize
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut remaining = bits;
        for _ in 0..rank {
            remaining &= remaining - 1;
        }
        remaining.trailing_zeros() as usize
    }
}

impl BattleCore<2> {
    pub fn new_from_teams(
        dex: Arc<Dex>,
        config: RulesetConfig,
        teams: [&str; 2],
        rng: Rng,
        record_log: bool,
    ) -> Result<Self, String> {
        let t0 = dex.parse_team(teams[0], config.level_cap)?;
        let t1 = dex.parse_team(teams[1], config.level_cap)?;
        Self::new_from_sets_with_mode(dex, config, [&t0, &t1], rng, record_log, EmitMode::Full)
    }

    pub fn new_from_sets(
        dex: Arc<Dex>,
        config: RulesetConfig,
        sets: [Vec<TeamSet>; 2],
        rng: Rng,
        record_log: bool,
    ) -> Result<Self, String> {
        Self::new_from_sets_with_mode(
            dex,
            config,
            [&sets[0], &sets[1]],
            rng,
            record_log,
            EmitMode::Full,
        )
    }

    /// Construct a zero-buffer headless `BattleEngine` directly from borrowed team slices (for `VecEngine`).
    pub fn new_headless_from_sets(
        dex: Arc<Dex>,
        config: RulesetConfig,
        sets: [&[TeamSet]; 2],
        rng: Rng,
    ) -> Result<Self, String> {
        Self::new_from_sets_with_mode(dex, config, sets, rng, false, EmitMode::Headless)
    }
}

impl<const TRACKERS: usize> BattleCore<TRACKERS> {
    /// Construct a zero-buffer headless `BattleEngine` directly from precompiled team templates.
    pub fn new_headless_from_templates(
        dex: Arc<Dex>,
        config: RulesetConfig,
        sets: [&[crate::ruleset::CompiledMonTemplate]; 2],
        mut rng: Rng,
    ) -> Result<Self, String> {
        const {
            assert!(TRACKERS == 0 || TRACKERS == 2);
        }
        let active_slots = config.shape.active_slots as usize;
        let team_cap = config.shape.team_size as usize;
        let bring = config.shape.bring_size as usize;
        let mut sides_vec = Vec::with_capacity(2);
        for side_sets in sets {
            let mut mons = Vec::with_capacity(side_sets.len().min(team_cap));
            for (i, t) in side_sets.iter().take(team_cap).enumerate() {
                mons.push(t.instantiate(i as u8, &mut rng));
            }
            if mons.len() < bring {
                return Err(format!(
                    "team has {} pokemon, need at least {bring}",
                    mons.len()
                ));
            }
            sides_vec.push(SideState::new(mons, active_slots));
        }
        let sides: [SideState; 2] = sides_vec.try_into().unwrap();
        let state = BattleState {
            phase: Phase::TeamPreview,
            sides,
            field: FieldState::default(),
            winner: None,
            end_reason: None,
            last_fainted_side: None,
        };
        let mut engine = Self {
            clock: None,
            dex,
            config,
            state,
            rng,
            emit_mode: if TRACKERS == 0 {
                EmitMode::OutcomeOnly
            } else {
                EmitMode::Headless
            },
            event_bufs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            trackers: std::array::from_fn(Tracker::new),
            record_log: false,
            full_log: Vec::new(),
            pending_queue: Vec::new(),
            mid_turn_pivot: false,
            queue_has_more: false,
            pending_instruct_side: None,
            pending_pp_refund: 0,
            cancel_queued_move: None,
            round_used_this_turn: false,
            cached_speed: [0, 0],
            queued_move_idx: [None, None],
        };
        if TRACKERS != 0 {
            engine.emit_initial_events();
        }
        Ok(engine)
    }

    /// Reset a headless `BattleEngine` in-place from precompiled team templates, reusing all
    /// `Vec` capacities (`pokemon`, `party_order`, `active`, `pending_queue`, `trackers`).
    pub fn reset_headless_in_place(
        &mut self,
        dex: &Dex,
        sets: [&[crate::ruleset::CompiledMonTemplate]; 2],
        mut rng: Rng,
    ) -> Result<(), String> {
        debug_assert_ne!(self.emit_mode, EmitMode::Full);
        let active_slots = self.config.shape.active_slots as usize;
        let team_cap = self.config.shape.team_size as usize;
        let bring = self.config.shape.bring_size as usize;
        for (side_i, side_sets) in sets.into_iter().enumerate() {
            let count = side_sets.len().min(team_cap);
            if count < bring {
                return Err(format!("team has {count} pokemon, need at least {bring}"));
            }
            let side = &mut self.state.sides[side_i];
            side.transform_snapshot = None;
            side.pokemon.clear();
            for (i, t) in side_sets.iter().take(team_cap).enumerate() {
                side.pokemon.push(t.instantiate(i as u8, &mut rng));
            }
            side.party_order.clear();
            side.active.clear();
            side.active.resize(active_slots, None);
            side.mega_used = false;
            side.stealth_rock = false;
            side.spikes = 0;
            side.toxic_spikes = 0;
            side.sticky_web = false;
            side.reflect = 0;
            side.light_screen = 0;
            side.aurora_veil = 0;
            side.tailwind = 0;
            side.safeguard = 0;
            side.wish_turns = 0;
            side.wish_hp = 0;
            side.healing_wish = false;
            side.pending_shed_tail_sub = 0;
            side.total_fainted = 0;
            side.pending_force_switch = false;
            side.quick_guard = false;
            side.wide_guard = false;
            side.revival_blessing_pending = false;
            side.pending_baton_pass = false;
            side.future_sight_turns = 0;
            side.future_sight_source_side = 0;
            side.future_sight_source_mon = 0;
        }
        self.state.phase = Phase::TeamPreview;
        self.state.field = FieldState::default();
        self.state.winner = None;
        self.state.end_reason = None;
        self.state.last_fainted_side = None;
        self.rng = rng;
        self.pending_queue.clear();
        self.mid_turn_pivot = false;
        self.queue_has_more = false;
        self.pending_instruct_side = None;
        self.pending_pp_refund = 0;
        self.cancel_queued_move = None;
        self.round_used_this_turn = false;
        self.cached_speed = [0, 0];
        self.queued_move_idx = [None, None];
        if TRACKERS != 0 && self.emit_mode == EmitMode::Headless {
            self.trackers[0].reset_headless();
            self.trackers[1].reset_headless();
            self.emit_initial_events_with_dex(dex);
        }
        Ok(())
    }

    fn new_from_sets_with_mode(
        dex: Arc<Dex>,
        config: RulesetConfig,
        sets: [&[TeamSet]; 2],
        mut rng: Rng,
        record_log: bool,
        emit_mode: EmitMode,
    ) -> Result<Self, String> {
        let active_slots = config.shape.active_slots as usize;
        let mut sides_vec = Vec::with_capacity(2);
        for side_sets in sets {
            let mut mons = Vec::with_capacity(side_sets.len());
            for (i, s) in side_sets
                .iter()
                .take(config.shape.team_size as usize)
                .enumerate()
            {
                mons.push(config.build_pokemon(i as u8, s, &dex, &mut rng)?);
            }
            if mons.len() < config.shape.bring_size as usize {
                return Err(format!(
                    "team has {} pokemon, need at least {}",
                    mons.len(),
                    config.shape.bring_size
                ));
            }
            sides_vec.push(SideState::new(mons, active_slots));
        }
        let sides: [SideState; 2] = sides_vec.try_into().unwrap();
        let state = BattleState {
            phase: Phase::TeamPreview,
            sides,
            field: FieldState::default(),
            winner: None,
            end_reason: None,
            last_fainted_side: None,
        };
        let mut engine = Self {
            clock: None,
            dex,
            config,
            state,
            rng,
            emit_mode,
            event_bufs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            trackers: std::array::from_fn(Tracker::new),
            record_log: record_log && emit_mode == EmitMode::Full,
            full_log: Vec::new(),
            pending_queue: Vec::new(),
            mid_turn_pivot: false,
            queue_has_more: false,
            pending_instruct_side: None,
            pending_pp_refund: 0,
            cancel_queued_move: None,
            round_used_this_turn: false,
            cached_speed: [0, 0],
            queued_move_idx: [None, None],
        };
        engine.emit_initial_events();
        Ok(engine)
    }

    /// Effective active ability ID, respecting `Gastro Acid` suppression and `Transform` `notransform` flag.
    #[inline]
    pub(super) fn eff_ability_rule(&self, mon: &PokemonState) -> AbilityRule {
        effective_ability(&self.dex, mon).map_or(AbilityRule::Absent, |a| a.rule)
    }

    #[inline]
    pub(super) fn eff_item_rule(&self, mon: &PokemonState) -> ItemRule {
        effective_item(&self.dex, self.state.field.magic_room, mon)
            .map_or(ItemRule::Absent, |i| i.rule)
    }

    #[inline]
    pub(super) fn eff_ability_id(&self, mon: &PokemonState) -> &str {
        eff_ability_str(&self.dex, mon)
    }

    /// Effective active item ID for item effects, respecting `Klutz` and `Magic Room`
    /// (`ignore_klutz` items like `Ability Shield` remain active under `Klutz`).
    #[inline]
    pub(super) fn eff_item_id(&self, mon: &PokemonState) -> &str {
        eff_item_str(&self.dex, self.state.field.magic_room, mon)
    }

    /// Consume a Pokémon's held item, recording `last_item_idx` and `used_item_this_turn`
    /// (for `Harvest`, `Pickup`, `Recycle`) and triggering `Unburden`.
    pub(super) fn consume_held_item(&mut self, side: usize, mon_id: u8) -> Option<usize> {
        let it_idx = {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            if m.item_consumed {
                return None;
            }
            let idx = m.item_idx?;
            m.item_consumed = true;
            m.last_item_idx = Some(idx);
            m.used_item_this_turn = true;
            m.choice_locked_slot = None;
            idx
        };
        self.mark_unburden_if_needed(side, mon_id);
        Some(it_idx)
    }

    /// Read the canonical name only when an event consumer needs it.
    fn reveal_current_ability(&mut self, side: usize, mon_id: u8) {
        self.emit_public(|engine| PkAIEvent::RevealAbility {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            ability: engine.state.sides[side].pokemon[mon_id as usize]
                .ability_id(&engine.dex)
                .to_string(),
        });
    }

    pub(super) fn emit_to(&mut self, viewer_idx: usize, ev: PkAIEvent) {
        if TRACKERS == 0 || self.emit_mode == EmitMode::OutcomeOnly {
            return;
        }
        if viewer_idx < 2 {
            self.trackers[viewer_idx].feed(&ev, &self.dex);
        }
        if self.emit_mode == EmitMode::Headless {
            return;
        }
        if viewer_idx == 3 && self.record_log {
            self.full_log.push(ev.clone());
        }
        self.event_bufs[viewer_idx].push(ev);
    }

    #[inline]
    fn active_illusion_pair(&self, side: usize) -> Option<(MonId, MonId)> {
        let aid = self.state.sides[side].active[0]?;
        let fake = self.state.sides[side].pokemon[aid as usize].illusion_mon_id?;
        Some((pk_mon(aid), pk_mon(fake)))
    }

    #[inline]
    fn apply_illusion_mask(&self, ev: &mut PkAIEvent, viewer: Viewer) {
        if viewer == Viewer::Omniscient {
            return;
        }
        let vs = viewer.side();
        if vs != Some(Side::P1) {
            if let Some((t, f)) = self.active_illusion_pair(0) {
                ev.remap_active_illusion(Side::P1, t, f);
            }
        }
        if vs != Some(Side::P2) {
            if let Some((t, f)) = self.active_illusion_pair(1) {
                ev.remap_active_illusion(Side::P2, t, f);
            }
        }
    }

    #[inline]
    fn remap_mon_for_opp(&self, side: usize, mon_id: u8) -> u8 {
        if let Some((true_id, fake_id)) = self.active_illusion_pair(side) {
            if true_id.as_u8() == mon_id {
                return fake_id.as_u8();
            }
        }
        mon_id
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn emit_damage(
        &mut self,
        side: usize,
        mon_id: u8,
        hp_num: u16,
        hp_den: u16,
        source: &str,
        crit: bool,
        effectiveness: i8,
    ) {
        if TRACKERS == 0 || self.emit_mode == EmitMode::OutcomeOnly {
            return;
        }
        if self.emit_mode == EmitMode::Headless {
            let opp = 1 - side;
            let (q_num, q_den) =
                crate::pkai::public_hp_fraction(hp_num, hp_den, self.config.hp_rounding());
            let opp_mid = self.remap_mon_for_opp(side, mon_id);
            self.trackers[side].feed_damage_fast(side, mon_id, hp_num, hp_den, crit, effectiveness);
            self.trackers[opp].feed_damage_fast(side, opp_mid, q_num, q_den, crit, effectiveness);
            return;
        }
        self.emit_public(|_| PkAIEvent::Damage {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            hp_num,
            hp_den,
            source: source.to_string(),
            source_ref: None,
            crit,
            effectiveness,
        });
    }

    #[inline]
    pub(super) fn emit_heal(
        &mut self,
        side: usize,
        mon_id: u8,
        hp_num: u16,
        hp_den: u16,
        source: &str,
    ) {
        if TRACKERS == 0 || self.emit_mode == EmitMode::OutcomeOnly {
            return;
        }
        if self.emit_mode == EmitMode::Headless {
            let opp = 1 - side;
            let (q_num, q_den) =
                crate::pkai::public_hp_fraction(hp_num, hp_den, self.config.hp_rounding());
            let opp_mid = self.remap_mon_for_opp(side, mon_id);
            self.trackers[side].feed_heal_fast(side, mon_id, hp_num, hp_den);
            self.trackers[opp].feed_heal_fast(side, opp_mid, q_num, q_den);
            return;
        }
        self.emit_public(|_| PkAIEvent::Heal {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            hp_num,
            hp_den,
            source: source.to_string(),
        });
    }

    #[inline]
    pub(super) fn emit_status(
        &mut self,
        side: usize,
        mon_id: u8,
        status: crate::state::Status,
        source: &str,
    ) {
        if TRACKERS == 0 || self.emit_mode == EmitMode::OutcomeOnly {
            return;
        }
        if self.emit_mode == EmitMode::Headless {
            let opp = 1 - side;
            let opp_mid = self.remap_mon_for_opp(side, mon_id);
            self.trackers[side].feed_status_fast(side, mon_id, status);
            self.trackers[opp].feed_status_fast(side, opp_mid, status);
            return;
        }
        self.emit_public(|_| PkAIEvent::Status {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            status: pk_status(status.as_str()),
            source: source.to_string(),
            duration: None,
        });
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn emit_switch(
        &mut self,
        side: usize,
        mon_id: u8,
        disguised_as: Option<u8>,
        apparent_sp_idx: usize,
        hp_num: u16,
        hp_den: u16,
        status: crate::state::Status,
        reason: &str,
    ) {
        if TRACKERS == 0 || self.emit_mode == EmitMode::OutcomeOnly {
            return;
        }
        if self.emit_mode == EmitMode::Headless {
            let opp = 1 - side;
            let (q_num, q_den) =
                crate::pkai::public_hp_fraction(hp_num, hp_den, self.config.hp_rounding());
            let opp_mid = disguised_as.unwrap_or(mon_id);
            let dex = &self.dex;
            self.trackers[side].feed_switch_fast(
                side,
                0,
                mon_id,
                disguised_as.is_some(),
                apparent_sp_idx,
                hp_num,
                hp_den,
                status,
                dex,
            );
            self.trackers[opp].feed_switch_fast(
                side,
                0,
                opp_mid,
                false,
                apparent_sp_idx,
                q_num,
                q_den,
                status,
                dex,
            );
            return;
        }
        self.emit_public(|engine| PkAIEvent::Switch {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            disguised_as: disguised_as.map(pk_mon),
            species: engine.dex.species[apparent_sp_idx].id.clone(),
            hp_num,
            hp_den,
            status: pk_status_opt(status.as_str()),
            reason: reason.to_string(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn emit_move(
        &mut self,
        side: usize,
        mon_id: u8,
        move_idx: usize,
        target_side: Option<usize>,
        spread: bool,
        failed: bool,
    ) {
        if TRACKERS == 0 || self.emit_mode == EmitMode::OutcomeOnly {
            return;
        }
        if self.emit_mode == EmitMode::Headless {
            let opp = 1 - side;
            let opp_mid = self.remap_mon_for_opp(side, mon_id);
            let dex = &self.dex;
            self.trackers[side].feed_move_fast(side, mon_id, move_idx, spread, failed, dex);
            self.trackers[opp].feed_move_fast(side, opp_mid, move_idx, spread, failed, dex);
        } else {
            let targets = match target_side {
                Some(ts) => vec![crate::pkai::TargetRef {
                    side: pk_side(ts),
                    slot: Slot::A,
                }],
                None => Vec::new(),
            };
            self.emit_public(|engine| PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: engine.dex.moves[move_idx].id.clone(),
                targets,
                spread,
                failed,
            });
        }
        // Apply before any hit can break Illusion or change the active slot.
        let delta = std::mem::take(&mut self.pending_pp_refund);
        if delta != 0 {
            self.emit_public(|engine| PkAIEvent::PpChange {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: engine.dex.moves[move_idx].id.clone(),
                delta,
            });
        }
    }

    /// Event construction can allocate strings or lists. Keep the builder pure:
    /// outcome rollouts skip it entirely, including argument evaluation.
    #[inline(always)]
    pub(super) fn emit_public(&mut self, build: impl FnOnce(&Self) -> PkAIEvent) {
        if TRACKERS != 0 && self.emit_mode != EmitMode::OutcomeOnly {
            self.deliver_public(build(self));
        }
    }

    fn deliver_public(&mut self, ev: PkAIEvent) {
        let hp_rounding = self.config.hp_rounding();
        let ots = self.config.open_team_sheets;
        let ill0 = self.active_illusion_pair(0);
        let ill1 = self.active_illusion_pair(1);
        if self.emit_mode == EmitMode::Headless {
            if ill0.is_none() && ill1.is_none() {
                // Fast path: deliver directly to P1/P2 trackers with zero clones for viewer-invariant events.
                match &ev {
                    PkAIEvent::Switch { side, .. }
                    | PkAIEvent::Replace { side, .. }
                    | PkAIEvent::Damage { side, .. }
                    | PkAIEvent::Heal { side, .. } => {
                        let owner = side.as_usize();
                        let opp = 1 - owner;
                        self.trackers[owner].feed(&ev, &self.dex);
                        let opp_viewer = if opp == 0 { Viewer::P1 } else { Viewer::P2 };
                        if let Some(masked) =
                            filter_event_for_viewer(&ev, opp_viewer, hp_rounding, ots)
                        {
                            self.trackers[opp].feed(&masked, &self.dex);
                        }
                    }
                    PkAIEvent::StartBattle { .. }
                    | PkAIEvent::TeamPreview { .. }
                    | PkAIEvent::Choice { .. }
                    | PkAIEvent::Request { .. } => {
                        for (vi, v) in [Viewer::P1, Viewer::P2].into_iter().enumerate() {
                            if let Some(filtered) =
                                filter_event_for_viewer(&ev, v, hp_rounding, ots)
                            {
                                self.trackers[vi].feed(&filtered, &self.dex);
                            }
                        }
                    }
                    _ => {
                        self.trackers[0].feed(&ev, &self.dex);
                        self.trackers[1].feed(&ev, &self.dex);
                    }
                }
                return;
            }
            for (vi, v) in [Viewer::P1, Viewer::P2].into_iter().enumerate() {
                if let Some(mut filtered) = filter_event_for_viewer(&ev, v, hp_rounding, ots) {
                    self.apply_illusion_mask(&mut filtered, v);
                    self.trackers[vi].feed(&filtered, &self.dex);
                }
            }
            return;
        }
        let viewers = [
            Viewer::P1,
            Viewer::P2,
            Viewer::Spectator,
            Viewer::Omniscient,
        ];
        for (vi, v) in viewers.iter().enumerate() {
            if let Some(mut filtered) = filter_event_for_viewer(&ev, *v, hp_rounding, ots) {
                self.apply_illusion_mask(&mut filtered, *v);
                self.emit_to(vi, filtered);
            }
        }
    }

    fn emit_initial_events_with_dex(&mut self, dex: &Dex) {
        if self.emit_mode == EmitMode::Headless {
            let spec = self.config.to_spec();
            let p0 = self.state.sides[0].pokemon.as_slice();
            let p1 = self.state.sides[1].pokemon.as_slice();
            self.trackers[0].init_headless_battle(
                self.config.shape,
                self.config.open_team_sheets,
                spec.clone(),
                [p0, p1],
                dex,
            );
            self.trackers[1].init_headless_battle(
                self.config.shape,
                self.config.open_team_sheets,
                spec,
                [p0, p1],
                dex,
            );
            self.emit_requests();
            return;
        }
        self.emit_initial_events();
    }

    fn emit_initial_events(&mut self) {
        if self.emit_mode == EmitMode::Headless {
            let spec = self.config.to_spec();
            let p0 = self.state.sides[0].pokemon.as_slice();
            let p1 = self.state.sides[1].pokemon.as_slice();
            self.trackers[0].init_headless_battle(
                self.config.shape,
                self.config.open_team_sheets,
                spec.clone(),
                [p0, p1],
                &self.dex,
            );
            self.trackers[1].init_headless_battle(
                self.config.shape,
                self.config.open_team_sheets,
                spec,
                [p0, p1],
                &self.dex,
            );
            self.emit_requests();
            return;
        }
        let omniscient_start = PkAIEvent::StartBattle {
            pkai_version: PKAI_VERSION.to_string(),
            format_id: self.config.format_id.clone(),
            game_type: self.config.shape.game_type(),
            shape: self.config.shape,
            open_team_sheets: self.config.open_team_sheets,
            ruleset: self.config.to_spec(),
            viewer: Viewer::Omniscient,
            seed: self.rng.showdown_seed(),
        };
        self.emit_public(|_| omniscient_start);

        let p1_team = self.state.sides[0]
            .pokemon
            .iter()
            .map(|p| p.to_preview_mon(&self.dex, true))
            .collect();
        let p2_team = self.state.sides[1]
            .pokemon
            .iter()
            .map(|p| p.to_preview_mon(&self.dex, true))
            .collect();
        self.emit_public(|_| PkAIEvent::TeamPreview {
            teams: [p1_team, p2_team],
        });
        self.emit_requests();
    }

    pub fn needs_action(&self, side: usize) -> bool {
        if side >= 2
            || self
                .clock
                .as_ref()
                .is_some_and(|c| c.choices[side].is_some())
        {
            return false;
        }
        match self.state.phase {
            Phase::TeamPreview => true,
            Phase::Turn => true,
            Phase::ForceSwitch => self.state.sides[side].pending_force_switch,
            Phase::Terminal => false,
        }
    }

    pub fn legal_preview_mask(&self, side: usize) -> [bool; PREVIEW_ACTION_DIM] {
        let mut mask = [false; PREVIEW_ACTION_DIM];
        if self.state.phase != Phase::TeamPreview {
            return mask;
        }
        let n = self.state.sides[side].pokemon.len() as u8;
        if n >= 6 {
            return [true; PREVIEW_ACTION_DIM];
        }
        for (idx, slot) in mask.iter_mut().enumerate() {
            if let Some([a, b, c]) = preview_index_to_order(idx) {
                if a < n && b < n && c < n {
                    *slot = true;
                }
            }
        }
        mask
    }

    pub fn legal_battle_mask(&self, side: usize) -> [bool; BATTLE_ACTION_DIM] {
        unpack_actions(self.legal_battle_bits(side))
    }

    /// Same bit positions as the public singles action codec.
    pub fn legal_battle_bits(&self, side: usize) -> u16 {
        let mut mask = 0u16;
        match self.state.phase {
            Phase::TeamPreview | Phase::Terminal => {
                mask |= 1 << (ACT_NOOP);
                return mask;
            }
            Phase::ForceSwitch => {
                if !self.state.sides[side].pending_force_switch {
                    mask |= 1 << (ACT_NOOP);
                    return mask;
                }
                if self.state.sides[side].revival_blessing_pending {
                    for p in &self.state.sides[side].pokemon {
                        if p.brought && p.fainted && (p.mon_id as usize) < 6 {
                            mask |= 1 << (ACT_SWITCH_BASE + p.mon_id as usize);
                        }
                    }
                } else {
                    for p in &self.state.sides[side].pokemon {
                        if p.brought && !p.fainted && !p.is_active && (p.mon_id as usize) < 6 {
                            mask |= 1 << (ACT_SWITCH_BASE + p.mon_id as usize);
                        }
                    }
                }
                if mask == 0 {
                    mask |= 1 << (ACT_NOOP);
                }
                return mask;
            }
            Phase::Turn => {}
        }

        let Some(active) = self.state.sides[side].active_mon(0) else {
            mask |= 1 << (ACT_NOOP);
            return mask;
        };
        // Recharge turn (`Hyper Beam`, `Giga Impact`, etc.): ONLY slot 0 (`move 1` = `recharge`), no switch/Mega!
        if active.must_recharge {
            mask |= 1 << (ACT_MOVE_BASE);
            return mask;
        }
        // Locked multi-turn move (`Outrage`, `Thrash`, `Petal Dance`, `Raging Fury`, `Uproar`, two-turn charge):
        // ONLY locked slot, no switch/Mega!
        if active.locked_move_turns > 0 {
            if let Some(lslot) = active.locked_move_slot {
                if (lslot as usize) < 4 {
                    mask |= 1 << (ACT_MOVE_BASE + lslot as usize);
                    return mask;
                }
            }
        }
        if active.uproar_turns > 0 {
            if let Some(uslot) = active
                .moves_slice()
                .iter()
                .position(|ms| self.dex.moves[ms.index()].id == "uproar")
            {
                mask |= 1 << (ACT_MOVE_BASE + uslot);
                return mask;
            }
        }
        if let Some(tt_idx) = active.two_turn_move_idx {
            if let Some(tslot) = active
                .moves_slice()
                .iter()
                .position(|ms| ms.index() == tt_idx)
            {
                mask |= 1 << (ACT_MOVE_BASE + tslot);
            } else {
                // E.g. Copycat called a two-turn charge move not in mon's 4 slots (`getMoves(lockedMove)` -> slot 0)
                mask |= 1 << (ACT_MOVE_BASE);
            }
            return mask;
        }
        let can_mega = self
            .config
            .can_mega_evolve(&self.dex, active, self.state.sides[side].mega_used)
            .is_some();
        let item = self.eff_item_rule(active);
        let has_av = item == ItemRule::AssaultVest;
        let taunted = active.taunt_turns > 0;
        let gravity = self.state.field.gravity > 0;
        let throat_chopped = active.throat_chop_turns > 0;
        let heal_blocked = active.heal_block_turns > 0;
        let encore_midx = if active.encore_turns > 0 {
            active.encore_move_idx
        } else {
            None
        };
        let disable_midx = if active.disable_turns > 0 {
            active.disable_move_idx
        } else {
            None
        };
        let torment_midx = if active.torment {
            active
                .last_move_idx
                .filter(|&i| self.dex.moves[i].id != "struggle")
        } else {
            None
        };
        let opp_imprison_mon = self.state.sides[1 - side]
            .active_mon(0)
            .filter(|om| !om.fainted && om.imprison);

        let has_choice_item = matches!(
            item,
            ItemRule::ChoiceBand | ItemRule::ChoiceSpecs | ItemRule::ChoiceScarf
        );
        let mut blocked = 0;
        if has_av || taunted {
            blocked |= restrictions::STATUS;
        }
        if gravity {
            blocked |= restrictions::GRAVITY;
        }
        if throat_chopped {
            blocked |= restrictions::SOUND;
        }
        if heal_blocked {
            blocked |= restrictions::HEAL;
        }
        if active.active_move_actions > 0 {
            blocked |= restrictions::OPENING;
        }
        for (slot, ms) in active.moves_slice().iter().enumerate() {
            if ms.pp == 0 || ms.disabled {
                continue;
            }
            if has_choice_item {
                if let Some(locked) = active.choice_locked_slot {
                    if locked as usize != slot {
                        continue;
                    }
                }
            }
            if let Some(em) = encore_midx {
                if ms.index() != em {
                    continue;
                }
            }
            if disable_midx == Some(ms.index()) || torment_midx == Some(ms.index()) {
                continue;
            }
            if let Some(om) = opp_imprison_mon {
                if om.moves_slice().iter().any(|oms| oms.index() == ms.index()) {
                    continue;
                }
            }
            let flags = self.dex.move_restrictions[ms.index()];
            if flags & blocked != 0
                || (flags & restrictions::NO_REPEAT != 0
                    && active.last_move_idx == Some(ms.index()))
            {
                continue;
            }
            if flags & restrictions::LAST_RESORT != 0 {
                let n = active.num_moves as usize;
                let all_others_used =
                    n >= 2 && (0..n).all(|j| j == slot || ((active.move_used_mask >> j) & 1) != 0);
                if !all_others_used {
                    continue;
                }
            }
            mask |= 1 << (ACT_MOVE_BASE + slot);
        }
        if mask == 0 {
            mask |= 1 << ACT_STRUGGLE;
        } else if can_mega {
            mask |= mask << (ACT_MEGA_MOVE_BASE - ACT_MOVE_BASE);
        }

        // Legal switches (Shed Shell always escapes trapping)
        if !self.is_trapped(side) {
            for p in &self.state.sides[side].pokemon {
                if p.brought && !p.fainted && !p.is_active && (p.mon_id as usize) < 6 {
                    mask |= 1 << (ACT_SWITCH_BASE + p.mon_id as usize);
                }
            }
        }

        mask
    }

    pub(super) fn is_trapped(&self, side: usize) -> bool {
        let Some(active) = self.state.sides[side].active_mon(0) else {
            return false;
        };
        if active.fainted
            || self.eff_item_rule(active) == ItemRule::ShedShell
            || self.eff_ability_rule(active) == AbilityRule::RunAway
            || active.has_type(TypeId::Ghost)
        {
            return false;
        }
        if self.state.field.fairy_lock > 0 {
            return true;
        }
        if active.trapped_by_move
            || active.partially_trapped_turns > 0
            || active.ingrain
            || active.octolock
            || active.no_retreat
        {
            return true;
        }
        let opp = 1 - side;
        if let Some(opp_mon) = self.state.sides[opp].active_mon(0) {
            if !opp_mon.fainted
                && self.eff_ability_rule(opp_mon) == AbilityRule::ShadowTag
                && self.eff_ability_rule(active) != AbilityRule::ShadowTag
            {
                return true;
            }
        }
        false
    }

    pub fn legal_pkai_actions(&self, side: usize) -> Vec<PkAIAction> {
        let mut out = Vec::new();
        if self.state.phase == Phase::TeamPreview {
            let mask = self.legal_preview_mask(side);
            for (idx, &ok) in mask.iter().enumerate() {
                if ok {
                    let ord = preview_index_to_order(idx).unwrap();
                    out.push(PkAIAction::TeamSelect {
                        order: ord.into_iter().map(pk_mon).collect(),
                    });
                }
            }
            return out;
        }
        let mask = self.legal_battle_mask(side);
        for (idx, &ok) in mask.iter().enumerate() {
            if ok {
                if let Some(act) = singles_63::decode_battle_action(idx, self.config.gimmick) {
                    out.push(act);
                }
            }
        }
        out
    }

    pub(super) fn emit_requests(&mut self) {
        if TRACKERS == 0 || self.emit_mode == EmitMode::OutcomeOnly {
            return;
        }
        if self.state.phase == Phase::Terminal {
            return;
        }
        if self.emit_mode == EmitMode::Headless {
            for side in 0..2 {
                let pmask = self.legal_preview_mask(side);
                let bits = if self.state.phase == Phase::TeamPreview {
                    0
                } else {
                    self.legal_battle_bits(side)
                };
                let bmask = unpack_actions(bits);
                let legal_move_mask = ((bits >> ACT_MOVE_BASE) & 15) as u8;
                let legal_switch_mask = ((bits >> ACT_SWITCH_BASE) & 63) as u8;
                let can_mega = bits & (15 << ACT_MEGA_MOVE_BASE) != 0;
                let locked_or_recharge = self.state.sides[side].active_mon(0).is_some_and(|p| {
                    p.must_recharge
                        || p.locked_move_turns > 0
                        || p.uproar_turns > 0
                        || p.two_turn_move_idx.is_some()
                });
                let trapped = self.state.phase == Phase::Turn
                    && (self.is_trapped(side) || locked_or_recharge);
                let slot_req = if self.state.phase == Phase::TeamPreview {
                    None
                } else {
                    Some(SlotRequest {
                        slot: Slot::A,
                        mon_id: self.state.sides[side].active[0].map(pk_mon),
                        force_switch: self.state.sides[side].pending_force_switch,
                        can_mega,
                        can_tera: false,
                        trapped,
                        legal_move_mask,
                        can_struggle: bmask[ACT_STRUGGLE],
                        can_revive: false,
                        ..Default::default()
                    })
                };
                let needs = self.needs_action(side);
                let own_pokemon = self.state.sides[side].pokemon.as_slice();
                self.trackers[side].apply_request_fast(
                    self.state.field.turn,
                    self.state.phase,
                    needs,
                    self.config.shape,
                    slot_req,
                    legal_switch_mask,
                    pmask,
                    bmask,
                    own_pokemon,
                );
            }
            return;
        }
        for side in 0..2 {
            let active_mon_ids: Vec<MonId> = self.state.sides[side]
                .active
                .iter()
                .filter_map(|x| x.map(pk_mon))
                .collect();
            let brought_mon_ids: Vec<MonId> = self.state.sides[side]
                .pokemon
                .iter()
                .filter(|p| p.brought)
                .map(|p| pk_mon(p.mon_id))
                .collect();
            let bmask = self.legal_battle_mask(side);
            let mut legal_move_mask = 0u8;
            for ms in 0..4 {
                if bmask[ACT_MOVE_BASE + ms] {
                    legal_move_mask |= 1u8 << ms;
                }
            }
            let mut legal_switch_mask = 0u8;
            for mid in 0..6 {
                if bmask[ACT_SWITCH_BASE + mid] {
                    legal_switch_mask |= 1u8 << mid;
                }
            }
            let can_mega = (0..4).any(|ms| bmask[ACT_MEGA_MOVE_BASE + ms]);
            let locked_or_recharge = self.state.sides[side].active_mon(0).is_some_and(|p| {
                p.must_recharge
                    || p.locked_move_turns > 0
                    || p.uproar_turns > 0
                    || p.two_turn_move_idx.is_some()
            });
            let trapped =
                self.state.phase == Phase::Turn && (self.is_trapped(side) || locked_or_recharge);
            let mut own_stats = Vec::new();
            for p in &self.state.sides[side].pokemon {
                if (p.mon_id as usize) < 6
                    && self.trackers[side].sides[0].mons[p.mon_id as usize].known_stats
                        != Some(p.base_stats)
                {
                    own_stats.push((pk_mon(p.mon_id), p.base_stats));
                }
            }
            let slot_requests = if self.state.phase == Phase::TeamPreview {
                Vec::new()
            } else {
                vec![SlotRequest {
                    slot: Slot::A,
                    mon_id: self.state.sides[side].active[0].map(pk_mon),
                    force_switch: self.state.sides[side].pending_force_switch,
                    can_mega,
                    can_tera: false,
                    trapped,
                    legal_move_mask,
                    can_struggle: bmask[ACT_STRUGGLE],
                    can_revive: false,
                    ..Default::default()
                }]
            };
            let mut own_move_pp = Vec::new();
            if self.state.phase == Phase::Turn {
                if let Some(aid) = self.state.sides[side].active[0] {
                    let p = &self.state.sides[side].pokemon[aid as usize];
                    if !p.fainted {
                        let mpp: Vec<(String, u8)> = p
                            .moves_slice()
                            .iter()
                            .map(|ms| (self.dex.moves[ms.index()].id.clone(), ms.pp))
                            .collect();
                        if !mpp.is_empty() {
                            own_move_pp.push((pk_mon(aid), mpp));
                        }
                    }
                }
            }
            let req = PkAIEvent::Request {
                turn: self.state.field.turn,
                phase: self.state.phase,
                actor: pk_side(side),
                needs_action: self.needs_action(side),
                shape: self.config.shape,
                slot_requests,
                legal_switch_mask,
                legal_revive_mask: 0,
                active_mon_ids,
                brought_mon_ids,
                legal_actions: self.legal_pkai_actions(side),
                own_stats,
                own_move_pp,
            };
            self.emit_to(side, req.clone());
            self.emit_to(3, req);
        }
    }

    /// Drain buffered PkAI events for a viewer (`0=p1, 1=p2, 2=spectator, 3=omniscient`).
    pub fn drain_events(&mut self, viewer_idx: usize) -> Vec<PkAIEvent> {
        std::mem::take(&mut self.event_bufs[viewer_idx])
    }

    /// Translate a quantized action for `side` into Showdown choice text using current `party_order`.
    pub fn action_to_showdown(&self, side: usize, action: &PkAIAction) -> Result<String, String> {
        let order: Vec<MonId> = self.state.sides[side]
            .party_order
            .iter()
            .copied()
            .map(pk_mon)
            .collect();
        pkai_to_showdown_choice(action, &order).map_err(|e| e.to_string())
    }

    /// Step with quantized integer actions `[a0, a1]`:
    /// - During `TeamPreview`: `0..120` preview indices.
    /// - During `Turn` / `ForceSwitch`: `0..16` battle action indices.
    #[inline]
    pub fn step_indices(&mut self, actions: [usize; 2]) -> Result<(), String> {
        let dex = Arc::clone(&self.dex);
        self.step_indices_with_dex(&dex, actions)
    }

    /// Zero-`Arc::clone` variant for `VecEngine` Rayon workers sharing `&Dex`.
    pub fn step_indices_with_dex(&mut self, dex: &Dex, actions: [usize; 2]) -> Result<(), String> {
        self.step_packed(dex, |side, _| actions[side])
    }

    /// Choose both actions using freshly computed legal masks, then validate and step.
    /// The policy receives both sides in order, including forced no-ops. Pass the engine's dex.
    pub fn step_with_policy(
        &mut self,
        dex: &Dex,
        mut choose: impl FnMut(usize, &[bool]) -> usize,
    ) -> Result<(), String> {
        self.step_packed(dex, |side, mask| match mask {
            ActionMask::Preview(mask) => choose(side, mask),
            ActionMask::Battle(bits) => choose(side, &unpack_actions(bits)),
        })
    }

    /// Uniform legal rollout with a policy RNG independent of battle mechanics.
    pub fn step_random(&mut self, dex: &Dex, rng: &mut Rng) -> Result<(), String> {
        self.step_packed(dex, |_, mask| match mask {
            ActionMask::Battle(bits) => sample_action(bits, rng),
            ActionMask::Preview(mask) => {
                let n = mask.iter().filter(|&&x| x).count();
                if n == 0 {
                    return PREVIEW_ACTION_DIM;
                }
                let rank = rng.random(n as u32) as usize;
                if n == PREVIEW_ACTION_DIM {
                    rank
                } else {
                    mask.iter()
                        .enumerate()
                        .filter(|(_, x)| **x)
                        .nth(rank)
                        .unwrap()
                        .0
                }
            }
        })
    }

    fn step_packed(
        &mut self,
        dex: &Dex,
        mut choose: impl FnMut(usize, ActionMask<'_>) -> usize,
    ) -> Result<(), String> {
        if self.clock.is_some() {
            return Err("use submit_choice for official matches".into());
        }
        match self.state.phase {
            Phase::Terminal => Ok(()),
            Phase::TeamPreview => {
                let mut orders = [[0u8; 3]; 2];
                for (side, order) in orders.iter_mut().enumerate() {
                    let mask = self.legal_preview_mask(side);
                    let action = choose(side, ActionMask::Preview(&mask));
                    if action >= PREVIEW_ACTION_DIM || !mask[action] {
                        return Err(format!("illegal preview action {action} for side {side}"));
                    }
                    *order = preview_index_to_order(action).unwrap();
                }
                if TRACKERS == 0 || self.emit_mode != EmitMode::Full {
                    return self.resolve_team_preview_orders(orders);
                }
                self.step_actions_with_dex(
                    dex,
                    orders.map(|order| PkAIAction::TeamSelect {
                        order: order.into_iter().map(pk_mon).collect(),
                    }),
                )
            }
            Phase::Turn | Phase::ForceSwitch => {
                let mut parsed = [PkAIAction::Noop, PkAIAction::Noop];
                for (side, slot) in parsed.iter_mut().enumerate() {
                    let mask = self.legal_battle_bits(side);
                    let action = choose(side, ActionMask::Battle(mask));
                    let act_i = if self.needs_action(side) {
                        action
                    } else {
                        ACT_NOOP
                    };
                    if act_i >= BATTLE_ACTION_DIM || mask & (1 << act_i) == 0 {
                        return Err(format!(
                            "illegal battle action {} for side {} in phase {:?}",
                            act_i, side, self.state.phase
                        ));
                    }
                    *slot = singles_63::decode_battle_action(act_i, self.config.gimmick).unwrap();
                }
                self.step_actions_with_dex(dex, parsed)
            }
        }
    }

    /// Step with canonical `PkAIAction` pair `[a0, a1]`.
    #[inline]
    pub fn step_actions(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        let dex = Arc::clone(&self.dex);
        if self.clock.is_some() {
            return Err("use submit_choice for official matches".into());
        }
        self.step_actions_with_dex(&dex, actions)
    }

    pub(super) fn step_actions_with_dex(
        &mut self,
        dex: &Dex,
        actions: [PkAIAction; 2],
    ) -> Result<(), String> {
        if self.state.phase == Phase::Terminal {
            return Ok(());
        }
        // Record private Choice events strictly for own viewer & omniscient replay (never opponent!)
        if TRACKERS != 0 && self.emit_mode == EmitMode::Full {
            for (side, action) in actions.iter().enumerate() {
                if self.needs_action(side) {
                    let ev = PkAIEvent::Choice {
                        actor: pk_side(side),
                        action: action.clone(),
                    };
                    self.emit_to(side, ev.clone());
                    self.emit_to(3, ev);
                }
            }
        }
        match self.state.phase {
            Phase::Terminal => Ok(()),
            Phase::TeamPreview => self.resolve_team_preview(actions),
            Phase::ForceSwitch => self.resolve_force_switch(dex, actions),
            Phase::Turn => self.resolve_turn(dex, actions),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::encode_tracker;

    #[test]
    fn packed_actions_preserve_codec_order_and_rng_draws() {
        let mut rng = Rng::from_u64(42);
        let mut reference = rng.clone();
        for bits in 1..=u16::MAX {
            let mask = unpack_actions(bits);
            let mut legal = Vec::new();
            for (index, enabled) in mask.into_iter().enumerate() {
                assert_eq!(enabled, bits & (1 << index) != 0);
                if enabled {
                    legal.push(index);
                }
            }
            let expected = legal[reference.random(legal.len() as u32) as usize];
            assert_eq!(sample_action(bits, &mut rng), expected);
        }
        assert_eq!(rng.next_u32(), reference.next_u32());
    }

    #[test]
    fn headless_mode_matches_full_mode_bit_exact() {
        let dex_json = include_str!("../../tests/fixtures/mini_regmd_dex.json");
        let dex = Arc::new(Dex::from_json(dex_json).unwrap());
        let team_a = "Charizard @ Charizardite Y\nAbility: Blaze\nLevel: 50\nEVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n- Flamethrower\n- Air Slash\n- Protect\n- Roost\n\nHeatran @ Leftovers\nAbility: Flash Fire\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 SpD\nModest Nature\n- Flamethrower\n- Flash Cannon\n- Earth Power\n- Stealth Rock\n\nScizor @ Choice Band\nAbility: Technician\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 Def\nAdamant Nature\n- Bullet Punch\n- Iron Head\n- Close Combat\n- Knock Off\n";
        let team_b = "Garchomp @ Focus Sash\nAbility: Rough Skin\nLevel: 50\nEVs: 2 HP / 32 Atk / 32 Spe\nJolly Nature\n- Earthquake\n- Dragon Claw\n- Rock Slide\n- Swords Dance\n\nGholdengo @ Life Orb\nAbility: Good as Gold\nLevel: 50\nEVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n- Shadow Ball\n- Make It Rain\n- Nasty Plot\n- Recover\n\nLatios @ Choice Specs\nAbility: Levitate\nLevel: 50\nEVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n- Psychic\n- Ice Beam\n- Thunderbolt\n- Surf\n";
        let cfg = RulesetConfig::champions_singles_reg_md(false);
        let s0 = dex.parse_team(team_a, cfg.level_cap).unwrap();
        let s1 = dex.parse_team(team_b, cfg.level_cap).unwrap();

        let mut full = BattleEngine::new_from_sets(
            Arc::clone(&dex),
            cfg.clone(),
            [s0.clone(), s1.clone()],
            Rng::from_u64(12345),
            false,
        )
        .unwrap();
        let mut headless = BattleEngine::new_headless_from_sets(
            Arc::clone(&dex),
            cfg,
            [&s0, &s1],
            Rng::from_u64(12345),
        )
        .unwrap();

        let compile = |sets: &[TeamSet]| {
            sets.iter()
                .map(|set| headless.config.compile_team_set(set, &dex).unwrap())
                .collect::<Vec<_>>()
        };
        let (t0, t1) = (compile(&s0), compile(&s1));
        let mut outcome = OutcomeEngine::new_headless_from_templates(
            Arc::clone(&dex),
            headless.config.clone(),
            [&t0, &t1],
            Rng::from_u64(12345),
        )
        .unwrap();
        assert_eq!(outcome.emit_mode, EmitMode::OutcomeOnly);
        assert!(outcome.trackers.is_empty());
        assert!(std::mem::size_of::<OutcomeEngine>() < std::mem::size_of::<BattleEngine>());
        let mut step = 0usize;
        while full.state.phase != Phase::Terminal && step < 120 {
            for side in 0..2 {
                let of = encode_tracker(&full.trackers[side], &dex);
                let oh = encode_tracker(&headless.trackers[side], &dex);
                assert_eq!(
                    of.global, oh.global,
                    "global mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.pokemon_entities, oh.pokemon_entities,
                    "pokemon_entities mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.pokemon_ids, oh.pokemon_ids,
                    "pokemon_ids mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.move_entities, oh.move_entities,
                    "move_entities mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.move_ids, oh.move_ids,
                    "move_ids mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.move_physics, oh.move_physics,
                    "move_physics mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.event_ids, oh.event_ids,
                    "event_ids mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.event_feats, oh.event_feats,
                    "event_feats mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.preview_mask, oh.preview_mask,
                    "preview_mask mismatch step {step} side {side}"
                );
                assert_eq!(
                    of.battle_mask, oh.battle_mask,
                    "battle_mask mismatch step {step} side {side}"
                );
                assert_eq!(of.phase, oh.phase);
                assert_eq!(of.needs_action, oh.needs_action);
            }
            assert!(headless.event_bufs.iter().all(|b| b.is_empty()));
            assert!(headless.full_log.is_empty());

            let mut acts = [0usize; 2];
            for (side, act_slot) in acts.iter_mut().enumerate() {
                if full.state.phase == Phase::TeamPreview {
                    let m = full.legal_preview_mask(side);
                    *act_slot = m.iter().position(|&v| v).unwrap();
                } else {
                    let m = full.legal_battle_mask(side);
                    let legal: Vec<usize> = m
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &v)| v.then_some(i))
                        .collect();
                    *act_slot = legal[(step + side * 3) % legal.len()];
                }
            }
            full.step_indices(acts).unwrap();
            headless.step_indices(acts).unwrap();
            outcome
                .step_with_policy(&dex, |side, mask| {
                    assert!(mask[acts[side]]);
                    acts[side]
                })
                .unwrap();
            assert_eq!(headless.state.phase, outcome.state.phase);
            assert_eq!(headless.state.winner, outcome.state.winner);
            assert_eq!(
                headless.rng.clone().next_u32(),
                outcome.rng.clone().next_u32()
            );
            assert!(outcome.event_bufs.iter().all(Vec::is_empty));
            assert_eq!(
                format!("{:?}", headless.state),
                format!("{:?}", outcome.state)
            );
            step += 1;
        }
        assert_eq!(full.state.phase, headless.state.phase);
        assert_eq!(full.state.winner, headless.state.winner);
        assert_eq!(full.rng.showdown_seed(), headless.rng.showdown_seed());
    }

    #[test]
    fn transform_snapshot_restores_original_moves_and_clears_on_reset() {
        let dex = Arc::new(
            Dex::from_json(include_str!("../../tests/fixtures/mini_regmd_dex.json")).unwrap(),
        );
        let cfg = RulesetConfig::champions_singles_reg_md(false);
        let team = "Charizard @ Charizardite Y\nAbility: Blaze\n- Flamethrower\n\nHeatran @ Leftovers\nAbility: Flash Fire\n- Flash Cannon\n\nScizor @ Choice Band\nAbility: Technician\n- Bullet Punch";
        let sets = dex.parse_team(team, cfg.level_cap).unwrap();
        let templates: Vec<_> = sets
            .iter()
            .map(|set| cfg.compile_team_set(set, &dex).unwrap())
            .collect();
        let teams = [templates.as_slice(); 2];
        let mut engine =
            OutcomeEngine::new_headless_from_templates(dex.clone(), cfg, teams, Rng::from_u64(0))
                .unwrap();
        for exit in 0..3 {
            engine
                .reset_headless_in_place(&dex, teams, Rng::from_u64(0))
                .unwrap();
            assert!(engine.state.sides[0].transform_snapshot.is_none());
            engine.step_indices([0, 0]).unwrap();
            let original = engine.state.sides[0].pokemon[0];
            assert!(engine.transform_mon(0, 1, None));
            engine.state.sides[0].pokemon[0].moves[0].pp = 0;
            match exit {
                0 => engine.switch_in_mon(0, 1, "switch", false),
                1 => {
                    engine.apply_direct_damage(0, original.hp, "test", false, 0);
                }
                _ => engine
                    .reset_headless_in_place(&dex, teams, Rng::from_u64(0))
                    .unwrap(),
            }
            let team = &engine.state.sides[0];
            assert!(team.transform_snapshot.is_none());
            assert!(!team.pokemon[0].transformed);
            assert_eq!(team.pokemon[0].moves[0].pp, original.moves[0].pp);
            assert_eq!(team.pokemon[0].species_idx, original.species_idx);
        }
    }

    #[test]
    fn turn_limit_judge_follows_alive_hp_pct_raw_hp_hierarchy() {
        let dex_json = include_str!("../../tests/fixtures/mini_regmd_dex.json");
        let dex = Arc::new(Dex::from_json(dex_json).unwrap());
        let team_a = "Charizard @ Charizardite Y\nAbility: Blaze\nLevel: 50\nEVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n- Flamethrower\n- Air Slash\n- Protect\n- Roost\n\nHeatran @ Leftovers\nAbility: Flash Fire\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 SpD\nModest Nature\n- Flamethrower\n- Flash Cannon\n- Earth Power\n- Stealth Rock\n\nScizor @ Choice Band\nAbility: Technician\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 Def\nAdamant Nature\n- Bullet Punch\n- Iron Head\n- Close Combat\n- Knock Off\n";
        let team_b = "Garchomp @ Focus Sash\nAbility: Rough Skin\nLevel: 50\nEVs: 2 HP / 32 Atk / 32 Spe\nJolly Nature\n- Earthquake\n- Dragon Claw\n- Rock Slide\n- Swords Dance\n\nGholdengo @ Life Orb\nAbility: Good as Gold\nLevel: 50\nEVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n- Shadow Ball\n- Make It Rain\n- Nasty Plot\n- Recover\n\nLatios @ Choice Specs\nAbility: Levitate\nLevel: 50\nEVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n- Psychic\n- Ice Beam\n- Thunderbolt\n- Surf\n";
        let mut cfg = RulesetConfig::champions_singles_reg_md(false);
        cfg.max_turns = 200;
        let s0 = dex.parse_team(team_a, cfg.level_cap).unwrap();
        let s1 = dex.parse_team(team_b, cfg.level_cap).unwrap();
        let mut eng = BattleEngine::new_from_sets(
            Arc::clone(&dex),
            cfg,
            [s0, s1],
            Rng::from_key(7, 0, 0, crate::rng::DOMAIN_BATTLE_RNG),
            false,
        )
        .unwrap();
        // Complete team preview (bring all 3)
        eng.step_indices([0, 0]).unwrap();

        // Normalize max_hp/hp for exact deterministic tiebreak cases
        for side_st in &mut eng.state.sides {
            for p in &mut side_st.pokemon {
                p.max_hp = 100;
                p.hp = 100;
                p.fainted = false;
            }
        }
        // Case 1: Alive count differs (side 0 has 3 alive, side 1 has 2 alive even with higher raw HP)
        eng.state.sides[0].pokemon[0].hp = 10;
        eng.state.sides[0].pokemon[1].hp = 10;
        eng.state.sides[0].pokemon[2].hp = 10;
        eng.state.sides[1].pokemon[0].max_hp = 200;
        eng.state.sides[1].pokemon[0].hp = 200;
        eng.state.sides[1].pokemon[1].max_hp = 200;
        eng.state.sides[1].pokemon[1].hp = 200;
        eng.state.sides[1].pokemon[2].hp = 0;
        eng.state.sides[1].pokemon[2].fainted = true;
        assert_eq!(eng.judge_turn_limit_winner(), Some(0));

        // Case 2: Alive count tied (2 vs 2), higher total HP% wins even with lower raw HP
        // Side 0: (80+80+0)/(100+100+100) = 160/300 = 53.33%
        // Side 1: (100+100+0)/(200+200+200) = 200/600 = 33.33%
        eng.state.sides[0].pokemon[0].hp = 80;
        eng.state.sides[0].pokemon[1].hp = 80;
        eng.state.sides[0].pokemon[2].hp = 0;
        eng.state.sides[0].pokemon[2].fainted = true;
        eng.state.sides[1].pokemon[0].max_hp = 200;
        eng.state.sides[1].pokemon[0].hp = 100;
        eng.state.sides[1].pokemon[1].max_hp = 200;
        eng.state.sides[1].pokemon[1].hp = 100;
        eng.state.sides[1].pokemon[2].max_hp = 200;
        eng.state.sides[1].pokemon[2].hp = 0;
        eng.state.sides[1].pokemon[2].fainted = true;
        assert_eq!(eng.judge_turn_limit_winner(), Some(0));

        // Case 3: Alive count tied (2 vs 2) AND exact HP% tied (50% vs 50%), higher raw HP wins
        // Side 0: 150/300 = 50%; Side 1: 300/600 = 50% -> Side 1 wins on raw HP (300 > 150)
        eng.state.sides[0].pokemon[0].hp = 75;
        eng.state.sides[0].pokemon[1].hp = 75;
        eng.state.sides[1].pokemon[0].hp = 150;
        eng.state.sides[1].pokemon[1].hp = 150;
        assert_eq!(eng.judge_turn_limit_winner(), Some(1));

        // Case 4: Exact tie on alive, HP%, and raw HP -> Draw (None)
        for p in &mut eng.state.sides[1].pokemon {
            p.max_hp = 100;
        }
        eng.state.sides[1].pokemon[0].hp = 75;
        eng.state.sides[1].pokemon[1].hp = 75;
        assert_eq!(eng.judge_turn_limit_winner(), None);

        // Trigger actual turn_limit finish at turn == max_turns with side 0 ahead
        eng.state.sides[0].pokemon[0].hp = 76;
        eng.state.field.turn = 200;
        eng.advance_to_next_turn();
        assert_eq!(eng.state.phase, Phase::Terminal);
        assert_eq!(eng.state.winner, Some(0));
        assert_eq!(eng.state.end_reason, Some("turn_limit"));
    }
}
