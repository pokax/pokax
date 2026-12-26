//! Core 6-choose-3 Singles (and future 6-choose-4 Doubles-ready) battle engine.
//! Emits canonical viewer-isolated `PkAIEvent`s and matches Pokémon Showdown integer
//! arithmetic and RNG draw ordering.

use std::sync::Arc;

use crate::dex::{Dex, MoveCategory, MoveData, MultiHit, TeamSet, TypeId};
use crate::pkai::{
    codec::singles_63, filter_event_for_viewer, pkai_to_showdown_choice, preview_index_to_order,
    BoostStage, EndReason, GimmickChoice, HpRounding, ItemState, MajorStatus, MonId, Phase,
    PkAIAction, PkAIEvent, PokeType, Side, Slot, SlotRequest, StatStage, TargetRef, Viewer,
    ACT_MEGA_MOVE_BASE, ACT_MOVE_BASE, ACT_NOOP, ACT_STRUGGLE, ACT_SWITCH_BASE, BATTLE_ACTION_DIM,
    PKAI_VERSION, PREVIEW_ACTION_DIM,
};
use crate::rng::Rng;
use crate::ruleset::{RulesetConfig, StatusRuleset};
use crate::state::{
    compute_stats, BattleState, FieldState, PokemonState, ProtectKind, SideState, Status, Terrain,
    Weather,
};
use crate::tracker::Tracker;

#[inline]
fn pk_side(side: usize) -> Side {
    if side == 0 {
        Side::P1
    } else {
        Side::P2
    }
}

#[inline]
fn pk_mon(mon_id: u8) -> MonId {
    MonId::new(mon_id.min(5)).unwrap_or_default()
}

#[inline]
fn pk_boosts(arr: [i8; 7]) -> [BoostStage; 7] {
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
fn pk_status_opt(st: &str) -> Option<MajorStatus> {
    MajorStatus::parse_opt(st).ok().flatten()
}

#[inline]
fn pk_status(st: &str) -> MajorStatus {
    pk_status_opt(st).unwrap_or(MajorStatus::Brn)
}

#[inline]
fn pk_weather(w: Weather) -> crate::pkai::Weather {
    match w {
        Weather::None => crate::pkai::Weather::None,
        Weather::Sun => crate::pkai::Weather::Sun,
        Weather::Rain => crate::pkai::Weather::Rain,
        Weather::Sand => crate::pkai::Weather::Sand,
        Weather::Snow => crate::pkai::Weather::Snow,
    }
}

#[inline]
fn pk_terrain(t: Terrain) -> crate::pkai::Terrain {
    match t {
        Terrain::None => crate::pkai::Terrain::None,
        Terrain::Electric => crate::pkai::Terrain::Electric,
        Terrain::Grassy => crate::pkai::Terrain::Grassy,
        Terrain::Misty => crate::pkai::Terrain::Misty,
        Terrain::Psychic => crate::pkai::Terrain::Psychic,
    }
}

#[inline]
fn pk_stat(idx: usize) -> StatStage {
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
fn pk_type(t: TypeId) -> PokeType {
    PokeType::from_showdown_id(t.as_str()).unwrap_or(PokeType::Normal)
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
fn apply_boost(stat: u32, stage: i8) -> u32 {
    let s = stage.clamp(-6, 6);
    if s >= 0 {
        stat * (2 + s as u32) / 2
    } else {
        stat * 2 / (2 + (-s) as u32)
    }
}

#[derive(Clone)]
pub struct BattleEngine {
    pub dex: Arc<Dex>,
    pub config: RulesetConfig,
    pub state: BattleState,
    pub rng: Rng,
    /// Per-viewer incremental `PkAIEvent` buffers (`[p1, p2, spectator, omniscient]`).
    pub event_bufs: [Vec<PkAIEvent>; 4],
    /// Built-in player trackers synchronized automatically with `event_bufs[0..2]`.
    pub trackers: [Tracker; 2],
    /// Full omniscient PkAI log for replay archiving (optional, enabled via `record_log`).
    pub record_log: bool,
    pub full_log: Vec<PkAIEvent>,
    /// Queued remaining turn actions suspended during a mid-turn pivot (`U-turn`, `Volt Switch`,
    /// `Flip Turn`, `Parting Shot`, `Eject Button`) until replacement switches in.
    pending_queue: Vec<QueuedAction>,
    mid_turn_pivot: bool,
    /// Cached per-side action speed mirroring Showdown's `pokemon.speed` (updated only at
    /// `switchIn` pre-hazards, `commitChoices`, `battle.js:2444` before `move`, and `residual`).
    cached_speed: [i32; 2],
}

#[derive(Clone, Debug)]
struct QueuedAction {
    side: usize,
    order: u16,
    priority: i16,
    fractional_priority: i8,
    speed: i32,
    kind: QueuedKind,
}

#[derive(Clone, Debug)]
enum QueuedKind {
    Switch {
        to_mon: u8,
    },
    MegaEvo {
        mon_id: u8,
        target_species_idx: usize,
    },
    Move {
        mon_id: u8,
        move_slot: Option<u8>,
        is_struggle: bool,
    },
}

impl BattleEngine {
    pub fn new_from_teams(
        dex: Arc<Dex>,
        config: RulesetConfig,
        teams: [&str; 2],
        rng: Rng,
        record_log: bool,
    ) -> Result<Self, String> {
        let t0 = dex.parse_team(teams[0], config.level_cap)?;
        let t1 = dex.parse_team(teams[1], config.level_cap)?;
        Self::new_from_sets(dex, config, [t0, t1], rng, record_log)
    }

    pub fn new_from_sets(
        dex: Arc<Dex>,
        config: RulesetConfig,
        sets: [Vec<TeamSet>; 2],
        mut rng: Rng,
        record_log: bool,
    ) -> Result<Self, String> {
        let active_slots = config.shape.active_slots as usize;
        let mut sides_vec = Vec::with_capacity(2);
        for side_sets in &sets {
            let mut mons = Vec::with_capacity(side_sets.len());
            for (i, s) in side_sets
                .iter()
                .take(config.shape.team_size as usize)
                .enumerate()
            {
                mons.push(PokemonState::from_set(i as u8, s, &dex, &config, &mut rng)?);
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
        };
        let mut engine = Self {
            dex,
            config,
            state,
            rng,
            event_bufs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            trackers: [Tracker::new(0), Tracker::new(1)],
            record_log,
            full_log: Vec::new(),
            pending_queue: Vec::new(),
            mid_turn_pivot: false,
            cached_speed: [0, 0],
        };
        engine.emit_initial_events();
        Ok(engine)
    }

    fn emit_to(&mut self, viewer_idx: usize, ev: PkAIEvent) {
        if viewer_idx < 2 {
            self.trackers[viewer_idx].feed(&ev, &self.dex);
        }
        if viewer_idx == 3 && self.record_log {
            self.full_log.push(ev.clone());
        }
        self.event_bufs[viewer_idx].push(ev);
    }

    fn emit_public(&mut self, ev: PkAIEvent) {
        let viewers = [
            Viewer::P1,
            Viewer::P2,
            Viewer::Spectator,
            Viewer::Omniscient,
        ];
        let hp_rounding = HpRounding::for_status_ruleset(self.config.status_ruleset);
        let ots = self.config.open_team_sheets;
        for (vi, v) in viewers.iter().enumerate() {
            if let Some(filtered) = filter_event_for_viewer(&ev, *v, hp_rounding, ots) {
                self.emit_to(vi, filtered);
            }
        }
    }

    fn emit_initial_events(&mut self) {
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
        self.emit_public(omniscient_start);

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
        self.emit_public(PkAIEvent::TeamPreview {
            teams: [p1_team, p2_team],
        });
        self.emit_requests();
    }

    pub fn needs_action(&self, side: usize) -> bool {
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
        let mut mask = [false; BATTLE_ACTION_DIM];
        match self.state.phase {
            Phase::TeamPreview | Phase::Terminal => {
                mask[ACT_NOOP] = true;
                return mask;
            }
            Phase::ForceSwitch => {
                if !self.state.sides[side].pending_force_switch {
                    mask[ACT_NOOP] = true;
                    return mask;
                }
                for mid in self.state.sides[side].bench_alive_mon_ids() {
                    if (mid as usize) < 6 {
                        mask[ACT_SWITCH_BASE + mid as usize] = true;
                    }
                }
                if !mask.iter().any(|&x| x) {
                    mask[ACT_NOOP] = true;
                }
                return mask;
            }
            Phase::Turn => {}
        }

        let Some(active) = self.state.sides[side].active_mon(0) else {
            mask[ACT_NOOP] = true;
            return mask;
        };
        // Recharge turn (`Hyper Beam`, `Giga Impact`, etc.): ONLY slot 0 (`move 1` = `recharge`), no switch/Mega!
        if active.must_recharge {
            mask[ACT_MOVE_BASE] = true;
            return mask;
        }
        // Locked multi-turn move (`Outrage`, `Thrash`, `Petal Dance`, `Raging Fury`): ONLY locked slot, no switch/Mega!
        if active.locked_move_turns > 0 {
            if let Some(lslot) = active.locked_move_slot {
                if (lslot as usize) < 4 {
                    mask[ACT_MOVE_BASE + lslot as usize] = true;
                    return mask;
                }
            }
        }
        let can_mega = active
            .can_mega_evolve(&self.dex, self.state.sides[side].mega_used, &self.config)
            .is_some();
        let has_av = active.item_id(&self.dex) == "assaultvest";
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

        let mut any_move = false;
        for (slot, ms) in active.moves.iter().enumerate().take(4) {
            if ms.pp == 0 || ms.disabled {
                continue;
            }
            if let Some(locked) = active.choice_locked_slot {
                if locked as usize != slot {
                    continue;
                }
            }
            if let Some(em) = encore_midx {
                if ms.move_idx != em {
                    continue;
                }
            }
            if disable_midx == Some(ms.move_idx) {
                continue;
            }
            let md = &self.dex.moves[ms.move_idx];
            if md.category == MoveCategory::Status && (has_av || taunted) {
                continue;
            }
            if matches!(md.id.as_str(), "firstimpression" | "fakeout")
                && active.active_move_actions > 0
            {
                continue;
            }
            if gravity && md.gravity_blocked {
                continue;
            }
            if throat_chopped && md.sound {
                continue;
            }
            if heal_blocked && md.heal_flag {
                continue;
            }
            mask[ACT_MOVE_BASE + slot] = true;
            any_move = true;
            if can_mega {
                mask[ACT_MEGA_MOVE_BASE + slot] = true;
            }
        }
        if !any_move {
            mask[ACT_STRUGGLE] = true;
        }

        // Legal switches (Shed Shell always escapes trapping)
        if !self.is_trapped(side) {
            for mid in self.state.sides[side].bench_alive_mon_ids() {
                if (mid as usize) < 6 {
                    mask[ACT_SWITCH_BASE + mid as usize] = true;
                }
            }
        }

        mask
    }

    fn is_trapped(&self, side: usize) -> bool {
        let Some(active) = self.state.sides[side].active_mon(0) else {
            return false;
        };
        if active.fainted
            || active.item_id(&self.dex) == "shedshell"
            || active.ability_id(&self.dex) == "runaway"
            || active.has_type(TypeId::Ghost)
        {
            return false;
        }
        if active.trapped_by_move || active.partially_trapped_turns > 0 {
            return true;
        }
        let opp = 1 - side;
        if let Some(opp_mon) = self.state.sides[opp].active_mon(0) {
            if !opp_mon.fainted
                && opp_mon.ability_id(&self.dex) == "shadowtag"
                && active.ability_id(&self.dex) != "shadowtag"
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

    fn emit_requests(&mut self) {
        if self.state.phase == Phase::Terminal {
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
            let locked_or_recharge = self.state.sides[side]
                .active_mon(0)
                .is_some_and(|p| p.must_recharge || p.locked_move_turns > 0);
            let trapped =
                self.state.phase == Phase::Turn && (self.is_trapped(side) || locked_or_recharge);
            let mut own_stats = Vec::new();
            for p in &self.state.sides[side].pokemon {
                if (p.mon_id as usize) < 6
                    && self.trackers[side].sides[0].mons[p.mon_id as usize].known_stats
                        != Some(p.stats)
                {
                    own_stats.push((pk_mon(p.mon_id), p.stats));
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
                own_move_pp: Vec::new(),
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
    pub fn step_indices(&mut self, actions: [usize; 2]) -> Result<(), String> {
        match self.state.phase {
            Phase::Terminal => Ok(()),
            Phase::TeamPreview => {
                let mut orders: [Vec<MonId>; 2] = [Vec::new(), Vec::new()];
                for side in 0..2 {
                    let mask = self.legal_preview_mask(side);
                    if actions[side] >= PREVIEW_ACTION_DIM || !mask[actions[side]] {
                        return Err(format!(
                            "illegal preview action {} for side {}",
                            actions[side], side
                        ));
                    }
                    orders[side] = preview_index_to_order(actions[side])
                        .unwrap()
                        .into_iter()
                        .map(pk_mon)
                        .collect();
                }
                self.step_actions([
                    PkAIAction::TeamSelect {
                        order: orders[0].clone(),
                    },
                    PkAIAction::TeamSelect {
                        order: orders[1].clone(),
                    },
                ])
            }
            Phase::Turn | Phase::ForceSwitch => {
                let mut parsed = [PkAIAction::Noop, PkAIAction::Noop];
                for side in 0..2 {
                    let mask = self.legal_battle_mask(side);
                    let act_i = if self.needs_action(side) {
                        actions[side]
                    } else {
                        ACT_NOOP
                    };
                    if act_i >= BATTLE_ACTION_DIM || !mask[act_i] {
                        return Err(format!(
                            "illegal battle action {} for side {} in phase {:?}",
                            act_i, side, self.state.phase
                        ));
                    }
                    parsed[side] =
                        singles_63::decode_battle_action(act_i, self.config.gimmick).unwrap();
                }
                self.step_actions(parsed)
            }
        }
    }

    /// Step with canonical `PkAIAction` pair `[a0, a1]`.
    pub fn step_actions(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        if self.state.phase == Phase::Terminal {
            return Ok(());
        }
        // Record private Choice events strictly for own viewer & omniscient replay (never opponent!)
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
        match self.state.phase {
            Phase::Terminal => Ok(()),
            Phase::TeamPreview => self.resolve_team_preview(actions),
            Phase::ForceSwitch => self.resolve_force_switch(actions),
            Phase::Turn => self.resolve_turn(actions),
        }
    }

    fn resolve_team_preview(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        let bring = self.config.shape.bring_size as usize;
        for (side, action) in actions.iter().enumerate() {
            let order: Vec<u8> = match action {
                PkAIAction::TeamSelect { order } => order.iter().map(|m| m.as_u8()).collect(),
                other => {
                    return Err(format!(
                        "expected TeamSelect for side {side}, got {other:?}"
                    ))
                }
            };
            if order.len() != bring {
                return Err(format!(
                    "side {side} team_select length {} != {bring}",
                    order.len()
                ));
            }
            let team_len = self.state.sides[side].pokemon.len();
            let mut seen = [false; 6];
            for &mid in &order {
                if (mid as usize) >= team_len || seen[mid as usize] {
                    return Err(format!(
                        "invalid or duplicate mon_id {mid} in side {side} order"
                    ));
                }
                seen[mid as usize] = true;
            }
            for p in &mut self.state.sides[side].pokemon {
                p.brought = false;
                p.is_active = false;
            }
            self.state.sides[side].party_order = order.clone();
            for &mid in &order {
                self.state.sides[side].pokemon[mid as usize].brought = true;
            }
        }

        // Exact Showdown `BattleQueue.sort` during Team Preview commit: each brought slot `pos`
        // creates a `team` action with `(order=1, priority=-pos, speed=mon.stats[5])`.
        // Whenever both sides' mon at the same picked slot `pos` tie in raw Speed, `speedSort`
        // performs a 2-element `PRNG.shuffle` (`rng.random(2)`).
        let bring = self.config.shape.bring_size as usize;
        for pos in 0..bring {
            let s0 =
                self.state.sides[0].pokemon[self.state.sides[0].party_order[pos] as usize].stats[5];
            let s1 =
                self.state.sides[1].pokemon[self.state.sides[1].party_order[pos] as usize].stats[5];
            if s0 == s1 {
                let _ = self.rng.random(2);
            }
        }

        // Send leads onto the field simultaneously, then trigger `runSwitch` in exact Showdown order
        let leads = [
            self.state.sides[0].party_order[0],
            self.state.sides[1].party_order[0],
        ];
        for (side, &lead) in leads.iter().enumerate() {
            self.switch_in_mon(side, lead, "lead", false);
        }
        // `switchIn` inserts two `runSwitch` actions into BattleQueue; if leads tie in speed,
        // `BattleQueue.insertChoice` draws 1 `rng.random(2)` to break the tie.
        if self.cached_speed[0] == self.cached_speed[1] {
            let _ = self.rng.random(2);
        }
        self.trigger_simultaneous_switch_in_abilities(&[0, 1]);
        for side in 0..2 {
            self.check_switch_in_items(side);
        }
        self.flush_reactive_herbs();
        self.each_event_update(); // end of `runSwitch` action (`runAction:2399`)
                                  // Exact Showdown `start() -> endTurn()` transition into Turn 1: leads enter Turn 1 with `activeTurns = 1`!
        for side_state in &mut self.state.sides {
            if let Some(mon) = side_state.active_mon_mut(0) {
                mon.active_turns = 1;
            }
        }

        self.state.field.turn = 1;
        self.state.phase = Phase::Turn;
        self.emit_public(PkAIEvent::Turn { turn: 1 });
        self.emit_requests();
        Ok(())
    }

    fn resolve_force_switch(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        let both_forcing =
            self.state.sides[0].pending_force_switch && self.state.sides[1].pending_force_switch;
        if both_forcing && self.cached_speed[0] == self.cached_speed[1] {
            // `BattleQueue.sort` tie-break for simultaneous `instaswitch` actions
            let _ = self.rng.random(2);
        }
        let mut switched_sides = Vec::new();
        for (side, action) in actions.iter().enumerate() {
            if !self.state.sides[side].pending_force_switch {
                continue;
            }
            let to_mon = match action {
                PkAIAction::Switch { to_mon, .. } => to_mon.as_u8(),
                other => return Err(format!("expected Switch for side {side}, got {other:?}")),
            };
            let valid = self.state.sides[side]
                .bench_alive_mon_ids()
                .contains(&to_mon);
            if !valid {
                return Err(format!(
                    "mon_id {to_mon} is not a legal switch target for side {side}"
                ));
            }
            self.state.sides[side].pending_force_switch = false;
            if self.mid_turn_pivot {
                self.trigger_switch_out_abilities(side);
            }
            let reason = if self.mid_turn_pivot {
                "pivot"
            } else {
                "switch"
            };
            self.switch_in_mon(side, to_mon, reason, true);
            switched_sides.push(side);
        }

        if !switched_sides.is_empty() {
            if switched_sides.len() == 2 && self.cached_speed[0] == self.cached_speed[1] {
                // `BattleQueue.insertChoice` tie-break for the two queued `runSwitch` actions
                let _ = self.rng.random(2);
            }
            // End of last `instaswitch` action (`battle.js:2399`)
            self.each_event_update();
            // `BattleActions.runSwitch` (`speedSort(getAllActive(true))` + `fieldEvent('SwitchIn')`)
            self.trigger_simultaneous_switch_in_abilities(&switched_sides);
            for &s in &switched_sides {
                self.check_switch_in_items(s);
            }
            self.flush_reactive_herbs();
            // End of `runSwitch` action (`battle.js:2399`)
            self.each_event_update();
        }

        // If we paused mid-turn for a pivot (`U-turn`/`Volt Switch`/`Flip Turn`/`Parting Shot`),
        // resume the remaining queued actions (e.g. slower opponent's move) before Residual!
        if self.mid_turn_pivot {
            if self.check_winner().is_some() {
                self.mid_turn_pivot = false;
                self.pending_queue.clear();
                self.finish_battle("ko");
                self.emit_requests();
                return Ok(());
            }
            // If entry hazards fainted the pivot replacement, ask for another ForceSwitch first!
            let mut need_another = false;
            for &side in &switched_sides {
                let dead = self.state.sides[side]
                    .active_mon(0)
                    .is_none_or(|p| p.fainted);
                if dead && !self.state.sides[side].bench_alive_mon_ids().is_empty() {
                    self.state.sides[side].pending_force_switch = true;
                    need_another = true;
                }
            }
            if need_another {
                self.state.phase = Phase::ForceSwitch;
                self.emit_requests();
                return Ok(());
            }
            self.mid_turn_pivot = false;
            let mut rem = std::mem::take(&mut self.pending_queue);
            if matches!(rem.first().map(|q| &q.kind), Some(QueuedKind::Move { .. })) {
                self.update_cached_speeds();
                for item in &mut rem {
                    item.speed = self.cached_speed[item.side];
                }
                self.sort_queue(&mut rem);
            }
            return self.execute_action_queue(rem);
        }

        // Check if entry hazards caused a faint
        if self.check_terminal_or_force_switch() {
            self.emit_requests();
            return Ok(());
        }

        self.advance_to_next_turn();
        Ok(())
    }

    fn trigger_switch_out_abilities(&mut self, side: usize) {
        let mut private_cure: Option<(u8, String)> = None;
        let mut private_heal: Option<(u8, u16, u16)> = None;
        if let Some(cur) = self.state.sides[side].active_mon_mut(0) {
            let ab = cur.ability_id(&self.dex).to_string();
            let mid = cur.mon_id;
            if ab == "naturalcure" && cur.status != Status::None {
                let old_st = cur.status.as_str().to_string();
                cur.status = Status::None;
                cur.status_turns = 0;
                private_cure = Some((mid, old_st));
            }
            if ab == "regenerator" && !cur.fainted && cur.hp < cur.max_hp {
                let heal = (cur.max_hp / 3).max(1);
                cur.hp = (cur.hp + heal).min(cur.max_hp);
                private_heal = Some((mid, cur.hp, cur.max_hp));
            }
        }
        // Bench Regenerator / Natural Cure updates are private to `side` (matching Showdown `|request|`)
        if let Some((mid, old_st)) = private_cure {
            let ev = PkAIEvent::CureStatus {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mid),
                status: pk_status(&old_st),
                source: "naturalcure".to_string(),
            };
            self.emit_to(side, ev.clone());
            self.emit_to(3, ev);
        }
        if let Some((mid, hp_n, hp_d)) = private_heal {
            let ev = PkAIEvent::Heal {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mid),
                hp_num: hp_n,
                hp_den: hp_d,
                source: "regenerator".to_string(),
            };
            self.emit_to(side, ev.clone());
            self.emit_to(3, ev);
        }
    }

    fn resolve_turn(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        // Reset per-turn flags
        for side_state in &mut self.state.sides {
            if let Some(mon) = side_state.active_mon_mut(0) {
                mon.protected = false;
                mon.protect_kind = ProtectKind::None;
                mon.enduring = false;
                mon.flinched = false;
                mon.chilly_reception_vol = false;
                mon.moved_this_turn = false;
                mon.roost_grounded = false;
                mon.damaged_by_foe_this_turn = false;
                mon.hurt_this_turn = false;
                mon.stats_raised_this_turn = false;
                mon.stats_lowered_this_turn = false;
            }
        }

        // Build ActionQueue (`commitChoices` refreshes cached speeds first)
        self.update_cached_speeds();
        let mut queue: Vec<QueuedAction> = Vec::with_capacity(4);
        for (side, action) in actions.iter().enumerate() {
            let speed = self.cached_speed[side];
            match action {
                PkAIAction::Switch { to_mon, .. } => {
                    queue.push(QueuedAction {
                        side,
                        order: 103,
                        priority: 0,
                        fractional_priority: 0,
                        speed,
                        kind: QueuedKind::Switch {
                            to_mon: to_mon.as_u8(),
                        },
                    });
                }
                PkAIAction::Move {
                    move_slot, gimmick, ..
                } => {
                    let move_slot = move_slot.as_u8();
                    if *gimmick == GimmickChoice::Mega {
                        if let Some(mon) = self.state.sides[side].active_mon(0) {
                            if let Some(mega_sp) = mon.can_mega_evolve(
                                &self.dex,
                                self.state.sides[side].mega_used,
                                &self.config,
                            ) {
                                queue.push(QueuedAction {
                                    side,
                                    order: 104,
                                    priority: 0,
                                    fractional_priority: 0,
                                    speed,
                                    kind: QueuedKind::MegaEvo {
                                        mon_id: mon.mon_id,
                                        target_species_idx: mega_sp,
                                    },
                                });
                            }
                        }
                    }
                    let prio = self.move_priority(side, Some(move_slot));
                    let mut frac_prio = 0i8;
                    // Exact Showdown battle-queue.ts:249: Quick Claw / Quick Draw / Stall `onFractionalPriority`
                    // Quick Draw runs on non-Status moves (30%), Quick Claw runs on all moves (20%), Stall returns -0.1
                    let (ab_id, item_id, is_status_mv) = self.state.sides[side]
                        .active_mon(0)
                        .map(|p| {
                            let is_st = p.moves.get(move_slot as usize).is_some_and(|ms| {
                                self.dex.moves[ms.move_idx].category == MoveCategory::Status
                            });
                            (
                                p.ability_id(&self.dex).to_string(),
                                p.item_id(&self.dex).to_string(),
                                is_st,
                            )
                        })
                        .unwrap_or_default();
                    if ab_id == "quickdraw" && !is_status_mv && self.rng.chance(3, 10) {
                        frac_prio = 1;
                    } else if ab_id == "stall" {
                        frac_prio = -1;
                    }
                    if frac_prio <= 0 && item_id == "quickclaw" && self.rng.chance(1, 5) {
                        frac_prio = 1;
                        if let Some(mid) = self.state.sides[side].active[0] {
                            self.emit_public(PkAIEvent::RevealItem {
                                side: pk_side(side),
                                slot: Slot::A,
                                mon_id: pk_mon(mid),
                                item: "quickclaw".to_string(),
                                state: ItemState::Held,
                            });
                        }
                    }
                    let queued_mid = self.state.sides[side].active[0].unwrap_or(0);
                    queue.push(QueuedAction {
                        side,
                        order: 200,
                        priority: prio,
                        fractional_priority: frac_prio,
                        speed,
                        kind: QueuedKind::Move {
                            mon_id: queued_mid,
                            move_slot: Some(move_slot),
                            is_struggle: false,
                        },
                    });
                    // `Chilly Reception` `priorityChargeCallback` adds `chillyreception` volatile (`duration=1`) in `beforeTurn`
                    if let Some(mon) = self.state.sides[side].active_mon_mut(0) {
                        if mon
                            .moves
                            .get(move_slot as usize)
                            .is_some_and(|ms| self.dex.moves[ms.move_idx].id == "chillyreception")
                        {
                            mon.chilly_reception_vol = true;
                        }
                    }
                }
                PkAIAction::Struggle { .. } => {
                    let queued_mid = self.state.sides[side].active[0].unwrap_or(0);
                    queue.push(QueuedAction {
                        side,
                        order: 200,
                        priority: 0,
                        fractional_priority: 0,
                        speed,
                        kind: QueuedKind::Move {
                            mon_id: queued_mid,
                            move_slot: None,
                            is_struggle: true,
                        },
                    });
                }
                _ => {}
            }
        }

        self.sort_queue(&mut queue);
        // Exact Showdown `beforeTurn` action (order=100, runs before switches/moves):
        // calls `eachEvent('BeforeTurn')` + end-of-action `eachEvent('Update')`,
        // then `battle.js:2443` re-sorts the queue if the next action is a `move`.
        self.each_event_update();
        self.each_event_update();
        if matches!(
            queue.first().map(|q| &q.kind),
            Some(QueuedKind::Move { .. })
        ) {
            self.update_cached_speeds();
            for rem in &mut queue {
                rem.speed = self.cached_speed[rem.side];
            }
            self.sort_queue(&mut queue);
        }
        self.execute_action_queue(queue)
    }

    fn execute_action_queue(&mut self, mut queue: Vec<QueuedAction>) -> Result<(), String> {
        // Execute queue dynamically (re-evaluating speed after Mega / paralysis / Tailwind / Trick Room)
        let mut idx = 0;
        while idx < queue.len() {
            let item = queue[idx].clone();
            idx += 1;

            match item.kind {
                QueuedKind::Switch { to_mon } => {
                    self.each_event_update(); // `runPursuitActivation` `eachEvent('Update')` before switch-out
                    self.trigger_switch_out_abilities(item.side);
                    self.switch_in_mon(item.side, to_mon, "switch", true);
                    self.each_event_update(); // end of `switch` action
                    self.each_event_update_pre_faint(); // `runSwitch` speedSort(getAllActive(true))
                    self.check_healing_wish(item.side);
                    self.trigger_switch_in_ability(item.side);
                    self.check_switch_in_items(item.side);
                    self.flush_reactive_herbs();
                    self.each_event_update(); // end of `runSwitch` action
                    if matches!(
                        queue.get(idx).map(|q| &q.kind),
                        Some(QueuedKind::Move { .. })
                    ) {
                        self.update_cached_speeds();
                        for rem in &mut queue[idx..] {
                            rem.speed = self.cached_speed[rem.side];
                        }
                        self.sort_queue(&mut queue[idx..]);
                    }
                }
                QueuedKind::MegaEvo {
                    mon_id,
                    target_species_idx,
                } => {
                    self.perform_mega_evolution(item.side, mon_id, target_species_idx);
                    self.flush_reactive_herbs();
                    self.each_event_update(); // end of `megaEvo` action
                                              // Recompute speeds of remaining actions (Gen 8+/Champions uses post-Mega speed)
                    if matches!(
                        queue.get(idx).map(|q| &q.kind),
                        Some(QueuedKind::Move { .. })
                    ) {
                        self.update_cached_speeds();
                        for rem in &mut queue[idx..] {
                            rem.speed = self.cached_speed[rem.side];
                        }
                        self.sort_queue(&mut queue[idx..]);
                    }
                }
                QueuedKind::Move {
                    mon_id: queued_mon_id,
                    move_slot,
                    is_struggle,
                } => {
                    // Cancel queued move if mon fainted or was dragged/switched out mid-turn (Roar / Dragon Tail / Red Card)
                    let active_alive = self.state.sides[item.side].active[0].is_some_and(|aid| {
                        aid == queued_mon_id
                            && !self.state.sides[item.side].pokemon[aid as usize].fainted
                    });
                    if !active_alive {
                        continue;
                    }
                    let mut eff_slot = move_slot;
                    let mut eff_struggle = is_struggle;
                    // If Encore landed earlier this turn (and wasn't cured by Mental Herb), redirect move!
                    if !eff_struggle {
                        if let Some(mon) = self.state.sides[item.side].active_mon(0) {
                            if mon.encore_turns > 0 {
                                if let Some(em_idx) = mon.encore_move_idx {
                                    if let Some(eslot) = mon
                                        .moves
                                        .iter()
                                        .position(|ms| ms.move_idx == em_idx && ms.pp > 0)
                                    {
                                        eff_slot = Some(eslot as u8);
                                    } else {
                                        eff_slot = None;
                                        eff_struggle = true;
                                    }
                                }
                            }
                        }
                    }
                    let opp_pending_move: Option<(MoveCategory, i16)> =
                        queue[idx..].iter().find_map(|q| {
                            if q.side == 1 - item.side {
                                if let QueuedKind::Move {
                                    mon_id: omid,
                                    move_slot: oslot,
                                    is_struggle: ostrug,
                                } = q.kind
                                {
                                    if self.state.sides[q.side].active[0] != Some(omid) {
                                        return None;
                                    }
                                    if ostrug {
                                        return Some((MoveCategory::Physical, q.priority));
                                    }
                                    let om = self.state.sides[q.side].active_mon(0)?;
                                    let ms = om.moves.get(oslot? as usize)?;
                                    return Some((
                                        self.dex.moves[ms.move_idx].category,
                                        q.priority,
                                    ));
                                }
                            }
                            None
                        });
                    let switch_flags =
                        self.execute_move(item.side, eff_slot, eff_struggle, opp_pending_move);
                    // Ensure Self-Destruct / Explosion fainted user has boosts/status cleared after move completes
                    if let Some(m) = self.state.sides[item.side].active_mon_mut(0) {
                        if m.fainted {
                            m.boosts = [0; 7];
                            m.status = Status::None;
                            m.status_turns = 0;
                        }
                    }
                    self.flush_reactive_herbs();
                    if self.check_winner().is_some() {
                        self.pending_queue.clear();
                        self.mid_turn_pivot = false;
                        self.finish_battle("ko");
                        self.emit_requests();
                        return Ok(());
                    }
                    self.each_event_update(); // end of `move` action (`runAction:2399`)
                                              // Mid-turn switches (U-turn / Volt Switch / Flip Turn / Parting Shot / Eject Button):
                                              // Note: in Gen 9 / Champions Showdown, U-turn hitting Eject Button sets switchFlag on BOTH sides!
                    let mut any_mid_switch = false;
                    for (p_side, &flag) in switch_flags.iter().enumerate() {
                        if flag && !self.state.sides[p_side].bench_alive_mon_ids().is_empty() {
                            self.state.sides[p_side].pending_force_switch = true;
                            any_mid_switch = true;
                        }
                    }
                    if any_mid_switch {
                        // Showdown `battle.js:2424`: `runPursuitActivation` runs `eachEvent('Update')`
                        // before emitting the mid-turn pivot switch request!
                        self.each_event_update();
                        self.pending_queue = queue[idx..]
                            .iter()
                            .filter(|q| !self.state.sides[q.side].pending_force_switch)
                            .cloned()
                            .collect();
                        self.mid_turn_pivot = true;
                        self.state.phase = Phase::ForceSwitch;
                        self.emit_requests();
                        return Ok(());
                    }
                    // Update speeds before next `move` (`battle.js:2443-2449`)
                    if matches!(
                        queue.get(idx).map(|q| &q.kind),
                        Some(QueuedKind::Move { .. })
                    ) {
                        self.update_cached_speeds();
                        for rem in &mut queue[idx..] {
                            rem.speed = self.cached_speed[rem.side];
                        }
                        self.sort_queue(&mut queue[idx..]);
                    }
                }
            }

            if self.check_winner().is_some() {
                self.pending_queue.clear();
                self.mid_turn_pivot = false;
                self.finish_battle("ko");
                self.emit_requests();
                return Ok(());
            }
        }

        // Residual phase
        self.run_residual_phase();

        if self.check_terminal_or_force_switch() {
            self.emit_requests();
            return Ok(());
        }

        self.advance_to_next_turn();
        Ok(())
    }

    fn advance_to_next_turn(&mut self) {
        if self.state.field.turn >= self.config.max_turns {
            self.finish_battle("turn_limit");
            self.emit_requests();
            return;
        }
        for side in 0..2 {
            if let Some(mon) = self.state.sides[side].active_mon_mut(0) {
                mon.first_turn_active = false;
                mon.active_turns = mon.active_turns.saturating_add(1);
            }
            // Exact Showdown `Battle.endTurn` (`battle.js:1418`): `runEvent('DisableMove', pokemon)`
            // calls `speedSort(handlers)` whenever a live active mon has >=2 volatile `onDisableMove`
            // handlers (Items like Assault Vest and field conditions like Gravity have distinct sort keys!).
            if let Some(mon) = self.state.sides[side].active_mon(0) {
                if !mon.fainted {
                    let mut n_disable = 0usize;
                    if mon.choice_locked_slot.is_some() {
                        n_disable += 1;
                    }
                    if mon.taunt_turns > 0 {
                        n_disable += 1;
                    }
                    if mon.encore_turns > 0 {
                        n_disable += 1;
                    }
                    if mon.disable_turns > 0 {
                        n_disable += 1;
                    }
                    if mon.throat_chop_turns > 0 {
                        n_disable += 1;
                    }
                    if mon.heal_block_turns > 0 {
                        n_disable += 1;
                    }
                    if n_disable > 1 {
                        let mut dummy = [0u8; 8];
                        self.rng.shuffle(&mut dummy[..n_disable], 0, n_disable);
                    }
                }
            }
        }
        self.state.field.turn += 1;
        self.state.phase = Phase::Turn;
        self.emit_public(PkAIEvent::Turn {
            turn: self.state.field.turn,
        });
        self.emit_requests();
    }

    fn check_winner(&self) -> Option<u8> {
        let a0 = self.state.sides[0].alive_brought_count();
        let a1 = self.state.sides[1].alive_brought_count();
        match (a0 == 0, a1 == 0) {
            (true, true) => Some(2), // tie sentinel
            (true, false) => Some(1),
            (false, true) => Some(0),
            (false, false) => None,
        }
    }

    fn finish_battle(&mut self, reason: &str) {
        let w = self.check_winner().filter(|&x| x < 2);
        self.state.winner = w;
        self.state.end_reason = Some(reason.to_string());
        self.state.phase = Phase::Terminal;
        self.emit_public(PkAIEvent::EndBattle {
            winner: w.map(|s| pk_side(s as usize)),
            turns: self.state.field.turn,
            reason: EndReason::parse(reason),
        });
    }

    fn check_terminal_or_force_switch(&mut self) -> bool {
        if self.check_winner().is_some() {
            self.finish_battle("ko");
            return true;
        }
        let mut need_switch = false;
        for side_state in &mut self.state.sides {
            let active_dead = side_state.active_mon(0).is_none_or(|p| p.fainted);
            if active_dead && !side_state.bench_alive_mon_ids().is_empty() {
                side_state.pending_force_switch = true;
                need_switch = true;
            }
        }
        if need_switch {
            self.state.phase = Phase::ForceSwitch;
            return true;
        }
        false
    }

    /// Sort action queue by `(order ASC, priority DESC, fractional_priority DESC, speed DESC)` with Showdown tie-shuffle.
    fn sort_queue(&mut self, items: &mut [QueuedAction]) {
        if items.len() <= 1 {
            return;
        }
        items.sort_by(|a, b| {
            a.order
                .cmp(&b.order)
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| b.fractional_priority.cmp(&a.fractional_priority))
                .then_with(|| b.speed.cmp(&a.speed))
        });
        let mut i = 0;
        while i < items.len() {
            let mut j = i + 1;
            while j < items.len()
                && items[j].order == items[i].order
                && items[j].priority == items[i].priority
                && items[j].fractional_priority == items[i].fractional_priority
                && items[j].speed == items[i].speed
            {
                j += 1;
            }
            if j - i > 1 {
                self.rng.shuffle(items, i, j);
            }
            i = j;
        }
    }

    fn effective_weather(&self) -> Weather {
        for s in 0..2 {
            if let Some(m) = self.state.sides[s].active_mon(0) {
                if !m.fainted && matches!(m.ability_id(&self.dex), "cloudnine" | "airlock") {
                    return Weather::None;
                }
            }
        }
        self.state.field.weather
    }

    fn effective_speed_raw(&self, side: usize) -> u32 {
        let Some(mon) = self.state.sides[side].active_mon(0) else {
            return 0;
        };
        let mut spe = apply_boost(mon.stats[5] as u32, mon.boosts[4]);
        let ab = mon.ability_id(&self.dex);
        let item = mon.item_id(&self.dex);
        let weather = self.effective_weather();

        // Weather, terrain, status, Unburden, Slow Start speed abilities
        match ab {
            "swiftswim" if weather == Weather::Rain => spe = modify_frac(spe, 2, 1),
            "chlorophyll" if weather == Weather::Sun => spe = modify_frac(spe, 2, 1),
            "sandrush" if weather == Weather::Sand => spe = modify_frac(spe, 2, 1),
            "slushrush" if weather == Weather::Snow => spe = modify_frac(spe, 2, 1),
            "surgesurfer" if self.state.field.terrain == Terrain::Electric => {
                spe = modify_frac(spe, 2, 1)
            }
            "unburden" if mon.unburden && item.is_empty() => spe = modify_frac(spe, 2, 1),
            "quickfeet" if mon.status != Status::None => spe = modify_frac(spe, 3, 2),
            "slowstart" if mon.slow_start_turns > 0 => spe = modify_frac(spe, 1, 2),
            _ => {}
        }
        if item == "choicescarf" {
            spe = modify_frac(spe, 3, 2);
        } else if item == "ironball" {
            spe = modify_frac(spe, 1, 2);
        }
        if self.state.sides[side].tailwind > 0 {
            spe = modify_frac(spe, 2, 1);
        }
        if mon.status == Status::Par && ab != "quickfeet" {
            spe = modify_frac(spe, 1, 2);
        }
        spe.min(10_000)
    }

    /// Trick Room-aware action speed (Champions removes Trick Room underflow: `speed = -speed`).
    fn effective_action_speed(&self, side: usize) -> i32 {
        let raw = self.effective_speed_raw(side) as i32;
        if self.state.field.trick_room > 0 {
            -raw
        } else {
            raw
        }
    }

    fn move_priority(&self, side: usize, move_slot: Option<u8>) -> i16 {
        let Some(slot) = move_slot else { return 0 };
        let Some(mon) = self.state.sides[side].active_mon(0) else {
            return 0;
        };
        let Some(ms) = mon.moves.get(slot as usize) else {
            return 0;
        };
        let mv = &self.dex.moves[ms.move_idx];
        let mut prio = mv.priority as i16;
        let ab = mon.ability_id(&self.dex);
        if ab == "prankster" && mv.category == MoveCategory::Status {
            prio += 1;
        }
        if ab == "galewings" && mv.move_type == TypeId::Flying && mon.hp == mon.max_hp {
            prio += 1;
        }
        if mv.id == "grassyglide"
            && self.state.field.terrain == Terrain::Grassy
            && self.is_grounded(mon)
        {
            prio += 1;
        }
        prio
    }

    fn is_grounded(&self, mon: &PokemonState) -> bool {
        if self.state.field.gravity > 0
            || mon.roost_grounded
            || mon.item_id(&self.dex) == "ironball"
        {
            return true;
        }
        if mon.has_type(TypeId::Flying) {
            return false;
        }
        if mon.ability_id(&self.dex) == "levitate" {
            return false;
        }
        if mon.item_id(&self.dex) == "airballoon" {
            return false;
        }
        true
    }

    fn switch_in_mon(&mut self, side: usize, to_mon: u8, reason: &str, apply_hazards: bool) {
        if let Some(prev_id) = self.state.sides[side].active[0] {
            if prev_id != to_mon {
                let prev = &mut self.state.sides[side].pokemon[prev_id as usize];
                prev.clear_volatiles_on_switch_out();
                // Restore base species types on switch-out (reverts Protean / Libero / Soak / Magic Powder)
                let sp = &self.dex.species[prev.species_idx];
                prev.types = sp.types;
                prev.has_second_type = sp.has_second_type;
                // Trapping moves (Mean Look / Block / Spirit Shackle / Jaw Lock / partiallytrapped) release foe on trapper switch-out
                if let Some(opp_mon) = self.state.sides[1 - side].active_mon_mut(0) {
                    opp_mon.trapped_by_move = false;
                    opp_mon.partially_trapped_turns = 0;
                    opp_mon.partially_trapped_band = false;
                }
            }
        }
        // Keep Showdown's live party_order in sync (swap slot 0 with `to_mon`'s position)
        if let Some(pos) = self.state.sides[side]
            .party_order
            .iter()
            .position(|&m| m == to_mon)
        {
            self.state.sides[side].party_order.swap(0, pos);
        }
        self.state.sides[side].active[0] = Some(to_mon);
        let shed_sub = std::mem::take(&mut self.state.sides[side].pending_shed_tail_sub);
        let (sp_id, hp, max_hp, status_str) = {
            let mon = &mut self.state.sides[side].pokemon[to_mon as usize];
            mon.is_active = true;
            mon.first_turn_active = true;
            mon.protect_counter = 0;
            mon.choice_locked_slot = None;
            if shed_sub > 0 {
                mon.substitute_hp = shed_sub;
            }
            (
                self.dex.species[mon.species_idx].id.clone(),
                mon.hp,
                mon.max_hp,
                mon.status.as_str().to_string(),
            )
        };
        self.emit_public(PkAIEvent::Switch {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(to_mon),
            disguised_as: None,
            species: sp_id,
            hp_num: hp,
            hp_den: max_hp,
            status: pk_status_opt(&status_str),
            reason: reason.to_string(),
        });
        if shed_sub > 0 {
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(to_mon),
                volatile: "substitute".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
        }
        // Showdown `switchIn` caches the incoming Pokémon's speed BEFORE `runSwitch` hazards (Sticky Web)!
        self.cached_speed[side] = self.effective_action_speed(side);

        if apply_hazards {
            self.apply_entry_hazards(side);
        }
    }

    fn apply_entry_hazards(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_id(&self.dex) == "heavydutyboots" {
            return;
        }
        let magic_guard = mon.ability_id(&self.dex) == "magicguard";
        let grounded = self.is_grounded(mon);

        // Stealth Rock
        if self.state.sides[side].stealth_rock && !magic_guard {
            let eff = self
                .dex
                .type_effectiveness(TypeId::Rock, mon.types, mon.has_second_type)
                .unwrap_or(0);
            let denom = match eff {
                -2 => 32u16,
                -1 => 16,
                0 => 8,
                1 => 4,
                _ => 2,
            };
            let dmg = (mon.max_hp / denom).max(1);
            self.apply_direct_damage(side, dmg, "stealthrock", false, eff);
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                return;
            }
        }

        // Spikes
        let spikes = self.state.sides[side].spikes;
        if spikes > 0 && grounded && !magic_guard {
            let denom = match spikes {
                1 => 8u16,
                2 => 6,
                _ => 4,
            };
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let dmg = (max_hp / denom).max(1);
            self.apply_direct_damage(side, dmg, "spikes", false, 0);
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                return;
            }
        }

        // Toxic Spikes
        let tspikes = self.state.sides[side].toxic_spikes;
        if tspikes > 0 && grounded {
            let is_poison =
                self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Poison);
            if is_poison {
                self.state.sides[side].toxic_spikes = 0;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(side),
                    condition: "toxicspikes".to_string(),
                    layers: 0,
                    duration: None,
                });
            } else {
                let st = if tspikes >= 2 {
                    Status::Tox
                } else {
                    Status::Psn
                };
                self.try_inflict_status(side, st, "toxicspikes");
            }
        }

        // Sticky Web
        if self.state.sides[side].sticky_web && grounded {
            self.apply_stat_boost(side, 4, -1, true);
        }
        self.check_hp_berries(side);
    }

    fn trigger_simultaneous_switch_in_abilities(&mut self, sides: &[usize]) {
        // Exact Showdown `BattleActions.runSwitch` (`battle-actions.js:224-227`):
        // sorts `getAllActive(true)` via `speedSort` (setting `speedOrder`), then runs
        // `fieldEvent('SwitchIn', switchersIn)` in that exact order without re-shuffling.
        let mut all_active: Vec<(usize, i32)> = (0..2)
            .filter(|&s| self.state.sides[s].active[0].is_some())
            .map(|s| (s, self.cached_speed[s]))
            .collect();
        all_active.sort_by_key(|b| std::cmp::Reverse(b.1));
        if all_active.len() == 2 && all_active[0].1 == all_active[1].1 {
            self.rng.shuffle(&mut all_active, 0, 2);
        }
        for (s, _) in all_active {
            if sides.contains(&s) {
                self.check_healing_wish(s);
                self.trigger_switch_in_ability(s);
            }
        }
    }

    fn check_healing_wish(&mut self, side: usize) {
        if !self.state.sides[side].healing_wish {
            return;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let (needs_heal, max_hp, old_status) = {
            let m = &self.state.sides[side].pokemon[mon_id as usize];
            (
                !m.fainted && (m.hp < m.max_hp || m.status != Status::None),
                m.max_hp,
                m.status,
            )
        };
        if needs_heal {
            self.state.sides[side].healing_wish = false;
            self.emit_public(PkAIEvent::SlotCondition {
                side: pk_side(side),
                slot: Slot::A,
                condition: "healingwish".to_string(),
                active: false,
                source_mon: None,
                duration: None,
            });
            self.heal_mon(side, max_hp, "healingwish");
            if old_status != Status::None {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.status = Status::None;
                m.status_turns = 0;
                m.toxic_counter = 0;
                self.emit_public(PkAIEvent::CureStatus {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    status: pk_status(old_status.as_str()),
                    source: "healingwish".to_string(),
                });
            }
        }
    }

    fn trigger_switch_in_ability(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return;
        }
        let ab = mon.ability_id(&self.dex).to_string();
        let opp = 1 - side;

        match ab.as_str() {
            "intimidate" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                if let Some(oid) = self.state.sides[opp].active[0] {
                    let opp_ab = self.state.sides[opp].pokemon[oid as usize]
                        .ability_id(&self.dex)
                        .to_string();
                    let opp_sub = self.state.sides[opp].pokemon[oid as usize].substitute_hp > 0;
                    if !opp_sub {
                        if opp_ab == "guarddog" {
                            self.apply_stat_boost(opp, 0, 1, false);
                        } else if matches!(
                            opp_ab.as_str(),
                            "oblivious" | "owntempo" | "innerfocus" | "scrappy"
                        ) {
                            // Immune to Intimidate in Gen 8+/Champions!
                        } else {
                            let lowered = self.apply_stat_boost(opp, 0, -1, true);
                            if lowered {
                                if opp_ab == "rattled" {
                                    self.apply_stat_boost(opp, 4, 1, false);
                                }
                                let omon = &self.state.sides[opp].pokemon[oid as usize];
                                if !omon.fainted
                                    && omon.item_id(&self.dex) == "adrenalineorb"
                                    && omon.boosts[4] < 6
                                {
                                    self.state.sides[opp].pokemon[oid as usize].item_consumed =
                                        true;
                                    self.mark_unburden_if_needed(opp, oid);
                                    self.emit_public(PkAIEvent::RevealItem {
                                        side: pk_side(opp),
                                        slot: Slot::A,
                                        mon_id: pk_mon(oid),
                                        item: "adrenalineorb".to_string(),
                                        state: ItemState::Consumed,
                                    });
                                    self.apply_stat_boost(opp, 4, 1, false);
                                }
                            }
                        }
                    }
                }
            }
            "drought" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex)
                    == "heatrock"
                {
                    8
                } else {
                    5
                };
                self.set_weather(Weather::Sun, turns, "drought");
            }
            "drizzle" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex)
                    == "damprock"
                {
                    8
                } else {
                    5
                };
                self.set_weather(Weather::Rain, turns, "drizzle");
            }
            "sandstream" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex)
                    == "smoothrock"
                {
                    8
                } else {
                    5
                };
                self.set_weather(Weather::Sand, turns, "sandstream");
            }
            "snowwarning" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex)
                    == "icyrock"
                {
                    8
                } else {
                    5
                };
                self.set_weather(Weather::Snow, turns, "snowwarning");
            }
            "electricsurge" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.set_terrain(Terrain::Electric, 5, "electricsurge");
            }
            "grassysurge" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.set_terrain(Terrain::Grassy, 5, "grassysurge");
            }
            "mistysurge" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.set_terrain(Terrain::Misty, 5, "mistysurge");
            }
            "psychicsurge" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.set_terrain(Terrain::Psychic, 5, "psychicsurge");
            }
            "specialorder" => {
                // Mega Tatsugiri (Reg M-D): +1 SpA on entry / Mega Evolution
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.apply_stat_boost(side, 2, 1, false);
            }
            "trace" => {
                // Trace (`onUpdate` / switch-in / Mega Evolution — e.g., Mega Meowstic-F, Gardevoir, Porygon2)
                let opp_ab_info = self.state.sides[opp].active_mon(0).and_then(|om| {
                    if om.fainted {
                        return None;
                    }
                    let idx = om.ability_idx?;
                    let oid = self.dex.abilities[idx].id.as_str();
                    let untraceable = matches!(
                        oid,
                        "trace"
                            | "disguise"
                            | "iceface"
                            | "battlebond"
                            | "commander"
                            | "illusion"
                            | "imposter"
                            | "multitype"
                            | "rkssystem"
                            | "stancechange"
                            | "zenmode"
                            | "schooling"
                            | "shieldsdown"
                            | "powerconstruct"
                            | "gulpmissile"
                            | "hungerswitch"
                            | "zerotohero"
                            | "protosynthesis"
                            | "quarkdrive"
                            | "embodyaspectteal"
                            | "embodyaspecthearthflame"
                            | "embodyaspectwellspring"
                            | "embodyaspectcornerstone"
                            | "teraformzero"
                            | "terashell"
                            | "terashift"
                            | "poisonpuppeteer"
                    );
                    if untraceable {
                        None
                    } else {
                        Some((idx, oid.to_string()))
                    }
                });
                if let Some((opp_idx, opp_ab_name)) = opp_ab_info {
                    // Exact Showdown `trace.onUpdate`: calls `this.sample(possibleTargets)` (1 PRNG draw!)
                    let chosen = self.rng.sample(&[opp_idx]);
                    self.state.sides[side].pokemon[mon_id as usize].ability_idx = Some(chosen);
                    self.emit_public(PkAIEvent::AbilityChange {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: opp_ab_name.clone(),
                        old_ability: Some("trace".to_string()),
                    });
                    if let Some(oid) = self.state.sides[opp].active[0] {
                        self.emit_public(PkAIEvent::RevealAbility {
                            side: pk_side(opp),
                            slot: Slot::A,
                            mon_id: pk_mon(oid),
                            ability: opp_ab_name,
                        });
                    }
                    self.trigger_switch_in_ability(side);
                }
            }
            "download" => {
                let boost_stat = self.state.sides[opp].active_mon(0).and_then(|opp_mon| {
                    if opp_mon.fainted {
                        return None;
                    }
                    let opp_def = apply_boost(opp_mon.stats[2] as u32, opp_mon.boosts[1]);
                    let opp_spd = apply_boost(opp_mon.stats[4] as u32, opp_mon.boosts[3]);
                    Some(if opp_def < opp_spd { 0 } else { 2 })
                });
                if let Some(stat_i) = boost_stat {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab,
                    });
                    self.apply_stat_boost(side, stat_i, 1, false);
                }
            }
            "screencleaner" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                for s in 0..2 {
                    if self.state.sides[s].reflect > 0 {
                        self.state.sides[s].reflect = 0;
                        self.emit_public(PkAIEvent::SideCondition {
                            side: pk_side(s),
                            condition: "reflect".to_string(),
                            layers: 0,
                            duration: None,
                        });
                    }
                    if self.state.sides[s].light_screen > 0 {
                        self.state.sides[s].light_screen = 0;
                        self.emit_public(PkAIEvent::SideCondition {
                            side: pk_side(s),
                            condition: "lightscreen".to_string(),
                            layers: 0,
                            duration: None,
                        });
                    }
                    if self.state.sides[s].aurora_veil > 0 {
                        self.state.sides[s].aurora_veil = 0;
                        self.emit_public(PkAIEvent::SideCondition {
                            side: pk_side(s),
                            condition: "auroraveil".to_string(),
                            layers: 0,
                            duration: None,
                        });
                    }
                }
            }
            "slowstart" => {
                self.state.sides[side].pokemon[mon_id as usize].slow_start_turns = 5;
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
            }
            "supersweetsyrup" => {
                if !self.state.sides[side].pokemon[mon_id as usize].syrup_triggered {
                    self.state.sides[side].pokemon[mon_id as usize].syrup_triggered = true;
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab,
                    });
                    if let Some(oid) = self.state.sides[opp].active[0] {
                        if self.state.sides[opp].pokemon[oid as usize].substitute_hp == 0 {
                            self.apply_stat_boost(opp, 6, -1, true);
                        }
                    }
                }
            }
            "iceface" => {
                if self.effective_weather() == Weather::Snow {
                    self.try_restore_ice_face(side);
                }
            }
            "unnerve" | "fairyaura" | "darkaura" | "cloudnine" | "airlock" | "pressure"
            | "moldbreaker" | "teravolt" | "turboblaze" | "comatose" | "anticipation" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
            }
            _ => {}
        }
    }

    fn perform_mega_evolution(&mut self, side: usize, mon_id: u8, mega_species_idx: usize) {
        let sp = &self.dex.species[mega_species_idx];
        let new_species_id = sp.id.clone();
        let new_ability_idx = sp.abilities.first().and_then(|a| self.dex.ability_idx(a));
        let item_id = self.state.sides[side].pokemon[mon_id as usize]
            .item_id(&self.dex)
            .to_string();

        self.state.sides[side].mega_used = true;
        {
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            mon.species_idx = mega_species_idx;
            mon.base_species_idx = mega_species_idx; // Permanent in Champions (does not revert on faint)
            mon.types = sp.types;
            mon.has_second_type = sp.has_second_type;
            mon.is_mega = true;
            mon.ability_idx = new_ability_idx;
            mon.base_ability_idx = new_ability_idx;
            // NOTE: `mon.flash_fire_boost` is explicitly preserved across Mega Evolution (Reg M-D v1.3 Mega Heatran)
            let new_stats = compute_stats(
                sp.base_stats,
                mon.sp,
                mon.ivs,
                mon.nature,
                mon.level,
                self.config.stat_system,
            );
            // HP stays unchanged on Mega Evolution
            mon.stats[1..6].copy_from_slice(&new_stats[1..6]);
        }
        // `formeChange` refreshes cached `pokemon.speed` immediately before `runAction`'s `eachEvent('Update')`
        self.cached_speed[side] = self.effective_action_speed(side);
        self.emit_public(PkAIEvent::Mega {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            new_species: new_species_id,
            item: item_id,
        });
        // Trigger new Mega ability on transformation (e.g. Drought, Intimidate, Special Order)
        self.trigger_switch_in_ability(side);
    }

    fn set_weather(&mut self, w: Weather, turns: u8, source: &str) {
        if self.state.field.weather == w {
            return;
        }
        self.state.field.weather = w;
        self.state.field.weather_turns = turns;
        self.emit_public(PkAIEvent::Weather {
            weather: pk_weather(w),
            source: source.to_string(),
            duration: None,
        });
        // Exact Showdown `Field.setWeather`: calls `this.battle.eachEvent('WeatherChange')`!
        self.each_event_update();
        if w == Weather::Snow && self.effective_weather() == Weather::Snow {
            for s in 0..2 {
                self.try_restore_ice_face(s);
            }
        }
    }

    fn try_restore_ice_face(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted
            || mon.ability_id(&self.dex) != "iceface"
            || self.dex.species[mon.species_idx].id != "eiscuenoice"
        {
            return;
        }
        if let Some(eiscue_idx) = self.dex.species_idx("eiscue") {
            let sp = &self.dex.species[eiscue_idx];
            let new_stats = compute_stats(
                sp.base_stats,
                mon.sp,
                mon.ivs,
                mon.nature,
                mon.level,
                self.config.stat_system,
            );
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.species_idx = eiscue_idx;
            m.base_species_idx = eiscue_idx;
            m.ice_face_busted = false;
            m.stats[1..6].copy_from_slice(&new_stats[1..6]);
            self.emit_public(PkAIEvent::FormeChange {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                new_species: "eiscue".to_string(),
                permanent: true,
            });
        }
    }

    fn set_terrain(&mut self, t: Terrain, turns: u8, source: &str) {
        if self.state.field.terrain == t {
            return;
        }
        self.state.field.terrain = t;
        self.state.field.terrain_turns = turns;
        self.emit_public(PkAIEvent::Terrain {
            terrain: pk_terrain(t),
            source: source.to_string(),
            duration: None,
        });
        // Exact Showdown `Field.setTerrain`: calls `this.battle.eachEvent('TerrainChange')`!
        self.each_event_update();
        for side in 0..2 {
            self.check_terrain_seed(side);
        }
    }

    /// Execute a single active Pokémon's move. Returns `[p1_switch, p2_switch]` flags for mid-turn switches
    /// (`U-turn`/`Volt Switch`/`Flip Turn`/`Parting Shot` and/or defender `Eject Button`).
    fn execute_move(
        &mut self,
        side: usize,
        move_slot: Option<u8>,
        is_struggle: bool,
        opp_pending_move: Option<(MoveCategory, i16)>,
    ) -> [bool; 2] {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return [false; 2];
        };
        let opp = 1 - side;
        let has_remaining_move = opp_pending_move.is_some();

        // Recharge turn (`mustrecharge` volatile: skip turn without deducting PP!)
        if self.state.sides[side].pokemon[mon_id as usize].must_recharge {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.must_recharge = false;
            m.move_last_turn_result = false;
            m.move_last_turn_failed = false;
            m.active_move_actions = m.active_move_actions.saturating_add(1);
            self.emit_public(PkAIEvent::Cant {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                reason: "recharge".to_string(),
            });
            return [false; 2];
        }

        // Exact Showdown `runMove`: `pokemon.activeMoveActions++` happens BEFORE `onBeforeMove` checks
        // so `Fake Out` / `First Impression` are disabled next turn even if blocked by slp/frz/flinch/par!
        if !is_struggle {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.active_move_actions = m.active_move_actions.saturating_add(1);
        }

        let move_idx = if is_struggle {
            self.dex.move_idx("struggle").unwrap()
        } else {
            let slot = move_slot.unwrap_or(0) as usize;
            let Some(ms) = self.state.sides[side].pokemon[mon_id as usize]
                .moves
                .get(slot)
            else {
                return [false; 2];
            };
            ms.move_idx
        };
        let mut mv: MoveData = self.dex.moves[move_idx].clone();

        // Pre-move dynamic move modifications (`onModifyType` & `onModifyMove`)
        let eff_weather = self.effective_weather();
        if !is_struggle {
            match mv.id.as_str() {
                "weatherball" => match eff_weather {
                    Weather::Sun => {
                        mv.move_type = TypeId::Fire;
                        mv.base_power *= 2;
                    }
                    Weather::Rain => {
                        mv.move_type = TypeId::Water;
                        mv.base_power *= 2;
                    }
                    Weather::Sand => {
                        mv.move_type = TypeId::Rock;
                        mv.base_power *= 2;
                    }
                    Weather::Snow => {
                        mv.move_type = TypeId::Ice;
                        mv.base_power *= 2;
                    }
                    Weather::None => {}
                },
                "terrainpulse" => {
                    if self.is_grounded(&self.state.sides[side].pokemon[mon_id as usize]) {
                        match self.state.field.terrain {
                            Terrain::Electric => {
                                mv.move_type = TypeId::Electric;
                                mv.base_power *= 2;
                            }
                            Terrain::Grassy => {
                                mv.move_type = TypeId::Grass;
                                mv.base_power *= 2;
                            }
                            Terrain::Misty => {
                                mv.move_type = TypeId::Fairy;
                                mv.base_power *= 2;
                            }
                            Terrain::Psychic => {
                                mv.move_type = TypeId::Psychic;
                                mv.base_power *= 2;
                            }
                            Terrain::None => {}
                        }
                    }
                }
                "ragingbull" => {
                    let sp_id = self.dex.species
                        [self.state.sides[side].pokemon[mon_id as usize].species_idx]
                        .id
                        .as_str();
                    match sp_id {
                        "taurospaldeacombat" => mv.move_type = TypeId::Fighting,
                        "taurospaldeablaze" => mv.move_type = TypeId::Fire,
                        "taurospaldeaaqua" => mv.move_type = TypeId::Water,
                        _ => {}
                    }
                }
                "blizzard" if eff_weather == Weather::Snow => {
                    mv.accuracy = 0;
                }
                "thunder" | "hurricane" => match eff_weather {
                    Weather::Rain => mv.accuracy = 0,
                    Weather::Sun => mv.accuracy = 50,
                    _ => {}
                },
                "growth" if eff_weather == Weather::Sun => {
                    mv.boosts.values[0] = 2;
                    mv.boosts.values[2] = 2;
                }
                "curse"
                    if !self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Ghost) =>
                {
                    mv.target = "self".to_string();
                }
                _ => {}
            }
        }
        let mut type_changer_boosted = false;
        {
            let atk_ab_pre = self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex);
            // Type-changing abilities (`onModifyType`)
            if !is_struggle {
                let no_modify = matches!(mv.id.as_str(), "weatherball" | "terrainpulse");
                if mv.move_type == TypeId::Normal && !no_modify {
                    match atk_ab_pre {
                        "aerilate" => {
                            mv.move_type = TypeId::Flying;
                            type_changer_boosted = true;
                        }
                        "pixilate" => {
                            mv.move_type = TypeId::Fairy;
                            type_changer_boosted = true;
                        }
                        "refrigerate" => {
                            mv.move_type = TypeId::Ice;
                            type_changer_boosted = true;
                        }
                        "dragonize" => {
                            mv.move_type = TypeId::Dragon;
                            type_changer_boosted = true;
                        }
                        _ => {}
                    }
                }
                if atk_ab_pre == "liquidvoice" && mv.sound {
                    mv.move_type = TypeId::Water;
                }
                if atk_ab_pre == "longreach" {
                    mv.contact = false;
                }
            }
        }

        // Remove Glaive Rush vulnerability & Destiny Bond on next move attempt (`onBeforeMove`)
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.glaive_rush = false;
            if mv.id != "destinybond" {
                m.destiny_bond = false;
            }
        }

        // 1. Pre-move immobility checks in EXACT Showdown `onBeforeMovePriority` order:
        //    10: slp/frz -> 8: flinch -> 7: disable -> 6: throatchop/gravity -> 5: taunt -> 3: confusion -> 1: par
        let cur_status = self.state.sides[side].pokemon[mon_id as usize].status;
        match cur_status {
            Status::Slp => {
                let rem = {
                    let ab_slp = self.state.sides[side].pokemon[mon_id as usize]
                        .ability_id(&self.dex)
                        .to_string();
                    let dec = if ab_slp == "earlybird" { 2 } else { 1 };
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status_turns = m.status_turns.saturating_sub(dec);
                    m.status_turns
                };
                if rem == 0 {
                    self.state.sides[side].pokemon[mon_id as usize].status = Status::None;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status("slp"),
                        source: "wake".to_string(),
                    });
                } else {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.move_last_turn_result = false;
                    m.move_last_turn_failed = true;
                    m.locked_move_turns = 0;
                    m.locked_move_slot = None;
                    self.emit_public(PkAIEvent::Cant {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        reason: "slp".to_string(),
                    });
                    return [false; 2];
                }
            }
            Status::Frz => {
                if mv.defrost {
                    self.state.sides[side].pokemon[mon_id as usize].status = Status::None;
                    self.state.sides[side].pokemon[mon_id as usize].status_turns = 0;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status("frz"),
                        source: "defrost".to_string(),
                    });
                } else {
                    let thawed = match self.config.status_ruleset {
                        StatusRuleset::Champions => {
                            let rem = {
                                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                                m.status_turns = m.status_turns.saturating_sub(1);
                                m.status_turns
                            };
                            // Matches Showdown data/mods/champions/conditions.ts short-circuit:
                            // `if (time <= 0 || randomChance(1, 4))`
                            rem == 0 || self.rng.chance(1, 4)
                        }
                        StatusRuleset::Gen9Mainline
                        | StatusRuleset::Gen7Mainline
                        | StatusRuleset::Gen5Mainline => self.rng.chance(1, 5),
                    };
                    if thawed {
                        self.state.sides[side].pokemon[mon_id as usize].status = Status::None;
                        self.state.sides[side].pokemon[mon_id as usize].status_turns = 0;
                        self.emit_public(PkAIEvent::CureStatus {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            status: pk_status("frz"),
                            source: "thaw".to_string(),
                        });
                    } else {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m.move_last_turn_result = false;
                        m.move_last_turn_failed = true;
                        m.locked_move_turns = 0;
                        m.locked_move_slot = None;
                        self.emit_public(PkAIEvent::Cant {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            reason: "frz".to_string(),
                        });
                        return [false; 2];
                    }
                }
            }
            _ => {}
        }

        // Priority 8: flinch
        if self.state.sides[side].pokemon[mon_id as usize].flinched {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            m.locked_move_turns = 0;
            m.locked_move_slot = None;
            self.emit_public(PkAIEvent::Cant {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                reason: "flinch".to_string(),
            });
            if self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "steadfast"
            {
                self.apply_stat_boost(side, 4, 1, false);
            }
            return [false; 2];
        }

        // Priority 7 (disable) -> 6 (throatchop / gravity) -> 5 (taunt)
        if !is_struggle {
            let blocked_reason: Option<&str> = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                if m.disable_turns > 0 && m.disable_move_idx == Some(move_idx) {
                    Some("disable")
                } else if m.throat_chop_turns > 0 && mv.sound {
                    Some("throatchop")
                } else if m.heal_block_turns > 0 && mv.heal_flag {
                    Some("healblock")
                } else if self.state.field.gravity > 0 && mv.gravity_blocked {
                    Some("gravity")
                } else if m.taunt_turns > 0 && mv.category == MoveCategory::Status {
                    Some("taunt")
                } else {
                    None
                }
            };
            if let Some(reason) = blocked_reason {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                m.destiny_bond = false;
                m.locked_move_turns = 0;
                m.locked_move_slot = None;
                self.emit_public(PkAIEvent::Cant {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    reason: reason.to_string(),
                });
                return [false; 2];
            }
        }

        // Priority 3: Confusion check
        if self.state.sides[side].pokemon[mon_id as usize].confusion_turns > 0 {
            let rem = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.confusion_turns -= 1;
                m.confusion_turns
            };
            if rem == 0 {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "confusion".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            } else if self.rng.chance(33, 100) {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                m.locked_move_turns = 0;
                m.locked_move_slot = None;
                let dmg = self.compute_confusion_damage(side);
                self.apply_direct_damage(side, dmg, "confusion", false, 0);
                self.check_hp_berries(side);
                return [false; 2];
            }
        }

        // Priority 1: Paralysis check
        if self.state.sides[side].pokemon[mon_id as usize].status == Status::Par {
            let den = match self.config.status_ruleset {
                StatusRuleset::Champions => 8,
                StatusRuleset::Gen9Mainline
                | StatusRuleset::Gen7Mainline
                | StatusRuleset::Gen5Mainline => 4,
            };
            if self.rng.chance(1, den) {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                m.locked_move_turns = 0;
                m.locked_move_slot = None;
                self.emit_public(PkAIEvent::Cant {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    reason: "par".to_string(),
                });
                return [false; 2];
            }
        }

        // Metronome item consecutive-move tracker (`onTryMove`)
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            if m.item_id(&self.dex) == "metronome" {
                if m.metronome_last_move.as_deref() == Some(mv.id.as_str())
                    && m.move_last_turn_result
                {
                    m.metronome_count = m.metronome_count.saturating_add(1).min(5);
                } else {
                    m.metronome_count = 0;
                }
                m.metronome_last_move = Some(mv.id.clone());
            } else {
                m.metronome_count = 0;
                m.metronome_last_move = None;
            }
        }

        // 2. Deduct PP & record Choice lock (+ check Leppa Berry)
        // Locked multi-turn moves (`Outrage`, `Thrash`, `Petal Dance`, `Raging Fury`) do NOT deduct PP on turns 2-3!
        let is_continuing_lock =
            self.state.sides[side].pokemon[mon_id as usize].locked_move_turns > 0 && mv.locked_move;
        if let Some(slot) = move_slot {
            let opp_pressure = self.state.sides[opp]
                .active_mon(0)
                .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "pressure")
                && mv.target != "self"
                && mv.target != "allySide"
                && mv.target != "foeSide";
            let pp_cost = if is_continuing_lock {
                0
            } else if opp_pressure {
                2
            } else {
                1
            };
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            if let Some(ms) = mon.moves.get_mut(slot as usize) {
                ms.pp = ms.pp.saturating_sub(pp_cost);
            }
            let item = mon.item_id(&self.dex);
            if matches!(item, "choiceband" | "choicespecs" | "choicescarf") {
                mon.choice_locked_slot = Some(slot);
            }
            mon.moved_this_turn = true;
            mon.last_move_idx = Some(move_idx);
            if is_continuing_lock {
                // Continuing turns of Outrage/Thrash/Petal Dance/Raging Fury spend 0 PP;
                // offset `Tracker::Move`'s -1 PP privately for own side (matches Showdown `|request|`).
                let delta = if opp_pressure { 2i8 } else { 1i8 };
                let ev = PkAIEvent::PpChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: mv.id.clone(),
                    delta,
                };
                self.emit_to(side, ev.clone());
                self.emit_to(3, ev);
            }
        }
        self.check_leppa_berry(side);

        // 3. Protect / Detect / Spiky Shield / King's Shield / Baneful Bunker / Endure stall check
        if matches!(
            mv.id.as_str(),
            "protect" | "detect" | "spikyshield" | "kingsshield" | "banefulbunker" | "endure"
        ) {
            let counter = self.state.sides[side].pokemon[mon_id as usize].protect_counter;
            let succeeded = if !has_remaining_move {
                false
            } else if counter == 0 {
                true
            } else {
                let den = 3u32.saturating_pow(counter as u32).min(729);
                self.rng.chance(1, den)
            };
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(side),
                    slot: Slot::A,
                }],
                spread: false,
                failed: !succeeded,
            });
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            mon.move_last_turn_result = succeeded;
            mon.move_last_turn_failed = !succeeded;
            if succeeded {
                match mv.id.as_str() {
                    "endure" => mon.enduring = true,
                    "spikyshield" => {
                        mon.protected = true;
                        mon.protect_kind = ProtectKind::SpikyShield;
                    }
                    "kingsshield" => {
                        mon.protected = true;
                        mon.protect_kind = ProtectKind::KingsShield;
                    }
                    "banefulbunker" => {
                        mon.protected = true;
                        mon.protect_kind = ProtectKind::BanefulBunker;
                    }
                    _ => {
                        mon.protected = true;
                        mon.protect_kind = ProtectKind::Protect;
                    }
                }
                mon.protect_counter = mon.protect_counter.saturating_add(1);
                mon.stall_turns = 2;
                self.each_event_update_pre_faint();
                self.each_event_update();
            } else {
                mon.protect_counter = 0;
                mon.stall_turns = 0;
            }
            return [false; 2];
        }

        // Fake Out / First Impression / Sucker Punch / Upper Hand / Steel Roller / Clangorous Soul / Destiny Bond `onTry`
        let try_fail = match mv.id.as_str() {
            "fakeout" | "firstimpression" => {
                self.state.sides[side].pokemon[mon_id as usize].active_move_actions > 1
            }
            "suckerpunch" => {
                !matches!(opp_pending_move, Some((cat, _)) if cat != MoveCategory::Status)
            }
            "upperhand" => {
                !matches!(opp_pending_move, Some((cat, prio)) if cat != MoveCategory::Status && prio > 0)
            }
            "steelroller" => self.state.field.terrain == Terrain::None,
            "clangoroussoul" => {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.max_hp == 1 || m.hp <= (m.max_hp as u32 * 33 / 100) as u16
            }
            "destinybond" => {
                let was = self.state.sides[side].pokemon[mon_id as usize].destiny_bond;
                self.state.sides[side].pokemon[mon_id as usize].destiny_bond = false;
                was
            }
            "poltergeist" => self.state.sides[opp]
                .active_mon(0)
                .is_none_or(|om| om.fainted || om.item_id(&self.dex).is_empty()),
            _ => false,
        };
        if try_fail {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: true,
            });
            return [false; 2];
        }

        // Damp blocks self-destructing moves (`onAnyTryMove`, before Protect)
        if matches!(
            mv.id.as_str(),
            "explosion" | "selfdestruct" | "mistyexplosion" | "mindblown"
        ) {
            let damp_active = (0..2).any(|s| {
                self.state.sides[s]
                    .active_mon(0)
                    .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "damp")
            });
            if damp_active {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                self.emit_public(PkAIEvent::Cant {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    reason: "damp".to_string(),
                });
                return [false; 2];
            }
        }

        // Self-destruct (`explosion`, `selfdestruct`, `mistyexplosion`): user faints BEFORE target hit/Protect/Immunity!
        let is_selfdestruct_always = matches!(
            mv.id.as_str(),
            "explosion" | "selfdestruct" | "mistyexplosion"
        );
        if is_selfdestruct_always {
            let cur_hp = self.state.sides[side].pokemon[mon_id as usize].hp;
            if cur_hp > 0 {
                self.apply_direct_damage(side, cur_hp, "selfdestruct", false, 0);
            }
        }

        // `onTry` failure check for `Rest` (runs BEFORE `onPrepareHit` / Protean / Libero!)
        if mv.id == "rest" {
            let (hp, max_hp, cur_st, ab) = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                (m.hp, m.max_hp, m.status, m.ability_id(&self.dex))
            };
            if hp >= max_hp
                || cur_st == Status::Slp
                || matches!(ab, "insomnia" | "vitalspirit" | "comatose")
            {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                self.emit_public(PkAIEvent::Move {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: mv.id.clone(),
                    targets: vec![TargetRef {
                        side: pk_side(side),
                        slot: Slot::A,
                    }],
                    spread: false,
                    failed: true,
                });
                return [false; 2];
            }
        }

        // Protean / Libero (Gen 9 / Champions: once per switch-in, `onPrepareHit`)
        if !is_struggle && mv.move_type != TypeId::Typeless {
            let (is_protean, used, same_single) = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                let ab = m.ability_id(&self.dex);
                (
                    matches!(ab, "protean" | "libero"),
                    m.protean_used,
                    !m.has_second_type && m.types[0] == mv.move_type,
                )
            };
            if is_protean && !used && !same_single {
                let ab_name = self.state.sides[side].pokemon[mon_id as usize]
                    .ability_id(&self.dex)
                    .to_string();
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.types = [mv.move_type, mv.move_type];
                m.has_second_type = false;
                m.protean_used = true;
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab_name,
                });
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    types: vec![pk_type(mv.move_type)],
                    added: false,
                });
            }
        }

        // 4. Ally-only moves (`Coaching`, `Aromatic Mist`, `Decorate`) always fail in Singles (no ally!)
        if mv.target == "adjacentAlly" {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: Vec::new(),
                spread: false,
                failed: true,
            });
            return [false; 2];
        }

        // 4b. Field / Side / Self-targeted status moves (including Singles `allies` & `adjacentAllyOrSelf`: `Howl`, `Life Dew`, `Milk Drink`)
        if mv.category == MoveCategory::Status
            && matches!(
                mv.target.as_str(),
                "self"
                    | "allySide"
                    | "all"
                    | "foeSide"
                    | "allyTeam"
                    | "allies"
                    | "adjacentAllyOrSelf"
            )
        {
            let (succeeded, switched) = self.execute_non_targeted_status(side, mon_id, &mv);
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = succeeded;
            m.move_last_turn_failed = !succeeded;
            // Exact Showdown `trySpreadMoveHit`: only Pokémon-targeted status moves (`self`, `allies`,
            // `adjacentAllyOrSelf`) run `hitStepMoveHitLoop` (2x `eachEvent('Update')`); field/side
            // moves (`all`, `allySide`, `foeSide`, `allyTeam` like Haze/Sunny Day/Reflect) do NOT!
            if succeeded && matches!(mv.target.as_str(), "self" | "allies" | "adjacentAllyOrSelf") {
                self.each_event_update_pre_faint();
                self.each_event_update();
            }
            let mut flags = [false; 2];
            flags[side] = switched;
            return flags;
        }

        // 5. Target exists check
        let Some(opp_id) = self.state.sides[opp].active[0] else {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: Vec::new(),
                spread: false,
                failed: true,
            });
            return [false; 2];
        };
        if self.state.sides[opp].pokemon[opp_id as usize].fainted {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: Vec::new(),
                spread: false,
                failed: true,
            });
            return [false; 2];
        }

        // Psychic Terrain & Armor Tail / Queenly Majesty block priority moves
        let def_ab_pre = self.state.sides[opp].pokemon[opp_id as usize]
            .ability_id(&self.dex)
            .to_string();
        let mold_breaker = matches!(
            self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex),
            "moldbreaker" | "teravolt" | "turboblaze"
        );
        let eff_prio = self.move_priority(side, move_slot);
        if eff_prio > 0
            && !mold_breaker
            && matches!(def_ab_pre.as_str(), "armortail" | "queenlymajesty")
        {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: true,
            });
            self.emit_public(PkAIEvent::Activate {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                effect: def_ab_pre,
            });
            return [false; 2];
        }
        if self.state.field.terrain == Terrain::Psychic
            && eff_prio > 0
            && self.is_grounded(&self.state.sides[opp].pokemon[opp_id as usize])
        {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: true,
            });
            self.emit_public(PkAIEvent::Activate {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                effect: "psychicterrain".to_string(),
            });
            return [false; 2];
        }

        // Feint lifts Protect / Spiky Shield / King's Shield / Baneful Bunker
        if mv.id == "feint" {
            let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
            om.protected = false;
            om.protect_kind = ProtectKind::None;
        }
        // Protect block (bypassed by Unseen Fist & Champions Piercing Drill on contact moves;
        // King's Shield does not block Status moves!)
        let bypass_protect = mv.contact
            && matches!(
                self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex),
                "unseenfist" | "piercingdrill"
            );
        let opp_pkind = self.state.sides[opp].pokemon[opp_id as usize].protect_kind;
        let blocked_by_protect = mv.protectable
            && !bypass_protect
            && match opp_pkind {
                ProtectKind::None => false,
                ProtectKind::KingsShield => mv.category != MoveCategory::Status,
                _ => true,
            };
        if blocked_by_protect {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Activate {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                effect: "protect".to_string(),
            });
            // Contact retaliation from Spiky Shield / King's Shield / Baneful Bunker
            if mv.contact && !self.state.sides[side].pokemon[mon_id as usize].fainted {
                match opp_pkind {
                    ProtectKind::SpikyShield => {
                        let atk_m = &self.state.sides[side].pokemon[mon_id as usize];
                        if atk_m.ability_id(&self.dex) != "magicguard" {
                            let dmg = (atk_m.max_hp / 8).max(1);
                            self.apply_direct_damage(side, dmg, "spikyshield", false, 0);
                        }
                    }
                    ProtectKind::KingsShield => {
                        self.apply_stat_boost(side, 0, -1, true);
                    }
                    ProtectKind::BanefulBunker => {
                        self.try_inflict_status(side, Status::Psn, "banefulbunker");
                    }
                    _ => {}
                }
            }
            self.apply_move_fail_recoil(side, mon_id, &mv);
            return [false; 2];
        }

        // Ability & type-flag immunities (Good as Gold, Soundproof, Bulletproof, Overcoat, Grass vs Powder,
        // Dark vs Prankster, Oblivious/Aroma Veil vs Taunt, Motor Drive, Flash Fire, Levitate, Water/Volt Absorb,
        // Earth Eater, Storm Drain, Lightning Rod, Sap Sipper, Well-Baked Body).
        // NOTE: In Pokémon Showdown, ability & type immunities run BEFORE hitStepAccuracy (so immune hits consume 0 RNG!).
        let def_ab = def_ab_pre;
        let prankster_dark_blocked =
            self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "prankster"
                && mv.category == MoveCategory::Status
                && self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Dark);
        let powder_grass_blocked =
            mv.powder && self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Grass);
        let ability_flag_blocked = !mold_breaker
            && ((mv.category == MoveCategory::Status && def_ab == "goodasgold")
                || (mv.sound && def_ab == "soundproof")
                || (mv.bullet && def_ab == "bulletproof")
                || (mv.powder && def_ab == "overcoat")
                || (mv.id == "taunt" && matches!(def_ab.as_str(), "oblivious" | "aromaveil")));
        if prankster_dark_blocked || powder_grass_blocked || ability_flag_blocked {
            let reason = if prankster_dark_blocked {
                "prankster".to_string()
            } else if powder_grass_blocked {
                "powder".to_string()
            } else {
                def_ab.clone()
            };
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            if ability_flag_blocked {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    ability: def_ab.clone(),
                });
            }
            self.emit_public(PkAIEvent::Immune {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                reason,
                move_id: None,
                attacker: None,
            });
            self.apply_move_fail_recoil(side, mon_id, &mv);
            return [false; 2];
        }
        // Type-absorbing / type-immunity abilities (apply to BOTH damaging AND status moves like Will-O-Wisp / Sleep Powder / Thunder Wave!)
        if !mold_breaker {
            let blocked = match (def_ab.as_str(), mv.move_type) {
                ("levitate", TypeId::Ground)
                    if mv.category != MoveCategory::Status && self.state.field.gravity == 0 =>
                {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    true
                }
                ("motordrive", TypeId::Electric) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 4, 1, false);
                    true
                }
                ("flashfire", TypeId::Fire) => {
                    self.state.sides[opp].pokemon[opp_id as usize].flash_fire_boost = true;
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.emit_public(PkAIEvent::Volatile {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        volatile: "flashfire".to_string(),
                        active: true,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                    true
                }
                ("waterabsorb" | "dryskin", TypeId::Water)
                | ("voltabsorb", TypeId::Electric)
                | ("eartheater", TypeId::Ground) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    let max_hp = self.state.sides[opp].pokemon[opp_id as usize].max_hp;
                    self.heal_mon(opp, (max_hp / 4).max(1), &def_ab);
                    true
                }
                ("stormdrain", TypeId::Water) | ("lightningrod", TypeId::Electric) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 2, 1, false);
                    true
                }
                ("sapsipper", TypeId::Grass) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 0, 1, false);
                    true
                }
                ("wellbakedbody", TypeId::Fire) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 1, 2, false);
                    true
                }
                _ => false,
            };
            if blocked {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                self.finish_locked_move_on_abort(side, mon_id, &mv);
                self.emit_public(PkAIEvent::Move {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: mv.id.clone(),
                    targets: vec![TargetRef {
                        side: pk_side(opp),
                        slot: Slot::A,
                    }],
                    spread: false,
                    failed: false,
                });
                self.emit_public(PkAIEvent::Immune {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    reason: def_ab,
                    move_id: None,
                    attacker: None,
                });
                self.apply_move_fail_recoil(side, mon_id, &mv);
                return [false; 2];
            }
        }

        // Type immunity check (also BEFORE accuracy!; includes Air Balloon Ground immunity, Endeavor HP check, and OHKO immunities)
        let eff_opt = self.move_effectiveness(&mv, side, opp);
        let endeavor_immune = mv.id == "endeavor"
            && self.state.sides[side].pokemon[mon_id as usize].hp
                >= self.state.sides[opp].pokemon[opp_id as usize].hp;
        let ohko_immune = mv.ohko.as_deref().is_some_and(|tag| {
            let am = &self.state.sides[side].pokemon[mon_id as usize];
            let dm = &self.state.sides[opp].pokemon[opp_id as usize];
            am.level < dm.level
                || (!mold_breaker && dm.ability_id(&self.dex) == "sturdy")
                || (tag == "ice" && dm.has_type(TypeId::Ice))
        });
        if (eff_opt.is_none() && (mv.category != MoveCategory::Status || mv.ignore_immunity_false))
            || endeavor_immune
            || ohko_immune
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Immune {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                reason: "type".to_string(),
                move_id: None,
                attacker: None,
            });
            self.apply_move_fail_recoil(side, mon_id, &mv);
            return [false; 2];
        }

        // Accuracy check (EXACT Showdown behavior: calls randomChance(acc, 100) whenever accuracy != true;
        // OHKO moves use `(20 or 30) + (atk.level - def.level)` ignoring stages/items/Gravity!)
        let always_hit = mv.accuracy == 0
            || (mv.id == "toxic"
                && self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Poison))
            || self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "noguard"
            || self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex) == "noguard"
            || self.state.sides[opp].pokemon[opp_id as usize].glaive_rush;
        let computed_acc: u32 = if !always_hit {
            if let Some(tag) = mv.ohko.as_deref() {
                let atk_mon = &self.state.sides[side].pokemon[mon_id as usize];
                let def_mon = &self.state.sides[opp].pokemon[opp_id as usize];
                let base = if tag == "ice" && !atk_mon.has_type(TypeId::Ice) {
                    20
                } else {
                    30
                };
                base + (atk_mon.level.saturating_sub(def_mon.level)) as u32
            } else {
                let mut acc = mv.accuracy as u32;
                let atk_mon = &self.state.sides[side].pokemon[mon_id as usize];
                let def_mon = &self.state.sides[opp].pokemon[opp_id as usize];
                let atk_ab_acc = atk_mon.ability_id(&self.dex);
                let def_ab_acc = def_mon.ability_id(&self.dex);
                let ignore_eva = matches!(atk_ab_acc, "keeneye" | "illuminate" | "mindseye")
                    || mv.id == "darkestlariat";
                let eva_stage = if ignore_eva && def_mon.boosts[6] > 0 {
                    0
                } else {
                    def_mon.boosts[6]
                };
                let stage = (atk_mon.boosts[5] - eva_stage).clamp(-6, 6);
                if stage > 0 {
                    acc = acc * (3 + stage as u32) / 3;
                } else if stage < 0 {
                    acc = acc * 3 / (3 + (-stage) as u32);
                }
                // Exact Showdown `runEvent('Accuracy')`: chain all 4096-scale modifiers before single `poke_round_4096`!
                let mut acc_mod: u32 = 4096;
                if self.state.field.gravity > 0 {
                    acc_mod = chain_mod(acc_mod, 6840);
                }
                if atk_ab_acc == "compoundeyes" {
                    acc_mod = chain_mod(acc_mod, 5325);
                }
                if atk_ab_acc == "hustle" && mv.category == MoveCategory::Physical {
                    acc_mod = chain_mod(acc_mod, 3277);
                }
                if atk_mon.item_id(&self.dex) == "widelens" {
                    acc_mod = chain_mod(acc_mod, 4505);
                }
                if atk_mon.item_id(&self.dex) == "zoomlens" && !has_remaining_move {
                    acc_mod = chain_mod(acc_mod, 4915);
                }
                if def_mon.item_id(&self.dex) == "brightpowder" {
                    acc_mod = chain_mod(acc_mod, 3686);
                }
                if !mold_breaker {
                    let eff_w = self.effective_weather();
                    if (def_ab_acc == "sandveil" && eff_w == Weather::Sand)
                        || (def_ab_acc == "snowcloak" && eff_w == Weather::Snow)
                    {
                        acc_mod = chain_mod(acc_mod, 3277);
                    }
                    if def_ab_acc == "tangledfeet" && def_mon.confusion_turns > 0 {
                        acc_mod = chain_mod(acc_mod, 2048);
                    }
                }
                if acc_mod != 4096 {
                    acc = poke_round_4096(acc, acc_mod);
                }
                acc
            }
        } else {
            100
        };
        if !always_hit && !self.rng.chance(computed_acc, 100) {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Miss {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                target_side: pk_side(opp),
                target_slot: Slot::A,
                move_id: mv.id.clone(),
            });
            self.apply_move_fail_recoil(side, mon_id, &mv);
            return [false; 2];
        }

        self.emit_public(PkAIEvent::Move {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            move_id: mv.id.clone(),
            targets: vec![TargetRef {
                side: pk_side(opp),
                slot: Slot::A,
            }],
            spread: false,
            failed: false,
        });

        // Targeted status moves (Will-O-Wisp, Thunder Wave, Toxic, Spore, Taunt, Leech Seed, Parting Shot, Screech, etc.)
        if mv.category == MoveCategory::Status {
            let (succeeded, switched) =
                self.execute_targeted_status(side, opp, &mv, has_remaining_move);
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = succeeded;
            m.move_last_turn_failed = !succeeded;
            // Note: `force_switch` status moves (Roar/Whirlwind) already ran `hitStepMoveHitLoop`'s
            // two `eachEvent('Update')` calls BEFORE `dragIn` inside `execute_targeted_status`.
            if succeeded && !mv.force_switch {
                self.each_event_update_pre_faint();
                self.each_event_update();
            }
            self.check_mental_herb(opp);
            let mut flags = [false; 2];
            flags[side] = switched;
            return flags;
        }

        // Pre-damage `onTryHit` screen breakers (`Brick Break`, `Psychic Fangs`, `Raging Bull`)
        if matches!(mv.id.as_str(), "brickbreak" | "psychicfangs" | "ragingbull") {
            let sd = &mut self.state.sides[opp];
            if sd.reflect > 0 {
                sd.reflect = 0;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(opp),
                    condition: "reflect".to_string(),
                    layers: 0,
                    duration: None,
                });
            }
            if self.state.sides[opp].light_screen > 0 {
                self.state.sides[opp].light_screen = 0;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(opp),
                    condition: "lightscreen".to_string(),
                    layers: 0,
                    duration: None,
                });
            }
            if self.state.sides[opp].aurora_veil > 0 {
                self.state.sides[opp].aurora_veil = 0;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(opp),
                    condition: "auroraveil".to_string(),
                    layers: 0,
                    duration: None,
                });
            }
        }

        // Normal Gem consumption (`onSourceTryPrimaryHit` — after Protect/Immunity/Accuracy, before damage!)
        let mut gem_active = false;
        if !is_struggle
            && mv.move_type == TypeId::Normal
            && self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "normalgem"
        {
            self.state.sides[side].pokemon[mon_id as usize].item_consumed = true;
            self.state.sides[side].pokemon[mon_id as usize].gem_volatile = true;
            self.mark_unburden_if_needed(side, mon_id);
            gem_active = true;
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "normalgem".to_string(),
                state: ItemState::Consumed,
            });
        }

        // Damaging move (single or multi-hit, including Parental Bond)
        let is_parental_bond =
            self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "parentalbond"
                && mv.multihit == MultiHit::Single
                && mv.ohko.is_none()
                && !is_selfdestruct_always
                && !is_struggle
                && mv.id != "finalgambit";
        let hits = if is_parental_bond {
            2u8
        } else {
            match mv.multihit {
                MultiHit::Single => 1u8,
                MultiHit::Fixed(n) => n,
                MultiHit::Range(lo, hi) => {
                    let atk = &self.state.sides[side].pokemon[mon_id as usize];
                    if atk.ability_id(&self.dex) == "skilllink" {
                        hi
                    } else if atk.item_id(&self.dex) == "loadeddice" && lo == 2 && hi == 5 {
                        self.rng.random_range(4, 6) as u8
                    } else if lo == 2 && hi == 5 {
                        const DIST: [u8; 20] =
                            [2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5];
                        self.rng.sample(&DIST)
                    } else {
                        self.rng.random_range(lo as u32, hi as u32 + 1) as u8
                    }
                }
            }
        };

        let mut total_damage: u32 = 0;
        let mut hit_landed = false;
        let mut last_hit_sub = false;
        let mut self_dropped = false;
        let mut started_lock_this_turn = false;
        let opp_hp_before_move = self.state.sides[opp].pokemon[opp_id as usize].hp;
        let skill_link =
            self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "skilllink";
        for hit_i in 0..hits {
            if self.state.sides[opp].pokemon[opp_id as usize].fainted
                || (!is_selfdestruct_always
                    && self.state.sides[side].pokemon[mon_id as usize].fainted)
            {
                break;
            }
            // Triple Axel (`multiaccuracy`): rolls accuracy before each subsequent hit unless Skill Link / No Guard
            if hit_i > 0
                && mv.multi_accuracy
                && !always_hit
                && !skill_link
                && !self.rng.chance(computed_acc, 100)
            {
                break;
            }
            let (dmg, is_crit, eff) = self.compute_damage(
                side,
                opp,
                &mv,
                is_struggle,
                gem_active,
                type_changer_boosted,
                has_remaining_move,
                hit_i,
            );
            // Final Gambit faints user right when damage is calculated (`damageCallback`)
            if mv.id == "finalgambit" && !self.state.sides[side].pokemon[mon_id as usize].fainted {
                let u_hp = self.state.sides[side].pokemon[mon_id as usize].hp;
                self.apply_direct_damage(side, u_hp, "finalgambit", false, 0);
            }
            let (actual, hit_sub) = self.apply_hit_damage(side, opp, dmg, &mv, is_crit, eff);
            total_damage += actual as u32;
            hit_landed = true;
            last_hit_sub = hit_sub;

            // Exact Showdown spreadMoveHit order (sim/battle-actions.ts:1145-1182):
            // 3. Drain (Giga Drain, Drain Punch, Horn Leech) runs BEFORE Rocky Helmet / Rough Skin!
            if let Some((num, den)) = mv.drain {
                if actual > 0 && !self.state.sides[side].pokemon[mon_id as usize].fainted {
                    let mut heal =
                        ((actual as u32 * num as u32 + den as u32 / 2) / den as u32).max(1);
                    if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex)
                        == "bigroot"
                    {
                        heal = poke_round_4096(heal, 5324).max(1);
                    }
                    let opp_ooze = self.state.sides[opp].pokemon[opp_id as usize]
                        .ability_id(&self.dex)
                        == "liquidooze";
                    if opp_ooze {
                        if self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex)
                            != "magicguard"
                        {
                            self.apply_direct_damage(side, heal as u16, "liquidooze", false, 0);
                        }
                    } else {
                        self.heal_mon(side, heal as u16, "drain");
                    }
                }
            }

            // 4. selfDrops (`self.boosts` AND `self.volatileStatus: "lockedmove"` — runs on Hit 1 BEFORE Hit 2 of Parental Bond!)
            if !self_dropped && !mv.self_boosts.is_empty() {
                self_dropped = true;
                let _ = self.rng.random(100);
                if !self.state.sides[side].pokemon[mon_id as usize].fainted {
                    for (st_i, &delta) in mv.self_boosts.values.iter().enumerate() {
                        if delta != 0 {
                            self.apply_stat_boost(side, st_i, delta, false);
                        }
                    }
                }
            }
            if hit_i == 0
                && mv.locked_move
                && !self.state.sides[side].pokemon[mon_id as usize].fainted
            {
                let cur_lock = self.state.sides[side].pokemon[mon_id as usize].locked_move_turns;
                if cur_lock == 0 {
                    let dur = self.rng.random_range(2, 4) as u8;
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.locked_move_turns = dur - 1;
                    m.locked_move_slot = move_slot;
                    started_lock_this_turn = true;
                }
            }
            // Exact Showdown `spreadMoveHit` (`champions/scripts.js:454`): `secondaries()` ALWAYS
            // rolls `random(100)` even when hitting a Substitute (suppressing only foe effects on sub)!
            self.apply_secondary(side, opp, &mv, hit_sub);
            if !hit_sub && actual > 0 {
                self.apply_damaging_hit_triggers(side, opp, &mv, eff, actual, is_crit);
            }
            // `hitStepMoveHitLoop` line 581 runs BEFORE `resolveFaints()` (line 589), so a mon
            // that just dropped to 0 HP is still in `getAllActive()` for `eachEvent('Update')`!
            self.each_event_update_pre_faint();
            // Between hits of a multi-hit move, Sitrus/Oran Berry can trigger before the next hit
            if hit_i + 1 < hits {
                self.check_hp_berries(opp);
            }
        }
        // Consume Electromorphosis/Charge after Electric damaging move executes
        if mv.move_type == TypeId::Electric
            && self.state.sides[side].pokemon[mon_id as usize].charged
        {
            self.state.sides[side].pokemon[mon_id as usize].charged = false;
        }
        // Glaive Rush self-volatile (incoming attacks deal 2x & always hit until user's next move)
        if hit_landed
            && mv.id == "glaiverush"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            self.state.sides[side].pokemon[mon_id as usize].glaive_rush = true;
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                volatile: "glaiverush".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
        }
        // Recharge volatile (`Hyper Beam`, `Giga Impact`, `Blast Burn`, `Frenzy Plant`, `Hydro Cannon`, `Rock Wrecker`, `Meteor Assault`)
        if hit_landed && mv.recharge && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            self.state.sides[side].pokemon[mon_id as usize].must_recharge = true;
        }
        // Locked multi-turn move (`Outrage`, `Thrash`, `Petal Dance`, `Raging Fury` — `onAfterMove` end/fatigue)
        if mv.locked_move
            && !started_lock_this_turn
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            if !hit_landed {
                self.finish_locked_move_on_abort(side, mon_id, &mv);
            } else {
                let cur_lock = self.state.sides[side].pokemon[mon_id as usize].locked_move_turns;
                if cur_lock == 1 {
                    let confuse_ok = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m.locked_move_turns = 0;
                        m.locked_move_slot = None;
                        m.ability_id(&self.dex) != "owntempo" && m.confusion_turns == 0
                    };
                    if confuse_ok {
                        self.state.sides[side].pokemon[mon_id as usize].confusion_turns =
                            self.rng.random_range(2, 6) as u8;
                        self.emit_public(PkAIEvent::Volatile {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            volatile: "confusion".to_string(),
                            active: true,
                            detail: None,
                            duration: None,
                            sub_hp: None,
                        });
                        self.check_confusion_berries(side);
                    }
                } else if cur_lock > 1 {
                    self.state.sides[side].pokemon[mon_id as usize].locked_move_turns =
                        cur_lock - 1;
                }
            }
        }
        // Always-applied `selfBoost` (`Clanging Scales`, `Scale Shot` — 0 RNG draw!)
        if hit_landed
            && !mv.self_boost_always.is_empty()
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            for (st_i, &delta) in mv.self_boost_always.values.iter().enumerate() {
                if delta != 0 {
                    self.apply_stat_boost(side, st_i, delta, false);
                }
            }
        }
        // Partial trapping (`Wrap`, `Bind`, `Fire Spin`, `Whirlpool`, `Sand Tomb`, `Infestation`, `Magma Storm`, `Snap Trap`, `Thunder Cage`)
        if hit_landed
            && !last_hit_sub
            && mv.volatile_status.as_deref() == Some("partiallytrapped")
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
            && self.state.sides[opp].pokemon[opp_id as usize].partially_trapped_turns == 0
        {
            let atk_item = self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex);
            let dur = if atk_item == "gripclaw" {
                8
            } else {
                self.rng.random_range(5, 7) as u8
            };
            let band = atk_item == "bindingband";
            let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
            om.partially_trapped_turns = dur;
            om.partially_trapped_band = band;
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                volatile: "partiallytrapped".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
        }
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = hit_landed;
            m.move_last_turn_failed = !hit_landed;
        }

        // Recoil & Struggle recoil
        if !self.state.sides[side].pokemon[mon_id as usize].fainted {
            let atk_ab = self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex);
            if is_struggle {
                let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
                let rec = ((max_hp as u32 + 2) / 4).max(1) as u16;
                self.apply_direct_damage(side, rec, "strugglerecoil", false, 0);
            } else if mv.id == "steelbeam" && atk_ab != "magicguard" {
                let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
                let rec = (max_hp as u32).div_ceil(2).max(1) as u16;
                self.apply_direct_damage(side, rec, "steelbeam", false, 0);
            } else if let Some((num, den)) = mv.recoil {
                if total_damage > 0 && atk_ab != "rockhead" && atk_ab != "magicguard" {
                    let rec =
                        ((total_damage * num as u32 + den as u32 / 2) / den as u32).max(1) as u16;
                    self.apply_direct_damage(side, rec, "recoil", false, 0);
                }
            }
        }

        let atk_sheer_suppressed =
            self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "sheerforce"
                && !mv.secondaries.is_empty();

        // Life Orb recoil (`onAfterMoveSecondarySelf`: triggers on any landed damaging move,
        // including Disguise/Ice Face/Substitute hits; suppressed by Magic Guard or Sheer Force w/ secondaries)
        if hit_landed && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            let mon = &self.state.sides[side].pokemon[mon_id as usize];
            let ab = mon.ability_id(&self.dex);
            if mon.item_id(&self.dex) == "lifeorb" && ab != "magicguard" && !atk_sheer_suppressed {
                let dmg = (mon.max_hp / 10).max(1);
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: "lifeorb".to_string(),
                    state: ItemState::Held,
                });
                self.apply_direct_damage(side, dmg, "lifeorb", false, 0);
            }
        }

        // Rapid Spin / Mortal Spin clear own hazards, Leech Seed, and partial trapping
        // (Note: Rapid Spin's +1 Spe boost is already in `mv.secondaries` and applied by `apply_secondary`!)
        if hit_landed
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && matches!(mv.id.as_str(), "rapidspin" | "mortalspin")
            && !atk_sheer_suppressed
        {
            self.clear_hazards(side);
            let (had_ls, had_pt) = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                let ls = m.leech_seed;
                let pt = m.partially_trapped_turns > 0;
                m.leech_seed = false;
                m.partially_trapped_turns = 0;
                m.partially_trapped_band = false;
                (ls, pt)
            };
            if had_ls {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "leechseed".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if had_pt {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "partiallytrapped".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
        }

        // Ice Spinner / Steel Roller clear Terrain after hitting
        if hit_landed
            && matches!(mv.id.as_str(), "icespinner" | "steelroller")
            && (mv.id == "steelroller" || !self.state.sides[side].pokemon[mon_id as usize].fainted)
            && self.state.field.terrain != Terrain::None
        {
            self.set_terrain(Terrain::None, 0, &mv.id);
        }

        // Ceaseless Edge (Spikes) & Stone Axe (Stealth Rock) — suppressed by Sheer Force
        if hit_landed
            && !atk_sheer_suppressed
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            if mv.id == "ceaselessedge" && self.state.sides[opp].spikes < 3 {
                self.state.sides[opp].spikes += 1;
                let l = self.state.sides[opp].spikes;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(opp),
                    condition: "spikes".to_string(),
                    layers: l,
                    duration: None,
                });
            } else if mv.id == "stoneaxe" && !self.state.sides[opp].stealth_rock {
                self.state.sides[opp].stealth_rock = true;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(opp),
                    condition: "stealthrock".to_string(),
                    layers: 1,
                    duration: None,
                });
            }
        }

        // Clear Smog resets target boosts (not through Substitute)
        if hit_landed
            && !last_hit_sub
            && mv.id == "clearsmog"
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            self.state.sides[opp].pokemon[opp_id as usize].boosts = [0; 7];
            self.emit_public(PkAIEvent::SetBoosts {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                boosts: pk_boosts([0; 7]),
                source: "clearsmog".to_string(),
            });
        }

        // Sparkling Aria cures target's burn (unless Sheer Force suppressed)
        if hit_landed
            && !last_hit_sub
            && !atk_sheer_suppressed
            && mv.id == "sparklingaria"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
            && self.state.sides[opp].pokemon[opp_id as usize].status == Status::Brn
        {
            self.state.sides[opp].pokemon[opp_id as usize].status = Status::None;
            self.state.sides[opp].pokemon[opp_id as usize].status_turns = 0;
            self.emit_public(PkAIEvent::CureStatus {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                status: pk_status("brn"),
                source: "sparklingaria".to_string(),
            });
        }

        // Jaw Lock traps both user and target (when neither is Ghost or already trapped)
        if hit_landed
            && !last_hit_sub
            && mv.id == "jawlock"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let can_trap = !self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Ghost)
                && !self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Ghost)
                && !self.state.sides[side].pokemon[mon_id as usize].trapped_by_move
                && !self.state.sides[opp].pokemon[opp_id as usize].trapped_by_move;
            if can_trap {
                self.state.sides[side].pokemon[mon_id as usize].trapped_by_move = true;
                self.state.sides[opp].pokemon[opp_id as usize].trapped_by_move = true;
            }
        }

        // Thief / Covet steal target's removable item if user has no item (and didn't consume Gem this move)
        if hit_landed
            && !last_hit_sub
            && matches!(mv.id.as_str(), "thief" | "covet")
            && !gem_active
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let atk_no_item = self.state.sides[side].pokemon[mon_id as usize]
                .item_id(&self.dex)
                .is_empty();
            let can_steal = atk_no_item && {
                let t = &self.state.sides[opp].pokemon[opp_id as usize];
                self.item_is_removable(t) && t.ability_id(&self.dex) != "stickyhold"
            };
            if can_steal {
                let stolen_idx = self.state.sides[opp].pokemon[opp_id as usize].item_idx;
                let stolen_id = self.state.sides[opp].pokemon[opp_id as usize]
                    .item_id(&self.dex)
                    .to_string();
                {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    om.item_consumed = true;
                    om.choice_locked_slot = None;
                }
                self.mark_unburden_if_needed(opp, opp_id);
                let atk_m = &mut self.state.sides[side].pokemon[mon_id as usize];
                atk_m.item_idx = stolen_idx;
                atk_m.item_consumed = false;
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: stolen_id.clone(),
                    state: ItemState::Removed,
                });
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: stolen_id,
                    state: ItemState::Held,
                });
                self.check_hp_berries(side);
                self.check_status_berries(side);
                self.check_confusion_berries(side);
                self.check_mental_herb(side);
            }
        }

        // Fell Stinger (+3 Atk on KO)
        if hit_landed
            && mv.id == "fellstinger"
            && self.state.sides[opp].pokemon[opp_id as usize].fainted
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            self.apply_stat_boost(side, 0, 3, false);
        }

        // Knock Off removes target item (Showdown `onAfterHit`: fires if attacker alive and didn't hit Substitute, even on KO!)
        if hit_landed
            && !last_hit_sub
            && mv.id == "knockoff"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            let target = &self.state.sides[opp].pokemon[opp_id as usize];
            let can_remove =
                self.item_is_removable(target) && target.ability_id(&self.dex) != "stickyhold";
            if can_remove {
                let removed = target.item_id(&self.dex).to_string();
                let target_fainted = target.fainted;
                {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    om.item_consumed = true;
                    om.choice_locked_slot = None;
                }
                if !target_fainted {
                    self.mark_unburden_if_needed(opp, opp_id);
                }
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: removed,
                    state: ItemState::Removed,
                });
            }
        }

        // Salt Cure volatile
        if hit_landed
            && !last_hit_sub
            && mv.id == "saltcure"
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].salt_cure
        {
            self.state.sides[opp].pokemon[opp_id as usize].salt_cure = true;
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                volatile: "saltcure".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
        }

        // Berserk (`onAfterMoveSecondary`: Champions Sheer Force does NOT suppress AfterMoveSecondary!)
        if hit_landed
            && total_damage > 0
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
            && self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex) == "berserk"
        {
            let m = &self.state.sides[opp].pokemon[opp_id as usize];
            if m.hp * 2 <= m.max_hp && opp_hp_before_move * 2 > m.max_hp {
                self.apply_stat_boost(opp, 2, 1, false);
            }
        }

        // KO abilities (Moxie, Champions Eelevate, Battle Bond — do NOT fire if KO ended the battle!)
        if self.state.sides[opp].pokemon[opp_id as usize].fainted
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.state.sides[opp].alive_brought_count() > 0
        {
            let atk_ab_ko = self.state.sides[side].pokemon[mon_id as usize]
                .ability_id(&self.dex)
                .to_string();
            match atk_ab_ko.as_str() {
                "moxie" => {
                    self.apply_stat_boost(side, 0, 1, false);
                }
                "eelevate" => {
                    // Best raw stat among atk(1), def(2), spa(3), spd(4), spe(5) (ties broken in that exact order)
                    let stats = self.state.sides[side].pokemon[mon_id as usize].stats;
                    let mut best_i = 0usize;
                    let mut best_v = stats[1];
                    for st_i in 1..5 {
                        if stats[st_i + 1] > best_v {
                            best_v = stats[st_i + 1];
                            best_i = st_i;
                        }
                    }
                    self.apply_stat_boost(side, best_i, 1, false);
                }
                "battlebond" => {
                    let can_bond = {
                        let m = &self.state.sides[side].pokemon[mon_id as usize];
                        !m.bond_triggered
                            && self.dex.species[m.species_idx].id == "greninjabond"
                            && self.state.sides[opp].alive_brought_count() > 0
                    };
                    if can_bond {
                        self.state.sides[side].pokemon[mon_id as usize].bond_triggered = true;
                        self.apply_stat_boost(side, 0, 1, false);
                        self.apply_stat_boost(side, 2, 1, false);
                        self.apply_stat_boost(side, 4, 1, false);
                    }
                }
                _ => {}
            }
        }

        // Post-move `eachEvent('Update')` (`champions/scripts.js:609`, before afterMoveSecondary!)
        if hit_landed {
            self.each_event_update();
        }
        // Post-move HP berry triggers (Sitrus / Oran Berry after Knock Off / recoil / Life Orb / Rough Skin)
        self.check_hp_berries(opp);
        self.check_hp_berries(side);

        // Defender reactive switch items (`Eject Button` / `Red Card`) — Champions Sheer Force does NOT suppress AfterMoveSecondary!
        let mut forced_pivot_side: Option<usize> = None;
        let mut red_card_dragged = false;
        if hit_landed && total_damage > 0 && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let def_item = self.state.sides[opp].pokemon[opp_id as usize]
                .item_id(&self.dex)
                .to_string();
            if def_item == "ejectbutton" && !self.state.sides[opp].bench_alive_mon_ids().is_empty()
            {
                self.state.sides[opp].pokemon[opp_id as usize].item_consumed = true;
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: "ejectbutton".to_string(),
                    state: ItemState::Consumed,
                });
                forced_pivot_side = Some(opp);
            } else if def_item == "redcard"
                && !self.state.sides[side].pokemon[mon_id as usize].fainted
                && !self.state.sides[side].bench_alive_mon_ids().is_empty()
            {
                self.state.sides[opp].pokemon[opp_id as usize].item_consumed = true;
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: "redcard".to_string(),
                    state: ItemState::Consumed,
                });
                red_card_dragged = true;
            }
        }

        // Shell Bell (`onAfterMoveSecondarySelf`, runs BEFORE Dragon Tail / Circle Throw drag-in!)
        if hit_landed
            && total_damage > 0
            && !atk_sheer_suppressed
            && !red_card_dragged
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "shellbell"
        {
            let needs_heal = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.hp < m.max_hp && m.heal_block_turns == 0
            };
            if needs_heal {
                let heal = (total_damage / 8).max(1) as u16;
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: "shellbell".to_string(),
                    state: ItemState::Held,
                });
                self.heal_mon(side, heal, "shellbell");
            }
        }

        // Damaging phazing (`Dragon Tail`, `Circle Throw`): drags in random opponent bench mon (blocked by Substitute / Suction Cups / Guard Dog)
        if hit_landed
            && !last_hit_sub
            && mv.force_switch
            && !red_card_dragged
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let def_ab_ph = self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex);
            let blocked_ph = !mold_breaker && matches!(def_ab_ph, "suctioncups" | "guarddog");
            if !blocked_ph && !self.state.sides[opp].bench_alive_mon_ids().is_empty() {
                self.drag_in_random(opp);
                return [false; 2];
            }
        }

        if red_card_dragged {
            self.drag_in_random(side);
            return [false; 2];
        }
        let mut switch_flags = [false; 2];
        if let Some(es) = forced_pivot_side {
            switch_flags[es] = true;
        }
        if hit_landed && mv.self_switch && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            switch_flags[side] = true;
        }
        switch_flags
    }

    fn apply_move_fail_recoil(&mut self, side: usize, mon_id: u8, mv: &MoveData) {
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.ability_id(&self.dex) == "magicguard" {
            return;
        }
        let max_hp = mon.max_hp;
        if matches!(mv.id.as_str(), "highjumpkick" | "axekick" | "supercellslam") {
            let crash = (max_hp / 2).max(1);
            self.apply_direct_damage(side, crash, &mv.id, false, 0);
        } else if mv.id == "steelbeam" {
            let rec = (max_hp as u32).div_ceil(2).max(1) as u16;
            self.apply_direct_damage(side, rec, "steelbeam", false, 0);
        }
    }

    fn execute_non_targeted_status(
        &mut self,
        side: usize,
        mon_id: u8,
        mv: &MoveData,
    ) -> (bool, bool) {
        let opp = 1 - side;
        self.emit_public(PkAIEvent::Move {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            move_id: mv.id.clone(),
            targets: vec![TargetRef {
                side: pk_side(side),
                slot: Slot::A,
            }],
            spread: false,
            failed: false,
        });

        // Special M2.4 self/field/team status moves
        match mv.id.as_str() {
            "haze" => {
                for s in 0..2 {
                    if let Some(mid) = self.state.sides[s].active[0] {
                        let alive = !self.state.sides[s].pokemon[mid as usize].fainted;
                        if alive {
                            self.state.sides[s].pokemon[mid as usize].boosts = [0; 7];
                            self.emit_public(PkAIEvent::SetBoosts {
                                side: pk_side(s),
                                slot: Slot::A,
                                mon_id: pk_mon(mid),
                                boosts: pk_boosts([0; 7]),
                                source: "haze".to_string(),
                            });
                        }
                    }
                }
                return (true, false);
            }
            "tidyup" => {
                for s in 0..2 {
                    if let Some(mid) = self.state.sides[s].active[0] {
                        let had_sub = self.state.sides[s].pokemon[mid as usize].substitute_hp > 0;
                        if had_sub {
                            self.state.sides[s].pokemon[mid as usize].substitute_hp = 0;
                            self.emit_public(PkAIEvent::Volatile {
                                side: pk_side(s),
                                slot: Slot::A,
                                mon_id: pk_mon(mid),
                                volatile: "substitute".to_string(),
                                active: false,
                                detail: None,
                                duration: None,
                                sub_hp: None,
                            });
                        }
                    }
                    self.clear_hazards(s);
                }
                self.apply_stat_boost(side, 0, 1, false);
                self.apply_stat_boost(side, 4, 1, false);
                return (true, false);
            }
            "bellydrum" => {
                let (hp, max_hp, atk_b) = {
                    let m = &self.state.sides[side].pokemon[mon_id as usize];
                    (m.hp, m.max_hp, m.boosts[0])
                };
                if hp <= max_hp / 2 || atk_b >= 6 || max_hp == 1 {
                    return (false, false);
                }
                self.apply_direct_damage(side, max_hp / 2, "bellydrum", false, 0);
                self.apply_stat_boost(side, 0, 12, false);
                return (true, false);
            }
            "clangoroussoul" => {
                let mut any = false;
                for i in 0..5 {
                    if self.apply_stat_boost(side, i, 1, false) {
                        any = true;
                    }
                }
                if !any {
                    return (false, false);
                }
                let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
                let cost = (max_hp as u32 * 33 / 100) as u16;
                self.apply_direct_damage(side, cost, "clangoroussoul", false, 0);
                return (true, false);
            }
            "curse" => {
                // Non-Ghost Curse (`mv.target` changed to `"self"` in `execute_move`)
                self.apply_stat_boost(side, 4, -1, false);
                self.apply_stat_boost(side, 0, 1, false);
                self.apply_stat_boost(side, 1, 1, false);
                return (true, false);
            }
            "focusenergy" => {
                if self.state.sides[side].pokemon[mon_id as usize].focus_energy {
                    return (false, false);
                }
                self.state.sides[side].pokemon[mon_id as usize].focus_energy = true;
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "focusenergy".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                return (true, false);
            }
            "charge" => {
                self.state.sides[side].pokemon[mon_id as usize].charged = true;
                self.apply_stat_boost(side, 3, 1, false);
                return (true, false);
            }
            "healbell" => {
                let mut any = false;
                let n = self.state.sides[side].pokemon.len();
                for i in 0..n {
                    let skip = i != mon_id as usize && {
                        let ab = self.state.sides[side].pokemon[i].ability_id(&self.dex);
                        matches!(ab, "soundproof" | "goodasgold")
                    };
                    if skip || self.state.sides[side].pokemon[i].fainted {
                        continue;
                    }
                    let old_st = self.state.sides[side].pokemon[i].status;
                    if old_st != Status::None {
                        let mid = self.state.sides[side].pokemon[i].mon_id;
                        let m = &mut self.state.sides[side].pokemon[i];
                        m.status = Status::None;
                        m.status_turns = 0;
                        m.toxic_counter = 0;
                        self.emit_public(PkAIEvent::CureStatus {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mid),
                            status: pk_status(old_st.as_str()),
                            source: "healbell".to_string(),
                        });
                        any = true;
                    }
                }
                return (any, false);
            }
            "chillyreception" => {
                let item = self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex);
                let turns = if item == "icyrock" { 8 } else { 5 };
                self.set_weather(Weather::Snow, turns, "chillyreception");
                return (true, true);
            }
            "shedtail" => {
                let has_bench = !self.state.sides[side].bench_alive_mon_ids().is_empty();
                let (hp, max_hp, has_sub) = {
                    let m = &self.state.sides[side].pokemon[mon_id as usize];
                    (m.hp, m.max_hp, m.substitute_hp > 0)
                };
                let cost = (max_hp as u32).div_ceil(2) as u16;
                if !has_bench || has_sub || hp <= cost {
                    return (false, false);
                }
                self.apply_direct_damage(side, cost, "shedtail", false, 0);
                let had_pt = {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    let pt = m.partially_trapped_turns > 0;
                    m.partially_trapped_turns = 0;
                    m.partially_trapped_band = false;
                    pt
                };
                if had_pt {
                    self.emit_public(PkAIEvent::Volatile {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        volatile: "partiallytrapped".to_string(),
                        active: false,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                }
                self.state.sides[side].pending_shed_tail_sub = max_hp / 4;
                return (true, true);
            }
            "wish" => {
                if self.state.sides[side].wish_turns > 0 {
                    return (false, false);
                }
                let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
                self.state.sides[side].wish_turns = 2;
                self.state.sides[side].wish_hp = (max_hp / 2).max(1);
                self.emit_public(PkAIEvent::SlotCondition {
                    side: pk_side(side),
                    slot: Slot::A,
                    condition: "wish".to_string(),
                    active: true,
                    source_mon: None,
                    duration: None,
                });
                return (true, false);
            }
            "healingwish" => {
                if self.state.sides[side].bench_alive_mon_ids().is_empty() {
                    return (false, false);
                }
                let cur_hp = self.state.sides[side].pokemon[mon_id as usize].hp;
                self.apply_direct_damage(side, cur_hp, "healingwish", false, 0);
                self.state.sides[side].healing_wish = true;
                self.emit_public(PkAIEvent::SlotCondition {
                    side: pk_side(side),
                    slot: Slot::A,
                    condition: "healingwish".to_string(),
                    active: true,
                    source_mon: None,
                    duration: None,
                });
                return (true, false);
            }
            "destinybond" => {
                self.state.sides[side].pokemon[mon_id as usize].destiny_bond = true;
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "destinybond".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                return (true, false);
            }
            "perishsong" => {
                let mut any = false;
                for s in 0..2 {
                    if let Some(mid) = self.state.sides[s].active[0] {
                        let ok = {
                            let m = &self.state.sides[s].pokemon[mid as usize];
                            !m.fainted
                                && m.perish_turns == 0
                                && m.ability_id(&self.dex) != "soundproof"
                        };
                        if ok {
                            self.state.sides[s].pokemon[mid as usize].perish_turns = 4;
                            self.emit_public(PkAIEvent::Volatile {
                                side: pk_side(s),
                                slot: Slot::A,
                                mon_id: pk_mon(mid),
                                volatile: "perish3".to_string(),
                                active: true,
                                detail: None,
                                duration: None,
                                sub_hp: None,
                            });
                            any = true;
                        }
                    }
                }
                return (any, false);
            }
            _ => {}
        }

        // Self stat boosts (Swords Dance, Nasty Plot, Calm Mind, Dragon Dance, Bulk Up, Shell Smash, Growth, etc.)
        if !mv.boosts.is_empty() {
            for (i, &d) in mv.boosts.values.iter().enumerate() {
                if d != 0 {
                    self.apply_stat_boost(side, i, d, false);
                }
            }
        }
        // Healing moves (fail at full HP; Roost does not ground if it fails!)
        if let Some((num, den)) = mv.heal {
            let (hp, max_hp) = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                (m.hp, m.max_hp)
            };
            if hp >= max_hp {
                return (false, false);
            }
            let amt = ((max_hp as u32 * num as u32 + den as u32 / 2) / den as u32).max(1) as u16;
            self.heal_mon(side, amt, &mv.id);
            if mv.id == "roost" {
                self.state.sides[side].pokemon[mon_id as usize].roost_grounded = true;
            }
        }
        if matches!(mv.id.as_str(), "moonlight" | "morningsun" | "synthesis") {
            let (hp, max_hp) = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                (m.hp, m.max_hp)
            };
            if hp >= max_hp {
                return (false, false);
            }
            // Exact Showdown `this.modify(maxhp, factor)`: uses `pokeRound` (round half-down)!
            let amt = match self.effective_weather() {
                Weather::Sun => modify_frac(max_hp as u32, 2, 3) as u16,
                Weather::None => modify_frac(max_hp as u32, 1, 2) as u16,
                _ => modify_frac(max_hp as u32, 1, 4) as u16,
            };
            self.heal_mon(side, amt.max(1), &mv.id);
        }
        if mv.id == "rest" {
            let (hp, max_hp, cur_status, ab, grounded) = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                (
                    m.hp,
                    m.max_hp,
                    m.status,
                    m.ability_id(&self.dex).to_string(),
                    self.is_grounded(m),
                )
            };
            let rest_blocked = hp >= max_hp
                || cur_status == Status::Slp
                || matches!(
                    ab.as_str(),
                    "insomnia" | "vitalspirit" | "purifyingsalt" | "sweetveil" | "comatose"
                )
                || (ab == "leafguard" && self.effective_weather() == Weather::Sun)
                || (matches!(self.state.field.terrain, Terrain::Electric | Terrain::Misty)
                    && grounded);
            if rest_blocked {
                return (false, false);
            }
            // Exact Showdown `rest.onHit`: calls `setStatus("slp")` (which invokes `slp.onStart`
            // and draws sleep duration RNG), then overwrites `statusState.time = 3` and heals to full!
            let _ = match self.config.status_ruleset {
                StatusRuleset::Champions => self.rng.sample(&[2u8, 3, 3]),
                StatusRuleset::Gen9Mainline
                | StatusRuleset::Gen7Mainline
                | StatusRuleset::Gen5Mainline => self.rng.random_range(2, 5) as u8,
            };
            {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.status = Status::Slp;
                m.status_turns = 3;
                m.toxic_counter = 0;
                m.hp = max_hp;
            }
            self.emit_public(PkAIEvent::Status {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                status: pk_status("slp"),
                source: "rest".to_string(),
                duration: None,
            });
            self.emit_public(PkAIEvent::Heal {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                hp_num: max_hp,
                hp_den: max_hp,
                source: "rest".to_string(),
            });
            self.check_status_berries(side);
        }
        if mv.id == "substitute" {
            let (has_sub, hp, cost) = {
                let mon = &self.state.sides[side].pokemon[mon_id as usize];
                (mon.substitute_hp > 0, mon.hp, mon.max_hp / 4)
            };
            if has_sub || hp <= cost {
                return (false, false);
            }
            let (new_hp, mhp, had_pt) = {
                let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
                mon.hp -= cost;
                mon.substitute_hp = cost;
                // Exact Showdown `substitute.condition.onStart`: clears `partiallytrapped`!
                let pt = mon.partially_trapped_turns > 0;
                mon.partially_trapped_turns = 0;
                mon.partially_trapped_band = false;
                (mon.hp, mon.max_hp, pt)
            };
            self.emit_public(PkAIEvent::Damage {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                hp_num: new_hp,
                hp_den: mhp,
                source: "substitute".to_string(),
                source_ref: None,
                crit: false,
                effectiveness: 0,
            });
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                volatile: "substitute".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
            if had_pt {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "partiallytrapped".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
        }
        // Weather / Terrain / Trick Room / Gravity (setting same active weather/terrain fails!)
        if let Some(w) = &mv.weather {
            let wt = Weather::from_id(w);
            if self.state.field.weather == wt {
                return (false, false);
            }
            let item = self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex);
            let turns = match (wt, item) {
                (Weather::Sun, "heatrock")
                | (Weather::Rain, "damprock")
                | (Weather::Sand, "smoothrock")
                | (Weather::Snow, "icyrock") => 8,
                _ => 5,
            };
            self.set_weather(wt, turns, &mv.id);
        }
        if let Some(t) = &mv.terrain {
            let tt = Terrain::from_id(t);
            if self.state.field.terrain == tt {
                return (false, false);
            }
            let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex)
                == "terrainextender"
            {
                8
            } else {
                5
            };
            self.set_terrain(tt, turns, &mv.id);
        }
        if mv.pseudo_weather.as_deref() == Some("trickroom") {
            let active = self.state.field.trick_room == 0;
            self.state.field.trick_room = if active { 5 } else { 0 };
            self.emit_public(PkAIEvent::FieldEffect {
                effect: "trickroom".to_string(),
                active,
                duration: None,
            });
        } else if mv.pseudo_weather.as_deref() == Some("gravity") {
            if self.state.field.gravity > 0 {
                return (false, false);
            }
            self.state.field.gravity = 5;
            self.emit_public(PkAIEvent::FieldEffect {
                effect: "gravity".to_string(),
                active: true,
                duration: None,
            });
        }
        // Side conditions (screens, tailwind, safeguard, hazards — never refresh if already active!)
        if let Some(sc) = &mv.side_condition {
            let light_clay =
                self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "lightclay";
            let screen_turns = if light_clay { 8 } else { 5 };
            match sc.as_str() {
                "reflect" => {
                    if self.state.sides[side].reflect > 0 {
                        return (false, false);
                    }
                    self.state.sides[side].reflect = screen_turns;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "reflect".to_string(),
                        layers: 1,
                        duration: None,
                    });
                }
                "lightscreen" => {
                    if self.state.sides[side].light_screen > 0 {
                        return (false, false);
                    }
                    self.state.sides[side].light_screen = screen_turns;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "lightscreen".to_string(),
                        layers: 1,
                        duration: None,
                    });
                }
                "auroraveil" => {
                    if self.effective_weather() != Weather::Snow
                        || self.state.sides[side].aurora_veil > 0
                    {
                        return (false, false);
                    }
                    self.state.sides[side].aurora_veil = screen_turns;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "auroraveil".to_string(),
                        layers: 1,
                        duration: None,
                    });
                }
                "tailwind" => {
                    if self.state.sides[side].tailwind > 0 {
                        return (false, false);
                    }
                    self.state.sides[side].tailwind = 4;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "tailwind".to_string(),
                        layers: 1,
                        duration: None,
                    });
                }
                "safeguard" => {
                    if self.state.sides[side].safeguard > 0 {
                        return (false, false);
                    }
                    self.state.sides[side].safeguard = 5;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "safeguard".to_string(),
                        layers: 1,
                        duration: None,
                    });
                }
                "stealthrock" => {
                    if self.state.sides[opp].stealth_rock {
                        return (false, false);
                    }
                    self.state.sides[opp].stealth_rock = true;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(opp),
                        condition: "stealthrock".to_string(),
                        layers: 1,
                        duration: None,
                    });
                }
                "spikes" => {
                    if self.state.sides[opp].spikes >= 3 {
                        return (false, false);
                    }
                    self.state.sides[opp].spikes += 1;
                    let l = self.state.sides[opp].spikes;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(opp),
                        condition: "spikes".to_string(),
                        layers: l,
                        duration: None,
                    });
                }
                "toxicspikes" => {
                    if self.state.sides[opp].toxic_spikes >= 2 {
                        return (false, false);
                    }
                    self.state.sides[opp].toxic_spikes += 1;
                    let l = self.state.sides[opp].toxic_spikes;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(opp),
                        condition: "toxicspikes".to_string(),
                        layers: l,
                        duration: None,
                    });
                }
                "stickyweb" => {
                    if self.state.sides[opp].sticky_web {
                        return (false, false);
                    }
                    self.state.sides[opp].sticky_web = true;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(opp),
                        condition: "stickyweb".to_string(),
                        layers: 1,
                        duration: None,
                    });
                }
                _ => {}
            }
        }
        (true, false)
    }

    fn execute_targeted_status(
        &mut self,
        side: usize,
        opp: usize,
        mv: &MoveData,
        has_remaining_move: bool,
    ) -> (bool, bool) {
        let Some(opp_id) = self.state.sides[opp].active[0] else {
            return (false, false);
        };
        let Some(atk_id) = self.state.sides[side].active[0] else {
            return (false, false);
        };
        // Good as Gold blocks status moves
        if self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex) == "goodasgold" {
            return (false, false);
        }
        // Substitute blocks targeted status moves unless `bypass_sub` / `sound` / `Infiltrator` / `Stalwart`
        let atk_ab = self.state.sides[side].pokemon[atk_id as usize].ability_id(&self.dex);
        let sub_blocked = self.state.sides[opp].pokemon[opp_id as usize].substitute_hp > 0
            && !mv.bypass_sub
            && !mv.sound
            && !matches!(atk_ab, "infiltrator" | "stalwart")
            && mv.id != "psychup";
        if sub_blocked {
            return (false, false);
        }
        match mv.id.as_str() {
            "defog" => {
                self.clear_hazards(side);
                self.clear_hazards(opp);
                if self.state.sides[opp].reflect > 0 {
                    self.state.sides[opp].reflect = 0;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(opp),
                        condition: "reflect".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
                if self.state.sides[opp].light_screen > 0 {
                    self.state.sides[opp].light_screen = 0;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(opp),
                        condition: "lightscreen".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
                if self.state.sides[opp].aurora_veil > 0 {
                    self.state.sides[opp].aurora_veil = 0;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(opp),
                        condition: "auroraveil".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
                if self.state.sides[opp].safeguard > 0 {
                    self.state.sides[opp].safeguard = 0;
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(opp),
                        condition: "safeguard".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
                self.apply_stat_boost(opp, 6, -1, true);
                return (true, false);
            }
            "taunt" => {
                // Exact Showdown `taunt.condition`: fails if already active; `if (target.activeTurns && !willMove) duration++`
                if self.state.sides[opp].pokemon[opp_id as usize].taunt_turns > 0 {
                    return (false, false);
                }
                let opp_active_turns = self.state.sides[opp].pokemon[opp_id as usize].active_turns;
                self.state.sides[opp].pokemon[opp_id as usize].taunt_turns =
                    if opp_active_turns > 0 && !has_remaining_move {
                        4
                    } else {
                        3
                    };
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    volatile: "taunt".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                return (true, false);
            }
            "leechseed" => {
                if self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Grass)
                    || self.state.sides[opp].pokemon[opp_id as usize].leech_seed
                {
                    return (false, false);
                }
                self.state.sides[opp].pokemon[opp_id as usize].leech_seed = true;
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    volatile: "leechseed".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                return (true, false);
            }
            "partingshot" => {
                let c1 = self.apply_stat_boost(opp, 0, -1, true);
                let c2 = self.apply_stat_boost(opp, 2, -1, true);
                let mirror = self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex)
                    == "mirrorarmor";
                let ok = c1 || c2 || mirror;
                return (ok, ok);
            }
            "curse" => {
                // Ghost Curse: user loses floor(max_hp / 2), inflicts `cursed` volatile on foe!
                if self.state.sides[opp].pokemon[opp_id as usize].cursed {
                    return (false, false);
                }
                let cost = self.state.sides[side].pokemon[atk_id as usize].max_hp / 2;
                self.apply_direct_damage(side, cost, "curse", false, 0);
                self.state.sides[opp].pokemon[opp_id as usize].cursed = true;
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    volatile: "curse".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                return (true, false);
            }
            "painsplit" => {
                let hp1_old = self.state.sides[side].pokemon[atk_id as usize].hp;
                let hp2_old = self.state.sides[opp].pokemon[opp_id as usize].hp;
                let avg = ((hp1_old as u32 + hp2_old as u32) / 2).max(1) as u16;
                let m2_max = self.state.sides[opp].pokemon[opp_id as usize].max_hp;
                let hp2_new = avg.min(m2_max);
                self.state.sides[opp].pokemon[opp_id as usize].hp = hp2_new;
                if hp2_new < hp2_old {
                    self.emit_public(PkAIEvent::Damage {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        hp_num: hp2_new,
                        hp_den: m2_max,
                        source: "painsplit".to_string(),
                        source_ref: None,
                        crit: false,
                        effectiveness: 0,
                    });
                } else {
                    self.emit_public(PkAIEvent::Heal {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        hp_num: hp2_new,
                        hp_den: m2_max,
                        source: "painsplit".to_string(),
                    });
                }
                let m1_max = self.state.sides[side].pokemon[atk_id as usize].max_hp;
                let hp1_new = avg.min(m1_max);
                self.state.sides[side].pokemon[atk_id as usize].hp = hp1_new;
                if hp1_new < hp1_old {
                    self.emit_public(PkAIEvent::Damage {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(atk_id),
                        hp_num: hp1_new,
                        hp_den: m1_max,
                        source: "painsplit".to_string(),
                        source_ref: None,
                        crit: false,
                        effectiveness: 0,
                    });
                } else {
                    self.emit_public(PkAIEvent::Heal {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(atk_id),
                        hp_num: hp1_new,
                        hp_den: m1_max,
                        source: "painsplit".to_string(),
                    });
                }
                return (true, false);
            }
            "strengthsap" => {
                let opp_mon = &self.state.sides[opp].pokemon[opp_id as usize];
                if opp_mon.boosts[0] <= -6 {
                    return (false, false);
                }
                let heal_amt =
                    apply_boost(opp_mon.stats[1] as u32, opp_mon.boosts[0]).max(1) as u16;
                let opp_ooze = opp_mon.ability_id(&self.dex) == "liquidooze";
                let atk_big_root =
                    self.state.sides[side].pokemon[atk_id as usize].item_id(&self.dex) == "bigroot";
                let heal_amt = if atk_big_root {
                    poke_round_4096(heal_amt as u32, 5324).max(1) as u16
                } else {
                    heal_amt
                };
                let lowered = self.apply_stat_boost(opp, 0, -1, true);
                if opp_ooze {
                    if self.state.sides[side].pokemon[atk_id as usize].ability_id(&self.dex)
                        != "magicguard"
                    {
                        self.apply_direct_damage(side, heal_amt, "liquidooze", false, 0);
                    }
                } else {
                    self.heal_mon(side, heal_amt, "strengthsap");
                }
                return (lowered || heal_amt > 0, false);
            }
            "yawn" => {
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                let ab = om.ability_id(&self.dex);
                let slp_immune = om.status != Status::None
                    || om.yawn_turns > 0
                    || matches!(
                        ab,
                        "insomnia" | "vitalspirit" | "sweetveil" | "purifyingsalt"
                    )
                    || (ab == "leafguard" && self.effective_weather() == Weather::Sun)
                    || (matches!(self.state.field.terrain, Terrain::Electric | Terrain::Misty)
                        && self.is_grounded(om))
                    || (self.state.sides[opp].safeguard > 0 && atk_ab != "infiltrator");
                if slp_immune {
                    return (false, false);
                }
                self.state.sides[opp].pokemon[opp_id as usize].yawn_turns = 2;
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    volatile: "yawn".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                return (true, false);
            }
            "psychup" => {
                let opp_boosts = self.state.sides[opp].pokemon[opp_id as usize].boosts;
                let opp_fe = self.state.sides[opp].pokemon[opp_id as usize].focus_energy;
                let am = &mut self.state.sides[side].pokemon[atk_id as usize];
                am.boosts = opp_boosts;
                am.focus_energy = opp_fe;
                self.emit_public(PkAIEvent::SetBoosts {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    boosts: pk_boosts(opp_boosts),
                    source: "psychup".to_string(),
                });
                if opp_fe {
                    self.emit_public(PkAIEvent::Volatile {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(atk_id),
                        volatile: "focusenergy".to_string(),
                        active: true,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                }
                return (true, false);
            }
            "topsyturvy" => {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                let mut any = false;
                for b in &mut om.boosts {
                    if *b != 0 {
                        *b = -*b;
                        any = true;
                    }
                }
                let new_boosts = om.boosts;
                if any {
                    self.emit_public(PkAIEvent::SetBoosts {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        boosts: pk_boosts(new_boosts),
                        source: "topsyturvy".to_string(),
                    });
                }
                return (any, false);
            }
            "trick" | "switcheroo" => {
                if self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex)
                    == "stickyhold"
                {
                    return (false, false);
                }
                let a_has = !self.state.sides[side].pokemon[atk_id as usize]
                    .item_id(&self.dex)
                    .is_empty();
                let o_has = !self.state.sides[opp].pokemon[opp_id as usize]
                    .item_id(&self.dex)
                    .is_empty();
                if !a_has && !o_has {
                    return (false, false);
                }
                let a_ok = !a_has
                    || self.item_is_removable(&self.state.sides[side].pokemon[atk_id as usize]);
                let o_ok = !o_has
                    || self.item_is_removable(&self.state.sides[opp].pokemon[opp_id as usize]);
                if !a_ok || !o_ok {
                    return (false, false);
                }
                let a_item = if a_has {
                    self.state.sides[side].pokemon[atk_id as usize].item_idx
                } else {
                    None
                };
                let o_item = if o_has {
                    self.state.sides[opp].pokemon[opp_id as usize].item_idx
                } else {
                    None
                };
                let a_name = a_item.map(|i| self.dex.items[i].id.clone());
                let o_name = o_item.map(|i| self.dex.items[i].id.clone());
                {
                    let am = &mut self.state.sides[side].pokemon[atk_id as usize];
                    am.item_idx = o_item;
                    am.item_consumed = o_item.is_none();
                    am.choice_locked_slot = None;
                }
                {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    om.item_idx = a_item;
                    om.item_consumed = a_item.is_none();
                    om.choice_locked_slot = None;
                }
                if let Some(ref an) = a_name {
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        item: an.clone(),
                        state: ItemState::Tricked,
                    });
                } else if let Some(ref on) = o_name {
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        item: on.clone(),
                        state: ItemState::Removed,
                    });
                }
                if let Some(ref on) = o_name {
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(atk_id),
                        item: on.clone(),
                        state: ItemState::Tricked,
                    });
                } else if let Some(ref an) = a_name {
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(atk_id),
                        item: an.clone(),
                        state: ItemState::Removed,
                    });
                }
                if a_has && o_item.is_none() {
                    self.mark_unburden_if_needed(side, atk_id);
                }
                if o_has && a_item.is_none() {
                    self.mark_unburden_if_needed(opp, opp_id);
                }
                for s in [opp, side] {
                    self.check_hp_berries(s);
                    self.check_status_berries(s);
                    self.check_confusion_berries(s);
                    self.check_leppa_berry(s);
                    self.check_mental_herb(s);
                }
                return (true, false);
            }
            "soak" => {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                if !om.has_second_type && om.types[0] == TypeId::Water {
                    return (false, false);
                }
                om.types = [TypeId::Water, TypeId::Water];
                om.has_second_type = false;
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    types: vec![PokeType::Water],
                    added: false,
                });
                return (true, false);
            }
            "magicpowder" => {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                if !om.has_second_type && om.types[0] == TypeId::Psychic {
                    return (false, false);
                }
                om.types = [TypeId::Psychic, TypeId::Psychic];
                om.has_second_type = false;
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    types: vec![PokeType::Psychic],
                    added: false,
                });
                return (true, false);
            }
            "meanlook" | "block" => {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                if om.has_type(TypeId::Ghost) || om.trapped_by_move {
                    return (false, false);
                }
                om.trapped_by_move = true;
                return (true, false);
            }
            "encore" => {
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                if om.encore_turns > 0 || om.ability_id(&self.dex) == "aromaveil" {
                    return (false, false);
                }
                let Some(last_idx) = om.last_move_idx else {
                    return (false, false);
                };
                if self.dex.moves[last_idx].fail_encore {
                    return (false, false);
                }
                let has_pp = om
                    .moves
                    .iter()
                    .any(|ms| ms.move_idx == last_idx && ms.pp > 0);
                if !has_pp {
                    return (false, false);
                }
                let dur = if has_remaining_move { 3 } else { 4 };
                let om_mut = &mut self.state.sides[opp].pokemon[opp_id as usize];
                om_mut.encore_turns = dur;
                om_mut.encore_move_idx = Some(last_idx);
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    volatile: "encore".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                return (true, false);
            }
            "disable" => {
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                if om.disable_turns > 0 || om.ability_id(&self.dex) == "aromaveil" {
                    return (false, false);
                }
                let Some(last_idx) = om.last_move_idx else {
                    return (false, false);
                };
                if self.dex.moves[last_idx].id == "struggle" {
                    return (false, false);
                }
                let has_pp = om
                    .moves
                    .iter()
                    .any(|ms| ms.move_idx == last_idx && ms.pp > 0);
                if !has_pp {
                    return (false, false);
                }
                let dur = if has_remaining_move { 4 } else { 5 };
                let om_mut = &mut self.state.sides[opp].pokemon[opp_id as usize];
                om_mut.disable_turns = dur;
                om_mut.disable_move_idx = Some(last_idx);
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    volatile: "disable".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                return (true, false);
            }
            _ => {}
        }
        if mv.force_switch {
            let mold_breaker = matches!(atk_ab, "moldbreaker" | "teravolt" | "turboblaze");
            let def_ab = self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex);
            if self.state.sides[opp].bench_alive_mon_ids().is_empty()
                || (!mold_breaker && matches!(def_ab, "suctioncups" | "guarddog"))
            {
                return (false, false);
            }
            // Exact Showdown order: `hitStepMoveHitLoop` `eachEvent('Update')` runs BEFORE `dragIn`!
            self.each_event_update_pre_faint();
            self.each_event_update();
            self.drag_in_random(opp);
            return (true, false);
        }
        if mv.id == "memento" {
            let c1 = self.apply_stat_boost(opp, 0, -2, true);
            let c2 = self.apply_stat_boost(opp, 2, -2, true);
            let cur_hp = self.state.sides[side].pokemon[atk_id as usize].hp;
            self.apply_direct_damage(side, cur_hp, "memento", false, 0);
            return (c1 || c2, false);
        }
        let mut any_effect = false;
        if let Some(st) = &mv.status {
            if self.try_inflict_status(opp, Status::from_id(st), &mv.id) {
                any_effect = true;
            }
        }
        if !mv.boosts.is_empty() {
            for (i, &d) in mv.boosts.values.iter().enumerate() {
                if d != 0 && self.apply_stat_boost(opp, i, d, true) {
                    any_effect = true;
                }
            }
        }
        if mv.volatile_status.as_deref() == Some("confusion") {
            let atk_infiltrator = self.state.sides[side].pokemon[atk_id as usize]
                .ability_id(&self.dex)
                == "infiltrator";
            let (def_ab, already_conf, grounded) = {
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                (
                    om.ability_id(&self.dex).to_string(),
                    om.confusion_turns > 0,
                    self.is_grounded(om),
                )
            };
            let safe = self.state.sides[opp].safeguard > 0 && !atk_infiltrator;
            let misty = self.state.field.terrain == Terrain::Misty && grounded;
            if !already_conf && !safe && !misty && def_ab != "owntempo" {
                self.state.sides[opp].pokemon[opp_id as usize].confusion_turns =
                    self.rng.random_range(2, 6) as u8;
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    volatile: "confusion".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                self.check_confusion_berries(opp);
                any_effect = true;
            }
        }
        let succeeded = any_effect
            || (mv.status.is_none()
                && mv.boosts.is_empty()
                && mv.volatile_status.as_deref() != Some("confusion"));
        (succeeded, succeeded && mv.self_switch)
    }

    fn clear_hazards(&mut self, side: usize) {
        let sd = &mut self.state.sides[side];
        if sd.stealth_rock {
            sd.stealth_rock = false;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(side),
                condition: "stealthrock".to_string(),
                layers: 0,
                duration: None,
            });
        }
        if self.state.sides[side].spikes > 0 {
            self.state.sides[side].spikes = 0;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(side),
                condition: "spikes".to_string(),
                layers: 0,
                duration: None,
            });
        }
        if self.state.sides[side].toxic_spikes > 0 {
            self.state.sides[side].toxic_spikes = 0;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(side),
                condition: "toxicspikes".to_string(),
                layers: 0,
                duration: None,
            });
        }
        if self.state.sides[side].sticky_web {
            self.state.sides[side].sticky_web = false;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(side),
                condition: "stickyweb".to_string(),
                layers: 0,
                duration: None,
            });
        }
    }

    fn move_effectiveness(&self, mv: &MoveData, atk_side: usize, def_side: usize) -> Option<i8> {
        let def = self.state.sides[def_side].active_mon(0)?;
        let atk = self.state.sides[atk_side].active_mon(0)?;
        let gravity = self.state.field.gravity > 0;
        let def_item = def.item_id(&self.dex);
        // Air Balloon grants Ground immunity while held (unless Gravity)
        if mv.move_type == TypeId::Ground && def_item == "airballoon" && !gravity {
            return None;
        }
        // Iron Ball grounds Flying types and makes Ground moves neutral (0) against them
        if mv.move_type == TypeId::Ground
            && def_item == "ironball"
            && def.has_type(TypeId::Flying)
            && !gravity
        {
            return Some(0);
        }
        let (eff_types, eff_has_second) = if def.roost_grounded && def.has_type(TypeId::Flying) {
            if !def.has_second_type {
                ([TypeId::Normal, TypeId::Normal], false)
            } else if def.types[0] == TypeId::Flying {
                ([def.types[1], def.types[1]], false)
            } else {
                ([def.types[0], def.types[0]], false)
            }
        } else {
            (def.types, def.has_second_type)
        };
        let mut eff = self
            .dex
            .type_effectiveness(mv.move_type, eff_types, eff_has_second);
        // Freeze-Dry is super-effective against Water
        if mv.id == "freezedry" && def.has_type(TypeId::Water) {
            eff = Some(eff.unwrap_or(0) + 2);
        }
        // Scrappy / Mind's Eye bypass Ghost immunity for Normal/Fighting
        if eff.is_none()
            && matches!(mv.move_type, TypeId::Normal | TypeId::Fighting)
            && matches!(atk.ability_id(&self.dex), "scrappy" | "mindseye")
        {
            eff = Some(0);
        }
        // Flying Press adds Flying effectiveness onto Fighting effectiveness
        if mv.id == "flyingpress" {
            if let Some(base_eff) = eff {
                let fly_eff = self
                    .dex
                    .type_effectiveness(TypeId::Flying, eff_types, eff_has_second)
                    .unwrap_or(0);
                eff = Some(base_eff + fly_eff);
            }
        }
        eff
    }

    /// Exact Showdown Gen 9 / Champions damage calculation (`sim/battle-actions.ts`).
    #[allow(clippy::too_many_arguments)]
    fn compute_damage(
        &mut self,
        side: usize,
        opp: usize,
        mv: &MoveData,
        is_struggle: bool,
        gem_active: bool,
        type_changer_boosted: bool,
        has_remaining_move: bool,
        hit_i: u8,
    ) -> (u16, bool, i8) {
        let atk_mon = self.state.sides[side].active_mon(0).unwrap().clone();
        let def_mon = self.state.sides[opp].active_mon(0).unwrap().clone();
        let atk_ab = atk_mon.ability_id(&self.dex);
        let def_ab = def_mon.ability_id(&self.dex);
        let mold_breaker = matches!(atk_ab, "moldbreaker" | "teravolt" | "turboblaze");
        let is_phys = mv.category == MoveCategory::Physical;
        let bypass_sub = mv.sound || mv.bypass_sub || matches!(atk_ab, "infiltrator" | "stalwart");
        let hits_sub = def_mon.substitute_hp > 0 && !bypass_sub;

        // Disguise / Ice Face active check (when not Mold Breaker and not hitting Substitute)
        let disguise_intact = !mold_breaker
            && !hits_sub
            && def_ab == "disguise"
            && matches!(
                self.dex.species[def_mon.species_idx].id.as_str(),
                "mimikyu" | "mimikyutotem"
            );
        let ice_face_intact = !mold_breaker
            && !hits_sub
            && is_phys
            && def_ab == "iceface"
            && self.dex.species[def_mon.species_idx].id == "eiscue";

        // OHKO moves (Fissure / Guillotine / Horn Drill / Sheer Cold: bypass crit & randomizer)
        if mv.ohko.is_some() {
            return (def_mon.max_hp, false, 0);
        }

        // Fixed damage moves (Seismic Toss / Night Shade / Super Fang / Endeavor / Final Gambit)
        match mv.id.as_str() {
            "seismictoss" | "nightshade" => return (atk_mon.level as u16, false, 0),
            "superfang" => return ((def_mon.hp / 2).max(1), false, 0),
            "endeavor" => return (def_mon.hp.saturating_sub(atk_mon.hp), false, 0),
            "finalgambit" => return (atk_mon.hp, false, 0),
            _ => {}
        }

        // Crit ratio & roll (EXACT Showdown order: before basePower & randomizer!)
        let mut crit_ratio = mv.crit_ratio as i32;
        if atk_mon.focus_energy {
            crit_ratio += 2;
        }
        if atk_ab == "superluck" {
            crit_ratio += 1;
        }
        if matches!(atk_mon.item_id(&self.dex), "scopelens" | "razorclaw") {
            crit_ratio += 1;
        } else if atk_mon.item_id(&self.dex) == "leek"
            && matches!(
                self.dex.species[atk_mon.base_species_idx]
                    .base_species
                    .as_str(),
                "farfetchd" | "sirfetchd"
            )
        {
            crit_ratio += 2;
        }
        if atk_ab == "merciless" && matches!(def_mon.status, Status::Psn | Status::Tox) {
            crit_ratio = 4;
        }
        let crit_ratio = crit_ratio.clamp(0, 4) as usize;
        const CRIT_DENOM: [u32; 5] = [0, 24, 8, 2, 1];
        let crit_blocked = (!mold_breaker && matches!(def_ab, "battlearmor" | "shellarmor"))
            || disguise_intact
            || ice_face_intact;
        // Exact Showdown battle-actions.ts:1699-1705: ALWAYS rolls crit RNG first, then
        // `onCriticalHit` (Battle Armor / Shell Armor / Disguise / Ice Face) cancels it!
        let mut is_crit = if mv.will_crit {
            true
        } else if crit_ratio > 0 {
            self.rng.chance(1, CRIT_DENOM[crit_ratio])
        } else {
            false
        };
        if crit_blocked {
            is_crit = false;
        }

        // Base power (`basePowerCallback`) + Showdown-exact chained `onBasePower` 4096-scale modifiers!
        let mut bp = mv.base_power as u32;
        let mut bp_mod: u32 = 4096;
        match mv.id.as_str() {
            "facade" if atk_mon.status != Status::None => bp *= 2,
            "acrobatics" if atk_mon.item_id(&self.dex).is_empty() => bp *= 2,
            "hex" | "infernalparade" if def_mon.status != Status::None => bp *= 2,
            "venoshock" if matches!(def_mon.status, Status::Psn | Status::Tox) => bp *= 2,
            "risingvoltage"
                if self.state.field.terrain == Terrain::Electric && self.is_grounded(&def_mon) =>
            {
                bp *= 2
            }
            "tripleaxel" => bp = 20 * (hit_i as u32 + 1),
            "eruption" | "waterspout" | "dragonenergy" => {
                bp = (150 * atk_mon.hp as u32 / atk_mon.max_hp.max(1) as u32).max(1);
            }
            "flail" | "reversal" => {
                let ratio = ((atk_mon.hp as u32 * 48) / atk_mon.max_hp.max(1) as u32).max(1);
                bp = if ratio < 2 {
                    200
                } else if ratio < 5 {
                    150
                } else if ratio < 10 {
                    100
                } else if ratio < 17 {
                    80
                } else if ratio < 33 {
                    40
                } else {
                    20
                };
            }
            "lowkick" | "grassknot" => {
                let mut w = self.dex.species[def_mon.species_idx].weight_kg;
                if !mold_breaker {
                    if def_ab == "heavymetal" {
                        w *= 2.0;
                    } else if def_ab == "lightmetal" {
                        w /= 2.0;
                    }
                }
                bp = if w < 10.0 {
                    20
                } else if w < 25.0 {
                    40
                } else if w < 50.0 {
                    60
                } else if w < 100.0 {
                    80
                } else if w < 200.0 {
                    100
                } else {
                    120
                };
            }
            "heavyslam" | "heatcrash" => {
                let mut aw = self.dex.species[atk_mon.species_idx].weight_kg;
                if atk_ab == "heavymetal" {
                    aw *= 2.0;
                } else if atk_ab == "lightmetal" {
                    aw /= 2.0;
                }
                let mut dw = self.dex.species[def_mon.species_idx].weight_kg;
                if !mold_breaker {
                    if def_ab == "heavymetal" {
                        dw *= 2.0;
                    } else if def_ab == "lightmetal" {
                        dw /= 2.0;
                    }
                }
                bp = if aw >= dw * 5.0 {
                    120
                } else if aw >= dw * 4.0 {
                    100
                } else if aw >= dw * 3.0 {
                    80
                } else if aw >= dw * 2.0 {
                    60
                } else {
                    40
                };
            }
            "gyroball" => {
                let aspe = self.effective_speed_raw(side);
                let dspe = self.effective_speed_raw(opp);
                bp = (25 * dspe)
                    .checked_div(aspe)
                    .map_or(1, |v| (v + 1).min(150));
            }
            "electroball" => {
                let aspe = self.effective_speed_raw(side);
                let dspe = self.effective_speed_raw(opp);
                let ratio = aspe.checked_div(dspe).map_or(0, |v| v.min(4) as usize);
                bp = [40, 60, 80, 120, 150][ratio];
            }
            "storedpower" | "powertrip" => {
                let pos: u32 = atk_mon
                    .boosts
                    .iter()
                    .filter(|&&b| b > 0)
                    .map(|&b| b as u32)
                    .sum();
                bp = 20 + 20 * pos;
            }
            "crushgrip" | "hardpress" => {
                let coef: u64 = if mv.id == "crushgrip" { 120 } else { 100 };
                let ratio = (def_mon.hp as u64 * 4096) / def_mon.max_hp.max(1) as u64;
                let calc = (((coef * (100 * ratio) + 2047) / 4096) / 100) as u32;
                bp = calc.max(1);
            }
            "lastrespects" => {
                bp = 50 + 50 * self.state.sides[side].total_fainted as u32;
            }
            "ragefist" => {
                bp = (50 + 50 * atk_mon.times_attacked as u32).min(350);
            }
            "avalanche" if atk_mon.damaged_by_foe_this_turn => bp *= 2,
            "payback" if !def_mon.first_turn_active && !has_remaining_move => bp *= 2,
            "assurance" if def_mon.hurt_this_turn => bp *= 2,
            "stompingtantrum" | "temperflare" if atk_mon.move_last_turn_failed => bp *= 2,
            _ => {}
        }
        // Chained `onBasePower` move callbacks
        if mv.id == "expandingforce"
            && self.state.field.terrain == Terrain::Psychic
            && self.is_grounded(&atk_mon)
        {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if mv.id == "barbbarrage" && matches!(def_mon.status, Status::Psn | Status::Tox) {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if mv.id == "lashout" && atk_mon.stats_lowered_this_turn {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if mv.id == "gravapple" && self.state.field.gravity > 0 {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if mv.id == "ficklebeam" && self.rng.chance(3, 10) {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if mv.id == "mistyexplosion"
            && self.state.field.terrain == Terrain::Misty
            && self.is_grounded(&atk_mon)
        {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if mv.id == "knockoff" && self.item_is_removable(&def_mon) {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if type_changer_boosted {
            bp_mod = chain_mod(bp_mod, 4915);
        }
        if atk_ab == "technician" && bp <= 60 {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == "toughclaws" && mv.contact {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        if atk_ab == "ironfist" && mv.punching {
            bp_mod = chain_mod(bp_mod, 4915);
        }
        if atk_ab == "strongjaw" && mv.biting {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == "sharpness" && mv.slicing {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == "megalauncher" && mv.pulse {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == "punkrock" && mv.sound {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        if atk_ab == "steelyspirit" && mv.move_type == TypeId::Steel {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == "reckless"
            && (mv.recoil.is_some()
                || matches!(mv.id.as_str(), "highjumpkick" | "axekick" | "supercellslam"))
        {
            bp_mod = chain_mod(bp_mod, 4915);
        }
        if atk_ab == "sheerforce" && !mv.secondaries.is_empty() {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        if atk_ab == "analytic" && !has_remaining_move {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        let eff_weather = self.effective_weather();
        if atk_ab == "sandforce"
            && eff_weather == Weather::Sand
            && matches!(mv.move_type, TypeId::Rock | TypeId::Ground | TypeId::Steel)
        {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        // Champions Toxic Boost is 2x (`data/mods/champions/abilities.ts`)!
        if atk_ab == "toxicboost" && is_phys && matches!(atk_mon.status, Status::Psn | Status::Tox)
        {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if atk_ab == "supremeoverlord" && self.state.sides[side].total_fainted > 0 {
            const OVERLORD_MODS: [u32; 6] = [4096, 4506, 4915, 5325, 5734, 6144];
            let f = self.state.sides[side].total_fainted.min(5) as usize;
            bp_mod = chain_mod(bp_mod, OVERLORD_MODS[f]);
        }
        if atk_ab == "rivalry" && !atk_mon.gender.is_empty() && !def_mon.gender.is_empty() {
            if atk_mon.gender == def_mon.gender {
                bp_mod = chain_mod(bp_mod, 5120);
            } else {
                bp_mod = chain_mod(bp_mod, 3072);
            }
        }
        if mv.move_type == TypeId::Fairy && (atk_ab == "fairyaura" || def_ab == "fairyaura") {
            bp_mod = chain_mod(bp_mod, 5448);
        }
        if atk_mon.charged && mv.move_type == TypeId::Electric {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        // Terrain power boost (1.3x = 5325/4096 in Gen 8+/Champions)
        if self.is_grounded(&atk_mon) {
            match (self.state.field.terrain, mv.move_type) {
                (Terrain::Electric, TypeId::Electric)
                | (Terrain::Grassy, TypeId::Grass)
                | (Terrain::Psychic, TypeId::Psychic) => {
                    bp_mod = chain_mod(bp_mod, 5325);
                }
                _ => {}
            }
        }
        if self.state.field.terrain == Terrain::Grassy
            && matches!(mv.id.as_str(), "earthquake" | "bulldoze" | "magnitude")
            && self.is_grounded(&def_mon)
        {
            bp_mod = chain_mod(bp_mod, 2048);
        }
        if self.state.field.terrain == Terrain::Misty
            && mv.move_type == TypeId::Dragon
            && self.is_grounded(&def_mon)
        {
            bp_mod = chain_mod(bp_mod, 2048);
        }
        // Type-boosting items (1.2x = 4915/4096) & Muscle Band / Wise Glasses (1.1x = 4505/4096) & Normal Gem (1.3x = 5325/4096)
        if Self::item_boosts_type(atk_mon.item_id(&self.dex), mv.move_type) {
            bp_mod = chain_mod(bp_mod, 4915);
        }
        let atk_item = atk_mon.item_id(&self.dex);
        if (mv.category == MoveCategory::Physical && atk_item == "muscleband")
            || (mv.category == MoveCategory::Special && atk_item == "wiseglasses")
        {
            bp_mod = chain_mod(bp_mod, 4505);
        }
        if gem_active {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        bp = poke_round_4096(bp, bp_mod).max(1);

        // Offensive & defensive stats
        let atk_stat_idx = mv
            .override_offensive_stat
            .map(|x| x as usize)
            .unwrap_or(if is_phys { 1 } else { 3 });
        let def_stat_idx = mv
            .override_defensive_stat
            .map(|x| x as usize)
            .unwrap_or(if is_phys { 2 } else { 4 });

        let atk_source = if mv.id == "foulplay" {
            &def_mon
        } else {
            &atk_mon
        };
        let mut atk_stage = atk_source.boosts[atk_stat_idx - 1];
        let mut def_stage = def_mon.boosts[def_stat_idx - 1];
        if is_crit {
            if atk_stage < 0 {
                atk_stage = 0;
            }
            if def_stage > 0 {
                def_stage = 0;
            }
        }
        if mv.ignore_defensive || atk_ab == "unaware" {
            def_stage = 0;
        }
        if !mold_breaker && def_ab == "unaware" {
            atk_stage = 0;
        }

        let mut attack = apply_boost(atk_source.stats[atk_stat_idx] as u32, atk_stage);
        let mut defense = apply_boost(def_mon.stats[def_stat_idx] as u32, def_stage);

        // Hustle uses `this.modify` directly (un-chained), all other Atk/SpA/Def/SpD use `chainModify`!
        if is_phys && atk_ab == "hustle" {
            attack = modify_frac(attack, 3, 2);
        }
        let mut atk_mod: u32 = 4096;
        let mut def_mod: u32 = 4096;
        if is_phys && matches!(atk_ab, "hugepower" | "purepower") {
            atk_mod = chain_mod(atk_mod, 8192);
        }
        if is_phys && atk_ab == "guts" && atk_mon.status != Status::None {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if is_phys && atk_ab == "slowstart" && atk_mon.slow_start_turns > 0 {
            atk_mod = chain_mod(atk_mod, 2048);
        }
        if !is_phys && atk_ab == "solarpower" && eff_weather == Weather::Sun {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if atk_ab == "transistor" && mv.move_type == TypeId::Electric {
            atk_mod = chain_mod(atk_mod, 5325);
        }
        if atk_ab == "dragonsmaw" && mv.move_type == TypeId::Dragon {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if atk_ab == "firemane" && mv.move_type == TypeId::Fire {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if atk_ab == "waterbubble" && mv.move_type == TypeId::Water {
            atk_mod = chain_mod(atk_mod, 8192);
        }
        if atk_ab == "stakeout" && def_mon.active_turns == 0 {
            atk_mod = chain_mod(atk_mod, 8192);
        }
        if atk_mon.flash_fire_boost && mv.move_type == TypeId::Fire {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        // Pinch abilities: Overgrow / Blaze / Torrent / Swarm (1.5x Atk/SpA at <= 1/3 HP)
        if atk_mon.hp <= atk_mon.max_hp / 3 {
            let pinch = matches!(
                (atk_ab, mv.move_type),
                ("overgrow", TypeId::Grass)
                    | ("blaze", TypeId::Fire)
                    | ("torrent", TypeId::Water)
                    | ("swarm", TypeId::Bug)
            );
            if pinch {
                atk_mod = chain_mod(atk_mod, 6144);
            }
        }
        if is_phys && atk_mon.item_id(&self.dex) == "choiceband" {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if !is_phys && atk_mon.item_id(&self.dex) == "choicespecs" {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if atk_mon.item_id(&self.dex) == "lightball"
            && self.dex.species[atk_mon.base_species_idx].base_species == "pikachu"
        {
            atk_mod = chain_mod(atk_mod, 8192);
        }
        // Defensive stat modifiers (`onModifyDef` vs `onModifySpD` — respects Psyshock/Psystrike/Secret Sword!)
        let def_is_phys = def_stat_idx == 2;
        if !def_is_phys && def_mon.item_id(&self.dex) == "assaultvest" {
            def_mod = chain_mod(def_mod, 6144);
        }
        if !def_is_phys && eff_weather == Weather::Sand && def_mon.has_type(TypeId::Rock) {
            def_mod = chain_mod(def_mod, 6144);
        }
        if def_is_phys && eff_weather == Weather::Snow && def_mon.has_type(TypeId::Ice) {
            def_mod = chain_mod(def_mod, 6144);
        }
        if !mold_breaker {
            if def_is_phys && def_ab == "furcoat" {
                def_mod = chain_mod(def_mod, 8192);
            }
            if def_is_phys && def_ab == "marvelscale" && def_mon.status != Status::None {
                def_mod = chain_mod(def_mod, 6144);
            }
            if def_is_phys && def_ab == "grasspelt" && self.state.field.terrain == Terrain::Grassy {
                def_mod = chain_mod(def_mod, 6144);
            }
            if def_ab == "thickfat" && matches!(mv.move_type, TypeId::Fire | TypeId::Ice) {
                atk_mod = chain_mod(atk_mod, 2048);
            }
            if def_ab == "purifyingsalt" && mv.move_type == TypeId::Ghost {
                atk_mod = chain_mod(atk_mod, 2048);
            }
            if def_ab == "waterbubble" && mv.move_type == TypeId::Fire {
                atk_mod = chain_mod(atk_mod, 2048);
            }
            if def_ab == "heatproof" && mv.move_type == TypeId::Fire {
                atk_mod = chain_mod(atk_mod, 2048);
            }
        }

        attack = poke_round_4096(attack, atk_mod).max(1);
        defense = poke_round_4096(defense, def_mod).max(1);

        // Core base damage: int(int(int(2 * L / 5 + 2) * P * A / D) / 50) + 2
        let lv_term = (2 * atk_mon.level as u32) / 5 + 2;
        let mut dmg = ((lv_term * bp * attack) / defense) / 50 + 2;

        // Parental Bond second hit deals 0.25x (`modify(baseDamage, 0.25)`) BEFORE Weather/Crit/Randomizer!
        if hit_i == 1 && atk_ab == "parentalbond" && mv.multihit == MultiHit::Single {
            dmg = modify_frac(dmg, 1, 4);
        }

        // Weather damage modifier (+ Champions Mega Sol applies Sun modifier!)
        let dmg_weather = if atk_ab == "megasol" {
            Weather::Sun
        } else {
            eff_weather
        };
        match (dmg_weather, mv.move_type) {
            (Weather::Sun, TypeId::Fire) | (Weather::Rain, TypeId::Water) => {
                dmg = modify_frac(dmg, 3, 2);
            }
            (Weather::Sun, TypeId::Water) | (Weather::Rain, TypeId::Fire) => {
                dmg = modify_frac(dmg, 1, 2);
            }
            _ => {}
        }

        // Critical hit (1.5x plain truncation, matching sim/battle-actions.ts:1809)
        if is_crit {
            dmg = (dmg * 3) / 2;
        }

        // Randomizer: trunc(dmg * (100 - random(16)) / 100)
        let roll = 100 - self.rng.random(16);
        dmg = (dmg * roll) / 100;

        // STAB (pokeRound)
        if !is_struggle && mv.move_type != TypeId::Typeless && atk_mon.has_type(mv.move_type) {
            if atk_ab == "adaptability" {
                dmg = modify_frac(dmg, 2, 1);
            } else {
                dmg = modify_frac(dmg, 3, 2);
            }
        }

        // Type effectiveness (Disguise & Ice Face override effectiveness to 0 while intact!)
        let eff = if disguise_intact || ice_face_intact {
            0
        } else {
            self.move_effectiveness(mv, side, opp).unwrap_or(0)
        };
        if eff > 0 {
            for _ in 0..eff {
                dmg *= 2;
            }
        } else if eff < 0 {
            for _ in 0..(-eff) {
                dmg /= 2;
            }
        }

        // Burn modifier (pokeRound 0.5x)
        if atk_mon.status == Status::Brn && is_phys && atk_ab != "guts" && mv.id != "facade" {
            dmg = modify_frac(dmg, 1, 2);
        }

        // Exact Showdown `runEvent('ModifyDamage')`: Reflect / Light Screen / Aurora Veil on BOTH
        // sides register `onAnyModifyDamage` at `speed=0`, so ≥2 active screens trigger `speedSort`!
        let n_screens = usize::from(self.state.sides[0].reflect > 0)
            + usize::from(self.state.sides[0].light_screen > 0)
            + usize::from(self.state.sides[0].aurora_veil > 0)
            + usize::from(self.state.sides[1].reflect > 0)
            + usize::from(self.state.sides[1].light_screen > 0)
            + usize::from(self.state.sides[1].aurora_veil > 0);
        if n_screens >= 2 {
            let mut dummy = [0u8; 6];
            self.rng.shuffle(&mut dummy, 0, n_screens);
        }

        // Final modifiers (Showdown-exact chained `ModifyDamage` 4096-scale!)
        let mut final_mod: u32 = 4096;
        let infiltrator = atk_ab == "infiltrator";
        if !is_crit && !infiltrator {
            let screen_mod = self.config.screen_modifier_4096();
            let has_screen = if is_phys {
                self.state.sides[opp].reflect > 0 || self.state.sides[opp].aurora_veil > 0
            } else {
                self.state.sides[opp].light_screen > 0 || self.state.sides[opp].aurora_veil > 0
            };
            if has_screen {
                final_mod = chain_mod(final_mod, screen_mod);
            }
        }
        if is_crit && atk_ab == "sniper" {
            final_mod = chain_mod(final_mod, 6144);
        }
        if atk_mon.item_id(&self.dex) == "lifeorb" {
            final_mod = chain_mod(final_mod, 5324);
        }
        if atk_mon.item_id(&self.dex) == "expertbelt" && eff > 0 {
            final_mod = chain_mod(final_mod, 4915);
        }
        if atk_mon.item_id(&self.dex) == "metronome" && atk_mon.metronome_count > 0 {
            const METRONOME_MODS: [u32; 6] = [4096, 4915, 5734, 6553, 7372, 8192];
            let m = METRONOME_MODS[atk_mon.metronome_count.min(5) as usize];
            final_mod = chain_mod(final_mod, m);
        }
        if !mold_breaker {
            if matches!(def_ab, "multiscale" | "shadowshield") && def_mon.hp == def_mon.max_hp {
                final_mod = chain_mod(final_mod, 2048);
            }
            if matches!(def_ab, "filter" | "solidrock" | "prismarmor") && eff > 0 {
                final_mod = chain_mod(final_mod, 3072);
            }
            if def_ab == "icescales" && !is_phys {
                final_mod = chain_mod(final_mod, 2048);
            }
            if def_ab == "punkrock" && mv.sound {
                final_mod = chain_mod(final_mod, 2048);
            }
            if def_ab == "auraguard" && mv.contact {
                final_mod = chain_mod(final_mod, 2048);
            }
            if def_ab == "fluffy" {
                if mv.move_type == TypeId::Fire && !mv.contact {
                    final_mod = chain_mod(final_mod, 8192);
                } else if mv.contact && mv.move_type != TypeId::Fire {
                    final_mod = chain_mod(final_mod, 2048);
                }
            }
        }
        if atk_ab == "tintedlens" && eff < 0 {
            final_mod = chain_mod(final_mod, 8192);
        }
        if def_mon.glaive_rush {
            final_mod = chain_mod(final_mod, 8192);
        }
        // 18 Type-Resist Berries (Chilan Berry on any Normal hit; 17 SE berries on eff > 0; skipped on Sub/Unnerve)
        if !hits_sub && !self.foe_has_unnerve(opp) {
            let def_item = def_mon.item_id(&self.dex).to_string();
            if Self::resist_berry_matches(&def_item, mv.move_type, eff) {
                if let Some(def_id) = self.state.sides[opp].active[0] {
                    self.state.sides[opp].pokemon[def_id as usize].item_consumed = true;
                    self.mark_unburden_if_needed(opp, def_id);
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        item: def_item,
                        state: ItemState::Consumed,
                    });
                    self.on_berry_eaten(opp);
                }
                final_mod = chain_mod(final_mod, 2048);
            }
        }
        dmg = poke_round_4096(dmg, final_mod.clamp(1, 131_072));

        let final_dmg = if dmg == 0 { 1 } else { (dmg & 0xFFFF) as u16 };
        (final_dmg, is_crit, eff)
    }

    fn resist_berry_matches(item: &str, move_type: TypeId, eff: i8) -> bool {
        if item == "chilanberry" {
            return move_type == TypeId::Normal;
        }
        if eff <= 0 {
            return false;
        }
        matches!(
            (item, move_type),
            ("occaberry", TypeId::Fire)
                | ("passhoberry", TypeId::Water)
                | ("wacanberry", TypeId::Electric)
                | ("rindoberry", TypeId::Grass)
                | ("yacheberry", TypeId::Ice)
                | ("chopleberry", TypeId::Fighting)
                | ("kebiaberry", TypeId::Poison)
                | ("shucaberry", TypeId::Ground)
                | ("cobaberry", TypeId::Flying)
                | ("payapaberry", TypeId::Psychic)
                | ("tangaberry", TypeId::Bug)
                | ("chartiberry", TypeId::Rock)
                | ("kasibberry", TypeId::Ghost)
                | ("habanberry", TypeId::Dragon)
                | ("colburberry", TypeId::Dark)
                | ("babiriberry", TypeId::Steel)
                | ("roseliberry", TypeId::Fairy)
        )
    }

    fn item_boosts_type(item: &str, t: TypeId) -> bool {
        matches!(
            (item, t),
            ("charcoal", TypeId::Fire)
                | ("mysticwater", TypeId::Water)
                | ("miracleseed", TypeId::Grass)
                | ("magnet", TypeId::Electric)
                | ("nevermeltice", TypeId::Ice)
                | ("blackbelt", TypeId::Fighting)
                | ("poisonbarb", TypeId::Poison)
                | ("softsand", TypeId::Ground)
                | ("sharpbeak", TypeId::Flying)
                | ("twistedspoon", TypeId::Psychic)
                | ("silverpowder", TypeId::Bug)
                | ("hardstone", TypeId::Rock)
                | ("spelltag", TypeId::Ghost)
                | ("dragonfang", TypeId::Dragon)
                | ("blackglasses", TypeId::Dark)
                | ("metalcoat", TypeId::Steel)
                | ("silkscarf", TypeId::Normal)
                | ("fairyfeather", TypeId::Fairy)
        )
    }

    fn compute_confusion_damage(&mut self, side: usize) -> u16 {
        let mon = self.state.sides[side].active_mon(0).unwrap();
        let atk = apply_boost(mon.stats[1] as u32, mon.boosts[0]).max(1);
        let def = apply_boost(mon.stats[2] as u32, mon.boosts[1]).max(1);
        let lv_term = (2 * mon.level as u32) / 5 + 2;
        let base = ((lv_term * 40 * atk) / def) / 50 + 2;
        let roll = 100 - self.rng.random(16);
        ((base * roll) / 100).max(1) as u16
    }

    fn apply_hit_damage(
        &mut self,
        atk_side: usize,
        def_side: usize,
        mut dmg: u16,
        mv: &MoveData,
        is_crit: bool,
        eff: i8,
    ) -> (u16, bool) {
        let Some(def_id) = self.state.sides[def_side].active[0] else {
            return (0, false);
        };
        let Some(atk_id) = self.state.sides[atk_side].active[0] else {
            return (0, false);
        };

        // Substitute absorption (bypassed by sound moves, Infiltrator, and Champions Stalwart!)
        let bypass_sub = mv.sound
            || matches!(
                self.state.sides[atk_side].pokemon[atk_id as usize].ability_id(&self.dex),
                "infiltrator" | "stalwart"
            );
        if !bypass_sub && self.state.sides[def_side].pokemon[def_id as usize].substitute_hp > 0 {
            let sub = &mut self.state.sides[def_side].pokemon[def_id as usize].substitute_hp;
            let absorbed = dmg.min(*sub);
            *sub -= absorbed;
            if *sub == 0 {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    volatile: "substitute".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            // Air Balloon pops even when Substitute absorbs a Move hit (`onAfterSubDamage`)!
            if absorbed > 0
                && self.state.sides[def_side].pokemon[def_id as usize].item_id(&self.dex)
                    == "airballoon"
            {
                self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    item: "airballoon".to_string(),
                    state: ItemState::Removed,
                });
            }
            return (absorbed, true);
        }

        // Disguise & Ice Face block the hit (0 move damage, bust form, Disguise takes 1/8 max HP)
        let mold_breaker = matches!(
            self.state.sides[atk_side].pokemon[atk_id as usize].ability_id(&self.dex),
            "moldbreaker" | "teravolt" | "turboblaze"
        );
        if !mold_breaker {
            let def_ab_now = self.state.sides[def_side].pokemon[def_id as usize]
                .ability_id(&self.dex)
                .to_string();
            let def_sp_id = self.dex.species
                [self.state.sides[def_side].pokemon[def_id as usize].species_idx]
                .id
                .clone();
            if def_ab_now == "disguise" && matches!(def_sp_id.as_str(), "mimikyu" | "mimikyutotem")
            {
                let busted_id = if def_sp_id == "mimikyutotem" {
                    "mimikyubustedtotem"
                } else {
                    "mimikyubusted"
                };
                if let Some(b_idx) = self.dex.species_idx(busted_id) {
                    let m = &mut self.state.sides[def_side].pokemon[def_id as usize];
                    m.species_idx = b_idx;
                    m.base_species_idx = b_idx;
                    m.disguise_busted = true;
                }
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: "disguise".to_string(),
                });
                self.emit_public(PkAIEvent::FormeChange {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    new_species: busted_id.to_string(),
                    permanent: true,
                });
                let chip = (self.state.sides[def_side].pokemon[def_id as usize].max_hp / 8).max(1);
                self.apply_direct_damage(def_side, chip, "disguise", false, 0);
                return (0, false);
            }
            if def_ab_now == "iceface"
                && mv.category == MoveCategory::Physical
                && def_sp_id == "eiscue"
            {
                if let Some(noice_idx) = self.dex.species_idx("eiscuenoice") {
                    let sp = &self.dex.species[noice_idx];
                    let mon_clone = self.state.sides[def_side].pokemon[def_id as usize].clone();
                    let new_stats = compute_stats(
                        sp.base_stats,
                        mon_clone.sp,
                        mon_clone.ivs,
                        mon_clone.nature,
                        mon_clone.level,
                        self.config.stat_system,
                    );
                    let m = &mut self.state.sides[def_side].pokemon[def_id as usize];
                    m.species_idx = noice_idx;
                    m.base_species_idx = noice_idx;
                    m.ice_face_busted = true;
                    m.stats[1..6].copy_from_slice(&new_stats[1..6]);
                }
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: "iceface".to_string(),
                });
                self.emit_public(PkAIEvent::FormeChange {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    new_species: "eiscuenoice".to_string(),
                    permanent: true,
                });
                return (0, false);
            }
        }

        // Focus Sash, Sturdy, and Endure
        {
            let hp_now = self.state.sides[def_side].pokemon[def_id as usize].hp;
            let max_hp_now = self.state.sides[def_side].pokemon[def_id as usize].max_hp;
            let def_ab_now = self.state.sides[def_side].pokemon[def_id as usize]
                .ability_id(&self.dex)
                .to_string();
            let def_item_now = self.state.sides[def_side].pokemon[def_id as usize]
                .item_id(&self.dex)
                .to_string();
            let def_enduring = self.state.sides[def_side].pokemon[def_id as usize].enduring;
            if dmg >= hp_now {
                if def_enduring {
                    dmg = hp_now - 1;
                } else if !mold_breaker && hp_now == max_hp_now && def_ab_now == "sturdy" {
                    dmg = hp_now - 1;
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: "sturdy".to_string(),
                    });
                } else if hp_now == max_hp_now && def_item_now == "focussash" {
                    dmg = hp_now - 1;
                    self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                    self.mark_unburden_if_needed(def_side, def_id);
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        item: "focussash".to_string(),
                        state: ItemState::Consumed,
                    });
                }
            }
        }

        let def_dbond = self.state.sides[def_side].pokemon[def_id as usize].destiny_bond;
        let actual = self.apply_direct_damage(def_side, dmg, "move", is_crit, eff);
        if actual > 0 {
            let dm = &mut self.state.sides[def_side].pokemon[def_id as usize];
            dm.times_attacked = dm.times_attacked.saturating_add(1);
            dm.damaged_by_foe_this_turn = true;
            // Destiny Bond triggers when defender faints from opponent's direct move!
            if dm.fainted
                && def_dbond
                && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
            {
                let a_hp = self.state.sides[atk_side].pokemon[atk_id as usize].hp;
                self.apply_direct_damage(atk_side, a_hp, "destinybond", false, 0);
            }
        }

        // Fire-type damaging moves and defrost moves thaw a frozen target on hit
        if actual > 0
            && !self.state.sides[def_side].pokemon[def_id as usize].fainted
            && self.state.sides[def_side].pokemon[def_id as usize].status == Status::Frz
            && (mv.move_type == TypeId::Fire || mv.defrost)
        {
            self.state.sides[def_side].pokemon[def_id as usize].status = Status::None;
            self.state.sides[def_side].pokemon[def_id as usize].status_turns = 0;
            self.emit_public(PkAIEvent::CureStatus {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                status: pk_status("frz"),
                source: mv.id.clone(),
            });
        }

        (actual, false)
    }

    /// Exact Showdown `DamagingHit` triggers (runs AFTER `selfDrops` and `secondaries`,
    /// matching `sim/battle-actions.ts:1182`!).
    fn apply_damaging_hit_triggers(
        &mut self,
        atk_side: usize,
        def_side: usize,
        mv: &MoveData,
        eff: i8,
        actual_damage: u16,
        is_crit: bool,
    ) {
        let Some(def_id) = self.state.sides[def_side].active[0] else {
            return;
        };
        let Some(atk_id) = self.state.sides[atk_side].active[0] else {
            return;
        };

        let def_fainted = self.state.sides[def_side].pokemon[def_id as usize].fainted;
        let def_ab = self.state.sides[def_side].pokemon[def_id as usize]
            .ability_id(&self.dex)
            .to_string();
        let def_item = self.state.sides[def_side].pokemon[def_id as usize]
            .item_id(&self.dex)
            .to_string();

        // Post-hit triggers on surviving defender
        if !def_fainted {
            // Air Balloon pops on any damaging hit (`onDamagingHit`)
            if def_item == "airballoon" {
                self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                self.mark_unburden_if_needed(def_side, def_id);
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    item: "airballoon".to_string(),
                    state: ItemState::Removed,
                });
            }
            // Anger Point on crit
            if is_crit && def_ab == "angerpoint" {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: def_ab.clone(),
                });
                self.apply_stat_boost(def_side, 0, 12, false);
            }
            // Reactive defender stat/field abilities on damaging hit
            match def_ab.as_str() {
                "watercompaction" if mv.move_type == TypeId::Water => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(def_side, 1, 2, false);
                }
                "justified" if mv.move_type == TypeId::Dark => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(def_side, 0, 1, false);
                }
                "rattled" if matches!(mv.move_type, TypeId::Dark | TypeId::Bug | TypeId::Ghost) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(def_side, 4, 1, false);
                }
                "stamina" => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(def_side, 1, 1, false);
                }
                "weakarmor" if mv.category == MoveCategory::Physical => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(def_side, 1, -1, false);
                    self.apply_stat_boost(def_side, 4, 2, false);
                }
                "thermalexchange" if mv.move_type == TypeId::Fire => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(def_side, 0, 1, false);
                }
                "electromorphosis" => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.clone(),
                    });
                    self.state.sides[def_side].pokemon[def_id as usize].charged = true;
                }
                _ => {}
            }
            // Weakness Policy
            if def_item == "weaknesspolicy" && eff > 0 {
                self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                self.mark_unburden_if_needed(def_side, def_id);
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    item: "weaknesspolicy".to_string(),
                    state: ItemState::Consumed,
                });
                self.apply_stat_boost(def_side, 0, 2, false);
                self.apply_stat_boost(def_side, 2, 2, false);
            }
        }

        // Triggers that fire even if defender fainted (Seed Sower, Sand Spit, Toxic Debris, Spicy Spray, Innards Out, Aftermath)
        if def_ab == "seedsower" {
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                ability: def_ab.clone(),
            });
            let dur = if def_item == "terrainextender" { 8 } else { 5 };
            self.set_terrain(Terrain::Grassy, dur, "seedsower");
        }
        if def_ab == "sandspit" {
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                ability: def_ab.clone(),
            });
            let dur = if def_item == "smoothrock" { 8 } else { 5 };
            self.set_weather(Weather::Sand, dur, "sandspit");
        }
        if def_ab == "toxicdebris"
            && mv.category == MoveCategory::Physical
            && self.state.sides[atk_side].toxic_spikes < 2
        {
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                ability: def_ab.clone(),
            });
            self.state.sides[atk_side].toxic_spikes += 1;
            let l = self.state.sides[atk_side].toxic_spikes;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(atk_side),
                condition: "toxicspikes".to_string(),
                layers: l,
                duration: None,
            });
        }
        if def_ab == "spicyspray"
            && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
            && self.try_inflict_status(atk_side, Status::Brn, "spicyspray")
        {
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                ability: def_ab.clone(),
            });
        }
        if def_fainted && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
            let atk_mg = self.state.sides[atk_side].pokemon[atk_id as usize].ability_id(&self.dex)
                == "magicguard";
            if def_ab == "innardsout" && !atk_mg && actual_damage > 0 {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: def_ab.clone(),
                });
                self.apply_direct_damage(atk_side, actual_damage, "innardsout", false, 0);
            }
        }

        // Contact triggers (Rocky Helmet, Rough Skin / Iron Barbs, Aftermath, Flame Body, Static, Poison Point, Gooey, Poison Touch)
        if mv.contact && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
            let atk_max = self.state.sides[atk_side].pokemon[atk_id as usize].max_hp;
            let atk_ab = self.state.sides[atk_side].pokemon[atk_id as usize]
                .ability_id(&self.dex)
                .to_string();
            let atk_mg = atk_ab == "magicguard";
            if !atk_mg && matches!(def_ab.as_str(), "roughskin" | "ironbarbs") {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: def_ab.clone(),
                });
                self.apply_direct_damage(atk_side, (atk_max / 8).max(1), &def_ab, false, 0);
            }
            if def_fainted && def_ab == "aftermath" && !atk_mg && atk_ab != "damp" {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: def_ab.clone(),
                });
                self.apply_direct_damage(atk_side, (atk_max / 4).max(1), "aftermath", false, 0);
            }
            if !atk_mg
                && def_item == "rockyhelmet"
                && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
            {
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    item: "rockyhelmet".to_string(),
                    state: ItemState::Held,
                });
                self.apply_direct_damage(atk_side, (atk_max / 6).max(1), "rockyhelmet", false, 0);
            }
            if !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
                match def_ab.as_str() {
                    "flamebody" if self.rng.chance(3, 10) => {
                        if self.try_inflict_status(atk_side, Status::Brn, "flamebody") {
                            self.emit_public(PkAIEvent::RevealAbility {
                                side: pk_side(def_side),
                                slot: Slot::A,
                                mon_id: pk_mon(def_id),
                                ability: def_ab.clone(),
                            });
                        }
                    }
                    "static" if self.rng.chance(3, 10) => {
                        if self.try_inflict_status(atk_side, Status::Par, "static") {
                            self.emit_public(PkAIEvent::RevealAbility {
                                side: pk_side(def_side),
                                slot: Slot::A,
                                mon_id: pk_mon(def_id),
                                ability: def_ab.clone(),
                            });
                        }
                    }
                    "poisonpoint" if self.rng.chance(3, 10) => {
                        if self.try_inflict_status(atk_side, Status::Psn, "poisonpoint") {
                            self.emit_public(PkAIEvent::RevealAbility {
                                side: pk_side(def_side),
                                slot: Slot::A,
                                mon_id: pk_mon(def_id),
                                ability: def_ab.clone(),
                            });
                        }
                    }
                    "gooey" => {
                        self.emit_public(PkAIEvent::RevealAbility {
                            side: pk_side(def_side),
                            slot: Slot::A,
                            mon_id: pk_mon(def_id),
                            ability: def_ab.clone(),
                        });
                        self.apply_stat_boost(atk_side, 4, -1, true);
                    }
                    _ => {}
                }
            }
            // Attacker Poison Touch (`onSourceDamagingHit`, blocked by Shield Dust / Covert Cloak;
            // rolls 30% BEFORE `resolveFaints` marks 0-HP targets fainted!)
            if atk_ab == "poisontouch"
                && def_ab != "shielddust"
                && def_item != "covertcloak"
                && self.rng.chance(3, 10)
                && self.try_inflict_status(def_side, Status::Psn, "poisontouch")
            {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(atk_side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    ability: atk_ab,
                });
            }
        }
    }

    fn apply_secondary(&mut self, atk_side: usize, def_side: usize, mv: &MoveData, hit_sub: bool) {
        let Some(atk_id) = self.state.sides[atk_side].active[0] else {
            return;
        };
        let Some(def_id) = self.state.sides[def_side].active[0] else {
            return;
        };
        let atk_ab = self.state.sides[atk_side].pokemon[atk_id as usize].ability_id(&self.dex);
        let atk_item = self.state.sides[atk_side].pokemon[atk_id as usize].item_id(&self.dex);
        let def_ab = self.state.sides[def_side].pokemon[def_id as usize].ability_id(&self.dex);
        let def_item = self.state.sides[def_side].pokemon[def_id as usize].item_id(&self.dex);
        let mold_breaker = matches!(atk_ab, "moldbreaker" | "teravolt" | "turboblaze");
        let shield_dust = !mold_breaker && def_ab == "shielddust";
        let covert_cloak = def_item == "covertcloak";
        let serene_grace = atk_ab == "serenegrace";
        let sheer_force = atk_ab == "sheerforce";
        let atk_infiltrator = atk_ab == "infiltrator";
        let has_native_flinch = mv
            .secondaries
            .iter()
            .any(|s| s.volatile_status.as_deref() == Some("flinch"));
        let flinch_item_or_ab =
            (atk_item == "kingsrock" || atk_ab == "stench") && mv.category != MoveCategory::Status;

        // Native move secondaries (suppressed by Sheer Force; Shield Dust & Covert Cloak block foe effects;
        // hitting a Substitute STILL rolls `random(100)` per Showdown `champions/scripts.js:454`, blocking foe effects only!)
        if !sheer_force {
            for sec in &mv.secondaries {
                let is_self_only = sec.status.is_none()
                    && sec.volatile_status.is_none()
                    && sec.boosts.is_empty()
                    && !sec.self_boosts.is_empty();
                if !hit_sub && (shield_dust || covert_cloak) && !is_self_only {
                    continue;
                }
                let mut chance = sec.chance as u32;
                if serene_grace {
                    chance = (chance * 2).min(100);
                }
                // Matches Showdown battle-actions.ts:1403: ALWAYS draws random(100) for each secondary!
                let roll = self.rng.random(100);
                if roll >= chance {
                    continue;
                }
                let def_fainted = self.state.sides[def_side].pokemon[def_id as usize].fainted;
                if !hit_sub && !def_fainted && !shield_dust && !covert_cloak {
                    // Custom secondary `onHit` moves (`triattack`, `direclaw`, `alluringvoice`,
                    // `burningjealousy`, `eeriespell`, `spiritshackle`, `throatchop`)
                    match mv.id.as_str() {
                        "triattack" => {
                            let st = self.rng.sample(&[Status::Brn, Status::Par, Status::Frz]);
                            self.try_inflict_status(def_side, st, "triattack");
                        }
                        "direclaw" => {
                            let st = self.rng.sample(&[Status::Psn, Status::Par, Status::Slp]);
                            self.try_inflict_status(def_side, st, "direclaw");
                        }
                        "alluringvoice" => {
                            let raised = self.state.sides[def_side].pokemon[def_id as usize]
                                .stats_raised_this_turn;
                            let safe = self.state.sides[def_side].safeguard > 0 && !atk_infiltrator;
                            let cur_def_ab = self.state.sides[def_side].pokemon[def_id as usize]
                                .ability_id(&self.dex);
                            if raised
                                && !safe
                                && cur_def_ab != "owntempo"
                                && self.state.sides[def_side].pokemon[def_id as usize]
                                    .confusion_turns
                                    == 0
                            {
                                self.state.sides[def_side].pokemon[def_id as usize]
                                    .confusion_turns = self.rng.random_range(2, 6) as u8;
                                self.emit_public(PkAIEvent::Volatile {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    volatile: "confusion".to_string(),
                                    active: true,
                                    detail: None,
                                    duration: None,
                                    sub_hp: None,
                                });
                                self.check_confusion_berries(def_side);
                            }
                        }
                        "burningjealousy" => {
                            if self.state.sides[def_side].pokemon[def_id as usize]
                                .stats_raised_this_turn
                            {
                                self.try_inflict_status(def_side, Status::Brn, "burningjealousy");
                            }
                        }
                        "eeriespell" => {
                            let pp_ev = {
                                let dm = &mut self.state.sides[def_side].pokemon[def_id as usize];
                                if let Some(lm) = dm.last_move_idx {
                                    if let Some(ms) =
                                        dm.moves.iter_mut().find(|ms| ms.move_idx == lm)
                                    {
                                        let old = ms.pp;
                                        ms.pp = ms.pp.saturating_sub(3);
                                        let ded = old - ms.pp;
                                        if ded > 0 {
                                            Some((self.dex.moves[lm].id.clone(), -(ded as i8)))
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            };
                            if let Some((mid_str, delta)) = pp_ev {
                                self.emit_public(PkAIEvent::PpChange {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    move_id: mid_str,
                                    delta,
                                });
                            }
                        }
                        "spiritshackle" => {
                            if !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
                                && !self.state.sides[def_side].pokemon[def_id as usize]
                                    .has_type(TypeId::Ghost)
                            {
                                self.state.sides[def_side].pokemon[def_id as usize]
                                    .trapped_by_move = true;
                            }
                        }
                        "throatchop" => {
                            // Exact Showdown `throatchop.condition`: does NOT refresh if already active!
                            let added = {
                                let dm = &mut self.state.sides[def_side].pokemon[def_id as usize];
                                if dm.throat_chop_turns == 0 {
                                    dm.throat_chop_turns = 2;
                                    true
                                } else {
                                    false
                                }
                            };
                            if added {
                                self.emit_public(PkAIEvent::Volatile {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    volatile: "throatchop".to_string(),
                                    active: true,
                                    detail: None,
                                    duration: None,
                                    sub_hp: None,
                                });
                            }
                        }
                        _ => {}
                    }
                    if let Some(st) = &sec.status {
                        self.try_inflict_status(def_side, Status::from_id(st), &mv.id);
                    }
                    if let Some(vs) = &sec.volatile_status {
                        let cur_def_ab = self.state.sides[def_side].pokemon[def_id as usize]
                            .ability_id(&self.dex);
                        let safe = self.state.sides[def_side].safeguard > 0 && !atk_infiltrator;
                        if vs == "flinch" && cur_def_ab != "innerfocus" {
                            self.state.sides[def_side].pokemon[def_id as usize].flinched = true;
                        } else if vs == "healblock" && cur_def_ab != "aromaveil" {
                            let added = {
                                let dm = &mut self.state.sides[def_side].pokemon[def_id as usize];
                                if dm.heal_block_turns == 0 {
                                    dm.heal_block_turns = 2;
                                    true
                                } else {
                                    false
                                }
                            };
                            if added {
                                self.emit_public(PkAIEvent::Volatile {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    volatile: "healblock".to_string(),
                                    active: true,
                                    detail: None,
                                    duration: None,
                                    sub_hp: None,
                                });
                            }
                        } else if vs == "confusion"
                            && !safe
                            && cur_def_ab != "owntempo"
                            && self.state.sides[def_side].pokemon[def_id as usize].confusion_turns
                                == 0
                        {
                            let min_c = if mv.id == "axekick" { 3 } else { 2 };
                            self.state.sides[def_side].pokemon[def_id as usize].confusion_turns =
                                self.rng.random_range(min_c, 6) as u8;
                            self.emit_public(PkAIEvent::Volatile {
                                side: pk_side(def_side),
                                slot: Slot::A,
                                mon_id: pk_mon(def_id),
                                volatile: "confusion".to_string(),
                                active: true,
                                detail: None,
                                duration: None,
                                sub_hp: None,
                            });
                            self.check_confusion_berries(def_side);
                        }
                    }
                    if !sec.boosts.is_empty() {
                        for (i, &d) in sec.boosts.values.iter().enumerate() {
                            if d != 0 {
                                self.apply_stat_boost(def_side, i, d, true);
                            }
                        }
                    }
                }
                if !sec.self_boosts.is_empty()
                    && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
                {
                    for (i, &d) in sec.self_boosts.values.iter().enumerate() {
                        if d != 0 {
                            self.apply_stat_boost(atk_side, i, d, false);
                        }
                    }
                }
            }
        }

        // King's Rock / Stench (`onModifyMovePriority: -1` — adds 10% flinch secondary unless move already has flinch)
        if flinch_item_or_ab && !shield_dust && !covert_cloak && (sheer_force || !has_native_flinch)
        {
            let mut chance = 10u32;
            if serene_grace {
                chance = 20;
            }
            let roll = self.rng.random(100);
            if !hit_sub
                && roll < chance
                && !self.state.sides[def_side].pokemon[def_id as usize].fainted
                && self.state.sides[def_side].pokemon[def_id as usize].ability_id(&self.dex)
                    != "innerfocus"
            {
                self.state.sides[def_side].pokemon[def_id as usize].flinched = true;
            }
        }
    }

    fn apply_direct_damage(
        &mut self,
        side: usize,
        mut dmg: u16,
        source: &str,
        crit: bool,
        effectiveness: i8,
    ) -> u16 {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return 0;
        };
        // Exact Showdown `focusband.onDamage`: evaluates `randomChance(1, 10)` FIRST (before
        // checking `damage >= target.hp && effect?.effectType === "Move"`) on every damage event!
        if dmg > 0 && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            let is_fband =
                self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "focusband";
            if is_fband {
                let proc_band = self.rng.chance(1, 10);
                let hp_now = self.state.sides[side].pokemon[mon_id as usize].hp;
                if proc_band && dmg >= hp_now && source == "move" {
                    dmg = hp_now.saturating_sub(1);
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: "focusband".to_string(),
                        state: ItemState::Held,
                    });
                }
            }
        }
        let (actual, hp, max_hp, died) = {
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            if mon.fainted {
                return 0;
            }
            let actual = dmg.min(mon.hp);
            mon.hp -= actual;
            if actual > 0 {
                mon.hurt_this_turn = true;
            }
            let died = mon.hp == 0;
            if died {
                mon.fainted = true;
                mon.is_active = false;
                // Keep boosts/status intact during `selfdestruct` so `compute_damage` reads pre-faint stats!
                if source != "selfdestruct" {
                    mon.boosts = [0; 7];
                    mon.status = Status::None;
                    mon.status_turns = 0;
                }
            }
            (actual, mon.hp, mon.max_hp, died)
        };
        self.emit_public(PkAIEvent::Damage {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            hp_num: hp,
            hp_den: max_hp,
            source: source.to_string(),
            source_ref: None,
            crit,
            effectiveness,
        });
        if died {
            self.state.sides[side].total_fainted =
                self.state.sides[side].total_fainted.saturating_add(1);
            // Trapper fainting releases trapped foe (Mean Look / Block / Spirit Shackle / Jaw Lock / partiallytrapped)
            if let Some(opp_mon) = self.state.sides[1 - side].active_mon_mut(0) {
                opp_mon.trapped_by_move = false;
                opp_mon.partially_trapped_turns = 0;
                opp_mon.partially_trapped_band = false;
            }
            self.emit_public(PkAIEvent::Faint {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
            });
        }
        actual
    }

    fn heal_mon(&mut self, side: usize, amt: u16, source: &str) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let (hp, max_hp, healed) = {
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            if mon.fainted || mon.hp >= mon.max_hp || mon.heal_block_turns > 0 {
                return;
            }
            let before = mon.hp;
            mon.hp = (mon.hp + amt).min(mon.max_hp);
            (mon.hp, mon.max_hp, mon.hp > before)
        };
        if healed {
            self.emit_public(PkAIEvent::Heal {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                hp_num: hp,
                hp_den: max_hp,
                source: source.to_string(),
            });
        }
    }

    fn try_inflict_status(&mut self, side: usize, st: Status, source: &str) -> bool {
        if st == Status::None {
            return false;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return false;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.status != Status::None {
            return false;
        }
        if self.state.field.terrain == Terrain::Misty && self.is_grounded(mon) {
            return false;
        }
        if st == Status::Slp
            && self.state.field.terrain == Terrain::Electric
            && self.is_grounded(mon)
        {
            return false;
        }
        // Safeguard blocks foe-inflicted statuses (not self orbs, not Yawn expiration, bypassed by Infiltrator)
        if self.state.sides[side].safeguard > 0
            && !matches!(
                source,
                "flameorb" | "toxicorb" | "rest" | "yawn" | "toxicspikes"
            )
        {
            let opp_infiltrator = self.state.sides[1 - side]
                .active_mon(0)
                .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "infiltrator");
            if !opp_infiltrator {
                return false;
            }
        }
        let ab = mon.ability_id(&self.dex).to_string();
        if ab == "purifyingsalt" {
            return false;
        }
        let eff_weather = self.effective_weather();
        if ab == "leafguard" && eff_weather == Weather::Sun {
            return false;
        }
        let opp_corrosion = self.state.sides[1 - side]
            .active_mon(0)
            .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "corrosion")
            && source != "toxicspikes"
            && source != "toxicorb";
        match st {
            Status::Brn
                if mon.has_type(TypeId::Fire)
                    || matches!(ab.as_str(), "waterveil" | "thermalexchange" | "waterbubble") =>
            {
                return false
            }
            Status::Par if mon.has_type(TypeId::Electric) || ab == "limber" => return false,
            Status::Psn | Status::Tox
                if ((!opp_corrosion
                    && (mon.has_type(TypeId::Poison) || mon.has_type(TypeId::Steel)))
                    || ab == "immunity") =>
            {
                return false
            }
            Status::Frz
                if mon.has_type(TypeId::Ice)
                    || ab == "magmaarmor"
                    || eff_weather == Weather::Sun =>
            {
                return false
            }
            Status::Slp if matches!(ab.as_str(), "insomnia" | "vitalspirit" | "sweetveil") => {
                return false
            }
            _ => {}
        }

        let turns = match st {
            Status::Slp => match self.config.status_ruleset {
                StatusRuleset::Champions => self.rng.sample(&[2u8, 3, 3]),
                StatusRuleset::Gen9Mainline
                | StatusRuleset::Gen7Mainline
                | StatusRuleset::Gen5Mainline => self.rng.random_range(2, 5) as u8,
            },
            Status::Frz => match self.config.status_ruleset {
                StatusRuleset::Champions => 3,
                StatusRuleset::Gen9Mainline
                | StatusRuleset::Gen7Mainline
                | StatusRuleset::Gen5Mainline => 0,
            },
            _ => 0,
        };

        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.status = st;
            m.status_turns = turns;
            m.toxic_counter = 0;
        }
        self.emit_public(PkAIEvent::Status {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            status: pk_status(st.as_str()),
            source: source.to_string(),
            duration: None,
        });
        // Synchronize reflects foe-inflicted Brn / Par / Psn / Tox back to foe!
        if ab == "synchronize"
            && matches!(st, Status::Brn | Status::Par | Status::Psn | Status::Tox)
            && !matches!(
                source,
                "toxicspikes" | "toxicorb" | "flameorb" | "synchronize"
            )
        {
            self.try_inflict_status(1 - side, st, "synchronize");
        }
        self.check_status_berries(side);
        true
    }

    fn item_is_removable(&self, mon: &PokemonState) -> bool {
        if mon.item_consumed {
            return false;
        }
        let Some(item_idx) = mon.item_idx else {
            return false;
        };
        let item = &self.dex.items[item_idx];
        if item.is_mega_stone {
            let base_sp = &self.dex.species[mon.base_species_idx].base_species;
            if self
                .dex
                .mega_table
                .contains_key(&(base_sp.clone(), item.id.clone()))
            {
                return false;
            }
        }
        true
    }

    fn apply_stat_boost(
        &mut self,
        side: usize,
        stat_idx: usize,
        mut delta: i8,
        from_foe: bool,
    ) -> bool {
        if delta == 0 || stat_idx >= 7 {
            return false;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return false;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return false;
        }
        let ab = mon.ability_id(&self.dex).to_string();
        if ab == "simple" {
            delta = delta.saturating_mul(2);
        }
        if ab == "contrary" {
            delta = -delta;
        }
        if from_foe && delta < 0 {
            if matches!(ab.as_str(), "clearbody" | "whitesmoke" | "fullmetalbody")
                || (ab == "hypercutter" && stat_idx == 0)
                || (ab == "bigpecks" && stat_idx == 1)
                || (matches!(ab.as_str(), "keeneye" | "illuminate") && stat_idx == 5)
                || mon.item_id(&self.dex) == "clearamulet"
            {
                return false;
            }
            if ab == "mirrorarmor" && mon.boosts[stat_idx] > -6 {
                // Reflect negative stat drop back to foe (cannot re-trigger Mirror Armor)
                let opp = 1 - side;
                if let Some(oid) = self.state.sides[opp].active[0] {
                    if !self.state.sides[opp].pokemon[oid as usize].fainted
                        && self.state.sides[opp].pokemon[oid as usize].ability_id(&self.dex)
                            != "mirrorarmor"
                    {
                        self.apply_stat_boost(opp, stat_idx, delta, true);
                    }
                }
                return false;
            }
        }
        let actual = {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            let old = m.boosts[stat_idx];
            let new_val = (old + delta).clamp(-6, 6);
            m.boosts[stat_idx] = new_val;
            let diff = new_val - old;
            if diff > 0 {
                m.stats_raised_this_turn = true;
            } else if diff < 0 {
                m.stats_lowered_this_turn = true;
            }
            diff
        };
        if actual != 0 {
            self.emit_public(PkAIEvent::Boost {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                stat: pk_stat(stat_idx),
                delta: BoostStage::clamped(actual),
                source: None,
            });
            if from_foe && actual < 0 {
                if ab == "defiant" {
                    self.apply_stat_boost(side, 0, 2, false);
                } else if ab == "competitive" {
                    self.apply_stat_boost(side, 2, 2, false);
                }
            }
            // Mirror Herb & Opportunist (`onFoeAfterBoost` — records foe's positive boosts)
            if actual > 0 {
                let opp = 1 - side;
                if let Some(oid) = self.state.sides[opp].active[0] {
                    let omon = &self.state.sides[opp].pokemon[oid as usize];
                    if !omon.fainted {
                        let has_mherb = omon.item_id(&self.dex) == "mirrorherb";
                        let has_opp = omon.ability_id(&self.dex) == "opportunist";
                        let om = &mut self.state.sides[opp].pokemon[oid as usize];
                        if has_mherb {
                            om.mirror_herb_boosts[stat_idx] =
                                om.mirror_herb_boosts[stat_idx].saturating_add(actual);
                            om.mirror_herb_ready = true;
                        }
                        if has_opp {
                            om.opportunist_boosts[stat_idx] =
                                om.opportunist_boosts[stat_idx].saturating_add(actual);
                            om.opportunist_ready = true;
                        }
                    }
                }
            }
            return true;
        }
        false
    }

    fn run_residual_phase(&mut self) {
        // Showdown `battle.js:2354`: `residual` refreshes cached speeds before `fieldEvent('Residual')`.
        self.update_cached_speeds();
        // Exact Showdown `battle.js:338`: `fieldEvent('Residual')` collects & `speedSort`s ALL
        // default-order (`order=undefined`) residual volatile handlers (`protect`/`endure`, `stall`,
        // `gem`, `flinch`, `chillyreception`) BEFORE any residual damage can faint a Pokémon!
        let mut res_volatiles: Vec<(i32, u8)> = Vec::new();
        for side in 0..2 {
            let spe = self.cached_speed[side];
            if let Some(mon) = self.state.sides[side].active_mon(0) {
                if !mon.fainted {
                    if mon.protected || mon.enduring {
                        res_volatiles.push((spe, 0)); // protect/endure duration=1
                    }
                    if mon.stall_turns > 0 {
                        res_volatiles.push((spe, 1)); // stall duration=2
                    }
                    if mon.gem_volatile {
                        res_volatiles.push((spe, 2)); // gem duration=1
                    }
                    if mon.flinched {
                        res_volatiles.push((spe, 3)); // flinch duration=1
                    }
                    if mon.chilly_reception_vol {
                        res_volatiles.push((spe, 4)); // chillyreception duration=1
                    }
                    if mon.locked_move_turns > 0 {
                        res_volatiles.push((spe, 5)); // lockedmove onResidual (order=undefined)
                    }
                    if mon.must_recharge {
                        res_volatiles.push((spe, 6)); // mustrecharge duration=2 (order=undefined)
                    }
                }
            }
        }
        if res_volatiles.len() > 1 {
            res_volatiles.sort_by_key(|b| std::cmp::Reverse(b.0));
            let mut i = 0;
            while i < res_volatiles.len() {
                let mut j = i + 1;
                while j < res_volatiles.len() && res_volatiles[j].0 == res_volatiles[i].0 {
                    j += 1;
                }
                if j - i > 1 {
                    self.rng.shuffle(&mut res_volatiles, i, j);
                }
                i = j;
            }
        }
        // 1. Weather countdown & weather residual effects (Sandstorm chip, Solar Power, Rain Dish, Dry Skin, Ice Body)
        if self.state.field.weather != Weather::None {
            if self.state.field.weather_turns > 0 {
                self.state.field.weather_turns -= 1;
            }
            if self.state.field.weather_turns == 0 {
                self.state.field.weather = Weather::None;
                self.emit_public(PkAIEvent::Weather {
                    weather: crate::pkai::Weather::None,
                    source: "expire".to_string(),
                    duration: None,
                });
                // Exact Showdown `Field.clearWeather`: calls `eachEvent('WeatherChange')`!
                self.each_event_update();
            } else {
                // Exact Showdown weather `onFieldResidual`: ALWAYS calls `this.eachEvent('Weather')`
                // (which speedSorts active Pokémon & calls `eachEvent('Update')`) even when no
                // Pokémon has a weather residual ability/damage!
                let both_alive = self.state.sides[0]
                    .active_mon(0)
                    .is_some_and(|p| !p.fainted)
                    && self.state.sides[1]
                        .active_mon(0)
                        .is_some_and(|p| !p.fainted);
                let ordered_w: Vec<usize> = if both_alive {
                    let s0 = self.cached_speed[0];
                    let s1 = self.cached_speed[1];
                    if s0 > s1 {
                        vec![0, 1]
                    } else if s1 > s0 {
                        vec![1, 0]
                    } else {
                        let mut arr = [0usize, 1];
                        self.rng.shuffle(&mut arr, 0, 2);
                        arr.to_vec()
                    }
                } else {
                    (0..2)
                        .filter(|&s| {
                            self.state.sides[s]
                                .active_mon(0)
                                .is_some_and(|p| !p.fainted)
                        })
                        .collect()
                };
                let eff_w = self.effective_weather();
                for side in ordered_w {
                    if let Some(mon) = self.state.sides[side].active_mon(0) {
                        if mon.fainted {
                            continue;
                        }
                        let ab = mon.ability_id(&self.dex).to_string();
                        let max_hp = mon.max_hp;
                        match eff_w {
                            Weather::Sand => {
                                let immune = mon.has_type(TypeId::Rock)
                                    || mon.has_type(TypeId::Ground)
                                    || mon.has_type(TypeId::Steel)
                                    || matches!(
                                        ab.as_str(),
                                        "magicguard"
                                            | "sandrush"
                                            | "sandforce"
                                            | "sandveil"
                                            | "overcoat"
                                    );
                                if !immune {
                                    self.apply_direct_damage(
                                        side,
                                        (max_hp / 16).max(1),
                                        "sandstorm",
                                        false,
                                        0,
                                    );
                                }
                            }
                            Weather::Sun => {
                                if matches!(ab.as_str(), "solarpower" | "dryskin") {
                                    self.apply_direct_damage(
                                        side,
                                        (max_hp / 8).max(1),
                                        &ab,
                                        false,
                                        0,
                                    );
                                }
                            }
                            Weather::Rain => {
                                if matches!(ab.as_str(), "raindish" | "dryskin") {
                                    let d = if ab == "dryskin" { 8 } else { 16 };
                                    self.heal_mon(side, (max_hp / d).max(1), &ab);
                                }
                            }
                            Weather::Snow => {
                                if ab == "icebody" {
                                    self.heal_mon(side, (max_hp / 16).max(1), "icebody");
                                }
                            }
                            Weather::None => {}
                        }
                    }
                }
                // `eachEvent('Weather')` ends with `eachEvent('Update')` (`battle.js:306`)
                self.each_event_update();
            }
        }

        // 2. Grassy Terrain heal & terrain expiry
        if self.state.field.terrain == Terrain::Grassy {
            let mut gt_sides = Vec::with_capacity(2);
            for side in 0..2 {
                if let Some(mon) = self.state.sides[side].active_mon(0) {
                    if !mon.fainted && self.is_grounded(mon) {
                        gt_sides.push(side);
                    }
                }
            }
            let ordered_gt = if gt_sides.len() == 2 {
                self.speed_ordered_sides().to_vec()
            } else {
                gt_sides
            };
            for side in ordered_gt {
                if let Some(mon) = self.state.sides[side].active_mon(0) {
                    if !mon.fainted && self.is_grounded(mon) {
                        let heal = (mon.max_hp / 16).max(1);
                        self.heal_mon(side, heal, "grassyterrain");
                    }
                }
            }
        }
        if self.state.field.terrain != Terrain::None {
            self.state.field.terrain_turns = self.state.field.terrain_turns.saturating_sub(1);
            if self.state.field.terrain_turns == 0 {
                self.state.field.terrain = Terrain::None;
                self.emit_public(PkAIEvent::Terrain {
                    terrain: crate::pkai::Terrain::None,
                    source: "expire".to_string(),
                    duration: None,
                });
                // Exact Showdown `Field.clearTerrain`: calls `eachEvent('TerrainChange')`!
                self.each_event_update();
            }
        }

        // 2.5 Wish slotCondition (onResidualOrder: 4 — resolves before Leftovers/Burn/Leech Seed)
        for side in 0..2 {
            if self.state.sides[side].wish_turns > 0 {
                self.state.sides[side].wish_turns -= 1;
                if self.state.sides[side].wish_turns == 0 {
                    let whp = self.state.sides[side].wish_hp;
                    self.state.sides[side].wish_hp = 0;
                    self.emit_public(PkAIEvent::SlotCondition {
                        side: pk_side(side),
                        slot: Slot::A,
                        condition: "wish".to_string(),
                        active: false,
                        source_mon: None,
                        duration: None,
                    });
                    self.heal_mon(side, whp, "wish");
                }
            }
        }

        // 3. Per-Pokemon residuals in speed order (only shuffle ties when BOTH sides have a residual handler!)
        let mut res_sides = Vec::with_capacity(2);
        for side in 0..2 {
            if let Some(mon) = self.state.sides[side].active_mon(0) {
                if mon.fainted {
                    continue;
                }
                let item = mon.item_id(&self.dex);
                let ab = mon.ability_id(&self.dex);
                let has_res = matches!(item, "leftovers" | "blacksludge" | "flameorb" | "toxicorb")
                    || mon.leech_seed
                    || mon.cursed
                    || mon.salt_cure
                    || mon.partially_trapped_turns > 0
                    || mon.taunt_turns > 0
                    || mon.encore_turns > 0
                    || mon.disable_turns > 0
                    || mon.throat_chop_turns > 0
                    || mon.heal_block_turns > 0
                    || mon.yawn_turns > 0
                    || mon.perish_turns > 0
                    || matches!(mon.status, Status::Brn | Status::Psn | Status::Tox)
                    || matches!(ab, "speedboost" | "shedskin" | "hydration" | "slowstart");
                if has_res {
                    res_sides.push(side);
                }
            }
        }
        let ordered_res = if res_sides.len() == 2 {
            self.speed_ordered_sides().to_vec()
        } else {
            res_sides
        };
        for side in ordered_res {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let item = self.state.sides[side].pokemon[mon_id as usize]
                .item_id(&self.dex)
                .to_string();
            let ab = self.state.sides[side].pokemon[mon_id as usize]
                .ability_id(&self.dex)
                .to_string();
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let mg = ab == "magicguard";

            // Shed Skin / Hydration (Showdown onResidualOrder: 5, subOrder: 1 — runs BEFORE Burn/Poison/Toxic!)
            if ab == "shedskin"
                && self.state.sides[side].pokemon[mon_id as usize].status != Status::None
                && self.rng.chance(33, 100)
            {
                let cured = self.state.sides[side].pokemon[mon_id as usize].status;
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.status = Status::None;
                m.status_turns = 0;
                m.toxic_counter = 0;
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: "shedskin".to_string(),
                });
                self.emit_public(PkAIEvent::CureStatus {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    status: pk_status(cured.as_str()),
                    source: "shedskin".to_string(),
                });
            } else if ab == "hydration"
                && self.state.sides[side].pokemon[mon_id as usize].status != Status::None
                && self.effective_weather() == Weather::Rain
            {
                let cured = self.state.sides[side].pokemon[mon_id as usize].status;
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.status = Status::None;
                m.status_turns = 0;
                m.toxic_counter = 0;
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: "hydration".to_string(),
                });
                self.emit_public(PkAIEvent::CureStatus {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    status: pk_status(cured.as_str()),
                    source: "hydration".to_string(),
                });
            }

            // Leftovers / Black Sludge
            if item == "leftovers" {
                let needs_heal = {
                    let m = &self.state.sides[side].pokemon[mon_id as usize];
                    !m.fainted && m.hp < m.max_hp && m.heal_block_turns == 0
                };
                if needs_heal {
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: "leftovers".to_string(),
                        state: ItemState::Held,
                    });
                    self.heal_mon(side, (max_hp / 16).max(1), "leftovers");
                }
            } else if item == "blacksludge" {
                if self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Poison) {
                    let needs_heal = {
                        let m = &self.state.sides[side].pokemon[mon_id as usize];
                        !m.fainted && m.hp < m.max_hp && m.heal_block_turns == 0
                    };
                    if needs_heal {
                        self.emit_public(PkAIEvent::RevealItem {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            item: "blacksludge".to_string(),
                            state: ItemState::Held,
                        });
                        self.heal_mon(side, (max_hp / 16).max(1), "blacksludge");
                    }
                } else if !mg {
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: "blacksludge".to_string(),
                        state: ItemState::Held,
                    });
                    self.apply_direct_damage(side, (max_hp / 8).max(1), "blacksludge", false, 0);
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Leech Seed (+ Big Root 5324/4096 + Liquid Ooze; only drains if opposing active Pokémon is alive)
            let opp_alive = self.state.sides[1 - side]
                .active_mon(0)
                .is_some_and(|p| !p.fainted);
            if self.state.sides[side].pokemon[mon_id as usize].leech_seed && opp_alive && !mg {
                let d = self.apply_direct_damage(side, (max_hp / 8).max(1), "leechseed", false, 0);
                if d > 0 {
                    let heal = if self.state.sides[1 - side]
                        .active_mon(0)
                        .is_some_and(|p| p.item_id(&self.dex) == "bigroot")
                    {
                        poke_round_4096(d as u32, 5324).max(1) as u16
                    } else {
                        d
                    };
                    if ab == "liquidooze" {
                        let opp_mg = self.state.sides[1 - side]
                            .active_mon(0)
                            .is_some_and(|p| p.ability_id(&self.dex) == "magicguard");
                        if !opp_mg {
                            self.apply_direct_damage(1 - side, heal, "liquidooze", false, 0);
                        }
                    } else {
                        self.heal_mon(1 - side, heal, "leechseed");
                    }
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Status damage (Burn 1/16, Poison 1/8, Toxic n/16)
            let st = self.state.sides[side].pokemon[mon_id as usize].status;
            if !mg {
                match st {
                    Status::Brn => {
                        let d = if ab == "heatproof" {
                            (max_hp / 32).max(1)
                        } else {
                            (max_hp / 16).max(1)
                        };
                        self.apply_direct_damage(side, d, "brn", false, 0);
                    }
                    Status::Psn => {
                        if ab == "poisonheal" {
                            self.heal_mon(side, (max_hp / 8).max(1), "poisonheal");
                        } else {
                            self.apply_direct_damage(side, (max_hp / 8).max(1), "psn", false, 0);
                        }
                    }
                    Status::Tox => {
                        let c = {
                            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                            m.toxic_counter = (m.toxic_counter + 1).min(15);
                            m.toxic_counter
                        };
                        if ab == "poisonheal" {
                            self.heal_mon(side, (max_hp / 8).max(1), "poisonheal");
                        } else {
                            // Exact Showdown `tox.onResidual`: `clampIntRange(baseMaxhp / 16, 1) * stage`
                            let d = (max_hp / 16).max(1).saturating_mul(c as u16);
                            self.apply_direct_damage(side, d, "tox", false, 0);
                        }
                    }
                    _ => {}
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Ghost Curse residual (1/4 max HP, ord=12, blocked by Magic Guard)
            if self.state.sides[side].pokemon[mon_id as usize].cursed && !mg {
                self.apply_direct_damage(side, (max_hp / 4).max(1), "curse", false, 0);
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Salt Cure (Champions halves damage: 1/8 for Water/Steel, 1/16 others)
            if self.state.sides[side].pokemon[mon_id as usize].salt_cure && !mg {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                let ws = m.has_type(TypeId::Water) || m.has_type(TypeId::Steel);
                let denom = match self.config.status_ruleset {
                    StatusRuleset::Champions => {
                        if ws {
                            8
                        } else {
                            16
                        }
                    }
                    StatusRuleset::Gen9Mainline
                    | StatusRuleset::Gen7Mainline
                    | StatusRuleset::Gen5Mainline => {
                        if ws {
                            4
                        } else {
                            8
                        }
                    }
                };
                self.apply_direct_damage(side, (max_hp / denom).max(1), "saltcure", false, 0);
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Partially trapped (`Wrap`, `Bind`, `Fire Spin`, `Whirlpool`, `Sand Tomb`, `Infestation`,
            // `Magma Storm`, `Snap Trap`, `Thunder Cage` — ord=13, duration decrements before damage!)
            if self.state.sides[side].pokemon[mon_id as usize].partially_trapped_turns > 0 {
                let (rem, band) = {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.partially_trapped_turns -= 1;
                    if m.partially_trapped_turns == 0 {
                        m.partially_trapped_band = false;
                    }
                    (m.partially_trapped_turns, m.partially_trapped_band)
                };
                if rem == 0 {
                    self.emit_public(PkAIEvent::Volatile {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        volatile: "partiallytrapped".to_string(),
                        active: false,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                } else if !mg {
                    let denom = if band { 6 } else { 8 };
                    self.apply_direct_damage(
                        side,
                        (max_hp / denom).max(1),
                        "partiallytrapped",
                        false,
                        0,
                    );
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Flame Orb / Toxic Orb activation (Reg M-D newly legal items)
            if item == "flameorb" {
                if self.try_inflict_status(side, Status::Brn, "flameorb") {
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: "flameorb".to_string(),
                        state: ItemState::Held,
                    });
                }
            } else if item == "toxicorb" && self.try_inflict_status(side, Status::Tox, "toxicorb") {
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: "toxicorb".to_string(),
                    state: ItemState::Held,
                });
            }

            // Speed Boost / Slow Start countdown (active_turns > 0 includes Turn 1 leads, excludes mid-turn switch-ins!)
            if ab == "speedboost"
                && self.state.sides[side].pokemon[mon_id as usize].active_turns > 0
            {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: "speedboost".to_string(),
                });
                self.apply_stat_boost(side, 4, 1, false);
            }
            if ab == "slowstart"
                && self.state.sides[side].pokemon[mon_id as usize].active_turns > 0
                && self.state.sides[side].pokemon[mon_id as usize].slow_start_turns > 0
            {
                self.state.sides[side].pokemon[mon_id as usize].slow_start_turns -= 1;
            }

            // Taunt (ord=15), Encore (ord=16), Disable (ord=17), Throat Chop (ord=22), Yawn (ord=23), Perish Song (ord=24)
            let (
                taunt_end,
                encore_end,
                disable_end,
                tc_end,
                hb_end,
                trigger_yawn,
                perish_tick,
                trigger_perish,
            ) = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                let mut t_end = false;
                if m.taunt_turns > 0 {
                    m.taunt_turns -= 1;
                    if m.taunt_turns == 0 {
                        t_end = true;
                    }
                }
                let mut e_end = false;
                if m.encore_turns > 0 {
                    m.encore_turns -= 1;
                    let zero_pp = m.encore_move_idx.is_some_and(|em| {
                        m.moves
                            .iter()
                            .find(|ms| ms.move_idx == em)
                            .is_none_or(|ms| ms.pp == 0)
                    });
                    if m.encore_turns == 0 || zero_pp {
                        m.encore_turns = 0;
                        m.encore_move_idx = None;
                        e_end = true;
                    }
                }
                let mut d_end = false;
                if m.disable_turns > 0 {
                    m.disable_turns -= 1;
                    if m.disable_turns == 0 {
                        m.disable_move_idx = None;
                        d_end = true;
                    }
                }
                let mut tc_e = false;
                if m.throat_chop_turns > 0 {
                    m.throat_chop_turns -= 1;
                    if m.throat_chop_turns == 0 {
                        tc_e = true;
                    }
                }
                let mut hb_e = false;
                if m.heal_block_turns > 0 {
                    m.heal_block_turns -= 1;
                    if m.heal_block_turns == 0 {
                        hb_e = true;
                    }
                }
                let mut yawn_now = false;
                if m.yawn_turns > 0 {
                    m.yawn_turns -= 1;
                    if m.yawn_turns == 0 {
                        yawn_now = true;
                    }
                }
                let mut p_tick = None;
                let mut perish_now = false;
                if m.perish_turns > 0 {
                    m.perish_turns -= 1;
                    p_tick = Some(m.perish_turns);
                    if m.perish_turns == 0 {
                        perish_now = true;
                    }
                }
                (
                    t_end, e_end, d_end, tc_e, hb_e, yawn_now, p_tick, perish_now,
                )
            };
            if taunt_end {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "taunt".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if encore_end {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "encore".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if disable_end {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "disable".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if tc_end {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "throatchop".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if hb_end {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "healblock".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if trigger_yawn {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "yawn".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
                self.try_inflict_status(side, Status::Slp, "yawn");
            }
            if let Some(pt) = perish_tick {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: format!("perish{pt}"),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if trigger_perish && !self.state.sides[side].pokemon[mon_id as usize].fainted {
                let cur_hp = self.state.sides[side].pokemon[mon_id as usize].hp;
                self.apply_direct_damage(side, cur_hp, "perishsong", false, 0);
            }
        }

        // 4. Side condition, Trick Room, and Gravity tick
        // Exact Showdown `fieldEvent('Residual')`: matching active side conditions across BOTH
        // sides share identical `onSideResidualOrder` and `speed=0`, so `speedSort` draws `random(2)`!
        if self.state.sides[0].reflect > 0 && self.state.sides[1].reflect > 0 {
            let _ = self.rng.random(2);
        }
        if self.state.sides[0].light_screen > 0 && self.state.sides[1].light_screen > 0 {
            let _ = self.rng.random(2);
        }
        if self.state.sides[0].aurora_veil > 0 && self.state.sides[1].aurora_veil > 0 {
            let _ = self.rng.random(2);
        }
        if self.state.sides[0].tailwind > 0 && self.state.sides[1].tailwind > 0 {
            let _ = self.rng.random(2);
        }
        if self.state.sides[0].safeguard > 0 && self.state.sides[1].safeguard > 0 {
            let _ = self.rng.random(2);
        }
        for side in 0..2 {
            let sd = &mut self.state.sides[side];
            if sd.reflect > 0 {
                sd.reflect -= 1;
                if sd.reflect == 0 {
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "reflect".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
            }
            if self.state.sides[side].light_screen > 0 {
                self.state.sides[side].light_screen -= 1;
                if self.state.sides[side].light_screen == 0 {
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "lightscreen".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
            }
            if self.state.sides[side].aurora_veil > 0 {
                self.state.sides[side].aurora_veil -= 1;
                if self.state.sides[side].aurora_veil == 0 {
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "auroraveil".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
            }
            if self.state.sides[side].tailwind > 0 {
                self.state.sides[side].tailwind -= 1;
                if self.state.sides[side].tailwind == 0 {
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "tailwind".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
            }
            if self.state.sides[side].safeguard > 0 {
                self.state.sides[side].safeguard -= 1;
                if self.state.sides[side].safeguard == 0 {
                    self.emit_public(PkAIEvent::SideCondition {
                        side: pk_side(side),
                        condition: "safeguard".to_string(),
                        layers: 0,
                        duration: None,
                    });
                }
            }
        }
        if self.state.field.trick_room > 0 {
            self.state.field.trick_room -= 1;
            if self.state.field.trick_room == 0 {
                self.emit_public(PkAIEvent::FieldEffect {
                    effect: "trickroom".to_string(),
                    active: false,
                    duration: None,
                });
            }
        }
        if self.state.field.gravity > 0 {
            self.state.field.gravity -= 1;
            if self.state.field.gravity == 0 {
                self.emit_public(PkAIEvent::FieldEffect {
                    effect: "gravity".to_string(),
                    active: false,
                    duration: None,
                });
            }
        }

        // 5. Decrement residual volatile durations (`gem`, `stall`, `chillyreception`)
        for side_state in &mut self.state.sides {
            if let Some(mon) = side_state.active_mon_mut(0) {
                mon.gem_volatile = false;
                mon.chilly_reception_vol = false;
                if mon.stall_turns > 0 {
                    mon.stall_turns -= 1;
                    if mon.stall_turns == 0 {
                        mon.protect_counter = 0;
                    }
                }
            }
        }
        // 6. Upkeep berry & herb triggers (Sitrus/Oran/Status/Leppa/Mental/White/Mirror Herb)
        for side in 0..2 {
            self.check_hp_berries(side);
            self.check_status_berries(side);
            self.check_confusion_berries(side);
            self.check_leppa_berry(side);
            self.check_mental_herb(side);
        }
        self.flush_reactive_herbs();
        self.each_event_update(); // end of `residual` action (`runAction:2399`)
    }

    /// Mirror Showdown's `battle.updateSpeed()` (updates cached speed of all non-fainted active mons).
    fn update_cached_speeds(&mut self) {
        for s in 0..2 {
            if self.state.sides[s]
                .active_mon(0)
                .is_some_and(|p| !p.fainted)
            {
                self.cached_speed[s] = self.effective_action_speed(s);
            }
        }
    }

    /// Exact Showdown `Battle.eachEvent('Update')`: whenever both active Pokémon are alive
    /// and tied in cached `pokemon.speed`, `speedSort(getAllActive())` draws 1 `rng.random(2)`.
    fn each_event_update(&mut self) {
        let alive0 = self.state.sides[0]
            .active_mon(0)
            .is_some_and(|p| !p.fainted);
        let alive1 = self.state.sides[1]
            .active_mon(0)
            .is_some_and(|p| !p.fainted);
        if alive0 && alive1 && self.cached_speed[0] == self.cached_speed[1] {
            let _ = self.rng.random(2);
        }
    }

    /// Pre-`resolveFaints` `eachEvent('Update')` (Showdown `hitStepMoveHitLoop:581`): a Pokémon
    /// that dropped to 0 HP during this hit is not yet marked `fainted`, so it remains in `getAllActive()`
    /// with its pre-faint cached `pokemon.speed`.
    fn each_event_update_pre_faint(&mut self) {
        if self.state.sides[0].active[0].is_some()
            && self.state.sides[1].active[0].is_some()
            && self.cached_speed[0] == self.cached_speed[1]
        {
            let _ = self.rng.random(2);
        }
    }

    fn foe_has_unnerve(&self, side: usize) -> bool {
        self.state.sides[1 - side]
            .active_mon(0)
            .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "unnerve")
    }

    fn mark_unburden_if_needed(&mut self, side: usize, mon_id: u8) {
        if self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "unburden" {
            self.state.sides[side].pokemon[mon_id as usize].unburden = true;
        }
    }

    fn on_berry_eaten(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if !mon.fainted && mon.ability_id(&self.dex) == "cheekpouch" {
            let heal = (mon.max_hp / 3).max(1);
            self.heal_mon(side, heal, "cheekpouch");
        }
    }

    fn check_switch_in_items(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return;
        }
        if mon.item_id(&self.dex) == "airballoon" && self.state.field.gravity == 0 {
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "airballoon".to_string(),
                state: ItemState::Held,
            });
        }
        self.check_terrain_seed(side);
        self.check_status_berries(side);
        self.check_hp_berries(side);
        self.check_leppa_berry(side);
    }

    fn check_terrain_seed(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed {
            return;
        }
        let item = mon.item_id(&self.dex);
        let match_stat = match (item, self.state.field.terrain) {
            ("electricseed", Terrain::Electric) => Some((1usize, "electricseed")),
            ("grassyseed", Terrain::Grassy) => Some((1usize, "grassyseed")),
            ("mistyseed", Terrain::Misty) => Some((3usize, "mistyseed")),
            ("psychicseed", Terrain::Psychic) => Some((3usize, "psychicseed")),
            _ => None,
        };
        if let Some((stat_idx, item_name)) = match_stat {
            self.state.sides[side].pokemon[mon_id as usize].item_consumed = true;
            self.mark_unburden_if_needed(side, mon_id);
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: item_name.to_string(),
                state: ItemState::Consumed,
            });
            self.apply_stat_boost(side, stat_idx, 1, false);
        }
    }

    fn check_status_berries(&mut self, side: usize) {
        if self.foe_has_unnerve(side) {
            return;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed || mon.status == Status::None {
            return;
        }
        let item = mon.item_id(&self.dex);
        let st = mon.status;
        let matches = item == "lumberry"
            || matches!(
                (item, st),
                ("cheriberry", Status::Par)
                    | ("chestoberry", Status::Slp)
                    | ("pechaberry", Status::Psn | Status::Tox)
                    | ("rawstberry", Status::Brn)
                    | ("aspearberry", Status::Frz)
            );
        if matches {
            let item_name = item.to_string();
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.item_consumed = true;
            m.status = Status::None;
            m.status_turns = 0;
            m.toxic_counter = 0;
            self.mark_unburden_if_needed(side, mon_id);
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: item_name.clone(),
                state: ItemState::Consumed,
            });
            self.emit_public(PkAIEvent::CureStatus {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                status: pk_status(st.as_str()),
                source: item_name,
            });
            self.on_berry_eaten(side);
        }
    }

    fn check_confusion_berries(&mut self, side: usize) {
        if self.foe_has_unnerve(side) {
            return;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed || mon.confusion_turns == 0 {
            return;
        }
        let item = mon.item_id(&self.dex);
        if matches!(item, "persimberry" | "lumberry") {
            let item_name = item.to_string();
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.item_consumed = true;
            m.confusion_turns = 0;
            self.mark_unburden_if_needed(side, mon_id);
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: item_name,
                state: ItemState::Consumed,
            });
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                volatile: "confusion".to_string(),
                active: false,
                detail: None,
                duration: None,
                sub_hp: None,
            });
            self.on_berry_eaten(side);
        }
    }

    fn check_leppa_berry(&mut self, side: usize) {
        if self.foe_has_unnerve(side) {
            return;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed || mon.item_id(&self.dex) != "leppaberry" {
            return;
        }
        let zero_slot = mon.moves.iter().position(|ms| ms.pp == 0);
        if let Some(slot) = zero_slot {
            let add_pp = if mon.ability_id(&self.dex) == "ripen" {
                20
            } else {
                10
            };
            let (mv_id, added) = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.item_consumed = true;
                let ms = &mut m.moves[slot];
                let before = ms.pp;
                ms.pp = (ms.pp + add_pp).min(ms.max_pp);
                (
                    self.dex.moves[ms.move_idx].id.clone(),
                    (ms.pp - before) as i8,
                )
            };
            self.mark_unburden_if_needed(side, mon_id);
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "leppaberry".to_string(),
                state: ItemState::Consumed,
            });
            if added > 0 {
                self.emit_public(PkAIEvent::PpChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: mv_id,
                    delta: added,
                });
            }
            self.on_berry_eaten(side);
        }
    }

    fn check_mental_herb(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed || mon.item_id(&self.dex) != "mentalherb" {
            return;
        }
        if mon.taunt_turns > 0 || mon.encore_turns > 0 || mon.disable_turns > 0 {
            let (had_t, had_e, had_d) = (
                mon.taunt_turns > 0,
                mon.encore_turns > 0,
                mon.disable_turns > 0,
            );
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.item_consumed = true;
            m.taunt_turns = 0;
            m.encore_turns = 0;
            m.encore_move_idx = None;
            m.disable_turns = 0;
            m.disable_move_idx = None;
            self.mark_unburden_if_needed(side, mon_id);
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "mentalherb".to_string(),
                state: ItemState::Consumed,
            });
            if had_t {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "taunt".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if had_e {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "encore".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            if had_d {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "disable".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
        }
    }

    fn check_hp_berries(&mut self, side: usize) {
        if self.foe_has_unnerve(side) {
            return;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed {
            return;
        }
        let item = mon.item_id(&self.dex);
        let hp = mon.hp;
        let max_hp = mon.max_hp;
        if item == "sitrusberry" && hp * 2 <= max_hp {
            self.state.sides[side].pokemon[mon_id as usize].item_consumed = true;
            self.mark_unburden_if_needed(side, mon_id);
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "sitrusberry".to_string(),
                state: ItemState::Consumed,
            });
            self.heal_mon(side, (max_hp / 4).max(1), "sitrusberry");
            self.on_berry_eaten(side);
        } else if item == "oranberry" && hp * 2 <= max_hp {
            self.state.sides[side].pokemon[mon_id as usize].item_consumed = true;
            self.mark_unburden_if_needed(side, mon_id);
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "oranberry".to_string(),
                state: ItemState::Consumed,
            });
            self.heal_mon(side, 10, "oranberry");
            self.on_berry_eaten(side);
        }
    }

    fn flush_reactive_herbs(&mut self) {
        for side in 0..2 {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            let mon = &self.state.sides[side].pokemon[mon_id as usize];
            if mon.fainted {
                continue;
            }
            // 1. Opportunist ability copies foe positive boosts (cannot re-trigger foe Opportunist/Mirror Herb)
            if mon.ability_id(&self.dex) == "opportunist" && mon.opportunist_ready {
                let boosts = mon.opportunist_boosts;
                {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.opportunist_ready = false;
                    m.opportunist_boosts = [0; 7];
                }
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: "opportunist".to_string(),
                });
                for (st_i, &d) in boosts.iter().enumerate() {
                    if d <= 0 {
                        continue;
                    }
                    let actual = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        let old = m.boosts[st_i];
                        let new_val = (old + d).clamp(-6, 6);
                        m.boosts[st_i] = new_val;
                        new_val - old
                    };
                    if actual != 0 {
                        self.emit_public(PkAIEvent::Boost {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            stat: pk_stat(st_i),
                            delta: BoostStage::clamped(actual),
                            source: None,
                        });
                    }
                }
            }
            let mon = &self.state.sides[side].pokemon[mon_id as usize];
            if mon.item_consumed {
                continue;
            }
            let item = mon.item_id(&self.dex);
            if item == "whiteherb" {
                let has_neg = mon.boosts.iter().any(|&b| b < 0);
                if has_neg {
                    let new_boosts = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m.item_consumed = true;
                        for b in &mut m.boosts {
                            if *b < 0 {
                                *b = 0;
                            }
                        }
                        m.boosts
                    };
                    self.mark_unburden_if_needed(side, mon_id);
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: "whiteherb".to_string(),
                        state: ItemState::Consumed,
                    });
                    self.emit_public(PkAIEvent::SetBoosts {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        boosts: pk_boosts(new_boosts),
                        source: "whiteherb".to_string(),
                    });
                }
            } else if item == "mirrorherb" && mon.mirror_herb_ready {
                let boosts = mon.mirror_herb_boosts;
                {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.item_consumed = true;
                    m.mirror_herb_ready = false;
                    m.mirror_herb_boosts = [0; 7];
                }
                self.mark_unburden_if_needed(side, mon_id);
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: "mirrorherb".to_string(),
                    state: ItemState::Consumed,
                });
                // Apply copied boosts directly (cannot re-trigger opponent's Mirror Herb!)
                for (st_i, &d) in boosts.iter().enumerate() {
                    if d <= 0 {
                        continue;
                    }
                    let actual = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        let old = m.boosts[st_i];
                        let new_val = (old + d).clamp(-6, 6);
                        m.boosts[st_i] = new_val;
                        new_val - old
                    };
                    if actual != 0 {
                        self.emit_public(PkAIEvent::Boost {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            stat: pk_stat(st_i),
                            delta: BoostStage::clamped(actual),
                            source: None,
                        });
                    }
                }
            }
        }
    }

    fn finish_locked_move_on_abort(&mut self, side: usize, mon_id: u8, mv: &MoveData) {
        if !mv.locked_move {
            return;
        }
        let cur_lock = self.state.sides[side].pokemon[mon_id as usize].locked_move_turns;
        if cur_lock == 0 {
            return;
        }
        let confuse_ok = {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.locked_move_turns = 0;
            m.locked_move_slot = None;
            cur_lock == 1
                && !m.fainted
                && m.ability_id(&self.dex) != "owntempo"
                && m.confusion_turns == 0
        };
        if confuse_ok {
            self.state.sides[side].pokemon[mon_id as usize].confusion_turns =
                self.rng.random_range(2, 6) as u8;
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                volatile: "confusion".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
            self.check_confusion_berries(side);
        }
    }

    fn drag_in_random(&mut self, side: usize) {
        // Suction Cups & Guard Dog block forced phazing (`onDragOut`)
        if self.state.sides[side]
            .active_mon(0)
            .is_some_and(|p| matches!(p.ability_id(&self.dex), "suctioncups" | "guarddog"))
        {
            return;
        }
        // Matches Showdown `getRandomSwitchable`: alive bench mons in current `party_order` slice [1..]
        let candidates: Vec<u8> = self.state.sides[side]
            .party_order
            .iter()
            .skip(1)
            .copied()
            .filter(|&mid| !self.state.sides[side].pokemon[mid as usize].fainted)
            .collect();
        if candidates.is_empty() {
            return;
        }
        let chosen = self.rng.sample(&candidates);
        self.trigger_switch_out_abilities(side);
        self.switch_in_mon(side, chosen, "drag", true);
        self.each_event_update_pre_faint(); // `runSwitch` speedSort
        self.trigger_switch_in_ability(side);
        self.check_switch_in_items(side);
    }

    fn speed_ordered_sides(&mut self) -> [usize; 2] {
        let s0 = self.effective_action_speed(0);
        let s1 = self.effective_action_speed(1);
        if s0 > s1 {
            [0, 1]
        } else if s1 > s0 {
            [1, 0]
        } else {
            let mut arr = [0, 1];
            self.rng.shuffle(&mut arr, 0, 2);
            arr
        }
    }
}
