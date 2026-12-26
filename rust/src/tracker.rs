//! Protocol-driven Multi-Mode Information Barrier (`Tracker`).
//! Consumes ONLY viewer-filtered `PkAI v2.0` events, supporting Singles (1 active slot),
//! Doubles (2 active slots), Champions Mega, SV Terastallization, and Illusion (`Replace`).

use crate::dex::Dex;
use crate::pkai::{
    ActionCandidate, ItemState, Phase, PkAIAction, PkAIEvent, PreviewMon, SlotRequest,
    BATTLE_ACTION_DIM, PREVIEW_ACTION_DIM,
};
use crate::ruleset::RulesetSpec;
use crate::state::{Status, Terrain, Weather};

pub const EVENT_HISTORY_LEN: usize = 32;
pub const EVENT_FEAT_DIM: usize = 10;

#[derive(Clone, Debug, Default)]
pub struct TrackedMove {
    pub move_idx: Option<usize>,
    pub move_id: String,
    pub pp: u8,
    pub max_pp: u8,
    pub revealed: bool,
}

#[derive(Clone, Debug)]
pub struct TrackedMon {
    pub mon_id: u8,
    pub species_idx: Option<usize>,
    pub species_id: String,
    pub level: u8,
    pub hp_num: u16,
    pub hp_den: u16,
    pub status: Status,
    pub status_turns: u8,
    pub ability_idx: Option<usize>,
    pub ability_id: String,
    pub item_idx: Option<usize>,
    pub item_id: String,
    pub item_consumed: bool,
    pub tera_type: Option<String>,
    pub terastallized: bool,
    pub known_stats: Option<[u16; 6]>,
    pub known_sp: Option<[u8; 6]>,
    pub moves: [TrackedMove; 4],
    pub boosts: [i8; 7],
    pub fainted: bool,
    pub brought: bool,
    pub revealed: bool,
    pub is_active: bool,
    pub is_mega: bool,
    pub protect_counter: u8,
    pub substitute: bool,
    pub taunt_turns: u8,
    pub leech_seed: bool,
    pub flash_fire_boost: bool,
}

impl Default for TrackedMon {
    fn default() -> Self {
        Self {
            mon_id: 0,
            species_idx: None,
            species_id: String::new(),
            level: 50,
            hp_num: 100,
            hp_den: 100,
            status: Status::None,
            status_turns: 0,
            ability_idx: None,
            ability_id: String::new(),
            item_idx: None,
            item_id: String::new(),
            item_consumed: false,
            tera_type: None,
            terastallized: false,
            known_stats: None,
            known_sp: None,
            moves: Default::default(),
            boosts: [0; 7],
            fainted: false,
            brought: false,
            revealed: false,
            is_active: false,
            is_mega: false,
            protect_counter: 0,
            substitute: false,
            taunt_turns: 0,
            leech_seed: false,
            flash_fire_boost: false,
        }
    }
}

impl TrackedMon {
    pub fn hp_frac(&self) -> f32 {
        if self.fainted || self.hp_den == 0 {
            0.0
        } else {
            (self.hp_num as f32 / self.hp_den as f32).clamp(0.0, 1.0)
        }
    }

    pub fn record_move_used(&mut self, move_id: &str, dex: &Dex) {
        let m_idx = dex.move_idx(move_id);
        for slot in &mut self.moves {
            if slot.move_id == move_id {
                slot.revealed = true;
                slot.pp = slot.pp.saturating_sub(1);
                return;
            }
        }
        for slot in &mut self.moves {
            if !slot.revealed && slot.move_id.is_empty() {
                let max_pp = m_idx
                    .map(|i| {
                        let m = &dex.moves[i];
                        if m.no_pp_boosts { m.pp } else { (m.pp.min(20) / 5 + 1) * 4 }
                    })
                    .unwrap_or(16);
                slot.move_idx = m_idx;
                slot.move_id = move_id.to_string();
                slot.max_pp = max_pp;
                slot.pp = max_pp.saturating_sub(1);
                slot.revealed = true;
                return;
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TrackedSide {
    pub mons: [TrackedMon; 6],
    pub team_len: usize,
    /// Active mon in slot 0 (Singles & Doubles) and slot 1 (Doubles).
    pub active_mon_ids: [Option<u8>; 2],
    /// Legacy alias kept synced with `active_mon_ids[0]` for single-slot code.
    pub active_mon_id: Option<u8>,
    pub mega_used: bool,
    pub tera_used: bool,
    pub stealth_rock: bool,
    pub spikes: u8,
    pub toxic_spikes: u8,
    pub sticky_web: bool,
    pub reflect: u8,
    pub light_screen: u8,
    pub aurora_veil: u8,
    pub tailwind: u8,
}

impl TrackedSide {
    fn set_active(&mut self, slot: usize, mon_id: Option<u8>) {
        if slot < 2 {
            self.active_mon_ids[slot] = mon_id;
        }
        self.active_mon_id = self.active_mon_ids[0];
    }
}

#[derive(Clone, Debug)]
pub struct Tracker {
    pub viewer_side: usize, // 0 = p1, 1 = p2
    pub active_slots: u8,
    pub bring_size: u8,
    pub open_team_sheets: bool,
    pub ruleset: RulesetSpec,
    pub phase: Phase,
    pub turn: u16,
    pub needs_action: bool,
    pub can_mega: bool,
    pub can_tera: bool,
    pub trapped: bool,
    pub slot_requests: Vec<SlotRequest>,
    pub legal_switch_mask: u8,
    pub weather: Weather,
    pub weather_turns: u8,
    pub terrain: Terrain,
    pub terrain_turns: u8,
    pub trick_room: u8,
    pub gravity: u8,
    /// `sides[0]` = viewer's own side (ego), `sides[1]` = opponent side.
    pub sides: [TrackedSide; 2],
    pub preview_mask: [bool; PREVIEW_ACTION_DIM],
    pub battle_mask: [bool; BATTLE_ACTION_DIM],
    pub winner: Option<u8>,
    /// Fixed ring buffer of tokenized recent PkAI events for Transformer / sequence models.
    pub event_history: [[f32; EVENT_FEAT_DIM]; EVENT_HISTORY_LEN],
    pub event_cursor: usize,
}

impl Tracker {
    pub fn new(viewer_side: usize) -> Self {
        let mut t = Self {
            viewer_side,
            active_slots: 1,
            bring_size: 3,
            open_team_sheets: false,
            ruleset: RulesetSpec::default(),
            phase: Phase::TeamPreview,
            turn: 0,
            needs_action: false,
            can_mega: false,
            can_tera: false,
            trapped: false,
            slot_requests: Vec::new(),
            legal_switch_mask: 0,
            weather: Weather::None,
            weather_turns: 0,
            terrain: Terrain::None,
            terrain_turns: 0,
            trick_room: 0,
            gravity: 0,
            sides: Default::default(),
            preview_mask: [false; PREVIEW_ACTION_DIM],
            battle_mask: [false; BATTLE_ACTION_DIM],
            winner: None,
            event_history: [[0.0; EVENT_FEAT_DIM]; EVENT_HISTORY_LEN],
            event_cursor: 0,
        };
        for s in 0..2 {
            for m in 0..6 {
                t.sides[s].mons[m].mon_id = m as u8;
            }
        }
        t
    }

    #[inline]
    fn rel_side(&self, abs_side: u8) -> usize {
        if abs_side as usize == self.viewer_side { 0 } else { 1 }
    }

    fn push_event_token(&mut self, token: [f32; EVENT_FEAT_DIM]) {
        if self.event_cursor < EVENT_HISTORY_LEN {
            self.event_history[self.event_cursor] = token;
            self.event_cursor += 1;
        } else {
            self.event_history.rotate_left(1);
            self.event_history[EVENT_HISTORY_LEN - 1] = token;
        }
    }

    fn populate_preview_side(side: &mut TrackedSide, list: &[PreviewMon], dex: &Dex, is_own: bool) {
        side.team_len = list.len().min(6);
        for (i, pm) in list.iter().take(6).enumerate() {
            let mon = &mut side.mons[i];
            mon.mon_id = pm.mon_id;
            mon.species_id = pm.species.clone();
            mon.species_idx = dex.species_idx(&pm.species);
            mon.level = pm.level;
            mon.revealed = is_own;
            mon.tera_type = pm.tera_type.clone();
            if let Some(stats) = pm.stats {
                mon.known_stats = Some(stats);
                mon.hp_num = stats[0];
                mon.hp_den = stats[0];
            } else {
                mon.hp_num = 100;
                mon.hp_den = 100;
            }
            mon.known_sp = pm.sp;
            if let Some(ab) = &pm.ability {
                mon.ability_id = ab.clone();
                mon.ability_idx = dex.ability_idx(ab);
            }
            if let Some(it) = &pm.item {
                mon.item_id = it.clone();
                mon.item_idx = dex.item_idx(it);
            }
            if let Some(mvs) = &pm.moves {
                for (j, mid) in mvs.iter().take(4).enumerate() {
                    let midx = dex.move_idx(mid);
                    let max_pp = midx
                        .map(|idx| {
                            let md = &dex.moves[idx];
                            if md.no_pp_boosts { md.pp } else { (md.pp.min(20) / 5 + 1) * 4 }
                        })
                        .unwrap_or(16);
                    mon.moves[j] = TrackedMove {
                        move_idx: midx,
                        move_id: mid.clone(),
                        pp: max_pp,
                        max_pp,
                        revealed: true,
                    };
                }
            }
        }
    }

    /// Return a Mortal-style multi-mode `ActionCandidate` snapshot.
    pub fn action_candidate(&self) -> ActionCandidate {
        ActionCandidate::from_state(
            self.phase,
            self.turn,
            self.active_slots,
            self.bring_size,
            self.needs_action,
            self.slot_requests.clone(),
            self.legal_switch_mask,
            &self.preview_mask,
            &self.battle_mask,
        )
    }

    /// Update state from one viewer-filtered `PkAIEvent` and return updated `ActionCandidate`.
    pub fn update(&mut self, event: &PkAIEvent, dex: &Dex) -> ActionCandidate {
        self.feed(event, dex);
        self.action_candidate()
    }

    /// Strict reaction validator (both Singles and Doubles `Joint` actions).
    pub fn validate_reaction(&self, action: &PkAIAction) -> Result<(), String> {
        self.action_candidate().validate_action(action)
    }

    /// Feed one viewer-filtered `PkAIEvent` into the information barrier.
    pub fn feed(&mut self, event: &PkAIEvent, dex: &Dex) {
        match event {
            PkAIEvent::StartBattle {
                active_slots,
                bring_size,
                open_team_sheets,
                ruleset,
                ..
            } => {
                self.active_slots = *active_slots;
                self.bring_size = *bring_size;
                self.open_team_sheets = *open_team_sheets;
                self.ruleset = *ruleset;
            }
            PkAIEvent::TeamPreview { own_team, opp_team, .. } => {
                Self::populate_preview_side(&mut self.sides[0], own_team, dex, true);
                Self::populate_preview_side(&mut self.sides[1], opp_team, dex, self.open_team_sheets);
                self.phase = Phase::TeamPreview;
            }
            PkAIEvent::Request {
                turn,
                phase,
                actor,
                needs_action,
                active_slots,
                slot_requests,
                legal_switch_mask,
                brought_mon_ids,
                legal_actions,
                ..
            } => {
                if *actor as usize != self.viewer_side {
                    return;
                }
                self.turn = *turn;
                self.phase = *phase;
                self.needs_action = *needs_action;
                self.active_slots = *active_slots;
                self.slot_requests = slot_requests.clone();
                self.legal_switch_mask = *legal_switch_mask;
                self.can_mega = slot_requests.iter().any(|s| s.can_mega);
                self.can_tera = slot_requests.iter().any(|s| s.can_tera);
                self.trapped = slot_requests.first().is_some_and(|s| s.trapped);

                for &mid in brought_mon_ids {
                    if (mid as usize) < 6 {
                        self.sides[0].mons[mid as usize].brought = true;
                    }
                }
                self.preview_mask = [false; PREVIEW_ACTION_DIM];
                self.battle_mask = [false; BATTLE_ACTION_DIM];
                for act in legal_actions {
                    match act {
                        PkAIAction::TeamSelect { order } => {
                            if let Some(idx) = crate::pkai::order_to_preview_index(order) {
                                self.preview_mask[idx] = true;
                            }
                        }
                        other => {
                            if let Some(idx) = crate::pkai::encode_singles_battle_action(other) {
                                self.battle_mask[idx] = true;
                            }
                        }
                    }
                }
            }
            PkAIEvent::Choice { .. } => {
                // Recorded for offline RL / replay loaders; does not alter public state
            }
            PkAIEvent::Turn { turn } => {
                self.turn = *turn;
                self.weather_turns = self.weather_turns.saturating_sub(1);
                if self.weather_turns == 0 {
                    self.weather = Weather::None;
                }
                self.terrain_turns = self.terrain_turns.saturating_sub(1);
                if self.terrain_turns == 0 {
                    self.terrain = Terrain::None;
                }
                self.trick_room = self.trick_room.saturating_sub(1);
                self.gravity = self.gravity.saturating_sub(1);
                for s in 0..2 {
                    self.sides[s].reflect = self.sides[s].reflect.saturating_sub(1);
                    self.sides[s].light_screen = self.sides[s].light_screen.saturating_sub(1);
                    self.sides[s].aurora_veil = self.sides[s].aurora_veil.saturating_sub(1);
                    self.sides[s].tailwind = self.sides[s].tailwind.saturating_sub(1);
                    for sl in 0..2 {
                        if let Some(mid) = self.sides[s].active_mon_ids[sl] {
                            let m = &mut self.sides[s].mons[mid as usize];
                            m.taunt_turns = m.taunt_turns.saturating_sub(1);
                        }
                    }
                }
                self.push_event_token([1.0, 0.0, *turn as f32 / 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            }
            PkAIEvent::Switch {
                side,
                slot,
                mon_id,
                species,
                hp_num,
                hp_den,
                status,
                ..
            } => {
                let rs = self.rel_side(*side);
                let sl = (*slot as usize).min(1);
                if let Some(prev) = self.sides[rs].active_mon_ids[sl] {
                    let pm = &mut self.sides[rs].mons[prev as usize];
                    pm.is_active = false;
                    pm.boosts = [0; 7];
                    pm.protect_counter = 0;
                    pm.substitute = false;
                    pm.taunt_turns = 0;
                    pm.leech_seed = false;
                    pm.flash_fire_boost = false;
                }
                self.sides[rs].set_active(sl, Some(*mon_id));
                let (hp_f, st_f) = {
                    let mon = &mut self.sides[rs].mons[*mon_id as usize];
                    mon.is_active = true;
                    mon.brought = true;
                    mon.revealed = true;
                    mon.species_id = species.clone();
                    mon.species_idx = dex.species_idx(species);
                    mon.hp_num = *hp_num;
                    mon.hp_den = *hp_den;
                    mon.status = Status::from_str(status);
                    (mon.hp_frac(), mon.status as u8 as f32 / 6.0)
                };
                self.push_event_token([
                    2.0,
                    rs as f32,
                    *mon_id as f32 / 5.0,
                    hp_f,
                    st_f,
                    self.turn as f32 / 50.0,
                    sl as f32,
                    0.0,
                    0.0,
                    0.0,
                ]);
            }
            PkAIEvent::Replace {
                side,
                slot,
                true_mon_id,
                species,
                hp_num,
                hp_den,
                status,
            } => {
                let rs = self.rel_side(*side);
                let sl = (*slot as usize).min(1);
                if let Some(fake_id) = self.sides[rs].active_mon_ids[sl] {
                    if fake_id != *true_mon_id {
                        self.sides[rs].mons[fake_id as usize].is_active = false;
                    }
                }
                self.sides[rs].set_active(sl, Some(*true_mon_id));
                let mon = &mut self.sides[rs].mons[*true_mon_id as usize];
                mon.is_active = true;
                mon.brought = true;
                mon.revealed = true;
                mon.species_id = species.clone();
                mon.species_idx = dex.species_idx(species);
                mon.hp_num = *hp_num;
                mon.hp_den = *hp_den;
                mon.status = Status::from_str(status);
            }
            PkAIEvent::SwapPositions { side, slot_a, slot_b } => {
                let rs = self.rel_side(*side);
                let a = (*slot_a as usize).min(1);
                let b = (*slot_b as usize).min(1);
                self.sides[rs].active_mon_ids.swap(a, b);
                self.sides[rs].active_mon_id = self.sides[rs].active_mon_ids[0];
            }
            PkAIEvent::Mega {
                side,
                mon_id,
                new_species,
                item,
                ..
            } => {
                let rs = self.rel_side(*side);
                self.sides[rs].mega_used = true;
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.is_mega = true;
                mon.species_id = new_species.clone();
                mon.species_idx = dex.species_idx(new_species);
                mon.item_id = item.clone();
                mon.item_idx = dex.item_idx(item);
                if let Some(sp_i) = mon.species_idx {
                    if let Some(ab) = dex.species[sp_i].abilities.first() {
                        mon.ability_id = ab.clone();
                        mon.ability_idx = dex.ability_idx(ab);
                    }
                }
                self.push_event_token([3.0, rs as f32, *mon_id as f32 / 5.0, 1.0, 0.0, self.turn as f32 / 50.0, 0.0, 0.0, 0.0, 0.0]);
            }
            PkAIEvent::Terastallize {
                side,
                mon_id,
                tera_type,
                ..
            } => {
                let rs = self.rel_side(*side);
                self.sides[rs].tera_used = true;
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.terastallized = true;
                mon.tera_type = Some(tera_type.clone());
                self.push_event_token([3.5, rs as f32, *mon_id as f32 / 5.0, 1.0, 0.0, self.turn as f32 / 50.0, 0.0, 0.0, 0.0, 0.0]);
            }
            PkAIEvent::FormeChange {
                side,
                mon_id,
                new_species,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.species_id = new_species.clone();
                mon.species_idx = dex.species_idx(new_species);
            }
            PkAIEvent::AbilityChange {
                side,
                mon_id,
                ability,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.ability_id = ability.clone();
                mon.ability_idx = dex.ability_idx(ability);
            }
            PkAIEvent::Move {
                side,
                mon_id,
                move_id,
                spread,
                failed,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.record_move_used(move_id, dex);
                if move_id == "protect" || move_id == "detect" || move_id == "spikyshield" {
                    if !failed {
                        mon.protect_counter = mon.protect_counter.saturating_add(1);
                    } else {
                        mon.protect_counter = 0;
                    }
                } else {
                    mon.protect_counter = 0;
                }
                let midx = dex.move_idx(move_id).map(|i| dex.moves[i].idx as f32 / 600.0).unwrap_or(0.0);
                self.push_event_token([
                    4.0,
                    rs as f32,
                    *mon_id as f32 / 5.0,
                    midx,
                    if *spread { 1.0 } else { 0.0 },
                    if *failed { 1.0 } else { 0.0 },
                    self.turn as f32 / 50.0,
                    0.0,
                    0.0,
                    0.0,
                ]);
            }
            PkAIEvent::Damage {
                side,
                mon_id,
                hp_num,
                hp_den,
                crit,
                effectiveness,
                ..
            } => {
                let rs = self.rel_side(*side);
                let (delta, cur_hp_f) = {
                    let mon = &mut self.sides[rs].mons[*mon_id as usize];
                    let prev = mon.hp_frac();
                    mon.hp_num = *hp_num;
                    mon.hp_den = *hp_den;
                    let cur = mon.hp_frac();
                    ((prev - cur).max(0.0), cur)
                };
                self.push_event_token([
                    5.0,
                    rs as f32,
                    *mon_id as f32 / 5.0,
                    delta,
                    cur_hp_f,
                    if *crit { 1.0 } else { 0.0 },
                    *effectiveness as f32 / 2.0,
                    self.turn as f32 / 50.0,
                    0.0,
                    0.0,
                ]);
            }
            PkAIEvent::Heal {
                side,
                mon_id,
                hp_num,
                hp_den,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.hp_num = *hp_num;
                mon.hp_den = *hp_den;
            }
            PkAIEvent::Status {
                side,
                mon_id,
                status,
                ..
            } => {
                let rs = self.rel_side(*side);
                let st_f = {
                    let mon = &mut self.sides[rs].mons[*mon_id as usize];
                    mon.status = Status::from_str(status);
                    mon.status_turns = 0;
                    mon.status as u8 as f32 / 6.0
                };
                self.push_event_token([6.0, rs as f32, *mon_id as f32 / 5.0, st_f, self.turn as f32 / 50.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            }
            PkAIEvent::CureStatus { side, mon_id, .. } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.status = Status::None;
                mon.status_turns = 0;
            }
            PkAIEvent::Cant {
                side,
                mon_id,
                reason,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                if reason == "slp" || reason == "frz" {
                    mon.status_turns = mon.status_turns.saturating_add(1);
                }
            }
            PkAIEvent::Boost {
                side,
                mon_id,
                stat,
                delta,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                let idx = match stat.as_str() {
                    "atk" => Some(0),
                    "def" => Some(1),
                    "spa" => Some(2),
                    "spd" => Some(3),
                    "spe" => Some(4),
                    "acc" | "accuracy" => Some(5),
                    "eva" | "evasion" => Some(6),
                    _ => None,
                };
                if let Some(i) = idx {
                    mon.boosts[i] = (mon.boosts[i] + *delta).clamp(-6, 6);
                }
            }
            PkAIEvent::SetBoosts {
                side,
                mon_id,
                boosts,
                ..
            } => {
                let rs = self.rel_side(*side);
                self.sides[rs].mons[*mon_id as usize].boosts = *boosts;
            }
            PkAIEvent::Weather { weather, .. } => {
                self.weather = Weather::from_id(weather);
                self.weather_turns = if self.weather == Weather::None { 0 } else { 5 };
            }
            PkAIEvent::Terrain { terrain, .. } => {
                self.terrain = Terrain::from_id(terrain);
                self.terrain_turns = if self.terrain == Terrain::None { 0 } else { 5 };
            }
            PkAIEvent::FieldEffect { effect, active } => match effect.as_str() {
                "trickroom" => self.trick_room = if *active { 5 } else { 0 },
                "gravity" => self.gravity = if *active { 5 } else { 0 },
                _ => {}
            },
            PkAIEvent::SideCondition {
                side,
                condition,
                layers,
            } => {
                let rs = self.rel_side(*side);
                let sd = &mut self.sides[rs];
                match condition.as_str() {
                    "stealthrock" => sd.stealth_rock = *layers > 0,
                    "spikes" => sd.spikes = *layers,
                    "toxicspikes" => sd.toxic_spikes = *layers,
                    "stickyweb" => sd.sticky_web = *layers > 0,
                    "reflect" => sd.reflect = if *layers > 0 { 5 } else { 0 },
                    "lightscreen" => sd.light_screen = if *layers > 0 { 5 } else { 0 },
                    "auroraveil" => sd.aurora_veil = if *layers > 0 { 5 } else { 0 },
                    "tailwind" => sd.tailwind = if *layers > 0 { 4 } else { 0 },
                    _ => {}
                }
            }
            PkAIEvent::Volatile {
                side,
                mon_id,
                volatile,
                active,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                match volatile.as_str() {
                    "substitute" => mon.substitute = *active,
                    "taunt" => mon.taunt_turns = if *active { 3 } else { 0 },
                    "leechseed" => mon.leech_seed = *active,
                    "flashfire" => mon.flash_fire_boost = *active,
                    _ => {}
                }
            }
            PkAIEvent::RevealAbility {
                side,
                mon_id,
                ability,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.ability_id = ability.clone();
                mon.ability_idx = dex.ability_idx(ability);
            }
            PkAIEvent::RevealItem {
                side,
                mon_id,
                item,
                state,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.item_id = item.clone();
                mon.item_idx = dex.item_idx(item);
                mon.item_consumed = matches!(state, ItemState::Consumed | ItemState::Removed);
            }
            PkAIEvent::PpChange {
                side,
                mon_id,
                move_id,
                delta,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                for m in &mut mon.moves {
                    if m.move_id == *move_id {
                        let new_pp = (m.pp as i16 + *delta as i16).clamp(0, m.max_pp as i16);
                        m.pp = new_pp as u8;
                        break;
                    }
                }
            }
            PkAIEvent::Revive {
                side,
                mon_id,
                hp_num,
                hp_den,
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.fainted = false;
                mon.hp_num = *hp_num;
                mon.hp_den = *hp_den;
            }
            PkAIEvent::Faint { side, slot, mon_id } => {
                let rs = self.rel_side(*side);
                let sl = (*slot as usize).min(1);
                let mon = &mut self.sides[rs].mons[*mon_id as usize];
                mon.fainted = true;
                mon.is_active = false;
                mon.hp_num = 0;
                if self.sides[rs].active_mon_ids[sl] == Some(*mon_id) {
                    self.sides[rs].set_active(sl, None);
                }
                self.push_event_token([7.0, rs as f32, *mon_id as f32 / 5.0, self.turn as f32 / 50.0, sl as f32, 0.0, 0.0, 0.0, 0.0, 0.0]);
            }
            PkAIEvent::EndBattle { winner, .. } => {
                self.phase = Phase::Terminal;
                self.winner = *winner;
                self.needs_action = false;
            }
            PkAIEvent::TypeChange { .. }
            | PkAIEvent::Miss { .. }
            | PkAIEvent::Immune { .. }
            | PkAIEvent::Activate { .. }
            | PkAIEvent::SlotCondition { .. } => {}
        }
    }
}
