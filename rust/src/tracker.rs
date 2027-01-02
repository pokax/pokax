//! Protocol-driven Multi-Mode Information Barrier (`Tracker`).
//! Consumes ONLY viewer-filtered `PkAI v2.0` events, supporting Singles (1 active slot),
//! Doubles (2 active slots), Champions Mega, SV Terastallization, Illusion (`Replace`),
//! dynamic types/abilities/movesets, and exact timer semantics without false expiry.

use crate::dex::{Dex, TypeId};
use crate::pkai::{
    codec::singles_63, ActionCandidate, FormatShape, ItemState, MajorStatus, Phase, PkAIAction,
    PkAIEvent, PokeType, PreviewMon, Side, SlotRequest, TargetRef, BATTLE_ACTION_DIM,
    PREVIEW_ACTION_DIM,
};
use crate::ruleset::{compute_max_pp, PpRuleset, RulesetSpec};
use crate::state::{Status, Terrain, Weather};

#[inline]
fn type_from_pkai(t: PokeType) -> TypeId {
    match t {
        PokeType::Normal => TypeId::Normal,
        PokeType::Fighting => TypeId::Fighting,
        PokeType::Flying => TypeId::Flying,
        PokeType::Poison => TypeId::Poison,
        PokeType::Ground => TypeId::Ground,
        PokeType::Rock => TypeId::Rock,
        PokeType::Bug => TypeId::Bug,
        PokeType::Ghost => TypeId::Ghost,
        PokeType::Steel => TypeId::Steel,
        PokeType::Fire => TypeId::Fire,
        PokeType::Water => TypeId::Water,
        PokeType::Grass => TypeId::Grass,
        PokeType::Electric => TypeId::Electric,
        PokeType::Psychic => TypeId::Psychic,
        PokeType::Ice => TypeId::Ice,
        PokeType::Dragon => TypeId::Dragon,
        PokeType::Dark => TypeId::Dark,
        PokeType::Fairy => TypeId::Fairy,
        PokeType::Stellar | PokeType::Typeless => TypeId::Typeless,
    }
}

pub const EVENT_HISTORY_LEN: usize = 64;
pub const EVENT_ID_DIM: usize = 4; // [event_type, rel_side, mon_slot, move_id]
pub const EVENT_FEAT_DIM: usize = 8; // [event_turn/50, turn_age/10, hp_frac, hp_delta, status/6, effectiveness/2, flag_a, flag_b]
pub const EVENT_TYPE_VOCAB: usize = 9; // 0=pad, 1=Turn, 2=Switch, 3=Mega, 4=Tera, 5=Move, 6=Damage, 7=Status, 8=Faint

/// Policy controlling whether `Tracker` derives opponent PP from `RulesetSpec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PpTrackingPolicy {
    /// Default: derive opponent PP strictly from `RulesetSpec.pp_ruleset`
    /// (`Exact` under `ChampionsCap20` / `no_pp_boosts`, `UpperBound` under `Standard`).
    #[default]
    RulesetAware,
    /// Strict protocol-only: never infer opponent PP; opponent move leaves remain `PpKnowledge::Unknown`
    /// while own moves still track authoritative team-sheet & `Request.own_move_pp` values.
    ProtocolOnly,
}

/// Explicit epistemic state of a move slot's PP leaf inside `Mon -> [TrackedMove; 4] -> PpKnowledge`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PpKnowledge {
    /// Move or PP has not been observed (or opponent PP inference is disabled).
    #[default]
    Unknown,
    /// Exact remaining & maximum PP (own `Request` ground truth, or deterministic rulesets like `ChampionsCap20`).
    Exact { cur: u8, max: u8 },
    /// Upper-bound remaining PP under uncertain PP Ups (e.g., closed-sheet `Standard` ruleset assuming max PP Ups).
    UpperBound { max_remaining: u8, max: u8 },
}

impl PpKnowledge {
    #[inline]
    pub const fn is_known(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    #[inline]
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Exact { .. })
    }

    #[inline]
    pub const fn is_upper_bound(self) -> bool {
        matches!(self, Self::UpperBound { .. })
    }

    #[inline]
    pub const fn cur(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::Exact { cur, .. } => cur,
            Self::UpperBound { max_remaining, .. } => max_remaining,
        }
    }

    #[inline]
    pub const fn max(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::Exact { max, .. } | Self::UpperBound { max, .. } => max,
        }
    }

    #[inline]
    pub const fn is_depleted(self) -> bool {
        matches!(
            self,
            Self::Exact { cur: 0, .. }
                | Self::UpperBound {
                    max_remaining: 0,
                    ..
                }
        )
    }

    #[inline]
    pub fn ratio(self) -> f32 {
        let max = self.max();
        if max > 0 {
            self.cur() as f32 / max as f32
        } else {
            0.0
        }
    }

    #[inline]
    pub fn deduct(&mut self, amount: u8) {
        match self {
            Self::Unknown => {}
            Self::Exact { cur, .. } => *cur = cur.saturating_sub(amount),
            Self::UpperBound { max_remaining, .. } => {
                *max_remaining = max_remaining.saturating_sub(amount);
            }
        }
    }

    #[inline]
    pub fn apply_delta(&mut self, delta: i8) {
        match self {
            Self::Unknown => {}
            Self::Exact { cur, max } => {
                *cur = (*cur as i16 + delta as i16).clamp(0, *max as i16) as u8;
            }
            Self::UpperBound { max_remaining, max } => {
                *max_remaining = (*max_remaining as i16 + delta as i16).clamp(0, *max as i16) as u8;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrackedMove {
    pub move_idx: Option<usize>,
    pub pp_state: PpKnowledge,
    pub revealed: bool,
}

impl TrackedMove {
    #[inline]
    pub const fn pp(&self) -> u8 {
        self.pp_state.cur()
    }

    #[inline]
    pub const fn max_pp(&self) -> u8 {
        self.pp_state.max()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TrackedMon {
    pub mon_id: u8,
    pub species_idx: Option<usize>,
    pub level: u8,
    pub hp_num: u16,
    pub hp_den: u16,
    pub status: Status,
    pub status_turns: u8,
    pub ability_idx: Option<usize>,
    pub base_ability_idx: Option<usize>,
    pub item_idx: Option<usize>,
    pub item_consumed: bool,
    pub tera_type: Option<TypeId>,
    pub terastallized: bool,
    pub types_override: Option<[TypeId; 2]>,
    pub types_override_has_second: bool,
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
    pub confusion: bool,
    pub encore: bool,
    pub disable: bool,
    pub throat_chop: bool,
    pub heal_block: bool,
    pub yawn: bool,
    pub perish_turns: u8,
    pub cursed: bool,
    pub salt_cure: bool,
    pub partially_trapped: bool,
    pub focus_energy: bool,
    pub glaive_rush: bool,
    pub destiny_bond: bool,
    pub switched_in_turn: u16,
    pub active_move_actions: u8,
    pub last_move_idx: Option<usize>,
    pub consecutive_same_move: u8,
}

impl Default for TrackedMon {
    fn default() -> Self {
        Self {
            mon_id: 0,
            species_idx: None,
            level: 50,
            hp_num: 100,
            hp_den: 100,
            status: Status::None,
            status_turns: 0,
            ability_idx: None,
            base_ability_idx: None,
            item_idx: None,
            item_consumed: false,
            tera_type: None,
            terastallized: false,
            types_override: None,
            types_override_has_second: false,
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
            confusion: false,
            encore: false,
            disable: false,
            throat_chop: false,
            heal_block: false,
            yawn: false,
            perish_turns: 0,
            cursed: false,
            salt_cure: false,
            partially_trapped: false,
            focus_energy: false,
            glaive_rush: false,
            destiny_bond: false,
            switched_in_turn: 0,
            active_move_actions: 0,
            last_move_idx: None,
            consecutive_same_move: 0,
        }
    }
}

impl TrackedMon {
    #[inline]
    pub fn ability_id<'a>(&self, dex: &'a Dex) -> &'a str {
        self.ability_idx
            .map(|i| dex.abilities[i].id.as_str())
            .unwrap_or("")
    }

    #[inline]
    pub fn item_id<'a>(&self, dex: &'a Dex) -> &'a str {
        if self.item_consumed {
            return "";
        }
        self.item_idx
            .map(|i| dex.items[i].id.as_str())
            .unwrap_or("")
    }

    #[inline]
    pub fn hp_frac(&self) -> f32 {
        if self.fainted || self.hp_den == 0 {
            0.0
        } else {
            (self.hp_num as f32 / self.hp_den as f32).clamp(0.0, 1.0)
        }
    }

    pub fn effective_types(&self, dex: &Dex) -> ([TypeId; 2], bool) {
        if let Some(ov) = self.types_override {
            return (ov, self.types_override_has_second);
        }
        if let Some(sp_i) = self.species_idx {
            let sp = &dex.species[sp_i];
            return (sp.types, sp.has_second_type);
        }
        ([TypeId::Normal, TypeId::Normal], false)
    }

    pub fn clear_volatiles_on_switch_out(&mut self) {
        self.is_active = false;
        self.ability_idx = self.base_ability_idx;
        self.types_override = None;
        self.types_override_has_second = false;
        self.boosts = [0; 7];
        self.protect_counter = 0;
        self.substitute = false;
        self.taunt_turns = 0;
        self.leech_seed = false;
        self.flash_fire_boost = false;
        self.confusion = false;
        self.encore = false;
        self.disable = false;
        self.throat_chop = false;
        self.heal_block = false;
        self.yawn = false;
        self.perish_turns = 0;
        self.cursed = false;
        self.salt_cure = false;
        self.partially_trapped = false;
        self.focus_energy = false;
        self.glaive_rush = false;
        self.destiny_bond = false;
        self.switched_in_turn = 0;
        self.active_move_actions = 0;
        self.last_move_idx = None;
        self.consecutive_same_move = 0;
    }

    pub fn record_move_used_idx(
        &mut self,
        m_idx: usize,
        pp_cost: u8,
        dex: &Dex,
        is_own: bool,
        pp_ruleset: PpRuleset,
        pp_policy: PpTrackingPolicy,
    ) {
        let m = &dex.moves[m_idx];
        if m.id == "struggle" {
            return;
        }
        let infer_pp = is_own || pp_policy == PpTrackingPolicy::RulesetAware;
        for slot in &mut self.moves {
            if slot.move_idx == Some(m_idx) {
                slot.revealed = true;
                if infer_pp {
                    slot.pp_state.deduct(pp_cost);
                }
                return;
            }
        }
        for slot in &mut self.moves {
            if !slot.revealed && slot.move_idx.is_none() {
                slot.move_idx = Some(m_idx);
                slot.pp_state = if !infer_pp {
                    PpKnowledge::Unknown
                } else {
                    let max_pp = compute_max_pp(m, pp_ruleset);
                    let rem = max_pp.saturating_sub(pp_cost);
                    if is_own || pp_ruleset == PpRuleset::ChampionsCap20 || m.no_pp_boosts {
                        PpKnowledge::Exact {
                            cur: rem,
                            max: max_pp,
                        }
                    } else {
                        PpKnowledge::UpperBound {
                            max_remaining: rem,
                            max: max_pp,
                        }
                    }
                };
                slot.revealed = true;
                return;
            }
        }
    }

    pub fn record_move_used(
        &mut self,
        move_id: &str,
        pp_cost: u8,
        dex: &Dex,
        is_own: bool,
        pp_ruleset: PpRuleset,
        pp_policy: PpTrackingPolicy,
    ) {
        let Some(m_idx) = dex.move_idx(move_id) else {
            return;
        };
        self.record_move_used_idx(m_idx, pp_cost, dex, is_own, pp_ruleset, pp_policy);
    }
}

#[derive(Clone, Copy, Debug, Default)]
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
    pub safeguard: u8,
    pub wish_turns: u8,
    pub healing_wish: bool,
    /// Saved pre-switch `(mon_id, hp_num, hp_den, status)` per active slot so `Replace`
    /// cleanly restores an Illusion disguise mon's bench HP/status.
    pub pre_switch_snapshot: [Option<(u8, u16, u16, Status)>; 2],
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
    pub shape: FormatShape,
    pub active_slots: u8,
    pub bring_size: u8,
    pub open_team_sheets: bool,
    pub ruleset: RulesetSpec,
    pub pp_policy: PpTrackingPolicy,
    pub phase: Phase,
    pub turn: u16,
    pub needs_action: bool,
    pub can_mega: bool,
    pub can_tera: bool,
    pub trapped: bool,
    pub slot_requests: Vec<SlotRequest>,
    pub legal_switch_mask: u8,
    pub legal_revive_mask: u8,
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
    /// Newest-first structured event ring buffer (`event_head` is the most recent slot).
    pub event_ids: [[i32; EVENT_ID_DIM]; EVENT_HISTORY_LEN],
    pub event_feats: [[f32; EVENT_FEAT_DIM]; EVENT_HISTORY_LEN],
    pub event_turns: [u16; EVENT_HISTORY_LEN],
    pub event_head: usize,
    pub event_len: usize,
}

impl Tracker {
    pub fn new(viewer_side: usize) -> Self {
        Self::with_policy(viewer_side, PpTrackingPolicy::default())
    }

    pub fn with_policy(viewer_side: usize, pp_policy: PpTrackingPolicy) -> Self {
        debug_assert!(EVENT_HISTORY_LEN.is_power_of_two());
        let mut t = Self {
            viewer_side,
            shape: FormatShape::SINGLES_63,
            active_slots: 1,
            bring_size: 3,
            open_team_sheets: false,
            ruleset: RulesetSpec::default(),
            pp_policy,
            phase: Phase::TeamPreview,
            turn: 0,
            needs_action: false,
            can_mega: false,
            can_tera: false,
            trapped: false,
            slot_requests: Vec::new(),
            legal_switch_mask: 0,
            legal_revive_mask: 0,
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
            event_ids: [[0; EVENT_ID_DIM]; EVENT_HISTORY_LEN],
            event_feats: [[0.0; EVENT_FEAT_DIM]; EVENT_HISTORY_LEN],
            event_turns: [0; EVENT_HISTORY_LEN],
            event_head: 0,
            event_len: 0,
        };
        for side in &mut t.sides {
            for (m, mon) in side.mons.iter_mut().enumerate() {
                mon.mon_id = m as u8;
            }
        }
        t
    }

    #[inline]
    fn rel_side_usize(&self, abs_side: usize) -> usize {
        if abs_side == self.viewer_side {
            0
        } else {
            1
        }
    }

    #[inline]
    fn rel_side(&self, abs_side: Side) -> usize {
        self.rel_side_usize(abs_side.as_usize())
    }

    #[inline]
    fn from_major_status(st: Option<MajorStatus>) -> Status {
        match st {
            None => Status::None,
            Some(MajorStatus::Brn) => Status::Brn,
            Some(MajorStatus::Par) => Status::Par,
            Some(MajorStatus::Slp) => Status::Slp,
            Some(MajorStatus::Frz) => Status::Frz,
            Some(MajorStatus::Psn) => Status::Psn,
            Some(MajorStatus::Tox) => Status::Tox,
        }
    }

    #[inline]
    pub(crate) fn push_event(&mut self, ids: [i32; EVENT_ID_DIM], feats: [f32; EVENT_FEAT_DIM]) {
        self.event_head = self.event_head.wrapping_sub(1) & (EVENT_HISTORY_LEN - 1);
        self.event_ids[self.event_head] = ids;
        self.event_feats[self.event_head] = feats;
        self.event_turns[self.event_head] = self.turn;
        if self.event_len < EVENT_HISTORY_LEN {
            self.event_len += 1;
        }
    }

    /// Compute how many opposing active `Pressure` Pokémon add extra PP cost to `move_idx`.
    #[inline]
    fn compute_pressure_hits(
        &self,
        opp_rs: usize,
        move_idx: usize,
        targets: Option<&[TargetRef]>,
        dex: &Dex,
    ) -> u8 {
        let md = &dex.moves[move_idx];
        if !md.triggers_pressure {
            return 0;
        }
        let is_must_pressure = matches!(
            md.id.as_str(),
            "spikes" | "stealthrock" | "toxicspikes" | "imprison" | "snatch"
        );
        let active_cap = (self.active_slots as usize).clamp(1, 2);
        if is_must_pressure || targets.is_none_or(|ts| ts.is_empty()) {
            let mut hits = 0u8;
            for sl in 0..active_cap {
                if let Some(oid) = self.sides[opp_rs].active_mon_ids[sl] {
                    let om = &self.sides[opp_rs].mons[oid as usize];
                    if !om.fainted && om.ability_id(dex) == "pressure" {
                        hits = hits.saturating_add(1);
                    }
                }
            }
            return hits;
        }
        let mut hits = 0u8;
        if let Some(ts) = targets {
            for t in ts {
                if self.rel_side(t.side) == opp_rs {
                    let sl = t.slot.as_usize();
                    if sl < active_cap {
                        if let Some(oid) = self.sides[opp_rs].active_mon_ids[sl] {
                            let om = &self.sides[opp_rs].mons[oid as usize];
                            if !om.fainted && om.ability_id(dex) == "pressure" {
                                hits = hits.saturating_add(1);
                            }
                        }
                    }
                }
            }
        }
        hits
    }

    fn populate_preview_side(
        side: &mut TrackedSide,
        list: &[PreviewMon],
        dex: &Dex,
        is_own: bool,
        revealed_at_preview: bool,
        pp_ruleset: PpRuleset,
        pp_policy: PpTrackingPolicy,
    ) {
        side.team_len = list.len().min(6);
        for (i, pm) in list.iter().take(6).enumerate() {
            let mon = &mut side.mons[i];
            mon.mon_id = pm.mon_id.as_u8();
            mon.species_idx = dex.species_idx(&pm.species);
            mon.level = pm.level;
            mon.revealed = revealed_at_preview;
            mon.tera_type = pm.tera_type.map(type_from_pkai);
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
                mon.ability_idx = dex.ability_idx(ab);
                mon.base_ability_idx = mon.ability_idx;
            }
            if let Some(it) = &pm.item {
                mon.item_idx = dex.item_idx(it);
            }
            if let Some(mvs) = &pm.moves {
                for (j, mid) in mvs.iter().take(4).enumerate() {
                    let midx = dex.move_idx(mid);
                    let pp_state = if !is_own && pp_policy == PpTrackingPolicy::ProtocolOnly {
                        PpKnowledge::Unknown
                    } else if let Some(explicit_max) = pm
                        .move_max_pp
                        .as_ref()
                        .and_then(|v| v.get(j).copied())
                        .filter(|_| is_own)
                    {
                        PpKnowledge::Exact {
                            cur: explicit_max,
                            max: explicit_max,
                        }
                    } else if let Some(idx) = midx {
                        let md = &dex.moves[idx];
                        let max_pp = compute_max_pp(md, pp_ruleset);
                        if is_own || pp_ruleset == PpRuleset::ChampionsCap20 || md.no_pp_boosts {
                            PpKnowledge::Exact {
                                cur: max_pp,
                                max: max_pp,
                            }
                        } else {
                            PpKnowledge::UpperBound {
                                max_remaining: max_pp,
                                max: max_pp,
                            }
                        }
                    } else {
                        PpKnowledge::Unknown
                    };
                    mon.moves[j] = TrackedMove {
                        move_idx: midx,
                        pp_state,
                        revealed: true,
                    };
                }
            }
        }
    }

    /// Zero-allocation initialization for `EmitMode::Headless`, matching `StartBattle` +
    /// viewer-filtered `TeamPreview` bit-for-bit without constructing temporary `PreviewMon` Vecs.
    pub fn init_headless_battle(
        &mut self,
        shape: FormatShape,
        open_team_sheets: bool,
        ruleset: RulesetSpec,
        sides_pokemon: [&[crate::state::PokemonState]; 2],
        dex: &Dex,
    ) {
        self.shape = shape;
        self.active_slots = shape.active_slots;
        self.bring_size = shape.bring_size;
        self.open_team_sheets = open_team_sheets;
        self.ruleset = ruleset;
        self.phase = Phase::TeamPreview;

        let own_idx = self.viewer_side.min(1);
        let opp_idx = 1 - own_idx;
        for (rel_s, abs_s, full_info, is_own) in [
            (0usize, own_idx, true, true),
            (1usize, opp_idx, open_team_sheets, open_team_sheets),
        ] {
            let list = sides_pokemon[abs_s];
            let side = &mut self.sides[rel_s];
            side.team_len = list.len().min(6);
            for (i, p) in list.iter().take(6).enumerate() {
                let mon = &mut side.mons[i];
                mon.mon_id = p.mon_id;
                mon.species_idx = Some(dex.species[p.base_species_idx].public_species_idx);
                mon.level = p.level;
                mon.revealed = is_own;
                if full_info {
                    mon.known_stats = if rel_s == 0 { Some(p.stats) } else { None };
                    if let Some(st) = mon.known_stats {
                        mon.hp_num = st[0];
                        mon.hp_den = st[0];
                    } else {
                        mon.hp_num = 100;
                        mon.hp_den = 100;
                    }
                    mon.known_sp = if rel_s == 0 { Some(p.sp) } else { None };
                    mon.ability_idx = p.base_ability_idx;
                    mon.base_ability_idx = p.base_ability_idx;
                    mon.item_idx = p.item_idx;
                    for (j, ms) in p.moves_slice().iter().enumerate() {
                        let md = &dex.moves[ms.index()];
                        let pp_state = if rel_s == 0 {
                            PpKnowledge::Exact {
                                cur: ms.max_pp,
                                max: ms.max_pp,
                            }
                        } else if self.pp_policy == PpTrackingPolicy::ProtocolOnly {
                            PpKnowledge::Unknown
                        } else if self.ruleset.pp_ruleset == PpRuleset::ChampionsCap20
                            || md.no_pp_boosts
                        {
                            PpKnowledge::Exact {
                                cur: ms.max_pp,
                                max: ms.max_pp,
                            }
                        } else {
                            PpKnowledge::UpperBound {
                                max_remaining: ms.max_pp,
                                max: ms.max_pp,
                            }
                        };
                        mon.moves[j] = TrackedMove {
                            move_idx: Some(ms.index()),
                            pp_state,
                            revealed: true,
                        };
                    }
                } else {
                    mon.hp_num = 100;
                    mon.hp_den = 100;
                }
            }
        }
    }

    /// Zero-allocation fast request update for `EmitMode::Headless`, matching `feed(PkAIEvent::Request)`
    /// bit-for-bit without building `Vec<PkAIAction>` or cloning `SlotRequest` Vecs.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_request_fast(
        &mut self,
        turn: u16,
        phase: Phase,
        needs_action: bool,
        shape: FormatShape,
        slot_req: Option<SlotRequest>,
        legal_switch_mask: u8,
        preview_mask: [bool; PREVIEW_ACTION_DIM],
        battle_mask: [bool; BATTLE_ACTION_DIM],
        own_pokemon: &[crate::state::PokemonState],
    ) {
        self.turn = turn;
        self.phase = phase;
        self.needs_action = needs_action;
        self.shape = shape;
        self.active_slots = shape.active_slots;
        self.bring_size = shape.bring_size;
        self.slot_requests.clear();
        if let Some(sr) = slot_req {
            self.can_mega = sr.can_mega;
            self.can_tera = sr.can_tera;
            self.trapped = sr.trapped;
            self.slot_requests.push(sr);
        } else {
            self.can_mega = false;
            self.can_tera = false;
            self.trapped = false;
        }
        self.legal_switch_mask = legal_switch_mask;
        self.legal_revive_mask = 0;
        for p in own_pokemon {
            let idx = p.mon_id as usize;
            if idx < 6 {
                if p.brought {
                    self.sides[0].mons[idx].brought = true;
                }
                if self.sides[0].mons[idx].known_stats != Some(p.base_stats) {
                    self.sides[0].mons[idx].known_stats = Some(p.base_stats);
                }
                if p.is_active {
                    for (j, ms) in p.moves_slice().iter().enumerate() {
                        if j < 4 && self.sides[0].mons[idx].moves[j].move_idx == Some(ms.index()) {
                            let max_pp = self.sides[0].mons[idx].moves[j]
                                .pp_state
                                .max()
                                .max(ms.max_pp)
                                .max(ms.pp);
                            self.sides[0].mons[idx].moves[j].pp_state = PpKnowledge::Exact {
                                cur: ms.pp.min(max_pp),
                                max: max_pp,
                            };
                        }
                    }
                }
            }
        }
        self.preview_mask = preview_mask;
        self.battle_mask = battle_mask;
    }

    /// Reset all battle state in-place for `VecEngine` auto-reset (reusing `slot_requests` capacity
    /// and avoiding zeroing unused event ring buffer slots since `event_len = 0`).
    pub fn reset_headless(&mut self) {
        self.phase = Phase::TeamPreview;
        self.turn = 0;
        self.needs_action = false;
        self.can_mega = false;
        self.can_tera = false;
        self.trapped = false;
        self.slot_requests.clear();
        self.legal_switch_mask = 0;
        self.legal_revive_mask = 0;
        self.weather = Weather::None;
        self.weather_turns = 0;
        self.terrain = Terrain::None;
        self.terrain_turns = 0;
        self.trick_room = 0;
        self.gravity = 0;
        self.sides = Default::default();
        for side in &mut self.sides {
            for (m, mon) in side.mons.iter_mut().enumerate() {
                mon.mon_id = m as u8;
            }
        }
        self.preview_mask = [false; PREVIEW_ACTION_DIM];
        self.battle_mask = [false; BATTLE_ACTION_DIM];
        self.winner = None;
        self.event_head = 0;
        self.event_len = 0;
    }

    /// Zero-alloc fast event handlers for `EmitMode::Headless` (bit-exact with `Tracker::feed`).
    #[inline]
    pub fn feed_damage_fast(
        &mut self,
        abs_side: usize,
        mon_id: u8,
        hp_num: u16,
        hp_den: u16,
        crit: bool,
        effectiveness: i8,
    ) {
        let rs = self.rel_side_usize(abs_side);
        let (delta, cur_hp_f) = {
            let mon = &mut self.sides[rs].mons[mon_id as usize];
            let prev = mon.hp_frac();
            mon.hp_num = hp_num;
            mon.hp_den = hp_den;
            let cur = mon.hp_frac();
            ((prev - cur).max(0.0), cur)
        };
        self.push_event(
            [6, (rs + 1) as i32, (mon_id + 1) as i32, 0],
            [
                self.turn as f32 / 50.0,
                0.0,
                cur_hp_f,
                delta,
                0.0,
                effectiveness as f32 / 2.0,
                if crit { 1.0 } else { 0.0 },
                0.0,
            ],
        );
    }

    #[inline]
    pub fn feed_heal_fast(&mut self, abs_side: usize, mon_id: u8, hp_num: u16, hp_den: u16) {
        let rs = self.rel_side_usize(abs_side);
        let mon = &mut self.sides[rs].mons[mon_id as usize];
        mon.hp_num = hp_num;
        mon.hp_den = hp_den;
    }

    #[inline]
    pub fn feed_status_fast(&mut self, abs_side: usize, mon_id: u8, status: Status) {
        let rs = self.rel_side_usize(abs_side);
        let st_f = {
            let mon = &mut self.sides[rs].mons[mon_id as usize];
            mon.status = status;
            mon.status_turns = 0;
            mon.status as u8 as f32 / 6.0
        };
        self.push_event(
            [7, (rs + 1) as i32, (mon_id + 1) as i32, 0],
            [self.turn as f32 / 50.0, 0.0, 0.0, 0.0, st_f, 0.0, 0.0, 0.0],
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn feed_switch_fast(
        &mut self,
        abs_side: usize,
        slot: usize,
        mon_id: u8,
        preserve_species: bool,
        apparent_sp_idx: usize,
        hp_num: u16,
        hp_den: u16,
        status: Status,
        dex: &Dex,
    ) {
        let rs = self.rel_side_usize(abs_side);
        let opp_rs = 1 - rs;
        if let Some(prev) = self.sides[rs].active_mon_ids[slot] {
            if prev != mon_id {
                self.sides[rs].mons[prev as usize].clear_volatiles_on_switch_out();
                if let Some(opp_mid) = self.sides[opp_rs].active_mon_ids[0] {
                    self.sides[opp_rs].mons[opp_mid as usize].partially_trapped = false;
                }
            }
        }
        self.sides[rs].set_active(slot, Some(mon_id));
        let (prev_n, prev_d, prev_st) = {
            let mon = &self.sides[rs].mons[mon_id as usize];
            (mon.hp_num, mon.hp_den, mon.status)
        };
        self.sides[rs].pre_switch_snapshot[slot] = Some((mon_id, prev_n, prev_d, prev_st));
        let (hp_f, st_f) = {
            let mon = &mut self.sides[rs].mons[mon_id as usize];
            mon.is_active = true;
            mon.brought = true;
            mon.revealed = true;
            mon.switched_in_turn = self.turn;
            mon.active_move_actions = 0;
            mon.last_move_idx = None;
            mon.consecutive_same_move = 0;
            if !preserve_species {
                mon.species_idx = Some(dex.species[apparent_sp_idx].public_species_idx);
            }
            mon.hp_num = hp_num;
            mon.hp_den = hp_den;
            mon.status = status;
            (mon.hp_frac(), mon.status as u8 as f32 / 6.0)
        };
        self.push_event(
            [2, (rs + 1) as i32, (mon_id + 1) as i32, 0],
            [
                self.turn as f32 / 50.0,
                0.0,
                hp_f,
                0.0,
                st_f,
                0.0,
                0.0,
                slot as f32,
            ],
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn feed_move_fast(
        &mut self,
        abs_side: usize,
        mon_id: u8,
        move_idx: usize,
        spread: bool,
        failed: bool,
        free_pp: bool,
        dex: &Dex,
    ) {
        let rs = self.rel_side_usize(abs_side);
        let opp_rs = 1 - rs;
        let md = &dex.moves[move_idx];
        let pp_cost = if free_pp {
            0
        } else {
            1u8.saturating_add(self.compute_pressure_hits(opp_rs, move_idx, None, dex))
        };
        let is_own = rs == 0;
        let pp_ruleset = self.ruleset.pp_ruleset;
        let pp_policy = self.pp_policy;
        let mon = &mut self.sides[rs].mons[mon_id as usize];
        mon.glaive_rush = false;
        if md.id != "destinybond" {
            mon.destiny_bond = false;
        }
        if mon.is_active && !mon.fainted {
            mon.active_move_actions = mon.active_move_actions.saturating_add(1);
            if mon.last_move_idx == Some(move_idx) {
                mon.consecutive_same_move = mon.consecutive_same_move.saturating_add(1);
            } else {
                mon.consecutive_same_move = 1;
            }
            mon.last_move_idx = Some(move_idx);
        }
        mon.record_move_used_idx(move_idx, pp_cost, dex, is_own, pp_ruleset, pp_policy);
        if mon.is_active && !mon.fainted {
            if matches!(
                md.id.as_str(),
                "protect" | "detect" | "spikyshield" | "kingsshield" | "banefulbunker" | "endure"
            ) {
                if !failed {
                    mon.protect_counter = mon.protect_counter.saturating_add(1);
                } else {
                    mon.protect_counter = 0;
                }
            } else {
                mon.protect_counter = 0;
            }
        }
        let mv_id = md.idx as i32;
        self.push_event(
            [5, (rs + 1) as i32, (mon_id + 1) as i32, mv_id],
            [
                self.turn as f32 / 50.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                if failed { 1.0 } else { 0.0 },
                if spread { 1.0 } else { 0.0 },
            ],
        );
    }

    /// Return a Mortal-style multi-mode `ActionCandidate` snapshot.
    pub fn action_candidate(&self) -> ActionCandidate {
        ActionCandidate {
            phase: self.phase,
            turn: self.turn,
            shape: self.shape,
            gimmick_rule: self.ruleset.gimmick,
            needs_action: self.needs_action,
            slot_requests: self.slot_requests.clone(),
            legal_switch_mask: self.legal_switch_mask,
            legal_revive_mask: self.legal_revive_mask,
        }
    }

    /// Update state from one viewer-filtered `PkAIEvent` and return updated `ActionCandidate`.
    pub fn update(&mut self, event: &PkAIEvent, dex: &Dex) -> ActionCandidate {
        self.feed(event, dex);
        self.action_candidate()
    }

    /// Strict reaction validator (both Singles and Doubles `Joint` actions).
    pub fn validate_reaction(&self, action: &PkAIAction) -> Result<(), String> {
        self.action_candidate()
            .validate_action(action)
            .map_err(|e| e.to_string())
    }

    /// Feed one viewer-filtered `PkAIEvent` into the information barrier.
    pub fn feed(&mut self, event: &PkAIEvent, dex: &Dex) {
        match event {
            PkAIEvent::StartBattle {
                shape,
                open_team_sheets,
                ruleset,
                ..
            } => {
                self.shape = *shape;
                self.active_slots = shape.active_slots;
                self.bring_size = shape.bring_size;
                self.open_team_sheets = *open_team_sheets;
                self.ruleset = ruleset.clone();
            }
            PkAIEvent::TeamPreview { teams } => {
                let own_idx = self.viewer_side.min(1);
                let opp_idx = 1 - own_idx;
                let pp_ruleset = self.ruleset.pp_ruleset;
                let pp_policy = self.pp_policy;
                Self::populate_preview_side(
                    &mut self.sides[0],
                    &teams[own_idx],
                    dex,
                    true,
                    true,
                    pp_ruleset,
                    pp_policy,
                );
                Self::populate_preview_side(
                    &mut self.sides[1],
                    &teams[opp_idx],
                    dex,
                    false,
                    self.open_team_sheets,
                    pp_ruleset,
                    pp_policy,
                );
                self.phase = Phase::TeamPreview;
            }
            PkAIEvent::Request {
                turn,
                phase,
                actor,
                needs_action,
                shape,
                slot_requests,
                legal_switch_mask,
                legal_revive_mask,
                brought_mon_ids,
                legal_actions,
                own_stats,
                own_move_pp,
                ..
            } => {
                if actor.as_usize() != self.viewer_side {
                    return;
                }
                self.turn = *turn;
                self.phase = *phase;
                self.needs_action = *needs_action;
                self.shape = *shape;
                self.active_slots = shape.active_slots;
                self.bring_size = shape.bring_size;
                self.slot_requests = slot_requests.clone();
                self.legal_switch_mask = *legal_switch_mask;
                self.legal_revive_mask = *legal_revive_mask;
                self.can_mega = slot_requests.iter().any(|s| s.can_mega);
                self.can_tera = slot_requests.iter().any(|s| s.can_tera);
                self.trapped = slot_requests.first().is_some_and(|s| s.trapped);

                for &mid in brought_mon_ids {
                    self.sides[0].mons[mid.as_usize()].brought = true;
                }
                for &(mid, stats) in own_stats {
                    self.sides[0].mons[mid.as_usize()].known_stats = Some(stats);
                }
                let pp_ruleset = self.ruleset.pp_ruleset;
                for (mid, moves_pp) in own_move_pp {
                    let mon = &mut self.sides[0].mons[mid.as_usize()];
                    for (mv_id, pp) in moves_pp {
                        if let Some(midx) = dex.move_idx(mv_id) {
                            for slot in &mut mon.moves {
                                if slot.move_idx == Some(midx) {
                                    let max_pp = slot
                                        .pp_state
                                        .max()
                                        .max(compute_max_pp(&dex.moves[midx], pp_ruleset))
                                        .max(*pp);
                                    slot.pp_state = PpKnowledge::Exact {
                                        cur: (*pp).min(max_pp),
                                        max: max_pp,
                                    };
                                    break;
                                }
                            }
                        }
                    }
                }
                self.preview_mask = [false; PREVIEW_ACTION_DIM];
                self.battle_mask = [false; BATTLE_ACTION_DIM];
                if !legal_actions.is_empty() {
                    for act in legal_actions {
                        match act {
                            PkAIAction::TeamSelect { order } => {
                                let raw: Vec<u8> = order.iter().map(|m| m.as_u8()).collect();
                                if let Some(idx) = singles_63::order_to_preview_index(&raw) {
                                    self.preview_mask[idx] = true;
                                }
                            }
                            other => {
                                if let Some(idx) =
                                    singles_63::encode_battle_action(other, self.ruleset.gimmick)
                                {
                                    if idx < BATTLE_ACTION_DIM {
                                        self.battle_mask[idx] = true;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Derive bitmasks directly from ActionCandidate when `legal_actions` is omitted
                    if self.phase == Phase::TeamPreview && self.needs_action {
                        let n = self.sides[0].team_len as u8;
                        for (idx, slot) in self.preview_mask.iter_mut().enumerate() {
                            if let Some([a, b, c]) = singles_63::preview_index_to_order(idx) {
                                if a < n && b < n && c < n {
                                    *slot = true;
                                }
                            }
                        }
                    }
                    if self.phase != Phase::TeamPreview {
                        let bits = self.action_candidate().singles_63_battle_mask_bits();
                        for (idx, slot) in self.battle_mask.iter_mut().enumerate() {
                            *slot = ((bits >> idx) & 1) != 0;
                        }
                    }
                }
            }
            PkAIEvent::Choice { .. } => {
                // Recorded for offline RL / replay loaders; does not alter public state
            }
            PkAIEvent::Turn { turn } => {
                self.turn = *turn;
                // Turn 1 starts immediately after lead switch-in (no residual has ticked yet!).
                // On Turn > 1, tick down active timers conservatively (clamped at 1 so extended
                // Heat Rock / Light Clay / Terrain Extender / 4-turn Taunt NEVER false-expire
                // before an explicit expiry event arrives!).
                if *turn > 1 {
                    if self.weather != Weather::None && self.weather_turns > 0 {
                        self.weather_turns = self.weather_turns.saturating_sub(1).max(1);
                    }
                    if self.terrain != Terrain::None && self.terrain_turns > 0 {
                        self.terrain_turns = self.terrain_turns.saturating_sub(1).max(1);
                    }
                    if self.trick_room > 0 {
                        self.trick_room = self.trick_room.saturating_sub(1).max(1);
                    }
                    if self.gravity > 0 {
                        self.gravity = self.gravity.saturating_sub(1).max(1);
                    }
                    for side in &mut self.sides {
                        if side.reflect > 0 {
                            side.reflect = side.reflect.saturating_sub(1).max(1);
                        }
                        if side.light_screen > 0 {
                            side.light_screen = side.light_screen.saturating_sub(1).max(1);
                        }
                        if side.aurora_veil > 0 {
                            side.aurora_veil = side.aurora_veil.saturating_sub(1).max(1);
                        }
                        if side.tailwind > 0 {
                            side.tailwind = side.tailwind.saturating_sub(1).max(1);
                        }
                        if side.safeguard > 0 {
                            side.safeguard = side.safeguard.saturating_sub(1).max(1);
                        }
                        // Wish ticks 2 -> 1 at turn start; 1 -> 0 arrives via explicit SlotCondition("wish", false)
                        if side.wish_turns > 1 {
                            side.wish_turns -= 1;
                        }
                        for mid in side.active_mon_ids.into_iter().flatten() {
                            let m = &mut side.mons[mid as usize];
                            if m.taunt_turns > 0 {
                                m.taunt_turns = m.taunt_turns.saturating_sub(1).max(1);
                            }
                        }
                    }
                }
                self.push_event(
                    [1, 0, 0, 0],
                    [*turn as f32 / 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                );
            }
            PkAIEvent::Switch {
                side,
                slot,
                mon_id,
                disguised_as,
                species,
                hp_num,
                hp_den,
                status,
                ..
            } => {
                let rs = self.rel_side(*side);
                let opp_rs = 1 - rs;
                let sl = slot.as_usize();
                let mid_u8 = mon_id.as_u8();
                if let Some(prev) = self.sides[rs].active_mon_ids[sl] {
                    if prev != mid_u8 {
                        self.sides[rs].mons[prev as usize].clear_volatiles_on_switch_out();
                        // Switching out releases partially trapped opposing active mon
                        if let Some(opp_mid) = self.sides[opp_rs].active_mon_ids[0] {
                            self.sides[opp_rs].mons[opp_mid as usize].partially_trapped = false;
                        }
                    }
                }
                self.sides[rs].set_active(sl, Some(mid_u8));
                let (prev_n, prev_d, prev_st) = {
                    let mon = &self.sides[rs].mons[mon_id.as_usize()];
                    (mon.hp_num, mon.hp_den, mon.status)
                };
                self.sides[rs].pre_switch_snapshot[sl] = Some((mid_u8, prev_n, prev_d, prev_st));
                let (hp_f, st_f) = {
                    let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                    mon.is_active = true;
                    mon.brought = true;
                    mon.revealed = true;
                    mon.switched_in_turn = self.turn;
                    mon.active_move_actions = 0;
                    mon.last_move_idx = None;
                    mon.consecutive_same_move = 0;
                    // For own-side Illusion switch (`disguised_as.is_some()`), `species` carries the
                    // public disguise species; preserve the true species already known from TeamPreview.
                    if disguised_as.is_none() {
                        let pub_sp = match species.as_str() {
                            "greninjabond" => "greninja",
                            "rockruffdusk" => "rockruff",
                            other => other,
                        };
                        mon.species_idx = dex.species_idx(pub_sp);
                    }
                    mon.hp_num = *hp_num;
                    mon.hp_den = *hp_den;
                    mon.status = Self::from_major_status(*status);
                    (mon.hp_frac(), mon.status as u8 as f32 / 6.0)
                };
                self.push_event(
                    [2, (rs + 1) as i32, (mid_u8 + 1) as i32, 0],
                    [
                        self.turn as f32 / 50.0,
                        0.0,
                        hp_f,
                        0.0,
                        st_f,
                        0.0,
                        0.0,
                        sl as f32,
                    ],
                );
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
                let sl = slot.as_usize();
                let mid_u8 = true_mon_id.as_u8();
                let mut transferred = (self.turn, 0u8, None, 0u8);
                if let Some(fake_id) = self.sides[rs].active_mon_ids[sl] {
                    if fake_id != mid_u8 {
                        let fake = &mut self.sides[rs].mons[fake_id as usize];
                        transferred = (
                            fake.switched_in_turn,
                            fake.active_move_actions,
                            fake.last_move_idx,
                            fake.consecutive_same_move,
                        );
                        fake.switched_in_turn = 0;
                        fake.active_move_actions = 0;
                        fake.last_move_idx = None;
                        fake.consecutive_same_move = 0;
                        fake.is_active = false;
                        if let Some((snap_id, snap_n, snap_d, snap_st)) =
                            self.sides[rs].pre_switch_snapshot[sl].take()
                        {
                            if snap_id == fake_id {
                                fake.hp_num = snap_n;
                                fake.hp_den = snap_d;
                                fake.status = snap_st;
                            }
                        }
                    }
                }
                self.sides[rs].set_active(sl, Some(mid_u8));
                let mon = &mut self.sides[rs].mons[true_mon_id.as_usize()];
                mon.is_active = true;
                mon.brought = true;
                mon.revealed = true;
                mon.switched_in_turn = transferred.0;
                mon.active_move_actions = transferred.1;
                mon.last_move_idx = transferred.2;
                mon.consecutive_same_move = transferred.3;
                mon.species_idx = dex.species_idx(species);
                mon.hp_num = *hp_num;
                mon.hp_den = *hp_den;
                mon.status = Self::from_major_status(*status);
            }
            PkAIEvent::SwapPositions {
                side,
                slot_a,
                slot_b,
            } => {
                let rs = self.rel_side(*side);
                self.sides[rs]
                    .active_mon_ids
                    .swap(slot_a.as_usize(), slot_b.as_usize());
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
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.is_mega = true;
                mon.species_idx = dex.species_idx(new_species);
                mon.types_override = None;
                mon.types_override_has_second = false;
                mon.item_idx = dex.item_idx(item);
                if let Some(sp_i) = mon.species_idx {
                    if let Some(ab) = dex.species[sp_i].abilities.first() {
                        mon.ability_idx = dex.ability_idx(ab);
                        mon.base_ability_idx = mon.ability_idx;
                    }
                }
                self.push_event(
                    [3, (rs + 1) as i32, (mon_id.as_u8() + 1) as i32, 0],
                    [self.turn as f32 / 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                );
            }
            PkAIEvent::Terastallize {
                side,
                mon_id,
                tera_type,
                ..
            } => {
                let rs = self.rel_side(*side);
                self.sides[rs].tera_used = true;
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.terastallized = true;
                mon.tera_type = Some(type_from_pkai(*tera_type));
                self.push_event(
                    [4, (rs + 1) as i32, (mon_id.as_u8() + 1) as i32, 0],
                    [self.turn as f32 / 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                );
            }
            PkAIEvent::Dynamax { .. } => {}
            PkAIEvent::FormeChange {
                side,
                mon_id,
                new_species,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.species_idx = dex.species_idx(new_species);
                mon.types_override = None;
                mon.types_override_has_second = false;
            }
            PkAIEvent::TypeChange {
                side,
                mon_id,
                types,
                added,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                if !added {
                    if let Some(first) = types.first() {
                        let t0 = TypeId::from_name(&format!("{first:?}"));
                        if let Some(second) = types.get(1) {
                            mon.types_override =
                                Some([t0, TypeId::from_name(&format!("{second:?}"))]);
                            mon.types_override_has_second = true;
                        } else {
                            mon.types_override = Some([t0, t0]);
                            mon.types_override_has_second = false;
                        }
                    }
                }
            }
            PkAIEvent::AbilityChange {
                side,
                mon_id,
                ability,
                old_ability,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                if mon.base_ability_idx.is_none() {
                    if let Some(old) = old_ability {
                        mon.base_ability_idx = dex.ability_idx(old);
                    }
                }
                mon.ability_idx = dex.ability_idx(ability);
            }
            PkAIEvent::MoveSetChange {
                side,
                mon_id,
                moves,
                ..
            } => {
                let rs = self.rel_side(*side);
                let is_own = rs == 0;
                let infer_pp = is_own || self.pp_policy == PpTrackingPolicy::RulesetAware;
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.moves = Default::default();
                for (j, (mid, pp)) in moves.iter().take(4).enumerate() {
                    let midx = dex.move_idx(mid);
                    let pp_state = if infer_pp {
                        PpKnowledge::Exact {
                            cur: *pp,
                            max: (*pp).max(5),
                        }
                    } else {
                        PpKnowledge::Unknown
                    };
                    mon.moves[j] = TrackedMove {
                        move_idx: midx,
                        pp_state,
                        revealed: true,
                    };
                }
            }
            PkAIEvent::Move {
                side,
                mon_id,
                move_id,
                targets,
                spread,
                failed,
                free_pp,
                ..
            } => {
                let rs = self.rel_side(*side);
                let opp_rs = 1 - rs;
                let cur_midx = dex.move_idx(move_id);
                let pp_cost = if *free_pp {
                    0
                } else if let Some(m_idx) = cur_midx {
                    1u8.saturating_add(self.compute_pressure_hits(
                        opp_rs,
                        m_idx,
                        Some(targets.as_slice()),
                        dex,
                    ))
                } else {
                    1
                };
                let is_own = rs == 0;
                let pp_ruleset = self.ruleset.pp_ruleset;
                let pp_policy = self.pp_policy;
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.glaive_rush = false;
                if move_id != "destinybond" {
                    mon.destiny_bond = false;
                }
                if mon.is_active && !mon.fainted {
                    mon.active_move_actions = mon.active_move_actions.saturating_add(1);
                    if cur_midx.is_some() && mon.last_move_idx == cur_midx {
                        mon.consecutive_same_move = mon.consecutive_same_move.saturating_add(1);
                    } else {
                        mon.consecutive_same_move = u8::from(cur_midx.is_some());
                    }
                    mon.last_move_idx = cur_midx;
                }
                if let Some(m_idx) = cur_midx {
                    mon.record_move_used_idx(m_idx, pp_cost, dex, is_own, pp_ruleset, pp_policy);
                }
                if mon.is_active && !mon.fainted {
                    if matches!(
                        move_id.as_str(),
                        "protect"
                            | "detect"
                            | "spikyshield"
                            | "kingsshield"
                            | "banefulbunker"
                            | "endure"
                    ) {
                        if !failed {
                            mon.protect_counter = mon.protect_counter.saturating_add(1);
                        } else {
                            mon.protect_counter = 0;
                        }
                    } else {
                        mon.protect_counter = 0;
                    }
                }
                let mv_id = cur_midx.map(|i| dex.moves[i].idx as i32).unwrap_or(0);
                self.push_event(
                    [5, (rs + 1) as i32, (mon_id.as_u8() + 1) as i32, mv_id],
                    [
                        self.turn as f32 / 50.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        if *failed { 1.0 } else { 0.0 },
                        if *spread { 1.0 } else { 0.0 },
                    ],
                );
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
                    let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                    let prev = mon.hp_frac();
                    mon.hp_num = *hp_num;
                    mon.hp_den = *hp_den;
                    let cur = mon.hp_frac();
                    ((prev - cur).max(0.0), cur)
                };
                self.push_event(
                    [6, (rs + 1) as i32, (mon_id.as_u8() + 1) as i32, 0],
                    [
                        self.turn as f32 / 50.0,
                        0.0,
                        cur_hp_f,
                        delta,
                        0.0,
                        *effectiveness as f32 / 2.0,
                        if *crit { 1.0 } else { 0.0 },
                        0.0,
                    ],
                );
            }
            PkAIEvent::Heal {
                side,
                mon_id,
                hp_num,
                hp_den,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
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
                    let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                    mon.status = Self::from_major_status(Some(*status));
                    mon.status_turns = 0;
                    mon.status as u8 as f32 / 6.0
                };
                self.push_event(
                    [7, (rs + 1) as i32, (mon_id.as_u8() + 1) as i32, 0],
                    [self.turn as f32 / 50.0, 0.0, 0.0, 0.0, st_f, 0.0, 0.0, 0.0],
                );
            }
            PkAIEvent::CureStatus { side, mon_id, .. } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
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
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.glaive_rush = false;
                mon.destiny_bond = false;
                if mon.is_active && !mon.fainted {
                    mon.active_move_actions = mon.active_move_actions.saturating_add(1);
                }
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
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                let i = stat.index();
                mon.boosts[i] = (mon.boosts[i] + delta.as_i8()).clamp(-6, 6);
            }
            PkAIEvent::SetBoosts {
                side,
                mon_id,
                boosts,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mut arr = [0i8; 7];
                for (i, b) in boosts.iter().enumerate() {
                    arr[i] = b.as_i8();
                }
                self.sides[rs].mons[mon_id.as_usize()].boosts = arr;
            }
            PkAIEvent::Weather { weather, .. } => {
                self.weather = Weather::from_id(weather.as_str());
                self.weather_turns = if self.weather == Weather::None { 0 } else { 5 };
            }
            PkAIEvent::Terrain { terrain, .. } => {
                self.terrain = Terrain::from_id(terrain.as_str());
                self.terrain_turns = if self.terrain == Terrain::None { 0 } else { 5 };
            }
            PkAIEvent::FieldEffect { effect, active, .. } => match effect.as_str() {
                "trickroom" => self.trick_room = if *active { 5 } else { 0 },
                "gravity" => self.gravity = if *active { 5 } else { 0 },
                _ => {}
            },
            PkAIEvent::SideCondition {
                side,
                condition,
                layers,
                ..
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
                    "safeguard" => sd.safeguard = if *layers > 0 { 5 } else { 0 },
                    _ => {}
                }
            }
            PkAIEvent::SlotCondition {
                side,
                condition,
                active,
                ..
            } => {
                let rs = self.rel_side(*side);
                let sd = &mut self.sides[rs];
                match condition.as_str() {
                    "wish" => sd.wish_turns = if *active { 2 } else { 0 },
                    "healingwish" => sd.healing_wish = *active,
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
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                match volatile.as_str() {
                    "substitute" => mon.substitute = *active,
                    "taunt" => mon.taunt_turns = if *active { 3 } else { 0 },
                    "leechseed" => mon.leech_seed = *active,
                    "flashfire" => mon.flash_fire_boost = *active,
                    "confusion" => mon.confusion = *active,
                    "encore" => mon.encore = *active,
                    "disable" => mon.disable = *active,
                    "throatchop" => mon.throat_chop = *active,
                    "healblock" => mon.heal_block = *active,
                    "yawn" => mon.yawn = *active,
                    "perish3" => mon.perish_turns = if *active { 3 } else { 0 },
                    "perish2" => mon.perish_turns = if *active { 2 } else { 0 },
                    "perish1" => mon.perish_turns = if *active { 1 } else { 0 },
                    "perish0" | "perishsong" => mon.perish_turns = 0,
                    "curse" => mon.cursed = *active,
                    "saltcure" => mon.salt_cure = *active,
                    "partiallytrapped" => mon.partially_trapped = *active,
                    "focusenergy" => mon.focus_energy = *active,
                    "glaiverush" => mon.glaive_rush = *active,
                    "destinybond" => mon.destiny_bond = *active,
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
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.ability_idx = dex.ability_idx(ability);
                if mon.base_ability_idx.is_none() {
                    mon.base_ability_idx = mon.ability_idx;
                }
            }
            PkAIEvent::RevealItem {
                side,
                mon_id,
                item,
                state,
                ..
            } => {
                let rs = self.rel_side(*side);
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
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
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                if let Some(target_idx) = dex.move_idx(move_id) {
                    for m in &mut mon.moves {
                        if m.move_idx == Some(target_idx) {
                            m.pp_state.apply_delta(*delta);
                            break;
                        }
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
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.fainted = false;
                mon.hp_num = *hp_num;
                mon.hp_den = *hp_den;
            }
            PkAIEvent::Faint { side, slot, mon_id } => {
                let rs = self.rel_side(*side);
                let opp_rs = 1 - rs;
                let sl = slot.as_usize();
                let mid_u8 = mon_id.as_u8();
                let mon = &mut self.sides[rs].mons[mon_id.as_usize()];
                mon.fainted = true;
                mon.clear_volatiles_on_switch_out();
                mon.hp_num = 0;
                mon.status = Status::None;
                mon.status_turns = 0;
                if self.sides[rs].active_mon_ids[sl] == Some(mid_u8) {
                    self.sides[rs].set_active(sl, None);
                }
                if let Some(opp_mid) = self.sides[opp_rs].active_mon_ids[0] {
                    self.sides[opp_rs].mons[opp_mid as usize].partially_trapped = false;
                }
                self.push_event(
                    [8, (rs + 1) as i32, (mid_u8 + 1) as i32, 0],
                    [
                        self.turn as f32 / 50.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        sl as f32,
                    ],
                );
            }
            PkAIEvent::EndBattle { winner, .. } => {
                self.phase = Phase::Terminal;
                self.winner = winner.map(|s| s.as_u8());
                self.needs_action = false;
            }
            PkAIEvent::Miss { .. } | PkAIEvent::Immune { .. } | PkAIEvent::Activate { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::encode::encode_tracker;
    use crate::pkai::{
        Gender, MonId, PkAIEvent, PreviewMon, RulesetSpec, Side, Slot, TargetRef, Viewer,
    };

    fn load_test_dex() -> Dex {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("pokax/data/formats/gen9championsbssregmd.json");
        let raw = std::fs::read_to_string(&p).expect("read bundled champions dex");
        Dex::from_json(&raw).expect("load bundled champions dex")
    }

    fn start_event(ruleset: RulesetSpec, shape: FormatShape, ots: bool) -> PkAIEvent {
        PkAIEvent::StartBattle {
            pkai_version: crate::pkai::PKAI_VERSION.to_string(),
            format_id: "gen9championsbssregmd".to_string(),
            game_type: shape.game_type(),
            shape,
            open_team_sheets: ots,
            ruleset,
            viewer: Viewer::P1,
            seed: None,
        }
    }

    fn preview_event() -> PkAIEvent {
        let mut p1 =
            PreviewMon::public(MonId::new(0).unwrap(), "corviknight", 50, Gender::default());
        p1.ability = Some("pressure".to_string());
        p1.moves = Some(vec!["roost".to_string(), "spite".to_string()]);
        let p2 = PreviewMon::public(MonId::new(0).unwrap(), "clefable", 50, Gender::default());
        PkAIEvent::TeamPreview {
            teams: [vec![p1], vec![p2]],
        }
    }

    fn switch_in(side: Side, slot: Slot, mon_id: u8, species: &str) -> PkAIEvent {
        PkAIEvent::Switch {
            side,
            slot,
            mon_id: MonId::new(mon_id).unwrap(),
            disguised_as: None,
            species: species.to_string(),
            hp_num: 100,
            hp_den: 100,
            status: None,
            reason: "switch".to_string(),
        }
    }

    #[test]
    fn tracker_champions_exact_pp_pressure_free_pp_and_depletion_encoding() {
        let dex = load_test_dex();
        let mut tracker = Tracker::new(0);
        tracker.feed(
            &start_event(
                RulesetSpec::champions_reg_md(),
                FormatShape::SINGLES_63,
                false,
            ),
            &dex,
        );
        tracker.feed(&preview_event(), &dex);
        tracker.feed(&switch_in(Side::P1, Slot::A, 0, "corviknight"), &dex);
        tracker.feed(&switch_in(Side::P2, Slot::A, 0, "clefable"), &dex);

        // Opponent uses Moonblast (base PP 15 -> ChampionsCap20 max PP = (15/5 + 1) * 4 = 16)
        // into P1 Corviknight (Pressure): costs 2 PP -> Exact(14, 16)
        tracker.feed(
            &PkAIEvent::Move {
                side: Side::P2,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                move_id: "moonblast".to_string(),
                targets: vec![TargetRef {
                    side: Side::P1,
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
                free_pp: false,
            },
            &dex,
        );
        assert_eq!(
            tracker.sides[1].mons[0].moves[0].pp_state,
            PpKnowledge::Exact { cur: 14, max: 16 }
        );

        // free_pp = true (e.g. lockedmove / Sleep Talk) consumes 0 PP even into Pressure!
        tracker.feed(
            &PkAIEvent::Move {
                side: Side::P2,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                move_id: "moonblast".to_string(),
                targets: vec![TargetRef {
                    side: Side::P1,
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
                free_pp: true,
            },
            &dex,
        );
        assert_eq!(
            tracker.sides[1].mons[0].moves[0].pp_state,
            PpKnowledge::Exact { cur: 14, max: 16 }
        );

        // Grudge / Spite depletion drops PP to 0 -> orthogonally encoded vs Unknown slot 1!
        tracker.feed(
            &PkAIEvent::PpChange {
                side: Side::P2,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                move_id: "moonblast".to_string(),
                delta: -127,
            },
            &dex,
        );
        assert_eq!(
            tracker.sides[1].mons[0].moves[0].pp_state,
            PpKnowledge::Exact { cur: 0, max: 16 }
        );

        let obs = encode_tracker(&tracker, &dex);
        let depleted = obs.move_entities[1][0][0];
        let unknown = obs.move_entities[1][0][1];
        assert_eq!(depleted[0], 1.0); // move_revealed
        assert_eq!(depleted[1], 0.0); // pp_ratio
        assert_eq!(depleted[12], 1.0); // pp_is_exact
        assert_eq!(depleted[13], 0.0); // pp_is_upper_bound
        assert_eq!(depleted[14], 1.0); // pp_is_zero (orthogonally separated from Unknown!)
        assert_eq!(unknown[0], 0.0);
        assert_eq!(unknown[12], 0.0);
        assert_eq!(unknown[13], 0.0);
        assert_eq!(unknown[14], 0.0);
    }

    #[test]
    fn tracker_standard_ruleset_uses_upper_bound_and_protocol_only_keeps_unknown() {
        let dex = load_test_dex();
        let mut std_ruleset = RulesetSpec::champions_reg_md();
        std_ruleset.pp_ruleset = PpRuleset::Standard;

        // Standard ruleset -> Moonblast (base 15 -> 15 * 8 / 5 = 24) tracked as UpperBound
        let mut t_std = Tracker::new(0);
        t_std.feed(
            &start_event(std_ruleset.clone(), FormatShape::SINGLES_63, false),
            &dex,
        );
        t_std.feed(&preview_event(), &dex);
        t_std.feed(&switch_in(Side::P1, Slot::A, 0, "corviknight"), &dex);
        t_std.feed(&switch_in(Side::P2, Slot::A, 0, "clefable"), &dex);
        t_std.feed(
            &PkAIEvent::Move {
                side: Side::P2,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                move_id: "moonblast".to_string(),
                targets: vec![TargetRef {
                    side: Side::P1,
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
                free_pp: false,
            },
            &dex,
        );
        assert_eq!(
            t_std.sides[1].mons[0].moves[0].pp_state,
            PpKnowledge::UpperBound {
                max_remaining: 22,
                max: 24,
            }
        );
        let obs_std = encode_tracker(&t_std, &dex);
        assert_eq!(obs_std.move_entities[1][0][0][12], 0.0); // not exact
        assert_eq!(obs_std.move_entities[1][0][0][13], 1.0); // upper bound
        assert_eq!(obs_std.move_entities[1][0][0][14], 0.0); // not zero

        // ProtocolOnly policy -> opponent move is revealed but PP stays Unknown
        let mut t_proto = Tracker::with_policy(0, PpTrackingPolicy::ProtocolOnly);
        t_proto.feed(
            &start_event(
                RulesetSpec::champions_reg_md(),
                FormatShape::SINGLES_63,
                false,
            ),
            &dex,
        );
        t_proto.feed(&preview_event(), &dex);
        t_proto.feed(&switch_in(Side::P1, Slot::A, 0, "corviknight"), &dex);
        t_proto.feed(&switch_in(Side::P2, Slot::A, 0, "clefable"), &dex);
        t_proto.feed(
            &PkAIEvent::Move {
                side: Side::P2,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                move_id: "moonblast".to_string(),
                targets: vec![TargetRef {
                    side: Side::P1,
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
                free_pp: false,
            },
            &dex,
        );
        assert!(t_proto.sides[1].mons[0].moves[0].revealed);
        assert_eq!(
            t_proto.sides[1].mons[0].moves[0].pp_state,
            PpKnowledge::Unknown
        );
        // Own side still exact from preview!
        assert!(t_proto.sides[0].mons[0].moves[0].pp_state.is_exact());
        let obs_proto = encode_tracker(&t_proto, &dex);
        assert_eq!(obs_proto.move_entities[1][0][0][0], 1.0); // move revealed
        assert_eq!(obs_proto.move_entities[1][0][0][1], 0.0); // ratio 0
        assert_eq!(obs_proto.move_entities[1][0][0][12], 0.0); // not exact
        assert_eq!(obs_proto.move_entities[1][0][0][13], 0.0); // not upper_bound
        assert_eq!(obs_proto.move_entities[1][0][0][14], 0.0); // not depleted
    }

    #[test]
    fn tracker_doubles_dual_pressure_deducts_three_pp() {
        let dex = load_test_dex();
        let mut tracker = Tracker::new(0);
        tracker.feed(
            &start_event(
                RulesetSpec::champions_reg_md(),
                FormatShape::DOUBLES_64,
                false,
            ),
            &dex,
        );
        let mut p1a =
            PreviewMon::public(MonId::new(0).unwrap(), "corviknight", 50, Gender::default());
        p1a.ability = Some("pressure".to_string());
        let mut p1b = PreviewMon::public(MonId::new(1).unwrap(), "weavile", 50, Gender::default());
        p1b.ability = Some("pressure".to_string());
        let p2a = PreviewMon::public(MonId::new(0).unwrap(), "clefable", 50, Gender::default());
        tracker.feed(
            &PkAIEvent::TeamPreview {
                teams: [vec![p1a, p1b], vec![p2a]],
            },
            &dex,
        );
        tracker.feed(&switch_in(Side::P1, Slot::A, 0, "corviknight"), &dex);
        tracker.feed(&switch_in(Side::P1, Slot::B, 1, "weavile"), &dex);
        tracker.feed(&switch_in(Side::P2, Slot::A, 0, "clefable"), &dex);

        // Spread Dazzling Gleam (base PP 10 -> ChampionsCap20 max PP = 12) hitting BOTH Pressure slots: costs 1 + 2 = 3 PP!
        tracker.feed(
            &PkAIEvent::Move {
                side: Side::P2,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                move_id: "dazzlinggleam".to_string(),
                targets: vec![
                    TargetRef {
                        side: Side::P1,
                        slot: Slot::A,
                    },
                    TargetRef {
                        side: Side::P1,
                        slot: Slot::B,
                    },
                ],
                spread: true,
                failed: false,
                free_pp: false,
            },
            &dex,
        );
        assert_eq!(
            tracker.sides[1].mons[0].moves[0].pp_state,
            PpKnowledge::Exact { cur: 9, max: 12 }
        );
    }
}
