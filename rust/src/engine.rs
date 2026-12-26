//! Core 6-choose-3 Singles (and future 6-choose-4 Doubles-ready) battle engine.
//! Emits canonical viewer-isolated `PkAIEvent`s and matches Pokémon Showdown integer
//! arithmetic and RNG draw ordering.

use std::sync::Arc;

use crate::dex::{Dex, MoveCategory, MoveData, MultiHit, TeamSet, TypeId};
use crate::pkai::{
    decode_singles_battle_action, filter_event_for_viewer, pkai_to_showdown_choice,
    preview_index_to_order, GimmickChoice, ItemState, Phase, PkAIAction, PkAIEvent, SlotRequest,
    TargetRef, Viewer, ACT_MEGA_MOVE_BASE, ACT_MOVE_BASE, ACT_NOOP, ACT_STRUGGLE, ACT_SWITCH_BASE,
    BATTLE_ACTION_DIM, PKAI_VERSION, PREVIEW_ACTION_DIM,
};
use crate::rng::Rng;
use crate::ruleset::{RulesetConfig, StatusRuleset};
use crate::state::{compute_stats, BattleState, FieldState, PokemonState, SideState, Status, Terrain, Weather};
use crate::tracker::Tracker;

/// Exact Showdown 4096-scale pokeround (`Battle.modify`).
#[inline]
pub fn poke_round_4096(value: u32, modifier_4096: u32) -> u32 {
    ((value as u64 * modifier_4096 as u64 + 2047) / 4096) as u32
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
    Switch { to_mon: u8 },
    MegaEvo { mon_id: u8, target_species_idx: usize },
    Move { move_slot: Option<u8>, is_struggle: bool },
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
            for (i, s) in side_sets.iter().take(config.shape.team_size as usize).enumerate() {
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
        let viewers = [Viewer::P1, Viewer::P2, Viewer::Spectator, Viewer::Omniscient];
        for (vi, v) in viewers.iter().enumerate() {
            let filtered = filter_event_for_viewer(&ev, *v);
            self.emit_to(vi, filtered);
        }
    }

    fn emit_initial_events(&mut self) {
        let viewers = [Viewer::P1, Viewer::P2, Viewer::Spectator, Viewer::Omniscient];
        let seed_opt = self.rng.showdown_seed();
        for (vi, &viewer) in viewers.iter().enumerate() {
            let start_ev = PkAIEvent::StartBattle {
                pkai_version: PKAI_VERSION.to_string(),
                format_id: self.config.format_id.clone(),
                game_type: if self.config.shape.is_singles() {
                    "singles".to_string()
                } else {
                    "doubles".to_string()
                },
                active_slots: self.config.shape.active_slots,
                team_size: self.config.shape.team_size,
                bring_size: self.config.shape.bring_size,
                open_team_sheets: self.config.open_team_sheets,
                ruleset: self.config.to_spec(),
                viewer,
                seed: if viewer == Viewer::Omniscient { seed_opt.clone() } else { None },
            };
            self.emit_to(vi, start_ev);

            let own_side = viewer.side_index().unwrap_or(0);
            let opp_side = 1 - own_side;
            let show_own = viewer == Viewer::Omniscient || viewer.side_index().is_some();
            let show_opp = viewer == Viewer::Omniscient || self.config.open_team_sheets;
            let own_team = self.state.sides[own_side]
                .pokemon
                .iter()
                .map(|p| p.to_preview_mon(&self.dex, show_own))
                .collect();
            let opp_team = self.state.sides[opp_side]
                .pokemon
                .iter()
                .map(|p| p.to_preview_mon(&self.dex, show_opp))
                .collect();
            self.emit_to(
                vi,
                PkAIEvent::TeamPreview {
                    own_side: own_side as u8,
                    own_team,
                    opp_team,
                },
            );
        }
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
        for idx in 0..PREVIEW_ACTION_DIM {
            if let Some([a, b, c]) = preview_index_to_order(idx) {
                if a < n && b < n && c < n {
                    mask[idx] = true;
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
        let can_mega = active
            .can_mega_evolve(&self.dex, self.state.sides[side].mega_used, &self.config)
            .is_some();
        let has_av = active.item_id(&self.dex) == "assaultvest";
        let taunted = active.taunt_turns > 0;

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
            let md = &self.dex.moves[ms.move_idx];
            if md.category == MoveCategory::Status && (has_av || taunted) {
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
        if active.item_id(&self.dex) == "shedshell" || active.has_type(TypeId::Ghost) {
            return false;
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
                        order: ord.to_vec(),
                    });
                }
            }
            return out;
        }
        let mask = self.legal_battle_mask(side);
        for (idx, &ok) in mask.iter().enumerate() {
            if ok {
                if let Some(act) = decode_singles_battle_action(idx) {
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
            let active_mon_ids: Vec<u8> = self.state.sides[side]
                .active
                .iter()
                .filter_map(|x| *x)
                .collect();
            let brought_mon_ids: Vec<u8> = self.state.sides[side]
                .pokemon
                .iter()
                .filter(|p| p.brought)
                .map(|p| p.mon_id)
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
            let can_mega = self.state.sides[side]
                .active_mon(0)
                .and_then(|p| p.can_mega_evolve(&self.dex, self.state.sides[side].mega_used, &self.config))
                .is_some();
            let slot_requests = if self.state.phase == Phase::TeamPreview {
                Vec::new()
            } else {
                vec![SlotRequest {
                    slot: 0,
                    mon_id: self.state.sides[side].active[0],
                    force_switch: self.state.sides[side].pending_force_switch,
                    can_mega,
                    can_tera: false,
                    trapped: false,
                    legal_move_mask,
                    can_struggle: bmask[ACT_STRUGGLE],
                }]
            };
            let req = PkAIEvent::Request {
                turn: self.state.field.turn,
                phase: self.state.phase,
                actor: side as u8,
                needs_action: self.needs_action(side),
                active_slots: self.config.shape.active_slots,
                slot_requests,
                legal_switch_mask,
                active_mon_ids,
                brought_mon_ids,
                legal_actions: self.legal_pkai_actions(side),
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
        pkai_to_showdown_choice(action, &self.state.sides[side].party_order)
    }

    /// Step with quantized integer actions `[a0, a1]`:
    /// - During `TeamPreview`: `0..120` preview indices.
    /// - During `Turn` / `ForceSwitch`: `0..16` battle action indices.
    pub fn step_indices(&mut self, actions: [usize; 2]) -> Result<(), String> {
        match self.state.phase {
            Phase::Terminal => return Ok(()),
            Phase::TeamPreview => {
                let mut orders = [Vec::new(), Vec::new()];
                for side in 0..2 {
                    let mask = self.legal_preview_mask(side);
                    if actions[side] >= PREVIEW_ACTION_DIM || !mask[actions[side]] {
                        return Err(format!("illegal preview action {} for side {}", actions[side], side));
                    }
                    orders[side] = preview_index_to_order(actions[side]).unwrap().to_vec();
                }
                return self.step_actions([
                    PkAIAction::TeamSelect { order: orders[0].clone() },
                    PkAIAction::TeamSelect { order: orders[1].clone() },
                ]);
            }
            Phase::Turn | Phase::ForceSwitch => {
                let mut parsed = [PkAIAction::Noop, PkAIAction::Noop];
                for side in 0..2 {
                    let mask = self.legal_battle_mask(side);
                    let act_i = if self.needs_action(side) { actions[side] } else { ACT_NOOP };
                    if act_i >= BATTLE_ACTION_DIM || !mask[act_i] {
                        return Err(format!(
                            "illegal battle action {} for side {} in phase {:?}",
                            act_i, side, self.state.phase
                        ));
                    }
                    parsed[side] = decode_singles_battle_action(act_i).unwrap();
                }
                return self.step_actions(parsed);
            }
        }
    }

    /// Step with canonical `PkAIAction` pair `[a0, a1]`.
    pub fn step_actions(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        if self.state.phase == Phase::Terminal {
            return Ok(());
        }
        // Record private Choice events strictly for own viewer & omniscient replay (never opponent!)
        for side in 0..2 {
            if self.needs_action(side) {
                let ev = PkAIEvent::Choice {
                    actor: side as u8,
                    action: actions[side].clone(),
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
        for side in 0..2 {
            let order = match &actions[side] {
                PkAIAction::TeamSelect { order } => order,
                other => return Err(format!("expected TeamSelect for side {side}, got {other:?}")),
            };
            if order.len() != bring {
                return Err(format!("side {side} team_select length {} != {bring}", order.len()));
            }
            let team_len = self.state.sides[side].pokemon.len();
            let mut seen = [false; 6];
            for &mid in order {
                if (mid as usize) >= team_len || seen[mid as usize] {
                    return Err(format!("invalid or duplicate mon_id {mid} in side {side} order"));
                }
                seen[mid as usize] = true;
            }
            for p in &mut self.state.sides[side].pokemon {
                p.brought = false;
                p.is_active = false;
            }
            self.state.sides[side].party_order = order.clone();
            for &mid in order {
                self.state.sides[side].pokemon[mid as usize].brought = true;
            }
        }

        // Send leads onto the field simultaneously, then trigger switch-in abilities in speed order
        let leads = [self.state.sides[0].party_order[0], self.state.sides[1].party_order[0]];
        for side in 0..2 {
            self.switch_in_mon(side, leads[side], "lead", false);
        }
        self.trigger_simultaneous_switch_in_abilities(&[0, 1]);
        for side in 0..2 {
            self.check_switch_in_items(side);
        }
        self.flush_reactive_herbs();

        self.state.field.turn = 1;
        self.state.phase = Phase::Turn;
        self.emit_public(PkAIEvent::Turn { turn: 1 });
        self.emit_requests();
        Ok(())
    }

    fn resolve_force_switch(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        let mut switched_sides = Vec::new();
        for side in 0..2 {
            if !self.state.sides[side].pending_force_switch {
                continue;
            }
            let to_mon = match &actions[side] {
                PkAIAction::Switch { to_mon, .. } => *to_mon,
                other => return Err(format!("expected Switch for side {side}, got {other:?}")),
            };
            let valid = self.state.sides[side].bench_alive_mon_ids().contains(&to_mon);
            if !valid {
                return Err(format!("mon_id {to_mon} is not a legal switch target for side {side}"));
            }
            self.state.sides[side].pending_force_switch = false;
            if self.mid_turn_pivot {
                self.trigger_switch_out_abilities(side);
            }
            let reason = if self.mid_turn_pivot { "pivot" } else { "switch" };
            self.switch_in_mon(side, to_mon, reason, true);
            switched_sides.push(side);
        }

        if !switched_sides.is_empty() {
            self.trigger_simultaneous_switch_in_abilities(&switched_sides);
            for &s in &switched_sides {
                self.check_switch_in_items(s);
            }
            self.flush_reactive_herbs();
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
            for item in &mut rem {
                item.speed = self.effective_action_speed(item.side);
            }
            self.sort_queue(&mut rem);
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
        if let Some(cur) = self.state.sides[side].active_mon_mut(0) {
            let ab = cur.ability_id(&self.dex).to_string();
            if ab == "naturalcure" && cur.status != Status::None {
                cur.status = Status::None;
                cur.status_turns = 0;
            }
            if ab == "regenerator" && !cur.fainted && cur.hp < cur.max_hp {
                let heal = (cur.max_hp / 3).max(1);
                cur.hp = (cur.hp + heal).min(cur.max_hp);
            }
        }
    }

    fn resolve_turn(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        // Reset per-turn flags
        for side in 0..2 {
            if let Some(mon) = self.state.sides[side].active_mon_mut(0) {
                mon.protected = false;
                mon.flinched = false;
                mon.moved_this_turn = false;
                mon.roost_grounded = false;
            }
        }

        // Build ActionQueue
        let mut queue: Vec<QueuedAction> = Vec::with_capacity(4);
        for side in 0..2 {
            let speed = self.effective_action_speed(side);
            match &actions[side] {
                PkAIAction::Switch { to_mon, .. } => {
                    queue.push(QueuedAction {
                        side,
                        order: 103,
                        priority: 0,
                        fractional_priority: 0,
                        speed,
                        kind: QueuedKind::Switch { to_mon: *to_mon },
                    });
                }
                PkAIAction::Move { move_slot, gimmick, .. } => {
                    if *gimmick == GimmickChoice::Mega {
                        if let Some(mon) = self.state.sides[side].active_mon(0) {
                            if let Some(mega_sp) =
                                mon.can_mega_evolve(&self.dex, self.state.sides[side].mega_used, &self.config)
                            {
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
                    let prio = self.move_priority(side, Some(*move_slot));
                    let mut frac_prio = 0i8;
                    // Exact Showdown battle-queue.ts:249: Quick Claw `onFractionalPriority` receives
                    // relayVar `fractionalPriority = 0` (NOT `move.priority`), so it rolls on every move!
                    let has_qclaw = self.state.sides[side]
                        .active_mon(0)
                        .is_some_and(|p| p.item_id(&self.dex) == "quickclaw");
                    if has_qclaw && self.rng.chance(1, 5) {
                        frac_prio = 1;
                        if let Some(mid) = self.state.sides[side].active[0] {
                            self.emit_public(PkAIEvent::RevealItem {
                                side: side as u8,
                                slot: 0,
                                mon_id: mid,
                                item: "quickclaw".to_string(),
                                state: ItemState::Held,
                            });
                        }
                    }
                    queue.push(QueuedAction {
                        side,
                        order: 200,
                        priority: prio,
                        fractional_priority: frac_prio,
                        speed,
                        kind: QueuedKind::Move {
                            move_slot: Some(*move_slot),
                            is_struggle: false,
                        },
                    });
                }
                PkAIAction::Struggle { .. } => {
                    queue.push(QueuedAction {
                        side,
                        order: 200,
                        priority: 0,
                        fractional_priority: 0,
                        speed,
                        kind: QueuedKind::Move {
                            move_slot: None,
                            is_struggle: true,
                        },
                    });
                }
                _ => {}
            }
        }

        self.sort_queue(&mut queue);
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
                    self.trigger_switch_out_abilities(item.side);
                    self.switch_in_mon(item.side, to_mon, "switch", true);
                    self.trigger_switch_in_ability(item.side);
                    self.check_switch_in_items(item.side);
                    self.flush_reactive_herbs();
                }
                QueuedKind::MegaEvo {
                    mon_id,
                    target_species_idx,
                } => {
                    self.perform_mega_evolution(item.side, mon_id, target_species_idx);
                    self.flush_reactive_herbs();
                    // Recompute speeds of remaining actions (Gen 8+/Champions uses post-Mega speed)
                    for rem in &mut queue[idx..] {
                        rem.speed = self.effective_action_speed(rem.side);
                    }
                    self.sort_queue(&mut queue[idx..]);
                }
                QueuedKind::Move {
                    move_slot,
                    is_struggle,
                } => {
                    let active_alive = self.state.sides[item.side]
                        .active_mon(0)
                        .is_some_and(|p| !p.fainted);
                    if !active_alive {
                        continue;
                    }
                    let has_remaining_move = queue[idx..]
                        .iter()
                        .any(|q| matches!(q.kind, QueuedKind::Move { .. }));
                    let switch_flags =
                        self.execute_move(item.side, move_slot, is_struggle, has_remaining_move);
                    self.flush_reactive_herbs();
                    // Update speeds if Trick Room / Tailwind / paralysis / boosts changed
                    for rem in &mut queue[idx..] {
                        rem.speed = self.effective_action_speed(rem.side);
                    }
                    self.sort_queue(&mut queue[idx..]);

                    if self.check_winner().is_some() {
                        self.pending_queue.clear();
                        self.mid_turn_pivot = false;
                        self.finish_battle("ko");
                        self.emit_requests();
                        return Ok(());
                    }
                    // Mid-turn switches (U-turn / Volt Switch / Flip Turn / Parting Shot / Eject Button):
                    // Note: in Gen 9 / Champions Showdown, U-turn hitting Eject Button sets switchFlag on BOTH sides!
                    let mut any_mid_switch = false;
                    for p_side in 0..2 {
                        if switch_flags[p_side]
                            && !self.state.sides[p_side].bench_alive_mon_ids().is_empty()
                        {
                            self.state.sides[p_side].pending_force_switch = true;
                            any_mid_switch = true;
                        }
                    }
                    if any_mid_switch {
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
        let w = self.check_winner().and_then(|x| if x < 2 { Some(x) } else { None });
        self.state.winner = w;
        self.state.end_reason = Some(reason.to_string());
        self.state.phase = Phase::Terminal;
        self.emit_public(PkAIEvent::EndBattle {
            winner: w,
            turns: self.state.field.turn,
            reason: reason.to_string(),
        });
    }

    fn check_terminal_or_force_switch(&mut self) -> bool {
        if self.check_winner().is_some() {
            self.finish_battle("ko");
            return true;
        }
        let mut need_switch = false;
        for side in 0..2 {
            let active_dead = self.state.sides[side]
                .active_mon(0)
                .is_none_or(|p| p.fainted);
            if active_dead && !self.state.sides[side].bench_alive_mon_ids().is_empty() {
                self.state.sides[side].pending_force_switch = true;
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

    fn effective_speed_raw(&self, side: usize) -> u32 {
        let Some(mon) = self.state.sides[side].active_mon(0) else {
            return 0;
        };
        let mut spe = apply_boost(mon.stats[5] as u32, mon.boosts[4]);
        let ab = mon.ability_id(&self.dex);
        let item = mon.item_id(&self.dex);

        // Weather & terrain speed abilities
        match ab {
            "swiftswim" if self.state.field.weather == Weather::Rain => spe = modify_frac(spe, 2, 1),
            "chlorophyll" if self.state.field.weather == Weather::Sun => spe = modify_frac(spe, 2, 1),
            "sandrush" if self.state.field.weather == Weather::Sand => spe = modify_frac(spe, 2, 1),
            "slushrush" if self.state.field.weather == Weather::Snow => spe = modify_frac(spe, 2, 1),
            "surgesurfer" if self.state.field.terrain == Terrain::Electric => spe = modify_frac(spe, 2, 1),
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
        let Some(mon) = self.state.sides[side].active_mon(0) else { return 0 };
        let Some(ms) = mon.moves.get(slot as usize) else { return 0 };
        let mv = &self.dex.moves[ms.move_idx];
        let mut prio = mv.priority as i16;
        let ab = mon.ability_id(&self.dex);
        if ab == "prankster" && mv.category == MoveCategory::Status {
            prio += 1;
        }
        if ab == "galewings" && mv.move_type == TypeId::Flying && mon.hp == mon.max_hp {
            prio += 1;
        }
        if mv.id == "grassyglide" && self.state.field.terrain == Terrain::Grassy && self.is_grounded(mon) {
            prio += 1;
        }
        prio
    }

    fn is_grounded(&self, mon: &PokemonState) -> bool {
        if self.state.field.gravity > 0 || mon.roost_grounded || mon.item_id(&self.dex) == "ironball" {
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
                self.state.sides[side].pokemon[prev_id as usize].clear_volatiles_on_switch_out();
            }
        }
        // Keep Showdown's live party_order in sync (swap slot 0 with `to_mon`'s position)
        if let Some(pos) = self.state.sides[side].party_order.iter().position(|&m| m == to_mon) {
            self.state.sides[side].party_order.swap(0, pos);
        }
        self.state.sides[side].active[0] = Some(to_mon);
        let (sp_id, hp, max_hp, status_str) = {
            let mon = &mut self.state.sides[side].pokemon[to_mon as usize];
            mon.is_active = true;
            mon.first_turn_active = true;
            mon.protect_counter = 0;
            mon.choice_locked_slot = None;
            (
                self.dex.species[mon.species_idx].id.clone(),
                mon.hp,
                mon.max_hp,
                mon.status.as_str().to_string(),
            )
        };
        self.emit_public(PkAIEvent::Switch {
            side: side as u8,
            slot: 0,
            mon_id: to_mon,
            species: sp_id,
            hp_num: hp,
            hp_den: max_hp,
            status: status_str,
            reason: reason.to_string(),
        });

        if apply_hazards {
            self.apply_entry_hazards(side);
        }
    }

    fn apply_entry_hazards(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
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
            let is_poison = self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Poison);
            if is_poison {
                self.state.sides[side].toxic_spikes = 0;
                self.emit_public(PkAIEvent::SideCondition {
                    side: side as u8,
                    condition: "toxicspikes".to_string(),
                    layers: 0,
                });
            } else {
                let st = if tspikes >= 2 { Status::Tox } else { Status::Psn };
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
        let mut order: Vec<(usize, i32)> = sides
            .iter()
            .map(|&s| (s, self.effective_action_speed(s)))
            .collect();
        order.sort_by(|a, b| b.1.cmp(&a.1));
        if order.len() == 2 && order[0].1 == order[1].1 {
            self.rng.shuffle(&mut order, 0, 2);
        }
        for (s, _) in order {
            self.trigger_switch_in_ability(s);
        }
    }

    fn trigger_switch_in_ability(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return;
        }
        let ab = mon.ability_id(&self.dex).to_string();
        let opp = 1 - side;

        match ab.as_str() {
            "intimidate" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: side as u8,
                    slot: 0,
                    mon_id,
                    ability: ab,
                });
                let lowered = self.apply_stat_boost(opp, 0, -1, true);
                if lowered {
                    if let Some(oid) = self.state.sides[opp].active[0] {
                        let omon = &self.state.sides[opp].pokemon[oid as usize];
                        if !omon.fainted
                            && omon.item_id(&self.dex) == "adrenalineorb"
                            && omon.boosts[4] < 6
                        {
                            self.state.sides[opp].pokemon[oid as usize].item_consumed = true;
                            self.emit_public(PkAIEvent::RevealItem {
                                side: opp as u8,
                                slot: 0,
                                mon_id: oid,
                                item: "adrenalineorb".to_string(),
                                state: ItemState::Consumed,
                            });
                            self.apply_stat_boost(opp, 4, 1, false);
                        }
                    }
                }
            }
            "drought" => {
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "heatrock" { 8 } else { 5 };
                self.set_weather(Weather::Sun, turns, "drought");
            }
            "drizzle" => {
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "damprock" { 8 } else { 5 };
                self.set_weather(Weather::Rain, turns, "drizzle");
            }
            "sandstream" => {
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "smoothrock" { 8 } else { 5 };
                self.set_weather(Weather::Sand, turns, "sandstream");
            }
            "snowwarning" => {
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "icyrock" { 8 } else { 5 };
                self.set_weather(Weather::Snow, turns, "snowwarning");
            }
            "electricsurge" => {
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                self.set_terrain(Terrain::Electric, 5, "electricsurge");
            }
            "grassysurge" => {
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                self.set_terrain(Terrain::Grassy, 5, "grassysurge");
            }
            "mistysurge" => {
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                self.set_terrain(Terrain::Misty, 5, "mistysurge");
            }
            "psychicsurge" => {
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                self.set_terrain(Terrain::Psychic, 5, "psychicsurge");
            }
            "specialorder" => {
                // Mega Tatsugiri (Reg M-D): +1 SpA on entry / Mega Evolution
                self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                self.apply_stat_boost(side, 2, 1, false);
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
                    self.emit_public(PkAIEvent::RevealAbility { side: side as u8, slot: 0, mon_id, ability: ab });
                    self.apply_stat_boost(side, stat_i, 1, false);
                }
            }
            _ => {}
        }
    }

    fn perform_mega_evolution(&mut self, side: usize, mon_id: u8, mega_species_idx: usize) {
        let sp = &self.dex.species[mega_species_idx];
        let new_species_id = sp.id.clone();
        let new_ability_idx = sp
            .abilities
            .first()
            .and_then(|a| self.dex.ability_idx(a));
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
            for i in 1..6 {
                mon.stats[i] = new_stats[i];
            }
        }
        self.emit_public(PkAIEvent::Mega {
            side: side as u8,
            slot: 0,
            mon_id,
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
            weather: w.as_str().to_string(),
            source: source.to_string(),
        });
    }

    fn set_terrain(&mut self, t: Terrain, turns: u8, source: &str) {
        if self.state.field.terrain == t {
            return;
        }
        self.state.field.terrain = t;
        self.state.field.terrain_turns = turns;
        self.emit_public(PkAIEvent::Terrain {
            terrain: t.as_str().to_string(),
            source: source.to_string(),
        });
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
        has_remaining_move: bool,
    ) -> [bool; 2] {
        let Some(mon_id) = self.state.sides[side].active[0] else { return [false; 2] };
        let opp = 1 - side;

        let move_idx = if is_struggle {
            self.dex.move_idx("struggle").unwrap()
        } else {
            let slot = move_slot.unwrap_or(0) as usize;
            let Some(ms) = self.state.sides[side].pokemon[mon_id as usize].moves.get(slot) else {
                return [false; 2];
            };
            ms.move_idx
        };
        let mv: MoveData = self.dex.moves[move_idx].clone();

        // 1. Pre-move immobility checks (flinch, slp, frz, par, confusion)
        if self.state.sides[side].pokemon[mon_id as usize].flinched {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Cant {
                side: side as u8,
                slot: 0,
                mon_id,
                reason: "flinch".to_string(),
            });
            return [false; 2];
        }

        let cur_status = self.state.sides[side].pokemon[mon_id as usize].status;
        match cur_status {
            Status::Slp => {
                let rem = {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status_turns = m.status_turns.saturating_sub(1);
                    m.status_turns
                };
                if rem == 0 {
                    self.state.sides[side].pokemon[mon_id as usize].status = Status::None;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: side as u8,
                        slot: 0,
                        mon_id,
                        status: "slp".to_string(),
                        source: "wake".to_string(),
                    });
                } else {
                    self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
                    self.emit_public(PkAIEvent::Cant {
                        side: side as u8,
                        slot: 0,
                        mon_id,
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
                        side: side as u8,
                        slot: 0,
                        mon_id,
                        status: "frz".to_string(),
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
                        StatusRuleset::Gen9Mainline => self.rng.chance(1, 5),
                    };
                    if thawed {
                        self.state.sides[side].pokemon[mon_id as usize].status = Status::None;
                        self.state.sides[side].pokemon[mon_id as usize].status_turns = 0;
                        self.emit_public(PkAIEvent::CureStatus {
                            side: side as u8,
                            slot: 0,
                            mon_id,
                            status: "frz".to_string(),
                            source: "thaw".to_string(),
                        });
                    } else {
                        self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
                        self.emit_public(PkAIEvent::Cant {
                            side: side as u8,
                            slot: 0,
                            mon_id,
                            reason: "frz".to_string(),
                        });
                        return [false; 2];
                    }
                }
            }
            Status::Par => {
                let den = match self.config.status_ruleset {
                    StatusRuleset::Champions => 8,
                    StatusRuleset::Gen9Mainline => 4,
                };
                if self.rng.chance(1, den) {
                    self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
                    self.emit_public(PkAIEvent::Cant {
                        side: side as u8,
                        slot: 0,
                        mon_id,
                        reason: "par".to_string(),
                    });
                    return [false; 2];
                }
            }
            _ => {}
        }

        // Confusion check
        if self.state.sides[side].pokemon[mon_id as usize].confusion_turns > 0 {
            let rem = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.confusion_turns -= 1;
                m.confusion_turns
            };
            if rem > 0 && self.rng.chance(1, 3) {
                self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
                let dmg = self.compute_confusion_damage(side);
                self.apply_direct_damage(side, dmg, "confusion", false, 0);
                self.check_hp_berries(side);
                return [false; 2];
            }
        }

        // Metronome item consecutive-move tracker (`onTryMove`)
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            if m.item_id(&self.dex) == "metronome" {
                if m.metronome_last_move.as_deref() == Some(mv.id.as_str()) && m.move_last_turn_result {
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
        if let Some(slot) = move_slot {
            let opp_pressure = self.state.sides[opp]
                .active_mon(0)
                .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "pressure")
                && mv.target != "self"
                && mv.target != "allySide"
                && mv.target != "foeSide";
            let pp_cost = if opp_pressure { 2 } else { 1 };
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
        }
        self.check_leppa_berry(side);

        // 3. Protect / Detect stall check (automatically fails if no actions remain this turn!)
        if matches!(mv.id.as_str(), "protect" | "detect" | "spikyshield" | "kingsshield" | "banefulbunker") {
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
                side: side as u8,
                slot: 0,
                mon_id,
                move_id: mv.id.clone(),
                targets: vec![TargetRef { side: side as u8, slot: 0 }],
                spread: false,
                failed: !succeeded,
            });
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            mon.move_last_turn_result = succeeded;
            if succeeded {
                mon.protected = true;
                mon.protect_counter = mon.protect_counter.saturating_add(1);
                mon.stall_turns = 2;
            } else {
                mon.protect_counter = 0;
                mon.stall_turns = 0;
            }
            return [false; 2];
        }

        // Fake Out check
        if mv.id == "fakeout" && !self.state.sides[side].pokemon[mon_id as usize].first_turn_active {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: side as u8,
                slot: 0,
                mon_id,
                move_id: mv.id.clone(),
                targets: vec![TargetRef { side: opp as u8, slot: 0 }],
                spread: false,
                failed: true,
            });
            return [false; 2];
        }

        // 4. Field / Side / Self-targeted status moves
        if mv.category == MoveCategory::Status
            && matches!(mv.target.as_str(), "self" | "allySide" | "all" | "foeSide" | "allyTeam")
        {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = true;
            let switched = self.execute_non_targeted_status(side, mon_id, &mv);
            let mut flags = [false; 2];
            flags[side] = switched;
            return flags;
        }

        // 5. Target exists check
        let Some(opp_id) = self.state.sides[opp].active[0] else {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: side as u8,
                slot: 0,
                mon_id,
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
                side: side as u8,
                slot: 0,
                mon_id,
                move_id: mv.id.clone(),
                targets: Vec::new(),
                spread: false,
                failed: true,
            });
            return [false; 2];
        }

        // Psychic Terrain blocks priority moves against grounded targets
        if self.state.field.terrain == Terrain::Psychic
            && self.move_priority(side, move_slot) > 0
            && self.is_grounded(&self.state.sides[opp].pokemon[opp_id as usize])
        {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: side as u8,
                slot: 0,
                mon_id,
                move_id: mv.id.clone(),
                targets: vec![TargetRef { side: opp as u8, slot: 0 }],
                spread: false,
                failed: true,
            });
            self.emit_public(PkAIEvent::Activate {
                side: opp as u8,
                slot: 0,
                mon_id: opp_id,
                effect: "psychicterrain".to_string(),
            });
            return [false; 2];
        }

        // Protect block
        if mv.protectable && self.state.sides[opp].pokemon[opp_id as usize].protected {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: side as u8,
                slot: 0,
                mon_id,
                move_id: mv.id.clone(),
                targets: vec![TargetRef { side: opp as u8, slot: 0 }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Activate {
                side: opp as u8,
                slot: 0,
                mon_id: opp_id,
                effect: "protect".to_string(),
            });
            return [false; 2];
        }

        // Ability immunities (Flash Fire, Levitate, Water/Volt Absorb, Earth Eater, Storm Drain, Lightning Rod, Sap Sipper, Well-Baked Body)
        // NOTE: In Pokémon Showdown, ability & type immunities run BEFORE hitStepAccuracy (so immune hits consume 0 RNG!).
        let def_ab = self.state.sides[opp].pokemon[opp_id as usize]
            .ability_id(&self.dex)
            .to_string();
        let mold_breaker = matches!(
            self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex),
            "moldbreaker" | "teravolt" | "turboblaze"
        );
        if !mold_breaker && mv.category == MoveCategory::Status && def_ab == "goodasgold" {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: side as u8,
                slot: 0,
                mon_id,
                move_id: mv.id.clone(),
                targets: vec![TargetRef { side: opp as u8, slot: 0 }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Immune {
                side: opp as u8,
                slot: 0,
                mon_id: opp_id,
                reason: "goodasgold".to_string(),
            });
            return [false; 2];
        }
        if !mold_breaker && mv.category != MoveCategory::Status {
            let blocked = match (def_ab.as_str(), mv.move_type) {
                ("levitate", TypeId::Ground) if self.state.field.gravity == 0 => true,
                ("flashfire", TypeId::Fire) => {
                    self.state.sides[opp].pokemon[opp_id as usize].flash_fire_boost = true;
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: opp as u8,
                        slot: 0,
                        mon_id: opp_id,
                        ability: def_ab.clone(),
                    });
                    self.emit_public(PkAIEvent::Volatile {
                        side: opp as u8,
                        slot: 0,
                        mon_id: opp_id,
                        volatile: "flashfire".to_string(),
                        active: true,
                    });
                    true
                }
                ("waterabsorb" | "dryskin", TypeId::Water)
                | ("voltabsorb", TypeId::Electric)
                | ("eartheater", TypeId::Ground) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: opp as u8,
                        slot: 0,
                        mon_id: opp_id,
                        ability: def_ab.clone(),
                    });
                    let max_hp = self.state.sides[opp].pokemon[opp_id as usize].max_hp;
                    self.heal_mon(opp, (max_hp / 4).max(1), &def_ab);
                    true
                }
                ("stormdrain", TypeId::Water) | ("lightningrod", TypeId::Electric) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: opp as u8,
                        slot: 0,
                        mon_id: opp_id,
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 2, 1, false);
                    true
                }
                ("sapsipper", TypeId::Grass) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: opp as u8,
                        slot: 0,
                        mon_id: opp_id,
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 0, 1, false);
                    true
                }
                ("wellbakedbody", TypeId::Fire) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: opp as u8,
                        slot: 0,
                        mon_id: opp_id,
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 1, 2, false);
                    true
                }
                _ => false,
            };
            if blocked {
                self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
                self.emit_public(PkAIEvent::Move {
                    side: side as u8,
                    slot: 0,
                    mon_id,
                    move_id: mv.id.clone(),
                    targets: vec![TargetRef { side: opp as u8, slot: 0 }],
                    spread: false,
                    failed: false,
                });
                self.emit_public(PkAIEvent::Immune {
                    side: opp as u8,
                    slot: 0,
                    mon_id: opp_id,
                    reason: def_ab,
                });
                return [false; 2];
            }
        }

        // Type immunity check (also BEFORE accuracy!; includes Air Balloon Ground immunity)
        let eff_opt = self.move_effectiveness(&mv, side, opp);
        if eff_opt.is_none() && (mv.category != MoveCategory::Status || mv.ignore_immunity_false) {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: side as u8,
                slot: 0,
                mon_id,
                move_id: mv.id.clone(),
                targets: vec![TargetRef { side: opp as u8, slot: 0 }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Immune {
                side: opp as u8,
                slot: 0,
                mon_id: opp_id,
                reason: "type".to_string(),
            });
            return [false; 2];
        }

        // Accuracy check (EXACT Showdown behavior: calls randomChance(acc, 100) whenever accuracy != true)
        let always_hit = mv.accuracy == 0
            || (mv.id == "toxic" && self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Poison))
            || self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "noguard"
            || self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex) == "noguard";
        if !always_hit {
            let mut acc = mv.accuracy as u32;
            let atk_mon = &self.state.sides[side].pokemon[mon_id as usize];
            let def_mon = &self.state.sides[opp].pokemon[opp_id as usize];
            let stage = (atk_mon.boosts[5] - def_mon.boosts[6]).clamp(-6, 6);
            if stage > 0 {
                acc = acc * (3 + stage as u32) / 3;
            } else if stage < 0 {
                acc = acc * 3 / (3 + (-stage) as u32);
            }
            if atk_mon.ability_id(&self.dex) == "compoundeyes" {
                acc = modify_frac(acc, 13, 10);
            }
            if atk_mon.item_id(&self.dex) == "widelens" {
                acc = modify_frac(acc, 11, 10);
            }
            if atk_mon.item_id(&self.dex) == "zoomlens" && !has_remaining_move {
                acc = poke_round_4096(acc, 4915);
            }
            if def_mon.item_id(&self.dex) == "brightpowder" {
                acc = poke_round_4096(acc, 3686);
            }
            if !self.rng.chance(acc, 100) {
                self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
                self.emit_public(PkAIEvent::Move {
                    side: side as u8,
                    slot: 0,
                    mon_id,
                    move_id: mv.id.clone(),
                    targets: vec![TargetRef { side: opp as u8, slot: 0 }],
                    spread: false,
                    failed: false,
                });
                self.emit_public(PkAIEvent::Miss {
                    side: side as u8,
                    slot: 0,
                    mon_id,
                    target_side: opp as u8,
                    target_slot: 0,
                    move_id: mv.id.clone(),
                });
                return [false; 2];
            }
        }

        self.emit_public(PkAIEvent::Move {
            side: side as u8,
            slot: 0,
            mon_id,
            move_id: mv.id.clone(),
            targets: vec![TargetRef { side: opp as u8, slot: 0 }],
            spread: false,
            failed: false,
        });

        // Targeted status moves (Will-O-Wisp, Thunder Wave, Toxic, Spore, Taunt, Leech Seed, Parting Shot, Screech, etc.)
        if mv.category == MoveCategory::Status {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = true;
            let switched = self.execute_targeted_status(side, opp, &mv);
            self.check_mental_herb(opp);
            let mut flags = [false; 2];
            flags[side] = switched;
            return flags;
        }

        // Normal Gem consumption (`onSourceTryPrimaryHit` — after Protect/Immunity/Accuracy, before damage!)
        let mut gem_active = false;
        if !is_struggle
            && mv.move_type == TypeId::Normal
            && self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "normalgem"
        {
            self.state.sides[side].pokemon[mon_id as usize].item_consumed = true;
            self.state.sides[side].pokemon[mon_id as usize].gem_volatile = true;
            gem_active = true;
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: "normalgem".to_string(),
                state: ItemState::Consumed,
            });
        }

        // Damaging move (single or multi-hit)
        let hits = match mv.multihit {
            MultiHit::Single => 1u8,
            MultiHit::Fixed(n) => n,
            MultiHit::Range(lo, hi) => {
                let atk = &self.state.sides[side].pokemon[mon_id as usize];
                if atk.ability_id(&self.dex) == "skilllink" {
                    hi
                } else if atk.item_id(&self.dex) == "loadeddice" && lo == 2 && hi == 5 {
                    self.rng.random_range(4, 6) as u8
                } else if lo == 2 && hi == 5 {
                    const DIST: [u8; 20] = [2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5];
                    self.rng.sample(&DIST)
                } else {
                    self.rng.random_range(lo as u32, hi as u32 + 1) as u8
                }
            }
        };

        let mut total_damage: u32 = 0;
        let mut hit_landed = false;
        let mut self_dropped = false;
        for _ in 0..hits {
            if self.state.sides[opp].pokemon[opp_id as usize].fainted
                || self.state.sides[side].pokemon[mon_id as usize].fainted
            {
                break;
            }
            let (dmg, is_crit, eff) = self.compute_damage(side, opp, &mv, is_struggle, gem_active);
            let (actual, hit_sub) = self.apply_hit_damage(side, opp, dmg, &mv, is_crit, eff);
            total_damage += actual as u32;
            hit_landed = true;

            // Exact Showdown spreadMoveHit order (sim/battle-actions.ts:1157-1182):
            // 4. selfDrops -> 5. secondaries -> 6. DamagingHit (Static, Flame Body, Rough Skin, Rocky Helmet, Air Balloon, Weakness Policy)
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
            if !hit_sub {
                self.apply_secondary(side, opp, &mv);
                if actual > 0 {
                    self.apply_damaging_hit_triggers(side, opp, &mv, eff);
                }
            }
        }
        self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = hit_landed;

        // Drain (Giga Drain, Drain Punch, Horn Leech) + Big Root (5324/4096)
        if let Some((num, den)) = mv.drain {
            if total_damage > 0 && !self.state.sides[side].pokemon[mon_id as usize].fainted {
                let mut heal = ((total_damage * num as u32 + den as u32 / 2) / den as u32).max(1);
                if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "bigroot" {
                    heal = poke_round_4096(heal, 5324).max(1);
                }
                self.heal_mon(side, heal as u16, "drain");
            }
        }

        // Recoil & Struggle recoil
        if !self.state.sides[side].pokemon[mon_id as usize].fainted {
            let atk_ab = self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex);
            if is_struggle {
                let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
                let rec = ((max_hp as u32 + 2) / 4).max(1) as u16;
                self.apply_direct_damage(side, rec, "strugglerecoil", false, 0);
            } else if let Some((num, den)) = mv.recoil {
                if total_damage > 0 && atk_ab != "rockhead" && atk_ab != "magicguard" {
                    let rec = ((total_damage * num as u32 + den as u32 / 2) / den as u32).max(1) as u16;
                    self.apply_direct_damage(side, rec, "recoil", false, 0);
                }
            }
        }

        let atk_sheer_suppressed = self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex)
            == "sheerforce"
            && !mv.secondaries.is_empty();

        // Life Orb recoil (suppressed by Magic Guard or Sheer Force on moves with secondaries)
        if hit_landed && total_damage > 0 && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            let mon = &self.state.sides[side].pokemon[mon_id as usize];
            let ab = mon.ability_id(&self.dex);
            if mon.item_id(&self.dex) == "lifeorb" && ab != "magicguard" && !atk_sheer_suppressed {
                let dmg = (mon.max_hp / 10).max(1);
                self.emit_public(PkAIEvent::RevealItem {
                    side: side as u8,
                    slot: 0,
                    mon_id,
                    item: "lifeorb".to_string(),
                    state: ItemState::Held,
                });
                self.apply_direct_damage(side, dmg, "lifeorb", false, 0);
            }
        }

        // Rapid Spin clears own hazards + +1 Speed
        if hit_landed && mv.id == "rapidspin" && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            self.clear_hazards(side);
            self.apply_stat_boost(side, 4, 1, false);
        }

        // Knock Off removes target item (respecting Mega Stone TakeItem & Sticky Hold)
        if hit_landed && mv.id == "knockoff" && !self.state.sides[opp].pokemon[opp_id as usize].fainted {
            let target = &self.state.sides[opp].pokemon[opp_id as usize];
            let can_remove =
                self.item_is_removable(target) && target.ability_id(&self.dex) != "stickyhold";
            if can_remove {
                let removed = target.item_id(&self.dex).to_string();
                self.state.sides[opp].pokemon[opp_id as usize].item_consumed = true;
                self.emit_public(PkAIEvent::RevealItem {
                    side: opp as u8,
                    slot: 0,
                    mon_id: opp_id,
                    item: removed,
                    state: ItemState::Removed,
                });
            }
        }

        // Salt Cure volatile
        if hit_landed && mv.id == "saltcure" && !self.state.sides[opp].pokemon[opp_id as usize].fainted {
            self.state.sides[opp].pokemon[opp_id as usize].salt_cure = true;
        }

        // Moxie on KO
        if self.state.sides[opp].pokemon[opp_id as usize].fainted
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "moxie"
        {
            self.apply_stat_boost(side, 0, 1, false);
        }

        // Post-move HP berry triggers (Sitrus / Oran Berry after Knock Off / recoil / Life Orb / Rough Skin)
        self.check_hp_berries(opp);
        self.check_hp_berries(side);

        // Defender reactive switch items (`Eject Button` / `Red Card`) — suppressed by Sheer Force!
        let mut forced_pivot_side: Option<usize> = None;
        let mut red_card_dragged = false;
        if hit_landed
            && total_damage > 0
            && !atk_sheer_suppressed
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let def_item = self.state.sides[opp].pokemon[opp_id as usize]
                .item_id(&self.dex)
                .to_string();
            if def_item == "ejectbutton" && !self.state.sides[opp].bench_alive_mon_ids().is_empty() {
                self.state.sides[opp].pokemon[opp_id as usize].item_consumed = true;
                self.emit_public(PkAIEvent::RevealItem {
                    side: opp as u8,
                    slot: 0,
                    mon_id: opp_id,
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
                    side: opp as u8,
                    slot: 0,
                    mon_id: opp_id,
                    item: "redcard".to_string(),
                    state: ItemState::Consumed,
                });
                red_card_dragged = true;
            }
        }

        // Shell Bell (`onAfterMoveSecondarySelf`, skipped if Sheer Force suppressed or Red Card dragged out)
        if hit_landed
            && total_damage > 0
            && !atk_sheer_suppressed
            && !red_card_dragged
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "shellbell"
        {
            let heal = (total_damage / 8).max(1) as u16;
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: "shellbell".to_string(),
                state: ItemState::Held,
            });
            self.heal_mon(side, heal, "shellbell");
        }

        if red_card_dragged {
            self.drag_in_random(side);
            return [false; 2];
        }
        let mut switch_flags = [false; 2];
        if let Some(es) = forced_pivot_side {
            switch_flags[es] = true;
        }
        if hit_landed && mv.self_switch && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            switch_flags[side] = true;
        }
        switch_flags
    }

    fn execute_non_targeted_status(&mut self, side: usize, mon_id: u8, mv: &MoveData) -> bool {
        let opp = 1 - side;
        self.emit_public(PkAIEvent::Move {
            side: side as u8,
            slot: 0,
            mon_id,
            move_id: mv.id.clone(),
            targets: vec![TargetRef { side: side as u8, slot: 0 }],
            spread: false,
            failed: false,
        });

        // Self stat boosts (Swords Dance, Nasty Plot, Calm Mind, Dragon Dance, Bulk Up, Shell Smash, etc.)
        if !mv.boosts.is_empty() {
            for (i, &d) in mv.boosts.values.iter().enumerate() {
                if d != 0 {
                    self.apply_stat_boost(side, i, d, false);
                }
            }
        }
        // Healing moves
        if let Some((num, den)) = mv.heal {
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let amt = ((max_hp as u32 * num as u32 + den as u32 / 2) / den as u32).max(1) as u16;
            self.heal_mon(side, amt, &mv.id);
            if mv.id == "roost" {
                self.state.sides[side].pokemon[mon_id as usize].roost_grounded = true;
            }
        }
        if matches!(mv.id.as_str(), "moonlight" | "morningsun" | "synthesis") {
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let amt = match self.state.field.weather {
                Weather::Sun => ((max_hp as u32 * 2 + 1) / 3) as u16,
                Weather::None => ((max_hp as u32 + 1) / 2) as u16,
                _ => ((max_hp as u32 + 2) / 4) as u16,
            };
            self.heal_mon(side, amt.max(1), &mv.id);
        }
        if mv.id == "rest" {
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            self.state.sides[side].pokemon[mon_id as usize].hp = max_hp;
            self.state.sides[side].pokemon[mon_id as usize].status = Status::Slp;
            self.state.sides[side].pokemon[mon_id as usize].status_turns = 3;
            self.emit_public(PkAIEvent::Status {
                side: side as u8,
                slot: 0,
                mon_id,
                status: "slp".to_string(),
                source: "rest".to_string(),
            });
        }
        if mv.id == "substitute" {
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            let cost = mon.max_hp / 4;
            if mon.substitute_hp == 0 && mon.hp > cost {
                mon.hp -= cost;
                mon.substitute_hp = cost;
                let (hp, mhp) = (mon.hp, mon.max_hp);
                self.emit_public(PkAIEvent::Damage {
                    side: side as u8,
                    slot: 0,
                    mon_id,
                    hp_num: hp,
                    hp_den: mhp,
                    source: "substitute".to_string(),
                    crit: false,
                    effectiveness: 0,
                });
                self.emit_public(PkAIEvent::Volatile {
                    side: side as u8,
                    slot: 0,
                    mon_id,
                    volatile: "substitute".to_string(),
                    active: true,
                });
            }
        }
        // Weather / Terrain / Trick Room
        if let Some(w) = &mv.weather {
            let item = self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex);
            let wt = Weather::from_id(w);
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
            let turns = if self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "terrainextender" { 8 } else { 5 };
            self.set_terrain(Terrain::from_id(t), turns, &mv.id);
        }
        if mv.pseudo_weather.as_deref() == Some("trickroom") {
            let active = self.state.field.trick_room == 0;
            self.state.field.trick_room = if active { 5 } else { 0 };
            self.emit_public(PkAIEvent::FieldEffect {
                effect: "trickroom".to_string(),
                active,
            });
        }
        // Side conditions (screens, tailwind, hazards)
        if let Some(sc) = &mv.side_condition {
            let light_clay = self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "lightclay";
            let screen_turns = if light_clay { 8 } else { 5 };
            match sc.as_str() {
                "reflect" => {
                    self.state.sides[side].reflect = screen_turns;
                    self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "reflect".to_string(), layers: 1 });
                }
                "lightscreen" => {
                    self.state.sides[side].light_screen = screen_turns;
                    self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "lightscreen".to_string(), layers: 1 });
                }
                "auroraveil" if self.state.field.weather == Weather::Snow => {
                    self.state.sides[side].aurora_veil = screen_turns;
                    self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "auroraveil".to_string(), layers: 1 });
                }
                "tailwind" => {
                    self.state.sides[side].tailwind = 4;
                    self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "tailwind".to_string(), layers: 1 });
                }
                "stealthrock" => {
                    self.state.sides[opp].stealth_rock = true;
                    self.emit_public(PkAIEvent::SideCondition { side: opp as u8, condition: "stealthrock".to_string(), layers: 1 });
                }
                "spikes" if self.state.sides[opp].spikes < 3 => {
                    self.state.sides[opp].spikes += 1;
                    let l = self.state.sides[opp].spikes;
                    self.emit_public(PkAIEvent::SideCondition { side: opp as u8, condition: "spikes".to_string(), layers: l });
                }
                "toxicspikes" if self.state.sides[opp].toxic_spikes < 2 => {
                    self.state.sides[opp].toxic_spikes += 1;
                    let l = self.state.sides[opp].toxic_spikes;
                    self.emit_public(PkAIEvent::SideCondition { side: opp as u8, condition: "toxicspikes".to_string(), layers: l });
                }
                "stickyweb" => {
                    self.state.sides[opp].sticky_web = true;
                    self.emit_public(PkAIEvent::SideCondition { side: opp as u8, condition: "stickyweb".to_string(), layers: 1 });
                }
                _ => {}
            }
        }
        false
    }

    fn execute_targeted_status(&mut self, side: usize, opp: usize, mv: &MoveData) -> bool {
        let Some(opp_id) = self.state.sides[opp].active[0] else { return false };
        // Good as Gold blocks status moves
        if self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex) == "goodasgold" {
            return false;
        }
        if mv.id == "defog" {
            self.clear_hazards(side);
            self.clear_hazards(opp);
            self.state.sides[opp].reflect = 0;
            self.state.sides[opp].light_screen = 0;
            self.state.sides[opp].aurora_veil = 0;
            self.apply_stat_boost(opp, 6, -1, true);
            return false;
        }
        if mv.id == "taunt" {
            self.state.sides[opp].pokemon[opp_id as usize].taunt_turns = 3;
            self.emit_public(PkAIEvent::Volatile {
                side: opp as u8,
                slot: 0,
                mon_id: opp_id,
                volatile: "taunt".to_string(),
                active: true,
            });
            return false;
        }
        if mv.id == "leechseed" && !self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Grass) {
            self.state.sides[opp].pokemon[opp_id as usize].leech_seed = true;
            self.emit_public(PkAIEvent::Volatile {
                side: opp as u8,
                slot: 0,
                mon_id: opp_id,
                volatile: "leechseed".to_string(),
                active: true,
            });
            return false;
        }
        if mv.id == "partingshot" {
            let c1 = self.apply_stat_boost(opp, 0, -1, true);
            let c2 = self.apply_stat_boost(opp, 2, -1, true);
            let mirror = self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex) == "mirrorarmor";
            return c1 || c2 || mirror;
        }
        if let Some(st) = &mv.status {
            self.try_inflict_status(opp, Status::from_str(st), &mv.id);
        }
        if !mv.boosts.is_empty() {
            for (i, &d) in mv.boosts.values.iter().enumerate() {
                if d != 0 {
                    self.apply_stat_boost(opp, i, d, true);
                }
            }
        }
        mv.self_switch
    }

    fn clear_hazards(&mut self, side: usize) {
        let sd = &mut self.state.sides[side];
        if sd.stealth_rock {
            sd.stealth_rock = false;
            self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "stealthrock".to_string(), layers: 0 });
        }
        if self.state.sides[side].spikes > 0 {
            self.state.sides[side].spikes = 0;
            self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "spikes".to_string(), layers: 0 });
        }
        if self.state.sides[side].toxic_spikes > 0 {
            self.state.sides[side].toxic_spikes = 0;
            self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "toxicspikes".to_string(), layers: 0 });
        }
        if self.state.sides[side].sticky_web {
            self.state.sides[side].sticky_web = false;
            self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "stickyweb".to_string(), layers: 0 });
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
        if mv.move_type == TypeId::Ground && def_item == "ironball" && def.has_type(TypeId::Flying) && !gravity {
            return Some(0);
        }
        let mut eff = self.dex.type_effectiveness(mv.move_type, def.types, def.has_second_type);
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
        eff
    }

    /// Exact Showdown Gen 9 / Champions damage calculation (`sim/battle-actions.ts`).
    fn compute_damage(
        &mut self,
        side: usize,
        opp: usize,
        mv: &MoveData,
        is_struggle: bool,
        gem_active: bool,
    ) -> (u16, bool, i8) {
        let atk_mon = self.state.sides[side].active_mon(0).unwrap().clone();
        let def_mon = self.state.sides[opp].active_mon(0).unwrap().clone();

        // Fixed damage moves (Seismic Toss / Night Shade)
        if matches!(mv.id.as_str(), "seismictoss" | "nightshade") {
            return (atk_mon.level as u16, false, 0);
        }

        // Crit ratio & roll (EXACT Showdown order: before basePower & randomizer!)
        let mut crit_ratio = mv.crit_ratio as i32;
        if matches!(atk_mon.item_id(&self.dex), "scopelens" | "razorclaw") {
            crit_ratio += 1;
        } else if atk_mon.item_id(&self.dex) == "leek"
            && matches!(
                self.dex.species[atk_mon.base_species_idx].base_species.as_str(),
                "farfetchd" | "sirfetchd"
            )
        {
            crit_ratio += 2;
        }
        let crit_ratio = crit_ratio.clamp(0, 4) as usize;
        const CRIT_DENOM: [u32; 5] = [0, 24, 8, 2, 1];
        let mut is_crit = if mv.will_crit {
            true
        } else if crit_ratio > 0 {
            self.rng.chance(1, CRIT_DENOM[crit_ratio])
        } else {
            false
        };
        if matches!(def_mon.ability_id(&self.dex), "battlearmor" | "shellarmor") {
            is_crit = false;
        }

        // Base power + dynamic modifiers
        let mut bp = mv.base_power as u32;
        if mv.id == "facade" && atk_mon.status != Status::None {
            bp *= 2;
        } else if mv.id == "knockoff" && self.item_is_removable(&def_mon) {
            bp = modify_frac(bp, 3, 2);
        } else if mv.id == "acrobatics" && atk_mon.item_id(&self.dex).is_empty() {
            bp *= 2;
        } else if mv.id == "hex" && def_mon.status != Status::None {
            bp *= 2;
        } else if mv.id == "venoshock" && matches!(def_mon.status, Status::Psn | Status::Tox) {
            bp *= 2;
        } else if matches!(mv.id.as_str(), "lowkick" | "grassknot") {
            let w = self.dex.species[def_mon.species_idx].weight_kg;
            bp = if w < 10.0 { 20 } else if w < 25.0 { 40 } else if w < 50.0 { 60 } else if w < 100.0 { 80 } else if w < 200.0 { 100 } else { 120 };
        }
        let atk_ab = atk_mon.ability_id(&self.dex);
        if atk_ab == "technician" && bp <= 60 {
            bp = modify_frac(bp, 3, 2);
        }
        if atk_ab == "toughclaws" && mv.contact {
            bp = poke_round_4096(bp, 5325);
        }
        if atk_ab == "ironfist" && mv.punching {
            bp = poke_round_4096(bp, 4915);
        }
        if atk_ab == "strongjaw" && mv.biting {
            bp = modify_frac(bp, 3, 2);
        }
        if atk_ab == "sharpness" && mv.slicing {
            bp = modify_frac(bp, 3, 2);
        }
        if atk_ab == "reckless" && mv.recoil.is_some() {
            bp = poke_round_4096(bp, 4915);
        }
        if atk_ab == "sheerforce" && !mv.secondaries.is_empty() {
            bp = poke_round_4096(bp, 5325);
        }
        // Terrain power boost (1.3x = 5325/4096 in Gen 8+/Champions)
        if self.is_grounded(&atk_mon) {
            match (self.state.field.terrain, mv.move_type) {
                (Terrain::Electric, TypeId::Electric)
                | (Terrain::Grassy, TypeId::Grass)
                | (Terrain::Psychic, TypeId::Psychic) => {
                    bp = poke_round_4096(bp, 5325);
                }
                _ => {}
            }
        }
        if self.state.field.terrain == Terrain::Grassy
            && matches!(mv.id.as_str(), "earthquake" | "bulldoze" | "magnitude")
            && self.is_grounded(&def_mon)
        {
            bp = modify_frac(bp, 1, 2);
        }
        if self.state.field.terrain == Terrain::Misty && mv.move_type == TypeId::Dragon && self.is_grounded(&def_mon) {
            bp = modify_frac(bp, 1, 2);
        }
        // Type-boosting items (1.2x = 4915/4096) & Muscle Band / Wise Glasses (1.1x = 4505/4096) & Normal Gem (1.3x = 5325/4096)
        if Self::item_boosts_type(atk_mon.item_id(&self.dex), mv.move_type) {
            bp = poke_round_4096(bp, 4915);
        }
        if mv.category == MoveCategory::Physical && atk_mon.item_id(&self.dex) == "muscleband" {
            bp = poke_round_4096(bp, 4505);
        } else if mv.category == MoveCategory::Special && atk_mon.item_id(&self.dex) == "wiseglasses" {
            bp = poke_round_4096(bp, 4505);
        }
        if gem_active {
            bp = poke_round_4096(bp, 5325);
        }
        bp = bp.max(1);

        // Offensive & defensive stats
        let is_phys = mv.category == MoveCategory::Physical;
        let atk_stat_idx = mv.override_offensive_stat.map(|x| x as usize).unwrap_or(if is_phys { 1 } else { 3 });
        let def_stat_idx = mv.override_defensive_stat.map(|x| x as usize).unwrap_or(if is_phys { 2 } else { 4 });

        let atk_source = if mv.id == "foulplay" { &def_mon } else { &atk_mon };
        let mut atk_stage = atk_source.boosts[atk_stat_idx - 1];
        let mut def_stage = def_mon.boosts[def_stat_idx - 1];
        if is_crit {
            if atk_stage < 0 { atk_stage = 0; }
            if def_stage > 0 { def_stage = 0; }
        }
        if mv.ignore_defensive || atk_ab == "unaware" {
            def_stage = 0;
        }
        if def_mon.ability_id(&self.dex) == "unaware" {
            atk_stage = 0;
        }

        let mut attack = apply_boost(atk_source.stats[atk_stat_idx] as u32, atk_stage);
        let mut defense = apply_boost(def_mon.stats[def_stat_idx] as u32, def_stage);

        // Stat modifiers (items, abilities, weather)
        if is_phys && matches!(atk_ab, "hugepower" | "purepower") {
            attack = modify_frac(attack, 2, 1);
        }
        if is_phys && atk_ab == "guts" && atk_mon.status != Status::None {
            attack = modify_frac(attack, 3, 2);
        }
        if atk_mon.flash_fire_boost && mv.move_type == TypeId::Fire {
            attack = modify_frac(attack, 3, 2);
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
                attack = modify_frac(attack, 3, 2);
            }
        }
        if is_phys && atk_mon.item_id(&self.dex) == "choiceband" {
            attack = modify_frac(attack, 3, 2);
        }
        if !is_phys && atk_mon.item_id(&self.dex) == "choicespecs" {
            attack = modify_frac(attack, 3, 2);
        }
        if atk_mon.item_id(&self.dex) == "lightball"
            && self.dex.species[atk_mon.base_species_idx].base_species == "pikachu"
        {
            attack = modify_frac(attack, 2, 1);
        }
        if !is_phys && def_mon.item_id(&self.dex) == "assaultvest" {
            defense = modify_frac(defense, 3, 2);
        }
        if !is_phys && self.state.field.weather == Weather::Sand && def_mon.has_type(TypeId::Rock) {
            defense = modify_frac(defense, 3, 2);
        }
        if is_phys && self.state.field.weather == Weather::Snow && def_mon.has_type(TypeId::Ice) {
            defense = modify_frac(defense, 3, 2);
        }
        let def_ab = def_mon.ability_id(&self.dex);
        if is_phys && def_ab == "furcoat" {
            defense = modify_frac(defense, 2, 1);
        }
        if def_ab == "thickfat" && matches!(mv.move_type, TypeId::Fire | TypeId::Ice) {
            attack = modify_frac(attack, 1, 2);
        }
        if def_ab == "purifyingsalt" && mv.move_type == TypeId::Ghost {
            attack = modify_frac(attack, 1, 2);
        }

        attack = attack.max(1);
        defense = defense.max(1);

        // Core base damage: int(int(int(2 * L / 5 + 2) * P * A / D) / 50) + 2
        let lv_term = (2 * atk_mon.level as u32) / 5 + 2;
        let mut dmg = ((lv_term * bp * attack) / defense) / 50 + 2;

        // Weather damage modifier
        match (self.state.field.weather, mv.move_type) {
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

        // Type effectiveness (exact bit-shift / integer doubling & halving)
        let eff = self.move_effectiveness(mv, side, opp).unwrap_or(0);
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

        // Final modifiers (Screens, Life Orb, Expert Belt, Multiscale, Filter/Solid Rock, Ice Scales)
        let infiltrator = atk_ab == "infiltrator";
        if !is_crit && !infiltrator {
            let screen_mod = self.config.screen_modifier_4096();
            if is_phys && (self.state.sides[opp].reflect > 0 || self.state.sides[opp].aurora_veil > 0) {
                dmg = poke_round_4096(dmg, screen_mod);
            } else if !is_phys && (self.state.sides[opp].light_screen > 0 || self.state.sides[opp].aurora_veil > 0) {
                dmg = poke_round_4096(dmg, screen_mod);
            }
        }
        if atk_mon.item_id(&self.dex) == "lifeorb" {
            dmg = poke_round_4096(dmg, 5324);
        }
        if atk_mon.item_id(&self.dex) == "expertbelt" && eff > 0 {
            dmg = poke_round_4096(dmg, 4915);
        }
        if atk_mon.item_id(&self.dex) == "metronome" && atk_mon.metronome_count > 0 {
            const METRONOME_MODS: [u32; 6] = [4096, 4915, 5734, 6553, 7372, 8192];
            let m = METRONOME_MODS[atk_mon.metronome_count.min(5) as usize];
            dmg = poke_round_4096(dmg, m);
        }
        if matches!(def_ab, "multiscale" | "shadowshield") && def_mon.hp == def_mon.max_hp {
            dmg = modify_frac(dmg, 1, 2);
        }
        if matches!(def_ab, "filter" | "solidrock" | "prismarmor") && eff > 0 {
            dmg = modify_frac(dmg, 3, 4);
        }
        if def_ab == "icescales" && !is_phys {
            dmg = modify_frac(dmg, 1, 2);
        }
        if atk_ab == "tintedlens" && eff < 0 {
            dmg = modify_frac(dmg, 2, 1);
        }
        // 18 Type-Resist Berries (Chilan Berry on any Normal hit; 17 SE berries on eff > 0; skipped when hitting Substitute)
        let bypass_sub = mv.sound || matches!(atk_ab, "infiltrator" | "stalwart");
        let hits_sub = def_mon.substitute_hp > 0 && !bypass_sub;
        if !hits_sub {
            let def_item = def_mon.item_id(&self.dex);
            if Self::resist_berry_matches(def_item, mv.move_type, eff) {
                if let Some(def_id) = self.state.sides[opp].active[0] {
                    self.state.sides[opp].pokemon[def_id as usize].item_consumed = true;
                    self.emit_public(PkAIEvent::RevealItem {
                        side: opp as u8,
                        slot: 0,
                        mon_id: def_id,
                        item: def_item.to_string(),
                        state: ItemState::Consumed,
                    });
                }
                dmg = modify_frac(dmg, 1, 2);
            }
        }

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
        let Some(def_id) = self.state.sides[def_side].active[0] else { return (0, false) };
        let Some(atk_id) = self.state.sides[atk_side].active[0] else { return (0, false) };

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
                    side: def_side as u8,
                    slot: 0,
                    mon_id: def_id,
                    volatile: "substitute".to_string(),
                    active: false,
                });
            }
            // Air Balloon pops even when Substitute absorbs a Move hit (`onAfterSubDamage`)!
            if absorbed > 0
                && self.state.sides[def_side].pokemon[def_id as usize].item_id(&self.dex) == "airballoon"
            {
                self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                self.emit_public(PkAIEvent::RevealItem {
                    side: def_side as u8,
                    slot: 0,
                    mon_id: def_id,
                    item: "airballoon".to_string(),
                    state: ItemState::Removed,
                });
            }
            return (absorbed, true);
        }

        // Focus Sash, Sturdy, and Focus Band (10% survival on lethal move hit)
        {
            let hp_now = self.state.sides[def_side].pokemon[def_id as usize].hp;
            let max_hp_now = self.state.sides[def_side].pokemon[def_id as usize].max_hp;
            let def_ab_now = self.state.sides[def_side].pokemon[def_id as usize]
                .ability_id(&self.dex)
                .to_string();
            let def_item_now = self.state.sides[def_side].pokemon[def_id as usize]
                .item_id(&self.dex)
                .to_string();
            if dmg >= hp_now {
                if hp_now == max_hp_now && def_ab_now == "sturdy" {
                    dmg = hp_now - 1;
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: def_side as u8,
                        slot: 0,
                        mon_id: def_id,
                        ability: "sturdy".to_string(),
                    });
                } else if hp_now == max_hp_now && def_item_now == "focussash" {
                    dmg = hp_now - 1;
                    self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                    self.emit_public(PkAIEvent::RevealItem {
                        side: def_side as u8,
                        slot: 0,
                        mon_id: def_id,
                        item: "focussash".to_string(),
                        state: ItemState::Consumed,
                    });
                }
            }
        }

        let actual = self.apply_direct_damage(def_side, dmg, "move", is_crit, eff);

        // Fire-type damaging moves and defrost moves thaw a frozen target on hit
        if actual > 0
            && !self.state.sides[def_side].pokemon[def_id as usize].fainted
            && self.state.sides[def_side].pokemon[def_id as usize].status == Status::Frz
            && (mv.move_type == TypeId::Fire || mv.defrost)
        {
            self.state.sides[def_side].pokemon[def_id as usize].status = Status::None;
            self.state.sides[def_side].pokemon[def_id as usize].status_turns = 0;
            self.emit_public(PkAIEvent::CureStatus {
                side: def_side as u8,
                slot: 0,
                mon_id: def_id,
                status: "frz".to_string(),
                source: mv.id.clone(),
            });
        }

        (actual, false)
    }

    /// Exact Showdown `DamagingHit` triggers (runs AFTER `selfDrops` and `secondaries`,
    /// matching `sim/battle-actions.ts:1182`!).
    fn apply_damaging_hit_triggers(&mut self, atk_side: usize, def_side: usize, mv: &MoveData, eff: i8) {
        let Some(def_id) = self.state.sides[def_side].active[0] else { return };
        let Some(atk_id) = self.state.sides[atk_side].active[0] else { return };

        // Post-hit triggers on surviving defender
        if !self.state.sides[def_side].pokemon[def_id as usize].fainted {
            let def_ab = self.state.sides[def_side].pokemon[def_id as usize]
                .ability_id(&self.dex)
                .to_string();
            let def_item = self.state.sides[def_side].pokemon[def_id as usize]
                .item_id(&self.dex)
                .to_string();

            // Air Balloon pops on any damaging hit (`onDamagingHit`)
            if def_item == "airballoon" {
                self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                self.emit_public(PkAIEvent::RevealItem {
                    side: def_side as u8,
                    slot: 0,
                    mon_id: def_id,
                    item: "airballoon".to_string(),
                    state: ItemState::Removed,
                });
            }
            // Water Compaction (Mega Heatran in Reg M-D!): +2 Def when hit by Water
            if def_ab == "watercompaction" && mv.move_type == TypeId::Water {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: def_side as u8,
                    slot: 0,
                    mon_id: def_id,
                    ability: def_ab.clone(),
                });
                self.apply_stat_boost(def_side, 1, 2, false);
            }
            // Weakness Policy
            if def_item == "weaknesspolicy" && eff > 0 {
                self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                self.emit_public(PkAIEvent::RevealItem {
                    side: def_side as u8,
                    slot: 0,
                    mon_id: def_id,
                    item: "weaknesspolicy".to_string(),
                    state: ItemState::Consumed,
                });
                self.apply_stat_boost(def_side, 0, 2, false);
                self.apply_stat_boost(def_side, 2, 2, false);
            }
            // Sitrus / Oran Berry (skip during Knock Off so Knock Off removes item first)
            if mv.id != "knockoff" {
                self.check_hp_berries(def_side);
            }
        }

        // Contact triggers (Rocky Helmet, Rough Skin / Iron Barbs, Flame Body, Static)
        if mv.contact && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
            let def_item = self.state.sides[def_side].pokemon[def_id as usize]
                .item_id(&self.dex)
                .to_string();
            let def_ab = self.state.sides[def_side].pokemon[def_id as usize]
                .ability_id(&self.dex)
                .to_string();
            let atk_max = self.state.sides[atk_side].pokemon[atk_id as usize].max_hp;
            let atk_mg = self.state.sides[atk_side].pokemon[atk_id as usize].ability_id(&self.dex) == "magicguard";
            if !atk_mg && matches!(def_ab.as_str(), "roughskin" | "ironbarbs") {
                self.apply_direct_damage(atk_side, (atk_max / 8).max(1), &def_ab, false, 0);
            }
            if !atk_mg && def_item == "rockyhelmet" && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
                self.emit_public(PkAIEvent::RevealItem {
                    side: def_side as u8,
                    slot: 0,
                    mon_id: def_id,
                    item: "rockyhelmet".to_string(),
                    state: ItemState::Held,
                });
                self.apply_direct_damage(atk_side, (atk_max / 6).max(1), "rockyhelmet", false, 0);
            }
            if !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
                if def_ab == "flamebody" && self.rng.chance(3, 10) {
                    self.try_inflict_status(atk_side, Status::Brn, "flamebody");
                } else if def_ab == "static" && self.rng.chance(3, 10) {
                    self.try_inflict_status(atk_side, Status::Par, "static");
                }
            }
        }
    }

    fn apply_secondary(&mut self, atk_side: usize, def_side: usize, mv: &MoveData) {
        let Some(atk_id) = self.state.sides[atk_side].active[0] else { return };
        let Some(def_id) = self.state.sides[def_side].active[0] else { return };
        let atk_ab = self.state.sides[atk_side].pokemon[atk_id as usize].ability_id(&self.dex);
        let atk_item = self.state.sides[atk_side].pokemon[atk_id as usize].item_id(&self.dex);
        let def_item = self.state.sides[def_side].pokemon[def_id as usize].item_id(&self.dex);
        if def_item == "covertcloak" {
            return;
        }
        let serene_grace = atk_ab == "serenegrace";
        let sheer_force = atk_ab == "sheerforce";
        let has_native_flinch = mv
            .secondaries
            .iter()
            .any(|s| s.volatile_status.as_deref() == Some("flinch"));
        let kings_rock = atk_item == "kingsrock" && mv.category != MoveCategory::Status;

        // Native move secondaries (suppressed by Sheer Force)
        if !sheer_force {
            for sec in &mv.secondaries {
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
                if !def_fainted {
                    if let Some(st) = &sec.status {
                        self.try_inflict_status(def_side, Status::from_str(st), &mv.id);
                    }
                    if let Some(vs) = &sec.volatile_status {
                        if vs == "flinch"
                            && self.state.sides[def_side].pokemon[def_id as usize].ability_id(&self.dex) != "innerfocus"
                        {
                            self.state.sides[def_side].pokemon[def_id as usize].flinched = true;
                        } else if vs == "confusion"
                            && self.state.sides[def_side].pokemon[def_id as usize].confusion_turns == 0
                        {
                            self.state.sides[def_side].pokemon[def_id as usize].confusion_turns =
                                self.rng.random_range(2, 6) as u8;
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
                if !sec.self_boosts.is_empty() && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
                    for (i, &d) in sec.self_boosts.values.iter().enumerate() {
                        if d != 0 {
                            self.apply_stat_boost(atk_side, i, d, false);
                        }
                    }
                }
            }
        }

        // King's Rock (`onModifyMovePriority: -1` — adds 10% flinch secondary unless move already has flinch;
        // runs even after Sheer Force stripped native secondaries!)
        if kings_rock && (sheer_force || !has_native_flinch) {
            let mut chance = 10u32;
            if serene_grace {
                chance = 20;
            }
            let roll = self.rng.random(100);
            if roll < chance
                && !self.state.sides[def_side].pokemon[def_id as usize].fainted
                && self.state.sides[def_side].pokemon[def_id as usize].ability_id(&self.dex) != "innerfocus"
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
        let Some(mon_id) = self.state.sides[side].active[0] else { return 0 };
        // Exact Showdown `focusband.onDamage`: evaluates `randomChance(1, 10)` FIRST (before
        // checking `damage >= target.hp && effect?.effectType === "Move"`) on every damage event!
        if dmg > 0 && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            let is_fband = self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex) == "focusband";
            if is_fband {
                let proc_band = self.rng.chance(1, 10);
                let hp_now = self.state.sides[side].pokemon[mon_id as usize].hp;
                if proc_band && dmg >= hp_now && source == "move" {
                    dmg = hp_now.saturating_sub(1);
                    self.emit_public(PkAIEvent::RevealItem {
                        side: side as u8,
                        slot: 0,
                        mon_id,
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
            let died = mon.hp == 0;
            if died {
                mon.fainted = true;
                mon.is_active = false;
                mon.boosts = [0; 7];
                mon.status = Status::None;
                mon.status_turns = 0;
            }
            (actual, mon.hp, mon.max_hp, died)
        };
        self.emit_public(PkAIEvent::Damage {
            side: side as u8,
            slot: 0,
            mon_id,
            hp_num: hp,
            hp_den: max_hp,
            source: source.to_string(),
            crit,
            effectiveness,
        });
        if died {
            self.emit_public(PkAIEvent::Faint {
                side: side as u8,
                slot: 0,
                mon_id,
            });
        }
        actual
    }

    fn heal_mon(&mut self, side: usize, amt: u16, source: &str) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
        let (hp, max_hp, healed) = {
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            if mon.fainted || mon.hp >= mon.max_hp {
                return;
            }
            let before = mon.hp;
            mon.hp = (mon.hp + amt).min(mon.max_hp);
            (mon.hp, mon.max_hp, mon.hp > before)
        };
        if healed {
            self.emit_public(PkAIEvent::Heal {
                side: side as u8,
                slot: 0,
                mon_id,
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
        let Some(mon_id) = self.state.sides[side].active[0] else { return false };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.status != Status::None {
            return false;
        }
        if self.state.field.terrain == Terrain::Misty && self.is_grounded(mon) {
            return false;
        }
        if st == Status::Slp && self.state.field.terrain == Terrain::Electric && self.is_grounded(mon) {
            return false;
        }
        let ab = mon.ability_id(&self.dex);
        if ab == "purifyingsalt" {
            return false;
        }
        match st {
            Status::Brn if mon.has_type(TypeId::Fire) || ab == "waterveil" || ab == "thermalexchange" => return false,
            Status::Par if mon.has_type(TypeId::Electric) || ab == "limber" => return false,
            Status::Psn | Status::Tox if mon.has_type(TypeId::Poison) || mon.has_type(TypeId::Steel) || ab == "immunity" => return false,
            Status::Frz
                if mon.has_type(TypeId::Ice)
                    || ab == "magmaarmor"
                    || self.state.field.weather == Weather::Sun =>
            {
                return false
            }
            Status::Slp if ab == "insomnia" || ab == "vitalspirit" => return false,
            _ => {}
        }

        let turns = match st {
            Status::Slp => match self.config.status_ruleset {
                StatusRuleset::Champions => self.rng.sample(&[2u8, 3, 3]),
                StatusRuleset::Gen9Mainline => self.rng.random_range(2, 5) as u8,
            },
            Status::Frz => match self.config.status_ruleset {
                StatusRuleset::Champions => 3,
                StatusRuleset::Gen9Mainline => 0,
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
            side: side as u8,
            slot: 0,
            mon_id,
            status: st.as_str().to_string(),
            source: source.to_string(),
        });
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
            if self.dex.mega_table.contains_key(&(base_sp.clone(), item.id.clone())) {
                return false;
            }
        }
        true
    }

    fn apply_stat_boost(&mut self, side: usize, stat_idx: usize, mut delta: i8, from_foe: bool) -> bool {
        if delta == 0 || stat_idx >= 7 {
            return false;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else { return false };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return false;
        }
        let ab = mon.ability_id(&self.dex).to_string();
        if ab == "contrary" {
            delta = -delta;
        }
        if from_foe && delta < 0 {
            if matches!(ab.as_str(), "clearbody" | "whitesmoke" | "fullmetalbody")
                || (ab == "hypercutter" && stat_idx == 0)
                || mon.item_id(&self.dex) == "clearamulet"
            {
                return false;
            }
        }
        let actual = {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            let old = m.boosts[stat_idx];
            let new_val = (old + delta).clamp(-6, 6);
            m.boosts[stat_idx] = new_val;
            new_val - old
        };
        if actual != 0 {
            const NAMES: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "acc", "eva"];
            self.emit_public(PkAIEvent::Boost {
                side: side as u8,
                slot: 0,
                mon_id,
                stat: NAMES[stat_idx].to_string(),
                delta: actual,
            });
            if from_foe && actual < 0 {
                if ab == "defiant" {
                    self.apply_stat_boost(side, 0, 2, false);
                } else if ab == "competitive" {
                    self.apply_stat_boost(side, 2, 2, false);
                }
            }
            // Mirror Herb (`onFoeAfterBoost` — records foe's positive boosts to copy on next event boundary)
            if actual > 0 {
                let opp = 1 - side;
                if let Some(oid) = self.state.sides[opp].active[0] {
                    let omon = &self.state.sides[opp].pokemon[oid as usize];
                    if !omon.fainted && omon.item_id(&self.dex) == "mirrorherb" {
                        let om = &mut self.state.sides[opp].pokemon[oid as usize];
                        om.mirror_herb_boosts[stat_idx] =
                            om.mirror_herb_boosts[stat_idx].saturating_add(actual);
                        om.mirror_herb_ready = true;
                    }
                }
            }
            return true;
        }
        false
    }

    fn run_residual_phase(&mut self) {
        // 1. Weather countdown & Sandstorm chip
        if self.state.field.weather != Weather::None {
            if self.state.field.weather_turns > 0 {
                self.state.field.weather_turns -= 1;
            }
            if self.state.field.weather_turns == 0 {
                self.state.field.weather = Weather::None;
                self.emit_public(PkAIEvent::Weather {
                    weather: "none".to_string(),
                    source: "expire".to_string(),
                });
            } else if self.state.field.weather == Weather::Sand {
                for side in self.speed_ordered_sides() {
                    if let Some(mon) = self.state.sides[side].active_mon(0) {
                        if !mon.fainted
                            && !mon.has_type(TypeId::Rock)
                            && !mon.has_type(TypeId::Ground)
                            && !mon.has_type(TypeId::Steel)
                            && !matches!(mon.ability_id(&self.dex), "magicguard" | "sandrush" | "sandforce" | "sandveil")
                        {
                            let dmg = (mon.max_hp / 16).max(1);
                            self.apply_direct_damage(side, dmg, "sandstorm", false, 0);
                        }
                    }
                }
            }
        }

        // 2. Grassy Terrain heal & terrain expiry
        if self.state.field.terrain == Terrain::Grassy {
            for side in self.speed_ordered_sides() {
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
                    terrain: "none".to_string(),
                    source: "expire".to_string(),
                });
            }
        }

        // 3. Per-Pokemon residuals in speed order: Leftovers, Leech Seed, Status, Salt Cure, Orbs, Speed Boost
        for side in self.speed_ordered_sides() {
            let Some(mon_id) = self.state.sides[side].active[0] else { continue };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let item = self.state.sides[side].pokemon[mon_id as usize].item_id(&self.dex).to_string();
            let ab = self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex).to_string();
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let mg = ab == "magicguard";

            // Leftovers / Black Sludge
            if item == "leftovers" {
                self.heal_mon(side, (max_hp / 16).max(1), "leftovers");
            } else if item == "blacksludge" {
                if self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Poison) {
                    self.heal_mon(side, (max_hp / 16).max(1), "blacksludge");
                } else if !mg {
                    self.apply_direct_damage(side, (max_hp / 8).max(1), "blacksludge", false, 0);
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Leech Seed (+ Big Root 5324/4096; only drains if opposing active Pokémon is alive)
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
                    self.heal_mon(1 - side, heal, "leechseed");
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
                        let d = if ab == "heatproof" { (max_hp / 32).max(1) } else { (max_hp / 16).max(1) };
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
                            let d = ((max_hp as u32 * c as u32) / 16).max(1) as u16;
                            self.apply_direct_damage(side, d, "tox", false, 0);
                        }
                    }
                    _ => {}
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Salt Cure (Champions halves damage: 1/8 for Water/Steel, 1/16 others)
            if self.state.sides[side].pokemon[mon_id as usize].salt_cure && !mg {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                let ws = m.has_type(TypeId::Water) || m.has_type(TypeId::Steel);
                let denom = match self.config.status_ruleset {
                    StatusRuleset::Champions => if ws { 8 } else { 16 },
                    StatusRuleset::Gen9Mainline => if ws { 4 } else { 8 },
                };
                self.apply_direct_damage(side, (max_hp / denom).max(1), "saltcure", false, 0);
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }

            // Flame Orb / Toxic Orb activation (Reg M-D newly legal items)
            if item == "flameorb" {
                self.try_inflict_status(side, Status::Brn, "flameorb");
            } else if item == "toxicorb" {
                self.try_inflict_status(side, Status::Tox, "toxicorb");
            }

            // Speed Boost
            if ab == "speedboost" && !self.state.sides[side].pokemon[mon_id as usize].first_turn_active {
                self.apply_stat_boost(side, 4, 1, false);
            }

            // Taunt tick
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.taunt_turns = m.taunt_turns.saturating_sub(1);
        }

        // 4. Side condition & Trick Room tick
        for side in 0..2 {
            let sd = &mut self.state.sides[side];
            if sd.reflect > 0 {
                sd.reflect -= 1;
                if sd.reflect == 0 {
                    self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "reflect".to_string(), layers: 0 });
                }
            }
            if self.state.sides[side].light_screen > 0 {
                self.state.sides[side].light_screen -= 1;
                if self.state.sides[side].light_screen == 0 {
                    self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "lightscreen".to_string(), layers: 0 });
                }
            }
            if self.state.sides[side].aurora_veil > 0 {
                self.state.sides[side].aurora_veil -= 1;
                if self.state.sides[side].aurora_veil == 0 {
                    self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "auroraveil".to_string(), layers: 0 });
                }
            }
            if self.state.sides[side].tailwind > 0 {
                self.state.sides[side].tailwind -= 1;
                if self.state.sides[side].tailwind == 0 {
                    self.emit_public(PkAIEvent::SideCondition { side: side as u8, condition: "tailwind".to_string(), layers: 0 });
                }
            }
        }
        if self.state.field.trick_room > 0 {
            self.state.field.trick_room -= 1;
            if self.state.field.trick_room == 0 {
                self.emit_public(PkAIEvent::FieldEffect { effect: "trickroom".to_string(), active: false });
            }
        }

        // 5. Residual volatile duration ticks (`protect`, `stall`, `gem` — Showdown's
        // `fieldEvent('Residual')` speedSort shuffles tied residual volatile handlers!).
        let mut res_volatiles: Vec<(i32, u8)> = Vec::new();
        for side in 0..2 {
            let spe = self.effective_action_speed(side);
            if let Some(mon) = self.state.sides[side].active_mon(0) {
                if !mon.fainted {
                    if mon.protected {
                        res_volatiles.push((spe, 0)); // protect duration=1
                    }
                    if mon.stall_turns > 0 {
                        res_volatiles.push((spe, 1)); // stall duration=2
                    }
                    if mon.gem_volatile {
                        res_volatiles.push((spe, 2)); // gem duration=1
                    }
                }
            }
        }
        if res_volatiles.len() > 1 {
            res_volatiles.sort_by(|a, b| b.0.cmp(&a.0));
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
        for side in 0..2 {
            if let Some(mon) = self.state.sides[side].active_mon_mut(0) {
                mon.gem_volatile = false;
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
    }

    fn check_switch_in_items(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return;
        }
        if mon.item_id(&self.dex) == "airballoon" && self.state.field.gravity == 0 {
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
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
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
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
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: item_name.to_string(),
                state: ItemState::Consumed,
            });
            self.apply_stat_boost(side, stat_idx, 1, false);
        }
    }

    fn check_status_berries(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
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
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: item_name.clone(),
                state: ItemState::Consumed,
            });
            self.emit_public(PkAIEvent::CureStatus {
                side: side as u8,
                slot: 0,
                mon_id,
                status: st.as_str().to_string(),
                source: item_name,
            });
        }
    }

    fn check_confusion_berries(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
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
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: item_name,
                state: ItemState::Consumed,
            });
        }
    }

    fn check_leppa_berry(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed || mon.item_id(&self.dex) != "leppaberry" {
            return;
        }
        let zero_slot = mon.moves.iter().position(|ms| ms.pp == 0);
        if let Some(slot) = zero_slot {
            let add_pp = if mon.ability_id(&self.dex) == "ripen" { 20 } else { 10 };
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.item_consumed = true;
            let ms = &mut m.moves[slot];
            ms.pp = (ms.pp + add_pp).min(ms.max_pp);
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: "leppaberry".to_string(),
                state: ItemState::Consumed,
            });
        }
    }

    fn check_mental_herb(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed || mon.item_id(&self.dex) != "mentalherb" {
            return;
        }
        if mon.taunt_turns > 0 {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.item_consumed = true;
            m.taunt_turns = 0;
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: "mentalherb".to_string(),
                state: ItemState::Consumed,
            });
            self.emit_public(PkAIEvent::Volatile {
                side: side as u8,
                slot: 0,
                mon_id,
                volatile: "taunt".to_string(),
                active: false,
            });
        }
    }

    fn check_hp_berries(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else { return };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.item_consumed {
            return;
        }
        let item = mon.item_id(&self.dex);
        let hp = mon.hp;
        let max_hp = mon.max_hp;
        if item == "sitrusberry" && hp * 2 <= max_hp {
            self.state.sides[side].pokemon[mon_id as usize].item_consumed = true;
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: "sitrusberry".to_string(),
                state: ItemState::Consumed,
            });
            self.heal_mon(side, (max_hp / 4).max(1), "sitrusberry");
        } else if item == "oranberry" && hp * 2 <= max_hp {
            self.state.sides[side].pokemon[mon_id as usize].item_consumed = true;
            self.emit_public(PkAIEvent::RevealItem {
                side: side as u8,
                slot: 0,
                mon_id,
                item: "oranberry".to_string(),
                state: ItemState::Consumed,
            });
            self.heal_mon(side, 10, "oranberry");
        }
    }

    fn flush_reactive_herbs(&mut self) {
        for side in 0..2 {
            let Some(mon_id) = self.state.sides[side].active[0] else { continue };
            let mon = &self.state.sides[side].pokemon[mon_id as usize];
            if mon.fainted || mon.item_consumed {
                continue;
            }
            let item = mon.item_id(&self.dex);
            if item == "whiteherb" {
                let has_neg = mon.boosts.iter().any(|&b| b < 0);
                if has_neg {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.item_consumed = true;
                    for b in &mut m.boosts {
                        if *b < 0 {
                            *b = 0;
                        }
                    }
                    self.emit_public(PkAIEvent::RevealItem {
                        side: side as u8,
                        slot: 0,
                        mon_id,
                        item: "whiteherb".to_string(),
                        state: ItemState::Consumed,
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
                self.emit_public(PkAIEvent::RevealItem {
                    side: side as u8,
                    slot: 0,
                    mon_id,
                    item: "mirrorherb".to_string(),
                    state: ItemState::Consumed,
                });
                // Apply copied boosts directly (cannot re-trigger opponent's Mirror Herb!)
                const NAMES: [&str; 7] = ["atk", "def", "spa", "spd", "spe", "acc", "eva"];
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
                            side: side as u8,
                            slot: 0,
                            mon_id,
                            stat: NAMES[st_i].to_string(),
                            delta: actual,
                        });
                    }
                }
            }
        }
    }

    fn drag_in_random(&mut self, side: usize) {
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
