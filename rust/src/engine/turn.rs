//! Turn sequencing, phase resolution, speed/priority sorting, and event-loop updates.

use crate::dex::{Dex, MoveCategory, MoveData, TypeId};
use crate::dispatch::{AbilityRule, ItemRule, MoveRule};
use crate::pkai::{EndReason, GimmickChoice, ItemState, Phase, PkAIAction, PkAIEvent, Slot};
use crate::state::{PokemonState, ProtectKind, Status, Terrain, Weather};

use super::{apply_boost, modify_frac, pk_mon, pk_side, BattleCore, QueuedAction, QueuedKind};

impl<const TRACKERS: usize> BattleCore<TRACKERS> {
    pub(super) fn resolve_team_preview(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
        let bring = self.config.shape.bring_size as usize;
        let mut orders = [[0u8; 3]; 2];
        for (side, action) in actions.iter().enumerate() {
            let order = match action {
                PkAIAction::TeamSelect { order } => order,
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
            for (k, m) in order.iter().enumerate() {
                orders[side][k] = m.as_u8();
            }
        }
        self.resolve_team_preview_orders(orders)
    }

    pub(super) fn resolve_team_preview_orders(
        &mut self,
        orders: [[u8; 3]; 2],
    ) -> Result<(), String> {
        let bring = self.config.shape.bring_size as usize;
        for (side, order) in orders.iter().enumerate() {
            let team_len = self.state.sides[side].pokemon.len();
            let mut seen = [false; 6];
            for &mid in &order[..bring] {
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
            self.state.sides[side].party_order.clear();
            self.state.sides[side]
                .party_order
                .extend_from_slice(&order[..bring]);
            for &mid in &order[..bring] {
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
        self.emit_public(|_| PkAIEvent::Turn { turn: 1 });
        self.emit_requests();
        Ok(())
    }

    pub(super) fn resolve_force_switch(
        &mut self,
        dex: &Dex,
        actions: [PkAIAction; 2],
    ) -> Result<(), String> {
        let both_forcing =
            self.state.sides[0].pending_force_switch && self.state.sides[1].pending_force_switch;
        if both_forcing {
            let s0 = self.effective_action_speed(0);
            let s1 = self.effective_action_speed(1);
            if s0 == s1 {
                // `BattleQueue.sort` tie-break for simultaneous `instaswitch` actions
                let _ = self.rng.random(2);
            }
        }
        self.queue_has_more = self.mid_turn_pivot;
        let mut switched_buf = [0usize; 2];
        let mut switched_len = 0usize;
        for (side, action) in actions.iter().enumerate() {
            if !self.state.sides[side].pending_force_switch {
                continue;
            }
            let to_mon = match action {
                PkAIAction::Switch { to_mon, .. } | PkAIAction::Revive { to_mon, .. } => {
                    to_mon.as_u8()
                }
                other => {
                    return Err(format!(
                        "expected Switch/Revive for side {side}, got {other:?}"
                    ))
                }
            };
            if self.state.sides[side].revival_blessing_pending {
                let valid = self.state.sides[side]
                    .pokemon
                    .get(to_mon as usize)
                    .is_some_and(|p| p.brought && p.fainted);
                if !valid {
                    return Err(format!(
                        "mon_id {to_mon} is not a legal revive target for side {side}"
                    ));
                }
                self.state.sides[side].pending_force_switch = false;
                self.state.sides[side].revival_blessing_pending = false;
                let (hp, max_hp) = {
                    let m = &mut self.state.sides[side].pokemon[to_mon as usize];
                    m.fainted = false;
                    m.status = Status::None;
                    m.status_turns = 0;
                    m.toxic_counter = 0;
                    m.hp = (m.max_hp / 2).max(1);
                    (m.hp, m.max_hp)
                };
                self.emit_public(|_| PkAIEvent::Revive {
                    side: pk_side(side),
                    mon_id: pk_mon(to_mon),
                    hp_num: hp,
                    hp_den: max_hp,
                });
                self.each_event_update();
                continue;
            }
            if !self.state.sides[side].is_bench_alive(to_mon) {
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
            self.switch_in_mon(side, to_mon, reason, false);
            switched_buf[switched_len] = side;
            switched_len += 1;
        }
        let switched_sides = &switched_buf[..switched_len];

        if !switched_sides.is_empty() {
            if switched_sides.len() == 2 && self.cached_speed[0] == self.cached_speed[1] {
                // `BattleQueue.insertChoice` tie-break for the two queued `runSwitch` actions
                let _ = self.rng.random(2);
            }
            // End of last `instaswitch` action (`battle.js:2399`): `Trace` on newly-switched mons runs in `runSwitch` below!
            let mut skip_trace = [false; 2];
            for &s in switched_sides {
                skip_trace[s] = true;
            }
            self.each_event_update_skip_trace(skip_trace);
            // `BattleActions.runSwitch` (`speedSort(getAllActive(true))` + `fieldEvent('SwitchIn')`:
            // Healing Wish -> Entry Hazards -> Switch-in Abilities!)
            self.trigger_simultaneous_switch_in_abilities(switched_sides);
            for &s in switched_sides {
                self.check_switch_in_items(s);
            }
            self.flush_reactive_herbs();
            if self.check_winner().is_none() {
                // End of `runSwitch` action (`battle.js:2399`) — skipped if hazards ended the battle!
                self.each_event_update();
            }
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
            // Note: if entry hazards fainted the pivot replacement, Showdown does NOT pause for
            // another mid-turn ForceSwitch — remaining queued actions run against the fainted slot
            // (`[notarget]`) and end-of-turn `check_terminal_or_force_switch` requests the replacement!
            self.mid_turn_pivot = false;
            let mut rem = std::mem::take(&mut self.pending_queue);
            if matches!(rem.first().map(|q| &q.kind), Some(QueuedKind::Move { .. })) {
                self.update_cached_speeds();
                for item in &mut rem {
                    item.speed = self.cached_speed[item.side];
                }
                self.sort_queue(&mut rem);
            }
            return self.execute_action_queue(dex, rem);
        }

        // Check if entry hazards caused a faint
        if self.check_terminal_or_force_switch() {
            self.emit_requests();
            return Ok(());
        }

        self.advance_to_next_turn();
        Ok(())
    }

    pub(super) fn resolve_turn(
        &mut self,
        dex: &Dex,
        actions: [PkAIAction; 2],
    ) -> Result<(), String> {
        // Reset per-turn flags
        self.pending_instruct_side = None;
        self.round_used_this_turn = false;
        self.queued_move_idx = [None, None];
        for side_state in &mut self.state.sides {
            side_state.quick_guard = false;
            side_state.wide_guard = false;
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
                mon.electrify = false;
                mon.round_boosted = false;
                mon.focus_punch_state = 0;
                mon.beak_blast_charging = false;
                mon.counter_kind = 0;
                mon.counter_damage = 0;
                mon.last_damaged_this_turn = 0;
            }
        }

        // Build ActionQueue (`commitChoices` refreshes cached speeds first)
        self.update_cached_speeds();
        // Outside a pivot the pending queue is empty. Reuse its allocation across turns.
        let mut queue = std::mem::take(&mut self.pending_queue);
        debug_assert!(queue.is_empty());
        queue.reserve(4);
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
                            if let Some(mega_sp) = self.config.can_mega_evolve(
                                &self.dex,
                                mon,
                                self.state.sides[side].mega_used,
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
                    let frac_prio = self.fractional_priority(side, Some(move_slot));
                    let queued_mid = self.state.sides[side].active[0].unwrap_or(0);
                    let chosen_mv_idx: Option<usize> =
                        self.state.sides[side].active_mon(0).and_then(|p| {
                            if let Some(tt_idx) = p.two_turn_move_idx {
                                Some(tt_idx)
                            } else if p.must_recharge {
                                None
                            } else {
                                p.moves_slice().get(move_slot as usize).map(|ms| ms.index())
                            }
                        });
                    self.queued_move_idx[side] = chosen_mv_idx;
                    let chosen_mv_id = chosen_mv_idx.map(|i| self.dex.moves[i].rule);
                    // Showdown `battle-queue.js`: `beforeTurnCallback` (`order=5`: Counter / Mirror Coat)
                    // and `priorityChargeCallback` (`order=107`: Focus Punch / Beak Blast / Chilly Reception).
                    match chosen_mv_id {
                        Some(MoveRule::Counter) => {
                            queue.push(QueuedAction {
                                side,
                                order: 5,
                                priority: 0,
                                fractional_priority: 0,
                                speed,
                                kind: QueuedKind::BeforeTurnMove {
                                    mon_id: queued_mid,
                                    kind: 1,
                                },
                            });
                        }
                        Some(MoveRule::MirrorCoat) => {
                            queue.push(QueuedAction {
                                side,
                                order: 5,
                                priority: 0,
                                fractional_priority: 0,
                                speed,
                                kind: QueuedKind::BeforeTurnMove {
                                    mon_id: queued_mid,
                                    kind: 2,
                                },
                            });
                        }
                        Some(MoveRule::FocusPunch) => {
                            queue.push(QueuedAction {
                                side,
                                order: 107,
                                priority: 0,
                                fractional_priority: 0,
                                speed,
                                kind: QueuedKind::PriorityChargeMove {
                                    mon_id: queued_mid,
                                    kind: 1,
                                },
                            });
                        }
                        Some(MoveRule::BeakBlast) => {
                            queue.push(QueuedAction {
                                side,
                                order: 107,
                                priority: 0,
                                fractional_priority: 0,
                                speed,
                                kind: QueuedKind::PriorityChargeMove {
                                    mon_id: queued_mid,
                                    kind: 2,
                                },
                            });
                        }
                        Some(MoveRule::ChillyReception) => {
                            queue.push(QueuedAction {
                                side,
                                order: 107,
                                priority: 0,
                                fractional_priority: 0,
                                speed,
                                kind: QueuedKind::PriorityChargeMove {
                                    mon_id: queued_mid,
                                    kind: 3,
                                },
                            });
                        }
                        _ => {}
                    }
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
                }
                PkAIAction::Struggle { .. } => {
                    let queued_mid = self.state.sides[side].active[0].unwrap_or(0);
                    let frac_prio = self.fractional_priority(side, None);
                    queue.push(QueuedAction {
                        side,
                        order: 200,
                        priority: 0,
                        fractional_priority: frac_prio,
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
        // Between the two sorts only Trace can change speed. Preserve every tie
        // draw even when there are no updates to the action order.
        let trace_possible = self.state.sides.iter().any(|side| {
            side.active_mon(0)
                .is_some_and(|m| !m.fainted && self.eff_ability_rule(m) == AbilityRule::Trace)
        });
        if trace_possible {
            self.each_event_update();
            self.each_event_update();
        } else if self.cached_speed[0] == self.cached_speed[1]
            && self
                .state
                .sides
                .iter()
                .all(|side| side.active_mon(0).is_some_and(|m| !m.fainted))
        {
            self.rng.random(2);
            self.rng.random(2);
        }
        if matches!(
            queue.first().map(|q| &q.kind),
            Some(QueuedKind::Move { .. })
        ) {
            if trace_possible {
                self.update_cached_speeds();
                for rem in &mut queue {
                    rem.speed = self.cached_speed[rem.side];
                }
            }
            if trace_possible || self.cached_speed[0] == self.cached_speed[1] {
                self.sort_queue(&mut queue);
            }
        }
        self.execute_action_queue(dex, queue)
    }

    pub(super) fn execute_action_queue(
        &mut self,
        dex: &Dex,
        mut queue: Vec<QueuedAction>,
    ) -> Result<(), String> {
        // Execute queue dynamically (re-evaluating speed after Mega / paralysis / Tailwind / Trick Room)
        let mut idx = 0;
        while idx < queue.len() {
            let item = queue[idx];
            idx += 1;
            // In Showdown, `{ choice: "residual" }` stays at the back of `this.queue` until `run_residual_phase` pops it.
            self.queue_has_more = true;

            match item.kind {
                QueuedKind::BeforeTurnMove {
                    mon_id: queued_mon_id,
                    kind,
                } => {
                    let ok = self.state.sides[item.side].active[0].is_some_and(|aid| {
                        aid == queued_mon_id
                            && !self.state.sides[item.side].pokemon[aid as usize].fainted
                    });
                    if ok {
                        let m = &mut self.state.sides[item.side].pokemon[queued_mon_id as usize];
                        m.counter_kind = kind;
                        m.counter_damage = 0;
                        self.each_event_update();
                    }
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
                QueuedKind::PriorityChargeMove {
                    mon_id: queued_mon_id,
                    kind,
                } => {
                    let ok = self.state.sides[item.side].active[0].is_some_and(|aid| {
                        aid == queued_mon_id
                            && !self.state.sides[item.side].pokemon[aid as usize].fainted
                    });
                    if ok {
                        let m = &mut self.state.sides[item.side].pokemon[queued_mon_id as usize];
                        match kind {
                            1 => m.focus_punch_state = 1,
                            2 => m.beak_blast_charging = true,
                            3 => m.chilly_reception_vol = true,
                            _ => {}
                        }
                        self.each_event_update();
                    }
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
                QueuedKind::Switch { to_mon } => {
                    self.each_event_update(); // `runPursuitActivation` `eachEvent('Update')` before switch-out
                    self.trigger_switch_out_abilities(item.side);
                    self.switch_in_mon(item.side, to_mon, "switch", false);
                    let mut skip_trace = [false; 2];
                    skip_trace[item.side] = true;
                    self.each_event_update_skip_trace(skip_trace); // end of `switch` action (before `runSwitch` Trace!)
                    self.each_event_update_pre_faint(); // `runSwitch` speedSort(getAllActive(true))
                    self.check_healing_wish(item.side);
                    self.apply_entry_hazards(item.side);
                    self.trigger_switch_in_ability(item.side);
                    self.check_switch_in_items(item.side);
                    self.flush_reactive_herbs();
                    if self.check_winner().is_none() {
                        self.each_event_update(); // end of `runSwitch` action
                    }
                    if matches!(
                        queue.get(idx).map(|q| &q.kind),
                        Some(QueuedKind::Move { .. })
                    ) {
                        self.update_cached_speeds();
                        for rem in &mut queue[idx..] {
                            rem.speed = self.cached_speed[rem.side];
                            if let QueuedKind::Move {
                                move_slot,
                                is_struggle,
                                ..
                            } = rem.kind
                            {
                                rem.priority = if is_struggle {
                                    0
                                } else {
                                    self.move_priority(rem.side, move_slot)
                                };
                            }
                        }
                        self.sort_queue(&mut queue[idx..]);
                    }
                }
                QueuedKind::MegaEvo {
                    mon_id,
                    target_species_idx,
                } => {
                    self.perform_mega_evolution(item.side, mon_id, target_species_idx);
                    // Exact Showdown `formeChange -> setSpecies`: sets raw `pokemon.speed = stats[5]`
                    // (without boosts/Scarf) until `updateSpeed()` runs before `BattleQueue.sort`!
                    self.cached_speed[item.side] =
                        self.state.sides[item.side].pokemon[mon_id as usize].stats[5] as i32;
                    self.flush_reactive_herbs();
                    self.each_event_update(); // end of `megaEvo` action
                                              // Recompute speeds AND priorities of remaining actions (Gen 8+/Champions uses post-Mega speed & ability priority!)
                    if matches!(
                        queue.get(idx).map(|q| &q.kind),
                        Some(QueuedKind::Move { .. })
                    ) {
                        self.update_cached_speeds();
                        for rem in &mut queue[idx..] {
                            rem.speed = self.cached_speed[rem.side];
                            if let QueuedKind::Move {
                                move_slot,
                                is_struggle,
                                ..
                            } = rem.kind
                            {
                                rem.priority = if is_struggle {
                                    0
                                } else {
                                    self.move_priority(rem.side, move_slot)
                                };
                            }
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
                            // Champions `encore.onStart`: Mental Herb holders keep their chosen move.
                            if mon.encore_turns > 0
                                && self.eff_item_rule(mon) != ItemRule::MentalHerb
                            {
                                if let Some(em_idx) = mon.encore_move_idx {
                                    if let Some(eslot) = mon
                                        .moves_slice()
                                        .iter()
                                        .position(|ms| ms.index() == em_idx && ms.pp > 0)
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
                                    if om.must_recharge {
                                        return Some((MoveCategory::Status, 0));
                                    }
                                    let ms = om.moves_slice().get(oslot? as usize)?;
                                    return Some((self.dex.moves[ms.index()].category, q.priority));
                                }
                            }
                            None
                        });
                    let switch_flags =
                        self.execute_move(dex, item.side, eff_slot, eff_struggle, opp_pending_move);
                    if let Some((side, id)) = self.cancel_queued_move.take() {
                        if let Some(offset) = queue[idx..].iter().position(|q| {
                            q.side == side as usize
                                && matches!(q.kind, QueuedKind::Move { mon_id, .. } if mon_id == id)
                        }) {
                            queue.remove(idx + offset);
                            self.queued_move_idx[side as usize] = None;
                        }
                    }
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
                        queue.clear();
                        self.pending_queue = queue;
                        self.mid_turn_pivot = false;
                        self.finish_battle("ko");
                        self.emit_requests();
                        return Ok(());
                    }
                    self.each_event_update(); // end of `move` action (`runAction:2399`)
                                              // Instruct prioritizes target's last move immediately!
                    if let Some(inst_side) = self.pending_instruct_side.take() {
                        if let Some(tmon) = self.state.sides[inst_side].active_mon(0) {
                            if !tmon.fainted {
                                if let Some(lidx) = tmon.last_move_idx {
                                    if let Some(slot_i) = tmon
                                        .moves_slice()
                                        .iter()
                                        .position(|ms| ms.index() == lidx && ms.pp > 0)
                                    {
                                        queue.insert(
                                            idx,
                                            QueuedAction {
                                                side: inst_side,
                                                order: 199,
                                                priority: 0,
                                                fractional_priority: 0,
                                                speed: self.cached_speed[inst_side],
                                                kind: QueuedKind::Move {
                                                    mon_id: tmon.mon_id,
                                                    move_slot: Some(slot_i as u8),
                                                    is_struggle: false,
                                                },
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }
                    // Mid-turn switches (U-turn / Volt Switch / Flip Turn / Parting Shot / Eject Button / Emergency Exit):
                    // Note: in Gen 9 / Champions Showdown, U-turn hitting Eject Button / Emergency Exit sets switchFlag on BOTH sides!
                    let mut any_mid_switch = false;
                    for (p_side, &flag) in switch_flags.iter().enumerate() {
                        let ee = self.state.sides[p_side]
                            .active_mon_mut(0)
                            .is_some_and(|m| std::mem::take(&mut m.emergency_exit_pending));
                        if (flag || ee)
                            && (self.state.sides[p_side].revival_blessing_pending
                                || self.state.sides[p_side].has_bench_alive())
                        {
                            self.state.sides[p_side].pending_force_switch = true;
                            any_mid_switch = true;
                        }
                    }
                    if any_mid_switch {
                        // Showdown `battle.js:2424`: `runPursuitActivation` runs `eachEvent('Update')`
                        // before emitting the mid-turn pivot switch request — SKIPPED for Baton Pass
                        // (`skipPursuit = true`) and Revival Blessing!
                        let skip_pursuit = self.state.sides.iter().any(|s| {
                            s.pending_force_switch
                                && (s.pending_baton_pass
                                    || s.pending_shed_tail_sub > 0
                                    || s.revival_blessing_pending)
                        });
                        if !skip_pursuit {
                            self.each_event_update();
                        }
                        queue.drain(..idx);
                        queue.retain(|q| !self.state.sides[q.side].pending_force_switch);
                        self.pending_queue = queue;
                        self.mid_turn_pivot = true;
                        self.state.phase = Phase::ForceSwitch;
                        self.emit_requests();
                        return Ok(());
                    }
                    // Update speeds & priorities before next `move` (`battle.js:2443-2449`)
                    if matches!(
                        queue.get(idx).map(|q| &q.kind),
                        Some(QueuedKind::Move { .. })
                    ) {
                        self.update_cached_speeds();
                        for rem in &mut queue[idx..] {
                            rem.speed = self.cached_speed[rem.side];
                            if let QueuedKind::Move {
                                move_slot,
                                is_struggle,
                                ..
                            } = rem.kind
                            {
                                rem.priority = if is_struggle {
                                    0
                                } else {
                                    self.move_priority(rem.side, move_slot)
                                };
                            }
                        }
                        self.sort_queue(&mut queue[idx..]);
                    }
                }
            }

            if self.check_winner().is_some() {
                queue.clear();
                self.pending_queue = queue;
                self.mid_turn_pivot = false;
                self.finish_battle("ko");
                self.emit_requests();
                return Ok(());
            }
        }

        queue.clear();
        self.pending_queue = queue;
        // Residual phase
        let res_hp_before = [
            self.state.sides[0].active_mon(0).map_or(0, |m| m.hp),
            self.state.sides[1].active_mon(0).map_or(0, |m| m.hp),
        ];
        self.queue_has_more = false;
        self.run_residual_phase(dex);
        // Exact Showdown `battle.js:2401`: run `EmergencyExit` for any active mon damaged during residual!
        for (s, &orig_hp) in res_hp_before.iter().enumerate() {
            self.check_emergency_exit(s, orig_hp);
        }

        if self.check_terminal_or_force_switch() {
            self.emit_requests();
            return Ok(());
        }

        self.advance_to_next_turn();
        Ok(())
    }

    pub(super) fn advance_to_next_turn(&mut self) {
        if self.state.field.turn >= self.config.max_turns {
            self.finish_battle("turn_limit");
            self.emit_requests();
            return;
        }
        for side in 0..2 {
            if let Some(mon) = self.state.sides[side].active_mon_mut(0) {
                mon.first_turn_active = false;
                mon.newly_switched = false;
                mon.active_turns = mon.active_turns.saturating_add(1);
                mon.used_item_this_turn = false;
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
                    if mon.torment {
                        n_disable += 1;
                    }
                    if n_disable > 1 {
                        let mut dummy = [0u8; 8];
                        self.rng.shuffle(&mut dummy[..n_disable], 0, n_disable);
                    }
                    // Exact Showdown `battle.js:1447`: `runEvent('TrapPokemon', pokemon)` shuffles when
                    // >=2 trapping volatiles on `pokemon` share speed (e.g. `trapped` + `partiallytrapped`).
                    let mut n_trap = 0usize;
                    if mon.trapped_by_move || mon.no_retreat {
                        n_trap += 1;
                    }
                    if mon.partially_trapped_turns > 0 {
                        n_trap += 1;
                    }
                    if mon.ingrain {
                        n_trap += 1;
                    }
                    if mon.octolock {
                        n_trap += 1;
                    }
                    if n_trap > 1 {
                        let mut dummy = [0u8; 8];
                        self.rng.shuffle(&mut dummy[..n_trap], 0, n_trap);
                    }
                }
            }
        }
        self.state.field.turn += 1;
        self.state.phase = Phase::Turn;
        self.emit_public(|engine| PkAIEvent::Turn {
            turn: engine.state.field.turn,
        });
        self.emit_requests();
    }

    pub(super) fn check_winner(&self) -> Option<u8> {
        let eliminated = |side: usize| {
            let team = &self.state.sides[side];
            !team.active_mon(0).is_some_and(|m| m.brought && !m.fainted)
                && !team.pokemon.iter().any(|m| m.brought && !m.fainted)
        };
        match (eliminated(0), eliminated(1)) {
            (true, true) => {
                if let Some(last_fnt) = self.state.last_fainted_side {
                    Some(last_fnt)
                } else {
                    Some(2) // tie sentinel
                }
            }
            (true, false) => Some(1),
            (false, true) => Some(0),
            (false, false) => None,
        }
    }

    /// Official Pokémon Judge Tiebreaker at `max_turns`:
    /// 1. Remaining unfainted brought Pokémon count
    /// 2. Remaining team HP percentage (`sum(hp) / sum(max_hp)` across all brought Pokémon,
    ///    compared via exact `u64` cross-multiplication with zero floating-point drift)
    /// 3. Total raw remaining HP (`sum(hp)` across all brought Pokémon)
    /// 4. Exact tie -> `None` (draw)
    pub(super) fn judge_turn_limit_winner(&self) -> Option<u8> {
        let mut alive = [0u8; 2];
        let mut cur_hp = [0u64; 2];
        let mut max_hp = [0u64; 2];
        for s in 0..2 {
            for p in &self.state.sides[s].pokemon {
                if !p.brought {
                    continue;
                }
                max_hp[s] += p.max_hp as u64;
                if !p.fainted {
                    alive[s] += 1;
                    cur_hp[s] += p.hp as u64;
                }
            }
        }
        if alive[0] != alive[1] {
            return Some(if alive[0] > alive[1] { 0 } else { 1 });
        }
        let lhs = cur_hp[0] * max_hp[1];
        let rhs = cur_hp[1] * max_hp[0];
        if lhs != rhs {
            return Some(if lhs > rhs { 0 } else { 1 });
        }
        if cur_hp[0] != cur_hp[1] {
            return Some(if cur_hp[0] > cur_hp[1] { 0 } else { 1 });
        }
        None
    }

    pub(super) fn finish_battle(&mut self, reason: &'static str) {
        let w = if reason == "turn_limit" {
            self.check_winner()
                .filter(|&x| x < 2)
                .or_else(|| self.judge_turn_limit_winner())
        } else {
            self.check_winner().filter(|&x| x < 2)
        };
        self.conclude(w, reason);
    }

    pub(super) fn conclude(&mut self, w: Option<u8>, reason: &'static str) {
        self.state.winner = w;
        self.state.end_reason = Some(reason);
        self.state.phase = Phase::Terminal;
        self.emit_public(|engine| PkAIEvent::EndBattle {
            winner: w.map(|s| pk_side(s as usize)),
            turns: engine.state.field.turn,
            reason: EndReason::parse(reason),
        });
    }

    pub(super) fn check_terminal_or_force_switch(&mut self) -> bool {
        if self.check_winner().is_some() {
            self.finish_battle("ko");
            return true;
        }
        let mut need_switch = false;
        for side_state in &mut self.state.sides {
            let ee = side_state
                .active_mon_mut(0)
                .is_some_and(|m| std::mem::take(&mut m.emergency_exit_pending));
            let active_dead = side_state.active_mon(0).is_none_or(|p| p.fainted);
            if (active_dead || ee) && side_state.has_bench_alive() {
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
    pub(super) fn sort_queue(&mut self, items: &mut [QueuedAction]) {
        if items.len() <= 1 {
            return;
        }
        let compare = |a: &QueuedAction, b: &QueuedAction| {
            a.order
                .cmp(&b.order)
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| b.fractional_priority.cmp(&a.fractional_priority))
                .then_with(|| b.speed.cmp(&a.speed))
        };
        // Most singles queues have exactly two actions. Keep the tie shuffle draw.
        if items.len() == 2 {
            match compare(&items[0], &items[1]) {
                std::cmp::Ordering::Greater => items.swap(0, 1),
                std::cmp::Ordering::Equal => self.rng.shuffle(items, 0, 2),
                std::cmp::Ordering::Less => {}
            }
            return;
        }
        items.sort_by(compare);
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

    pub(super) fn effective_weather(&self) -> Weather {
        if self.state.field.weather == Weather::None {
            return Weather::None;
        }
        for s in 0..2 {
            if let Some(m) = self.state.sides[s].active_mon(0) {
                if !m.fainted
                    && matches!(
                        self.eff_ability_rule(m),
                        AbilityRule::CloudNine | AbilityRule::AirLock
                    )
                {
                    return Weather::None;
                }
            }
        }
        self.state.field.weather
    }

    /// Pokémon-scoped effective weather (`pokemon.js::effectiveWeather`: Mega Sol -> Sun, Utility Umbrella -> None).
    pub(super) fn effective_weather_for(&self, side: usize) -> Weather {
        let mut w = self.effective_weather();
        if let Some(m) = self.state.sides[side].active_mon(0) {
            if !m.fainted {
                if self.eff_ability_rule(m) == AbilityRule::MegaSol {
                    return Weather::Sun;
                }
                if matches!(w, Weather::Sun | Weather::Rain)
                    && self.eff_item_rule(m) == ItemRule::UtilityUmbrella
                {
                    w = Weather::None;
                }
            }
        }
        w
    }

    pub(super) fn effective_speed_raw(&self, side: usize) -> u32 {
        let Some(mon) = self.state.sides[side].active_mon(0) else {
            return 0;
        };
        let mut spe = apply_boost(mon.stats[5] as u32, mon.boosts[4]);
        let ab = self.eff_ability_rule(mon);
        let item = self.eff_item_rule(mon);

        // Weather, terrain, status, Unburden, Slow Start speed abilities
        match ab {
            AbilityRule::SwiftSwim if self.effective_weather() == Weather::Rain => {
                spe = modify_frac(spe, 2, 1)
            }
            AbilityRule::Chlorophyll if self.effective_weather() == Weather::Sun => {
                spe = modify_frac(spe, 2, 1)
            }
            AbilityRule::SandRush if self.effective_weather() == Weather::Sand => {
                spe = modify_frac(spe, 2, 1)
            }
            AbilityRule::SlushRush if self.effective_weather() == Weather::Snow => {
                spe = modify_frac(spe, 2, 1)
            }
            AbilityRule::SurgeSurfer if self.state.field.terrain == Terrain::Electric => {
                spe = modify_frac(spe, 2, 1)
            }
            AbilityRule::Unburden if mon.unburden && item == ItemRule::Absent => {
                spe = modify_frac(spe, 2, 1)
            }
            AbilityRule::QuickFeet if mon.status != Status::None => spe = modify_frac(spe, 3, 2),
            AbilityRule::SlowStart if mon.slow_start_turns > 0 => spe = modify_frac(spe, 1, 2),
            _ => {}
        }
        if item == ItemRule::ChoiceScarf {
            spe = modify_frac(spe, 3, 2);
        } else if item == ItemRule::IronBall {
            spe = modify_frac(spe, 1, 2);
        }
        if self.state.sides[side].tailwind > 0 {
            spe = modify_frac(spe, 2, 1);
        }
        if mon.status == Status::Par && ab != AbilityRule::QuickFeet {
            spe = modify_frac(spe, 1, 2);
        }
        spe.min(10_000)
    }

    /// Trick Room-aware action speed (Champions removes Trick Room underflow: `speed = -speed`).
    pub(super) fn effective_action_speed(&self, side: usize) -> i32 {
        let raw = self.effective_speed_raw(side) as i32;
        if self.state.field.trick_room > 0 {
            -raw
        } else {
            raw
        }
    }

    /// Quick Draw rolls before Quick Claw and only for attacking moves (including Struggle).
    fn fractional_priority(&mut self, side: usize, slot: Option<u8>) -> i8 {
        let Some(mon) = self.state.sides[side].active_mon(0) else {
            return 0;
        };
        let ability = self.eff_ability_rule(mon);
        let mon_id = pk_mon(mon.mon_id);
        if ability == AbilityRule::QuickDraw
            && !slot
                .and_then(|i| mon.moves_slice().get(i as usize))
                .is_some_and(|ms| self.dex.moves[ms.index()].category == MoveCategory::Status)
            && self.rng.chance(3, 10)
        {
            self.emit_public(|_| PkAIEvent::RevealAbility {
                side: pk_side(side),
                slot: Slot::A,
                mon_id,
                ability: "quickdraw".to_string(),
            });
            return 1;
        }
        if self.eff_item_rule(mon) == ItemRule::QuickClaw && self.rng.chance(1, 5) {
            self.emit_public(|_| PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id,
                item: "quickclaw".to_string(),
                state: ItemState::Held,
            });
            return 1;
        }
        if ability == AbilityRule::Stall {
            -1
        } else {
            0
        }
    }

    pub(super) fn move_priority(&self, side: usize, move_slot: Option<u8>) -> i16 {
        let Some(slot) = move_slot else { return 0 };
        let Some(mon) = self.state.sides[side].active_mon(0) else {
            return 0;
        };
        if mon.must_recharge {
            return 0;
        }
        let mv_idx = if let Some(tt_idx) = mon.two_turn_move_idx {
            tt_idx
        } else {
            let Some(ms) = mon.moves_slice().get(slot as usize) else {
                return 0;
            };
            ms.index()
        };
        let mv = &self.dex.moves[mv_idx];
        let mut prio = mv.priority as i16;
        let ab = self.eff_ability_rule(mon);
        if ab == AbilityRule::Prankster && mv.category == MoveCategory::Status {
            prio += 1;
        }
        if ab == AbilityRule::GaleWings && mv.move_type == TypeId::Flying && mon.hp == mon.max_hp {
            prio += 1;
        }
        if mv.rule == MoveRule::GrassyGlide
            && self.state.field.terrain == Terrain::Grassy
            && self.is_grounded(mon)
        {
            prio += 1;
        }
        prio
    }

    pub(super) fn is_grounded(&self, mon: &PokemonState) -> bool {
        if self.state.field.gravity > 0
            || mon.ingrain
            || mon.smack_down
            || mon.roost_grounded
            || self.eff_item_rule(mon) == ItemRule::IronBall
        {
            return true;
        }
        if mon.has_type(TypeId::Flying) {
            return false;
        }
        // Showdown `Pokemon.isGrounded`: `hasAbility` & `ignoringItem` check `isActive` (so benched
        // Future Sight casters with Levitate / Air Balloon count as grounded for Psychic Terrain!).
        if mon.is_active
            && matches!(
                self.eff_ability_rule(mon),
                AbilityRule::Levitate | AbilityRule::Eelevate
            )
        {
            return false;
        }
        if mon.magnet_rise_turns > 0 {
            return false;
        }
        if mon.is_active && self.eff_item_rule(mon) == ItemRule::AirBalloon {
            return false;
        }
        true
    }

    pub(super) fn update_cached_speeds(&mut self) {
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
    pub(super) fn each_event_update(&mut self) {
        self.each_event_update_skip_trace([false; 2]);
    }

    pub(super) fn each_event_update_skip_trace(&mut self, skip_trace: [bool; 2]) {
        if self.cached_speed[0] == self.cached_speed[1]
            && self
                .state
                .sides
                .iter()
                .all(|side| side.active_mon(0).is_some_and(|m| !m.fainted))
        {
            let _ = self.rng.random(2);
        }
        // Trace (`onUpdate`): fires whenever a Trace mon is on field facing a newly traceable foe!
        for (s, &skip) in skip_trace.iter().enumerate() {
            if skip {
                continue;
            }
            if self.state.sides[s]
                .active_mon(0)
                .is_some_and(|p| !p.fainted && self.eff_ability_rule(p) == AbilityRule::Trace)
            {
                self.try_trace_ability(s);
            }
        }
    }

    /// Pre-`resolveFaints` `eachEvent('Update')` (Showdown `hitStepMoveHitLoop:581`): a Pokémon
    /// that dropped to 0 HP during this hit is not yet marked `fainted`, so it remains in `getAllActive()`
    /// with its pre-faint cached `pokemon.speed`.
    pub(super) fn each_event_update_pre_faint(&mut self) {
        if self.state.sides[0].active[0].is_some()
            && self.state.sides[1].active[0].is_some()
            && self.cached_speed[0] == self.cached_speed[1]
        {
            let _ = self.rng.random(2);
        }
    }

    pub(super) fn finish_locked_move_on_abort(&mut self, side: usize, mon_id: u8, mv: &MoveData) {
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
            self.emit_public(|_| PkAIEvent::Volatile {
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

    pub(super) fn drag_in_random(&mut self, side: usize) {
        // Suction Cups & Guard Dog block forced phazing (`onDragOut`)
        if self.state.sides[side]
            .active_mon(0)
            .is_some_and(|p| matches!(p.ability_id(&self.dex), "suctioncups" | "guarddog"))
        {
            return;
        }
        // Matches Showdown `getRandomSwitchable`: alive bench mons in current `party_order` slice [1..]
        let candidates = self.state.sides[side]
            .party_order
            .iter()
            .skip(1)
            .copied()
            .filter(|&mid| !self.state.sides[side].pokemon[mid as usize].fainted);
        let Some(chosen) = self.rng.sample_candidates(candidates) else {
            return;
        };
        self.trigger_switch_out_abilities(side);
        self.switch_in_mon(side, chosen, "drag", false);
        self.each_event_update_pre_faint(); // `runSwitch` speedSort
        self.check_healing_wish(side);
        self.apply_entry_hazards(side);
        self.trigger_switch_in_ability(side);
        self.check_switch_in_items(side);
    }

    pub(super) fn speed_ordered_sides(&mut self) -> [usize; 2] {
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
