//! Turn sequencing, phase resolution, speed/priority sorting, and event-loop updates.

use crate::dex::{MoveCategory, MoveData, TypeId};
use crate::pkai::{EndReason, GimmickChoice, ItemState, Phase, PkAIAction, PkAIEvent, Slot};
use crate::state::{PokemonState, ProtectKind, Status, Terrain, Weather};

use super::{apply_boost, modify_frac, pk_mon, pk_side, BattleEngine, QueuedAction, QueuedKind};

impl BattleEngine {
    pub(super) fn resolve_team_preview(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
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

    pub(super) fn resolve_force_switch(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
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
        let mut switched_sides = Vec::new();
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
                self.emit_public(PkAIEvent::Revive {
                    side: pk_side(side),
                    mon_id: pk_mon(to_mon),
                    hp_num: hp,
                    hp_den: max_hp,
                });
                self.each_event_update();
                continue;
            }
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
            self.switch_in_mon(side, to_mon, reason, false);
            switched_sides.push(side);
        }

        if !switched_sides.is_empty() {
            if switched_sides.len() == 2 && self.cached_speed[0] == self.cached_speed[1] {
                // `BattleQueue.insertChoice` tie-break for the two queued `runSwitch` actions
                let _ = self.rng.random(2);
            }
            // End of last `instaswitch` action (`battle.js:2399`): `Trace` on newly-switched mons runs in `runSwitch` below!
            let mut skip_trace = [false; 2];
            for &s in &switched_sides {
                skip_trace[s] = true;
            }
            self.each_event_update_skip_trace(skip_trace);
            // `BattleActions.runSwitch` (`speedSort(getAllActive(true))` + `fieldEvent('SwitchIn')`:
            // Healing Wish -> Entry Hazards -> Switch-in Abilities!)
            self.trigger_simultaneous_switch_in_abilities(&switched_sides);
            for &s in &switched_sides {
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

    pub(super) fn resolve_turn(&mut self, actions: [PkAIAction; 2]) -> Result<(), String> {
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
                    let mut frac_prio = 0i8;
                    // Exact Showdown battle-queue.ts:249: Quick Claw / Quick Draw / Stall `onFractionalPriority`
                    // Quick Draw runs on non-Status moves (30%), Quick Claw runs on all moves (20%), Stall returns -0.1
                    let (ab_id, item_id, is_status_mv) = self.state.sides[side]
                        .active_mon(0)
                        .map(|p| {
                            let is_st = p.moves_slice().get(move_slot as usize).is_some_and(|ms| {
                                self.dex.moves[ms.move_idx].category == MoveCategory::Status
                            });
                            (
                                self.eff_ability_id(p).to_string(),
                                self.eff_item_id(p).to_string(),
                                is_st,
                            )
                        })
                        .unwrap_or_default();
                    if ab_id == "quickdraw" && !is_status_mv && self.rng.chance(3, 10) {
                        frac_prio = 1;
                        if let Some(mid) = self.state.sides[side].active[0] {
                            self.emit_public(PkAIEvent::RevealAbility {
                                side: pk_side(side),
                                slot: Slot::A,
                                mon_id: pk_mon(mid),
                                ability: "quickdraw".to_string(),
                            });
                        }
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
                    let chosen_mv_idx: Option<usize> =
                        self.state.sides[side].active_mon(0).and_then(|p| {
                            if let Some(tt_idx) = p.two_turn_move_idx {
                                Some(tt_idx)
                            } else if p.must_recharge {
                                None
                            } else {
                                p.moves_slice()
                                    .get(move_slot as usize)
                                    .map(|ms| ms.move_idx)
                            }
                        });
                    self.queued_move_idx[side] = chosen_mv_idx;
                    let chosen_mv_id: Option<&str> =
                        chosen_mv_idx.map(|i| self.dex.moves[i].id.as_str());
                    // Showdown `battle-queue.js`: `beforeTurnCallback` (`order=5`: Counter / Mirror Coat)
                    // and `priorityChargeCallback` (`order=107`: Focus Punch / Beak Blast / Chilly Reception).
                    match chosen_mv_id {
                        Some("counter") => {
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
                        Some("mirrorcoat") => {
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
                        Some("focuspunch") => {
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
                        Some("beakblast") => {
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
                        Some("chillyreception") => {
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
                    let mut frac_prio = 0i8;
                    let (ab_id, item_id) = self.state.sides[side]
                        .active_mon(0)
                        .map(|p| {
                            (
                                self.eff_ability_id(p).to_string(),
                                self.eff_item_id(p).to_string(),
                            )
                        })
                        .unwrap_or_default();
                    if ab_id == "quickdraw" && self.rng.chance(3, 10) {
                        frac_prio = 1;
                        if let Some(mid) = self.state.sides[side].active[0] {
                            self.emit_public(PkAIEvent::RevealAbility {
                                side: pk_side(side),
                                slot: Slot::A,
                                mon_id: pk_mon(mid),
                                ability: "quickdraw".to_string(),
                            });
                        }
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

    pub(super) fn execute_action_queue(
        &mut self,
        mut queue: Vec<QueuedAction>,
    ) -> Result<(), String> {
        // Execute queue dynamically (re-evaluating speed after Mega / paralysis / Tailwind / Trick Room)
        let mut idx = 0;
        while idx < queue.len() {
            let item = queue[idx].clone();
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
                            if mon.encore_turns > 0 && self.eff_item_id(mon) != "mentalherb" {
                                if let Some(em_idx) = mon.encore_move_idx {
                                    if let Some(eslot) = mon
                                        .moves_slice()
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
                                    if om.must_recharge {
                                        return Some((MoveCategory::Status, 0));
                                    }
                                    let ms = om.moves_slice().get(oslot? as usize)?;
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
                                              // Instruct prioritizes target's last move immediately!
                    if let Some(inst_side) = self.pending_instruct_side.take() {
                        if let Some(tmon) = self.state.sides[inst_side].active_mon(0) {
                            if !tmon.fainted {
                                if let Some(lidx) = tmon.last_move_idx {
                                    if let Some(slot_i) = tmon
                                        .moves_slice()
                                        .iter()
                                        .position(|ms| ms.move_idx == lidx && ms.pp > 0)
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
                                || !self.state.sides[p_side].bench_alive_mon_ids().is_empty())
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
                self.pending_queue.clear();
                self.mid_turn_pivot = false;
                self.finish_battle("ko");
                self.emit_requests();
                return Ok(());
            }
        }

        // Residual phase
        let res_hp_before = [
            self.state.sides[0].active_mon(0).map_or(0, |m| m.hp),
            self.state.sides[1].active_mon(0).map_or(0, |m| m.hp),
        ];
        self.queue_has_more = false;
        self.run_residual_phase();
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
        self.emit_public(PkAIEvent::Turn {
            turn: self.state.field.turn,
        });
        self.emit_requests();
    }

    pub(super) fn check_winner(&self) -> Option<u8> {
        let a0 = self.state.sides[0].alive_brought_count();
        let a1 = self.state.sides[1].alive_brought_count();
        match (a0 == 0, a1 == 0) {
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

    pub(super) fn finish_battle(&mut self, reason: &str) {
        let w = if reason == "turn_limit" {
            self.check_winner()
                .filter(|&x| x < 2)
                .or_else(|| self.judge_turn_limit_winner())
        } else {
            self.check_winner().filter(|&x| x < 2)
        };
        self.state.winner = w;
        self.state.end_reason = Some(reason.to_string());
        self.state.phase = Phase::Terminal;
        self.emit_public(PkAIEvent::EndBattle {
            winner: w.map(|s| pk_side(s as usize)),
            turns: self.state.field.turn,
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
            if (active_dead || ee) && !side_state.bench_alive_mon_ids().is_empty() {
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

    pub(super) fn effective_weather(&self) -> Weather {
        for s in 0..2 {
            if let Some(m) = self.state.sides[s].active_mon(0) {
                if !m.fainted && matches!(self.eff_ability_id(m), "cloudnine" | "airlock") {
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
                if self.eff_ability_id(m) == "megasol" {
                    return Weather::Sun;
                }
                if matches!(w, Weather::Sun | Weather::Rain)
                    && self.eff_item_id(m) == "utilityumbrella"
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
        let ab = self.eff_ability_id(mon);
        let item = self.eff_item_id(mon);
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
    pub(super) fn effective_action_speed(&self, side: usize) -> i32 {
        let raw = self.effective_speed_raw(side) as i32;
        if self.state.field.trick_room > 0 {
            -raw
        } else {
            raw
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
            ms.move_idx
        };
        let mv = &self.dex.moves[mv_idx];
        let mut prio = mv.priority as i16;
        let ab = self.eff_ability_id(mon);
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

    pub(super) fn is_grounded(&self, mon: &PokemonState) -> bool {
        if self.state.field.gravity > 0
            || mon.ingrain
            || mon.smack_down
            || mon.roost_grounded
            || self.eff_item_id(mon) == "ironball"
        {
            return true;
        }
        if mon.has_type(TypeId::Flying) {
            return false;
        }
        // Showdown `Pokemon.isGrounded`: `hasAbility` & `ignoringItem` check `isActive` (so benched
        // Future Sight casters with Levitate / Air Balloon count as grounded for Psychic Terrain!).
        if mon.is_active && matches!(self.eff_ability_id(mon), "levitate" | "eelevate") {
            return false;
        }
        if mon.magnet_rise_turns > 0 {
            return false;
        }
        if mon.is_active && self.eff_item_id(mon) == "airballoon" {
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
        let alive0 = self.state.sides[0]
            .active_mon(0)
            .is_some_and(|p| !p.fainted);
        let alive1 = self.state.sides[1]
            .active_mon(0)
            .is_some_and(|p| !p.fainted);
        if alive0 && alive1 && self.cached_speed[0] == self.cached_speed[1] {
            let _ = self.rng.random(2);
        }
        // Trace (`onUpdate`): fires whenever a Trace mon is on field facing a newly traceable foe!
        for (s, &skip) in skip_trace.iter().enumerate() {
            if skip {
                continue;
            }
            if self.state.sides[s]
                .active_mon(0)
                .is_some_and(|p| !p.fainted && self.eff_ability_id(p) == "trace")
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

    pub(super) fn drag_in_random(&mut self, side: usize) {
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
