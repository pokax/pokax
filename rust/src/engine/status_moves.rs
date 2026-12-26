//! Non-targeted and targeted status move handlers.

use crate::dex::{MoveData, TypeId};
use crate::pkai::{ItemState, PkAIEvent, PokeType, Slot, TargetRef};
use crate::state::{Status, Terrain, Weather};

use super::{
    apply_boost, modify_frac, pk_boosts, pk_mon, pk_side, pk_status, pk_type, poke_round_4096,
    BattleEngine,
};

impl BattleEngine {
    pub(super) fn execute_non_targeted_status(
        &mut self,
        side: usize,
        mon_id: u8,
        mv: &MoveData,
        bounced: bool,
    ) -> (bool, bool) {
        let opp = 1 - side;
        if !bounced {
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
        }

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
                let item = self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize]);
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
                                && self.eff_ability_id(m) != "soundproof"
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
            "acupressure" => {
                let mut elig = [0usize; 7];
                let mut cnt = 0usize;
                let boosts = self.state.sides[side].pokemon[mon_id as usize].boosts;
                for (i, &b) in boosts.iter().enumerate() {
                    if b < 6 {
                        elig[cnt] = i;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    return (false, false);
                }
                let chosen = self.rng.sample(&elig[..cnt]);
                self.apply_stat_boost(side, chosen, 2, false);
                return (true, false);
            }
            "allyswitch" => {
                // `onPrepareHit` manages consecutive `allyswitch` stall counter BEFORE `onHit` fails in Singles!
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if m.ally_switch_turns == 0 {
                    m.ally_switch_counter = 3;
                    m.ally_switch_turns = 2;
                } else {
                    let c = m.ally_switch_counter.max(1) as u32;
                    if self.rng.chance(1, c) {
                        let m2 = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m2.ally_switch_counter = (m2.ally_switch_counter * 3).min(729);
                        m2.ally_switch_turns = 2;
                    } else {
                        let m2 = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m2.ally_switch_counter = 0;
                        m2.ally_switch_turns = 0;
                    }
                }
                // `onHit` always returns `NOT_FAIL` in Singles (`gameType !== 'doubles'`)
                return (false, false);
            }
            "aquaring" => {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if m.aqua_ring {
                    return (false, false);
                }
                m.aqua_ring = true;
                return (true, false);
            }
            "ingrain" => {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if m.ingrain {
                    return (false, false);
                }
                m.ingrain = true;
                return (true, false);
            }
            "magnetrise" => {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if m.magnet_rise_turns > 0 {
                    return (false, false);
                }
                m.magnet_rise_turns = 5;
                return (true, false);
            }
            "minimize" => {
                let ok = self.apply_stat_boost(side, 6, 2, false);
                self.state.sides[side].pokemon[mon_id as usize].minimize = true;
                return (ok, false);
            }
            "noretreat" => {
                let is_ghost =
                    self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Ghost);
                {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.no_retreat = true;
                    if !is_ghost {
                        m.trapped_by_move = true;
                    }
                }
                for i in 0..5 {
                    self.apply_stat_boost(side, i, 1, false);
                }
                return (true, false);
            }
            "stockpile" => {
                let layers = self.state.sides[side].pokemon[mon_id as usize].stockpile_layers;
                if layers >= 3 {
                    return (false, false);
                }
                let (cur_def, cur_spd) = {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.stockpile_layers += 1;
                    (m.boosts[1], m.boosts[3])
                };
                self.apply_stat_boost(side, 1, 1, false);
                self.apply_stat_boost(side, 3, 1, false);
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if m.boosts[1] != cur_def {
                    m.stockpile_def -= 1;
                }
                if m.boosts[3] != cur_spd {
                    m.stockpile_spd -= 1;
                }
                return (true, false);
            }
            "swallow" => {
                let (layers, max_hp, hp, s_def, s_spd) = {
                    let m = &self.state.sides[side].pokemon[mon_id as usize];
                    (
                        m.stockpile_layers,
                        m.max_hp,
                        m.hp,
                        m.stockpile_def,
                        m.stockpile_spd,
                    )
                };
                if layers == 0 {
                    return (false, false);
                }
                let healed = if hp < max_hp
                    && self.state.sides[side].pokemon[mon_id as usize].heal_block_turns == 0
                {
                    let amt = match layers {
                        1 => poke_round_4096(max_hp as u32, 1024),
                        2 => poke_round_4096(max_hp as u32, 2048),
                        _ => max_hp as u32,
                    }
                    .max(1) as u16;
                    self.heal_mon(side, amt, "swallow");
                    true
                } else {
                    false
                };
                {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.stockpile_layers = 0;
                    m.stockpile_def = 0;
                    m.stockpile_spd = 0;
                }
                if s_def != 0 {
                    self.apply_stat_boost(side, 1, s_def, false);
                }
                if s_spd != 0 {
                    self.apply_stat_boost(side, 3, s_spd, false);
                }
                return (healed, false);
            }
            "powertrick" => {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.power_trick = !m.power_trick;
                m.stats.swap(1, 2);
                return (true, false);
            }
            "imprison" => {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if m.imprison {
                    return (false, false);
                }
                m.imprison = true;
                return (true, false);
            }
            "conversion" => {
                let first_type = self.state.sides[side].pokemon[mon_id as usize]
                    .moves_slice()
                    .first()
                    .map(|ms| self.dex.moves[ms.move_idx].move_type)
                    .unwrap_or(TypeId::Typeless);
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if first_type == TypeId::Typeless || m.has_type(first_type) {
                    return (false, false);
                }
                m.types = [first_type, first_type];
                m.has_second_type = false;
                m.added_type = None;
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    types: vec![pk_type(first_type)],
                    added: false,
                });
                return (true, false);
            }
            "batonpass" => {
                if self.state.sides[side].bench_alive_mon_ids().is_empty() {
                    return (false, false);
                }
                self.state.sides[side].pending_baton_pass = true;
                return (true, true);
            }
            "revivalblessing" => {
                let has_fainted = self.state.sides[side]
                    .pokemon
                    .iter()
                    .any(|p| p.brought && p.fainted);
                if !has_fainted {
                    return (false, false);
                }
                self.state.sides[side].revival_blessing_pending = true;
                return (true, true);
            }
            "stuffcheeks" => {
                // Exact Showdown `stuffcheeks`: eats berry first (`eatItem(true)`), then attempts +2 Def.
                // Even if Def is already +6, berry is consumed and move returns `NOT_FAIL` (`true`).
                let bidx = self.consume_held_item(side, mon_id);
                let Some(idx) = bidx else {
                    return (false, false);
                };
                let bname = self.dex.items[idx].id.clone();
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: bname,
                    state: ItemState::Consumed,
                });
                self.apply_berry_eat_effect(side, idx, false);
                let _ = self.apply_stat_boost(side, 1, 2, false);
                return (true, false);
            }
            "recycle" => {
                let restore = {
                    let m = &self.state.sides[side].pokemon[mon_id as usize];
                    if m.active_item_idx().is_some() {
                        None
                    } else {
                        m.last_item_idx
                    }
                };
                let Some(ridx) = restore else {
                    return (false, false);
                };
                {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.item_idx = Some(ridx);
                    m.item_consumed = false;
                    m.last_item_idx = None;
                }
                let rname = self.dex.items[ridx].id.clone();
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: rname,
                    state: ItemState::Held,
                });
                self.check_switch_in_items(side);
                return (true, false);
            }
            "magneticflux" => {
                let ab = self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]);
                if !matches!(ab, "plus" | "minus") {
                    return (false, false);
                }
                let a = self.apply_stat_boost(side, 1, 1, false);
                let b = self.apply_stat_boost(side, 3, 1, false);
                return (a || b, false);
            }
            "courtchange" => {
                let any = self.state.sides.iter().any(|s| {
                    s.stealth_rock
                        || s.spikes > 0
                        || s.toxic_spikes > 0
                        || s.sticky_web
                        || s.reflect > 0
                        || s.light_screen > 0
                        || s.aurora_veil > 0
                        || s.tailwind > 0
                        || s.safeguard > 0
                });
                if !any {
                    return (false, false);
                }
                let (s0, s1) = self.state.sides.split_at_mut(1);
                let (a, b) = (&mut s0[0], &mut s1[0]);
                std::mem::swap(&mut a.stealth_rock, &mut b.stealth_rock);
                std::mem::swap(&mut a.spikes, &mut b.spikes);
                std::mem::swap(&mut a.toxic_spikes, &mut b.toxic_spikes);
                std::mem::swap(&mut a.sticky_web, &mut b.sticky_web);
                std::mem::swap(&mut a.reflect, &mut b.reflect);
                std::mem::swap(&mut a.light_screen, &mut b.light_screen);
                std::mem::swap(&mut a.aurora_veil, &mut b.aurora_veil);
                std::mem::swap(&mut a.tailwind, &mut b.tailwind);
                std::mem::swap(&mut a.safeguard, &mut b.safeguard);
                return (true, false);
            }
            "teatime" => {
                let order = self.speed_ordered_sides();
                let mut targets = Vec::with_capacity(2);
                for &s in &order {
                    if let Some(mid) = self.state.sides[s].active[0] {
                        let m = &self.state.sides[s].pokemon[mid as usize];
                        if !m.fainted && m.semi_invuln == crate::state::SemiInvuln::None {
                            let is_berry = self.eff_item_id(m);
                            if !is_berry.is_empty()
                                && m.active_item_idx()
                                    .is_some_and(|i| self.dex.items[i].is_berry)
                            {
                                targets.push((s, mid));
                            }
                        }
                    }
                }
                if targets.is_empty() {
                    return (false, false);
                }
                for (s, mid) in targets {
                    let bidx = self.consume_held_item(s, mid);
                    if let Some(idx) = bidx {
                        let bname = self.dex.items[idx].id.clone();
                        self.emit_public(PkAIEvent::RevealItem {
                            side: pk_side(s),
                            slot: Slot::A,
                            mon_id: pk_mon(mid),
                            item: bname,
                            state: ItemState::Consumed,
                        });
                        self.apply_berry_eat_effect(s, idx, false);
                    }
                }
                return (true, false);
            }
            "quickguard" => {
                self.state.sides[side].quick_guard = true;
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.protect_counter = m.protect_counter.saturating_add(1);
                m.stall_turns = 2;
                return (true, false);
            }
            "wideguard" => {
                self.state.sides[side].wide_guard = true;
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.protect_counter = m.protect_counter.saturating_add(1);
                m.stall_turns = 2;
                return (true, false);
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
                    self.eff_ability_id(m).to_string(),
                    self.is_grounded(m),
                )
            };
            let uproar_active = (0..2).any(|s| {
                self.state.sides[s]
                    .active_mon(0)
                    .is_some_and(|am| !am.fainted && am.uproar_turns > 0)
            });
            let ab_blocks_rest = matches!(
                ab.as_str(),
                "insomnia" | "vitalspirit" | "purifyingsalt" | "sweetveil" | "comatose"
            ) || (ab == "leafguard"
                && self.effective_weather() == Weather::Sun);
            let rest_blocked = hp >= max_hp
                || cur_status == Status::Slp
                || uproar_active
                || ab_blocks_rest
                || (matches!(self.state.field.terrain, Terrain::Electric | Terrain::Misty)
                    && grounded);
            if rest_blocked {
                if ab_blocks_rest && hp < max_hp && cur_status != Status::Slp && !uproar_active {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab,
                    });
                }
                return (false, false);
            }
            // Exact Showdown `rest.onHit`: calls `setStatus("slp")` (which invokes `slp.onStart`
            // and draws sleep duration RNG), then overwrites `statusState.time = 3` and heals to full!
            let _ = self.config.roll_sleep_turns(&mut self.rng);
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
            let item = self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize]);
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
            let turns = if self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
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
            // Gravity `onFieldStart` cancels Fly / Bounce (semi-invulnerable Sky) and Magnet Rise
            for sd in &mut self.state.sides {
                if let Some(m) = sd.active_mon_mut(0) {
                    if !m.fainted {
                        if m.semi_invuln == crate::state::SemiInvuln::Sky {
                            m.semi_invuln = crate::state::SemiInvuln::None;
                            m.two_turn_move_idx = None;
                            m.two_turn_turns = 0;
                        }
                        m.magnet_rise_turns = 0;
                    }
                }
            }
            self.emit_public(PkAIEvent::FieldEffect {
                effect: "gravity".to_string(),
                active: true,
                duration: None,
            });
        } else if mv.pseudo_weather.as_deref() == Some("magicroom") {
            let active = self.state.field.magic_room == 0;
            self.state.field.magic_room = if active { 5 } else { 0 };
            self.emit_public(PkAIEvent::FieldEffect {
                effect: "magicroom".to_string(),
                active,
                duration: None,
            });
        } else if mv.pseudo_weather.as_deref() == Some("wonderroom") {
            let active = self.state.field.wonder_room == 0;
            self.state.field.wonder_room = if active { 5 } else { 0 };
            self.state.field.wonder_room_seen_move = false;
            self.emit_public(PkAIEvent::FieldEffect {
                effect: "wonderroom".to_string(),
                active,
                duration: None,
            });
        } else if mv.pseudo_weather.as_deref() == Some("fairylock") {
            if self.state.field.fairy_lock > 0 {
                return (false, false);
            }
            self.state.field.fairy_lock = 2;
            self.emit_public(PkAIEvent::FieldEffect {
                effect: "fairylock".to_string(),
                active: true,
                duration: None,
            });
        }
        // Side conditions (screens, tailwind, safeguard, hazards — never refresh if already active!)
        if let Some(sc) = &mv.side_condition {
            let light_clay =
                self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize]) == "lightclay";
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

    pub(super) fn execute_targeted_status(
        &mut self,
        side: usize,
        opp: usize,
        mv: &MoveData,
        has_remaining_move: bool,
    ) -> (bool, bool, bool) {
        let Some(opp_id) = self.state.sides[opp].active[0] else {
            return (false, false, false);
        };
        let Some(atk_id) = self.state.sides[side].active[0] else {
            return (false, false, false);
        };
        // Good as Gold blocks status moves (`hitStepTryHitEvent`, before `hitStepMoveHitLoop`)
        if self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex) == "goodasgold" {
            return (false, false, false);
        }
        // Substitute blocks targeted status moves via `onTryPrimaryHit` returning `null` (`!== false`),
        // so Showdown's `hitStepMoveHitLoop` still runs the 2 inner `eachEvent('Update')` calls.
        let atk_ab = self.state.sides[side].pokemon[atk_id as usize].ability_id(&self.dex);
        let sub_blocked = self.state.sides[opp].pokemon[opp_id as usize].substitute_hp > 0
            && !mv.bypass_sub
            && !mv.sound
            && !matches!(atk_ab, "infiltrator" | "stalwart")
            && mv.id != "psychup";
        if sub_blocked {
            return (false, false, true);
        }
        let (ok, sw) =
            self.execute_targeted_status_inner(side, opp, atk_id, opp_id, mv, has_remaining_move);
        // `Heal Pulse` on full HP / Heal Block returns `NOT_FAIL` (`"" !== false`).
        let hit_loop_update = ok || mv.id == "healpulse";
        (ok, sw, hit_loop_update)
    }

    fn execute_targeted_status_inner(
        &mut self,
        side: usize,
        opp: usize,
        atk_id: u8,
        opp_id: u8,
        mv: &MoveData,
        has_remaining_move: bool,
    ) -> (bool, bool) {
        let atk_ab = self.state.sides[side].pokemon[atk_id as usize].ability_id(&self.dex);
        match mv.id.as_str() {
            "defog" => {
                let mut success = false;
                let atk_infiltrator = self
                    .eff_ability_id(&self.state.sides[side].pokemon[atk_id as usize])
                    == "infiltrator";
                let sub_blocks_eva = self.state.sides[opp].pokemon[opp_id as usize].substitute_hp
                    > 0
                    && !atk_infiltrator;
                if !sub_blocks_eva && self.apply_stat_boost(opp, 6, -1, true) {
                    success = true;
                }
                let had_own_haz = self.state.sides[side].stealth_rock
                    || self.state.sides[side].spikes > 0
                    || self.state.sides[side].toxic_spikes > 0
                    || self.state.sides[side].sticky_web;
                let had_opp_haz = self.state.sides[opp].stealth_rock
                    || self.state.sides[opp].spikes > 0
                    || self.state.sides[opp].toxic_spikes > 0
                    || self.state.sides[opp].sticky_web;
                if had_own_haz {
                    self.clear_hazards(side);
                    success = true;
                }
                if had_opp_haz {
                    self.clear_hazards(opp);
                    success = true;
                }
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
                if self.state.field.terrain != Terrain::None {
                    self.set_terrain(Terrain::None, 0, "defog");
                    success = true;
                }
                return (success, false);
            }
            "taunt" => {
                // Exact Showdown `taunt.condition`: fails if already active or blocked by Aroma Veil;
                // `if (target.activeTurns && !willMove) duration++`
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                let mold_breaker = matches!(
                    self.eff_ability_id(&self.state.sides[side].pokemon[atk_id as usize]),
                    "moldbreaker" | "teravolt" | "turboblaze"
                );
                if om.taunt_turns > 0 {
                    return (false, false);
                }
                if !mold_breaker && self.eff_ability_id(om) == "aromaveil" {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: "aromaveil".to_string(),
                    });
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
                self.apply_direct_damage(side, cost, "curse_self", false, 0);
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
                    self.eff_item_id(&self.state.sides[side].pokemon[atk_id as usize]) == "bigroot";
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
                let (already_bad, ab_blocks_yawn, ab_name, other_blocked) = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    let ab = self.eff_ability_id(om).to_string();
                    let ab_blk = matches!(
                        ab.as_str(),
                        "insomnia" | "vitalspirit" | "sweetveil" | "purifyingsalt"
                    ) || (ab == "flowerveil" && om.has_type(TypeId::Grass))
                        || (ab == "shieldsdown"
                            && !om.transformed
                            && self.dex.species[om.species_idx].id == "miniormeteor")
                        || (ab == "leafguard" && self.effective_weather() == Weather::Sun);
                    (
                        om.status != Status::None || om.yawn_turns > 0,
                        ab_blk,
                        ab,
                        (matches!(self.state.field.terrain, Terrain::Electric | Terrain::Misty)
                            && self.is_grounded(om))
                            || (self.state.sides[opp].safeguard > 0 && atk_ab != "infiltrator"),
                    )
                };
                if already_bad || ab_blocks_yawn || other_blocked {
                    if !already_bad && ab_blocks_yawn {
                        self.emit_public(PkAIEvent::RevealAbility {
                            side: pk_side(opp),
                            slot: Slot::A,
                            mon_id: pk_mon(opp_id),
                            ability: ab_name,
                        });
                    }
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
                if self.eff_ability_id(&self.state.sides[opp].pokemon[opp_id as usize])
                    == "stickyhold"
                {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: "stickyhold".to_string(),
                    });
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
                if om.encore_turns > 0 {
                    return (false, false);
                }
                let Some(last_idx) = om.last_move_idx else {
                    return (false, false);
                };
                if self.eff_ability_id(om) == "aromaveil" {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: "aromaveil".to_string(),
                    });
                    return (false, false);
                }
                if self.dex.moves[last_idx].fail_encore {
                    return (false, false);
                }
                let has_pp = om
                    .moves_slice()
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
                // Exact Showdown Champions `encore.onStart` (`mods/champions/moves.js:331`):
                // `queue.changeAction` (and Quick Draw/Quick Claw re-roll) skips `Mental Herb` holders!
                if has_remaining_move {
                    let (opp_ab, opp_item) = {
                        let o = &self.state.sides[opp].pokemon[opp_id as usize];
                        (
                            self.eff_ability_id(o).to_string(),
                            self.eff_item_id(o).to_string(),
                        )
                    };
                    if opp_item != "mentalherb" && self.queued_move_idx[opp] != Some(last_idx) {
                        let encored_is_status =
                            self.dex.moves[last_idx].category == crate::dex::MoveCategory::Status;
                        let mut proc_qd = false;
                        if opp_ab == "quickdraw" && !encored_is_status {
                            proc_qd = self.rng.chance(3, 10);
                            if proc_qd {
                                self.emit_public(PkAIEvent::RevealAbility {
                                    side: pk_side(opp),
                                    slot: Slot::A,
                                    mon_id: pk_mon(opp_id),
                                    ability: "quickdraw".to_string(),
                                });
                            }
                        }
                        if !proc_qd && opp_item == "quickclaw" && self.rng.chance(1, 5) {
                            self.emit_public(PkAIEvent::RevealItem {
                                side: pk_side(opp),
                                slot: Slot::A,
                                mon_id: pk_mon(opp_id),
                                item: "quickclaw".to_string(),
                                state: ItemState::Held,
                            });
                        }
                    }
                }
                return (true, false);
            }
            "disable" => {
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                if om.disable_turns > 0 {
                    return (false, false);
                }
                let Some(last_idx) = om.last_move_idx else {
                    return (false, false);
                };
                if self.eff_ability_id(om) == "aromaveil" {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: "aromaveil".to_string(),
                    });
                    return (false, false);
                }
                if self.dex.moves[last_idx].id == "struggle" {
                    return (false, false);
                }
                let has_pp = om
                    .moves_slice()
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
            "attract" => {
                let (opp_g_ok, already_attr, block_ab) = {
                    let am = &self.state.sides[side].pokemon[atk_id as usize];
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    let opp_g = matches!(
                        (am.gender, om.gender),
                        (crate::pkai::Gender::Male, crate::pkai::Gender::Female)
                            | (crate::pkai::Gender::Female, crate::pkai::Gender::Male)
                    );
                    let ab = self.eff_ability_id(om);
                    let blk = if matches!(ab, "oblivious" | "aromaveil") {
                        Some(ab.to_string())
                    } else {
                        None
                    };
                    (opp_g, om.attracted, blk)
                };
                if !opp_g_ok || already_attr {
                    return (false, false);
                }
                if let Some(ab) = block_ab {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: ab,
                    });
                    return (false, false);
                }
                self.state.sides[opp].pokemon[opp_id as usize].attracted = true;
                self.check_mental_herb(opp);
                return (true, false);
            }
            "conversion2" => {
                let Some(last_type) =
                    self.state.sides[opp].pokemon[opp_id as usize].last_move_used_type
                else {
                    return (false, false);
                };
                // Exact Showdown alphabetical type iteration order (excluding Stellar!)
                const PS_TYPES: [TypeId; 18] = [
                    TypeId::Bug,
                    TypeId::Dark,
                    TypeId::Dragon,
                    TypeId::Electric,
                    TypeId::Fairy,
                    TypeId::Fighting,
                    TypeId::Fire,
                    TypeId::Flying,
                    TypeId::Ghost,
                    TypeId::Grass,
                    TypeId::Ground,
                    TypeId::Ice,
                    TypeId::Normal,
                    TypeId::Poison,
                    TypeId::Psychic,
                    TypeId::Rock,
                    TypeId::Steel,
                    TypeId::Water,
                ];
                let mut elig = [TypeId::Normal; 18];
                let mut cnt = 0usize;
                let atk_mon = &self.state.sides[side].pokemon[atk_id as usize];
                for &t in &PS_TYPES {
                    if atk_mon.has_type(t) {
                        continue;
                    }
                    let eff = self.dex.type_effectiveness(last_type, [t, t], false);
                    if eff.is_none() || eff.is_some_and(|e| e < 0) {
                        elig[cnt] = t;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    return (false, false);
                }
                let chosen = self.rng.sample(&elig[..cnt]);
                let am = &mut self.state.sides[side].pokemon[atk_id as usize];
                am.types = [chosen, chosen];
                am.has_second_type = false;
                am.added_type = None;
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    types: vec![pk_type(chosen)],
                    added: false,
                });
                return (true, false);
            }
            "corrosivegas" => {
                let can_rem = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    self.item_is_removable(om) && self.eff_ability_id(om) != "stickyhold"
                };
                if !can_rem {
                    // Showdown `corrosivegas.onHit` prints `-fail` and returns `undefined` (`didSomething = true`).
                    return (true, false);
                }
                let removed = self.state.sides[opp].pokemon[opp_id as usize]
                    .item_id(&self.dex)
                    .to_string();
                {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    om.item_consumed = true;
                    om.choice_locked_slot = None;
                }
                self.mark_unburden_if_needed(opp, opp_id);
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: removed,
                    state: ItemState::Removed,
                });
                return (true, false);
            }
            "doodle" | "roleplay" => {
                let new_ab = {
                    let am = &self.state.sides[side].pokemon[atk_id as usize];
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    if am.ability_idx == om.ability_idx
                        || self.eff_item_id(am) == "abilityshield"
                        || am
                            .ability_idx
                            .is_some_and(|i| self.dex.abilities[i].cant_suppress)
                        || om
                            .ability_idx
                            .is_none_or(|i| self.dex.abilities[i].fail_roleplay)
                    {
                        None
                    } else {
                        om.ability_idx
                    }
                };
                let Some(ab_idx) = new_ab else {
                    return (false, false);
                };
                let old_ab = self.state.sides[side].pokemon[atk_id as usize]
                    .ability_idx
                    .map(|i| self.dex.abilities[i].id.clone());
                let new_ab_name = self.dex.abilities[ab_idx].id.clone();
                self.state.sides[side].pokemon[atk_id as usize].ability_idx = Some(ab_idx);
                self.state.sides[side].pokemon[atk_id as usize].protean_used = false;
                self.emit_public(PkAIEvent::AbilityChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    ability: new_ab_name.clone(),
                    old_ability: old_ab,
                });
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    ability: new_ab_name,
                });
                self.trigger_switch_in_ability(side);
                return (true, false);
            }
            "entrainment" => {
                let new_ab = {
                    let am = &self.state.sides[side].pokemon[atk_id as usize];
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    if am.ability_idx == om.ability_idx
                        || self.eff_item_id(om) == "abilityshield"
                        || am
                            .ability_idx
                            .is_none_or(|i| self.dex.abilities[i].no_entrain)
                        || om.ability_idx.is_some_and(|i| {
                            self.dex.abilities[i].cant_suppress
                                || self.dex.abilities[i].id == "truant"
                        })
                    {
                        None
                    } else {
                        am.ability_idx
                    }
                };
                let Some(ab_idx) = new_ab else {
                    return (false, false);
                };
                let old_ab = self.state.sides[opp].pokemon[opp_id as usize]
                    .ability_idx
                    .map(|i| self.dex.abilities[i].id.clone());
                let new_ab_name = self.dex.abilities[ab_idx].id.clone();
                self.break_illusion_if_active(opp, opp_id);
                self.state.sides[opp].pokemon[opp_id as usize].ability_idx = Some(ab_idx);
                self.state.sides[opp].pokemon[opp_id as usize].protean_used = false;
                self.emit_public(PkAIEvent::AbilityChange {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    ability: new_ab_name.clone(),
                    old_ability: old_ab,
                });
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    ability: new_ab_name,
                });
                self.trigger_switch_in_ability(opp);
                return (true, false);
            }
            "simplebeam" => {
                let ok = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    self.eff_item_id(om) != "abilityshield"
                        && om.ability_idx.is_some_and(|i| {
                            !self.dex.abilities[i].cant_suppress
                                && !matches!(self.dex.abilities[i].id.as_str(), "simple" | "truant")
                        })
                };
                if !ok {
                    return (false, false);
                }
                if let Some(sidx) = self.dex.ability_idx("simple") {
                    let old_ab = self.state.sides[opp].pokemon[opp_id as usize]
                        .ability_idx
                        .map(|i| self.dex.abilities[i].id.clone());
                    self.break_illusion_if_active(opp, opp_id);
                    self.state.sides[opp].pokemon[opp_id as usize].ability_idx = Some(sidx);
                    self.emit_public(PkAIEvent::AbilityChange {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: "simple".to_string(),
                        old_ability: old_ab,
                    });
                    return (true, false);
                }
                return (false, false);
            }
            "worryseed" => {
                let ok = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    self.eff_item_id(om) != "abilityshield"
                        && om.ability_idx.is_some_and(|i| {
                            !self.dex.abilities[i].cant_suppress
                                && !matches!(
                                    self.dex.abilities[i].id.as_str(),
                                    "insomnia" | "truant"
                                )
                        })
                };
                if !ok {
                    return (false, false);
                }
                if let Some(iidx) = self.dex.ability_idx("insomnia") {
                    let old_ab = self.state.sides[opp].pokemon[opp_id as usize]
                        .ability_idx
                        .map(|i| self.dex.abilities[i].id.clone());
                    self.break_illusion_if_active(opp, opp_id);
                    let cured_slp = {
                        let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                        om.ability_idx = Some(iidx);
                        if om.status == Status::Slp {
                            om.status = Status::None;
                            om.status_turns = 0;
                            true
                        } else {
                            false
                        }
                    };
                    self.emit_public(PkAIEvent::AbilityChange {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: "insomnia".to_string(),
                        old_ability: old_ab,
                    });
                    if cured_slp {
                        self.emit_public(PkAIEvent::CureStatus {
                            side: pk_side(opp),
                            slot: Slot::A,
                            mon_id: pk_mon(opp_id),
                            status: pk_status("slp"),
                            source: "insomnia".to_string(),
                        });
                    }
                    return (true, false);
                }
                return (false, false);
            }
            "gastroacid" => {
                let ok = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    !om.gastro_acid
                        && self.eff_item_id(om) != "abilityshield"
                        && om
                            .ability_idx
                            .is_none_or(|i| !self.dex.abilities[i].cant_suppress)
                };
                if !ok {
                    return (false, false);
                }
                self.break_illusion_if_active(opp, opp_id);
                self.state.sides[opp].pokemon[opp_id as usize].gastro_acid = true;
                return (true, false);
            }
            "skillswap" => {
                return (self.skill_swap(side, opp), false);
            }
            "transform" => {
                return (self.transform_mon(side, opp, None), false);
            }
            "forestscurse" | "trickortreat" => {
                let t = if mv.id == "forestscurse" {
                    TypeId::Grass
                } else {
                    TypeId::Ghost
                };
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                if om.has_type(t) {
                    return (false, false);
                }
                om.added_type = Some(t);
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    types: vec![pk_type(t)],
                    added: true,
                });
                return (true, false);
            }
            "reflecttype" => {
                let (ot, o2, oa) = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    (om.types, om.has_second_type, om.added_type)
                };
                if ot[0] == TypeId::Typeless && !o2 && oa.is_none() {
                    return (false, false);
                }
                let (new_types, new_has_second) = if ot[0] == TypeId::Typeless && !o2 {
                    ([TypeId::Normal, TypeId::Normal], false)
                } else {
                    (ot, o2)
                };
                let am = &mut self.state.sides[side].pokemon[atk_id as usize];
                am.types = new_types;
                am.has_second_type = new_has_second;
                am.added_type = oa;
                let mut ev_types = vec![pk_type(new_types[0])];
                if new_has_second {
                    ev_types.push(pk_type(new_types[1]));
                }
                if let Some(at) = oa {
                    ev_types.push(pk_type(at));
                }
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    types: ev_types,
                    added: false,
                });
                return (true, false);
            }
            "electrify" => {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                if !has_remaining_move && om.active_turns > 0 {
                    return (false, false);
                }
                om.electrify = true;
                return (true, false);
            }
            "guardsplit" => {
                let new_def = (self.state.sides[side].pokemon[atk_id as usize].stats[2] as u32
                    + self.state.sides[opp].pokemon[opp_id as usize].stats[2] as u32)
                    / 2;
                let new_spd = (self.state.sides[side].pokemon[atk_id as usize].stats[4] as u32
                    + self.state.sides[opp].pokemon[opp_id as usize].stats[4] as u32)
                    / 2;
                self.state.sides[side].pokemon[atk_id as usize].stats[2] = new_def as u16;
                self.state.sides[opp].pokemon[opp_id as usize].stats[2] = new_def as u16;
                self.state.sides[side].pokemon[atk_id as usize].stats[4] = new_spd as u16;
                self.state.sides[opp].pokemon[opp_id as usize].stats[4] = new_spd as u16;
                return (true, false);
            }
            "powersplit" => {
                let new_atk = (self.state.sides[side].pokemon[atk_id as usize].stats[1] as u32
                    + self.state.sides[opp].pokemon[opp_id as usize].stats[1] as u32)
                    / 2;
                let new_spa = (self.state.sides[side].pokemon[atk_id as usize].stats[3] as u32
                    + self.state.sides[opp].pokemon[opp_id as usize].stats[3] as u32)
                    / 2;
                self.state.sides[side].pokemon[atk_id as usize].stats[1] = new_atk as u16;
                self.state.sides[opp].pokemon[opp_id as usize].stats[1] = new_atk as u16;
                self.state.sides[side].pokemon[atk_id as usize].stats[3] = new_spa as u16;
                self.state.sides[opp].pokemon[opp_id as usize].stats[3] = new_spa as u16;
                return (true, false);
            }
            "guardswap" => {
                let a1 = self.state.sides[side].pokemon[atk_id as usize].boosts[1];
                let a3 = self.state.sides[side].pokemon[atk_id as usize].boosts[3];
                let o1 = self.state.sides[opp].pokemon[opp_id as usize].boosts[1];
                let o3 = self.state.sides[opp].pokemon[opp_id as usize].boosts[3];
                self.state.sides[side].pokemon[atk_id as usize].boosts[1] = o1;
                self.state.sides[side].pokemon[atk_id as usize].boosts[3] = o3;
                self.state.sides[opp].pokemon[opp_id as usize].boosts[1] = a1;
                self.state.sides[opp].pokemon[opp_id as usize].boosts[3] = a3;
                let a_boosts = self.state.sides[side].pokemon[atk_id as usize].boosts;
                let o_boosts = self.state.sides[opp].pokemon[opp_id as usize].boosts;
                self.emit_public(PkAIEvent::SetBoosts {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    boosts: pk_boosts(a_boosts),
                    source: "guardswap".to_string(),
                });
                self.emit_public(PkAIEvent::SetBoosts {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    boosts: pk_boosts(o_boosts),
                    source: "guardswap".to_string(),
                });
                return (true, false);
            }
            "powerswap" => {
                let a0 = self.state.sides[side].pokemon[atk_id as usize].boosts[0];
                let a2 = self.state.sides[side].pokemon[atk_id as usize].boosts[2];
                let o0 = self.state.sides[opp].pokemon[opp_id as usize].boosts[0];
                let o2 = self.state.sides[opp].pokemon[opp_id as usize].boosts[2];
                self.state.sides[side].pokemon[atk_id as usize].boosts[0] = o0;
                self.state.sides[side].pokemon[atk_id as usize].boosts[2] = o2;
                self.state.sides[opp].pokemon[opp_id as usize].boosts[0] = a0;
                self.state.sides[opp].pokemon[opp_id as usize].boosts[2] = a2;
                let a_boosts = self.state.sides[side].pokemon[atk_id as usize].boosts;
                let o_boosts = self.state.sides[opp].pokemon[opp_id as usize].boosts;
                self.emit_public(PkAIEvent::SetBoosts {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    boosts: pk_boosts(a_boosts),
                    source: "powerswap".to_string(),
                });
                self.emit_public(PkAIEvent::SetBoosts {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    boosts: pk_boosts(o_boosts),
                    source: "powerswap".to_string(),
                });
                return (true, false);
            }
            "speedswap" => {
                let aspe = self.state.sides[side].pokemon[atk_id as usize].stats[5];
                let ospe = self.state.sides[opp].pokemon[opp_id as usize].stats[5];
                self.state.sides[side].pokemon[atk_id as usize].stats[5] = ospe;
                self.state.sides[opp].pokemon[opp_id as usize].stats[5] = aspe;
                return (true, false);
            }
            "healpulse" => {
                let (ohp, omax, ohb) = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    (om.hp, om.max_hp, om.heal_block_turns > 0)
                };
                if ohp >= omax || ohb {
                    return (false, false);
                }
                let amt = if self.eff_ability_id(&self.state.sides[side].pokemon[atk_id as usize])
                    == "megalauncher"
                {
                    poke_round_4096(omax as u32, 3072).max(1) as u16
                } else {
                    (omax as u32).div_ceil(2).max(1) as u16
                };
                self.heal_mon(opp, amt, "healpulse");
                return (true, false);
            }
            "lockon" => {
                let am = &mut self.state.sides[side].pokemon[atk_id as usize];
                if am.lock_on_turns > 0 {
                    return (false, false);
                }
                am.lock_on_turns = 2;
                am.lock_on_target = Some(opp_id);
                return (true, false);
            }
            "octolock" => {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                if om.octolock || om.has_type(TypeId::Ghost) {
                    return (false, false);
                }
                om.octolock = true;
                return (true, false);
            }
            "spite" => {
                let pp_ded = {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    let Some(last_idx) = om.last_move_idx else {
                        return (false, false);
                    };
                    if let Some(ms) = om
                        .moves_slice_mut()
                        .iter_mut()
                        .find(|ms| ms.move_idx == last_idx)
                    {
                        if ms.pp == 0 {
                            return (false, false);
                        }
                        let old = ms.pp;
                        ms.pp = ms.pp.saturating_sub(4);
                        Some((self.dex.moves[last_idx].id.clone(), (old - ms.pp) as i8))
                    } else {
                        None
                    }
                };
                if let Some((mv_id, ded)) = pp_ded {
                    self.emit_public(PkAIEvent::PpChange {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        move_id: mv_id,
                        delta: -ded,
                    });
                    return (true, false);
                }
                return (false, false);
            }
            "torment" => {
                let (already_t, aroma) = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    (om.torment, self.eff_ability_id(om) == "aromaveil")
                };
                if already_t {
                    return (false, false);
                }
                if aroma {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: "aromaveil".to_string(),
                    });
                    return (false, false);
                }
                self.state.sides[opp].pokemon[opp_id as usize].torment = true;
                self.check_mental_herb(opp);
                return (true, false);
            }
            "afteryou" | "quash" => {
                // In 1v1 Singles (`activePerHalf === 1`), After You and Quash always fail in `onHit`!
                return (false, false);
            }
            "instruct" => {
                let ok = {
                    let om = &self.state.sides[opp].pokemon[opp_id as usize];
                    if let Some(lidx) = om.last_move_idx {
                        let lmv = &self.dex.moves[lidx];
                        !lmv.fail_instruct
                            && !lmv.charge
                            && !lmv.recharge
                            && om.focus_punch_state == 0
                            && !om.beak_blast_charging
                            && om
                                .moves_slice()
                                .iter()
                                .any(|ms| ms.move_idx == lidx && ms.pp > 0)
                    } else {
                        false
                    }
                };
                if !ok {
                    return (false, false);
                }
                self.pending_instruct_side = Some(opp);
                return (true, false);
            }
            _ => {}
        }
        if mv.force_switch {
            let mold_breaker = matches!(atk_ab, "moldbreaker" | "teravolt" | "turboblaze");
            let def_ab = self.eff_ability_id(&self.state.sides[opp].pokemon[opp_id as usize]);
            if self.state.sides[opp].bench_alive_mon_ids().is_empty()
                || self.state.sides[opp].pokemon[opp_id as usize].ingrain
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
}
