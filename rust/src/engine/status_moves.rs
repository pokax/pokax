//! Non-targeted and targeted status move handlers.

use crate::dex::{MoveData, TypeId};
use crate::pkai::{ItemState, PkAIEvent, PokeType, Slot, TargetRef};
use crate::state::{Status, Terrain, Weather};

use super::{
    apply_boost, modify_frac, pk_boosts, pk_mon, pk_side, pk_status, poke_round_4096, BattleEngine,
};

impl BattleEngine {
    pub(super) fn execute_non_targeted_status(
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
            self.emit_public(PkAIEvent::FieldEffect {
                effect: "gravity".to_string(),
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
                // Exact Showdown `taunt.condition`: fails if already active or blocked by Aroma Veil;
                // `if (target.activeTurns && !willMove) duration++`
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                let mold_breaker = matches!(
                    self.eff_ability_id(&self.state.sides[side].pokemon[atk_id as usize]),
                    "moldbreaker" | "teravolt" | "turboblaze"
                );
                if om.taunt_turns > 0 || (!mold_breaker && self.eff_ability_id(om) == "aromaveil") {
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
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                let ab = self.eff_ability_id(om);
                let slp_immune = om.status != Status::None
                    || om.yawn_turns > 0
                    || matches!(
                        ab,
                        "insomnia" | "vitalspirit" | "sweetveil" | "purifyingsalt"
                    )
                    || (ab == "flowerveil" && om.has_type(TypeId::Grass))
                    || (ab == "shieldsdown"
                        && !om.transformed
                        && self.dex.species[om.species_idx].id == "miniormeteor")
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
}
