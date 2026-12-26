//! End-of-turn residual phase in exact Pokémon Showdown priority order.

use crate::dex::TypeId;
use crate::pkai::{ItemState, PkAIEvent, Slot};
use crate::state::{Status, Terrain, Weather};

use super::{pk_mon, pk_side, pk_status, poke_round_4096, BattleEngine};

impl BattleEngine {
    pub(super) fn run_residual_phase(&mut self) {
        // Showdown `battle.js:2354`: `residual` refreshes cached speeds before `fieldEvent('Residual')`.
        self.update_cached_speeds();
        // Exact Showdown `battle.js:338`: `fieldEvent('Residual')` collects & `speedSort`s ALL
        // default-order (`order=undefined`) residual volatile handlers (`protect`/`endure`, `stall`,
        // `gem`, `flinch`, `chillyreception`) BEFORE any residual damage can faint a Pokémon!
        let mut res_volatiles: Vec<(i32, u8, usize)> = Vec::new();
        for side in 0..2 {
            let spe = self.cached_speed[side];
            if let Some(mon) = self.state.sides[side].active_mon(0) {
                if !mon.fainted {
                    if mon.protected || mon.enduring {
                        res_volatiles.push((spe, 0, side)); // protect/endure duration=1
                    }
                    if mon.stall_turns > 0 {
                        res_volatiles.push((spe, 1, side)); // stall duration=2
                    }
                    if mon.gem_volatile {
                        res_volatiles.push((spe, 2, side)); // gem duration=1
                    }
                    if mon.flinched {
                        res_volatiles.push((spe, 3, side)); // flinch duration=1
                    }
                    if mon.chilly_reception_vol {
                        res_volatiles.push((spe, 4, side)); // chillyreception duration=1
                    }
                    if mon.locked_move_turns > 0 {
                        res_volatiles.push((spe, 5, side)); // lockedmove onResidual (order=undefined)
                    }
                    if mon.must_recharge {
                        res_volatiles.push((spe, 6, side)); // mustrecharge duration=2 (order=undefined)
                    }
                    if mon.two_turn_turns > 0 {
                        res_volatiles.push((spe, 7, side)); // twoturnmove duration=2 (stays through turn 2 residual!)
                    }
                    if mon.semi_invuln != crate::state::SemiInvuln::None {
                        res_volatiles.push((spe, 8, side)); // fly/bounce/dig/dive/phantomforce duration=2
                    }
                    if mon.focus_punch_state > 0 {
                        res_volatiles.push((spe, 9, side)); // focuspunch duration=1
                    }
                    if mon.beak_blast_charging {
                        res_volatiles.push((spe, 10, side)); // beakblast duration=1 (if not removed in onAfterMove)
                    }
                    if mon.counter_kind > 0 {
                        res_volatiles.push((spe, 11, side)); // counter/mirrorcoat duration=1
                    }
                    if mon.ally_switch_turns > 0 {
                        res_volatiles.push((spe, 12, side)); // allyswitch duration=2 (order=undefined)
                    }
                    if mon.lock_on_turns > 0 {
                        res_volatiles.push((spe, 13, side)); // lockon duration=2 (order=undefined)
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
        for side_state in &mut self.state.sides {
            if let Some(mon) = side_state.active_mon_mut(0) {
                if !mon.fainted && mon.two_turn_turns > 0 {
                    mon.two_turn_turns -= 1;
                }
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
                for s in 0..2 {
                    self.check_forecast(s);
                }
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
                        let mon_id = mon.mon_id;
                        let ab = mon.ability_id(&self.dex).to_string();
                        let max_hp = mon.max_hp;
                        match eff_w {
                            Weather::Sand => {
                                let immune = mon.has_type(TypeId::Rock)
                                    || mon.has_type(TypeId::Ground)
                                    || mon.has_type(TypeId::Steel)
                                    || matches!(
                                        mon.semi_invuln,
                                        crate::state::SemiInvuln::Underground
                                            | crate::state::SemiInvuln::Underwater
                                    )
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
                                    self.emit_public(PkAIEvent::RevealAbility {
                                        side: pk_side(side),
                                        slot: Slot::A,
                                        mon_id: pk_mon(mon_id),
                                        ability: ab.clone(),
                                    });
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
                                    let needs = {
                                        let m = &self.state.sides[side].pokemon[mon_id as usize];
                                        m.hp < m.max_hp && m.heal_block_turns == 0
                                    };
                                    if needs {
                                        self.emit_public(PkAIEvent::RevealAbility {
                                            side: pk_side(side),
                                            slot: Slot::A,
                                            mon_id: pk_mon(mon_id),
                                            ability: ab.clone(),
                                        });
                                        let d = if ab == "dryskin" { 8 } else { 16 };
                                        self.heal_mon(side, (max_hp / d).max(1), &ab);
                                    }
                                }
                            }
                            Weather::Snow => {
                                if ab == "icebody" {
                                    let needs = {
                                        let m = &self.state.sides[side].pokemon[mon_id as usize];
                                        m.hp < m.max_hp && m.heal_block_turns == 0
                                    };
                                    if needs {
                                        self.emit_public(PkAIEvent::RevealAbility {
                                            side: pk_side(side),
                                            slot: Slot::A,
                                            mon_id: pk_mon(mon_id),
                                            ability: "icebody".to_string(),
                                        });
                                        self.heal_mon(side, (max_hp / 16).max(1), "icebody");
                                    }
                                }
                            }
                            Weather::None => {}
                        }
                    }
                }
                // `eachEvent('Weather')` ends with `eachEvent('Update')` (`battle.js:306`)
                self.each_event_update();
                if self.check_winner().is_some() {
                    return;
                }
            }
        }

        // 2. Future Sight slotCondition (`futuremove`, onResidualOrder: 3 — BEFORE Wish Order 4,
        //    Grassy Terrain heal Order 5, and Terrain expiry Order 27!)
        {
            let f0 = self.state.sides[0].future_sight_turns > 0;
            let f1 = self.state.sides[1].future_sight_turns > 0;
            let fs_order: Vec<usize> = match (f0, f1) {
                (true, true) => {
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
                }
                (true, false) => vec![0],
                (false, true) => vec![1],
                (false, false) => Vec::new(),
            };
            for target_side in fs_order {
                if self.state.sides[target_side].future_sight_turns > 0 {
                    self.state.sides[target_side].future_sight_turns -= 1;
                    if self.state.sides[target_side].future_sight_turns == 0 {
                        let src_side =
                            self.state.sides[target_side].future_sight_source_side as usize;
                        let src_mon = self.state.sides[target_side].future_sight_source_mon;
                        self.emit_public(PkAIEvent::SlotCondition {
                            side: pk_side(target_side),
                            slot: Slot::A,
                            condition: "futuremove".to_string(),
                            active: false,
                            source_mon: None,
                            duration: None,
                        });
                        self.resolve_future_sight(target_side, src_side, src_mon);
                        if self.check_winner().is_some() {
                            return;
                        }
                    }
                }
            }
        }

        // 2.5 Wish slotCondition (onResidualOrder: 4 — resolves before Grassy Terrain/Leftovers/Burn/Leech Seed)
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

        // 2.6 Grassy Terrain heal (onResidualOrder: 5 subOrder: 2 — `fieldEvent('Residual')`
        // registers handlers for BOTH occupied active slots before skipping ungrounded/fainted/semi-invuln!)
        if self.state.field.terrain == Terrain::Grassy {
            let ordered_gt: Vec<usize> = if self.state.sides[0].active[0].is_some()
                && self.state.sides[1].active[0].is_some()
            {
                self.speed_ordered_sides().to_vec()
            } else {
                (0..2)
                    .filter(|&s| self.state.sides[s].active[0].is_some())
                    .collect()
            };
            for side in ordered_gt {
                if let Some(mon) = self.state.sides[side].active_mon(0) {
                    if !mon.fainted
                        && self.is_grounded(mon)
                        && mon.semi_invuln == crate::state::SemiInvuln::None
                    {
                        let heal = (mon.max_hp / 16).max(1);
                        self.heal_mon(side, heal, "grassyterrain");
                    }
                }
            }
        }

        // 3. Per-Pokemon residuals in EXACT Showdown `onResidualOrder` passes (checking `check_winner` after damage!):
        //    Order 5: Leftovers/BlackSludge/ShedSkin/Hydration -> Order 6: AquaRing -> Order 7: Ingrain
        //    -> Order 8: LeechSeed -> Order 9: Psn/Tox -> Order 10: Brn -> Order 12: Curse
        //    -> Order 13: SaltCure/PartiallyTrapped -> Order 14: Octolock/SyrupBomb
        //    -> Order 15-24: Taunt/Encore/MagnetRise/Disable/ThroatChop/HealBlock/Yawn/Perish
        //    -> Order 28: SpeedBoost/SlowStart/FlameOrb/ToxicOrb
        let orig_hp = [
            self.state.sides[0].active_mon(0).map_or(0, |m| m.hp),
            self.state.sides[1].active_mon(0).map_or(0, |m| m.hp),
        ];
        // Pre-compute shared-bucket speed order (Showdown only tie-shuffles when BOTH sides share an `(order, subOrder)`!)
        let mut res_sides = Vec::with_capacity(2);
        let mut res_buckets = [0u32; 2];
        for (side, bucket_slot) in res_buckets.iter_mut().enumerate() {
            if let Some(mon) = self.state.sides[side].active_mon(0) {
                if mon.fainted {
                    continue;
                }
                let item = self.eff_item_id(mon);
                let ab = self.eff_ability_id(mon);
                let mut mask = 0u32;
                if matches!(item, "leftovers" | "blacksludge") {
                    mask |= 1 << 0; // order 5 sub 4
                }
                if matches!(ab, "shedskin" | "hydration") {
                    mask |= 1 << 1; // order 5 sub 5
                }
                if mon.leech_seed {
                    mask |= 1 << 2; // order 8
                }
                if matches!(mon.status, Status::Psn | Status::Tox) {
                    mask |= 1 << 3; // order 9
                }
                if mon.status == Status::Brn {
                    mask |= 1 << 4; // order 10
                }
                if mon.cursed {
                    mask |= 1 << 5; // order 12
                }
                if mon.partially_trapped_turns > 0 {
                    mask |= 1 << 6; // order 13
                }
                if mon.salt_cure {
                    mask |= 1 << 7; // order 13
                }
                if mon.taunt_turns > 0 {
                    mask |= 1 << 8; // order 15
                }
                if mon.encore_turns > 0 {
                    mask |= 1 << 9; // order 16
                }
                if mon.disable_turns > 0 {
                    mask |= 1 << 10; // order 19
                }
                if mon.throat_chop_turns > 0 {
                    mask |= 1 << 11; // order 20
                }
                if mon.heal_block_turns > 0 {
                    mask |= 1 << 12; // order 20
                }
                if mon.yawn_turns > 0 {
                    mask |= 1 << 13; // order 23
                }
                if mon.perish_turns > 0 {
                    mask |= 1 << 14; // order 24
                }
                if matches!(item, "flameorb" | "toxicorb") {
                    mask |= 1 << 15; // order 28 sub 3
                }
                if matches!(ab, "speedboost" | "slowstart") {
                    mask |= 1 << 16; // order 28 sub 2
                }
                if mon.aqua_ring {
                    mask |= 1 << 17; // order 6
                }
                if mon.ingrain {
                    mask |= 1 << 18; // order 7
                }
                if mon.octolock {
                    mask |= 1 << 19; // order 14
                }
                if mon.syrup_bomb_turns > 0 {
                    mask |= 1 << 20; // order 14
                }
                if mon.magnet_rise_turns > 0 {
                    mask |= 1 << 21; // order 18
                }
                if mon.uproar_turns > 0 {
                    mask |= 1 << 22; // order 28 sub 1
                }
                *bucket_slot = mask;
                if mask != 0 {
                    res_sides.push(side);
                }
            }
        }
        let ordered_res: Vec<usize> =
            if res_sides.len() == 2 && (res_buckets[0] & res_buckets[1]) != 0 {
                self.speed_ordered_sides().to_vec()
            } else if res_sides.len() == 2 {
                if self.cached_speed[0] >= self.cached_speed[1] {
                    vec![0, 1]
                } else {
                    vec![1, 0]
                }
            } else {
                res_sides
            };

        // Pass 1 (Orders 5-7): Shed Skin/Hydration, Leftovers/Black Sludge, Aqua Ring, Ingrain
        for &side in &ordered_res {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let item = self
                .eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            let ab = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let mg = ab == "magicguard";

            // Shed Skin / Hydration (order 5 sub 1)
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

            // Leftovers / Black Sludge (order 5 sub 4)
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
                    if self.check_winner().is_some() {
                        return;
                    }
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            // Aqua Ring (order 6) & Ingrain (order 7)
            if self.state.sides[side].pokemon[mon_id as usize].aqua_ring {
                let mut h = (max_hp / 16).max(1) as u32;
                if item == "bigroot" {
                    h = poke_round_4096(h, 5324);
                }
                self.heal_mon(side, h as u16, "aquaring");
            }
            if self.state.sides[side].pokemon[mon_id as usize].ingrain {
                let mut h = (max_hp / 16).max(1) as u32;
                if item == "bigroot" {
                    h = poke_round_4096(h, 5324);
                }
                self.heal_mon(side, h as u16, "ingrain");
            }
        }

        // Pass 2 (Order 8): Leech Seed (runs BEFORE Poison/Toxic/Burn!)
        for &side in &ordered_res {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let ab = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let opp_alive = self.state.sides[1 - side]
                .active_mon(0)
                .is_some_and(|p| !p.fainted);
            if self.state.sides[side].pokemon[mon_id as usize].leech_seed
                && opp_alive
                && ab != "magicguard"
            {
                let d = self.apply_direct_damage(side, (max_hp / 8).max(1), "leechseed", false, 0);
                if d > 0 {
                    let heal = if self.state.sides[1 - side]
                        .active_mon(0)
                        .is_some_and(|p| self.eff_item_id(p) == "bigroot")
                    {
                        poke_round_4096(d as u32, 5324).max(1) as u16
                    } else {
                        d
                    };
                    if ab == "liquidooze" {
                        let opp_mg = self.state.sides[1 - side]
                            .active_mon(0)
                            .is_some_and(|p| self.eff_ability_id(p) == "magicguard");
                        if !opp_mg {
                            self.apply_direct_damage(1 - side, heal, "liquidooze", false, 0);
                        }
                    } else {
                        self.heal_mon(1 - side, heal, "leechseed");
                    }
                }
                if self.check_winner().is_some() {
                    return;
                }
            }
        }

        // Pass 3 (Order 9): Poison / Toxic (runs BEFORE Burn!)
        for &side in &ordered_res {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let ab = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            if ab == "magicguard" {
                continue;
            }
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let st = self.state.sides[side].pokemon[mon_id as usize].status;
            match st {
                Status::Psn => {
                    if ab == "poisonheal" {
                        self.heal_mon(side, (max_hp / 8).max(1), "poisonheal");
                    } else {
                        self.apply_direct_damage(side, (max_hp / 8).max(1), "psn", false, 0);
                        if self.check_winner().is_some() {
                            return;
                        }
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
                        let d = (max_hp / 16).max(1).saturating_mul(c as u16);
                        self.apply_direct_damage(side, d, "tox", false, 0);
                        if self.check_winner().is_some() {
                            return;
                        }
                    }
                }
                _ => {}
            }
        }

        // Pass 4 (Order 10): Burn
        for &side in &ordered_res {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let ab = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            if ab != "magicguard"
                && self.state.sides[side].pokemon[mon_id as usize].status == Status::Brn
            {
                let d = if ab == "heatproof" {
                    (max_hp / 32).max(1)
                } else {
                    (max_hp / 16).max(1)
                };
                self.apply_direct_damage(side, d, "brn", false, 0);
                if self.check_winner().is_some() {
                    return;
                }
            }
        }

        // Pass 5 (Orders 12-13): Curse, Salt Cure, Partially Trapped
        for &side in &ordered_res {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let ab = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
            let mg = ab == "magicguard";

            if self.state.sides[side].pokemon[mon_id as usize].cursed && !mg {
                self.apply_direct_damage(side, (max_hp / 4).max(1), "curse", false, 0);
                if self.check_winner().is_some() {
                    return;
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            if self.state.sides[side].pokemon[mon_id as usize].salt_cure && !mg {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                let ws = m.has_type(TypeId::Water) || m.has_type(TypeId::Steel);
                let denom = self.config.salt_cure_denom(ws);
                self.apply_direct_damage(side, (max_hp / denom).max(1), "saltcure", false, 0);
                if self.check_winner().is_some() {
                    return;
                }
            }
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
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
                    if self.check_winner().is_some() {
                        return;
                    }
                }
            }
        }

        // Pass 6 (Orders 14-28): Octolock, Syrup Bomb, Magnet Rise, Orbs, Speed Boost/Slow Start,
        // Taunt/Encore/Disable/ThroatChop/HealBlock/Yawn/Perish, and Emergency Exit
        for &side in &ordered_res {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let item = self
                .eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            let ab = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            let orig_hp_res = orig_hp[side];

            // Octolock (order 14: -1 Def, -1 SpD while foe active)
            if self.state.sides[side].pokemon[mon_id as usize].octolock {
                let foe_active = self.state.sides[1 - side]
                    .active_mon(0)
                    .is_some_and(|om| !om.fainted && om.active_turns > 0);
                if foe_active {
                    self.apply_stat_boost(side, 1, -1, true);
                    self.apply_stat_boost(side, 3, -1, true);
                } else {
                    self.state.sides[side].pokemon[mon_id as usize].octolock = false;
                }
            }
            // Syrup Bomb (order 14, duration 4: decrements duration first; drops -1 Spe for 3 turns, ends on 4th)
            if self.state.sides[side].pokemon[mon_id as usize].syrup_bomb_turns > 0 {
                let foe_active = self.state.sides[1 - side]
                    .active_mon(0)
                    .is_some_and(|om| !om.fainted);
                if !foe_active {
                    self.state.sides[side].pokemon[mon_id as usize].syrup_bomb_turns = 0;
                } else {
                    let rem = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m.syrup_bomb_turns = m.syrup_bomb_turns.saturating_sub(1);
                        m.syrup_bomb_turns
                    };
                    if rem > 0 {
                        self.apply_stat_boost(side, 4, -1, true);
                    }
                }
            }
            // Magnet Rise (order 18, duration 5)
            if self.state.sides[side].pokemon[mon_id as usize].magnet_rise_turns > 0 {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.magnet_rise_turns -= 1;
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
                        m.moves_slice()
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
            // Check Emergency Exit after residual damage ticks
            self.check_emergency_exit(side, orig_hp_res);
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

        // Order 27: Terrain expiry (`onFieldResidualOrder: 27` — AFTER Future Sight / Grassy Terrain heal!)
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
                for s in 0..2 {
                    self.check_mimicry(s);
                }
            }
        }

        // 5. Decrement residual volatile durations (`gem`, `stall`, `chillyreception`),
        //    plus Magic Room / Wonder Room / Fairy Lock counters
        if self.state.field.magic_room > 0 {
            self.state.field.magic_room -= 1;
            if self.state.field.magic_room == 0 {
                self.emit_public(PkAIEvent::FieldEffect {
                    effect: "magicroom".to_string(),
                    active: false,
                    duration: None,
                });
            }
        }
        if self.state.field.wonder_room > 0 {
            self.state.field.wonder_room -= 1;
            if self.state.field.wonder_room == 0 {
                self.emit_public(PkAIEvent::FieldEffect {
                    effect: "wonderroom".to_string(),
                    active: false,
                    duration: None,
                });
            }
        }
        if self.state.field.fairy_lock > 0 {
            self.state.field.fairy_lock -= 1;
            if self.state.field.fairy_lock == 0 {
                self.emit_public(PkAIEvent::FieldEffect {
                    effect: "fairylock".to_string(),
                    active: false,
                    duration: None,
                });
            }
        }

        // Order 28 SubOrder 2: Moody, Harvest, Cud Chew, Pickup (only speed-sort when BOTH sides have a handler!)
        let ord28_candidates: Vec<usize> = (0..2)
            .filter(|&s| {
                self.state.sides[s].active_mon(0).is_some_and(|m| {
                    !m.fainted
                        && matches!(
                            self.eff_ability_id(m),
                            "moody" | "harvest" | "cudchew" | "pickup"
                        )
                })
            })
            .collect();
        let ord28 = if ord28_candidates.len() == 2 {
            self.speed_ordered_sides().to_vec()
        } else {
            ord28_candidates
        };
        for side in ord28 {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let ab = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            match ab.as_str() {
                "moody" => {
                    let boosts = self.state.sides[side].pokemon[mon_id as usize].boosts;
                    let plus_pool: Vec<usize> = (0..5).filter(|&i| boosts[i] < 6).collect();
                    let plus_stat = if !plus_pool.is_empty() {
                        Some(self.rng.sample(&plus_pool))
                    } else {
                        None
                    };
                    let minus_pool: Vec<usize> = (0..5)
                        .filter(|&i| boosts[i] > -6 && Some(i) != plus_stat)
                        .collect();
                    let minus_stat = if !minus_pool.is_empty() {
                        Some(self.rng.sample(&minus_pool))
                    } else {
                        None
                    };
                    if plus_stat.is_some() || minus_stat.is_some() {
                        self.emit_public(PkAIEvent::RevealAbility {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            ability: "moody".to_string(),
                        });
                        if let Some(ps) = plus_stat {
                            self.apply_stat_boost(side, ps, 2, false);
                        }
                        if let Some(ms) = minus_stat {
                            self.apply_stat_boost(side, ms, -1, false);
                        }
                    }
                }
                "harvest" => {
                    // Exact Showdown `harvest.onResidual`: `isWeather(Sun) || randomChance(1, 2)`
                    // ALWAYS rolls 1/2 outside Sun even when holding an item or without a lastItem!
                    if self.effective_weather() == Weather::Sun || self.rng.chance(1, 2) {
                        let restore_idx = {
                            let m = &self.state.sides[side].pokemon[mon_id as usize];
                            if !m.fainted && m.active_item_idx().is_none() {
                                m.last_item_idx.filter(|&li| self.dex.items[li].is_berry)
                            } else {
                                None
                            }
                        };
                        if let Some(bidx) = restore_idx {
                            let bname = self.dex.items[bidx].id.clone();
                            {
                                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                                m.item_idx = Some(bidx);
                                m.item_consumed = false;
                                m.last_item_idx = None;
                            }
                            self.emit_public(PkAIEvent::RevealAbility {
                                side: pk_side(side),
                                slot: Slot::A,
                                mon_id: pk_mon(mon_id),
                                ability: "harvest".to_string(),
                            });
                            self.emit_public(PkAIEvent::RevealItem {
                                side: pk_side(side),
                                slot: Slot::A,
                                mon_id: pk_mon(mon_id),
                                item: bname,
                                state: ItemState::Held,
                            });
                            self.check_status_berries(side);
                            self.check_confusion_berries(side);
                            self.check_hp_berries(side);
                            self.check_leppa_berry(side);
                        }
                    }
                }
                "cudchew" => {
                    let eat_now = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        if let Some(bidx) = m.cud_chew_berry {
                            m.cud_chew_counter = m.cud_chew_counter.saturating_sub(1);
                            if m.cud_chew_counter == 0 {
                                m.cud_chew_berry = None;
                                Some(bidx)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(bidx) = eat_now {
                        self.emit_public(PkAIEvent::RevealAbility {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            ability: "cudchew".to_string(),
                        });
                        // Pass `is_external_bite = true` so Cud Chew doesn't re-arm itself infinitely!
                        self.apply_berry_eat_effect(side, bidx, true);
                    }
                }
                "pickup" => {
                    let has_item = self.state.sides[side].pokemon[mon_id as usize]
                        .active_item_idx()
                        .is_some();
                    if !has_item {
                        let opp = 1 - side;
                        let target_item = self.state.sides[opp].active_mon(0).and_then(|om| {
                            if !om.fainted && om.used_item_this_turn {
                                om.last_item_idx.map(|li| (om.mon_id, li))
                            } else {
                                None
                            }
                        });
                        if let Some((oid, it_idx)) = target_item {
                            // Showdown calls `this.sample(pickupTargets)` (always draws `random(1)`)
                            let _ = self.rng.sample(&[opp]);
                            let it_name = self.dex.items[it_idx].id.clone();
                            self.state.sides[opp].pokemon[oid as usize].last_item_idx = None;
                            {
                                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                                m.item_idx = Some(it_idx);
                                m.item_consumed = false;
                            }
                            self.emit_public(PkAIEvent::RevealAbility {
                                side: pk_side(side),
                                slot: Slot::A,
                                mon_id: pk_mon(mon_id),
                                ability: "pickup".to_string(),
                            });
                            self.emit_public(PkAIEvent::RevealItem {
                                side: pk_side(side),
                                slot: Slot::A,
                                mon_id: pk_mon(mon_id),
                                item: it_name,
                                state: ItemState::Held,
                            });
                            self.check_switch_in_items(side);
                        }
                    }
                }
                _ => {}
            }
        }

        // Order 29: Shields Down & Hunger Switch (only speed-sort when BOTH sides have a handler!)
        let ord29_candidates: Vec<usize> = (0..2)
            .filter(|&s| {
                self.state.sides[s].active_mon(0).is_some_and(|m| {
                    !m.fainted && matches!(self.eff_ability_id(m), "shieldsdown" | "hungerswitch")
                })
            })
            .collect();
        let ord29 = if ord29_candidates.len() == 2 {
            self.speed_ordered_sides().to_vec()
        } else {
            ord29_candidates
        };
        for side in ord29 {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            if self.state.sides[side].pokemon[mon_id as usize].fainted {
                continue;
            }
            let ab = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            if ab == "shieldsdown" {
                self.check_shields_down(side);
            } else if ab == "hungerswitch" {
                let cur_sp = self.dex.species
                    [self.state.sides[side].pokemon[mon_id as usize].species_idx]
                    .id
                    .as_str();
                if cur_sp == "morpeko" {
                    self.forme_change_battle(side, mon_id, "morpekohangry", false);
                } else if cur_sp == "morpekohangry" {
                    self.forme_change_battle(side, mon_id, "morpeko", false);
                }
            }
        }

        // Exact Showdown `battle.js:346` + `lockedmove` residual:
        // `duration--` -> `onEnd` runs BEFORE `onResidual`:
        // - If `!moved_this_turn` (`cant` prevented move, so `duration` was 1 -> 0): `onEnd` runs
        //   (and `onResidual` is skipped), triggering fatigue confusion iff `trueDuration <= 1` (`locked_move_turns == 1`).
        // - If `moved_this_turn` (`duration` was 2 -> 1): `onResidual` runs and deletes `lockedmove` if `status == Slp`.
        let locked_sides: Vec<usize> = res_volatiles
            .iter()
            .filter_map(|&(_, kind, s)| if kind == 5 { Some(s) } else { None })
            .collect();
        for side in locked_sides {
            if let Some(mon_id) = self.state.sides[side].active[0] {
                let trigger_fatigue = {
                    let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
                    if mon.fainted || mon.locked_move_turns == 0 {
                        false
                    } else if !mon.moved_this_turn {
                        let confuse = mon.locked_move_turns == 1;
                        mon.locked_move_turns = 0;
                        mon.locked_move_slot = None;
                        confuse
                    } else if mon.status == Status::Slp {
                        mon.locked_move_turns = 0;
                        mon.locked_move_slot = None;
                        false
                    } else {
                        false
                    }
                };
                if trigger_fatigue {
                    let confuse_ok = {
                        let m = &self.state.sides[side].pokemon[mon_id as usize];
                        let misty_blocked =
                            self.state.field.terrain == Terrain::Misty && self.is_grounded(m);
                        !m.fainted
                            && self.eff_ability_id(m) != "owntempo"
                            && !misty_blocked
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
            }
        }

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
                if mon.ally_switch_turns > 0 {
                    mon.ally_switch_turns -= 1;
                    if mon.ally_switch_turns == 0 {
                        mon.ally_switch_counter = 0;
                    }
                }
                if mon.lock_on_turns > 0 {
                    mon.lock_on_turns -= 1;
                }
                if mon.uproar_turns > 0 {
                    let is_struggle = mon
                        .last_move_idx
                        .is_some_and(|i| self.dex.moves[i].id == "struggle");
                    if mon.throat_chop_turns > 0 || is_struggle {
                        mon.uproar_turns = 0;
                    } else {
                        mon.uproar_turns -= 1;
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
}
