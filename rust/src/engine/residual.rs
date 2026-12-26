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
                let denom = self.config.salt_cure_denom(ws);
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
}
