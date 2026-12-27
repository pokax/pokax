//! Berry, herb, terrain seed, and reactive item trigger handlers.
//! Supports `Klutz`, `Magic Room`, `Ripen` (2x), `Cheek Pouch`, `Cud Chew`, `Harvest`, `Pickup`,
//! `Unburden`, and `Mental Herb` (including `Attract`).

use crate::dispatch::{AbilityRule, ItemRule};
use crate::pkai::{BoostStage, ItemState, PkAIEvent, Slot};
use crate::state::{Status, Terrain};

use super::{pk_boosts, pk_mon, pk_side, pk_stat, pk_status, BattleCore};

impl<const TRACKERS: usize> BattleCore<TRACKERS> {
    pub(super) fn foe_has_unnerve(&self, side: usize) -> bool {
        self.state.sides[1 - side]
            .active_mon(0)
            .is_some_and(|p| !p.fainted && self.eff_ability_rule(p) == AbilityRule::Unnerve)
    }

    pub(super) fn mark_unburden_if_needed(&mut self, side: usize, mon_id: u8) {
        let is_unburden = self.eff_ability_rule(&self.state.sides[side].pokemon[mon_id as usize])
            == AbilityRule::Unburden;
        if is_unburden {
            self.state.sides[side].pokemon[mon_id as usize].unburden = true;
        }
    }

    /// Unified post-berry hook: marks `ate_berry`, arms `Cud Chew` (unless external `Bug Bite`/`Pluck`),
    /// arms `Ripen` resist-berry extra halving, and triggers `Cheek Pouch` healing.
    pub(super) fn on_berry_eaten(
        &mut self,
        side: usize,
        berry_idx: Option<usize>,
        is_external_bite: bool,
    ) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        self.state.sides[side].pokemon[mon_id as usize].ate_berry = true;
        let (fainted, ab, max_hp) = {
            let mon = &self.state.sides[side].pokemon[mon_id as usize];
            (mon.fainted, self.eff_ability_rule(mon), mon.max_hp)
        };
        if !fainted && ab == AbilityRule::CudChew && !is_external_bite {
            if let Some(bidx) = berry_idx {
                if self.dex.items[bidx].is_berry {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.cud_chew_berry = Some(bidx);
                    m.cud_chew_counter = if self.queue_has_more { 2 } else { 1 };
                }
            }
        }
        if !fainted && ab == AbilityRule::CheekPouch {
            let needs_heal = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.hp < m.max_hp && m.heal_block_turns == 0
            };
            if needs_heal {
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: "cheekpouch".to_string(),
                });
                let heal = (max_hp / 3).max(1);
                self.heal_mon(side, heal, "cheekpouch");
            }
        }
    }

    /// Execute the `onEat` effect of any berry (shared by normal consumption, `Cud Chew`,
    /// `Bug Bite`, `Pluck`, `Teatime`, and `Stuff Cheeks`). Applies `Ripen` 2x where applicable.
    pub(super) fn apply_berry_eat_effect(
        &mut self,
        side: usize,
        berry_idx: usize,
        is_external_bite: bool,
    ) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        if self.state.sides[side].pokemon[mon_id as usize].fainted {
            return;
        }
        let berry_id = self.dex.items[berry_idx].id.clone();
        let is_ripen = self.eff_ability_rule(&self.state.sides[side].pokemon[mon_id as usize])
            == AbilityRule::Ripen;
        let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;

        match berry_id.as_str() {
            "sitrusberry" => {
                let base = (max_hp / 4).max(1);
                let amt = if is_ripen { base * 2 } else { base };
                self.heal_mon(side, amt, "sitrusberry");
            }
            "oranberry" => {
                let amt = if is_ripen { 20 } else { 10 };
                self.heal_mon(side, amt, "oranberry");
            }
            "lumberry" => {
                let (old_st, had_conf) = {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    let st = m.status;
                    let c = m.confusion_turns > 0;
                    m.status = Status::None;
                    m.status_turns = 0;
                    m.toxic_counter = 0;
                    m.confusion_turns = 0;
                    (st, c)
                };
                if old_st != Status::None {
                    self.emit_public(|_| PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status(old_st.as_str()),
                        source: "lumberry".to_string(),
                    });
                }
                if had_conf {
                    self.emit_public(|_| PkAIEvent::Volatile {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        volatile: "confusion".to_string(),
                        active: false,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                }
            }
            "cheriberry" | "chestoberry" | "pechaberry" | "rawstberry" | "aspearberry" => {
                let cur_st = self.state.sides[side].pokemon[mon_id as usize].status;
                let matches = matches!(
                    (berry_id.as_str(), cur_st),
                    ("cheriberry", Status::Par)
                        | ("chestoberry", Status::Slp)
                        | ("pechaberry", Status::Psn | Status::Tox)
                        | ("rawstberry", Status::Brn)
                        | ("aspearberry", Status::Frz)
                );
                if matches {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status = Status::None;
                    m.status_turns = 0;
                    m.toxic_counter = 0;
                    self.emit_public(|_| PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status(cur_st.as_str()),
                        source: berry_id.clone(),
                    });
                }
            }
            "persimberry" => {
                if self.state.sides[side].pokemon[mon_id as usize].confusion_turns > 0 {
                    self.state.sides[side].pokemon[mon_id as usize].confusion_turns = 0;
                    self.emit_public(|_| PkAIEvent::Volatile {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        volatile: "confusion".to_string(),
                        active: false,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                }
            }
            "leppaberry" => {
                let target_slot = {
                    let mon = &self.state.sides[side].pokemon[mon_id as usize];
                    mon.moves_slice()
                        .iter()
                        .position(|ms| ms.pp == 0)
                        .or_else(|| mon.moves_slice().iter().position(|ms| ms.pp < ms.max_pp))
                };
                if let Some(slot) = target_slot {
                    let add_pp = if is_ripen { 20 } else { 10 };
                    let (mv_id, added) = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        let ms = &mut m.moves[slot];
                        let before = ms.pp;
                        ms.pp = (ms.pp + add_pp).min(ms.max_pp);
                        (
                            self.dex.moves[ms.index()].id.clone(),
                            (ms.pp - before) as i8,
                        )
                    };
                    if added > 0 {
                        self.emit_public(|_| PkAIEvent::PpChange {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            move_id: mv_id,
                            delta: added,
                        });
                    }
                }
            }
            _ => {}
        }
        self.on_berry_eaten(side, Some(berry_idx), is_external_bite);
    }

    pub(super) fn check_switch_in_items(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return;
        }
        if self.eff_item_rule(mon) == ItemRule::AirBalloon && self.state.field.gravity == 0 {
            self.emit_public(|_| PkAIEvent::RevealItem {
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

    pub(super) fn check_terrain_seed(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return;
        }
        let item = self.eff_item_id(mon);
        let match_stat = match (item, self.state.field.terrain) {
            ("electricseed", Terrain::Electric) => Some((1usize, "electricseed")),
            ("grassyseed", Terrain::Grassy) => Some((1usize, "grassyseed")),
            ("mistyseed", Terrain::Misty) => Some((3usize, "mistyseed")),
            ("psychicseed", Terrain::Psychic) => Some((3usize, "psychicseed")),
            _ => None,
        };
        if let Some((stat_idx, item_name)) = match_stat {
            self.consume_held_item(side, mon_id);
            self.emit_public(|_| PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: item_name.to_string(),
                state: ItemState::Consumed,
            });
            self.apply_stat_boost(side, stat_idx, 1, false);
        }
    }

    pub(super) fn check_status_berries(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.status == Status::None {
            return;
        }
        let item = self.eff_item_id(mon);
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
        if matches && !self.foe_has_unnerve(side) {
            let item_idx = mon.item_idx.expect("active berry");
            let bidx = self.consume_held_item(side, mon_id);
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.status = Status::None;
            m.status_turns = 0;
            m.toxic_counter = 0;
            self.emit_public(|engine| PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: engine.dex.items[item_idx].id.clone(),
                state: ItemState::Consumed,
            });
            self.emit_public(|engine| PkAIEvent::CureStatus {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                status: pk_status(st.as_str()),
                source: engine.dex.items[item_idx].id.clone(),
            });
            self.on_berry_eaten(side, bidx, false);
        }
    }

    pub(super) fn check_confusion_berries(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.confusion_turns == 0 {
            return;
        }
        let item = self.eff_item_id(mon);
        if matches!(item, "persimberry" | "lumberry") && !self.foe_has_unnerve(side) {
            let item_idx = mon.item_idx.expect("active berry");
            let bidx = self.consume_held_item(side, mon_id);
            self.state.sides[side].pokemon[mon_id as usize].confusion_turns = 0;
            self.emit_public(|engine| PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: engine.dex.items[item_idx].id.clone(),
                state: ItemState::Consumed,
            });
            self.emit_public(|_| PkAIEvent::Volatile {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                volatile: "confusion".to_string(),
                active: false,
                detail: None,
                duration: None,
                sub_hp: None,
            });
            self.on_berry_eaten(side, bidx, false);
        }
    }

    pub(super) fn check_leppa_berry(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted
            || self.eff_item_rule(mon) != ItemRule::LeppaBerry
            || self.foe_has_unnerve(side)
        {
            return;
        }
        let zero_slot = mon.moves_slice().iter().position(|ms| ms.pp == 0);
        if let Some(slot) = zero_slot {
            let add_pp = if self.eff_ability_rule(mon) == AbilityRule::Ripen {
                20
            } else {
                10
            };
            let bidx = self.consume_held_item(side, mon_id);
            let (mv_id, added) = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                let ms = &mut m.moves[slot];
                let before = ms.pp;
                ms.pp = (ms.pp + add_pp).min(ms.max_pp);
                (
                    self.dex.moves[ms.index()].id.clone(),
                    (ms.pp - before) as i8,
                )
            };
            self.emit_public(|_| PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "leppaberry".to_string(),
                state: ItemState::Consumed,
            });
            if added > 0 {
                self.emit_public(|_| PkAIEvent::PpChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: mv_id,
                    delta: added,
                });
            }
            self.on_berry_eaten(side, bidx, false);
        }
    }

    pub(super) fn check_mental_herb(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || self.eff_item_rule(mon) != ItemRule::MentalHerb {
            return;
        }
        if mon.taunt_turns > 0
            || mon.encore_turns > 0
            || mon.disable_turns > 0
            || mon.attracted
            || mon.heal_block_turns > 0
            || mon.torment
        {
            let (had_t, had_e, had_d, had_a, had_hb, had_tor) = (
                mon.taunt_turns > 0,
                mon.encore_turns > 0,
                mon.disable_turns > 0,
                mon.attracted,
                mon.heal_block_turns > 0,
                mon.torment,
            );
            self.consume_held_item(side, mon_id);
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.taunt_turns = 0;
            m.encore_turns = 0;
            m.encore_move_idx = None;
            m.disable_turns = 0;
            m.disable_move_idx = None;
            m.attracted = false;
            m.heal_block_turns = 0;
            m.torment = false;
            self.emit_public(|_| PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "mentalherb".to_string(),
                state: ItemState::Consumed,
            });
            for (flag, name) in [
                (had_t, "taunt"),
                (had_e, "encore"),
                (had_d, "disable"),
                (had_a, "attract"),
                (had_hb, "healblock"),
                (had_tor, "torment"),
            ] {
                if flag {
                    self.emit_public(|_| PkAIEvent::Volatile {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        volatile: name.to_string(),
                        active: false,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                }
            }
        }
    }

    pub(super) fn check_hp_berries(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || u32::from(mon.hp) * 2 > u32::from(mon.max_hp) {
            return;
        }
        let item = self.eff_item_rule(mon);
        if !matches!(item, ItemRule::SitrusBerry | ItemRule::OranBerry)
            || self.foe_has_unnerve(side)
        {
            return;
        }
        let max_hp = mon.max_hp;
        let is_ripen = self.eff_ability_rule(mon) == AbilityRule::Ripen;
        if item == ItemRule::SitrusBerry {
            let bidx = self.consume_held_item(side, mon_id);
            self.emit_public(|_| PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "sitrusberry".to_string(),
                state: ItemState::Consumed,
            });
            let base = (max_hp / 4).max(1);
            let amt = if is_ripen { base * 2 } else { base };
            self.heal_mon(side, amt, "sitrusberry");
            self.on_berry_eaten(side, bidx, false);
        } else {
            let bidx = self.consume_held_item(side, mon_id);
            self.emit_public(|_| PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "oranberry".to_string(),
                state: ItemState::Consumed,
            });
            let amt = if is_ripen { 20 } else { 10 };
            self.heal_mon(side, amt, "oranberry");
            self.on_berry_eaten(side, bidx, false);
        }
    }

    pub(super) fn flush_reactive_herbs(&mut self) {
        for side in 0..2 {
            let Some(mon_id) = self.state.sides[side].active[0] else {
                continue;
            };
            let mon = &self.state.sides[side].pokemon[mon_id as usize];
            if mon.fainted {
                continue;
            }
            // 1. Opportunist ability copies foe positive boosts (cannot re-trigger foe Opportunist/Mirror Herb)
            if mon.opportunist_ready && self.eff_ability_rule(mon) == AbilityRule::Opportunist {
                let boosts = mon.opportunist_boosts;
                {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.opportunist_ready = false;
                    m.opportunist_boosts = [0; 7];
                }
                self.emit_public(|_| PkAIEvent::RevealAbility {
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
                        self.emit_public(|_| PkAIEvent::Boost {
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
            let item = self.eff_item_rule(mon);
            if item == ItemRule::WhiteHerb {
                let has_neg = mon.boosts.iter().any(|&b| b < 0);
                if has_neg {
                    self.consume_held_item(side, mon_id);
                    let new_boosts = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        for b in &mut m.boosts {
                            if *b < 0 {
                                *b = 0;
                            }
                        }
                        m.boosts
                    };
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: "whiteherb".to_string(),
                        state: ItemState::Consumed,
                    });
                    self.emit_public(|_| PkAIEvent::SetBoosts {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        boosts: pk_boosts(new_boosts),
                        source: "whiteherb".to_string(),
                    });
                }
            } else if item == ItemRule::MirrorHerb && mon.mirror_herb_ready {
                let boosts = mon.mirror_herb_boosts;
                self.consume_held_item(side, mon_id);
                {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.mirror_herb_ready = false;
                    m.mirror_herb_boosts = [0; 7];
                }
                self.emit_public(|_| PkAIEvent::RevealItem {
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
                        self.emit_public(|_| PkAIEvent::Boost {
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
}
