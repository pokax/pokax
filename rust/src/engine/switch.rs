//! Switching, entry hazards, switch-in/out abilities, Mega Evolution, weather, and terrain.

use crate::dex::TypeId;
use crate::pkai::{ItemState, PkAIEvent, Slot};
use crate::state::{MoveSlot, Status, Terrain, Weather};

use super::{
    apply_boost, pk_boosts, pk_mon, pk_side, pk_status, pk_status_opt, pk_terrain, pk_type,
    pk_weather, BattleEngine,
};

impl BattleEngine {
    pub(super) fn trigger_switch_out_abilities(&mut self, side: usize) {
        let mut private_cure: Option<(u8, String)> = None;
        let mut private_heal: Option<(u8, u16, u16)> = None;
        let hero_forme_mon = if let Some(cur) = self.state.sides[side].active_mon_mut(0) {
            let ab = cur.ability_id(&self.dex).to_string();
            let mid = cur.mon_id;
            if ab == "naturalcure" && cur.status != Status::None {
                let old_st = cur.status.as_str().to_string();
                cur.status = Status::None;
                cur.status_turns = 0;
                private_cure = Some((mid, old_st));
            }
            if ab == "regenerator" && !cur.fainted && cur.hp < cur.max_hp {
                let heal = (cur.max_hp / 3).max(1);
                cur.hp = (cur.hp + heal).min(cur.max_hp);
                private_heal = Some((mid, cur.hp, cur.max_hp));
            }
            // Zero to Hero (Palafin -> Palafin-Hero permanent forme change on first switch-out!)
            let mut emit_hero_forme = None;
            if ab == "zerotohero"
                && !cur.hero_transformed
                && self.dex.species[cur.base_species_idx].base_species == "palafin"
            {
                if let Some(hero_idx) = self.dex.species_idx("palafinhero") {
                    let sp = &self.dex.species[hero_idx];
                    let new_stats = self.config.compute_stats(
                        sp.base_stats,
                        cur.sp,
                        cur.ivs,
                        cur.nature,
                        cur.level,
                    );
                    cur.species_idx = hero_idx;
                    cur.base_species_idx = hero_idx;
                    cur.types = sp.types;
                    cur.has_second_type = sp.has_second_type;
                    cur.stats[1..6].copy_from_slice(&new_stats[1..6]);
                    cur.orig_stats[1..6].copy_from_slice(&new_stats[1..6]);
                    cur.base_stats[1..6].copy_from_slice(&new_stats[1..6]);
                    cur.hero_transformed = true;
                    cur.hero_message_displayed = false;
                    emit_hero_forme = Some(mid);
                }
            }
            emit_hero_forme
        } else {
            None
        };
        if let Some(mid) = hero_forme_mon {
            self.emit_public(PkAIEvent::FormeChange {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mid),
                new_species: "palafinhero".to_string(),
                permanent: true,
            });
        }
        // Bench Regenerator / Natural Cure updates are private to `side` (matching Showdown `|request|`)
        if let Some((mid, old_st)) = private_cure {
            let ev = PkAIEvent::CureStatus {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mid),
                status: pk_status(&old_st),
                source: "naturalcure".to_string(),
            };
            self.emit_to(side, ev.clone());
            self.emit_to(3, ev);
        }
        if let Some((mid, hp_n, hp_d)) = private_heal {
            let ev = PkAIEvent::Heal {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mid),
                hp_num: hp_n,
                hp_den: hp_d,
                source: "regenerator".to_string(),
            };
            self.emit_to(side, ev.clone());
            self.emit_to(3, ev);
        }
    }

    pub(super) fn switch_in_mon(
        &mut self,
        side: usize,
        to_mon: u8,
        reason: &str,
        apply_hazards: bool,
    ) {
        let is_baton_pass = std::mem::take(&mut self.state.sides[side].pending_baton_pass);
        let mut bp_snapshot = None;
        if let Some(prev_id) = self.state.sides[side].active[0] {
            if prev_id != to_mon {
                // Exact Showdown `abilities.js:553`: `Cloud Nine` / `Air Lock` `onEnd` calls `eachEvent('WeatherChange')`!
                let prev_cloud_nine = {
                    let p = &self.state.sides[side].pokemon[prev_id as usize];
                    !p.fainted && matches!(self.eff_ability_id(p), "cloudnine" | "airlock")
                };
                if prev_cloud_nine {
                    self.each_event_update();
                }
                if is_baton_pass {
                    let prev_ro = self.state.sides[side].pokemon[prev_id as usize];
                    bp_snapshot = Some((
                        prev_ro.boosts,
                        prev_ro.substitute_hp,
                        prev_ro.leech_seed,
                        prev_ro.focus_energy,
                        prev_ro.confusion_turns,
                        prev_ro.cursed,
                        prev_ro.perish_turns,
                        prev_ro.ingrain,
                        prev_ro.aqua_ring,
                        prev_ro.magnet_rise_turns,
                        prev_ro.no_retreat,
                        prev_ro.octolock,
                        prev_ro.power_trick,
                        prev_ro.gastro_acid,
                        prev_ro.partially_trapped_turns,
                        prev_ro.partially_trapped_band,
                    ));
                }
                let prev = &mut self.state.sides[side].pokemon[prev_id as usize];
                prev.clear_volatiles_on_switch_out();
                // Revert non-permanent forme changes (Aegislash-Blade, Castform-*, Cramorant-*, Morpeko-Hangry)
                if prev.species_idx != prev.base_species_idx {
                    let base_idx = prev.base_species_idx;
                    let sp = &self.dex.species[base_idx];
                    let new_stats = self.config.compute_stats(
                        sp.base_stats,
                        prev.sp,
                        prev.ivs,
                        prev.nature,
                        prev.level,
                    );
                    prev.species_idx = base_idx;
                    prev.stats[1..6].copy_from_slice(&new_stats[1..6]);
                    prev.base_stats[1..6].copy_from_slice(&new_stats[1..6]);
                }
                // Restore base species types on switch-out (reverts Protean / Libero / Soak / Magic Powder / Color Change / Mimicry)
                let sp = &self.dex.species[prev.species_idx];
                prev.types = sp.types;
                prev.has_second_type = sp.has_second_type;
                prev.added_type = None;
                // Trapping moves, Attract, Syrup Bomb, and Octolock release foe on switch-out
                // (Note: `lockon` volatile persists on foe until duration expires, bound to `lock_on_target`!)
                let released_opp_pt =
                    if let Some(opp_mon) = self.state.sides[1 - side].active_mon_mut(0) {
                        let was_pt = opp_mon.partially_trapped_turns > 0;
                        opp_mon.trapped_by_move = false;
                        opp_mon.partially_trapped_turns = 0;
                        opp_mon.partially_trapped_band = false;
                        opp_mon.attracted = false;
                        opp_mon.syrup_bomb_turns = 0;
                        opp_mon.octolock = false;
                        if was_pt {
                            self.state.sides[1 - side].active[0]
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                if let Some(opp_id) = released_opp_pt {
                    self.emit_public(PkAIEvent::Volatile {
                        side: pk_side(1 - side),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        volatile: "partiallytrapped".to_string(),
                        active: false,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                }
            }
        }
        // Keep Showdown's live party_order in sync (swap slot 0 with `to_mon`'s position)
        if let Some(pos) = self.state.sides[side]
            .party_order
            .iter()
            .position(|&m| m == to_mon)
        {
            self.state.sides[side].party_order.swap(0, pos);
        }
        // Illusion `onBeforeSwitchIn`: disguise as the last non-fainted mon in party_order after self
        let illusion_target: Option<u8> = {
            let incoming = &self.state.sides[side].pokemon[to_mon as usize];
            if self.eff_ability_id(incoming) == "illusion" {
                self.state.sides[side]
                    .party_order
                    .iter()
                    .rev()
                    .copied()
                    .find(|&mid| {
                        mid != to_mon && !self.state.sides[side].pokemon[mid as usize].fainted
                    })
            } else {
                None
            }
        };
        self.state.sides[side].active[0] = Some(to_mon);
        let shed_sub = std::mem::take(&mut self.state.sides[side].pending_shed_tail_sub);
        let apparent_sp_override =
            illusion_target.map(|id| self.state.sides[side].pokemon[id as usize].species_idx);
        let (sp_id, hp, max_hp, status_str) = {
            let mon = &mut self.state.sides[side].pokemon[to_mon as usize];
            mon.is_active = true;
            mon.first_turn_active = true;
            mon.newly_switched = reason != "lead";
            mon.protect_counter = 0;
            mon.choice_locked_slot = None;
            mon.illusion_mon_id = illusion_target;
            if shed_sub > 0 {
                mon.substitute_hp = shed_sub;
            }
            if let Some((
                boosts,
                sub_hp,
                leech_seed,
                focus_energy,
                confusion_turns,
                cursed,
                perish_turns,
                ingrain,
                aqua_ring,
                magnet_rise_turns,
                no_retreat,
                octolock,
                power_trick,
                gastro_acid,
                pt_turns,
                pt_band,
            )) = bp_snapshot
            {
                mon.boosts = boosts;
                mon.substitute_hp = sub_hp;
                mon.leech_seed = leech_seed;
                mon.focus_energy = focus_energy;
                mon.confusion_turns = confusion_turns;
                mon.cursed = cursed;
                mon.perish_turns = perish_turns;
                mon.ingrain = ingrain;
                mon.aqua_ring = aqua_ring;
                mon.magnet_rise_turns = magnet_rise_turns;
                mon.no_retreat = no_retreat;
                mon.octolock = octolock;
                if power_trick {
                    mon.power_trick = true;
                    mon.stats.swap(1, 2);
                }
                if gastro_acid {
                    let cant_sup = mon
                        .ability_idx
                        .is_some_and(|ai| self.dex.abilities[ai].cant_suppress);
                    let shield = self.state.field.magic_room == 0
                        && mon.item_id(&self.dex) == "abilityshield";
                    if !cant_sup && !shield {
                        mon.gastro_acid = true;
                    }
                }
                mon.partially_trapped_turns = pt_turns;
                mon.partially_trapped_band = pt_band;
            }
            let apparent_sp_idx = apparent_sp_override.unwrap_or(mon.species_idx);
            (
                self.dex.species[apparent_sp_idx].id.clone(),
                mon.hp,
                mon.max_hp,
                mon.status.as_str().to_string(),
            )
        };
        self.emit_public(PkAIEvent::Switch {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(to_mon),
            disguised_as: illusion_target.map(pk_mon),
            species: sp_id,
            hp_num: hp,
            hp_den: max_hp,
            status: pk_status_opt(&status_str),
            reason: reason.to_string(),
        });
        if shed_sub > 0 {
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(to_mon),
                volatile: "substitute".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
        }
        // Showdown `switchIn` caches the incoming Pokémon's speed BEFORE `runSwitch` hazards (Sticky Web)!
        self.cached_speed[side] = self.effective_action_speed(side);

        if apply_hazards {
            self.apply_entry_hazards(side);
        }
    }

    pub(super) fn apply_entry_hazards(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || self.eff_item_id(mon) == "heavydutyboots" {
            return;
        }
        let orig_hp = mon.hp;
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

        // Check Emergency Exit after Stealth Rock / Spikes hazard damage
        self.check_emergency_exit(side, orig_hp);

        // Toxic Spikes
        let tspikes = self.state.sides[side].toxic_spikes;
        if tspikes > 0 && grounded {
            let is_poison =
                self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Poison);
            if is_poison {
                self.state.sides[side].toxic_spikes = 0;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(side),
                    condition: "toxicspikes".to_string(),
                    layers: 0,
                    duration: None,
                });
            } else {
                let st = if tspikes >= 2 {
                    Status::Tox
                } else {
                    Status::Psn
                };
                self.try_inflict_status(side, st, "toxicspikes");
            }
        }

        // Sticky Web
        if self.state.sides[side].sticky_web && grounded {
            self.apply_stat_boost(side, 4, -1, true);
        }
        self.check_hp_berries(side);
    }

    pub(super) fn trigger_simultaneous_switch_in_abilities(&mut self, sides: &[usize]) {
        // Exact Showdown `BattleActions.runSwitch` (`battle-actions.js:224-227`):
        // sorts `getAllActive(true)` via `speedSort` (setting `speedOrder`), then runs
        // `fieldEvent('SwitchIn', switchersIn)` in that exact order without re-shuffling.
        let mut all_active: Vec<(usize, i32)> = (0..2)
            .filter(|&s| self.state.sides[s].active[0].is_some())
            .map(|s| (s, self.cached_speed[s]))
            .collect();
        all_active.sort_by_key(|b| std::cmp::Reverse(b.1));
        if all_active.len() == 2 && all_active[0].1 == all_active[1].1 {
            self.rng.shuffle(&mut all_active, 0, 2);
        }
        for (s, _) in all_active {
            if sides.contains(&s) {
                self.check_healing_wish(s);
                self.apply_entry_hazards(s);
                self.trigger_switch_in_ability(s);
            }
        }
    }

    pub(super) fn check_healing_wish(&mut self, side: usize) {
        if !self.state.sides[side].healing_wish {
            return;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let (needs_heal, max_hp, old_status) = {
            let m = &self.state.sides[side].pokemon[mon_id as usize];
            (
                !m.fainted && (m.hp < m.max_hp || m.status != Status::None),
                m.max_hp,
                m.status,
            )
        };
        if needs_heal {
            self.state.sides[side].healing_wish = false;
            self.emit_public(PkAIEvent::SlotCondition {
                side: pk_side(side),
                slot: Slot::A,
                condition: "healingwish".to_string(),
                active: false,
                source_mon: None,
                duration: None,
            });
            self.heal_mon(side, max_hp, "healingwish");
            if old_status != Status::None {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.status = Status::None;
                m.status_turns = 0;
                m.toxic_counter = 0;
                self.emit_public(PkAIEvent::CureStatus {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    status: pk_status(old_status.as_str()),
                    source: "healingwish".to_string(),
                });
            }
        }
    }

    pub(super) fn trigger_switch_in_ability(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return;
        }
        let ab = mon.ability_id(&self.dex).to_string();
        let opp = 1 - side;

        match ab.as_str() {
            "intimidate" => {
                // Exact Showdown `intimidate.onStart`: only activates & announces if foe has an
                // unfainted active Pokémon (does not announce when pivoting after KO!).
                if let Some(oid) = self.state.sides[opp].active[0] {
                    if !self.state.sides[opp].pokemon[oid as usize].fainted {
                        self.emit_public(PkAIEvent::RevealAbility {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            ability: ab,
                        });
                        let opp_ab = self.state.sides[opp].pokemon[oid as usize]
                            .ability_id(&self.dex)
                            .to_string();
                        let opp_sub = self.state.sides[opp].pokemon[oid as usize].substitute_hp > 0;
                        if !opp_sub {
                            if opp_ab == "guarddog" {
                                self.emit_public(PkAIEvent::RevealAbility {
                                    side: pk_side(opp),
                                    slot: Slot::A,
                                    mon_id: pk_mon(oid),
                                    ability: opp_ab,
                                });
                                self.apply_stat_boost(opp, 0, 1, false);
                            } else if matches!(
                                opp_ab.as_str(),
                                "oblivious" | "owntempo" | "innerfocus" | "scrappy"
                            ) {
                                // Immune to Intimidate in Gen 8+/Champions (`|-fail|...|unboost|[from] ability:...`)
                                self.emit_public(PkAIEvent::RevealAbility {
                                    side: pk_side(opp),
                                    slot: Slot::A,
                                    mon_id: pk_mon(oid),
                                    ability: opp_ab,
                                });
                            } else {
                                let lowered = self.apply_stat_boost(opp, 0, -1, true);
                                if lowered {
                                    if opp_ab == "rattled" {
                                        self.emit_public(PkAIEvent::RevealAbility {
                                            side: pk_side(opp),
                                            slot: Slot::A,
                                            mon_id: pk_mon(oid),
                                            ability: opp_ab,
                                        });
                                        self.apply_stat_boost(opp, 4, 1, false);
                                    }
                                    let omon = &self.state.sides[opp].pokemon[oid as usize];
                                    if !omon.fainted
                                        && self.eff_item_id(omon) == "adrenalineorb"
                                        && omon.boosts[4] < 6
                                    {
                                        self.consume_held_item(opp, oid);
                                        self.emit_public(PkAIEvent::RevealItem {
                                            side: pk_side(opp),
                                            slot: Slot::A,
                                            mon_id: pk_mon(oid),
                                            item: "adrenalineorb".to_string(),
                                            state: ItemState::Consumed,
                                        });
                                        self.apply_stat_boost(opp, 4, 1, false);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "drought" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                let turns = if self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                    == "heatrock"
                {
                    8
                } else {
                    5
                };
                self.set_weather(Weather::Sun, turns, "drought");
            }
            "drizzle" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                let turns = if self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                    == "damprock"
                {
                    8
                } else {
                    5
                };
                self.set_weather(Weather::Rain, turns, "drizzle");
            }
            "sandstream" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                let turns = if self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                    == "smoothrock"
                {
                    8
                } else {
                    5
                };
                self.set_weather(Weather::Sand, turns, "sandstream");
            }
            "snowwarning" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                let turns = if self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                    == "icyrock"
                {
                    8
                } else {
                    5
                };
                self.set_weather(Weather::Snow, turns, "snowwarning");
            }
            "electricsurge" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.set_terrain(Terrain::Electric, 5, "electricsurge");
            }
            "grassysurge" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.set_terrain(Terrain::Grassy, 5, "grassysurge");
            }
            "mistysurge" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.set_terrain(Terrain::Misty, 5, "mistysurge");
            }
            "psychicsurge" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.set_terrain(Terrain::Psychic, 5, "psychicsurge");
            }
            "specialorder" => {
                // Mega Tatsugiri (Reg M-D): +1 SpA on entry / Mega Evolution
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                self.apply_stat_boost(side, 2, 1, false);
            }
            "trace" => {
                self.try_trace_ability(side);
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
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab,
                    });
                    self.apply_stat_boost(side, stat_i, 1, false);
                }
            }
            "screencleaner" => {
                let any_screen = (0..2).any(|s| {
                    self.state.sides[s].reflect > 0
                        || self.state.sides[s].light_screen > 0
                        || self.state.sides[s].aurora_veil > 0
                });
                if any_screen {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab,
                    });
                }
                for s in 0..2 {
                    if self.state.sides[s].reflect > 0 {
                        self.state.sides[s].reflect = 0;
                        self.emit_public(PkAIEvent::SideCondition {
                            side: pk_side(s),
                            condition: "reflect".to_string(),
                            layers: 0,
                            duration: None,
                        });
                    }
                    if self.state.sides[s].light_screen > 0 {
                        self.state.sides[s].light_screen = 0;
                        self.emit_public(PkAIEvent::SideCondition {
                            side: pk_side(s),
                            condition: "lightscreen".to_string(),
                            layers: 0,
                            duration: None,
                        });
                    }
                    if self.state.sides[s].aurora_veil > 0 {
                        self.state.sides[s].aurora_veil = 0;
                        self.emit_public(PkAIEvent::SideCondition {
                            side: pk_side(s),
                            condition: "auroraveil".to_string(),
                            layers: 0,
                            duration: None,
                        });
                    }
                }
            }
            "slowstart" => {
                self.state.sides[side].pokemon[mon_id as usize].slow_start_turns = 5;
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
            }
            "supremeoverlord" => {
                if self.state.sides[side].total_fainted > 0 {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab,
                    });
                }
            }
            "supersweetsyrup" => {
                if !self.state.sides[side].pokemon[mon_id as usize].syrup_triggered {
                    self.state.sides[side].pokemon[mon_id as usize].syrup_triggered = true;
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab,
                    });
                    if let Some(oid) = self.state.sides[opp].active[0] {
                        if self.state.sides[opp].pokemon[oid as usize].substitute_hp == 0 {
                            self.apply_stat_boost(opp, 6, -1, true);
                        }
                    }
                }
            }
            "iceface" => {
                if self.effective_weather() == Weather::Snow {
                    self.try_restore_ice_face(side);
                }
            }
            "zerotohero" => {
                let show = {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    if m.hero_transformed && !m.hero_message_displayed {
                        m.hero_message_displayed = true;
                        true
                    } else {
                        false
                    }
                };
                if show {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: "zerotohero".to_string(),
                    });
                }
            }
            "imposter" => {
                self.transform_mon(side, opp, Some("imposter"));
            }
            "forecast" => {
                self.check_forecast(side);
            }
            "mimicry" => {
                self.check_mimicry(side);
            }
            "shieldsdown" => {
                self.check_shields_down(side);
            }
            "frisk" => {
                if let Some(oid) = self.state.sides[opp].active[0] {
                    let omon = &self.state.sides[opp].pokemon[oid as usize];
                    if !omon.fainted {
                        let o_item = omon.item_id(&self.dex).to_string();
                        if !o_item.is_empty() {
                            self.emit_public(PkAIEvent::RevealAbility {
                                side: pk_side(side),
                                slot: Slot::A,
                                mon_id: pk_mon(mon_id),
                                ability: "frisk".to_string(),
                            });
                            self.emit_public(PkAIEvent::RevealItem {
                                side: pk_side(opp),
                                slot: Slot::A,
                                mon_id: pk_mon(oid),
                                item: o_item,
                                state: ItemState::Held,
                            });
                        }
                    }
                }
            }
            "anticipation" => {
                let shudder = self.state.sides[opp].active_mon(0).is_some_and(|omon| {
                    if omon.fainted {
                        return false;
                    }
                    let my_mon = &self.state.sides[side].pokemon[mon_id as usize];
                    omon.moves_slice().iter().any(|ms| {
                        let md = &self.dex.moves[ms.move_idx];
                        if md.category == crate::dex::MoveCategory::Status {
                            return false;
                        }
                        if md.ohko.is_some() {
                            return true;
                        }
                        self.dex
                            .type_effectiveness(md.move_type, my_mon.types, my_mon.has_second_type)
                            .is_some_and(|e| e > 0)
                    })
                });
                if shudder {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: "anticipation".to_string(),
                    });
                }
            }
            "forewarn" => {
                let warn_moves: Vec<usize> = if let Some(omon) = self.state.sides[opp].active_mon(0)
                {
                    if omon.fainted {
                        Vec::new()
                    } else {
                        let mut best_bp = 1u16;
                        let mut list = Vec::new();
                        for ms in omon.moves_slice() {
                            let md = &self.dex.moves[ms.move_idx];
                            let mut bp = md.base_power;
                            if md.ohko.is_some() {
                                bp = 150;
                            }
                            if matches!(md.id.as_str(), "counter" | "metalburst" | "mirrorcoat") {
                                bp = 120;
                            }
                            if bp == 1 {
                                bp = 80;
                            }
                            if bp == 0 && md.category != crate::dex::MoveCategory::Status {
                                bp = 80;
                            }
                            if bp > best_bp {
                                best_bp = bp;
                                list.clear();
                                list.push(ms.move_idx);
                            } else if bp == best_bp {
                                list.push(ms.move_idx);
                            }
                        }
                        list
                    }
                } else {
                    Vec::new()
                };
                if !warn_moves.is_empty() {
                    let _chosen = self.rng.sample(&warn_moves);
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: "forewarn".to_string(),
                    });
                }
            }
            "cloudnine" | "airlock" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
                // Exact Showdown `abilities.js:549`: `onStart` calls `eachEvent('WeatherChange')`!
                self.each_event_update();
            }
            "unnerve" | "fairyaura" | "darkaura" | "pressure" | "moldbreaker" | "teravolt"
            | "turboblaze" | "comatose" => {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: ab,
                });
            }
            "thermalexchange" | "waterveil" | "waterbubble" => {
                if self.state.sides[side].pokemon[mon_id as usize].status == Status::Brn {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status = Status::None;
                    m.status_turns = 0;
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab.clone(),
                    });
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status("brn"),
                        source: ab,
                    });
                }
            }
            "limber" => {
                if self.state.sides[side].pokemon[mon_id as usize].status == Status::Par {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status = Status::None;
                    m.status_turns = 0;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status("par"),
                        source: ab,
                    });
                }
            }
            "insomnia" | "vitalspirit" => {
                if self.state.sides[side].pokemon[mon_id as usize].status == Status::Slp {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status = Status::None;
                    m.status_turns = 0;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status("slp"),
                        source: ab,
                    });
                }
            }
            "immunity" | "pastelveil" => {
                let st = self.state.sides[side].pokemon[mon_id as usize].status;
                if matches!(st, Status::Psn | Status::Tox) {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status = Status::None;
                    m.status_turns = 0;
                    m.toxic_counter = 0;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status(st.as_str()),
                        source: ab,
                    });
                }
            }
            "magmaarmor" => {
                if self.state.sides[side].pokemon[mon_id as usize].status == Status::Frz {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status = Status::None;
                    m.status_turns = 0;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status("frz"),
                        source: ab,
                    });
                }
            }
            "owntempo" => {
                if self.state.sides[side].pokemon[mon_id as usize].confusion_turns > 0 {
                    self.state.sides[side].pokemon[mon_id as usize].confusion_turns = 0;
                }
            }
            "oblivious" => {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.attracted = false;
                m.taunt_turns = 0;
            }
            _ => {}
        }
    }

    /// Non-permanent battle forme change (Aegislash, Castform, Cramorant, Morpeko, Minior).
    pub(super) fn forme_change_battle(
        &mut self,
        side: usize,
        mon_id: u8,
        target_species_id: &str,
        update_types: bool,
    ) -> bool {
        let Some(target_idx) = self.dex.species_idx(target_species_id) else {
            return false;
        };
        if self.state.sides[side].pokemon[mon_id as usize].species_idx == target_idx {
            return false;
        }
        let sp = &self.dex.species[target_idx];
        let mon_copy = self.state.sides[side].pokemon[mon_id as usize];
        let new_stats = self.config.compute_stats(
            sp.base_stats,
            mon_copy.sp,
            mon_copy.ivs,
            mon_copy.nature,
            mon_copy.level,
        );
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.species_idx = target_idx;
            if update_types {
                m.types = sp.types;
                m.has_second_type = sp.has_second_type;
            }
            m.stats[1..6].copy_from_slice(&new_stats[1..6]);
            m.base_stats[1..6].copy_from_slice(&new_stats[1..6]);
        }
        self.cached_speed[side] = self.effective_action_speed(side);
        self.emit_public(PkAIEvent::FormeChange {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            new_species: target_species_id.to_string(),
            permanent: false,
        });
        true
    }

    /// Exact Showdown `Pokemon.transformInto` (used by `Imposter` and `Transform` move).
    pub(super) fn transform_mon(
        &mut self,
        side: usize,
        opp: usize,
        source_ability: Option<&str>,
    ) -> bool {
        let (Some(mon_id), Some(opp_id)) = (
            self.state.sides[side].active[0],
            self.state.sides[opp].active[0],
        ) else {
            return false;
        };
        let me = self.state.sides[side].pokemon[mon_id as usize];
        let target = self.state.sides[opp].pokemon[opp_id as usize];
        if me.fainted
            || target.fainted
            || me.transformed
            || target.transformed
            || me.illusion_mon_id.is_some()
            || target.illusion_mon_id.is_some()
            || target.substitute_hp > 0
        {
            return false;
        }
        let mut new_moves = [MoveSlot::default(); 4];
        for (i, ms) in target.moves_slice().iter().enumerate() {
            let pp = self.dex.moves[ms.move_idx].pp.min(5);
            new_moves[i] = MoveSlot {
                move_idx: ms.move_idx,
                pp,
                max_pp: pp,
                disabled: false,
            };
        }
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.pre_transform_species_idx = m.species_idx;
            m.pre_transform_types = m.types;
            m.pre_transform_has_second_type = m.has_second_type;
            m.pre_transform_stats = m.stats;
            m.pre_transform_moves = m.moves;
            m.pre_transform_num_moves = m.num_moves;

            m.transformed = true;
            m.species_idx = target.species_idx;
            m.types = target.types;
            m.has_second_type = target.has_second_type;
            m.added_type = target.added_type;
            m.stats[1..6].copy_from_slice(&target.stats[1..6]);
            m.moves = new_moves;
            m.num_moves = target.num_moves;
            m.boosts = target.boosts;
            m.focus_energy = target.focus_energy;
            m.times_attacked = target.times_attacked;
            m.ability_idx = target.ability_idx;
        }
        // Exact Showdown `transformInto -> setSpecies`: `this.speed = spreadModify(target.species.baseStats, self.set).spe`
        // (raw speed from target's base Spe + transformer's own EVs/IVs/Nature, WITHOUT Choice Scarf/boosts until next `updateSpeed`!)
        let tsp = &self.dex.species[target.species_idx];
        let set_spe = self
            .config
            .compute_stats(tsp.base_stats, me.sp, me.ivs, me.nature, me.level)[5];
        self.cached_speed[side] = set_spe as i32;
        if let Some(ab) = source_ability {
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                ability: ab.to_string(),
            });
        }
        let new_sp = self.dex.species[target.species_idx].id.clone();
        self.emit_public(PkAIEvent::FormeChange {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            new_species: new_sp,
            permanent: false,
        });
        self.emit_public(PkAIEvent::SetBoosts {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            boosts: pk_boosts(target.boosts),
            source: source_ability.unwrap_or("transform").to_string(),
        });
        let moved_list: Vec<(String, u8)> = new_moves[..target.num_moves as usize]
            .iter()
            .map(|ms| (self.dex.moves[ms.move_idx].id.clone(), ms.pp))
            .collect();
        self.emit_public(PkAIEvent::MoveSetChange {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            moves: moved_list,
        });
        if let Some(new_ab_idx) = target.ability_idx {
            let new_ab = self.dex.abilities[new_ab_idx].id.clone();
            self.emit_public(PkAIEvent::AbilityChange {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                ability: new_ab,
                old_ability: source_ability.map(String::from),
            });
            // Trigger copied ability's switch-in effect (unless suppressed by `notransform`)
            if !self.dex.abilities[new_ab_idx].no_transform {
                self.trigger_switch_in_ability(side);
            }
        }
        true
    }

    /// Trace `onUpdate`: fires on switch-in, Mega Evolution, AND when a new traceable foe enters!
    pub(super) fn try_trace_ability(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        if self.state.sides[side].pokemon[mon_id as usize].fainted
            || self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]) != "trace"
        {
            return;
        }
        let opp = 1 - side;
        let opp_ab_info = self.state.sides[opp].active_mon(0).and_then(|om| {
            if om.fainted {
                return None;
            }
            let idx = om.ability_idx?;
            if self.dex.abilities[idx].no_trace {
                return None;
            }
            Some((idx, self.dex.abilities[idx].id.clone()))
        });
        if let Some((opp_idx, opp_ab_name)) = opp_ab_info {
            let chosen = self.rng.sample(&[opp_idx]);
            self.state.sides[side].pokemon[mon_id as usize].ability_idx = Some(chosen);
            self.emit_public(PkAIEvent::AbilityChange {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                ability: opp_ab_name.clone(),
                old_ability: Some("trace".to_string()),
            });
            if let Some(oid) = self.state.sides[opp].active[0] {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(oid),
                    ability: opp_ab_name,
                });
            }
            self.trigger_switch_in_ability(side);
        }
    }

    /// Exact Showdown `Battle.skillSwap` (used by `Wandering Spirit` and `Skill Swap` move).
    pub(super) fn skill_swap(&mut self, side_a: usize, side_b: usize) -> bool {
        let (Some(id_a), Some(id_b)) = (
            self.state.sides[side_a].active[0],
            self.state.sides[side_b].active[0],
        ) else {
            return false;
        };
        let mon_a = self.state.sides[side_a].pokemon[id_a as usize];
        let mon_b = self.state.sides[side_b].pokemon[id_b as usize];
        if mon_a.fainted || mon_b.fainted {
            return false;
        }
        let (Some(ab_a), Some(ab_b)) = (mon_a.ability_idx, mon_b.ability_idx) else {
            return false;
        };
        if self.dex.abilities[ab_a].fail_skill_swap
            || self.dex.abilities[ab_b].fail_skill_swap
            || self.eff_item_id(&mon_a) == "abilityshield"
            || self.eff_item_id(&mon_b) == "abilityshield"
        {
            return false;
        }
        let name_a = self.dex.abilities[ab_a].id.clone();
        let name_b = self.dex.abilities[ab_b].id.clone();
        self.break_illusion_if_active(side_a, id_a);
        self.break_illusion_if_active(side_b, id_b);
        self.state.sides[side_a].pokemon[id_a as usize].ability_idx = Some(ab_b);
        self.state.sides[side_a].pokemon[id_a as usize].protean_used = false;
        self.state.sides[side_b].pokemon[id_b as usize].ability_idx = Some(ab_a);
        self.state.sides[side_b].pokemon[id_b as usize].protean_used = false;
        self.emit_public(PkAIEvent::AbilityChange {
            side: pk_side(side_a),
            slot: Slot::A,
            mon_id: pk_mon(id_a),
            ability: name_b.clone(),
            old_ability: Some(name_a.clone()),
        });
        self.emit_public(PkAIEvent::AbilityChange {
            side: pk_side(side_b),
            slot: Slot::A,
            mon_id: pk_mon(id_b),
            ability: name_a,
            old_ability: Some(name_b),
        });
        // Exact Showdown `battle.js:skillSwap`: fires target's new `onStart` then source's (no speedSort!)
        self.trigger_switch_in_ability(side_b);
        self.trigger_switch_in_ability(side_a);
        true
    }

    /// Break an active `Illusion` disguise when its ability is overwritten or suppressed
    /// (`Worry Seed`, `Simple Beam`, `Entrainment`, `Gastro Acid`, `Skill Swap`), emitting `Replace`.
    pub(super) fn break_illusion_if_active(&mut self, side: usize, mon_id: u8) {
        let info = {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            if m.illusion_mon_id.take().is_some() {
                Some((
                    self.dex.species[m.species_idx].id.clone(),
                    m.hp,
                    m.max_hp,
                    m.status.as_str().to_string(),
                ))
            } else {
                None
            }
        };
        if let Some((sp_id, hp, max_hp, st_str)) = info {
            self.emit_public(PkAIEvent::Replace {
                side: pk_side(side),
                slot: Slot::A,
                true_mon_id: pk_mon(mon_id),
                species: sp_id,
                hp_num: hp,
                hp_den: max_hp,
                status: pk_status_opt(&st_str),
            });
        }
    }

    pub(super) fn check_forecast(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted
            || mon.transformed
            || self.eff_ability_id(&mon) != "forecast"
            || self.dex.species[mon.base_species_idx].base_species != "castform"
        {
            return;
        }
        let target = match self.effective_weather() {
            Weather::Sun => "castformsunny",
            Weather::Rain => "castformrainy",
            Weather::Snow => "castformsnowy",
            _ => "castform",
        };
        self.forme_change_battle(side, mon_id, target, true);
    }

    pub(super) fn check_mimicry(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || self.eff_ability_id(&mon) != "mimicry" {
            return;
        }
        let (new_types, new_has_second) = match self.state.field.terrain {
            Terrain::Electric => ([TypeId::Electric, TypeId::Electric], false),
            Terrain::Grassy => ([TypeId::Grass, TypeId::Grass], false),
            Terrain::Misty => ([TypeId::Fairy, TypeId::Fairy], false),
            Terrain::Psychic => ([TypeId::Psychic, TypeId::Psychic], false),
            Terrain::None => {
                let sp = &self.dex.species[mon.base_species_idx];
                (sp.types, sp.has_second_type)
            }
        };
        if mon.types == new_types && mon.has_second_type == new_has_second {
            return;
        }
        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
        m.types = new_types;
        m.has_second_type = new_has_second;
        let mut tvec = vec![pk_type(new_types[0])];
        if new_has_second {
            tvec.push(pk_type(new_types[1]));
        }
        self.emit_public(PkAIEvent::TypeChange {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            types: tvec,
            added: false,
        });
    }

    pub(super) fn check_shields_down(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted
            || mon.transformed
            || self.eff_ability_id(&mon) != "shieldsdown"
            || self.dex.species[mon.base_species_idx].base_species != "minior"
        {
            return;
        }
        let cur_id = self.dex.species[mon.species_idx].id.as_str();
        if mon.hp * 2 > mon.max_hp {
            if cur_id != "miniormeteor" {
                self.forme_change_battle(side, mon_id, "miniormeteor", false);
            }
        } else if cur_id == "miniormeteor" {
            let core_id = self.dex.species[mon.base_species_idx].id.clone();
            if core_id != "miniormeteor" {
                self.forme_change_battle(side, mon_id, &core_id, false);
            } else if self.dex.species_idx("minior").is_some() {
                self.forme_change_battle(side, mon_id, "minior", false);
            }
        }
    }

    /// Champions `Emergency Exit` trigger check: fires when HP drops across `max_hp / 2` to `> 0`.
    /// Does NOT cancel opponent's `switchFlag` in Champions (`mods/champions/abilities.ts`).
    pub(super) fn check_emergency_exit(&mut self, side: usize, orig_hp: u16) -> bool {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return false;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted
            || mon.hp == 0
            || mon.hp * 2 > mon.max_hp
            || orig_hp * 2 <= mon.max_hp
            || mon.emergency_exit_pending
            || self.eff_ability_id(mon) != "emergencyexit"
            || self.state.sides[side].bench_alive_mon_ids().is_empty()
        {
            return false;
        }
        self.state.sides[side].pokemon[mon_id as usize].emergency_exit_pending = true;
        self.emit_public(PkAIEvent::RevealAbility {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            ability: "emergencyexit".to_string(),
        });
        true
    }

    pub(super) fn perform_mega_evolution(
        &mut self,
        side: usize,
        mon_id: u8,
        mega_species_idx: usize,
    ) {
        let sp = &self.dex.species[mega_species_idx];
        let new_species_id = sp.id.clone();
        let new_ability_idx = sp.abilities.first().and_then(|a| self.dex.ability_idx(a));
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
            mon.protean_used = false;
            // NOTE: `mon.flash_fire_boost` is explicitly preserved across Mega Evolution (Reg M-D v1.3 Mega Heatran)
            let new_stats =
                self.config
                    .compute_stats(sp.base_stats, mon.sp, mon.ivs, mon.nature, mon.level);
            // HP stays unchanged on Mega Evolution
            mon.stats[1..6].copy_from_slice(&new_stats[1..6]);
            mon.orig_stats[1..6].copy_from_slice(&new_stats[1..6]);
            mon.base_stats[1..6].copy_from_slice(&new_stats[1..6]);
        }
        // `formeChange` refreshes cached `pokemon.speed` immediately before `runAction`'s `eachEvent('Update')`
        self.cached_speed[side] = self.effective_action_speed(side);
        self.emit_public(PkAIEvent::Mega {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            new_species: new_species_id,
            item: item_id,
        });
        // Trigger new Mega ability on transformation (e.g. Drought, Intimidate, Special Order)
        self.trigger_switch_in_ability(side);
    }

    pub(super) fn set_weather(&mut self, w: Weather, turns: u8, source: &str) {
        if self.state.field.weather == w {
            return;
        }
        self.state.field.weather = w;
        self.state.field.weather_turns = turns;
        self.emit_public(PkAIEvent::Weather {
            weather: pk_weather(w),
            source: source.to_string(),
            duration: None,
        });
        // Exact Showdown `Field.setWeather`: calls `this.battle.eachEvent('WeatherChange')`!
        self.each_event_update();
        if w == Weather::Snow && self.effective_weather() == Weather::Snow {
            for s in 0..2 {
                self.try_restore_ice_face(s);
            }
        }
        for s in 0..2 {
            self.check_forecast(s);
        }
    }

    pub(super) fn try_restore_ice_face(&mut self, side: usize) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted
            || mon.ability_id(&self.dex) != "iceface"
            || self.dex.species[mon.species_idx].id != "eiscuenoice"
        {
            return;
        }
        if let Some(eiscue_idx) = self.dex.species_idx("eiscue") {
            let sp = &self.dex.species[eiscue_idx];
            let new_stats =
                self.config
                    .compute_stats(sp.base_stats, mon.sp, mon.ivs, mon.nature, mon.level);
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.species_idx = eiscue_idx;
            m.base_species_idx = eiscue_idx;
            m.ice_face_busted = false;
            m.stats[1..6].copy_from_slice(&new_stats[1..6]);
            m.base_stats[1..6].copy_from_slice(&new_stats[1..6]);
            self.emit_public(PkAIEvent::FormeChange {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                new_species: "eiscue".to_string(),
                permanent: true,
            });
        }
    }

    pub(super) fn set_terrain(&mut self, t: Terrain, turns: u8, source: &str) {
        if self.state.field.terrain == t {
            return;
        }
        self.state.field.terrain = t;
        self.state.field.terrain_turns = turns;
        self.emit_public(PkAIEvent::Terrain {
            terrain: pk_terrain(t),
            source: source.to_string(),
            duration: None,
        });
        // Exact Showdown `Field.setTerrain`: calls `this.battle.eachEvent('TerrainChange')`!
        self.each_event_update();
        for side in 0..2 {
            self.check_mimicry(side);
            self.check_terrain_seed(side);
        }
    }

    pub(super) fn clear_hazards(&mut self, side: usize) {
        let sd = &mut self.state.sides[side];
        if sd.stealth_rock {
            sd.stealth_rock = false;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(side),
                condition: "stealthrock".to_string(),
                layers: 0,
                duration: None,
            });
        }
        if self.state.sides[side].spikes > 0 {
            self.state.sides[side].spikes = 0;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(side),
                condition: "spikes".to_string(),
                layers: 0,
                duration: None,
            });
        }
        if self.state.sides[side].toxic_spikes > 0 {
            self.state.sides[side].toxic_spikes = 0;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(side),
                condition: "toxicspikes".to_string(),
                layers: 0,
                duration: None,
            });
        }
        if self.state.sides[side].sticky_web {
            self.state.sides[side].sticky_web = false;
            self.emit_public(PkAIEvent::SideCondition {
                side: pk_side(side),
                condition: "stickyweb".to_string(),
                layers: 0,
                duration: None,
            });
        }
    }
}
