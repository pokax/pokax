//! Move execution pipeline: status checks, accuracy, immunities, hits, recoil, and pivots.

use crate::dex::{MoveCategory, MoveData, MultiHit, TypeId};
use crate::pkai::{ItemState, PkAIEvent, Slot, TargetRef};
use crate::state::{ProtectKind, Status, Terrain, Weather};

use super::{
    apply_boost, chain_mod, pk_boosts, pk_mon, pk_side, pk_status, pk_type, poke_round_4096,
    BattleEngine,
};

impl BattleEngine {
    pub(super) fn execute_move(
        &mut self,
        side: usize,
        move_slot: Option<u8>,
        is_struggle: bool,
        opp_pending_move: Option<(MoveCategory, i16)>,
    ) -> [bool; 2] {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return [false; 2];
        };
        let opp = 1 - side;
        let atk_hp_before_move = self.state.sides[side].pokemon[mon_id as usize].hp;

        // Recharge turn (`mustrecharge` volatile: skip turn without deducting PP!)
        if self.state.sides[side].pokemon[mon_id as usize].must_recharge {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.must_recharge = false;
            m.move_last_turn_result = false;
            m.move_last_turn_failed = false;
            m.active_move_actions = m.active_move_actions.saturating_add(1);
            self.emit_public(PkAIEvent::Cant {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                reason: "recharge".to_string(),
            });
            return [false; 2];
        }

        // Exact Showdown `runMove`: `pokemon.activeMoveActions++` happens BEFORE `onBeforeMove` checks
        // so `Fake Out` / `First Impression` are disabled next turn even if blocked by slp/frz/flinch/par!
        if !is_struggle {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.active_move_actions = m.active_move_actions.saturating_add(1);
        }

        let move_idx = if is_struggle {
            self.dex.struggle_move_idx
        } else if let Some(tt_idx) =
            self.state.sides[side].pokemon[mon_id as usize].two_turn_move_idx
        {
            tt_idx
        } else {
            let slot = move_slot.unwrap_or(0) as usize;
            let Some(ms) = self.state.sides[side].pokemon[mon_id as usize]
                .moves_slice()
                .get(slot)
            else {
                return [false; 2];
            };
            ms.move_idx
        };
        let mv: MoveData = self.dex.moves[move_idx].clone();

        // Remove Glaive Rush vulnerability & Destiny Bond on next move attempt (`onBeforeMove`)
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.glaive_rush = false;
            if mv.id != "destinybond" {
                m.destiny_bond = false;
            }
        }

        // 1. Pre-move immobility checks in EXACT Showdown `onBeforeMovePriority` order:
        //    10: slp/frz -> 8: flinch -> 7: disable -> 6: throatchop/gravity -> 5: taunt -> 4: imprison -> 3: confusion -> 2: attract -> 1: par
        let cur_status = self.state.sides[side].pokemon[mon_id as usize].status;
        match cur_status {
            Status::Slp => {
                let rem = {
                    let ab_slp = self.state.sides[side].pokemon[mon_id as usize]
                        .ability_id(&self.dex)
                        .to_string();
                    let dec = if ab_slp == "earlybird" { 2 } else { 1 };
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.status_turns = m.status_turns.saturating_sub(dec);
                    m.status_turns
                };
                if rem == 0 {
                    self.state.sides[side].pokemon[mon_id as usize].status = Status::None;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status("slp"),
                        source: "wake".to_string(),
                    });
                } else {
                    self.emit_public(PkAIEvent::Cant {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        reason: "slp".to_string(),
                    });
                    if !mv.sleep_usable {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m.move_last_turn_result = false;
                        m.move_last_turn_failed = true;
                        m.two_turn_move_idx = None;
                        m.two_turn_turns = 0;
                        m.semi_invuln = crate::state::SemiInvuln::None;
                        if mv.move_type == TypeId::Electric && mv.id != "charge" {
                            m.charged = false;
                        }
                        return [false; 2];
                    }
                }
            }
            Status::Frz => {
                let can_defrost = mv.defrost
                    && !(mv.id == "burnup"
                        && !self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Fire));
                if can_defrost {
                    self.state.sides[side].pokemon[mon_id as usize].status = Status::None;
                    self.state.sides[side].pokemon[mon_id as usize].status_turns = 0;
                    self.emit_public(PkAIEvent::CureStatus {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        status: pk_status("frz"),
                        source: "defrost".to_string(),
                    });
                } else {
                    let cur_turns = self.state.sides[side].pokemon[mon_id as usize].status_turns;
                    let (thawed, next_turns) =
                        self.config.roll_freeze_thaw(&mut self.rng, cur_turns);
                    self.state.sides[side].pokemon[mon_id as usize].status_turns = next_turns;
                    if thawed {
                        self.state.sides[side].pokemon[mon_id as usize].status = Status::None;
                        self.state.sides[side].pokemon[mon_id as usize].status_turns = 0;
                        self.emit_public(PkAIEvent::CureStatus {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            status: pk_status("frz"),
                            source: "thaw".to_string(),
                        });
                    } else {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m.move_last_turn_result = false;
                        m.move_last_turn_failed = true;
                        m.two_turn_move_idx = None;
                        m.two_turn_turns = 0;
                        m.semi_invuln = crate::state::SemiInvuln::None;
                        if mv.move_type == TypeId::Electric && mv.id != "charge" {
                            m.charged = false;
                        }
                        self.emit_public(PkAIEvent::Cant {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            reason: "frz".to_string(),
                        });
                        return [false; 2];
                    }
                }
            }
            _ => {}
        }

        // Priority 8: flinch
        if self.state.sides[side].pokemon[mon_id as usize].flinched {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            m.two_turn_move_idx = None;
            m.two_turn_turns = 0;
            m.semi_invuln = crate::state::SemiInvuln::None;
            if mv.move_type == TypeId::Electric && mv.id != "charge" {
                m.charged = false;
            }
            self.emit_public(PkAIEvent::Cant {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                reason: "flinch".to_string(),
            });
            if self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "steadfast"
            {
                self.apply_stat_boost(side, 4, 1, false);
            }
            return [false; 2];
        }

        // Priority 7 (disable) -> 6 (throatchop / gravity) -> 5 (taunt)
        if !is_struggle {
            let blocked_reason: Option<&str> = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                if m.disable_turns > 0 && m.disable_move_idx == Some(move_idx) && !mv.cant_use_twice
                {
                    Some("disable")
                } else if m.throat_chop_turns > 0 && mv.sound {
                    Some("throatchop")
                } else if m.heal_block_turns > 0 && mv.heal_flag {
                    Some("healblock")
                } else if self.state.field.gravity > 0 && mv.gravity_blocked {
                    Some("gravity")
                } else if m.taunt_turns > 0 && mv.category == MoveCategory::Status {
                    Some("taunt")
                } else {
                    None
                }
            };
            if let Some(reason) = blocked_reason {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                m.destiny_bond = false;
                m.two_turn_move_idx = None;
                m.two_turn_turns = 0;
                m.semi_invuln = crate::state::SemiInvuln::None;
                if mv.move_type == TypeId::Electric && mv.id != "charge" {
                    m.charged = false;
                }
                self.emit_public(PkAIEvent::Cant {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    reason: reason.to_string(),
                });
                return [false; 2];
            }
        }

        // Priority 4: Imprison (`onFoeBeforeMovePriority: 4`)
        if !is_struggle {
            let imprisoned = self.state.sides[opp].active_mon(0).is_some_and(|om| {
                !om.fainted
                    && om.imprison
                    && om.moves_slice().iter().any(|oms| oms.move_idx == move_idx)
            });
            if imprisoned {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                m.two_turn_move_idx = None;
                m.two_turn_turns = 0;
                m.semi_invuln = crate::state::SemiInvuln::None;
                if mv.move_type == TypeId::Electric && mv.id != "charge" {
                    m.charged = false;
                }
                self.emit_public(PkAIEvent::Cant {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    reason: "imprison".to_string(),
                });
                return [false; 2];
            }
        }

        // Priority 3: Confusion check
        if self.state.sides[side].pokemon[mon_id as usize].confusion_turns > 0 {
            let rem = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.confusion_turns -= 1;
                m.confusion_turns
            };
            if rem == 0 {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "confusion".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            } else if self.rng.chance(33, 100) {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                m.two_turn_move_idx = None;
                m.two_turn_turns = 0;
                m.semi_invuln = crate::state::SemiInvuln::None;
                if mv.move_type == TypeId::Electric && mv.id != "charge" {
                    m.charged = false;
                }
                let dmg = self.compute_confusion_damage(side);
                self.apply_direct_damage(side, dmg, "confusion", false, 0);
                self.check_hp_berries(side);
                return [false; 2];
            }
        }

        // Priority 2: Attract (infatuation) check
        if self.state.sides[side].pokemon[mon_id as usize].attracted && self.rng.chance(1, 2) {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            m.two_turn_move_idx = None;
            m.two_turn_turns = 0;
            m.semi_invuln = crate::state::SemiInvuln::None;
            if mv.move_type == TypeId::Electric && mv.id != "charge" {
                m.charged = false;
            }
            self.emit_public(PkAIEvent::Cant {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                reason: "attract".to_string(),
            });
            return [false; 2];
        }

        // Priority 1: Paralysis check
        if self.state.sides[side].pokemon[mon_id as usize].status == Status::Par {
            let den = self.config.paralysis_chance_denom();
            if self.rng.chance(1, den) {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                m.two_turn_move_idx = None;
                m.two_turn_turns = 0;
                m.semi_invuln = crate::state::SemiInvuln::None;
                if mv.move_type == TypeId::Electric && mv.id != "charge" {
                    m.charged = false;
                }
                self.emit_public(PkAIEvent::Cant {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    reason: "par".to_string(),
                });
                return [false; 2];
            }
        }

        // `beforeMoveCallback` (`Focus Punch`: lost focus -> 0 PP deducted, returns early!)
        if mv.id == "focuspunch"
            && self.state.sides[side].pokemon[mon_id as usize].focus_punch_state == 2
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.emit_public(PkAIEvent::Cant {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                reason: "focuspunch".to_string(),
            });
            return [false; 2];
        }

        // 2. Deduct PP & record Choice lock (+ check Leppa Berry)
        // Locked multi-turn moves (`Outrage`, `Thrash`, `Petal Dance`, `Raging Fury`, `Uproar`, two-turn charge release)
        // do NOT deduct PP on continuing locked turns (`getLockedMove()` truthy in Showdown `runMove`).
        let is_continuing_lock = (self.state.sides[side].pokemon[mon_id as usize]
            .locked_move_turns
            > 0
            && mv.locked_move)
            || (self.state.sides[side].pokemon[mon_id as usize].uproar_turns > 0
                && mv.id == "uproar")
            || self.state.sides[side].pokemon[mon_id as usize].two_turn_move_idx == Some(move_idx);
        let mut free_pp_refund: Option<(String, i8)> = None;
        if let Some(slot) = move_slot {
            // Mid-turn PP depletion (`Spite` / `Eerie Spell`): if PP dropped to 0 before this move runs, `cant|nopp`!
            if !is_continuing_lock
                && self.state.sides[side].pokemon[mon_id as usize]
                    .moves_slice()
                    .get(slot as usize)
                    .is_some_and(|ms| ms.pp == 0)
            {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                self.emit_public(PkAIEvent::Cant {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    reason: "nopp".to_string(),
                });
                return [false; 2];
            }
            let opp_pressure = self.state.sides[opp]
                .active_mon(0)
                .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "pressure")
                && super::move_triggers_pressure(&mv.id, &mv.target);
            let pp_cost = if is_continuing_lock {
                0
            } else if opp_pressure {
                2
            } else {
                1
            };
            let item = self
                .eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            if let Some(ms) = mon.moves_slice_mut().get_mut(slot as usize) {
                ms.pp = ms.pp.saturating_sub(pp_cost);
            }
            if matches!(item.as_str(), "choiceband" | "choicespecs" | "choicescarf") {
                mon.choice_locked_slot = Some(slot);
            }
            mon.moved_this_turn = true;
            mon.last_move_idx = Some(move_idx);
            if (slot as usize) < 4 {
                mon.move_used_mask |= 1u8 << slot;
            }
            if is_continuing_lock {
                let delta = if opp_pressure { 2i8 } else { 1i8 };
                free_pp_refund = Some((mv.id.clone(), delta));
            }
        } else if is_struggle {
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            mon.moved_this_turn = true;
            mon.last_move_idx = None;
        }
        let flags = self.execute_move_inner(
            side,
            mon_id,
            move_idx,
            move_slot,
            is_struggle,
            opp_pending_move,
            None,
        );
        self.check_leppa_berry(side);
        if let Some((ref_mv_id, delta)) = free_pp_refund {
            // Continuing turns of Outrage/Thrash/Petal Dance/Raging Fury/Uproar/two-turn release spend 0 PP;
            // offset `Tracker::Move`'s PP deduction publicly (matches `ShowdownAdapter` `[from] lockedmove`).
            self.emit_public(PkAIEvent::PpChange {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: ref_mv_id,
                delta,
            });
        }
        // Exact Showdown `runEvent('AfterMove')`: `charge` and `lockedmove` share `(ord=false, pri=0, sub=2)`!
        if !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.state.sides[side].pokemon[mon_id as usize].charged
            && self.state.sides[side].pokemon[mon_id as usize].locked_move_turns > 0
        {
            let _ = self.rng.random(2);
        }
        // `Beak Blast` `onAfterMove`: remove heating volatile after Beak Blast finishes executing!
        if mv.id == "beakblast" && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            self.state.sides[side].pokemon[mon_id as usize].beak_blast_charging = false;
        }
        // `Charge` `onAfterMove`: any non-Charge Electric move consumes `charged` even on miss/Protect/immunity!
        if mv.id != "charge"
            && self.state.sides[side].pokemon[mon_id as usize].last_move_used_type
                == Some(TypeId::Electric)
        {
            self.state.sides[side].pokemon[mon_id as usize].charged = false;
        }
        // Exact Showdown `champions/scripts.js:481`: check attacker Emergency Exit after self-damage
        // (Substitute, Belly Drum, Curse, Clangorous Soul, recoil, Life Orb, contact recoil, etc.)!
        self.check_emergency_exit(side, atk_hp_before_move);
        flags
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_move_inner(
        &mut self,
        side: usize,
        mon_id: u8,
        move_idx: usize,
        move_slot: Option<u8>,
        is_struggle: bool,
        opp_pending_move: Option<(MoveCategory, i16)>,
        called_by: Option<(u8, i16, bool)>,
    ) -> [bool; 2] {
        let opp = 1 - side;
        let has_remaining_move = opp_pending_move.is_some();
        let mut mv: MoveData = self.dex.moves[move_idx].clone();
        // Save `last_battle_move_idx` BEFORE updating it so `Copycat` reads the previous move!
        let prev_last_battle_move = self.state.field.last_battle_move_idx;
        if mv.id != "copycat" {
            self.state.field.last_battle_move_idx = Some(move_idx);
        }

        // Pre-move dynamic move modifications (`onModifyType` & `onModifyMove`)
        let eff_weather = self.effective_weather_for(side);
        if !is_struggle {
            match mv.id.as_str() {
                "weatherball" => match eff_weather {
                    Weather::Sun => {
                        mv.move_type = TypeId::Fire;
                        mv.base_power *= 2;
                    }
                    Weather::Rain => {
                        mv.move_type = TypeId::Water;
                        mv.base_power *= 2;
                    }
                    Weather::Sand => {
                        mv.move_type = TypeId::Rock;
                        mv.base_power *= 2;
                    }
                    Weather::Snow => {
                        mv.move_type = TypeId::Ice;
                        mv.base_power *= 2;
                    }
                    Weather::None => {}
                },
                "terrainpulse" => {
                    if self.is_grounded(&self.state.sides[side].pokemon[mon_id as usize]) {
                        match self.state.field.terrain {
                            Terrain::Electric => {
                                mv.move_type = TypeId::Electric;
                                mv.base_power *= 2;
                            }
                            Terrain::Grassy => {
                                mv.move_type = TypeId::Grass;
                                mv.base_power *= 2;
                            }
                            Terrain::Misty => {
                                mv.move_type = TypeId::Fairy;
                                mv.base_power *= 2;
                            }
                            Terrain::Psychic => {
                                mv.move_type = TypeId::Psychic;
                                mv.base_power *= 2;
                            }
                            Terrain::None => {}
                        }
                    }
                }
                "ragingbull" => {
                    let sp_id = self.dex.species
                        [self.state.sides[side].pokemon[mon_id as usize].species_idx]
                        .id
                        .as_str();
                    match sp_id {
                        "taurospaldeacombat" => mv.move_type = TypeId::Fighting,
                        "taurospaldeablaze" => mv.move_type = TypeId::Fire,
                        "taurospaldeaaqua" => mv.move_type = TypeId::Water,
                        _ => {}
                    }
                }
                "blizzard" if eff_weather == Weather::Snow => {
                    mv.accuracy = 0;
                }
                "thunder" | "hurricane" => match eff_weather {
                    Weather::Rain => mv.accuracy = 0,
                    Weather::Sun => mv.accuracy = 50,
                    _ => {}
                },
                "growth" if eff_weather == Weather::Sun => {
                    mv.boosts.values[0] = 2;
                    mv.boosts.values[2] = 2;
                }
                "curse"
                    if !self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Ghost) =>
                {
                    mv.target = "self".to_string();
                }
                "aurawheel" => {
                    let sp_id = self.dex.species
                        [self.state.sides[side].pokemon[mon_id as usize].species_idx]
                        .id
                        .as_str();
                    mv.move_type = if sp_id == "morpekohangry" {
                        TypeId::Dark
                    } else {
                        TypeId::Electric
                    };
                }
                "shellsidearm" => {
                    if let Some(om) = self.state.sides[opp].active_mon(0) {
                        if !om.fainted {
                            let am = &self.state.sides[side].pokemon[mon_id as usize];
                            let wonder = self.state.field.wonder_room > 0;
                            let atk = apply_boost(am.stats[1] as u32, am.boosts[0]);
                            let spa = apply_boost(am.stats[3] as u32, am.boosts[2]);
                            let def_b = if wonder { om.boosts[3] } else { om.boosts[1] };
                            let spd_b = if wonder { om.boosts[1] } else { om.boosts[3] };
                            let def = apply_boost(om.stats[2] as u32, def_b).max(1);
                            let spd = apply_boost(om.stats[4] as u32, spd_b).max(1);
                            let lv = (2 * am.level as u32) / 5 + 2;
                            let phys = ((lv * 90 * atk) / def) / 50;
                            let spec = ((lv * 90 * spa) / spd) / 50;
                            if phys > spec || (phys == spec && self.rng.chance(1, 2)) {
                                mv.category = MoveCategory::Physical;
                                mv.contact = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let mut type_changer_boosted = false;
        {
            let atk_ab_pre = self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]);
            // Type-changing abilities (`onModifyType`)
            if !is_struggle {
                let no_modify = matches!(mv.id.as_str(), "weatherball" | "terrainpulse");
                if mv.move_type == TypeId::Normal && !no_modify {
                    match atk_ab_pre {
                        "aerilate" => {
                            mv.move_type = TypeId::Flying;
                            type_changer_boosted = true;
                        }
                        "pixilate" => {
                            mv.move_type = TypeId::Fairy;
                            type_changer_boosted = true;
                        }
                        "refrigerate" => {
                            mv.move_type = TypeId::Ice;
                            type_changer_boosted = true;
                        }
                        "dragonize" => {
                            mv.move_type = TypeId::Dragon;
                            type_changer_boosted = true;
                        }
                        _ => {}
                    }
                }
                if atk_ab_pre == "liquidvoice" && mv.sound {
                    mv.move_type = TypeId::Water;
                }
                if atk_ab_pre == "longreach" {
                    mv.contact = false;
                }
                // Electrify (`onModifyTypePriority: -2`)
                if self.state.sides[side].pokemon[mon_id as usize].electrify {
                    mv.move_type = TypeId::Electric;
                }
            }
        }
        self.state.sides[side].pokemon[mon_id as usize].last_move_used_type = Some(mv.move_type);

        // Pressure extra PP on called moves (`Sleep Talk` / `Copycat` calling a foe-targeting move)
        if let Some((caller_slot, _, _)) = called_by {
            let opp_pressure = self.state.sides[opp]
                .active_mon(0)
                .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "pressure")
                && super::move_triggers_pressure(&mv.id, &mv.target);
            if opp_pressure {
                let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
                if let Some(ms) = mon.moves_slice_mut().get_mut(caller_slot as usize) {
                    ms.pp = ms.pp.saturating_sub(1);
                }
                self.check_leppa_berry(side);
            }
        }

        // Exact Showdown `runEvent('ModifyMove')`: `gravity` and `wonderroom` both hook `onModifyMove`.
        // On Wonder Room's first `ModifyMove`, `state.target` is initially `undefined` (`subOrder=2` vs
        // Gravity's `5`); subsequent `ModifyMove` calls tie at `subOrder=5` and draw `random(2)`!
        if self.state.field.wonder_room > 0 {
            if self.state.field.gravity > 0 && self.state.field.wonder_room_seen_move {
                let _ = self.rng.random(2);
            }
            self.state.field.wonder_room_seen_move = true;
        }

        // Stance Change (`onModifyMove` priority 1: runs AFTER `onBeforeMove` sleep/par/flinch/etc.,
        // BEFORE `King's Shield`/`Protect` stalling check — including on `Struggle`!)
        {
            let (is_stance, transformed, is_aegi) = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                (
                    self.eff_ability_id(m) == "stancechange",
                    m.transformed,
                    self.dex.species[m.species_idx].base_species == "aegislash",
                )
            };
            if is_stance && !transformed && is_aegi {
                if mv.id == "kingsshield" {
                    self.forme_change_battle(side, mon_id, "aegislash", false);
                } else if mv.category != MoveCategory::Status {
                    self.forme_change_battle(side, mon_id, "aegislashblade", false);
                }
            }
        }

        // Two-turn charge moves (`onTryMove`: Solar Beam, Solar Blade, Meteor Beam, Electro Shot,
        // Sky Attack, Phantom Force, Fly, Bounce, Dig, Dive)
        if mv.charge {
            let releasing =
                self.state.sides[side].pokemon[mon_id as usize].two_turn_move_idx == Some(move_idx);
            if releasing {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.two_turn_move_idx = None;
                m.semi_invuln = crate::state::SemiInvuln::None;
            } else {
                // Dive + Gulp Missile scoops prey on the charge turn (`onTryMove`)!
                if mv.id == "dive" {
                    let gulp_target = {
                        let m = &self.state.sides[side].pokemon[mon_id as usize];
                        if self.eff_ability_id(m) == "gulpmissile"
                            && self.dex.species[m.species_idx].id == "cramorant"
                            && !m.transformed
                        {
                            if m.hp * 2 <= m.max_hp {
                                Some("cramorantgorging")
                            } else {
                                Some("cramorantgulping")
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(forme) = gulp_target {
                        self.forme_change_battle(side, mon_id, forme, false);
                    }
                }
                // Meteor Beam & Electro Shot grant +1 SpA on the charge turn (`onTryMove`)!
                if matches!(mv.id.as_str(), "meteorbeam" | "electroshot") {
                    self.apply_stat_boost(side, 2, 1, false);
                }
                let weather_skip = (matches!(mv.id.as_str(), "solarbeam" | "solarblade")
                    && eff_weather == Weather::Sun)
                    || (mv.id == "electroshot" && eff_weather == Weather::Rain);
                let power_herb_skip = if !weather_skip
                    && self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                        == "powerherb"
                {
                    self.consume_held_item(side, mon_id);
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: "powerherb".to_string(),
                        state: ItemState::Consumed,
                    });
                    true
                } else {
                    false
                };
                if !weather_skip && !power_herb_skip {
                    let semi = match mv.id.as_str() {
                        "fly" | "bounce" => crate::state::SemiInvuln::Sky,
                        "dig" => crate::state::SemiInvuln::Underground,
                        "dive" => crate::state::SemiInvuln::Underwater,
                        "phantomforce" => crate::state::SemiInvuln::Phantom,
                        _ => crate::state::SemiInvuln::None,
                    };
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.two_turn_move_idx = Some(move_idx);
                    m.two_turn_turns = 2;
                    m.semi_invuln = semi;
                    m.move_last_turn_result = false;
                    m.move_last_turn_failed = false;
                    self.emit_public(PkAIEvent::Move {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        move_id: mv.id.clone(),
                        targets: vec![TargetRef {
                            side: pk_side(opp),
                            slot: Slot::A,
                        }],
                        spread: false,
                        failed: false,
                    });
                    // Exact Showdown `onPrepareHit`: Protean / Libero trigger on 2-turn charge turn (`Dig`/`Fly`/`Dive`/`Bounce`/`Phantom Force`/`Solar Beam`)!
                    self.try_trigger_protean(side, mon_id, mv.move_type);
                    return [false; 2];
                }
            }
        }

        // Metronome item consecutive-move tracker (`onTryMovePriority: -2` — runs AFTER `mv.charge` `onTryMove`
        // so charge turns return early and do NOT double-increment Metronome; skips `callsMove`!)
        if !mv.calls_move {
            let is_metronome =
                self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize]) == "metronome";
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            if is_metronome {
                if m.metronome_last_move == Some(move_idx) && m.move_last_turn_result {
                    m.metronome_count = m.metronome_count.saturating_add(1).min(5);
                } else if m.two_turn_turns > 0 {
                    if m.metronome_last_move == Some(move_idx) {
                        m.metronome_count = m.metronome_count.saturating_add(1).min(5);
                    } else {
                        m.metronome_count = 1;
                    }
                } else {
                    m.metronome_count = 0;
                }
                m.metronome_last_move = Some(move_idx);
            } else {
                m.metronome_count = 0;
                m.metronome_last_move = None;
            }
        }

        // 3. Protect / Detect / Spiky Shield / King's Shield / Baneful Bunker / Endure stall check
        if matches!(
            mv.id.as_str(),
            "protect" | "detect" | "spikyshield" | "kingsshield" | "banefulbunker" | "endure"
        ) {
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
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(side),
                    slot: Slot::A,
                }],
                spread: false,
                failed: !succeeded,
            });
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            mon.move_last_turn_result = succeeded;
            mon.move_last_turn_failed = !succeeded;
            if succeeded {
                // Protean / Libero `onPrepareHit` runs after Protect/Endure stall succeeds (NOT if failed!).
                self.try_trigger_protean(side, mon_id, mv.move_type);
                let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
                match mv.id.as_str() {
                    "endure" => mon.enduring = true,
                    "spikyshield" => {
                        mon.protected = true;
                        mon.protect_kind = ProtectKind::SpikyShield;
                    }
                    "kingsshield" => {
                        mon.protected = true;
                        mon.protect_kind = ProtectKind::KingsShield;
                    }
                    "banefulbunker" => {
                        mon.protected = true;
                        mon.protect_kind = ProtectKind::BanefulBunker;
                    }
                    _ => {
                        mon.protected = true;
                        mon.protect_kind = ProtectKind::Protect;
                    }
                }
                mon.protect_counter = mon.protect_counter.saturating_add(1);
                mon.stall_turns = 2;
                self.each_event_update_pre_faint();
                self.each_event_update();
            } else {
                let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
                mon.protect_counter = 0;
                mon.stall_turns = 0;
            }
            return [false; 2];
        }

        // Singles `[notarget]` check (`adjacentAlly` moves like `Helping Hand`, `Coaching` fail BEFORE `onPrepareHit`/Protean!)
        if mv.target == "adjacentAlly" {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![],
                spread: false,
                failed: true,
            });
            return [false; 2];
        }

        // Fake Out / First Impression / Sucker Punch / Upper Hand / Steel Roller / Clangorous Soul / Destiny Bond `onTry`
        let try_fail = match mv.id.as_str() {
            "fakeout" | "firstimpression" => {
                self.state.sides[side].pokemon[mon_id as usize].active_move_actions > 1
            }
            "suckerpunch" => {
                !matches!(opp_pending_move, Some((cat, _)) if cat != MoveCategory::Status)
            }
            "upperhand" => {
                !matches!(opp_pending_move, Some((cat, prio)) if cat != MoveCategory::Status && prio > 0)
            }
            "steelroller" => self.state.field.terrain == Terrain::None,
            "clangoroussoul" => {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.max_hp == 1 || m.hp <= (m.max_hp as u32 * 33 / 100) as u16
            }
            "destinybond" => {
                let was = self.state.sides[side].pokemon[mon_id as usize].destiny_bond;
                self.state.sides[side].pokemon[mon_id as usize].destiny_bond = false;
                was
            }
            "poltergeist" => self.state.sides[opp]
                .active_mon(0)
                .is_none_or(|om| om.fainted || om.item_id(&self.dex).is_empty()),
            "belch" => !self.state.sides[side].pokemon[mon_id as usize].ate_berry,
            "stuffcheeks" => {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                self.eff_item_id(m).is_empty()
                    || !m
                        .active_item_idx()
                        .is_some_and(|i| self.dex.items[i].is_berry)
            }
            "lastresort" => {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                let n = m.num_moves as usize;
                let lr_slot = move_slot.unwrap_or(99) as usize;
                n < 2
                    || lr_slot >= n
                    || !(0..n).all(|j| j == lr_slot || ((m.move_used_mask >> j) & 1) != 0)
            }
            "burnup" => !self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Fire),
            "doubleshock" => {
                !self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Electric)
            }
            "aurawheel" => {
                self.dex.species[self.state.sides[side].pokemon[mon_id as usize].species_idx]
                    .base_species
                    != "morpeko"
            }
            "noretreat" => self.state.sides[side].pokemon[mon_id as usize].no_retreat,
            "stockpile" => self.state.sides[side].pokemon[mon_id as usize].stockpile_layers >= 3,
            "spitup" | "swallow" => {
                self.state.sides[side].pokemon[mon_id as usize].stockpile_layers == 0
            }
            "magnetrise" => {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.smack_down || m.ingrain || self.state.field.gravity > 0
            }
            "followme" | "ragepowder" => true, // `activePerHalf > 1` always false in Singles
            "quickguard" | "wideguard" => !has_remaining_move,
            "counter" => {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.counter_kind != 1 || m.counter_damage == 0
            }
            "mirrorcoat" => {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.counter_kind != 2 || m.counter_damage == 0
            }
            "metalburst" | "comeuppance" => {
                self.state.sides[side].pokemon[mon_id as usize].last_damaged_this_turn == 0
            }
            "snore" | "sleeptalk" => {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.status != Status::Slp && self.eff_ability_id(m) != "comatose"
            }
            "futuresight" => self.state.sides[opp].future_sight_turns > 0,
            _ => false,
        };
        if try_fail {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: true,
            });
            return [false; 2];
        }
        // Future Sight sets `futuremove` slotCondition (`onTry` returns NOT_FAIL before `onPrepareHit`/Protean!)
        if mv.id == "futuresight" {
            self.state.sides[opp].future_sight_turns = 3;
            self.state.sides[opp].future_sight_source_side = side as u8;
            self.state.sides[opp].future_sight_source_mon = mon_id;
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = true;
            m.move_last_turn_failed = false;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::SlotCondition {
                side: pk_side(opp),
                slot: Slot::A,
                condition: "futuremove".to_string(),
                active: true,
                source_mon: Some((pk_side(side), pk_mon(mon_id))),
                duration: Some(3),
            });
            return [false; 2];
        }

        // Damp blocks self-destructing moves (`onAnyTryMove`, before Protect)
        if matches!(
            mv.id.as_str(),
            "explosion" | "selfdestruct" | "mistyexplosion" | "mindblown"
        ) {
            let damp_active = (0..2).any(|s| {
                self.state.sides[s]
                    .active_mon(0)
                    .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "damp")
            });
            if damp_active {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                self.emit_public(PkAIEvent::Cant {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    reason: "damp".to_string(),
                });
                return [false; 2];
            }
        }

        // Self-destruct (`explosion`, `selfdestruct`, `mistyexplosion`): user faints BEFORE target hit/Protect/Immunity!
        let is_selfdestruct_always = matches!(
            mv.id.as_str(),
            "explosion" | "selfdestruct" | "mistyexplosion"
        );
        if is_selfdestruct_always {
            let cur_hp = self.state.sides[side].pokemon[mon_id as usize].hp;
            if cur_hp > 0 {
                self.apply_direct_damage(side, cur_hp, "selfdestruct", false, 0);
            }
        }

        // `onTry` failure check for `Rest` (runs BEFORE `onPrepareHit` / Protean / Libero!)
        if mv.id == "rest" {
            let (hp, max_hp, cur_st, ab) = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                (m.hp, m.max_hp, m.status, self.eff_ability_id(m).to_string())
            };
            let ab_blocks_rest = matches!(ab.as_str(), "insomnia" | "vitalspirit" | "comatose");
            if hp >= max_hp || cur_st == Status::Slp || ab_blocks_rest {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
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
                    failed: true,
                });
                if ab_blocks_rest && hp < max_hp && cur_st != Status::Slp {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: ab,
                    });
                }
                return [false; 2];
            }
        }

        // Round: if another mon already used Round this turn, double this Round's BP!
        if mv.id == "round" {
            if self.round_used_this_turn {
                self.state.sides[side].pokemon[mon_id as usize].round_boosted = true;
            }
            self.round_used_this_turn = true;
        }

        // Fling `onPrepareHit`: validate flingable item, set base power & status/flinch secondary;
        // item is NOT consumed yet so held modifiers (Muscle Band, Black Glasses, etc.) apply during damage,
        // then consumed in `onUpdate` (`consume_flung_item`) right after hit or on miss/protect/immune!
        let mut flung_item_idx: Option<usize> = None;
        if mv.id == "fling" {
            let fling_info = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                if self.eff_item_id(m).is_empty() || !self.item_is_removable(m) {
                    None
                } else if let Some(iidx) = m.active_item_idx() {
                    let bp = self.dex.items[iidx].fling_power;
                    if bp > 0 {
                        Some((
                            iidx,
                            bp,
                            self.dex.items[iidx].is_berry,
                            self.dex.items[iidx].fling_status.clone(),
                            self.dex.items[iidx].fling_flinch,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            let Some((iidx, bp, is_berry, fstatus, fflinch)) = fling_info else {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                self.emit_public(PkAIEvent::Move {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: mv.id.clone(),
                    targets: vec![TargetRef {
                        side: pk_side(opp),
                        slot: Slot::A,
                    }],
                    spread: false,
                    failed: true,
                });
                return [false; 2];
            };
            mv.base_power = bp;
            flung_item_idx = Some(iidx);
            if !is_berry {
                if let Some(st_str) = fstatus {
                    mv.secondaries.push(crate::dex::SecondaryEffect {
                        chance: 100,
                        status: Some(st_str),
                        volatile_status: None,
                        boosts: crate::dex::BoostsDelta::default(),
                        self_boosts: crate::dex::BoostsDelta::default(),
                    });
                } else if fflinch {
                    mv.secondaries.push(crate::dex::SecondaryEffect {
                        chance: 100,
                        status: None,
                        volatile_status: Some("flinch".to_string()),
                        boosts: crate::dex::BoostsDelta::default(),
                        self_boosts: crate::dex::BoostsDelta::default(),
                    });
                }
            }
            if is_berry
                && self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                    == "cudchew"
            {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.cud_chew_berry = Some(iidx);
                m.cud_chew_counter = if self.queue_has_more { 2 } else { 1 };
            }
        }

        // Protean / Libero (Gen 9 / Champions: once per switch-in, `onPrepareHit`;
        // skips `callsMove` moves so type change triggers on the called move instead).
        if !is_struggle
            && !matches!(
                mv.id.as_str(),
                "sleeptalk"
                    | "copycat"
                    | "metronome"
                    | "assist"
                    | "mefirst"
                    | "mirrormove"
                    | "naturepower"
            )
        {
            self.try_trigger_protean(side, mon_id, mv.move_type);
        }

        // 4a. Move-calling moves (`Sleep Talk`, `Copycat`) — run AFTER Protean `onPrepareHit`!
        if mv.id == "sleeptalk" || mv.id == "copycat" {
            let caller_prio = called_by
                .map(|(_, p, _)| p)
                .unwrap_or_else(|| self.move_priority(side, move_slot));
            let caller_prankster = called_by.map(|(_, _, pr)| pr).unwrap_or_else(|| {
                self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]) == "prankster"
            });
            let caller_slot = called_by
                .map(|(cs, _, _)| cs)
                .unwrap_or_else(|| move_slot.unwrap_or(0));
            let called_opt: Option<usize> = if mv.id == "sleeptalk" {
                let candidates: Vec<usize> = self.state.sides[side].pokemon[mon_id as usize]
                    .moves_slice()
                    .iter()
                    .map(|ms| ms.move_idx)
                    .filter(|&midx| {
                        let md = &self.dex.moves[midx];
                        !md.no_sleep_talk && !md.charge
                    })
                    .collect();
                if candidates.is_empty() {
                    None
                } else {
                    Some(self.rng.sample(&candidates))
                }
            } else {
                prev_last_battle_move.filter(|&midx| !self.dex.moves[midx].fail_copycat)
            };
            if let Some(called_idx) = called_opt {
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
                let called_mv_id = self.dex.moves[called_idx].id.clone();
                let called_t = self.dex.moves[called_idx].target.as_str();
                let called_opp_pressure = self.state.sides[opp]
                    .active_mon(0)
                    .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "pressure")
                    && super::move_triggers_pressure(&called_mv_id, called_t);
                let sub_flags = self.execute_move_inner(
                    side,
                    mon_id,
                    called_idx,
                    None,
                    false,
                    opp_pending_move,
                    Some((caller_slot, caller_prio, caller_prankster)),
                );
                // Called move (`Sleep Talk` / `Copycat`) spends 0 PP of the called move; offset `Tracker::Move`!
                self.emit_public(PkAIEvent::PpChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: called_mv_id,
                    delta: if called_opp_pressure { 2 } else { 1 },
                });
                // Exact Showdown: outer `Sleep Talk` / `Copycat` completes `hitStepMoveHitLoop` (2x `eachEvent('Update')`,
                // both post-faint since the inner called move already resolved faints!).
                self.each_event_update();
                self.each_event_update();
                return sub_flags;
            } else {
                if mv.id == "copycat" {
                    self.state.field.last_battle_move_idx = Some(move_idx);
                }
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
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
                    failed: true,
                });
                return [false; 2];
            }
        }

        // 4. Ally-only moves (`Coaching`, `Aromatic Mist`, `Decorate`) always fail in Singles (no ally!)
        if mv.target == "adjacentAlly" {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: Vec::new(),
                spread: false,
                failed: true,
            });
            return [false; 2];
        }

        // 4b. Field / Side / Self-targeted status moves (including Singles `allies` & `adjacentAllyOrSelf`: `Howl`, `Life Dew`, `Milk Drink`)
        if mv.category == MoveCategory::Status
            && matches!(
                mv.target.as_str(),
                "self"
                    | "allySide"
                    | "all"
                    | "foeSide"
                    | "allyTeam"
                    | "allies"
                    | "adjacentAllyOrSelf"
            )
        {
            // Magic Bounce `onAllyTryHitSide` reflects `foeSide` hazards (Stealth Rock, Spikes, Toxic Spikes, Sticky Web)
            let bounced_side = mv.target == "foeSide"
                && mv.reflectable
                && !matches!(
                    self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]),
                    "moldbreaker" | "teravolt" | "turboblaze"
                )
                && self.state.sides[opp]
                    .active_mon(0)
                    .is_some_and(|om| !om.fainted && self.eff_ability_id(om) == "magicbounce");
            if bounced_side {
                let opp_id = self.state.sides[opp].active[0].unwrap();
                self.emit_public(PkAIEvent::Move {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: mv.id.clone(),
                    targets: vec![TargetRef {
                        side: pk_side(opp),
                        slot: Slot::A,
                    }],
                    spread: false,
                    failed: false,
                });
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    ability: "magicbounce".to_string(),
                });
                let _ = self.execute_non_targeted_status(opp, opp_id, &mv, true);
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                return [false; 2];
            }
            let (succeeded, switched) = self.execute_non_targeted_status(side, mon_id, &mv, false);
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = succeeded;
            m.move_last_turn_failed = !succeeded;
            // Exact Showdown `trySpreadMoveHit`: only Pokémon-targeted status moves (`self`, `allies`,
            // `adjacentAllyOrSelf`) run `hitStepMoveHitLoop` (2x `eachEvent('Update')`); field/side
            // moves (`all`, `allySide`, `foeSide`, `allyTeam` like Haze/Sunny Day/Reflect) do NOT!
            if succeeded && matches!(mv.target.as_str(), "self" | "allies" | "adjacentAllyOrSelf") {
                self.each_event_update_pre_faint();
                self.each_event_update();
            }
            let mut flags = [false; 2];
            flags[side] = switched;
            return flags;
        }

        // 5. Target exists check
        let Some(opp_id) = self.state.sides[opp].active[0] else {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: Vec::new(),
                spread: false,
                failed: true,
            });
            return [false; 2];
        };
        if self.state.sides[opp].pokemon[opp_id as usize].fainted {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: Vec::new(),
                spread: false,
                failed: true,
            });
            return [false; 2];
        }

        // Step 0: Semi-invulnerability check (`hitStepInvulnerabilityEvent`: Fly, Bounce, Dig, Dive, Phantom Force)
        {
            let atk_m = &self.state.sides[side].pokemon[mon_id as usize];
            let def_m = &self.state.sides[opp].pokemon[opp_id as usize];
            if def_m.semi_invuln != crate::state::SemiInvuln::None {
                let bypass = (mv.id == "toxic" && atk_m.has_type(TypeId::Poison))
                    || (!atk_m.fainted && self.eff_ability_id(atk_m) == "noguard")
                    || (!def_m.fainted && self.eff_ability_id(def_m) == "noguard")
                    || (atk_m.lock_on_turns > 0 && atk_m.lock_on_target == Some(opp_id))
                    || match def_m.semi_invuln {
                        crate::state::SemiInvuln::Sky => matches!(
                            mv.id.as_str(),
                            "gust"
                                | "twister"
                                | "skyuppercut"
                                | "thunder"
                                | "hurricane"
                                | "smackdown"
                                | "thousandarrows"
                        ),
                        crate::state::SemiInvuln::Underground => {
                            matches!(mv.id.as_str(), "earthquake" | "magnitude")
                        }
                        crate::state::SemiInvuln::Underwater => {
                            matches!(mv.id.as_str(), "surf" | "whirlpool")
                        }
                        crate::state::SemiInvuln::Phantom | crate::state::SemiInvuln::None => false,
                    };
                if !bypass {
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.move_last_turn_result = false;
                    m.move_last_turn_failed = true;
                    self.finish_locked_move_on_abort(side, mon_id, &mv);
                    self.emit_public(PkAIEvent::Move {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        move_id: mv.id.clone(),
                        targets: vec![TargetRef {
                            side: pk_side(opp),
                            slot: Slot::A,
                        }],
                        spread: false,
                        failed: false,
                    });
                    self.emit_public(PkAIEvent::Miss {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        target_side: pk_side(opp),
                        target_slot: Slot::A,
                        move_id: mv.id.clone(),
                    });
                    self.apply_move_fail_recoil(side, mon_id, &mv);
                    if let Some(fidx) = flung_item_idx {
                        self.consume_flung_item(side, mon_id, fidx);
                    }
                    return [false; 2];
                }
            }
        }

        // Psychic Terrain & Armor Tail / Queenly Majesty block priority moves
        let def_ab_pre = self
            .eff_ability_id(&self.state.sides[opp].pokemon[opp_id as usize])
            .to_string();
        let mold_breaker = matches!(
            self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]),
            "moldbreaker" | "teravolt" | "turboblaze"
        );
        let eff_prio = called_by
            .map(|(_, p, _)| p)
            .unwrap_or_else(|| self.move_priority(side, move_slot));
        if eff_prio > 0
            && !mold_breaker
            && matches!(def_ab_pre.as_str(), "armortail" | "queenlymajesty")
        {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: true,
            });
            self.emit_public(PkAIEvent::Activate {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                effect: def_ab_pre,
            });
            return [false; 2];
        }
        if self.state.field.terrain == Terrain::Psychic
            && eff_prio > 0
            && self.is_grounded(&self.state.sides[opp].pokemon[opp_id as usize])
        {
            self.state.sides[side].pokemon[mon_id as usize].move_last_turn_result = false;
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: true,
            });
            self.emit_public(PkAIEvent::Activate {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                effect: "psychicterrain".to_string(),
            });
            return [false; 2];
        }

        // Feint / Phantom Force break Protect / Quick Guard / Wide Guard ONLY if target is NOT type-immune!
        if mv.id == "feint" || mv.breaks_protect {
            let type_immune = self.move_effectiveness(&mv, side, opp).is_none();
            if !type_immune {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                om.protected = false;
                om.protect_kind = ProtectKind::None;
                self.state.sides[opp].quick_guard = false;
                self.state.sides[opp].wide_guard = false;
            }
        }
        // Quick Guard & Wide Guard (`onTryHitPriority: 4`, runs BEFORE Protect priority 3!)
        let bypass_protect = mv.contact
            && matches!(
                self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]),
                "unseenfist" | "piercingdrill"
            );
        let blocked_by_guard = mv.protectable
            && !bypass_protect
            && ((self.state.sides[opp].quick_guard && eff_prio > 0)
                || (self.state.sides[opp].wide_guard
                    && matches!(mv.target.as_str(), "allAdjacent" | "allAdjacentFoes")));
        if blocked_by_guard {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = false; // `NOT_FAIL` (`null !== false`): does not double Stomping Tantrum!
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.apply_move_fail_recoil(side, mon_id, &mv);
            if let Some(fidx) = flung_item_idx {
                self.consume_flung_item(side, mon_id, fidx);
            }
            return [false; 2];
        }
        // Protect block (bypassed by Unseen Fist & Champions Piercing Drill on contact moves;
        // King's Shield does not block Status moves!)
        let opp_pkind = self.state.sides[opp].pokemon[opp_id as usize].protect_kind;
        let would_protect = mv.protectable
            && match opp_pkind {
                ProtectKind::None => false,
                ProtectKind::KingsShield => mv.category != MoveCategory::Status,
                _ => true,
            };
        // Champions `Unseen Fist` / `Piercing Drill`: break through Protect at 0.25x (`-zbroken`)!
        let bypassed_protect = would_protect && bypass_protect;
        if bypassed_protect {
            let ab_name = self
                .eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                .to_string();
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                ability: ab_name,
            });
        }
        let blocked_by_protect = would_protect && !bypass_protect;
        if blocked_by_protect {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = false; // `protect.onTryHit` returns `NOT_FAIL` (`null !== false`)!
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Activate {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                effect: "protect".to_string(),
            });
            // Contact retaliation from Spiky Shield / King's Shield / Baneful Bunker
            if mv.contact && !self.state.sides[side].pokemon[mon_id as usize].fainted {
                match opp_pkind {
                    ProtectKind::SpikyShield => {
                        let atk_m = &self.state.sides[side].pokemon[mon_id as usize];
                        if atk_m.ability_id(&self.dex) != "magicguard" {
                            let dmg = (atk_m.max_hp / 8).max(1);
                            self.apply_direct_damage(side, dmg, "spikyshield", false, 0);
                        }
                    }
                    ProtectKind::KingsShield => {
                        self.apply_stat_boost(side, 0, -1, true);
                    }
                    ProtectKind::BanefulBunker => {
                        self.try_inflict_status(side, Status::Psn, "banefulbunker");
                    }
                    _ => {}
                }
            }
            self.apply_move_fail_recoil(side, mon_id, &mv);
            if let Some(fidx) = flung_item_idx {
                self.consume_flung_item(side, mon_id, fidx);
            }
            return [false; 2];
        }

        // Magic Bounce `onTryHit` (priority 1: runs after Protect priority 3, before Good as Gold / accuracy!)
        let def_ab = def_ab_pre;
        if mv.reflectable && !mold_breaker && def_ab == "magicbounce" {
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                ability: "magicbounce".to_string(),
            });
            let (_bounced_ok, bounced_switch) = self.execute_reflected_status_move(
                opp, opp_id, side, mon_id, &mv,
                false, // original caster already acted this turn (`!willMove(original_caster)`)
            );
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            let mut flags = [false; 2];
            flags[opp] = bounced_switch;
            return flags;
        }

        // Exact Showdown hitStep ordering:
        // 1. `hitStepTryHitEvent` (`onTryHit` abilities: Sap Sipper, Flash Fire, Water/Volt Absorb,
        //    Motor Drive, Storm Drain, Lightning Rod, Dry Skin, Earth Eater, Well-Baked Body, Levitate)
        //    runs BEFORE `hitStepTryImmunity` (`Leech Seed` vs Grass, Powder vs Grass, Prankster vs Dark)!
        if !mold_breaker {
            let def_has_flying =
                self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Flying);
            let blocked = match (def_ab.as_str(), mv.move_type) {
                ("levitate" | "eelevate", TypeId::Ground)
                    if mv.category != MoveCategory::Status
                        && !def_has_flying
                        && !self.is_grounded(&self.state.sides[opp].pokemon[opp_id as usize]) =>
                {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    true
                }
                ("motordrive", TypeId::Electric) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 4, 1, false);
                    true
                }
                ("flashfire", TypeId::Fire) => {
                    self.state.sides[opp].pokemon[opp_id as usize].flash_fire_boost = true;
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.emit_public(PkAIEvent::Volatile {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        volatile: "flashfire".to_string(),
                        active: true,
                        detail: None,
                        duration: None,
                        sub_hp: None,
                    });
                    true
                }
                ("waterabsorb" | "dryskin", TypeId::Water)
                | ("voltabsorb", TypeId::Electric)
                | ("eartheater", TypeId::Ground) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    let max_hp = self.state.sides[opp].pokemon[opp_id as usize].max_hp;
                    self.heal_mon(opp, (max_hp / 4).max(1), &def_ab);
                    true
                }
                ("stormdrain", TypeId::Water) | ("lightningrod", TypeId::Electric) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 2, 1, false);
                    true
                }
                ("sapsipper", TypeId::Grass) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 0, 1, false);
                    true
                }
                ("wellbakedbody", TypeId::Fire) => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: def_ab.clone(),
                    });
                    self.apply_stat_boost(opp, 1, 2, false);
                    true
                }
                _ => false,
            };
            if blocked {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                m.move_last_turn_result = false;
                m.move_last_turn_failed = true;
                self.finish_locked_move_on_abort(side, mon_id, &mv);
                self.emit_public(PkAIEvent::Move {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    move_id: mv.id.clone(),
                    targets: vec![TargetRef {
                        side: pk_side(opp),
                        slot: Slot::A,
                    }],
                    spread: false,
                    failed: false,
                });
                self.emit_public(PkAIEvent::Immune {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    reason: def_ab,
                    move_id: None,
                    attacker: None,
                });
                self.apply_move_fail_recoil(side, mon_id, &mv);
                if let Some(fidx) = flung_item_idx {
                    self.consume_flung_item(side, mon_id, fidx);
                }
                return [false; 2];
            }
        }
        // 2. `hitStepTryImmunity` & flag immunities (Prankster vs Dark, Grass vs Powder/Leech Seed,
        //    Attract gender, Octolock vs Ghost, Good as Gold, Soundproof, Bulletproof, Overcoat, Oblivious).
        let prankster_dark_blocked = ((self.state.sides[side].pokemon[mon_id as usize]
            .ability_id(&self.dex)
            == "prankster"
            && mv.category == MoveCategory::Status)
            || called_by.is_some_and(|(_, _, pr)| pr))
            && self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Dark);
        let powder_grass_blocked =
            mv.powder && self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Grass);
        let leech_seed_grass_blocked = mv.id == "leechseed"
            && self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Grass);
        let attract_gender_blocked = mv.id == "attract" && {
            let am = &self.state.sides[side].pokemon[mon_id as usize];
            let om = &self.state.sides[opp].pokemon[opp_id as usize];
            !matches!(
                (am.gender, om.gender),
                (crate::pkai::Gender::Male, crate::pkai::Gender::Female)
                    | (crate::pkai::Gender::Female, crate::pkai::Gender::Male)
            )
        };
        let octolock_ghost_blocked = mv.id == "octolock"
            && self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Ghost);
        let worryseed_imm_blocked = mv.id == "worryseed"
            && matches!(
                self.state.sides[opp].pokemon[opp_id as usize].ability_id(&self.dex),
                "truant" | "insomnia"
            );
        let ability_flag_blocked = !mold_breaker
            && ((mv.category == MoveCategory::Status && def_ab == "goodasgold")
                || (mv.sound && def_ab == "soundproof")
                || (mv.bullet && def_ab == "bulletproof")
                || (mv.powder && def_ab == "overcoat")
                || (matches!(mv.id.as_str(), "taunt" | "attract") && def_ab == "oblivious"));
        if prankster_dark_blocked
            || powder_grass_blocked
            || leech_seed_grass_blocked
            || attract_gender_blocked
            || octolock_ghost_blocked
            || worryseed_imm_blocked
            || ability_flag_blocked
        {
            let reason = if prankster_dark_blocked {
                "prankster".to_string()
            } else if powder_grass_blocked {
                "powder".to_string()
            } else if leech_seed_grass_blocked {
                "grass".to_string()
            } else {
                def_ab.clone()
            };
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            if ability_flag_blocked {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    ability: def_ab.clone(),
                });
            }
            self.emit_public(PkAIEvent::Immune {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                reason,
                move_id: None,
                attacker: None,
            });
            self.apply_move_fail_recoil(side, mon_id, &mv);
            return [false; 2];
        }

        // Type immunity check (also BEFORE accuracy!; includes Air Balloon Ground immunity, Endeavor HP check, and OHKO immunities)
        let eff_opt = self.move_effectiveness(&mv, side, opp);
        let endeavor_immune = mv.id == "endeavor"
            && self.state.sides[side].pokemon[mon_id as usize].hp
                >= self.state.sides[opp].pokemon[opp_id as usize].hp;
        let ohko_immune = mv.ohko.as_deref().is_some_and(|tag| {
            let am = &self.state.sides[side].pokemon[mon_id as usize];
            let dm = &self.state.sides[opp].pokemon[opp_id as usize];
            am.level < dm.level
                || (!mold_breaker && dm.ability_id(&self.dex) == "sturdy")
                || (tag == "ice" && dm.has_type(TypeId::Ice))
        });
        if (eff_opt.is_none() && (mv.category != MoveCategory::Status || mv.ignore_immunity_false))
            || endeavor_immune
            || ohko_immune
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Immune {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                reason: "type".to_string(),
                move_id: None,
                attacker: None,
            });
            self.apply_move_fail_recoil(side, mon_id, &mv);
            if let Some(fidx) = flung_item_idx {
                self.consume_flung_item(side, mon_id, fidx);
            }
            return [false; 2];
        }

        // Accuracy check (EXACT Showdown behavior: calls randomChance(acc, 100) whenever accuracy != true;
        // OHKO moves use `(20 or 30) + (atk.level - def.level)` ignoring stages/items/Gravity!)
        let always_hit = mv.accuracy == 0
            || (mv.id == "toxic"
                && self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Poison))
            || (!self.state.sides[side].pokemon[mon_id as usize].fainted
                && self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize])
                    == "noguard")
            || (!self.state.sides[opp].pokemon[opp_id as usize].fainted
                && self.eff_ability_id(&self.state.sides[opp].pokemon[opp_id as usize])
                    == "noguard")
            || (self.state.sides[side].pokemon[mon_id as usize].lock_on_turns > 0
                && self.state.sides[side].pokemon[mon_id as usize].lock_on_target == Some(opp_id))
            || self.state.sides[opp].pokemon[opp_id as usize].glaive_rush
            || (self.state.sides[opp].pokemon[opp_id as usize].minimize && mv.minimize_boost);
        let computed_acc: u32 = if !always_hit {
            if let Some(tag) = mv.ohko.as_deref() {
                let atk_mon = &self.state.sides[side].pokemon[mon_id as usize];
                let def_mon = &self.state.sides[opp].pokemon[opp_id as usize];
                let base = if tag == "ice" && !atk_mon.has_type(TypeId::Ice) {
                    20
                } else {
                    30
                };
                base + (atk_mon.level.saturating_sub(def_mon.level)) as u32
            } else {
                let mut acc = mv.accuracy as u32;
                let atk_mon = &self.state.sides[side].pokemon[mon_id as usize];
                let def_mon = &self.state.sides[opp].pokemon[opp_id as usize];
                let atk_ab_acc = atk_mon.ability_id(&self.dex);
                let def_ab_acc = def_mon.ability_id(&self.dex);
                let ignore_eva = matches!(atk_ab_acc, "keeneye" | "illuminate" | "mindseye")
                    || mv.id == "darkestlariat";
                let eva_stage = if atk_ab_acc == "unaware" || (ignore_eva && def_mon.boosts[6] > 0)
                {
                    0
                } else {
                    def_mon.boosts[6]
                };
                let acc_stage = if !mold_breaker && def_ab_acc == "unaware" {
                    0
                } else {
                    atk_mon.boosts[5]
                };
                let stage = (acc_stage - eva_stage).clamp(-6, 6);
                if stage > 0 {
                    acc = acc * (3 + stage as u32) / 3;
                } else if stage < 0 {
                    acc = acc * 3 / (3 + (-stage) as u32);
                }
                // Exact Showdown `runEvent('Accuracy')`: chain all 4096-scale modifiers before single `poke_round_4096`!
                let mut acc_mod: u32 = 4096;
                if self.state.field.gravity > 0 {
                    acc_mod = chain_mod(acc_mod, 6840);
                }
                if atk_ab_acc == "compoundeyes" {
                    acc_mod = chain_mod(acc_mod, 5325);
                }
                if atk_ab_acc == "hustle" && mv.category == MoveCategory::Physical {
                    acc_mod = chain_mod(acc_mod, 3277);
                }
                if self.eff_item_id(atk_mon) == "widelens" {
                    acc_mod = chain_mod(acc_mod, 4505);
                }
                if self.eff_item_id(atk_mon) == "zoomlens" && !has_remaining_move {
                    acc_mod = chain_mod(acc_mod, 4915);
                }
                if self.eff_item_id(def_mon) == "brightpowder" {
                    acc_mod = chain_mod(acc_mod, 3686);
                }
                if !mold_breaker {
                    let eff_w = self.effective_weather();
                    if (def_ab_acc == "sandveil" && eff_w == Weather::Sand)
                        || (def_ab_acc == "snowcloak" && eff_w == Weather::Snow)
                    {
                        acc_mod = chain_mod(acc_mod, 3277);
                    }
                    if def_ab_acc == "tangledfeet" && def_mon.confusion_turns > 0 {
                        acc_mod = chain_mod(acc_mod, 2048);
                    }
                }
                if acc_mod != 4096 {
                    acc = poke_round_4096(acc, acc_mod);
                }
                acc
            }
        } else {
            100
        };
        if !always_hit && !self.rng.chance(computed_acc, 100) {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = false;
            m.move_last_turn_failed = true;
            self.finish_locked_move_on_abort(side, mon_id, &mv);
            self.emit_public(PkAIEvent::Move {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                move_id: mv.id.clone(),
                targets: vec![TargetRef {
                    side: pk_side(opp),
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
            });
            self.emit_public(PkAIEvent::Miss {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                target_side: pk_side(opp),
                target_slot: Slot::A,
                move_id: mv.id.clone(),
            });
            self.apply_move_fail_recoil(side, mon_id, &mv);
            if let Some(fidx) = flung_item_idx {
                self.consume_flung_item(side, mon_id, fidx);
            }
            return [false; 2];
        }

        self.emit_public(PkAIEvent::Move {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            move_id: mv.id.clone(),
            targets: vec![TargetRef {
                side: pk_side(opp),
                slot: Slot::A,
            }],
            spread: false,
            failed: false,
        });

        // Targeted status moves (Will-O-Wisp, Thunder Wave, Toxic, Spore, Taunt, Leech Seed, Parting Shot, Screech, etc.)
        if mv.category == MoveCategory::Status {
            let (succeeded, switched, hit_loop_update) =
                self.execute_targeted_status(side, opp, &mv, has_remaining_move);
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = succeeded;
            // `Heal Pulse` on full-HP target returns `NOT_FAIL` (does NOT double `Stomping Tantrum`!).
            m.move_last_turn_failed = !succeeded && mv.id != "healpulse";
            // Exact Showdown `hitStepMoveHitLoop`: runs 2x `eachEvent('Update')` iff `spreadMoveHit`
            // returned a value `!== false` (hit succeeded, `Substitute` `onTryPrimaryHit -> null`,
            // or `NOT_FAIL` like `Heal Pulse`). `force_switch` moves already ran them before `dragIn`.
            if hit_loop_update && !mv.force_switch {
                self.each_event_update_pre_faint();
                self.each_event_update();
            }
            self.check_mental_herb(opp);
            let mut flags = [false; 2];
            flags[side] = switched;
            return flags;
        }

        // Pre-damage `onTryHit` screen breakers (`Brick Break`, `Psychic Fangs`, `Raging Bull`)
        if matches!(mv.id.as_str(), "brickbreak" | "psychicfangs" | "ragingbull") {
            let sd = &mut self.state.sides[opp];
            if sd.reflect > 0 {
                sd.reflect = 0;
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
        }

        // Normal Gem consumption (`onSourceTryPrimaryHit` — after Protect/Immunity/Accuracy, before damage!)
        let mut gem_active = false;
        if !is_struggle
            && mv.move_type == TypeId::Normal
            && self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize]) == "normalgem"
        {
            self.consume_held_item(side, mon_id);
            self.state.sides[side].pokemon[mon_id as usize].gem_volatile = true;
            gem_active = true;
            self.emit_public(PkAIEvent::RevealItem {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                item: "normalgem".to_string(),
                state: ItemState::Consumed,
            });
        }

        // Gulp Missile `onSourceTryPrimaryHit`: Cramorant using Surf (or Dive) scoops prey before hit
        if mv.id == "surf" || mv.id == "dive" {
            let gulp_target = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                if self.eff_ability_id(m) == "gulpmissile"
                    && self.dex.species[m.species_idx].id == "cramorant"
                {
                    if m.hp * 2 <= m.max_hp {
                        Some("cramorantgorging")
                    } else {
                        Some("cramorantgulping")
                    }
                } else {
                    None
                }
            };
            if let Some(forme) = gulp_target {
                self.forme_change_battle(side, mon_id, forme, false);
            }
        }

        // Uproar `onTryHit`: wakes any active sleeping Pokémon on either side!
        if mv.id == "uproar" {
            for s_idx in 0..2 {
                if let Some(mid) = self.state.sides[s_idx].active[0] {
                    let woke = {
                        let m = &mut self.state.sides[s_idx].pokemon[mid as usize];
                        if !m.fainted && m.status == Status::Slp {
                            m.status = Status::None;
                            m.status_turns = 0;
                            true
                        } else {
                            false
                        }
                    };
                    if woke {
                        self.emit_public(PkAIEvent::CureStatus {
                            side: pk_side(s_idx),
                            slot: Slot::A,
                            mon_id: pk_mon(mid),
                            status: super::pk_status("slp"),
                            source: "uproar".to_string(),
                        });
                    }
                }
            }
        }

        // Damaging move (single or multi-hit, including Parental Bond & Beat Up)
        let is_parental_bond =
            self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]) == "parentalbond"
                && mv.multihit == MultiHit::Single
                && mv.ohko.is_none()
                && !mv.charge
                && !is_selfdestruct_always
                && !is_struggle
                && mv.id != "finalgambit"
                && mv.id != "fling"
                && mv.id != "beatup";
        let hits = if mv.id == "beatup" {
            self.state.sides[side]
                .party_order
                .iter()
                .filter(|&&pid| {
                    let a = &self.state.sides[side].pokemon[pid as usize];
                    a.mon_id == mon_id || (!a.fainted && a.status == Status::None)
                })
                .count()
                .max(1) as u8
        } else if is_parental_bond {
            2u8
        } else {
            match mv.multihit {
                MultiHit::Single => 1u8,
                MultiHit::Fixed(n) => n,
                MultiHit::Range(lo, hi) => {
                    let atk = &self.state.sides[side].pokemon[mon_id as usize];
                    if atk.ability_id(&self.dex) == "skilllink" {
                        hi
                    } else if self.eff_item_id(atk) == "loadeddice" && lo == 2 && hi == 5 {
                        self.rng.random_range(4, 6) as u8
                    } else if lo == 2 && hi == 5 {
                        const DIST: [u8; 20] =
                            [2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5];
                        self.rng.sample(&DIST)
                    } else {
                        self.rng.random_range(lo as u32, hi as u32 + 1) as u8
                    }
                }
            }
        };

        let mut total_damage: u32 = 0;
        let mut non_sub_damage: u32 = 0;
        let mut hit_landed = false;
        let mut last_hit_sub = false;
        let mut self_dropped = false;
        let mut started_lock_this_turn = false;
        let opp_hp_before_move = self.state.sides[opp].pokemon[opp_id as usize].hp;
        let skill_link =
            self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "skilllink";
        for hit_i in 0..hits {
            if self.state.sides[opp].pokemon[opp_id as usize].fainted
                || (!is_selfdestruct_always
                    && self.state.sides[side].pokemon[mon_id as usize].fainted)
            {
                break;
            }
            // Triple Axel (`multiaccuracy`): rolls accuracy before each subsequent hit unless Skill Link / No Guard
            if hit_i > 0
                && mv.multi_accuracy
                && !always_hit
                && !skill_link
                && !self.rng.chance(computed_acc, 100)
            {
                break;
            }
            let (dmg, is_crit, eff) = self.compute_damage(
                side,
                opp,
                &mv,
                is_struggle,
                gem_active,
                type_changer_boosted,
                has_remaining_move,
                hit_i,
                bypassed_protect,
            );
            // Final Gambit faints user right when damage is calculated (`damageCallback`)
            if mv.id == "finalgambit" && !self.state.sides[side].pokemon[mon_id as usize].fainted {
                let u_hp = self.state.sides[side].pokemon[mon_id as usize].hp;
                self.apply_direct_damage(side, u_hp, "finalgambit", false, 0);
            }
            let opp_enduring = self.state.sides[opp].pokemon[opp_id as usize].enduring;
            let (actual, hit_sub) = self.apply_hit_damage(side, opp, dmg, &mv, is_crit, eff);
            total_damage += actual as u32;
            if !hit_sub {
                non_sub_damage += actual as u32;
            }
            hit_landed = true;
            last_hit_sub = hit_sub;

            // Exact Showdown spreadMoveHit order (sim/battle-actions.ts:1145-1182):
            // 3. Drain (Giga Drain, Drain Punch, Horn Leech) runs BEFORE Rocky Helmet / Rough Skin!
            if let Some((num, den)) = mv.drain {
                if actual > 0 && !self.state.sides[side].pokemon[mon_id as usize].fainted {
                    let mut heal =
                        ((actual as u32 * num as u32 + den as u32 / 2) / den as u32).max(1);
                    if self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                        == "bigroot"
                    {
                        heal = poke_round_4096(heal, 5324).max(1);
                    }
                    let opp_ooze = self.state.sides[opp].pokemon[opp_id as usize]
                        .ability_id(&self.dex)
                        == "liquidooze";
                    if opp_ooze {
                        if self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex)
                            != "magicguard"
                        {
                            self.apply_direct_damage(side, heal as u16, "liquidooze", false, 0);
                        }
                    } else {
                        self.heal_mon(side, heal as u16, "drain");
                    }
                }
            }

            // 4. selfDrops (`self.boosts` AND `self.volatileStatus: "lockedmove"` — runs on Hit 1 BEFORE Hit 2 of Parental Bond!)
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
            if hit_i == 0
                && mv.locked_move
                && !self.state.sides[side].pokemon[mon_id as usize].fainted
            {
                let cur_lock = self.state.sides[side].pokemon[mon_id as usize].locked_move_turns;
                if cur_lock == 0 {
                    let dur = self.rng.random_range(2, 4) as u8;
                    let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                    m.locked_move_turns = dur - 1;
                    m.locked_move_slot = move_slot;
                    started_lock_this_turn = true;
                }
            }
            // Partial trapping (`volatileStatus: "partiallytrapped"`) runs inside `applyMoveHit`
            // BEFORE `secondaries()` (King's Rock) AND BEFORE `eachEvent('Update')`!
            if !hit_sub
                && mv.volatile_status.as_deref() == Some("partiallytrapped")
                && !self.state.sides[side].pokemon[mon_id as usize].fainted
                && !self.state.sides[opp].pokemon[opp_id as usize].fainted
                && self.state.sides[opp].pokemon[opp_id as usize].partially_trapped_turns == 0
            {
                let atk_item = self
                    .eff_item_id(&self.state.sides[side].pokemon[mon_id as usize])
                    .to_string();
                let dur = if atk_item == "gripclaw" {
                    8
                } else {
                    self.rng.random_range(5, 7) as u8
                };
                let band = atk_item == "bindingband";
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                om.partially_trapped_turns = dur;
                om.partially_trapped_band = band;
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    volatile: "partiallytrapped".to_string(),
                    active: true,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            // Exact Showdown `spreadMoveHit` (`champions/scripts.js:454`): `secondaries()` ALWAYS
            // rolls `random(100)` even when hitting a Substitute (suppressing only foe effects on sub)!
            self.apply_secondary(side, opp, &mv, hit_sub);
            if !hit_sub && (actual > 0 || (dmg > 0 && opp_enduring)) {
                self.apply_damaging_hit_triggers(side, opp, &mv, eff, actual, is_crit);
            }
            // Fling `onUpdate` removes the flung item right before `eachEvent('Update')`!
            if let Some(fidx) = flung_item_idx.take() {
                self.consume_flung_item(side, mon_id, fidx);
            }
            // `hitStepMoveHitLoop` line 581 runs BEFORE `resolveFaints()` (line 589), so a mon
            // that just dropped to 0 HP is still in `getAllActive()` for `eachEvent('Update')`!
            self.each_event_update_pre_faint();
            // Inside `resolveFaints()` (`faintMessages` -> `abilities.js:553`), a fainting
            // `Cloud Nine` / `Air Lock` defender calls `eachEvent('WeatherChange')` while still in `getAllActive()`!
            if self.state.sides[opp].pokemon[opp_id as usize].fainted
                && matches!(
                    self.eff_ability_id(&self.state.sides[opp].pokemon[opp_id as usize]),
                    "cloudnine" | "airlock"
                )
            {
                self.each_event_update_pre_faint();
            }
            // Between hits of a multi-hit move, Sitrus/Oran Berry can trigger before the next hit
            if hit_i + 1 < hits {
                self.check_hp_berries(opp);
            }
        }
        // Consume Electromorphosis/Charge after Electric damaging move executes
        if mv.move_type == TypeId::Electric
            && self.state.sides[side].pokemon[mon_id as usize].charged
        {
            self.state.sides[side].pokemon[mon_id as usize].charged = false;
        }
        // Glaive Rush self-volatile (incoming attacks deal 2x & always hit until user's next move)
        if hit_landed
            && mv.id == "glaiverush"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            self.state.sides[side].pokemon[mon_id as usize].glaive_rush = true;
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                volatile: "glaiverush".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
        }
        // Recharge volatile (`Hyper Beam`, `Giga Impact`, `Blast Burn`, `Frenzy Plant`, `Hydro Cannon`, `Rock Wrecker`, `Meteor Assault`)
        if hit_landed && mv.recharge && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            self.state.sides[side].pokemon[mon_id as usize].must_recharge = true;
        }
        // Uproar self-volatile (duration 3)
        if hit_landed
            && mv.id == "uproar"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.state.sides[side].pokemon[mon_id as usize].uproar_turns == 0
        {
            self.state.sides[side].pokemon[mon_id as usize].uproar_turns = 3;
        }
        // Burn Up / Double Shock strip Fire / Electric from user (replaces with `???` / `Typeless`)
        if hit_landed
            && matches!(mv.id.as_str(), "burnup" | "doubleshock")
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            let strip = if mv.id == "burnup" {
                TypeId::Fire
            } else {
                TypeId::Electric
            };
            let new_types_ev = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if m.added_type == Some(strip) {
                    m.added_type = None;
                }
                let mut changed = false;
                if m.has_second_type {
                    if m.types[0] == strip {
                        m.types[0] = TypeId::Typeless;
                        changed = true;
                    } else if m.types[1] == strip {
                        m.types[1] = TypeId::Typeless;
                        changed = true;
                    }
                } else if m.types[0] == strip {
                    m.types[0] = TypeId::Typeless;
                    changed = true;
                }
                if changed {
                    let mut v = vec![pk_type(m.types[0])];
                    if m.has_second_type {
                        v.push(pk_type(m.types[1]));
                    }
                    Some(v)
                } else {
                    None
                }
            };
            if let Some(types) = new_types_ev {
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    types,
                    added: false,
                });
            }
        }
        // Spit Up clears Stockpile & undoes Def/SpD boosts (`onAfterMove`)
        if mv.id == "spitup" && !self.state.sides[side].pokemon[mon_id as usize].fainted {
            let (sd, ssp) = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                let d = m.stockpile_def;
                let s = m.stockpile_spd;
                m.stockpile_layers = 0;
                m.stockpile_def = 0;
                m.stockpile_spd = 0;
                (d, s)
            };
            if self.check_winner().is_none() {
                if sd != 0 {
                    self.apply_stat_boost(side, 1, sd, false);
                }
                if ssp != 0 {
                    self.apply_stat_boost(side, 3, ssp, false);
                }
            }
        }
        // Smack Down grounds target & cancels Magnet Rise / Fly / Bounce
        if hit_landed
            && !last_hit_sub
            && mv.id == "smackdown"
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let (was_sky, had_mr) = {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                let ws = om.semi_invuln == crate::state::SemiInvuln::Sky;
                let hm = om.magnet_rise_turns > 0;
                if ws {
                    om.semi_invuln = crate::state::SemiInvuln::None;
                    om.two_turn_move_idx = None;
                    om.two_turn_turns = 0;
                }
                if hm {
                    om.magnet_rise_turns = 0;
                }
                (ws, hm)
            };
            let should_smack = {
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                let naturally_air = om.has_type(TypeId::Flying)
                    || matches!(self.eff_ability_id(om), "levitate" | "eelevate");
                let already_grounded = self.eff_item_id(om) == "ironball"
                    || om.ingrain
                    || self.state.field.gravity > 0;
                (naturally_air && !already_grounded) || was_sky || had_mr
            };
            if should_smack {
                self.state.sides[opp].pokemon[opp_id as usize].smack_down = true;
            }
        }
        // Bug Bite / Pluck steal & eat target's berry
        if hit_landed
            && !last_hit_sub
            && matches!(mv.id.as_str(), "bugbite" | "pluck")
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            let berry_idx = {
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                if self.item_is_removable(om)
                    && self.eff_ability_id(om) != "stickyhold"
                    && om
                        .active_item_idx()
                        .is_some_and(|i| self.dex.items[i].is_berry)
                {
                    om.active_item_idx()
                } else {
                    None
                }
            };
            if let Some(bidx) = berry_idx {
                let bname = self.dex.items[bidx].id.clone();
                let target_fainted = self.state.sides[opp].pokemon[opp_id as usize].fainted;
                {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    om.item_consumed = true;
                    om.choice_locked_slot = None;
                }
                if !target_fainted {
                    self.mark_unburden_if_needed(opp, opp_id);
                }
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: bname,
                    state: ItemState::Consumed,
                });
                self.apply_berry_eat_effect(side, bidx, true);
            }
        }
        // Fling on-hit item effect on target (berries, Mental Herb, White Herb; status/flinch already ran in `apply_secondary`!)
        if hit_landed
            && !last_hit_sub
            && mv.id == "fling"
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            if let Some(fidx) = self.state.sides[side].pokemon[mon_id as usize].last_item_idx {
                let fid = self.dex.items[fidx].id.clone();
                let is_berry = self.dex.items[fidx].is_berry;
                if is_berry {
                    self.apply_berry_eat_effect(opp, fidx, true);
                } else if fid == "mentalherb" {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    if om.attracted
                        || om.taunt_turns > 0
                        || om.encore_turns > 0
                        || om.torment
                        || om.disable_turns > 0
                        || om.heal_block_turns > 0
                    {
                        om.attracted = false;
                        om.taunt_turns = 0;
                        om.encore_turns = 0;
                        om.encore_move_idx = None;
                        om.torment = false;
                        om.disable_turns = 0;
                        om.disable_move_idx = None;
                        om.heal_block_turns = 0;
                    }
                } else if fid == "whiteherb" {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    for b in &mut om.boosts {
                        if *b < 0 {
                            *b = 0;
                        }
                    }
                }
            }
        }
        // Locked multi-turn move (`Outrage`, `Thrash`, `Petal Dance`, `Raging Fury` — `onAfterMove` end/fatigue)
        if mv.locked_move
            && !started_lock_this_turn
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            if !hit_landed {
                self.finish_locked_move_on_abort(side, mon_id, &mv);
            } else {
                let cur_lock = self.state.sides[side].pokemon[mon_id as usize].locked_move_turns;
                if cur_lock == 1 {
                    // Exact Showdown `runEvent('AfterMove')`: `charge` and `lockedmove` tie BEFORE `lockedmove` ends!
                    if self.state.sides[side].pokemon[mon_id as usize].charged {
                        let _ = self.rng.random(2);
                    }
                    let confuse_ok = {
                        let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                        m.locked_move_turns = 0;
                        m.locked_move_slot = None;
                        m.ability_id(&self.dex) != "owntempo" && m.confusion_turns == 0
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
                } else if cur_lock > 1 {
                    self.state.sides[side].pokemon[mon_id as usize].locked_move_turns =
                        cur_lock - 1;
                }
            }
        }
        // Always-applied `selfBoost` (`Clanging Scales`, `Scale Shot` — 0 RNG draw! Skipped if KO ended the battle)
        if hit_landed
            && !mv.self_boost_always.is_empty()
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.check_winner().is_none()
        {
            for (st_i, &delta) in mv.self_boost_always.values.iter().enumerate() {
                if delta != 0 {
                    self.apply_stat_boost(side, st_i, delta, false);
                }
            }
        }
        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.move_last_turn_result = hit_landed;
            m.move_last_turn_failed = !hit_landed;
        }

        let atk_hp_before_recoil = self.state.sides[side].pokemon[mon_id as usize].hp;
        // Recoil & Struggle recoil
        if !self.state.sides[side].pokemon[mon_id as usize].fainted {
            let atk_ab = self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex);
            if is_struggle {
                let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
                let rec = ((max_hp as u32 + 2) / 4).max(1) as u16;
                self.apply_direct_damage(side, rec, "strugglerecoil", false, 0);
            } else if mv.id == "steelbeam" && total_damage > 0 && atk_ab != "magicguard" {
                let max_hp = self.state.sides[side].pokemon[mon_id as usize].max_hp;
                let rec = (max_hp as u32).div_ceil(2).max(1) as u16;
                self.apply_direct_damage(side, rec, "steelbeam", false, 0);
            } else if let Some((num, den)) = mv.recoil {
                if total_damage > 0 && atk_ab != "rockhead" && atk_ab != "magicguard" {
                    let rec =
                        ((total_damage * num as u32 + den as u32 / 2) / den as u32).max(1) as u16;
                    self.apply_direct_damage(side, rec, "recoil", false, 0);
                }
            }
        }

        let atk_sheer_suppressed =
            self.state.sides[side].pokemon[mon_id as usize].ability_id(&self.dex) == "sheerforce"
                && !mv.secondaries.is_empty();

        // Post-recoil `eachEvent('Update')` (`champions/scripts.js:609`, BEFORE `afterMoveSecondaryEvent`!)
        if hit_landed {
            self.each_event_update();
        }

        // Rapid Spin / Mortal Spin clear own hazards, Leech Seed, and partial trapping.
        // Exact Showdown Champions `mods/champions/scripts.js:399, 473`: `onAfterHit` runs even if user fainted!
        if hit_landed
            && matches!(mv.id.as_str(), "rapidspin" | "mortalspin")
            && !atk_sheer_suppressed
        {
            self.clear_hazards(side);
            let (had_ls, had_pt) = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                let ls = m.leech_seed;
                let pt = m.partially_trapped_turns > 0;
                m.leech_seed = false;
                m.partially_trapped_turns = 0;
                m.partially_trapped_band = false;
                (ls, pt)
            };
            if had_ls {
                self.emit_public(PkAIEvent::Volatile {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    volatile: "leechseed".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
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

        // Ice Spinner / Steel Roller clear Terrain after hitting
        if hit_landed
            && matches!(mv.id.as_str(), "icespinner" | "steelroller")
            && (mv.id == "steelroller" || !self.state.sides[side].pokemon[mon_id as usize].fainted)
            && self.state.field.terrain != Terrain::None
        {
            self.set_terrain(Terrain::None, 0, &mv.id);
        }

        // Ceaseless Edge (Spikes) & Stone Axe (Stealth Rock) — suppressed by Sheer Force;
        // in Champions `mods/champions/scripts.js:399, 473`, `onAfterHit` runs even if user fainted!
        if hit_landed && !atk_sheer_suppressed {
            if mv.id == "ceaselessedge" && self.state.sides[opp].spikes < 3 {
                self.state.sides[opp].spikes += 1;
                let l = self.state.sides[opp].spikes;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(opp),
                    condition: "spikes".to_string(),
                    layers: l,
                    duration: None,
                });
            } else if mv.id == "stoneaxe" && !self.state.sides[opp].stealth_rock {
                self.state.sides[opp].stealth_rock = true;
                self.emit_public(PkAIEvent::SideCondition {
                    side: pk_side(opp),
                    condition: "stealthrock".to_string(),
                    layers: 1,
                    duration: None,
                });
            }
        }

        // Clear Smog resets target boosts (not through Substitute)
        if hit_landed
            && !last_hit_sub
            && mv.id == "clearsmog"
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            self.state.sides[opp].pokemon[opp_id as usize].boosts = [0; 7];
            self.emit_public(PkAIEvent::SetBoosts {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                boosts: pk_boosts([0; 7]),
                source: "clearsmog".to_string(),
            });
        }

        // Sparkling Aria cures target's burn (unless Sheer Force suppressed)
        if hit_landed
            && !last_hit_sub
            && !atk_sheer_suppressed
            && mv.id == "sparklingaria"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
            && self.state.sides[opp].pokemon[opp_id as usize].status == Status::Brn
        {
            self.state.sides[opp].pokemon[opp_id as usize].status = Status::None;
            self.state.sides[opp].pokemon[opp_id as usize].status_turns = 0;
            self.emit_public(PkAIEvent::CureStatus {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                status: pk_status("brn"),
                source: "sparklingaria".to_string(),
            });
        }

        // Jaw Lock traps both user and target (when neither is Ghost or already trapped)
        if hit_landed
            && !last_hit_sub
            && mv.id == "jawlock"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let can_trap = !self.state.sides[side].pokemon[mon_id as usize].has_type(TypeId::Ghost)
                && !self.state.sides[opp].pokemon[opp_id as usize].has_type(TypeId::Ghost)
                && !self.state.sides[side].pokemon[mon_id as usize].trapped_by_move
                && !self.state.sides[opp].pokemon[opp_id as usize].trapped_by_move;
            if can_trap {
                self.state.sides[side].pokemon[mon_id as usize].trapped_by_move = true;
                self.state.sides[opp].pokemon[opp_id as usize].trapped_by_move = true;
            }
        }

        // Thief / Covet steal target's removable item if user has no item (even if hit KO'd target!)
        if hit_landed
            && !last_hit_sub
            && matches!(mv.id.as_str(), "thief" | "covet")
            && !gem_active
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            let atk_no_item = self.state.sides[side].pokemon[mon_id as usize]
                .item_id(&self.dex)
                .is_empty();
            let can_steal = atk_no_item && {
                let t = &self.state.sides[opp].pokemon[opp_id as usize];
                self.item_is_removable(t) && t.ability_id(&self.dex) != "stickyhold"
            };
            if can_steal {
                let stolen_idx = self.state.sides[opp].pokemon[opp_id as usize].item_idx;
                let stolen_id = self.state.sides[opp].pokemon[opp_id as usize]
                    .item_id(&self.dex)
                    .to_string();
                {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    om.item_consumed = true;
                    om.choice_locked_slot = None;
                }
                self.mark_unburden_if_needed(opp, opp_id);
                let atk_m = &mut self.state.sides[side].pokemon[mon_id as usize];
                atk_m.item_idx = stolen_idx;
                atk_m.item_consumed = false;
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: stolen_id.clone(),
                    state: ItemState::Removed,
                });
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: stolen_id,
                    state: ItemState::Held,
                });
                self.check_hp_berries(side);
                self.check_status_berries(side);
                self.check_confusion_berries(side);
                self.check_mental_herb(side);
            }
        }

        // Fell Stinger (+3 Atk on KO)
        if hit_landed
            && mv.id == "fellstinger"
            && self.state.sides[opp].pokemon[opp_id as usize].fainted
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            self.apply_stat_boost(side, 0, 3, false);
        }

        // Knock Off removes target item (Showdown `onAfterHit`: fires if attacker alive and didn't hit Substitute, even on KO!)
        if hit_landed
            && !last_hit_sub
            && mv.id == "knockoff"
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            let (target_removable, target_sticky) = {
                let target = &self.state.sides[opp].pokemon[opp_id as usize];
                (
                    self.item_is_removable(target),
                    self.eff_ability_id(target) == "stickyhold",
                )
            };
            if target_removable && target_sticky {
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    ability: "stickyhold".to_string(),
                });
            }
            let can_remove = target_removable && !target_sticky;
            if can_remove {
                let target = &self.state.sides[opp].pokemon[opp_id as usize];
                let removed = target.item_id(&self.dex).to_string();
                let target_fainted = target.fainted;
                {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    om.item_consumed = true;
                    om.choice_locked_slot = None;
                }
                if !target_fainted {
                    self.mark_unburden_if_needed(opp, opp_id);
                }
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: removed,
                    state: ItemState::Removed,
                });
            }
        }

        // Salt Cure volatile
        if hit_landed
            && !last_hit_sub
            && mv.id == "saltcure"
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].salt_cure
        {
            self.state.sides[opp].pokemon[opp_id as usize].salt_cure = true;
            self.emit_public(PkAIEvent::Volatile {
                side: pk_side(opp),
                slot: Slot::A,
                mon_id: pk_mon(opp_id),
                volatile: "saltcure".to_string(),
                active: true,
                detail: None,
                duration: None,
                sub_hp: None,
            });
        }

        // Berserk, Color Change, Pickpocket (`onAfterMoveSecondary`: Champions Sheer Force does NOT suppress AfterMoveSecondary!)
        if hit_landed && !self.state.sides[opp].pokemon[opp_id as usize].fainted {
            let opp_ab = self
                .eff_ability_id(&self.state.sides[opp].pokemon[opp_id as usize])
                .to_string();
            if total_damage > 0 && opp_ab == "berserk" {
                let m = &self.state.sides[opp].pokemon[opp_id as usize];
                if m.hp * 2 <= m.max_hp && opp_hp_before_move * 2 > m.max_hp {
                    if m.boosts[2] < 6 {
                        self.emit_public(PkAIEvent::RevealAbility {
                            side: pk_side(opp),
                            slot: Slot::A,
                            mon_id: pk_mon(opp_id),
                            ability: "berserk".to_string(),
                        });
                    }
                    self.apply_stat_boost(opp, 2, 1, false);
                }
            }
            if !last_hit_sub
                && opp_ab == "colorchange"
                && mv.category != MoveCategory::Status
                && mv.move_type != TypeId::Typeless
                && !self.state.sides[opp].pokemon[opp_id as usize].has_type(mv.move_type)
            {
                let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                om.types = [mv.move_type, mv.move_type];
                om.has_second_type = false;
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    ability: "colorchange".to_string(),
                });
                self.emit_public(PkAIEvent::TypeChange {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    types: vec![pk_type(mv.move_type)],
                    added: false,
                });
            }
            // Defender HP berries (Oran/Sitrus) heal BEFORE `Pickpocket` and `Emergency Exit`
            // (so consuming a berry frees the item slot for Pickpocket to steal the attacker's item!).
            self.check_hp_berries(opp);
            if !last_hit_sub
                && mv.contact
                && opp_ab == "pickpocket"
                && !mv.self_switch
                && !self.state.sides[side].pokemon[mon_id as usize].fainted
                && self.state.sides[opp].pokemon[opp_id as usize]
                    .active_item_idx()
                    .is_none()
            {
                let can_steal = {
                    let am = &self.state.sides[side].pokemon[mon_id as usize];
                    self.item_is_removable(am) && self.eff_ability_id(am) != "stickyhold"
                };
                if can_steal {
                    let stolen_idx = self.state.sides[side].pokemon[mon_id as usize].item_idx;
                    let stolen_id = self.state.sides[side].pokemon[mon_id as usize]
                        .item_id(&self.dex)
                        .to_string();
                    {
                        let am = &mut self.state.sides[side].pokemon[mon_id as usize];
                        am.item_consumed = true;
                        am.choice_locked_slot = None;
                    }
                    self.mark_unburden_if_needed(side, mon_id);
                    {
                        let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                        om.item_idx = stolen_idx;
                        om.item_consumed = false;
                    }
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        ability: "pickpocket".to_string(),
                    });
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: stolen_id.clone(),
                        state: ItemState::Removed,
                    });
                    self.emit_public(PkAIEvent::RevealItem {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(opp_id),
                        item: stolen_id,
                        state: ItemState::Held,
                    });
                    self.check_switch_in_items(opp);
                }
            }
            // Defender Emergency Exit (Champions: NOT suppressed by Sheer Force, does NOT cancel U-turn!)
            if total_damage > 0 {
                self.check_emergency_exit(opp, opp_hp_before_move);
            }
        }

        // Defender reactive switch items (`Eject Button` / `Red Card` — `onAfterMoveSecondary`,
        // runs BEFORE `onAfterMoveSecondarySelf` like Life Orb recoil & Shell Bell!)
        let mut forced_pivot_side: Option<usize> = None;
        let mut red_card_dragged = false;
        if hit_landed
            && !last_hit_sub
            && mv.category != MoveCategory::Status
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let def_item = self
                .eff_item_id(&self.state.sides[opp].pokemon[opp_id as usize])
                .to_string();
            if def_item == "ejectbutton" && !self.state.sides[opp].bench_alive_mon_ids().is_empty()
            {
                self.consume_held_item(opp, opp_id);
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: "ejectbutton".to_string(),
                    state: ItemState::Consumed,
                });
                forced_pivot_side = Some(opp);
            } else if def_item == "redcard"
                && !self.state.sides[side].pokemon[mon_id as usize].fainted
                && !self.state.sides[side].bench_alive_mon_ids().is_empty()
            {
                self.consume_held_item(opp, opp_id);
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: "redcard".to_string(),
                    state: ItemState::Consumed,
                });
                red_card_dragged = true;
            }
        }

        // Life Orb recoil (`onAfterMoveSecondarySelf`: runs AFTER `AfterMoveSecondary` like Pickpocket & Red Card,
        // so Pickpocket stealing Life Orb or Red Card dragging attacker out prevents Life Orb recoil!)
        if hit_landed
            && !red_card_dragged
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            let mon = &self.state.sides[side].pokemon[mon_id as usize];
            let ab = self.eff_ability_id(mon);
            if self.eff_item_id(mon) == "lifeorb" && ab != "magicguard" && !atk_sheer_suppressed {
                let dmg = (mon.max_hp / 10).max(1);
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: "lifeorb".to_string(),
                    state: ItemState::Held,
                });
                self.apply_direct_damage(side, dmg, "lifeorb", false, 0);
            }
        }
        // Attacker Emergency Exit after recoil / Life Orb / contact recoil
        self.check_emergency_exit(side, atk_hp_before_recoil);

        // Magician (`onAfterMoveSecondarySelf`: suppressed by Sheer Force, skipped on Fling/Status/self_switch/Gem)
        if hit_landed
            && !last_hit_sub
            && !atk_sheer_suppressed
            && !gem_active
            && !red_card_dragged
            && !mv.self_switch
            && mv.id != "fling"
            && mv.category != MoveCategory::Status
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
            && self.eff_ability_id(&self.state.sides[side].pokemon[mon_id as usize]) == "magician"
            && self.state.sides[side].pokemon[mon_id as usize]
                .active_item_idx()
                .is_none()
        {
            let can_steal = {
                let om = &self.state.sides[opp].pokemon[opp_id as usize];
                self.item_is_removable(om) && self.eff_ability_id(om) != "stickyhold"
            };
            if can_steal {
                let stolen_idx = self.state.sides[opp].pokemon[opp_id as usize].item_idx;
                let stolen_id = self.state.sides[opp].pokemon[opp_id as usize]
                    .item_id(&self.dex)
                    .to_string();
                {
                    let om = &mut self.state.sides[opp].pokemon[opp_id as usize];
                    om.item_consumed = true;
                    om.choice_locked_slot = None;
                }
                self.mark_unburden_if_needed(opp, opp_id);
                {
                    let am = &mut self.state.sides[side].pokemon[mon_id as usize];
                    am.item_idx = stolen_idx;
                    am.item_consumed = false;
                }
                self.emit_public(PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: "magician".to_string(),
                });
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(opp),
                    slot: Slot::A,
                    mon_id: pk_mon(opp_id),
                    item: stolen_id.clone(),
                    state: ItemState::Removed,
                });
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: stolen_id,
                    state: ItemState::Held,
                });
                self.check_switch_in_items(side);
            }
        }

        // KO abilities (Moxie, Champions Eelevate, Battle Bond — do NOT fire if KO ended the battle!)
        if self.state.sides[opp].pokemon[opp_id as usize].fainted
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.state.sides[opp].alive_brought_count() > 0
        {
            let atk_ab_ko = self.state.sides[side].pokemon[mon_id as usize]
                .ability_id(&self.dex)
                .to_string();
            match atk_ab_ko.as_str() {
                "moxie" => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: "moxie".to_string(),
                    });
                    self.apply_stat_boost(side, 0, 1, false);
                }
                "eelevate" => {
                    self.emit_public(PkAIEvent::RevealAbility {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        ability: "eelevate".to_string(),
                    });
                    // Best raw stat among atk(1), def(2), spa(3), spd(4), spe(5) (ties broken in that exact order)
                    let stats = self.state.sides[side].pokemon[mon_id as usize].stats;
                    let mut best_i = 0usize;
                    let mut best_v = stats[1];
                    for st_i in 1..5 {
                        if stats[st_i + 1] > best_v {
                            best_v = stats[st_i + 1];
                            best_i = st_i;
                        }
                    }
                    self.apply_stat_boost(side, best_i, 1, false);
                }
                "battlebond" => {
                    let can_bond = {
                        let m = &self.state.sides[side].pokemon[mon_id as usize];
                        !m.bond_triggered
                            && self.dex.species[m.species_idx].id == "greninjabond"
                            && self.state.sides[opp].alive_brought_count() > 0
                    };
                    if can_bond {
                        self.state.sides[side].pokemon[mon_id as usize].bond_triggered = true;
                        self.emit_public(PkAIEvent::RevealAbility {
                            side: pk_side(side),
                            slot: Slot::A,
                            mon_id: pk_mon(mon_id),
                            ability: "battlebond".to_string(),
                        });
                        self.apply_stat_boost(side, 0, 1, false);
                        self.apply_stat_boost(side, 2, 1, false);
                        self.apply_stat_boost(side, 4, 1, false);
                    }
                }
                _ => {}
            }
        }

        // Post-move HP berry triggers (Sitrus / Oran Berry after Knock Off / recoil / Life Orb / Rough Skin)
        self.check_hp_berries(opp);
        self.check_hp_berries(side);

        // Shell Bell (`onAfterMoveSecondarySelf`, runs BEFORE Dragon Tail / Circle Throw drag-in;
        // does NOT heal from Substitute damage!)
        if hit_landed
            && non_sub_damage > 0
            && !atk_sheer_suppressed
            && !red_card_dragged
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && self.eff_item_id(&self.state.sides[side].pokemon[mon_id as usize]) == "shellbell"
        {
            let needs_heal = {
                let m = &self.state.sides[side].pokemon[mon_id as usize];
                m.hp < m.max_hp && m.heal_block_turns == 0
            };
            if needs_heal {
                let heal = (non_sub_damage / 8).max(1) as u16;
                self.emit_public(PkAIEvent::RevealItem {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    item: "shellbell".to_string(),
                    state: ItemState::Held,
                });
                self.heal_mon(side, heal, "shellbell");
            }
        }

        // Damaging phazing (`Dragon Tail`, `Circle Throw`): drags in random opponent bench mon (blocked by Substitute / Suction Cups / Guard Dog)
        if hit_landed
            && !last_hit_sub
            && mv.force_switch
            && !red_card_dragged
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !self.state.sides[opp].pokemon[opp_id as usize].fainted
        {
            let def_ab_ph = self.eff_ability_id(&self.state.sides[opp].pokemon[opp_id as usize]);
            let blocked_ph = self.state.sides[opp].pokemon[opp_id as usize].ingrain
                || (!mold_breaker && matches!(def_ab_ph, "suctioncups" | "guarddog"));
            if !blocked_ph && !self.state.sides[opp].bench_alive_mon_ids().is_empty() {
                self.drag_in_random(opp);
                return [false; 2];
            }
        }

        if red_card_dragged {
            self.drag_in_random(side);
            return [false; 2];
        }
        let mut switch_flags = [false; 2];
        if let Some(es) = forced_pivot_side {
            switch_flags[es] = true;
        }
        if hit_landed && mv.self_switch && !self.state.sides[side].pokemon[mon_id as usize].fainted
        {
            switch_flags[side] = true;
        }
        switch_flags
    }

    /// Execute a targeted status move reflected by `Magic Bounce` (`bouncer_side` -> `target_side`).
    /// Never deducts PP and never re-bounces (`hasBounced = true`).
    pub(super) fn execute_reflected_status_move(
        &mut self,
        bouncer_side: usize,
        bouncer_id: u8,
        target_side: usize,
        target_id: u8,
        mv: &MoveData,
        has_remaining_move: bool,
    ) -> (bool, bool) {
        let target_mon = &self.state.sides[target_side].pokemon[target_id as usize];
        if target_mon.fainted {
            return (false, false);
        }
        let target_ab = self.eff_ability_id(target_mon).to_string();
        // Good as Gold / Soundproof / Overcoat / Grass vs Powder / Grass vs Leech Seed / Oblivious / Aroma Veil vs Taunt
        let ab_immune = (mv.category == MoveCategory::Status && target_ab == "goodasgold")
            || (mv.sound && target_ab == "soundproof")
            || (mv.powder && target_ab == "overcoat")
            || (mv.id == "taunt" && matches!(target_ab.as_str(), "oblivious" | "aromaveil"));
        if ab_immune {
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(target_side),
                slot: Slot::A,
                mon_id: pk_mon(target_id),
                ability: target_ab,
            });
            return (false, false);
        }
        if (mv.powder && target_mon.has_type(TypeId::Grass))
            || (mv.id == "leechseed" && target_mon.has_type(TypeId::Grass))
        {
            return (false, false);
        }
        // Accuracy check for bounced move (mirrors Showdown `actions.useMove`)
        if mv.accuracy > 0 {
            let bouncer = &self.state.sides[bouncer_side].pokemon[bouncer_id as usize];
            let no_guard = self.eff_ability_id(bouncer) == "noguard" || target_ab == "noguard";
            if !no_guard {
                let mut acc = mv.accuracy as u32;
                if self.eff_ability_id(bouncer) == "compoundeyes" {
                    acc = poke_round_4096(acc, 5325);
                }
                if self.eff_item_id(bouncer) == "widelens" {
                    acc = poke_round_4096(acc, 4505);
                }
                let stage = (bouncer.boosts[5] - target_mon.boosts[6]).clamp(-6, 6);
                let num = if stage >= 0 { 3 + stage as u32 } else { 3 };
                let den = if stage >= 0 { 3 } else { 3 + (-stage) as u32 };
                let final_acc = (acc * num / den).min(100);
                // Showdown `hitStepAccuracy` ALWAYS draws `randomChance(acc, 100)` when `accuracy !== true`!
                if self.rng.random(100) >= final_acc {
                    return (false, false);
                }
            }
        }
        let (ok, sw, hit_loop_update) =
            self.execute_targeted_status(bouncer_side, target_side, mv, has_remaining_move);
        if hit_loop_update && !mv.force_switch {
            self.each_event_update_pre_faint();
            self.each_event_update();
        }
        (ok, sw)
    }

    fn try_trigger_protean(&mut self, side: usize, mon_id: u8, move_type: TypeId) {
        if move_type == TypeId::Typeless {
            return;
        }
        let (ab_name, used, same_single) = {
            let m = &self.state.sides[side].pokemon[mon_id as usize];
            let ab = self.eff_ability_id(m);
            if !matches!(ab, "protean" | "libero") {
                return;
            }
            (
                ab.to_string(),
                m.protean_used,
                !m.has_second_type && m.types[0] == move_type,
            )
        };
        if !used && !same_single {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.types = [move_type, move_type];
            m.has_second_type = false;
            m.protean_used = true;
            self.emit_public(PkAIEvent::RevealAbility {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                ability: ab_name,
            });
            self.emit_public(PkAIEvent::TypeChange {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                types: vec![pk_type(move_type)],
                added: false,
            });
        }
    }

    fn consume_flung_item(&mut self, side: usize, mon_id: u8, iidx: usize) {
        let _ = self.consume_held_item(side, mon_id);
        let iname = self.dex.items[iidx].id.clone();
        self.emit_public(PkAIEvent::RevealItem {
            side: pk_side(side),
            slot: Slot::A,
            mon_id: pk_mon(mon_id),
            item: iname,
            state: ItemState::Consumed,
        });
    }

    pub(super) fn apply_move_fail_recoil(&mut self, side: usize, mon_id: u8, mv: &MoveData) {
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.ability_id(&self.dex) == "magicguard" {
            return;
        }
        let max_hp = mon.max_hp;
        if matches!(mv.id.as_str(), "highjumpkick" | "axekick" | "supercellslam") {
            let crash = (max_hp / 2).max(1);
            self.apply_direct_damage(side, crash, &mv.id, false, 0);
        } else if mv.id == "steelbeam" {
            let rec = (max_hp as u32).div_ceil(2).max(1) as u16;
            self.apply_direct_damage(side, rec, "steelbeam", false, 0);
        }
    }
}
