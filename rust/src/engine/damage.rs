//! Damage calculation, type effectiveness, hit triggers, secondaries, status, and stat boosts.

use crate::dex::{MoveCategory, MultiHit, TypeId};
use crate::dispatch::{AbilityRule, ItemRule, MoveRule};
use crate::pkai::{BoostStage, Gender, ItemState, PkAIEvent, Slot};
use crate::state::{PokemonState, Status, Terrain, Weather};

use super::moves::ActiveMove;
use super::{
    apply_boost, chain_mod, eff_ability_str, eff_item_str, modify_frac, pk_mon, pk_side, pk_stat,
    pk_status, poke_round_4096, BattleCore,
};

pub(crate) const CRIT_DENOM: [u32; 5] = [0, 24, 8, 2, 1];

/// Integer damage before weather, critical hit, random roll, STAB and typing.
#[inline]
pub(crate) fn base_damage(level: u8, power: u32, attack: u32, defense: u32) -> u32 {
    let lv_term = (2 * level as u32) / 5 + 2;
    ((lv_term * power * attack) / defense) / 50 + 2
}

impl<const TRACKERS: usize> BattleCore<TRACKERS> {
    pub(super) fn move_effectiveness(
        &self,
        mv: &ActiveMove<'_>,
        atk_side: usize,
        def_side: usize,
    ) -> Option<i8> {
        let def = self.state.sides[def_side].active_mon(0)?;
        let atk = self.state.sides[atk_side].active_mon(0)?;
        let gravity = self.state.field.gravity > 0;
        let def_item = self.eff_item_rule(def);
        let gravity_grounded = gravity || def.ingrain || def.smack_down;
        let forced_grounded = gravity_grounded || def_item == ItemRule::IronBall;
        // Air Balloon / Magnet Rise grant Ground immunity while not forced grounded
        if mv.move_type == TypeId::Ground
            && !forced_grounded
            && (def_item == ItemRule::AirBalloon || def.magnet_rise_turns > 0)
        {
            return None;
        }
        // Iron Ball (`onEffectiveness`): Ground hits Flying-types for 1x neutral (returns 0 for every type)
        // unless overridden by Gravity / Ingrain / Smack Down (or Flying stripped by Roost).
        if def_item == ItemRule::IronBall
            && !gravity_grounded
            && !def.roost_grounded
            && mv.move_type == TypeId::Ground
            && def.has_type(TypeId::Flying)
        {
            return Some(0);
        }
        let (eff_types, eff_has_second) = if (def.roost_grounded
            || (mv.move_type == TypeId::Ground && forced_grounded))
            && def.has_type(TypeId::Flying)
        {
            if !def.has_second_type {
                let fallback = if def.roost_grounded {
                    TypeId::Normal
                } else {
                    TypeId::Typeless
                };
                ([fallback, fallback], false)
            } else if def.types[0] == TypeId::Flying {
                ([def.types[1], def.types[1]], false)
            } else if def.types[1] == TypeId::Flying {
                ([def.types[0], def.types[0]], false)
            } else {
                (def.types, def.has_second_type)
            }
        } else {
            (def.types, def.has_second_type)
        };
        let mut eff = self
            .dex
            .type_effectiveness(mv.move_type, eff_types, eff_has_second);
        if let Some(at) = def.added_type {
            let skip_added_fly =
                at == TypeId::Flying && mv.move_type == TypeId::Ground && forced_grounded;
            if !skip_added_fly {
                match (
                    eff,
                    self.dex.type_effectiveness(mv.move_type, [at, at], false),
                ) {
                    (Some(a), Some(b)) => eff = Some(a + b),
                    _ => eff = None,
                }
            }
        }
        // Freeze-Dry is super-effective against Water
        if mv.data.rule == MoveRule::FreezeDry && def.has_type(TypeId::Water) {
            eff = Some(eff.unwrap_or(0) + 2);
        }
        // Scrappy / Mind's Eye bypass Ghost immunity for Normal/Fighting
        if eff.is_none()
            && matches!(mv.move_type, TypeId::Normal | TypeId::Fighting)
            && matches!(atk.ability_id(&self.dex), "scrappy" | "mindseye")
        {
            eff = Some(0);
        }
        // Flying Press adds Flying effectiveness onto Fighting effectiveness
        if mv.data.rule == MoveRule::FlyingPress {
            if let Some(base_eff) = eff {
                let fly_eff = self
                    .dex
                    .type_effectiveness(TypeId::Flying, eff_types, eff_has_second)
                    .unwrap_or(0);
                eff = Some(base_eff + fly_eff);
            }
        }
        eff
    }

    /// Exact Showdown Gen 9 / Champions damage calculation (`sim/battle-actions.ts`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_damage(
        &mut self,
        side: usize,
        opp: usize,
        mv: &ActiveMove<'_>,
        is_struggle: bool,
        gem_active: bool,
        type_changer_boosted: bool,
        has_remaining_move: bool,
        hit_i: u8,
        bypassed_protect: bool,
    ) -> (u16, bool, i8) {
        self.compute_damage_from_mon(
            None,
            side,
            opp,
            mv,
            is_struggle,
            gem_active,
            type_changer_boosted,
            has_remaining_move,
            hit_i,
            bypassed_protect,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_damage_from_mon(
        &mut self,
        future_source: Option<&PokemonState>,
        side: usize,
        opp: usize,
        mv: &ActiveMove<'_>,
        is_struggle: bool,
        gem_active: bool,
        type_changer_boosted: bool,
        has_remaining_move: bool,
        hit_i: u8,
        bypassed_protect: bool,
    ) -> (u16, bool, i8) {
        // Only delayed hits need a separate snapshot. Ordinary hits borrow both
        // active Pokémon until the final berry effects mutate battle state.
        let atk_mon =
            future_source.unwrap_or_else(|| self.state.sides[side].active_mon(0).unwrap());
        let def_mon = self.state.sides[opp].active_mon(0).unwrap();
        let benched_future = mv.data.rule == MoveRule::FutureSight && !atk_mon.is_active;
        let atk_ab = if benched_future || atk_mon.gastro_acid {
            AbilityRule::Absent
        } else {
            atk_mon
                .ability_idx
                .map_or(AbilityRule::Absent, |i| self.dex.abilities[i].rule)
        };
        let atk_item = if !benched_future
            && self.state.field.magic_room == 0
            && atk_ab != AbilityRule::Klutz
        {
            atk_mon
                .active_item_idx()
                .map_or(ItemRule::Absent, |i| self.dex.items[i].rule)
        } else {
            ItemRule::Absent
        };
        let def_ab = if def_mon.gastro_acid {
            AbilityRule::Absent
        } else {
            def_mon
                .ability_idx
                .map_or(AbilityRule::Absent, |i| self.dex.abilities[i].rule)
        };
        let mold_breaker = matches!(
            atk_ab,
            AbilityRule::MoldBreaker | AbilityRule::Teravolt | AbilityRule::Turboblaze
        );
        let is_phys = mv.category == MoveCategory::Physical;
        let bypass_sub = mv.data.sound
            || mv.data.bypass_sub
            || matches!(atk_ab, AbilityRule::Infiltrator | AbilityRule::Stalwart);
        let hits_sub = def_mon.substitute_hp > 0 && !bypass_sub;

        // Disguise / Ice Face active check (when not Mold Breaker and not hitting Substitute)
        let disguise_intact = !mold_breaker
            && !hits_sub
            && def_ab == AbilityRule::Disguise
            && matches!(
                self.dex.species[def_mon.species_idx].id.as_str(),
                "mimikyu" | "mimikyutotem"
            );
        let ice_face_intact = !mold_breaker
            && !hits_sub
            && is_phys
            && def_ab == AbilityRule::IceFace
            && self.dex.species[def_mon.species_idx].id == "eiscue";

        // OHKO moves (Fissure / Guillotine / Horn Drill / Sheer Cold: bypass crit & randomizer)
        if mv.data.ohko.is_some() {
            return (def_mon.max_hp, false, 0);
        }

        // Fixed damage moves (Seismic Toss / Night Shade / Super Fang / Endeavor / Final Gambit / Counter / Mirror Coat / Metal Burst / Comeuppance)
        match mv.data.rule {
            MoveRule::SeismicToss | MoveRule::NightShade => {
                return (atk_mon.level as u16, false, 0)
            }
            MoveRule::SuperFang => return ((def_mon.hp / 2).max(1), false, 0),
            MoveRule::Endeavor => return (def_mon.hp.saturating_sub(atk_mon.hp), false, 0),
            MoveRule::FinalGambit => return (atk_mon.hp, false, 0),
            MoveRule::Counter | MoveRule::MirrorCoat => {
                return (atk_mon.counter_damage.max(1), false, 0)
            }
            MoveRule::MetalBurst | MoveRule::Comeuppance => {
                return (
                    ((atk_mon.last_damaged_this_turn as u32 * 3) / 2).max(1) as u16,
                    false,
                    0,
                )
            }
            _ => {}
        }

        // Crit ratio & roll (EXACT Showdown order: before basePower & randomizer!)
        let mut crit_ratio = mv.data.crit_ratio as i32;
        if atk_mon.focus_energy {
            crit_ratio += 2;
        }
        if atk_ab == AbilityRule::SuperLuck {
            crit_ratio += 1;
        }
        if matches!(atk_item, ItemRule::ScopeLens | ItemRule::RazorClaw) {
            crit_ratio += 1;
        } else if atk_item == ItemRule::Leek
            && matches!(
                self.dex.species[atk_mon.base_species_idx]
                    .base_species
                    .as_str(),
                "farfetchd" | "sirfetchd"
            )
        {
            crit_ratio += 2;
        }
        if atk_ab == AbilityRule::Merciless && matches!(def_mon.status, Status::Psn | Status::Tox) {
            crit_ratio = 4;
        }
        let crit_ratio = crit_ratio.clamp(0, 4) as usize;
        let crit_blocked = (!mold_breaker
            && matches!(def_ab, AbilityRule::BattleArmor | AbilityRule::ShellArmor))
            || disguise_intact
            || ice_face_intact;
        // Exact Showdown battle-actions.ts:1699-1705: ALWAYS rolls crit RNG first, then
        // `onCriticalHit` (Battle Armor / Shell Armor / Disguise / Ice Face) cancels it!
        let mut is_crit = if mv.data.will_crit {
            true
        } else if crit_ratio > 0 {
            self.rng.chance(1, CRIT_DENOM[crit_ratio])
        } else {
            false
        };
        if crit_blocked {
            is_crit = false;
        }

        // Base power (`basePowerCallback`) + Showdown-exact chained `onBasePower` 4096-scale modifiers!
        let mut bp = mv.base_power as u32;
        let mut bp_mod: u32 = 4096;
        match mv.data.rule {
            MoveRule::Facade
                if matches!(
                    atk_mon.status,
                    Status::Brn | Status::Par | Status::Psn | Status::Tox
                ) =>
            {
                bp *= 2
            }
            MoveRule::Acrobatics if atk_mon.item_id(&self.dex).is_empty() => bp *= 2,
            MoveRule::Hex | MoveRule::InfernalParade if def_mon.status != Status::None => bp *= 2,
            MoveRule::Venoshock if matches!(def_mon.status, Status::Psn | Status::Tox) => bp *= 2,
            MoveRule::RisingVoltage
                if self.state.field.terrain == Terrain::Electric && self.is_grounded(def_mon) =>
            {
                bp *= 2
            }
            MoveRule::TripleAxel => bp = 20 * (hit_i as u32 + 1),
            MoveRule::Eruption | MoveRule::WaterSpout | MoveRule::DragonEnergy => {
                bp = (150 * atk_mon.hp as u32 / atk_mon.max_hp.max(1) as u32).max(1);
            }
            MoveRule::Flail | MoveRule::Reversal => {
                let ratio = ((atk_mon.hp as u32 * 48) / atk_mon.max_hp.max(1) as u32).max(1);
                bp = if ratio < 2 {
                    200
                } else if ratio < 5 {
                    150
                } else if ratio < 10 {
                    100
                } else if ratio < 17 {
                    80
                } else if ratio < 33 {
                    40
                } else {
                    20
                };
            }
            MoveRule::LowKick | MoveRule::GrassKnot => {
                let mut w = self.dex.species[def_mon.species_idx].weight_kg;
                if !mold_breaker {
                    if def_ab == AbilityRule::HeavyMetal {
                        w *= 2.0;
                    } else if def_ab == AbilityRule::LightMetal {
                        w /= 2.0;
                    }
                }
                bp = if w < 10.0 {
                    20
                } else if w < 25.0 {
                    40
                } else if w < 50.0 {
                    60
                } else if w < 100.0 {
                    80
                } else if w < 200.0 {
                    100
                } else {
                    120
                };
            }
            MoveRule::HeavySlam | MoveRule::HeatCrash => {
                let mut aw = self.dex.species[atk_mon.species_idx].weight_kg;
                if atk_ab == AbilityRule::HeavyMetal {
                    aw *= 2.0;
                } else if atk_ab == AbilityRule::LightMetal {
                    aw /= 2.0;
                }
                let mut dw = self.dex.species[def_mon.species_idx].weight_kg;
                if !mold_breaker {
                    if def_ab == AbilityRule::HeavyMetal {
                        dw *= 2.0;
                    } else if def_ab == AbilityRule::LightMetal {
                        dw /= 2.0;
                    }
                }
                bp = if aw >= dw * 5.0 {
                    120
                } else if aw >= dw * 4.0 {
                    100
                } else if aw >= dw * 3.0 {
                    80
                } else if aw >= dw * 2.0 {
                    60
                } else {
                    40
                };
            }
            MoveRule::GyroBall => {
                let aspe = self.effective_speed_raw(side);
                let dspe = self.effective_speed_raw(opp);
                bp = (25 * dspe)
                    .checked_div(aspe)
                    .map_or(1, |v| (v + 1).min(150));
            }
            MoveRule::ElectroBall => {
                let aspe = self.effective_speed_raw(side);
                let dspe = self.effective_speed_raw(opp);
                let ratio = aspe.checked_div(dspe).map_or(0, |v| v.min(4) as usize);
                bp = [40, 60, 80, 120, 150][ratio];
            }
            MoveRule::StoredPower | MoveRule::PowerTrip => {
                let pos: u32 = atk_mon
                    .boosts
                    .iter()
                    .filter(|&&b| b > 0)
                    .map(|&b| b as u32)
                    .sum();
                bp = 20 + 20 * pos;
            }
            MoveRule::CrushGrip | MoveRule::HardPress => {
                let coef: u64 = if mv.data.rule == MoveRule::CrushGrip {
                    120
                } else {
                    100
                };
                let ratio = (def_mon.hp as u64 * 4096) / def_mon.max_hp.max(1) as u64;
                let calc = (((coef * (100 * ratio) + 2047) / 4096) / 100) as u32;
                bp = calc.max(1);
            }
            MoveRule::LastRespects => {
                bp = 50 + 50 * self.state.sides[side].total_fainted as u32;
            }
            MoveRule::RageFist => {
                bp = (50 + 50 * atk_mon.times_attacked as u32).min(350);
            }
            MoveRule::Avalanche if atk_mon.damaged_by_foe_this_turn => bp *= 2,
            MoveRule::Payback if !def_mon.newly_switched && !has_remaining_move => bp *= 2,
            MoveRule::Assurance if def_mon.hurt_this_turn => bp *= 2,
            MoveRule::StompingTantrum | MoveRule::TemperFlare if atk_mon.move_last_turn_failed => {
                bp *= 2
            }
            MoveRule::Round if atk_mon.round_boosted => bp *= 2,
            MoveRule::SpitUp => bp = atk_mon.stockpile_layers as u32 * 100,
            MoveRule::BeatUp => {
                let mut cur = 0u8;
                let mut hit_bp = 5u32;
                for &pid in &self.state.sides[side].party_order {
                    let ally = &self.state.sides[side].pokemon[pid as usize];
                    if ally.mon_id == atk_mon.mon_id
                        || (!ally.fainted && ally.status == Status::None)
                    {
                        if cur == hit_i {
                            let sp = &self.dex.species[ally.base_species_idx];
                            let set_sp_idx = if sp.is_mega {
                                self.dex
                                    .species_idx(&sp.base_species)
                                    .unwrap_or(ally.base_species_idx)
                            } else {
                                ally.base_species_idx
                            };
                            let base_atk = self.dex.species[set_sp_idx].base_stats[1];
                            hit_bp = 5 + (base_atk as u32 / 10);
                            break;
                        }
                        cur += 1;
                    }
                }
                bp = hit_bp;
            }
            _ => {}
        }
        // Solar Beam / Solar Blade weakened 0.5x in Rain / Sand / Snow
        if matches!(mv.data.rule, MoveRule::SolarBeam | MoveRule::SolarBlade)
            && matches!(
                self.effective_weather_for(side),
                Weather::Rain | Weather::Sand | Weather::Snow
            )
        {
            bp_mod = chain_mod(bp_mod, 2048);
        }
        if def_mon.semi_invuln == crate::state::SemiInvuln::Sky
            && matches!(mv.data.rule, MoveRule::Gust | MoveRule::Twister)
        {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if !mold_breaker && def_ab == AbilityRule::DrySkin && mv.move_type == TypeId::Fire {
            bp_mod = chain_mod(bp_mod, 5120);
        }
        // Chained `onBasePower` move callbacks
        if mv.data.rule == MoveRule::ExpandingForce
            && self.state.field.terrain == Terrain::Psychic
            && self.is_grounded(atk_mon)
        {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if mv.data.rule == MoveRule::BarbBarrage
            && matches!(def_mon.status, Status::Psn | Status::Tox)
        {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if mv.data.rule == MoveRule::LashOut && atk_mon.stats_lowered_this_turn {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if mv.data.rule == MoveRule::GravApple && self.state.field.gravity > 0 {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if mv.data.rule == MoveRule::FickleBeam && self.rng.chance(3, 10) {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if mv.data.rule == MoveRule::MistyExplosion
            && self.state.field.terrain == Terrain::Misty
            && self.is_grounded(atk_mon)
        {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if mv.data.rule == MoveRule::KnockOff && self.item_is_removable(def_mon) {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if type_changer_boosted {
            bp_mod = chain_mod(bp_mod, 4915);
        }
        if atk_ab == AbilityRule::Technician && bp <= 60 {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == AbilityRule::ToughClaws && mv.contact {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        if atk_ab == AbilityRule::IronFist && mv.data.punching {
            bp_mod = chain_mod(bp_mod, 4915);
        }
        if atk_ab == AbilityRule::StrongJaw && mv.data.biting {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == AbilityRule::Sharpness && mv.data.slicing {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == AbilityRule::MegaLauncher && mv.data.pulse {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == AbilityRule::PunkRock && mv.data.sound {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        if atk_ab == AbilityRule::SteelySpirit && mv.move_type == TypeId::Steel {
            bp_mod = chain_mod(bp_mod, 6144);
        }
        if atk_ab == AbilityRule::Reckless
            && (mv.data.recoil.is_some()
                || matches!(
                    mv.data.rule,
                    MoveRule::HighJumpKick | MoveRule::AxeKick | MoveRule::SupercellSlam
                ))
        {
            bp_mod = chain_mod(bp_mod, 4915);
        }
        if atk_ab == AbilityRule::SheerForce
            && (!mv.secondaries.is_empty() || mv.data.rule == MoveRule::ElectroShot)
        {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        if atk_ab == AbilityRule::Analytic && !has_remaining_move {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        let eff_weather = self.effective_weather();
        if atk_ab == AbilityRule::SandForce
            && eff_weather == Weather::Sand
            && matches!(mv.move_type, TypeId::Rock | TypeId::Ground | TypeId::Steel)
        {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        // Champions Toxic Boost is 2x (`data/mods/champions/abilities.ts`)!
        if atk_ab == AbilityRule::ToxicBoost
            && is_phys
            && matches!(atk_mon.status, Status::Psn | Status::Tox)
        {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        if atk_ab == AbilityRule::SupremeOverlord && self.state.sides[side].total_fainted > 0 {
            const OVERLORD_MODS: [u32; 6] = [4096, 4506, 4915, 5325, 5734, 6144];
            let f = self.state.sides[side].total_fainted.min(5) as usize;
            bp_mod = chain_mod(bp_mod, OVERLORD_MODS[f]);
        }
        if atk_ab == AbilityRule::Rivalry
            && atk_mon.gender != Gender::Genderless
            && def_mon.gender != Gender::Genderless
        {
            if atk_mon.gender == def_mon.gender {
                bp_mod = chain_mod(bp_mod, 5120);
            } else {
                bp_mod = chain_mod(bp_mod, 3072);
            }
        }
        if mv.move_type == TypeId::Fairy
            && (atk_ab == AbilityRule::FairyAura || def_ab == AbilityRule::FairyAura)
        {
            bp_mod = chain_mod(bp_mod, 5448);
        }
        if atk_mon.charged && mv.move_type == TypeId::Electric {
            bp_mod = chain_mod(bp_mod, 8192);
        }
        // Terrain power boost (1.3x = 5325/4096 in Gen 8+/Champions)
        if self.state.field.terrain != Terrain::None && self.is_grounded(atk_mon) {
            match (self.state.field.terrain, mv.move_type) {
                (Terrain::Electric, TypeId::Electric)
                | (Terrain::Grassy, TypeId::Grass)
                | (Terrain::Psychic, TypeId::Psychic) => {
                    bp_mod = chain_mod(bp_mod, 5325);
                }
                _ => {}
            }
        }
        if self.state.field.terrain == Terrain::Grassy
            && matches!(
                mv.data.rule,
                MoveRule::Earthquake | MoveRule::Bulldoze | MoveRule::Magnitude
            )
            && self.is_grounded(def_mon)
        {
            bp_mod = chain_mod(bp_mod, 2048);
        }
        if self.state.field.terrain == Terrain::Misty
            && mv.move_type == TypeId::Dragon
            && self.is_grounded(def_mon)
        {
            bp_mod = chain_mod(bp_mod, 2048);
        }
        // Type-boosting items (1.2x = 4915/4096) & Muscle Band / Wise Glasses (1.1x = 4505/4096) & Normal Gem (1.3x = 5325/4096)
        if Self::item_boosts_type(atk_item, mv.move_type) {
            bp_mod = chain_mod(bp_mod, 4915);
        }
        if (mv.category == MoveCategory::Physical && atk_item == ItemRule::MuscleBand)
            || (mv.category == MoveCategory::Special && atk_item == ItemRule::WiseGlasses)
        {
            bp_mod = chain_mod(bp_mod, 4505);
        }
        if gem_active {
            bp_mod = chain_mod(bp_mod, 5325);
        }
        bp = poke_round_4096(bp, bp_mod).max(1);

        // Offensive & defensive stats (Wonder Room swaps Def <-> SpD stored stats!)
        let wonder = self.state.field.wonder_room > 0;
        let mut atk_stat_idx = mv
            .data
            .override_offensive_stat
            .map(|x| x as usize)
            .unwrap_or(if is_phys { 1 } else { 3 });
        if wonder && atk_stat_idx == 2 {
            // Wonder Room `onModifyMove` shifts `Body Press` `overrideOffensiveStat` from `def` to `spd`
            atk_stat_idx = 4;
        }
        let def_stat_idx = mv
            .data
            .override_defensive_stat
            .map(|x| x as usize)
            .unwrap_or(if is_phys { 2 } else { 4 });

        let atk_source = if mv.data.rule == MoveRule::FoulPlay {
            def_mon
        } else {
            atk_mon
        };
        let mut atk_stage = atk_source.boosts[atk_stat_idx - 1];
        let mut def_stage = def_mon.boosts[def_stat_idx - 1];
        if is_crit {
            if atk_stage < 0 {
                atk_stage = 0;
            }
            if def_stage > 0 {
                def_stage = 0;
            }
        }
        if mv.data.ignore_defensive || atk_ab == AbilityRule::Unaware {
            def_stage = 0;
        }
        if !mold_breaker && def_ab == AbilityRule::Unaware {
            atk_stage = 0;
        }

        let atk_raw_idx = if wonder && atk_stat_idx == 2 {
            4
        } else if wonder && atk_stat_idx == 4 {
            2
        } else {
            atk_stat_idx
        };
        let def_raw_idx = if wonder && def_stat_idx == 2 {
            4
        } else if wonder && def_stat_idx == 4 {
            2
        } else {
            def_stat_idx
        };
        let mut attack = apply_boost(atk_source.stats[atk_raw_idx] as u32, atk_stage);
        let mut defense = apply_boost(def_mon.stats[def_raw_idx] as u32, def_stage);

        // Hustle uses `this.modify` directly (un-chained), all other Atk/SpA/Def/SpD use `chainModify`!
        if is_phys && atk_ab == AbilityRule::Hustle {
            attack = modify_frac(attack, 3, 2);
        }
        let mut atk_mod: u32 = 4096;
        let mut def_mod: u32 = 4096;
        if is_phys && matches!(atk_ab, AbilityRule::HugePower | AbilityRule::PurePower) {
            atk_mod = chain_mod(atk_mod, 8192);
        }
        if is_phys && atk_ab == AbilityRule::Guts && atk_mon.status != Status::None {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if is_phys && atk_ab == AbilityRule::SlowStart && atk_mon.slow_start_turns > 0 {
            atk_mod = chain_mod(atk_mod, 2048);
        }
        if !is_phys && atk_ab == AbilityRule::SolarPower && eff_weather == Weather::Sun {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if atk_ab == AbilityRule::Transistor && mv.move_type == TypeId::Electric {
            atk_mod = chain_mod(atk_mod, 5325);
        }
        if atk_ab == AbilityRule::DragonsMaw && mv.move_type == TypeId::Dragon {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if atk_ab == AbilityRule::FireMane && mv.move_type == TypeId::Fire {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if atk_ab == AbilityRule::WaterBubble && mv.move_type == TypeId::Water {
            atk_mod = chain_mod(atk_mod, 8192);
        }
        if atk_ab == AbilityRule::Stakeout && def_mon.active_turns == 0 {
            atk_mod = chain_mod(atk_mod, 8192);
        }
        if atk_mon.flash_fire_boost && mv.move_type == TypeId::Fire {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        // Pinch abilities: Overgrow / Blaze / Torrent / Swarm (1.5x Atk/SpA at <= 1/3 HP)
        if atk_mon.hp <= atk_mon.max_hp / 3 {
            let pinch = matches!(
                (atk_ab, mv.move_type),
                (AbilityRule::Overgrow, TypeId::Grass)
                    | (AbilityRule::Blaze, TypeId::Fire)
                    | (AbilityRule::Torrent, TypeId::Water)
                    | (AbilityRule::Swarm, TypeId::Bug)
            );
            if pinch {
                atk_mod = chain_mod(atk_mod, 6144);
            }
        }
        if is_phys && atk_item == ItemRule::ChoiceBand {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if !is_phys && atk_item == ItemRule::ChoiceSpecs {
            atk_mod = chain_mod(atk_mod, 6144);
        }
        if atk_item == ItemRule::LightBall
            && self.dex.species[atk_mon.base_species_idx].base_species == "pikachu"
        {
            atk_mod = chain_mod(atk_mod, 8192);
        }
        // Defensive stat modifiers (`onModifyDef` vs `onModifySpD` — respects Psyshock/Psystrike/Secret Sword!)
        let def_is_phys = def_stat_idx == 2;
        if !def_is_phys && self.eff_item_rule(def_mon) == ItemRule::AssaultVest {
            def_mod = chain_mod(def_mod, 6144);
        }
        if !def_is_phys && eff_weather == Weather::Sand && def_mon.has_type(TypeId::Rock) {
            def_mod = chain_mod(def_mod, 6144);
        }
        if def_is_phys && eff_weather == Weather::Snow && def_mon.has_type(TypeId::Ice) {
            def_mod = chain_mod(def_mod, 6144);
        }
        if !mold_breaker {
            if def_is_phys && def_ab == AbilityRule::FurCoat {
                def_mod = chain_mod(def_mod, 8192);
            }
            if def_is_phys && def_ab == AbilityRule::MarvelScale && def_mon.status != Status::None {
                def_mod = chain_mod(def_mod, 6144);
            }
            if def_is_phys
                && def_ab == AbilityRule::GrassPelt
                && self.state.field.terrain == Terrain::Grassy
            {
                def_mod = chain_mod(def_mod, 6144);
            }
            if def_ab == AbilityRule::ThickFat && matches!(mv.move_type, TypeId::Fire | TypeId::Ice)
            {
                atk_mod = chain_mod(atk_mod, 2048);
            }
            if def_ab == AbilityRule::PurifyingSalt && mv.move_type == TypeId::Ghost {
                atk_mod = chain_mod(atk_mod, 2048);
            }
            if def_ab == AbilityRule::WaterBubble && mv.move_type == TypeId::Fire {
                atk_mod = chain_mod(atk_mod, 2048);
            }
            if def_ab == AbilityRule::Heatproof && mv.move_type == TypeId::Fire {
                atk_mod = chain_mod(atk_mod, 2048);
            }
        }

        attack = poke_round_4096(attack, atk_mod).max(1);
        defense = poke_round_4096(defense, def_mod).max(1);

        let mut dmg = base_damage(atk_mon.level, bp, attack, defense);

        // Parental Bond second hit deals 0.25x (`modify(baseDamage, 0.25)`) BEFORE Weather/Crit/Randomizer!
        if hit_i == 1
            && atk_ab == AbilityRule::ParentalBond
            && mv.data.multihit == MultiHit::Single
            && mv.data.rule != MoveRule::BeatUp
        {
            dmg = modify_frac(dmg, 1, 4);
        }

        // Weather damage modifier (+ Champions Mega Sol applies Sun modifier!)
        let dmg_weather = if atk_ab == AbilityRule::MegaSol {
            Weather::Sun
        } else {
            eff_weather
        };
        match (dmg_weather, mv.move_type) {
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
            if atk_ab == AbilityRule::Adaptability {
                dmg = modify_frac(dmg, 2, 1);
            } else {
                dmg = modify_frac(dmg, 3, 2);
            }
        }

        // Type effectiveness (Disguise & Ice Face override effectiveness to 0 while intact!)
        let eff = if disguise_intact || ice_face_intact {
            0
        } else {
            self.move_effectiveness(mv, side, opp).unwrap_or(0)
        };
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
        if atk_mon.status == Status::Brn
            && is_phys
            && atk_ab != AbilityRule::Guts
            && mv.data.rule != MoveRule::Facade
        {
            dmg = modify_frac(dmg, 1, 2);
        }

        // Exact Showdown `runEvent('ModifyDamage')`: Reflect / Light Screen / Aurora Veil on BOTH
        // sides register `onAnyModifyDamage` at `speed=0`, so ≥2 active screens trigger `speedSort`!
        let n_screens = usize::from(self.state.sides[0].reflect > 0)
            + usize::from(self.state.sides[0].light_screen > 0)
            + usize::from(self.state.sides[0].aurora_veil > 0)
            + usize::from(self.state.sides[1].reflect > 0)
            + usize::from(self.state.sides[1].light_screen > 0)
            + usize::from(self.state.sides[1].aurora_veil > 0);
        if n_screens >= 2 {
            let mut dummy = [0u8; 6];
            self.rng.shuffle(&mut dummy, 0, n_screens);
        }

        // Final modifiers (Showdown-exact chained `ModifyDamage` 4096-scale!)
        let mut final_mod: u32 = 4096;
        let infiltrator = atk_ab == AbilityRule::Infiltrator;
        if !is_crit && !infiltrator {
            let screen_mod = self.config.screen_modifier_4096();
            let has_screen = if is_phys {
                self.state.sides[opp].reflect > 0 || self.state.sides[opp].aurora_veil > 0
            } else {
                self.state.sides[opp].light_screen > 0 || self.state.sides[opp].aurora_veil > 0
            };
            if has_screen {
                final_mod = chain_mod(final_mod, screen_mod);
            }
        }
        if is_crit && atk_ab == AbilityRule::Sniper {
            final_mod = chain_mod(final_mod, 6144);
        }
        if atk_item == ItemRule::LifeOrb {
            final_mod = chain_mod(final_mod, 5324);
        }
        if atk_item == ItemRule::ExpertBelt && eff > 0 {
            final_mod = chain_mod(final_mod, 4915);
        }
        if atk_item == ItemRule::Metronome && atk_mon.metronome_count > 0 {
            const METRONOME_MODS: [u32; 6] = [4096, 4915, 5734, 6553, 7372, 8192];
            let m = METRONOME_MODS[atk_mon.metronome_count.min(5) as usize];
            final_mod = chain_mod(final_mod, m);
        }
        if !mold_breaker {
            if matches!(def_ab, AbilityRule::Multiscale | AbilityRule::ShadowShield)
                && def_mon.hp == def_mon.max_hp
            {
                final_mod = chain_mod(final_mod, 2048);
            }
            if matches!(
                def_ab,
                AbilityRule::Filter | AbilityRule::SolidRock | AbilityRule::PrismArmor
            ) && eff > 0
            {
                final_mod = chain_mod(final_mod, 3072);
            }
            if def_ab == AbilityRule::IceScales && !is_phys {
                final_mod = chain_mod(final_mod, 2048);
            }
            if def_ab == AbilityRule::PunkRock && mv.data.sound {
                final_mod = chain_mod(final_mod, 2048);
            }
            if def_ab == AbilityRule::AuraGuard && mv.contact {
                final_mod = chain_mod(final_mod, 2048);
            }
            if def_ab == AbilityRule::Fluffy {
                if mv.move_type == TypeId::Fire && !mv.contact {
                    final_mod = chain_mod(final_mod, 8192);
                } else if mv.contact && mv.move_type != TypeId::Fire {
                    final_mod = chain_mod(final_mod, 2048);
                }
            }
        }
        if atk_ab == AbilityRule::TintedLens && eff < 0 {
            final_mod = chain_mod(final_mod, 8192);
        }
        if def_mon.glaive_rush {
            final_mod = chain_mod(final_mod, 8192);
        }
        if def_mon.minimize && mv.data.minimize_boost {
            final_mod = chain_mod(final_mod, 8192);
        }
        if (def_mon.semi_invuln == crate::state::SemiInvuln::Underground
            && matches!(mv.data.rule, MoveRule::Earthquake | MoveRule::Magnitude))
            || (def_mon.semi_invuln == crate::state::SemiInvuln::Underwater
                && matches!(mv.data.rule, MoveRule::Surf | MoveRule::Whirlpool))
        {
            final_mod = chain_mod(final_mod, 8192);
        }
        // 18 Type-Resist Berries (Chilan Berry on any Normal hit; 17 SE berries on eff > 0; skipped on Sub/Unnerve/Klutz/Magic Room)
        if !hits_sub {
            let def_item = self.eff_item_rule(def_mon);
            if Self::resist_berry_matches(def_item, mv.move_type, eff) && !self.foe_has_unnerve(opp)
            {
                let def_item = self.eff_item_id(def_mon).to_string();
                let is_ripen = def_ab == AbilityRule::Ripen;
                if let Some(def_id) = self.state.sides[opp].active[0] {
                    let bidx = self.consume_held_item(opp, def_id);
                    if is_ripen {
                        self.state.sides[opp].pokemon[def_id as usize].ripen_berry_weaken = true;
                    }
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(opp),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        item: def_item,
                        state: ItemState::Consumed,
                    });
                    self.on_berry_eaten(opp, bidx, false);
                }
                final_mod = chain_mod(final_mod, 2048);
                if is_ripen {
                    if let Some(def_id) = self.state.sides[opp].active[0] {
                        self.state.sides[opp].pokemon[def_id as usize].ripen_berry_weaken = false;
                    }
                    final_mod = chain_mod(final_mod, 2048);
                }
            }
        }
        dmg = poke_round_4096(dmg, final_mod.clamp(1, 131_072));
        // Champions `Unseen Fist` / `Piercing Drill` Protect break (`0.25x` after ModifyDamage)
        if bypassed_protect {
            dmg = poke_round_4096(dmg, 1024);
        }

        let final_dmg = if dmg == 0 { 1 } else { (dmg & 0xFFFF) as u16 };
        (final_dmg, is_crit, eff)
    }

    pub(super) fn resist_berry_matches(item: ItemRule, move_type: TypeId, eff: i8) -> bool {
        if item == ItemRule::ChilanBerry {
            return move_type == TypeId::Normal;
        }
        if eff <= 0 {
            return false;
        }
        matches!(
            (item, move_type),
            (ItemRule::OccaBerry, TypeId::Fire)
                | (ItemRule::PasshoBerry, TypeId::Water)
                | (ItemRule::WacanBerry, TypeId::Electric)
                | (ItemRule::RindoBerry, TypeId::Grass)
                | (ItemRule::YacheBerry, TypeId::Ice)
                | (ItemRule::ChopleBerry, TypeId::Fighting)
                | (ItemRule::KebiaBerry, TypeId::Poison)
                | (ItemRule::ShucaBerry, TypeId::Ground)
                | (ItemRule::CobaBerry, TypeId::Flying)
                | (ItemRule::PayapaBerry, TypeId::Psychic)
                | (ItemRule::TangaBerry, TypeId::Bug)
                | (ItemRule::ChartiBerry, TypeId::Rock)
                | (ItemRule::KasibBerry, TypeId::Ghost)
                | (ItemRule::HabanBerry, TypeId::Dragon)
                | (ItemRule::ColburBerry, TypeId::Dark)
                | (ItemRule::BabiriBerry, TypeId::Steel)
                | (ItemRule::RoseliBerry, TypeId::Fairy)
        )
    }

    pub(super) fn item_boosts_type(item: ItemRule, t: TypeId) -> bool {
        matches!(
            (item, t),
            (ItemRule::Charcoal, TypeId::Fire)
                | (ItemRule::MysticWater, TypeId::Water)
                | (ItemRule::MiracleSeed, TypeId::Grass)
                | (ItemRule::Magnet, TypeId::Electric)
                | (ItemRule::NeverMeltIce, TypeId::Ice)
                | (ItemRule::BlackBelt, TypeId::Fighting)
                | (ItemRule::PoisonBarb, TypeId::Poison)
                | (ItemRule::SoftSand, TypeId::Ground)
                | (ItemRule::SharpBeak, TypeId::Flying)
                | (ItemRule::TwistedSpoon, TypeId::Psychic)
                | (ItemRule::SilverPowder, TypeId::Bug)
                | (ItemRule::HardStone, TypeId::Rock)
                | (ItemRule::SpellTag, TypeId::Ghost)
                | (ItemRule::DragonFang, TypeId::Dragon)
                | (ItemRule::BlackGlasses, TypeId::Dark)
                | (ItemRule::MetalCoat, TypeId::Steel)
                | (ItemRule::SilkScarf, TypeId::Normal)
                | (ItemRule::FairyFeather, TypeId::Fairy)
        )
    }

    pub(super) fn compute_confusion_damage(&mut self, side: usize) -> u16 {
        let mon = self.state.sides[side].active_mon(0).unwrap();
        let wonder = self.state.field.wonder_room > 0;
        let atk = apply_boost(mon.stats[1] as u32, mon.boosts[0]).max(1);
        let def_raw = if wonder { mon.stats[4] } else { mon.stats[2] };
        let def_b = if wonder { mon.boosts[3] } else { mon.boosts[1] };
        let def = apply_boost(def_raw as u32, def_b).max(1);
        let base = base_damage(mon.level, 40, atk, def);
        let roll = 100 - self.rng.random(16);
        ((base * roll) / 100).max(1) as u16
    }

    pub(super) fn apply_hit_damage(
        &mut self,
        atk_side: usize,
        def_side: usize,
        dmg: u16,
        mv: &ActiveMove<'_>,
        is_crit: bool,
        eff: i8,
    ) -> (u16, bool) {
        let Some(atk_id) = self.state.sides[atk_side].active[0] else {
            return (0, false);
        };
        self.apply_hit_damage_from(None, atk_side, atk_id, def_side, dmg, mv, is_crit, eff)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_hit_damage_from(
        &mut self,
        future_source: Option<&PokemonState>,
        atk_side: usize,
        atk_id: u8,
        def_side: usize,
        mut dmg: u16,
        mv: &ActiveMove<'_>,
        is_crit: bool,
        eff: i8,
    ) -> (u16, bool) {
        let Some(def_id) = self.state.sides[def_side].active[0] else {
            return (0, false);
        };

        // Substitute absorption (bypassed by sound moves, Infiltrator, and Champions Stalwart!)
        let atk_mon =
            future_source.unwrap_or_else(|| &self.state.sides[atk_side].pokemon[atk_id as usize]);
        let atk_ab_eff = if atk_mon.gastro_acid {
            ""
        } else {
            atk_mon.ability_id(&self.dex)
        };
        let bypass_sub =
            mv.data.sound || mv.data.bypass_sub || matches!(atk_ab_eff, "infiltrator" | "stalwart");
        if !bypass_sub && self.state.sides[def_side].pokemon[def_id as usize].substitute_hp > 0 {
            let sub = &mut self.state.sides[def_side].pokemon[def_id as usize].substitute_hp;
            let absorbed = dmg.min(*sub);
            *sub -= absorbed;
            if *sub == 0 {
                self.emit_public(|_| PkAIEvent::Volatile {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    volatile: "substitute".to_string(),
                    active: false,
                    detail: None,
                    duration: None,
                    sub_hp: None,
                });
            }
            // Air Balloon pops even when Substitute absorbs a Move hit (`onAfterSubDamage`)!
            if absorbed > 0
                && self.state.sides[def_side].pokemon[def_id as usize].item_id(&self.dex)
                    == "airballoon"
            {
                self.state.sides[def_side].pokemon[def_id as usize].item_consumed = true;
                self.emit_public(|_| PkAIEvent::RevealItem {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    item: "airballoon".to_string(),
                    state: ItemState::Removed,
                });
            }
            return (absorbed, true);
        }

        // Disguise & Ice Face block the hit (0 move damage, bust form, Disguise takes 1/8 max HP)
        let mold_breaker = matches!(atk_ab_eff, "moldbreaker" | "teravolt" | "turboblaze");
        if !mold_breaker {
            let defender = &self.state.sides[def_side].pokemon[def_id as usize];
            let def_ab_now = defender.ability_id(&self.dex);
            let def_sp_id = self.dex.species[defender.species_idx].id.as_str();
            let is_totem = def_sp_id == "mimikyutotem";
            if def_ab_now == "disguise" && (def_sp_id == "mimikyu" || is_totem) {
                // Contact retaliation (`Rocky Helmet`) still triggers on 0-damage Disguise hits BEFORE bust!
                let atk_item_now = self.eff_item_rule(atk_mon);
                let makes_contact = mv.contact
                    && atk_ab_eff != "longreach"
                    && atk_item_now != ItemRule::ProtectivePads
                    && !(mv.data.punching && atk_item_now == ItemRule::PunchingGlove);
                let atk_mg = atk_ab_eff == "magicguard";
                let def_item_now =
                    self.eff_item_rule(&self.state.sides[def_side].pokemon[def_id as usize]);
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: "disguise".to_string(),
                });
                if makes_contact
                    && def_item_now == ItemRule::RockyHelmet
                    && !atk_mg
                    && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
                {
                    let atk_max = self.state.sides[atk_side].pokemon[atk_id as usize].max_hp;
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        item: "rockyhelmet".to_string(),
                        state: ItemState::Held,
                    });
                    self.apply_direct_damage(
                        atk_side,
                        (atk_max / 6).max(1),
                        "rockyhelmet",
                        false,
                        0,
                    );
                } else if def_item_now == ItemRule::AirBalloon {
                    self.consume_held_item(def_side, def_id);
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        item: "airballoon".to_string(),
                        state: ItemState::Removed,
                    });
                }
                let busted_id = if is_totem {
                    "mimikyubustedtotem"
                } else {
                    "mimikyubusted"
                };
                if let Some(b_idx) = self.dex.species_idx(busted_id) {
                    let m = &mut self.state.sides[def_side].pokemon[def_id as usize];
                    m.species_idx = b_idx;
                    m.base_species_idx = b_idx;
                    m.disguise_busted = true;
                }
                self.emit_public(|_| PkAIEvent::FormeChange {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    new_species: busted_id.to_string(),
                    permanent: true,
                });
                let chip = (self.state.sides[def_side].pokemon[def_id as usize].max_hp / 8).max(1);
                self.apply_direct_damage(def_side, chip, "disguise", false, 0);
                return (0, false);
            }
            if def_ab_now == "iceface"
                && mv.category == MoveCategory::Physical
                && def_sp_id == "eiscue"
            {
                let atk_item_now = self.eff_item_rule(atk_mon);
                let makes_contact = mv.contact
                    && atk_ab_eff != "longreach"
                    && atk_item_now != ItemRule::ProtectivePads
                    && !(mv.data.punching && atk_item_now == ItemRule::PunchingGlove);
                let def_item_now =
                    self.eff_item_rule(&self.state.sides[def_side].pokemon[def_id as usize]);
                if makes_contact
                    && def_item_now == ItemRule::RockyHelmet
                    && atk_ab_eff != "magicguard"
                    && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
                {
                    let atk_max = self.state.sides[atk_side].pokemon[atk_id as usize].max_hp;
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        item: "rockyhelmet".to_string(),
                        state: ItemState::Held,
                    });
                    self.apply_direct_damage(
                        atk_side,
                        (atk_max / 6).max(1),
                        "rockyhelmet",
                        false,
                        0,
                    );
                } else if def_item_now == ItemRule::AirBalloon {
                    self.consume_held_item(def_side, def_id);
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        item: "airballoon".to_string(),
                        state: ItemState::Removed,
                    });
                }
                if let Some(noice_idx) = self.dex.species_idx("eiscuenoice") {
                    let sp = &self.dex.species[noice_idx];
                    let mon_copy = self.state.sides[def_side].pokemon[def_id as usize];
                    let new_stats = self.config.compute_stats(
                        sp.base_stats,
                        mon_copy.sp,
                        mon_copy.ivs,
                        mon_copy.nature,
                        mon_copy.level,
                    );
                    let m = &mut self.state.sides[def_side].pokemon[def_id as usize];
                    m.species_idx = noice_idx;
                    m.base_species_idx = noice_idx;
                    m.ice_face_busted = true;
                    m.stats[1..6].copy_from_slice(&new_stats[1..6]);
                    m.base_stats[1..6].copy_from_slice(&new_stats[1..6]);
                }
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: "iceface".to_string(),
                });
                self.emit_public(|_| PkAIEvent::FormeChange {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    new_species: "eiscuenoice".to_string(),
                    permanent: true,
                });
                return (0, false);
            }
        }

        // Focus Sash, Sturdy, and Endure
        {
            let hp_now = self.state.sides[def_side].pokemon[def_id as usize].hp;
            if dmg >= hp_now {
                let max_hp_now = self.state.sides[def_side].pokemon[def_id as usize].max_hp;
                let (def_enduring, is_sturdy, is_sash) = {
                    let dm = &self.state.sides[def_side].pokemon[def_id as usize];
                    (
                        dm.enduring,
                        dm.ability_id(&self.dex) == "sturdy",
                        self.eff_item_rule(dm) == ItemRule::FocusSash,
                    )
                };
                if def_enduring {
                    dmg = hp_now - 1;
                } else if !mold_breaker && hp_now == max_hp_now && is_sturdy {
                    dmg = hp_now - 1;
                    self.emit_public(|_| PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: "sturdy".to_string(),
                    });
                } else if hp_now == max_hp_now && is_sash {
                    dmg = hp_now - 1;
                    self.consume_held_item(def_side, def_id);
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        item: "focussash".to_string(),
                        state: ItemState::Consumed,
                    });
                }
            }
        }

        let def_dbond = self.state.sides[def_side].pokemon[def_id as usize].destiny_bond;
        let actual = self.apply_direct_damage(def_side, dmg, "move", is_crit, eff);
        if !mv.future_move && mv.category != MoveCategory::Status {
            let (fp_lost, bb_burn) = {
                let dm = &mut self.state.sides[def_side].pokemon[def_id as usize];
                let mut fpl = false;
                if dm.focus_punch_state == 1 {
                    dm.focus_punch_state = 2;
                    fpl = true;
                }
                let bbb = dm.beak_blast_charging && mv.contact;
                (fpl, bbb)
            };
            let _ = fp_lost;
            if bb_burn {
                let atk_m = &self.state.sides[atk_side].pokemon[atk_id as usize];
                let no_contact = self.eff_item_rule(atk_m) == ItemRule::ProtectivePads
                    || (self.eff_item_rule(atk_m) == ItemRule::PunchingGlove && mv.data.punching)
                    || self.eff_ability_rule(atk_m) == AbilityRule::LongReach;
                if !no_contact && !atk_m.fainted {
                    self.try_inflict_status(atk_side, Status::Brn, "beakblast");
                }
            }
        }
        if actual > 0 {
            let dm = &mut self.state.sides[def_side].pokemon[def_id as usize];
            dm.times_attacked = dm.times_attacked.saturating_add(1);
            dm.damaged_by_foe_this_turn = true;
            if !mv.future_move {
                dm.last_damaged_this_turn = actual;
                if (dm.counter_kind == 1 && mv.category == MoveCategory::Physical)
                    || (dm.counter_kind == 2 && mv.category == MoveCategory::Special)
                {
                    dm.counter_damage = actual.saturating_mul(2);
                }
            }
            // Destiny Bond triggers when defender faints from opponent's direct move (NOT Future Sight)!
            if !mv.future_move
                && dm.fainted
                && def_dbond
                && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
            {
                let a_hp = self.state.sides[atk_side].pokemon[atk_id as usize].hp;
                self.apply_direct_damage(atk_side, a_hp, "destinybond", false, 0);
            }
        }

        // Fire-type damaging moves and defrost moves thaw a frozen target on hit
        if actual > 0
            && !self.state.sides[def_side].pokemon[def_id as usize].fainted
            && self.state.sides[def_side].pokemon[def_id as usize].status == Status::Frz
            && (mv.move_type == TypeId::Fire || mv.data.defrost)
        {
            self.state.sides[def_side].pokemon[def_id as usize].status = Status::None;
            self.state.sides[def_side].pokemon[def_id as usize].status_turns = 0;
            self.emit_public(|_| PkAIEvent::CureStatus {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                status: pk_status("frz"),
                source: mv.data.id.clone(),
            });
        }

        (actual, false)
    }

    /// Exact Showdown `DamagingHit` triggers (runs AFTER `selfDrops` and `secondaries`,
    /// matching `sim/battle-actions.ts:1182`!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_damaging_hit_triggers(
        &mut self,
        dex: &crate::dex::Dex,
        atk_side: usize,
        def_side: usize,
        mv: &ActiveMove<'_>,
        eff: i8,
        actual_damage: u16,
        is_crit: bool,
    ) {
        let Some(def_id) = self.state.sides[def_side].active[0] else {
            return;
        };
        let Some(atk_id) = self.state.sides[atk_side].active[0] else {
            return;
        };

        let def_fainted = self.state.sides[def_side].pokemon[def_id as usize].fainted;
        let def_ab = eff_ability_str(dex, &self.state.sides[def_side].pokemon[def_id as usize]);
        let def_item = eff_item_str(
            dex,
            self.state.field.magic_room,
            &self.state.sides[def_side].pokemon[def_id as usize],
        );

        // Gulp Missile counterattack on damaging hit (Cramorant-Gulping / Cramorant-Gorging)
        if !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
            let def_sp = dex.species
                [self.state.sides[def_side].pokemon[def_id as usize].species_idx]
                .id
                .as_str();
            if def_ab == "gulpmissile" && matches!(def_sp, "cramorantgulping" | "cramorantgorging")
            {
                let atk_mg = self
                    .eff_ability_id(&self.state.sides[atk_side].pokemon[atk_id as usize])
                    == "magicguard";
                if !atk_mg {
                    let dmg =
                        (self.state.sides[atk_side].pokemon[atk_id as usize].max_hp / 4).max(1);
                    self.apply_direct_damage(atk_side, dmg, "gulpmissile", false, 0);
                }
                if !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
                    if def_sp == "cramorantgulping" {
                        self.apply_stat_boost(atk_side, 1, -1, true);
                    } else {
                        self.try_inflict_status(atk_side, Status::Par, "gulpmissile");
                    }
                }
                if !self.state.sides[def_side].pokemon[def_id as usize].fainted {
                    self.forme_change_battle(def_side, def_id, "cramorant", false);
                }
            }
        }

        // Cursed Body (`onDamagingHit`: rolls 3/10 BEFORE `addVolatile('disable')` checks Aroma Veil!)
        if def_ab == "cursedbody"
            && !mv.future_move
            && mv.data.rule != MoveRule::Struggle
            && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
        {
            let not_disabled =
                self.state.sides[atk_side].pokemon[atk_id as usize].disable_turns == 0;
            if not_disabled
                && self.rng.chance(3, 10)
                && self.eff_ability_rule(&self.state.sides[atk_side].pokemon[atk_id as usize])
                    != AbilityRule::AromaVeil
            {
                if let Some(m_idx) = self.dex.move_idx(&mv.data.id) {
                    let has_pp = self.state.sides[atk_side].pokemon[atk_id as usize]
                        .moves_slice()
                        .iter()
                        .any(|ms| ms.index() == m_idx && ms.pp > 0);
                    if has_pp {
                        let am = &mut self.state.sides[atk_side].pokemon[atk_id as usize];
                        am.disable_turns = 4;
                        am.disable_move_idx = Some(m_idx);
                        self.emit_public(|_| PkAIEvent::RevealAbility {
                            side: pk_side(def_side),
                            slot: Slot::A,
                            mon_id: pk_mon(def_id),
                            ability: "cursedbody".to_string(),
                        });
                        self.emit_public(|_| PkAIEvent::Volatile {
                            side: pk_side(atk_side),
                            slot: Slot::A,
                            mon_id: pk_mon(atk_id),
                            volatile: "disable".to_string(),
                            active: true,
                            detail: None,
                            duration: None,
                            sub_hp: None,
                        });
                    }
                }
            }
        }

        // Air Balloon pops on any damaging hit (`onDamagingHit` runs even on KO!)
        if def_item == "airballoon" {
            self.consume_held_item(def_side, def_id);
            self.emit_public(|_| PkAIEvent::RevealItem {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                item: "airballoon".to_string(),
                state: ItemState::Removed,
            });
        }

        // Post-hit triggers on surviving defender
        if !def_fainted {
            // Anger Point on crit
            if is_crit && def_ab == "angerpoint" {
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: def_ab.to_string(),
                });
                self.apply_stat_boost(def_side, 0, 12, false);
            }
            // Reactive defender stat/field abilities on damaging hit
            match def_ab {
                "watercompaction" if mv.move_type == TypeId::Water => {
                    self.emit_public(|_| PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.to_string(),
                    });
                    self.apply_stat_boost(def_side, 1, 2, false);
                }
                "justified" if mv.move_type == TypeId::Dark => {
                    self.emit_public(|_| PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.to_string(),
                    });
                    self.apply_stat_boost(def_side, 0, 1, false);
                }
                "rattled" if matches!(mv.move_type, TypeId::Dark | TypeId::Bug | TypeId::Ghost) => {
                    self.emit_public(|_| PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.to_string(),
                    });
                    self.apply_stat_boost(def_side, 4, 1, false);
                }
                "stamina" => {
                    self.emit_public(|_| PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.to_string(),
                    });
                    self.apply_stat_boost(def_side, 1, 1, false);
                }
                "weakarmor" if mv.category == MoveCategory::Physical => {
                    self.emit_public(|_| PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.to_string(),
                    });
                    self.apply_stat_boost(def_side, 1, -1, false);
                    self.apply_stat_boost(def_side, 4, 2, false);
                }
                "thermalexchange" if mv.move_type == TypeId::Fire => {
                    self.emit_public(|_| PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.to_string(),
                    });
                    self.apply_stat_boost(def_side, 0, 1, false);
                }
                "electromorphosis" => {
                    self.emit_public(|_| PkAIEvent::RevealAbility {
                        side: pk_side(def_side),
                        slot: Slot::A,
                        mon_id: pk_mon(def_id),
                        ability: def_ab.to_string(),
                    });
                    self.state.sides[def_side].pokemon[def_id as usize].charged = true;
                }
                _ => {}
            }
            // Weakness Policy
            if def_item == "weaknesspolicy" && eff > 0 {
                self.consume_held_item(def_side, def_id);
                self.emit_public(|_| PkAIEvent::RevealItem {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    item: "weaknesspolicy".to_string(),
                    state: ItemState::Consumed,
                });
                self.apply_stat_boost(def_side, 0, 2, false);
                self.apply_stat_boost(def_side, 2, 2, false);
            }
        }

        // Triggers that fire even if defender fainted (Seed Sower, Sand Spit, Toxic Debris, Spicy Spray, Innards Out, Aftermath)
        if def_ab == "seedsower" {
            self.emit_public(|_| PkAIEvent::RevealAbility {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                ability: def_ab.to_string(),
            });
            let dur = if def_item == "terrainextender" { 8 } else { 5 };
            self.set_terrain(Terrain::Grassy, dur, "seedsower");
        }
        if def_ab == "sandspit" {
            self.emit_public(|_| PkAIEvent::RevealAbility {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                ability: def_ab.to_string(),
            });
            let dur = if def_item == "smoothrock" { 8 } else { 5 };
            self.set_weather(Weather::Sand, dur, "sandspit");
        }
        if def_ab == "toxicdebris"
            && mv.category == MoveCategory::Physical
            && self.state.sides[atk_side].toxic_spikes < 2
        {
            self.emit_public(|_| PkAIEvent::RevealAbility {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                ability: def_ab.to_string(),
            });
            self.state.sides[atk_side].toxic_spikes += 1;
            let l = self.state.sides[atk_side].toxic_spikes;
            self.emit_public(|_| PkAIEvent::SideCondition {
                side: pk_side(atk_side),
                condition: "toxicspikes".to_string(),
                layers: l,
                duration: None,
            });
        }
        if def_ab == "spicyspray"
            && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
            && self.try_inflict_status(atk_side, Status::Brn, "spicyspray")
        {
            self.emit_public(|_| PkAIEvent::RevealAbility {
                side: pk_side(def_side),
                slot: Slot::A,
                mon_id: pk_mon(def_id),
                ability: def_ab.to_string(),
            });
        }
        if def_fainted && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
            let atk_mg = self.state.sides[atk_side].pokemon[atk_id as usize].ability_id(&self.dex)
                == "magicguard";
            if def_ab == "innardsout" && !atk_mg && actual_damage > 0 {
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: def_ab.to_string(),
                });
                self.apply_direct_damage(atk_side, actual_damage, "innardsout", false, 0);
            }
        }

        // Contact triggers (Rocky Helmet, Rough Skin / Iron Barbs, Aftermath, Flame Body, Static, Poison Point, Gooey, Poison Touch)
        if mv.contact && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
            let atk_max = self.state.sides[atk_side].pokemon[atk_id as usize].max_hp;
            let atk_ab = self.state.sides[atk_side].pokemon[atk_id as usize].ability_id(dex);
            let atk_mg = atk_ab == "magicguard";
            if !atk_mg && matches!(def_ab, "roughskin" | "ironbarbs") {
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: def_ab.to_string(),
                });
                self.apply_direct_damage(atk_side, (atk_max / 8).max(1), def_ab, false, 0);
            }
            if def_fainted && def_ab == "aftermath" && !atk_mg && atk_ab != "damp" {
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    ability: def_ab.to_string(),
                });
                self.apply_direct_damage(atk_side, (atk_max / 4).max(1), "aftermath", false, 0);
            }
            // Defender contact abilities (`onDamagingHit` default order 0) run BEFORE Rocky Helmet (`order 2`)!
            if !self.state.sides[atk_side].pokemon[atk_id as usize].fainted {
                match def_ab {
                    "flamebody" if self.rng.chance(3, 10) => {
                        if self.try_inflict_status(atk_side, Status::Brn, "flamebody") {
                            self.emit_public(|_| PkAIEvent::RevealAbility {
                                side: pk_side(def_side),
                                slot: Slot::A,
                                mon_id: pk_mon(def_id),
                                ability: def_ab.to_string(),
                            });
                        }
                    }
                    "static" if self.rng.chance(3, 10) => {
                        if self.try_inflict_status(atk_side, Status::Par, "static") {
                            self.emit_public(|_| PkAIEvent::RevealAbility {
                                side: pk_side(def_side),
                                slot: Slot::A,
                                mon_id: pk_mon(def_id),
                                ability: def_ab.to_string(),
                            });
                        }
                    }
                    "poisonpoint" if self.rng.chance(3, 10) => {
                        if self.try_inflict_status(atk_side, Status::Psn, "poisonpoint") {
                            self.emit_public(|_| PkAIEvent::RevealAbility {
                                side: pk_side(def_side),
                                slot: Slot::A,
                                mon_id: pk_mon(def_id),
                                ability: def_ab.to_string(),
                            });
                        }
                    }
                    "gooey" => {
                        self.emit_public(|_| PkAIEvent::RevealAbility {
                            side: pk_side(def_side),
                            slot: Slot::A,
                            mon_id: pk_mon(def_id),
                            ability: def_ab.to_string(),
                        });
                        self.apply_stat_boost(atk_side, 4, -1, true);
                    }
                    "effectspore" => {
                        let am = &self.state.sides[atk_side].pokemon[atk_id as usize];
                        let powder_immune = am.has_type(TypeId::Grass)
                            || self.eff_ability_rule(am) == AbilityRule::Overcoat
                            || self.eff_item_rule(am) == ItemRule::SafetyGoggles;
                        if !powder_immune {
                            let r = self.rng.random(100);
                            let st = if r < 11 {
                                Some(Status::Slp)
                            } else if r < 21 {
                                Some(Status::Par)
                            } else if r < 30 {
                                Some(Status::Psn)
                            } else {
                                None
                            };
                            if let Some(status) = st {
                                if self.try_inflict_status(atk_side, status, "effectspore") {
                                    self.emit_public(|_| PkAIEvent::RevealAbility {
                                        side: pk_side(def_side),
                                        slot: Slot::A,
                                        mon_id: pk_mon(def_id),
                                        ability: "effectspore".to_string(),
                                    });
                                }
                            }
                        }
                    }
                    "cutecharm" => {
                        if self.rng.chance(3, 10) {
                            let (can_attract, def_fainted_now) = {
                                let am = &self.state.sides[atk_side].pokemon[atk_id as usize];
                                let dm = &self.state.sides[def_side].pokemon[def_id as usize];
                                let opp_gender = matches!(
                                    (am.gender, dm.gender),
                                    (Gender::Male, Gender::Female) | (Gender::Female, Gender::Male)
                                );
                                (
                                    opp_gender
                                        && !am.attracted
                                        && !matches!(
                                            self.eff_ability_rule(am),
                                            AbilityRule::Oblivious | AbilityRule::AromaVeil
                                        ),
                                    dm.fainted,
                                )
                            };
                            if can_attract {
                                self.emit_public(|_| PkAIEvent::RevealAbility {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    ability: "cutecharm".to_string(),
                                });
                                if !def_fainted_now {
                                    self.state.sides[atk_side].pokemon[atk_id as usize].attracted =
                                        true;
                                    self.emit_public(|_| PkAIEvent::Volatile {
                                        side: pk_side(atk_side),
                                        slot: Slot::A,
                                        mon_id: pk_mon(atk_id),
                                        volatile: "attract".to_string(),
                                        active: true,
                                        detail: None,
                                        duration: None,
                                        sub_hp: None,
                                    });
                                    self.check_mental_herb(atk_side);
                                }
                            }
                        }
                    }
                    "mummy" => {
                        let can_mummy = {
                            let am = &self.state.sides[atk_side].pokemon[atk_id as usize];
                            let protected = self.eff_item_rule(am) == ItemRule::AbilityShield;
                            let sup_ok = am.ability_idx.is_some_and(|idx| {
                                !self.dex.abilities[idx].cant_suppress
                                    && self.dex.abilities[idx].id != "mummy"
                            });
                            !protected && sup_ok
                        };
                        if can_mummy {
                            if let Some(mummy_idx) = self.dex.ability_idx("mummy") {
                                self.break_illusion_if_active(atk_side, atk_id);
                                self.emit_public(|_| PkAIEvent::RevealAbility {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    ability: "mummy".to_string(),
                                });
                                let old_ab = self.state.sides[atk_side].pokemon[atk_id as usize]
                                    .ability_id(&self.dex)
                                    .to_string();
                                self.state.sides[atk_side].pokemon[atk_id as usize].ability_idx =
                                    Some(mummy_idx);
                                self.emit_public(|_| PkAIEvent::AbilityChange {
                                    side: pk_side(atk_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(atk_id),
                                    ability: "mummy".to_string(),
                                    old_ability: Some(old_ab),
                                });
                            }
                        }
                    }
                    "wanderingspirit" => {
                        self.skill_swap(atk_side, def_side);
                    }
                    _ => {}
                }
            }
            // Rocky Helmet (`onDamagingHitOrder: 2`: runs AFTER defender contact abilities!)
            if !atk_mg
                && def_item == "rockyhelmet"
                && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
            {
                self.emit_public(|_| PkAIEvent::RevealItem {
                    side: pk_side(def_side),
                    slot: Slot::A,
                    mon_id: pk_mon(def_id),
                    item: "rockyhelmet".to_string(),
                    state: ItemState::Held,
                });
                self.apply_direct_damage(atk_side, (atk_max / 6).max(1), "rockyhelmet", false, 0);
            }
            // Attacker Poison Touch (`onSourceDamagingHit`, blocked by Shield Dust / Covert Cloak;
            // rolls 30% BEFORE `resolveFaints` marks 0-HP targets fainted!)
            if atk_ab == "poisontouch"
                && def_ab != "shielddust"
                && def_item != "covertcloak"
                && self.rng.chance(3, 10)
                && self.try_inflict_status(def_side, Status::Psn, "poisontouch")
            {
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(atk_side),
                    slot: Slot::A,
                    mon_id: pk_mon(atk_id),
                    ability: atk_ab.to_string(),
                });
            }
        }
        // Illusion breaks on any damaging hit AFTER `onDamagingHit` items (Rocky Helmet, etc.)!
        if !def_fainted
            && self.state.sides[def_side].pokemon[def_id as usize]
                .illusion_mon_id
                .is_some()
        {
            let (sp_id, hp, max_hp, st_str) = {
                let m = &mut self.state.sides[def_side].pokemon[def_id as usize];
                m.illusion_mon_id = None;
                (
                    self.dex.species[m.species_idx].id.clone(),
                    m.hp,
                    m.max_hp,
                    m.status.as_str().to_string(),
                )
            };
            self.emit_public(|_| PkAIEvent::Replace {
                side: pk_side(def_side),
                slot: Slot::A,
                true_mon_id: pk_mon(def_id),
                species: sp_id,
                hp_num: hp,
                hp_den: max_hp,
                status: super::pk_status_opt(&st_str),
            });
        }
    }

    pub(super) fn apply_secondary(
        &mut self,
        atk_side: usize,
        def_side: usize,
        mv: &ActiveMove<'_>,
        hit_sub: bool,
    ) {
        let Some(atk_id) = self.state.sides[atk_side].active[0] else {
            return;
        };
        let Some(def_id) = self.state.sides[def_side].active[0] else {
            return;
        };
        let atk_ab = self.eff_ability_rule(&self.state.sides[atk_side].pokemon[atk_id as usize]);
        let atk_item = self.eff_item_rule(&self.state.sides[atk_side].pokemon[atk_id as usize]);
        let def_ab = self.eff_ability_rule(&self.state.sides[def_side].pokemon[def_id as usize]);
        let def_item = self.eff_item_rule(&self.state.sides[def_side].pokemon[def_id as usize]);
        let mold_breaker = matches!(
            atk_ab,
            AbilityRule::MoldBreaker | AbilityRule::Teravolt | AbilityRule::Turboblaze
        );
        let shield_dust = !mold_breaker && def_ab == AbilityRule::ShieldDust;
        let covert_cloak = def_item == ItemRule::CovertCloak;
        let serene_grace = atk_ab == AbilityRule::SereneGrace;
        let sheer_force = atk_ab == AbilityRule::SheerForce;
        let atk_infiltrator = atk_ab == AbilityRule::Infiltrator;
        let has_native_flinch = mv
            .secondaries
            .iter()
            .any(|s| s.volatile_status.as_deref() == Some("flinch"));
        let flinch_item_or_ab = (atk_item == ItemRule::KingsRock || atk_ab == AbilityRule::Stench)
            && mv.category != MoveCategory::Status;

        // Native move secondaries (suppressed by Sheer Force; Shield Dust & Covert Cloak block foe effects;
        // hitting a Substitute STILL rolls `random(100)` per Showdown `champions/scripts.js:454`, blocking foe effects only!)
        if !sheer_force {
            for sec in mv.secondaries.iter() {
                let is_self_only = sec.status.is_none()
                    && sec.volatile_status.is_none()
                    && sec.boosts.is_empty()
                    && !sec.self_boosts.is_empty();
                if !hit_sub && (shield_dust || covert_cloak) && !is_self_only {
                    continue;
                }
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
                // Exact Showdown `secondaries` runs BEFORE `resolveFaints`: `triattack` & `direclaw`
                // draw `this.sample(...)` even if defender dropped to 0 HP on this hit!
                if !hit_sub && !shield_dust && !covert_cloak {
                    match mv.data.rule {
                        MoveRule::TriAttack => {
                            let st = self.rng.sample(&[Status::Brn, Status::Par, Status::Frz]);
                            if !def_fainted {
                                self.try_inflict_status(def_side, st, "triattack");
                            }
                        }
                        MoveRule::DireClaw => {
                            let st = self.rng.sample(&[Status::Psn, Status::Par, Status::Slp]);
                            if !def_fainted {
                                self.try_inflict_status(def_side, st, "direclaw");
                            }
                        }
                        _ => {}
                    }
                }
                if !hit_sub && !def_fainted && !shield_dust && !covert_cloak {
                    // Custom secondary `onHit` moves (`alluringvoice`, `burningjealousy`,
                    // `eeriespell`, `spiritshackle`, `throatchop`)
                    match mv.data.rule {
                        MoveRule::AlluringVoice => {
                            let raised = self.state.sides[def_side].pokemon[def_id as usize]
                                .stats_raised_this_turn;
                            let safe = self.state.sides[def_side].safeguard > 0 && !atk_infiltrator;
                            let (cur_def_ab, def_grounded) = {
                                let dm = &self.state.sides[def_side].pokemon[def_id as usize];
                                (self.eff_ability_id(dm), self.is_grounded(dm))
                            };
                            let misty = self.state.field.terrain == Terrain::Misty && def_grounded;
                            if raised
                                && !safe
                                && !misty
                                && cur_def_ab != "owntempo"
                                && self.state.sides[def_side].pokemon[def_id as usize]
                                    .confusion_turns
                                    == 0
                            {
                                self.state.sides[def_side].pokemon[def_id as usize]
                                    .confusion_turns = self.rng.random_range(2, 6) as u8;
                                self.emit_public(|_| PkAIEvent::Volatile {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    volatile: "confusion".to_string(),
                                    active: true,
                                    detail: None,
                                    duration: None,
                                    sub_hp: None,
                                });
                                self.check_confusion_berries(def_side);
                            }
                        }
                        MoveRule::BurningJealousy => {
                            if self.state.sides[def_side].pokemon[def_id as usize]
                                .stats_raised_this_turn
                            {
                                self.try_inflict_status(def_side, Status::Brn, "burningjealousy");
                            }
                        }
                        MoveRule::EerieSpell => {
                            let pp_ev = {
                                let dm = &mut self.state.sides[def_side].pokemon[def_id as usize];
                                if let Some(lm) = dm.last_move_idx {
                                    if let Some(ms) =
                                        dm.moves_slice_mut().iter_mut().find(|ms| ms.index() == lm)
                                    {
                                        let old = ms.pp;
                                        ms.pp = ms.pp.saturating_sub(3);
                                        let ded = old - ms.pp;
                                        if ded > 0 {
                                            Some((self.dex.moves[lm].id.clone(), -(ded as i8)))
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            };
                            if let Some((mid_str, delta)) = pp_ev {
                                self.emit_public(|_| PkAIEvent::PpChange {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    move_id: mid_str,
                                    delta,
                                });
                            }
                        }
                        MoveRule::SpiritShackle => {
                            if !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
                                && !self.state.sides[def_side].pokemon[def_id as usize]
                                    .has_type(TypeId::Ghost)
                            {
                                self.state.sides[def_side].pokemon[def_id as usize]
                                    .trapped_by_move = true;
                            }
                        }
                        MoveRule::ThroatChop => {
                            // Exact Showdown `throatchop.condition`: does NOT refresh if already active!
                            let added = {
                                let dm = &mut self.state.sides[def_side].pokemon[def_id as usize];
                                if dm.throat_chop_turns == 0 {
                                    dm.throat_chop_turns = 2;
                                    true
                                } else {
                                    false
                                }
                            };
                            if added {
                                self.emit_public(|_| PkAIEvent::Volatile {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    volatile: "throatchop".to_string(),
                                    active: true,
                                    detail: None,
                                    duration: None,
                                    sub_hp: None,
                                });
                            }
                        }
                        _ => {}
                    }
                    if let Some(st) = &sec.status {
                        self.try_inflict_status(def_side, Status::from_id(st), &mv.data.id);
                    }
                    if let Some(vs) = &sec.volatile_status {
                        let cur_def_ab = self.state.sides[def_side].pokemon[def_id as usize]
                            .ability_id(&self.dex);
                        let safe = self.state.sides[def_side].safeguard > 0 && !atk_infiltrator;
                        if vs == "flinch"
                            && cur_def_ab != "innerfocus"
                            && self.state.sides[def_side].pokemon[def_id as usize].focus_punch_state
                                == 0
                        {
                            self.state.sides[def_side].pokemon[def_id as usize].flinched = true;
                        } else if vs == "healblock" {
                            if cur_def_ab == "aromaveil" {
                                self.emit_public(|_| PkAIEvent::RevealAbility {
                                    side: pk_side(def_side),
                                    slot: Slot::A,
                                    mon_id: pk_mon(def_id),
                                    ability: "aromaveil".to_string(),
                                });
                            } else {
                                let added = {
                                    let dm =
                                        &mut self.state.sides[def_side].pokemon[def_id as usize];
                                    if dm.heal_block_turns == 0 {
                                        dm.heal_block_turns = 2;
                                        true
                                    } else {
                                        false
                                    }
                                };
                                if added {
                                    self.emit_public(|_| PkAIEvent::Volatile {
                                        side: pk_side(def_side),
                                        slot: Slot::A,
                                        mon_id: pk_mon(def_id),
                                        volatile: "healblock".to_string(),
                                        active: true,
                                        detail: None,
                                        duration: None,
                                        sub_hp: None,
                                    });
                                }
                            }
                        } else if vs == "syrupbomb"
                            && self.state.sides[def_side].pokemon[def_id as usize].syrup_bomb_turns
                                == 0
                        {
                            self.state.sides[def_side].pokemon[def_id as usize].syrup_bomb_turns =
                                4;
                        } else if vs == "confusion"
                            && !safe
                            && !(self.state.field.terrain == Terrain::Misty
                                && self.is_grounded(
                                    &self.state.sides[def_side].pokemon[def_id as usize],
                                ))
                            && cur_def_ab != "owntempo"
                            && self.state.sides[def_side].pokemon[def_id as usize].confusion_turns
                                == 0
                        {
                            let min_c = if mv.data.rule == MoveRule::AxeKick {
                                3
                            } else {
                                2
                            };
                            self.state.sides[def_side].pokemon[def_id as usize].confusion_turns =
                                self.rng.random_range(min_c, 6) as u8;
                            self.emit_public(|_| PkAIEvent::Volatile {
                                side: pk_side(def_side),
                                slot: Slot::A,
                                mon_id: pk_mon(def_id),
                                volatile: "confusion".to_string(),
                                active: true,
                                detail: None,
                                duration: None,
                                sub_hp: None,
                            });
                            self.check_confusion_berries(def_side);
                        }
                    }
                    if !sec.boosts.is_empty() {
                        for (i, &d) in sec.boosts.values.iter().enumerate() {
                            if d != 0 {
                                self.apply_stat_boost_ex(def_side, i, d, true, true);
                            }
                        }
                    }
                }
                if !sec.self_boosts.is_empty()
                    && !self.state.sides[atk_side].pokemon[atk_id as usize].fainted
                {
                    for (i, &d) in sec.self_boosts.values.iter().enumerate() {
                        if d != 0 {
                            self.apply_stat_boost(atk_side, i, d, false);
                        }
                    }
                }
            }
        }

        // King's Rock / Stench (`onModifyMovePriority: -1` — adds 10% flinch secondary unless move already has flinch;
        // on `Fling` holding `King's Rock`, `onModifyMove` adds 10% flinch BEFORE `Fling.onPrepareHit` adds 100% flinch!)
        if flinch_item_or_ab
            && !shield_dust
            && !covert_cloak
            && (sheer_force || !has_native_flinch || mv.data.rule == MoveRule::Fling)
        {
            let mut chance = 10u32;
            if serene_grace {
                chance = 20;
            }
            let roll = self.rng.random(100);
            if !hit_sub
                && roll < chance
                && !self.state.sides[def_side].pokemon[def_id as usize].fainted
                && self.state.sides[def_side].pokemon[def_id as usize].ability_id(&self.dex)
                    != "innerfocus"
                && self.state.sides[def_side].pokemon[def_id as usize].focus_punch_state == 0
            {
                self.state.sides[def_side].pokemon[def_id as usize].flinched = true;
            }
        }
    }

    pub(super) fn apply_direct_damage(
        &mut self,
        side: usize,
        mut dmg: u16,
        source: &str,
        crit: bool,
        effectiveness: i8,
    ) -> u16 {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return 0;
        };
        // Exact Showdown `focusband.onDamage`: fires on `battle.damage(...)`, NOT `battle.directDamage(...)`
        // (`strugglerecoil`, `selfdestruct`, `finalgambit`, `destinybond`, `perishsong`, `curse_self`,
        // `substitute`, `shedtail`, `bellydrum`, `clangoroussoul`, `steelbeam`, `disguise`).
        if dmg > 0
            && !self.state.sides[side].pokemon[mon_id as usize].fainted
            && !matches!(
                source,
                "strugglerecoil"
                    | "selfdestruct"
                    | "memento"
                    | "healingwish"
                    | "lunardance"
                    | "finalgambit"
                    | "destinybond"
                    | "perishsong"
                    | "curse_self"
                    | "substitute"
                    | "shedtail"
                    | "bellydrum"
                    | "clangoroussoul"
                    | "disguise"
            )
        {
            let is_fband = self.eff_item_rule(&self.state.sides[side].pokemon[mon_id as usize])
                == ItemRule::FocusBand;
            if is_fband {
                let proc_band = self.rng.chance(1, 10);
                let hp_now = self.state.sides[side].pokemon[mon_id as usize].hp;
                if proc_band && dmg >= hp_now && source == "move" {
                    dmg = hp_now.saturating_sub(1);
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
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
            if actual > 0
                && !matches!(
                    source,
                    "strugglerecoil"
                        | "bellydrum"
                        | "clangoroussoul"
                        | "curse_self"
                        | "filletaway"
                        | "shedtail"
                )
            {
                mon.hurt_this_turn = true;
            }
            let died = mon.hp == 0;
            if died {
                mon.fainted = true;
                mon.is_active = false;
                // Keep boosts/status intact during `selfdestruct` so `compute_damage` reads pre-faint stats!
                if source != "selfdestruct" {
                    mon.boosts = [0; 7];
                    mon.status = Status::None;
                    mon.status_turns = 0;
                }
            }
            (actual, mon.hp, mon.max_hp, died)
        };
        self.emit_damage(side, mon_id, hp, max_hp, source, crit, effectiveness);
        if died {
            if source != "move" {
                let died_cloud_nine = matches!(
                    self.eff_ability_rule(&self.state.sides[side].pokemon[mon_id as usize]),
                    AbilityRule::CloudNine | AbilityRule::AirLock
                );
                if died_cloud_nine {
                    // Exact Showdown `abilities.js:553`: `Cloud Nine` / `Air Lock` `onEnd` fires on faint!
                    self.each_event_update_pre_faint();
                }
            }
            self.state.last_fainted_side = Some(side as u8);
            self.state.sides[side].total_fainted =
                self.state.sides[side].total_fainted.saturating_add(1);
            // Trapper fainting releases trapped foe (Mean Look / Block / Spirit Shackle / Jaw Lock / partiallytrapped / Lock-On / Syrup Bomb / Octolock)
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
                self.emit_public(|_| PkAIEvent::Volatile {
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
            // Revert Transform and non-permanent battle formes (Aegislash-Blade, Castform-*, Morpeko-Hangry, Cramorant-*) on faint!
            let faint_replace = {
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                let was_illusion = m.illusion_mon_id.take().is_some();
                let sp_before = if was_illusion {
                    Some(self.dex.species[m.species_idx].id.clone())
                } else {
                    None
                };
                let max_hp_val = m.max_hp;
                self.state.sides[side].revert_transform(mon_id);
                let m = &mut self.state.sides[side].pokemon[mon_id as usize];
                if m.species_idx != m.base_species_idx {
                    let base_idx = m.base_species_idx;
                    let sp = &self.dex.species[base_idx];
                    let new_stats =
                        self.config
                            .compute_stats(sp.base_stats, m.sp, m.ivs, m.nature, m.level);
                    m.species_idx = base_idx;
                    m.types = sp.types;
                    m.has_second_type = sp.has_second_type;
                    m.stats[1..6].copy_from_slice(&new_stats[1..6]);
                    m.base_stats[1..6].copy_from_slice(&new_stats[1..6]);
                }
                sp_before.map(|sp_id| (sp_id, max_hp_val))
            };
            // Exact Showdown: Illusion reveals (`|replace|`) immediately before `|faint|`!
            if let Some((sp_id, max_hp_val)) = faint_replace {
                self.emit_public(|_| PkAIEvent::Replace {
                    side: pk_side(side),
                    slot: Slot::A,
                    true_mon_id: pk_mon(mon_id),
                    species: sp_id,
                    hp_num: 0,
                    hp_den: max_hp_val,
                    status: None,
                });
            }
            self.emit_public(|_| PkAIEvent::Faint {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
            });
        }
        actual
    }

    pub(super) fn heal_mon(&mut self, side: usize, amt: u16, source: &str) {
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return;
        };
        let (hp, max_hp, healed) = {
            let mon = &mut self.state.sides[side].pokemon[mon_id as usize];
            if mon.fainted || mon.hp >= mon.max_hp || mon.heal_block_turns > 0 {
                return;
            }
            let before = mon.hp;
            mon.hp = (mon.hp + amt).min(mon.max_hp);
            (mon.hp, mon.max_hp, mon.hp > before)
        };
        if healed {
            self.emit_heal(side, mon_id, hp, max_hp, source);
        }
    }

    pub(super) fn try_inflict_status(&mut self, side: usize, st: Status, source: &str) -> bool {
        if st == Status::None {
            return false;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return false;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted || mon.status != Status::None {
            return false;
        }
        if self.state.field.terrain == Terrain::Misty && self.is_grounded(mon) {
            return false;
        }
        if st == Status::Slp
            && ((self.state.field.terrain == Terrain::Electric && self.is_grounded(mon))
                || (0..2).any(|s| {
                    self.state.sides[s]
                        .active_mon(0)
                        .is_some_and(|am| !am.fainted && am.uproar_turns > 0)
                }))
        {
            return false;
        }
        // Safeguard blocks foe-inflicted statuses (including Toxic Spikes; not self orbs, not Yawn expiration, bypassed by Infiltrator)
        if self.state.sides[side].safeguard > 0
            && !matches!(source, "flameorb" | "toxicorb" | "rest" | "yawn")
        {
            let opp_infiltrator = self.state.sides[1 - side]
                .active_mon(0)
                .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "infiltrator");
            if !opp_infiltrator {
                return false;
            }
        }
        let ab = self.eff_ability_rule(mon);
        if ab == AbilityRule::PurifyingSalt {
            return false;
        }
        // Shields Down (Minior-Meteor is immune to status conditions)
        if ab == AbilityRule::ShieldsDown
            && !mon.transformed
            && self.dex.species[mon.species_idx].id == "miniormeteor"
        {
            return false;
        }
        // Flower Veil (protects Grass-type holder/allies from foe-inflicted status, not Yawn/self)
        if ab == AbilityRule::FlowerVeil
            && mon.has_type(TypeId::Grass)
            && !matches!(source, "flameorb" | "toxicorb" | "rest" | "yawn")
        {
            return false;
        }
        let eff_weather = self.effective_weather();
        if ab == AbilityRule::LeafGuard && eff_weather == Weather::Sun {
            return false;
        }
        let opp_corrosion = self.state.sides[1 - side]
            .active_mon(0)
            .is_some_and(|p| !p.fainted && p.ability_id(&self.dex) == "corrosion")
            && source != "toxicspikes"
            && source != "toxicorb";
        match st {
            Status::Brn
                if mon.has_type(TypeId::Fire)
                    || matches!(
                        ab,
                        AbilityRule::WaterVeil
                            | AbilityRule::ThermalExchange
                            | AbilityRule::WaterBubble
                    ) =>
            {
                return false
            }
            Status::Par if mon.has_type(TypeId::Electric) => return false,
            Status::Par if ab == AbilityRule::Limber => {
                // Limber is public only for a direct status move, never a secondary roll.
                if self
                    .dex
                    .move_idx(source)
                    .is_some_and(|idx| self.dex.moves[idx].status.as_deref() == Some("par"))
                {
                    self.reveal_current_ability(side, mon_id);
                }
                return false;
            }
            Status::Psn | Status::Tox
                if ((!opp_corrosion
                    && (mon.has_type(TypeId::Poison) || mon.has_type(TypeId::Steel)))
                    || ab == AbilityRule::Immunity) =>
            {
                return false
            }
            Status::Frz
                if mon.has_type(TypeId::Ice)
                    || ab == AbilityRule::MagmaArmor
                    || eff_weather == Weather::Sun =>
            {
                return false
            }
            Status::Slp
                if matches!(
                    ab,
                    AbilityRule::Insomnia | AbilityRule::VitalSpirit | AbilityRule::SweetVeil
                ) =>
            {
                if source != "secondary" && source != "effectspore" {
                    self.reveal_current_ability(side, mon_id);
                }
                return false;
            }
            _ => {}
        }

        let turns = match st {
            Status::Slp => self.config.roll_sleep_turns(&mut self.rng),
            Status::Frz => self.config.initial_freeze_turns(),
            _ => 0,
        };

        {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            m.status = st;
            m.status_turns = turns;
            m.toxic_counter = 0;
        }
        self.emit_status(side, mon_id, st, source);
        // Synchronize reflects foe-inflicted Brn / Par / Psn / Tox back to foe!
        // Exact Showdown `synchronize.onAfterSetStatus`: announces `|-activate|...|ability: Synchronize`
        // BEFORE trying to status the opponent (even if opponent is type-immune, e.g. Electric vs Par)!
        if ab == AbilityRule::Synchronize
            && matches!(st, Status::Brn | Status::Par | Status::Psn | Status::Tox)
            && !matches!(
                source,
                "toxicspikes" | "toxicorb" | "flameorb" | "synchronize"
            )
        {
            let opp_alive_unstatused = self.state.sides[1 - side]
                .active_mon(0)
                .is_some_and(|om| !om.fainted && om.status == Status::None);
            if opp_alive_unstatused {
                self.emit_public(|_| PkAIEvent::RevealAbility {
                    side: pk_side(side),
                    slot: Slot::A,
                    mon_id: pk_mon(mon_id),
                    ability: "synchronize".to_string(),
                });
                self.try_inflict_status(1 - side, st, "synchronize");
            }
        }
        self.check_status_berries(side);
        true
    }

    pub(super) fn item_is_removable(&self, mon: &PokemonState) -> bool {
        if mon.item_consumed {
            return false;
        }
        let Some(item_idx) = mon.item_idx else {
            return false;
        };
        let item = &self.dex.items[item_idx];
        !(item.is_mega_stone && self.dex.is_own_mega_stone(mon.base_species_idx, item_idx))
    }

    pub(super) fn apply_stat_boost(
        &mut self,
        side: usize,
        stat_idx: usize,
        delta: i8,
        from_foe: bool,
    ) -> bool {
        self.apply_stat_boost_ex(side, stat_idx, delta, from_foe, false)
    }

    pub(super) fn apply_stat_boost_ex(
        &mut self,
        side: usize,
        stat_idx: usize,
        mut delta: i8,
        from_foe: bool,
        is_secondary: bool,
    ) -> bool {
        if delta == 0 || stat_idx >= 7 {
            return false;
        }
        let Some(mon_id) = self.state.sides[side].active[0] else {
            return false;
        };
        let mon = &self.state.sides[side].pokemon[mon_id as usize];
        if mon.fainted {
            return false;
        }
        let ab = self.eff_ability_rule(mon);
        if ab == AbilityRule::Simple {
            delta = delta.saturating_mul(2);
        }
        if ab == AbilityRule::Contrary {
            delta = -delta;
        }
        if from_foe && delta < 0 {
            let opp_mb = self.state.sides[1 - side].active_mon(0).is_some_and(|om| {
                !om.fainted
                    && matches!(
                        self.eff_ability_rule(om),
                        AbilityRule::MoldBreaker | AbilityRule::Teravolt | AbilityRule::Turboblaze
                    )
            });
            let ab_blocks = ab == AbilityRule::FullMetalBody
                || (!opp_mb
                    && (matches!(ab, AbilityRule::ClearBody | AbilityRule::WhiteSmoke)
                        || (ab == AbilityRule::HyperCutter && stat_idx == 0)
                        || (ab == AbilityRule::BigPecks && stat_idx == 1)
                        || (matches!(ab, AbilityRule::KeenEye | AbilityRule::Illuminate)
                            && stat_idx == 5)
                        || (ab == AbilityRule::FlowerVeil && mon.has_type(TypeId::Grass))));
            if ab_blocks {
                // Exact Showdown `if (effect.secondaries) return;`: secondary stat drops
                // (`Rock Tomb`, `Bulldoze`, `Icy Wind`, etc.) do NOT announce Clear Body / White Smoke / etc.
                if !is_secondary {
                    self.reveal_current_ability(side, mon_id);
                }
                return false;
            }
            if self.eff_item_rule(mon) == ItemRule::ClearAmulet {
                if !is_secondary {
                    self.emit_public(|_| PkAIEvent::RevealItem {
                        side: pk_side(side),
                        slot: Slot::A,
                        mon_id: pk_mon(mon_id),
                        item: "clearamulet".to_string(),
                        state: ItemState::Held,
                    });
                }
                return false;
            }
            if !opp_mb && ab == AbilityRule::MirrorArmor && mon.boosts[stat_idx] > -6 {
                self.reveal_current_ability(side, mon_id);
                // Reflect negative stat drop back to foe (cannot re-trigger Mirror Armor)
                let opp = 1 - side;
                if let Some(oid) = self.state.sides[opp].active[0] {
                    if !self.state.sides[opp].pokemon[oid as usize].fainted
                        && self.state.sides[opp].pokemon[oid as usize].ability_id(&self.dex)
                            != "mirrorarmor"
                    {
                        self.apply_stat_boost(opp, stat_idx, delta, true);
                    }
                }
                return false;
            }
        }
        let actual = {
            let m = &mut self.state.sides[side].pokemon[mon_id as usize];
            let old = m.boosts[stat_idx];
            let new_val = (old + delta).clamp(-6, 6);
            m.boosts[stat_idx] = new_val;
            let diff = new_val - old;
            if diff > 0 {
                m.stats_raised_this_turn = true;
            } else if diff < 0 {
                m.stats_lowered_this_turn = true;
            }
            diff
        };
        if actual != 0 {
            self.emit_public(|_| PkAIEvent::Boost {
                side: pk_side(side),
                slot: Slot::A,
                mon_id: pk_mon(mon_id),
                stat: pk_stat(stat_idx),
                delta: BoostStage::clamped(actual),
                source: None,
            });
            if from_foe && actual < 0 {
                if ab == AbilityRule::Defiant {
                    self.reveal_current_ability(side, mon_id);
                    self.apply_stat_boost(side, 0, 2, false);
                } else if ab == AbilityRule::Competitive {
                    self.reveal_current_ability(side, mon_id);
                    self.apply_stat_boost(side, 2, 2, false);
                }
            }
            // Mirror Herb & Opportunist (`onFoeAfterBoost` — records foe's positive boosts)
            if actual > 0 {
                let opp = 1 - side;
                if let Some(oid) = self.state.sides[opp].active[0] {
                    let omon = &self.state.sides[opp].pokemon[oid as usize];
                    if !omon.fainted {
                        let has_mherb = self.eff_item_rule(omon) == ItemRule::MirrorHerb;
                        let has_opp = omon.ability_id(&self.dex) == "opportunist";
                        let om = &mut self.state.sides[opp].pokemon[oid as usize];
                        if has_mherb {
                            om.mirror_herb_boosts[stat_idx] =
                                om.mirror_herb_boosts[stat_idx].saturating_add(actual);
                            om.mirror_herb_ready = true;
                        }
                        if has_opp {
                            om.opportunist_boosts[stat_idx] =
                                om.opportunist_boosts[stat_idx].saturating_add(actual);
                            om.opportunist_ready = true;
                        }
                    }
                }
            }
            return true;
        }
        false
    }

    /// Resolve a delayed `Future Sight` (`futuremove` slotCondition `onEnd`, Residual Order 3).
    pub(super) fn resolve_future_sight(
        &mut self,
        target_side: usize,
        src_side: usize,
        src_mon: u8,
    ) {
        let Some(target_id) = self.state.sides[target_side].active[0] else {
            return;
        };
        if self.state.sides[target_side].pokemon[target_id as usize].fainted
            || (src_side == target_side && target_id == src_mon)
        {
            return;
        }
        let Some(fs_idx) = self.dex.move_idx("futuresight") else {
            return;
        };
        let dex = std::sync::Arc::clone(&self.dex);
        let mut mv = ActiveMove::new(&dex.moves[fs_idx]);
        mv.future_move = true;
        let src = self.state.sides[src_side].pokemon[src_mon as usize];
        let src_ab = if !src.is_active || src.gastro_acid {
            ""
        } else {
            src.ability_id(&self.dex)
        };
        if src_ab == "normalize" {
            mv.move_type = TypeId::Normal;
        }

        // Step 0: semi-invulnerability check (`trySpreadMoveHit` step 0)
        let src_no_guard = src.is_active && !src.fainted && src_ab == "noguard";
        let def_mon_ref = &self.state.sides[target_side].pokemon[target_id as usize];
        let def_no_guard =
            !def_mon_ref.fainted && self.eff_ability_rule(def_mon_ref) == AbilityRule::NoGuard;
        let invuln_blocked = def_mon_ref.semi_invuln != crate::state::SemiInvuln::None
            && !src_no_guard
            && !def_no_guard;
        if invuln_blocked {
            return;
        }

        // Step 2: type immunity (`Dark` immune to Psychic Future Sight; `Ghost` immune if Normalized unless Scrappy/Mind's Eye)
        let eff_opt = {
            let def = &self.state.sides[target_side].pokemon[target_id as usize];
            let mut eff = self
                .dex
                .type_effectiveness(mv.move_type, def.types, def.has_second_type);
            if let Some(at) = def.added_type {
                match (
                    eff,
                    self.dex.type_effectiveness(mv.move_type, [at, at], false),
                ) {
                    (Some(a), Some(b)) => eff = Some(a + b),
                    _ => eff = None,
                }
            }
            if eff.is_none()
                && matches!(mv.move_type, TypeId::Normal | TypeId::Fighting)
                && matches!(src_ab, "scrappy" | "mindseye")
            {
                eff = Some(0);
            }
            eff
        };
        if eff_opt.is_none() {
            self.emit_public(|_| PkAIEvent::Immune {
                side: pk_side(target_side),
                slot: Slot::A,
                mon_id: pk_mon(target_id),
                reason: "type".to_string(),
                move_id: Some("futuresight".to_string()),
                attacker: None,
            });
            return;
        }

        // Step 4: accuracy check (100% base; respects boosts, Bright Powder, Sand Veil, Snow Cloak, Gravity, Glaive Rush)
        let def_mon = self.state.sides[target_side].pokemon[target_id as usize];
        let always_hit = src_no_guard || def_no_guard || def_mon.glaive_rush;
        if !always_hit {
            let mut acc = 100u32;
            let ignore_eva = matches!(src_ab, "keeneye" | "illuminate" | "mindseye");
            let eva_stage = if ignore_eva && def_mon.boosts[6] > 0 {
                0
            } else {
                def_mon.boosts[6]
            };
            let stage = (src.boosts[5] - eva_stage).clamp(-6, 6);
            if stage > 0 {
                acc = acc * (3 + stage as u32) / 3;
            } else if stage < 0 {
                acc = acc * 3 / (3 + (-stage) as u32);
            }
            let mut acc_mod: u32 = 4096;
            if self.state.field.gravity > 0 {
                acc_mod = chain_mod(acc_mod, 6840);
            }
            if src_ab == "compoundeyes" {
                acc_mod = chain_mod(acc_mod, 5325);
            }
            if self.eff_item_rule(&src) == ItemRule::WideLens {
                acc_mod = chain_mod(acc_mod, 4505);
            }
            if self.eff_item_rule(&def_mon) == ItemRule::BrightPowder {
                acc_mod = chain_mod(acc_mod, 3686);
            }
            let mold_breaker = matches!(src_ab, "moldbreaker" | "teravolt" | "turboblaze");
            if !mold_breaker {
                let def_ab_acc = def_mon.ability_id(&self.dex);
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
            if !self.rng.chance(acc, 100) {
                return;
            }
        }

        let target_hp_before = self.state.sides[target_side].pokemon[target_id as usize].hp;
        let (dmg, is_crit, eff) = self.compute_damage_from_mon(
            Some(&src),
            src_side,
            target_side,
            &mv,
            false,
            false,
            false,
            false,
            0,
            false,
        );
        let (actual, hit_sub) = self.apply_hit_damage_from(
            Some(&src),
            src_side,
            src_mon,
            target_side,
            dmg,
            &mv,
            is_crit,
            eff,
        );
        if !hit_sub && actual > 0 {
            self.apply_damaging_hit_triggers(
                &dex,
                src_side,
                target_side,
                &mv,
                eff,
                actual,
                is_crit,
            );
        }
        self.each_event_update_pre_faint();
        self.each_event_update();
        if !self.state.sides[target_side].pokemon[target_id as usize].fainted {
            if actual > 0
                && self.eff_ability_rule(&self.state.sides[target_side].pokemon[target_id as usize])
                    == AbilityRule::Berserk
            {
                let m = &self.state.sides[target_side].pokemon[target_id as usize];
                if m.hp * 2 <= m.max_hp && target_hp_before * 2 > m.max_hp {
                    if m.boosts[2] < 6 {
                        self.emit_public(|_| PkAIEvent::RevealAbility {
                            side: pk_side(target_side),
                            slot: Slot::A,
                            mon_id: pk_mon(target_id),
                            ability: "berserk".to_string(),
                        });
                    }
                    self.apply_stat_boost(target_side, 2, 1, false);
                }
            }
            self.check_hp_berries(target_side);
            if actual > 0 {
                self.check_emergency_exit(target_side, target_hp_before);
            }
        }
        // Life Orb recoil ONLY if `source` is still active and alive (`futuremove.onEnd`)!
        if self.state.sides[src_side].active[0] == Some(src_mon) {
            let sm = &self.state.sides[src_side].pokemon[src_mon as usize];
            if !sm.fainted
                && self.eff_item_rule(sm) == ItemRule::LifeOrb
                && self.eff_ability_rule(sm) != AbilityRule::MagicGuard
            {
                let lo_dmg = (sm.max_hp / 10).max(1);
                self.apply_direct_damage(src_side, lo_dmg, "lifeorb", false, 0);
            }
        }
    }
}
