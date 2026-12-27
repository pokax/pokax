//! Analytical Physics Layer (inspired by Mahjax Sovereign-V6's Analytical Trinity).
//! Computes deterministic type matchups, Lv.50 damage bounds, KO probability estimates,
//! and speed-tier bounds STRICTLY from visible `Tracker` state (zero hidden-info leakage).

use crate::dex::{Dex, MoveCategory, TypeId};
use crate::state::{Status, Terrain, Weather};
use crate::tracker::{TrackedMon, Tracker};

pub const MOVE_PHYSICS_DIM: usize = 12;

#[inline]
pub fn stage_mult(stage: i8) -> f32 {
    let s = stage.clamp(-6, 6);
    if s >= 0 {
        (2.0 + s as f32) / 2.0
    } else {
        2.0 / (2.0 - s as f32)
    }
}

/// Compute visible `[min_spe, max_spe]` bounds for a tracked Pokémon under Lv.50 Champions SP rules.
pub fn visible_speed_bounds(
    mon: &TrackedMon,
    dex: &Dex,
    tailwind: bool,
    weather: Weather,
    terrain: Terrain,
) -> (f32, f32) {
    let (mut lo, mut hi) = if let Some(stats) = mon.known_stats {
        (stats[5] as f32, stats[5] as f32)
    } else if let Some(sp_i) = mon.species_idx {
        let base = dex.species[sp_i].base_stats[5] as f32;
        // Champions SP in [0, 32], nature in [0.9, 1.1]
        let min_s = ((base + 20.0) * 0.9).floor();
        let max_s = ((base + 32.0 + 20.0) * 1.1).floor();
        (min_s, max_s)
    } else {
        (40.0, 220.0)
    };

    let m = stage_mult(mon.boosts[4]);
    lo *= m;
    hi *= m;

    if mon.status == Status::Par {
        lo *= 0.5;
        hi *= 0.5;
    }
    if tailwind {
        lo *= 2.0;
        hi *= 2.0;
    }
    if !mon.item_consumed && mon.item_id(dex) == "choicescarf" {
        lo *= 1.5;
        hi *= 1.5;
    }
    if weather != Weather::None || terrain != Terrain::None {
        match mon.ability_id(dex) {
            "swiftswim" if weather == Weather::Rain => {
                lo *= 2.0;
                hi *= 2.0;
            }
            "chlorophyll" if weather == Weather::Sun => {
                lo *= 2.0;
                hi *= 2.0;
            }
            "sandrush" if weather == Weather::Sand => {
                lo *= 2.0;
                hi *= 2.0;
            }
            "slushrush" if weather == Weather::Snow => {
                lo *= 2.0;
                hi *= 2.0;
            }
            "surgesurfer" if terrain == Terrain::Electric => {
                lo *= 2.0;
                hi *= 2.0;
            }
            _ => {}
        }
    }
    (lo, hi)
}

/// Compute analytical physics features `[4, MOVE_PHYSICS_DIM]` for viewer's active mon's 4 moves
/// against an explicit opponent `TrackedSide` (allows zero-clone privileged encoding).
pub fn compute_move_physics_with_opp(
    tracker: &Tracker,
    opp_side: &crate::tracker::TrackedSide,
    dex: &Dex,
) -> [[f32; MOVE_PHYSICS_DIM]; 4] {
    let mut out = [[0.0f32; MOVE_PHYSICS_DIM]; 4];
    let (Some(me_id), Some(opp_id)) = (tracker.sides[0].active_mon_id, opp_side.active_mon_id)
    else {
        return out;
    };
    let me = &tracker.sides[0].mons[me_id as usize];
    let opp = &opp_side.mons[opp_id as usize];
    let (Some(me_sp_i), Some(opp_sp_i)) = (me.species_idx, opp.species_idx) else {
        return out;
    };
    let me_sp = &dex.species[me_sp_i];
    let opp_sp = &dex.species[opp_sp_i];

    let (my_spe_lo, my_spe_hi) = visible_speed_bounds(
        me,
        dex,
        tracker.sides[0].tailwind > 0,
        tracker.weather,
        tracker.terrain,
    );
    let (opp_spe_lo, opp_spe_hi) = visible_speed_bounds(
        opp,
        dex,
        opp_side.tailwind > 0,
        tracker.weather,
        tracker.terrain,
    );
    let trick_room = tracker.trick_room > 0;
    let outspeed_min = if trick_room {
        if my_spe_hi < opp_spe_lo {
            1.0
        } else {
            0.0
        }
    } else if my_spe_lo > opp_spe_hi {
        1.0
    } else {
        0.0
    };
    let outspeed_max = if trick_room {
        if my_spe_lo <= opp_spe_hi {
            1.0
        } else {
            0.0
        }
    } else if my_spe_hi >= opp_spe_lo {
        1.0
    } else {
        0.0
    };

    // Estimate opponent defensive stats (average SP if unknown, exact if OTS/privileged)
    let (opp_hp, opp_def, opp_spd) = if let Some(st) = opp.known_stats {
        (st[0] as f32, st[2] as f32, st[4] as f32)
    } else {
        let hp = opp_sp.base_stats[0] as f32 + 10.0 + 75.0;
        let def = opp_sp.base_stats[2] as f32 + 10.0 + 20.0;
        let spd = opp_sp.base_stats[4] as f32 + 10.0 + 20.0;
        (hp, def, spd)
    };
    let opp_cur_hp_frac = opp.hp_frac().max(0.01);

    let (me_types, me_has_second) = me.effective_types(dex);
    let (opp_types, opp_has_second) = opp.effective_types(dex);
    for (slot, out_slot) in out.iter_mut().enumerate() {
        let Some(m_idx) = me.moves[slot].move_idx else {
            continue;
        };
        let mv = &dex.moves[m_idx];
        let eff_exp = dex.type_effectiveness(mv.move_type, opp_types, opp_has_second);
        let eff_mult = match eff_exp {
            None => 0.0,
            Some(-4) => 0.0625,
            Some(-3) => 0.125,
            Some(-2) => 0.25,
            Some(-1) => 0.5,
            Some(0) => 1.0,
            Some(1) => 2.0,
            Some(2) => 4.0,
            Some(3) => 8.0,
            Some(4) => 16.0,
            Some(e) => 2.0f32.powi(e as i32),
        };
        let is_stab = mv.move_type == me_types[0] || (me_has_second && mv.move_type == me_types[1]);

        let acc = if mv.accuracy == 0 {
            1.0
        } else {
            mv.accuracy as f32 / 100.0
        };
        let prio_norm = mv.priority as f32 / 5.0;

        let (min_frac, max_frac, ko_prob) =
            if mv.category == MoveCategory::Status || mv.base_power == 0 || eff_mult == 0.0 {
                (0.0, 0.0, 0.0)
            } else {
                let is_phys = mv.category == MoveCategory::Physical;
                let atk_base = me
                    .known_stats
                    .map(|s| if is_phys { s[1] } else { s[3] } as f32)
                    .unwrap_or_else(|| {
                        (if is_phys {
                            me_sp.base_stats[1]
                        } else {
                            me_sp.base_stats[3]
                        }) as f32
                            + 20.0
                    });
                let mut atk = atk_base * stage_mult(me.boosts[if is_phys { 0 } else { 2 }]);
                let mut def = (if is_phys { opp_def } else { opp_spd })
                    * stage_mult(opp.boosts[if is_phys { 1 } else { 3 }]);
                let me_item = me.item_id(dex);
                if !me.item_consumed {
                    if is_phys && me_item == "choiceband" {
                        atk *= 1.5;
                    }
                    if !is_phys && me_item == "choicespecs" {
                        atk *= 1.5;
                    }
                }
                if !opp.item_consumed && !is_phys && opp.item_id(dex) == "assaultvest" {
                    def *= 1.5;
                }
                let base = (((2.0 * me.level as f32 / 5.0 + 2.0) * mv.base_power as f32 * atk
                    / def.max(1.0))
                    / 50.0)
                    + 2.0;
                let mut mult = eff_mult * if is_stab { 1.5 } else { 1.0 };
                if is_phys
                    && me.status == Status::Brn
                    && me.ability_id(dex) != "guts"
                    && mv.id != "facade"
                {
                    mult *= 0.5;
                }
                if !me.item_consumed && me_item == "lifeorb" {
                    mult *= 1.3;
                }
                if tracker.weather == Weather::Sun {
                    if mv.move_type == TypeId::Fire {
                        mult *= 1.5;
                    }
                    if mv.move_type == TypeId::Water {
                        mult *= 0.5;
                    }
                } else if tracker.weather == Weather::Rain {
                    if mv.move_type == TypeId::Water {
                        mult *= 1.5;
                    }
                    if mv.move_type == TypeId::Fire {
                        mult *= 0.5;
                    }
                }
                if is_phys && (opp_side.reflect > 0 || opp_side.aurora_veil > 0) {
                    mult *= 0.5;
                }
                if !is_phys && (opp_side.light_screen > 0 || opp_side.aurora_veil > 0) {
                    mult *= 0.5;
                }
                let min_d = (base * 0.85 * mult) / opp_hp.max(1.0);
                let max_d = (base * 1.00 * mult) / opp_hp.max(1.0);
                let ko = if min_d >= opp_cur_hp_frac {
                    1.0
                } else if max_d < opp_cur_hp_frac {
                    0.0
                } else {
                    ((max_d - opp_cur_hp_frac) / (max_d - min_d).max(1e-5)).clamp(0.0, 1.0)
                };
                (min_d.min(2.0), max_d.min(2.0), ko)
            };

        *out_slot = [
            match eff_exp {
                None => -3.0,
                Some(e) => e as f32,
            } / 2.0,
            if is_stab { 1.0 } else { 0.0 },
            min_frac,
            max_frac,
            ko_prob,
            acc,
            prio_norm,
            if mv.category == MoveCategory::Physical {
                1.0
            } else {
                0.0
            },
            if mv.category == MoveCategory::Special {
                1.0
            } else {
                0.0
            },
            if mv.category == MoveCategory::Status {
                1.0
            } else {
                0.0
            },
            outspeed_min,
            outspeed_max,
        ];
    }
    out
}

/// Compute analytical physics features `[4, MOVE_PHYSICS_DIM]` for viewer's active mon's 4 moves
/// against opponent's active mon using ONLY visible Tracker state.
#[inline]
pub fn compute_move_physics(tracker: &Tracker, dex: &Dex) -> [[f32; MOVE_PHYSICS_DIM]; 4] {
    compute_move_physics_with_opp(tracker, &tracker.sides[1], dex)
}
