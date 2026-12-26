//! Fixed-shape, entity-centric observation encoder (`observe` vs `observe_privileged`).
//! Designed for Transformer / Set-Attention / Entity-Pointer networks in JAX.

use crate::dex::{Dex, MoveCategory};
use crate::engine::BattleEngine;
use crate::physics::{compute_move_physics, visible_speed_bounds, MOVE_PHYSICS_DIM};
use crate::pkai::{BATTLE_ACTION_DIM, PREVIEW_ACTION_DIM};
use crate::state::{Status, Terrain, Weather};
use crate::tracker::{TrackedMon, Tracker, EVENT_FEAT_DIM, EVENT_HISTORY_LEN};

pub const GLOBAL_DIM: usize = 44;
pub const MON_FEAT_DIM: usize = 49;
pub const MOVE_FEAT_DIM: usize = 12;

/// Static-shape encoded observation for one viewer (strictly zero hidden-info leakage).
#[derive(Clone, Debug)]
pub struct EncodedObs {
    pub global: [f32; GLOBAL_DIM],
    pub pokemon_entities: [[[f32; MON_FEAT_DIM]; 6]; 2],
    pub pokemon_ids: [[[i32; 3]; 6]; 2], // [species_idx, ability_idx, item_idx]
    pub move_entities: [[[[f32; MOVE_FEAT_DIM]; 4]; 6]; 2],
    pub move_ids: [[[i32; 4]; 6]; 2],
    pub move_physics: [[f32; MOVE_PHYSICS_DIM]; 4],
    pub event_history: [[f32; EVENT_FEAT_DIM]; EVENT_HISTORY_LEN],
    pub preview_mask: [bool; PREVIEW_ACTION_DIM],
    pub battle_mask: [bool; BATTLE_ACTION_DIM],
    pub phase: i32,
    pub needs_action: bool,
}

fn encode_mon(
    mon: &TrackedMon,
    dex: &Dex,
    tailwind: bool,
    weather: Weather,
    terrain: Terrain,
) -> ([f32; MON_FEAT_DIM], [i32; 3]) {
    let mut f = [0.0f32; MON_FEAT_DIM];
    let sp_id = mon
        .species_idx
        .map(|i| dex.species[i].idx as i32)
        .unwrap_or(0);
    let ab_id = mon
        .ability_idx
        .map(|i| dex.abilities[i].idx as i32)
        .unwrap_or(0);
    let it_id = if mon.item_consumed {
        0
    } else {
        mon.item_idx.map(|i| dex.items[i].idx as i32).unwrap_or(0)
    };

    f[0] = if mon.species_idx.is_some() { 1.0 } else { 0.0 }; // slot valid
    f[1] = if mon.is_active { 1.0 } else { 0.0 };
    f[2] = if mon.brought { 1.0 } else { 0.0 };
    f[3] = if mon.fainted { 1.0 } else { 0.0 };
    f[4] = if mon.revealed { 1.0 } else { 0.0 };
    f[5] = if mon.is_mega { 1.0 } else { 0.0 };
    f[6] = mon.hp_frac();
    f[7] = mon.level as f32 / 100.0;

    // Status one-hot (6) + status turns
    if mon.status != Status::None {
        let s_i = (mon.status as usize).saturating_sub(1);
        if s_i < 6 {
            f[8 + s_i] = 1.0;
        }
    }
    f[14] = (mon.status_turns as f32 / 4.0).min(1.0);

    // 7 stat boosts normalized to [-1, 1]
    for b in 0..7 {
        f[15 + b] = mon.boosts[b] as f32 / 6.0;
    }

    // Volatiles & tactical state
    f[22] = (mon.protect_counter as f32 / 3.0).min(1.0);
    f[23] = if mon.substitute { 1.0 } else { 0.0 };
    f[24] = (mon.taunt_turns as f32 / 3.0).min(1.0);
    f[25] = if mon.leech_seed { 1.0 } else { 0.0 };
    f[26] = if mon.flash_fire_boost { 1.0 } else { 0.0 };
    f[27] = if mon.item_consumed { 1.0 } else { 0.0 };

    // Base stats or exact stats (6) normalized by 250
    if let Some(st) = mon.known_stats {
        for i in 0..6 {
            f[28 + i] = st[i] as f32 / 250.0;
        }
    } else if let Some(sp_i) = mon.species_idx {
        for i in 0..6 {
            f[28 + i] = dex.species[sp_i].base_stats[i] as f32 / 250.0;
        }
    }

    // Visible speed bounds [min_spe, max_spe] normalized by 400
    let (spe_lo, spe_hi) = visible_speed_bounds(mon, dex, tailwind, weather, terrain);
    f[34] = (spe_lo / 400.0).min(2.0);
    f[35] = (spe_hi / 400.0).min(2.0);

    // Extended tactical volatiles [36..=48]
    f[36] = if mon.confusion { 1.0 } else { 0.0 };
    f[37] = if mon.encore { 1.0 } else { 0.0 };
    f[38] = if mon.disable { 1.0 } else { 0.0 };
    f[39] = if mon.throat_chop { 1.0 } else { 0.0 };
    f[40] = if mon.heal_block { 1.0 } else { 0.0 };
    f[41] = if mon.yawn { 1.0 } else { 0.0 };
    f[42] = (mon.perish_turns as f32 / 3.0).min(1.0);
    f[43] = if mon.cursed { 1.0 } else { 0.0 };
    f[44] = if mon.salt_cure { 1.0 } else { 0.0 };
    f[45] = if mon.partially_trapped { 1.0 } else { 0.0 };
    f[46] = if mon.focus_energy { 1.0 } else { 0.0 };
    f[47] = if mon.glaive_rush { 1.0 } else { 0.0 };
    f[48] = if mon.destiny_bond { 1.0 } else { 0.0 };

    (f, [sp_id, ab_id, it_id])
}

/// Encode from a player's `Tracker` (strictly visible information only).
pub fn encode_tracker(tracker: &Tracker, dex: &Dex) -> EncodedObs {
    let mut global = [0.0f32; GLOBAL_DIM];
    global[0] = (tracker.turn as f32 / 50.0).min(4.0);
    global[1 + (tracker.phase as usize).min(3)] = 1.0; // phase one-hot [1..=4]
    global[5] = if tracker.needs_action { 1.0 } else { 0.0 };
    global[6] = if tracker.can_mega { 1.0 } else { 0.0 };
    global[7] = if tracker.open_team_sheets { 1.0 } else { 0.0 };

    // Weather one-hot [8..=11] + turns [12]
    match tracker.weather {
        Weather::Sun => global[8] = 1.0,
        Weather::Rain => global[9] = 1.0,
        Weather::Sand => global[10] = 1.0,
        Weather::Snow => global[11] = 1.0,
        Weather::None => {}
    }
    global[12] = tracker.weather_turns as f32 / 8.0;

    // Terrain one-hot [13..=16] + turns [17]
    match tracker.terrain {
        Terrain::Electric => global[13] = 1.0,
        Terrain::Grassy => global[14] = 1.0,
        Terrain::Misty => global[15] = 1.0,
        Terrain::Psychic => global[16] = 1.0,
        Terrain::None => {}
    }
    global[17] = tracker.terrain_turns as f32 / 8.0;
    global[18] = tracker.trick_room as f32 / 5.0;
    global[19] = tracker.gravity as f32 / 5.0;

    // Own side conditions [20..=31] and opp side conditions [32..=43] (zero squashing!)
    for s in 0..2 {
        let base = 20 + s * 12;
        let sd = &tracker.sides[s];
        global[base] = if sd.mega_used { 1.0 } else { 0.0 };
        global[base + 1] = if sd.stealth_rock { 1.0 } else { 0.0 };
        global[base + 2] = sd.spikes as f32 / 3.0;
        global[base + 3] = sd.toxic_spikes as f32 / 2.0;
        global[base + 4] = if sd.sticky_web { 1.0 } else { 0.0 };
        global[base + 5] = (sd.reflect as f32 / 8.0).min(1.0);
        global[base + 6] = (sd.light_screen as f32 / 8.0).min(1.0);
        global[base + 7] = (sd.aurora_veil as f32 / 8.0).min(1.0);
        global[base + 8] = (sd.tailwind as f32 / 4.0).min(1.0);
        global[base + 9] = (sd.safeguard as f32 / 5.0).min(1.0);
        global[base + 10] = (sd.wish_turns as f32 / 2.0).min(1.0);
        global[base + 11] = if sd.healing_wish { 1.0 } else { 0.0 };
    }

    let mut pokemon_entities = [[[0.0f32; MON_FEAT_DIM]; 6]; 2];
    let mut pokemon_ids = [[[0i32; 3]; 6]; 2];
    let mut move_entities = [[[[0.0f32; MOVE_FEAT_DIM]; 4]; 6]; 2];
    let mut move_ids = [[[0i32; 4]; 6]; 2];

    for s in 0..2 {
        let tw = tracker.sides[s].tailwind > 0;
        for m in 0..6 {
            let mon = &tracker.sides[s].mons[m];
            let (mf, ids) = encode_mon(mon, dex, tw, tracker.weather, tracker.terrain);
            pokemon_entities[s][m] = mf;
            pokemon_ids[s][m] = ids;

            for k in 0..4 {
                let tm = &mon.moves[k];
                if let Some(midx) = tm.move_idx {
                    let md = &dex.moves[midx];
                    move_ids[s][m][k] = md.idx as i32;
                    let mut mv_f = [0.0f32; MOVE_FEAT_DIM];
                    mv_f[0] = 1.0; // known
                    mv_f[1] = if tm.max_pp > 0 {
                        tm.pp as f32 / tm.max_pp as f32
                    } else {
                        0.0
                    };
                    mv_f[2] = (md.base_power as f32 / 150.0).min(2.0);
                    mv_f[3] = if md.accuracy == 0 {
                        1.0
                    } else {
                        md.accuracy as f32 / 100.0
                    };
                    mv_f[4] = md.priority as f32 / 5.0;
                    mv_f[5] = if md.category == MoveCategory::Physical {
                        1.0
                    } else {
                        0.0
                    };
                    mv_f[6] = if md.category == MoveCategory::Special {
                        1.0
                    } else {
                        0.0
                    };
                    mv_f[7] = if md.category == MoveCategory::Status {
                        1.0
                    } else {
                        0.0
                    };
                    mv_f[8] = md.move_type as u8 as f32 / 18.0;
                    mv_f[9] = if md.self_switch { 1.0 } else { 0.0 };
                    mv_f[10] = if md.contact { 1.0 } else { 0.0 };
                    mv_f[11] = if md.protectable { 1.0 } else { 0.0 };
                    move_entities[s][m][k] = mv_f;
                }
            }
        }
    }

    let move_physics = compute_move_physics(tracker, dex);

    EncodedObs {
        global,
        pokemon_entities,
        pokemon_ids,
        move_entities,
        move_ids,
        move_physics,
        event_history: tracker.event_history,
        preview_mask: tracker.preview_mask,
        battle_mask: tracker.battle_mask,
        phase: tracker.phase as i32,
        needs_action: tracker.needs_action,
    }
}

/// Encode privileged omniscient state from viewer `side`'s perspective (for centralized critics
/// and CTS BeliefNet supervision — NEVER pass to a policy facing real opponents).
pub fn encode_privileged(engine: &BattleEngine, side: usize) -> EncodedObs {
    let mut priv_tracker = engine.trackers[side].clone();
    // Overwrite opponent side (`sides[1]`) with exact ground-truth engine state
    let opp = 1 - side;
    priv_tracker.sides[1].mega_used = engine.state.sides[opp].mega_used;
    priv_tracker.sides[1].stealth_rock = engine.state.sides[opp].stealth_rock;
    priv_tracker.sides[1].spikes = engine.state.sides[opp].spikes;
    priv_tracker.sides[1].toxic_spikes = engine.state.sides[opp].toxic_spikes;
    priv_tracker.sides[1].sticky_web = engine.state.sides[opp].sticky_web;
    priv_tracker.sides[1].reflect = engine.state.sides[opp].reflect;
    priv_tracker.sides[1].light_screen = engine.state.sides[opp].light_screen;
    priv_tracker.sides[1].aurora_veil = engine.state.sides[opp].aurora_veil;
    priv_tracker.sides[1].tailwind = engine.state.sides[opp].tailwind;
    priv_tracker.sides[1].safeguard = engine.state.sides[opp].safeguard;
    priv_tracker.sides[1].wish_turns = engine.state.sides[opp].wish_turns;
    priv_tracker.sides[1].healing_wish = engine.state.sides[opp].healing_wish;
    priv_tracker.sides[1].active_mon_id = engine.state.sides[opp].active[0];

    for (i, p) in engine.state.sides[opp].pokemon.iter().take(6).enumerate() {
        let tm = &mut priv_tracker.sides[1].mons[i];
        tm.species_idx = Some(p.species_idx);
        tm.species_id = engine.dex.species[p.species_idx].id.clone();
        tm.hp_num = p.hp;
        tm.hp_den = p.max_hp;
        tm.status = p.status;
        tm.status_turns = p.status_turns;
        tm.ability_idx = p.ability_idx;
        tm.ability_id = p.ability_id(&engine.dex).to_string();
        tm.item_idx = p.item_idx;
        tm.item_id = p.item_id(&engine.dex).to_string();
        tm.item_consumed = p.item_consumed;
        tm.known_stats = Some(p.stats);
        tm.known_sp = Some(p.sp);
        tm.boosts = p.boosts;
        tm.fainted = p.fainted;
        tm.brought = p.brought;
        tm.revealed = true;
        tm.is_active = p.is_active;
        tm.is_mega = p.is_mega;
        tm.protect_counter = p.protect_counter;
        tm.substitute = p.substitute_hp > 0;
        tm.taunt_turns = p.taunt_turns;
        tm.leech_seed = p.leech_seed;
        tm.flash_fire_boost = p.flash_fire_boost;
        tm.confusion = p.confusion_turns > 0;
        tm.encore = p.encore_turns > 0;
        tm.disable = p.disable_turns > 0;
        tm.throat_chop = p.throat_chop_turns > 0;
        tm.heal_block = p.heal_block_turns > 0;
        tm.yawn = p.yawn_turns > 0;
        tm.perish_turns = p.perish_turns.saturating_sub(1);
        tm.cursed = p.cursed;
        tm.salt_cure = p.salt_cure;
        tm.partially_trapped = p.partially_trapped_turns > 0;
        tm.focus_energy = p.focus_energy;
        tm.glaive_rush = p.glaive_rush;
        tm.destiny_bond = p.destiny_bond;
        tm.types_override = Some(p.types);
        tm.types_override_has_second = p.has_second_type;
        for (k, ms) in p.moves.iter().take(4).enumerate() {
            tm.moves[k].move_idx = Some(ms.move_idx);
            tm.moves[k].move_id = engine.dex.moves[ms.move_idx].id.clone();
            tm.moves[k].pp = ms.pp;
            tm.moves[k].max_pp = ms.max_pp;
            tm.moves[k].revealed = true;
        }
    }
    encode_tracker(&priv_tracker, &engine.dex)
}
