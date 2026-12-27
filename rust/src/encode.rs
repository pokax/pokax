//! Fixed-shape, entity-centric observation encoder (`OBS_SCHEMA_VERSION = 2`).
//! Designed for permutation-equivariant Transformer / Set-Attention / Entity-Pointer models.
//!
//! Key v2 semantics:
//! - `pokemon_entities`: dim `52`
//!   - `f[7]`: `stats_known` indicator (`1.0` when exact stats `f[28..34]` are known, else `0.0`)
//!   - `f[28..34]`: exact stats / 250.0 ONLY when `known_stats.is_some()` (zeros otherwise — no
//!     longer conflates own actual stats with opponent base stats)
//!   - `f[49]`: `turns_on_field / 5.0` (clamped to `1.0`, `0.0` when inactive)
//!   - `f[50]`: `active_move_actions / 4.0` (clamped to `1.0`, `0.0` when inactive)
//!   - `f[51]`: `consecutive_same_move / 4.0` (clamped to `1.0`, `0.0` when inactive)
//! - `pokemon_ids`: `[species_id, ability_id, item_id, last_move_id]` (dim `4`)
//! - `event_ids`: newest-first `(64, 4)` `i32` `[event_type, rel_side, mon_slot, move_id]`
//! - `event_feats`: newest-first `(64, 8)` `f32` `[event_turn/50, turn_age/10, hp_frac, hp_delta, status/6, effectiveness/2, flag_a, flag_b]`

use crate::dex::{Dex, MoveCategory};
use crate::engine::BattleEngine;
use crate::physics::{compute_move_physics, visible_speed_bounds, MOVE_PHYSICS_DIM};
use crate::pkai::{BATTLE_ACTION_DIM, PREVIEW_ACTION_DIM};
use crate::state::{Status, Terrain, Weather};
use crate::tracker::{TrackedMon, Tracker, EVENT_FEAT_DIM, EVENT_HISTORY_LEN, EVENT_ID_DIM};

pub const OBS_SCHEMA_VERSION: u32 = 2;

pub const GLOBAL_DIM: usize = 44;
pub const MON_FEAT_DIM: usize = 52;
pub const MON_ID_DIM: usize = 4;
pub const MOVE_FEAT_DIM: usize = 12;

pub const MON_ENTITIES_FLAT: usize = 2 * 6 * MON_FEAT_DIM;
pub const MON_IDS_FLAT: usize = 2 * 6 * MON_ID_DIM;
pub const MOVE_ENTITIES_FLAT: usize = 2 * 6 * 4 * MOVE_FEAT_DIM;
pub const MOVE_IDS_FLAT: usize = 2 * 6 * 4;
pub const MOVE_PHYSICS_FLAT: usize = 4 * MOVE_PHYSICS_DIM;
pub const EVENT_IDS_FLAT: usize = EVENT_HISTORY_LEN * EVENT_ID_DIM;
pub const EVENT_FEATS_FLAT: usize = EVENT_HISTORY_LEN * EVENT_FEAT_DIM;

/// Static-shape encoded observation for one viewer (strictly zero hidden-info leakage).
#[derive(Clone, Debug)]
pub struct EncodedObs {
    pub global: [f32; GLOBAL_DIM],
    pub pokemon_entities: [[[f32; MON_FEAT_DIM]; 6]; 2],
    pub pokemon_ids: [[[i32; MON_ID_DIM]; 6]; 2],
    pub move_entities: [[[[f32; MOVE_FEAT_DIM]; 4]; 6]; 2],
    pub move_ids: [[[i32; 4]; 6]; 2],
    pub move_physics: [[f32; MOVE_PHYSICS_DIM]; 4],
    pub event_ids: [[i32; EVENT_ID_DIM]; EVENT_HISTORY_LEN],
    pub event_feats: [[f32; EVENT_FEAT_DIM]; EVENT_HISTORY_LEN],
    pub preview_mask: [bool; PREVIEW_ACTION_DIM],
    pub battle_mask: [bool; BATTLE_ACTION_DIM],
    pub phase: i32,
    pub needs_action: bool,
}

/// Mutable flat slices for writing a single viewer's observation directly into a batched buffer.
pub struct FlatObsMut<'a> {
    pub global: &'a mut [f32],
    pub pokemon_entities: &'a mut [f32],
    pub pokemon_ids: &'a mut [i32],
    pub move_entities: &'a mut [f32],
    pub move_ids: &'a mut [i32],
    pub move_physics: &'a mut [f32],
    pub event_ids: &'a mut [i32],
    pub event_feats: &'a mut [f32],
    pub preview_mask: &'a mut [u8],
    pub battle_mask: &'a mut [u8],
}

#[inline]
fn encode_mon(
    mon: &TrackedMon,
    dex: &Dex,
    current_turn: u16,
    tailwind: bool,
    weather: Weather,
    terrain: Terrain,
) -> ([f32; MON_FEAT_DIM], [i32; MON_ID_DIM]) {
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
    let last_mv_id = if mon.is_active && !mon.fainted {
        mon.last_move_idx
            .map(|i| dex.moves[i].idx as i32)
            .unwrap_or(0)
    } else {
        0
    };

    f[0] = if mon.species_idx.is_some() { 1.0 } else { 0.0 }; // slot valid
    f[1] = if mon.is_active { 1.0 } else { 0.0 };
    f[2] = if mon.brought { 1.0 } else { 0.0 };
    f[3] = if mon.fainted { 1.0 } else { 0.0 };
    f[4] = if mon.revealed { 1.0 } else { 0.0 };
    f[5] = if mon.is_mega { 1.0 } else { 0.0 };
    f[6] = mon.hp_frac();
    f[7] = if mon.known_stats.is_some() { 1.0 } else { 0.0 }; // stats_known (replaces constant level/100)

    // Status one-hot (6) + status turns
    if mon.status != Status::None {
        let s_i = (mon.status as usize).saturating_sub(1);
        if s_i < 6 {
            f[8 + s_i] = 1.0;
        }
    }
    f[14] = (mon.status_turns as f32 / 4.0).min(1.0);

    // 7 stat boosts normalized to [-1, 1]
    for (b, &boost) in mon.boosts.iter().enumerate() {
        f[15 + b] = boost as f32 / 6.0;
    }

    // Volatiles & tactical state
    f[22] = (mon.protect_counter as f32 / 3.0).min(1.0);
    f[23] = if mon.substitute { 1.0 } else { 0.0 };
    f[24] = (mon.taunt_turns as f32 / 3.0).min(1.0);
    f[25] = if mon.leech_seed { 1.0 } else { 0.0 };
    f[26] = if mon.flash_fire_boost { 1.0 } else { 0.0 };
    f[27] = if mon.item_consumed { 1.0 } else { 0.0 };

    // Exact stats normalized by 250 ONLY when known (no base-stat conflation!)
    if let Some(st) = mon.known_stats {
        for (i, &v) in st.iter().enumerate() {
            f[28 + i] = v as f32 / 250.0;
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

    // Schema v2 active tempo & choice/Fake-Out tracking [49..=51]
    if mon.is_active {
        f[49] = (current_turn.saturating_sub(mon.switched_in_turn) as f32 / 5.0).min(1.0);
        f[50] = (mon.active_move_actions as f32 / 4.0).min(1.0);
        f[51] = (mon.consecutive_same_move as f32 / 4.0).min(1.0);
    }

    (f, [sp_id, ab_id, it_id, last_mv_id])
}

#[inline]
fn encode_global(tracker: &Tracker) -> [f32; GLOBAL_DIM] {
    let mut global = [0.0f32; GLOBAL_DIM];
    global[0] = (tracker.turn as f32 / 50.0).min(4.0);
    global[1 + (tracker.phase as usize).min(3)] = 1.0; // phase one-hot [1..=4]
    global[5] = if tracker.needs_action { 1.0 } else { 0.0 };
    global[6] = if tracker.can_mega { 1.0 } else { 0.0 };
    global[7] = if tracker.open_team_sheets { 1.0 } else { 0.0 };

    match tracker.weather {
        Weather::Sun => global[8] = 1.0,
        Weather::Rain => global[9] = 1.0,
        Weather::Sand => global[10] = 1.0,
        Weather::Snow => global[11] = 1.0,
        Weather::None => {}
    }
    global[12] = tracker.weather_turns as f32 / 8.0;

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

    for (s, sd) in tracker.sides.iter().enumerate() {
        let base = 20 + s * 12;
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
    global
}

#[inline]
fn encode_move_slot(tm: &crate::tracker::TrackedMove, dex: &Dex) -> ([f32; MOVE_FEAT_DIM], i32) {
    let Some(midx) = tm.move_idx else {
        return ([0.0f32; MOVE_FEAT_DIM], 0);
    };
    let md = &dex.moves[midx];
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
    (mv_f, md.idx as i32)
}

/// Write a tracker's encoded observation directly into flat output slices (zero intermediate copies).
pub fn encode_tracker_into(tracker: &Tracker, dex: &Dex, out: FlatObsMut<'_>) -> bool {
    out.global.copy_from_slice(&encode_global(tracker));

    for (s, side) in tracker.sides.iter().enumerate() {
        let tw = side.tailwind > 0;
        for (m, mon) in side.mons.iter().enumerate() {
            let mon_slot = s * 6 + m;
            let (mf, ids) =
                encode_mon(mon, dex, tracker.turn, tw, tracker.weather, tracker.terrain);
            let ent_base = mon_slot * MON_FEAT_DIM;
            out.pokemon_entities[ent_base..ent_base + MON_FEAT_DIM].copy_from_slice(&mf);
            let id_base = mon_slot * MON_ID_DIM;
            out.pokemon_ids[id_base..id_base + MON_ID_DIM].copy_from_slice(&ids);

            for (k, tm) in mon.moves.iter().enumerate() {
                let (mv_f, mv_id) = encode_move_slot(tm, dex);
                let m_slot = mon_slot * 4 + k;
                let mv_base = m_slot * MOVE_FEAT_DIM;
                out.move_entities[mv_base..mv_base + MOVE_FEAT_DIM].copy_from_slice(&mv_f);
                out.move_ids[m_slot] = mv_id;
            }
        }
    }

    let phys = compute_move_physics(tracker, dex);
    for (k, p) in phys.iter().enumerate() {
        let base = k * MOVE_PHYSICS_DIM;
        out.move_physics[base..base + MOVE_PHYSICS_DIM].copy_from_slice(p);
    }

    for k in 0..EVENT_HISTORY_LEN {
        let ids = tracker.event_ids[k];
        let mut feats = tracker.event_feats[k];
        feats[1] = if ids[0] > 0 {
            (tracker.turn.saturating_sub(tracker.event_turns[k]) as f32 / 10.0).min(1.0)
        } else {
            0.0
        };
        let id_base = k * EVENT_ID_DIM;
        out.event_ids[id_base..id_base + EVENT_ID_DIM].copy_from_slice(&ids);
        let ft_base = k * EVENT_FEAT_DIM;
        out.event_feats[ft_base..ft_base + EVENT_FEAT_DIM].copy_from_slice(&feats);
    }

    for (dst, &v) in out.preview_mask.iter_mut().zip(tracker.preview_mask.iter()) {
        *dst = u8::from(v);
    }
    for (dst, &v) in out.battle_mask.iter_mut().zip(tracker.battle_mask.iter()) {
        *dst = u8::from(v);
    }
    tracker.needs_action
}

/// Encode from a player's `Tracker` (strictly visible information only).
pub fn encode_tracker(tracker: &Tracker, dex: &Dex) -> EncodedObs {
    let global = encode_global(tracker);
    let mut pokemon_entities = [[[0.0f32; MON_FEAT_DIM]; 6]; 2];
    let mut pokemon_ids = [[[0i32; MON_ID_DIM]; 6]; 2];
    let mut move_entities = [[[[0.0f32; MOVE_FEAT_DIM]; 4]; 6]; 2];
    let mut move_ids = [[[0i32; 4]; 6]; 2];

    for (s, side) in tracker.sides.iter().enumerate() {
        let tw = side.tailwind > 0;
        for (m, mon) in side.mons.iter().enumerate() {
            let (mf, ids) =
                encode_mon(mon, dex, tracker.turn, tw, tracker.weather, tracker.terrain);
            pokemon_entities[s][m] = mf;
            pokemon_ids[s][m] = ids;

            for (k, tm) in mon.moves.iter().enumerate() {
                let (mv_f, mv_id) = encode_move_slot(tm, dex);
                move_entities[s][m][k] = mv_f;
                move_ids[s][m][k] = mv_id;
            }
        }
    }

    let move_physics = compute_move_physics(tracker, dex);
    let mut event_feats = tracker.event_feats;
    for (k, feat) in event_feats.iter_mut().enumerate() {
        feat[1] = if tracker.event_ids[k][0] > 0 {
            (tracker.turn.saturating_sub(tracker.event_turns[k]) as f32 / 10.0).min(1.0)
        } else {
            0.0
        };
    }

    EncodedObs {
        global,
        pokemon_entities,
        pokemon_ids,
        move_entities,
        move_ids,
        move_physics,
        event_ids: tracker.event_ids,
        event_feats,
        preview_mask: tracker.preview_mask,
        battle_mask: tracker.battle_mask,
        phase: tracker.phase as i32,
        needs_action: tracker.needs_action,
    }
}

fn build_privileged_tracker(engine: &BattleEngine, side: usize) -> Tracker {
    let mut priv_tracker = engine.trackers[side].clone();
    let opp = 1 - side;
    let opp_side = &engine.state.sides[opp];
    priv_tracker.sides[1].mega_used = opp_side.mega_used;
    priv_tracker.sides[1].stealth_rock = opp_side.stealth_rock;
    priv_tracker.sides[1].spikes = opp_side.spikes;
    priv_tracker.sides[1].toxic_spikes = opp_side.toxic_spikes;
    priv_tracker.sides[1].sticky_web = opp_side.sticky_web;
    priv_tracker.sides[1].reflect = opp_side.reflect;
    priv_tracker.sides[1].light_screen = opp_side.light_screen;
    priv_tracker.sides[1].aurora_veil = opp_side.aurora_veil;
    priv_tracker.sides[1].tailwind = opp_side.tailwind;
    priv_tracker.sides[1].safeguard = opp_side.safeguard;
    priv_tracker.sides[1].wish_turns = opp_side.wish_turns;
    priv_tracker.sides[1].healing_wish = opp_side.healing_wish;
    priv_tracker.sides[1].active_mon_id = opp_side.active[0];
    priv_tracker.sides[1].active_mon_ids[0] = opp_side.active[0];

    for (i, p) in opp_side.pokemon.iter().take(6).enumerate() {
        let tm = &mut priv_tracker.sides[1].mons[i];
        tm.species_idx = Some(p.species_idx);
        tm.hp_num = p.hp;
        tm.hp_den = p.max_hp;
        tm.status = p.status;
        tm.status_turns = p.status_turns;
        tm.ability_idx = p.ability_idx;
        tm.item_idx = p.item_idx;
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
        for (k, ms) in p.moves_slice().iter().enumerate() {
            tm.moves[k].move_idx = Some(ms.move_idx);
            tm.moves[k].pp = ms.pp;
            tm.moves[k].max_pp = ms.max_pp;
            tm.moves[k].revealed = true;
        }
    }
    priv_tracker
}

/// Write privileged omniscient observation directly into flat output slices.
pub fn encode_privileged_into(engine: &BattleEngine, side: usize, out: FlatObsMut<'_>) -> bool {
    let priv_tracker = build_privileged_tracker(engine, side);
    encode_tracker_into(&priv_tracker, &engine.dex, out)
}

/// Encode privileged omniscient state from viewer `side`'s perspective (for centralized critics
/// and CTS BeliefNet supervision — NEVER pass to a policy facing real opponents).
pub fn encode_privileged(engine: &BattleEngine, side: usize) -> EncodedObs {
    let priv_tracker = build_privileged_tracker(engine, side);
    encode_tracker(&priv_tracker, &engine.dex)
}
