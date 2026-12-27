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

use crate::dex::Dex;
use crate::engine::BattleEngine;
use crate::physics::{compute_move_physics_with_opp, visible_speed_bounds, MOVE_PHYSICS_DIM};
use crate::pkai::{BATTLE_ACTION_DIM, PREVIEW_ACTION_DIM};
use crate::state::{Status, Terrain, Weather};
use crate::tracker::{
    TrackedMon, TrackedMove, TrackedSide, Tracker, EVENT_FEAT_DIM, EVENT_HISTORY_LEN, EVENT_ID_DIM,
};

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

#[allow(clippy::too_many_arguments)]
#[inline]
fn encode_mon_into(
    mon: &TrackedMon,
    dex: &Dex,
    current_turn: u16,
    tailwind: bool,
    weather: Weather,
    terrain: Terrain,
    f: &mut [f32],
    ids: &mut [i32],
) {
    f.fill(0.0);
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
    ids[0] = sp_id;
    ids[1] = ab_id;
    ids[2] = it_id;
    ids[3] = last_mv_id;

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
}

#[inline]
fn encode_global_with_opp(tracker: &Tracker, opp_side: &TrackedSide) -> [f32; GLOBAL_DIM] {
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

    for (s, sd) in [&tracker.sides[0], opp_side].into_iter().enumerate() {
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
fn encode_move_slot_into(tm: &TrackedMove, dex: &Dex, dst: &mut [f32]) -> i32 {
    let Some(midx) = tm.move_idx else {
        dst.fill(0.0);
        return 0;
    };
    let md = &dex.moves[midx];
    dst.copy_from_slice(&md.encoded_feat);
    dst[1] = if tm.max_pp > 0 {
        tm.pp as f32 / tm.max_pp as f32
    } else {
        0.0
    };
    md.idx as i32
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn encode_side_into(
    side: &TrackedSide,
    side_idx: usize,
    dex: &Dex,
    turn: u16,
    weather: Weather,
    terrain: Terrain,
    mon_entities: &mut [f32],
    mon_ids: &mut [i32],
    move_entities: &mut [f32],
    move_ids: &mut [i32],
) {
    let tw = side.tailwind > 0;
    for (m, mon) in side.mons.iter().enumerate() {
        let mon_slot = side_idx * 6 + m;
        let ent_base = mon_slot * MON_FEAT_DIM;
        let id_base = mon_slot * MON_ID_DIM;
        encode_mon_into(
            mon,
            dex,
            turn,
            tw,
            weather,
            terrain,
            &mut mon_entities[ent_base..ent_base + MON_FEAT_DIM],
            &mut mon_ids[id_base..id_base + MON_ID_DIM],
        );

        for (k, tm) in mon.moves.iter().enumerate() {
            let m_slot = mon_slot * 4 + k;
            let mv_base = m_slot * MOVE_FEAT_DIM;
            move_ids[m_slot] = encode_move_slot_into(
                tm,
                dex,
                &mut move_entities[mv_base..mv_base + MOVE_FEAT_DIM],
            );
        }
    }
}

#[inline]
fn encode_events_into(tracker: &Tracker, event_ids: &mut [i32], event_feats: &mut [f32]) {
    let n = tracker.event_len.min(EVENT_HISTORY_LEN);
    let head = tracker.event_head;
    let cur_turn = tracker.turn;
    for k in 0..n {
        let slot = (head + k) & (EVENT_HISTORY_LEN - 1);
        let ids = tracker.event_ids[slot];
        let mut feats = tracker.event_feats[slot];
        feats[1] = if ids[0] > 0 {
            (cur_turn.saturating_sub(tracker.event_turns[slot]) as f32 / 10.0).min(1.0)
        } else {
            0.0
        };
        let id_base = k * EVENT_ID_DIM;
        event_ids[id_base..id_base + EVENT_ID_DIM].copy_from_slice(&ids);
        let ft_base = k * EVENT_FEAT_DIM;
        event_feats[ft_base..ft_base + EVENT_FEAT_DIM].copy_from_slice(&feats);
    }
    if n < EVENT_HISTORY_LEN {
        event_ids[n * EVENT_ID_DIM..].fill(0);
        event_feats[n * EVENT_FEAT_DIM..].fill(0.0);
    }
}

/// Write a tracker's encoded observation directly into flat output slices (zero intermediate copies).
pub fn encode_tracker_into(tracker: &Tracker, dex: &Dex, out: FlatObsMut<'_>) -> bool {
    encode_tracker_with_opp_into(tracker, None, dex, out)
}

fn encode_tracker_with_opp_into(
    tracker: &Tracker,
    opp_override: Option<&TrackedSide>,
    dex: &Dex,
    out: FlatObsMut<'_>,
) -> bool {
    let opp_side = opp_override.unwrap_or(&tracker.sides[1]);
    out.global
        .copy_from_slice(&encode_global_with_opp(tracker, opp_side));

    encode_side_into(
        &tracker.sides[0],
        0,
        dex,
        tracker.turn,
        tracker.weather,
        tracker.terrain,
        out.pokemon_entities,
        out.pokemon_ids,
        out.move_entities,
        out.move_ids,
    );
    encode_side_into(
        opp_side,
        1,
        dex,
        tracker.turn,
        tracker.weather,
        tracker.terrain,
        out.pokemon_entities,
        out.pokemon_ids,
        out.move_entities,
        out.move_ids,
    );

    let phys = compute_move_physics_with_opp(tracker, opp_side, dex);
    for (k, p) in phys.iter().enumerate() {
        let base = k * MOVE_PHYSICS_DIM;
        out.move_physics[base..base + MOVE_PHYSICS_DIM].copy_from_slice(p);
    }

    encode_events_into(tracker, out.event_ids, out.event_feats);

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
    encode_tracker_with_opp(tracker, None, dex)
}

fn encode_tracker_with_opp(
    tracker: &Tracker,
    opp_override: Option<&TrackedSide>,
    dex: &Dex,
) -> EncodedObs {
    let opp_side = opp_override.unwrap_or(&tracker.sides[1]);
    let global = encode_global_with_opp(tracker, opp_side);
    let mut pokemon_entities = [[[0.0f32; MON_FEAT_DIM]; 6]; 2];
    let mut pokemon_ids = [[[0i32; MON_ID_DIM]; 6]; 2];
    let mut move_entities = [[[[0.0f32; MOVE_FEAT_DIM]; 4]; 6]; 2];
    let mut move_ids = [[[0i32; 4]; 6]; 2];

    for (s, side) in [&tracker.sides[0], opp_side].into_iter().enumerate() {
        let tw = side.tailwind > 0;
        for (m, mon) in side.mons.iter().enumerate() {
            encode_mon_into(
                mon,
                dex,
                tracker.turn,
                tw,
                tracker.weather,
                tracker.terrain,
                &mut pokemon_entities[s][m],
                &mut pokemon_ids[s][m],
            );

            for (k, tm) in mon.moves.iter().enumerate() {
                move_ids[s][m][k] = encode_move_slot_into(tm, dex, &mut move_entities[s][m][k]);
            }
        }
    }

    let move_physics = compute_move_physics_with_opp(tracker, opp_side, dex);
    let mut event_ids = [[0i32; EVENT_ID_DIM]; EVENT_HISTORY_LEN];
    let mut event_feats = [[0.0f32; EVENT_FEAT_DIM]; EVENT_HISTORY_LEN];
    let n = tracker.event_len.min(EVENT_HISTORY_LEN);
    let head = tracker.event_head;
    let cur_turn = tracker.turn;
    for k in 0..n {
        let slot = (head + k) & (EVENT_HISTORY_LEN - 1);
        let ids = tracker.event_ids[slot];
        let mut feat = tracker.event_feats[slot];
        feat[1] = if ids[0] > 0 {
            (cur_turn.saturating_sub(tracker.event_turns[slot]) as f32 / 10.0).min(1.0)
        } else {
            0.0
        };
        event_ids[k] = ids;
        event_feats[k] = feat;
    }

    EncodedObs {
        global,
        pokemon_entities,
        pokemon_ids,
        move_entities,
        move_ids,
        move_physics,
        event_ids,
        event_feats,
        preview_mask: tracker.preview_mask,
        battle_mask: tracker.battle_mask,
        phase: tracker.phase as i32,
        needs_action: tracker.needs_action,
    }
}

/// Build the privileged opponent `TrackedSide` strictly on the stack (zero heap allocation,
/// avoiding cloning the full `Tracker` including `slot_requests` and event ring buffers).
fn build_privileged_opp_side(engine: &BattleEngine, side: usize) -> TrackedSide {
    let mut opp_tracked = engine.trackers[side].sides[1];
    let opp = 1 - side;
    let opp_side = &engine.state.sides[opp];
    opp_tracked.mega_used = opp_side.mega_used;
    opp_tracked.stealth_rock = opp_side.stealth_rock;
    opp_tracked.spikes = opp_side.spikes;
    opp_tracked.toxic_spikes = opp_side.toxic_spikes;
    opp_tracked.sticky_web = opp_side.sticky_web;
    opp_tracked.reflect = opp_side.reflect;
    opp_tracked.light_screen = opp_side.light_screen;
    opp_tracked.aurora_veil = opp_side.aurora_veil;
    opp_tracked.tailwind = opp_side.tailwind;
    opp_tracked.safeguard = opp_side.safeguard;
    opp_tracked.wish_turns = opp_side.wish_turns;
    opp_tracked.healing_wish = opp_side.healing_wish;
    opp_tracked.active_mon_id = opp_side.active[0];
    opp_tracked.active_mon_ids[0] = opp_side.active[0];

    for (i, p) in opp_side.pokemon.iter().take(6).enumerate() {
        let tm = &mut opp_tracked.mons[i];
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
            tm.moves[k].move_idx = Some(ms.index());
            tm.moves[k].pp = ms.pp;
            tm.moves[k].max_pp = ms.max_pp;
            tm.moves[k].revealed = true;
        }
    }
    opp_tracked
}

/// Write privileged omniscient observation directly into flat output slices.
pub fn encode_privileged_into(engine: &BattleEngine, side: usize, out: FlatObsMut<'_>) -> bool {
    let opp_side = build_privileged_opp_side(engine, side);
    encode_tracker_with_opp_into(&engine.trackers[side], Some(&opp_side), &engine.dex, out)
}

/// Encode BOTH CTS and privileged observations for viewer `side` in one pass, reusing all
/// CTS-identical tensors (`sides[0]`, event history, and action masks) via `copy_from_slice`.
pub fn encode_cts_and_priv_into(
    engine: &BattleEngine,
    side: usize,
    cts_out: FlatObsMut<'_>,
    priv_out: FlatObsMut<'_>,
) -> bool {
    let tracker = &engine.trackers[side];
    let dex = &engine.dex;

    let needs = encode_tracker_with_opp_into(
        tracker,
        None,
        dex,
        FlatObsMut {
            global: cts_out.global,
            pokemon_entities: cts_out.pokemon_entities,
            pokemon_ids: cts_out.pokemon_ids,
            move_entities: cts_out.move_entities,
            move_ids: cts_out.move_ids,
            move_physics: cts_out.move_physics,
            event_ids: cts_out.event_ids,
            event_feats: cts_out.event_feats,
            preview_mask: cts_out.preview_mask,
            battle_mask: cts_out.battle_mask,
        },
    );

    // Copy CTS-identical regions directly into `priv_out`
    let mon_e_half = 6 * MON_FEAT_DIM;
    let mon_i_half = 6 * MON_ID_DIM;
    let mov_e_half = 6 * 4 * MOVE_FEAT_DIM;
    let mov_i_half = 6 * 4;
    priv_out.pokemon_entities[..mon_e_half]
        .copy_from_slice(&cts_out.pokemon_entities[..mon_e_half]);
    priv_out.pokemon_ids[..mon_i_half].copy_from_slice(&cts_out.pokemon_ids[..mon_i_half]);
    priv_out.move_entities[..mov_e_half].copy_from_slice(&cts_out.move_entities[..mov_e_half]);
    priv_out.move_ids[..mov_i_half].copy_from_slice(&cts_out.move_ids[..mov_i_half]);
    priv_out.event_ids.copy_from_slice(cts_out.event_ids);
    priv_out.event_feats.copy_from_slice(cts_out.event_feats);
    priv_out.preview_mask.copy_from_slice(cts_out.preview_mask);
    priv_out.battle_mask.copy_from_slice(cts_out.battle_mask);

    // Encode only privileged opponent-dependent fields (`global`, `sides[1]`, `move_physics`)
    let opp_side = build_privileged_opp_side(engine, side);
    priv_out
        .global
        .copy_from_slice(&encode_global_with_opp(tracker, &opp_side));
    encode_side_into(
        &opp_side,
        1,
        dex,
        tracker.turn,
        tracker.weather,
        tracker.terrain,
        priv_out.pokemon_entities,
        priv_out.pokemon_ids,
        priv_out.move_entities,
        priv_out.move_ids,
    );
    let phys = compute_move_physics_with_opp(tracker, &opp_side, dex);
    for (k, p) in phys.iter().enumerate() {
        let base = k * MOVE_PHYSICS_DIM;
        priv_out.move_physics[base..base + MOVE_PHYSICS_DIM].copy_from_slice(p);
    }

    needs
}

/// Encode privileged omniscient state from viewer `side`'s perspective (for centralized critics
/// and CTS BeliefNet supervision — NEVER pass to a policy facing real opponents).
pub fn encode_privileged(engine: &BattleEngine, side: usize) -> EncodedObs {
    let opp_side = build_privileged_opp_side(engine, side);
    encode_tracker_with_opp(&engine.trackers[side], Some(&opp_side), &engine.dex)
}
