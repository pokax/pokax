//! Fixed-shape, entity-centric observation encoder (`OBS_SCHEMA_VERSION = 3`).
//! Designed for permutation-equivariant Transformer / Set-Attention / Entity-Pointer models.
//!
//! Key v3 semantics:
//! - `move_entities`: dim `15` (orthogonalized PP epistemic state)
//!   - `dst[0]`: `move_revealed` (`1.0` when known, `0.0` when unrevealed)
//!   - `dst[1]`: `pp_ratio` (`cur / max` when PP is known, else `0.0`)
//!   - `dst[2..12]`: static move features (`base_power/150`, `acc`, `priority`, category one-hot, `type/18`, flags)
//!   - `dst[12]`: `pp_is_exact` (`1.0` iff `PpKnowledge::Exact`)
//!   - `dst[13]`: `pp_is_upper_bound` (`1.0` iff `PpKnowledge::UpperBound`)
//!   - `dst[14]`: `pp_is_zero` (`1.0` iff known PP is depleted to `0`, cleanly separated from `Unknown`)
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
    PpKnowledge, TrackedMon, TrackedMove, TrackedSide, Tracker, EVENT_FEAT_DIM, EVENT_HISTORY_LEN,
    EVENT_ID_DIM,
};

pub const OBS_SCHEMA_VERSION: u32 = 3;

pub const GLOBAL_DIM: usize = 44;
pub const MON_FEAT_DIM: usize = 52;
pub const MON_ID_DIM: usize = 4;
pub const MOVE_FEAT_DIM: usize = 15;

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
    dst[..12].copy_from_slice(&md.encoded_feat);
    dst[1] = tm.pp_state.ratio();
    dst[12] = if tm.pp_state.is_exact() { 1.0 } else { 0.0 };
    dst[13] = if tm.pp_state.is_upper_bound() {
        1.0
    } else {
        0.0
    };
    dst[14] = if tm.pp_state.is_depleted() { 1.0 } else { 0.0 };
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
            tm.moves[k].pp_state = PpKnowledge::Exact {
                cur: ms.pp,
                max: ms.max_pp,
            };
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

/// Orthogonal bitmask controlling which legal upper-layer information channels are enabled.
/// Allows simulating restricted information regimes and running clean feature ablations
/// without duplicating `Tracker` or breaking observation tensor shapes.
pub mod obs_mask {
    pub const GLOBAL_FIELD: u32 = 1 << 0;
    pub const OWN_EXACT_STATS: u32 = 1 << 1;
    pub const ENTITY_IDENTITY: u32 = 1 << 2;
    pub const TACTICAL_VOLATILES: u32 = 1 << 3;
    pub const MOVE_CATALOG: u32 = 1 << 4;
    pub const OWN_PP: u32 = 1 << 5;
    pub const OPP_PP: u32 = 1 << 6;
    pub const SPEED_BOUNDS: u32 = 1 << 7;
    pub const DAMAGE_PHYSICS: u32 = 1 << 8;
    pub const EVENT_HISTORY: u32 = 1 << 9;

    pub const ALL: u32 = (1 << 10) - 1;
    pub const PROTOCOL_ONLY: u32 = ALL & !(OPP_PP | SPEED_BOUNDS | DAMAGE_PHYSICS);
    pub const NO_DAMAGE_PRED: u32 = ALL & !DAMAGE_PHYSICS;
    pub const NO_SPEED_PRED: u32 = ALL & !SPEED_BOUNDS;
    pub const NO_PHYSICS: u32 = ALL & !(SPEED_BOUNDS | DAMAGE_PHYSICS);

    pub fn enabled_channel_names(mask: u32) -> Vec<&'static str> {
        const TABLE: &[(u32, &str)] = &[
            (GLOBAL_FIELD, "global_field"),
            (OWN_EXACT_STATS, "own_exact_stats"),
            (ENTITY_IDENTITY, "entity_identity"),
            (TACTICAL_VOLATILES, "tactical_volatiles"),
            (MOVE_CATALOG, "move_catalog"),
            (OWN_PP, "own_pp"),
            (OPP_PP, "opp_pp"),
            (SPEED_BOUNDS, "speed_bounds"),
            (DAMAGE_PHYSICS, "damage_physics"),
            (EVENT_HISTORY, "event_history"),
        ];
        TABLE
            .iter()
            .filter_map(|&(bit, name)| ((mask & bit) != 0).then_some(name))
            .collect()
    }
}

/// Apply an `obs_mask` bitmask in-place to an `EncodedObs`, zeroing only disabled channels
/// while preserving `phase`, `needs_action`, `preview_mask`, and `battle_mask`.
pub fn apply_obs_mask(obs: &mut EncodedObs, mask: u32) {
    if (mask & obs_mask::ALL) == obs_mask::ALL {
        return;
    }
    if (mask & obs_mask::GLOBAL_FIELD) == 0 {
        obs.global[8..GLOBAL_DIM].fill(0.0);
    }
    if (mask & obs_mask::OWN_EXACT_STATS) == 0 {
        for mon in &mut obs.pokemon_entities[0] {
            mon[7] = 0.0;
            mon[28..34].fill(0.0);
        }
    }
    if (mask & obs_mask::ENTITY_IDENTITY) == 0 {
        obs.pokemon_ids = [[[0i32; MON_ID_DIM]; 6]; 2];
        for side in &mut obs.pokemon_entities {
            for mon in side {
                mon[0..7].fill(0.0);
                mon[8..22].fill(0.0);
                mon[27] = 0.0;
            }
        }
    }
    if (mask & obs_mask::TACTICAL_VOLATILES) == 0 {
        for side in &mut obs.pokemon_entities {
            for mon in side {
                mon[22..27].fill(0.0);
                mon[36..MON_FEAT_DIM].fill(0.0);
            }
        }
    }
    if (mask & obs_mask::MOVE_CATALOG) == 0 {
        obs.move_ids = [[[0i32; 4]; 6]; 2];
        for side in &mut obs.move_entities {
            for mon in side {
                for mv in mon {
                    mv[0] = 0.0;
                    mv[2..12].fill(0.0);
                }
            }
        }
    }
    if (mask & obs_mask::OWN_PP) == 0 {
        for mon in &mut obs.move_entities[0] {
            for mv in mon {
                mv[1] = 0.0;
                mv[12..MOVE_FEAT_DIM].fill(0.0);
            }
        }
    }
    if (mask & obs_mask::OPP_PP) == 0 {
        for mon in &mut obs.move_entities[1] {
            for mv in mon {
                mv[1] = 0.0;
                mv[12..MOVE_FEAT_DIM].fill(0.0);
            }
        }
    }
    if (mask & obs_mask::SPEED_BOUNDS) == 0 {
        for side in &mut obs.pokemon_entities {
            for mon in side {
                mon[34] = 0.0;
                mon[35] = 0.0;
            }
        }
        for slot in &mut obs.move_physics {
            slot[10] = 0.0;
            slot[11] = 0.0;
        }
    }
    if (mask & obs_mask::DAMAGE_PHYSICS) == 0 {
        for slot in &mut obs.move_physics {
            slot[0..10].fill(0.0);
        }
    }
    if (mask & obs_mask::EVENT_HISTORY) == 0 {
        obs.event_ids = [[0i32; EVENT_ID_DIM]; EVENT_HISTORY_LEN];
        obs.event_feats = [[0.0f32; EVENT_FEAT_DIM]; EVENT_HISTORY_LEN];
    }
}

/// Encode from a player's `Tracker` with an explicit `obs_mask` channel filter.
pub fn encode_tracker_masked(tracker: &Tracker, dex: &Dex, mask: u32) -> EncodedObs {
    let mut obs = encode_tracker_with_opp(tracker, None, dex);
    apply_obs_mask(&mut obs, mask);
    obs
}

fn weather_name(w: Weather) -> &'static str {
    match w {
        Weather::None => "none",
        Weather::Sun => "sun",
        Weather::Rain => "rain",
        Weather::Sand => "sand",
        Weather::Snow => "snow",
    }
}

fn terrain_name(t: Terrain) -> &'static str {
    match t {
        Terrain::None => "none",
        Terrain::Electric => "electric",
        Terrain::Grassy => "grassy",
        Terrain::Misty => "misty",
        Terrain::Psychic => "psychic",
    }
}

fn status_name(s: Status) -> &'static str {
    match s {
        Status::None => "none",
        Status::Brn => "brn",
        Status::Par => "par",
        Status::Slp => "slp",
        Status::Frz => "frz",
        Status::Psn => "psn",
        Status::Tox => "tox",
    }
}

/// Build a structured JSON snapshot of all legally visible / derivable upper-layer channels,
/// gated by `obs_mask` so callers can simulate restricted information regimes consistently
/// across both tensor (`encode_tracker_masked`) and semantic dict/JSON consumers.
pub fn build_upper_layer_snapshot_json(tracker: &Tracker, dex: &Dex, mask: u32) -> String {
    use serde_json::{json, Value};

    let has = |bit: u32| (mask & bit) != 0;

    let global_field = if has(obs_mask::GLOBAL_FIELD) {
        let side_cond = |sd: &TrackedSide| {
            json!({
                "mega_used": sd.mega_used,
                "stealth_rock": sd.stealth_rock,
                "spikes": sd.spikes,
                "toxic_spikes": sd.toxic_spikes,
                "sticky_web": sd.sticky_web,
                "reflect": sd.reflect,
                "light_screen": sd.light_screen,
                "aurora_veil": sd.aurora_veil,
                "tailwind": sd.tailwind,
                "safeguard": sd.safeguard,
                "wish_turns": sd.wish_turns,
                "healing_wish": sd.healing_wish,
            })
        };
        json!({
            "weather": weather_name(tracker.weather),
            "weather_turns": tracker.weather_turns,
            "terrain": terrain_name(tracker.terrain),
            "terrain_turns": tracker.terrain_turns,
            "trick_room": tracker.trick_room,
            "gravity": tracker.gravity,
            "own_side": side_cond(&tracker.sides[0]),
            "opp_side": side_cond(&tracker.sides[1]),
        })
    } else {
        Value::Null
    };

    let build_team = |rel_side: usize| -> Vec<Value> {
        let sd = &tracker.sides[rel_side];
        let is_own = rel_side == 0;
        let show_pp = if is_own {
            has(obs_mask::OWN_PP)
        } else {
            has(obs_mask::OPP_PP)
        };
        let mut mons = Vec::new();
        for mon in sd.mons.iter().take(sd.team_len.min(6)) {
            let identity = if has(obs_mask::ENTITY_IDENTITY) {
                json!({
                    "species": mon.species_idx.map(|i| dex.species[i].id.as_str()),
                    "level": mon.level,
                    "is_active": mon.is_active,
                    "brought": mon.brought,
                    "fainted": mon.fainted,
                    "revealed": mon.revealed,
                    "is_mega": mon.is_mega,
                    "hp_num": mon.hp_num,
                    "hp_den": mon.hp_den,
                    "hp_frac": mon.hp_frac(),
                    "status": status_name(mon.status),
                    "status_turns": mon.status_turns,
                    "boosts": mon.boosts,
                    "ability": mon.ability_idx.map(|i| dex.abilities[i].id.as_str()),
                    "item": if mon.item_consumed { None } else { mon.item_idx.map(|i| dex.items[i].id.as_str()) },
                    "item_consumed": mon.item_consumed,
                    "last_move": mon.last_move_idx.map(|i| dex.moves[i].id.as_str()),
                })
            } else {
                Value::Null
            };

            let exact_stats = if is_own && has(obs_mask::OWN_EXACT_STATS) {
                json!({
                    "stats": mon.known_stats,
                    "sp": mon.known_sp,
                })
            } else {
                Value::Null
            };

            let volatiles = if has(obs_mask::TACTICAL_VOLATILES) {
                json!({
                    "protect_counter": mon.protect_counter,
                    "substitute": mon.substitute,
                    "taunt_turns": mon.taunt_turns,
                    "leech_seed": mon.leech_seed,
                    "flash_fire_boost": mon.flash_fire_boost,
                    "confusion": mon.confusion,
                    "encore": mon.encore,
                    "disable": mon.disable,
                    "throat_chop": mon.throat_chop,
                    "heal_block": mon.heal_block,
                    "yawn": mon.yawn,
                    "perish_turns": mon.perish_turns,
                    "cursed": mon.cursed,
                    "salt_cure": mon.salt_cure,
                    "partially_trapped": mon.partially_trapped,
                    "focus_energy": mon.focus_energy,
                    "glaive_rush": mon.glaive_rush,
                    "destiny_bond": mon.destiny_bond,
                    "turns_on_field": if mon.is_active { tracker.turn.saturating_sub(mon.switched_in_turn) } else { 0 },
                    "active_move_actions": mon.active_move_actions,
                    "consecutive_same_move": mon.consecutive_same_move,
                })
            } else {
                Value::Null
            };

            let speed_bounds = if has(obs_mask::SPEED_BOUNDS) {
                let (lo, hi) = visible_speed_bounds(
                    mon,
                    dex,
                    sd.tailwind > 0,
                    tracker.weather,
                    tracker.terrain,
                );
                json!([lo, hi])
            } else {
                Value::Null
            };

            let moves = if has(obs_mask::MOVE_CATALOG) || show_pp {
                let mut mlist = Vec::new();
                for (slot, tm) in mon.moves.iter().enumerate() {
                    let Some(midx) = tm.move_idx else {
                        continue;
                    };
                    let pp = if show_pp {
                        match tm.pp_state {
                            PpKnowledge::Unknown => {
                                json!({"kind": "unknown", "cur": null, "max": null})
                            }
                            PpKnowledge::Exact { cur, max } => {
                                json!({"kind": "exact", "cur": cur, "max": max})
                            }
                            PpKnowledge::UpperBound { max_remaining, max } => {
                                json!({"kind": "upper_bound", "cur": max_remaining, "max": max})
                            }
                        }
                    } else {
                        Value::Null
                    };
                    let move_id = if has(obs_mask::MOVE_CATALOG) {
                        json!(dex.moves[midx].id.as_str())
                    } else {
                        Value::Null
                    };
                    mlist.push(json!({
                        "slot": slot,
                        "move_id": move_id,
                        "pp": pp,
                    }));
                }
                json!(mlist)
            } else {
                Value::Null
            };

            mons.push(json!({
                "mon_id": mon.mon_id,
                "identity": identity,
                "exact_stats": exact_stats,
                "volatiles": volatiles,
                "speed_bounds": speed_bounds,
                "moves": moves,
            }));
        }
        mons
    };

    let opp_brought_count = tracker.sides[1]
        .mons
        .iter()
        .take(tracker.sides[1].team_len.min(6))
        .filter(|m| m.brought)
        .count();
    let opp_unrevealed_bring_slots =
        (tracker.bring_size as usize).saturating_sub(opp_brought_count);

    let phys = if has(obs_mask::SPEED_BOUNDS) || has(obs_mask::DAMAGE_PHYSICS) {
        Some(compute_move_physics_with_opp(
            tracker,
            &tracker.sides[1],
            dex,
        ))
    } else {
        None
    };

    let speed_matchup = if has(obs_mask::SPEED_BOUNDS) {
        let own_bounds = tracker.sides[0].active_mon_id.map(|id| {
            visible_speed_bounds(
                &tracker.sides[0].mons[id as usize],
                dex,
                tracker.sides[0].tailwind > 0,
                tracker.weather,
                tracker.terrain,
            )
        });
        let opp_bounds = tracker.sides[1].active_mon_id.map(|id| {
            visible_speed_bounds(
                &tracker.sides[1].mons[id as usize],
                dex,
                tracker.sides[1].tailwind > 0,
                tracker.weather,
                tracker.terrain,
            )
        });
        let (guaranteed_outspeed, can_outspeed) = phys
            .as_ref()
            .and_then(|p| {
                tracker.sides[0].active_mon_id.and_then(|id| {
                    tracker.sides[0].mons[id as usize]
                        .moves
                        .iter()
                        .position(|m| m.move_idx.is_some())
                        .map(|slot| (p[slot][10] > 0.5, p[slot][11] > 0.5))
                })
            })
            .unwrap_or((false, false));
        json!({
            "trick_room": tracker.trick_room > 0,
            "own_speed_bounds": own_bounds.map(|(lo, hi)| [lo, hi]),
            "opp_speed_bounds": opp_bounds.map(|(lo, hi)| [lo, hi]),
            "guaranteed_outspeed": guaranteed_outspeed,
            "can_outspeed": can_outspeed,
        })
    } else {
        Value::Null
    };

    let damage_physics = if has(obs_mask::DAMAGE_PHYSICS) {
        let mut entries = Vec::new();
        if let (Some(p), Some(me_id)) = (phys.as_ref(), tracker.sides[0].active_mon_id) {
            let me = &tracker.sides[0].mons[me_id as usize];
            for (slot, tm) in me.moves.iter().enumerate() {
                let Some(midx) = tm.move_idx else {
                    continue;
                };
                let row = p[slot];
                entries.push(json!({
                    "slot": slot,
                    "move_id": dex.moves[midx].id.as_str(),
                    "type_eff_norm": row[0],
                    "is_stab": row[1] > 0.5,
                    "min_dmg_frac": row[2],
                    "max_dmg_frac": row[3],
                    "ko_prob": row[4],
                    "accuracy": row[5],
                    "priority_norm": row[6],
                }));
            }
        }
        json!(entries)
    } else {
        Value::Null
    };

    let event_history = if has(obs_mask::EVENT_HISTORY) {
        let n = tracker.event_len.min(EVENT_HISTORY_LEN);
        let head = tracker.event_head;
        let cur_turn = tracker.turn;
        let mut evs = Vec::with_capacity(n);
        for k in 0..n {
            let slot = (head + k) & (EVENT_HISTORY_LEN - 1);
            let ids = tracker.event_ids[slot];
            let feats = tracker.event_feats[slot];
            evs.push(json!({
                "event_type": ids[0],
                "rel_side": ids[1],
                "mon_slot": ids[2],
                "move_idx": ids[3],
                "turn": tracker.event_turns[slot],
                "turn_age": cur_turn.saturating_sub(tracker.event_turns[slot]),
                "hp_frac": feats[2],
                "hp_delta": feats[3],
            }));
        }
        json!(evs)
    } else {
        Value::Null
    };

    let payload = json!({
        "meta": {
            "obs_schema_version": OBS_SCHEMA_VERSION,
            "turn": tracker.turn,
            "phase": tracker.phase as u8,
            "needs_action": tracker.needs_action,
            "can_mega": tracker.can_mega,
            "can_tera": tracker.can_tera,
            "trapped": tracker.trapped,
            "open_team_sheets": tracker.open_team_sheets,
            "bring_size": tracker.bring_size,
            "mask": mask,
            "enabled_channels": obs_mask::enabled_channel_names(mask),
        },
        "legal_actions": {
            "preview_legal_count": tracker.preview_mask.iter().filter(|&&b| b).count(),
            "battle_legal_count": tracker.battle_mask.iter().filter(|&&b| b).count(),
            "legal_switch_mask": tracker.legal_switch_mask,
            "legal_revive_mask": tracker.legal_revive_mask,
        },
        "global_field": global_field,
        "teams": {
            "own": build_team(0),
            "opp": build_team(1),
            "opp_unrevealed_bring_slots": if has(obs_mask::ENTITY_IDENTITY) { json!(opp_unrevealed_bring_slots) } else { Value::Null },
        },
        "speed_matchup": speed_matchup,
        "damage_physics": damage_physics,
        "event_history": event_history,
    });
    payload.to_string()
}

/// Encode privileged omniscient state from viewer `side`'s perspective (for centralized critics
/// and CTS BeliefNet supervision — NEVER pass to a policy facing real opponents).
pub fn encode_privileged(engine: &BattleEngine, side: usize) -> EncodedObs {
    let opp_side = build_privileged_opp_side(engine, side);
    encode_tracker_with_opp(&engine.trackers[side], Some(&opp_side), &engine.dex)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::pkai::{
        FormatShape, Gender, MonId, PkAIEvent, PreviewMon, RulesetSpec, Side, Slot, TargetRef,
        Viewer,
    };

    fn sample_tracker() -> (Dex, Tracker) {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("pokax/data/formats/gen9championsbssregmd.json");
        let raw = std::fs::read_to_string(&p).expect("read champions dex");
        let dex = Dex::from_json(&raw).expect("load dex");
        let mut t = Tracker::new(0);
        t.feed(
            &PkAIEvent::StartBattle {
                pkai_version: crate::pkai::PKAI_VERSION.to_string(),
                format_id: "gen9championsbssregmd".to_string(),
                game_type: FormatShape::SINGLES_63.game_type(),
                shape: FormatShape::SINGLES_63,
                open_team_sheets: false,
                ruleset: RulesetSpec::champions_reg_md(),
                viewer: Viewer::P1,
                seed: None,
            },
            &dex,
        );
        let mut p1 =
            PreviewMon::public(MonId::new(0).unwrap(), "corviknight", 50, Gender::default());
        p1.ability = Some("pressure".to_string());
        p1.stats = Some([205, 107, 125, 73, 105, 87]);
        p1.moves = Some(vec!["bravebird".to_string(), "roost".to_string()]);
        let p2 = PreviewMon::public(MonId::new(0).unwrap(), "clefable", 50, Gender::default());
        t.feed(
            &PkAIEvent::TeamPreview {
                teams: [vec![p1], vec![p2]],
            },
            &dex,
        );
        t.feed(
            &PkAIEvent::Switch {
                side: Side::P1,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                disguised_as: None,
                species: "corviknight".to_string(),
                hp_num: 205,
                hp_den: 205,
                status: None,
                reason: "switch".to_string(),
            },
            &dex,
        );
        t.feed(
            &PkAIEvent::Switch {
                side: Side::P2,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                disguised_as: None,
                species: "clefable".to_string(),
                hp_num: 100,
                hp_den: 100,
                status: None,
                reason: "switch".to_string(),
            },
            &dex,
        );
        t.feed(
            &PkAIEvent::Weather {
                weather: crate::pkai::Weather::Rain,
                source: "move".to_string(),
                duration: None,
            },
            &dex,
        );
        t.feed(
            &PkAIEvent::Move {
                side: Side::P2,
                slot: Slot::A,
                mon_id: MonId::new(0).unwrap(),
                move_id: "moonblast".to_string(),
                targets: vec![TargetRef {
                    side: Side::P1,
                    slot: Slot::A,
                }],
                spread: false,
                failed: false,
                free_pp: false,
            },
            &dex,
        );
        (dex, t)
    }

    #[test]
    fn obs_mask_all_matches_unmasked_and_channel_masks_isolate_cleanly() {
        let (dex, t) = sample_tracker();
        let base = encode_tracker(&t, &dex);
        let all = encode_tracker_masked(&t, &dex, obs_mask::ALL);
        assert_eq!(base.global, all.global);
        assert_eq!(base.pokemon_entities, all.pokemon_entities);
        assert_eq!(base.move_entities, all.move_entities);
        assert_eq!(base.move_physics, all.move_physics);
        assert_eq!(base.event_ids, all.event_ids);

        // Disable only DAMAGE_PHYSICS -> move_physics[..][0..10] zeroed, speed [10..12] preserved
        let no_dmg = encode_tracker_masked(&t, &dex, obs_mask::NO_DAMAGE_PRED);
        assert!(base.move_physics[0][2] > 0.0);
        assert_eq!(no_dmg.move_physics[0][0..10], [0.0; 10]);
        assert_eq!(no_dmg.move_physics[0][10..12], base.move_physics[0][10..12]);

        // Disable only SPEED_BOUNDS -> speed bounds zeroed, damage physics preserved
        let no_spe = encode_tracker_masked(&t, &dex, obs_mask::NO_SPEED_PRED);
        assert_eq!(no_spe.pokemon_entities[0][0][34..36], [0.0, 0.0]);
        assert_eq!(no_spe.move_physics[0][10..12], [0.0, 0.0]);
        assert_eq!(no_spe.move_physics[0][0..10], base.move_physics[0][0..10]);

        // Disable OPP_PP -> opponent PP cleared, own PP preserved
        let no_opp_pp = encode_tracker_masked(&t, &dex, obs_mask::ALL & !obs_mask::OPP_PP);
        assert!(base.move_entities[1][0][0][1] > 0.0);
        assert_eq!(no_opp_pp.move_entities[1][0][0][1], 0.0);
        assert_eq!(no_opp_pp.move_entities[1][0][0][12..15], [0.0; 3]);
        assert_eq!(
            no_opp_pp.move_entities[0][0][0],
            base.move_entities[0][0][0]
        );

        // Snapshot JSON respects PROTOCOL_ONLY mask
        let snap: serde_json::Value = serde_json::from_str(&build_upper_layer_snapshot_json(
            &t,
            &dex,
            obs_mask::PROTOCOL_ONLY,
        ))
        .expect("valid snapshot json");
        assert!(snap["damage_physics"].is_null());
        assert!(snap["speed_matchup"].is_null());
        assert!(snap["teams"]["opp"][0]["moves"][0]["pp"].is_null());
        assert!(!snap["teams"]["own"][0]["moves"][0]["pp"].is_null());
        assert_eq!(snap["global_field"]["weather"], "rain");
    }
}
