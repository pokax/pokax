//! Rayon-parallelized static-shape batched simulator (`VecEngine`) for JAX RL training.
//!
//! - Uses `BattleEngine::new_headless_from_templates` (`EmitMode::Headless`) so rollouts keep
//!   bounded memory (zero accumulated `event_bufs`, zero spectator/omniscient event filtering).
//! - Precompiles `CompiledMonTemplate`s once and resets terminated battles in-place, reusing all
//!   `Vec` capacities with zero HashMap lookups or stat recomputations.
//! - Uses adaptive Rayon chunking (`with_min_len`) and fused `step_and_observe_both_slices` so each
//!   `BattleEngine` is stepped, auto-reset, and dual-encoded (CTS + privileged) while hot in L1 cache.

use rayon::prelude::*;
use std::sync::Arc;

use crate::dex::{Dex, TeamSet};
use crate::encode::{
    encode_cts_and_priv_into, encode_privileged_into, encode_tracker_into, FlatObsMut,
    EVENT_FEATS_FLAT, EVENT_IDS_FLAT, GLOBAL_DIM, MON_ENTITIES_FLAT, MON_IDS_FLAT,
    MOVE_ENTITIES_FLAT, MOVE_IDS_FLAT, MOVE_PHYSICS_FLAT,
};
use crate::engine::BattleEngine;
use crate::pkai::{Phase, BATTLE_ACTION_DIM, PREVIEW_ACTION_DIM};
use crate::rng::{Rng, DOMAIN_BATTLE_RNG, DOMAIN_TEAM_SAMPLE};
use crate::ruleset::{CompiledMonTemplate, RulesetConfig};

const STEP_MIN_LEN: usize = 4;
const OBS_MIN_LEN: usize = 8;

/// Borrowed mutable flat slices for zero-copy batched observation encoding (e.g. directly into
/// NumPy arrays via Python's buffer protocol).
pub struct BatchObsSlicesMut<'a> {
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
    pub phase: &'a mut [i32],
    pub needs_action: &'a mut [u8],
    pub rewards: &'a mut [f32],
    pub terminated: &'a mut [u8],
}

pub struct VecEngine {
    pub dex: Arc<Dex>,
    pub config: RulesetConfig,
    pub team_pool: Vec<Vec<TeamSet>>,
    pub compiled_team_pool: Vec<Vec<CompiledMonTemplate>>,
    pub engines: Vec<BattleEngine>,
    pub auto_reset: bool,
    root_seed: u64,
    /// Strictly monotonic per-environment episode counter `(root_seed, env_id, episode_id)`
    /// fed into ChaCha20 key derivation — provably cycle-free over $2^{64}$ episodes/env.
    env_episodes: Vec<u64>,
}

#[inline]
fn sample_episode_rngs(
    team_count: usize,
    root_seed: u64,
    env_id: usize,
    episode_counter: &mut u64,
) -> (usize, usize, Rng) {
    let ep = *episode_counter;
    *episode_counter = ep.wrapping_add(1);
    let mut team_rng = Rng::from_key(root_seed, env_id as u64, ep, DOMAIN_TEAM_SAMPLE);
    let battle_rng = Rng::from_key(root_seed, env_id as u64, ep, DOMAIN_BATTLE_RNG);
    let n = team_count as u32;
    (
        team_rng.random(n) as usize,
        team_rng.random(n) as usize,
        battle_rng,
    )
}

fn spawn_headless_battle(
    dex: &Arc<Dex>,
    config: &RulesetConfig,
    compiled_pool: &[Vec<CompiledMonTemplate>],
    root_seed: u64,
    env_id: usize,
    episode_counter: &mut u64,
) -> Result<BattleEngine, String> {
    let (i0, i1, battle_rng) =
        sample_episode_rngs(compiled_pool.len(), root_seed, env_id, episode_counter);
    BattleEngine::new_headless_from_templates(
        Arc::clone(dex),
        config.clone(),
        [compiled_pool[i0].as_slice(), compiled_pool[i1].as_slice()],
        battle_rng,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_single_env(
    eng: &mut BattleEngine,
    dex: &Dex,
    compiled_pool: &[Vec<CompiledMonTemplate>],
    auto_reset: bool,
    root_seed: u64,
    env_id: usize,
    ep_cnt: &mut u64,
    act: [usize; 2],
    rew_slot: &mut [f32; 2],
    term_slot: &mut u8,
) -> Result<(), String> {
    if eng.state.phase == Phase::Terminal {
        *rew_slot = [0.0, 0.0];
        *term_slot = 1;
        return Ok(());
    }
    eng.step_indices_with_dex(dex, act)?;
    let now_term = eng.state.phase == Phase::Terminal;
    *term_slot = u8::from(now_term);
    *rew_slot = if now_term {
        match eng.state.winner {
            Some(0) => [1.0, -1.0],
            Some(1) => [-1.0, 1.0],
            _ => [0.0, 0.0],
        }
    } else {
        [0.0, 0.0]
    };
    if now_term && auto_reset {
        let (i0, i1, battle_rng) =
            sample_episode_rngs(compiled_pool.len(), root_seed, env_id, ep_cnt);
        eng.reset_headless_in_place(
            dex,
            [compiled_pool[i0].as_slice(), compiled_pool[i1].as_slice()],
            battle_rng,
        )?;
    }
    Ok(())
}

#[inline]
fn check_batch_obs_lens(b: usize, label: &str, out: &BatchObsSlicesMut<'_>) -> Result<(), String> {
    let check_len = |name: &str, got: usize, expected: usize| -> Result<(), String> {
        if got != expected {
            return Err(format!(
                "{label}: buffer '{name}' len {got} != expected {expected}"
            ));
        }
        Ok(())
    };
    check_len("global", out.global.len(), b * 2 * GLOBAL_DIM)?;
    check_len(
        "pokemon_entities",
        out.pokemon_entities.len(),
        b * 2 * MON_ENTITIES_FLAT,
    )?;
    check_len("pokemon_ids", out.pokemon_ids.len(), b * 2 * MON_IDS_FLAT)?;
    check_len(
        "move_entities",
        out.move_entities.len(),
        b * 2 * MOVE_ENTITIES_FLAT,
    )?;
    check_len("move_ids", out.move_ids.len(), b * 2 * MOVE_IDS_FLAT)?;
    check_len(
        "move_physics",
        out.move_physics.len(),
        b * 2 * MOVE_PHYSICS_FLAT,
    )?;
    check_len("event_ids", out.event_ids.len(), b * 2 * EVENT_IDS_FLAT)?;
    check_len(
        "event_feats",
        out.event_feats.len(),
        b * 2 * EVENT_FEATS_FLAT,
    )?;
    check_len(
        "preview_mask",
        out.preview_mask.len(),
        b * 2 * PREVIEW_ACTION_DIM,
    )?;
    check_len(
        "battle_mask",
        out.battle_mask.len(),
        b * 2 * BATTLE_ACTION_DIM,
    )?;
    check_len("phase", out.phase.len(), b)?;
    check_len("needs_action", out.needs_action.len(), b * 2)?;
    check_len("rewards", out.rewards.len(), b * 2)?;
    check_len("terminated", out.terminated.len(), b)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn split_flat_pair<'a>(
    glb: &'a mut [f32],
    mon_e: &'a mut [f32],
    mon_i: &'a mut [i32],
    mov_e: &'a mut [f32],
    mov_i: &'a mut [i32],
    phys: &'a mut [f32],
    ev_ids: &'a mut [i32],
    ev_feats: &'a mut [f32],
    pmask: &'a mut [u8],
    bmask: &'a mut [u8],
) -> (FlatObsMut<'a>, FlatObsMut<'a>) {
    let (g0, g1) = glb.split_at_mut(GLOBAL_DIM);
    let (me0, me1) = mon_e.split_at_mut(MON_ENTITIES_FLAT);
    let (mi0, mi1) = mon_i.split_at_mut(MON_IDS_FLAT);
    let (ve0, ve1) = mov_e.split_at_mut(MOVE_ENTITIES_FLAT);
    let (vi0, vi1) = mov_i.split_at_mut(MOVE_IDS_FLAT);
    let (p0, p1) = phys.split_at_mut(MOVE_PHYSICS_FLAT);
    let (ei0, ei1) = ev_ids.split_at_mut(EVENT_IDS_FLAT);
    let (ef0, ef1) = ev_feats.split_at_mut(EVENT_FEATS_FLAT);
    let (pm0, pm1) = pmask.split_at_mut(PREVIEW_ACTION_DIM);
    let (bm0, bm1) = bmask.split_at_mut(BATTLE_ACTION_DIM);
    (
        FlatObsMut {
            global: g0,
            pokemon_entities: me0,
            pokemon_ids: mi0,
            move_entities: ve0,
            move_ids: vi0,
            move_physics: p0,
            event_ids: ei0,
            event_feats: ef0,
            preview_mask: pm0,
            battle_mask: bm0,
        },
        FlatObsMut {
            global: g1,
            pokemon_entities: me1,
            pokemon_ids: mi1,
            move_entities: ve1,
            move_ids: vi1,
            move_physics: p1,
            event_ids: ei1,
            event_feats: ef1,
            preview_mask: pm1,
            battle_mask: bm1,
        },
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_single_env_obs(
    eng: &BattleEngine,
    dex: &Dex,
    privileged: bool,
    prev_term: bool,
    last_r: [f32; 2],
    glb: &mut [f32],
    mon_e: &mut [f32],
    mon_i: &mut [i32],
    mov_e: &mut [f32],
    mov_i: &mut [i32],
    phys: &mut [f32],
    ev_ids: &mut [i32],
    ev_feats: &mut [f32],
    pmask: &mut [u8],
    bmask: &mut [u8],
    ph: &mut i32,
    needs: &mut [u8],
    rew: &mut [f32],
    term: &mut u8,
) {
    *ph = eng.state.phase as i32;
    *term = u8::from(prev_term || eng.state.phase == Phase::Terminal);
    rew[0] = last_r[0];
    rew[1] = last_r[1];
    let (flat0, flat1) = split_flat_pair(
        glb, mon_e, mon_i, mov_e, mov_i, phys, ev_ids, ev_feats, pmask, bmask,
    );
    if privileged {
        needs[0] = u8::from(encode_privileged_into(eng, 0, flat0));
        needs[1] = u8::from(encode_privileged_into(eng, 1, flat1));
    } else {
        needs[0] = u8::from(encode_tracker_into(&eng.trackers[0], dex, flat0));
        needs[1] = u8::from(encode_tracker_into(&eng.trackers[1], dex, flat1));
    }
}

/// SAFETY helper for encoding one env `i` into disjoint flat slices in `BatchObsSlicesMut`.
#[derive(Clone, Copy)]
struct RawBatchPtrs {
    global: *mut f32,
    pokemon_entities: *mut f32,
    pokemon_ids: *mut i32,
    move_entities: *mut f32,
    move_ids: *mut i32,
    move_physics: *mut f32,
    event_ids: *mut i32,
    event_feats: *mut f32,
    preview_mask: *mut u8,
    battle_mask: *mut u8,
    phase: *mut i32,
    needs_action: *mut u8,
    rewards: *mut f32,
    terminated: *mut u8,
}

// SAFETY: Every env index `i` writes exclusively to its own non-overlapping chunk `[i*stride..(i+1)*stride]`.
unsafe impl Send for RawBatchPtrs {}
unsafe impl Sync for RawBatchPtrs {}

impl RawBatchPtrs {
    fn from_slices(s: &mut BatchObsSlicesMut<'_>) -> Self {
        Self {
            global: s.global.as_mut_ptr(),
            pokemon_entities: s.pokemon_entities.as_mut_ptr(),
            pokemon_ids: s.pokemon_ids.as_mut_ptr(),
            move_entities: s.move_entities.as_mut_ptr(),
            move_ids: s.move_ids.as_mut_ptr(),
            move_physics: s.move_physics.as_mut_ptr(),
            event_ids: s.event_ids.as_mut_ptr(),
            event_feats: s.event_feats.as_mut_ptr(),
            preview_mask: s.preview_mask.as_mut_ptr(),
            battle_mask: s.battle_mask.as_mut_ptr(),
            phase: s.phase.as_mut_ptr(),
            needs_action: s.needs_action.as_mut_ptr(),
            rewards: s.rewards.as_mut_ptr(),
            terminated: s.terminated.as_mut_ptr(),
        }
    }

    #[inline]
    unsafe fn encode_env_pair(
        self,
        i: usize,
        prev_term: bool,
        last_r: [f32; 2],
        ph_val: i32,
        term_val: bool,
    ) -> (FlatObsMut<'static>, FlatObsMut<'static>, &'static mut [u8]) {
        // SAFETY: Caller verified lengths and exclusive access to env index `i`.
        unsafe {
            *self.phase.add(i) = ph_val;
            *self.terminated.add(i) = u8::from(prev_term || term_val);
            let rw = self.rewards.add(i * 2);
            *rw = last_r[0];
            *rw.add(1) = last_r[1];

            let glb =
                std::slice::from_raw_parts_mut(self.global.add(i * 2 * GLOBAL_DIM), 2 * GLOBAL_DIM);
            let mon_e = std::slice::from_raw_parts_mut(
                self.pokemon_entities.add(i * 2 * MON_ENTITIES_FLAT),
                2 * MON_ENTITIES_FLAT,
            );
            let mon_i = std::slice::from_raw_parts_mut(
                self.pokemon_ids.add(i * 2 * MON_IDS_FLAT),
                2 * MON_IDS_FLAT,
            );
            let mov_e = std::slice::from_raw_parts_mut(
                self.move_entities.add(i * 2 * MOVE_ENTITIES_FLAT),
                2 * MOVE_ENTITIES_FLAT,
            );
            let mov_i = std::slice::from_raw_parts_mut(
                self.move_ids.add(i * 2 * MOVE_IDS_FLAT),
                2 * MOVE_IDS_FLAT,
            );
            let phys = std::slice::from_raw_parts_mut(
                self.move_physics.add(i * 2 * MOVE_PHYSICS_FLAT),
                2 * MOVE_PHYSICS_FLAT,
            );
            let ev_ids = std::slice::from_raw_parts_mut(
                self.event_ids.add(i * 2 * EVENT_IDS_FLAT),
                2 * EVENT_IDS_FLAT,
            );
            let ev_feats = std::slice::from_raw_parts_mut(
                self.event_feats.add(i * 2 * EVENT_FEATS_FLAT),
                2 * EVENT_FEATS_FLAT,
            );
            let pmask = std::slice::from_raw_parts_mut(
                self.preview_mask.add(i * 2 * PREVIEW_ACTION_DIM),
                2 * PREVIEW_ACTION_DIM,
            );
            let bmask = std::slice::from_raw_parts_mut(
                self.battle_mask.add(i * 2 * BATTLE_ACTION_DIM),
                2 * BATTLE_ACTION_DIM,
            );
            let needs = std::slice::from_raw_parts_mut(self.needs_action.add(i * 2), 2);
            let (f0, f1) = split_flat_pair(
                glb, mon_e, mon_i, mov_e, mov_i, phys, ev_ids, ev_feats, pmask, bmask,
            );
            (f0, f1, needs)
        }
    }
}

impl VecEngine {
    pub fn new(
        dex: Arc<Dex>,
        config: RulesetConfig,
        team_pool_texts: &[String],
        num_envs: usize,
        seed: u64,
        auto_reset: bool,
    ) -> Result<Self, String> {
        if team_pool_texts.is_empty() {
            return Err("team_pool must not be empty".to_string());
        }
        let mut team_pool = Vec::with_capacity(team_pool_texts.len());
        let mut compiled_team_pool = Vec::with_capacity(team_pool_texts.len());
        for t in team_pool_texts {
            let parsed = dex.parse_team(t, config.level_cap)?;
            let mut compiled = Vec::with_capacity(parsed.len());
            for set in &parsed {
                compiled.push(config.compile_team_set(set, &dex)?);
            }
            team_pool.push(parsed);
            compiled_team_pool.push(compiled);
        }

        let mut env_episodes: Vec<u64> = vec![0u64; num_envs];
        let engines: Result<Vec<BattleEngine>, String> = env_episodes
            .par_iter_mut()
            .enumerate()
            .map(|(env_id, ep)| {
                spawn_headless_battle(&dex, &config, &compiled_team_pool, seed, env_id, ep)
            })
            .collect();

        Ok(Self {
            dex,
            config,
            team_pool,
            compiled_team_pool,
            engines: engines?,
            auto_reset,
            root_seed: seed,
            env_episodes,
        })
    }

    /// Zero-allocation parallel step writing rewards and termination flags directly into caller slices.
    pub fn step_into(
        &mut self,
        actions: &[[usize; 2]],
        rewards_out: &mut [[f32; 2]],
        terminated_out: &mut [u8],
    ) -> Result<(), String> {
        let n = self.engines.len();
        if actions.len() != n {
            return Err(format!("actions len {} != num_envs {}", actions.len(), n));
        }
        if rewards_out.len() != n {
            return Err(format!(
                "rewards_out len {} != num_envs {}",
                rewards_out.len(),
                n
            ));
        }
        if terminated_out.len() != n {
            return Err(format!(
                "terminated_out len {} != num_envs {}",
                terminated_out.len(),
                n
            ));
        }

        let dex: &Dex = &self.dex;
        let compiled_pool = &self.compiled_team_pool;
        let auto_reset = self.auto_reset;
        let root_seed = self.root_seed;

        if n <= STEP_MIN_LEN {
            for env_id in 0..n {
                step_single_env(
                    &mut self.engines[env_id],
                    dex,
                    compiled_pool,
                    auto_reset,
                    root_seed,
                    env_id,
                    &mut self.env_episodes[env_id],
                    actions[env_id],
                    &mut rewards_out[env_id],
                    &mut terminated_out[env_id],
                )?;
            }
            return Ok(());
        }

        self.engines
            .par_iter_mut()
            .enumerate()
            .zip(self.env_episodes.par_iter_mut())
            .zip(actions.par_iter())
            .zip(rewards_out.par_iter_mut())
            .zip(terminated_out.par_iter_mut())
            .with_min_len(STEP_MIN_LEN)
            .try_for_each(
                |(((((env_id, eng), ep_cnt), &act), rew_slot), term_slot)| -> Result<(), String> {
                    step_single_env(
                        eng,
                        dex,
                        compiled_pool,
                        auto_reset,
                        root_seed,
                        env_id,
                        ep_cnt,
                        act,
                        rew_slot,
                        term_slot,
                    )
                },
            )
    }

    /// Encode all `B` battles (both viewers `[0, 1]`) in parallel directly into borrowed flat slices.
    pub fn observe_batch_slices(
        &self,
        privileged: bool,
        last_rewards: Option<&[[f32; 2]]>,
        last_terminated: Option<&[u8]>,
        out: BatchObsSlicesMut<'_>,
    ) -> Result<(), String> {
        let b = self.engines.len();
        check_batch_obs_lens(b, "observe_batch_slices", &out)?;
        if let Some(rr) = last_rewards {
            if rr.len() != b {
                return Err(format!(
                    "observe_batch_slices: buffer 'last_rewards' len {} != expected {b}",
                    rr.len()
                ));
            }
        }
        if let Some(lt) = last_terminated {
            if lt.len() != b {
                return Err(format!(
                    "observe_batch_slices: buffer 'last_terminated' len {} != expected {b}",
                    lt.len()
                ));
            }
        }

        let dex: &Dex = &self.dex;
        let glb_stride = 2 * GLOBAL_DIM;
        let mon_e_stride = 2 * MON_ENTITIES_FLAT;
        let mon_i_stride = 2 * MON_IDS_FLAT;
        let mov_e_stride = 2 * MOVE_ENTITIES_FLAT;
        let mov_i_stride = 2 * MOVE_IDS_FLAT;
        let phys_stride = 2 * MOVE_PHYSICS_FLAT;
        let ev_ids_stride = 2 * EVENT_IDS_FLAT;
        let ev_feats_stride = 2 * EVENT_FEATS_FLAT;
        let pmask_stride = 2 * PREVIEW_ACTION_DIM;
        let bmask_stride = 2 * BATTLE_ACTION_DIM;

        if b <= OBS_MIN_LEN {
            for i in 0..b {
                let prev_term = last_terminated.is_some_and(|lt| lt[i] != 0);
                let last_r = last_rewards.map_or([0.0, 0.0], |rr| rr[i]);
                write_single_env_obs(
                    &self.engines[i],
                    dex,
                    privileged,
                    prev_term,
                    last_r,
                    &mut out.global[i * glb_stride..(i + 1) * glb_stride],
                    &mut out.pokemon_entities[i * mon_e_stride..(i + 1) * mon_e_stride],
                    &mut out.pokemon_ids[i * mon_i_stride..(i + 1) * mon_i_stride],
                    &mut out.move_entities[i * mov_e_stride..(i + 1) * mov_e_stride],
                    &mut out.move_ids[i * mov_i_stride..(i + 1) * mov_i_stride],
                    &mut out.move_physics[i * phys_stride..(i + 1) * phys_stride],
                    &mut out.event_ids[i * ev_ids_stride..(i + 1) * ev_ids_stride],
                    &mut out.event_feats[i * ev_feats_stride..(i + 1) * ev_feats_stride],
                    &mut out.preview_mask[i * pmask_stride..(i + 1) * pmask_stride],
                    &mut out.battle_mask[i * bmask_stride..(i + 1) * bmask_stride],
                    &mut out.phase[i],
                    &mut out.needs_action[i * 2..(i + 1) * 2],
                    &mut out.rewards[i * 2..(i + 1) * 2],
                    &mut out.terminated[i],
                );
            }
            return Ok(());
        }

        self.engines
            .par_iter()
            .enumerate()
            .zip(out.global.par_chunks_exact_mut(glb_stride))
            .zip(out.pokemon_entities.par_chunks_exact_mut(mon_e_stride))
            .zip(out.pokemon_ids.par_chunks_exact_mut(mon_i_stride))
            .zip(out.move_entities.par_chunks_exact_mut(mov_e_stride))
            .zip(out.move_ids.par_chunks_exact_mut(mov_i_stride))
            .zip(out.move_physics.par_chunks_exact_mut(phys_stride))
            .zip(out.event_ids.par_chunks_exact_mut(ev_ids_stride))
            .zip(out.event_feats.par_chunks_exact_mut(ev_feats_stride))
            .zip(out.preview_mask.par_chunks_exact_mut(pmask_stride))
            .zip(out.battle_mask.par_chunks_exact_mut(bmask_stride))
            .zip(out.phase.par_iter_mut())
            .zip(out.needs_action.par_chunks_exact_mut(2))
            .zip(out.rewards.par_chunks_exact_mut(2))
            .zip(out.terminated.par_iter_mut())
            .with_min_len(OBS_MIN_LEN)
            .for_each(
                |(
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (((((i, eng), glb), mon_e), mon_i), mov_e),
                                                        mov_i,
                                                    ),
                                                    phys,
                                                ),
                                                ev_ids,
                                            ),
                                            ev_feats,
                                        ),
                                        pmask,
                                    ),
                                    bmask,
                                ),
                                ph,
                            ),
                            needs,
                        ),
                        rew,
                    ),
                    term,
                )| {
                    let prev_term = last_terminated.is_some_and(|lt| lt[i] != 0);
                    let last_r = last_rewards.map_or([0.0, 0.0], |rr| rr[i]);
                    write_single_env_obs(
                        eng, dex, privileged, prev_term, last_r, glb, mon_e, mon_i, mov_e, mov_i,
                        phys, ev_ids, ev_feats, pmask, bmask, ph, needs, rew, term,
                    );
                },
            );
        Ok(())
    }

    /// Encode BOTH CTS and privileged observations for all `B` battles in one parallel pass,
    /// reusing CTS-identical slices (`sides[0]`, events, masks) via `copy_from_slice`.
    pub fn observe_both_slices(
        &self,
        last_rewards: Option<&[[f32; 2]]>,
        last_terminated: Option<&[u8]>,
        mut cts_out: BatchObsSlicesMut<'_>,
        mut priv_out: BatchObsSlicesMut<'_>,
    ) -> Result<(), String> {
        let b = self.engines.len();
        check_batch_obs_lens(b, "observe_both_slices(cts)", &cts_out)?;
        check_batch_obs_lens(b, "observe_both_slices(priv)", &priv_out)?;
        if let Some(rr) = last_rewards {
            if rr.len() != b {
                return Err(format!(
                    "observe_both_slices: buffer 'last_rewards' len {} != expected {b}",
                    rr.len()
                ));
            }
        }
        if let Some(lt) = last_terminated {
            if lt.len() != b {
                return Err(format!(
                    "observe_both_slices: buffer 'last_terminated' len {} != expected {b}",
                    lt.len()
                ));
            }
        }

        let cts_ptrs = RawBatchPtrs::from_slices(&mut cts_out);
        let priv_ptrs = RawBatchPtrs::from_slices(&mut priv_out);
        let run_one = |i: usize, eng: &BattleEngine| {
            let prev_term = last_terminated.is_some_and(|lt| lt[i] != 0);
            let last_r = last_rewards.map_or([0.0, 0.0], |rr| rr[i]);
            let ph_val = eng.state.phase as i32;
            let term_val = eng.state.phase == Phase::Terminal;
            // SAFETY: Caller guarantees `cts_out` and `priv_out` are pairwise disjoint and exact length `b`.
            unsafe {
                let (c0, c1, c_needs) =
                    cts_ptrs.encode_env_pair(i, prev_term, last_r, ph_val, term_val);
                let (p0, p1, p_needs) =
                    priv_ptrs.encode_env_pair(i, prev_term, last_r, ph_val, term_val);
                let n0 = u8::from(encode_cts_and_priv_into(eng, 0, c0, p0));
                let n1 = u8::from(encode_cts_and_priv_into(eng, 1, c1, p1));
                c_needs[0] = n0;
                c_needs[1] = n1;
                p_needs[0] = n0;
                p_needs[1] = n1;
            }
        };

        if b <= OBS_MIN_LEN {
            for (i, eng) in self.engines.iter().enumerate() {
                run_one(i, eng);
            }
        } else {
            self.engines
                .par_iter()
                .enumerate()
                .with_min_len(OBS_MIN_LEN)
                .for_each(|(i, eng)| run_one(i, eng));
        }
        Ok(())
    }

    /// Fused single-pass step + auto-reset + dual CTS/privileged encode while each `BattleEngine`
    /// is hot in L1 cache (eliminates 2 extra Rayon barriers and redundant `sides[0]`/event/mask encoding).
    pub fn step_and_observe_both_slices(
        &mut self,
        actions: &[[usize; 2]],
        rewards_out: &mut [[f32; 2]],
        terminated_out: &mut [u8],
        mut cts_out: BatchObsSlicesMut<'_>,
        mut priv_out: BatchObsSlicesMut<'_>,
    ) -> Result<(), String> {
        let b = self.engines.len();
        if actions.len() != b {
            return Err(format!("actions len {} != num_envs {}", actions.len(), b));
        }
        if rewards_out.len() != b {
            return Err(format!(
                "rewards_out len {} != num_envs {}",
                rewards_out.len(),
                b
            ));
        }
        if terminated_out.len() != b {
            return Err(format!(
                "terminated_out len {} != num_envs {}",
                terminated_out.len(),
                b
            ));
        }
        check_batch_obs_lens(b, "step_and_observe_both_slices(cts)", &cts_out)?;
        check_batch_obs_lens(b, "step_and_observe_both_slices(priv)", &priv_out)?;

        let dex: &Dex = &self.dex;
        let compiled_pool = &self.compiled_team_pool;
        let auto_reset = self.auto_reset;
        let root_seed = self.root_seed;
        let cts_ptrs = RawBatchPtrs::from_slices(&mut cts_out);
        let priv_ptrs = RawBatchPtrs::from_slices(&mut priv_out);

        let run_one = |i: usize,
                       eng: &mut BattleEngine,
                       ep_cnt: &mut u64,
                       act: [usize; 2],
                       rew_slot: &mut [f32; 2],
                       term_slot: &mut u8|
         -> Result<(), String> {
            step_single_env(
                eng,
                dex,
                compiled_pool,
                auto_reset,
                root_seed,
                i,
                ep_cnt,
                act,
                rew_slot,
                term_slot,
            )?;
            let prev_term = *term_slot != 0;
            let last_r = *rew_slot;
            let ph_val = eng.state.phase as i32;
            let term_val = eng.state.phase == Phase::Terminal;
            // SAFETY: Caller guarantees `cts_out` and `priv_out` are pairwise disjoint and exact length `b`.
            unsafe {
                let (c0, c1, c_needs) =
                    cts_ptrs.encode_env_pair(i, prev_term, last_r, ph_val, term_val);
                let (p0, p1, p_needs) =
                    priv_ptrs.encode_env_pair(i, prev_term, last_r, ph_val, term_val);
                let n0 = u8::from(encode_cts_and_priv_into(eng, 0, c0, p0));
                let n1 = u8::from(encode_cts_and_priv_into(eng, 1, c1, p1));
                c_needs[0] = n0;
                c_needs[1] = n1;
                p_needs[0] = n0;
                p_needs[1] = n1;
            }
            Ok(())
        };

        if b <= STEP_MIN_LEN {
            for i in 0..b {
                run_one(
                    i,
                    &mut self.engines[i],
                    &mut self.env_episodes[i],
                    actions[i],
                    &mut rewards_out[i],
                    &mut terminated_out[i],
                )?;
            }
            return Ok(());
        }

        self.engines
            .par_iter_mut()
            .enumerate()
            .zip(self.env_episodes.par_iter_mut())
            .zip(actions.par_iter())
            .zip(rewards_out.par_iter_mut())
            .zip(terminated_out.par_iter_mut())
            .with_min_len(STEP_MIN_LEN)
            .try_for_each(|(((((i, eng), ep_cnt), &act), rew_slot), term_slot)| {
                run_one(i, eng, ep_cnt, act, rew_slot, term_slot)
            })
    }
}
